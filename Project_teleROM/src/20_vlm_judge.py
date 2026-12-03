#!/usr/bin/env python
"""Ask a vision-language model the one question F1 asks: is this clip measurable?

The proposal's terms (docs/PROPOSAL.md:203): the VLM is given only the
*usability judgment*, never the angle. It never sees a number and is never
asked for one. It sees frames and answers whether a knee angle could be
measured from them, and why not when it could not.

That makes it a zero-shot baseline for the geometric gate, which is the
comparison worth running: the gate is hand-built rules plus a model trained on
11 engineered features, and the fair question is whether a foundation model
with no training at all does the same job. Either answer is reportable.

Nothing here is fine-tuned. With 9 subjects, fine-tuning a 4B model would
memorise the subjects, not the task.

    python src/20_vlm_judge.py --clips clips.jsonl --out results_full/vlm_judge.jsonl

`--clips` is JSON lines, one object per clip:
    {"clip_id": "...", "frames": ["path.jpg", ...], "meta": {...}}

Output is JSON lines, one per clip, with the parsed verdict and the raw reply
kept verbatim so a disputed score can be traced back to what the model said.
"""
from __future__ import annotations

import argparse
import os
import json
import re
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-VL-4B-Instruct"


def _fix_nvrtc_path():
    """This venv ships libnvrtc.so.13 without its builtins on the loader path,
    so the first kernel PyTorch JIT-compiles dies with

        nvrtc: error: failed to open libnvrtc-builtins.so.13.0

    which surfaces as an unreadable wall of CUDA source. The library is present
    under site-packages/nvidia/cu13/lib; it just is not found. LD_LIBRARY_PATH
    is read by the dynamic loader at process start, so setting it in os.environ
    here would be too late — re-exec once instead."""
    import sysconfig
    sp = sysconfig.get_paths()["purelib"]
    lib = os.path.join(sp, "nvidia", "cu13", "lib")
    if not os.path.isdir(lib):
        return
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if lib in cur.split(os.pathsep):
        return
    os.environ["LD_LIBRARY_PATH"] = (lib + os.pathsep + cur) if cur else lib
    os.execv(sys.executable, [sys.executable] + sys.argv)


_fix_nvrtc_path()

# The question. Deliberately close to what the geometric gate decides, and
# deliberately free of numbers: the model is not asked for an angle, only for
# whether one could be trusted, plus a reason from a closed list so the answers
# can be compared against the gate's own reason codes.
PROMPT = """You are helping check whether a home exercise video can be used to measure a patient's knee range of motion.

Look at these frames from one short clip of a person exercising.

A knee angle can only be measured reliably if ALL of these hold:
- the hip, knee and ankle of the exercising leg are visible inside the frame in every frame, including at the most bent and the most straight position
- the camera sees the leg roughly from the side, so that bending is not hidden by foreshortening
- the two legs can be told apart, not overlapping into one shape
- the person is large and sharp enough in the frame to locate the joints

Answer in exactly this format and nothing else:

USABLE: yes or no
CONFIDENCE: a number from 0 to 100
REASON: one of joint_off_frame, bad_viewpoint, legs_merged, low_confidence, none
EXPLANATION: one short sentence a patient could act on"""

REASONS = {"joint_off_frame", "bad_viewpoint", "legs_merged", "low_confidence", "none"}


def load_model(device: str, dtype: str, load_8bit: bool, max_pixels: int,
               shard: bool):
    """These GPUs are 11 GB, shared with other users, and Turing (sm_75).

    Three things were tried and two failed, so the defaults here are the ones
    that work rather than the ones that look best:
      - bfloat16 on one GPU: out of memory (4B in bf16 is ~8 GB, and a shared
        11 GB card does not have 8 GB plus activations free).
      - 8-bit via bitsandbytes: loads, then the int8 matmul kernel errors on
        this architecture.
      - sharding the layers across the free GPUs with accelerate: works, and
        keeps full precision. It is the default (--single-gpu to override).
    max_pixels caps the vision tokens, which is what actually grows when
    several frames go in at once."""
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    kw = {"dtype": getattr(torch, dtype)}
    if load_8bit:
        from transformers import BitsAndBytesConfig
        kw = {"quantization_config": BitsAndBytesConfig(load_in_8bit=True),
              "device_map": {"": device}}
    elif shard:
        # leave 1.2 GB per card for activations and for whoever else is on it
        mm = {}
        for i in range(torch.cuda.device_count()):
            free = torch.cuda.mem_get_info(i)[0] / 1e9
            mm[i] = f"{max(free - 1.2, 0):.1f}GiB"
        print(f"  sharding across GPUs, budget {mm}")
        kw["device_map"] = "auto"
        kw["max_memory"] = mm
    model = AutoModelForImageTextToText.from_pretrained(MODEL, **kw)
    if not load_8bit and not shard:
        model = model.to(device)
    model.eval()
    try:
        proc = AutoProcessor.from_pretrained(MODEL, max_pixels=max_pixels)
    except TypeError:                      # older/newer processor signature
        proc = AutoProcessor.from_pretrained(MODEL)
        for attr in ("image_processor", "video_processor"):
            ip = getattr(proc, attr, None)
            if ip is not None and hasattr(ip, "max_pixels"):
                ip.max_pixels = max_pixels
    return model, proc


def ask(model, proc, frame_paths, device, max_new_tokens=160):
    from PIL import Image
    images = [Image.open(p).convert("RGB") for p in frame_paths]
    content = [{"type": "image", "image": im} for im in images]
    content.append({"type": "text", "text": PROMPT})
    messages = [{"role": "user", "content": content}]

    inputs = proc.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(device)

    import torch
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False)
    reply = proc.decode(out[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True)
    return reply.strip()


def parse(reply: str) -> dict:
    """Pull the four fields out. A field the model did not produce is None, and
    is counted as a parse failure rather than quietly defaulted — a baseline
    that cannot follow the format is a finding, not a number to invent."""
    def grab(key):
        m = re.search(rf"{key}\s*:\s*(.+)", reply, re.I)
        return m.group(1).strip() if m else None

    usable = grab("USABLE")
    conf = grab("CONFIDENCE")
    reason = grab("REASON")
    expl = grab("EXPLANATION")

    if usable is not None:
        u = usable.lower()
        usable = True if u.startswith("yes") else False if u.startswith("no") else None
    if conf is not None:
        m = re.search(r"\d+(?:\.\d+)?", conf)
        conf = float(m.group(0)) if m else None
    if reason is not None:
        r = re.sub(r"[^a-z_]", "", reason.lower())
        reason = r if r in REASONS else None
    return {"usable": usable, "confidence": conf, "reason": reason,
            "explanation": expl, "parse_ok": usable is not None and conf is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, type=Path,
                    help="JSON lines: {clip_id, frames:[...], meta:{...}}")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default=None, help="cuda:N (default: emptiest)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--load-8bit", action="store_true",
                    help="halve the memory; needed if the chosen GPU has <9 GB free")
    ap.add_argument("--max-pixels", type=int, default=200704,
                    help="per-frame pixel budget (default 256*28*28 ~ 448x448)")
    ap.add_argument("--max-frames", type=int, default=6,
                    help="frames shown per clip; fewer costs less memory")
    ap.add_argument("--single-gpu", action="store_true",
                    help="put the whole model on one GPU instead of sharding")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="skip clip_ids already present in --out")
    a = ap.parse_args()

    import torch
    shard = not a.single_gpu and not a.load_8bit and torch.cuda.device_count() > 1
    if a.device is None:
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        a.device = f"cuda:{int(max(range(len(free)), key=lambda i: free[i]))}"
        print(f"picked {a.device} ({max(free)/1e9:.1f} GB free)")

    clips = [json.loads(l) for l in a.clips.read_text().splitlines() if l.strip()]
    done = set()
    if a.resume and a.out.exists():
        done = {json.loads(l)["clip_id"] for l in a.out.read_text().splitlines() if l.strip()}
        print(f"resuming, {len(done)} already done")
    clips = [c for c in clips if c["clip_id"] not in done]
    if a.limit:
        clips = clips[:a.limit]
    print(f"{len(clips)} clips to judge")

    model, proc = load_model(a.device, a.dtype, a.load_8bit, a.max_pixels, shard)
    run_dev = str(getattr(model, "device", a.device))
    print(f"model loaded, inputs go to {run_dev}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with a.out.open("a") as fh:
        for i, c in enumerate(clips, 1):
            try:
                reply = ask(model, proc, c["frames"][:a.max_frames], run_dev)
                rec = {"clip_id": c["clip_id"], **parse(reply),
                       "raw": reply, "meta": c.get("meta", {})}
            except Exception as e:                      # keep going; record it
                rec = {"clip_id": c["clip_id"], "usable": None, "confidence": None,
                       "reason": None, "explanation": None, "parse_ok": False,
                       "raw": f"ERROR: {type(e).__name__}: {e}",
                       "meta": c.get("meta", {})}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            torch.cuda.empty_cache()
            if i % 10 == 0 or i == len(clips):
                el = time.time() - t0
                print(f"  {i}/{len(clips)}  {el/i:.1f}s/clip  eta {(len(clips)-i)*el/i/60:.0f} min",
                      flush=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
