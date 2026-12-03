#!/usr/bin/env python
"""Gate versus VLM on the same real clips: who knows when the measurement is wrong?

The proposal kept a vision-language component as an optional comparison and
said the VLM would be given only the usability judgment, never the angle. This
is that comparison, run on real video with an instrument for ground truth.

Neither system is trained here. The gate's framing checks are deterministic
rules; the VLM is zero-shot. So there is no split to respect and all 736
clip-views are a clean test set. The learned error predictor, which does need
subject-disjoint folds, is a separate question (report §4.6) and is not mixed in.

    python src/25_rehab_headtohead.py
    -> results_full/rehab_headtohead.json

"Measurable" is defined by the outcome, not by opinion: a clip-view is
measurable if the ROM measured from it lands within TOL degrees of OptiTrack.
Both systems are then scored as detectors of that.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MEAS = ROOT / "results_full/rehab_measure.csv"
VLM = ROOT / "results_full/rehab_vlm.jsonl"
OUT = ROOT / "results_full/rehab_headtohead.json"


def rates(accept: np.ndarray, good: np.ndarray) -> dict:
    """accept/good are boolean. Precision is what a clinician cares about: of
    the clips this system let through, how many were actually good enough."""
    n = len(accept)
    a = accept.sum()
    return {
        "accept_rate": round(100 * a / n, 1),
        "precision": round(100 * good[accept].mean(), 1) if a else None,
        "recall": round(100 * accept[good].mean(), 1) if good.sum() else None,
        "n_accepted": int(a),
        "n_good": int(good.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", default=None,
                    help="measurement CSV to score (default: the src/24 output)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol", type=float, default=5.0,
                    help="degrees within which a measurement counts as good")
    a = ap.parse_args()
    meas_path = Path(a.meas) if a.meas else MEAS
    out_path = Path(a.out) if a.out else OUT

    meas = {r["clip_id"]: r for r in csv.DictReader(meas_path.open())}
    vlm = {}
    for line in VLM.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            vlm[r["clip_id"]] = r
    ids = sorted(set(meas) & set(vlm))
    print(f"{len(meas)} measured, {len(vlm)} judged by the VLM, {len(ids)} in both")

    err = np.array([float(meas[i]["abs_err"]) for i in ids])
    view = np.array([meas[i]["orientation"] for i in ids])
    gate_acc = np.array([meas[i]["gate_decision"] == "measure" for i in ids])
    vlm_acc = np.array([vlm[i]["usable"] is True for i in ids])
    vlm_conf = np.array([vlm[i]["confidence"] if vlm[i]["confidence"] is not None
                         else np.nan for i in ids])
    parse_ok = np.array([bool(vlm[i]["parse_ok"]) for i in ids])

    res: dict = {"n": len(ids), "tol": a.tol,
                 "vlm_parse_failures": int((~parse_ok).sum())}
    print(f"VLM answered in the requested format for "
          f"{100*parse_ok.mean():.0f}% of clips")

    # ---------------------------------------------------------------- headline
    print(f"\n=== is the measurement within {a.tol:.0f}° of OptiTrack? ===")
    good = err <= a.tol
    print(f"base rate: {100*good.mean():.1f}% of all {len(ids)} clip-views are "
          f"good enough with no gate at all")
    res["base_rate"] = round(100 * good.mean(), 1)

    res["systems"] = {}
    print(f"\n{'system':18s} {'accepts':>8s} {'precision':>10s} {'recall':>8s} "
          f"{'median err kept':>16s}")
    for name, acc in (("geometric gate", gate_acc), ("VLM zero-shot", vlm_acc)):
        r = rates(acc, good)
        med = np.median(err[acc]) if acc.sum() else float("nan")
        r["median_err_accepted"] = round(float(med), 1)
        res["systems"][name] = r
        print(f"{name:18s} {r['accept_rate']:7.1f}% {str(r['precision']):>10s}% "
              f"{str(r['recall']):>7s}% {med:15.1f}°")

    # ---------------------------------------------- matched acceptance rate
    # The two systems accept different fractions, so compare them where they
    # keep the same number of clips: rank by VLM confidence and cut at the
    # gate's acceptance rate.
    uniq = sorted(set(vlm_conf[np.isfinite(vlm_conf)]))
    res["vlm_confidence_levels"] = [float(x) for x in uniq]
    if len(uniq) <= 8:
        # The model emits only a handful of distinct confidences, so "rank by
        # confidence and cut at k" would slice an arbitrary subset out of a
        # huge tie. Say so rather than pretending to a fine-grained ranking.
        print(f"\nNOTE: the VLM emits only {len(uniq)} distinct confidence "
              f"values {uniq} — its score is close to binary, and any matched-rate "
              f"comparison below cuts inside a tie.")
    if np.isfinite(vlm_conf).any():
        k = int(gate_acc.sum())
        order = np.argsort(-np.nan_to_num(vlm_conf, nan=-1), kind="stable")
        vlm_matched = np.zeros(len(ids), bool)
        vlm_matched[order[:k]] = True
        res["matched_cuts_inside_tie"] = bool(
            k < len(ids) and vlm_conf[order[k - 1]] == vlm_conf[order[k]])
        r = rates(vlm_matched, good)
        r["median_err_accepted"] = round(float(np.median(err[vlm_matched])), 1)
        res["systems"]["VLM at gate's accept rate"] = r
        print(f"{'VLM, matched':18s} {r['accept_rate']:7.1f}% "
              f"{str(r['precision']):>10s}% {str(r['recall']):>7s}% "
              f"{np.median(err[vlm_matched]):15.1f}°")

    # ---------------------------------------------------------------- by view
    print(f"\n=== does either system know a front view is bad? ===")
    print(f"{'view':15s} {'n':>5s} {'median err':>11s} {'good':>7s} "
          f"{'gate keeps':>11s} {'VLM keeps':>10s}")
    res["by_view"] = {}
    for o in ("side", "half-profile", "front"):
        s = view == o
        if not s.sum():
            continue
        row = {"n": int(s.sum()),
               "median_err": round(float(np.median(err[s])), 1),
               "pct_good": round(100 * good[s].mean(), 1),
               "gate_keeps": round(100 * gate_acc[s].mean(), 1),
               "vlm_keeps": round(100 * vlm_acc[s].mean(), 1)}
        res["by_view"][o] = row
        print(f"{o:15s} {row['n']:5d} {row['median_err']:10.1f}° "
              f"{row['pct_good']:6.1f}% {row['gate_keeps']:10.1f}% "
              f"{row['vlm_keeps']:9.1f}%")

    # ------------------------------------------------------------- agreement
    both = int((gate_acc & vlm_acc).sum())
    neither = int((~gate_acc & ~vlm_acc).sum())
    only_g = int((gate_acc & ~vlm_acc).sum())
    only_v = int((~gate_acc & vlm_acc).sum())
    res["agreement"] = {"both_accept": both, "both_refuse": neither,
                        "gate_only": only_g, "vlm_only": only_v,
                        "agree_pct": round(100 * (both + neither) / len(ids), 1)}
    print(f"\n=== where they disagree ===")
    print(f"both accept {both}, both refuse {neither}, "
          f"gate only {only_g}, VLM only {only_v}  "
          f"-> agree on {res['agreement']['agree_pct']}%")
    for label, m in (("gate accepts, VLM refuses", gate_acc & ~vlm_acc),
                     ("VLM accepts, gate refuses", ~gate_acc & vlm_acc)):
        if m.sum():
            print(f"   {label}: n={m.sum()}, median error "
                  f"{np.median(err[m]):.1f}°, {100*good[m].mean():.0f}% good")

    # --------------------------------------------------------------- reasons
    res["vlm_reasons"] = dict(Counter(vlm[i]["reason"] for i in ids
                                      if vlm[i]["reason"]))
    res["gate_reasons"] = dict(Counter(
        c for i in ids for c in meas[i]["gate_reasons"].split("|") if c))
    print(f"\nVLM reasons: {res['vlm_reasons']}")
    print(f"gate reasons: {res['gate_reasons']}")

    # ------------------------------------------- does the VLM ever say yes?
    print(f"\nVLM said usable for {100*vlm_acc.mean():.1f}% of clips; a model "
          f"that always refused would score {100*(1-good.mean()):.0f}% "
          f"'correct' refusals and be useless")

    out_path.write_text(json.dumps(res, indent=1))
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
