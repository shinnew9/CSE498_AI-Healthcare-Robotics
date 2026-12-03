# CSE 498 — AI, Healthcare and Robotics
Lab work for CSE 498

| Lab | Topic | Report |
|---|---|---|
| **Lab 1** | Object detection | [`Lab1_ObjectDetection.ipynb`](Lab1_ObjectDetection.ipynb) |
| **Lab 2** | ReVA VQA — Qwen3-VL LoRA fine-tuning vs. VILA1.5-3B on aerial video QA | [`Lab2_ReVA_VQA/results/lab2_reports.ipynb`](Lab2_ReVA_VQA/results/lab2_reports.ipynb) |
| **Lab 3b** | LLM mental-health counselling training app — cross-session patient continuity | [`Lab3b_LLM_Counselling_Trainer/lab3b_report.ipynb`](Lab3b_LLM_Counselling_Trainer/lab3b_report.ipynb) |
| **Project** | teleROM — measures knee range of motion from a home video, and refuses recordings it cannot measure | [`Project_teleROM/`](Project_teleROM/) · [open the app](https://shinnew9.github.io/CSE498_AI-Healthcare-Robotics/Project_teleROM/) |


## Notes on where the code lives
- **Lab 1 and Lab 2** are self-contained in this repository: code, results and report.
- **Lab 3b** is an extension of an existing codebase rather than a standalone project, so this
  repository holds the report only. The code is a branch of
  [shinnew9/aimes](https://github.com/shinnew9/aimes), forked from
  [efuayankey/aimes](https://github.com/efuayankey/aimes) by **Efua Yankey**. See the Lab 3b report
  for the branch link, the reviewable diff, and what is mine versus what was already there.
- **Project (teleROM)** is the app only: one web page that runs in the browser, with the pose
  model in `Project_teleROM/vendor/`. Nothing is uploaded; the video stays on the device. The
  research code and data behind it, and the example clip, are not in this repository.
