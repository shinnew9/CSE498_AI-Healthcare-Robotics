# CSE 498 — AI, Healthcare and Robotics
Lab work for CSE 498

| Lab | Topic | Report |
|---|---|---|
| **Lab 1** | Object detection | [`Lab1_ObjectDetection.ipynb`](Lab1_ObjectDetection.ipynb) |
| **Lab 2** | ReVA VQA — Qwen3-VL LoRA fine-tuning vs. VILA1.5-3B on aerial video QA | [`Lab2_ReVA_VQA/results/lab2_reports.ipynb`](Lab2_ReVA_VQA/results/lab2_reports.ipynb) |
| **Lab 3b** | LLM mental-health counselling training app — cross-session patient continuity | [`Lab3b_LLM_Counselling_Trainer/lab3b_report.ipynb`](Lab3b_LLM_Counselling_Trainer/lab3b_report.ipynb) |
| **Project** | teleROM — measures knee range of motion from a home video, and refuses recordings it cannot measure | [`Project_teleROM/README.md`](Project_teleROM/README.md) · [open the app](https://shinnew9.github.io/CSE498_AI-Healthcare-Robotics/Project_teleROM/app/) |


## Notes on where the code lives
- **Lab 1 and Lab 2** are self-contained in this repository: code, results and report.
- **Lab 3b** is an extension of an existing codebase rather than a standalone project, so this
  repository holds the report only. The code is a branch of
  [shinnew9/aimes](https://github.com/shinnew9/aimes), forked from
  [efuayankey/aimes](https://github.com/efuayankey/aimes) by **Efua Yankey**. See the Lab 3b report
  for the branch link, the reviewable diff, and what is mine versus what was already there.
- **Project (teleROM)** is self-contained in `Project_teleROM/`: the analysis code, notes,
  results and the app (`Project_teleROM/app/`, one web page with the pose model inside it, so
  the video never leaves the device), and the eight short pilot videos with my face covered.
  The original videos and the three public datasets are not included; its README lists where
  to get the datasets.
