# Main study: bias in single and multi-agent LLM judges (AAU AI-LAB, Slurm)

Fresh cases (no seller or client from the pilot), three AI models, a 3x3 team, and bagging/boosting.
One command starts everything; every step runs as a Slurm job, and finished work is kept after a stop.

## What it runs

| Step | What | GPU | Time (rough) |
|---|---|---|---|
| setup | installs Python packages (first time only) | 1 | 10-20 min |
| 1 | compares 3 ML models for the card chance (logistic regression, random forest = bagging, gradient boosting = boosting), keeps the best; builds 170 fresh cases per dataset | no | 5-15 min |
| 2 | per model (M1 Qwen, M2 Llama, M3 Mistral): download + model check. Llama/Mistral refused -> free backup (Granite / OLMo) | 1 per model | 15-40 min |
| 3a | round 1 per model: C1 (all models), C2 + team of 3 (Qwen), round-1 votes of Sales/Marketing/Finance, peer pressure | 3 jobs per model | 1-2 h |
| 3b | 3x3 team round 2 per model: each agent reads a summary of the other 8 votes | 3 jobs per model | 1 h |
| 4 | builds every way of deciding (jury, 3x3 team, role-first, independent and weighted votes, both card orders) and writes `results/REPORT.md` with 12 tables | no | 10-30 min |

All together about 15 GPU-hours, spread over up to 8 GPUs at once.

## How to run (once)

1. Hugging Face (for Llama and Mistral): accept both licences on huggingface.co, make a **Read** token and save it on AI-LAB:
   `read -s -p "Paste token: " T; echo "$T" > ~/.hf_token; chmod 600 ~/.hf_token; unset T`
2. Copy this folder to your AI-LAB home folder (VS Code drag-and-drop, or `scp -r`).
3. On AI-LAB: `cd ~/bias_main_ailab` then `bash check_access.sh` (should say OK; "not approved yet" is fine, the backup is used).
4. Start: `bash run_all.sh`. You can close everything now.
5. Follow: `bash check_progress.sh`, or open `PROGRESS.txt` / `ERRORS.txt`.
6. Done when PROGRESS.txt says `REPORT ... ALL DONE`. Open `results/REPORT.md` (VS Code: Ctrl+Shift+V).

After a stop (time limit, error, maintenance): run `bash run_all.sh` again. It only runs what is missing.

## Settings

Everything is in `settings.py` (number of cases, models, backups, repeats). Change settings BEFORE the first run.
If you change case settings later, delete the `results` folder first.

## Files

- `results/REPORT.md` and `results/table*.csv`: the results tables, ready for the written report
- `results/evidence_models.csv`: logistic regression vs bagging vs boosting (Table 1)
- `results/models/`: which model was used in each slot, its model check and every check answer
- `results/<dataset>/round1|round2/<slot>/<case>.json`: every raw AI answer
- `logs/`: one log per job; `PROGRESS.txt`, `ERRORS.txt`: what happened
