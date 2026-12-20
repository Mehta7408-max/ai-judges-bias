#!/bin/bash
# STEP 3a: round 1 for one model slot (1 GPU per job). run_all.sh starts it as a JOB ARRAY per model:
# several copies at the same time, each on its own GPU, each with its own share of the cases.
# Finished cases are saved at once, so a job that stops loses at most one case.
#SBATCH --job-name=bias_r1
#SBATCH --output=logs/%x_%A_part%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00

source jobs/common.sh
run_python step3_round1.py
