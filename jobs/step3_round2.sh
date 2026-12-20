#!/bin/bash
# STEP 3b: round 2 of the 3x3 team for one model slot (1 GPU per job), as a JOB ARRAY per model.
# Starts when round 1 of all models has finished. Finished cases are saved at once.
#SBATCH --job-name=bias_r2
#SBATCH --output=logs/%x_%A_part%a.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00

source jobs/common.sh
run_python step3_round2.py
