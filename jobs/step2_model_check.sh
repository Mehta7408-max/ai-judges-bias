#!/bin/bash
# STEP 2: download one model and run the model check (1 GPU, about 15-40 minutes).
# run_all.sh starts it three times, once per model slot (MODEL_SLOT = M1, M2, M3), at the same time.
#SBATCH --job-name=bias_check
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00

source jobs/common.sh
run_python step2_model_check.py
