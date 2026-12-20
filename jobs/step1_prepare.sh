#!/bin/bash
# STEP 1: data -> ML model comparison (logistic regression, bagging, boosting) -> fresh decision cases
# (no GPU, about 5-15 minutes)
#SBATCH --job-name=bias_step1_prepare
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00

source jobs/common.sh
run_python step1_prepare.py
