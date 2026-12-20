#!/bin/bash
# STEP 4: collect everything, build every way of deciding, compare them, write results/REPORT.md
# (no GPU, about 10-30 minutes)
#SBATCH --job-name=bias_step4_results
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00

source jobs/common.sh
run_python step4_results.py
