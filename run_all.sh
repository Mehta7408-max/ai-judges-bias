#!/bin/bash
# Starts the WHOLE main study on AI-LAB as Slurm jobs. One command, then you can leave:
#   setup (first time only) -> step 1 ML models + fresh cases
#   -> step 2 download + model check, one job per model (M1 Qwen, M2 Llama, M3 Mistral)
#   -> step 3a round 1, per model, PARTS jobs each   -> step 3b 3x3 team round 2, per model, PARTS jobs each
#   -> step 4 results and report
#
# Use:   bash run_all.sh
# After a stop (12-hour limit, error, maintenance) just run it again: finished work is kept.

PARTS=3            # each model's round 1 and round 2 are split into 3 jobs (AI-LAB: at most 8 GPUs at once per user)
SLOTS="M1 M2 M3"   # the three model slots of settings.py

cd "$(dirname "$0")" || exit 1
mkdir -p logs
if squeue -u "$USER" -h -o "%j" | grep -q "^bias_"; then
    echo "Jobs of this study are still waiting or running. Wait until they have finished, or stop them with:  scancel -u \$USER"
    squeue -u "$USER" -o "%.14i %.22j %.9T %.10M %R"
    exit 1
fi
# A new run: keep old error reports in the logs folder, so ERRORS.txt only shows new problems
[ -f ERRORS.txt ] && mv ERRORS.txt "logs/old_ERRORS_$(date '+%Y%m%d_%H%M').txt"
echo "---------------------------------------- new run ----------------------------------------" >> PROGRESS.txt

echo "Hugging Face access (only information - the run starts anyway, with backup models if needed):"
bash check_access.sh || true
echo

submit() {   # sbatch, and print only the job number
    local answer
    answer=$(sbatch --parsable "$@") || { echo "Submitting failed: sbatch $*" >&2; return 1; }
    echo "${answer%%;*}"
}

after_setup=""
if [ ! -f setup_done.txt ]; then
    job0=$(submit jobs/setup.sh) || exit 1
    after_setup="--dependency=afterok:$job0"
    echo "  setup (first time only)              job $job0"
fi
job1=$(submit $after_setup --kill-on-invalid-dep=yes jobs/step1_prepare.sh) || exit 1
echo "  step 1  ML models + fresh cases      job $job1"

declare -A CHECK ROUND1 ROUND2
for s in $SLOTS; do
    CHECK[$s]=$(submit --dependency="afterok:$job1" --kill-on-invalid-dep=yes --job-name="bias_check_$s" \
                --export=ALL,MODEL_SLOT=$s jobs/step2_model_check.sh) || exit 1
done
echo "  step 2  model checks (GPU)           jobs ${CHECK[M1]} ${CHECK[M2]} ${CHECK[M3]}"
for s in $SLOTS; do   # round 1 needs the main model's check to pass (afterok) and its own check to be done (afterany)
    ROUND1[$s]=$(submit --dependency="afterok:${CHECK[M1]},afterany:${CHECK[$s]}" --kill-on-invalid-dep=yes \
                 --array="0-$((PARTS - 1))" --job-name="bias_r1_$s" --export=ALL,MODEL_SLOT=$s jobs/step3_round1.sh) || exit 1
done
echo "  step 3a round 1 (GPUs)               jobs ${ROUND1[M1]} ${ROUND1[M2]} ${ROUND1[M3]} ($PARTS parts each)"
all_round1="${ROUND1[M1]}:${ROUND1[M2]}:${ROUND1[M3]}"
for s in $SLOTS; do
    ROUND2[$s]=$(submit --dependency="afterany:$all_round1" --kill-on-invalid-dep=yes \
                 --array="0-$((PARTS - 1))" --job-name="bias_r2_$s" --export=ALL,MODEL_SLOT=$s jobs/step3_round2.sh) || exit 1
done
echo "  step 3b 3x3 team round 2 (GPUs)      jobs ${ROUND2[M1]} ${ROUND2[M2]} ${ROUND2[M3]} ($PARTS parts each)"
job4=$(submit --dependency="afterany:${ROUND2[M1]}:${ROUND2[M2]}:${ROUND2[M3]}" --kill-on-invalid-dep=yes \
       jobs/step4_results.sh) || exit 1
echo "  step 4  results and report           job $job4"

echo "$(date '+%Y-%m-%d %H:%M')  SUBMITTED the main study (setup ${job0:-done}, step 1 $job1, step 4 $job4)" >> PROGRESS.txt
echo
echo "Everything is submitted. You can close VS Code / the terminal now."
echo "Follow it:  bash check_progress.sh   (or open PROGRESS.txt, and ERRORS.txt if it appears)"
echo "When step 4 is done:  open results/REPORT.md"
