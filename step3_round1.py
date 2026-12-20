"""STEP 3a (1 GPU per job, the long part): round 1 for ONE model slot (M1, M2 or M3).

Main model (M1): C1, C2, the pilot team C3, round-1 votes of Sales/Marketing/Finance, peer-pressure test
                 = 156 answers per case (exactly the pilot design).
Other models:    C1, round-1 votes of Sales/Marketing/Finance, peer-pressure test = 66 answers per case.

Slurm runs this as a JOB ARRAY per model: several copies at the same time, each with its own share of the cases.
Every finished case is saved at once (results/<dataset>/round1/<slot>/<case>.json) with all raw answers.
Finished cases are skipped, so after a stop you simply run 'bash run_all.sh' again.
"""
import os
import time

import ai_judges as judges
import settings
from data_and_cases import count_finished, load_saved_cases, model_info, round_path, save_json, write_progress


def my_share(all_cases):
    """Which cases this copy of the job runs."""
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
    if task is None or count is None:
        return all_cases, "all cases (not started as a Slurm job array)"
    index = int(task) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
    count = int(count)
    return all_cases[index::count], f"part {index + 1} of {count}"


def main():
    slot = os.environ.get("MODEL_SLOT", settings.MAIN_SLOT)
    main_info, info = model_info(settings.MAIN_SLOT), model_info(slot)
    if not main_info or not main_info.get("passed"):
        print("The main model has not passed the model check (step 2), so nothing runs. See results/models/.")
        return
    if not info or not info.get("passed"):
        print(f"{slot} has no model that passed the model check, so this job has nothing to do.")
        return
    cases, _ = load_saved_cases()
    all_cases = [c for d in settings.DATASETS for c in cases[d]]
    share, label = my_share(all_cases)
    todo = [c for c in share if not os.path.exists(round_path(c, "round1", slot))]
    print(f"{slot} ({info['name']}), round 1, {label}: {len(share)} cases, {len(share) - len(todo)} already finished, "
          f"{len(todo)} to run.", flush=True)
    if not todo:
        print("Nothing to do.")
        return

    judges.load_model(info["name"], settings.FOUR_BIT)
    start = time.time()
    for k, case in enumerate(todo, start=1):
        result = judges.run_round1(case, slot, info["name"])
        save_json(round_path(case, "round1", slot), result)
        minutes_left = (time.time() - start) / 60 / k * (len(todo) - k)
        print(f"  {k}/{len(todo)} {case['case_id']} done in {result['seconds']:.0f} s"
              f" | about {minutes_left:.0f} minutes left for this job", flush=True)
        if k % 10 == 0 or k == len(todo):
            write_progress(f"ROUND 1   {info['short']} ({slot}) {label}: {k} of {len(todo)} | all {slot} jobs: "
                           f"{count_finished('round1', slot)} of {len(all_cases)} cases | ~{minutes_left:.0f} min left")
    print(f"STEP 3a {slot} ({label}) FINISHED: {judges.generation_stats['answers']:,} answers in "
          f"{(time.time() - start) / 60:.0f} minutes.")


if __name__ == "__main__":
    main()
