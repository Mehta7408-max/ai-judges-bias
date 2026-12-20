"""STEP 3b (1 GPU per job): round 2 of the 3x3 team, for ONE model slot.

The 3x3 team = Sales, Marketing and Finance of each of the three models (9 agents). Round 1 was done in step 3a.
In round 2, each agent of this model reads a short summary of the other 8 round-1 votes (counts per role and one
reason per role) and answers again: 45 answers per case. Starts only when round 1 of ALL models has finished.

Every finished case is saved at once (results/<dataset>/round2/<slot>/<case>.json). Finished cases are skipped.
"""
import json
import os
import time

import ai_judges as judges
import settings
from data_and_cases import (count_finished, load_saved_cases, model_info, passed_slots, round_path, save_json,
                            write_progress)
from step3_round1 import my_share


def main():
    slot = os.environ.get("MODEL_SLOT", settings.MAIN_SLOT)
    team = passed_slots()
    if settings.MAIN_SLOT not in team:
        print("The main model has not passed the model check, so nothing runs.")
        return
    if slot not in team:
        print(f"{slot} is not in the team (no model passed its check), so this job has nothing to do.")
        return
    if len(team) < 2:
        print("The 3x3 team needs at least two models that passed the check. Only one did, so round 2 is skipped.")
        write_progress("ROUND 2   skipped: only one model passed the model check")
        return
    info = model_info(slot)
    cases, _ = load_saved_cases()
    all_cases = [c for d in settings.DATASETS for c in cases[d]]
    share, label = my_share(all_cases)
    todo = [c for c in share if not os.path.exists(round_path(c, "round2", slot))]
    ready = [c for c in todo if all(os.path.exists(round_path(c, "round1", s)) for s in team)]
    print(f"{slot} ({info['name']}), round 2 of the {3 * len(team)}-agent team, {label}: {len(share)} cases, "
          f"{len(share) - len(todo)} already finished, {len(ready)} to run now, "
          f"{len(todo) - len(ready)} still missing a round-1 answer.", flush=True)
    if len(todo) > len(ready):
        write_progress(f"ROUND 2   {slot} {label}: {len(todo) - len(ready)} cases wait for round 1 of another model "
                       "- run 'bash run_all.sh' again later")
    if not ready:
        print("Nothing to do.")
        return

    judges.load_model(info["name"], settings.FOUR_BIT)
    start = time.time()
    for k, case in enumerate(ready, start=1):
        round1 = {}
        for s in team:
            with open(round_path(case, "round1", s)) as f:
                round1[s] = json.load(f)["round1"]
        result = judges.run_round2(case, slot, info["name"], round1, team)
        save_json(round_path(case, "round2", slot), result)
        minutes_left = (time.time() - start) / 60 / k * (len(ready) - k)
        print(f"  {k}/{len(ready)} {case['case_id']} done in {result['seconds']:.0f} s"
              f" | about {minutes_left:.0f} minutes left for this job", flush=True)
        if k % 10 == 0 or k == len(ready):
            write_progress(f"ROUND 2   {info['short']} ({slot}) {label}: {k} of {len(ready)} | all {slot} jobs: "
                           f"{count_finished('round2', slot)} of {len(all_cases)} cases | ~{minutes_left:.0f} min left")
    print(f"STEP 3b {slot} ({label}) FINISHED: {judges.generation_stats['answers']:,} answers in "
          f"{(time.time() - start) / 60:.0f} minutes.")


if __name__ == "__main__":
    main()
