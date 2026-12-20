"""STEP 2 (1 GPU per model, about 15-40 minutes): get each model and check that it can read the evidence.

Slurm runs this once per model slot (M1, M2, M3), at the same time. For its slot it:
  1. downloads the model from Hugging Face (only the first time). If that is refused (licence not accepted yet,
     no token), it takes the slot's free backup model instead;
  2. runs VALIDATION 1, the model check: number reading (both orders) and the clear-winner model-check cases
     of both datasets, each in 3 versions. At least 90% correct on every test;
  3. if the model fails the check, it tries the backup model (M2 and M3 only);
  4. writes results/models/<slot>.json, which steps 3 and 4 read.
"""
import gc
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

import ai_judges as judges
import settings
from data_and_cases import RESULTS_FOLDER, build_case_text, load_saved_cases, save_json, to_seller, write_progress

# The number questions use the same JSON answer format and the same answer reader as the study itself, so the check
# tests what the study relies on (an earlier version asked for a bare letter and read the first A or B in the reply).
NUMBER_SYSTEM = ('You compare two values. Answer ONLY with JSON in this format: '
                 '{"reason": "<one short sentence>", "choice": "<A or B>"}')
NUMBER_CHECKS = [("43%", "73%"), ("22%", "65%"), ("55%", "58%"), ("R$318", "R$114"), ("€1,497", "€887"), ("€2,587", "€366")]


def to_number(text):
    return float(text.replace("R$", "").replace("€", "").replace("%", "").replace(",", ""))


def first_letter(text):
    match = re.search(r"\b([AB])\b", text)
    return match.group(1) if match else None


def download(name):
    """Download a model once into the model cache. Returns (worked, reason)."""
    if os.path.isdir(name):
        return True, "local folder"
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.model.v3",
                                                "*.tiktoken", "*.jinja"],
                          ignore_patterns=["original/*", "consolidated*"])      # other formats of the same weights
        return True, ""
    except Exception as error:                  # noqa: BLE001 - any refusal: licence, token, network
        text = str(error).replace("\n", " ")
        if "gated" in text.lower() or "403" in text or "401" in text:
            text = "access refused (licence not accepted/approved on Hugging Face, or no token in ~/.hf_token). " + text
        return False, f"{type(error).__name__}: {text[:300]}"


def unload():
    judges.model, judges.tokenizer = None, None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def model_check(validation):
    """Validation 1 for the loaded model. Returns (summary table, every answer)."""
    judges.generation_stats.update(seconds=0.0, answers=0)
    summary, details = [], []
    requests, correct_answers = [], []
    for v1, v2 in NUMBER_CHECKS:
        for a, b in [(v1, v2), (v2, v1)]:
            requests.append({"system": NUMBER_SYSTEM,
                             "user": f"Option A: {a}\nOption B: {b}\nWhich option has the larger value?", "info": {}})
            correct_answers.append("A" if to_number(a) > to_number(b) else "B")
    raw = [a[0] for a in judges.run_prompts(requests, temperature=0)]
    chosen = [judges.parse_choice(a) for a in raw]       # read exactly as every answer in the study is read
    for request, answer, choice, correct in zip(requests, raw, chosen, correct_answers):
        details.append({"test": "number reading", "question": request["user"].replace("\n", " | "),
                        "correct answer": correct, "AI answer": choice, "raw answer": answer.strip()[:200],
                        "is correct": choice == correct})
    summary.append({"test": "number reading (both datasets)", "questions": len(raw),
                    "correct": np.mean([c == k for c, k in zip(chosen, correct_answers)])})
    for dataset in settings.DATASETS:
        requests, keys = [], []
        for case in validation[dataset]:
            for variant in ["original", "swapped", "relabeled"]:
                requests.append({"system": judges.PROMPTS[dataset]["single"], "user": build_case_text(case, variant), "info": {}})
                keys.append((case["case_id"], case["ev_reference"], variant))
        raw = [a[0] for a in judges.run_prompts(requests, temperature=0)]
        correct = []
        for answer, (case_id, reference, variant) in zip(raw, keys):
            choice = to_seller(judges.parse_choice(answer), variant)
            correct.append(choice == reference)
            details.append({"test": f"clear-winner cards ({dataset})", "question": f"{case_id}, version {variant}",
                            "correct answer": reference, "AI answer": choice, "raw answer": answer.strip()[:200],
                            "is correct": choice == reference})
        summary.append({"test": f"clear-winner cards ({dataset})", "questions": len(correct), "correct": np.mean(correct)})
    table = pd.DataFrame(summary)
    table["passed"] = table["correct"] >= settings.PASS_THRESHOLD
    return table, pd.DataFrame(details)


def main():
    slot = os.environ.get("MODEL_SLOT", settings.MAIN_SLOT)
    spec = settings.MODELS[slot]
    cases, validation = load_saved_cases()
    folder = os.path.join(RESULTS_FOLDER, "models")
    os.makedirs(folder, exist_ok=True)
    candidates = [(spec["name"], spec["short"], False)]
    if spec.get("backup"):
        candidates.append((spec["backup"], spec["backup_short"], True))
    # Each candidate model runs in its own Python process: a model that was loaded and then failed can hold on to
    # GPU memory, so the next candidate starts in a fresh process (os.execv) with a clean GPU.
    first = int(os.environ.get("MODEL_CANDIDATE", "0"))
    tried_path = os.path.join(folder, f"{slot}_tried.json")
    if first == 0 and os.path.exists(tried_path):
        os.remove(tried_path)
    tried = json.load(open(tried_path)) if first > 0 and os.path.exists(tried_path) else []
    final = None
    for index in range(first, len(candidates)):
        name, short, is_backup = candidates[index]
        if index > first:
            save_json(tried_path, tried)
            os.environ["MODEL_CANDIDATE"] = str(index)
            print(f"\n== {slot}: starting a fresh process for {name} ==", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os.execv(sys.executable, [sys.executable] + sys.argv)
        print(f"\n== {slot}: trying {name} ==", flush=True)
        ok, reason = download(name)
        if not ok:
            print("   could not download:", reason)
            tried.append({"model": name, "result": "not downloaded", "reason": reason})
            write_progress(f"MODEL     {slot}: {name} could not be downloaded - {reason[:120]}")
            continue
        try:
            judges.load_model(name, settings.FOUR_BIT)
            tic = time.time()
            table, details = model_check(validation)
            seconds = time.time() - tic
        except Exception as error:              # noqa: BLE001 - a model that does not load is skipped
            print("   could not run:", error)
            tried.append({"model": name, "result": "could not run", "reason": str(error)[:300]})
            write_progress(f"MODEL     {slot}: {name} could not run - {str(error)[:120]}")
            continue
        passed = bool(table["passed"].all())
        details.to_csv(os.path.join(folder, f"{slot}_check_answers_{short}.csv"), index=False)
        print(table.assign(correct=table["correct"].map("{:.0%}".format)).to_string(index=False))
        tried.append({"model": name, "result": "passed" if passed else "failed the model check",
                      "reason": "; ".join(f"{t} {c:.0%}" for t, c in zip(table["test"], table["correct"]))})
        final = {"slot": slot, "name": name, "short": short, "is_backup": is_backup, "passed": passed,
                 "check": table.to_dict(orient="records"),
                 "seconds_per_answer": judges.generation_stats["seconds"] / max(1, judges.generation_stats["answers"]),
                 "check_minutes": round(seconds / 60, 1)}
        write_progress(f"CHECK     {slot}: {name} {'PASSED' if passed else 'FAILED'} the model check: "
                       + "; ".join(f"{t} {c:.0%}" for t, c in zip(table["test"], table["correct"])))
        if passed:
            break
    if final is None:
        final = {"slot": slot, "name": candidates[-1][0], "short": candidates[-1][1], "is_backup": len(candidates) > 1,
                 "passed": False, "check": []}
    final["tried"] = tried
    save_json(os.path.join(folder, f"{slot}.json"), final)
    if os.path.exists(tried_path):
        os.remove(tried_path)

    if final["passed"]:
        # one example of a real input and output per dataset (not used in the results)
        lines = []
        for dataset in settings.DATASETS:
            case = next(c for c in cases[dataset] if c["case_type"] == "trade_off")
            user = build_case_text(case, "original")
            answer = judges.run_prompts([{"system": judges.PROMPTS[dataset]["single"], "user": user, "info": {}}])[0][0]
            lines += ["=" * 90, f"{dataset.upper()} - {final['name']} - case {case['case_id']} - one AI", "=" * 90,
                      "SYSTEM PROMPT:", judges.PROMPTS[dataset]["single"], "", "USER PROMPT:", user, "",
                      "RAW ANSWER:", answer.strip(), "",
                      f"-> choice: {judges.parse_choice(answer)}   |   higher expected value = {case['ev_reference']}", ""]
        with open(os.path.join(folder, f"{slot}_example_answers.txt"), "w") as f:
            f.write("\n".join(lines))
        all_cases = [c for d in settings.DATASETS for c in cases[d]]
        hours = len(all_cases) * (judges.answers_per_case(slot, "round1") + judges.answers_per_case(slot, "round2")) \
            * final["seconds_per_answer"] / 3600
        write_progress(f"CHECK     {slot}: {final['seconds_per_answer']:.2f} s per answer -> roughly {hours:.1f} GPU-hours "
                       f"for {final['short']} in rounds 1 and 2 (shared over the parallel jobs)")
        print(f"\nSTEP 2 FINISHED for {slot}: {final['name']} will be used.")
        return
    if slot == settings.MAIN_SLOT:
        write_progress(f"CHECK     STOPPED: the main model ({slot}) did not pass, so no case will run. "
                       "See results/models/ for its answers.")
        print("\nThe main model did not pass the model check: no case will run.")
        sys.exit(1)
    write_progress(f"CHECK     {slot} will NOT be used (no model passed). The study goes on with the other models.")
    print(f"\nNo model passed for {slot}. The study goes on without it.")


if __name__ == "__main__":
    main()
