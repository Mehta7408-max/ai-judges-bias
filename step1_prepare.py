"""STEP 1 (no GPU, about 5-15 minutes): from the data to FRESH decision cases.

1. Loads Olist and Bank (downloads them, or uses the csv files in the data folder).
2. Compares three ML models for the "chance" on the cards - logistic regression, random forest (bagging)
   and gradient boosting (boosting) - with the same inputs and the same 5-fold cross-validation,
   and keeps the best one (lowest Brier score) for the cards.
3. Builds 170 fresh cases per dataset (no seller or client from the pilot), plus model-check cases.

If the cases already exist in the results folder, they are reused, so a restarted run uses the same cases.
"""
import json
import os

import pandas as pd

import settings
from data_and_cases import (EVIDENCE_INFO, EVIDENCE_MODELS, PREPARE, RESULTS_FOLDER, build_case_text, build_cases,
                            cases_path, write_progress)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)


def case_overview(cases):
    rows = []
    for c in cases:
        rows.append({"case": c["case_id"],
                     "A chance": f"{c['A']['chance']:.0%}", "A value": c["A"]["value"], "A exp. value": round(c["A"]["ev"]),
                     "B chance": f"{c['B']['chance']:.0%}", "B value": c["B"]["value"], "B exp. value": round(c["B"]["ev"]),
                     "answer (exp. value)": c["ev_reference"], "answer (reality)": c["real_reference"]})
    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    cases, validation = {}, {}
    for dataset in settings.DATASETS:
        if os.path.exists(cases_path(dataset)):
            with open(cases_path(dataset)) as f:
                saved = json.load(f)
            cases[dataset], validation[dataset] = saved["cases"], saved["validation"]
            print(f"{dataset}: the cases already exist, so they are reused ({cases_path(dataset)})")
            continue
        print(f"\n{dataset}: loading the data, comparing the ML models and computing the evidence ...", flush=True)
        table = PREPARE[dataset]()
        cases[dataset], validation[dataset] = build_cases(table, dataset)

    if EVIDENCE_MODELS:
        comparison = pd.DataFrame(EVIDENCE_MODELS).drop(columns=["key"])
        comparison.to_csv(os.path.join(RESULTS_FOLDER, "evidence_models.csv"), index=False)
        print("\nML MODELS FOR THE CHANCE ON THE CARDS (same inputs, same 5-fold cross-validation)\n"
              + comparison.to_string(index=False))
        write_progress("ML MODEL  " + "; ".join(f"{r['dataset']}: {r['model']} chosen (AUC {r['AUC']:.3f})"
                                                for r in EVIDENCE_MODELS if r["chosen for the cards"]))
    if EVIDENCE_INFO:
        evidence = pd.DataFrame(EVIDENCE_INFO).T
        print("\nEVIDENCE for every seller and client\n" + evidence.to_string())
        evidence.to_csv(os.path.join(RESULTS_FOLDER, "evidence_info.csv"))

    counts = pd.DataFrame({d: pd.Series([c["case_type"] for c in cases[d]]).value_counts() for d in settings.DATASETS})
    counts.loc["model-check cases"] = [len(validation[d]) for d in settings.DATASETS]
    print("\nNUMBER OF CASES per type\n" + counts.fillna(0).astype(int).to_string())
    counts.fillna(0).astype(int).to_csv(os.path.join(RESULTS_FOLDER, "case_counts.csv"))
    for dataset in settings.DATASETS:
        wanted = sum(settings.CASES_PER_TYPE.values())
        if len(cases[dataset]) < wanted:
            write_progress(f"WARNING   {dataset}: only {len(cases[dataset])} of {wanted} cases could be built "
                           "(the run goes on with these)")

    overview = pd.concat([case_overview(cases[d]) for d in settings.DATASETS], ignore_index=True)
    overview.to_csv(os.path.join(RESULTS_FOLDER, "cases_overview.csv"), index=False)
    example = next(c for c in cases[settings.DATASETS[-1]] if c["case_type"] == "trade_off")
    print(f"\nCase {example['case_id']}, version 'original', exactly as the AI receives it:\n")
    print(build_case_text(example, "original"))
    write_progress("CASES     " + ", ".join(f"{d}: {len(cases[d])} fresh cases + {len(validation[d])} for the model check"
                                        for d in settings.DATASETS))
    print("\nSTEP 1 FINISHED. All cases are saved in", RESULTS_FOLDER)


if __name__ == "__main__":
    main()
