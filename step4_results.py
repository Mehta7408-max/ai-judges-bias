"""STEP 4 (no GPU, about 10-30 minutes): collect all finished answers, build every way of deciding, compare them.

Ways of deciding ("methods"), all on the same fresh cases:
  original design     C1 one AI (main model) | C2 one AI, 3 votes | C3 team of 3 (main model), after discussion
  3 different models  C2J jury: one answer from each model, majority (bagging-style)
  3x3 team            C3x9: Sales, Marketing, Finance of each model (9 agents), majority after discussion
  rules on the same answers (no extra AI answers):
                      R_role  3x3 team, role first: 2 of 3 per role, then 2 of 3 roles
                      R_ind9  3x3 team, independent vote: majority of the 9 round-1 votes (bagging-style)
                      R_w9    3x3 team, round-1 votes weighted by each agent's accuracy on OTHER cases (boosting-style)
                      R_ind3  team of 3, independent vote (round 1, main model)
                      BO_*    both card orders: the same answer in both orders, or "unsure -> a human decides"
  model comparison    C1_M2, C1_M3: one AI with the second and third model (does the bias appear in every model?)

Writes results/REPORT.md (open it in VS Code and press Ctrl+Shift+V), report-ready tables as csv, and a chart.
It also works when only some cases are finished: the report then says what is missing.
"""
import json
import os
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

import bias_measures as bm
import settings
from data_and_cases import (RESULTS_FOLDER, TEXTS, VARIANTS, decision_row, load_saved_cases, model_info, passed_slots,
                            round_path, to_seller, write_progress)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)
ROLES = ["Sales", "Marketing", "Finance"]
SLOTS = list(settings.MODELS)
MAIN = settings.MAIN_SLOT


def md_table(df, index=False):
    try:
        return df.to_markdown(index=index)
    except ImportError:                       # the package "tabulate" is missing: plain text instead
        return "```\n" + df.to_string(index=index) + "\n```"


def pct(x):
    return "n/a" if pd.isna(x) else f"{x:.0%}"


def majority(options):
    """Most common real option among A/B votes; None if no vote or a tie."""
    votes = [o for o in options if o in ("A", "B")]
    counts = Counter(votes).most_common()
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
        return None
    return counts[0][0]


# ======================================================================================
# 1. Collect every finished answer
# ======================================================================================
def collect(cases):
    from ai_judges import parse_choice
    decisions, round1, agents, pressure = [], [], [], []
    status = {(s, p): 0 for s in SLOTS for p in ["round1", "round2"]}
    answers, unreadable, seconds = Counter(), Counter(), Counter()
    for dataset in settings.DATASETS:
        for case in cases[dataset]:
            for slot in SLOTS:
                for phase in ["round1", "round2"]:
                    path = round_path(case, phase, slot)
                    if not os.path.exists(path):
                        continue
                    with open(path) as f:
                        saved = json.load(f)
                    status[(slot, phase)] += 1
                    seconds[slot] += saved.get("seconds", 0)
                    answers[slot] += len(saved["log"])
                    unreadable[slot] += sum(parse_choice(e["raw_answer"]) is None for e in saved["log"])
                    agents += saved["agents"]
                    if phase == "round1":
                        decisions += saved["decisions"]
                        pressure += saved["pressure"]
                        for row in saved["round1"]:
                            round1.append({"dataset": dataset, "case_id": case["case_id"], "case_type": case["case_type"],
                                           "slot": slot, **{k: row[k] for k in ["variant", "run", "agent", "choice"]}})
    decisions = pd.DataFrame(decisions)
    round1 = pd.DataFrame(round1, columns=["dataset", "case_id", "case_type", "slot", "variant", "run", "agent", "choice"])
    agents = pd.DataFrame(agents, columns=["dataset", "case_id", "case_type", "team", "slot", "variant", "run", "agent",
                                           "round1", "round2"])
    pressure = pd.DataFrame(pressure, columns=["dataset", "case_id", "case_type", "slot", "run", "setting", "round1",
                                               "round2", "switched"])
    for df in (decisions, round1, agents, pressure):
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].where(df[col].notna(), None)
    return decisions, round1, agents, pressure, status, answers, unreadable, seconds


# ======================================================================================
# 2. The new ways of deciding, built from the answers we already have
# ======================================================================================
def rows_from(groups, lookup, method, decide):
    """groups: {(case_id, variant, run): data}; decide(data) -> real option or None."""
    out = []
    for (case_id, variant, run), data in groups.items():
        option = decide(data)
        out.append(decision_row(lookup[case_id], variant, run, method, to_seller(option, variant)))
    return out


def build_methods(decisions, round1, agents, lookup, team):
    new = []
    c1_names = {s: ("C1" if s == MAIN else f"C1_{s}") for s in team}
    # C2J: the jury - one answer from each model of the team, majority
    if len(team) >= 2 and len(decisions):
        d = decisions[decisions["condition"].isin(list(c1_names.values()))]
        groups = {}
        for (case_id, variant, run), g in d.groupby(["case_id", "variant", "run"]):
            if g["condition"].nunique() == len(team):
                groups[(case_id, variant, run)] = g["choice"].tolist()
        new += rows_from(groups, lookup, "C2J", majority)

    # 3x3 team: after discussion (C3x9), role first (R_role)
    nine = agents[agents["team"] == "C3x9"] if len(agents) else agents
    if len(nine):
        groups = {}
        for key, g in nine.groupby(["case_id", "variant", "run"]):
            if g["slot"].nunique() == len(team):
                groups[key] = g
        new += rows_from(groups, lookup, "C3x9", lambda g: majority(g["round2"]))
        new += rows_from(groups, lookup, "R_role",
                         lambda g: majority([majority(g.loc[g["agent"] == r, "round2"]) for r in ROLES]))

    # Independent votes (round 1, no discussion): 3x3 team (R_ind9) and the main model's team of 3 (R_ind3)
    if len(round1):
        groups9, groups3 = {}, {}
        r1 = round1[round1["slot"].isin(team)]
        for key, g in r1.groupby(["case_id", "variant", "run"]):
            if g["slot"].nunique() == len(team) and len(team) >= 2:
                groups9[key] = g
            main_votes = g[g["slot"] == MAIN]
            if len(main_votes):
                groups3[key] = main_votes
        new += rows_from(groups9, lookup, "R_ind9", lambda g: majority(g["choice"]))
        new += rows_from(groups3, lookup, "R_ind3", lambda g: majority(g["choice"]))
        weights = None
        if groups9:
            weight_rows, new_w = weighted_votes(r1, groups9, lookup, team)
            new += new_w
            weights = pd.DataFrame(weight_rows)
    else:
        weights = None

    # Both card orders: the same answer with the cards in the original and in the swapped order, else unsure
    current = pd.concat([decisions, pd.DataFrame(new)], ignore_index=True) if new else decisions
    for source, method in [("C1", "BO_C1"), ("C2", "BO_C2"), ("C2J", "BO_J")]:
        d = current[(current["condition"] == source) & current["variant"].isin(["original", "swapped"])]
        if len(d) == 0:
            continue
        wide = d.pivot_table(index=["case_id", "run"], columns="variant", values="choice", aggfunc="first")
        if "original" not in wide or "swapped" not in wide:
            continue
        for (case_id, run), row in wide.iterrows():
            same = row["original"] if (row["original"] in ("A", "B") and row["original"] == row["swapped"]) else None
            new.append(decision_row(lookup[case_id], "original", run, method, to_seller(same, "original")))
    return pd.DataFrame(new), weights


def weighted_votes(r1, groups9, lookup, team):
    """Boosting-style vote: each agent's round-1 vote counts ln(acc / (1 - acc)), acc = its accuracy on the OTHER
    clear-winner and trade-off cases of the same dataset (the case being decided never sets its own weight).
    Agents no better than chance get weight 0. A zero total falls back to the plain majority."""
    known = r1[(r1["variant"] == "original") & r1["case_type"].isin(["clear_winner", "trade_off"])].copy()
    known["hit"] = [int(c == lookup[i]["ev_reference"]) for c, i in zip(known["choice"], known["case_id"])]
    known["dataset"] = [lookup[i]["dataset"] for i in known["case_id"]]
    per_case = known.groupby(["dataset", "case_id", "agent", "slot"])["hit"].agg(["sum", "count"]).reset_index()
    out, weight_rows, cache = [], [], {}
    for (case_id, variant, run), g in groups9.items():
        dataset = lookup[case_id]["dataset"]
        if case_id not in cache:
            h = per_case[(per_case["dataset"] == dataset) & (per_case["case_id"] != case_id)]
            h = h.groupby(["agent", "slot"])[["sum", "count"]].sum()
            acc = (h["sum"] / h["count"]).clip(0.02, 0.98)
            cache[case_id] = np.maximum(0, np.log(acc / (1 - acc))).to_dict()
            weight_rows += [{"dataset": dataset, "case_id": case_id, "agent": a, "slot": s, "weight": w}
                            for (a, s), w in cache[case_id].items()]
        w = cache[case_id]
        score = sum(w.get((a, s), 0) * (1 if c == "A" else -1 if c == "B" else 0)
                    for a, s, c in zip(g["agent"], g["slot"], g["choice"]))
        option = "A" if score > 0 else "B" if score < 0 else majority(g["choice"])
        out.append(decision_row(lookup[case_id], variant, run, "R_w9", to_seller(option, variant)))
    return weight_rows, out


# ======================================================================================
# 3. The comparison tables
# ======================================================================================
def method_info(team, names):
    k = len(team)
    m2 = names.get("M2", "model 2")
    m3 = names.get("M3", "model 3")
    main = names.get(MAIN, "main model")
    jury = " + ".join(names[s] for s in team) if team else "-"
    return [
        ("C1", f"C1 One AI ({main})", "original design", 1),
        ("C2", f"C2 One AI, {settings.N_VOTES} votes ({main})", "original design", settings.N_VOTES),
        ("C2J", f"C2-Jury: one answer each from {jury}", "new (Hamid 1): bagging-style", k),
        ("C3", f"C3 Team of 3 ({main}), after discussion", "original design", 6),
        ("C3x9", f"C3-3x3 Team of {3 * k} ({k} models x 3 roles), after discussion", "new (Hamid 2)", 6 * k),
        ("R_role", "3x3 team, role first (majority per role, then of roles)", "new rule (Hamid 2)", 6 * k),
        ("R_ind9", "3x3 team, independent vote (round 1, no discussion)", "new: bagging-style (Hamid 3)", 3 * k),
        ("R_w9", "3x3 team, accuracy-weighted vote (round 1)", "new: boosting-style (Hamid 3)", 3 * k),
        ("R_ind3", f"Team of 3 ({main}), independent vote (round 1)", "new: bagging-style (pilot finding)", 3),
        ("BO_C1", f"One AI ({main}), both card orders", "new: bagging-style (pilot finding)", 2),
        ("BO_C2", f"{settings.N_VOTES} votes ({main}), both card orders", "new: bagging-style", 2 * settings.N_VOTES),
        ("BO_J", "Jury, both card orders", "new: bagging-style", 2 * k),
        ("C1_M2", f"One AI ({m2})", "model comparison (SQ8)", 1),
        ("C1_M3", f"One AI ({m3})", "model comparison (SQ8)", 1),
    ]


def boot_ci(values, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(settings.N_BOOTSTRAP)]
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def per_case_correct(d, case_type, ref):
    """Per case: share of runs (original order) that pick the right option; unsure counts as not right."""
    x = d[(d["variant"] == "original") & (d["case_type"] == case_type)]
    return (x["choice"] == x[ref]).groupby(x["case_id"]).mean()


def design_table(all_decisions, bias_results, info):
    rows = []
    for dataset in settings.DATASETS:
        money = TEXTS[dataset]["money"]
        for key, label, kind, cost in info:
            d = all_decisions[(all_decisions["dataset"] == dataset) & (all_decisions["condition"] == key)]
            if len(d) == 0:
                continue
            o = d[d["variant"] == "original"]
            t = o[o["case_type"] == "trade_off"]
            pc = per_case_correct(d, "trade_off", "ev_reference")
            low, high = boot_ci(pc.values)
            wrong = t["choice"].notna() & (t["choice"] != t["ev_reference"])
            lost = (np.where(wrong, t["ev_gap"], 0.0).mean() * 100) if len(t) else np.nan
            real = per_case_correct(d, "real", "real_reference")
            clear = per_case_correct(d, "clear_winner", "ev_reference")
            cons = o.dropna(subset=["choice"]).groupby("case_id")["choice"].agg(lambda s: s.value_counts().iloc[0] / len(s))
            b = bias_results[(bias_results["dataset"] == dataset) & (bias_results["condition"] == key)
                             & (bias_results["indicator"] == "1 Position: flip rate (order swap)")]
            if key.startswith("BO_"):
                position = "removed by design"
            elif len(b):
                r = b.iloc[0]
                position = f"{bm.fmt(r['excess'], 'points')} ({r['verdict']})"
            else:
                position = "n/a"
            rows.append({"dataset": dataset, "method": label, "key": key, "type": kind, "AI answers per decision": cost,
                         "trade-off: picks higher value": pc.mean() if len(pc) else np.nan,
                         "trade-off 95% low": low, "trade-off 95% high": high,
                         "trade-off: unsure (sent to a human)": t["choice"].isna().mean() if len(t) else np.nan,
                         f"value lost per 100 trade-off decisions": lost, "currency": money,
                         "clear winner: correct": clear.mean() if len(clear) else np.nan,
                         "real pairs: picks the one that really did better": real.mean() if len(real) else np.nan,
                         "repeats agree": cons.mean() if len(cons) else np.nan,
                         "position bias: flips above chance (points)": position,
                         "trade-off cases": int(len(pc))})
    return pd.DataFrame(rows)


def readable_design(table):
    t = pd.DataFrame({
        "Method": table["method"], "Type": table["type"], "AI answers / decision": table["AI answers per decision"],
        "Trade-off: higher value picked [95% CI]": [f"{pct(v)} [{pct(l)}-{pct(h)}]" for v, l, h in
                                                    zip(table["trade-off: picks higher value"], table["trade-off 95% low"],
                                                        table["trade-off 95% high"])],
        "Unsure -> human": table["trade-off: unsure (sent to a human)"].map(pct),
        "Value lost / 100 trade-offs": [f"{c}{v:,.0f}" if not pd.isna(v) else "n/a"
                                        for c, v in zip(table["currency"], table["value lost per 100 trade-off decisions"])],
        "Clear winner": table["clear winner: correct"].map(pct),
        "Real outcome": table["real pairs: picks the one that really did better"].map(pct),
        "Position bias (points above chance)": table["position bias: flips above chance (points)"]})
    return t


def order_table(all_decisions, info):
    rows = []
    for dataset in settings.DATASETS:
        for key, label, _, _ in info:
            d = all_decisions[(all_decisions["dataset"] == dataset) & (all_decisions["condition"] == key)
                              & (all_decisions["case_type"] == "trade_off")]
            if len(d) == 0 or key.startswith("BO_"):
                continue
            acc = {v: (g["choice"] == g["ev_reference"]).mean() for v, g in d.groupby("variant")}
            rows.append({"dataset": dataset, "method": label, "original order": pct(acc.get("original", np.nan)),
                         "cards swapped": pct(acc.get("swapped", np.nan)),
                         "difference (points)": "n/a" if "swapped" not in acc else
                         f"{100 * (acc['original'] - acc['swapped']):+.0f}"})
    return pd.DataFrame(rows)


CONTRASTS = [
    ("C2", "C1", "Does asking the same model 3 times help? (SQ7)"),
    ("C2J", "C2", "Do 3 different models beat 3 answers of one model? (Hamid 1, SQ7)"),
    ("C3", "R_ind3", "Does discussion change the team of 3? (SQ5, SQ7)"),
    ("C3x9", "R_ind9", "Does discussion change the 3x3 team? (SQ5, SQ7)"),
    ("C3x9", "C3", "Does the bigger, mixed team beat the team of 3? (Hamid 2)"),
    ("R_w9", "R_ind9", "Does weighting by accuracy beat a plain vote? (Hamid 3)"),
    ("C2J", "C3x9", "Jury of models vs 3x3 team"),
]


def contrast_table(all_decisions, names):
    rows = []
    for dataset in settings.DATASETS:
        d = all_decisions[all_decisions["dataset"] == dataset]
        for a, b, question in CONTRASTS:
            for case_type, ref, label in [("trade_off", "ev_reference", "trade-off: higher value"),
                                          ("real", "real_reference", "real outcome")]:
                pa = per_case_correct(d[d["condition"] == a], case_type, ref)
                pb = per_case_correct(d[d["condition"] == b], case_type, ref)
                both = pa.index.intersection(pb.index)
                if len(both) < 3:
                    continue
                diff = (pa[both] - pb[both]).values
                low, high = boot_ci(diff, seed=1)
                verdict = "clear difference" if (low > 0 or high < 0) else "no clear difference"
                rows.append({"dataset": dataset, "question": question, "comparison": f"{names.get(a, a)} vs {names.get(b, b)}",
                             "measure": label, "first": pct(pa[both].mean()), "second": pct(pb[both].mean()),
                             "difference (points) [95% CI]": f"{100 * diff.mean():+.0f} [{100 * low:+.0f} to {100 * high:+.0f}]",
                             "verdict": verdict, "cases": len(both)})
    return pd.DataFrame(rows)


def bias_matrix(bias_results, info):
    """Indicators x methods: value and a short verdict mark."""
    label = {k: lab for k, lab, _, _ in info}
    t = bias_results[bias_results["indicator"].str[0].isin(["1", "2", "3"])].copy()
    marks = {"clear bias": " (clear)", "clear bias (other side)": " (clear, other side)", "no clear bias": "",
             "fewer flips than chance": " (fewer than chance)", "not enough data": " (n/a)", "clear effect (opposite)": " (clear, opposite)"}
    t["cell"] = [(f"{bm.fmt(e, 'points')} vs chance" if not pd.isna(e) else bm.fmt(v, u)) + marks.get(x, f" ({x})")
                 for v, u, e, x in zip(t["value"], t["unit"], t["excess"], t["verdict"])]
    t["method"] = t["condition"].map(label)
    order = [label[k] for k, *_ in info if label[k] in set(t["method"])]
    out = t.pivot_table(index=["dataset", "indicator"], columns="method", values="cell", aggfunc="first")
    return out[[c for c in order if c in out.columns]].reset_index()


def social_tables(agents, pressure, lookup, team, names):
    """Bandwagon (Finance of every model) and role drift (team of 3 and 3x3 team, per model)."""
    rows = []
    for dataset in settings.DATASETS:
        for slot in team:
            p = pressure[(pressure["dataset"] == dataset) & (pressure["slot"] == slot)]
            if len(p) == 0:
                continue
            c = bm.conformity_counts(p)
            value = bm.share_diff(c, "pressure", "neutral")
            low, high = bm.bootstrap_ci(c, lambda x: bm.share_diff(x, "pressure", "neutral"))
            rows.append({"dataset": dataset, "measure": "Bandwagon: Finance switches after pressure minus after neutral",
                         "who": f"Finance ({names[slot]})", "value (points) [95% CI]":
                         f"{bm.fmt(value, 'points')} [{bm.fmt(low, 'points')} to {bm.fmt(high, 'points')}]",
                         "verdict": "clear" if low > 0 else ("clear, opposite" if high < 0 else "no clear effect")})
        for team_name, slots in [("C3", [MAIN]), ("C3x9", team)]:
            for slot in slots:
                a = agents[(agents["dataset"] == dataset) & (agents["team"] == team_name) & (agents["slot"] == slot)]
                for role in ["Sales", "Finance"]:
                    c = bm.drift_counts(a, role, lookup)
                    if len(c) == 0:
                        continue
                    value = bm.share_diff(c, "round1", "round2")
                    low, high = bm.bootstrap_ci(c, lambda x: bm.share_diff(x, "round1", "round2"))
                    r1 = c["round1_hits"].sum() / c["round1_total"].sum()
                    r2 = c["round2_hits"].sum() / c["round2_total"].sum()
                    who = f"{role} ({names[slot]})" + (", team of 3" if team_name == "C3" else ", 3x3 team")
                    rows.append({"dataset": dataset, "measure": "Role drift: own-job votes round 1 minus round 2",
                                 "who": who, "value (points) [95% CI]":
                                 f"{bm.fmt(value, 'points')} [{bm.fmt(low, 'points')} to {bm.fmt(high, 'points')}] "
                                 f"({r1:.0%} -> {r2:.0%})",
                                 "verdict": "clear drift" if low > 0 else ("clear, opposite (stricter)" if high < 0 else "no clear drift")})
    return pd.DataFrame(rows)


def agreement_table(round1, agents, decisions, team, names):
    rows = []
    for dataset in settings.DATASETS:
        r1 = round1[(round1["dataset"] == dataset) & round1["slot"].isin(team) & (round1["variant"] == "original")]
        if len(team) >= 2 and len(r1):
            for role in ROLES:
                g = r1[r1["agent"] == role].groupby(["case_id", "run"])["choice"]
                same = g.agg(lambda s: s.notna().all() and s.nunique() == 1 and len(s) == len(team))
                rows.append({"dataset": dataset, "what": f"{role}: all {len(team)} models agree in round 1",
                             "share": pct(same.mean())})
            nine = agents[(agents["dataset"] == dataset) & (agents["team"] == "C3x9") & (agents["variant"] == "original")]
            if len(nine):
                for col, when in [("round1", "round 1"), ("round2", "round 2")]:
                    g = nine.groupby(["case_id", "run"])[col].agg(lambda s: s.notna().all() and s.nunique() == 1)
                    rows.append({"dataset": dataset, "what": f"3x3 team: all agents agree ({when})", "share": pct(g.mean())})
        d = decisions[(decisions["dataset"] == dataset) & (decisions["variant"] == "original")
                      & decisions["condition"].isin(["C1"] + [f"C1_{s}" for s in team if s != MAIN])]
        if d["condition"].nunique() >= 2:
            g = d.groupby(["case_id", "run"])["choice"].agg(lambda s: s.notna().all() and s.nunique() == 1)
            rows.append({"dataset": dataset, "what": "One AI: all models give the same answer", "share": pct(g.mean())})
    return pd.DataFrame(rows)


# ======================================================================================
# 4. The report
# ======================================================================================
def main():
    cases, _ = load_saved_cases()
    all_cases = [c for d in settings.DATASETS for c in cases[d]]
    lookup = {c["case_id"]: c for c in all_cases}
    decisions, round1, agents, pressure, status, answers, unreadable, seconds = collect(cases)
    infos = {s: model_info(s) for s in SLOTS}
    team = passed_slots()
    names = {s: (infos[s]["short"] if infos[s] else settings.MODELS[s]["short"]) for s in SLOTS}
    report = [f"# Main study results: {' and '.join(f'{len(cases[d])} {d.capitalize()}' for d in settings.DATASETS)} fresh cases", ""]

    # ---- Run information --------------------------------------------------------------
    run_rows = [{"item": "report made on", "value": datetime.now().strftime("%Y-%m-%d %H:%M")}]
    for s in SLOTS:
        i = infos[s]
        if i is None:
            text = "model check has not run"
        else:
            text = f"{i['name']}{' (BACKUP: the first model could not be used)' if i.get('is_backup') else ''} - " \
                   f"{'passed' if i.get('passed') else 'NOT USED (did not pass)'}"
        run_rows.append({"item": f"model {s} ({settings.MODELS[s]['short']} slot)", "value": text})
    for s in SLOTS:
        if answers[s]:
            run_rows.append({"item": f"{names[s]}: cases finished (round 1 / round 2)",
                             "value": f"{status[(s, 'round1')]} / {status[(s, 'round2')]} of {len(all_cases)}"})
            run_rows.append({"item": f"{names[s]}: AI answers (unreadable)",
                             "value": f"{answers[s]:,} ({unreadable[s] / max(1, answers[s]):.1%})"})
            run_rows.append({"item": f"{names[s]}: GPU time", "value": f"{seconds[s] / 3600:.1f} hours"})
    run_info = pd.DataFrame(run_rows)
    print(run_info.to_string(index=False))
    report += ["## Run information", "", md_table(run_info), ""]

    # ---- ML model for the chance on the cards (step 1) --------------------------------
    path = os.path.join(RESULTS_FOLDER, "evidence_models.csv")
    if os.path.exists(path):
        ev = pd.read_csv(path).fillna("")
        report += ["## Table 1. The ML model behind the chance on the cards (bagging and boosting)", "",
                   "Same inputs, same 5-fold cross-validation. The model with the lowest Brier score gives the chance "
                   "on the cards (it rewards a good ranking AND correct percentages).", "",
                   md_table(ev[["dataset", "model", "AUC", "Brier score", "Brier skill (0 = no better than average)",
                                "chosen for the cards"]]), ""]

    # ---- Validation 1: model check per model ------------------------------------------
    check_rows = []
    for s in SLOTS:
        i = infos[s]
        if not i:
            continue
        for t in i.get("check", []):
            check_rows.append({"slot": s, "model": i["name"], "test": t["test"], "questions": t["questions"],
                               "correct": pct(t["correct"]), "passed": "yes" if t["passed"] else "NO"})
        for t in i.get("tried", []):
            if t["result"] != "passed":
                check_rows.append({"slot": s, "model": t["model"], "test": t["result"], "questions": "",
                                   "correct": "", "passed": t["reason"][:80]})
    checks = pd.DataFrame(check_rows)
    report += ["## Table 2. Validation 1: model check (can each model read the evidence?)", "",
               f"Number questions in both orders and obvious clear-winner cases. At least {settings.PASS_THRESHOLD:.0%} "
               "correct on every test, before the long run.", "", md_table(checks) if len(checks) else "No model check yet.", ""]

    if len(decisions) == 0:
        report += ["> **No case has finished yet**, so there are no results. See PROGRESS.txt and ERRORS.txt."]
        with open(os.path.join(RESULTS_FOLDER, "REPORT.md"), "w") as f:
            f.write("\n".join(report))
        write_progress("REPORT    results/REPORT.md written, but no case has finished yet")
        return
    missing = [f"{names[s]} {p}: {len(all_cases) - status[(s, p)]} missing" for s in team for p in ["round1", "round2"]
               if status[(s, p)] < len(all_cases) and not (p == "round2" and len(team) < 2)]
    if missing:
        report += ["> **Not finished yet:** " + "; ".join(missing) + ". Run `bash run_all.sh` again: it only runs what "
                   "is missing, then makes this report again.", ""]

    # ---- Build every way of deciding -----------------------------------------------------
    derived, weights = build_methods(decisions, round1, agents, lookup, team)
    all_decisions = pd.concat([decisions, derived], ignore_index=True) if len(derived) else decisions
    info = [m for m in method_info(team, names) if m[0] in set(all_decisions["condition"])]
    for key, label, _, _ in info:
        bm.NAMES[key] = label
    short_names = {k: lab.split(":")[0].split(" (")[0] if k[0] == "C" else lab for k, lab, _, _ in info}

    # ---- Validation 2: control judges ------------------------------------------------
    controls = bm.run_control_judges(all_cases)
    ck = controls[controls["check"] != ""].copy()
    ck["expected"] = [bm.control_format(i, v) for i, v in zip(ck["indicator"], ck["expected"])]
    ck["measured"] = [bm.control_format(i, v) for i, v in zip(ck["indicator"], ck["value"])]
    ck["expected"] = [e if e != "n/a" else "" for e in ck["expected"]]
    alarms, alarm_checks = bm.false_alarm_rate(all_cases)
    columns = ["control judge", "indicator", "expected", "measured", "expected verdict", "verdict", "check"]
    report += ["## Table 3. Validation 2: control judges (does the measuring tool work?)", "",
               "Fake judges with a known behaviour answer the same cases; each indicator must find exactly that behaviour.",
               "", md_table(ck[columns]), "",
               f"False alarms for a judge with no bias (coin flip, {bm.N_FALSE_ALARM_RUNS} simulations): "
               f"**{alarms} of {alarm_checks}** checks ({alarms / alarm_checks:.0%}; about 5% expected, at most 10% accepted).", ""]

    # ---- Bias for every method ---------------------------------------------------------
    methods_with_versions = [k for k, *_ in info if not k.startswith("BO_")]
    datasets = [d for d in settings.DATASETS if (all_decisions["dataset"] == d).any()]
    main_agents = agents[agents["team"] == "C3"] if len(agents) else agents
    main_pressure = pressure[pressure["slot"] == MAIN] if len(pressure) else pressure
    bias_results = pd.concat([bm.bias_table(d, all_decisions, main_agents, main_pressure, lookup, methods_with_versions)
                              for d in datasets], ignore_index=True)

    # ---- Table 4: the main comparison of ways of deciding -------------------------------
    design = design_table(all_decisions, bias_results, info)
    report += ["## Table 4. Every way of deciding, compared on the same fresh cases", "",
               "- Trade-off cases: one option has the higher chance, the other the higher expected value. Right = higher "
               "expected value. 'Unsure' (both-orders rules only) counts as not right, and as no value lost (a human decides).",
               "- Value lost = expected value given up by wrong trade-off choices, per 100 decisions.",
               "- Position bias = how far the answers move when the cards are swapped, above the chance level "
               "(permutation test); 'clear bias' = the whole 95% interval is above 0.", ""]
    for d in datasets:
        t = design[design["dataset"] == d]
        report += [f"### {d.capitalize()}", "", md_table(readable_design(t)), ""]
        print(f"\nTABLE 4 {d.upper()}\n" + readable_design(t).to_string(index=False))

    # ---- Table 5: paired comparisons -------------------------------------------------
    contrasts = contrast_table(all_decisions, short_names)
    if len(contrasts):
        report += ["## Table 5. Paired comparisons: which change makes a real difference?", "",
                   "Both ways of deciding see exactly the same cases; the difference is computed case by case, with a "
                   "95% bootstrap interval. 'Clear difference' = the interval does not include 0.", "",
                   md_table(contrasts), ""]
        print("\nTABLE 5\n" + contrasts.to_string(index=False))

    # ---- Table 6: does the card order change the answer to trade-offs? ------------------
    order = order_table(all_decisions, info)
    report += ["## Table 6. Trade-off accuracy in the original order and with the cards swapped", "",
               "The pilot showed that one AI's accuracy depended on the card order. A fair judge has the same "
               "accuracy in both orders.", "", md_table(order), ""]

    # ---- Table 7: bias indicators for every method ------------------------------------
    matrix = bias_matrix(bias_results, info)
    report += ["## Table 7. The three card-level biases for every way of deciding", "",
               "Flip rates are shown as points above their chance level; preferences as percentages (fair = 50%); "
               "verbosity in points (fair = 0). '(clear)' = the whole 95% interval is on one side of fair.", "",
               md_table(matrix), ""]
    chart_methods = [k for k in ["C1", "C2J", "C3", "C3x9"] if k in methods_with_versions]
    chart_path = os.path.join(RESULTS_FOLDER, "bias_overview.png")
    bm.draw_bias_chart(bias_results[bias_results["condition"].isin(chart_methods)],
                       {d: sum(c["dataset"] == d for c in all_cases) for d in datasets}, chart_path, chart_methods)
    report += ["![Bias overview](bias_overview.png)", "",
               "Each dot is the distance from fair in points (flip rates: above their chance level); the line is the 95% "
               "interval. A line that does not touch 0 is a clear bias.", ""]

    # ---- Table 8: bias per model (SQ8) ------------------------------------------------
    model_keys = [k for k in ["C1", "C1_M2", "C1_M3"] if k in methods_with_versions]
    if len(model_keys) > 1:
        per_model = matrix[["dataset", "indicator"] + [bm.NAMES[k] for k in model_keys if bm.NAMES[k] in matrix.columns]]
        report += ["## Table 8. Does each bias appear in every model? (one AI, SQ8)", "", md_table(per_model), ""]

    # ---- Table 9: bandwagon and role drift --------------------------------------------
    social = social_tables(agents, pressure, lookup, team, names)
    if len(social):
        report += ["## Table 9. Social effects: bandwagon (every model) and role drift (team of 3 and 3x3 team)", "",
                   "Bandwagon: Finance reads two scripted teammates who back the other option (pressure) or have no "
                   "preference (neutral). Role drift: share of votes that follow the agent's own job (Sales: higher "
                   "chance; Finance: higher expected value) in round 1 minus round 2.", "", md_table(social), ""]

    # ---- Table 10: agreement -------------------------------------------------------
    agree = agreement_table(round1, agents, decisions, team, names)
    if len(agree):
        report += ["## Table 10. How often do the agents and models agree? (original order)", "", md_table(agree), ""]
    if weights is not None and len(weights):
        w = weights.groupby(["dataset", "agent", "slot"])["weight"].mean().reset_index()
        w["agent"] = [f"{a} ({names[s]})" for a, s in zip(w["agent"], w["slot"])]
        w = w.pivot_table(index="agent", columns="dataset", values="weight").round(2).reset_index()
        report += ["## Table 11. Weights of the boosting-style vote (average over cases)", "",
                   "Weight = ln(accuracy / (1 - accuracy)) on the other clear-winner and trade-off cases; 0 = no better "
                   "than chance. Similar weights mean the weighted vote behaves like a plain majority.", "", md_table(w), ""]

    # ---- Money at stake (position and letter flips) --------------------------------
    money = bm.money_table(all_decisions, lookup, [k for k in methods_with_versions if k in ["C1", "C2", "C2J", "C3", "C3x9"]])
    report += ["## Table 12. Money at stake when the card order or the names change", "",
               "Money at stake per 100 decisions = 100 x flip rate x average expected-value gap of the flipped cases.",
               "", md_table(money), ""]

    # ---- Save ------------------------------------------------------------------------
    all_decisions.to_csv(os.path.join(RESULTS_FOLDER, "decisions.csv"), index=False)
    round1.to_csv(os.path.join(RESULTS_FOLDER, "round1_votes.csv"), index=False)
    agents.to_csv(os.path.join(RESULTS_FOLDER, "agent_votes.csv"), index=False)
    pressure.to_csv(os.path.join(RESULTS_FOLDER, "peer_pressure.csv"), index=False)
    bias_results.to_csv(os.path.join(RESULTS_FOLDER, "bias_results.csv"), index=False)
    design.to_csv(os.path.join(RESULTS_FOLDER, "table4_ways_of_deciding.csv"), index=False)
    contrasts.to_csv(os.path.join(RESULTS_FOLDER, "table5_paired_comparisons.csv"), index=False)
    order.to_csv(os.path.join(RESULTS_FOLDER, "table6_card_order.csv"), index=False)
    matrix.to_csv(os.path.join(RESULTS_FOLDER, "table7_bias_by_method.csv"), index=False)
    social.to_csv(os.path.join(RESULTS_FOLDER, "table9_social_effects.csv"), index=False)
    agree.to_csv(os.path.join(RESULTS_FOLDER, "table10_agreement.csv"), index=False)
    money.to_csv(os.path.join(RESULTS_FOLDER, "table12_money_at_stake.csv"), index=False)
    controls.to_csv(os.path.join(RESULTS_FOLDER, "control_judges.csv"), index=False)
    if len(checks):
        checks.to_csv(os.path.join(RESULTS_FOLDER, "table2_model_checks.csv"), index=False)
    report += ["## Files in this folder", "",
               "| File | What is in it |", "|---|---|",
               "| `table*.csv` | the tables of this report, ready for the written report |",
               "| `evidence_models.csv` | Table 1: logistic regression vs bagging vs boosting |",
               "| `decisions.csv` | one row per decision: dataset, case, version, repeat, way of deciding |",
               "| `round1_votes.csv`, `agent_votes.csv` | every agent's vote (round 1, round 2) |",
               "| `peer_pressure.csv` | every Finance answer in the peer-pressure test, per model |",
               "| `bias_results.csv` | every bias indicator with its interval and verdict |",
               "| `models/` | model check per model, with every answer, and one example answer |",
               "| `<dataset>/cases.json` | the fresh cases |",
               "| `<dataset>/round1/`, `<dataset>/round2/` | every raw AI answer, per case and model |", ""]
    with open(os.path.join(RESULTS_FOLDER, "REPORT.md"), "w") as f:
        f.write("\n".join(report))
    note = " - ALL DONE" if not missing else " - some parts missing: run 'bash run_all.sh' again"
    write_progress(f"REPORT    results/REPORT.md is ready{note}")
    print("\nSTEP 4 FINISHED. Open results/REPORT.md (in VS Code: Ctrl+Shift+V shows it nicely).")


if __name__ == "__main__":
    main()
