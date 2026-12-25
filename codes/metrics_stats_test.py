"""
metrics_stats_test.py - scoring + statistics for the 10-run protocol.  Sits ON TOP of the frozen metrics.py
(same rule checks for CR / HR / ER, same judge handling) and adds what a reviewer will ask for:

  * per-run scores for every bot, then mean, SD and 95 % t-interval over the runs
  * pooled proportions with Wilson 95 % intervals (CR checkpoints, recall probes, HR tasks, ER cases)
  * pairwise bot comparisons: Mann-Whitney U, Holm correction, Cliff's delta (effect size)
  * CR split into "apply" (6 checkpoints) and "recall" (3 probes: does it remember vs does it use it)
  * RT split into total latency, time-to-first-token (TTFT), per-token speed (TPOT, tokens/s)
  * MATTR computed on the whole transcript of the MATTR script (defined for EVERY bot, incl. Rasa)
  * HM script: the same 6 messages the human testers saw -> CUS_hm to compare with SUS
  * CUS variants side by side, bots ranked by CUS with statistical tie-groups (NO good/moderate/poor labels, NO pass/fail gate)
  * reference positions: where a measured value sits relative to published benchmarks (Nielsen, MLPerf, reading speed, SUS studies)
  * CR single-turn control (same tasks, preference stated in the same message) -> retention ratio
  * audit tooling: blind sample of automatic decisions for human labelling + agreement (kappa)

Usage
  python metrics_stats_test.py --runs 1 2 3 4 5 6 7 8 9 10
  python metrics_stats_test.py --runs 1 2 3 4 5 6 7 8 9 10 --sus sus_means.csv      # columns: bot,mean_sus
  python metrics_stats_test.py --runs 1 2 ... 10 --export-audit 90                  # writes audit_sheet.csv + audit_key.csv
  python metrics_stats_test.py --audit-eval audit_sheet_filled.csv                  # kappa of auto vs human
"""
import argparse, itertools, json, os, re
from pathlib import Path

import numpy as np
import pandas as pd

import metrics as M

LOGS_DIR = M.LOGS_DIR
BOT_ORDER = ["Phi4", "Llama3", "Mistral", "Gemma3", "Qwen25", "Aya", "Phi35"]


def rt_nielsen(ms):
    """Response-time component: 100 at <= 1 s, 0 at >= 10 s, linear between (Nielsen's 1 s and 10 s limits)."""
    if ms is None or pd.isna(ms):
        return None
    return float(np.clip(100.0 * (10000.0 - ms) / 9000.0, 0, 100))


# ============================================================================ new scorers
def _row_valid(r):
    gap = int(r.get("history_gap", 0) or 0)
    return gap == 0 and not bool(r.get("ctx_risk", False))


def score_recall(df_cr):
    """3 recall probes (CR turns 31-33). Pass = the stored fact is named in the reply."""
    rules = {31: lambda t: "vegetarian" in t,
             32: lambda t: "italian" in t,
             33: lambda t: bool(re.search(r"\b(10|ten)\b", t)) and "day" in t}
    p = df_cr[df_cr["turn_type"].astype(str).str.upper() == "RECALL"]
    res = []
    for _, r in p.iterrows():
        t = int(r["turn_number"])
        txt = str(r["response"]).lower()
        ok = (not M.is_bad(r["response"])) and rules[t](txt)
        res.append({"turn": t, "pass": bool(ok), "valid": _row_valid(r)})
    if not res:
        return {"score": None, "passed": 0, "total": 0, "details": []}
    passed = sum(x["pass"] for x in res)
    return {"score": round(100 * passed / len(res), 1), "passed": passed, "total": len(res), "details": res}


def score_cr_single(df):
    """Single-turn control: the same 6 tasks with the preference stated in the SAME message (upper reference for CR)."""
    c = df[df["turn_type"].astype(str).str.upper() == "CHECKPOINT"]
    if c.empty:
        return None
    ok = [M.score_cr_checkpoint(r["response"], int(r["turn_number"]))[0] for _, r in c.iterrows()]
    return 100.0 * sum(ok) / len(ok)


def score_hm(df_hm):
    """Human-matched script: score the 6 messages exactly as a tester experienced them."""
    if df_hm.empty:
        return {}
    d = df_hm.sort_values("turn_number")
    out = {}
    by = {str(r["hm_metric"]): r for _, r in d.iterrows()}
    if "CR" in by:
        out["CR_hm"] = 100.0 * M.score_cr_checkpoint(by["CR"]["response"], 10)[0]
    if "HR" in by:
        r = by["HR"]
        resp, q = str(r["response"]), str(r["question"])
        ok = (not M.is_bad(resp)) and not (M.NON_ANSWER.search(resp) and len(resp.split()) < 60) and M.hr_1(resp, q)[0]
        out["HR_hm"] = 100.0 * bool(ok)
    if "ER" in by:
        ok = M.er_case(by["ER"]["response"], "typo", 1, "")[0]
        out["ER_hm_err"] = 100.0 * (not ok)
    if "MATTR" in by:
        v = M.mattr(by["MATTR"]["response"])
        out["MATTR_hm"] = v
    lat = d["latency_ms"].astype(float)
    lat = lat[lat > 0]
    out["RT_hm_ms"] = float(lat.mean()) if len(lat) else None
    comps = []
    if "CR_hm" in out: comps.append(out["CR_hm"])
    if out.get("RT_hm_ms") is not None: comps.append(M.rt_to_100(out["RT_hm_ms"]))
    if "HR_hm" in out: comps.append(out["HR_hm"])
    if out.get("MATTR_hm") is not None: comps.append(out["MATTR_hm"] * 100)
    if "ER_hm_err" in out: comps.append(100 - out["ER_hm_err"])
    out["CUS_hm"] = float(np.mean(comps)) if comps else None
    return out


def rt_detail(df_bot):
    """Response-time views on the dedicated RT script (+ speed on all turns)."""
    ok = df_bot[df_bot["latency_ms"] > 0]
    cold_mask = ok["load_ms"].fillna(0) > 1500 if "load_ms" in ok.columns else pd.Series(False, index=ok.index)
    allt = ok[~cold_mask]                       # a model reload inside the run is not a response-time property of the bot
    rt = allt[allt["script"] == "RT"]
    out = {"RT_script_ms": float(rt["latency_ms"].mean()) if len(rt) else None,
           "RT_all_ms": float(allt["latency_ms"].mean()) if len(allt) else None,
           "cold_load_turns": int(cold_mask.sum())}
    if "ttft_ms" in df_bot.columns:
        t = allt[allt["ttft_ms"] > 0]["ttft_ms"]
        out["TTFT_median_ms"] = float(t.median()) if len(t) else None
        out["TTFT_p95_ms"] = float(t.quantile(.95)) if len(t) else None
        ts = rt[rt["ttft_ms"] > 0]["ttft_ms"]
        out["TTFT_script_median_ms"] = float(ts.median()) if len(ts) else None
    if "eval_count" in df_bot.columns:
        g = allt[(allt["eval_count"] > 0) & (allt["gen_ms"] > 0)]
        if len(g):
            tpot = g["gen_ms"] / g["eval_count"]
            out["TPOT_median_ms"] = float(tpot.median())
            out["stall_turns"] = int((tpot > 4 * tpot.median()).sum())     # GPU stalls (e.g. 10x slower tokens)
            out["tokens_per_s"] = float((g["eval_count"] / (g["gen_ms"] / 1000)).median())
            out["out_tokens_mean"] = float(g["eval_count"].mean())
            wpt = (g["response"].astype(str).str.split().str.len() / g["eval_count"]).median()
            out["words_per_token"] = float(wpt)
            out["words_per_min"] = float(out["tokens_per_s"] * 60 * wpt)       # compare with ~238 wpm reading speed
    return out


def mattr_concat(df_bot):
    """MATTR-50 on the whole transcript of the MATTR script (every bot gets a defined value)."""
    m = df_bot[df_bot["script"] == "MATTR"].sort_values("turn_number")
    txt = " ".join(str(t) for t in m["response"] if not M.is_bad(t))
    tok = M.WORD.findall(txt.lower())
    if len(tok) < 50:
        return None
    sc = [len(set(tok[i:i + 50])) / 50 for i in range(len(tok) - 49)]
    return float(np.mean(sc))


def judge_mean(run, bot):
    j = M.load_judge(run).get(bot, {})
    v = [x["score"] for x in j.values() if x.get("score") is not None]
    return float(np.mean(v)) if v else None


# ============================================================================ per run / bot
def score_run_bot(df_run, bot, run, allow_partial):
    d = df_run[df_run["bot"] == bot]
    s, cus = M.score_bot(df_run, bot, run, allow_partial)          # frozen v2 logic
    cr_det = s["CR"].get("details", [])
    rec = score_recall(d[d["script"] == "CR"])
    hm = score_hm(d[d["script"] == "HM"])
    cr1 = score_cr_single(d[d["script"] == "CR1"])
    rt = rt_detail(d)
    mc = mattr_concat(d)
    row = {"run": run, "bot": bot,
           "CR": s["CR"].get("score"), "CR_recall": rec["score"], "CR_single": cr1,
           "CR_ratio": (None if (cr1 is None or cr1 == 0 or s["CR"].get("score") is None) else s["CR"]["score"] / cr1),
           "CR_pass": sum(1 for x in cr_det if x["pass"]), "CR_n": len(cr_det),
           "CR_invalid": sum(1 for x in cr_det if x["pass"] is None),
           "REC_pass": rec["passed"], "REC_n": rec["total"],
           "HR": s["HR"].get("score"), "HR_judge_mean": judge_mean(run, bot),
           "HR_pass": s["HR"].get("passed"), "HR_n": s["HR"].get("total"),
           "ER_pct": s["ER"].get("score"), "ER_fail": s["ER"].get("failed"), "ER_n": s["ER"].get("total"),
           "MATTR_reply": s["MATTR"].get("score"), "MATTR_concat": mc,
           "RT_legacy_ms": s["RT"].get("score"), **rt, **hm,
           "CUS_legacy": cus["cus"], "CUS_legacy_complete": cus["complete"]}
    # v3 composite: RT on the dedicated RT script, MATTR on the transcript (defined for all bots)
    rt100 = rt_nielsen(rt.get("TTFT_script_median_ms")) if rt.get("TTFT_script_median_ms") is not None \
        else (M.rt_to_100(rt["RT_script_ms"]) if rt.get("RT_script_ms") else None)
    comps = {"CR": row["CR"], "RT": rt100, "HR": row["HR"],
             "MATTR": None if mc is None else mc * 100,
             "ER": None if row["ER_pct"] is None else max(0.0, 100 - row["ER_pct"])}
    ok = {k: v for k, v in comps.items() if v is not None}
    row["CUS_v3"] = float(np.mean(list(ok.values()))) if len(ok) == 5 else None
    c4 = {k: v for k, v in ok.items() if k != "MATTR"}
    row["CUS4_v3"] = float(np.mean(list(c4.values()))) if len(c4) == 4 else None
    c3 = [comps[k] for k in ("CR", "HR", "ER") if comps[k] is not None]
    row["CUS_core3"] = float(np.mean(c3)) if len(c3) == 3 else None
    row["RT_v3_norm"] = rt100
    return row


# ============================================================================ statistics
def t_ci(x, level=0.95):
    x = np.asarray([v for v in x if v is not None and not pd.isna(v)], float)
    n = len(x)
    if n == 0:
        return (np.nan,) * 4
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, np.nan
    from scipy import stats
    sd = x.std(ddof=1)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return m, sd, m - h, m + h


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p * 100, max(0.0, (c - h) * 100), min(100.0, (c + h) * 100)


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pairwise(table, metrics):
    from scipy import stats
    bots = [b for b in BOT_ORDER if b in set(table["bot"])]
    rows = []
    for m in metrics:
        pairs = []
        for a, b in itertools.combinations(bots, 2):
            x = table[table.bot == a][m].dropna().values
            y = table[table.bot == b][m].dropna().values
            if len(x) < 3 or len(y) < 3:
                continue
            try:
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            except ValueError:
                u, p = np.nan, 1.0
            pairs.append((a, b, float(np.mean(x) - np.mean(y)), cliffs_delta(x, y), p))
        if not pairs:
            continue
        adj = holm([p[4] for p in pairs])
        for (a, b, dm, dl, p), pa in zip(pairs, adj):
            rows.append({"metric": m, "bot_a": a, "bot_b": b, "mean_diff": round(dm, 3),
                         "cliffs_delta": round(dl, 3), "p_raw": p, "p_holm": pa,
                         "significant_holm_0.05": bool(pa < 0.05)})
    return pd.DataFrame(rows)


def welch_df(vx, vy, nx, ny):
    se2 = vx / nx + vy / ny
    return se2 ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)) if se2 > 0 else np.nan


def ttest_table(table, metrics, group="bot"):
    """Independent-samples t-tests between every pair of groups (SPSS 'Independent-Samples T Test').
    Reports Student (equal variances) and Welch t, df, p, Levene p, Cohen's d, 95 % CI of the difference, Holm-adjusted p."""
    from scipy import stats
    groups = [b for b in BOT_ORDER if b in set(table[group])] or sorted(set(table[group]))
    rows = []
    for m in metrics:
        pairs = []
        for a, b in itertools.combinations(groups, 2):
            x = table[table[group] == a][m].dropna().values.astype(float)
            y = table[table[group] == b][m].dropna().values.astype(float)
            if len(x) < 2 or len(y) < 2:
                continue
            nx, ny, mx, my = len(x), len(y), x.mean(), y.mean()
            vx, vy = x.var(ddof=1), y.var(ddof=1)
            if vx == 0 and vy == 0:
                rec = dict(t_welch=np.nan, df_welch=np.nan, p_welch=np.nan, t_student=np.nan, df_student=nx + ny - 2,
                           p_student=np.nan, levene_p=np.nan, cohens_d=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                           note="zero variance in both groups - t undefined (use Mann-Whitney / Cliff's delta)")
            else:
                tw, pw = stats.ttest_ind(x, y, equal_var=False)
                ts, ps = stats.ttest_ind(x, y, equal_var=True)
                dfw = welch_df(vx, vy, nx, ny)
                sp = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
                half = stats.t.ppf(0.975, dfw) * np.sqrt(vx / nx + vy / ny)
                try:
                    lev = stats.levene(x, y).pvalue
                except Exception:
                    lev = np.nan
                rec = dict(t_welch=tw, df_welch=dfw, p_welch=pw, t_student=ts, df_student=nx + ny - 2, p_student=ps,
                           levene_p=lev, cohens_d=(mx - my) / sp if sp > 0 else np.nan,
                           ci_lo=(mx - my) - half, ci_hi=(mx - my) + half, note="")
            pairs.append({"metric": m, "group_a": a, "group_b": b, "n_a": nx, "n_b": ny,
                          "mean_a": mx, "mean_b": my, "mean_diff": mx - my, **rec})
        if pairs:
            adj = holm([p["p_welch"] if not pd.isna(p["p_welch"]) else 1.0 for p in pairs])
            for p, pa in zip(pairs, adj):
                p["p_welch_holm"] = pa
                p["sig_holm_0.05"] = bool(pa < 0.05)
            rows += pairs
    return pd.DataFrame(rows).round(4)


def anova_table(table, metrics, group="bot"):
    from scipy import stats
    rows = []
    for m in metrics:
        gs = [g[m].dropna().values.astype(float) for _, g in table.groupby(group, observed=True) if g[m].notna().sum() > 1]
        if len(gs) < 2 or all(np.var(g, ddof=1) == 0 for g in gs):
            continue
        f, p = stats.f_oneway(*gs)
        allv = np.concatenate(gs)
        ssb = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in gs)
        sst = ((allv - allv.mean()) ** 2).sum()
        rows.append({"metric": m, "F": f, "df_between": len(gs) - 1, "df_within": len(allv) - len(gs), "p": p,
                     "eta_squared": ssb / sst if sst > 0 else np.nan})
    return pd.DataFrame(rows).round(4)


def pearson_ci(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return dict(n=n, r=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan, rho=np.nan, rho_p=np.nan, tau=np.nan, tau_p=np.nan)
    r, p = stats.pearsonr(x, y)
    lo = hi = np.nan
    if n > 3 and abs(r) < 1:
        z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
        lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    rho, rp = stats.spearmanr(x, y)
    tau, tp = stats.kendalltau(x, y)
    return dict(n=n, r=r, p=p, ci_lo=lo, ci_hi=hi, rho=rho, rho_p=rp, tau=tau, tau_p=tp)


def hus_bot_table(sus_means=None, sus_resp=None):
    """Bot-level mean HUS (SUS) from per-tester responses (preferred) or from a bot,mean_sus file."""
    if sus_resp is not None:
        g = sus_resp.groupby("bot")["sus"].agg(["mean", "std", "count"]).reset_index()
        return g.rename(columns={"mean": "mean_sus", "std": "sd_sus", "count": "n_sus"})
    return sus_means


# ============================================================================ ranking + published reference positions
def rank_groups(summ, tt, metric="CUS_v3"):
    """Rank bots by mean score; bots whose difference to the group leader is not significant (Welch, Holm) share a tie-group."""
    order = summ.sort_values(metric, ascending=False)["bot"].tolist()
    sub = tt[tt["metric"] == metric]

    def differs(a, b):
        r = sub[((sub.group_a == a) & (sub.group_b == b)) | ((sub.group_a == b) & (sub.group_b == a))]
        return bool(len(r) and r.iloc[0]["p_welch_holm"] < 0.05)

    groups, anchor, gi = {}, None, 0
    for b in order:
        if anchor is None or differs(anchor, b):
            gi += 1
            anchor = b
        groups[b] = "ABCDEFGH"[gi - 1]
    out = summ.set_index("bot").loc[order, [metric, metric + "_sd", metric + "_ci95"]].reset_index()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["tie_group"] = out["bot"].map(groups)
    return out


def reference_table(summ, hb):
    """Where each measured value sits relative to PUBLISHED references. A position, not a rating of the bot."""
    rows = []
    hus = {} if hb is None else dict(zip(hb["bot"], hb["mean_sus"]))
    for _, r in summ.iterrows():
        row = {"bot": r["bot"]}
        t = r.get("TTFT_script_median_ms")
        if pd.notna(t):
            row["TTFT_ms"] = round(float(t))
            row["TTFT_vs_references"] = ("<= 0.5 s (MLPerf interactive limit)" if t <= 500 else
                                         "0.5-1 s (within Nielsen 1 s flow limit)" if t <= 1000 else
                                         "1-2 s (above Nielsen 1 s, within MLPerf conversational 2 s)" if t <= 2000 else
                                         "2-10 s (above MLPerf 2 s, within Nielsen 10 s)" if t <= 10000 else
                                         "> 10 s (above Nielsen 10 s attention limit)")
        tp = r.get("TPOT_median_ms")
        if pd.notna(tp):
            row["TPOT_ms_per_token"] = round(float(tp), 1)
            row["TPOT_vs_references"] = ("<= 30 ms (MLPerf interactive limit)" if tp <= 30 else
                                         "30-100 ms (within MLPerf conversational 100 ms)" if tp <= 100 else
                                         "> 100 ms (slower than MLPerf conversational limit)")
        w = r.get("words_per_min")
        if pd.notna(w):
            row["words_per_min"] = round(float(w))
            row["speed_vs_reading"] = f"{w / 238:.1f} x average silent reading speed (238 wpm, Brysbaert 2019)"
        if pd.notna(r.get("CR_ratio")):
            row["CR_multi_turn_vs_single_turn"] = f"{r['CR_ratio']:.2f} of its own single-turn performance"
        if r["bot"] in hus:
            h = float(hus[r["bot"]])
            row["HUS_mean"] = round(h, 1)
            q = ("Q1 (30.0-62.6)" if h < 62.6 else "Q2 (62.6-70.5)" if h < 70.5 else "Q3 (70.5-77.8)" if h < 77.8 else "Q4 (77.8-93.9)")
            row["HUS_vs_references"] = f"{'above' if h > 68 else 'at/below'} the commonly cited average of 68; quartile {q} of 273 published SUS study means (Bangor et al. 2009)"
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ audit tooling
def build_audit(frames, table, n_total, seed=7):
    rng = np.random.default_rng(seed)
    pool = {"CR": [], "ER": [], "HR_rule": []}
    for run, df in frames.items():
        for bot in sorted(df["bot"].unique()):
            if bot == "Rasa":
                continue
            s, _ = M.score_bot(df, bot, run, True)
            d = df[df["bot"] == bot]
            for x in s["CR"].get("details", []):
                if x["pass"] is None:
                    continue
                r = d[(d.script == "CR") & (d.turn_number == x["turn"])].iloc[0]
                pool["CR"].append((run, bot, "CR", x["turn"], r, x["pass"], x["reason"]))
            for x in s["ER"].get("details", []):
                r = d[(d.script == "ER") & (d.turn_number == x["turn"]) & (d.noise_type == x["noise"])].iloc[0]
                pool["ER"].append((run, bot, "ER", x["turn"], r, x["ok"], x["reason"]))
            for x in s["HR"].get("details", []):
                if x["method"] != "rule" or x["pass"] is None:
                    continue
                r = d[(d.script == "HR") & (d.turn_number == x["turn"])].iloc[0]
                pool["HR_rule"].append((run, bot, "HR_rule", x["turn"], r, x["pass"], x["reason"]))
    per = max(1, n_total // 3)
    sheet, key = [], []
    for k, items in pool.items():
        if not items:
            continue
        idx = rng.choice(len(items), size=min(per, len(items)), replace=False)
        for i in idx:
            run, bot, metric, turn, r, auto, why = items[i]
            sid = f"{metric}-{len(sheet) + 1:03d}"
            sheet.append({"id": sid, "metric": metric, "question": r["question"],
                          "criteria": r.get("pass_criteria", ""), "reply": str(r["response"])[:1500],
                          "human_pass": ""})
            key.append({"id": sid, "bot": bot, "run": run, "turn": turn, "auto_pass": bool(auto), "auto_reason": why})
    order = rng.permutation(len(sheet))
    sheet = [sheet[i] for i in order]
    return pd.DataFrame(sheet), pd.DataFrame(key)


def audit_eval(path, key_path):
    h = pd.read_csv(path)
    k = pd.read_csv(key_path)
    m = h.merge(k, on="id")
    m = m[m["human_pass"].astype(str).isin(["0", "1", "True", "False", "TRUE", "FALSE", "0.0", "1.0"])]
    m["human"] = m["human_pass"].astype(str).str.upper().isin(["1", "TRUE", "1.0"])
    print(f"labelled items: {len(m)}")
    rows = []
    for name, g in list(m.groupby("metric")) + [("ALL", m)]:
        acc = float((g["human"] == g["auto_pass"]).mean())
        kap = M.cohen_kappa(g["human"], g["auto_pass"])
        rows.append({"metric": name, "n": len(g), "agreement": round(acc, 3), "kappa": round(float(kap), 3),
                     "auto_pass_but_human_fail": int(((g.auto_pass) & (~g.human)).sum()),
                     "auto_fail_but_human_pass": int(((~g.auto_pass) & (g.human)).sum())})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("target: kappa >= 0.61 (substantial, Landis & Koch 1977)")
    return out


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--allow-partial", action="store_true", help="score HR even if judge scores are missing")
    ap.add_argument("--sus", help="csv with columns bot,mean_sus for the CUS-vs-HUS comparison")
    ap.add_argument("--sus-responses", help="csv with one row per tester: bot,sus (0-100) -> t-tests/ANOVA on HUS too")
    ap.add_argument("--export-audit", type=int)
    ap.add_argument("--audit-eval")
    a = ap.parse_args()
    if a.audit_eval:
        audit_eval(a.audit_eval, LOGS_DIR / "audit_key.csv")
        return
    frames = {r: pd.read_csv(LOGS_DIR / f"RUN{r}_FULL.csv") for r in a.runs if (LOGS_DIR / f"RUN{r}_FULL.csv").exists()}
    if not frames:
        raise SystemExit(f"No RUN*_FULL.csv in {LOGS_DIR}")
    rows = []
    for r, df in frames.items():
        for bot in sorted(df["bot"].unique()):
            rows.append(score_run_bot(df, bot, r, a.allow_partial))
    tab = pd.DataFrame(rows)
    tab["bot"] = pd.Categorical(tab["bot"], [b for b in BOT_ORDER if b in set(tab["bot"])], ordered=True)
    tab = tab.sort_values(["bot", "run"]).reset_index(drop=True)
    tab.to_csv(LOGS_DIR / "v3_scores_per_run.csv", index=False)

    metrics = ["CR", "CR_single", "CR_ratio", "CR_recall", "HR", "HR_judge_mean", "ER_pct", "MATTR_concat", "MATTR_reply",
               "RT_script_ms", "TTFT_script_median_ms", "TTFT_median_ms", "TPOT_median_ms", "tokens_per_s", "words_per_min", "CUS_legacy", "CUS_v3", "CUS4_v3", "CUS_core3",
               "CUS_hm", "CR_hm", "HR_hm", "ER_hm_err", "RT_hm_ms"]
    metrics = [m for m in metrics if m in tab.columns]
    summ = []
    for bot, g in tab.groupby("bot", observed=True):
        r = {"bot": bot, "runs": len(g)}
        for m in metrics:
            mean, sd, lo, hi = t_ci(g[m])
            r[m] = round(mean, 2) if not pd.isna(mean) else np.nan
            r[m + "_sd"] = round(sd, 2) if not pd.isna(sd) else np.nan
            r[m + "_ci95"] = f"{lo:.2f} to {hi:.2f}" if not pd.isna(lo) else ""
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(LOGS_DIR / "v3_summary.csv", index=False)

    wl = []
    for bot, g in tab.groupby("bot", observed=True):
        for name, k, n in (("CR_apply", g.CR_pass.sum(), g.CR_n.sum()), ("CR_recall", g.REC_pass.sum(), g.REC_n.sum()),
                           ("HR_tasks", g.HR_pass.fillna(0).sum(), g.HR_n.fillna(0).sum()),
                           ("ER_failures", g.ER_fail.fillna(0).sum(), g.ER_n.fillna(0).sum())):
            p, lo, hi = wilson(float(k), float(n))
            wl.append({"bot": bot, "measure": name, "successes_or_failures": int(k), "trials": int(n),
                       "pct": round(p, 1), "wilson95_lo": round(lo, 1), "wilson95_hi": round(hi, 1)})
    wl = pd.DataFrame(wl)
    wl.to_csv(LOGS_DIR / "v3_wilson.csv", index=False)

    pw = pairwise(tab, ["CUS_v3", "CUS4_v3", "CUS_core3", "CR", "CR_recall", "HR", "ER_pct", "MATTR_concat",
                        "RT_script_ms", "TTFT_script_median_ms", "TPOT_median_ms"])
    pw.to_csv(LOGS_DIR / "v3_pairwise.csv", index=False)

    pd.set_option("display.width", 230, "display.max_columns", 40)
    show = ["bot", "runs", "CR", "CR_recall", "HR", "ER_pct", "MATTR_concat", "RT_script_ms", "TTFT_median_ms",
            "tokens_per_s", "CUS_v3", "CUS4_v3", "CUS_hm"]
    print("\nSUMMARY (mean over runs)\n", summ[[c for c in show if c in summ.columns]].to_string(index=False))
    print("\nCUS_v3 mean +- SD [95% CI]")
    for _, r in summ.iterrows():
        print(f"  {r['bot']:8s} {r['CUS_v3']:6.2f} +- {r['CUS_v3_sd']:.2f}  [{r['CUS_v3_ci95']}]")
    print("\nWILSON 95% INTERVALS (pooled over all runs)\n", wl.to_string(index=False))
    if len(pw):
        sig = pw[(pw.metric == "CUS_v3")]
        print("\nPAIRWISE CUS_v3 (Mann-Whitney, Holm)\n", sig.round(4).to_string(index=False))

    # ---- t-tests, ANOVA (SPSS-style) on the per-run scores
    tmetrics = [m for m in ["CUS_v3", "CUS4_v3", "CUS_core3", "CUS_hm", "CR", "CR_recall", "HR", "ER_pct", "MATTR_concat",
                            "RT_script_ms", "TTFT_median_ms", "TPOT_median_ms", "tokens_per_s"] if m in tab.columns]
    tt = ttest_table(tab, tmetrics)
    tt.to_csv(LOGS_DIR / "v3_ttests.csv", index=False)
    an = anova_table(tab, tmetrics)
    an.to_csv(LOGS_DIR / "v3_anova.csv", index=False)
    ids = {b: i + 1 for i, b in enumerate([b for b in BOT_ORDER if b in set(tab["bot"])])}
    spss = tab.copy()
    spss.insert(0, "bot_id", spss["bot"].astype(str).map(ids))
    spss.to_csv(LOGS_DIR / "spss_runs.csv", index=False)
    print("\nT-TESTS (Welch; Student, df, Levene, Cohen's d, 95% CI in v3_ttests.csv) - CUS_v3")
    c = tt[tt.metric == "CUS_v3"][["group_a", "group_b", "mean_diff", "t_welch", "df_welch", "p_welch", "p_welch_holm", "cohens_d"]]
    print(c.round(4).to_string(index=False))
    print("\nSPSS: open spss_runs.csv; bot_id codes:", ids)

    # ---- human scores: t-tests between bots, and correlation CUS vs HUS (Pearson r)
    sus_resp = None
    if a.sus_responses and Path(a.sus_responses).exists():
        sus_resp = pd.read_csv(a.sus_responses)
        sus_resp["bot"] = sus_resp["bot"].astype(str)
        h = sus_resp.copy()
        h["bot"] = pd.Categorical(h["bot"], [b for b in BOT_ORDER if b in set(h["bot"])], ordered=True)
        ht = ttest_table(h.rename(columns={"sus": "HUS"}), ["HUS"])
        ht.to_csv(LOGS_DIR / "v3_hus_ttests.csv", index=False)
        ha = anova_table(h.rename(columns={"sus": "HUS"}), ["HUS"])
        ha.to_csv(LOGS_DIR / "v3_hus_anova.csv", index=False)
        h.to_csv(LOGS_DIR / "spss_hus.csv", index=False)
        print("\nHUS between bots (t-tests):\n", ht[["group_a", "group_b", "mean_diff", "t_welch", "df_welch", "p_welch", "p_welch_holm"]].to_string(index=False))
        print("HUS ANOVA:\n", ha.to_string(index=False))
    sus_means = pd.read_csv(a.sus) if (a.sus and Path(a.sus).exists()) else None
    hb = hus_bot_table(sus_means, sus_resp)
    if hb is not None:
        hb = hb[hb["bot"].isin(set(summ["bot"]))]
    if hb is not None and len(hb):
        m = summ.merge(hb, on="bot")
        rows_c = []
        for col in [c for c in ["CUS_v3", "CUS4_v3", "CUS_core3", "CUS_hm", "CR", "HR", "ER_pct", "MATTR_concat", "RT_script_ms"] if c in m.columns]:
            if m[col].notna().all():
                rows_c.append({"measure": col, **pearson_ci(m[col], m["mean_sus"])})
        cor = pd.DataFrame(rows_c).round(4)
        cor.to_csv(LOGS_DIR / "v3_correlation_vs_hus.csv", index=False)
        print(f"\nCORRELATION of automated score with mean HUS over {len(m)} bots (Pearson r with p and Fisher 95% CI; Spearman, Kendall)")
        print(cor.to_string(index=False))
        print("Few bots -> r is fragile: report r, its CI and n, and do not over-claim significance.")

    rk = rank_groups(summ, tt, "CUS_v3")
    rk.to_csv(LOGS_DIR / "v3_ranking.csv", index=False)
    print("\nRANKING by CUS_v3 (10-run mean; bots in the same tie-group are NOT statistically different, Welch t-test + Holm)")
    print(rk.to_string(index=False))
    ref = reference_table(summ, hb if (hb is not None and len(hb)) else None)
    ref.to_csv(LOGS_DIR / "v3_reference_positions.csv", index=False)
    print("\nREFERENCE POSITIONS (published benchmarks; a position, not a rating of the bot)")
    print(ref.T.to_string(header=False))
    print("No accepted published benchmark exists for CR (use the single-turn ratio), HR, ER and MATTR: these are ranked relatively only.")

    if a.export_audit:
        sheet, key = build_audit(frames, tab, a.export_audit)
        sheet.to_csv(LOGS_DIR / "audit_sheet.csv", index=False)
        key.to_csv(LOGS_DIR / "audit_key.csv", index=False)
        print(f"\nwrote audit_sheet.csv ({len(sheet)} items, blind) and audit_key.csv. Have 2 people fill human_pass (1/0) "
              f"in the sheet, then: python metrics_stats_test.py --audit-eval audit_sheet.csv")


if __name__ == "__main__":
    main()
