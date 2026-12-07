"""
report_v2.py - read-only analysis layer on top of the FROZEN metrics_v2.py.

It does NOT change any score. It re-reads the logs and produces:
  1. RT decomposition  : E2E, P95, prefill proxy (latency - gen - load), ms/output-token (TPOT),
                         effect of prompt length, per-script means.  (no re-run needed: all fields are
                         already in the logs; prompt_eval_duration was not logged, so prefill is a proxy)
  2. Band table        : each metric -> GOOD / MODERATE / POOR using the framework's own bands.
  3. Release gate      : non-compensatory check (no metric in POOR). CUS is an average and can hide a
                         fatal weakness, so the gate is reported next to it.
  4. Sensitivity       : does the bot RANKING change under alternative, literature-motivated RT definitions
                         (log scale, length-adjusted E2E)? If not, the conclusion is robust.

Usage:
  set LOGS_DIR to the folder holding RUN{n}_FULL.csv (+ prometheus_run{n}.json, mattr_thresholds.json)
  python report_v2.py --runs 1 2 3
Outputs (in LOGS_DIR): report_rt_diagnostics.csv, report_bands.csv, report_sensitivity.csv
"""
import argparse, os
from pathlib import Path

import numpy as np
import pandas as pd

import metrics_v2 as M

LOGS_DIR = Path(os.getenv("LOGS_DIR", "logs"))
TOKEN_ALLOWANCE_S = 0.04          # 40 ms/token = 25 tok/s, only used by the length-adjusted sensitivity variant


# ---------------------------------------------------------------------------- 1. RT decomposition
def rt_diagnostics(df):
    rows = []
    for bot, g in df[df["latency_ms"] > 0].groupby("bot"):
        r = {"bot": bot, "n": len(g), "e2e_mean_ms": round(g.latency_ms.mean()),
             "e2e_median_ms": round(g.latency_ms.median()), "e2e_p95_ms": round(g.latency_ms.quantile(.95))}
        if g["eval_count"].notna().any() and (g["eval_count"] > 0).any():
            g = g[g["eval_count"] > 0].copy()
            g["prefill_proxy"] = (g.latency_ms - g.gen_ms - g.load_ms).clip(lower=0)
            g["tpot"] = g.gen_ms / g.eval_count
            X = np.c_[np.ones(len(g)), g.est_prompt_tokens / 1000.0, g.eval_count]
            beta = np.linalg.lstsq(X, g.latency_ms.values, rcond=None)[0]
            r.update({"prefill_proxy_median_ms": round(g.prefill_proxy.median()),
                      "prefill_proxy_p95_ms": round(g.prefill_proxy.quantile(.95)),
                      "tpot_median_ms": round(g.tpot.median(), 1),
                      "output_tokens_median": float(g.eval_count.median()),
                      "corr_latency_tokens": round(float(g.latency_ms.corr(g.eval_count)), 3),
                      "ms_per_1k_prompt_tokens": round(float(beta[1])),
                      "ms_per_output_token_ols": round(float(beta[2]), 1)})
        for k, v in (g.groupby("script").latency_ms.mean() / 1000).round(1).items():
            r[f"mean_s_{k}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 0. comparability of test conditions
def conditions(df):
    """Were all bots tested under the same conditions? (reply truncation, context risk, settings)"""
    rows = []
    for bot, g in df.groupby("bot"):
        r = {"bot": bot, "rows": len(g),
             "median_output_tokens": g["eval_count"].median() if g["eval_count"].notna().any() else None,
             "replies_cut_by_cap_%": round(100 * (g["done_reason"] == "length").mean(), 1),
             "ctx_risk_rows": int(g["ctx_risk"].sum()) if "ctx_risk" in g else 0}
        if "num_ctx" in g and g["num_ctx"].notna().any():
            r["num_ctx"] = int(g["num_ctx"].dropna().iloc[0])
        r["same_conditions"] = "YES" if r["replies_cut_by_cap_%"] <= 2 else "NO - replies truncated"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 2. bands
def band_rt(ms):   return "GOOD" if ms < 1000 else ("MODERATE" if ms <= 10000 else "POOR")
def band_cr(x):    return "GOOD" if x >= 83 else ("MODERATE" if x >= 50 else "POOR")
def band_hr(x):    return "GOOD" if x > 80 else ("MODERATE" if x >= 60 else "POOR")
def band_er(x):    return "GOOD" if x < 10 else ("MODERATE" if x <= 25 else "POOR")


def band_mattr(x):
    g, m = M.load_mattr_thresholds()
    if g is None:
        return "UNSET"
    return "GOOD" if x >= g else ("MODERATE" if x >= m else "POOR")


def bands_for(scores_row):
    b = {"CR": band_cr(scores_row["CR"]), "RT": band_rt(scores_row["RT_ms"]),
         "HR": band_hr(scores_row["HR"]), "ER": band_er(scores_row["ER_pct"])}
    b["MATTR"] = "N/A (no scoreable text)" if pd.isna(scores_row["MATTR"]) else band_mattr(scores_row["MATTR"])
    return b


# ---------------------------------------------------------------------------- 4. sensitivity
def rt_variant(df_bot, variant):
    lat = df_bot.loc[df_bot.latency_ms > 0, "latency_ms"].astype(float)
    if variant == "framework":
        return max(0.0, 100 - lat.mean() / 100)
    if variant == "log":
        return float(np.clip(100 - 50 * np.log10(max(lat.mean(), 1000) / 1000), 0, 100))
    if variant == "length_adjusted":      # remove time that is explained by writing a long answer
        g = df_bot[df_bot.latency_ms > 0]
        tok = g["eval_count"].fillna(0).astype(float)
        adj = (g.latency_ms - tok * TOKEN_ALLOWANCE_S * 1000).clip(lower=0)
        return max(0.0, 100 - adj.mean() / 100)
    raise ValueError(variant)


def cus4(row, rt100):
    return float(np.mean([row["CR"], rt100, row["HR"], 100 - row["ER_pct"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()

    dfs = {r: pd.read_csv(LOGS_DIR / f"RUN{r}_FULL.csv") for r in a.runs if (LOGS_DIR / f"RUN{r}_FULL.csv").exists()}
    if not dfs:
        raise SystemExit(f"No RUN*_FULL.csv in {LOGS_DIR}")
    full = pd.concat(dfs.values(), ignore_index=True)

    # ---- 0
    cond = conditions(full)
    cond.to_csv(LOGS_DIR / "report_conditions.csv", index=False)
    print("\n0) TEST-CONDITION COMPARABILITY (a bot with truncated replies is not comparable on RT/MATTR/HR)\n", cond.to_string(index=False))

    # ---- 1
    rt = rt_diagnostics(full)
    rt.to_csv(LOGS_DIR / "report_rt_diagnostics.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\n1) RESPONSE-TIME DECOMPOSITION (all runs pooled)\n", rt.to_string(index=False))

    # ---- scores per run from the frozen scorer
    srows = []
    for r, df in dfs.items():
        for bot in sorted(df["bot"].unique()):
            s, cus = M.score_bot(df, bot, r, a.allow_partial)
            cd = s["CR"].get("details", [])
            valid = [x for x in cd if x["pass"] is not None]
            srows.append({"run": r, "bot": bot, "CR": s["CR"].get("score"),
                          "CR_valid_only": (100 * sum(1 for x in valid if x["pass"]) / len(valid)) if valid else None,
                          "RT_ms": s["RT"].get("score"),
                          "HR": s["HR"].get("score"), "MATTR": s["MATTR"].get("score"), "ER_pct": s["ER"].get("score")})
    sc = pd.DataFrame(srows)
    mean = sc.groupby("bot").mean(numeric_only=True).drop(columns=["run"])

    print("\nCR sensitivity: checkpoints flagged ctx_risk (conservative estimate) count as FAIL in CR; CR_valid_only drops them\n",
          mean[["CR", "CR_valid_only"]].round(1).to_string())

    # ---- 2 + 3
    brow = []
    for bot, row in mean.iterrows():
        b = bands_for(row)
        poor = [k for k, v in b.items() if v == "POOR"]
        brow.append({"bot": bot, **{k: f"{row[c]:.1f} {b[k]}" if not pd.isna(row[c]) else b[k]
                                    for k, c in (("CR", "CR"), ("RT", "RT_ms"), ("HR", "HR"), ("MATTR", "MATTR"), ("ER", "ER_pct"))},
                     "gate": "PASS (no POOR metric)" if not poor else "FAIL: " + ", ".join(poor)})
    bt = pd.DataFrame(brow)
    bt.to_csv(LOGS_DIR / "report_bands.csv", index=False)
    print("\n2/3) FRAMEWORK BANDS + NON-COMPENSATORY GATE (mean over runs)\n", bt.to_string(index=False))

    # ---- 4  (computed PER RUN and then averaged, exactly like metrics_v2, because the RT floor at 0 is non-linear)
    srow = []
    for variant in ("framework", "log", "length_adjusted"):
        for _, row in sc.iterrows():
            g = dfs[int(row["run"])]
            g = g[g.bot == row["bot"]]
            srow.append({"variant": variant, "bot": row["bot"], "run": row["run"],
                         "CUS4": cus4(row, rt_variant(g, variant))})
    sens = (pd.DataFrame(srow).groupby(["bot", "variant"]).CUS4.mean().round(2).unstack("variant"))
    sens["rank_framework"] = sens["framework"].rank(ascending=False).astype(int)
    sens["rank_log"] = sens["log"].rank(ascending=False).astype(int)
    sens["rank_length_adj"] = sens["length_adjusted"].rank(ascending=False).astype(int)
    sens.to_csv(LOGS_DIR / "report_sensitivity.csv")
    print("\n4) SENSITIVITY OF THE 4-METRIC CUS TO THE RT DEFINITION (ranking stable if rank columns match)\n", sens.to_string())
    stable = (sens.rank_framework == sens.rank_log).all() and (sens.rank_framework == sens.rank_length_adj).all()
    print("\n   Ranking identical under all RT definitions:", stable)


if __name__ == "__main__":
    main()
