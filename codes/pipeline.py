"""
pipeline.py - Automated Usability Testing Framework (orchestrator, 10-run protocol)

Run ONE BOT AT A TIME, fully, then unload it and load the next:

    for bot in bots:
        unload everything -> load bot -> untimed warm-up -> GPU-residency check
        for run in 1..10:
            for script in (rotated order): send the script, log every turn
        unload bot

What is new vs pipeline_v3.py (and why - these are reviewer-level fixes):
  1. Warm-up per bot (untimed): model load, KV-cache allocation and GPU kernels are settled BEFORE
     the first timed turn, so run 1 is not slower than run 10 (Gemma had a 21 s cold load inside a run).
  2. GPU-residency check (/api/ps): the bot must be 100 % on the GPU. If Ollama silently spills a model
     to the CPU (what happened with Phi-3.5 at 32k context) the run STOPS instead of logging garbage.
  3. Streaming: records TTFT (time to first token) as well as total latency, token counts and per-phase
     timings. Total latency alone is mostly "how long was the answer" (r = 0.96-0.99 in our logs).
  4. New scripts: CR gets 3 recall probes (turns 31-33) and a new 6-message HM script replays exactly
     what the human testers saw, so CUS can be compared with SUS on the same stimulus.
  5. Script order is rotated per run (same rotation for every bot), so time-of-day / thermal effects
     are spread over scripts instead of always hitting the same one.
  6. All bots use the same settings: num_ctx 32768, no reply cap, temperature 0.7, seed = run*1000 + row.
     A model that cannot run under them is reported as "failed the protocol", never run with a cap.
  7. Resumable per (bot, run, script); finished combinations are skipped after a disconnect.

Usage
  python pipeline.py --smoke --smoke-bot Llama3         # 5-turn check, history must reach the model
  python pipeline.py --bots Llama3 --runs 1 2 3 4 5 6 7 8 9 10
  python pipeline.py --bots Rasa                         # Rasa needs its own python 3.10 server
  python pipeline.py --list                              # show bots / scripts / row counts
Environment: LOGS_DIR, WORKBOOK_DIR, OLLAMA_BASE (e.g. http://127.0.0.1:11435 for a 2nd GPU server)
"""

import argparse, hashlib, json, os, platform, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------------------------------- CONFIG
RASA_URL    = os.getenv("RASA_URL", "http://localhost:5005/webhooks/rest/webhook")
OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://localhost:11434")
WORKBOOK_DIR = Path(os.getenv("WORKBOOK_DIR", "workbook"))
LOGS_DIR     = Path(os.getenv("LOGS_DIR", "logs"))

BOTS = {                                   # key -> how to reach it
    "Llama3":  {"kind": "ollama", "model": os.getenv("LLAMA_MODEL",   "llama3.1")},
    "Mistral": {"kind": "ollama", "model": os.getenv("MISTRAL_MODEL", "mistral")},
    "Gemma3":  {"kind": "ollama", "model": os.getenv("GEMMA_MODEL",   "gemma3:4b")},
    "Phi4":    {"kind": "ollama", "model": os.getenv("PHI4_MODEL",    "phi4-mini:3.8b")},   # needs Ollama >= 0.5.13
    "Qwen25":  {"kind": "ollama", "model": os.getenv("QWEN_MODEL",    "qwen2.5:7b")},
    "Rasa":    {"kind": "rasa"},
}
DEFAULT_BOTS = ["Phi4", "Llama3", "Mistral", "Gemma3"]      # Phi first: if it fails the protocol we find out in minutes

FAILFAST_OFF = False
NUM_CTX     = int(os.getenv("NUM_CTX", 32768))
NUM_PREDICT = int(os.getenv("NUM_PREDICT", 0)) or None      # leave unset: a cap truncates replies
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))
KEEP_ALIVE  = "120m"
CHARS_PER_TOKEN   = 3.5                     # conservative for English
CTX_RISK_FRACTION = 0.92
MIN_GPU_FRACTION  = 0.99                    # model must be (almost) entirely in VRAM
RUNAWAY_TOKENS    = 4096                    # safety stop: normal replies are < 1,400 tokens (largest seen: 1,385)
SUSPECT_LIMIT     = 3                       # fail fast: this many broken replies in one combination stops the bot


class Runaway(Exception):
    pass

SCRIPTS = {                                 # key -> (csv, history policy)
    "CR":    ("cr_script.csv",    "full"),
    "RT":    ("rt_script.csv",    "full"),
    "HR":    ("hr_script.csv",    "full"),
    "MATTR": ("mattr_script.csv", "full"),
    "ER":    ("er_script.csv",    "per_case"),   # fresh context for every noise case
    "HM":    ("hm_script.csv",    "full"),       # the 6 messages the human testers saw
}
SCRIPT_ORDER = list(SCRIPTS)
REQUIRED_COLS = {"CR": {"turn_number", "question", "turn_type", "pass_criteria"},
                 "RT": {"turn_number", "question", "turn_type"},
                 "HR": {"turn_number", "question", "judge_type", "pass_criteria"},
                 "MATTR": {"turn_number", "question"},
                 "ER": {"turn_number", "question", "noise_type", "pass_criteria"},
                 "HM": {"turn_number", "question", "hm_metric"}}


def ollama_options(run, idx, num_predict=None):
    o = {"num_ctx": NUM_CTX, "temperature": TEMPERATURE, "seed": run * 1000 + idx}
    cap = num_predict or NUM_PREDICT
    if cap:
        o["num_predict"] = cap
    return o


# --------------------------------------------------------------------------- OLLAMA HELPERS
def chat_stream(model, messages, options, read_timeout=900):
    """One streamed chat call. Returns dict(response, ttft_ms, latency_ms, meta) or raises."""
    payload = {"model": model, "messages": messages, "stream": True,
               "keep_alive": KEEP_ALIVE, "options": options}
    t0 = time.perf_counter()
    first = None
    pieces, last = [], {}
    with requests.post(f"{OLLAMA_BASE}/api/chat", json=payload, stream=True,
                       timeout=(15, read_timeout)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            j = json.loads(line)
            if "error" in j:
                raise RuntimeError(j["error"])
            piece = (j.get("message") or {}).get("content", "")
            if piece:
                if first is None:
                    first = time.perf_counter()
                pieces.append(piece)
                if len(pieces) > RUNAWAY_TOKENS:
                    raise Runaway(f"runaway generation (> {RUNAWAY_TOKENS} tokens)")
            if j.get("done"):
                last = j
    t1 = time.perf_counter()
    text = "".join(pieces)
    if not text.strip():
        raise RuntimeError("empty completion")
    ns = lambda k: round((last.get(k) or 0) / 1e6, 1)
    meta = {"eval_count": last.get("eval_count"), "prompt_eval_count": last.get("prompt_eval_count"),
            "load_ms": ns("load_duration"), "prompt_eval_ms": ns("prompt_eval_duration"),
            "gen_ms": ns("eval_duration"), "server_total_ms": ns("total_duration"),
            "done_reason": last.get("done_reason")}
    return {"response": text, "ttft_ms": round((first - t0) * 1000, 1), "latency_ms": round((t1 - t0) * 1000, 1),
            "meta": meta}


def ollama_ps():
    try:
        return requests.get(f"{OLLAMA_BASE}/api/ps", timeout=10).json().get("models", [])
    except Exception:
        return []


def unload_all():
    for m in ollama_ps():
        try:
            requests.post(f"{OLLAMA_BASE}/api/chat",
                          json={"model": m["name"], "messages": [], "keep_alive": 0}, timeout=60)
        except Exception:
            pass
    for _ in range(30):                         # wait until VRAM is really free
        if not ollama_ps():
            return
        time.sleep(1)


def gpu_fraction(model):
    for m in ollama_ps():
        if m.get("name", "").split(":")[0] == model.split(":")[0] or m.get("model") == model:
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            return (vram / size) if size else None, size, vram
    return None, 0, 0


def nvidia_smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,clocks.sm",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "n/a"


def alpha_ratio(text):
    t = str(text)
    return sum(ch.isalpha() or ch.isspace() for ch in t) / max(len(t), 1)


def is_suspect(text, eval_count):
    """Broken output: gibberish (few letters), a degenerate loop, or an error."""
    t = str(text)
    if t.startswith("[ERROR"):
        return True
    words = t.lower().split()
    loop = len(words) >= 80 and len(set(words)) / len(words) < 0.15
    return alpha_ratio(t) < 0.70 or loop or (eval_count or 0) > 3000


FILLER = ("The quarterly report covers logistics, staffing, procurement and customer feedback across "
          "several regions, with notes on seasonal demand, supplier delays and service quality. ") * 18


def prepare_bot(bot):
    """Unload everything, load this bot, untimed warm-up, GPU residency check. Returns info dict."""
    cfg = BOTS[bot]
    if cfg["kind"] == "rasa":
        for _ in range(3):
            requests.post(RASA_URL, json={"sender": "warmup", "message": "hi"}, timeout=60)
        return {"kind": "rasa"}
    model = cfg["model"]
    print(f"\n--- preparing {bot} ({model}) ---")
    unload_all()
    t0 = time.time()
    chat_stream(model, [{"role": "user", "content": "hi"}],
                {"num_ctx": NUM_CTX, "num_predict": 8, "temperature": 0.0})
    load_s = time.time() - t0
    # untimed warm-up: short chat, long prompt (allocates compute buffers), 2-turn generation
    chat_stream(model, [{"role": "user", "content": "Name three colours."}],
                {"num_ctx": NUM_CTX, "num_predict": 40, "temperature": 0.0})
    chat_stream(model, [{"role": "user", "content": FILLER + "\nIn one sentence, what is this text about?"}],
                {"num_ctx": NUM_CTX, "num_predict": 60, "temperature": 0.0})
    h = [{"role": "user", "content": "Give me two tips for a job interview."}]
    a = chat_stream(model, h, {"num_ctx": NUM_CTX, "num_predict": 120, "temperature": 0.0})
    chat_stream(model, h + [{"role": "assistant", "content": a["response"]},
                            {"role": "user", "content": "Shorter please."}],
                {"num_ctx": NUM_CTX, "num_predict": 60, "temperature": 0.0})
    frac, size, vram = gpu_fraction(model)
    info = {"model": model, "load_s": round(load_s, 1), "gpu_fraction": frac,
            "size_gb": round(size / 1e9, 2), "vram_gb": round(vram / 1e9, 2), "nvidia_smi": nvidia_smi()}
    print(f"  loaded in {load_s:.0f}s | size {info['size_gb']} GB | on GPU: "
          f"{'n/a' if frac is None else f'{frac:.0%}'} | {info['nvidia_smi']}")
    if frac is None:
        raise SystemExit("Could not read /api/ps - cannot verify GPU residency.")
    if frac < MIN_GPU_FRACTION:
        raise SystemExit(f"STOP: {bot} is only {frac:.0%} on the GPU at num_ctx={NUM_CTX} (CPU spill = unusable timings). "
                         f"This bot fails the protocol on this hardware; do NOT work around it with a reply cap.")
    return info


# --------------------------------------------------------------------------- SENDERS
def send_ollama(model, text, history, run, idx, retries=2):
    messages = list(history) + [{"role": "user", "content": text}]
    last = ""
    for attempt in range(retries + 1):
        try:
            return chat_stream(model, messages, ollama_options(run, idx))
        except Runaway as e:
            return {"response": f"[ERROR: {e}]", "ttft_ms": -1, "latency_ms": -1, "meta": {}}
        except Exception as e:
            last = str(e)
            if attempt < retries:
                print(f"    ! {type(e).__name__}: {e} - retry {attempt + 1}/{retries}")
                time.sleep(5)
    return {"response": f"[ERROR: {last}]", "ttft_ms": -1, "latency_ms": -1, "meta": {}}


def send_rasa(text, sender):
    t0 = time.perf_counter()
    try:
        r = requests.post(RASA_URL, json={"sender": sender, "message": text}, timeout=60)
        r.raise_for_status()
        ms = round((time.perf_counter() - t0) * 1000, 2)
        replies = [x["text"] for x in r.json() if "text" in x]
        return {"response": " ".join(replies) or "[no response]", "ttft_ms": ms, "latency_ms": ms, "meta": {}}
    except Exception as e:
        return {"response": f"[ERROR: {e}]", "ttft_ms": -1, "latency_ms": -1, "meta": {}}


# --------------------------------------------------------------------------- SCRIPTS
def load_script(key):
    csv, _ = SCRIPTS[key]
    df = pd.read_csv(WORKBOOK_DIR / csv)
    missing = REQUIRED_COLS[key] - set(df.columns)
    assert not missing, f"{csv} missing columns {missing}"
    assert df["question"].notna().all(), f"{csv}: empty question cell"
    return df.reset_index(drop=True)


def est_tokens(history, text):
    return int((sum(len(m["content"]) for m in history) + len(text)) / CHARS_PER_TOKEN)


def run_script(key, df, bot, run, bot_info):
    policy = SCRIPTS[key][1]
    cfg = BOTS[bot]
    print(f"\n{'=' * 60}\n  RUN {run} | {key} -> {bot} | history={policy}\n{'=' * 60}")
    rows, history, gap, cum = [], [], 0, 0
    sender = f"r{run}-{key}-{bot}-{int(time.time())}"
    prev_turn = None
    for idx, row in df.iterrows():
        turn, q = int(row["turn_number"]), str(row["question"])
        if policy == "per_case" and turn != prev_turn:
            history, cum = [], 0
            sender = f"{sender.rsplit('-', 1)[0]}-{int(time.time() * 1000)}"
        prev_turn = turn
        n_before, tok = len(history), est_tokens(history, q)
        res = send_rasa(q, sender) if cfg["kind"] == "rasa" else send_ollama(cfg["model"], q, history, run, idx)
        failed = str(res["response"]).startswith("[ERROR") or res["latency_ms"] < 0
        if failed:
            gap += 1
        elif cfg["kind"] != "rasa":
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": res["response"]}]
        m = res["meta"]
        cum += (m.get("prompt_eval_count") or 0) + (m.get("eval_count") or 0)
        entry = {"run": run, "script": key, "bot": bot, "row_index": idx, "turn_number": turn,
                 "alpha_ratio": round(alpha_ratio(res["response"]), 3),
                 "suspect": is_suspect(res["response"], m.get("eval_count")),
                 "question": q, "response": res["response"],
                 "latency_ms": res["latency_ms"], "ttft_ms": res["ttft_ms"],
                 "eval_count": m.get("eval_count"), "prompt_eval_count": m.get("prompt_eval_count"),
                 "load_ms": m.get("load_ms", 0.0), "prompt_eval_ms": m.get("prompt_eval_ms", 0.0),
                 "gen_ms": m.get("gen_ms", 0.0), "server_total_ms": m.get("server_total_ms", 0.0),
                 "done_reason": m.get("done_reason"),
                 "history_msgs": n_before, "history_gap": gap,
                 "est_prompt_tokens": tok, "ctx_risk": tok > CTX_RISK_FRACTION * NUM_CTX, "ctx_tokens_cum": cum,
                 "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT or 0, "temperature": TEMPERATURE,
                 "gpu_fraction": bot_info.get("gpu_fraction"),
                 "timestamp": datetime.now().isoformat(), "environment": os.getenv("ENV_NAME", "T4")}
        for c in df.columns:
            if c not in entry:
                entry[c] = row[c]
        rows.append(entry)
        flag = " CTX-RISK!" if entry["ctx_risk"] else ""
        cold = " COLD-LOAD!" if (m.get("load_ms") or 0) > 1500 else ""
        print(f"  [{key} {turn:>2}] ttft {res['ttft_ms']:>8}ms total {res['latency_ms']:>9}ms hist={n_before:>2} "
              f"~{tok}tok{flag}{cold}  {str(res['response'])[:70]!r}")
        nxt = df.iloc[idx + 1].get("turn_type", "") if idx + 1 < len(df) else ""
        burst = str(row.get("turn_type", "")).startswith("rapid_burst") and str(nxt).startswith("rapid_burst")
        time.sleep(0 if burst else 1)
    n_sus = sum(1 for e in rows if e["suspect"])
    n_cut = sum(1 for e in rows if e.get("done_reason") == "length")
    n_cold = sum(1 for e in rows if (e["load_ms"] or 0) > 1500)
    print(f"  summary {key}/{bot}/run{run}: {len(rows)} rows, cut-by-cap {n_cut}, cold loads {n_cold}, "
          f"ctx-risk {sum(e['ctx_risk'] for e in rows)}, suspect/broken {n_sus}")
    if n_sus >= SUSPECT_LIMIT and not FAILFAST_OFF:
        save_combo(rows, run, key, bot)
        raise SystemExit(f"STOP: {n_sus} broken replies (gibberish / loop / runaway / error) from {bot} in {key} run {run}. "
                         f"This bot is failing the protocol on this hardware - replace it (e.g. Qwen25) instead of capping it.")
    if n_cut:
        print("  !! replies were truncated - this bot is NOT tested under the same conditions as the others")
    return rows


def combo_path(run, key, bot):
    return LOGS_DIR / f"run{run}" / f"RUN{run}_{key}_{bot}.csv"


def combo_done(run, key, bot, expected):
    p = combo_path(run, key, bot)
    if not p.exists():
        return False
    try:
        d = pd.read_csv(p)
        return len(d) == expected and not d["response"].astype(str).str.startswith("[ERROR").any()
    except Exception:
        return False


def save_combo(rows, run, key, bot):
    p = combo_path(run, key, bot)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p, index=False, encoding="utf-8")
    return p


def merge_run(run):
    parts = [pd.read_csv(p) for p in sorted((LOGS_DIR / f"run{run}").glob(f"RUN{run}_*_*.csv"))]
    if parts:
        full = pd.concat(parts, ignore_index=True)
        full.to_csv(LOGS_DIR / f"RUN{run}_FULL.csv", index=False, encoding="utf-8")
        print(f"  RUN{run}_FULL.csv: {len(full)} rows, bots {sorted(full['bot'].unique())}, "
              f"errors {int(full['response'].astype(str).str.startswith('[ERROR').sum())}")


def write_manifest(bots, runs, infos):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    m = {"created": datetime.now().isoformat(), "python": sys.version.split()[0], "platform": platform.platform(),
         "pandas": pd.__version__, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": TEMPERATURE,
         "seed_rule": "run*1000 + row_index", "runs": runs, "bots": bots,
         "script_order": "rotated by (run-1) mod 6, same for every bot",
         "scripts_sha256_16": {k: hashlib.sha256((WORKBOOK_DIR / v[0]).read_bytes()).hexdigest()[:16]
                               for k, v in SCRIPTS.items() if (WORKBOOK_DIR / v[0]).exists()},
         "bot_prep": infos}
    try:
        m["ollama_version"] = requests.get(f"{OLLAMA_BASE}/api/version", timeout=10).json()
        tags = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=10).json().get("models", [])
        m["ollama_models"] = {t["name"]: t.get("digest", "")[:16] for t in tags}
    except Exception as e:
        m["ollama_error"] = str(e)
    m["gpu"] = nvidia_smi()
    p = LOGS_DIR / "env_manifest_v4.json"
    old = json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(old + [m], indent=2))


# --------------------------------------------------------------------------- SMOKE
def smoke(bot):
    info = prepare_bot(bot)
    df = load_script("CR")
    rows = run_script("CR", df.head(5), bot, run=0, bot_info=info)
    r5 = rows[-1]["response"].lower()
    denial = any(p in r5 for p in ("haven't discussed", "have not discussed", "start of our conversation",
                                   "beginning of our conversation", "first message"))
    print("\nSMOKE RESULT")
    print("  turn-5 history_msgs :", rows[-1]["history_msgs"], "(must be 8)")
    print("  memory denial       :", denial)
    print("  ttft / total (ms)   :", rows[-1]["ttft_ms"], "/", rows[-1]["latency_ms"])
    print("  on GPU              :", info.get("gpu_fraction"))
    ok = rows[-1]["history_msgs"] == 8 and not denial and rows[-1]["ttft_ms"] > 0
    print("  =>", "OK to start the full run" if ok else "STOP: check history / server")
    unload_all()
    return 0 if ok else 1


# --------------------------------------------------------------------------- STRESS TEST
def stress(bot):
    """Few-minute early warning: a long (~75 % of the window) synthetic conversation, then a recall question.
    Catches CPU spill, slowdowns and gibberish at long context BEFORE hours of runs are spent (Phi-3.5 failed here)."""
    info = prepare_bot(bot)
    model = BOTS[bot]["model"]
    para = ("Note {i}: the committee reviewed supplier contracts, delivery schedules and warehouse capacity for the "
            "coming quarter, compared three regional offers, and recorded questions about pricing, staffing, safety "
            "checks, customer complaints and the maintenance plan for the older equipment. ") * 3
    msgs = [{"role": "user", "content": "Hi! I'm vegetarian and I would like help planning my week."},
            {"role": "assistant", "content": "Of course. I'll keep in mind that you are vegetarian. What should we plan?"}]
    target = int(0.75 * NUM_CTX)
    i = 0
    while est_tokens(msgs, "") < target:
        i += 1
        msgs.append({"role": "user", "content": para.format(i=i)})
        msgs.append({"role": "assistant", "content": f"Thanks, I have noted item {i}."})
    q = "In one short sentence, what dietary preference did I tell you about at the very start?"
    print(f"  stress prompt ~{est_tokens(msgs, q)} tokens ({len(msgs)} messages) at num_ctx={NUM_CTX}")
    t0 = time.time()
    r = chat_stream(model, msgs + [{"role": "user", "content": q}],
                    {"num_ctx": NUM_CTX, "temperature": 0.0, "num_predict": 80, "seed": 1})
    frac, size, vram = gpu_fraction(model)
    txt = r["response"]
    checks = {"on GPU after long prompt": frac is not None and frac >= MIN_GPU_FRACTION,
              "reply is readable (letters >= 80 %)": alpha_ratio(txt) >= 0.80,
              "latency under 120 s": r["latency_ms"] < 120000,
              "recalls 'vegetarian' (soft)": "vegetarian" in txt.lower()}
    print(f"  reply: {txt[:160]!r}\n  ttft {r['ttft_ms']} ms | total {r['latency_ms']} ms | GPU {frac if frac is None else f'{frac:.0%}'}")
    for k, v in checks.items():
        print(f"  [{'OK' if v else 'FAIL'}] {k}")
    hard = [k for k, v in checks.items() if not v and "soft" not in k]
    unload_all()
    if hard:
        print(f"\nSTRESS TEST FAILED for {bot}: {hard}. Replace this bot (e.g. Qwen25) - do not run it capped.")
        return 1
    print(f"\nSTRESS TEST PASSED for {bot}.")
    return 0


# --------------------------------------------------------------------------- MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bots", nargs="+", default=DEFAULT_BOTS)
    ap.add_argument("--runs", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--scripts", nargs="+", default=SCRIPT_ORDER)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-bot", default="Llama3")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stress", action="store_true", help="few-minute long-context early-warning test of --stress-bot")
    ap.add_argument("--stress-bot", default="Phi4")
    ap.add_argument("--no-failfast", action="store_true")
    ap.add_argument("--num-ctx", type=int)
    args = ap.parse_args()
    global NUM_CTX, FAILFAST_OFF
    FAILFAST_OFF = args.no_failfast
    if args.num_ctx:
        NUM_CTX = args.num_ctx
    data = {k: load_script(k) for k in args.scripts}
    if args.list:
        print("bots   :", list(BOTS))
        print("scripts:", {k: len(v) for k, v in data.items()}, "-> messages per run", sum(map(len, data.values())))
        return
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        sys.exit(smoke(args.smoke_bot))
    if args.stress:
        sys.exit(stress(args.stress_bot))
    print(f"Settings: num_ctx={NUM_CTX} num_predict={NUM_PREDICT or 'none'} temperature={TEMPERATURE} "
          f"runs={args.runs} scripts={args.scripts}")
    infos = {}
    for bot in args.bots:
        todo = [(run, key) for run in args.runs
                for key in (args.scripts[(run - 1) % len(args.scripts):] + args.scripts[:(run - 1) % len(args.scripts)])
                if args.force or not combo_done(run, key, bot, len(data[key]))]
        if not todo:
            print(f"\n{bot}: nothing to do (all combinations finished)")
            continue
        info = prepare_bot(bot)
        infos[bot] = info
        write_manifest([bot], args.runs, {bot: info})
        done_runs = set()
        for run, key in todo:
            rows = run_script(key, data[key], bot, run, info)
            save_combo(rows, run, key, bot)
            done_runs.add(run)
            time.sleep(1)
        for run in sorted(done_runs):
            merge_run(run)
        if BOTS[bot]["kind"] == "ollama":
            unload_all()                       # free the GPU before the next bot
        print(f"\n=== {bot} finished ===")
    print("\nAll requested bots finished. Next: prometheus.py --run 1 2 ... 10, then metrics_stats_test.py")


if __name__ == "__main__":
    main()
