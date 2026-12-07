# Chatbot Usability Testing Framework

> **B.Tech Final Year Project** — An automated, multi-dimensional chatbot usability testing framework. Scores chatbots on five objective metrics from conversation logs, then checks the result against a human SUS study.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Google%20Colab-lightgrey?style=flat-square)

---

## What is this?

This framework automatically evaluates chatbot usability across **5 objective dimensions** — without any human raters. It supports both **rule-based chatbots (Rasa)** and **LLM-backed chatbots (Ollama)**, and compares automated scores against a **human SUS study**. See [Results](#-results) and `human_study/`.

---

## Key Features

- **Automated Scoring** — The CUS (Chatbot Usability Score) is computed from conversation logs with no human raters. Human raters are used only for validation (SUS study)
- **5 Usability Dimensions** — Context Retention, Response Time, Helpfulness, Lexical Diversity, Error Rate
- **LLM-as-Judge** — Helpfulness is scored by an LLM judge (reference: Prometheus 2, Kim et al., EMNLP 2024). The exact judge model used for reported results is stated in the report
- **Human Comparison** — CUS compared with mean SUS per chatbot (rank comparison, Welch t-test as supporting detail; a correlation needs more than two chatbots)
- **Mock Mode** — Run full pipeline offline without any live chatbot
- **Reproducible** — 3-run protocol with mean ± SD reporting

---

##  System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        main.py (Entry Point)                    │
│              --mode [pilot|full|script|sus|analysis|calibrate]  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
              ┌─────────────▼──────────────┐
              │      orchestrator.py        │
              │  (manages test execution)   │
              └──────────┬─────────────────┘
                         │
          ┌──────────────┼──────────────────┐
          │              │                  │
   ┌──────▼──────┐  ┌────▼─────┐   ┌───────▼────────┐
   │  adapters/  │  │task_bank/│   │   metrics/     │
   │             │  │          │   │                │
   │ rasa_adapter│  │task_bank │   │ metric_engine  │
   │ ollama_adapt│  │.py       │   │ mattr_calculat │
   └──────┬──────┘  └────┬─────┘   │ prometheus_jud │
          │              │         │ kappa_calculat │
          │    ┌─────────▼────┐    └───────┬────────┘
          │    │  logger.py   │            │
          │    │ (JSONL logs) │            │
          └────►  scoring.py  ◄────────────┘
               │  (CUS Engine)│
               └──────┬───────┘
                      │
          ┌───────────▼──────────┐
          │     analysis.py      │
          │  (rank comparison)    │
          └───────────┬──────────┘
                      │
          ┌───────────▼──────────┐
          │      report.py       │
          │  (Human-readable     │
          │    PDF/TXT report)   │
          └──────────────────────┘
```

---

## 📐 Five Usability Metrics

| #  | Metric                           | Script Turns | ISO Dimension | Pass Threshold    | Supporting Reference |
|----|----------------------------------|--------------|---------------|-------------------|----------------------|
| 1  | **Context Retention**            | 30           | Effectiveness | ≥ 83% checkpoints | Bai et al. (2024), MT-Bench-101; Laban et al. (2025) |
| 2  | **Response Time**                | 15           | Efficiency    | < 1000 ms         | Nielsen (1993); Miller (1968); Tan et al. (2026); Borsci et al. (2022), BUS-15 |
| 3  | **Helpful Response Ratio**       | 15           | Effectiveness | > 80% helpful     | Zheng et al. (2023); Kim et al. (2024), Prometheus 2 |
| 4  | **Lexical Diversity (MATTR-50)** | 12           | Diversity     | Pilot-calibrated  | Covington & McFall (2010); Zenker & Kyle (2021) |
| 5  | **Error Rate**                   | 15           | Robustness    | < 10% breakdowns  | Higashinaka et al. (2015); Deriu et al. (2021) |

> **Total: 87 scripted turns per chatbot per full run (94 messages are sent, because the rapid-burst and contradiction turns contain several messages)**

> **Note on thresholds:** the numeric cutoffs are operational design parameters, not empirically derived constants. The cited papers support each metric's definition and rationale; only the Response Time limits (Nielsen, 1993) come directly from the literature. Bands: GOOD (pass) / MODERATE / POOR. A chatbot passes the release gate only if no metric is POOR.

---

##  Pipeline Workflow

```
Input: Chatbot Endpoint (Rasa / Ollama)
         │
         ▼
 ┌───────────────┐
 │  Task Bank    │  ← 87 scripted turns across 5 scripts
 │  (87 turns)   │
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  Conversation │  ← Logs stored as JSONL
 │  Logger       │
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  Metric       │  ← 5 metrics computed per turn
 │  Engine       │
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  Prometheus 2 │  ← LLM-as-judge for helpfulness (6 turns: 2, 3, 7, 10, 12, 13)
 │  Judge        │
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  CUS Scoring  │  ← Equal-weighted CUS
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  SUS Study    │  ← Human perception
 │               │
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  Correlation  │  ← Rank comparison, Welch t-test
 │  Analysis     │
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │  Final Report │  ← Automated text report
 └───────────────┘
```

---

##  Project Structure

```
chatbot_usability_framework/
│
├── 📄 main.py                  ← Entry point (all modes)
├── 📄 orchestrator.py          ← Test orchestrator
├── 📄 logger.py                ← Conversation logger (JSONL)
├── 📄 scoring.py               ← CUS engine (equal + regression weighted)
├── 📄 analysis.py              ← rank comparison, Welch t-test
├── 📄 report.py                ← Human-readable report generator
├── 📄 sus_study.py             ← SUS data collector + calculator
├── 📄 pipeline_v3.py           ← Final test runner used for all reported results (Rasa + Ollama bots)
├── 📄 requirements.txt
│
├── 📂 adapters/
│   ├── rasa_adapter.py         ← Rasa REST adapter (mock mode supported)
│   └── ollama_adapter.py       ← Ollama LLM adapter (mock mode supported)
│
├── 📂 task_bank/
│   └── task_bank.py            ← All 5 scripted question banks (87 turns)
│
├── 📂 metrics/
│   ├── metric_engine.py        ← All 5 metric modules
│   ├── metrics_v2.py           ← Full scorer (pipeline_v3 + Colab compatible)
│   ├── mattr_calculator.py     ← MATTR-50 (Covington & McFall 2010)
│   ├── prometheus_judge.py     ← Prometheus 2 LLM-as-judge integration
│   ├── prometheus_v2.py        ← Prometheus v2 scoring engine
│   ├── report_v2.py            ← Bands, release gate, response-time breakdown, test-condition check
│   └── kappa_calculator.py     ← Cohen's Kappa (Landis & Koch 1977)
│
├── 📂 tools/
│   ├── combine_logs.py         ← Merge result folders of different bot batches
│   └── convert_rasa_logs.py    ← Reuse earlier Rasa logs in the current log format
│
├── 📂 docs/                    ← METRIC_JUSTIFICATION.md, PHI_DEVIATION.md, RUNBOOK.md (Colab cells)
│
├── 📂 workbook/
│   ├── cr_script.csv           ← Context Retention script
│   ├── rt_script.csv           ← Response Time script
│   ├── hr_script.csv           ← Helpfulness script
│   ├── mattr_script.csv        ← Lexical Diversity script
│   └── er_script.csv           ← Error Rate script
│
├── 📂 human_study/            ← Human SUS study: report sections, responses, scoring sheet
│
└── 📂 results/
    ├── logs/                   ← JSONL conversation logs
    ├── reports/                ← Generated text reports
    └── sus_data/               ← SUS participant records (JSON)
```

---

> **Which code produced the results?** All reported results come from `pipeline_v3.py` (runs the scripts), `metrics/prometheus_v2.py` (judge) and `metrics/metrics_v2.py` + `metrics/report_v2.py` (scoring). The root-level `pipeline.py`, `metrics.py`, `prometheus.py` are earlier versions (no conversation history sent to the LLMs, simpler scoring) and the modular prototype (`main.py`, `orchestrator.py`, `metrics/metric_engine.py`, `scoring.py`, mock mode) is a separate design with its own, simpler scoring. They are kept for reference and are not used for the reported numbers.

---

##  Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Yashika1205/chatbot-usuability-framework.git
cd chatbot-usuability-framework/chatbot_usability_framework
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

Download NLTK tokenizer (run once):
```python
import nltk
nltk.download('punkt_tab')
```

### 3. Smoke test (no live chatbot needed)
```bash
py main.py --mode pilot --mock
```

### 4. Full run in mock mode
```bash
py main.py --mode full --mock
```

---

##  Running with Live Chatbots

### Ollama (LLM-backed)
```bash
# Start Ollama and pull model
ollama serve
ollama pull llama3.1:8b

# Run framework
py main.py --mode full --chatbot ollama
```

### Rasa (Rule/intent-based)
```bash
# Start Rasa server
rasa run --enable-api

# Run framework
py main.py --mode full --chatbot rasa
```

### Single script run
```bash
py main.py --mode script --chatbot ollama --script error_rate
```

---

##  All Run Modes

| Mode | Command | Description |
|------|---------|-------------|
| Smoke test | `py main.py --mode pilot --mock` | Quick sanity check |
| Full mock run | `py main.py --mode full --mock` | Complete pipeline offline |
| Full live run | `py main.py --mode full --chatbot ollama` | Run with real chatbot |
| Single script | `py main.py --mode script --script error_rate` | One metric only |
| Calibration | `py main.py --mode calibrate` | MATTR-50 threshold setup |
| SUS study | `py main.py --mode sus --chatbot rasa` | Human survey collection |
| Analysis | `py main.py --mode analysis` | Correlation + regression |

---

##  MATTR-50 Calibration

Run once before the main test:
```bash
py main.py --mode calibrate
```
Enter 3 known-good and 3 known-padded responses when prompted. Thresholds are saved to `results/mattr_thresholds.json`.

---

##  Results

Five chatbots, 3 runs each, mean ± SD (Llama, Mistral, Gemma, Phi: Ollama on a Colab T4; Rasa: untrained default bot). Scored with `metrics/metrics_v2.py`.

| Chatbot | CR % | RT (s) | HR % | MATTR | ER % | CUS (5 metrics) | CUS (4 metrics, no MATTR) | Mean SUS (human) |
|---|---|---|---|---|---|---|---|---|
| Llama 3.1 8B | 33.3 ± 0.0 | 17.6 ± 0.9 | 100 ± 0 | 0.74 | 6.7 ± 0.0 | 60.1 ± 0.2 | 56.7 ± 0.0 | 71.0 (n=31) |
| Mistral 7B | 11.1 ± 9.6 | 10.4 ± 2.1 | 84.4 ± 10.2 | 0.76 | 17.8 ± 3.9 | 52.0 ± 1.7 | 46.0 ± 2.3 | 70.9 (n=30) |
| Gemma 3 4B | 50.0 ± 16.7 | 14.2 ± 1.2 | 100 ± 0 | 0.79 | 17.8 ± 7.7 | 62.3 ± 3.6 | 58.1 ± 4.6 | not tested |
| Phi-3.5-mini (constrained) | 77.8 ± 9.6 | 14.8 ± 0.2 | 95.5 ± 3.9 | 0.81 | 22.2 ± 3.9 | 66.3 ± 3.2 | 62.8 ± 3.9 | not tested |
| Rasa (untrained) | 0 | 0.19 | 0 | n/a | 100 | n/a | 24.5 ± 0.3 | not tested |

CR = context retention, RT = mean response time, HR = helpful response, ER = error rate (lower is better).

- **Ranking:** Rasa is clearly last. The four LLMs are close (4-metric CUS within about 17 points); with 3 runs, differences of a few points between Gemma, Llama and Phi are within run-to-run noise. The ranking does not change under three different response-time definitions (`metrics/report_v2.py`).
- **Release gate** (no metric in POOR): no chatbot passes. All four LLMs are POOR on response time (above 10 s per reply on a T4); Llama and Mistral are also POOR on context retention.
- **Context retention** is the main weakness: the LLMs often suggest meat or fish after the user said they are vegetarian, even though the full conversation is sent to them.
- **Phi-3.5-mini** could not complete the standard protocol on a T4 and was run with a shorter context (16384) and a 450-token reply cap, so its absolute response time and helpfulness are not comparable. See `docs/PHI_DEVIATION.md`.
- Humans rated Llama and Mistral the same (Welch p = 0.98), both just above the common SUS benchmark of 68. The automated 8-point CUS gap between them is therefore **not confirmed** by testers. Testers sent 6 messages per chatbot; the automated scripts send 94.
- With only two chatbots in the human study, a correlation between CUS and SUS cannot be computed. We report a rank comparison only. Rasa could not be offered to testers, and Gemma and Phi were not part of the human study.
- The Prometheus judge is **not yet validated** against human ratings (the earlier kappa of 0.0 used only 3 turns and is not meaningful), so helpfulness scores should be treated as provisional. Prometheus 2 is built on Mistral-7B, so possible self-preference when it judges Mistral should be stated.

---

##  Human SUS Study

Run by Member C. Testers opened a walkthrough page, sent six scripted messages to each chatbot (served from Google Colab), then filled a Google Form with the 10 SUS items. Scoring: odd items answer − 1, even items 5 − answer, sum × 2.5.

Everything is in [`human_study/`](human_study/): report sections (PDF), cleaned responses (CSV), scoring sheet (XLSX), walkthrough page and Colab notebook. See that folder's README.

`sus_study.py` is a command-line collector (`py main.py --mode sus --chatbot ollama`) that was **not** used for the final study.

---

##  Comparison Analysis

The final comparison is done in `human_study/SUS_Scoring_Analysis_Sheet_FINAL.xlsx` (mean SUS per chatbot, rank comparison with CUS, Welch t-test). `py main.py --mode analysis` runs Pearson, Spearman and OLS, which are only meaningful with many more chatbots than the two tested here.

---

##  Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RASA_URL` | `http://localhost:5005` | Rasa server endpoint |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server endpoint |
| `OLLAMA_MODEL` | `llama3.1:8b` | Ollama model name |
| `PROMETHEUS_MODEL` | `llama3.1:8b` | Judge model (final runs used `hf.co/prometheus-eval/prometheus-7b-v2.0-GGUF:Q4_K_M`) |
| `RASA_MOCK` | `0` | Enable Rasa mock mode |
| `OLLAMA_MOCK` | `0` | Enable Ollama mock mode |
| `PROMETHEUS_MOCK` | `0` | Enable Prometheus mock mode |

### Mock Mode (offline)
```bash
RASA_MOCK=1
OLLAMA_MOCK=1
PROMETHEUS_MOCK=1
```
or use `--mock` flag.

---

##  Google Colab (T4 GPU) Workflow

Full step-by-step cells are in [`docs/RUNBOOK.md`](docs/RUNBOOK.md). In short, run from the repository root with `LOGS_DIR` pointing to a Google Drive folder:

```bash
python pipeline_v3.py --smoke --smoke-bot Gemma3                 # check history reaches the model
python pipeline_v3.py --runs 1 2 3 --bots Gemma3                 # resumable after a disconnect
python metrics/prometheus_v2.py --run 1 2 3                      # judge the 6 helpfulness turns
python tools/combine_logs.py <out_folder> <folder1> <folder2>    # merge batches of bots
python metrics/metrics_v2.py --runs 1 2 3                        # scores + mean/SD tables
python metrics/report_v2.py --runs 1 2 3                         # bands, gate, RT breakdown, comparability
```

---

##  Academic References

| Reference | Used For |
|-----------|----------|
| Atefi & Alipour (2019) arXiv:1902.06193 | Base paper |
| ISO 9241-11:2018 | Usability definition |
| Covington & McFall (2010) | MATTR-50 |
| Brooke (1996) | SUS questionnaire |
| Kim et al. (2024) EMNLP | Prometheus 2 |
| Cohen (1960) | Cohen's Kappa |
| Landis & Koch (1977) | Kappa interpretation |
| Nielsen (1993) | Response time thresholds |
| Higashinaka et al. (2015) | Error taxonomy |

---
