# QDoRA Fine-Tune & Compare - Qwen3 vs Phi-4 → CPU ONNX

Fine-tune two open-weight LLMs (**Qwen3-8B** and **Phi-4**) with **QDoRA**
(4-bit quantization + DoRA) on a single **RTX 5090**, compare them on held-out
domain data, pick the winner, and ship a **CPU-optimized quantized ONNX**
(INT4 weights + INT8 compute) model that runs on a GPU-less **Microsoft Dev
Box** - plus a small inference SDK.

## Pipeline at a glance

```
data → QDoRA train (Qwen3 + Phi-4) → merge → evaluate → compare → select
     → export ONNX (INT4/INT8) → deploy on Dev Box via sdk/inference.py
```

## Quick start (training box: Linux/WSL2 + RTX 5090)

```bash
# 0. Environment (Python 3.11/3.12, PyTorch cu128 for Blackwell)
bash scripts/00_setup_env.sh
source ~/.venvs/agent-train/bin/activate   # venv lives on the Linux fs, not /mnt/c
export HF_TOKEN=hf_xxx            # required to pull the base models

# 1. Data - synthetic smoke test, OR convert your own, OR scrape a site
python scripts/01_generate_sample_data.py --n 4000 --out data/processed/train.jsonl
python scripts/01_generate_sample_data.py --n 400  --out data/processed/val.jsonl --seed 7
# scrape a website into Alpaca JSONL (grouped by base domain):
# python scripts/04_scrape_url.py --url https://example.com/docs --max-pages 20 --follow
python scripts/03_validate_data.py --in data/processed/train.jsonl

# 2. Train both models with QDoRA
bash scripts/10_train_qwen3.sh
bash scripts/11_train_phi4.sh

# 3. Merge adapters into full models
bash scripts/20_merge_adapter.sh qwen3
bash scripts/20_merge_adapter.sh phi4

# 4. Evaluate, judge, and compare -> PDF report
python scripts/30_evaluate.py --model merged/qwen3-8b --template qwen --tag qwen3
python scripts/30_evaluate.py --model merged/phi4     --template phi  --tag phi4
python scripts/32_judge.py     # Copilot-CLI LLM-as-judge (needs `copilot` on PATH)
python scripts/31_compare_report.py   # Markdown report + loss_curves.png
python scripts/33_report_pdf.py       # -> eval/results/comparison_report.pdf (winner)

# 5. Export the SELECTED model to quantized ONNX (INT4 weights + INT8 compute)
bash scripts/40_export_onnx.sh merged/qwen3-8b onnx/qwen3-8b

# 6. (optional) Evaluate the ONNX model on CPU and judge it vs the merged model
python scripts/34_eval_onnx.py --onnx onnx/qwen3-8b --tag qwen3-onnx --gen-limit 20
python scripts/32_judge.py --model qwen3:eval/results/qwen3_scored.jsonl \
                           --model qwen3-onnx:eval/results/qwen3-onnx_scored.jsonl

# 7. (optional) Measure answer quality on the ingestion knowledge the model was
#    trained on: generate fresh held-out questions, evaluate, then grade the
#    answers against the gold answers (reference-graded judge).
python scripts/36_gen_eval_questions.py --source-type files --slug README --num 8
python scripts/34_eval_onnx.py --onnx onnx/qwen3-8b --tag qwen3-onnx \
                               --val eval/generated/README_eval.jsonl --gen-limit 8
python scripts/35_judge_reference.py --tag qwen3-onnx --limit 8
```

## Quick start (Dev Box: CPU-only inference)

```bash
pip install onnxruntime-genai transformers
python sdk/example_usage.py --model onnx/qwen3-8b
```

## Requirements & gotchas

- **Python 3.11 or 3.12** (not 3.13/3.14 - the ML stack lags).
- **RTX 5090 = Blackwell (sm_120):** needs **CUDA 12.8+** and a **PyTorch cu128**
  build. `scripts/00_setup_env.sh` installs the right wheel and sanity-checks it.
- **WSL2** required on Windows (the toolchain is Linux-oriented).

## Web UI (Streamlit frontend)

A single web app drives the whole pipeline (data -> train -> merge -> export ->
evaluate -> judge -> report -> inference), streams live logs from the long GPU
jobs, and **stores every comparison PDF with a built-in viewer**.

```bash
# from the training box (inside WSL, same venv as training)
bash scripts/50_serve_app.sh          # installs app deps, serves on :8501
# then open http://localhost:8501 in a Windows browser
```

> On Windows, launch it **inside WSL** (do not use PowerShell or Git Bash - the
> venv and ML toolchain live in WSL). From a PowerShell prompt:
>
> ```powershell
> wsl -d Ubuntu-24.04 bash -lic 'cd /mnt/c/Users/PRIDE\ GAMING\ MATRIX/repos/agent-train && bash scripts/50_serve_app.sh'
> ```

Pages: **Home** (env/GPU + artifact status), **Data**, **Train** (config editor
+ live loss), **Merge & Export**, **Evaluate & Judge**, **Reports** (generate +
archive + inline PDF viewer), **Inference** (ONNX chat on CPU).

### Ingestion platform

The Web UI also includes **Ingestion** (`app/pages/0_Ingestion.py`) for building
training data from enterprise sources through the importable `ingest/` package.
Run buttons stay locked until the Copilot CLI is authenticated.

**Install and sign in the Copilot CLI inside WSL** (the app runs in WSL and
probes `copilot` there, not the Windows copy):

```bash
# in the WSL Ubuntu shell
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -   # Node 22+
sudo apt-get install -y nodejs
npm install -g @github/copilot
copilot        # then type /login inside the CLI and follow the device flow
copilot --version   # verify it is on PATH
```

If you also want `copilot` in Windows PowerShell and hit a script execution
error, allow signed scripts once: `Set-ExecutionPolicy -Scope CurrentUser
RemoteSigned` (this is only for the Windows copy; the app still uses the WSL one).

**No terminal handy?** The lock banner also has an **Install Copilot CLI** button
(sudo-free install via `scripts/51_install_copilot.sh`) and an **embedded
terminal** (Open embedded terminal expander). The embedded terminal runs `ttyd`
inside WSL bound to localhost only, so you can run `copilot` and `/login`
directly from the app without opening a separate WSL shell.

| Source | Status | Notes |
|---|---|---|
| Website | Supported | Scrapy crawl with page, depth, and follow limits |
| Local folder | Supported | Reads documents and source files recursively |
| Archive | Supported | zip, tar, and 7z archives |
| Drag and drop files | Supported | Multiple selected files |
| Git repository | Supported | GitPython clone by repo and branch |
| Azure DevOps | Coming soon | Stub connector |
| Playwright | Coming soon | Stub connector for dynamic sites |
| OCR | Coming soon | Stub connector for scanned documents |
| Whisper audio | Coming soon | Stub connector for audio transcription |
| tree-sitter | Coming soon | Stub connector for richer code parsing |

```bash
python scripts/05_ingest.py --list
python scripts/05_ingest.py --source website --url https://example.com/docs --max-pages 20
python scripts/05_ingest.py --source folder --path ./docs
python scripts/05_ingest.py --source archive --path ./docs.zip
python scripts/05_ingest.py --source files --files a.md b.py
python scripts/05_ingest.py --source git --repo https://github.com/org/repo --branch main
python scripts/05_ingest.py --source folder --path ./docs --knowledge --per-doc 3
```

Output lands in `data/ingest/<source_type>/<slug>/` with `documents.jsonl`,
`alpaca.jsonl`, and `meta.json`. The slug is the domain, repo name, or
folder/archive basename. `data/ingest/*` is git-ignored.

## Documentation

Full guide - data prep, training, comparison methodology, deployment, project
structure, and maintenance - is in **[docs/HANDBOOK.md](docs/HANDBOOK.md)**.

## Layout

| Path | What |
|------|------|
| `app/` | Streamlit frontend (`Home.py`, `pages/`, `lib/`, including `pages/0_Ingestion.py`) |
| `configs/` | QDoRA YAML configs + `dataset_info.json` |
| `ingest/` | enterprise ingestion package: connectors, parsers, normalization, enrichment, registry |
| `data/` | raw drop-in, processed Alpaca JSONL, and git-ignored `data/ingest/*` runs |
| `scripts/` | numbered pipeline steps (setup -> data -> ingest -> train -> merge -> eval -> judge -> report -> export), including `05_ingest.py` |
| `sdk/` | `inference.py` (`OnnxLLM`) + example |
| `eval/` | qualitative prompts + metrics, judge results, and `comparison_report.pdf` |
| `docs/` | `HANDBOOK.md` |
