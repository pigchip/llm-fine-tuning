# Project Handbook - QDoRA Fine-Tune & Compare

A complete, maintainable guide to fine-tuning **Qwen3-8B** and **Phi-4** with
**QDoRA**, comparing them, and deploying the winner as a CPU-optimized ONNX
model on a Microsoft Dev Box.

---

## 1. Overview

| | |
|---|---|
| **Goal** | Pick the better of two open-weight LLMs for our domain tasks and ship a CPU-friendly build. |
| **Method** | QDoRA = 4-bit NF4 quantization (QLoRA) **+** DoRA, targeting `all-linear`. |
| **Framework** | LLaMA-Factory (training CLI) with the Unsloth backend. |
| **Models** | `Qwen/Qwen3-8B` (Apache-2.0), `microsoft/phi-4` (permissive MS license). |
| **Export** | onnxruntime-genai model builder → quantized ONNX (INT4 weights + INT8 compute) for CPU. |
| **Runtime** | Dev Box: 16 vCPU / 64 GB RAM / 2 TB, **no GPU**. |

### Training hardware
- NVIDIA RTX 5090 (32 GB VRAM), 64 GB RAM, Intel Core Ultra 9 285K.

### Pipeline
```
data prep → QDoRA train (x2) → merge adapters → evaluate → compare
          → select winner → export INT4/INT8 ONNX → deploy via SDK
```

---

## 2. Environment setup

> **Platform:** Linux or WSL2 on the 5090 box. On Windows, install WSL2 first:
> `wsl --install` (then use an Ubuntu shell).

### Prerequisites
- **Python 3.11 or 3.12.** Newer versions (3.13/3.14) are **not** supported by
  the ML stack yet. The setup script hard-fails on unsupported versions.
- **NVIDIA driver** supporting CUDA 12.8+ (the RTX 5090 is Blackwell / sm_120).
- A **Hugging Face account + token** with access to both base models.

### One-shot setup
```bash
bash scripts/00_setup_env.sh          # creates the venv, installs deps, checks CUDA
source ~/.venvs/agent-train/bin/activate
export HF_TOKEN=hf_xxxxxxxx            # never commit this
```

`00_setup_env.sh` installs PyTorch from the **cu128** index (Blackwell support),
then the pinned packages in `requirements.txt`, and prints the detected GPU +
compute capability (expects `sm_120`).

> **Venv lives on the Linux filesystem** (`~/.venvs/agent-train`), **not** in the
> repo on `/mnt/c`. Creating a venv on the Windows mount fails (`ensurepip`
> errors) and is slow. Override the location with `VENV_DIR=...` if you like; all
> scripts honor it. The project *code* can stay on `/mnt/c` - only the venv moves.

### Why these constraints?
- **Blackwell (sm_120)** kernels only exist in recent CUDA/PyTorch builds. An
  older `torch` will fail with "no kernel image available" at first CUDA op.
- **Unsloth + bitsandbytes** must be versions that ship sm_120 kernels.
- **Shell scripts must use LF line endings** (enforced via `.gitattributes`).
  CRLF makes bash fail with cryptic `unknown option` errors under WSL.

Verified working stack: `torch 2.10.0+cu128`, `llamafactory 0.9.5`,
`unsloth 2026.7.2`, `bitsandbytes 0.49.2`, `onnxruntime-genai 0.14.1`,
`onnx_ir 0.2.1`, `onnxruntime 1.27.0`.

---

## 3. Data preparation

Training data is **Alpaca-format JSONL** - one example per line:

```json
{"instruction": "Summarize the ticket.", "input": "Server down since 2am...", "output": "..."}
```

- `instruction` (required), `input` (optional context, may be `""`), `output` (required).

### Option A - no data yet (smoke test)
```bash
python scripts/01_generate_sample_data.py --n 4000 --out data/processed/train.jsonl
python scripts/01_generate_sample_data.py --n 400  --out data/processed/val.jsonl --seed 7
```

### Option B - convert your own raw data
Supports `.csv`, `.json`, `.jsonl`, `.txt` (tab-separated). Map your columns:
```bash
python scripts/02_convert_to_alpaca.py \
    --in data/raw/tickets.csv \
    --out-dir data/processed \
    --instruction-key question --input-key context --output-key answer \
    --val-ratio 0.1
```
The converter shuffles (seeded), splits train/val, and skips rows missing an
instruction or output. It tolerates a UTF-8 BOM (Excel/Windows exports).

### Option C - scrape a website (Scrapy)
Crawl a URL and store Alpaca-shaped JSONL, grouped by base domain:
```bash
python scripts/04_scrape_url.py --url https://example.com/docs \
    --max-pages 20 --depth 2 --follow
```
Output lands in `data/raw/scraped/<domain>/scrape_<timestamp>.jsonl` (one folder
per base domain, repeated scrapes accumulate). Each record uses the section
heading as `instruction` and the section body as `output`, so it feeds straight
into Option B (default keys) and then validation. Crawling obeys `robots.txt`,
stays on the start domain (`--same-domain`, on by default), and is bounded by
`--max-pages` / `--depth`. Requires `pip install scrapy` (included in
`app/requirements.txt`). Also available as the **Scrape URL** tab in the web UI.

### Always validate
```bash
python scripts/03_validate_data.py --in data/processed/train.jsonl
python scripts/03_validate_data.py --in data/processed/val.jsonl
```
Reports record count, exact duplicates, and char-length distribution (use the
**p95** to choose `cutoff_len` in the configs).

### Dataset registration
`configs/dataset_info.json` registers `domain_train` / `domain_val` and maps the
Alpaca columns for LLaMA-Factory. The configs reference these dataset names.

**Recommended size:** 5,000 - 30,000 high-quality, deduplicated examples.

---

## 3b. Ingestion platform

The ingestion platform turns enterprise content into normalized documents and
optional Alpaca Q&A pairs. It is available as an importable `ingest/` package,
`python scripts/05_ingest.py`, and the **Ingestion** page in the Streamlit app.

### Layer architecture
```
Ingestion (connectors) -> Normalization (common Document) -> Enrichment
(dedupe, boilerplate strip, language detect, code/table extraction, metadata)
-> optional Knowledge extraction (Copilot CLI turns docs into Alpaca Q&A pairs)
-> Output (documents.jsonl / alpaca.jsonl)
```

### Document schema
Every connector emits the same normalized `Document` fields: `id`, `source`,
`source_type`, `path`, `project`, `repository`, `title`, `type`, `language`,
`url`, `commit`, `metadata`, and `content`.

### Connectors
| Source | Status | Notes |
|---|---|---|
| Website | Supported | Scrapy crawler (`--url`, `--max-pages`, `--depth`, `--no-follow`) |
| Local folder | Supported | Recursive folder import (`--path`) |
| Archive | Supported | zip, tar, and 7z archives (`--path`) |
| Drag and drop files | Supported | Multiple files (`--files`) |
| Git repository | Supported | GitPython clone by repo and branch (`--repo`, `--branch`) |
| Azure DevOps | Coming soon | Stub connector |
| Playwright | Coming soon | Stub connector for dynamic sites |
| OCR | Coming soon | Stub connector for scanned documents |
| Whisper audio | Coming soon | Stub connector for audio transcription |
| tree-sitter | Coming soon | Stub connector for richer code parsing |

Parsers cover PDF, DOCX, XLSX, PPTX, text, Markdown, HTML, and source code by
extension.

### CLI usage
```bash
python scripts/05_ingest.py --list
python scripts/05_ingest.py --source website --url https://example.com/docs --max-pages 20
python scripts/05_ingest.py --source folder --path ./docs
python scripts/05_ingest.py --source archive --path ./docs.zip
python scripts/05_ingest.py --source files --files a.md b.py
python scripts/05_ingest.py --source git --repo https://github.com/org/repo --branch main
python scripts/05_ingest.py --source folder --path ./docs --knowledge --per-doc 3
```

Common flags include `--source {website,folder,archive,files,git}`, `--url`,
`--path`, `--files`, `--repo`, `--branch`, `--max-pages`, `--depth`,
`--no-follow`, `--out`, `--knowledge`, `--per-doc`, `--kn-limit`, `--model`,
`--copilot-bin`, `--kn-timeout`, and `--no-language`.

### Output and training flow
Runs are written to `data/ingest/<source_type>/<slug>/`, where the slug is the
domain, repo name, or folder/archive basename. Each run contains
`documents.jsonl`, `alpaca.jsonl`, and `meta.json`; `data/ingest/*` is
git-ignored.

Use `--knowledge` to have the Copilot CLI extract per-document Alpaca Q&A pairs
(`--per-doc` controls pairs per document, `--kn-limit` caps document count, and
`--kn-timeout` bounds each CLI call). In the Web UI, the Library tab browses
runs, previews records, and **Send to training data** copies selected Alpaca
pairs into `data/processed`. After that, use Convert/Validate as usual before
training.

### Login / authentication
Web UI ingestion run buttons are locked unless the Copilot CLI is authenticated.
The gate lives in `app/lib/auth.py` and probes the `copilot` executable. Because
the app runs inside WSL, install and authenticate the CLI **inside the WSL
Ubuntu shell** (the Windows copy of `copilot` is not used by the app):

```bash
# in the WSL Ubuntu shell (one-time install)
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -   # Node 22+
sudo apt-get install -y nodejs
npm install -g @github/copilot
copilot            # then type /login inside the CLI and follow the device flow
copilot --version  # verify it is on PATH
```

When locked, the UI disables run buttons and shows a banner with these exact
steps plus a Re-check button. If you also want `copilot` in Windows PowerShell
and see a script execution error, run once: `Set-ExecutionPolicy -Scope
CurrentUser RemoteSigned` (Windows only; the app still uses the WSL CLI).

**In-app install and terminal.** The lock banner also offers a sudo-free
**Install Copilot CLI** button (`scripts/51_install_copilot.sh`, nvm + npm, then
symlinks `node`/`copilot` into the active venv bin) and an **embedded terminal**
(`scripts/52_serve_terminal.sh` runs `ttyd` bound to `127.0.0.1`, embedded via an
iframe from `app/lib/terminal.py`). Sign-in stays interactive: run `copilot` then
`/login` in the embedded terminal (or any WSL shell) and click Re-check. The
terminal server is a detached runner job (name `terminal`) and can be stopped
from the same panel.


---

## 4. Training both models (QDoRA)

Configs live in `configs/qwen3_qdora.yaml` and `configs/phi4_qdora.yaml`.

### QDoRA settings (identical across both models for a fair comparison)
| Setting | Value |
|---|---|
| `quantization_bit` | `4` (NF4, bitsandbytes) |
| `double_quantization` | `true` |
| `use_dora` | `true` |
| `lora_target` | `all`  (LLaMA-Factory keyword for all linear layers) |
| `lora_rank` / `lora_alpha` | `16` / `32` |
| `use_unsloth` | `false`  (see compatibility note below) |
| learning rate | `1e-4`, cosine, 3% warmup |
| epochs | `3` |
| effective batch | `16` (2 × grad-accum 8) |
| `cutoff_len` | `2048` |
| `seed` | `42` |

**Only** the base model, chat `template` (`qwen` vs `phi`), and `output_dir`
differ between the two configs.

### Compatibility notes (important - verified on this box)
- **`use_unsloth: false` is required for QDoRA.** With Unsloth on, LLaMA-Factory
  loads a *pre-quantized* (PTQ) 4-bit checkpoint and rejects DoRA
  (`DoRA is not compatible with PTQ-quantized models`). With it off,
  LLaMA-Factory does on-the-fly bnb 4-bit quantization, which DoRA supports.
- **Training goes through `scripts/train.py`, not `llamafactory-cli`.** That thin
  launcher applies a one-line compat shim: LLaMA-Factory 0.9.5 compares the
  model's quantization method against `"bnb"`, but `transformers` sets it to
  `"bitsandbytes"`, so valid bnb-QDoRA is otherwise wrongly rejected. The shim
  fixes only that comparison (genuine PTQ models are still rejected) and touches
  no site-packages, so it survives reinstalls.
- **`lora_target: all`** is the LLaMA-Factory keyword (equivalent to PEFT's
  `all-linear`); passing `all-linear` fails with "Target modules not found".

### Run
```bash
bash scripts/10_train_qwen3.sh        # -> saves/qwen3-8b-qdora/
bash scripts/11_train_phi4.sh         # -> saves/phi4-qdora/
```
Each script activates the venv, checks `HF_TOKEN` + processed data, then runs
`python scripts/train.py <config>`. Loss is logged to `trainer_log.jsonl` in
each run dir. Verified: a 5-step smoke run on Qwen3-8B trained cleanly (loss
5.23 → 2.92, ~1.6 GB VRAM at rest, QDoRA adapter written).

> **Quick smoke test** (proves the pipeline without a full run):
> ```bash
> python scripts/01_generate_sample_data.py --n 200 --out data/processed/train.jsonl
> python scripts/train.py configs/qwen3_smoke.yaml    # 5 steps, 64 samples
> ```

### VRAM notes
4-bit QDoRA for an 8B model trains comfortably in 32 GB. **Phi-4 (~14B)** is
larger; if you hit OOM, lower `cutoff_len` to 1536 or set
`per_device_train_batch_size: 1` and raise `gradient_accumulation_steps` to 16
(keeps the effective batch size at 16).

### Merge adapters
QDoRA trains a small adapter; merge it into a full-precision model for eval/export:
```bash
bash scripts/20_merge_adapter.sh qwen3   # -> merged/qwen3-8b/
bash scripts/20_merge_adapter.sh phi4    # -> merged/phi4/
```

---

## 5. Comparison methodology

### Quantitative (held-out `val.jsonl`)
`scripts/30_evaluate.py` loads a merged model and computes, over the response
tokens only:
- **eval_loss** (teacher-forced cross-entropy) and **perplexity**
- **token accuracy** (greedy next-token vs. gold)

It also generates free-form answers to the domain prompts in
`eval/prompts.jsonl` for human review, plus a **scored** file
`eval/results/<tag>_scored.jsonl` (`--gen-limit` val examples, default 50) that
pairs each generation with its gold `reference`. That scored file feeds the
reference-based metrics and the LLM-as-a-judge below.

```bash
python scripts/30_evaluate.py --model merged/qwen3-8b --template qwen --tag qwen3
python scripts/30_evaluate.py --model merged/phi4     --template phi  --tag phi4
```
Outputs: `eval/results/<tag>_metrics.json`, `<tag>_generations.jsonl`, and
`<tag>_scored.jsonl`.

### Evaluating the exported ONNX model (CPU)
`scripts/34_eval_onnx.py` is the ONNX / CPU counterpart. It runs the quantized
model through the `onnxruntime-genai` runtime (via `sdk.inference.OnnxLLM`) and
writes the **same** `<tag>_scored.jsonl`, `<tag>_generations.jsonl` and
`<tag>_metrics.json` files, so the reference metrics and the AI judge below work
on it unchanged.

```bash
python scripts/34_eval_onnx.py \
    --onnx onnx/qwen3-8b-qdora-files-readme-merge \
    --tag qwen3-onnx --gen-limit 20
```
Note: teacher-forced metrics (`eval_loss`, `perplexity`, `token_accuracy`) are
**N/A for ONNX** (the genai runtime does not expose per-token logits) and are
written as `null`; quality is measured with the reference metrics + the judge.
To quantify the quality lost to quantization, evaluate the ONNX under its own
tag (e.g. `qwen3-onnx`) and then **judge it against the merged model** (`qwen3`)
in the AI judge step. ONNX inference is CPU-only and generates one token at a
time, so keep `--gen-limit` low (5-20).

**Reasoning models (Qwen3):** Qwen3 emits a long `<think>...</think>` block
before its answer. By default `34_eval_onnx.py` disables that block
(`--think` turns it back on) so the model answers directly and the **answer**
is what gets scored/judged, not the reasoning. If answers still look cut off,
raise `--max-new-tokens` (default 512).

### SOTA agent-quality metrics
The PDF report (below) computes reference-based quality metrics from the scored
files, comparing each generation to the gold answer:
- **ROUGE-1/2/L F1** (`rouge-score`) - lexical overlap
- **BLEU** and **chrF** (`sacrebleu`) - n-gram / character overlap
- **BERTScore F1** (`bert_score`) - contextual-embedding semantic similarity
  (optional; pass `--no-bertscore` to skip)

### LLM-as-a-judge (Copilot CLI)
`scripts/32_judge.py` runs a G-Eval / MT-Bench style **pairwise** evaluation
using the **GitHub Copilot CLI** in non-interactive mode as the judge (no local
judge model, no API key). For each aligned prompt it asks the CLI to score both
answers and returns a JSON verdict; each pair is judged **twice with the answers
swapped** to cancel position bias.

```bash
python scripts/32_judge.py \
    --model qwen3:eval/results/qwen3_scored.jsonl \
    --model phi4:eval/results/phi4_scored.jsonl \
    --judge-model gpt-5.6-sol --limit 30
```
Output: `eval/results/judge_results.json` (per-model average score, W/T/L, and
an adjusted **win rate**). Notes:
- Needs an authenticated `copilot` on PATH (run `copilot --version` to check);
  override with `--copilot-bin`. No GPU required.
- Cost: each pair = two CLI calls (AI credits); use `--limit` to cap.
- Bias mitigation: dual-order scoring; ties get half credit in the win rate.
- If the CLI is unavailable the step is skipped and the report simply omits the
  judge dimension.

### Reference-graded judge (single model vs gold answers)
`scripts/35_judge_reference.py` grades ONE model's answers against the **gold
reference** answer for each question (not head-to-head). For each item the
Copilot CLI returns `{"score": 1-10, "verdict": correct|partial|incorrect}`,
aggregated into an average score and an accuracy (fraction "correct"). This is
the direct answer to "how good are the model's answers on the knowledge it was
trained on".

```bash
python scripts/35_judge_reference.py --tag qwen3-onnx --limit 20
```
Output: `eval/results/<tag>_reference_judge.json`. Pair it with an
ingestion-knowledge or generated-questions eval (below) so the questions come
from the domain the model learned.

### New held-out questions from ingestion knowledge
`scripts/36_gen_eval_questions.py` uses the Copilot CLI to generate **fresh**
Q&A grounded in an ingested source's `documents.jsonl`, de-duplicated against the
training questions, so you can measure generalization (not just recall). The
output is an Alpaca `eval/generated/<slug>_eval.jsonl` you feed to evaluation as
the `--val` set, then reference-judge.

```bash
# 1) generate new questions from the ingested source
python scripts/36_gen_eval_questions.py --source-type files --slug README \
    --per-doc 4 --num 20
# 2) have the model answer them (ONNX shown; --model works the same for merged)
python scripts/34_eval_onnx.py --onnx onnx/qwen3-8b --tag qwen3-onnx-newq \
    --val eval/generated/README_eval.jsonl --gen-limit 20
# 3) grade the answers against the gold answers
python scripts/35_judge_reference.py --tag qwen3-onnx-newq --limit 20
```
All three steps are also available in the **Evaluate & Judge** page (Generate
new questions + question-source selector in Evaluate; Reference-graded mode in
AI judge).

### Aggregate: PDF report + loss curves
```bash
python scripts/31_compare_report.py       # Markdown report + loss_curves.png
python scripts/33_report_pdf.py           # -> eval/results/comparison_report.pdf
```
`31_compare_report.py` writes `eval/results/report.md` and
`eval/results/loss_curves.png`. `33_report_pdf.py` (the main deliverable)
renders a polished **PDF** that aggregates every signal - intrinsic metrics,
reference metrics, judge results - into a weighted, normalized **composite Agent
Quality Score** and declares one clear overall winner. It also embeds the loss
curves, a normalized-metrics bar chart, a radar chart, per-metric winners,
qualitative samples, and a methodology appendix. The reusable function
`generate_pdf_report(tags, run_dirs, ...)` lives in `scripts/33_report_pdf.py`;
call it via the CLI (`python scripts/33_report_pdf.py --help`) or import it with
`importlib` (the filename starts with a digit, so a plain `import` will not
work).

**Composite weighting (quality only):** judge win rate 0.40, BERTScore F1 0.20,
ROUGE-L 0.15, token accuracy 0.10, BLEU 0.05, chrF 0.05, perplexity 0.05. Each
dimension is min-max normalized across the two models (direction-aware) and
multiplied by its weight; any unavailable dimension is dropped and the remaining
weights renormalized, so the report never crashes on missing inputs.

### Selection criteria
1. **Highest composite Agent Quality Score** from `comparison_report.pdf`
   (this is the headline, quality-only winner).
2. **Judge + qualitative agreement** - confirm the composite winner also wins
   the Copilot-CLI judge and a quick human read of the samples.
3. **CPU inference cost** - reported for context only: Phi-4 (~14B) is larger
   and slower on the Dev Box than Qwen3-8B. The winner is chosen on quality; if
   two models are close, prefer the smaller one for cheaper CPU serving.

---

## 6. Export to ONNX (INT4/INT8) for CPU

Export the **selected** merged model:
```bash
bash scripts/40_export_onnx.sh merged/qwen3-8b onnx/qwen3-8b
```
This runs the **onnxruntime-genai model builder**, which:
1. Streams the merged HF weights and builds a quantized ONNX graph directly:
   **INT4 weights + INT8 compute** (`int4_accuracy_level=4`, the CPU default),
   the recommended format for LLM CPU inference.
2. Writes `model.onnx` (+ `model.onnx.data`), `genai_config.json` and the
   tokenizer into `onnx/<name>/`. An 8B model lands at roughly **6-7 GB**.

Ship the whole `onnx/<name>/` folder to the Dev Box.

> **Why not `optimum-cli`?** Exporting a full FP32 ONNX graph and reloading it
> with `onnx.load(load_external_data=True)` overflows protobuf's 2 GB
> per-field limit for 8B models (the `embed_tokens` weight alone is ~2.4 GB)
> and fails with `OSError [Errno 12]` regardless of available RAM/swap. The
> genai builder streams weights and never does that full reload.
>
> The builder needs `onnxruntime-genai` and `onnx_ir` (both in
> `requirements.txt`). Temporary build files go to `~/.cache/genai_build` on
> the native Linux fs (override with `GENAI_CACHE`); precision defaults to
> `int4` (override with `GENAI_PRECISION`).

---

## 7. Inference on the Dev Box (CPU-only)

Install the lightweight runtime and use the SDK:
```bash
pip install onnxruntime-genai transformers
python sdk/example_usage.py --model onnx/qwen3-8b
```

In code:
```python
from sdk.inference import OnnxLLM, GenerationConfig

llm = OnnxLLM(
    "onnx/qwen3-8b",
    num_threads=16,                       # match the Dev Box vCPUs
    system_prompt="You are a concise IT assistant.",
)
print(llm.generate("Explain what a readiness probe does.",
                    GenerationConfig(max_new_tokens=200)))
```

**`OnnxLLM`** runs the model with the **onnxruntime-genai** runtime on CPU,
applies the tokenizer's chat template for encoding, decodes only the newly
generated tokens, and honours `stop_strings`. `batch_generate()` handles a
list of prompts. `GenerationConfig` controls decoding (greedy by default).

---

## 7b. Web UI (Streamlit frontend)

`app/` is a Streamlit multipage app that wraps the same numbered scripts (no
logic is duplicated - the UI only wires inputs and streams output). It runs
*inside* WSL in the same venv as training, so it calls `bash scripts/...` and
`python scripts/...` directly; reach it from a Windows browser at
`http://localhost:8501`.

```bash
bash scripts/50_serve_app.sh   # installs app-only deps (streamlit, pymupdf), serves :8501
```

Pages:
- **Ingestion** - connector tabs for website, folder, archive, files, and git; a Library tab for ingested runs and **Send to training data**; plus coming-soon connectors. Run controls require Copilot CLI login.
- **Home** - `nvidia-smi`/torch CUDA summary, venv path, and an artifact
  checklist (data, adapters, merged, ONNX, latest report).
- **Data** - forms for `01/02/03` with a JSONL preview, plus a **Scrape URL**
  tab (`04_scrape_url.py`, Scrapy) that stores results per base domain under
  `data/raw/scraped/<domain>/`.
- **Train** - pick a model, edit its YAML config in place, provide `HF_TOKEN`,
  then launch `10/11` as a **detached** job (survives page reruns); logs tail
  live and the eval loss is charted from `trainer_log.jsonl`. Stop button ends
  the whole process group.
- **Merge & Export** - run `20_merge_adapter.sh` and `40_export_onnx.sh` with
  live logs and resulting artifact sizes.
- **Evaluate & Judge** - run `30_evaluate.py` (merged, GPU) or `34_eval_onnx.py`
  (ONNX, CPU), `32_judge.py` (Copilot CLI, any two scored tags), and
  `31_compare_report.py`; metrics/judge JSON and the compare markdown render
  inline.
- **Reports** - generate `comparison_report.pdf`, **archive** it to
  `reports/archive/` with metadata in `reports/index.json` (winner + composite
  from `report_utils`), browse the history, and read any report in the
  **built-in PyMuPDF viewer** with a download button.
- **Inference** - chat with an exported ONNX dir through `sdk.inference.OnnxLLM`
  with full `GenerationConfig` controls (CPU, mirrors the Dev Box).

Implementation lives in `app/lib/`: `auth.py` (Copilot CLI gate),
`discovery.py` (paths + model registry + status), `runner.py` (blocking stream + detached job registry in
`logs/jobs.json`), `pdf_store.py` (archive + index), `pdf_view.py` (PyMuPDF page
render). `logs/`, `reports/archive/`, and `reports/index.json` are git-ignored.

---

## 8. Project structure

```
agent-train/
├── README.md                 # quick start
├── requirements.txt          # pinned deps (torch cu128 installed separately)
├── app/                       # Streamlit frontend
│   ├── Home.py                # dashboard (env/GPU + artifact status)
│   ├── requirements.txt       # app-only deps (streamlit, pymupdf, GitPython, py7zr, document parsers)
│   ├── lib/                   # auth / discovery / runner / pdf_store / pdf_view
│   └── pages/
│       ├── 0_Ingestion.py     # enterprise ingestion UI + Library
│       └── ...                # Data, Train, Merge & Export, Evaluate & Judge, Reports, Inference
├── configs/
│   ├── qwen3_qdora.yaml       # QDoRA config - Qwen3-8B
│   ├── phi4_qdora.yaml        # QDoRA config - Phi-4
│   ├── qwen3_smoke.yaml       # tiny 5-step smoke-test config
│   └── dataset_info.json      # LLaMA-Factory dataset registration
├── data/{raw,processed}/      # inputs and Alpaca JSONL (git-ignored)
├── data/ingest/               # ingestion runs (git-ignored)
├── scripts/
│   ├── 00_setup_env.sh        # venv + deps + CUDA checks
│   ├── 01_generate_sample_data.py
│   ├── 02_convert_to_alpaca.py
│   ├── 03_validate_data.py
│   ├── 04_scrape_url.py       # Scrapy crawler -> data/raw/scraped/<domain>/
│   ├── 05_ingest.py           # enterprise ingestion CLI -> data/ingest/<source>/<slug>/
│   ├── train.py               # LLaMA-Factory launcher + QDoRA bnb compat shim
│   ├── 10_train_qwen3.sh / 11_train_phi4.sh
│   ├── 20_merge_adapter.sh
│   ├── 30_evaluate.py / 31_compare_report.py
│   ├── 34_eval_onnx.py        # ONNX/CPU eval (onnxruntime-genai) -> scored.jsonl
│   ├── 35_judge_reference.py  # Copilot-CLI reference-graded judge (vs gold)
│   ├── 36_gen_eval_questions.py  # Copilot-CLI new held-out Q from ingestion docs
│   ├── 32_judge.py            # Copilot-CLI LLM-as-judge (pairwise, offline)
│   ├── report_utils.py        # metrics + composite Agent Quality Score
│   ├── 33_report_pdf.py       # PDF comparison report (declares the winner)
│   ├── 40_export_onnx.sh
│   └── 50_serve_app.sh        # launch the Streamlit web UI
├── ingest/                    # importable ingestion package
│   ├── schema.py              # normalized Document model
│   ├── base.py / registry.py  # connector interface + registry
│   ├── normalize.py / enrich.py
│   ├── parsers/               # documents.py + code.py
│   └── connectors/            # website, folder, archive, files, git, coming-soon stubs
├── sdk/inference.py           # OnnxLLM (+ example_usage.py)
├── eval/{prompts.jsonl,results/}
└── docs/HANDBOOK.md           # this file
```

Generated artifacts (`saves/`, `merged/`, `onnx/`, processed data, eval results)
are git-ignored. The venv lives at `~/.venvs/agent-train` (Linux fs), not in-tree.

---

## 9. Maintenance guide

- **Retraining on new data:** replace/extend `data/processed/*.jsonl`
  (re-run steps 1 - 3), then re-run steps 2 - 6. Keep the shared hyperparameters in
  both YAMLs in sync to preserve fair comparison.
- **Trying a different model:** copy a YAML, change `model_name_or_path` and
  `template`, add a matching case in `20_merge_adapter.sh`, and add a `--tag`
  when evaluating.
- **Upgrading dependencies:** bump `requirements.txt`, but re-verify the
  PyTorch **cu128** build still matches your CUDA/driver for the 5090.
- **Adjusting decoding in production:** tune `GenerationConfig` (thread count,
  `max_new_tokens`, sampling) - no re-export needed.
- **Reproducibility:** `seed: 42` is fixed in both configs and the data scripts;
  keep it constant when comparing runs.
- **Secrets:** `HF_TOKEN` is read from the environment only; never commit it.
