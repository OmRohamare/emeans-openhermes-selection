# Pilot Validation Report (Stages 1–3) & Main Experiment Readiness

> **Status:** Stages 1, 2, and 3 (smoke test, selection pilot, fine-tuning pilot, checkpoint reload verification, held-out evaluation, MLflow persistence, and plot generation) **PASSED** on real `teknium/OpenHermes-2.5`, `BAAI/bge-small-en-v1.5`, official `faiss.contrib.e_means` (`faiss-cpu==1.16.0`), and `Qwen/Qwen2.5-0.5B` (bf16 LoRA).  
> **Stage 4 (Main Experiment: 150k pool, `k=200`, R0 + 3 strategies × 3 seeds + R1):** **Not yet executed** — ready to run on **Google Colab + Google Drive** using `notebooks/01_environment_data.ipynb` through `05_analysis.ipynb` with `STAGE = "main"`.

---

## 1. Verified Software, Revisions & Hardware (Pilot Environment)

| Component | Verified Value / Pinned Revision |
|---|---|
| Python / PyTorch / CUDA | Python `3.10.8`, PyTorch `2.5.1+cu121`, CUDA `12.1` |
| Pilot GPU | NVIDIA GeForce RTX 2050 (`4.0 GB` VRAM, CC `8.6`, BF16 supported) |
| Official e-means | `faiss-cpu==1.16.0` (`faiss.contrib.e_means`, upstream commit `b14b3d693161c7b1cbc5f2e398c8234b42b04c8b`) |
| Dataset | `teknium/OpenHermes-2.5` (pinned revision `b82037821055c377bed0d495e72e46de3bc72e84`, `1,001,551` rows) |
| Embedding model | `BAAI/bge-small-en-v1.5` (pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `384`-d, L2-normalized) |
| Base LLM | `Qwen/Qwen2.5-0.5B` (pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, `tokenizer_official` ChatML template) |
| Tracking | `mlflow==3.18.0` (SQLite backend + artifact recovery verified) |

---

## 2. Stage 1 Smoke Test Findings

- **Tokenizer & Response-Only Loss Masking:** Verified on `Qwen/Qwen2.5-0.5B` (`tokenizer_official` ChatML template): system, user, and assistant-header tokens strictly receive `label = -100`; only assistant response tokens and `<|im_end|>\n` are supervised.
- **Official E-Means Synthetic Test (`n=2000, d=64, k=20, spherical=True`):** `faiss.contrib.e_means.QuantizedEmeans(quantizer=None, native)` ran on CUDA in `0.287s` with `0` empty clusters. `em.train(x)` last-pass assignments agreed with exact final-centroid `em.assign(x)` labels on **`96.40%`** of points (`3.6%` changed), confirming the necessity of calling `em.assign(x)` and keeping `train_assignments` and `final_assignments` strictly separate.
- **MLflow Persistence & Recovery:** Logged parameters, metrics, and a JSON artifact to SQLite (`mlflow.db`) and verified exact round-trip readback via `MlflowClient`.
- **Upstream Schema Catch:** `teknium/OpenHermes-2.5` is stored as a single `1.94 GB` JSON array (`openhermes2_5.json`) ordered by `source`. Permuting all `1,001,551` indices with `dataset_split_seed=42` prior to splitting is mandatory so both held-out and candidate sets are uniform draws across all sources.

---

## 3. Stage 2 Selection Pilot Findings (`10,000` Pool, `1,500` Held-Out, `k=40`)

### Data Filtering & Held-Out Leakage Control
- Scanned `11,850` permuted rows → accepted `11,500` (`338` rejected by `max_seq_length=1024`, `11` exact normalized duplicates, `1` instruction `<10` chars).
- Held-out split: `1,500` examples (`310,753` supervised target tokens), created strictly before embedding/clustering.
- Semantic leakage filter (`cosine > 0.95` against any held-out instruction via exact Faiss `IndexFlatIP`): removed **`38` near-duplicate candidates (`0.38%`)**, leaving **`9,962` clean candidates** (`2,051,035` supervised target tokens).

### Official E-Means Clustering & Diagnostics
- Implementation: `faiss.contrib.e_means.QuantizedEmeans(quantizer=None, native)` (`spherical=True`, `k=40`, `nepochs=5`, `seed=1234`), `0.39s` total, `0` empty clusters, `11` cluster revivals, cluster sizes `[89, 511]` (median `234.5`), `train` vs `final` assignment agreement **`99.40%`** (`60` updated labels).
- **Clustering stability (3 seeds `[1234, 2345, 3456]`):** Mean pairwise ARI = **`0.6358`**.
- **Cluster vs. Metadata Alignment:**
  - `source`: `NMI = 0.2913`, `ARI = 0.0592`, `purity = 0.7230` (with **`49.09%`** missing/`unknown` source metadata upstream).
  - `category`: `NMI = 0.0343`, `ARI = 0.0002`, `purity = 0.9658` (**`96.58%`** missing/`unknown` upstream — confirms `source` is the appropriate primary grouping metadata, and highlights the upstream metadata limitation).
- **Appendix Lloyd Sanity Check (`n=5000, k=40`):** Official e-means (`5` epochs) achieved mean final loss **`0.4640`** in **`0.05s`** vs. `faiss.Kmeans` Lloyd (`25` iters) **`0.4623`** in **`0.08s`**.

### Supervised Target-Token Budget & Selection Diagnostics (`15%` Budget = `307,655` Target Tokens)

| Strategy (3-Seed Mean) | Examples | Supervised Target Tokens | Residual Tokens | Cluster Cov. | Source Entropy | Near-Dup Rate (`>0.95`) |
|---|---:|---:|---:|---:|---:|---:|
| **A: Random** | `1,487` | `307,482` | `173` (`0.06%`) | `100.0%` | `1.691` | `0.54%` (`4–10` pairs) |
| **B: Cluster-Balanced** | `1,785` | `307,336` | `319` (`0.10%`) | `100.0%` | `1.502` | `0.82%` (`6–20` pairs) |
| **C: Diversity-Aware** | `1,622` | `307,352` | `303` (`0.10%`) | `100.0%` | `1.613` | **`0.00%`** (`0` pairs) |

- **Pairwise Seed-0 Jaccard Overlaps:** `A vs B = 0.0890` (`265` shared), `A vs C = 0.0916` (`258` shared), `B vs C = 0.1102` (`337` shared) — confirming materially distinct training sets under the identical target-token budget.
- **Manual Inspection of Strategy C (`strategy_c_inspection_samples.json`):** Inspected 25 randomly sampled Strategy C selections; instructions are clean, coherent, and diverse (math, coding, translation, QA, roleplay, extraction) with centroid distances in `[0.118, 0.364]` and no corrupted outliers.
- **Diagnostic Note on Source Entropy:** Because `"unknown"` accounts for `49.1%` of OpenHermes-2.5 (spanning many heterogeneous SlimOrca/ShareGPT clusters with shorter responses), equalizing target-token quotas across clusters increases example count from `"unknown"` while reducing over-concentration in long-response `glaive-code-assist` clusters.

---

## 4. Stage 3 Fine-Tuning Pilot Findings (`25,000` Target-Token Short Pilot)

*Note: Stage 3 is a short-budget engineering validation run on 1 seed (`seed=0`), NOT a main experimental claim.*

| Pilot Run | Supervised Target Tokens | Train Loss (Init → Final) | Checkpoint Reload Diff | Overall Held-Out NLL (`ppl`) | Macro Held-Out NLL (8 sources `>=30`) | Train Time | Peak VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| **R0: Base `Qwen2.5-0.5B`** | `0` | — | — | `1.0705` (`2.92`) | `0.9862` | — | `1.12 GB` |
| **`pilot_random_seed0`** | `24,791` | `1.3000 → 0.8542` | `0.00e+00` | `1.0062` (`2.74`) | `0.9145` | `47.6s` | `1.70 GB` |
| **`pilot_cluster_balanced_seed0`** | `24,990` | `1.8160 → 1.0036` | `0.00e+00` | `0.9999` (`2.72`) | `0.9137` | `88.5s` | `1.70 GB` |

- **Paired Pilot Comparison (`B - A`, seed 0, 1,500 held-out examples, eval-set bootstrap noise only):**
  - Overall NLL diff: `-0.0064` (95% CI `[-0.0077, -0.0051]`)
  - Macro NLL diff: `-0.0008` (95% CI `[-0.0028, +0.0009]`)
- **All engineering gates passed:** loss decreased cleanly, zero NaN/Inf gradients, exact bit-for-bit checkpoint reload (`0.00e+00`), low peak VRAM (`1.70 GB` via backbone + 128-token chunked `lm_head` projection), and all 8 figures generated from saved artifacts.

---

## 5. Main Experiment Compute Estimate for Google Colab

- Measured pilot throughput on RTX 2050 (`4 GB`, `micro_bs=1`): `520.5` supervised target tokens/sec (`~205.9` avg target tokens/example).
- Main experiment (`150,000`-example pool, `15%` budget ≈ `4.63M` target tokens/run; 9 main runs + R1 3× = `~55.6M` supervised training tokens):
  - Local 4 GB RTX 2050: `~29.7 hours` (not recommended locally).
  - **Google Colab A100 (40/80 GB) / H100 / RTX PRO 6000** (`micro_bs=4, grad_accum=8`, ~6×–15× faster): **`~2.0 to 5.0 hours` total** across all 11 runs, with automatic checkpoint/result resume on Google Drive if a Colab session disconnects.

---

## 6. Unit Test Verification & Reproducibility Checklist

- **Unit tests (`pytest -v`):** **13 passed, 0 failed, 0 skipped** (`test_data.py`, `test_token_budget.py`, `test_selection.py`, `test_clustering.py`, `test_metrics.py`).
- **Exact commands to reproduce in Colab + Google Drive:**
  1. Upload `emeans-openhermes-selection/` to Google Drive (`MyDrive/emeans-openhermes-selection/`) or push to GitHub and set `GITHUB_REPO_URL` in the notebooks.
  2. Run `notebooks/01_environment_data.ipynb` → `05_analysis.ipynb` in order with `STAGE = "pilot"` first to verify Colab GPU + Drive persistence.
  3. Switch `STAGE = "main"` (frozen hypotheses H1–H4 in `configs/main.yaml`) and run Notebooks `01` → `05` in order.
  4. Or via CLI/Docker:
     ```bash
     pytest -v
     python scripts/run_pilot.py --config configs/pilot.yaml --stage all
     python scripts/run_experiment.py --config configs/main.yaml
     python scripts/export_results.py --config configs/main.yaml
     ```
