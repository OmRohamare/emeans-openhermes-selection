# E-Means-Guided Data Selection for Efficient LLM Fine-Tuning

Reproducible ML research project testing whether instruction data selection using Meta FAIR's official **e-means** clustering (`faiss.contrib.e_means`, [arXiv:2611.09501](https://arxiv.org/abs/2611.09501)) improves held-out performance of a fine-tuned small language model (`Qwen/Qwen2.5-0.5B`, LoRA) under an identical **supervised target-token budget**, compared with uniform random selection.

> **Primary execution environment:** Google Colab (A100 / H100 / L4 / RTX PRO 6000) with **Google Drive** persistent storage for dataset caches, embeddings, clustering outputs, selection manifests, checkpoints, and MLflow logs.

---

## 1. Research Question

**Primary question:** Does selecting fine-tuning data with e-means clustering improve held-out language-model performance—measured by both **overall** and **macro-averaged (per-source)** held-out target-token NLL—compared with uniform random selection when every strategy receives the exact same number of supervised target tokens?

**Secondary questions:**
1. Does cluster-balanced selection increase the diversity of selected instructions?
2. Does diversity-aware selection change held-out loss relative to cluster-balanced selection?
3. How much do results vary across seeds, and which sources of variance do the seeds capture?
4. How do strategies differ in source and category coverage and in per-source held-out loss?

*Scope note:* This study evaluates data selection using e-means. It is not a general comparison of clustering algorithms and does not claim e-means is superior to k-means for clustering.

---

## 2. Pre-Registered Hypotheses & Decision Rules

*Frozen in [`configs/main.yaml`](configs/main.yaml) and [`reports/hypotheses.md`](reports/hypotheses.md) prior to any main run.*

Because uniform random selection reproduces the held-out source distribution by construction, cluster-based strategies are expected to be at a disadvantage on overall held-out NLL and potentially ahead on macro-averaged (per-source) NLL.

| ID | Hypothesis | Outcome Supporting It |
|---|---|---|
| **H1** | Cluster-balanced selection (B) lowers macro-averaged (per-source) held-out loss relative to random (A). | Paired difference in macro NLL `(B - A)` is negative and its paired bootstrap 95% CI excludes zero. |
| **H2** | Cluster-balanced selection (B) does not lower overall held-out loss relative to random (A). | Paired difference in overall NLL `(B - A)` is `>= 0`, or its paired bootstrap 95% CI includes zero. |
| **H3** | Diversity-aware selection (C) lowers macro-averaged held-out loss relative to cluster-balanced selection (B). | Paired difference in macro NLL `(C - B)` is negative and its paired bootstrap 95% CI excludes zero. |
| **H4** | Both cluster-based strategies (B and C) increase source coverage and unique-instruction rate relative to random (A). | Both coverage and uniqueness diagnostics exceed random (A) across all training seeds (`0, 1, 2`). |

---

## 3. Experimental Design & Seed Semantics

- **Dataset:** `teknium/OpenHermes-2.5` (pinned revision `b82037821055c377bed0d495e72e46de3bc72e84`, 1,001,551 rows). Because rows are ordered by `source` upstream, the full corpus is permuted with `dataset_split_seed=42` before carving out the held-out split (`10,000` main / `1,500` pilot) and candidate pool (`150,000` main / `10,000` pilot).
- **Leakage control:** Held-out split is created *before* embedding, clustering, or selection. Exact normalized instruction duplicates and near-duplicates with cosine similarity `> 0.95` to any held-out instruction are removed from the candidate pool, with counts logged at every filtering stage.
- **Embeddings:** `BAAI/bge-small-en-v1.5` (pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-d, L2-normalized), cached on Google Drive with SHA-256 fingerprint.
- **Official E-Means:** `faiss.contrib.e_means` from `faiss-cpu==1.16.0` (upstream commit `b14b3d693161c7b1cbc5f2e398c8234b42b04c8b`), `k=200` (main) / `k=40` (pilot), `nepochs=5`, `spherical=True`. Because `em.train(x)` returns moving last-pass labels, exact final-centroid assignments are always computed via `em.assign(x)` and stored distinctly from training-time assignments.
- **Strategies (equal supervised target-token budget = 15% of candidate pool):**
  - **A. Random:** Uniform random selection.
  - **B. E-Means Cluster-Balanced:** Target-token quotas proportional to $\sqrt{n_c}$ across non-empty clusters with redistribution when clusters exhaust.
  - **C. E-Means Diversity-Aware:** Same cluster quotas as B, plus within-cluster farthest-first cosine traversal restricted to a trusted region (`centroid distance <= 90th pct` and `instruction length <= 95th pct`).
- **Reference Points:**
  - **R0:** Base `Qwen/Qwen2.5-0.5B` (no fine-tuning) evaluated on the identical held-out set.
  - **R1:** Larger-budget random run (`3x` main supervised token budget = 45% of candidate pool) showing the scale of improvement bought by more data.
- **Model & Fine-Tuning:** `Qwen/Qwen2.5-0.5B` (pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`), bf16 LoRA (`r=16, alpha=32`), official ChatML template, response-only loss masking (`labels = -100` on prompt/header tokens), fixed hyperparameters across all strategies.
- **Seed Semantics:**
  - `clustering_seed = 1234`: Single e-means run shared across all strategies and training seeds. Separate 3-seed stability check (`[1234, 2345, 3456]`) reports pairwise ARI without fine-tuning.
  - `training_seeds = [0, 1, 2]`: Control (a) Strategy A sampling, (b) Strategy B/C tie-breaking & within-cluster sampling/medoid init, and (c) LoRA initialization & data order.
  - *Not captured by training seeds:* clustering variance and held-out sampling variance. Paired bootstrap CIs capture evaluation-set noise only.

---

## 4. Running in Google Colab + Google Drive (Recommended)

1. Push this repository to GitHub (or upload the `emeans-openhermes-selection/` folder directly to `MyDrive/emeans-openhermes-selection/`).
2. Open the notebooks in order in **Google Colab** (with a GPU runtime — A100, H100, L4, or RTX PRO 6000 recommended for the main run):
   1. `notebooks/01_environment_data.ipynb` — Mount Drive, detect GPU, run Stage 1 smoke test, build & cache cleaned dataset + held-out split.
   2. `notebooks/02_embeddings_clustering.ipynb` — Extract/cache BGE embeddings, apply cosine `> 0.95` leakage filter, run official e-means, clustering stability ARI check, and appendix Lloyd sanity check.
   3. `notebooks/03_selection.ipynb` — Run Strategies A, B, C across seeds `[0, 1, 2]` + R1 under exact supervised target-token budgets; verify determinism, overlap, diagnostics, and inspect Strategy C samples.
   4. `notebooks/04_finetuning.ipynb` — Run R0, 9 main runs (3 strategies × 3 seeds), and R1 with checkpoint reload verification, held-out evaluation, MLflow logging on Drive, and automatic resume if Colab disconnects.
   5. `notebooks/05_analysis.ipynb` — Aggregate saved results, evaluate hypotheses H1–H4, generate all essential figures, and export summary tables.
3. Run the **pilot** first by keeping `STAGE = "pilot"` at the top of each notebook. Once pilot checks pass, switch to `STAGE = "main"` to execute Stage 4 & Stage 5.

All caches, manifests, checkpoints, and MLflow runs persist under:
`/content/drive/MyDrive/emeans-openhermes-selection/` (configurable via `EMEANS_DRIVE_ROOT`).

---

## 5. Local Development, Unit Tests & CLI

```bash
# Install dependencies (keep your existing CUDA PyTorch)
pip install -r requirements.txt

# Run unit tests
pytest -v

# Run pilot stages via CLI
python scripts/run_pilot.py --config configs/pilot.yaml --stage all

# Run main experiment via CLI (supports automatic resume)
python scripts/run_experiment.py --config configs/main.yaml

# Export aggregated results, hypothesis table, and plots from saved metrics
python scripts/export_results.py --config configs/main.yaml
```

---

## 6. Repository Structure

```text
emeans-openhermes-selection/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── Dockerfile
├── configs/
│   ├── pilot.yaml
│   └── main.yaml
├── notebooks/
│   ├── 01_environment_data.ipynb
│   ├── 02_embeddings_clustering.ipynb
│   ├── 03_selection.ipynb
│   ├── 04_finetuning.ipynb
│   └── 05_analysis.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── embeddings.py
│   ├── clustering.py
│   ├── token_budget.py
│   ├── selection.py
│   ├── train.py
│   ├── evaluate.py
│   ├── tracking.py
│   └── analysis.py
├── tests/
│   ├── test_data.py
│   ├── test_selection.py
│   ├── test_token_budget.py
│   └── test_metrics.py
├── scripts/
│   ├── run_pilot.py
│   ├── run_experiment.py
│   └── export_results.py
├── results/
└── reports/
```
