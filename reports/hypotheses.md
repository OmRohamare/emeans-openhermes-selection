# Pre-Registered Hypotheses & Decision Rules

*Frozen prior to executing any main experiment runs. Do not modify after viewing results.*

## Research Question
Does selecting fine-tuning data with official Meta FAIR **e-means** clustering (`faiss.contrib.e_means`, `k=200`) improve held-out language-model performance of `Qwen/Qwen2.5-0.5B` (LoRA, bf16) measured by **overall** and **macro-averaged (per-source)** held-out target-token NLL, compared with uniform random selection under an identical supervised target-token budget (15% of the 150,000-example OpenHermes-2.5 candidate pool)?

Because uniform random selection matches the held-out source distribution by construction, cluster-balanced selection is expected to trade off overall held-out NLL in favor of better performance on underrepresented sources (lower macro-averaged NLL). This is stated as an explicit hypothesis below, not a foregone conclusion.

## Hypothesis Table

| ID | Hypothesis | Primary Metric | Decision Rule for Support | Status |
|---|---|---|---|---|
| **H1** | Cluster-balanced selection (B) lowers macro-averaged (per-source) held-out loss relative to random (A). | Macro-averaged held-out NLL across sources with `n >= 200` | Paired difference `(B - A)` is negative AND paired bootstrap 95% CI excludes zero. | *Pending main experiment* |
| **H2** | Cluster-balanced selection (B) does not lower overall held-out loss relative to random (A). | Overall held-out target-token NLL | Paired difference `(B - A)` is `>= 0`, OR its paired bootstrap 95% CI includes zero. | *Pending main experiment* |
| **H3** | Diversity-aware selection (C) lowers macro-averaged held-out loss relative to cluster-balanced selection (B). | Macro-averaged held-out NLL across sources with `n >= 200` | Paired difference `(C - B)` is negative AND paired bootstrap 95% CI excludes zero. | *Pending main experiment* |
| **H4** | Both cluster-based strategies (B and C) increase source coverage and unique-instruction rate relative to random (A). | Source coverage (entropy / active sources) & unique-instruction rate | Both diagnostics strictly exceed random (A) across all three training seeds (`0, 1, 2`). | *Pending main experiment* |

## Seed & Uncertainty Semantics
- **Clustering seed (`1234`)**: Fixed once across the full candidate pool so all strategies and training seeds share identical centroids and final-centroid assignments. Clustering stability is measured separately via pairwise ARI across seeds `[1234, 2345, 3456]` without fine-tuning.
- **Training seeds (`0, 1, 2`)**: Control Strategy A uniform sampling, Strategy B/C within-cluster sampling and tie-breaking, LoRA initialization, and training batch order.
- **Not captured by training seeds**: Clustering variance and held-out sampling variance.
- **Paired bootstrap CIs**: Quantify evaluation-set (held-out example) uncertainty only—not training/seed variance. With 3 seeds, differences are described conservatively as suggestive unless consistent across seeds and statistically clear.
