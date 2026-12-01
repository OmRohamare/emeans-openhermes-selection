# Results Summary: emeans-openhermes-pilot-v3 (`pilot`)

## Co-Primary Outcomes (Overall & Macro-Averaged Held-Out Target-Token NLL)

| Strategy / Reference | Runs | Overall NLL (Mean ± SD) | Overall Per-Seed | Macro NLL (Mean ± SD) | Macro Per-Seed |
|---|---:|---|---|---|---|
| `cluster_balanced` | 1 | 0.9999 ± 0.0000 | 0.9999 | 0.9137 ± 0.0000 | 0.9137 |
| `random` | 1 | 1.0062 ± 0.0000 | 1.0062 | 0.9145 ± 0.0000 | 0.9145 |
| `R0_base` | 1 | 1.0705 ± 0.0000 | 1.0705 | 0.9862 ± 0.0000 | 0.9862 |

## Paired Differences & Paired Bootstrap 95% CIs

*Note: Paired bootstrap CIs capture held-out evaluation-set noise only, not training or clustering variance.*

| Comparison | Seed | Overall NLL Diff (95% CI) | Macro NLL Diff (95% CI) |
|---|---|---|---|
| `cluster_balanced_vs_random` | `seed_0` | -0.0064 [-0.0077, -0.0051] | -0.0008 [-0.0027, +0.0009] |

## Pre-Registered Hypotheses (H1–H4)

| ID | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| **H1** | Cluster-balanced (B) lowers macro-averaged held-out NLL vs random (A). | **inconclusive** | Mean diff=-0.0008; seed_0: -0.0008 [-0.0027, +0.0009] |
| **H2** | Cluster-balanced (B) does not lower overall held-out NLL vs random (A). | **not supported** | seed_0: -0.0064 [-0.0077, -0.0051] |
| **H3** | Diversity-aware (C) lowers macro-averaged held-out NLL vs cluster-balanced (B). | **inconclusive** | Required paired runs not completed. |
| **H4** | Both B and C increase source coverage and unique-instruction rate vs A across all seeds. | **not supported** | s0: H_src(A=1.711, B=1.502, C=1.611), uniq(A=1.0000, B=1.0000, C=1.0000); s1: H_src(A=1.707, B=1.525, C=1.602), uniq(A=1.0000, B=1.0000, C=1.0000); s2: H_src(A=1.655, B=1.479, C=1.625), uniq(A=1.0000, B=1.0000, C=1.0000) |
