# E000031 — Does Muon help structured (non-dense) head layers?

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000031 |
| Techniques | Muon, orthogonalized optimizers, Walsh-Hadamard transform, quaternion layers, log-domain layers, max-plus layers, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Muon is a +5.82 pp improvement for the max-plus head (79.91% to 85.74%, d = 4.3, Holm p < 0.0001, 10 seeds), the one non-dense family where the AdamW arm trains badly; For the Walsh-Hadamard, quaternion and mixed log-domain heads Muon is equivalent to AdamW within +-1.0 pp (TOST), so the choice of optimizer does not matter for them in this setup; Muon does not diverge in any of the 100 final runs and the quaternion head with Muon is the best arm (89.35%) / − Muon does not improve any head that already trains well (WHT 0.00, quaternion +0.34, log-domain -0.24, dense -0.35 pp); The max-plus head stays 3.2 pp behind the dense Muon head, so the gain closes only part of the gap and says little about its usefulness; Muon arms tune one more hyperparameter (lr_muon), and the max-plus AdamW learning rate (0.008) is near the upper edge of the searched range (0.01), so part of the +5.82 pp may be an under-tuned baseline; For the Walsh-Hadamard head Muon reduces to normalized momentum on 1 x n rows, not a matrix orthogonalization |
| Potential benefits | Tells us to keep AdamW for the structured heads that already train well and to try Muon when a structured layer trains badly with AdamW (max-plus here) |
| Processing time | 15:21:38 |
| Conclusion | H1 is supported only through the max-plus head: with 12 independent trials of 30 epochs per arm and 10 seeds, Muon improves the max-plus head by +5.82 pp on CIFAR-10 (95% CI [+4.47, +7.18], d = 4.3, Holm p < 0.0001), but that head stays 3.2 pp behind the dense Muon head and 3.5 pp behind the dense AdamW head, and its AdamW arm sits at the upper edge of the learning-rate range. For the Walsh-Hadamard (0.00 pp), quaternion (+0.34 pp), mixed log-domain (-0.24 pp) and dense heads (-0.35 pp) Muon is equivalent to AdamW within +-1.0 pp (TOST). One dataset, one small trunk, 30 epochs. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | optimization, structured neural network layers |
| Relevance at conclusion | 2.45 |
| Relevance at last commit | 2.45 |
| DOI (Zenodo) | [10.5281/zenodo.25643940](https://doi.org/10.5281/zenodo.25643940) (all versions); v1.0.0: [10.5281/zenodo.25643941](https://doi.org/10.5281/zenodo.25643941) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000031](https://huggingface.co/datasets/Vigomba/experimentsAI-E000031) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.45 · ERS at last commit: 2.45 · Total processing time: 15:21:38 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; arms ran in three parallel groups, so the wall time was about 6 h) · New experiment (queue of 2026-12-24) · Plan pre-registered by commit `ec98e27` (pushed to `origin/exp/E000031` before the first tuning run).

## 1. Intention and hypothesis

Muon (orthogonalized momentum) was designed for dense weight matrices. Earlier experiments of this repository used AdamW for the structured layers (Walsh-Hadamard E000002/E000013, quaternion E000009, mixed log-domain E000019, max-plus E000014) and Muon only for dense and ternary dense layers (E000005, E000011, E000028, E000029). This experiment asks whether the orthogonalizing update helps layers whose parameters are not one dense matrix, with the tensors that get Muon declared before the run (section 2.2).

- **Arms:** five head families (`dense`, `wht`, `quat`, `logmix`, `maxplus`) x two optimizers (AdamW, `_muon`): 10 arms.
- **Primary metric:** CIFAR-10 test accuracy after the last epoch, 10 seeds per arm.
- **Confirmatory family (Holm over 5, TOST margin ±1.0 pp):** Muon arm minus AdamW arm for each of the five families. The four non-dense families carry H1; `dense` is the reference that tells whether Muon works at all in this setup.
- **H1:** at least one non-dense family differs by at least 1.0 pp and is Holm-significant. **H0:** all four are equivalent within ±1.0 pp.
- **Exploratory (no correction):** each structured family against the dense head under the same optimizer; seconds per run.
- **Expectation written before the run:** small effects (E000011 and E000029 found Muon effects that changed sign with width); an equivalence margin of 1.0 pp is fixed before running.
- **Source of the question:** own limitation (Muon only tried on dense layers). Literature (two real searches, 2026-12-24): Muon is described for 2-D hidden weights, with documentation advising AdamW for 0/1-D tensors, embeddings and output layers; recent work extends orthogonalization to tensors (Teon) or mixes it with sign updates (OLion); the searches found no work applying Muon to Walsh-Hadamard, quaternion, log-domain or max-plus layers.

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train, 10 000 test), standardized, random crop (reflect pad 4) and horizontal flip. Tuning uses a 45k/5k split of the training set; final runs use all 50k and the test set.

### 2.2 Model and what Muon updates
Shared conv trunk (64-64-128-128, BatchNorm, ReLU, max-pool; about 0.29M parameters), a two-layer head `layer(128 -> 256) + BN + ReLU, layer(256 -> 256) + BN + ReLU`, then `Linear(256, 10)`. Only the head layer family differs.

| Family | Head layer | Tensors updated by Muon in the `_muon` arm |
|---|---|---|
| `dense` | Linear | the weight matrix |
| `wht` | D2 H D1 with fixed WHT H (E000002) | the learnable diagonals, each treated as a 1 x n row: orthogonalizing one row is a normalization, so this is momentum-normalized descent, a degenerate case flagged here |
| `quat` | quaternion linear (E000009), weight (4, out/4, in/4) | each of the 4 component matrices separately |
| `logmix` | half dense, half log-domain multiplicative units (E000019) | the dense weight and the log-domain exponent matrix; the input reparametrization a, c stays on AdamW |
| `maxplus` | max-plus y_j = max_i (x_i + W_ji) (E000014) | W |

In every Muon arm, the trunk, BatchNorm, biases, the final classifier and any tensor not listed stay on AdamW. Muon: Newton-Schulz 5 steps, momentum 0.95, Nesterov, decoupled weight decay, scale max(1, rows/cols)^0.5.

### 2.3 Training and tuning
AdamW + OneCycle (15% warm-up) for AdamW parameters, Muon with its own OneCycle schedule; batch 256, bf16 autocast, channels-last; 30 epochs for tuning and final runs. **12 random-search trials per arm with independent draws**; AdamW arms tune 3 hyperparameters (lr, weight decay, head init multiplier), Muon arms 4 (plus `lr_muon`, log-uniform [2e-3, 0.1]). Stage 1: 12 trials, tuning seed 1000; stage 2: best 3 trials re-run with seeds 1001, 1002 (own split each); winner = best mean validation accuracy. Ranges in `configs/search_space.yaml`.

### 2.4 Metrics
Primary: test accuracy (%) at the last epoch. Secondary: training seconds per run (runs of different arms may execute concurrently on the GPU; seconds are not a timing benchmark).

### 2.5 Statistics
Per arm mean ± std, 95% t-interval. Confirmatory: Welch two-sided, 95% CI, Cohen's d, Holm over 5, TOST ±1.0 pp. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive. All runs are in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000031-muon-non-dense-layers
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-10 (about 170 MB) on first use if `data/` is absent.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. **Deviation:** the first start of the run (three parallel groups) was stopped after 11 tuning files were written, because the owner's queue rule is one experiment at a time on the GPU while E000052 and E000057 were running; the run was restarted later with the same script and code, skipping the stored files (the tuning trials are independent files, so no result depends on the interruption). 280 runs: 120 tuning trials, 60 confirmation runs, 100 final runs; no final run diverged. Concurrency: arms ran in three parallel groups, so seconds per run are descriptive only.

### 3.1 Main result

| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dense | 10 | 89.27 ± 0.24 | [89.10, 89.43] | 113 | 0 | 89.08 / 87.60 |
| dense_muon | 10 | 88.92 ± 0.26 | [88.73, 89.11] | 137 | 0 | 89.02 / 86.80 |
| logmix | 10 | 89.09 ± 0.11 | [89.01, 89.16] | 71 | 0 | 89.04 / 88.47 |
| logmix_muon | 10 | 88.85 ± 0.21 | [88.70, 89.00] | 81 | 0 | 87.86 / 86.90 |
| maxplus | 10 | 79.91 ± 1.88 | [78.57, 81.26] | 204 | 0 | 79.42 / 76.30 |
| maxplus_muon | 10 | 85.74 ± 0.39 | [85.46, 86.02] | 227 | 0 | 85.40 / 82.37 |
| quat | 10 | 89.01 ± 0.22 | [88.86, 89.17] | 129 | 0 | 89.08 / 86.31 |
| quat_muon | 10 | 89.35 ± 0.19 | [89.21, 89.49] | 109 | 0 | 89.16 / 87.62 |
| wht | 10 | 88.16 ± 0.21 | [88.01, 88.31] | 118 | 0 | 88.60 / 86.80 |
| wht_muon | 10 | 88.16 ± 0.25 | [87.98, 88.34] | 191 | 0 | 87.98 / 85.64 |

Treatment minus baseline (accuracy points; Welch; Holm over 5 comparisons; TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| wht_muon_vs_wht | -0.00 | [-0.22, +0.22] | -0.02 | 0.9698 | 0.9698 | 0.0000 | yes |
| quat_muon_vs_quat | +0.34 | [+0.14, +0.53] | +1.63 | 0.0019 | 0.0075 | 0.0000 | yes |
| logmix_muon_vs_logmix | -0.24 | [-0.40, -0.08] | -1.42 | 0.0070 | 0.0181 | 0.0000 | yes |
| maxplus_muon_vs_maxplus | +5.82 | [+4.47, +7.18] | +4.28 | 0.0000 | 0.0000 | 1.0000 | no |
| dense_muon_vs_dense | -0.35 | [-0.58, -0.11] | -1.39 | 0.0060 | 0.0181 | 0.0000 | yes |

**Reading by the pre-registered rule** (Holm-significant and |Δ| ≥ 1.0 pp: difference; TOST significant: equivalent): max-plus (+5.82 pp) is a difference; Walsh-Hadamard, quaternion, mixed log-domain and dense are equivalent within ±1.0 pp (quaternion, log-domain and dense are Holm-significant but 0.24-0.35 pp). H1 (at least one non-dense family differs by at least 1.0 pp) is supported through the max-plus head alone; H0 (all four equivalent) is rejected.

### 3.2 Exploratory (uncorrected)

Exploratory comparisons (uncorrected; same columns except Holm)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|
| wht_vs_dense | -1.11 | [-1.32, -0.90] | -4.93 | 0.0000 | 0.8476 | no |
| quat_vs_dense | -0.25 | [-0.47, -0.04] | -1.11 | 0.0237 | 0.0000 | yes |
| logmix_vs_dense | -0.18 | [-0.36, -0.00] | -0.98 | 0.0481 | 0.0000 | yes |
| maxplus_vs_dense | -9.35 | [-10.70, -8.00] | -6.97 | 0.0000 | 1.0000 | no |
| wht_muon_vs_dense_muon | -0.76 | [-1.00, -0.52] | -2.97 | 0.0000 | 0.0269 | yes |
| quat_muon_vs_dense_muon | +0.43 | [+0.22, +0.65] | +1.88 | 0.0006 | 0.0000 | yes |
| logmix_muon_vs_dense_muon | -0.07 | [-0.29, +0.15] | -0.29 | 0.5245 | 0.0000 | yes |
| maxplus_muon_vs_dense_muon | -3.18 | [-3.50, -2.86] | -9.53 | 0.0000 | 1.0000 | no |

- The max-plus head is 9.35 pp (AdamW) and 3.18 pp (Muon) below the dense head; its AdamW learning rate (0.008) is near the upper edge of the searched range (0.01), so the AdamW max-plus arm may be under-tuned (`configs/best_maxplus.yaml`).
- The Walsh-Hadamard head is 1.11 pp below the dense head with AdamW and 0.76 pp with Muon; the quaternion head with Muon is the best arm (89.35%).

### 3.3 Negative and unexpected findings
- Muon gives no gain on the dense head either (−0.35 pp), unlike the +1.11 pp of E000057 on a CIFAR-100 head (different task and trunk: uncontrolled comparison, not a result).
- The one large effect is on the head that trains worst with AdamW, which points to conditioning or step-size scale for the max-plus parameters rather than to a general benefit of orthogonalization.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary initialization, mini-batch order and augmentation on one fixed train/test split; tuning seeds vary initialization and the 45k/5k split. The dataset is not varied.
- **Tuning.** 12 trials per arm with independent draws, 3 tuning seeds for the best 3, tuning as long as the final runs. Muon arms have one more tuned hyperparameter (lr_muon), an extra degree of freedom for Muon, declared and not corrected for. 12 random trials is a shallow search; a structured arm may be unlucky in its draw.
- **Degenerate Muon cases.** For `wht` the update is normalized momentum on vectors, not a matrix orthogonalization; `quat` orthogonalizes component matrices, not the full Hamilton block matrix; for `maxplus` and `logmix` the weight is not a linear map, so spectral-norm geometry has no motivation. A null result for these families is a result about this choice of tensors.
- **Compute.** Same epochs and batch size; Muon adds Newton-Schulz cost; the max-plus layer is slower than the others.
- **Concurrency.** Runs of several arms share the GPU; seconds per run are descriptive only.
- **Power.** 10 seeds per arm with SD about 0.15-0.3 pp (E000013-r2) give intervals narrower than the ±1.0 pp margin.
- **Multiple comparisons.** Holm over the 5 confirmatory comparisons; all else exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One dataset, one small trunk, the head only, 30 epochs.
- **Results-time caveats.** The max-plus comparison has a baseline with its best learning rate near the edge of the range and a Muon arm with one more tuned hyperparameter: the +5.82 pp may overstate what Muon adds to a well-tuned AdamW arm. The run was interrupted once and resumed (section 3).

### 3.5 Findings registered
- **F-122 (positive):** Muon improves the max-plus head by +5.82 pp (85.74% against 79.91%), with the caveats above.
- **F-123 (null):** Muon is equivalent to AdamW within ±1.0 pp for the Walsh-Hadamard, quaternion, mixed log-domain and dense heads.
- **F-124 (negative):** the max-plus head stays 3.2-9.4 pp behind the dense head.

## 4. Paper draft

**Abstract.** Muon was designed for dense 2-D weights, and our earlier structured-layer experiments used AdamW. We trained CIFAR-10 models with a shared conv trunk and a two-layer head from five families (dense, Walsh-Hadamard, quaternion, mixed log-domain, max-plus) with AdamW or Muon on the head tensors declared in advance, 12 independent tuning trials of 30 epochs per arm, the best 3 confirmed on 3 tuning seeds, and 10 final seeds. Muon was equivalent to AdamW within +-1.0 pp for the dense, Walsh-Hadamard, quaternion and log-domain heads. For the max-plus head, whose AdamW arm trained poorly (79.9%), Muon gave +5.8 pp (85.7%), still 3.2 pp behind the dense head.

**Discussion.** The orthogonalizing update is not a general improvement for small structured heads trained on CIFAR-10: wherever AdamW already trains the layer well, Muon changes accuracy by less than 0.4 pp. The exception is the max-plus layer, which AdamW trains poorly and where Muon recovers 5.8 pp; because the AdamW baseline is near the edge of its search range, the safe reading is that Muon is a more robust default for this layer, not that it beats a well-tuned AdamW.

**Conclusion.** On CIFAR-10 with a small trunk, keep AdamW for Walsh-Hadamard, quaternion and mixed log-domain heads; try Muon when a structured layer trains badly with AdamW.

## 5. Relevance score

Both dates: 2026-12-25. Hand computation: 0.25·2.5 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.5 = 0.625 + 0.750 + 0.450 + 0.125 + 0.150 + 0.350 = 2.450. ERS = **2.45** (N 2.5, E 3.0, R 3.0, TRL 3 -> T 1.25, A 1.0, C 3.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | Muon is documented for 2-D hidden weights and recent work extends orthogonalization to tensors (Teon 2601.23261) or mixes it with sign updates (OLion 2602.01105); the two 2026-12-24 searches (snippet-level) found no work applying Muon to Walsh-Hadamard, quaternion, log-domain or max-plus layers: a known optimizer on new layer types, not a new method. |
| E evidence | 3.0 | 10 seeds per arm, 10 arms, independent 30-epoch tuning draws with 3 tuning seeds, Holm over 5 with TOST within +-1.0 pp: one difference confirmed (max-plus +5.82 pp, d = 4.3, p < 0.0001) and four equivalences shown; scored 3.0 because it is one dataset and one trunk, Muon arms tune an extra hyperparameter, and the max-plus AdamW baseline sits at the edge of its learning-rate range. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit ec98e27); one-command script; CIFAR-10 downloads automatically; 15 h of summed run time (6 h wall) on one consumer GPU; the run was stopped once after 11 tuning files to run one experiment at a time and resumed from the stored files; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison of optimizers on a small CIFAR-10 model; the layers are research prototypes. |
| A applicability | 1.0 | Practical gain: none for heads that already train (Muon is equivalent to AdamW); the +5.8 pp for the max-plus head is a repair of a badly trained layer that remains 3 pp behind the dense head, not a usable gain on a standard benchmark. |
| C timeliness | 3.5 | Muon and orthogonalized optimizers are active topics (several 2026 papers in the searches); structured and max-plus layers are a niche. |

Search queries: "Muon optimizer applied to non-standard layers max-plus tropical log-domain neural network"; "Muon optimizer structured layers Walsh-Hadamard quaternion diagonal parameterization orthogonalized update".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000027 | 2.5 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.5 | 2.78 |
| E000027-r2 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.5 | 2.85 |
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| **E000031 (this)** | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
1. Delving into Muon and Beyond: Deep Analysis and Extensions (arXiv:2602.04669).
2. Teon: Tensorized Orthonormalization Beyond Layer-Wise Muon (arXiv:2601.23261).
3. OLion (arXiv:2602.01105).
4. E000013-r2, E000009, E000014-r2, E000019-r2 and E000011/E000029 (this repository), parents.
