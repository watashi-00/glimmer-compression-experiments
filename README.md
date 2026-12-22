# Glimmer Compression Experiments

> **This project did not reach its goal.** The aim was to run Muse
> Glimmer 1.5 30B fast within a 6 GB VRAM budget, with 8 GB as a
> secondary target. None of the approaches measured here got there with
> acceptable quality, and the project is closed.
>
> Everything that was tried is documented in this repository anyway:
> each process, gate, number and verdict, including the negative
> results. It is kept here for anyone who wants to continue from this
> point or bring a new idea. If you see a route these measurements
> missed, or want to pick one of them up, open an issue.

Measured attempts to run Muse Glimmer 1.5 30B, a dense model, fast on a
notebook with an i7-13620H, 32 GB of RAM and an RTX 4050 with 6 GB of VRAM.
Primary budget: 6 GB of VRAM. Secondary budget: 8 GB.

This repository records what was tried, the numbers measured, and the
verdict of each gate. The headline result is negative: this model has no
removable structure in any dimension measured, and the final AQLM artifact
lost to the existing IQ2 quant in quality at the same size. The work is
kept because the measurements eliminate whole approaches with data.

## Baselines measured

- RAM bandwidth (copy, 16 threads): 46.1 GB/s. Decode is bound by bytes
  read per token.
- Q4_K, 15.7 GB, CUDA, 18 layers offloaded: about 5.0 tok/s decode,
  lossless reference.
- IQ2_XXS_S, 7.95 GB, Vulkan, 36 layers offloaded: 7.4 to 8.0 tok/s in
  llama-bench, top-1 agreement about 81.5% against BF16 per the source
  repo card, against about 94% for the official INT4.
- DFlash-2 speculative decoding did not help on this machine in either
  backend. Verification becomes compute bound on the CPU.

## Gates

### 1. FFN activation sparsity: failed

SwiGLU activation magnitude per neuron, 52 layers, four prompts (Java,
Luau, PT-BR chat, English prose), nearly identical results across prompts.
41% of neurons concentrate 80% of the activation mass, 56% for 90%, 67%
for 95%. Keeping the top 20% loses 44% of the mass. The distribution is
not skewed, so PowerInfer style sparsity does not apply.
Code: `ffn-profile.cpp`. Data: `ffn-profile-raw.csv`,
`ffn-profile-summary.json`.

### 2. Zero-shot layer pruning: failed

Layer redundancy ranked by cosine similarity between block input and
output. The most redundant layer still has a relative update norm of
0.41, far from identity. Skipping layers by ranking: 3.8% skipped raises
perplexity 1.05x, 9.6% raises it 1.25x, 19.2% raises it 1.93x and
generation collapses into repetition, 30.8% is 5.8x. Tolerable zero-shot
pruning is only about 4 to 6%.
Code: `prune-exp.cpp`, `apply-prune-patch.py`. Data:
`prune-importance.csv`, `prune-summary.json`, `prune-generations.txt`.

### 3. Dense to MoE upcycling: failed

Design in `GLIMMER-MOE.md`: 10% shared expert plus 8 routed experts,
top-2, 32.5% of the FFN active per token. The routing gate measured how
much activation mass an oracle router captures, which is the ceiling for
any learned router. Oracle top-2 of 8 experts plus 10% shared, 33.2% of
the FFN active, captures 43.5% of the mass. The gate was 85 to 90%, with
a floor of 75%. The oracle also loses to static neuron selection at the
same active fraction, 46.1%. There is no exploitable coactivation
structure.
Code: `moe-viability.cpp`, `moe-validate.cpp`. Data: `moe-results.csv`,
`moe-per-layer.csv`, `moe-validate.csv`.

### 4. Recovery training gate: partial, plateaus far from base

Run on Kaggle with 2x Tesla T4, using a dense Qwen3-4B proxy with the
same protocol, since the 30B model does not fit the gate. LoRA r=64 plus
cross-entropy on 1M tokens. Pruning 17% (8 GB target): perplexity from
102.8 to 17.4 against a base of 14.1, 1.24x. Pruning 30% (6 GB target):
from 959.1 to 28.3, 2.01x. Recovery is fast in the first half million
tokens, then flattens. Cheap recovery reorganizes the function partially
but does not restore it.
Design: `RECOVERY-GATE.md`. Code: `recovery/gate.py`,
`recovery/smoke.py`. Data: `recovery/results.json`.

### 5. AQLM from BF16: quality gate failed

Requantizing from Q4_K compounds error: a mixed precision variant at
7.98 GiB decoded at 11.58 tok/s but with perplexity 3.26 against 2.56
for the existing IQ2. AQLM was then implemented from the official BF16
checkpoint: layer-wise sequential calibration, diagonal Hessian
weighting, additive codebooks 2x8 at 2.0 bits per weight on linear
layers and lm_head, int8 embedding, text only. Artifact: 8.06 GB. A
custom codebook LUT runtime with CPU and GPU split decoded at 5.3 to
5.8 tok/s in v1 and 6.4 to 7.6 tok/s in v2 after kernel work (exact GPU
arena, 2 rows per thread, int8 LUT on CPU, pinned memory overlap). The
9 tok/s target was not reached; the remaining bottleneck is scalar LUT
lookups on the CPU side of the split.

Correction to the first evaluation: the original AQLM run did not use an
identical protocol. `llama-perplexity` replaces the first token of each
512-token chunk with BOS when the vocabulary requests it and scores only
positions 256 through 510, for 255 targets per chunk. The first AQLM run
scored 2,044 targets over four chunks, including early positions with
little context and without restoring BOS at chunk starts. Its 4.836
held-out PPL is therefore not comparable with the GGUF results.

With the protocol corrected, on the same 2,048 held-out tokens and
1,020 scored targets:

| Model | Size | Held-out PPL | Top-1 vs Q4_K |
|---|---:|---:|---:|
| Q4_K | 15.7 GB | 2.2529 | reference |
| IQ2 | 7.95 GB | 2.6972 | 87.35% (891/1,020) |
| AQLM 2x8, original calibration | 8.06 GB | 3.9823 | 76.76% (783/1,020) |
| AQLM 2x8, corrected calibration | 8.06 GB | 4.0847 | 75.88% (774/1,020) |

The corrected-calibration artifact decoded at 6.43 and 6.57 tok/s in two
48-token runs with the desktop in use, consistent with the previous
6.4 to 7.6 tok/s range. It did not improve quality. Both AQLM artifacts
remain above the 3.2 PPL threshold set for investing in full covariance,
beam search, and a larger calibration set, so the AQLM line remains
closed under that criterion.

The earlier corpus PPL for AQLM, 3.390, used the same flawed scoring
positions and should not be compared with the GGUF corpus values. It was
not remeasured in this correction pass.

Calibration correction: the original calibration code concatenated all
calibration texts and kept only the first 4,096 token ids. The synthetic
`calib.txt` alone tokenized to 5,657 tokens, so the llama.cpp sources
and the additional synthetic prose listed in the first documentation
never entered calibration. The original artifact was calibrated only on
the first 4,096 tokens of `calib.txt`. The corrected run used eight
512-token sequences, one per source: four quarters of `calib.txt`,
`muse-glimmer.cpp`, `muse_glimmer.py`, the llama.cpp README, and the
additional synthetic PT-BR/EN prose. The quantizer reported all eight
sources with token counts 1,613, 1,401, 1,427, 1,216, 2,758, 2,250,
2,067, and 946. This corrected calibration produced worse held-out PPL
than the original artifact, 4.0847 against 3.9823.

At the same size, both AQLM artifacts are worse in quality than the
existing IQ2 and not faster. Likely causes: calibration of only 4,096
tokens, no PV-tuning, uniform M=2 including sensitive matrices, int8
embedding. No model was published and no generic runtime was built,
because the numbers did not support either.
Detail: `AQLM.md`, `MODEL-CARD-DRAFT.md`. Code: `aqlm-real/quantize.py`,
`aqlm-real/eval_prep.py`, `aqlm-real/runtime.cu`,
`aqlm-real/runtime-v2.cu`.

## Repository layout

- `PLAN.md`: full chronological log of the project, in Portuguese, with
  every experiment, number and verdict.
- `GLIMMER-MOE.md`: MoE upcycling design and routing gate.
- `RECOVERY-GATE.md`: recovery training gate design and projection.
- `AQLM.md`: AQLM implementation, runtime and evaluation, including
  the protocol correction.
- `MODEL-CARD-DRAFT.md`: unpublished model card draft, kept for the
  record, including the honest verdict.
- `prompts/`: synthetic calibration and evaluation prompts (Java, Luau,
  PT-BR chat, English prose). No private data.
- Root `*.cpp`, `*.csv`, `*.json`: gate code and measured data.
- `aqlm-real/`: quantization and runtime code.
- `recovery/`: Kaggle recovery gate code and results.

Model weights are not in this repository. The BF16 checkpoint, GGUF
quants and the AQLM artifact live outside it.

## Status

Closed on 2026-12-21. Reopening any line here requires new evidence, not
a retry of the same recipe. The remaining route that does not depend on
compressing this model is a cascade: a small model in front, Glimmer as
escalation.
