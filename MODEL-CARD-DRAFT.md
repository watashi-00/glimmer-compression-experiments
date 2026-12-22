---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
tags:
  - aqlm
  - quantization
  - gguf-alternative
---

# Muse Glimmer 1.5 30B AQLM 2x8 (draft, not published)

AQLM-style additive-codebook quantization of Meta's Muse Glimmer 1.5 30B,
targeting consumer GPUs with 6-8 GB of VRAM. Text tower only; the vision
tower is not included.

## Method

- Source weights: `meta-models/Muse-Glimmer-1.5-30B` BF16 (Apache 2.0),
  quantized from the original checkpoint, not requantized from a GGUF.
- Sequential layer-wise calibration: hidden states propagate through the
  BF16 model, each linear layer is quantized with inputs produced by the
  already-quantized sublayers.
- Diagonal-Hessian weighting: h_j = mean(x_j^2) over calibration tokens;
  objective sum_j h_j (w - w_hat)^2. The runtime folds 1/sqrt(h) into the
  input vector.
- Additive codebooks M=2, group size 8, 256 entries per codebook:
  2.0 bits/weight on all linear layers and lm_head. Per-output-row fp16
  scale. Embedding stored int8 per row.
- Calibration data, original artifact: the calibration code concatenated
  all texts and kept only the first 4,096 token ids. The synthetic
  `calib.txt` (Java/Luau/chat/prose) alone tokenized to 5,657 tokens, so
  the llama.cpp sources and additional synthetic prose never entered
  calibration. No private data.
- Calibration data, corrected run: eight 512-token sequences, one per
  source: four quarters of `calib.txt`, `muse-glimmer.cpp`,
  `muse_glimmer.py`, the llama.cpp README, and additional synthetic
  PT-BR/EN prose. Source token counts reported by the quantizer: 1,613,
  1,401, 1,427, 1,216, 2,758, 2,250, 2,067, and 946.
- Artifact size: 8.06 GB total, ~2.31 bits/weight averaged over the
  27.90B text parameters.

## Measured results (corrected protocol)

Hardware: i7-13620H, 32 GB RAM, RTX 4050 Laptop 6 GB VRAM, Ubuntu 26.04.
Runtime: custom CPU+GPU LUT runtime (not llama.cpp; GGUF loaders cannot
read this format). Tensor split: ~10% of linear rows on CPU, rest on GPU,
VRAM used 6.06 GB of 6.14 GB (split 0.10, 45% of lm_head rows on CPU).

| Model | Size | Held-out PPL | Top-1 vs Q4_K | Decode tok/s |
|---|---|---|---|---|
| Q4_K GGUF (INT4) | 15.7 GB | 2.2529 | reference | ~5.0 |
| IQ2_XXS_S GGUF | 7.95 GB | 2.6972 | 87.35% (891/1,020) | 7.4-8.0 bench |
| This AQLM 2x8, original calibration | 8.06 GB | 3.9823 | 76.76% (783/1,020) | 6.4-7.6 |
| This AQLM 2x8, corrected calibration | 8.06 GB | 4.0847 | 75.88% (774/1,020) | 6.43-6.57 |

Correction: the first AQLM evaluation scored 2,044 targets including
early chunk positions without restoring BOS, which is not the
`llama-perplexity` protocol. Its 4.836 held-out PPL and 3.390 corpus PPL
are not comparable with the GGUF values and were not remeasured for the
corpus. The table above uses the corrected protocol for every model:
same 2,048 held-out tokens, BOS at chunk starts, positions 256 through
510 scored, 1,020 targets.

**Honest status: both AQLM artifacts are worse than the existing IQ2
GGUF in quality at the same size, and not faster. Neither is ready to
publish as a useful model.** It is kept as a research artifact
showing that naive M=2 AQLM with 4k calibration tokens does not beat
mature GGUF quants on this architecture. Quality work needed before
any release: larger calibration set, PV-tuning of scales/codebooks,
M=3 on sensitive matrices (attention output, FFN down, lm_head).

PPL protocol: same held-out text and tokenization for every model,
512-token chunks with BOS restored at chunk starts and only positions
256 through 510 scored, matching `llama-perplexity`. Desktop was in use
during decode measurements; expect variance.

## Limitations

- Text only: no vision tower, no multimodal input.
- Custom runtime required; no llama.cpp/GGUF compatibility yet.
- Prefill is token-by-token (no batched prefill), so prompt processing
  runs at decode speed.
- Greedy generation can fall into repetition on code prompts; quality is
  below the Q4_K reference.
- Calibration set is small (4,096 tokens) and skewed to code/PT-BR;
  quality on other domains is unmeasured.
- Context tested up to 512 tokens in the split configuration; longer
  contexts need more VRAM for KV cache or a larger CPU split.

## What third parties need to run it

- The custom runtime source (runtime.cu) built with nvcc for sm_89 or
  adapted, plus the model directory. No packaged binary yet.
- A tokenizer from the base model (tokenizer.json) to encode prompts;
  the runtime currently takes token ids.
- ~8 GB disk, 32 GB RAM recommended, NVIDIA GPU with 6 GB VRAM for the
  measured configuration; 8 GB cards can hold a larger GPU share.

## License and attribution

Base model: Muse Glimmer 1.5 30B by Meta, Apache License 2.0.
This quantization is a derivative work distributed under the same
license. No endorsement by Meta is implied.
