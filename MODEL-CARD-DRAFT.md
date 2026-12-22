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
- Calibration data: 4,096 tokens of synthetic Java/Luau/TypeScript code,
  PT-BR/EN prose, and public llama.cpp sources. No private data.
- Artifact size: 8.06 GB total, ~2.31 bits/weight averaged over the
  27.90B text parameters.

## Measured results (to fill after clean evaluation)

Hardware: i7-13620H, 32 GB RAM, RTX 4050 Laptop 6 GB VRAM, Ubuntu 26.04.
Runtime: custom CPU+GPU LUT runtime (not llama.cpp; GGUF loaders cannot
read this format). Tensor split: ~10% of linear rows on CPU, rest on GPU,
VRAM used 6.06 GB of 6.14 GB (split 0.10, 45% of lm_head rows on CPU).

| Model | Size | PPL held-out chunk512 | PPL corpus chunk512 | Decode tok/s |
|---|---|---|---|---|
| Q4_K GGUF (INT4) | 15.7 GB | 2.253 | 1.975 | ~5.0 |
| IQ2_XXS_S GGUF | 7.95 GB | 2.697 | 2.555 | 7.4-8.0 bench |
| This AQLM 2x8 | 8.06 GB | 4.836 | 3.390 | 6.4-7.6 |

Top-1 agreement vs Q4_K on held-out: 75.3%.

**Honest status: this artifact is currently worse than the existing
IQ2 GGUF in quality at the same size, and not faster. It is not ready
to publish as a useful model.** It is kept as a research artifact
showing that naive M=2 AQLM with 4k calibration tokens does not beat
mature GGUF quants on this architecture. Quality work needed before
any release: larger calibration set, PV-tuning of scales/codebooks,
M=3 on sensitive matrices (attention output, FFN down, lm_head).

PPL protocol: same held-out text, 512-token chunks, same tokenization,
for all three models. Desktop was in use during decode measurements;
expect variance.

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
