# Recovery gate: a funcao reorganiza com treino barato?

Alvo final (Watashi, 2026-12-21): rodar em 6 GB de VRAM no notebook dele
(meta primaria); 8 GB e alvo secundario aceitavel e publicavel.
Dimensionamento com quantizacao extrema ~2,2 bits/peso:
- Variante 6 GB: pruning ~30% das camadas -> ~20,7B params -> ~5,7 GB a
  2,2 bits. Cabe com KV cache contido.
- Variante 8 GB: pruning ~17% -> ~24,6B params -> ~6,8 GB a 2,2 bits.
  Folga para KV/contexto maior.
Sem pruning, 29,6B a 2,2 bits = ~8,1 GB: nao cabe em 6, aperta em 8.

## Por que proxy
Glimmer 30B: arquitetura customizada (MuseGlimmerForConditionalGeneration),
BF16 60 GB, INT4 16 GB sem suporte de treino conhecido no transformers.
Treinar ele nas 2xT4 (16 GB cada) num gate e inviavel. Proxy: Qwen3-8B
denso SwiGLU/GQA, 36 camadas, mesma familia estrutural. Protocolo identico,
extrapolacao rotulada como proxy. O que o gate mede e a inclinacao da curva
de recuperacao, nao o valor final no Glimmer.

## Protocolo
1. Smoke GPU Kaggle: 2x Tesla T4 15,6 GB, ~22 TFLOPS FP16/placa medidos.
   Cota 30h/semana intacta no inicio (refresh 2026-12-26).
2. Importancia de camada por cosseno entrada/saida do bloco em dados de
   calibracao (wikitext-103), igual ao metodo usado no Glimmer.
3. Dois estudantes podados: 30% (11/36 camadas, mira 6 GB) e 17% (6/36,
   mira 8 GB). Recovery: LoRA r=64 em todas as lineares + normas treinaveis,
   CE em wikitext-103, seq 1024, ~2M tokens por variante, lr 1e-4 cosine.
   Sem professor simultaneo (memoria); CE no corpus e o sinal de recovery.
4. Avaliacao em wikitext-2 test, checkpoints a cada ~0,5M tokens:
   PPL e top-1 agreement contra o modelo intacto nos mesmos tokens.
5. Throughput de treino medido (tokens/s) para projetar custo de recovery
   completo do Glimmer 30B em horas de cota semanal.

## Gate
- Recupera: PPL do podado volta a <1,15x da base e top-1 >0,90 dentro de
  poucos M tokens, com curva ainda descendo -> treino barato reorganiza.
- Nao recupera: curva achata longe da base -> recovery completo exigiria
  ordens de magnitude mais dados/compute do que a cota permite.

## Resultados parciais (2026-12-21)
Proxy Qwen3-4B (8B estourou memoria nas T4; 4B mesma estrutura).
Intacto PPL 14,097. Pruning 17%: PPL 102,78 -> 17,45 em 1M tokens,
top1 0,480 -> 0,639, throughput 326 tok/s. Curva achata: ultimo quarto
ganhou so 17,65 -> 17,45 PPL e top1 estagnou em 0,639.

## Resultado final
Pruning 30% (mira 6 GB): PPL 959,1 -> 28,3 em 1M tokens (2,01x da base
14,097), top1 0,196 -> 0,560, throughput 425 tok/s.
Pruning 17% (mira 8 GB): PPL 102,8 -> 17,4 (1,24x), top1 0,480 -> 0,639.
Ambas achatam no ultimo quarto. Veredito: recovery barato (LoRA+CE, 1M tok)
reorganiza parcialmente, nao restaura. A variante 8 GB fica mais perto;
a 6 GB exige treino substancialmente maior/melhor para ser viavel.
