# AQLM real do Glimmer 1.5 30B a partir do BF16 (2026-12-21)

## Fonte
- Oficial: `meta-models/Muse-Glimmer-1.5-30B` no Hugging Face, Apache 2.0
  (cardData license=apache-2.0, arquivo LICENSE no repo), nao gated.
- 59.581.842.047 bytes no total, 12 shards safetensors BF16, commit
  4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa. Download com resume, 4 streams,
  para `~/models/glimmer/bf16` no PC dele. Disco antes: 326 GB livres.
- Arquitetura texto: 52 camadas, hidden 6656, FFN 19968 SwiGLU, GQA 32/2,
  head_dim 128, vocab 202048, padrao [local,local,local,global], janela 2048,
  gate sigmoid na saida da atencao, QK RMSNorm com qk_scale_factor 3.87 no Q,
  RoPE theta 500000 so nas camadas locais (globais sem RoPE), norms pre/post
  com peso+1, norm de embedding sem peso, logit scale 0.196116, softcap 20.
  Semantica conferida em `llama.cpp/src/models/muse-glimmer.cpp` e
  `llama.cpp/conversion/muse_glimmer.py` no PC dele.

## Metodo (adaptacoes documentadas)
AQLM oficial nao suporta muse_glimmer. Implementacao propria equivalente:
- Calibracao sequencial camada a camada: estados ocultos de calibracao
  propagam pelo BF16, cada linear e quantizada com as entradas produzidas
  pelas subcamadas ja quantizadas (estilo GPTQ/AQLM layer-wise).
- Ponderacao diagonal de Hessian: h_j = media(x_j^2) nos tokens de
  calibracao; objetivo sum_j h_j (w-w_hat)^2. O runtime dobra 1/sqrt(h)
  no vetor de entrada, entao o codebook compartilhado continua valido.
- Codebooks aditivos M=2, grupo de 8 pesos, 256 entradas cada: 2,0 bpw
  nas lineares das camadas e no lm_head. Inicializacao k-means em amostra,
  otimizacao alternada assign/update dos dois codebooks.
- Escala por linha de saida (RMS ponderado), fp16.
- Embedding int8 por linha (so lookup de uma linha por token).
- Torre de visao excluida: artefato e runtime sao text-only.
- Tamanho esperado: camadas 25,21B params a 2,0 bpw = 6,30 GB; lm_head
  1,345B a 2,0 bpw = 0,34 GB; embedding int8 1,35 GB. Total ~7,99 GB,
  bpw medio sobre 27,90B params de texto ~2,29.

## Calibracao
4096 tokens (8 sequencias de 512): calib.txt sintetico anterior (Java/Luau/
chat PT-BR/prosa, 24,9 KB) + fontes publicas do llama.cpp no PC dele
(C++/Python/README) + prosa sintetica PT-BR/EN escrita para calibracao.
Nenhum dado privado.

## Runtime
`aqlm-real/runtime.cu`: decode token a token, kernel LUT de codebook.
Por matriz, precomputa T[g][m][c] = dot(cb[m][c], x_escalado[g*8..g*8+7])
e y[r] = escala[r] * sum_g T[g][0][code0] + T[g][1][code1], ou seja
0,25 lookups/somas por peso em vez de dequantizar. Primeiras N camadas em
CPU (OpenMP), restantes + lm_head em GPU (CUDA sm_89), uma transferencia
de hidden por token. KV fp16 na GPU, float na CPU, ctx 2048 padrao.
Prefill e token a token (sem batch), reportado como medido.

## Resultados
(pendente: quantizacao, PPL comparativo, decode/prefill, gate)

## Resultados medidos (2026-12-21)
- Download BF16 completo e verificado por tamanho exato de todos os arquivos
  contra a API do HF; shards safetensors parseados (1436 tensores).
  Disco: 326 GB livres antes, 263 GB livres apos download+venv (antes do modelo AQLM).
- Ambiente: venv ~/venvs/aqlm, torch 2.14.1+cu130 (CUDA ok na RTX 4050),
  safetensors, numpy, tokenizers 0.22.2 (1.0.0 quebrou a API encode).
- Quantizacao completa: 52 camadas em ~16 min + lm_head 58,6 s.
  Erro relativo ponderado por matriz: media 0,307, min 0,175, max 0,367
  (408 matrizes). lm_head 0,313.
- Artefato: ~/models/glimmer/aqlm-real/model-2x8, 8.056.473.458 bytes
  (8,06 GB), 2,0 bpw nas lineares+lm_head, embedding int8, bpw medio
  ~2,31 sobre os 27,90B params de texto. Text-only, sem visao.
- Runtime LUT proprio (runtime.cu): decode token a token, prefill tambem
  token a token (sem batch). Melhor config: tensor split CPU 18% das linhas
  de todas as lineares + GPU 82%, ctx 512, 12 threads OpenMP.
  VRAM usada 5,93 GB de 6,14 GB; resto dos codes em RAM (~1,15 GB) +
  embedding int8 em RAM (lookup). Decode medido: 5,26-5,83 tok/s em runs
  repetidos (desktop em uso, load 4-7); prefill 5,37-5,77 tok/s.
  Layer-split puro (9 camadas CPU): 4,28-4,59 tok/s. All-CPU: 0,81 tok/s.
- Qualidade, corpus comparativo anterior (corpus-balanced, 1616 tokens,
  sobrepoe calibracao): AQLM PPL sequencial continuo 2,117 (n=1615).
  Referencias llama-perplexity chunks c512 no mesmo corpus, re-medidas:
  Q4_K 1,971, IQ2 2,563. Metodos nao identicos (sequencial vs chunks),
  comparacao aproximada.
- Held-out (ggml-cuda.cu fora da calibracao + Java/PT novos, 1600 tokens):
  AQLM PPL sequencial 3,838. Referencias llama-perplexity chunks c512 nos
  primeiros 2048 tokens do held-out completo: Q4_K 2,253, IQ2 2,698.
  Metodos e intervalos nao identicos; nao concluir ranking fino daqui.
  Tentativa de PPL chunk512 no runtime nao produziu linha final (stderr
  descartado no script) e nao foi repetida por custo de tempo sob load alto.
- Geracao greedy: codigo Java plausivel mas entra em repeticao
  ("private final int maxCapacity; private final int minCapacity;" em loop);
  chat PT-BR coerente por 40 tokens.
- Variante ~1,9 bpw / 6 GB: nao produzida. Estimativa: M=1 nas FFN +
  M=2 atencao/lm_head + embedding int8 daria ~5,4 GB totais, mas qualidade
  nao medida; M=1 puro nas camadas provavelmente degrada forte dado
  rel_werr 0,31 ja em M=2. O artefato de 8,06 GB ja roda no hardware de
  6 GB via split (5,93 GB VRAM), que era o objetivo pratico.
- Gate formal: NAO atingido. Qualidade no corpus comparativo ficou abaixo
  de 2,56 (2,117, com ressalva de metodo/sobreposicao), mas decode
  5,3-5,8 tok/s ficou abaixo dos 7 tok/s minimos. Gargalos medidos:
  CPU ~14,4 ms/camada cheia (lookups LUT escalares), GPU ~1,95 ms/camada
  (gather em shared com bank conflicts), sincronizacoes do split.
  Proximo passo para velocidade: kernel GPU sem bank conflict (swizzle
  de shared ou layout transposto de LUT), CPU com LUT int8+shuffle AVX2,
  ou overlap CPU/GPU mais fino; para qualidade: mais tokens de calibracao,
  PV-tuning de escalas e codebooks, M=3 nas matrizes sensiveis (o/down).

## Otimizacao de kernel + avaliacao limpa (2026-12-21 noite)
Runtime v2 em aqlm-real/runtime-v2.cu (PC: ~/models/glimmer/aqlm-real/runtime-v2).
Baseline reproduzido antes: decode 5,71 tok/s split 0,18 ctx512 gen32,
desktop ocioso (load 0,56), OUT identico ao de referencia.

Otimizacoes, em ordem de impacto medido:
1. Arena GPU exata pre-calculada (1 cudaMalloc): VRAM 5,93 -> 5,73 GB no
   split 0,18; overhead de alocacao era ~8 MB/camada. Permitiu split 0,14
   e depois 0,10 com lm_head dividido (--lm-cpu 0,45). Config final:
   split 0,10, lm-cpu 0,45, ctx512, arena 5,93 GB, VRAM usada 6,06/6,14 GB,
   resto dos codes + embedding em RAM.
2. Kernel GPU matvec: 2 linhas/thread, chunk de LUT 20 grupos em shared
   (era 1 linha, chunk 8). GPU matvec 92 -> ~75 ms/token (eventos CUDA).
   R8 e chunk32 piores; streams concorrentes entre matvecs independentes
   nao ganharam (revertido).
3. CPU: codes transpostos [g][out][2] no load; LUT int8 por (g,m) com
   escala fp32, build+quantizacao vetorizada AVX2/SSE (LUT8=1 padrao).
   Row phase ~7% mais rapida; PPL 1o chunk heldout 5,846 (int8) vs
   5,829 (fp32), diferenca desprezivel. Gather AVX2 e LUT fp16 perderam
   em microbench; RB128 continua melhor bloco de linhas.
4. Overlap: memoria pinned + stream de copia com eventos; copias D2H do
   input enfileiradas antes dos matvecs GPU, H2D async. memcpy_wait
   2,8 -> ~1,0 s por run de 58 tokens.

Velocidade final (split 0,10, lm-cpu 0,45, 10 threads, gen32-48):
decode 6,4-7,6 tok/s com desktop em uso (load 3-6; melhor run 7,64,
repeticoes finais 6,60-6,70 sob load ~5-6, quedas a 4,6 sob load alto).
Prefill token a token 6,3-7,1 tok/s. Meta de 9 tok/s NAO atingida.
Perfil por token: CPU matvec ~110-120 ms (LUT build ~17 ms + rows
~95 ms), GPU matvec ~75 ms + LUT ~8,5 ms, token total ~135-150 ms.
Gargalo restante: lookups LUT escalares na CPU (fatia de 10% das linhas
+ 45% do lm_head) e gather em shared na GPU (~60-75 GB/s efetivos de
codes contra 192 GB/s teoricos da VRAM).

Avaliacao limpa, mesmo protocolo chunk512 para os tres (llama-perplexity
c512 chunks4 ngl12/32; runtime --chunk512; mesma tokenizacao):
- Held-out (2048 tok, fora da calibracao): Q4_K PPL 2,253; IQ2 2,697;
  AQLM 4,836 (n=2044).
- Corpus comparativo (1616 tok, sobrepoe calibracao): Q4_K 1,975;
  IQ2 2,555; AQLM 3,390 (n=1612).
- Top-1 agreement AQLM vs Q4_K held-out: 1539/2044 = 75,3%
  (argmax.cpp via libllama, chunks de 512, mesmas posicoes).
Leitura: a qualidade indicada antes (PPL sequencial 2,117 no corpus)
nao se sustenta em protocolo identico; o AQLM 2x8 atual e pior que o
IQ2 existente em qualidade e nao mais rapido que ele em bench. Causas
provaveis: calibracao pequena (4096 tok), sem PV-tuning, M=2 uniforme
tambem nas matrizes sensiveis, embedding int8. Publicacao prematura.
Geracao greedy: codigo repete campos; chat PT-BR comeca ecoando o
prompt em ingles (reasoning vazando), coerente mas nao util.
Model card rascunho em MODEL-CARD-DRAFT.md, sem publicar nada.
Nenhum processo deixado na GPU (39 MiB), llama-chat nao religado.
