# Glimmer 1.5 30B no notebook, meta: parecer 5090

Hardware: i7-13620H, 32 GB RAM, RTX 4050 6 GB, NVMe 512 GB.
Modelo: Muse Glimmer 1.5 30B denso, GGUF INT4 Q4_K 15,7 GB + drafter DFlash-2 1,9 GB (emee-ai/Muse-Glimmer-1.5-30B-GGUF).

## Fase 0: benchmark base (em andamento)
- Banda real de RAM (stream) e de VRAM
- llama-bench: CPU puro, offload parcial em degraus de -ngl, prefill e decode
- Gate: numeros reais substituem as estimativas de banda

## Fase 1: speculative
- DFlash-2 se o llama.cpp suportar o drafter; senao draft classico / ngram
- Medir tau (tokens aceitos por passada) em codigo vs chat

## Fase 2: perfil de ativacao
- Coletar magnitudes da FFN (SwiGLU) em prompts reais de codigo
- Gate: se a distribuicao nao for skewed, sparsity morre aqui

## Fase 3: prototipo sparse + precisao assimetrica
- Neurons quentes Q4 na VRAM, frios Q2 na RAM, preditor por camada
- Medir perda de qualidade (perplexidade + tarefas) vs ganho

## Fase 4: tensor split CPU+GPU por matriz
- Fatias simultaneas em vez de layer split sequencial

Meta de percepcao: 30-45 tok/s efetivos em codigo. Lossless so ate a fase 1;
fase 3 em diante e aproximado e precisa de gate de qualidade.

## Fase 0, primeiros numeros (2026-12-21)
- Download completo: modelo 15,7 GB + drafter 1,9 GB em ~/models/glimmer no PC dele
- Banda de RAM medida (copy, 16 threads): 46,1 GB/s
- llama-bench Vulkan, pp128/tg32: ngl 0 = 8,41 / 2,97 tok/s; ngl 12 = 45,70 / 2,50; ngl 18 = 47,35 / 3,79
- Leitura: decode base ~3-4 tok/s, prefill salta com offload, decode quase nao

## Rodada de experimentos 2026-12-21 (subagente)
Nota de variancia: desktop em uso (Firefox/Discord/GNOME, load ~4) compete por CPU;
runs repetidos variam ate 2x. Numeros abaixo sao os medidos em cada run.

### 1. DFlash-2 (llama.cpp suporta: --spec-type draft-dflash2)
- Q4_K ngl18 + drafter GPU: OOM VRAM (alvo 5,4 GB + drafter 1,9 GB > 6 GB)
- Q4_K ngl10 + drafter GPU, n-max 3, codigo: gen 2,7-3,1 tok/s; aceitacao 56%,
  mean len 2,69, draft gen 47 ms/chamada. Verificacao ~1 s/passada: compute-bound na CPU
  (batch de 4 tokens x 27,85B nao amortiza banda, vira FLOPs na CPU)
- Q4_K ngl10 n-max 8: gen 1,4 tok/s (pior: verificacao maior, aceitacao nao acompanha)
- Q4_K ngl18 + drafter CPU: gen 3,4 tok/s. Melhor DFlash, ainda <= base
- Q4_K ngl19/20/22: OOM mesmo com c1024 + KV q8 + fa
- IQ2 7,95 GB ngl18 + drafter GPU: gen 3,2 tok/s; ngl24/30 OOM
- Conclusao: DFlash nao ajuda nesta maquina. Gargalo muda de banda para compute de
  verificacao na CPU. Speculative so paga se a verificacao for quase toda na GPU.

### 2. Tuning base Q4_K (llama-bench pp128/tg32-64)
- ngl0 t8/12/16: tg 3,18/3,34/3,37; pp despenca com t16 (5,44)
- ngl18 t6/8/10/12: tg 3,34/3,11/4,34/4,25 (tg32); tg64 t10: 3,31 e 4,03 em runs distintos
- ngl18 t10 fa on: tg 3,21 (flash attention piora decode aqui)
- ngram-mod Q4_K ngl18 t10, codigo: gen 3,7 tok/s (neutro)
- Conclusao: melhor base Q4_K ~4,0 tok/s tg64 ngl18 t10; prefill ~50 tok/s

### 3. Quants menores (AtomicChat, HF publico, total baixado 18,6 GB)
- GSQ-RCO IQ2_XXS_S 7,95 GB (top-1 vs BF16 81,5% texto / 82,3% codigo, card do repo):
  ngl30 tg64 5,32; ngl36 tg64 7,40 / 7,24 / 7,96 em runs distintos; ngl40 5,17; ngl44 OOM
  pp128 ngl36 151,5 tok/s. Geracao real via cli: 3,7-4,0 tok/s sob load do desktop
  Qualidade grosseira: LruCache gerado correto na estrutura, com reasoning vazando
  mesmo pedindo code only
- RCO IQ3_S 10,65 GB (top-1 90,5%): ngl24 tg64 1,97 tok/s, ngl28 OOM.
  Kernel CPU IQ3 muito lento nesta build; quant maior e mais lento que o Q4_K
- ngram-mod no IQ2 ngl36: gen 4,0 tok/s cli
- Conclusao: IQ2 7,95 GB ngl36 t10 e o melhor decode medido, ~7,4-8,0 tok/s bench,
  ao custo de top-1 81,5% vs ~94% do INT4 oficial. IQ3 descartado nesta build.

### 4. Perfil de ativacao FFN
- Nao executado: llama.cpp nao expoe dump de ativacoes SwiGLU por neuronio sem
  patch no codigo. Viavel com build instrumentada (hook em ggml ou callback de
  avaliacao) ou reimplementacao parcial em Python sobre GGUF desquantizado.
  Desenho: coletar |silu(gate)*up| por camada em prompts de codigo, histograma de
  massa acumulada vs fracao de neuronios. Gate da fase 2 continua aberto.

### Estado final
- Melhor tok/s: ~7,4-8,0 bench (IQ2 7,95 GB, ngl36, t10), ~4,0 geracao real sob load
- Q4_K lossless: ~4,0 tok/s. DFlash nao passa disso nesta maquina
- llama-chat religado ao fim

## Rodada 2: CUDA + perfil FFN (2026-12-21)
### CUDA: buildou, com workaround de headers
- Toolkit presente: CUDA 13.0 em /usr/local/cuda, nvcc do sistema 12.4 conflitante
- Falha 1: cmake pegou nvcc 12.4 com toolkit 13, ptxas sem sm_52
- Falha 2: nvcc 13 + glibc nova, mathcalls.h rsqrt/rsqrtf noexcept incompativel
  com crt/math_functions.h. gcc-12/13/15 e clang-21, mesmo erro (header da glibc)
- Workaround sem sudo: copia symlinkada dos headers em ~/cuda-fix/include com
  noexcept(true) adicionado as declaracoes rsqrt/rsqrtf, build com
  -DCMAKE_CUDA_FLAGS=-I$HOME/cuda-fix/include, host g++-13, arch sm_89,
  diretorio build-cuda (build Vulkan intacta)
- Resultado: build completa EXIT 0

### Benchmarks CUDA vs Vulkan (llama-bench pp128/tg64, t10)
- Q4_K ngl18 CUDA: pp 69,3 e 68,1; tg 5,37 e 4,88 (Vulkan: pp ~50, tg ~4,0)
- Q4_K ngl14/16 CUDA tg 3,69/3,87; ngl20 OOM KV
- IQ2 ngl36 CUDA: pp 211,1; tg 6,17 +-0,93 (Vulkan pp 151,5, tg 7,4-8,0)
  CUDA melhora prefill, piora decode IQ2
- Geracao real cli Q4_K ngl18 CUDA: 5,0 tok/s
- DFlash-2 CUDA ngl18 + drafter CPU: gen 3,7 tok/s (Vulkan melhor 3,4);
  ngl10 + drafter GPU: crash/OOM. DFlash continua abaixo da base
- Conclusao CUDA: ganho real no Q4_K lossless, ~4,9-5,4 tg bench e 5,0 gen,
  contra ~4,0 Vulkan. Nao muda o quadro do speculative

### Perfil de ativacao FFN (fase 2): gate NAO passou
Metodo: programa C++ proprio (ffn-profile.cpp neste diretorio) linkando libllama,
cb_eval coletando tensor ffn_swiglu = silu(gate)*up por camada, magnitude L1 por
token, ordenacao por token. Prompts: java 1789 tok, luau 1729, chat PT-BR 1217,
prosa EN 922. ngl12 Vulkan. Dados: ffn-profile-raw.csv, ffn-profile-summary.json
Nota: processo segfaulta na saida apos escrever o CSV (free), dados integros
52 camadas x 4 prompts.

Medias por camada (quase identicas nos 4 prompts):
- frac de neuronios p/ 80% da massa: 0,409-0,413
- frac p/ 90%: 0,557-0,562
- frac p/ 95%: 0,672-0,676
- massa perdida mantendo top 10%: 0,616-0,621
- top 20%: 0,437-0,442; top 30%: 0,306-0,311
- camadas finais levemente mais skewed (frac90 0,546-0,561) que medias (0,560-0,564)

Veredito: distribuicao NAO e skewed o bastante. PowerInfer precisava de poucos
% de neuronios concentrando a massa; aqui 41% dos neuronios fazem 80% e os
top 20% so capturam 56% da massa. Zerar 70-80% da FFN destruiria a saida.
Fase 3 sparse esta morta para este modelo. Codigo vs chat nao muda o quadro.

### Estado final rodada 2
- Melhor lossless: Q4_K CUDA ngl18 t10, tg bench 4,9-5,4, gen real 5,0 tok/s
- Melhor absoluto bench: IQ2 Vulkan ngl36, 7,4-8,0 tg (qualidade menor)
- DFlash nao ajuda em nenhum backend; sparsity nao existe neste modelo
- llama-chat religado
- Proximos caminhos restantes: quant intermediario com kernel CUDA bom
  (Q3_K/Q2_K oficiais ou IQ2 com tuning), tensor split CPU+GPU por matriz
  (fase 4), ou aceitar ~5 tok/s lossless nesta maquina

## Pruning zero-shot (2026-12-21)
Metodo: patch env-gated no llama.cpp (GLIMMER_SKIP_LAYERS/ATTN/FFN em
src/models/muse-glimmer.cpp; placement simulando modelo podado em
src/llama-model.cpp, camadas puladas na CPU e ultimas ngl-1 nao puladas na
GPU; patch salvo em ~/models/glimmer/prune/prune.patch no PC dele, sem env o
comportamento e o original). Programa prune-exp.cpp neste diretorio
(importance/eval/gen). Q4_K, CUDA ngl18 t10. Corpus de PPL: primeiros 1800
chars de cada prompt (java/luau/chat/prosa), 1609 tokens; texto sintetico,
PPL absoluta baixa (base 1,469), vale a comparacao relativa.
Dados: prune-importance.csv, prune-summary.json, prune-generations.txt.

### Importancia de camada (cosseno entrada/saida do bloco, media 4 prompts)
- Mais redundantes: 13 (cos 0,918), 33 (0,911), 31G (0,904), 28, 32, 34, 14,
  26, 29, 30, 27G, 25, 12, 15G, 35G, 18, 40, 16, 38, 42, 46
- Menos redundantes: 8 (0,633), 7G (0,634), 0, 9, 10, 51G, 1, 6, 5, 2
- Globais (il%4==3) cos medio 0,816 vs locais 0,827: globais levemente menos
  redundantes, mas varias globais do meio (31, 27, 15, 35) estao no topo do
  ranking. Camadas iniciais e finais sao as menos redundantes; o meio
  (12-15, 25-34) concentra a redundancia. Redundancia maxima e modesta:
  cos 0,92 e norma relativa de update minima 0,41, longe de bloco identidade.

### Degraus (skip greedy pelo ranking)
| skip | % | PPL | vs base | top1 vs base | decode gen | bench tg64 |
| 0 | 0 | 1,469 | 1,0x | 1,000 | 4,64 | 4,98 |
| 2 | 3,8 | 1,537 | 1,05x | 0,956 | - | - |
| 3 | 5,8 | 1,623 | 1,10x | 0,928 | - | - |
| 5 | 9,6 | 1,833 | 1,25x | 0,901 | 5,78 | - |
| 10 | 19,2 | 2,831 | 1,93x | 0,802 | 6,70 | 4,82 (variancia alta, load ~6) |
| 10 espacado | 19,2 | 2,911 | 1,98x | 0,834 | - | - |
| 16 | 30,8 | 8,573 | 5,8x | 0,628 | 8,36 | 7,73 |
| 21 | 40,4 | 178,4 | 121x | 0,228 | 10,36 | - |
Geracao greedy: base correta; 5 camadas codigo ok mas chat ja repete frase;
10 camadas colapsa em repeticao nos dois prompts; 16/21 lixo. Saidas
literais em prune-generations.txt.
Sub-bloco (mesmas camadas): skip so atencao 10 -> PPL 2,19 top1 0,865; so
FFN 10 -> 2,22 / 0,866; atencao 16 -> 3,57 / 0,760; FFN 16 -> 3,97 / 0,778.
Metade do dano do bloco inteiro, sem diferenca relevante attn vs FFN.
Nota: skip de atencao ainda computa a atencao (so descarta), tok/s de
sub-bloco nao medido como representativo.

### Veredito do gate
NAO passou. 20-30% de pruning zero-shot nao e degradacao pequena neste
modelo: 19% dobra a PPL e quebra a geracao; 31% e colapso. Toleravel
zero-shot so ate ~4-6% (2-3 camadas, PPL +5-10%). A rota pruning + quant
extremo para caber em 6 GB so existe com recovery/destilacao substancial
(treino), nao como compressao barata. Proximo passo se quiser insistir:
destilacao de recovery sobre o podado de 16 camadas no Kaggle/Colab com o
proprio Glimmer como professor, medindo se PPL/top1 voltam perto da base;
sem isso, a linha morre aqui com numero. llama-chat religado.

## Glimmer-MoE: desenho + gate de roteamento (2026-12-21)
Desenho em GLIMMER-MOE.md: shared 10% + 8 experts, top-2, ativo 32,5% da FFN,
~8,3 GB lidos/token em Q4_K (hipotese ~9-10 tok/s), AQLM depois.
Metodo do gate: moe-viability.cpp, cb_eval ffn_swiglu, 192 tokens mantidos por
prompt (java/luau/chat/prosa, 768 total), split par=cluster/impar=eval,
experts por coativacao (sketch 32d + kmeans balanceado cap 1,05x), router
ORACULO top-1/top-2, massa L1 capturada. CUDA ngl14 (ngl18 batch512 OOM).
Dados: moe-results.csv, moe-per-layer.csv, moe-validate.csv.
Nota: camada 51 sem dados (tensor filtrado), agregado diluido ~1/52;
corrigido gate 0,435 -> ~0,443. Nao muda o veredito.

| config | ativo FFN | cap top1 | cap top2 | estatico | aleatorio |
| E8 s0   | 25,7% | 0,163 | 0,304 | 0,384 | 0,257 |
| E8 s10  | 33,2% | 0,326 | 0,435 | 0,461 | 0,332 |
| E8 s20  | 40,7% | 0,428 | 0,520 | 0,534 | 0,407 |
| E4 s10  | 56,3% | 0,430 | 0,634 | 0,670 | 0,563 |
| E16 s10 | 21,6% | 0,273 | 0,331 | 0,343 | 0,216 |
| E16 s20 | 30,3% | 0,382 | 0,431 | 0,436 | 0,303 |

Validacao da construcao de experts (E8 s10, moe-validate.cpp):
kmeans perfil completo (128 tokens) cap top2 0,445; chunk por massa media
0,461 (= estatico); round-robin por massa 0,412. Sketch nao era o problema.
Por dominio (E8 s10): java 0,436, luau 0,438, chat 0,428, prosa 0,438.
Codigo vs chat nao muda. Por camada: iniciais e finais melhores (L0 0,499,
L47-50 0,52-0,56), meio ~0,40-0,42; global vs local sem padrao forte.

Veredito: gate REPROVADO com folga. Oraculo top-2 de 8 + shared 10% captura
~44% da massa, contra gate de 85-90% e piso de 75%. Pior: roteamento oraculo
perde para selecao estatica de neuronios (46%) na mesma fracao ativa. A FFN
do Glimmer nao tem estrutura de coativacao exploravel zero-shot: massa difusa
e identidade dos neuronios ativos rotaciona por token. Upcycling so com
treino substancial que reorganize a funcao (router+LoRA/full FT com
destilacao), custo e risco altos, sem garantia. Router aprendido nem foi
medido: teto oraculo ja reprova, realizavel seria pior.
llama-chat religado e ativo.

## Frente AQLM / quantizacao vetorial (2026-12-21)
Alvos pelo Watashi: primario 6 GB VRAM (RTX 4050 dele), secundario 8 GB
aceitavel e valioso. Curva qualidade vs tamanho nos orcamentos ~5,5 GB e
~7,5 GB de pesos, sem sacrificar qualidade so para bater 6 GB.

Viabilidade AQLM oficial: nao suporta muse-glimmer nativamente, sem
torch/numpy no PC, pesos BF16 ~60 GB fora do orcamento de download.
Caminho executavel escolhido: imatrix de calibracao (prompts sinteticos
java/luau/chat/prosa, 24,9 KB) + llama-quantize mixed-precision
--target-size com tipos vetoriais IQ e q2_K, requantizando do Q4_K
(erro composto documentado). Build de llama-quantize/imatrix/perplexity
na build-cuda existente.

Resultados medidos (corpus-balanced.txt, PPL chunks 4 c512):
- Base Q4_K 15,7 GB: PPL 1,974; decode ~5,0 tok/s CUDA ngl18
- IQ2_XXS_S existente 7,95 GB: PPL 2,560; tg bench 7,4-8,0 Vulkan ngl36
- Mista target 7,5 GiB: arquivo 7,98 GiB, 2,46 bpw, PPL 3,262;
  CUDA ngl36 pp128 179,4 tg64 11,58; Vulkan ngl36 tg 9,95;
  geracao real cli 11,7 tok/s; ngl44 OOM. Residencia: 36/52 camadas
  em VRAM (~5,5 GB), resto RAM. Qualidade PIOR que IQ2 (requantizacao
  composta do Q4), velocidade maior (kernel q2_K/iq1_s CUDA rapido)
- Target 5,5 GiB: mesmo piso 7,98 GiB/2,46 bpw. Piso vem de
  token_embd+output (1,34B params cada) e tipos minimos do seletor
- IQ1_M puro: impossivel, exige imatrix completo e o imatrix nao cobre
  attn_gate/ffn_down da arquitetura muse-glimmer (bail-out)
- TQ2_0 puro 6,85 GiB 2,06 bpw: PPL ~10,7M, colapso total na requantizacao
- Q2_0 puro 7,30 GiB 2,25 bpw: tg64 13,16 CUDA ngl40, pp 253, mas
  PPL ~7,3M, colapso. Kernel rapido, pesos destruidos

Leitura: velocidade nao e o problema, kernel CUDA de 2 bits entrega
11-13 tok/s com 36-40 camadas em VRAM. O problema e qualidade da
requantizacao a partir do Q4_K: tudo que sai dele a ~2 bits fica pior
que o IQ2 feito da fonte, e tipos puros colapsam. AQLM de verdade
precisa partir de BF16/FP16 com calibracao e kernel proprio; sem isso
o gate de qualidade nao fecha. Gate formal: NAO atingido (decode >=7
com qualidade acima do IQ2 falhou em qualidade; a variante mista tem
11,6 tok/s mas PPL 3,26 vs 2,56 do IQ2).
Proximo passo se insistir: baixar BF16 (~60 GB, precisa autorizacao)
ou checkpoint FP16 menor, calibrar AQLM/QuIP# por camada e escrever
kernel CUDA de codebook; ou aceitar IQ2 existente como teto pratico.
llama-chat religado ao fim.

## Recovery gate Kaggle (2026-12-21, em andamento)
Alvo: 6 GB VRAM primario, 8 GB secundario aceitavel/publicavel.
Dimensionamento a 2,2 bits: pruning 30% -> ~20,7B -> ~5,7 GB (6 GB);
pruning 17% -> ~24,6B -> ~6,8 GB (8 GB). Desenho em RECOVERY-GATE.md.
- GPU Kaggle VALIDADA: 2x Tesla T4 15,6 GB, ~22 TFLOPS FP16/placa (smoke).
  Cota 30h/semana, refresh 2026-12-26.
- Glimmer 30B direto inviavel no gate: arquitetura customizada, BF16 60 GB,
  INT4 16 GB sem suporte de treino. Proxy Qwen3-4B denso SwiGLU/GQA 36 camadas,
  mesmo protocolo, extrapolacao rotulada.
- Intacto proxy: PPL wikitext-2 14,097.
- Pruning 17% (6/36 camadas, mira 8 GB), LoRA r64 + CE wikitext-103:
  PPL 102,78 -> 30,9 (0,25M tok) -> 19,2 (0,5M) -> 17,7 (0,75M) -> 17,4 (1M);
  top1 vs intacto 0,480 -> 0,581 -> 0,631 -> 0,639 -> 0,639.
  Throughput treino 326 tok/s (proxy 3,42B, batch1xaccum4, seq1024, 2xT4).
  Curva achatando no fim: PPL final 1,24x da base, top1 0,64.
- Pruning 30% (mira 6 GB): crash CUDA na 2a variante da mesma sessao,
  rerodando isolado.
- Pruning 30% (11/36, mira 6 GB), mesma receita 1M tokens:
  PPL 959,1 -> 114,7 -> 34,3 -> 28,9 -> 28,3 (2,01x da base);
  top1 0,196 -> 0,365 -> 0,542 -> 0,559 -> 0,560. Throughput 425 tok/s.
- Leitura: recovery barato reorganiza parcialmente e rapido no inicio, mas
  achata longe da base nos dois degraus (ultimo quarto quase sem ganho).
  LoRA+CE 1M tokens nao fecha o gap; fechar exigiria full FT + destilacao
  de logits + muito mais dados. Projecao Glimmer: estudante 20-25B e ~7x o
  proxy, throughput ingenuo ~50 tok/s nas 2xT4, otimizado talvez 150-300;
  10M tokens = ~9-55h de cota. Cota total gasta no gate: ~3,6h de 30h.

## AQLM real a partir do BF16 (2026-12-21)
Detalhe em AQLM.md. Resumo: BF16 oficial meta-models/Muse-Glimmer-1.5-30B
(Apache 2.0, 59,58 GB) baixado e verificado; quantizacao AQLM propria 2x8
(2,0 bpw lineares+lm_head, embedding int8, text-only) com calibracao
sequencial camada a camada e ponderacao diagonal de Hessian, artefato de
8,06 GB em ~/models/glimmer/aqlm-real/model-2x8 no PC dele. Runtime LUT
proprio CPU+GPU: melhor decode 5,3-5,8 tok/s (split 18% linhas CPU,
VRAM 5,93/6,14 GB), prefill token a token ~5,4-5,8 tok/s, desktop em uso.
PPL corpus comparativo sequencial 2,117 (Q4_K chunk 1,971, IQ2 chunk 2,563,
metodos nao identicos); held-out sequencial 3,838. Gate formal NAO atingido
por velocidade (<7 tok/s), apesar de qualidade promissora no corpus.
llama-chat nao religado (sob demanda, decisao dele).

## Direcao registrada em 2026-12-21 21:43 BRT: runtime AQLM generico

Decisao do Watashi: transformar o runtime cru em runtime AQLM generico,
tipo llama.cpp especifico para AQLM, para outras pessoas e modelos
executarem nele. Condicao explicita dele: fazer apenas se valer a pena.

Desenho proposto:
- Nucleo: kernel de codebook otimizado, formato de modelo documentado e
  versionado, arquitetura em config, nao amarrado ao Glimmer.
- Interface: CLI de um comando (run baixa e executa) e modo servidor com
  API compativel com OpenAI.
- Plataformas: Linux e Windows, CUDA primeiro, CPU AVX2 fallback.
  Sem Vulkan/Metal na v1.
- Prova de generalidade: segundo modelo (Qwen ou Llama) quantizado em
  AQLM pela mesma receita.
- Sequencia: frente atual (kernel + avaliacao limpa) primeiro, depois
  empacotamento do runtime, benchmark publico no Kaggle (Community
  Benchmark, Q4 original vs AQLM nas T4) e publicacao modelo+runtime no
  HF somente apos numeros defensaveis e decisao dele.

Criterio de valer a pena, a confirmar com ele apos a frente atual:
avaliacao limpa confirmar qualidade perto da Q4, decode >=9 tok/s ou
caminho claro ate la, e custo de empacotamento proporcional ao retorno.

## Kernel + avaliacao limpa AQLM (2026-12-21 noite)
Detalhe em AQLM.md. Resumo: runtime v2 com arena GPU exata, kernel GPU
2 linhas/thread chunk20, LUT int8 na CPU, overlap pinned/stream.
Decode 5,3-5,8 -> 6,4-7,6 tok/s (desktop em uso), prefill ~6,3-7,1.
Meta 9 tok/s nao atingida; gargalo CPU LUT escalar + gather GPU.
Avaliacao limpa chunk512 inverteu a leitura de qualidade: held-out
Q4_K 2,253 / IQ2 2,697 / AQLM 4,836; corpus 1,975 / 2,555 / 3,390;
top-1 vs Q4 75,3%. AQLM atual pior que IQ2 em qualidade. Publicacao
prematura; proximo passo de qualidade seria mais calibracao +
PV-tuning + M=3 nas sensiveis, nao kernel.

## Encerramento e arquivamento (2026-12-21)
Linha AQLM encerrada por decisao do Watashi apos a avaliacao limpa:
PPL held-out 4,836 contra 2,697 do IQ2 no mesmo tamanho; fechar esse gap
com calibracao maior e PV-tuning foi julgado improvavel. Sem publicacao
do modelo e sem runtime generico, porque os numeros nao sustentam.
Todo o trabalho arquivado em repo privado no GitHub:
https://github.com/watashi-00/glimmer-compression-experiments
(clone em ~/projects/glimmer-compression-experiments no PC dele).
Nao reabrir nenhuma linha deste projeto sem evidencia nova.
