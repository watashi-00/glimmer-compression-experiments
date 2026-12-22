# Glimmer-MoE: upcycling denso para MoE do Muse Glimmer 1.5 30B

Data: 2026-12-21. Status: desenho + teste de viabilidade de roteamento (gate abaixo).
Contexto: modelo denso roda a ~5 tok/s lossless no notebook (i7-13620H, 32 GB RAM,
RTX 4050 6 GB). Pruning zero-shot e sparsity estatica medidos e reprovados:
ativacao SwiGLU densa (41% dos neuronios = 80% da massa), camadas nao redundantes
(pruning 19% dobra PPL). A hipotese MoE separa pesos armazenados de pesos ativos:
todos os pesos preservados na RAM, cada token ativa so uma fracao da FFN.

## Arquitetura proposta

Base intacta: 52 camadas, hidden 6656, atencao [local,local,local,global] com
janela 2048, GQA 32/2, vocab 202048, KV cache e atencao sem mudanca. So a FFN
(19968 neuronios SwiGLU por camada, ~70% dos parametros, ~20,7B de 29,6B) vira MoE.

Por camada:
- Shared expert: 10% dos neuronios (1997), sempre ativo. Sao os de maior massa
  media de ativacao (criterio CMoE). Captura a parte densa/comum da funcao.
- Routed experts: 8 experts de ~2246 neuronios cada (90% restantes / 8),
  agrupados por coativacao (clustering sobre perfil de ativacao normalizado).
- Top-k: top-2 routed por token. Fracao ativa da FFN: 10% + 2/8*90% = 32,5%.
- Granularidade: neuronio inteiro, gate/up/down do mesmo neuronio sempre juntos
  no mesmo expert (reordenacao fisica dos pesos, sem mudar valores).
- Router: linear sobre hidden state pre-FFN (6656 -> 8 logits), softmax top-2
  com pesos de gate renormalizados. Custo: 6656*8 mult por camada/token,
  desprezivel (<0,1% do decode). Inicializacao analitica (centroides de hidden
  por expert na calibracao), depois aprendido no recovery.
- Balanceamento: loss auxiliar de balanceamento (estilo Switch, coeficiente
  0,01) no treino; em inferencia batch=1 nao ha problema de capacidade,
  so importa distribuicao de experts quentes para cache.
- Placement: atencao + embeddings + shared experts + experts quentes na VRAM;
  experts frios na RAM, com cache LRU de experts por camada na VRAM.
  Conta Q4_K: modelo 15,7 GB total; FFN ~11 GB; atencao+embed+head ~4,7 GB.
  Ativo por token: 4,7 + 0,325*11 = ~8,3 GB lidos (contra 15,7 hoje).
  VRAM 6 GB comporta atencao/embed parcial + shared (1,1 GB) + cache de
  experts (~1,5-2 GB); resto dos experts ativos vem da RAM a 46 GB/s.
- Formato de pesos: Q4_K na v1 (mesmos bytes, so reordenados por expert).
  AQLM 2,5 bits como fase seguinte: ativo cai para ~5,2 GB/token e o conjunto
  ativo tipico cabe quase todo na VRAM.

## Estimativa de desempenho (HIPOTESE, nao medido)

- Bytes lidos/token: 15,7 GB -> ~8,3 GB (Q4_K) -> ~5,2 GB (AQLM 2,5b)
- Decode: 5 tok/s -> ~9-10 (Q4_K MoE) -> ~15-20 (AQLM + cache quente)
- Com block-diffusion/DFlash por cima (verificacao na GPU volta a pagar
  quando o ativo cabe): 25-40 tok/s em codigo e a meta de percepcao.
- Prefill: batch grande ativa todos os experts (union), ganho menor;
  prefill continua compute-bound, MoE nao ajuda muito ai.

## Treino de recovery (se o gate passar)

Objetivo: modelo MoE imitar o Glimmer intacto (professor = ele mesmo).
- Congelado: atencao, embeddings, pesos da FFN (so reordenados).
- Treinavel: routers (52 x 6656x8, ~2,8M params) + LoRA nas projecoes
  gate/up/down dos experts (rank 16-32) ou, se necessario, fine-tune dos
  experts com LR baixo. Comecar so router+LoRA: barato e reversivel.
- Loss: destilacao de logits (KL contra professor) + loss de balanceamento
  + CE em texto de calibracao.
- Dados: mistura do workload dele (codigo Java/Luau/TS, chat PT-BR) gerada/
  curada + corpus publico de codigo/texto. Ordem de 50-200M tokens para
  router+LoRA; professor gera logits offline ou online em batch.
- Onde: Kaggle T4 x2 (30h/semana) ou Colab T4. Professor 30B Q4 nao cabe
  inteiro numa T4 16 GB para treino; opcoes: destilacao com professor em
  inferencia quantizada + aluno LoRA em outra GPU, ou logits precomputados
  em disco (top-k logits por token). Custo estimado: dezenas de horas de
  GPU para router+LoRA; fine-tune completo dos experts e ordem maior e
  provavelmente inviavel no orcamento gratuito, tratar como fase 2.
- Gates de qualidade: PPL relativa vs base <= 1,05-1,10x no corpus de
  avaliacao, top-1 agreement >= 0,93, geracao qualitativa sem repeticao,
  tok/s medido no notebook >= 8. Se nao atingir, nao publica como modelo,
  fica como resultado de pesquisa.

## Gate de viabilidade de roteamento (medido, ver PLAN.md)

Router oraculo (teto): fracao da massa de ativacao capturada por
shared 10% + top-2 de 8 experts agrupados por coativacao, em tokens de
avaliacao separados dos de clustering.
- >= 85-90%: viavel com recovery.
- 75-85%: zona cinzenta, recovery pesado, qualidade incerta.
- < 75%: FFN densa demais ate para MoE zero-shot; gate reprovado,
  upcycling so com treino substancial que reorganize a funcao
  (risco alto, custo alto).

## Riscos e alternativas

- Massa de ativacao nao e qualidade: capturar 85% da massa L1 nao garante
  85% da funcao; o erro se propaga por 52 camadas. Gate e necessario,
  nao suficiente. Validacao real so com prototipo rodando (skip de experts
  no llama.cpp) medindo PPL.
- Router realizavel < oraculo: gap a medir com router linear sobre hidden.
- Experts desbalanceados: cache de VRAM ineficiente se poucos experts
  dominam; balanceamento no treino mitiga.
- Se o gate falhar: alternativas restantes sao AQLM sozinho (~8 GB,
  decode 7-9), cascata Qwen+Glimmer (percepcao, nao velocidade do modelo),
  tensor split CPU+GPU (ganho modesto), ou aceitar ~5 tok/s lossless.

## Resultado do gate (2026-12-21): REPROVADO

Oraculo shared 10% + top-2 de 8 experts: 43,5% da massa capturada
(~44,3% corrigindo camada 51 sem dados), contra gate de 85-90%.
Validacao com kmeans de perfil completo: 44,5%. Selecao estatica de
neuronios na mesma fracao ativa captura 46,1%, ou seja, roteamento
oraculo perde para o baseline estatico. Detalhes e tabela completa
no PLAN.md. Conclusao: nao ha estrutura de coativacao zero-shot na
FFN do Glimmer; Glimmer-MoE so via treino que reorganize a funcao,
fora do escopo de compressao barata.
