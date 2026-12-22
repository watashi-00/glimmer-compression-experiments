#!/usr/bin/env python3
import os
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.expanduser("~/models/glimmer/bf16/tokenizer.json"))
base = os.path.expanduser("~/models/glimmer/aqlm-real")
# same corpus as previous experiments
corpus = open(os.path.expanduser("~/models/glimmer/prune/corpus-balanced.txt")).read()
ids = tok.encode(corpus).ids
open(f"{base}/corpus_ids.txt", "w").write(" ".join(map(str, ids)))
print("corpus tokens", len(ids))
# held-out: llama.cpp file NOT used in calibration + new synthetic Java/PT
held = ""
p = os.path.expanduser("~/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu")
if os.path.exists(p):
    held += open(p, errors="ignore").read()[20000:42000]
held += """
public final class TokenBucket {
    private final long capacity; private long tokens; private long lastRefillNanos;
    public TokenBucket(long capacity) { this.capacity = capacity; this.tokens = capacity;
        this.lastRefillNanos = System.nanoTime(); }
    public synchronized boolean tryAcquire(long permits, long refillPerSecond) {
        long now = System.nanoTime();
        long elapsed = now - lastRefillNanos;
        long added = elapsed * refillPerSecond / 1_000_000_000L;
        if (added > 0) { tokens = Math.min(capacity, tokens + added); lastRefillNanos = now; }
        if (tokens >= permits) { tokens -= permits; return true; }
        return false;
    }
}
O sistema de arquivos distribui blocos entre servidores para tolerar falhas de disco.
Quando um nó falha, as réplicas restantes continuam atendendo leituras enquanto o
balanceador copia os blocos perdidos para máquinas saudáveis. Esse processo de
recuperação compete por banda de rede com o tráfego normal, por isso o limite de
cópias simultâneas é uma decisão operacional importante em clusters grandes.
"""
ids2 = tok.encode(held).ids
open(f"{base}/heldout_ids.txt", "w").write(" ".join(map(str, ids2)))
print("heldout tokens", len(ids2))
# generation prompts (raw completion style, same spirit as previous fixed prompts)
prompts = {
    "code": "public final class LruCache<K, V> extends LinkedHashMap<K, V> {\n    private final int capacity;\n",
    "chat": "Explique em poucas frases por que quantização de pesos acelera a inferência de modelos de linguagem em hardware com pouca VRAM.",
}
for name, text in prompts.items():
    pids = tok.encode(text).ids
    open(f"{base}/prompt_{name}_ids.txt", "w").write(" ".join(map(str, pids)))
    print(name, len(pids), pids[:5])
open(f"{base}/heldout.txt", "w").write(held)
open(f"{base}/heldout1600_ids.txt", "w").write(" ".join(map(str, ids2[:1600])))
