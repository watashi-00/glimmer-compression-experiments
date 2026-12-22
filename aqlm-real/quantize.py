#!/usr/bin/env python3
"""AQLM 2x8 sequential calibration quantization for Muse Glimmer 1.5 30B (text tower).
Adaptations vs official AQLM (which does not support muse_glimmer):
- Layer-sequential propagation of calibration hidden states through BF16 layers,
  quantizing each linear with inputs produced by already-quantized sublayers.
- Diagonal-Hessian weighting: h_j = mean(x_j^2) over calibration tokens;
  objective sum_j h_j (w-ŵ)^2. Runtime folds 1/sqrt(h) into the input vector.
- Per-output-row scale s_r (weighted RMS), stored fp16; codebooks shared per matrix.
- Additive codebooks M=2, group=8, 256 entries each => 2.0 bpw for layer linears/lm_head.
- Embedding kept int8 per-row (lookup only); vision tower excluded (text-only artifact).
"""
import json, math, os, sys, time
import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

BF16 = os.path.expanduser("~/models/glimmer/bf16")
OUT = os.path.expanduser(os.environ.get("AQLM_OUT", "~/models/glimmer/aqlm-real/model-2x8-calib2"))
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_grad_enabled(False)
os.makedirs(OUT, exist_ok=True)

index = json.load(open(f"{BF16}/model.safetensors.index.json"))["weight_map"]
_handles = {}
def load(name):
    shard = index[name]
    if shard not in _handles:
        _handles[shard] = safe_open(f"{BF16}/{shard}", framework="pt")
    return _handles[shard].get_tensor(name)

def rmsnorm(x, w=None, eps=1e-5):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)

# ---------- AQLM core ----------
def assign(V, C, chunk=262144):
    """V [N,8] f32 cuda, C [256,8] -> codes uint8 [N]"""
    codes = torch.empty(V.shape[0], dtype=torch.uint8, device=DEV)
    cn = (C * C).sum(1)
    for i in range(0, V.shape[0], chunk):
        v = V[i:i+chunk].to(DEV).float()
        d = (v * v).sum(1, keepdim=True) - 2 * v @ C.T + cn
        codes[i:i+chunk] = d.argmin(1).to(torch.uint8)
    return codes

def update(V, codes, C, chunk=1048576):
    sums = torch.zeros_like(C); cnt = torch.zeros(256, device=DEV)
    for i in range(0, V.shape[0], chunk):
        c = codes[i:i+chunk].long()
        sums.index_add_(0, c, V[i:i+chunk].to(DEV).float())
        cnt.index_add_(0, c, torch.ones_like(c, dtype=torch.float32))
    nz = cnt > 0
    C[nz] = sums[nz] / cnt[nz].unsqueeze(1)
    return C

def kmeans_sample(V, iters=15, sample=262144, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    idx = torch.randint(0, V.shape[0], (min(sample, V.shape[0]),), generator=g, device=DEV)
    S = V[idx.cpu()].to(DEV).float()
    C = S[torch.randint(0, S.shape[0], (256,), generator=g, device=DEV)].clone()
    for _ in range(iters):
        codes = assign(S, C)
        C = update(S, codes, C)
    return C

def quantize(W, X, name, rounds=2):
    """W [out,in] bf16/fp16 cuda, X [N,in] fp16 cuda -> dict codes/cb/scale/h, What fp16"""
    t0 = time.time()
    out, inn = W.shape
    assert inn % 8 == 0
    h = (X.float() ** 2).mean(0) + 1e-8          # diag Hessian [in]
    sqh = h.sqrt()
    # row scale + weighted/normalized vectors, chunked over rows (lm_head is huge)
    row_scale = torch.empty(out, device=DEV)
    big = out * inn > 200_000_000
    V = torch.empty(out * inn // 8, 8, dtype=torch.float16 if big else torch.float32,
                    device='cpu' if big else DEV)
    for i in range(0, out, 8192):
        Wc = W[i:i+8192].float()
        rs = ((Wc ** 2) * h).sum(1).div(h.sum()).sqrt().clamp_min(1e-8)
        row_scale[i:i+8192] = rs
        V[i * inn // 8:(i + Wc.shape[0]) * inn // 8] = \
            (Wc * sqh / rs.unsqueeze(1)).reshape(-1, 8).to(V.dtype).cpu() if big else (Wc * sqh / rs.unsqueeze(1)).reshape(-1, 8)
    del W
    def residual(Cother, codes_other):
        R = torch.empty_like(V)
        for i in range(0, V.shape[0], 1048576):
            R[i:i+1048576] = (V[i:i+1048576].to(DEV).float() - Cother[codes_other[i:i+1048576].long()]).to(V.dtype).cpu() if big else (V[i:i+1048576].float() - Cother[codes_other[i:i+1048576].long()]).to(V.dtype)
        return R
    C1 = kmeans_sample(V, seed=1)
    codes1 = assign(V, C1)
    R = residual(C1, codes1)
    C2 = kmeans_sample(R, seed=2)
    del R
    codes2 = None
    for r in range(rounds):
        R = residual(C1, codes1); codes2 = assign(R, C2); C2 = update(R, codes2, C2); del R
        R = residual(C2, codes2); codes1 = assign(R, C1); C1 = update(R, codes1, C1); del R
    R = residual(C1, codes1); codes2 = assign(R, C2); del R
    num = den = 0.0
    for i in range(0, V.shape[0], 1048576):
        approx = C1[codes1[i:i+1048576].long()] + C2[codes2[i:i+1048576].long()]
        vf = V[i:i+1048576].to(DEV).float()
        num += ((vf - approx) ** 2).sum().item(); den += (vf ** 2).sum().item()
    rel = math.sqrt(num / den)
    del V
    What = torch.empty(out, inn, dtype=torch.float16, device=DEV)
    for i in range(0, out, 8192):
        n = min(8192, out - i)
        a = (C1[codes1[i * inn // 8:(i + n) * inn // 8].long()]
             + C2[codes2[i * inn // 8:(i + n) * inn // 8].long()]).reshape(n, inn)
        What[i:i+n] = (a / sqh * row_scale[i:i+n].unsqueeze(1)).to(torch.float16)
    codes = torch.stack([codes1, codes2], dim=1).reshape(out, inn // 8, 2).cpu().numpy()
    cb = torch.stack([C1, C2]).cpu().numpy().astype(np.float16)   # [2,256,8]
    print(f"  {name}: {out}x{inn} rel_werr={rel:.4f} {time.time()-t0:.1f}s", flush=True)
    return dict(codes=codes, cb=cb, scale=row_scale.cpu().numpy().astype(np.float16),
                h=h.cpu().numpy().astype(np.float32), rel=rel), What

def save_q(prefix, q):
    q["codes"].tofile(f"{OUT}/{prefix}_codes.u8")
    q["cb"].tofile(f"{OUT}/{prefix}_cb.f16")
    q["scale"].tofile(f"{OUT}/{prefix}_scale.f16")
    q["h"].tofile(f"{OUT}/{prefix}_h.f32")

def lin(X, What):
    return X @ What.T

# ---------- calibration data ----------
def build_calibration(nseq=8, seqlen=512):
    texts = []
    calib = open(os.path.expanduser("~/models/glimmer/aqlm/calib.txt")).read()
    # calib.txt mixes java/luau/chat/prose: split in 4 so each part gets its own sequence
    step = len(calib) // 4
    texts += [calib[i * step:(i + 1) * step] for i in range(4)]
    # public code: llama.cpp sources (C++), conversion python
    import glob
    for pat in ["~/llama.cpp/src/models/muse-glimmer.cpp", "~/llama.cpp/conversion/muse_glimmer.py",
                "~/llama.cpp/README.md"]:
        p = os.path.expanduser(pat)
        if os.path.exists(p):
            texts.append(open(p, errors="ignore").read()[:60000])
    # PT-BR / EN prose synthetic (written for this calibration, no private data)
    prose = ("A arquitetura de sistemas distribuídos exige atenção a latência, consistência e "
             "tolerância a falhas. Quando um serviço depende de outro, o tempo de resposta total "
             "é a soma dos tempos individuais mais o custo de rede. Bancos de dados relacionais "
             "usam índices em árvore B para localizar registros em tempo logarítmico. "
             "The history of computing is marked by steady improvements in memory bandwidth, "
             "and modern accelerators trade precision for throughput in machine learning workloads. "
             "Quantization reduces the number of bits per weight, which lowers memory traffic "
             "during autoregressive decoding, where each token requires reading the full model. ") * 8
    texts.append(prose)
    tok = Tokenizer.from_file(f"{BF16}/tokenizer.json")
    # one sequence per source, round robin, so every source is really used
    encoded = [tok.encode(t).ids for t in texts]
    cursor = [0] * len(encoded)
    seqs = []
    for i in range(nseq):
        k = i % len(encoded)
        src = encoded[k]
        seqs.append([src[(cursor[k] + j) % len(src)] for j in range(seqlen)])
        cursor[k] += seqlen
    if nseq < len(encoded):
        print(f"WARNING: nseq={nseq} < {len(encoded)} sources, some are unused", flush=True)
    print(f"calibration: {nseq * seqlen} tokens, {min(nseq, len(encoded))}/{len(encoded)} sources, "
          f"source sizes {[len(e) for e in encoded]}", flush=True)
    return torch.tensor(seqs, dtype=torch.long)

def rope_rotate_half(x, pos, theta=500000.0):
    # x [B,heads,T,128], HF rotate_half layout
    d = x.shape[-1]
    freqs = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float().unsqueeze(-1) * freqs          # [T,64]
    cos = torch.cat([ang.cos(), ang.cos()], -1)      # [T,128]
    sin = torch.cat([ang.sin(), ang.sin()], -1)
    x1, x2 = x[..., :d//2], x[..., d//2:]
    rot = torch.cat([-x2, x1], -1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)

def main():
    only_layer = int(sys.argv[1]) if len(sys.argv) > 1 else None
    ids = build_calibration()
    B, T = ids.shape
    emb = load("model.language_model.embed_tokens.weight")   # [vocab,6656] bf16 cpu
    vocab, hidden = emb.shape
    # embedding int8 per-row
    if not os.path.exists(f"{OUT}/embed.bin"):
        e = emb.float()
        s = e.abs().amax(1).clamp_min(1e-8) / 127.0
        q = (e / s.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
        q.numpy().tofile(f"{OUT}/embed.bin")
        s.numpy().astype(np.float32).tofile(f"{OUT}/embed_scale.f32")
        print("embed int8 saved", q.shape, flush=True)
        del e, q
    H = emb[ids].to(DEV, torch.float16)              # [B,T,6656]
    H = rmsnorm(H)                                   # scaleless embed norm
    pos = torch.arange(T, device=DEV)
    meta = {"hidden": hidden, "vocab": vocab, "layers": 52, "group": 8, "codebooks": 2,
            "embed": "int8-row", "rel_errors": {}}
    for il in range(52):
        marker = f"{OUT}/layer{il:02d}.done"
        # we still must propagate even if saved (need H for next layers / lm_head):
        # if saved, dequant from saved codes instead of requantizing.
        saved = os.path.exists(marker)
        if only_layer is not None and il > only_layer:
            break
        print(f"layer {il} {'(saved, propagate)' if saved else ''}", flush=True)
        p = f"model.language_model.layers.{il}"
        def W(name):
            return load(f"{p}.{name}.weight").to(DEV, torch.float16)
        def normw(name):
            return load(f"{p}.{name}.weight").float().to(DEV) + 1.0
        def get_q(prefix, Wm, X):
            if saved:
                out, inn = Wm.shape
                codes = np.fromfile(f"{OUT}/{prefix}_codes.u8", dtype=np.uint8).reshape(out, inn//8, 2)
                cb = np.fromfile(f"{OUT}/{prefix}_cb.f16", dtype=np.float16).reshape(2, 256, 8)
                scale = np.fromfile(f"{OUT}/{prefix}_scale.f16", dtype=np.float16)
                h = np.fromfile(f"{OUT}/{prefix}_h.f32", dtype=np.float32)
                codes_t = torch.from_numpy(codes.astype(np.int64)).to(DEV)
                cb_t = torch.from_numpy(cb.astype(np.float32)).to(DEV)
                approx = cb_t[0][codes_t[..., 0]] + cb_t[1][codes_t[..., 1]]
                What = (approx.reshape(out, inn) / torch.from_numpy(np.sqrt(h)).to(DEV)
                        * torch.from_numpy(scale.astype(np.float32)).to(DEV).unsqueeze(1)).to(torch.float16)
                return What
            q, What = quantize(Wm, X.reshape(-1, X.shape[-1]), prefix)
            save_q(prefix, q)
            meta["rel_errors"][prefix] = q["rel"]
            return What
        inp = H
        Xn = rmsnorm(H, normw("input_layernorm"))
        Xf = Xn.reshape(-1, hidden)
        Wq = get_q(f"l{il:02d}_q", W("self_attn.q_proj"), Xf)
        Wk = get_q(f"l{il:02d}_k", W("self_attn.k_proj"), Xf)
        Wv = get_q(f"l{il:02d}_v", W("self_attn.v_proj"), Xf)
        Wg = get_q(f"l{il:02d}_attngate", W("self_attn.gate_proj"), Xf)
        Q = lin(Xn, Wq).reshape(B, T, 32, 128).transpose(1, 2)
        K = lin(Xn, Wk).reshape(B, T, 2, 128).transpose(1, 2)
        Vv = lin(Xn, Wv).reshape(B, T, 2, 128).transpose(1, 2)
        gate = torch.sigmoid(lin(Xn, Wg).float()).to(torch.float16)
        del Wq, Wk, Wv, Wg
        Q = rmsnorm(Q) * 3.87
        K = rmsnorm(K)
        is_swa = (il % 4 != 3)
        if is_swa:
            Q = rope_rotate_half(Q, pos); K = rope_rotate_half(K, pos)
        # GQA expand kv 2 -> 32
        Ke = K.repeat_interleave(16, dim=1); Ve = Vv.repeat_interleave(16, dim=1)
        att = torch.nn.functional.scaled_dot_product_attention(
            Q.float(), Ke.float(), Ve.float(), is_causal=True,
            scale=1.0 / math.sqrt(128)).to(torch.float16)
        # NOTE: sliding window 2048 > T=512, causal mask already exact for calibration
        att = att.transpose(1, 2).reshape(B, T, 4096) * gate
        Wo = get_q(f"l{il:02d}_o", W("self_attn.o_proj"), att.reshape(-1, 4096))
        cur = lin(att, Wo); del Wo
        cur = rmsnorm(cur, normw("post_attention_layernorm"), eps=1e-8)
        ffn_inp = (cur.float() + inp.float()).to(torch.float16)
        Xn2 = rmsnorm(ffn_inp, normw("pre_feedforward_layernorm"))
        Xf2 = Xn2.reshape(-1, hidden)
        Wgate = get_q(f"l{il:02d}_gate", W("mlp.gate_proj"), Xf2)
        Wup = get_q(f"l{il:02d}_up", W("mlp.up_proj"), Xf2)
        sw = (torch.nn.functional.silu(lin(Xn2, Wgate).float()) * lin(Xn2, Wup).float()).to(torch.float16)
        del Wgate, Wup
        Wdown = get_q(f"l{il:02d}_down", W("mlp.down_proj"), sw.reshape(-1, 19968))
        cur = lin(sw, Wdown); del Wdown
        cur = rmsnorm(cur, normw("post_feedforward_layernorm"), eps=1e-8)
        H = (cur.float() + ffn_inp.float()).to(torch.float16)
        if not saved:
            for nm in ["input_layernorm", "post_attention_layernorm",
                       "pre_feedforward_layernorm", "post_feedforward_layernorm"]:
                (load(f"{p}.{nm}.weight").float() + 1.0).numpy().astype(np.float32).tofile(
                    f"{OUT}/l{il:02d}_{nm}.f32")
            open(marker, "w").write("done\n")
            json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
        print(f"  H mean={H.float().mean().item():.4f} std={H.float().std().item():.4f}", flush=True)
    if only_layer is None:
        fn = load("model.language_model.norm.weight").float()
        fn.numpy().astype(np.float32).tofile(f"{OUT}/final_norm.f32")
        Xn = rmsnorm(H, fn.to(DEV))
        torch.save(Xn.cpu(), f"{OUT}/final_hidden.pt")
        if not os.path.exists(f"{OUT}/lm_head.done"):
            q, _ = quantize(load("lm_head.weight").to(DEV, torch.float16),
                            Xn.reshape(-1, hidden), "lm_head")
            save_q("lm_head", q); meta["rel_errors"]["lm_head"] = q["rel"]
            open(f"{OUT}/lm_head.done", "w").write("done\n")
        json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    print("QUANTIZE_DONE", flush=True)

if __name__ == "__main__":
    main()
