import json, math, os, subprocess, sys, time
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "peft", "datasets", "accelerate"])
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B"
SEQ = 1024
EVAL_CHUNKS = 24
TRAIN_TOKENS = 1_000_000
BATCH = 1
ACCUM = 4
RESULTS = {"model": MODEL, "variants": {}}
def save():
    with open("/kaggle/working/results.json", "w") as f: json.dump(RESULTS, f, indent=1)
    print("RESULTS", json.dumps(RESULTS), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
print("loading data", flush=True)
train_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
eval_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
def chunks(ds, n, skip=0):
    need = (skip+n)*SEQ; buf = []
    for t in ds["text"]:
        if not t.strip(): continue
        buf.extend(tok(t, add_special_tokens=False).input_ids)
        if len(buf) >= need: break
    ids = torch.tensor(buf[:need])
    return torch.stack([ids[i*SEQ:(i+1)*SEQ] for i in range(skip, skip+n)])
eval_ids = chunks(eval_ds, EVAL_CHUNKS)
train_ids = chunks(train_ds, TRAIN_TOKENS//SEQ + 64, skip=100)
print("eval", eval_ids.shape, "train", train_ids.shape, flush=True)

def load_model():
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto", max_memory={0:"13GiB",1:"13GiB","cpu":"24GiB"})

@torch.no_grad()
def evaluate(model, ref_top1=None):
    model.eval(); tot_nll, tot_tok, agree = 0.0, 0, 0
    top1_all = []
    for i in range(0, len(eval_ids), 1):
        x = eval_ids[i:i+1].to(model.device)
        logits = model(x).logits[:, :-1].float()
        tgt = x[:, 1:]
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        tot_nll += nll.item(); tot_tok += tgt.numel()
        t1 = logits.argmax(-1).cpu(); top1_all.append(t1)
        if ref_top1 is not None:
            agree += (t1 == ref_top1[i:i+1]).sum().item()
    ppl = math.exp(tot_nll/tot_tok)
    out = {"ppl": round(ppl, 3)}
    if ref_top1 is not None: out["top1_vs_intact"] = round(agree/tot_tok, 4)
    return out, torch.cat(top1_all)

print("loading intact", flush=True)
model = load_model()
base, ref_top1 = evaluate(model)
RESULTS["intact"] = base; save()
print("intact", base, flush=True)

# importancia de camada: cosseno entrada/saida
print("layer importance", flush=True)
layers = model.model.layers
sums = [0.0]*len(layers); counts = [0]*len(layers)
hooks = []
def mk(i):
    def hook(mod, inp, out):
        a = inp[0].detach().float(); b = (out[0] if isinstance(out, tuple) else out).detach().float().to(a.device)
        cos = torch.nn.functional.cosine_similarity(a.reshape(-1, a.size(-1)), b.reshape(-1, b.size(-1)), dim=-1)
        sums[i] += cos.mean().item(); counts[i] += 1
    return hook
for i, l in enumerate(layers): hooks.append(l.register_forward_hook(mk(i)))
with torch.no_grad():
    for i in range(0, 8, 1):
        model(eval_ids[i:i+1].to(model.device))
for h in hooks: h.remove()
cos = [s/max(c,1) for s, c in zip(sums, counts)]
ranking = sorted(range(len(cos)), key=lambda i: -cos[i])
RESULTS["layer_cos"] = [round(c,4) for c in cos]
RESULTS["ranking_redundant_first"] = ranking
save(); print("ranking", ranking, flush=True)
del model
import gc; gc.collect(); torch.cuda.empty_cache()

from peft import LoraConfig, get_peft_model

def run_variant(name, n_prune):
    print(f"=== variant {name} prune {n_prune}", flush=True)
    drop = set(ranking[:n_prune])
    model = load_model()
    keep = [l for i, l in enumerate(model.model.layers) if i not in drop]
    model.model.layers = torch.nn.ModuleList(keep)
    model.config.num_hidden_layers = len(keep)
    for i,l in enumerate(keep):
        l.self_attn.layer_idx = i
    model.config.use_cache = False
    n_params = sum(p.numel() for p in model.parameters())
    curve = []
    ev, _ = evaluate(model, ref_top1)
    curve.append({"tokens": 0, **ev}); print(name, curve[-1], flush=True)
    cfg = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    scaler = torch.amp.GradScaler('cuda')
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.0)
    steps = TRAIN_TOKENS // (BATCH*ACCUM*SEQ)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-5, total_steps=steps)
    eval_every = max(1, steps//4)
    t0 = time.time(); trained = 0
    model.train()
    for step in range(steps):
        loss = None
        for a in range(ACCUM):
            x = train_ids[(step*ACCUM+a)*BATCH:(step*ACCUM+a+1)*BATCH].to(model.device)
            loss = model(x, labels=x).loss / ACCUM
            scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        trained += BATCH*ACCUM*SEQ
        if (step+1) % 20 == 0:
            print(name, step+1, "/", steps, "loss", round(loss.item(),4),
                  "tok/s", round(trained/(time.time()-t0)), flush=True)
        if (step+1) % eval_every == 0 or step == steps-1:
            ev, _ = evaluate(model, ref_top1)
            curve.append({"tokens": trained, **ev, "train_tok_s": round(trained/(time.time()-t0))})
            print(name, curve[-1], flush=True)
            RESULTS["variants"][name] = {"prune_layers": sorted(drop), "params_b": round(n_params/1e9,2), "curve": curve}
            save(); model.train()
    RESULTS["variants"][name] = {"prune_layers": sorted(drop), "params_b": round(n_params/1e9,2),
        "curve": curve, "wall_s": round(time.time()-t0)}
    save()
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()

# prune17 done previous run
run_variant("prune30_6gb_target", 11)
print("DONE", flush=True)
save()
