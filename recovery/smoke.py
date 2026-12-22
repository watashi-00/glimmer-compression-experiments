import json, subprocess, sys
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.cuda.is_available()
    out["n_gpu"] = torch.cuda.device_count()
    out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    out["mem_gb"] = [round(torch.cuda.get_device_properties(i).total_memory/1e9,1) for i in range(torch.cuda.device_count())]
    if out["cuda"]:
        import time
        for i in range(out["n_gpu"]):
            a = torch.randn(4096,4096,device=f"cuda:{i}",dtype=torch.float16)
            for _ in range(3): a@a
            torch.cuda.synchronize(i); t=time.time()
            for _ in range(20): a@a
            torch.cuda.synchronize(i)
            out[f"tflops_gpu{i}"] = round(20*2*4096**3/(time.time()-t)/1e12,1)
except Exception as e:
    out["error"] = repr(e)
print(json.dumps(out))
with open("/kaggle/working/smoke.json","w") as f: json.dump(out,f)
