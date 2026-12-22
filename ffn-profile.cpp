// Coleta magnitudes |silu(gate)*up| (tensor ffn_swiglu) por camada via cb_eval.
// Uso: ffn-profile model.gguf prompt.txt label ngl
// Saida CSV em stdout: label,layer,ntokens,frac80,frac90,frac95,err_top10,err_top20,err_top30,mean_abs
// err_topK = fracao da massa L1 perdida ao manter so os K% maiores neuronios (por token, media)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <map>

struct Acc {
    long long ntok = 0;
    double frac80=0, frac90=0, frac95=0, err10=0, err20=0, err30=0, mass=0;
};
static std::map<int, Acc> g_acc;
static std::vector<uint8_t> g_buf;
static std::vector<float> g_vals;

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return strstr(t->name, "ffn_swiglu") != nullptr;
    if (!strstr(t->name, "ffn_swiglu")) return true;
    int layer = -1;
    const char * dash = strrchr(t->name, '-');
    if (dash) layer = atoi(dash + 1);
    int64_t n_ff = t->ne[0];
    int64_t ntok = t->ne[1];
    if (n_ff <= 0 || ntok <= 0) return true;
    size_t nbytes = ggml_nbytes(t);
    const uint8_t * data = nullptr;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        data = (const uint8_t *) t->data;
    } else {
        g_buf.resize(nbytes);
        ggml_backend_tensor_get(t, g_buf.data(), 0, nbytes);
        data = g_buf.data();
    }
    Acc & a = g_acc[layer];
    g_vals.resize(n_ff);
    for (int64_t tok = 0; tok < ntok; tok++) {
        double total = 0;
        for (int64_t i = 0; i < n_ff; i++) {
            size_t off = tok * t->nb[1] + i * t->nb[0];
            float v;
            if (t->type == GGML_TYPE_F32) v = *(const float *)(data + off);
            else if (t->type == GGML_TYPE_F16) v = ggml_fp16_to_fp32(*(const ggml_fp16_t *)(data + off));
            else if (t->type == GGML_TYPE_BF16) v = ggml_bf16_to_fp32(*(const ggml_bf16_t *)(data + off));
            else return true;
            g_vals[i] = fabsf(v);
            total += g_vals[i];
        }
        if (total <= 0) continue;
        std::sort(g_vals.begin(), g_vals.end(), [](float x, float y){ return x > y; });
        double cum = 0; int64_t i80=-1,i90=-1,i95=-1;
        double c10=0,c20=0,c30=0;
        int64_t k10 = n_ff/10, k20 = n_ff/5, k30 = n_ff*3/10;
        for (int64_t i = 0; i < n_ff; i++) {
            cum += g_vals[i];
            if (i80<0 && cum >= 0.80*total) i80 = i+1;
            if (i90<0 && cum >= 0.90*total) i90 = i+1;
            if (i95<0 && cum >= 0.95*total) i95 = i+1;
            if (i+1==k10) c10 = cum;
            if (i+1==k20) c20 = cum;
            if (i+1==k30) c30 = cum;
        }
        a.ntok++;
        a.frac80 += (double)i80/n_ff; a.frac90 += (double)i90/n_ff; a.frac95 += (double)i95/n_ff;
        a.err10 += 1.0 - c10/total; a.err20 += 1.0 - c20/total; a.err30 += 1.0 - c30/total;
        a.mass += total/n_ff;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "uso: %s model prompt.txt label ngl\n", argv[0]); return 1; }
    FILE * f = fopen(argv[2], "rb");
    std::string prompt; char buf[8192]; size_t r;
    while ((r = fread(buf,1,sizeof buf,f)) > 0) prompt.append(buf,r);
    fclose(f);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = atoi(argv[4]);
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr,"load falhou\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 10;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(prompt.size()+16);
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), true, true);
    toks.resize(n);
    fprintf(stderr, "tokens=%d\n", n);
    for (int i = 0; i < n; i += 512) {
        int m = std::min(512, n-i);
        llama_batch batch = llama_batch_init(m, 0, 1);
        for (int j = 0; j < m; j++) {
            batch.token[j] = toks[i+j]; batch.pos[j] = i+j;
            batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
            batch.logits[j] = (j == m-1);
        }
        batch.n_tokens = m;
        if (llama_decode(ctx, batch)) { fprintf(stderr,"decode falhou\n"); return 1; }
        llama_batch_free(batch);
    }
    printf("label,layer,ntokens,frac80,frac90,frac95,err_top10,err_top20,err_top30,mean_abs\n");
    for (auto & kv : g_acc) {
        Acc & a = kv.second;
        if (!a.ntok) continue;
        printf("%s,%d,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f\n", argv[3], kv.first, a.ntok,
            a.frac80/a.ntok, a.frac90/a.ntok, a.frac95/a.ntok,
            a.err10/a.ntok, a.err20/a.ntok, a.err30/a.ntok, a.mass/a.ntok);
    }
    return 0;
}
