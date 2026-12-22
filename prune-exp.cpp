// Experimento de pruning zero-shot do Muse Glimmer.
// Modos:
//   importance model prompt.txt label ngl   -> CSV por camada (cosseno, normas relativas)
//   eval       model corpus.txt ngl out.csv -> PPL + dump top1/nll por token
//   gen        model prompt.txt ngl ntok    -> geracao greedy + tok/s decode
// Skip de camadas via env GLIMMER_SKIP_LAYERS / GLIMMER_SKIP_ATTN / GLIMMER_SKIP_FFN
// (patch em src/models/muse-glimmer.cpp + placement em src/llama-model.cpp).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <unistd.h>

static std::string read_file(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "nao abriu %s\n", path); exit(1); }
    std::string s; char buf[8192]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, r);
    fclose(f);
    return s;
}

static llama_model * load_model(const char * path, int ngl) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) { fprintf(stderr, "load falhou\n"); exit(1); }
    return m;
}

static std::vector<llama_token> tokenize(llama_model * m, const std::string & text) {
    const llama_vocab * vocab = llama_model_get_vocab(m);
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (n < 0) { fprintf(stderr, "tokenize falhou\n"); exit(1); }
    toks.resize(n);
    return toks;
}

// ---------- importance ----------
struct LayerAcc {
    long long ntok = 0;
    double cos = 0, rel = 0, rel_attn = 0, rel_ffn = 0;
};
static std::map<int, LayerAcc> g_acc;
static std::vector<float> g_prev;    // residual de entrada do bloco atual [n_embd x ntok]
static std::vector<float> g_ffninp;  // residual apos atencao
static int64_t g_nembd = 0, g_ntok = 0;
static std::vector<uint8_t> g_buf;

static const float * tensor_f32(ggml_tensor * t) {
    // assume F32 contiguo por coluna com stride nb[1]; copia se preciso
    size_t nbytes = ggml_nbytes(t);
    if (t->type != GGML_TYPE_F32) return nullptr;
    if (ggml_backend_buffer_is_host(t->buffer) && t->nb[0] == sizeof(float)) {
        return (const float *) t->data; // colunas com stride nb[1]/4
    }
    g_buf.resize(nbytes);
    ggml_backend_tensor_get(t, g_buf.data(), 0, nbytes);
    return (const float *) g_buf.data();
}

static void copy_cols(ggml_tensor * t, std::vector<float> & dst) {
    const float * d = tensor_f32(t);
    int64_t ne = t->ne[0], nt = t->ne[1];
    size_t stride = t->nb[1] / sizeof(float);
    dst.resize(ne * nt);
    for (int64_t j = 0; j < nt; j++)
        memcpy(&dst[j * ne], d + j * stride, ne * sizeof(float));
    g_nembd = ne; g_ntok = nt;
}

static bool cb(ggml_tensor * t, bool ask, void *) {
    bool want = strstr(t->name, "embd_norm") || strstr(t->name, "ffn_inp") || strstr(t->name, "l_out");
    if (ask) return want;
    if (!want || t->ne[1] <= 0) return true;
    if (strstr(t->name, "embd_norm")) { copy_cols(t, g_prev); return true; }
    const char * dash = strrchr(t->name, '-');
    int layer = dash ? atoi(dash + 1) : -1;
    if (strstr(t->name, "ffn_inp")) { copy_cols(t, g_ffninp); return true; }
    // l_out
    std::vector<float> out;
    copy_cols(t, out);
    // ultima camada: inp_out_ids reduz para 1 token; usa a ultima coluna do residual
    if (g_ntok == 1 && (int64_t) g_prev.size() > g_nembd) {
        int64_t prev_tok = (int64_t) g_prev.size() / g_nembd;
        std::vector<float> last(g_prev.end() - g_nembd, g_prev.end());
        g_prev.swap(last);
        if ((int64_t) g_ffninp.size() == prev_tok * g_nembd) {
            std::vector<float> lastf(g_ffninp.end() - g_nembd, g_ffninp.end());
            g_ffninp.swap(lastf);
        }
    }
    if ((int64_t) g_prev.size() != g_nembd * g_ntok) return true;
    LayerAcc & a = g_acc[layer];
    for (int64_t j = 0; j < g_ntok; j++) {
        const float * in = &g_prev[j * g_nembd];
        const float * o  = &out[j * g_nembd];
        const float * fi = g_ffninp.size() == g_prev.size() ? &g_ffninp[j * g_nembd] : in;
        double dot=0, nin=0, nout=0, dtot=0, dattn=0, dffn=0;
        for (int64_t i = 0; i < g_nembd; i++) {
            dot += (double) in[i] * o[i];
            nin += (double) in[i] * in[i];
            nout += (double) o[i] * o[i];
            double d = o[i] - in[i];  dtot  += d * d;
            double da = fi[i] - in[i]; dattn += da * da;
            double df = o[i] - fi[i];  dffn  += df * df;
        }
        if (nin <= 0 || nout <= 0) continue;
        a.ntok++;
        a.cos += dot / sqrt(nin * nout);
        a.rel += sqrt(dtot / nin);
        a.rel_attn += sqrt(dattn / nin);
        a.rel_ffn += sqrt(dffn / nin);
    }
    g_prev.swap(out);
    return true;
}

static int mode_importance(int argc, char ** argv) {
    // importance model prompt label ngl
    std::string prompt = read_file(argv[3]);
    llama_backend_init();
    llama_model * model = load_model(argv[2], atoi(argv[5]));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 10;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    auto toks = tokenize(model, prompt);
    fprintf(stderr, "tokens=%zu\n", toks.size());
    for (size_t i = 0; i < toks.size(); i += 256) {
        int m = (int) std::min<size_t>(256, toks.size() - i);
        llama_batch batch = llama_batch_init(m, 0, 1);
        for (int j = 0; j < m; j++) {
            batch.token[j] = toks[i + j]; batch.pos[j] = (int32_t)(i + j);
            batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
            batch.logits[j] = (j == m - 1);
        }
        batch.n_tokens = m;
        if (llama_decode(ctx, batch)) { fprintf(stderr, "decode falhou\n"); return 1; }
        llama_batch_free(batch);
    }
    printf("label,layer,ntokens,cos_in_out,rel_update,rel_attn,rel_ffn\n");
    for (auto & kv : g_acc) {
        auto & a = kv.second;
        if (!a.ntok) continue;
        printf("%s,%d,%lld,%.6f,%.6f,%.6f,%.6f\n", argv[4], kv.first, a.ntok,
               a.cos / a.ntok, a.rel / a.ntok, a.rel_attn / a.ntok, a.rel_ffn / a.ntok);
    }
    fflush(stdout);
    _exit(0); // evita segfault de teardown ja observado; dados ja escritos
}

// ---------- eval: perplexidade + top1 ----------
static int mode_eval(int argc, char ** argv) {
    // eval model corpus ngl out.csv
    std::string corpus = read_file(argv[3]);
    llama_backend_init();
    llama_model * model = load_model(argv[2], atoi(argv[4]));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 10;
    llama_context * ctx = llama_init_from_model(model, cp);
    auto toks = tokenize(model, corpus);
    const int CAP = 2040;
    if ((int) toks.size() > CAP) toks.resize(CAP);
    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = fopen(argv[5], "w");
    fprintf(out, "pos,target,top1,nll\n");
    double sum_nll = 0; long long cnt = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i + 1 < toks.size(); i += 256) {
        int m = (int) std::min<size_t>(256, toks.size() - i);
        llama_batch batch = llama_batch_init(m, 0, 1);
        for (int j = 0; j < m; j++) {
            batch.token[j] = toks[i + j]; batch.pos[j] = (int32_t)(i + j);
            batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
            batch.logits[j] = 1;
        }
        batch.n_tokens = m;
        if (llama_decode(ctx, batch)) { fprintf(stderr, "decode falhou\n"); return 1; }
        for (int j = 0; j + 1 < m; j++) {
            const float * logits = llama_get_logits_ith(ctx, j);
            int target = toks[i + j + 1];
            float mx = logits[0]; int top1 = 0;
            for (int v = 1; v < n_vocab; v++) if (logits[v] > mx) { mx = logits[v]; top1 = v; }
            double s = 0;
            for (int v = 0; v < n_vocab; v++) s += exp((double) logits[v] - mx);
            double nll = (mx + log(s)) - logits[target];
            sum_nll += nll; cnt++;
            fprintf(out, "%zu,%d,%d,%.6f\n", i + j, target, top1, nll);
        }
        llama_batch_free(batch);
    }
    fclose(out);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("tokens=%lld ppl=%.4f mean_nll=%.6f eval_tok_s=%.2f\n",
           cnt, exp(sum_nll / cnt), sum_nll / cnt, cnt / sec);
    fflush(stdout);
    _exit(0);
}

// ---------- gen: greedy ----------
static int mode_gen(int argc, char ** argv) {
    // gen model prompt ngl ntok
    std::string prompt = read_file(argv[3]);
    int ntok = atoi(argv[5]);
    llama_backend_init();
    llama_model * model = load_model(argv[2], atoi(argv[4]));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 256; cp.n_ubatch = 256; cp.n_threads = 10;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    auto toks = tokenize(model, prompt);
    llama_batch batch = llama_batch_init((int) toks.size(), 0, 1);
    for (size_t j = 0; j < toks.size(); j++) {
        batch.token[j] = toks[j]; batch.pos[j] = (int32_t) j;
        batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
        batch.logits[j] = (j + 1 == toks.size());
    }
    batch.n_tokens = (int32_t) toks.size();
    auto t0 = std::chrono::steady_clock::now();
    if (llama_decode(ctx, batch)) { fprintf(stderr, "prefill falhou\n"); return 1; }
    llama_batch_free(batch);
    double prefill_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int n_vocab = llama_vocab_n_tokens(vocab);
    std::string gen;
    auto t1 = std::chrono::steady_clock::now();
    int produced = 0;
    for (int step = 0; step < ntok; step++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        int top1 = 0; float mx = logits[0];
        for (int v = 1; v < n_vocab; v++) if (logits[v] > mx) { mx = logits[v]; top1 = v; }
        if (llama_vocab_is_eog(vocab, top1)) break;
        char piece[256];
        int plen = llama_token_to_piece(vocab, top1, piece, sizeof piece, 0, true);
        if (plen > 0) gen.append(piece, plen);
        produced++;
        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = top1; b.pos[0] = (int32_t)(toks.size() + step);
        b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode falhou\n"); return 1; }
        llama_batch_free(b);
    }
    double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    printf("===GEN===\n%s\n===END===\n", gen.c_str());
    printf("prefill_tok=%zu prefill_s=%.2f gen_tok=%d decode_tok_s=%.2f\n",
           toks.size(), prefill_sec, produced, produced / dec_sec);
    fflush(stdout);
    _exit(0);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "uso: prune-exp importance|eval|gen ...\n"); return 1; }
    if (!strcmp(argv[1], "importance")) return mode_importance(argc, argv);
    if (!strcmp(argv[1], "eval")) return mode_eval(argc, argv);
    if (!strcmp(argv[1], "gen")) return mode_gen(argc, argv);
    fprintf(stderr, "modo desconhecido\n");
    return 1;
}
