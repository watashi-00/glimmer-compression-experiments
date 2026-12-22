// Viabilidade de roteamento MoE: coleta |silu(gate)*up| por token/camada (subamostra),
// agrupa neuronios em experts por coativacao (sketch + kmeans balanceado) e mede
// fracao da massa capturada por router oraculo top-1/top-2, vs baseline estatico.
// Uso: moe-viability model.gguf ngl prompt1 label1 [prompt2 label2 ...]
// Saida: CSV de configs + CSV por camada (config gate) em stdout, logs em stderr.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>

static const int NL = 52;
static const int KEEP_PER_PROMPT = 192;
static int g_nff = 0;
static int g_step = 1;
static int g_prompt_idx = 0;
static int g_tok_base = 0;              // posicao global do token no prompt atual
static std::vector<int> g_layer_call;   // chamadas por camada no prompt atual
static std::vector<int> g_kept_domain;  // dominio de cada token mantido
static std::vector<int> g_kept_split;   // 0 cluster, 1 eval
// acts[layer][kept][neuron] fp16
static std::vector<std::vector<ggml_fp16_t>> g_acts;
static std::vector<uint8_t> g_buf;

static uint64_t hash64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33; return x;
}

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return strstr(t->name, "ffn_swiglu") != nullptr;
    if (!strstr(t->name, "ffn_swiglu")) return true;
    const char * dash = strrchr(t->name, '-');
    int layer = dash ? atoi(dash + 1) : -1;
    if (layer < 0 || layer >= NL) return true;
    int64_t n_ff = t->ne[0], ntok = t->ne[1];
    if (n_ff <= 0 || ntok <= 0) return true;
    if (g_nff == 0) g_nff = (int)n_ff;
    size_t nbytes = ggml_nbytes(t);
    const uint8_t * data = nullptr;
    if (ggml_backend_buffer_is_host(t->buffer)) data = (const uint8_t *) t->data;
    else { g_buf.resize(nbytes); ggml_backend_tensor_get(t, g_buf.data(), 0, nbytes); data = g_buf.data(); }
    int call = g_layer_call[layer]++;
    // posicao do primeiro token deste batch: batches de 512 sequenciais
    int base = call * 128;
    for (int64_t tok = 0; tok < ntok; tok++) {
        int pos = base + (int)tok;
        if (pos % g_step != 0) continue;
        int kept_idx = pos / g_step;
        if (kept_idx >= KEEP_PER_PROMPT) continue;
        int global_kept = g_prompt_idx * KEEP_PER_PROMPT + kept_idx;
        if ((int)g_acts[layer].size() < (global_kept + 1) * g_nff)
            g_acts[layer].resize((global_kept + 1) * g_nff, 0);
        ggml_fp16_t * dst = &g_acts[layer][(size_t)global_kept * g_nff];
        for (int64_t i = 0; i < n_ff; i++) {
            size_t off = tok * t->nb[1] + i * t->nb[0];
            float v;
            if (t->type == GGML_TYPE_F32) v = *(const float *)(data + off);
            else if (t->type == GGML_TYPE_F16) v = ggml_fp16_to_fp32(*(const ggml_fp16_t *)(data + off));
            else if (t->type == GGML_TYPE_BF16) v = ggml_bf16_to_fp32(*(const ggml_bf16_t *)(data + off));
            else return true;
            dst[i] = ggml_fp32_to_fp16(fabsf(v));
        }
    }
    return true;
}

struct Config { int experts; double shared_frac; };
struct Result {
    double cap_top1 = 0, cap_top2 = 0, active_top1 = 0, active_top2 = 0;
    double static_cap = 0; long long n = 0;
    std::vector<double> dom_cap_top2; std::vector<long long> dom_n;
    std::vector<double> layer_cap_top2; std::vector<long long> layer_n;
};

int main(int argc, char ** argv) {
    if (argc < 5 || ((argc - 3) % 2) != 0) {
        fprintf(stderr, "uso: %s model ngl prompt label [...]\n", argv[0]); return 1;
    }
    int ngl = atoi(argv[2]);
    int nprompts = (argc - 3) / 2;
    std::vector<std::string> labels;
    for (int i = 0; i < nprompts; i++) labels.push_back(argv[4 + 2*i]);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load falhou\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 128; cp.n_ubatch = 128; cp.n_threads = 10;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    g_acts.assign(NL, {});

    for (int p = 0; p < nprompts; p++) {
        FILE * f = fopen(argv[3 + 2*p], "rb");
        std::string prompt; char buf[8192]; size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) prompt.append(buf, r);
        fclose(f);
        std::vector<llama_token> toks(prompt.size() + 16);
        int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), true, true);
        toks.resize(n);
        g_step = std::max(1, n / KEEP_PER_PROMPT);
        g_prompt_idx = p;
        g_layer_call.assign(NL, 0);
        llama_memory_clear(llama_get_memory(ctx), true);
        fprintf(stderr, "prompt %s tokens=%d step=%d\n", labels[p].c_str(), n, g_step);
        for (int i = 0; i < n; i += 128) {
            int m = std::min(128, n - i);
            llama_batch batch = llama_batch_init(m, 0, 1);
            for (int j = 0; j < m; j++) {
                batch.token[j] = toks[i+j]; batch.pos[j] = i+j;
                batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
                batch.logits[j] = (j == m-1);
            }
            batch.n_tokens = m;
            if (llama_decode(ctx, batch)) { fprintf(stderr, "decode falhou\n"); return 1; }
            llama_batch_free(batch);
        }
    }
    int nkept = nprompts * KEEP_PER_PROMPT;
    fprintf(stderr, "coletado: nff=%d nkept=%d acts[0]=%zu\n", g_nff, nkept, g_acts[0].size());
    // tokens mantidos validos: todos os prompts tem > KEEP*step tokens? verifica tamanho
    for (int l = 0; l < NL; l++)
        if ((int)g_acts[l].size() < nkept * g_nff) g_acts[l].resize((size_t)nkept * g_nff, 0);


    // Validacao do gate E8 s10 com tres construcoes de experts:
    // 0=kmeans perfil completo (128 tokens), 1=chunk por massa media, 2=round-robin por massa
    struct VRes { double cap1=0, cap2=0, act2=0; long long n=0; };
    std::vector<VRes> vres(3);
    const int E = 8;
    #pragma omp parallel for schedule(dynamic)
    for (int layer = 0; layer < NL; layer++) {
        std::vector<float> share((size_t)nkept * g_nff);
        std::vector<double> tot(nkept, 0);
        for (int k = 0; k < nkept; k++) {
            const ggml_fp16_t * row = &g_acts[layer][(size_t)k * g_nff];
            double s = 0;
            for (int i = 0; i < g_nff; i++) s += ggml_fp16_to_fp32(row[i]);
            tot[k] = s;
            if (s > 0) for (int i = 0; i < g_nff; i++)
                share[(size_t)k * g_nff + i] = (float)(ggml_fp16_to_fp32(row[i]) / s);
        }
        if (tot[0] <= 0 && tot[nkept/2] <= 0) continue;
        std::vector<int> cluster_toks, eval_toks;
        for (int k = 0; k < nkept; k++) {
            if (tot[k] <= 0) continue;
            int within = k % KEEP_PER_PROMPT;
            (within % 2 == 0 ? cluster_toks : eval_toks).push_back(k);
        }
        std::vector<double> mean_share(g_nff, 0);
        for (int k : cluster_toks)
            for (int i = 0; i < g_nff; i++) mean_share[i] += share[(size_t)k * g_nff + i];
        for (int i = 0; i < g_nff; i++) mean_share[i] /= cluster_toks.size();
        std::vector<int> by_mass(g_nff);
        std::iota(by_mass.begin(), by_mass.end(), 0);
        std::sort(by_mass.begin(), by_mass.end(), [&](int a, int b){ return mean_share[a] > mean_share[b]; });
        int nshared = (int)(0.10 * g_nff);
        std::vector<char> is_shared(g_nff, 0);
        for (int i = 0; i < nshared; i++) is_shared[by_mass[i]] = 1;
        std::vector<int> pool;
        for (int i = 0; i < g_nff; i++) if (!is_shared[i]) pool.push_back(i);
        int P = pool.size();
        std::vector<std::vector<int>> expert_of(3, std::vector<int>(g_nff, -1));
        // metodo 1: chunk contiguo por massa (pool ja ordenado? pool esta por indice; ordenar)
        {
            std::vector<int> sorted = pool;
            std::sort(sorted.begin(), sorted.end(), [&](int a, int b){ return mean_share[a] > mean_share[b]; });
            for (int pi = 0; pi < P; pi++) {
                expert_of[1][sorted[pi]] = std::min(E-1, pi * E / P);
                expert_of[2][sorted[pi]] = pi % E;
            }
        }
        // metodo 0: kmeans perfil completo, 128 tokens de cluster (1 a cada 3)
        {
            std::vector<int> prof_toks;
            for (size_t t = 0; t < cluster_toks.size(); t += 3) prof_toks.push_back(cluster_toks[t]);
            int D = prof_toks.size();
            std::vector<float> prof((size_t)P * D);
            for (int pi = 0; pi < P; pi++) {
                float * pr = &prof[(size_t)pi * D];
                double nrm = 0;
                for (int t = 0; t < D; t++) { pr[t] = share[(size_t)prof_toks[t] * g_nff + pool[pi]]; nrm += (double)pr[t]*pr[t]; }
                nrm = sqrt(nrm);
                if (nrm > 0) for (int t = 0; t < D; t++) pr[t] /= (float)nrm;
            }
            std::mt19937 rng(777 + layer);
            std::vector<float> cent((size_t)E * D);
            std::vector<int> seeds; seeds.push_back(rng() % P);
            std::vector<float> mind(P, 1e9f);
            for (int e = 1; e < E; e++) {
                const float * last = &prof[(size_t)seeds.back() * D];
                double sum = 0;
                for (int pi = 0; pi < P; pi++) {
                    float dot = 0; const float * pr = &prof[(size_t)pi * D];
                    for (int d = 0; d < D; d++) dot += pr[d] * last[d];
                    float dist = 1.0f - dot;
                    if (dist < mind[pi]) mind[pi] = dist;
                    sum += (double)mind[pi] * mind[pi];
                }
                double pick = std::uniform_real_distribution<double>(0, sum)(rng);
                int chosen = P - 1;
                for (int pi = 0; pi < P; pi++) { pick -= (double)mind[pi]*mind[pi]; if (pick <= 0) { chosen = pi; break; } }
                seeds.push_back(chosen);
            }
            for (int e = 0; e < E; e++) memcpy(&cent[(size_t)e * D], &prof[(size_t)seeds[e] * D], D * sizeof(float));
            int cap = (int)ceil(1.05 * P / E);
            std::vector<int> assign(P, 0), order(P);
            std::iota(order.begin(), order.end(), 0);
            std::vector<std::vector<float>> dots(P, std::vector<float>(E));
            for (int iter = 0; iter < 10; iter++) {
                for (int pi = 0; pi < P; pi++) {
                    const float * pr = &prof[(size_t)pi * D];
                    for (int e = 0; e < E; e++) {
                        float dot = 0; const float * c = &cent[(size_t)e * D];
                        for (int d = 0; d < D; d++) dot += pr[d] * c[d];
                        dots[pi][e] = dot;
                    }
                }
                std::vector<float> margin(P);
                for (int pi = 0; pi < P; pi++) {
                    float b1 = -1e9f, b2 = -1e9f;
                    for (int e = 0; e < E; e++) { float v = dots[pi][e]; if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v; }
                    margin[pi] = b1 - b2;
                }
                std::sort(order.begin(), order.end(), [&](int a, int b){ return margin[a] > margin[b]; });
                std::vector<int> cnt(E, 0), eorder(E);
                std::iota(eorder.begin(), eorder.end(), 0);
                for (int pi : order) {
                    std::sort(eorder.begin(), eorder.end(), [&](int a, int b){ return dots[pi][a] > dots[pi][b]; });
                    int chosen = eorder[E-1];
                    for (int e : eorder) if (cnt[e] < cap) { chosen = e; break; }
                    assign[pi] = chosen; cnt[chosen]++;
                }
                std::vector<float> newcent((size_t)E * D, 0.0f);
                for (int pi = 0; pi < P; pi++) {
                    float * nc = &newcent[(size_t)assign[pi] * D];
                    const float * pr = &prof[(size_t)pi * D];
                    for (int d = 0; d < D; d++) nc[d] += pr[d];
                }
                for (int e = 0; e < E; e++) {
                    float * nc = &newcent[(size_t)e * D];
                    double nrm = 0; for (int d = 0; d < D; d++) nrm += (double)nc[d]*nc[d];
                    nrm = sqrt(nrm);
                    if (nrm > 0) for (int d = 0; d < D; d++) nc[d] /= (float)nrm;
                    else memcpy(nc, &cent[(size_t)e * D], D * sizeof(float));
                }
                cent.swap(newcent);
            }
            for (int pi = 0; pi < P; pi++) expert_of[0][pool[pi]] = assign[pi];
        }
        for (int m = 0; m < 3; m++) {
            std::vector<int> esize(E, 0);
            for (int i = 0; i < g_nff; i++) if (expert_of[m][i] >= 0) esize[expert_of[m][i]]++;
            double cap1 = 0, cap2 = 0, act2 = 0;
            for (int k : eval_toks) {
                const float * srow = &share[(size_t)k * g_nff];
                double shared_mass = 0; std::vector<double> emass(E, 0);
                for (int i = 0; i < g_nff; i++) {
                    if (is_shared[i]) shared_mass += srow[i];
                    else emass[expert_of[m][i]] += srow[i];
                }
                std::vector<int> eo(E); std::iota(eo.begin(), eo.end(), 0);
                std::sort(eo.begin(), eo.end(), [&](int a, int b){ return emass[a] > emass[b]; });
                cap1 += shared_mass + emass[eo[0]];
                cap2 += shared_mass + emass[eo[0]] + emass[eo[1]];
                act2 += (double)(nshared + esize[eo[0]] + esize[eo[1]]) / g_nff;
            }
            #pragma omp critical
            { vres[m].cap1 += cap1; vres[m].cap2 += cap2; vres[m].act2 += act2; vres[m].n += eval_toks.size(); }
        }
        fprintf(stderr, "layer %d ok\n", layer);
    }
    const char * names[3] = {"kmeans_fullprofile", "chunk_by_mass", "roundrobin_by_mass"};
    printf("method,cap_top1,cap_top2,active_top2\n");
    for (int m = 0; m < 3; m++)
        printf("%s,%.4f,%.4f,%.4f\n", names[m], vres[m].cap1/vres[m].n, vres[m].cap2/vres[m].n, vres[m].act2/vres[m].n);
    return 0;
}
