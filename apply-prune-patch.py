#!/usr/bin/env python3
# Patch env-gated de skip de camadas/sub-blocos para o experimento de pruning.
# GLIMMER_SKIP_LAYERS / GLIMMER_SKIP_ATTN / GLIMMER_SKIP_FFN = lista "3,7,11"
# Sem env, comportamento identico ao original.
import pathlib, sys

root = pathlib.Path.home() / "llama.cpp"

# --- 1. graph: src/models/muse-glimmer.cpp ---
p = root / "src/models/muse-glimmer.cpp"
s = p.read_text()
if "GLIMMER_SKIP" not in s:
    s = s.replace('#include "models.h"',
'''#include "models.h"
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>

// Experimento de pruning (2026-12-21): skip de camadas/sub-blocos via env.
static std::set<int> glimmer_skip_set(const char * env) {
    std::set<int> out;
    const char * v = getenv(env);
    if (!v) return out;
    std::string str(v);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t comma = str.find(',', pos);
        std::string tok = str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) out.insert(atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}
static const std::set<int> & glimmer_skip_layers() { static auto s = glimmer_skip_set("GLIMMER_SKIP_LAYERS"); return s; }
static const std::set<int> & glimmer_skip_attn()   { static auto s = glimmer_skip_set("GLIMMER_SKIP_ATTN");   return s; }
static const std::set<int> & glimmer_skip_ffn()    { static auto s = glimmer_skip_set("GLIMMER_SKIP_FFN");    return s; }
''', 1)

    # skip de camada inteira: logo apos t_layer_inp
    old = """        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;"""
    new = """        res->t_layer_inp[il] = inpL;

        if (glimmer_skip_layers().count(il)) {
            continue; // pruning: bloco inteiro fora, residual passa direto
        }

        ggml_tensor * inpSA = inpL;"""
    assert old in s; s = s.replace(old, new, 1)

    # skip so atencao: ffn_inp = inpSA
    old = """        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);"""
    new = """        ggml_tensor * ffn_inp = glimmer_skip_attn().count(il) ? inpSA : ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        if (glimmer_skip_ffn().count(il)) {
            inpL = ffn_inp; // pruning: FFN fora, residual pos-atencao passa direto
            continue;
        }"""
    assert old in s; s = s.replace(old, new, 1)
    p.write_text(s)
    print("muse-glimmer.cpp patched")
else:
    print("muse-glimmer.cpp ja patched")

# --- 2. placement: src/llama-model.cpp ---
# Com GLIMMER_SKIP_LAYERS setado, camadas puladas vao para CPU e as ultimas
# (n_gpu_layers-1) camadas nao puladas vao para GPU, simulando o modelo podado.
p = root / "src/llama-model.cpp"
s = p.read_text()
if "GLIMMER_SKIP_LAYERS" not in s:
    old = """    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {"""
    new = """    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);

    // Experimento de pruning (2026-12-21): placement simulando modelo podado.
    std::vector<int> glimmer_skip(n_layer_all, 0);
    bool glimmer_prune = false;
    if (const char * v = getenv("GLIMMER_SKIP_LAYERS")) {
        glimmer_prune = true;
        std::string str(v);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t comma = str.find(',', pos);
            std::string tok = str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!tok.empty()) {
                int il = atoi(tok.c_str());
                if (il >= 0 && il < n_layer_all) glimmer_skip[il] = 1;
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    // ultimas (n_gpu_layers-1) camadas nao puladas na GPU (output conta 1)
    std::vector<int> glimmer_gpu(n_layer_all, 0);
    if (glimmer_prune && !devices.empty()) {
        int budget = std::max(n_gpu_layers - 1, 0);
        for (int il = n_layer_all - 1; il >= 0 && budget > 0; --il) {
            if (!glimmer_skip[il]) { glimmer_gpu[il] = 1; budget--; }
        }
    }

    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        if (glimmer_prune && il < n_layer_all) {
            if (!glimmer_gpu[il]) {
                return {cpu_dev, &pimpl->cpu_buft_list};
            }
            auto * dev = devices.at(0).dev;
            return {dev, &pimpl->gpu_buft_list.at(dev)};
        }"""
    assert old in s; s = s.replace(old, new, 1)
    p.write_text(s)
    print("llama-model.cpp patched")
else:
    print("llama-model.cpp ja patched")
