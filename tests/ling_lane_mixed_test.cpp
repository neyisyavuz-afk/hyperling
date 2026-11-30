// tests/ling_lane_mixed_test.cpp - maya-ling's CPU lane on a layer whose gate and up experts are of different types
// (Maya-L's layers 8-11: gate IQ3_XXS, up IQ3_S, down IQ3_S / IQ4_XS - the layers --lane-mixed brings to the lane).
// hy4::cpu_experts' output for such a layer (its CpuExperts with a format for each matrix) against ggml-cpu's own dot
// per matrix, bit for bit: the gate's rows, the up's rows by its own type, the clamped SwiGLU on those two sums, the
// down's rows - and the tokens' weighted sums.  Ling 3.2 air's geometry (n_embd 2560, n_ff 768), 1 and 3 tokens in a
// call (3: the lane reads an expert's weights once for the group), whole experts.  No GPU, no model.
#include "hy4_lane.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace gg = maya::ds4::gguf;

namespace {

int g_fail = 0;

// one row of `type` against the activation (ggml-cpu's dot: the rows the lane's own forms are checked against)
float dot(int type, int n, const uint8_t* row, const void* act) {
    float s = 0.0f;
    ggml_get_type_traits_cpu((ggml_type) type)->vec_dot(n, &s, 0, row, 0, act, 0, 1);
    return s;
}

// the lane's epilogue (ds4_iq_cpu.cpp's gu_epilogue, with MAYA_LING_SWIGLU): the same float expressions
float want_of(float g, float u, float limit) {
    if (limit < 0.0f) {
        const float L = -limit;
        return std::fmin(g / (1.f + std::exp(-g)), L) * std::fmin(std::fmax(u, -L), L);
    }
    if (limit > 0.0f) {
        g = std::fmin(g, limit);
        u = std::fmin(std::fmax(u, -limit), limit);
    }
    return (g / (1.f + std::exp(-g))) * u;
}

// rows of `type` from small normal values through ggml's own quantizer (a real layer's blocks)
std::vector<uint8_t> quant_rows(int type, int rows, int n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> src((size_t) rows * n), im((size_t) n, 1.0f);
    for (auto& v : src) v = nd(rng) * 0.05f;
    std::vector<uint8_t> w((size_t) rows * ggml_row_size((ggml_type) type, n));
    ggml_quantize_chunk((ggml_type) type, src.data(), w.data(), 0, rows, n, im.data());
    return w;
}

// one layer's experts: the gate's tensor [ne][F] rows of E values, the up's, the down's [ne][E] rows of F
struct Layer {
    int E = 0, F = 0, ne = 0, tg = 0, tu = 0, td = 0;
    std::vector<uint8_t> gate, up, down;
};

size_t align256(size_t v) { return (v + 255) & ~(size_t) 255; }

// one call's output against the reference: each token's weighted sum of its entries' experts, in the entries' order.
// packed: the matrices in one blob an expert, gate | up | down at the offsets (as maya-ling's RAM tier holds them - the
// lane reads an expert's three at its step); else each role its own tensor (the rows an expert's apart)
void run(const Layer& L, float limit, int T, int nu, bool packed, std::mt19937& rng) {
    const int E = L.E, F = L.F;
    hy4::CpuExperts ex;
    std::string err;
    if (!ex.init(L.tg, L.tu, L.td, E, F, err)) {
        std::printf("  init (%d/%d/%d %dx%d) refused: %s\n", L.tg, L.tu, L.td, E, F, err.c_str());
        ++g_fail;
        return;
    }
    if (!ex.mixed_gu()) {
        std::printf("  init (%d/%d/%d %dx%d): the lane has no mixing\n", L.tg, L.tu, L.td, E, F);
        ++g_fail;
        return;
    }
    ex.gate = L.gate.data();
    ex.up = L.up.data();
    ex.down = L.down.data();
    ex.limit = limit;
    std::vector<uint8_t> blob;   // (packed: the experts' blobs, as the lane's callers hand it)
    if (packed) {
        const size_t eg = L.gate.size() / (size_t) L.ne, eu = L.up.size() / (size_t) L.ne,
                     ed = L.down.size() / (size_t) L.ne;
        const size_t tr1 = align256(eg), tr2 = align256(tr1 + eu), step = align256(tr2 + ed);
        blob.assign(step * (size_t) L.ne, 0);
        for (int e = 0; e < L.ne; ++e) {
            std::memcpy(blob.data() + (size_t) e * step, L.gate.data() + (size_t) e * eg, eg);
            std::memcpy(blob.data() + (size_t) e * step + tr1, L.up.data() + (size_t) e * eu, eu);
            std::memcpy(blob.data() + (size_t) e * step + tr2, L.down.data() + (size_t) e * ed, ed);
        }
        ex.gate = blob.data();
        ex.up = blob.data() + tr1;
        ex.down = blob.data() + tr2;
        ex.step = step;
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * E);
    for (auto& v : x) v = nd(rng);
    std::vector<int> pick((size_t) T * nu);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all((size_t) L.ne);
        for (int i = 0; i < L.ne; ++i) all[(size_t) i] = i;
        for (int i = 0; i < nu; ++i) {   // (the same two experts for every token: one group of T tokens for each)
            std::swap(all[(size_t) i], all[(size_t) (rng() % (uint32_t) L.ne)]);
            pick[(size_t) t * nu + i] = all[(size_t) i];
        }
    }
    std::vector<hy4::CpuEntry> entries;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < nu; ++i)
            entries.push_back({t, pick[(size_t) t * nu + i], 0.05f + 0.01f * (float) (rng() % 8)});
    hy4::Lane lane(1);
    std::vector<float> got((size_t) T * E, 0.0f);
    hy4::cpu_experts(lane, ex, entries, x.data(), T, got.data());

    // the reference, the lane's arithmetic by ggml-cpu's own rows: each token's x quantized once (one activation format
    // for the gate and the up), each matrix's rows by its own type, h = the clamped SwiGLU, h quantized, the down's
    // rows, then the entries' weighted sum in their order
    std::vector<uint8_t> xa((size_t) T * ex.f.act_bytes);
    std::vector<const void*> xap((size_t) T);
    std::vector<float> xv((size_t) E);
    for (int t = 0; t < T; ++t) {
        std::memcpy(xv.data(), x.data() + (size_t) t * E, (size_t) E * sizeof(float));
        gg::iq_cpu_quant(ex.f.gu_act, xv.data(), E, xa.data() + (size_t) t * ex.f.act_bytes);
        xap[(size_t) t] = xa.data() + (size_t) t * ex.f.act_bytes;
    }
    std::vector<float> want((size_t) T * E, 0.0f), h((size_t) F), y((size_t) E);
    std::vector<uint8_t> hq((size_t) ex.f.h_bytes);
    for (const hy4::CpuEntry& ce : entries) {
        const uint8_t* g = ex.G((size_t) ce.e);
        const uint8_t* u = ex.U((size_t) ce.e);
        const uint8_t* d = ex.D((size_t) ce.e);
        for (int r = 0; r < F; ++r) {
            const float gv = dot(L.tg, E, g + (size_t) r * ex.f.gu_row, xap[(size_t) ce.t]);
            const float uv = dot(L.tu, E, u + (size_t) r * ex.fu.gu_row, xap[(size_t) ce.t]);
            h[(size_t) r] = want_of(gv, uv, limit);
        }
        gg::iq_cpu_quant(ex.f.d_act, h.data(), F, hq.data());
        const void* hp = hq.data();
        float* yp = y.data();
        gg::iq_cpu_down(ex.f, d, &hp, 1, &yp, 0, E);
        for (int k = 0; k < E; ++k) want[(size_t) ce.t * E + k] += ce.w * y[(size_t) k];
    }
    int bad = 0, shown = 0;
    for (size_t i = 0; i < got.size(); ++i)
        if (std::memcmp(&got[i], &want[i], 4) != 0) {
            if (shown++ < 4)
                std::printf("  %d/%d/%d %dx%d limit=%g: [%zu] lane %.9g, ggml %.9g\n", L.tg, L.tu, L.td, E, F, (double) limit,
                            i, (double) got[i], (double) want[i]);
            ++bad;
        }
    std::printf("  %-8s/%-8s/%-8s %dx%d limit=%-6g tokens %d experts/token %d %s: %zu values, %d differ\n",
                ggml_type_name((ggml_type) L.tg), ggml_type_name((ggml_type) L.tu), ggml_type_name((ggml_type) L.td), E, F,
                (double) limit, T, nu, packed ? "(one blob an expert)" : "(a tensor a matrix)", got.size(), bad);
    g_fail += bad != 0;
}

}  // namespace

int main() {
    ggml_cpu_init();
    std::mt19937 rng(20261129u);
    // (Maya-L's layers 8-11 - an IQ3_XXS gate, an IQ3_S up, IQ3_S and IQ4_XS downs - and the other files' kinds of
    //  layers: an i-quant gate with a larger up, a K-quant pair)
    struct Case {
        int tg, tu, td;
    };
    const Case cases[] = {{GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S},
                          {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS},
                          {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S},
                          {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
                          {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K}};
    const float limits[] = {-0.05f, 0.0f, 8.0f};
    int cases_run = 0;
    for (const Case& c : cases) {
        if (ggml_get_type_traits_cpu((ggml_type) c.tg)->vec_dot == nullptr ||
            ggml_get_type_traits_cpu((ggml_type) c.tu)->vec_dot == nullptr ||
            ggml_get_type_traits_cpu((ggml_type) c.td)->vec_dot == nullptr) {
            std::printf("  %d/%d/%d: no ggml-cpu dot here, not run\n", c.tg, c.tu, c.td);
            continue;
        }
        Layer L;
        L.E = 2560;
        L.F = 768;
        L.ne = 6;
        L.tg = c.tg;
        L.tu = c.tu;
        L.td = c.td;
        L.gate = quant_rows(c.tg, L.ne * L.F, L.E, rng);
        L.up = quant_rows(c.tu, L.ne * L.F, L.E, rng);
        L.down = quant_rows(c.td, L.ne * L.E, L.F, rng);
        for (float limit : limits)
            for (int T : {1, 3})
                for (bool packed : {false, true}) {
                    run(L, limit, T, 2, packed, rng);
                    ++cases_run;
                }
    }
    std::printf("ling_lane_mixed_test: %d cases, %s\n", cases_run, g_fail == 0 && cases_run > 0 ? "OK" : "FAILED");
    return g_fail == 0 && cases_run > 0 ? 0 : 1;
}
