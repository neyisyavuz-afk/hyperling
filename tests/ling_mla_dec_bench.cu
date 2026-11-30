// tests/ling_mla_dec_bench.cu - maya-ling's MLA decode attention (ling::k::mla_dec_wmma), the default kernel against
// the LING_MLA_DEC* options: time per call, TFLOPS, GB/s, deviation from the default, and below --ref-max the error
// against a double reference (tests/ling_mla_ref.hpp).  Synthetic cache and queries (Ling 3.2 Air's shape: 32 heads,
// latent 512, rope 64), FP16 and INT8 caches.
//
//   ling_mla_dec_bench [--n 8192,32768,...] [--T 1,2,3,4] [--kv q8|f16|both] [--iters N] [--variants v1,v1a,...]
//                      [--ref-max N] [--ref-n 1024,4096] [--csv FILE] [--q-amp A]
//
// Variants: v1 default (head-group kernel, SMs/4 splits, tile as available) | v1a LING_MLA_DEC_SPLITS=auto |
// v1t LING_MLA_DEC_TILE=16 | v1at both | v2 LING_MLA_DEC=2 (one-pass kernel, auto splits) | v2sN kernel 2, N splits.
// v2f LING_MLA_DEC=2 LING_MLA_DEC_SPLITS=full (exactly full waves: one row 84 splits on 84 SMs, T>1 as v2) |
// v1af kernel 1, full.  A trailing c (v1c, v2c, v2fc, v2s84c, ...): the same with LING_MLA_COMBINE=2 (the wide
// combine, the same bits).  A trailing u (v2u, v2fcu, ...): with LING_MLA_DEC_UNPACK=2 (kernel 2's INT8 unpacking
// without conversion instructions, the same bits; q8 only).
// x_v2 / dev_v2: speedup over and deviation from v2 where v2 is in the list (dev_v2 0: the same bits as v2).
// Each variant is timed with CUDA events over --iters back-to-back calls (kernel + combine) after 3 warm-up calls.
// TFLOPS count 2 x 32 heads x (576 + 512) per cache row and row of the window; GB/s count each cache row once.
#include "ling_kernels.cuh"
#include "ling_mla_ref.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_));    \
            std::exit(2);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

struct Variant {
    std::string name;
    int kernel, splits, tile;
    int combine = 1;
    int unpack = 1;
};

std::vector<int> parse_ints(const char* s) {
    std::vector<int> v;
    std::string t(s);
    size_t p = 0;
    while (p <= t.size()) {
        size_t q = t.find(',', p);
        if (q == std::string::npos) q = t.size();
        if (q > p) {
            std::string x = t.substr(p, q - p);
            int mul = 1;
            if (!x.empty() && (x.back() == 'k' || x.back() == 'K')) {
                mul = 1000;
                x.pop_back();
            }
            v.push_back(std::atoi(x.c_str()) * mul);
        }
        p = q + 1;
    }
    return v;
}

bool parse_variant_base(const std::string& n, Variant& v) {
    if (n == "v1") v = {n, 1, 0, 0};
    else if (n == "v1a") v = {n, 1, -1, 0};
    else if (n == "v1t") v = {n, 1, 0, 16};
    else if (n == "v1at") v = {n, 1, -1, 16};
    else if (n == "v1af") v = {n, 1, -2, 0};
    else if (n == "v2") v = {n, 2, 0, 0};
    else if (n == "v2f") v = {n, 2, -2, 0};
    else if (n.rfind("v2s", 0) == 0 && n.size() > 3) v = {n, 2, std::atoi(n.c_str() + 3), 0};
    else return false;
    return true;
}

bool parse_variant(const std::string& name, Variant& v) {
    std::string n = name;
    int combine = 1, unpack = 1;
    while (n.size() > 2 && (n.back() == 'c' || n.back() == 'u')) {   // LING_MLA_COMBINE=2 / LING_MLA_DEC_UNPACK=2
        (n.back() == 'c' ? combine : unpack) = 2;
        n.pop_back();
    }
    if (!parse_variant_base(n, v)) return false;
    v.name = name;
    v.combine = combine;
    v.unpack = unpack;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    namespace R = ling_mla_ref;
    // 40k / 80k / 140k / 150k / 200k / 262k: the measuring points of the Ling runs (context >= 150k is required)
    std::vector<int> ns = {8192, 32768, 40960, 65536, 81920, 131072, 143360, 153600, 204800, 256000, 262144};
    std::vector<int> Ts = {1, 2, 3, 4};
    std::vector<int> ref_ns = {1024, 4096};
    std::string kv = "both", vlist = "v1,v1a,v1t,v1at,v2", csv;
    int iters = 50;
    float q_amp = 2.0f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--n") ns = parse_ints(next());
        else if (a == "--T") Ts = parse_ints(next());
        else if (a == "--kv") kv = next();
        else if (a == "--iters") iters = std::max(1, std::atoi(next()));
        else if (a == "--variants") vlist = next();
        else if (a == "--ref-n") ref_ns = parse_ints(next());
        else if (a == "--csv") csv = next();
        else if (a == "--q-amp") q_amp = (float) std::atof(next());
        else {
            std::fprintf(stderr, "usage: %s [--n LIST] [--T LIST] [--kv q8|f16|both] [--iters N] [--variants LIST] "
                                 "[--ref-n LIST] [--csv FILE] [--q-amp A]\n", argv[0]);
            return a == "--help" || a == "-h" ? 0 : 1;
        }
    }
    std::vector<Variant> vars;
    {
        size_t p = 0;
        while (p <= vlist.size()) {
            size_t q = vlist.find(',', p);
            if (q == std::string::npos) q = vlist.size();
            Variant v;
            if (q > p) {
                if (!parse_variant(vlist.substr(p, q - p), v)) {
                    std::fprintf(stderr, "unknown variant %s\n", vlist.substr(p, q - p).c_str());
                    return 1;
                }
                vars.push_back(v);
            }
            p = q + 1;
        }
    }
    if (vars.empty() || vars[0].name != "v1") vars.insert(vars.begin(), Variant{"v1", 1, 0, 0});   // the baseline
    std::vector<int> kvs;
    if (kv == "q8" || kv == "both") kvs.push_back(1);
    if (kv == "f16" || kv == "both") kvs.push_back(0);
    int Tmax = 1;
    for (int T : Ts) Tmax = std::max(Tmax, T);
    int nmax = 1;
    for (int n : ns) nmax = std::max(nmax, n);
    for (int n : ref_ns) nmax = std::max(nmax, n);

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("# %s, %d SMs, sm_%d%d; nmax %d, T up to %d, %d iters\n", prop.name, prop.multiProcessorCount,
                prop.major, prop.minor, nmax, Tmax, iters);

    constexpr int H = 32, KL = 512, RP = 64, QH = 192, QN = 128;
    const float scale = 1.0f / std::sqrt((float) QH);
    R::Inputs in;
    R::make_inputs(in, nmax, Tmax, 0x1a2b3c4dull, q_amp);
    float *d_qabs, *d_qm, *d_part, *d_ctx;
    void *d_lat16, *d_lat8;
    __half* d_kpe;
    int* d_n;
    CK(cudaMalloc(&d_qabs, in.q_abs.size() * 4));
    CK(cudaMalloc(&d_qm, in.q.size() * 4));
    CK(cudaMalloc(&d_lat16, in.lat16.size() * 2));
    CK(cudaMalloc(&d_lat8, in.lat8.size()));
    CK(cudaMalloc(&d_kpe, in.kpe.size() * 2));
    CK(cudaMalloc(&d_part, ling::k::mla_dec_wmma_part_bytes(H, Tmax)));
    CK(cudaMalloc(&d_ctx, (size_t) Tmax * H * KL * 4));
    CK(cudaMalloc(&d_n, 4));
    CK(cudaMemcpy(d_qabs, in.q_abs.data(), in.q_abs.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qm, in.q.data(), in.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lat16, in.lat16.data(), in.lat16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lat8, in.lat8.data(), in.lat8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kpe, in.kpe.data(), in.kpe.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    FILE* fcsv = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w");
    if (fcsv != nullptr)
        std::fprintf(fcsv, "kv,n,T,variant,kernel,tile,splits,blocks,us,tflops,gbps,speedup_vs_v1,dev_vs_v1,err_vs_fp64,"
                           "err_v1_vs_fp64,speedup_vs_v2,dev_vs_v2\n");

    auto run = [&](const Variant& v, int q8, int n, int T, int reps, float* us, int* plan) -> bool {
        ling::k::mla_dec_wmma_set_opts(v.kernel, v.splits, v.tile, v.combine, v.unpack);
        ling::k::mla_dec_wmma_init();
        int kern = 0, tile = 0, s_max = 0, blocks = 0;
        ling::k::mla_dec_wmma_plan(T, q8, &kern, &tile, &s_max, &blocks);
        plan[0] = kern; plan[1] = tile; plan[2] = s_max; plan[3] = blocks;
        if (v.kernel == 2 && kern != 2) return false;   // kernel 2 not available here
        CK(cudaMemcpy(d_n, &n, 4, cudaMemcpyHostToDevice));
        const void* lat = q8 != 0 ? d_lat8 : d_lat16;
        auto call = [&]() {
            return ling::k::mla_dec_wmma(d_qabs, d_qm, QH, QN, lat, q8, (const uint16_t*) d_kpe, nmax, d_n, T, H, KL,
                                         RP, scale, d_part, d_ctx, st);
        };
        for (int w = 0; w < 3; ++w)
            if (!call()) return false;
        CK(cudaStreamSynchronize(st));
        if (reps > 0) {
            CK(cudaEventRecord(e0, st));
            for (int r = 0; r < reps; ++r) (void) call();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            *us = ms * 1000.0f / (float) reps;
        }
        CK(cudaGetLastError());
        return true;
    };

    // 1. accuracy against the double reference (short caches)
    std::printf("\n# error vs FP64 reference (max |ctx - ref| / max |ref|)\n");
    std::printf("%-4s %7s %2s", "kv", "n", "T");
    for (const Variant& v : vars) std::printf(" %10s", v.name.c_str());
    std::printf("\n");
    for (int q8 : kvs)
        for (int n : ref_ns)
            for (int T : Ts) {
                std::vector<double> ref;
                R::mla_dec(in.q_abs.data(), in.q.data(), QH, QN,
                           q8 != 0 ? (const void*) in.lat8.data() : (const void*) in.lat16.data(), q8, in.kpe.data(), n,
                           T, 0, scale, ref);
                std::printf("%-4s %7d %2d", q8 ? "q8" : "f16", n, T);
                double e_v1 = 0.0;
                for (const Variant& v : vars) {
                    float us = 0.0f;
                    int plan[4];
                    if (!run(v, q8, n, T, 0, &us, plan)) {
                        std::printf(" %10s", "n/a");
                        continue;
                    }
                    std::vector<float> got((size_t) T * H * KL);
                    CK(cudaMemcpy(got.data(), d_ctx, got.size() * 4, cudaMemcpyDeviceToHost));
                    const double e = R::max_rel(got.data(), ref);
                    if (v.name == "v1") e_v1 = e;
                    std::printf(" %10.3e", e);
                    if (fcsv != nullptr)
                        std::fprintf(fcsv, "%s,%d,%d,%s,%d,%d,%d,%d,,,,,,%.6e,%.6e,,\n", q8 ? "q8" : "f16", n, T,
                                     v.name.c_str(), plan[0], plan[1], plan[2], plan[3], e, e_v1);
                }
                std::printf("\n");
            }

    // 2. speed and deviation from the default at the measuring points
    std::printf("\n# time per call (kernel + combine); dev = max |ctx - ctx_v1| / max |ctx_v1|\n");
    std::printf("%-4s %7s %2s %-7s %4s %5s %6s %6s %9s %7s %7s %8s %10s %8s %10s\n", "kv", "n", "T", "var", "kern",
                "tile", "splits", "blocks", "us", "TFLOPS", "GB/s", "x_v1", "dev_v1", "x_v2", "dev_v2");
    for (int q8 : kvs)
        for (int n : ns)
            for (int T : Ts) {
                if (n > nmax) continue;
                std::vector<float> base((size_t) T * H * KL), got((size_t) T * H * KL), base2;
                float us_v1 = 0.0f, us_v2 = 0.0f;
                for (const Variant& v : vars) {
                    float us = 0.0f;
                    int plan[4] = {0, 0, 0, 0};
                    if (!run(v, q8, n, T, iters, &us, plan)) {
                        std::printf("%-4s %7d %2d %-7s n/a\n", q8 ? "q8" : "f16", n, T, v.name.c_str());
                        continue;
                    }
                    CK(cudaMemcpy(got.data(), d_ctx, got.size() * 4, cudaMemcpyDeviceToHost));
                    auto dev_of = [&](const std::vector<float>& ref) {
                        double mx = 0.0, bmx = 0.0;
                        for (size_t i = 0; i < got.size(); ++i) {
                            mx = std::max(mx, std::fabs((double) got[i] - (double) ref[i]));
                            bmx = std::max(bmx, std::fabs((double) ref[i]));
                        }
                        return mx / std::max(bmx, 1e-30);
                    };
                    double dev = 0.0, dev2 = -1.0;
                    if (v.name == "v1") {
                        base = got;
                        us_v1 = us;
                    } else {
                        dev = dev_of(base);
                    }
                    if (v.name == "v2") {
                        base2 = got;
                        us_v2 = us;
                    } else if (!base2.empty()) {
                        dev2 = dev_of(base2);
                    }
                    const double x2 = (us_v2 > 0.0f && us > 0.0f) ? (double) us_v2 / (double) us : 0.0;
                    const double flop = 2.0 * H * (576.0 + 512.0) * (double) n * (double) T;
                    const double bytes = (double) n * (q8 ? (544.0 + 128.0) : (1024.0 + 128.0));
                    const double tf = flop / ((double) us * 1e-6) / 1e12;
                    const double gb = bytes / ((double) us * 1e-6) / 1e9;
                    const double x = us > 0.0f ? (double) us_v1 / (double) us : 0.0;
                    std::printf("%-4s %7d %2d %-7s %4d %5d %6d %6d %9.1f %7.2f %7.1f %8.2f %10.2e", q8 ? "q8" : "f16",
                                n, T, v.name.c_str(), plan[0], plan[1], plan[2], plan[3], us, tf, gb, x, dev);
                    if (dev2 >= 0.0) std::printf(" %8.3f %10.2e", x2, dev2);
                    std::printf("\n");
                    if (fcsv != nullptr) {
                        std::fprintf(fcsv, "%s,%d,%d,%s,%d,%d,%d,%d,%.2f,%.3f,%.1f,%.3f,%.3e,,,", q8 ? "q8" : "f16", n,
                                     T, v.name.c_str(), plan[0], plan[1], plan[2], plan[3], us, tf, gb, x, dev);
                        if (dev2 >= 0.0) std::fprintf(fcsv, "%.4f,%.3e\n", x2, dev2);
                        else std::fprintf(fcsv, ",\n");
                    }
                }
            }
    if (fcsv != nullptr) std::fclose(fcsv);
    ling::k::mla_dec_wmma_set_opts(1, 0, 0, 1, 1);
    cudaFree(d_qabs); cudaFree(d_qm); cudaFree(d_lat16); cudaFree(d_lat8); cudaFree(d_kpe); cudaFree(d_part);
    cudaFree(d_ctx); cudaFree(d_n);
    std::printf("\n# done\n");
    return 0;
}
