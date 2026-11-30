// src/ling/ling_kernels.cu - Ling-3.2-air (bailingmoe3) CUDA kernels.
#include "ling_kernels.cuh"
#include "ling_mla_pf.hpp"
#include "ling_mla_plan.hpp"

#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP)
#include <cuda.h>   // (cuStreamWaitValue32's types: the function itself comes from the driver at run time)
#include <mma.h>   // (nvcuda::wmma: CUDA only - on AMD the tensor-core MLA kernel's body is empty and never launched)
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ling::k {
namespace {

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a xor step among lanes 0..15 only (a block's per-warp sums, the other lanes outside the branch): CUDA's 16-lane
// mask; the HIP compat layer takes full-wave masks only (a partial one traps), so on AMD the plain 16-wide xor - every
// partner of a lane 0..15 is one of them, all active
__device__ __forceinline__ float lanes16_xor_f(float v, int o) {
#if defined(MAYA_USE_HIP)
    return __shfl_xor(v, o, 16);
#else
    return __shfl_xor_sync(0x0000ffffu, v, o);
#endif
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float sigmoid_exact(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void q8_store_warp(float v, size_t at, int8_t* __restrict__ q, float* __restrict__ d) {
    const float am = warp_max_f(fabsf(v));
    const float sc = am / 127.0f;
    q[at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if ((threadIdx.x & 31) == 0) d[at >> 5] = sc;
}

__device__ __forceinline__ int mrope_pos_at(int t, int kv_p, int rope_delta, int i,
                                            const int* __restrict__ mrope_pos, int mrope_hw, int mrope_stride) {
    if (mrope_pos == nullptr) return kv_p + rope_delta;
    if (i < mrope_hw) return mrope_pos[(size_t) ((i & 1) ? 2 : 1) * (size_t) mrope_stride + (size_t) t];
    return mrope_pos[(size_t) t];
}

__device__ __forceinline__ void rope_pair_d(float& a, float& b, int pos, int i, int n_rot, float base) {
    const double inv = pow((double) base, -2.0 * (double) i / (double) n_rot);
    const double theta = (double) pos * inv;
    double sd, cd;
    sincos(theta, &sd, &cd);
    const float c = (float) cd, s = (float) sd;
    const float x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}

// ---- KDA prep (grid: (n_head, 4), block: 128) ----
__global__ void __launch_bounds__(128)
    kda_prep_full_kernel(const float* __restrict__ q_in, const float* __restrict__ k_in,
                         const float* __restrict__ v_in, const float* __restrict__ f_in,
                         const float* __restrict__ conv_q, const float* __restrict__ conv_k,
                         const float* __restrict__ conv_v, float* __restrict__ conv_state,
                         const float* __restrict__ ssm_a, float lb, float eps, int n_head, int head_dim, int d_conv,
                         float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
                         float* __restrict__ g1_out) {
    const int h = blockIdx.x;
    const int role = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_inner = n_head * head_dim;
    if (tid >= head_dim) return;
    const int c = h * head_dim + tid;

    if (role == 3) {
        const float v = f_in[c] * ssm_a[h];
        g1_out[c] = lb * sigmoid_exact(v);
        return;
    }

    const float* in = role == 0 ? q_in : (role == 1 ? k_in : v_in);
    const float* cw = role == 0 ? conv_q : (role == 1 ? conv_k : conv_v);
    float* out = role == 0 ? q_out : (role == 1 ? k_out : v_out);
    const int hist = d_conv - 1;
    float* st = conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
    const float* w = cw + (size_t) d_conv * c;

    const float xp = in[c];
    float acc = 0.0f;
    for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
    acc += w[hist] * xp;
    float y = acc * sigmoid_exact(acc);
    for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
    st[hist - 1] = xp;

    if (role < 2) {
        __shared__ double ssum[4];
        const double wv = warp_sum_d((double) y * (double) y);
        if ((tid & 31) == 0) ssum[tid >> 5] = wv;
        __syncthreads();
        const double total = ssum[0] + ssum[1] + ssum[2] + ssum[3];
        y *= 1.0f / fmaxf(sqrtf((float) total), eps);
    }
    out[c] = y;
}

// ---- KDA recurrence + out gate + Q8 (grid: n_head, block: 256, HD == 128) ----
__global__ void __launch_bounds__(256)
    kda_rec_q8_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                      const float* __restrict__ g1, const float* __restrict__ beta_raw, float* __restrict__ state,
                      const float* __restrict__ g2, const float* __restrict__ norm_w, float eps,
                      int8_t* __restrict__ xq_out, float* __restrict__ xd_out, float* __restrict__ raw_o_opt) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int j = t & (HD - 1);
    const int half = t >> 7;

    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[4];

    if (t < HD) {
        sq[t] = q[h * HD + t];
        sk[t] = k[h * HD + t];
        sdec[t] = expf(g1[h * HD + t]);
    }
    const float b = sigmoid_exact(beta_raw[h]);
    __syncthreads();

    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
    float A = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s = Sh[i * HD + j] * sdec[i];
        reg[ii] = s;
        A += s * sk[i];
    }
    sacc[half][j] = A;
    __syncthreads();

    if (half == 0) sdel[j] = b * (v[h * HD + j] - (sacc[0][j] + sacc[1][j]));
    __syncthreads();

    const float dl = sdel[j];
    float O = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s2 = reg[ii] + sk[i] * dl;
        Sh[i * HD + j] = s2;
        O += s2 * sq[i];
    }
    sacc[half][j] = O;
    __syncthreads();

    float o_val = 0.0f;
    if (half == 0) {
        o_val = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
        if (raw_o_opt != nullptr) raw_o_opt[h * HD + j] = o_val;
        const float wsum = warp_sum_f(o_val * o_val);
        if ((j & 31) == 0) sred[j >> 5] = wsum;
    }
    __syncthreads();
    if (half == 0) {
        const float ss = sred[0] + sred[1] + sred[2] + sred[3];
        const float inv = rsqrtf(ss / (float) HD + eps);
        const float gv = o_val * inv * norm_w[j] * sigmoid_exact(g2[h * HD + j]);
        q8_store_warp(gv, (size_t) h * HD + j, xq_out, xd_out);
    }
}

// ---- Fast warp-parallel grouped sigmoid router (grid: T, block: 256) ----
// Preserves exact deterministic tie-breaking (higher score, then lower index).
__device__ __forceinline__ bool r_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (r_better(ov, oi, v, id)) {
            v = ov;
            id = oi;
        }
    }
}

__global__ void __launch_bounds__(256)
    router_grouped_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_exp, int n_used,
                          int n_group, int n_group_used, int w_norm, float w_scale, int* __restrict__ ids_out,
                          float* __restrict__ w_out, int* __restrict__ err_flag) {
    __shared__ float sp[512];
    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __shared__ float sv[512];
    __shared__ float gscore[16];
    __shared__ int gslot[16];
    __shared__ float cand_v[64];
    __shared__ int cand_id[64];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const float* lr = logits + (size_t) t * n_exp;

    // Fast 3-barrier path for Ling (n_group <= 8, per == 64, n_group_used * n_used <= 32)
    if (n_group > 1 && n_group <= 8 && n_exp == n_group * 64 && n_group_used * n_used <= 32) {
        if (w < n_group) {
            const int a_id = w * 64 + lane;
            const int b_id = a_id + 32;
            const float la = lr[a_id];
            const float lb = lr[b_id];
            if (!isfinite(la) || !isfinite(lb)) atomicOr(&s_bad, 1);
            const float pa = isfinite(la) ? sigmoid_exact(la) : 0.0f;
            const float pb = isfinite(lb) ? sigmoid_exact(lb) : 0.0f;
            sp[a_id] = pa;
            sp[b_id] = pb;
            float va = pa + (bias != nullptr ? bias[a_id] : 0.0f);
            float vb = pb + (bias != nullptr ? bias[b_id] : 0.0f);

            // Top-1 in group w
            float bv1 = va;
            int bi1 = a_id;
            if (r_better(vb, b_id, bv1, bi1)) {
                bv1 = vb;
                bi1 = b_id;
            }
            warp_best(bv1, bi1);
            // Top-2 in group w
            float ra = (a_id == bi1) ? -INFINITY : va;
            float rb = (b_id == bi1) ? -INFINITY : vb;
            float bv2 = ra;
            int bi2 = a_id;
            if (r_better(rb, b_id, bv2, bi2)) {
                bv2 = rb;
                bi2 = b_id;
            }
            warp_best(bv2, bi2);
            if (lane == 0) {
                gscore[w] = bv1 + bv2;
                gslot[w] = -1;
            }
            __syncthreads();

            if (tid == 0) {
                for (int k = 0; k < n_group_used; ++k) {
                    int best = -1;
                    float best_v = -INFINITY;
                    for (int g = 0; g < n_group; ++g) {
                        if (gslot[g] >= 0) continue;
                        if (best < 0 || r_better(gscore[g], g, best_v, best)) {
                            best = g;
                            best_v = gscore[g];
                        }
                    }
                    if (best >= 0) gslot[best] = k;
                }
            }
            __syncthreads();

            const int gs = gslot[w];
            if (gs >= 0) {
                // Kept group warp finds its top-n_used purely in registers (zero __syncthreads!)
                for (int k = 0; k < n_used; ++k) {
                    float cv = va;
                    int ci = a_id;
                    if (r_better(vb, b_id, cv, ci)) {
                        cv = vb;
                        ci = b_id;
                    }
                    warp_best(cv, ci);
                    if (lane == 0) {
                        cand_v[gs * n_used + k] = cv;
                        cand_id[gs * n_used + k] = ci;
                    }
                    if (a_id == ci) va = -INFINITY;
                    if (b_id == ci) vb = -INFINITY;
                }
            }
            __syncthreads();

            if (w == 0) {
                const int n_cand = n_group_used * n_used;
                float mv = (lane < n_cand) ? cand_v[lane] : -INFINITY;
                int mi = (lane < n_cand) ? cand_id[lane] : 0x7fffffff;
                int* idr = ids_out + (size_t) t * n_used;
                float* wr = w_out + (size_t) t * n_used;
                int pk_id[16];
                float pk_p[16];
                float sum = 0.0f;
                for (int k = 0; k < n_used; ++k) {
                    float cv = mv;
                    int ci = mi;
                    warp_best(cv, ci);
                    if (lane == 0) {
                        pk_id[k] = ci;
                        const float p = sp[ci];
                        pk_p[k] = p;
                        sum += p;
                    }
                    if (mi == ci) mv = -INFINITY;
                }
                if (lane == 0) {
                    bool bad = (s_bad != 0) || !isfinite(sum);
                    const float inv = (w_norm != 0 && sum > 0.0f) ? (w_scale / sum) : w_scale;
                    if (!isfinite(inv)) bad = true;
                    for (int k = 0; k < n_used; ++k) {
                        if (pk_id[k] < 0 || pk_id[k] >= n_exp || !isfinite(pk_p[k])) bad = true;
                    }
                    if (bad) {
                        if (err_flag != nullptr) atomicExch(err_flag, 1);
                        for (int k = 0; k < n_used; ++k) {
                            idr[k] = 0;
                            wr[k] = 0.0f;
                        }
                    } else {
                        for (int k = 0; k < n_used; ++k) {
                            idr[k] = pk_id[k];
                            wr[k] = pk_p[k] * inv;
                        }
                    }
                }
            }
            return;
        }
        __syncthreads();
        __syncthreads();
        __syncthreads();
        return;
    }

    // Generic fallback for any other (n_exp <= 512, n_group, n_used)
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int e0 = tid;
    const int e1 = tid + 256;
    float p0 = 0.0f, v0 = -INFINITY;
    float p1 = 0.0f, v1 = -INFINITY;
    if (e0 < n_exp) {
        const float l0 = lr[e0];
        if (!isfinite(l0)) atomicOr(&s_bad, 1);
        p0 = isfinite(l0) ? sigmoid_exact(l0) : 0.0f;
        v0 = p0 + (bias != nullptr ? bias[e0] : 0.0f);
    }
    if (e1 < n_exp) {
        const float l1 = lr[e1];
        if (!isfinite(l1)) atomicOr(&s_bad, 1);
        p1 = isfinite(l1) ? sigmoid_exact(l1) : 0.0f;
        v1 = p1 + (bias != nullptr ? bias[e1] : 0.0f);
    }
    sp[e0] = p0;
    sv[e0] = v0;
    sp[e1] = p1;
    sv[e1] = v1;
    __syncthreads();

    if (n_group > 1) {
        const int per = n_exp / n_group;
        if (tid < n_group) {
            float b1 = -INFINITY, b2 = -INFINITY;
            const int g0 = tid * per, g1 = g0 + per;
            for (int e = g0; e < g1; ++e) {
                const float v = sv[e];
                if (v > b1) {
                    b2 = b1;
                    b1 = v;
                } else if (v > b2) {
                    b2 = v;
                }
            }
            gscore[tid] = b1 + b2;
            gslot[tid] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < n_group_used; ++k) {
                int best = -1;
                float best_v = -INFINITY;
                for (int g = 0; g < n_group; ++g) {
                    if (gslot[g]) continue;
                    if (best < 0 || r_better(gscore[g], g, best_v, best)) {
                        best = g;
                        best_v = gscore[g];
                    }
                }
                if (best >= 0) gslot[best] = 1;
            }
        }
        __syncthreads();
        if (e0 < n_exp && !gslot[e0 / per]) v0 = -INFINITY;
        if (e1 < n_exp && !gslot[e1 / per]) v1 = -INFINITY;
    }

    int* idr = ids_out + (size_t) t * n_used;
    float* wr = w_out + (size_t) t * n_used;
    __shared__ int picked_id[16];
    __shared__ float picked_p[16];
    for (int k = 0; k < n_used; ++k) {
        float bv = v0;
        int bi = e0;
        if (r_better(v1, e1, bv, bi)) {
            bv = v1;
            bi = e1;
        }
        warp_best(bv, bi);
        if (lane == 0) {
            wv[w] = bv;
            wi[w] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = wv[0];
            int best_i = wi[0];
            for (int j = 1; j < 8; ++j) {
                if (r_better(wv[j], wi[j], best_v, best_i)) {
                    best_v = wv[j];
                    best_i = wi[j];
                }
            }
            picked_id[k] = best_i;
            picked_p[k] = sp[best_i];
            wi[0] = best_i;
        }
        __syncthreads();
        const int chosen = wi[0];
        if (e0 == chosen) v0 = -INFINITY;
        if (e1 == chosen) v1 = -INFINITY;
    }
    if (tid == 0) {
        float sum = 0.0f;
        bool bad = (s_bad != 0);
        for (int k = 0; k < n_used; ++k) {
            if (picked_id[k] < 0 || picked_id[k] >= n_exp || !isfinite(picked_p[k])) bad = true;
            sum += picked_p[k];
        }
        const float inv = (w_norm != 0 && sum > 0.0f) ? (w_scale / sum) : w_scale;
        if (!isfinite(sum) || !isfinite(inv)) bad = true;
        if (bad) {
            if (err_flag != nullptr) atomicExch(err_flag, 1);
            for (int k = 0; k < n_used; ++k) {
                idr[k] = 0;
                wr[k] = 0.0f;
            }
        } else {
            for (int k = 0; k < n_used; ++k) {
                idr[k] = picked_id[k];
                wr[k] = picked_p[k] * inv;
            }
        }
    }
}

// ---- Split KV cache store (grid: T, block: 256) ----
__global__ void __launch_bounds__(256)
    kv_store_split_kernel(const float* __restrict__ kv_in, int kv_lora, int n_rot, const float* __restrict__ w,
                          float eps, const int* __restrict__ pos_dev, int p0, float base, void* __restrict__ lat,
                          int lat_q8, uint16_t* __restrict__ k_pe, const int* __restrict__ rope_delta_dev,
                          const int* __restrict__ mrope_pos, int mrope_hw, int mrope_stride) {
    __shared__ float sred[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = kv_lora + n_rot;
    const float* x = kv_in + (size_t) t * row;
    const int p = pos_dev != nullptr ? pos_dev[t] : (p0 + t);

    float ss = 0.0f;
    for (int i = tid; i < kv_lora; i += blockDim.x) ss += x[i] * x[i];
    ss = warp_sum_f(ss);
    if ((tid & 31) == 0) sred[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? sred[tid] : 0.0f;
        v = warp_sum_f(v);
        if (tid == 0) sred[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(sred[0] / (float) kv_lora + eps);

    if (!lat_q8) {
        __half* dst = (__half*) lat + (size_t) p * kv_lora;
        for (int i = tid; i < kv_lora; i += blockDim.x) dst[i] = __float2half_rn(x[i] * r * w[i]);
    } else {
        // glmd INT8 record: kv_lora int8 codes + (kv_lora / 32) FP16 scales
        const size_t rec_bytes = (size_t) kv_lora + (size_t) (kv_lora / 32) * 2;
        uint8_t* rec = (uint8_t*) lat + (size_t) p * rec_bytes;
        __half* scales = (__half*) (rec + kv_lora);
        for (int i = tid; i < kv_lora; i += blockDim.x) {
            const float y = x[i] * r * w[i];
            const float am = warp_max_f(fabsf(y));
            const __half d16 = __float2half(am / 127.0f);
            const float d = __half2float(d16);
            ((int8_t*) rec)[i] = (int8_t) (d > 0.0f ? max(-127, min(127, __float2int_rn(y / d))) : 0);
            if ((i & 31) == 0) scales[i >> 5] = d16;
        }
    }

    const int rd = rope_delta_dev != nullptr ? *rope_delta_dev : 0;
    __half* kp = (__half*) k_pe + (size_t) p * n_rot;
    for (int i = tid; i < n_rot / 2; i += blockDim.x) {
        float a = x[kv_lora + 2 * i];
        float b = x[kv_lora + 2 * i + 1];
        const int rp = mrope_pos_at(t, p, rd, i, mrope_pos, mrope_hw, mrope_stride);
        rope_pair_d(a, b, rp, i, n_rot, base);
        kp[2 * i] = __float2half_rn(a);
        kp[2 * i + 1] = __float2half_rn(b);
    }
}

// ---- MLA query prep: Q8/FP16 q_nope + in-place RoPE on q_pe (grid: (H, T), block: 256) ----
__global__ void __launch_bounds__(256)
    mla_q_prep_kernel(float* __restrict__ qm, int T, int n_head, int qk_head, int qk_nope, int n_rot,
                      const int* __restrict__ pos_dev, int p0, float base, int8_t* __restrict__ q8n,
                      float* __restrict__ d8n, uint16_t* __restrict__ qm16, const int* __restrict__ rope_delta_dev,
                      const int* __restrict__ mrope_pos, int mrope_hw, int mrope_stride) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int c = threadIdx.x;
    const int p = pos_dev != nullptr ? pos_dev[t] : (p0 + t);
    float* qh = qm + ((size_t) t * n_head + h) * qk_head;

    if (c < qk_nope) {
        const float v = qh[c];
        if (q8n != nullptr) q8_store_warp(v, ((size_t) h * T + t) * qk_nope + c, q8n, d8n);
        if (qm16 != nullptr) ((__half*) qm16)[((size_t) t * n_head + h) * qk_head + c] = __float2half_rn(v);
    } else if (c < qk_nope + (n_rot >> 1)) {
        const int i = c - qk_nope;
        const int rd = rope_delta_dev != nullptr ? *rope_delta_dev : 0;
        const int rp = mrope_pos_at(t, p, rd, i, mrope_pos, mrope_hw, mrope_stride);
        float a = qh[qk_nope + 2 * i];
        float b = qh[qk_nope + 2 * i + 1];
        rope_pair_d(a, b, rp, i, n_rot, base);
        qh[qk_nope + 2 * i] = a;
        qh[qk_nope + 2 * i + 1] = b;
    }
}

// ---- MLA per-head output gate (+ optional fused Q8 or FP16) ----
__global__ void head_gate_out_kernel(float* __restrict__ o, const float* __restrict__ gate, int64_t total, int head_dim,
                                     int8_t* __restrict__ xq_out, float* __restrict__ xd_out,
                                     uint16_t* __restrict__ out16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = o[i] * sigmoid_exact(gate[i / head_dim]);
    o[i] = v;
    if (xq_out != nullptr) q8_store_warp(v, (size_t) i, xq_out, xd_out);
    if (out16 != nullptr) ((__half*) out16)[i] = __float2half_rn(v);
}

// ---- Post-SiLU clamped SwiGLU (+ optional fused Q8 or FP16) ----
__global__ void swiglu_clamp_out_kernel(const float* __restrict__ g, const float* __restrict__ u, int64_t total,
                                        float limit, float* __restrict__ h_opt, int8_t* __restrict__ xq_out,
                                        float* __restrict__ xd_out, uint16_t* __restrict__ out16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float gv = g[i], uv = u[i];
    const float a = gv * sigmoid_exact(gv);
    const float v = limit > 1e-6f ? fminf(a, limit) * fminf(fmaxf(uv, -limit), limit) : a * uv;
    if (h_opt != nullptr) h_opt[i] = v;
    if (xq_out != nullptr) q8_store_warp(v, (size_t) i, xq_out, xd_out);
    if (out16 != nullptr) ((__half*) out16)[i] = __float2half_rn(v);
}

// ---- Batch embedding lookup ----
__global__ void emb_rows_q8_0_kernel(const uint8_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                     float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int64_t row = (int64_t) ids[t];
    const uint8_t* b = w + row * (k / 32) * 34 + (i >> 5) * 34;
    uint16_t dh;
    memcpy(&dh, b, 2);
    out[(size_t) t * k + i] = (float) ((const int8_t*) (b + 2))[i & 31] * __half2float(*(const __half*) &dh);
}

__global__ void emb_rows_f16_kernel(const uint16_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                    float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) out[(size_t) t * k + i] = __half2float(*(const __half*) &w[(int64_t) ids[t] * k + i]);
}

__global__ void emb_rows_bf16_kernel(const uint16_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                     float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) {
        const uint32_t bits = (uint32_t) w[(int64_t) ids[t] * k + i] << 16;
        float v;
        memcpy(&v, &bits, 4);
        out[(size_t) t * k + i] = v;
    }
}

__global__ void emb_rows_f32_kernel(const float* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                    float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) out[(size_t) t * k + i] = w[(int64_t) ids[t] * k + i];
}

__device__ __forceinline__ float emb_h2f(const uint8_t* p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void emb_q4k_scale(const uint8_t* sc, int j, int& d, int& m) {
    if (j < 4) {
        d = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        d = (sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

__global__ void emb_rows_q4_0_kernel(const uint8_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                     float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int64_t row_bytes = (k / 32) * 18;
    const uint8_t* blk = w + (int64_t) ids[t] * row_bytes + (i / 32) * 18;
    const float d = emb_h2f(blk);
    const int j = (int) (i & 31);
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = (j < 16) ? (byte & 0x0f) : (byte >> 4);
    out[(size_t) t * k + i] = d * (float) (q - 8);
}

__global__ void emb_rows_q4_k_kernel(const uint8_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                     float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int64_t row_bytes = (k / 256) * 144;
    const uint8_t* blk = w + (int64_t) ids[t] * row_bytes + (i / 256) * 144;
    const int off = (int) (i & 255);
    const int ib = off >> 5;
    const int r = off & 31;
    int sc, m;
    emb_q4k_scale(blk + 4, ib, sc, m);
    const float d1 = emb_h2f(blk) * (float) sc;
    const float m1 = emb_h2f(blk + 2) * (float) m;
    const uint8_t byte = blk[16 + 32 * (ib >> 1) + r];
    const int q = (ib & 1) ? (byte >> 4) : (byte & 0x0f);
    out[(size_t) t * k + i] = d1 * (float) q - m1;
}

__global__ void emb_rows_q5_k_kernel(const uint8_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                     float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int64_t row_bytes = (k / 256) * 176;
    const uint8_t* blk = w + (int64_t) ids[t] * row_bytes + (i / 256) * 176;
    const int off = (int) (i & 255);
    const int ib = off >> 5;
    const int r = off & 31;
    int sc, m;
    emb_q4k_scale(blk + 4, ib, sc, m);
    const float d1 = emb_h2f(blk) * (float) sc;
    const float m1 = emb_h2f(blk + 2) * (float) m;
    const uint8_t byte = blk[48 + 32 * (ib >> 1) + r];
    const int lo = (ib & 1) ? (byte >> 4) : (byte & 0x0f);
    const int hi = ((blk[16 + r] >> ib) & 1) << 4;
    out[(size_t) t * k + i] = d1 * (float) (lo | hi) - m1;
}

__global__ void emb_rows_q6_k_kernel(const uint8_t* __restrict__ w, int64_t k, const int* __restrict__ ids,
                                     float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int64_t row_bytes = (k / 256) * 210;
    const uint8_t* blk = w + (int64_t) ids[t] * row_bytes + (i / 256) * 210;
    const int off = (int) (i & 255);
    const int ib = off >> 5;
    const int r = off & 31;
    const int hf = ib >> 2, qt = ib & 3;
    const uint8_t ql = blk[64 * hf + 32 * (qt & 1) + r];
    const uint8_t qh = blk[128 + 32 * hf + r];
    const int8_t sc = ((const int8_t*) (blk + 192 + 8 * hf + 2 * qt))[r >> 4];
    const int q = (((ql >> (4 * (qt >> 1))) & 15) | (((qh >> (2 * qt)) & 3) << 4)) - 32;
    out[(size_t) t * k + i] = __fmul_rn(__fmul_rn(emb_h2f(blk + 208), (float) sc), (float) q);
}

// Per-256 Q8_K activation quantization matching maya::ds4::par::quant bit-for-bit.
// Grid: (k / 256, rows), block: 256.
__global__ void __launch_bounds__(256)
    q8k_rows_kernel(const float* __restrict__ x, int k, int8_t* __restrict__ xq, float* __restrict__ xd) {
    __shared__ float s_am[8];
    __shared__ int s_ix[8];
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xb = x + (size_t) row * k + (size_t) b * 256;
    const float v = xb[tid];
    float am = fabsf(v);
    int ix = tid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, am, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (oa > am || (oa == am && oi < ix)) {
            am = oa;
            ix = oi;
        }
    }
    if (lane == 0) {
        s_am[warp] = am;
        s_ix[warp] = ix;
    }
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_am[lane] : -1.0f;
        int bi = (lane < 8) ? s_ix[lane] : 256;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float oa = __shfl_xor_sync(0xffffffffu, bm, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oa > bm || (oa == bm && oi < bi)) {
                bm = oa;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_am[0] = bm;
            s_ix[0] = bi;
        }
    }
    __syncthreads();
    const float max_a = s_am[0];
    const int max_i = s_ix[0];
    int8_t* qb = xq + (size_t) row * k + (size_t) b * 256;
    float* db = xd + (size_t) row * (k / 32) + (size_t) b * 8;
    float dv = 0.0f;
    int8_t qv = 0;
    if (max_a > 0.0f) {
        const float iscale = __fdiv_rn(-127.0f, xb[max_i]);
        const float val = __fadd_rn(__fmul_rn(iscale, v), 12582912.0f);
        const int32_t bits = __float_as_int(val);
        int qi = (bits & 0x007fffff) - 0x00400000;
        if (qi > 127) qi = 127;
        qv = (int8_t) qi;
        dv = __fdiv_rn(1.0f, iscale);
    }
    qb[tid] = qv;
    if (tid < 8) db[tid] = dv;
}

// ---- MTP concat [rms(emb)*enorm ; rms(h)*hnorm] (grid: 2, block: 256) ----
__global__ void __launch_bounds__(256)
    concat_norm_eh_kernel(const float* __restrict__ emb, const float* __restrict__ enorm, const float* __restrict__ h,
                          const float* __restrict__ hnorm, float eps, int E, float* __restrict__ out_f32,
                          int8_t* __restrict__ xq_out, float* __restrict__ xd_out) {
    __shared__ float sred[8];
    const int part = blockIdx.x;   // 0: emb, 1: h
    const int tid = threadIdx.x;
    const float* x = part == 0 ? emb : h;
    const float* w = part == 0 ? enorm : hnorm;
    float ss = 0.0f;
    for (int i = tid; i < E; i += blockDim.x) ss += x[i] * x[i];
    ss = warp_sum_f(ss);
    if ((tid & 31) == 0) sred[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? sred[tid] : 0.0f;
        v = warp_sum_f(v);
        if (tid == 0) sred[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(sred[0] / (float) E + eps);
    const size_t off = (size_t) part * E;
    for (int i = tid; i < E; i += blockDim.x) {
        const float y = x[i] * r * w[i];
        if (out_f32 != nullptr) out_f32[off + i] = y;
        if (xq_out != nullptr) q8_store_warp(y, off + i, xq_out, xd_out);
    }
}

__global__ void add2_kernel(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b,
                            int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += a[i] + b[i];
}

__global__ void fill_iota_kernel(int* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

// ---- Tiled dense MLA prefill kernels ----
__global__ void __launch_bounds__(256)
    mla_q_split_rope_f16_kernel(const float* __restrict__ qm, int T, int n_head, int qk_head, int qk_nope, int n_rot,
                                int pos0, float base, uint16_t* __restrict__ q_nope16, uint16_t* __restrict__ q_pe16,
                                const int* __restrict__ mrope_pos, int mrope_hw, int mrope_stride) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int c = threadIdx.x;
    const float* qh = qm + ((size_t) t * n_head + h) * qk_head;
    if (c < qk_nope) {
        ((__half*) q_nope16)[((size_t) h * T + t) * qk_nope + c] = __float2half_rn(qh[c]);
    } else if (c < qk_nope + (n_rot >> 1)) {
        const int i = c - qk_nope;
        float a = qh[qk_nope + 2 * i];
        float b = qh[qk_nope + 2 * i + 1];
        const int rp = mrope_pos_at(t, pos0 + t, 0, i, mrope_pos, mrope_hw, mrope_stride);
        rope_pair_d(a, b, rp, i, n_rot, base);
        __half* dst = (__half*) q_pe16 + ((size_t) h * T + t) * n_rot;
        dst[2 * i] = __float2half_rn(a);
        dst[2 * i + 1] = __float2half_rn(b);
    }
}

__global__ void __launch_bounds__(256)
    lat_q8_to_f16_kernel(const uint8_t* __restrict__ lat, int k0, int kv_lora, uint16_t* __restrict__ out16) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t rec_bytes = (size_t) kv_lora + (size_t) (kv_lora / 32) * 2;
    const uint8_t* rec = lat + (size_t) (k0 + r) * rec_bytes;
    const int8_t* q = (const int8_t*) rec;
    const __half* scales = (const __half*) (rec + kv_lora);
    __half* dst = (__half*) out16 + (size_t) r * kv_lora;
    for (int i = tid; i < kv_lora; i += blockDim.x) {
        const float v = (float) q[i] * __half2float(scales[i >> 5]);
        dst[i] = __float2half_rn(v);
    }
}

__global__ void __launch_bounds__(256)
    mla_init_state_kernel(float* __restrict__ m, float* __restrict__ l, float* __restrict__ o_acc, int64_t HT,
                          int v_head) {
    const int64_t idx0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t r = idx0; r < HT; r += stride) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }
    const int64_t total_o = HT * (int64_t) v_head;
    for (int64_t idx = idx0; idx < total_o; idx += stride) o_acc[idx] = 0.0f;
}

__global__ void __launch_bounds__(256)
    max_rows_from_bounds_kernel(const int* __restrict__ bounds, int n_slots, int* __restrict__ out_dev) {
    __shared__ int sm[8];
    const int tid = threadIdx.x;
    int mx = 0;
    for (int e = tid; e < n_slots; e += blockDim.x) mx = max(mx, bounds[e + 1] - bounds[e]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        int best = sm[0];
        for (int w = 1; w < 8; ++w) best = max(best, sm[w]);
        *out_dev = best;
    }
}

__global__ void __launch_bounds__(256)
    mla_online_softmax_kernel(const float* __restrict__ S, int H, int T, int q0, int BQ, int k0, int BK, int pos0,
                              float* __restrict__ m, float* __restrict__ l, float* __restrict__ o_acc, int v_head,
                              uint16_t* __restrict__ P16, int allow_regs) {
    __shared__ float smax[8];
    __shared__ float ssum[8];
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int q_pos = pos0 + q0 + q;
    const int valid_k = min(BK, max(0, q_pos - k0 + 1));

    const size_t s_off = ((size_t) h * BQ + q) * BK;
    const float* srow = S + s_off;
    __half* prow = (__half*) P16 + s_off;

    if (valid_k <= 0) {
        for (int j = tid; j < BK; j += blockDim.x) prow[j] = __float2half_rn(0.0f);
        return;
    }

    // A row of up to 4 x 256 scores is read from memory once (kept in registers for the exp pass); the arithmetic and
    // each thread's order are those of a second read
    constexpr int kRegCols = 4;
    const bool in_regs = allow_regs != 0 && BK <= kRegCols * 256 && blockDim.x == 256;
    float sv[kRegCols];
    float rmax = -INFINITY;
    if (in_regs) {
#pragma unroll
        for (int u = 0; u < kRegCols; ++u) {
            const int j = tid + u * 256;
            sv[u] = j < valid_k ? srow[j] : -INFINITY;
            rmax = fmaxf(rmax, sv[u]);
        }
    } else {
        for (int j = tid; j < valid_k; j += blockDim.x) rmax = fmaxf(rmax, srow[j]);
    }
    rmax = warp_max_f(rmax);
    if ((tid & 31) == 0) smax[tid >> 5] = rmax;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? smax[tid] : -INFINITY;
        v = warp_max_f(v);
        if (tid == 0) smax[0] = v;
    }
    __syncthreads();

    const size_t ht = (size_t) h * T + (size_t) (q0 + q);
    const float m_old = m[ht];
    const float m_tile = smax[0];
    const float m_new = fmaxf(m_old, m_tile);

    float rsum = 0.0f;
    if (in_regs) {
#pragma unroll
        for (int u = 0; u < kRegCols; ++u) {
            const int j = tid + u * 256;
            if (j >= BK) break;
            if (j < valid_k) {
                const float p = expf(sv[u] - m_new);
                prow[j] = __float2half_rn(p);
                rsum += p;
            } else {
                prow[j] = __float2half_rn(0.0f);
            }
        }
    } else {
        for (int j = tid; j < BK; j += blockDim.x) {
            if (j < valid_k) {
                const float p = expf(srow[j] - m_new);
                prow[j] = __float2half_rn(p);
                rsum += p;
            } else {
                prow[j] = __float2half_rn(0.0f);
            }
        }
    }
    rsum = warp_sum_f(rsum);
    if ((tid & 31) == 0) ssum[tid >> 5] = rsum;
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? ssum[tid] : 0.0f;
        v = warp_sum_f(v);
        if (tid == 0) ssum[0] = v;
    }
    __syncthreads();

    const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
    if (alpha != 1.0f && m_old != -INFINITY) {
        float* orow = o_acc + ht * (size_t) v_head;
        for (int d = tid; d < v_head; d += blockDim.x) orow[d] *= alpha;
    }
    if (tid == 0) {
        m[ht] = m_new;
        l[ht] = l[ht] * alpha + ssum[0];
    }
}

__global__ void __launch_bounds__(128)
    mla_o_finalize_gate_kernel(const float* __restrict__ o_acc, const float* __restrict__ l,
                               const float* __restrict__ gate, int T, int H, int v_head, uint16_t* __restrict__ out16) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= v_head) return;
    const size_t ht = (size_t) h * T + (size_t) t;
    const float inv_l = 1.0f / l[ht];
    const float g = sigmoid_exact(gate[(size_t) t * H + h]);
    const float v = o_acc[ht * (size_t) v_head + d] * inv_l * g;
    ((__half*) out16)[((size_t) t * H + h) * v_head + d] = __float2half_rn(v);
}

// ---- Fused (flash) MLA prefill attention over one expanded K/V tile (LING_MLA_PF=2, ling_mla_pf.hpp) ----
// A block per (64 query rows, head), 4 warps of 16 rows.  The warp's query rows (192 = 128 nope + 64 rope, FP16)
// stay in registers as WMMA operands; the tile's keys come through shared memory in steps of 32 (nope from the
// expanded K, rope from k_pe, values from the expanded V).  Per step: S[16][32] = Q . K^T (FP32 accumulation), scaled
// in FP32, causal mask, running row maximum, p = exp(s - m) in FP32, l += sum(p), O = O * alpha + FP16(p) . V (FP32
// accumulation) - the cuBLAS path's arithmetic in another order of the sums; S and P never leave the SM.  The state
// m, l [H][T] and O [H][T][128] is read at the start and written at the end (once per tile, as the cuBLAS path's
// state), so mla_init_state / mla_o_finalize_gate and the tile loop (with its kv_reuse store) stay as they are.
constexpr int kPfQLd = 200;   // Q / K rows in shared memory: 192 + 8 halves (400 B apart: fewer bank conflicts)
constexpr int kPfVLd = 136;   // V rows: 128 + 8 halves
constexpr int kPfSLd = 36;    // a warp's FP32 scores [16][32] (+4)
constexpr int kPfPLd = 40;    // a warp's FP16 probabilities [16][32] (+8)
constexpr int kPfUnion = 64 * kPfQLd * 2;   // the block's Q at the start, then a step's K [32][200] and V [32][136]
static_assert(32 * kPfQLd * 2 + 32 * kPfVLd * 2 <= kPfUnion, "K/V step fits where Q was staged");
constexpr int kPfWarp = 16 * kPfSLd * 4 + 16 * kPfPLd * 2 + 16 * 4;
constexpr int kPfSmem = kPfUnion + 4 * kPfWarp;
static_assert(kPfUnion % 32 == 0 && kPfWarp % 32 == 0 && (16 * kPfSLd * 4) % 32 == 0 &&
                  (32 * kPfQLd * 2) % 32 == 0 && (16 * kPfPLd * 2) % 32 == 0,
              "WMMA operands 32-byte aligned");
static_assert(kPfSmem <= 48 * 1024, "static shared memory");

__global__ void __launch_bounds__(128, 2)
    mla_pf_flash_kernel(const __half* __restrict__ q_nope, const __half* __restrict__ q_pe,
                        const __half* __restrict__ Kn, const __half* __restrict__ V, const __half* __restrict__ kpe,
                        int T, int k0, int BK, int pos0, float scale, float* __restrict__ m_g,
                        float* __restrict__ l_g, float* __restrict__ o_g) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int QN = 128, R = 64, VH = 128, KS = 32, BQ = 64;
    __shared__ __align__(128) unsigned char smem[kPfSmem];
    __half* sQ = (__half*) smem;          // [64][kPfQLd] (staging only)
    __half* sK = (__half*) smem;          // [32][kPfQLd]
    __half* sV = sK + KS * kPfQLd;        // [32][kPfVLd]
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    unsigned char* wb = smem + kPfUnion + (size_t) w * kPfWarp;
    float* sS = (float*) wb;                                              // [16][kPfSLd]
    __half* sP = (__half*) (wb + 16 * kPfSLd * 4);                        // [16][kPfPLd]
    float* sAl = (float*) (wb + 16 * kPfSLd * 4 + 16 * kPfPLd * 2);       // [16]

    const int h = blockIdx.y;
    const int qb = blockIdx.x * BQ;
    const int q_last = min(T, qb + BQ) - 1;
    const int k_end = min(BK, pos0 + q_last - k0 + 1);   // the tile's keys some row of the block sees
    if (k_end <= 0) return;                              // (block-uniform: before any barrier)
    const int r0 = qb + w * 16;
    const int nr = min(16, T - r0);                      // this warp's rows (<= 0: none)
    const int row = lane >> 1;                           // softmax: two lanes a row, 16 keys each
    const int hl = lane & 1;
    const size_t hT = (size_t) h * T;

    // The block's query rows -> shared memory (zero past T), the WMMA accumulator's row of each element
    for (int i = tid; i < BQ * 24; i += 128) {
        const int r = i / 24, c8 = i - (i / 24) * 24;
        const int t = qb + r;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (t < T)
            val = c8 < 16 ? ((const uint4*) (q_nope + (hT + t) * QN))[c8]
                          : ((const uint4*) (q_pe + (hT + t) * R))[c8 - 16];
        *(uint4*) (sQ + r * kPfQLd + c8 * 8) = val;
    }
    for (int i = lane; i < 256; i += 32) sS[i] = (float) (i >> 4);
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rfrag;
    wmma::load_matrix_sync(rfrag, sS, 16, wmma::mem_row_major);
    int my_row[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) my_row[e] = (int) (rfrag.x[e] + 0.5f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) wmma::load_matrix_sync(qa[i], sQ + (w * 16) * kPfQLd + i * 16, kPfQLd);
    __syncwarp();

    // The state of the warp's rows
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
    float m_r = -INFINITY, l_r = 0.0f;
    if (nr > 0) {
        if (nr == 16) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                wmma::load_matrix_sync(o[j], o_g + (hT + r0) * VH + j * 16, VH, wmma::mem_row_major);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                for (int i = lane; i < 256; i += 32) {
                    const int rr = i >> 4, cc = i & 15;
                    sS[rr * kPfSLd + cc] = rr < nr ? o_g[(hT + r0 + rr) * VH + j * 16 + cc] : 0.0f;
                }
                __syncwarp();
                wmma::load_matrix_sync(o[j], sS, kPfSLd, wmma::mem_row_major);
                __syncwarp();
            }
        }
        if (row < nr) {
            m_r = m_g[hT + r0 + row];
            l_r = l_g[hT + r0 + row];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) wmma::fill_fragment(o[j], 0.0f);
    }
    const int q_pos_hi = pos0 + r0 + max(nr, 1) - 1;    // the warp's last row
    const int q_pos = pos0 + r0 + row;                  // this lane's row

    const int n_steps = (k_end + KS - 1) / KS;
    for (int st = 0; st < n_steps; ++st) {
        const int kb = st * KS;
        __syncthreads();   // the previous step's K/V (at st = 0: the staged Q) read by every warp
        for (int i = tid; i < KS * 24; i += 128) {
            const int r = i / 24, c8 = i - (i / 24) * 24;
            const int j = kb + r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (j < BK)
                val = c8 < 16 ? ((const uint4*) (Kn + ((size_t) h * BK + j) * QN))[c8]
                              : ((const uint4*) (kpe + (size_t) j * R))[c8 - 16];
            *(uint4*) (sK + r * kPfQLd + c8 * 8) = val;
        }
        for (int i = tid; i < KS * 16; i += 128) {
            const int r = i >> 4, c8 = i & 15;
            const int j = kb + r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);   // zero past BK: p = 0 there, and 0 * garbage could be NaN
            if (j < BK) val = ((const uint4*) (V + ((size_t) h * BK + j) * VH))[c8];
            *(uint4*) (sV + r * kPfVLd + c8 * 8) = val;
        }
        __syncthreads();
        if (nr <= 0 || q_pos_hi < k0 + kb) continue;   // warp-uniform: no row of this warp sees these keys

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1;
        wmma::fill_fragment(s0, 0.0f);
        wmma::fill_fragment(s1, 0.0f);
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf0, kf1;
            wmma::load_matrix_sync(kf0, sK + i * 16, kPfQLd);
            wmma::load_matrix_sync(kf1, sK + 16 * kPfQLd + i * 16, kPfQLd);
            wmma::mma_sync(s0, qa[i], kf0, s0);
            wmma::mma_sync(s1, qa[i], kf1, s1);
        }
        wmma::store_matrix_sync(sS, s0, kPfSLd, wmma::mem_row_major);
        wmma::store_matrix_sync(sS + 16, s1, kPfSLd, wmma::mem_row_major);
        __syncwarp();

        float sv[16];
        float mx = -INFINITY;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int c = hl * 16 + u;
            const int j = kb + c;
            const bool ok = row < nr && j < BK && k0 + j <= q_pos;
            sv[u] = ok ? sS[row * kPfSLd + c] * scale : -INFINITY;
            mx = fmaxf(mx, sv[u]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const float m_new = fmaxf(m_r, mx);
        float alpha = 1.0f, sum = 0.0f;
        if (m_new != -INFINITY) {
            alpha = m_r == -INFINITY ? 0.0f : expf(m_r - m_new);
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                const float p = sv[u] == -INFINITY ? 0.0f : expf(sv[u] - m_new);
                sP[row * kPfPLd + hl * 16 + u] = __float2half_rn(p);
                sum += p;
            }
        } else {
#pragma unroll
            for (int u = 0; u < 16; ++u) sP[row * kPfPLd + hl * 16 + u] = __float2half_rn(0.0f);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        l_r = l_r * alpha + sum;
        m_r = m_new;
        if (hl == 0) sAl[row] = alpha;
        __syncwarp();

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float al = sAl[my_row[e]];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j].x[e] *= al;
        }
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa0, pa1;
        wmma::load_matrix_sync(pa0, sP, kPfPLd);
        wmma::load_matrix_sync(pa1, sP + 16, kPfPLd);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf0, vf1;
            wmma::load_matrix_sync(vf0, sV + j * 16, kPfVLd);
            wmma::load_matrix_sync(vf1, sV + 16 * kPfVLd + j * 16, kPfVLd);
            wmma::mma_sync(o[j], pa0, vf0, o[j]);
            wmma::mma_sync(o[j], pa1, vf1, o[j]);
        }
        __syncwarp();   // sS / sP / sAl are rewritten by the next step
    }

    if (nr <= 0) return;
    if (nr == 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            wmma::store_matrix_sync(o_g + (hT + r0) * VH + j * 16, o[j], VH, wmma::mem_row_major);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wmma::store_matrix_sync(sS, o[j], kPfSLd, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                const int rr = i >> 4, cc = i & 15;
                if (rr < nr) o_g[(hT + r0 + rr) * VH + j * 16 + cc] = sS[rr * kPfSLd + cc];
            }
            __syncwarp();
        }
    }
    if (hl == 0 && row < nr) {
        m_g[hT + r0 + row] = m_r;
        l_g[hT + r0 + row] = l_r;
    }
#else
    (void) q_nope; (void) q_pe; (void) Kn; (void) V; (void) kpe; (void) T; (void) k0; (void) BK; (void) pos0;
    (void) scale; (void) m_g; (void) l_g; (void) o_g;
#endif
}

// ---- Second fused MLA prefill attention over one expanded K/V tile (LING_MLA_PF=3, ling_mla_pf.hpp namespace v3) ----
// A block per (128 query rows, head), 8 warps of 16 rows.  mma.sync m16n8k16 (FP16 operands, FP32 accumulation) with
// the operands fetched by ldmatrix: the warp's Q (192 = 128 nope + 64 rope) stays in registers as A fragments; per
// step of 64 keys S[16][64] = Q . K^T lands in the accumulators, is scaled in FP32, masked, and the online softmax
// (running row maximum, p = exp(s - m) in FP32, row sums of the unrounded p) runs on these registers; FP16(p) is
// repacked in place as the A fragment of O += P . V (FP32 accumulation, V by ldmatrix.trans) - no shared-memory
// round trip of S / P.  The K/V steps are double-buffered with cp.async: step st + 1 loads while step st computes.
// The causal mask runs only in the steps that need it (diagonal, past BK); the blocks start deepest rows first.
// The arithmetic is the cuBLAS path's and =2's in another order of the sums.  The state m, l [H][T] and O [H][T][128]
// is read at the start and written at the end, as =2.
namespace pf3 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
// 16 bytes global -> shared; !full: zero fill (no read)
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool full) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(full ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
#endif
}
// c += a . b (m16n8k16, row.col, FP16 in, FP32 accumulate)
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// two FP32 -> FP16 (round to nearest) in one register, lo in the low half (the lower column of the fragment)
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const uint32_t*) &h;
}

// One step's keys kb..kb+kKS-1 of the tile -> shared (K: nope from the expanded K, rope from k_pe; V); zero past BK
// (p = 0 there, and 0 * garbage could be NaN)
__device__ __forceinline__ void load_step(unsigned char* stage, const __half* __restrict__ Kn,
                                          const __half* __restrict__ V, const __half* __restrict__ kpe, int h, int BK,
                                          int kb, int tid) {
    namespace P3 = ling::mla_pf::v3;
    __half* sK = (__half*) stage;
    __half* sV = (__half*) (stage + P3::kKBytes);
    constexpr int KC = ling::mla_pf::kQK / 8, VC = ling::mla_pf::kVH / 8;   // 16-byte chunks per row: 24, 16
    for (int i = tid; i < P3::kKS * KC; i += P3::kThreads) {
        const int r = i / KC, c8 = i - r * KC;
        const int j = kb + r;
        const bool in = j < BK;
        const int jj = in ? j : 0;
        const __half* src = c8 < 16 ? Kn + ((size_t) h * BK + jj) * 128 + c8 * 8 : kpe + (size_t) jj * 64 + (c8 - 16) * 8;
        cp_async16(sK + r * P3::kKLd + c8 * 8, src, in);
    }
    for (int i = tid; i < P3::kKS * VC; i += P3::kThreads) {
        const int r = i / VC, c8 = i - r * VC;
        const int j = kb + r;
        const bool in = j < BK;
        cp_async16(sV + r * P3::kVLd + c8 * 8, V + ((size_t) h * BK + (in ? j : 0)) * 128 + c8 * 8, in);
    }
}
}  // namespace pf3

__global__ void __launch_bounds__(ling::mla_pf::v3::kThreads, 1)
    mla_pf3_kernel(const __half* __restrict__ q_nope, const __half* __restrict__ q_pe, const __half* __restrict__ Kn,
                   const __half* __restrict__ V, const __half* __restrict__ kpe, int T, int k0, int BK, int pos0,
                   float scale, float* __restrict__ m_g, float* __restrict__ l_g, float* __restrict__ o_g) {
#if __CUDA_ARCH__ >= 800
    namespace P3 = ling::mla_pf::v3;
    using namespace pf3;
    constexpr int QN = 128, R = 64, VH = 128, KS = P3::kKS, BQ = P3::kBQ;
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;    // the fragment's row (and row + 8)
    const int tg = lane & 3;    // the fragment's column pair

    const int h = blockIdx.y;
    const int qb = P3::qblock_of((int) blockIdx.x, (int) gridDim.x) * BQ;   // the deepest rows start first
    const int k_end = P3::block_k_end(qb, T, k0, BK, pos0);
    if (k_end <= 0) return;   // (block-uniform: before any barrier)
    const int n_st = P3::n_steps(k_end);
    const size_t hT = (size_t) h * T;
    const int r0 = qb + w * 16;
    const int nr = max(0, min(16, T - r0));   // this warp's rows

    // The block's Q -> shared (zero past T; staged over stage 1) and step 0 -> stage 0, as two cp.async groups; the
    // A fragments once Q has landed (step 0 keeps loading)
    {
        __half* sQ = (__half*) (smem + P3::kStageBytes);
        constexpr int QC = ling::mla_pf::kQK / 8;
        for (int i = tid; i < BQ * QC; i += P3::kThreads) {
            const int r = i / QC, c8 = i - r * QC;
            const int t = qb + r;
            const bool in = t < T;
            const size_t tt = hT + (in ? t : 0);
            const __half* src = c8 < 16 ? q_nope + tt * QN + c8 * 8 : q_pe + tt * R + (c8 - 16) * 8;
            cp_async16(sQ + r * P3::kKLd + c8 * 8, src, in);
        }
        cp_async_commit();
        load_step(smem, Kn, V, kpe, h, BK, 0, tid);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
    }
    uint32_t qa[ling::mla_pf::kQK / 16][4];
    {
        const __half* sQ = (const __half*) (smem + P3::kStageBytes);
#pragma unroll
        for (int i = 0; i < ling::mla_pf::kQK / 16; ++i)
            ldsm_x4(qa[i], sQ + (w * 16 + (lane & 15)) * P3::kKLd + i * 16 + (lane >> 4) * 8);
    }

    // The state of the thread's two rows ra = r0 + g, rb = r0 + g + 8; l: the partial sums of this lane's columns
    // (the previous tiles' sum in lane tg = 0), summed over the 4 lanes of the row at the end
    const int ra = r0 + g, rb = ra + 8;
    const bool in_a = ra < T, in_b = rb < T;
    float o[VH / 8][4];
#pragma unroll
    for (int nt = 0; nt < VH / 8; ++nt) {
        float2 va = make_float2(0.0f, 0.0f), vb = make_float2(0.0f, 0.0f);
        if (in_a) va = *(const float2*) (o_g + (hT + ra) * VH + nt * 8 + 2 * tg);
        if (in_b) vb = *(const float2*) (o_g + (hT + rb) * VH + nt * 8 + 2 * tg);
        o[nt][0] = va.x;
        o[nt][1] = va.y;
        o[nt][2] = vb.x;
        o[nt][3] = vb.y;
    }
    float m_a = in_a ? m_g[hT + ra] : -INFINITY, m_b = in_b ? m_g[hT + rb] : -INFINITY;
    float l_a = in_a && tg == 0 ? l_g[hT + ra] : 0.0f, l_b = in_b && tg == 0 ? l_g[hT + rb] : 0.0f;
    const int qpos_a = pos0 + ra, qpos_b = pos0 + rb;

    // Double buffer: step st in stage st & 1.  One barrier per step: after it, step st has landed for every thread and
    // every warp is done with step st - 1 (at st = 0: with the staged Q), so step st + 1 is issued into the other
    // stage and loads while step st computes
    for (int st = 0; st < n_st; ++st) {
        const int kb = st * KS;
        cp_async_wait<0>();
        __syncthreads();
        if (st + 1 < n_st) {
            load_step(smem + ((st + 1) & 1) * P3::kStageBytes, Kn, V, kpe, h, BK, kb + KS, tid);
            cp_async_commit();
        }
        const int kind = P3::step_kind(r0, nr, kb, k0, BK, pos0);   // warp-uniform
        if (kind == P3::kSkip) continue;
        const unsigned char* stage = smem + (st & 1) * P3::kStageBytes;
        const __half* sK = (const __half*) stage;
        const __half* sV = (const __half*) (stage + P3::kKBytes);

        // S = Q . K^T: 8 column tiles of 8 keys
        float s[KS / 8][4];
#pragma unroll
        for (int nt = 0; nt < KS / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int i = 0; i < ling::mla_pf::kQK / 16; ++i) {
#pragma unroll
            for (int np = 0; np < KS / 16; ++np) {
                uint32_t b[4];
                ldsm_x4(b, sK + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * P3::kKLd + i * 16 + ((lane >> 3) & 1) * 8);
                mma16816(s[2 * np], qa[i], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[i], b[2], b[3]);
            }
        }

        // scale, mask, row maximum (over the 4 lanes of a row)
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < KS / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[nt][e] * scale;
                if (kind == P3::kMasked) {   // only the diagonal / partial steps (ling_mla_pf.hpp v3::step_kind)
                    const int j = kb + nt * 8 + 2 * tg + (e & 1);
                    if (!(j < BK && k0 + j <= (e < 2 ? qpos_a : qpos_b))) v = -INFINITY;
                }
                s[nt][e] = v;
            }
            mx_a = fmaxf(mx_a, fmaxf(s[nt][0], s[nt][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[nt][2], s[nt][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        // a row without a visible key yet (m_new = -inf): alpha 1, p 0 (as =2)
        const float al_a = mn_a == -INFINITY ? 1.0f : (m_a == -INFINITY ? 0.0f : expf(m_a - mn_a));
        const float al_b = mn_b == -INFINITY ? 1.0f : (m_b == -INFINITY ? 0.0f : expf(m_b - mn_b));
        float sum_a = 0.0f, sum_b = 0.0f;
#pragma unroll
        for (int nt = 0; nt < KS / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float mn = e < 2 ? mn_a : mn_b;
                const float p = s[nt][e] == -INFINITY ? 0.0f : expf(s[nt][e] - mn);
                s[nt][e] = p;
                if (e < 2) sum_a += p;
                else sum_b += p;
            }
        }
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
        m_a = mn_a;
        m_b = mn_b;
#pragma unroll
        for (int nt = 0; nt < VH / 8; ++nt) {
            o[nt][0] *= al_a;
            o[nt][1] *= al_a;
            o[nt][2] *= al_b;
            o[nt][3] *= al_b;
        }

        // O += FP16(P) . V: the accumulators of key tiles 2kk, 2kk+1 are the A fragment of keys 16kk..16kk+15
#pragma unroll
        for (int kk = 0; kk < KS / 16; ++kk) {
            uint32_t pa[4];
            pa[0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int dp = 0; dp < VH / 16; ++dp) {
                uint32_t b[4];
                ldsm_x4_t(b, sV + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * P3::kVLd + dp * 16 + (lane >> 4) * 8);
                mma16816(o[2 * dp], pa, b[0], b[1]);
                mma16816(o[2 * dp + 1], pa, b[2], b[3]);
            }
        }
    }

    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
#pragma unroll
    for (int nt = 0; nt < VH / 8; ++nt) {
        if (in_a) *(float2*) (o_g + (hT + ra) * VH + nt * 8 + 2 * tg) = make_float2(o[nt][0], o[nt][1]);
        if (in_b) *(float2*) (o_g + (hT + rb) * VH + nt * 8 + 2 * tg) = make_float2(o[nt][2], o[nt][3]);
    }
    if (tg == 0) {
        if (in_a) {
            m_g[hT + ra] = m_a;
            l_g[hT + ra] = l_a;
        }
        if (in_b) {
            m_g[hT + rb] = m_b;
            l_g[hT + rb] = l_b;
        }
    }
#else
    (void) q_nope; (void) q_pe; (void) Kn; (void) V; (void) kpe; (void) T; (void) k0; (void) BK; (void) pos0;
    (void) scale; (void) m_g; (void) l_g; (void) o_g;
#endif
}

// ---- Fast O(N) adaptive expert cache resolver (grid: 1, block: 512) ----
__device__ __forceinline__ bool f_worse(float av, int ai, float bv, int bi) {
    return av < bv || (av == bv && ai < bi);
}

__global__ void __launch_bounds__(512)
    fetch_resolve_fast_kernel(const int* __restrict__ ids, int T, int n_used, hy4::k::FetchLayer fl,
                              hy4::k::FetchScratch fs, int k_gpu, int cache, float decay) {
    __shared__ int ent[hy4::k::kMaxWin * 16];
    __shared__ int cnt[1024];
    __shared__ unsigned char gpu_e[1024];
    __shared__ float sc[1024];
    __shared__ int miss_e[hy4::k::kMaxWin * 16];
    __shared__ float miss_sc[hy4::k::kMaxWin * 16];
    __shared__ float wv[16];
    __shared__ int wi[16];
    __shared__ int n_miss, n_hit, n_lane, n_fetch, n_zc, n_adm, n_stage, s_admit_open;

    const int tid = threadIdx.x;
    const int n_ent = T * n_used;
    const int n_exp = fl.n_exp;
    if (tid == 0) n_miss = n_hit = n_lane = n_fetch = n_zc = n_adm = n_stage = 0;
    for (int i = tid; i < n_ent; i += blockDim.x) ent[i] = ids[i];
    for (int e = tid; e < n_exp; e += blockDim.x) {
        cnt[e] = 0;
        gpu_e[e] = 0;
    }
    __syncthreads();

    if (tid < T) {
        int g = 0, hit = 0, lane = 0;
        for (int j = 0; j < n_used; ++j) {
            const int i = tid * n_used + j;
            const int e = ent[i];
            const bool res = fl.slot[e] >= 0;
            const bool mine = res || k_gpu < 0 || g < k_gpu;
            if (!res && mine) ++g;
            fs.who[i] = mine ? 0 : 1;
            if (mine) gpu_e[e] = 1;
            hit += res;
            lane += !mine;
            atomicAdd(&cnt[e], 1);
        }
        atomicAdd(&n_hit, hit);
        atomicAdd(&n_lane, lane);
    }
    __syncthreads();

    const float dec_pow = cache ? (T == 1 ? decay : powf(decay, (float) T)) : 0.0f;
    for (int e = tid; e < n_exp; e += blockDim.x) {
        const int s = fl.slot[e];
        float v = 0.0f;
        if (cache) {
            v = fl.score[e] * dec_pow + (float) cnt[e];
            fl.score[e] = v;
        }
        sc[e] = v;
        if (gpu_e[e]) {
            if (s >= 0) {
                fs.eptr[e] = (unsigned long long) (fl.vram + (size_t) s * fl.blob);
            } else {
                const int m_idx = atomicAdd(&n_miss, 1);
                miss_e[m_idx] = e;
                miss_sc[m_idx] = v;
            }
        } else {
            fs.eptr[e] = 0ull;
        }
    }
    __syncthreads();

    const int nm = n_miss;
    if (nm == 0) {
        if (tid == 0) {
            *fs.nf = 0u;
            if (fs.stats) {
                atomicAdd(&fs.stats[0], (unsigned long long) n_ent);
                atomicAdd(&fs.stats[1], (unsigned long long) n_hit);
                atomicAdd(&fs.stats[4], (unsigned long long) n_lane);
            }
        }
        return;
    }

    // Sort the tiny miss list (typically 1-4 elements) descending by score on thread 0
    if (tid == 0 && nm > 1) {
        for (int i = 1; i < nm; ++i) {
            const int ke = miss_e[i];
            const float ks = miss_sc[i];
            int j = i - 1;
            while (j >= 0 && (miss_sc[j] < ks || (miss_sc[j] == ks && miss_e[j] > ke))) {
                miss_e[j + 1] = miss_e[j];
                miss_sc[j + 1] = miss_sc[j];
                --j;
            }
            miss_e[j + 1] = ke;
            miss_sc[j + 1] = ks;
        }
    }
    __syncthreads();

    // O(nm * N) parallel warp-min victim selection (nm is typically 1-2!)
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    if (tid == 0) s_admit_open = (cache != 0 && fl.n_res > 0) ? 1 : 0;
    __syncthreads();
    for (int mi = 0; mi < nm; ++mi) {
        int vict = -1;
        float vict_sc = INFINITY;
        const bool ao = (s_admit_open != 0);
        if (ao) {
            float bv = INFINITY;
            int bi = 0x7fffffff;
            for (int e = tid; e < n_exp; e += blockDim.x) {
                if (fl.slot[e] >= 0 && cnt[e] == 0) {
                    const float v = sc[e];
                    if (f_worse(v, e, bv, bi)) {
                        bv = v;
                        bi = e;
                    }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (f_worse(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                wv[w] = bv;
                wi[w] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float best_v = INFINITY;
                int best_i = 0x7fffffff;
                for (int k = 0; k < n_warps; ++k) {
                    if (f_worse(wv[k], wi[k], best_v, best_i)) {
                        best_v = wv[k];
                        best_i = wi[k];
                    }
                }
                wv[0] = best_v;
                wi[0] = best_i;
            }
            __syncthreads();
            if (wi[0] < n_exp) {
                vict = wi[0];
                vict_sc = wv[0];
            }
        }

        if (tid == 0) {
            const int m = miss_e[mi];
            unsigned long long dst = 0ull;
            if (ao && vict >= 0 && miss_sc[mi] > vict_sc) {
                const int sl = fl.slot[vict];
                fl.slot[vict] = -1;
                fl.slot[m] = sl;
                fl.owner[sl] = m;
                dst = (unsigned long long) (fl.vram + (size_t) sl * fl.blob);
                ++n_adm;
            } else {
                s_admit_open = 0;
                if (n_stage < fs.n_stage) {
                    dst = (unsigned long long) (fs.stage + (size_t) n_stage * fl.blob);
                    ++n_stage;
                }
            }
            if (dst != 0ull) {
                const int f = n_fetch++;
                fs.src[f] = fl.hptr[m];
                fs.dst[f] = dst;
                fs.eptr[m] = dst;
            } else {
                fs.eptr[m] = fl.hptr[m];
                ++n_zc;
            }
        }
        if (tid == 0 && ao && wi[0] >= n_exp) s_admit_open = 0;
        __syncthreads();
    }

    if (tid == 0) {
        *fs.nf = (unsigned) n_fetch;
        if (fs.stats) {
            atomicAdd(&fs.stats[0], (unsigned long long) n_ent);
            atomicAdd(&fs.stats[1], (unsigned long long) n_hit);
            atomicAdd(&fs.stats[2], (unsigned long long) n_fetch);
            atomicAdd(&fs.stats[3], (unsigned long long) n_zc);
            atomicAdd(&fs.stats[4], (unsigned long long) n_lane);
            atomicAdd(&fs.stats[5], (unsigned long long) n_adm);
        }
    }
}

// ---- --sparse-fetch: the misses of a host-sparse layer split by rows between the fetch and the lane ----
__global__ void __launch_bounds__(512)
    fetch_resolve_rows_kernel(const int* __restrict__ ids, int T, int n_used, hy4::k::FetchLayer fl,
                              hy4::k::FetchScratch fs, ling::sfetch::KTable kt) {
    __shared__ int ent[hy4::k::kMaxWin * 16];
    __shared__ int cnt[1024];
    __shared__ unsigned char mine[1024];
    __shared__ int miss_e[hy4::k::kMaxWin * 16];
    __shared__ int n_miss, n_hit, n_lane, n_fetch, n_zc, n_kept;

    const int tid = threadIdx.x;
    const int n_ent = T * n_used;
    const int n_exp = fl.n_exp;
    if (tid == 0) n_miss = n_hit = n_lane = n_fetch = n_zc = n_kept = 0;
    for (int i = tid; i < n_ent; i += blockDim.x) ent[i] = ids[i];
    for (int e = tid; e < n_exp; e += blockDim.x) {
        cnt[e] = 0;
        mine[e] = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_ent; i += blockDim.x) {
        const int e = ent[i];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    for (int e = tid; e < n_exp; e += blockDim.x) {
        unsigned long long p = 0ull;
        if (cnt[e] > 0) {
            const int s = fl.slot[e];
            if (s >= 0) {
                mine[e] = 1;
                p = (unsigned long long) (fl.vram + (size_t) s * fl.blob);
            } else {
                const int m = atomicAdd(&n_miss, 1);
                if (m < hy4::k::kMaxWin * 16) miss_e[m] = e;
            }
        }
        fs.eptr[e] = p;   // (a miss's pointer: thread 0 below, after this loop)
    }
    __syncthreads();
    if (tid == 0) {
        const int nm = min(n_miss, hy4::k::kMaxWin * 16);
        // rows descending, the lower id on a tie (ling::sfetch::select_rows) - a handful of entries: insertion sort
        for (int i = 1; i < nm; ++i) {
            const int ke = miss_e[i], kc = cnt[ke];
            int j = i - 1;
            while (j >= 0 && (cnt[miss_e[j]] < kc || (cnt[miss_e[j]] == kc && miss_e[j] > ke))) {
                miss_e[j + 1] = miss_e[j];
                --j;
            }
            miss_e[j + 1] = ke;
        }
        const int k = min((int) kt.k[min(nm, ling::sfetch::kMaxMiss)], nm);
        for (int m = 0; m < k; ++m) {
            const int e = miss_e[m];
            mine[e] = 1;
            if (n_fetch < fs.n_stage) {
                const unsigned long long dst = (unsigned long long) (fs.stage + (size_t) n_fetch * fl.blob);
                fs.src[n_fetch] = fl.hptr[e];
                fs.dst[n_fetch] = dst;
                fs.eptr[e] = dst;
                ++n_fetch;
            } else {
                fs.eptr[e] = fl.hptr[e];
                ++n_zc;
            }
        }
        n_kept = nm - k;
    }
    __syncthreads();
    int hit = 0, lane = 0;
    for (int i = tid; i < n_ent; i += blockDim.x) {
        const int e = ent[i];
        const bool ok = e >= 0 && e < n_exp;
        const bool gpu = ok && mine[e];
        fs.who[i] = gpu ? 0 : 1;
        hit += (ok && fl.slot[e] >= 0) ? 1 : 0;
        lane += gpu ? 0 : 1;
    }
    if (hit) atomicAdd(&n_hit, hit);
    if (lane) atomicAdd(&n_lane, lane);
    __syncthreads();
    if (tid == 0) {
        *fs.nf = (unsigned) n_fetch;
        if (fs.stats) {
            atomicAdd(&fs.stats[0], (unsigned long long) n_ent);
            atomicAdd(&fs.stats[1], (unsigned long long) n_hit);
            atomicAdd(&fs.stats[2], (unsigned long long) n_fetch);
            atomicAdd(&fs.stats[3], (unsigned long long) n_zc);
            atomicAdd(&fs.stats[4], (unsigned long long) n_lane);
            atomicAdd(&fs.stats[6], (unsigned long long) n_kept);
            atomicAdd(&fs.stats[7], (unsigned long long) (n_fetch + n_zc));
        }
    }
}

// ---- Fast 2-stage parallel argmax (stage 1: 128 blocks x 256, stage 2: 1 block x 128) ----
__global__ void __launch_bounds__(256)
    argmax_stage1_kernel(const float* __restrict__ x, int n, float* __restrict__ pval, int* __restrict__ pidx) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = x[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    warp_best(bv, bi);
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float best_v = sv[0];
        int best_i = si[0];
        for (int w = 1; w < 8; ++w) {
            if (r_better(sv[w], si[w], best_v, best_i)) {
                best_v = sv[w];
                best_i = si[w];
            }
        }
        pval[blockIdx.x] = best_v;
        pidx[blockIdx.x] = best_i;
    }
}

__global__ void __launch_bounds__(128)
    argmax_stage2_kernel(const float* __restrict__ pval, const int* __restrict__ pidx, int m, int* __restrict__ out) {
    __shared__ float sv[4];
    __shared__ int si[4];
    const int tid = threadIdx.x;
    float bv = tid < m ? pval[tid] : -INFINITY;
    int bi = tid < m ? pidx[tid] : 0x7fffffff;
    warp_best(bv, bi);
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float best_v = sv[0];
        int best_i = si[0];
        for (int w = 1; w < 4; ++w) {
            if (r_better(sv[w], si[w], best_v, best_i)) {
                best_v = sv[w];
                best_i = si[w];
            }
        }
        *out = best_i;
    }
}

// ---- Fused add / add2 + RMSNorm + Q8_0 quantization (T >= 1, E <= 4096) ----
template <int NADD>
__global__ void __launch_bounds__(512)
    add_rmsnorm_q8_kernel(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b,
                          const float* __restrict__ w, int E, float eps, float* __restrict__ cur_out,
                          int8_t* __restrict__ xq, float* __restrict__ xd) {
    __shared__ float s_sum[16];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* xr = x + (size_t) t * E;
    const float* ar = a + (size_t) t * E;
    const float* br = (NADD == 2) ? (b + (size_t) t * E) : nullptr;
    float* cr = cur_out != nullptr ? (cur_out + (size_t) t * E) : nullptr;
    int8_t* qr = xq + (size_t) t * E;
    float* dr = xd + (size_t) t * (E / 32);

    float xv[8], wv[8];
    float ss = 0.0f;
    const int n_iter = (E + 511) >> 9;
    for (int j = 0; j < n_iter; ++j) {
        const int i = tid + j * 512;
        if (i < E) {
            float v = xr[i] + ar[i];
            if constexpr (NADD == 2) v += br[i];
            xr[i] = v;
            xv[j] = v;
            wv[j] = w[i];
            ss += v * v;
        }
    }
    ss = warp_sum_f(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid < 16) {
        float v = s_sum[tid];
        for (int o = 8; o > 0; o >>= 1) v += lanes16_xor_f(v, o);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float) E + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    for (int j = 0; j < n_iter; ++j) {
        const int i = tid + j * 512;
        if (i < E) {
            const float o = xv[j] * inv * wv[j];
            if (cr != nullptr) cr[i] = o;
            const float am = warp_max_f(fabsf(o));
            const float sc = am / 127.0f;
            qr[i] = (int8_t) (am > 0.0f ? __float2int_rn(o / sc) : 0);
            if (lane == 0) dr[i >> 5] = sc;
        }
    }
}

__global__ void __launch_bounds__(32)
    pack_route_cpu_kernel(const int* __restrict__ ids, const float* __restrict__ w, const int* __restrict__ who,
                          int n_used, RoutePack* __restrict__ dst) {
    const int i = threadIdx.x;
    if (i < n_used) {
        dst->ids[i] = ids[i];
        dst->w[i] = w[i];
        dst->who[i] = who[i];
    }
}

// ---- Portable Vectorized Register-Accumulated WMMA Split-K MLA Decode (H=32, KL=512, R=64) ----
constexpr int kMlaMaxSplits1 = 128;
constexpr int kMlaMaxSplitsM = 64;
static_assert(kMlaMaxSplits1 == ling::mla::kMaxSplits1 && kMlaMaxSplitsM == ling::mla::kMaxSplitsM,
              "ling_mla_plan.hpp's caps are the part buffer's");
constexpr int kMlaK = 576;
constexpr int kMlaLora = 512;
constexpr int kMlaPart = kMlaLora + 4;

template <int TILE>
constexpr size_t mla_wmma_smem_bytes() {
    return (size_t) 32 * kMlaK * 2 + (size_t) TILE * kMlaK * 2 + (size_t) 8 * 256 * 4 + (size_t) 32 * TILE * 2 + 512;
}

__device__ __forceinline__ int mla_num_splits(int n, int tile, int s_max) {
    const int n_tiles = (n + tile - 1) / tile;
    return min(s_max, max(1, (n_tiles + 1) >> 1));
}

template <int LQ8, int TILE>
__global__ void __launch_bounds__(256, 1)
    mla_dec_wmma_kernel(const float* __restrict__ q_abs, const float* __restrict__ q, int q_stride, int q_pe_off,
                        const void* __restrict__ lat, const uint16_t* __restrict__ k_pe, int n_sel_cap,
                        const int* __restrict__ n_sel_dev, int n_skip, int T, float scale, int s_max,
                        float* __restrict__ part) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char smem[];
    __half* sQ = (__half*) smem;                                                   // [32][576]
    __half* sL = sQ + 32 * kMlaK;                                                  // [TILE][576]
    float* sTmp = (float*) (sL + TILE * kMlaK);                                    // [8][256]
    __half* sP = (__half*) (sTmp + 8 * 256);                                       // [32][TILE]
    float* sM = (float*) (sP + 32 * TILE);                                         // [32]
    float* sSum = sM + 32;                                                         // [32]
    float* sAlpha = sSum + 32;                                                     // [32]

    const int b = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int hg = w >> 2;   // 0: heads 0..15, 1: heads 16..31
    const int ks = w & 3;    // 0..3

    const int n_base = n_sel_dev != nullptr ? min(n_sel_cap, *n_sel_dev) : n_sel_cap;
    const int n = n_base - (T - 1 - tok) - n_skip;
    if (n <= 0) return;
    const int S = mla_num_splits(n, TILE, s_max);
    if (b >= S) return;

    const int n_tiles = (n + TILE - 1) / TILE;
    const int t0 = (int) (((int64_t) b * n_tiles) / S);
    const int t1 = (int) (((int64_t) (b + 1) * n_tiles) / S);

    // Load all 32 heads of query token `tok` into sQ[32][576] (FP16) using warp-coalesced rows
    const float* qa_tok = q_abs + (size_t) tok * 32 * kMlaLora;
    const float* qp_tok = q + (size_t) tok * 32 * q_stride + q_pe_off;
    for (int h = w; h < 32; h += 8) {
        __half* dst = sQ + (size_t) h * kMlaK;
        const float* qa_h = qa_tok + (size_t) h * kMlaLora;
        const float* qp_h = qp_tok + (size_t) h * q_stride;
        for (int d = lane * 2; d < kMlaLora; d += 64) {
            *((__half2*) (dst + d)) = __floats2half2_rn(qa_h[d], qa_h[d + 1]);
        }
        *((__half2*) (dst + kMlaLora + lane * 2)) = __floats2half2_rn(qp_h[lane * 2], qp_h[lane * 2 + 1]);
    }
    // Portable WMMA row-index discovery (exact on sm_70..sm_120 without arch-specific lane assumptions!)
    sTmp[tid] = (float) (tid >> 4);
    if (tid < 32) {
        sM[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rfrag;
    wmma::load_matrix_sync(rfrag, sTmp, 16, wmma::mem_row_major);
    int my_row[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) my_row[e] = (int) (rfrag.x[e] + 0.5f);
    __syncthreads();

    // Register-resident WMMA accumulators for O[hg*16..+15, ks*128..+127] — zero smem roundtrips in tile loop!
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wmma::fill_fragment(o_acc[j], 0.0f);

    const size_t rec_bytes = (size_t) kMlaLora + (size_t) (kMlaLora / 32) * 2;  // 544 B (16B aligned)

    for (int tile = t0; tile < t1; ++tile) {
        const int k_base = tile * TILE;

        // Vectorized 16-byte coalesced load of TILE KV rows into sL[TILE][576] (FP16)
        for (int c = w; c < TILE; c += 8) {
            __half* dst = sL + (size_t) c * kMlaK;
            const int pos = k_base + c;
            if (pos < n) {
                if constexpr (LQ8 == 0) {
                    const uint4* src_lat = (const uint4*) ((const __half*) lat + (size_t) pos * kMlaLora);
                    uint4* dst_lat = (uint4*) dst;
                    dst_lat[lane] = src_lat[lane];
                    dst_lat[lane + 32] = src_lat[lane + 32];
                } else {
                    const uint8_t* rec = (const uint8_t*) lat + (size_t) pos * rec_bytes;
                    const uint4 qv = ((const uint4*) rec)[lane];
                    const float sc = __half2float(((const __half*) (rec + kMlaLora))[lane >> 1]);
                    uint4 out0, out1;
                    __half2* p0 = (__half2*) &out0;
                    __half2* p1 = (__half2*) &out1;
                    auto up = [&](uint32_t wd, __half2& h01, __half2& h23) {
                        h01 = __floats2half2_rn((float) (int8_t) (wd & 0xffu) * sc,
                                                (float) (int8_t) ((wd >> 8) & 0xffu) * sc);
                        h23 = __floats2half2_rn((float) (int8_t) ((wd >> 16) & 0xffu) * sc,
                                                (float) (int8_t) ((wd >> 24) & 0xffu) * sc);
                    };
                    up(qv.x, p0[0], p0[1]);
                    up(qv.y, p0[2], p0[3]);
                    up(qv.z, p1[0], p1[1]);
                    up(qv.w, p1[2], p1[3]);
                    uint4* dst_lat = (uint4*) dst;
                    dst_lat[lane * 2] = out0;
                    dst_lat[lane * 2 + 1] = out1;
                }
                if (lane < 8) {
                    ((uint4*) (dst + kMlaLora))[lane] = ((const uint4*) (k_pe + (size_t) pos * 64))[lane];
                }
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* dst_lat = (uint4*) dst;
                dst_lat[lane] = z;
                dst_lat[lane + 32] = z;
                if (lane < 8) ((uint4*) (dst + kMlaLora))[lane] = z;
            }
        }
        __syncthreads();

        // Phase A: Score GEMM S[32, TILE] = sQ[32, 576] @ sL[TILE, 576]^T
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        if constexpr (TILE == 32) {
            const int cg = (w >> 1) & 1;
            const int kh = w & 1;
            const int k_start = kh * 18;
            const __half* sQ_row = sQ + (size_t) (hg * 16) * kMlaK;
            const __half* sL_row = sL + (size_t) (cg * 16) * kMlaK;
#pragma unroll
            for (int ki = 0; ki < 18; ++ki) {
                const int k_off = (k_start + ki) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sQ_row + k_off, kMlaK);
                wmma::load_matrix_sync(kb, sL_row + k_off, kMlaK);
                wmma::mma_sync(s_acc, qa, kb, s_acc);
            }
        } else {
            const int k_start = ks * 9;
            const __half* sQ_row = sQ + (size_t) (hg * 16) * kMlaK;
#pragma unroll
            for (int ki = 0; ki < 9; ++ki) {
                const int k_off = (k_start + ki) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sQ_row + k_off, kMlaK);
                wmma::load_matrix_sync(kb, sL + k_off, kMlaK);
                wmma::mma_sync(s_acc, qa, kb, s_acc);
            }
        }
        wmma::store_matrix_sync(sTmp + w * 256, s_acc, 16, wmma::mem_row_major);
        __syncthreads();

        // Phase B: 8-warp parallel online softmax (8 consecutive lanes per head -> 32 heads across 256 threads)
        {
            const int h = tid >> 3;
            const int lh = tid & 7;
            const int h_g = h >> 4;
            const int h_l = h & 15;
            constexpr int C_PER = TILE / 8;  // 4 for TILE=32, 2 for TILE=16
            float sc_loc[C_PER];
            float m_loc = -INFINITY;
#pragma unroll
            for (int u = 0; u < C_PER; ++u) {
                const int c = lh * C_PER + u;
                if (k_base + c < n) {
                    float sum_v;
                    if constexpr (TILE == 32) {
                        const int cg = c >> 4;
                        const int idx = h_l * 16 + (c & 15);
                        sum_v = sTmp[(h_g * 4 + cg * 2 + 0) * 256 + idx] +
                                sTmp[(h_g * 4 + cg * 2 + 1) * 256 + idx];
                    } else {
                        const int idx = h_l * 16 + c;
                        sum_v = sTmp[(h_g * 4 + 0) * 256 + idx] + sTmp[(h_g * 4 + 1) * 256 + idx] +
                                sTmp[(h_g * 4 + 2) * 256 + idx] + sTmp[(h_g * 4 + 3) * 256 + idx];
                    }
                    const float sv = sum_v * scale;
                    sc_loc[u] = sv;
                    m_loc = fmaxf(m_loc, sv);
                } else {
                    sc_loc[u] = -INFINITY;
                }
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, o));
            const float m_old = sM[h];
            const float m_new = fmaxf(m_old, m_loc);
            const float al = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float l_loc = 0.0f;
#pragma unroll
            for (int u = 0; u < C_PER; ++u) {
                const int c = lh * C_PER + u;
                const float p = (k_base + c < n) ? expf(sc_loc[u] - m_new) : 0.0f;
                sP[h * TILE + c] = __float2half_rn(p);
                l_loc += p;
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) l_loc += __shfl_xor_sync(0xffffffffu, l_loc, o);
            if (lh == 0) {
                sM[h] = m_new;
                sSum[h] = sSum[h] * al + l_loc;
                sAlpha[h] = al;
            }
        }
        __syncthreads();

        // Phase C: Value GEMM O[32, 512] = alpha * O + sP[32, TILE] @ sL[TILE, 512] (pure register accumulation!)
        float al_e[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) al_e[e] = sAlpha[hg * 16 + my_row[e]];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) o_acc[j].x[e] *= al_e[e];

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa0;
        wmma::load_matrix_sync(pa0, sP + (hg * 16) * TILE, TILE);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa1;
        if constexpr (TILE == 32) {
            wmma::load_matrix_sync(pa1, sP + (hg * 16) * TILE + 16, TILE);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col_base = (ks * 8 + j) * 16;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0;
            wmma::load_matrix_sync(vb0, sL + col_base, kMlaK);
            wmma::mma_sync(o_acc[j], pa0, vb0, o_acc[j]);
            if constexpr (TILE == 32) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb1;
                wmma::load_matrix_sync(vb1, sL + 16 * kMlaK + col_base, kMlaK);
                wmma::mma_sync(o_acc[j], pa1, vb1, o_acc[j]);
            }
        }
        __syncthreads();
    }

    // Store final accumulated O once per split to part[tok][b][h][0..513]
    float* p_tok = part + (size_t) tok * (size_t) s_max * 32 * kMlaPart;
    const int o_row = lane >> 1;
    const int o_col = (lane & 1) << 3;
    const int h_out = hg * 16 + o_row;
    float* dst_row = p_tok + ((size_t) b * 32 + h_out) * kMlaPart;
    float* wt = sTmp + w * 256;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        wmma::store_matrix_sync(wt, o_acc[j], 16, wmma::mem_row_major);
        __syncwarp();
        const float4* src4 = (const float4*) (wt + o_row * 16 + o_col);
        float4* dst4 = (float4*) (dst_row + (ks * 8 + j) * 16 + o_col);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
    }
    if (ks == 0 && (lane & 1) == 0) {
        dst_row[kMlaLora] = sM[h_out];
        dst_row[kMlaLora + 1] = sSum[h_out];
    }
#else
    (void) q_abs; (void) q; (void) q_stride; (void) q_pe_off; (void) lat; (void) k_pe;
    (void) n_sel_cap; (void) n_sel_dev; (void) n_skip; (void) T; (void) scale; (void) s_max; (void) part;
#endif
}

// ---- Head-group MLA decode: the kernel above, one block per 16 heads ----
// Every head is computed exactly as in mla_dec_wmma_kernel: the same splits and tiles, the same k ranges per warp,
// the same order of the partial sums and the same online softmax, so the partials (and the context) are the same
// bits. What changes is only where the work runs: a block takes one group of 16 heads (blockIdx.z) with the 4 warps
// that group had, so a long cache is read by twice as many blocks; and the shared rows are padded to 584 halves, so
// the WMMA fragment loads (row stride 1152 B, a multiple of 128 B) no longer all hit the same banks.
constexpr int kMlaKs = kMlaK + 8;

template <int TILE>
constexpr size_t mla_hg_smem_bytes() {
    return (size_t) 16 * kMlaKs * 2 + (size_t) TILE * kMlaKs * 2 + (size_t) 4 * 256 * 4 + (size_t) 16 * TILE * 2 + 256;
}

template <int LQ8, int TILE, int NCH>
__global__ void __launch_bounds__(128)
    mla_dec_wmma_hg_kernel(const float* __restrict__ q_abs, const float* __restrict__ q, int q_stride, int q_pe_off,
                           const void* __restrict__ lat, const uint16_t* __restrict__ k_pe, int n_sel_cap,
                           const int* __restrict__ n_sel_dev, int n_skip, int T, float scale, int s_max,
                        float* __restrict__ part) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char smem[];
    __half* sQ = (__half*) smem;                                                   // [16][584]
    __half* sL = sQ + 16 * kMlaKs;                                                 // [TILE][584]
    float* sTmp = (float*) (sL + TILE * kMlaKs);                                   // [4][256]
    __half* sP = (__half*) (sTmp + 4 * 256);                                       // [16][TILE]
    float* sM = (float*) (sP + 16 * TILE);                                         // [16]
    float* sSum = sM + 16;                                                         // [16]
    float* sAlpha = sSum + 16;                                                     // [16]

    const int b = blockIdx.x;
    const int tok = blockIdx.y;
    const int hg = (int) blockIdx.z & 1;    // heads hg*16 .. hg*16+15
    const int ch = (int) blockIdx.z >> 1;   // NCH = 2: this block's half of the 512 context columns
    constexpr int NJ = 8 / NCH;
    const int tid = threadIdx.x;
    const int w = tid >> 5;      // the warp's place in its head group: (cg, kh) for TILE 32, ks for TILE 16
    const int lane = tid & 31;
    const int ks = w;

    const int n_base = n_sel_dev != nullptr ? min(n_sel_cap, *n_sel_dev) : n_sel_cap;
    const int n = n_base - (T - 1 - tok) - n_skip;
    if (n <= 0) return;
    const int S = mla_num_splits(n, TILE, s_max);
    if (b >= S) return;

    const int n_tiles = (n + TILE - 1) / TILE;
    const int t0 = (int) (((int64_t) b * n_tiles) / S);
    const int t1 = (int) (((int64_t) (b + 1) * n_tiles) / S);

    const float* qa_tok = q_abs + (size_t) tok * 32 * kMlaLora;
    const float* qp_tok = q + (size_t) tok * 32 * q_stride + q_pe_off;
    for (int hl = w; hl < 16; hl += 4) {
        const int h = hg * 16 + hl;
        __half* dst = sQ + (size_t) hl * kMlaKs;
        const float* qa_h = qa_tok + (size_t) h * kMlaLora;
        const float* qp_h = qp_tok + (size_t) h * q_stride;
        for (int d = lane * 2; d < kMlaLora; d += 64) {
            *((__half2*) (dst + d)) = __floats2half2_rn(qa_h[d], qa_h[d + 1]);
        }
        *((__half2*) (dst + kMlaLora + lane * 2)) = __floats2half2_rn(qp_h[lane * 2], qp_h[lane * 2 + 1]);
    }
    sTmp[tid] = (float) (tid >> 4);
    sTmp[tid + 128] = (float) ((tid + 128) >> 4);
    if (tid < 16) {
        sM[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rfrag;
    wmma::load_matrix_sync(rfrag, sTmp, 16, wmma::mem_row_major);
    int my_row[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) my_row[e] = (int) (rfrag.x[e] + 0.5f);
    __syncthreads();

    // Column block cb (16 wide) of O: the 8-warp kernel's warp ks holds cb = ks * 8 + j; with NCH = 2 a block holds
    // half the blocks and its warp w the 4 of cb = ch * 16 + w * 4 + j (each block is computed the same way)
    auto col_block = [&](int j) { return NCH == 1 ? ks * 8 + j : ch * 16 + w * 4 + j; };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) wmma::fill_fragment(o_acc[j], 0.0f);

    const size_t rec_bytes = (size_t) kMlaLora + (size_t) (kMlaLora / 32) * 2;

    // The next tile's rows are read into registers while this tile is computed (rows c = w, w + 4, ...: the same
    // values reach shared memory as in a direct copy, INT8 records unpacked the same way)
    constexpr int RPW = TILE / 4;
    uint4 r_lat[RPW][2];
    uint4 r_pe[RPW];
    float r_sc[RPW];
    auto fetch = [&](int k_base) {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int pos = k_base + w + 4 * i;
            const uint4 z = make_uint4(0, 0, 0, 0);
            r_lat[i][0] = z;
            r_lat[i][1] = z;
            r_pe[i] = z;
            r_sc[i] = 0.0f;
            if (pos < n) {
                if constexpr (LQ8 == 0) {
                    const uint4* src_lat = (const uint4*) ((const __half*) lat + (size_t) pos * kMlaLora);
                    r_lat[i][0] = src_lat[lane];
                    r_lat[i][1] = src_lat[lane + 32];
                } else {
                    const uint8_t* rec = (const uint8_t*) lat + (size_t) pos * rec_bytes;
                    r_lat[i][0] = ((const uint4*) rec)[lane];
                    r_sc[i] = __half2float(((const __half*) (rec + kMlaLora))[lane >> 1]);
                }
                if (lane < 8) r_pe[i] = ((const uint4*) (k_pe + (size_t) pos * 64))[lane];
            }
        }
    };
    auto stash = [&](int k_base) {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = w + 4 * i;
            __half* dst = sL + (size_t) c * kMlaKs;
            uint4* dst_lat = (uint4*) dst;
            if (LQ8 == 0 || k_base + c >= n) {
                dst_lat[lane] = r_lat[i][0];
                dst_lat[lane + 32] = r_lat[i][1];
            } else {
                const uint4 qv = r_lat[i][0];
                const float sc = r_sc[i];
                uint4 out0, out1;
                __half2* p0 = (__half2*) &out0;
                __half2* p1 = (__half2*) &out1;
                auto up = [&](uint32_t wd, __half2& h01, __half2& h23) {
                    h01 = __floats2half2_rn((float) (int8_t) (wd & 0xffu) * sc,
                                            (float) (int8_t) ((wd >> 8) & 0xffu) * sc);
                    h23 = __floats2half2_rn((float) (int8_t) ((wd >> 16) & 0xffu) * sc,
                                            (float) (int8_t) ((wd >> 24) & 0xffu) * sc);
                };
                up(qv.x, p0[0], p0[1]);
                up(qv.y, p0[2], p0[3]);
                up(qv.z, p1[0], p1[1]);
                up(qv.w, p1[2], p1[3]);
                dst_lat[lane * 2] = out0;
                dst_lat[lane * 2 + 1] = out1;
            }
            if (lane < 8) ((uint4*) (dst + kMlaLora))[lane] = r_pe[i];
        }
    };
    if (t0 < t1) fetch(t0 * TILE);

    for (int tile = t0; tile < t1; ++tile) {
        const int k_base = tile * TILE;
        stash(k_base);
        __syncthreads();
        if (tile + 1 < t1) fetch(k_base + TILE);

        // Phase A: S[16, TILE] = sQ[16, 576] @ sL[TILE, 576]^T, split over k as in the 8-warp kernel
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        if constexpr (TILE == 32) {
            const int cg = (w >> 1) & 1;
            const int kh = w & 1;
            const int k_start = kh * 18;
            const __half* sL_row = sL + (size_t) (cg * 16) * kMlaKs;
#pragma unroll
            for (int ki = 0; ki < 18; ++ki) {
                const int k_off = (k_start + ki) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sQ + k_off, kMlaKs);
                wmma::load_matrix_sync(kb, sL_row + k_off, kMlaKs);
                wmma::mma_sync(s_acc, qa, kb, s_acc);
            }
        } else {
            const int k_start = ks * 9;
#pragma unroll
            for (int ki = 0; ki < 9; ++ki) {
                const int k_off = (k_start + ki) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, sQ + k_off, kMlaKs);
                wmma::load_matrix_sync(kb, sL + k_off, kMlaKs);
                wmma::mma_sync(s_acc, qa, kb, s_acc);
            }
        }
        wmma::store_matrix_sync(sTmp + w * 256, s_acc, 16, wmma::mem_row_major);
        __syncthreads();

        // Phase B: online softmax, 8 lanes a head (the same lanes and order as the 8-warp kernel's heads)
        {
            const int h_l = tid >> 3;
            const int lh = tid & 7;
            constexpr int C_PER = TILE / 8;
            float sc_loc[C_PER];
            float m_loc = -INFINITY;
#pragma unroll
            for (int u = 0; u < C_PER; ++u) {
                const int c = lh * C_PER + u;
                if (k_base + c < n) {
                    float sum_v;
                    if constexpr (TILE == 32) {
                        const int cg = c >> 4;
                        const int idx = h_l * 16 + (c & 15);
                        sum_v = sTmp[(cg * 2 + 0) * 256 + idx] + sTmp[(cg * 2 + 1) * 256 + idx];
                    } else {
                        const int idx = h_l * 16 + c;
                        sum_v = sTmp[0 * 256 + idx] + sTmp[1 * 256 + idx] + sTmp[2 * 256 + idx] +
                                sTmp[3 * 256 + idx];
                    }
                    const float sv = sum_v * scale;
                    sc_loc[u] = sv;
                    m_loc = fmaxf(m_loc, sv);
                } else {
                    sc_loc[u] = -INFINITY;
                }
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, o));
            const float m_old = sM[h_l];
            const float m_new = fmaxf(m_old, m_loc);
            const float al = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float l_loc = 0.0f;
#pragma unroll
            for (int u = 0; u < C_PER; ++u) {
                const int c = lh * C_PER + u;
                const float p = (k_base + c < n) ? expf(sc_loc[u] - m_new) : 0.0f;
                sP[h_l * TILE + c] = __float2half_rn(p);
                l_loc += p;
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) l_loc += __shfl_xor_sync(0xffffffffu, l_loc, o);
            if (lh == 0) {
                sM[h_l] = m_new;
                sSum[h_l] = sSum[h_l] * al + l_loc;
                sAlpha[h_l] = al;
            }
        }
        __syncthreads();

        // Phase C: O[16, 512] = alpha * O + sP[16, TILE] @ sL[TILE, 512]
        float al_e[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) al_e[e] = sAlpha[my_row[e]];
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) o_acc[j].x[e] *= al_e[e];

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa0;
        wmma::load_matrix_sync(pa0, sP, TILE);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa1;
        if constexpr (TILE == 32) {
            wmma::load_matrix_sync(pa1, sP + 16, TILE);
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int col_base = col_block(j) * 16;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0;
            wmma::load_matrix_sync(vb0, sL + col_base, kMlaKs);
            wmma::mma_sync(o_acc[j], pa0, vb0, o_acc[j]);
            if constexpr (TILE == 32) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb1;
                wmma::load_matrix_sync(vb1, sL + 16 * kMlaKs + col_base, kMlaKs);
                wmma::mma_sync(o_acc[j], pa1, vb1, o_acc[j]);
            }
        }
        __syncthreads();
    }

    float* p_tok = part + (size_t) tok * (size_t) s_max * 32 * kMlaPart;
    const int o_row = lane >> 1;
    const int o_col = (lane & 1) << 3;
    const int h_out = hg * 16 + o_row;
    float* dst_row = p_tok + ((size_t) b * 32 + h_out) * kMlaPart;
    float* wt = sTmp + w * 256;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        wmma::store_matrix_sync(wt, o_acc[j], 16, wmma::mem_row_major);
        __syncwarp();
        const float4* src4 = (const float4*) (wt + o_row * 16 + o_col);
        float4* dst4 = (float4*) (dst_row + col_block(j) * 16 + o_col);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
    }
    if (ks == 0 && ch == 0 && (lane & 1) == 0) {
        dst_row[kMlaLora] = sM[o_row];
        dst_row[kMlaLora + 1] = sSum[o_row];
    }
#else
    (void) q_abs; (void) q; (void) q_stride; (void) q_pe_off; (void) lat; (void) k_pe;
    (void) n_sel_cap; (void) n_sel_dev; (void) n_skip; (void) T; (void) scale; (void) s_max; (void) part;
#endif
}

// ---- One-pass MLA decode (LING_MLA_DEC=2): a block per (split, row) for all 32 heads ----
// The head-group kernel reads and unpacks every cache tile once per head group and row (6x for a window of 3),
// keeps 4 warps on an SM (61 KB of shared memory) and moves S and P through shared memory between 4 barriers a
// tile.  This kernel (after FlashAttention-2's sm80 decode and FlashMLA's "one KV tile, all heads" idea: the latent
// row is K and V at once) holds the 32 heads' queries in registers, split over the 576 dims by 4 warps
// (9 k-steps x 2 m16 tiles each), so a tile of 32 cache rows is unpacked into shared memory once per block and used
// by all heads for QK^T and P.V; 8 warps share an SM (98 KB of shared memory: two FP16 tiles, the 4 partial score
// sums, P).  The next tile streams in while this one is computed (FP16 cache: cp.async; INT8 cache: registers,
// unpacked behind the P.V GEMM).  The arithmetic is the default's: FP16 operands (the query rounded as there, INT8
// entries unpacked as there), FP32 accumulation (mma.m16n8k16 f32), the score's 576 dims summed in 4 partials of
// 144 in order (as TILE 16 does), the same online softmax (expf, P rounded to FP16, the sum of the unrounded p) and
// the same partials and LSE combine - only the cut of the sums differs (tile 32, other splits), i.e. rounding.
constexpr int kI2Bk = 32;         // cache rows per tile
constexpr int kI2Ks = kMlaK + 8;  // halves per shared tile row (1168 B: ldmatrix rows on distinct banks)
constexpr int kI2Ss = 40;         // floats per partial-score row
constexpr int kI2Ps = 40;         // halves per P row

constexpr size_t mla_i2_smem_bytes() {
    return (size_t) 2 * kI2Bk * kI2Ks * 2 + (size_t) 4 * 32 * kI2Ss * 4 + (size_t) 32 * kI2Ps * 2 + (size_t) 3 * 32 * 4;
}

#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ void i2_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void i2_ldsm_x4(uint32_t* r, const void* p) {
#if __CUDA_ARCH__ >= 800
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void) r; (void) p;
#endif
}

__device__ __forceinline__ void i2_ldsm_x4_t(uint32_t* r, const void* p) {
#if __CUDA_ARCH__ >= 800
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void) r; (void) p;
#endif
}

__device__ __forceinline__ void i2_cp16(void* dst, const void* src, bool pred) {
#if __CUDA_ARCH__ >= 800
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    const int n = pred ? 16 : 0;   // 0: the 16 bytes are zero-filled, nothing read
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
#else
    (void) dst; (void) src; (void) pred;
#endif
}

__device__ __forceinline__ void i2_cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void i2_cp_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ uint32_t i2_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*) &h;
}

// INT8 record unpacking, the same values the default kernels store: (float) int8 * (float) scale, rounded to FP16
__device__ __forceinline__ uint4 i2_unpack8(uint32_t lo, uint32_t hi, float sc) {
    uint4 o;
    o.x = i2_h2((float) (int8_t) (lo & 0xffu) * sc, (float) (int8_t) ((lo >> 8) & 0xffu) * sc);
    o.y = i2_h2((float) (int8_t) ((lo >> 16) & 0xffu) * sc, (float) (int8_t) ((lo >> 24) & 0xffu) * sc);
    o.z = i2_h2((float) (int8_t) (hi & 0xffu) * sc, (float) (int8_t) ((hi >> 8) & 0xffu) * sc);
    o.w = i2_h2((float) (int8_t) ((hi >> 16) & 0xffu) * sc, (float) (int8_t) ((hi >> 24) & 0xffu) * sc);
    return o;
}

// INT8 record unpacking without conversion instructions (LING_MLA_DEC_UNPACK=2, kernel 2 instantiated with LQ8 = 2;
// from I3): i2_unpack8 spends 4 I2F (int -> float, a quarter-rate pipe on sm_86), 4 FMUL and 2 F2FP per 4 entries -
// 64 I2F a thread and tile.  Here a byte b (int8 x) is flipped to x + 128 and placed as the low mantissa byte of FP16
// 1024 (PRMT: 0x64, b), so the half is 1024 + x + 128 exactly; minus 1152 (HSUB2) gives x exactly (|x| <= 128); times
// the FP16 scale (HMUL2, round to nearest even).  Both ways round the exact product x * scale (8 x 11 bits: exact in
// FP32) once to FP16 - the same bits as i2_unpack8 (subnormal halves included: mul.rn.f16x2 keeps them).
// sc2: the scale in both halves.
__device__ __forceinline__ uint32_t i2_hsub2(uint32_t a, uint32_t b) {
    uint32_t r = 0;
#if __CUDA_ARCH__ >= 800
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
#else
    (void) a; (void) b;
#endif
    return r;
}
__device__ __forceinline__ uint32_t i2_hmul2(uint32_t a, uint32_t b) {
    uint32_t r = 0;
#if __CUDA_ARCH__ >= 800
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
#else
    (void) a; (void) b;
#endif
    return r;
}
__device__ __forceinline__ uint4 i2_unpack8_prmt(uint32_t lo, uint32_t hi, uint32_t sc2) {
    constexpr uint32_t kMagic = 0x64646464u;   // the FP16 exponent byte of 1024
    constexpr uint32_t k1152 = 0x64806480u;    // FP16 1152 = 1024 + 128, both halves
    const uint32_t ul = lo ^ 0x80808080u;      // int8 x -> uint8 x + 128
    const uint32_t uh = hi ^ 0x80808080u;
    uint4 o;
    o.x = i2_hmul2(i2_hsub2(__byte_perm(ul, kMagic, 0x4140u), k1152), sc2);   // entries 0, 1
    o.y = i2_hmul2(i2_hsub2(__byte_perm(ul, kMagic, 0x4342u), k1152), sc2);   // entries 2, 3
    o.z = i2_hmul2(i2_hsub2(__byte_perm(uh, kMagic, 0x4140u), k1152), sc2);
    o.w = i2_hmul2(i2_hsub2(__byte_perm(uh, kMagic, 0x4342u), k1152), sc2);
    return o;
}
#endif

// grid (s_max, T); 256 threads.  part[tok][b][h][kMlaPart] as the default kernels write it (mla_dec_wmma_combine).
// n_skip: cache entries before the row's start (k_start; lat / k_pe point at the start already).
// LQ8: 0 FP16 cache, 1 INT8 cache, 2 INT8 cache unpacked without conversion instructions (LING_MLA_DEC_UNPACK=2,
// i2_unpack8_prmt: the same bits; LQ8 1 and 0 compile as before)
template <int LQ8>
__global__ void __launch_bounds__(256, 1)
    mla_dec_i2_kernel(const float* __restrict__ q_abs, const float* __restrict__ q, int q_stride, int q_pe_off,
                      const void* __restrict__ lat, const uint16_t* __restrict__ k_pe, int n_sel_cap,
                      const int* __restrict__ n_sel_dev, int n_skip, int T, float scale, int s_max,
                      float* __restrict__ part) {
#if !defined(MAYA_USE_HIP) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem[];
    __half* sKV = (__half*) smem;                                    // [2][kI2Bk][kI2Ks]
    float* sS = (float*) (sKV + 2 * kI2Bk * kI2Ks);                  // [4][32][kI2Ss] partial scores
    __half* sP = (__half*) (sS + 4 * 32 * kI2Ss);                    // [32][kI2Ps]
    float* sM = (float*) (sP + 32 * kI2Ps);                          // [32]
    float* sL = sM + 32;                                             // [32]
    float* sA = sL + 32;                                             // [32]

    const int b = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // fragment row (and row + 8)
    const int tq = lane & 3;   // fragment column pair
    const int ks = w & 3;      // QK^T: this warp's 144 of the 576 dims
    const int cs = w >> 2;     // QK^T: this warp's 16 of the tile's 32 rows

    const int n_base = n_sel_dev != nullptr ? min(n_sel_cap, *n_sel_dev) : n_sel_cap;
    const int n = n_base - (T - 1 - tok) - n_skip;
    if (n <= 0) return;
    const int S = mla_num_splits(n, kI2Bk, s_max);
    if (b >= S) return;
    const int n_tiles = (n + kI2Bk - 1) / kI2Bk;
    const int t0 = (int) (((int64_t) b * n_tiles) / S);
    const int t1 = (int) (((int64_t) (b + 1) * n_tiles) / S);

    // The queries in registers: A fragments of heads mt*16.. for k-steps ks*9 .. ks*9+8 (FP32 -> FP16 as the default)
    uint32_t qf[2][9][4];
    {
        const float* qa_tok = q_abs + (size_t) tok * 32 * kMlaLora;
        const float* qp_tok = q + (size_t) tok * 32 * q_stride + q_pe_off;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                const int k0 = (ks * 9 + kk) * 16 + tq * 2;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int h = mt * 16 + g + ((r & 1) ? 8 : 0);
                    const int k = k0 + ((r & 2) ? 8 : 0);
                    float x0, x1;
                    if (k < kMlaLora) {
                        const float* src = qa_tok + (size_t) h * kMlaLora + k;
                        x0 = src[0];
                        x1 = src[1];
                    } else {
                        const float* src = qp_tok + (size_t) h * q_stride + (k - kMlaLora);
                        x0 = src[0];
                        x1 = src[1];
                    }
                    qf[mt][kk][r] = i2_h2(x0, x1);
                }
            }
    }
    if (tid < 32) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sA[tid] = 0.0f;
    }

    float oacc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) oacc[mt][j][e] = 0.0f;

    // Tile loads.  FP16: 72 x 16 B a row (64 latent + 8 rope), cp.async straight into the tile.  INT8: thread
    // (row tid/8, part tid%8) reads 64 of the row's 512 entries, their 2 scales and 16 B of rope into registers.
    constexpr size_t rec_bytes = (size_t) kMlaLora + (size_t) (kMlaLora / 32) * 2;   // 544
    const int lr = tid >> 3;
    const int lp = tid & 7;
    uint4 r_q[4];
    uint4 r_pe;
    uint32_t r_sc = 0;
    auto issue_f16 = [&](int tile, int buf) {
        __half* dst_t = sKV + (size_t) buf * kI2Bk * kI2Ks;
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / 72;
            const int c = idx - r * 72;
            const int pos = tile * kI2Bk + r;
            const bool ok = pos < n;
            const int ps = ok ? pos : 0;
            const void* src = c < 64 ? (const void*) ((const __half*) lat + (size_t) ps * kMlaLora + c * 8)
                                     : (const void*) (k_pe + (size_t) ps * 64 + (c - 64) * 8);
            i2_cp16(dst_t + (size_t) r * kI2Ks + c * 8, src, ok);
        }
        i2_cp_commit();
    };
    auto fetch_q8 = [&](int tile) {
        const int pos = tile * kI2Bk + lr;
        if (pos < n) {
            const uint8_t* rec = (const uint8_t*) lat + (size_t) pos * rec_bytes;
#pragma unroll
            for (int i = 0; i < 4; ++i) r_q[i] = ((const uint4*) rec)[lp * 4 + i];
            r_sc = ((const uint32_t*) (rec + kMlaLora))[lp];
            r_pe = ((const uint4*) (k_pe + (size_t) pos * 64))[lp];
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) r_q[i] = z;
            r_sc = 0;
            r_pe = z;
        }
    };
    auto stash_q8 = [&](int buf) {
        __half* dst = sKV + (size_t) buf * kI2Bk * kI2Ks + (size_t) lr * kI2Ks;
        uint4* d4 = (uint4*) (dst + lp * 64);
        if constexpr (LQ8 == 2) {
            const uint32_t s0 = __byte_perm(r_sc, 0u, 0x1010u);   // the row part's two scales, each in both halves
            const uint32_t s1 = __byte_perm(r_sc, 0u, 0x3232u);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t sc = i < 2 ? s0 : s1;   // entries lp*64 + i*16 .. : scale group lp*2 + i/2
                d4[i * 2] = i2_unpack8_prmt(r_q[i].x, r_q[i].y, sc);
                d4[i * 2 + 1] = i2_unpack8_prmt(r_q[i].z, r_q[i].w, sc);
            }
        } else {
            __half2 sc2;
            *(uint32_t*) &sc2 = r_sc;
            const float s0 = __low2float(sc2);
            const float s1 = __high2float(sc2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sc = i < 2 ? s0 : s1;   // entries lp*64 + i*16 .. : scale group lp*2 + i/2
                d4[i * 2] = i2_unpack8(r_q[i].x, r_q[i].y, sc);
                d4[i * 2 + 1] = i2_unpack8(r_q[i].z, r_q[i].w, sc);
            }
        }
        ((uint4*) (dst + kMlaLora))[lp] = r_pe;
    };

    if constexpr (LQ8 == 0) {
        issue_f16(t0, 0);
    } else {
        fetch_q8(t0);
        stash_q8(0);
    }

    for (int tile = t0; tile < t1; ++tile) {
        const int buf = (tile - t0) & 1;
        const __half* kv = sKV + (size_t) buf * kI2Bk * kI2Ks;
        if constexpr (LQ8 == 0) i2_cp_wait_all();
        __syncthreads();   // tile in place; everyone done with the previous tile (its buffer is the next one's)
        const bool more = tile + 1 < t1;
        if (more) {
            if constexpr (LQ8 == 0) issue_f16(tile + 1, buf ^ 1);
            else fetch_q8(tile + 1);
        }
        const int k_base = tile * kI2Bk;

        // QK^T: partial S[32 heads][16 rows cs*16..] over dims ks*144 .. +143
        {
            float sacc[2][2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) sacc[mt][j][e] = 0.0f;
            const __half* kb = kv + (size_t) (cs * 16 + (lane & 7) + ((lane >> 4) << 3)) * kI2Ks + ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                uint32_t bf[4];
                i2_ldsm_x4(bf, kb + (ks * 9 + kk) * 16);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    i2_mma(sacc[mt][0], qf[mt][kk], bf[0], bf[1]);
                    i2_mma(sacc[mt][1], qf[mt][kk], bf[2], bf[3]);
                }
            }
            float* ss = sS + (size_t) ks * 32 * kI2Ss;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = cs * 16 + j * 8 + tq * 2;
                    *(float2*) (ss + (size_t) (mt * 16 + g) * kI2Ss + col) = make_float2(sacc[mt][j][0], sacc[mt][j][1]);
                    *(float2*) (ss + (size_t) (mt * 16 + g + 8) * kI2Ss + col) =
                        make_float2(sacc[mt][j][2], sacc[mt][j][3]);
                }
        }
        __syncthreads();

        // Online softmax: 8 lanes a head, 4 rows each (the default's update, the partials summed 0+1+2+3)
        {
            const int h = tid >> 3;
            const int lh = tid & 7;
            const int c0 = lh * 4;
            float4 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) p[k] = *(const float4*) (sS + ((size_t) k * 32 + h) * kI2Ss + c0);
            float sv[4];
            sv[0] = ((p[0].x + p[1].x) + p[2].x) + p[3].x;
            sv[1] = ((p[0].y + p[1].y) + p[2].y) + p[3].y;
            sv[2] = ((p[0].z + p[1].z) + p[2].z) + p[3].z;
            sv[3] = ((p[0].w + p[1].w) + p[2].w) + p[3].w;
            float m_loc = -INFINITY;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (k_base + c0 + u < n) {
                    sv[u] = sv[u] * scale;
                    m_loc = fmaxf(m_loc, sv[u]);
                } else {
                    sv[u] = -INFINITY;
                }
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, o));
            const float m_old = sM[h];
            const float m_new = fmaxf(m_old, m_loc);
            const float al = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float pv[4];
            float l_loc = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                pv[u] = (k_base + c0 + u < n) ? expf(sv[u] - m_new) : 0.0f;
                l_loc += pv[u];
            }
            uint2 ph;
            ph.x = i2_h2(pv[0], pv[1]);
            ph.y = i2_h2(pv[2], pv[3]);
            *(uint2*) (sP + (size_t) h * kI2Ps + c0) = ph;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) l_loc += __shfl_xor_sync(0xffffffffu, l_loc, o);
            __syncwarp();
            if (lh == 0) {
                sM[h] = m_new;
                sL[h] = sL[h] * al + l_loc;
                sA[h] = al;
            }
        }
        __syncthreads();

        // P.V: O[32 heads][cols w*64 .. +63] = alpha * O + P[32][32] . V[32][...]
        {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float a_lo = sA[mt * 16 + g];
                const float a_hi = sA[mt * 16 + g + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    oacc[mt][j][0] *= a_lo;
                    oacc[mt][j][1] *= a_lo;
                    oacc[mt][j][2] *= a_hi;
                    oacc[mt][j][3] *= a_hi;
                }
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t pa[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    i2_ldsm_x4(pa[mt], sP + (size_t) (mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kI2Ps + kk * 16 +
                                           ((lane >> 4) & 1) * 8);
                const __half* vb = kv + (size_t) (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kI2Ks + w * 64 +
                                   ((lane >> 4) & 1) * 8;
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t bf[4];
                    i2_ldsm_x4_t(bf, vb + np * 16);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        i2_mma(oacc[mt][np * 2], pa[mt], bf[0], bf[1]);
                        i2_mma(oacc[mt][np * 2 + 1], pa[mt], bf[2], bf[3]);
                    }
                }
            }
        }
        if constexpr (LQ8 != 0) {
            if (more) stash_q8(buf ^ 1);   // the previous tile's buffer: everyone left it at this tile's first barrier
        }
    }

    // Partials: the unnormalized O, the running max and sum of each head (the default's layout)
    float* p_tok = part + (size_t) tok * (size_t) s_max * 32 * kMlaPart;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = w * 64 + j * 8 + tq * 2;
            float* r0 = p_tok + ((size_t) b * 32 + mt * 16 + g) * kMlaPart + col;
            float* r1 = p_tok + ((size_t) b * 32 + mt * 16 + g + 8) * kMlaPart + col;
            *(float2*) r0 = make_float2(oacc[mt][j][0], oacc[mt][j][1]);
            *(float2*) r1 = make_float2(oacc[mt][j][2], oacc[mt][j][3]);
        }
    if (tid < 32) {
        float* dst_row = p_tok + ((size_t) b * 32 + tid) * kMlaPart;
        dst_row[kMlaLora] = sM[tid];
        dst_row[kMlaLora + 1] = sL[tid];
    }
#else
    (void) q_abs; (void) q; (void) q_stride; (void) q_pe_off; (void) lat; (void) k_pe; (void) n_sel_cap;
    (void) n_sel_dev; (void) n_skip; (void) T; (void) scale; (void) s_max; (void) part;
#endif
}

__global__ void __launch_bounds__(256)
    mla_dec_wmma_combine_kernel(const float* __restrict__ part, int n_sel_cap, const int* __restrict__ n_sel_dev,
                                int n_skip, int T,
                                int n_head, int tile_sz, int s_max, float* __restrict__ ctx) {
    __shared__ float s_w[kMlaMaxSplits1];
    __shared__ float s_inv;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_base = n_sel_dev != nullptr ? min(n_sel_cap, *n_sel_dev) : n_sel_cap;
    const int n = n_base - (T - 1 - tok) - n_skip;
    const int S = n > 0 ? mla_num_splits(n, tile_sz, s_max) : 0;
    const float* p_tok = part + (size_t) tok * (size_t) s_max * n_head * kMlaPart;
    float* out_row = ctx + ((size_t) tok * n_head + h) * kMlaLora;
    if (S <= 0) {
        for (int c = tid; c < kMlaLora; c += 256) out_row[c] = 0.0f;
        return;
    }
    if (tid < 32) {
        float mb[4], lb[4], M = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = tid + 32 * k;
            const float* pb = p_tok + ((size_t) b * n_head + h) * kMlaPart;
            mb[k] = b < S ? pb[kMlaLora] : -INFINITY;
            lb[k] = b < S ? pb[kMlaLora + 1] : 0.0f;
            M = fmaxf(M, mb[k]);
        }
        M = warp_max_f(M);
        float L = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w = mb[k] == -INFINITY ? 0.0f : expf(mb[k] - M);
            s_w[tid + 32 * k] = w;
            L += w * lb[k];
        }
        L = warp_sum_f(L);
        if (tid == 0) s_inv = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    for (int c = tid; c < kMlaLora; c += 256) {
        float acc = 0.0f;
        for (int b = 0; b < S; ++b) acc += s_w[b] * p_tok[((size_t) b * n_head + h) * kMlaPart + c];
        out_row[c] = acc * s_inv;
    }
}

// The wide LSE combine (LING_MLA_COMBINE=2): mla_dec_wmma_combine_kernel's arithmetic - the same weights from the same
// code, each context column summed over the splits in the same order, times the same 1/L, so the same bits - with the
// latency taken out.  The default runs a block of 256 threads per head and row (T=1: 32 blocks on 84 SMs), each thread
// 2 columns, and walks the splits one dependent L2 round trip after another (83 at T=1).  Here a block per head, row
// and half of the 512 columns (T=1: 64 blocks) of 64 threads, a float4 a thread, 8 splits' loads in flight at a time.
// part / ctx 16-byte aligned (mla_dec_combine checks; cudaMalloc always is).
__global__ void __launch_bounds__(64)
    mla_dec_wide_combine_kernel(const float* __restrict__ part, int n_sel_cap, const int* __restrict__ n_sel_dev,
                                int n_skip, int T, int n_head, int tile_sz, int s_max, float* __restrict__ ctx) {
    __shared__ float s_w[kMlaMaxSplits1];
    __shared__ float s_inv;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int c = blockIdx.z * 256 + tid * 4;
    const int n_base = n_sel_dev != nullptr ? min(n_sel_cap, *n_sel_dev) : n_sel_cap;
    const int n = n_base - (T - 1 - tok) - n_skip;
    const int S = n > 0 ? mla_num_splits(n, tile_sz, s_max) : 0;
    const float* p_tok = part + (size_t) tok * (size_t) s_max * n_head * kMlaPart;
    float* out_row = ctx + ((size_t) tok * n_head + h) * kMlaLora;
    if (S <= 0) {
        *(float4*) (out_row + c) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    if (tid < 32) {   // (the default combine's weights, verbatim)
        float mb[4], lb[4], M = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = tid + 32 * k;
            const float* pb = p_tok + ((size_t) b * n_head + h) * kMlaPart;
            mb[k] = b < S ? pb[kMlaLora] : -INFINITY;
            lb[k] = b < S ? pb[kMlaLora + 1] : 0.0f;
            M = fmaxf(M, mb[k]);
        }
        M = warp_max_f(M);
        float L = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w = mb[k] == -INFINITY ? 0.0f : expf(mb[k] - M);
            s_w[tid + 32 * k] = w;
            L += w * lb[k];
        }
        L = warp_sum_f(L);
        if (tid == 0) s_inv = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    const float* pc = p_tok + (size_t) h * kMlaPart + c;
    const size_t bs = (size_t) n_head * kMlaPart;   // floats from one split's row to the next
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int b = 0;
    for (; b + 8 <= S; b += 8) {
        float4 v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = *(const float4*) (pc + (size_t) (b + u) * bs);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float wb = s_w[b + u];
            a0 += wb * v[u].x;
            a1 += wb * v[u].y;
            a2 += wb * v[u].z;
            a3 += wb * v[u].w;
        }
    }
    for (; b < S; ++b) {
        const float4 v = *(const float4*) (pc + (size_t) b * bs);
        const float wb = s_w[b];
        a0 += wb * v.x;
        a1 += wb * v.y;
        a2 += wb * v.z;
        a3 += wb * v.w;
    }
    const float inv = s_inv;
    *(float4*) (out_row + c) = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
}

static int mla_dec_dev_sms() {
    int dev = 0;
    cudaGetDevice(&dev);
    static int sms[64] = {};
    int& v = sms[dev & 63];
    if (v != 0) return v;
    int mp = 0;
    cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev);
    v = mp > 0 ? mp : 64;
    return v;
}

// Returns 32 (TILE=32 supported), 16 (TILE=16 supported), or 0 (unsupported)
template <int LQ8>
static int mla_dec_wmma_tile_ok() {
#if defined(MAYA_USE_HIP)
    // AMD: no nvcuda::wmma (the kernel's body is compiled out, and HIP reports a compute capability such as 11.5 that
    // would pass the checks below) - the decode attention takes the portable split kernel (glmd::mla_dec)
    return 0;
#endif
    int dev = 0;
    cudaGetDevice(&dev);
    static int checked[64] = {};
    int& st = checked[dev & 63];
    if (st != 0) return st < 0 ? 0 : st;
    int cc_maj = 0, optin = 0;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (cc_maj >= 8 && (size_t) optin >= mla_wmma_smem_bytes<32>()) {
        if (cudaFuncSetAttribute(mla_dec_wmma_kernel<LQ8, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) mla_wmma_smem_bytes<32>()) == cudaSuccess) {
            st = 32;
            return 32;
        }
        cudaGetLastError();
    }
    if (cc_maj >= 7 && (size_t) optin >= mla_wmma_smem_bytes<16>()) {
        if (cudaFuncSetAttribute(mla_dec_wmma_kernel<LQ8, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) mla_wmma_smem_bytes<16>()) == cudaSuccess) {
            st = 16;
            return 16;
        }
        cudaGetLastError();
    }
    st = -1;
    return 0;
}

// The head-group kernel for the tile the 8-warp kernel would use (the tile sets the arithmetic, so it never changes
// here); false where its shared memory cannot be had, and the 8-warp kernel runs.  LING_MLA_DEC_ONE_BLOCK=1 runs the
// 8-warp kernel everywhere (an A/B switch: the context is the same either way).
static bool g_mla_dec_one_block = [] {
    const char* e = std::getenv("LING_MLA_DEC_ONE_BLOCK");
    return e != nullptr && e[0] == '1';
}();

// LING_MLA_DEC / LING_MLA_DEC_SPLITS / LING_MLA_DEC_TILE (ling_mla_plan.hpp); unset: the kernel, splits and tile as before
static ling::mla::Opts g_mla_opts = ling::mla::parse_opts(std::getenv("LING_MLA_DEC"), std::getenv("LING_MLA_DEC_SPLITS"),
                                                          std::getenv("LING_MLA_DEC_TILE"),
                                                          std::getenv("LING_MLA_COMBINE"),
                                                          std::getenv("LING_MLA_DEC_UNPACK"));

// The 8-warp kernel at TILE 16 where TILE 32 is the default (LING_MLA_DEC_TILE=16): its shared memory set up once
template <int LQ8>
static bool mla_dec_wmma_tile16_ok() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int checked[64] = {};
    int& st = checked[dev & 63];
    if (st != 0) return st > 0;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaError_t e = (size_t) optin >= mla_wmma_smem_bytes<16>() ? cudaSuccess : cudaErrorInvalidValue;
    if (e == cudaSuccess)
        e = cudaFuncSetAttribute(mla_dec_wmma_kernel<LQ8, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) mla_wmma_smem_bytes<16>());
    if (e != cudaSuccess) cudaGetLastError();
    st = e == cudaSuccess ? 1 : -1;
    return st > 0;
#endif
}

// The tile kernel 1 runs: the default (mla_dec_wmma_tile_ok), or 16 where LING_MLA_DEC_TILE=16 asks for it
template <int LQ8>
static int mla_dec_tile() {
    const int t = mla_dec_wmma_tile_ok<LQ8>();
    if (t == 32 && g_mla_opts.tile == 16 && mla_dec_wmma_tile16_ok<LQ8>()) return 16;
    return t;
}

template <int LQ8>
static bool mla_dec_hg_ok(int tile) {
#if defined(MAYA_USE_HIP)
    (void) tile;
    return false;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int checked[64][2] = {};
    int& st = checked[dev & 63][tile == 32 ? 1 : 0];
    if (st != 0) return st > 0;
    const size_t need = tile == 32 ? mla_hg_smem_bytes<32>() : mla_hg_smem_bytes<16>();
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaError_t e = (size_t) optin >= need ? cudaSuccess : cudaErrorInvalidValue;
    if (e == cudaSuccess)
        e = tile == 32 ? cudaFuncSetAttribute(mla_dec_wmma_hg_kernel<LQ8, 32, 1>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int) need)
                       : cudaFuncSetAttribute(mla_dec_wmma_hg_kernel<LQ8, 16, 1>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int) need);
    if (e == cudaSuccess)
        e = tile == 32 ? cudaFuncSetAttribute(mla_dec_wmma_hg_kernel<LQ8, 32, 2>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int) need)
                       : cudaFuncSetAttribute(mla_dec_wmma_hg_kernel<LQ8, 16, 2>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int) need);
    if (e != cudaSuccess) cudaGetLastError();
    st = e == cudaSuccess ? 1 : -1;
    return st > 0;
#endif
}

// Kernel 2 (LING_MLA_DEC=2): sm_80 or newer (mma.m16n8k16, ldmatrix, cp.async) and its 98 KB of shared memory;
// false elsewhere, and kernel 1 runs
template <int LQ8>
static bool mla_dec_i2_ok() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int checked[64] = {};
    int& st = checked[dev & 63];
    if (st != 0) return st > 0;
    int cc_maj = 0, optin = 0;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaError_t e = (cc_maj >= 8 && (size_t) optin >= mla_i2_smem_bytes()) ? cudaSuccess : cudaErrorInvalidValue;
    if (e == cudaSuccess)
        e = cudaFuncSetAttribute(mla_dec_i2_kernel<LQ8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) mla_i2_smem_bytes());
    if (e != cudaSuccess) cudaGetLastError();
    st = e == cudaSuccess ? 1 : -1;
    return st > 0;
#endif
}

template <int LQ8>
static int mla_dec_i2_blocks_per_sm() {
#if defined(MAYA_USE_HIP)
    return 1;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int cache[64] = {};
    int& v = cache[dev & 63];
    if (v != 0) return v;
    int nb = 0;
    const cudaError_t e =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mla_dec_i2_kernel<LQ8>, 256, mla_i2_smem_bytes());
    if (e != cudaSuccess) cudaGetLastError();
    v = (e == cudaSuccess && nb > 0) ? nb : 1;
    return v;
#endif
}

// Resident head-group blocks per SM (kernel 1, LING_MLA_DEC_SPLITS=auto): 1 at TILE 32 (61 KB shared memory), 2 at
// TILE 16 on sm_86 - asked of the runtime once per kernel
template <int LQ8>
static int mla_dec_hg_blocks_per_sm(int tile, bool halves) {
#if defined(MAYA_USE_HIP)
    (void) tile; (void) halves;
    return 1;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int cache[64][2][2] = {};
    int& v = cache[dev & 63][tile == 32 ? 1 : 0][halves ? 1 : 0];
    if (v != 0) return v;
    int nb = 0;
    cudaError_t e;
    if (tile == 32)
        e = halves ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mla_dec_wmma_hg_kernel<LQ8, 32, 2>, 128,
                                                                   mla_hg_smem_bytes<32>())
                   : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mla_dec_wmma_hg_kernel<LQ8, 32, 1>, 128,
                                                                   mla_hg_smem_bytes<32>());
    else
        e = halves ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mla_dec_wmma_hg_kernel<LQ8, 16, 2>, 128,
                                                                   mla_hg_smem_bytes<16>())
                   : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mla_dec_wmma_hg_kernel<LQ8, 16, 1>, 128,
                                                                   mla_hg_smem_bytes<16>());
    if (e != cudaSuccess) cudaGetLastError();
    v = (e == cudaSuccess && nb > 0) ? nb : 1;
    return v;
#endif
}

// ---- Windowed KDA prep + rollback + register-resident recurrence + exact commit (W <= 4) ----
__global__ void __launch_bounds__(128)
    kda_prep_window_kernel(const float* __restrict__ q_in, const float* __restrict__ k_in,
                           const float* __restrict__ v_in, const float* __restrict__ f_in,
                           const float* __restrict__ conv_q, const float* __restrict__ conv_k,
                           const float* __restrict__ conv_v, float* __restrict__ conv_state,
                           float* __restrict__ conv_bak, const float* __restrict__ ssm_a, float lb, float eps, int W,
                           int n_head, int head_dim, int d_conv, float* __restrict__ q_out, float* __restrict__ k_out,
                           float* __restrict__ v_out, float* __restrict__ g1_out) {
    const int h = blockIdx.x;
    const int role = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_inner = n_head * head_dim;
    if (tid >= head_dim) return;
    const int c = h * head_dim + tid;

    if (role == 3) {
        const float sa = ssm_a[h];
        for (int t = 0; t < W; ++t) {
            const float v = f_in[(size_t) t * d_inner + c] * sa;
            g1_out[(size_t) t * d_inner + c] = lb * sigmoid_exact(v);
        }
        return;
    }

    const float* in = role == 0 ? q_in : (role == 1 ? k_in : v_in);
    const float* cw = role == 0 ? conv_q : (role == 1 ? conv_k : conv_v);
    float* out = role == 0 ? q_out : (role == 1 ? k_out : v_out);
    const int hist = d_conv - 1;
    const size_t st_off = (size_t) role * d_inner * hist + (size_t) hist * c;
    float* st = conv_state + st_off;
    const float* w = cw + (size_t) d_conv * c;

    float sh[4];
    for (int tap = 0; tap < hist; ++tap) {
        sh[tap] = st[tap];
        if (conv_bak != nullptr) conv_bak[st_off + tap] = sh[tap];
    }
    float wt[4];
    for (int tap = 0; tap < d_conv; ++tap) wt[tap] = w[tap];

    __shared__ double ssum[4];
    for (int t = 0; t < W; ++t) {
        const float xp = in[(size_t) t * d_inner + c];
        float acc = 0.0f;
        for (int tap = 0; tap < hist; ++tap) acc += wt[tap] * sh[tap];
        acc += wt[hist] * xp;
        float y = acc * sigmoid_exact(acc);
        for (int j = 0; j + 1 < hist; ++j) sh[j] = sh[j + 1];
        sh[hist - 1] = xp;

        if (role < 2) {
            const double wv = warp_sum_d((double) y * (double) y);
            if ((tid & 31) == 0) ssum[tid >> 5] = wv;
            __syncthreads();
            const double total = ssum[0] + ssum[1] + ssum[2] + ssum[3];
            y *= 1.0f / fmaxf(sqrtf((float) total), eps);
            __syncthreads();
        }
        out[(size_t) t * d_inner + c] = y;
    }
    for (int tap = 0; tap < hist; ++tap) st[tap] = sh[tap];
}

__global__ void __launch_bounds__(128)
    kda_conv_rollback_kernel(const float* __restrict__ conv_bak, const float* __restrict__ q_in,
                             const float* __restrict__ k_in, const float* __restrict__ v_in, int a, int n_head,
                             int head_dim, int d_conv, float* __restrict__ conv_state) {
    const int h = blockIdx.x;
    const int role = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_inner = n_head * head_dim;
    if (tid >= head_dim) return;
    const int c = h * head_dim + tid;
    const int hist = d_conv - 1;
    const size_t st_off = (size_t) role * d_inner * hist + (size_t) hist * c;
    const float* in = role == 0 ? q_in : (role == 1 ? k_in : v_in);

    float sh[4];
    for (int tap = 0; tap < hist; ++tap) sh[tap] = conv_bak[st_off + tap];
    for (int t = 0; t < a; ++t) {
        for (int j = 0; j + 1 < hist; ++j) sh[j] = sh[j + 1];
        sh[hist - 1] = in[(size_t) t * d_inner + c];
    }
    for (int tap = 0; tap < hist; ++tap) conv_state[st_off + tap] = sh[tap];
}

__global__ void __launch_bounds__(256)
    kda_rec_window_q8_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                             const float* __restrict__ g1, const float* __restrict__ beta_raw,
                             const float* __restrict__ state, float* __restrict__ state_tmp,
                             const float* __restrict__ g2, const float* __restrict__ norm_w, float eps, int W,
                             int n_head, int8_t* __restrict__ xq_out, float* __restrict__ xd_out) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t_idx = threadIdx.x;
    const int j = t_idx & (HD - 1);
    const int half = t_idx >> 7;
    const int DI = n_head * HD;

    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[4];

    const float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];

    for (int step = 0; step < W; ++step) {
        const size_t base = (size_t) step * DI + (size_t) h * HD;
        if (t_idx < HD) {
            sq[t_idx] = q[base + t_idx];
            sk[t_idx] = k[base + t_idx];
            sdec[t_idx] = expf(g1[base + t_idx]);
        }
        const float b = sigmoid_exact(beta_raw[(size_t) step * n_head + h]);
        __syncthreads();

        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float sv = reg[ii] * sdec[i];
            reg[ii] = sv;
            A += sv * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();

        if (half == 0) sdel[j] = b * (v[base + j] - (sacc[0][j] + sacc[1][j]));
        __syncthreads();

        const float dl = sdel[j];
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        sacc[half][j] = O;
        __syncthreads();

        float o_val = 0.0f;
        if (half == 0) {
            o_val = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
            const float wsum = warp_sum_f(o_val * o_val);
            if ((j & 31) == 0) sred[j >> 5] = wsum;
        }
        __syncthreads();
        if (half == 0) {
            const float ss = sred[0] + sred[1] + sred[2] + sred[3];
            const float inv = rsqrtf(ss / (float) HD + eps);
            const float gv = o_val * inv * norm_w[j] * sigmoid_exact(g2[base + j]);
            q8_store_warp(gv, base + j, xq_out, xd_out);
        }
        __syncthreads();
    }

    float* Sd = state_tmp + (size_t) h * HD * HD;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sd[(half * 64 + ii) * HD + j] = reg[ii];
}

__global__ void __launch_bounds__(256)
    kda_replay_state_kernel(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ g1,
                            const float* __restrict__ beta_raw, float* __restrict__ state, int a, int n_head) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t_idx = threadIdx.x;
    const int j = t_idx & (HD - 1);
    const int half = t_idx >> 7;
    const int DI = n_head * HD;

    __shared__ float sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];

    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];

    for (int step = 0; step < a; ++step) {
        const size_t base = (size_t) step * DI + (size_t) h * HD;
        if (t_idx < HD) {
            sk[t_idx] = k[base + t_idx];
            sdec[t_idx] = expf(g1[base + t_idx]);
        }
        const float b = sigmoid_exact(beta_raw[(size_t) step * n_head + h]);
        __syncthreads();

        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float sv = reg[ii] * sdec[i];
            reg[ii] = sv;
            A += sv * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();

        if (half == 0) sdel[j] = b * (v[base + j] - (sacc[0][j] + sacc[1][j]));
        __syncthreads();

        const float dl = sdel[j];
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            reg[ii] += sk[i] * dl;
        }
        __syncthreads();
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
}

__global__ void __launch_bounds__(32)
    pack_route_win_cpu_kernel(const int* __restrict__ ids, const float* __restrict__ w, const int* __restrict__ who,
                              int n_ent, int* __restrict__ d_ids, float* __restrict__ d_w, int* __restrict__ d_who) {
    for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {   // (n_ent <= the pack's cap: the caller's check)
        d_ids[i] = ids[i];
        d_w[i] = w[i];
        d_who[i] = who[i];
    }
}

// 2-stage on-device top-1 + softmax probability (grid 128 -> grid 1; scratch_val needs 256 floats: [0..127] max, [128..255] sumexp)
__global__ void __launch_bounds__(256)
    top1_prob_s1_kernel(const float* __restrict__ x, int n, float* __restrict__ pval, int* __restrict__ pidx) {
    __shared__ float sm[8], ss[8];
    __shared__ int si[8];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float bm = -INFINITY;
    int bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = x[i];
        if (v > bm) {
            bm = v;
            bi = i;
        }
    }
    // Online softmax sumexp alongside max inside each thread pass? Two-pass over registers is unnecessary; compute sumexp vs local max
    float bm_w = bm;
    int bi_w = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm_w, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi_w, o);
        if (om > bm_w || (om == bm_w && oi < bi_w)) {
            bm_w = om;
            bi_w = oi;
        }
    }
    if ((tid & 31) == 0) {
        sm[tid >> 5] = bm_w;
        si[tid >> 5] = bi_w;
    }
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        int id = si[0];
        for (int k = 1; k < 8; ++k) {
            if (sm[k] > m || (sm[k] == m && si[k] < id)) {
                m = sm[k];
                id = si[k];
            }
        }
        sm[0] = m;
        si[0] = id;
    }
    __syncthreads();
    const float bmax = sm[0];
    float lsum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        lsum += expf(x[i] - bmax);
    }
    lsum = warp_sum_f(lsum);
    if ((tid & 31) == 0) ss[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ss[k];
        pval[blockIdx.x] = bmax;
        pval[gridDim.x + blockIdx.x] = tot;
        pidx[blockIdx.x] = si[0];
    }
}

__global__ void __launch_bounds__(128)
    top1_prob_s2_kernel(const float* __restrict__ pval, const int* __restrict__ pidx, int nb, float* __restrict__ out) {
    __shared__ float sm[4], ss[4];
    __shared__ int si[4];
    const int tid = threadIdx.x;
    float bm = tid < nb ? pval[tid] : -INFINITY;
    int bi = tid < nb ? pidx[tid] : 0;
    float bs = tid < nb ? pval[nb + tid] : 0.0f;
    float wm = bm;
    int wi = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, wm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
        if (om > wm || (om == wm && oi < wi)) {
            wm = om;
            wi = oi;
        }
    }
    if ((tid & 31) == 0) {
        sm[tid >> 5] = wm;
        si[tid >> 5] = wi;
    }
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        int id = si[0];
        for (int k = 1; k < 4; ++k) {
            if (sm[k] > m || (sm[k] == m && si[k] < id)) {
                m = sm[k];
                id = si[k];
            }
        }
        sm[0] = m;
        si[0] = id;
    }
    __syncthreads();
    const float gmax = sm[0];
    float adj = tid < nb ? bs * expf(bm - gmax) : 0.0f;
    adj = warp_sum_f(adj);
    if ((tid & 31) == 0) ss[tid >> 5] = adj;
    __syncthreads();
    if (tid == 0) {
        float tot = ss[0] + ss[1] + ss[2] + ss[3];
        const int best_id = si[0];
        out[0] = __int_as_float(best_id);
        out[1] = tot > 0.0f ? (1.0f / tot) : 0.0f;
    }
}

__global__ void set_step_kernel(int* __restrict__ d_step, int tok, int pos, int n_kv, int rope_delta) {
    d_step[0] = tok;
    d_step[1] = pos;
    d_step[2] = n_kv;
    d_step[3] = rope_delta;
}

struct StepWinToks {
    int t[kStepWinMax];
};
__global__ void set_step_win_kernel(int* __restrict__ d_step, int* __restrict__ d_tok, int* __restrict__ d_pos,
                                    StepWinToks ts, int W, int pos0, int rope_delta) {
    d_step[0] = ts.t[0];
    d_step[1] = pos0;
    d_step[2] = pos0 + W;
    d_step[3] = rope_delta;
    for (int i = 0; i < W; ++i) {
        d_tok[i] = ts.t[i];
        d_pos[i] = pos0 + i;
#if defined(MAYA_USE_HIP)
        d_step[kStepWinCounts + i] = pos0 + i + 1;   // (AMD: each window row's own cache length - mla_decode_win)
#endif
    }
}

__global__ void __launch_bounds__(256)
    store_hring_kernel(const float* __restrict__ src, int E, float* __restrict__ ring, int R, int pos0) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E) {
        const int slot = (pos0 + t) % R;
        ring[(size_t) slot * E + i] = src[(size_t) t * E + i];
    }
}

// ---- a logit row's candidates and the distribution over them (--sampling gpu: sample_rows) ----

__device__ __forceinline__ int warp_sum_int(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

struct SelScratch {              // (shared memory: a histogram a warp, the k-th key's digits, the gathered candidates)
    uint32_t wh[32][256];
    uint32_t hist[256];
    uint32_t sh[2];
    uint32_t skey[sample::kCandMax];
    int sid[sample::kCandMax];
    int cnt;
};

// the k-th largest of val(0 .. V - 1)'s keys (a block; every thread calls it and all get it): four rounds of an 8-bit
// histogram over the keys whose digits so far match, each warp's counts into its own histogram, then summed - the
// selection mm3's topk_rows uses
template <class F>
__device__ uint32_t kth_key(const F& val, int V, int k, SelScratch& S) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
    uint32_t prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) S.wh[w][i] = 0;
        __syncwarp();
        for (int i0 = 0; i0 < V; i0 += blockDim.x) {
            const int i = i0 + tid;
            bool in = false;
            uint32_t bin = 0;
            if (i < V) {
                const uint32_t key = sample::key_of(val(i));
                in = (key & mask) == prefix;
                bin = (key >> shift) & 255u;
            }
            const unsigned act = __ballot_sync(0xffffffffu, in);
#if defined(MAYA_USE_HIP)
            // (HIP has no 32-lane-mask __match_any_sync: the same peer masks from one ballot per distinct bin, the
            //  whole warp in the loop - act and rest are the warp's own, so every lane takes the same turns)
            unsigned peers = 0;
            for (unsigned rest = act; rest != 0u;) {
                const uint32_t sv = __shfl_sync(0xffffffffu, bin, __ffs(rest) - 1);
                const bool same = in && bin == sv;
                const unsigned m = __ballot_sync(0xffffffffu, same);
                if (same) peers = m;
                rest &= ~m;
            }
            if (in && __ffs(peers) - 1 == lane) S.wh[w][bin] += __popc(peers);
#else
            if (in) {
                const unsigned peers = __match_any_sync(act, bin);
                if (__ffs(peers) - 1 == lane) S.wh[w][bin] += __popc(peers);
            }
#endif
            __syncwarp();
        }
        __syncthreads();
        for (int b = tid; b < 256; b += blockDim.x) {
            unsigned c = 0;
            for (int j = 0; j < nw; ++j) c += S.wh[j][b];
            S.hist[b] = c;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (cum + S.hist[b] >= (unsigned) k) break;
                cum += S.hist[b];
            }
            S.sh[0] = prefix | ((uint32_t) b << shift);
            S.sh[1] = (uint32_t) k - cum;
        }
        __syncthreads();
        prefix = S.sh[0];
        k = (int) S.sh[1];
        mask |= 255u << shift;
        __syncthreads();
    }
    return prefix;
}

// every i whose key is >= thr into S.skey / S.sid (at most kCandMax stored, S.cnt the count - more: more ties than
// room), sorted by key desc, id asc (bitonic over kCandMax, the rest padded last); returns the count
template <class F>
__device__ int gather_sorted(const F& val, int V, uint32_t thr, SelScratch& S) {
    if (threadIdx.x == 0) S.cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const uint32_t key = sample::key_of(val(i));
        if (key >= thr) {
            const int at = atomicAdd(&S.cnt, 1);
            if (at < sample::kCandMax) {
                S.skey[at] = key;
                S.sid[at] = i;
            }
        }
    }
    __syncthreads();
    const int n = S.cnt;
    const int nc = n < sample::kCandMax ? n : sample::kCandMax;
    for (int i = nc + threadIdx.x; i < sample::kCandMax; i += blockDim.x) {
        S.skey[i] = 0u;
        S.sid[i] = 0x7fffffff;
    }
    for (int size = 2; size <= sample::kCandMax; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < sample::kCandMax; i += blockDim.x) {
                const int j = i ^ stride;
                if (j <= i) continue;
                const uint32_t ka = S.skey[i], kb = S.skey[j];
                const int ia = S.sid[i], ib = S.sid[j];
                const bool a_first = ka > kb || (ka == kb && ia < ib);
                if (((i & size) == 0) != a_first) {
                    S.skey[i] = kb;
                    S.skey[j] = ka;
                    S.sid[i] = ib;
                    S.sid[j] = ia;
                }
            }
        }
    __syncthreads();
    return n;
}

// one row a block: its top_k candidates (the serve loop's cut: its largest minus 40 * temperature, ties to the lower
// id) and the distribution over them - ling_sample.hpp's row_cands + dist_from_cands, so the host gets kCandMax ids
// and their probabilities instead of the whole row.  n = -1: the row is the host's (a value that is not finite, a
// top_k beyond kCandMax, more tied candidates than room)
__global__ void __launch_bounds__(1024)
    sample_rows_kernel(const float* __restrict__ lg, int V, ling::sample::Params p, sample::Row* out) {
    __shared__ SelScratch S;
    __shared__ float smax[32];
    __shared__ int scnt[32];
    const int tid = threadIdx.x;
    const float* x = lg + (size_t) blockIdx.x * (size_t) V;
    const auto val = [x](int i) { return x[i]; };
    sample::Row* o = out + blockIdx.x;

    // the row's largest, and whether every one of its values can have a key at all
    float best = -INFINITY;
    int bad = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = x[i];
        best = fmaxf(best, v);
        bad |= isfinite(v) ? 0 : 1;
    }
    best = warp_max_f(best);
    if ((tid & 31) == 0) smax[tid >> 5] = best;
    __syncthreads();
    if (tid < 32) {
        float v = tid < (blockDim.x >> 5) ? smax[tid] : -INFINITY;
        v = warp_max_f(v);
        if (tid == 0) smax[0] = v;
    }
    const bool cant = __syncthreads_or(bad != 0);
    if (cant || p.top_k > sample::kCandMax || !(p.temperature > 0.0f)) {
        if (tid == 0) o->n = -1;
        return;
    }
    // the cut and how many candidates it keeps (row_cands' count)
    const float cut = smax[0] - 40.0f * p.temperature;
    int cnt = 0;
    for (int i = tid; i < V; i += blockDim.x) cnt += (x[i] >= cut) ? 1 : 0;
    cnt = warp_sum_int(cnt);
    if ((tid & 31) == 0) scnt[tid >> 5] = cnt;
    __syncthreads();
    if (tid < 32) {
        int v = tid < (blockDim.x >> 5) ? scnt[tid] : 0;
        v = warp_sum_int(v);
        if (tid == 0) scnt[0] = v;
    }
    __syncthreads();
    const int k = scnt[0] < p.top_k ? scnt[0] : p.top_k;
    if (k <= 0) {
        if (tid == 0) o->n = -1;
        return;
    }
    const uint32_t thr = kth_key(val, V, k, S);
    int n = gather_sorted(val, V, thr, S);
    if (n > sample::kCandMax) {
        if (tid == 0) o->n = -1;
        return;
    }
    if (n > k) n = k;   // (more candidates than top_k: the ties the cut kept beyond it, the lower ids first)
    if (tid == 0) {
        float vals[sample::kCandMax];
        for (int i = 0; i < n; ++i) vals[i] = x[S.sid[i]];
        if (sample::dist_from_cands(S.sid, vals, n, p, o) <= 0) o->n = -1;
    }
}


}  // namespace

void kda_prep_full(const float* q_in, const float* k_in, const float* v_in, const float* f_in, const float* conv_q,
                   const float* conv_k, const float* conv_v, float* conv_state, const float* ssm_a, float lb, float eps,
                   int n_head, int head_dim, int d_conv, float* q_out, float* k_out, float* v_out, float* g1_out,
                   cudaStream_t s) {
    kda_prep_full_kernel<<<dim3((unsigned) n_head, 4u), 128, 0, s>>>(
        q_in, k_in, v_in, f_in, conv_q, conv_k, conv_v, conv_state, ssm_a, lb, eps, n_head, head_dim, d_conv, q_out,
        k_out, v_out, g1_out);
}

void kda_rec_q8(const float* q, const float* k, const float* v, const float* g1, const float* beta_raw, float* state,
                const float* g2, const float* norm_w, float eps, int n_head, int head_dim, int8_t* xq_out,
                float* xd_out, float* raw_o_opt, cudaStream_t s) {
    (void) head_dim;
    kda_rec_q8_kernel<<<(unsigned) n_head, 256, 0, s>>>(q, k, v, g1, beta_raw, state, g2, norm_w, eps, xq_out, xd_out,
                                                        raw_o_opt);
}

void router_grouped(const float* logits, const float* bias, int T, int n_exp, int n_used, int n_group, int n_group_used,
                    bool w_norm, float w_scale, int* ids_out, float* w_out, cudaStream_t s, int* err_flag) {
    if (T <= 0) return;
    router_grouped_kernel<<<(unsigned) T, 256, 0, s>>>(logits, bias, n_exp, n_used, n_group, n_group_used,
                                                       w_norm ? 1 : 0, w_scale, ids_out, w_out, err_flag);
}

void kv_store_split(const float* kv_in, int T, int kv_lora, int n_rot, const float* kv_a_norm, float eps,
                    const int* pos_dev, int p0, float base, void* lat, bool lat_q8, uint16_t* k_pe, cudaStream_t s,
                    const int* rope_delta_dev, const int* mrope_pos, int mrope_hw, int mrope_stride) {
    if (T <= 0) return;
    kv_store_split_kernel<<<(unsigned) T, 256, 0, s>>>(kv_in, kv_lora, n_rot, kv_a_norm, eps, pos_dev, p0, base, lat,
                                                       lat_q8 ? 1 : 0, k_pe, rope_delta_dev, mrope_pos, mrope_hw,
                                                       mrope_stride > 0 ? mrope_stride : T);
}

void mla_q_prep(float* qm, int T, int n_head, int qk_head, int qk_nope, int n_rot, const int* pos_dev, int p0,
                float base, int8_t* q8n, float* d8n, uint16_t* qm16, cudaStream_t s, const int* rope_delta_dev,
                const int* mrope_pos, int mrope_hw, int mrope_stride) {
    if (T <= 0) return;
    mla_q_prep_kernel<<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(
        qm, T, n_head, qk_head, qk_nope, n_rot, pos_dev, p0, base, q8n, d8n, qm16, rope_delta_dev, mrope_pos, mrope_hw,
        mrope_stride > 0 ? mrope_stride : T);
}

void head_gate_out(float* o, const float* gate, int T, int n_head, int head_dim, int8_t* xq_out, float* xd_out,
                   uint16_t* out16, cudaStream_t s) {
    const int64_t total = (int64_t) T * n_head * head_dim;
    if (total <= 0) return;
    head_gate_out_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(o, gate, total, head_dim, xq_out, xd_out,
                                                                          out16);
}

void swiglu_clamp_out(const float* g, const float* u, int rows, int n, float limit, float* h_opt, int8_t* xq_out,
                      float* xd_out, uint16_t* out16, cudaStream_t s) {
    const int64_t total = (int64_t) rows * n;
    if (total <= 0) return;
    swiglu_clamp_out_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(g, u, total, limit, h_opt, xq_out, xd_out,
                                                                             out16);
}

bool emb_rows(const uint8_t* w, int type, int64_t k, const int* ids_dev, int T, float* out, cudaStream_t s) {
    if (T <= 0) return true;
    const dim3 grid((unsigned) ((k + 255) / 256), (unsigned) T);
    if (type == 8) emb_rows_q8_0_kernel<<<grid, 256, 0, s>>>(w, k, ids_dev, out);
    else if (type == 1) emb_rows_f16_kernel<<<grid, 256, 0, s>>>((const uint16_t*) w, k, ids_dev, out);
    else if (type == 30) emb_rows_bf16_kernel<<<grid, 256, 0, s>>>((const uint16_t*) w, k, ids_dev, out);
    else if (type == 0) emb_rows_f32_kernel<<<grid, 256, 0, s>>>((const float*) w, k, ids_dev, out);
    else if (type == 2) emb_rows_q4_0_kernel<<<grid, 256, 0, s>>>(w, k, ids_dev, out);
    else if (type == 12) emb_rows_q4_k_kernel<<<grid, 256, 0, s>>>(w, k, ids_dev, out);
    else if (type == 13) emb_rows_q5_k_kernel<<<grid, 256, 0, s>>>(w, k, ids_dev, out);
    else if (type == 14) emb_rows_q6_k_kernel<<<grid, 256, 0, s>>>(w, k, ids_dev, out);
    else return false;
    return true;
}

void concat_norm_eh(const float* emb, const float* enorm, const float* h, const float* hnorm, float eps, int E,
                    float* out_f32, int8_t* xq_out, float* xd_out, cudaStream_t s) {
    concat_norm_eh_kernel<<<2, 256, 0, s>>>(emb, enorm, h, hnorm, eps, E, out_f32, xq_out, xd_out);
}

void add2(float* x, const float* a, const float* b, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    add2_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, a, b, n);
}

void fill_iota(int* dst, int n, cudaStream_t s) {
    if (n <= 0) return;
    fill_iota_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dst, n);
}

void mla_q_split_rope_f16(const float* qm, int T, int n_head, int qk_head, int qk_nope, int n_rot, int pos0, float base,
                          uint16_t* q_nope16, uint16_t* q_pe16, cudaStream_t s, const int* mrope_pos, int mrope_hw,
                          int mrope_stride) {
    if (T <= 0) return;
    mla_q_split_rope_f16_kernel<<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(
        qm, T, n_head, qk_head, qk_nope, n_rot, pos0, base, q_nope16, q_pe16, mrope_pos, mrope_hw,
        mrope_stride > 0 ? mrope_stride : T);
}

void lat_q8_to_f16(const void* lat, int k0, int BK, int kv_lora, uint16_t* out16, cudaStream_t s) {
    if (BK <= 0) return;
    lat_q8_to_f16_kernel<<<(unsigned) BK, 256, 0, s>>>((const uint8_t*) lat, k0, kv_lora, out16);
}

static bool g_softmax_two_reads = false;   // tests: the row read twice, as before (the same bits)

void mla_init_state(float* m, float* l, float* o_acc, int H, int T, int v_head, cudaStream_t s) {
    const int64_t HT = (int64_t) H * T;
    if (HT <= 0) return;
    const int blocks = (int) std::min<int64_t>((HT * v_head + 255) / 256, 4096);
    mla_init_state_kernel<<<(unsigned) blocks, 256, 0, s>>>(m, l, o_acc, HT, v_head);
}

void mla_online_softmax(const float* S, int H, int T, int q0, int BQ, int k0, int BK, int pos0, float* m, float* l,
                        float* o_acc, int v_head, uint16_t* P16, cudaStream_t s) {
    if (BQ <= 0 || BK <= 0) return;
    mla_online_softmax_kernel<<<dim3((unsigned) BQ, (unsigned) H), 256, 0, s>>>(
        S, H, T, q0, BQ, k0, BK, pos0, m, l, o_acc, v_head, P16, g_softmax_two_reads ? 0 : 1);
}

void mla_online_softmax_two_reads(bool on) { g_softmax_two_reads = on; }

void mla_o_finalize_gate(const float* o_acc, const float* l, const float* gate, int T, int H, int v_head,
                         uint16_t* out16, cudaStream_t s) {
    if (T <= 0) return;
    mla_o_finalize_gate_kernel<<<dim3((unsigned) H, (unsigned) T), 128, 0, s>>>(o_acc, l, gate, T, H, v_head, out16);
}

bool mla_pf_flash_ok() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int checked[64] = {};
    int& st = checked[dev & 63];
    if (st == 0) {
        int cc_maj = 0;
        if (cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) cudaGetLastError();
        // and the binary really holds the sm_70+ body (an older arch's code is empty: m/l/O would stay untouched)
        cudaFuncAttributes fa{};
        const bool bin_ok = cudaFuncGetAttributes(&fa, mla_pf_flash_kernel) == cudaSuccess && fa.binaryVersion >= 70;
        if (!bin_ok) cudaGetLastError();
        st = cc_maj >= 7 && bin_ok ? 1 : -1;
    }
    return st > 0;
#endif
}

void mla_pf_flash(const uint16_t* q_nope16, const uint16_t* q_pe16, const uint16_t* K_nope16, const uint16_t* V16,
                  const uint16_t* kpe16, int H, int T, int k0, int BK, int pos0, float scale, float* m, float* l,
                  float* o_acc, cudaStream_t s) {
    if (T <= 0 || BK <= 0 || H <= 0) return;
    const dim3 grid((unsigned) ((T + 63) / 64), (unsigned) H);
    mla_pf_flash_kernel<<<grid, 128, 0, s>>>((const __half*) q_nope16, (const __half*) q_pe16, (const __half*) K_nope16,
                                             (const __half*) V16, (const __half*) kpe16, T, k0, BK, pos0, scale, m, l,
                                             o_acc);
}

bool mla_pf3_ok() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    static int checked[64] = {};
    int& st = checked[dev & 63];
    if (st == 0) {
        int cc_maj = 0, smem_optin = 0;
        if (cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) cudaGetLastError();
        if (cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
            cudaGetLastError();
        // the binary holds the sm_80+ body (mma.sync m16n8k16, cp.async, ldmatrix), and the block's shared memory fits
        cudaFuncAttributes fa{};
        bool ok = cc_maj >= 8 && smem_optin >= ling::mla_pf::v3::kSmem &&
                  cudaFuncGetAttributes(&fa, mla_pf3_kernel) == cudaSuccess && fa.binaryVersion >= 80;
        if (ok)
            ok = cudaFuncSetAttribute(mla_pf3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      ling::mla_pf::v3::kSmem) == cudaSuccess;
        if (!ok) cudaGetLastError();
        st = ok ? 1 : -1;
    }
    return st > 0;
#endif
}

void mla_pf3(const uint16_t* q_nope16, const uint16_t* q_pe16, const uint16_t* K_nope16, const uint16_t* V16,
             const uint16_t* kpe16, int H, int T, int k0, int BK, int pos0, float scale, float* m, float* l,
             float* o_acc, cudaStream_t s) {
    if (T <= 0 || BK <= 0 || H <= 0) return;
    namespace P3 = ling::mla_pf::v3;
    const dim3 grid((unsigned) ((T + P3::kBQ - 1) / P3::kBQ), (unsigned) H);
    mla_pf3_kernel<<<grid, P3::kThreads, P3::kSmem, s>>>((const __half*) q_nope16, (const __half*) q_pe16,
                                                         (const __half*) K_nope16, (const __half*) V16,
                                                         (const __half*) kpe16, T, k0, BK, pos0, scale, m, l, o_acc);
}

void max_rows_from_bounds(const int* bounds, int n_slots, int* out_dev, cudaStream_t s) {
    max_rows_from_bounds_kernel<<<1, 256, 0, s>>>(bounds, n_slots, out_dev);
}

__global__ void count_ids_kernel(const int* __restrict__ ids, int n, int n_exp, unsigned* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int e = ids[i];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1u);
    }
}

void count_ids(const int* ids, int n, int n_exp, unsigned* cnt, cudaStream_t s) {
    if (n <= 0) return;
    count_ids_kernel<<<(n + 127) / 128, 128, 0, s>>>(ids, n, n_exp, cnt);
}

void fetch_resolve_fast(const int* ids, int T, int n_used, const hy4::k::FetchLayer& fl, const hy4::k::FetchScratch& fs,
                        int k_gpu, bool cache, float decay, cudaStream_t s) {
    fetch_resolve_fast_kernel<<<1, 512, 0, s>>>(ids, T, n_used, fl, fs, k_gpu, cache ? 1 : 0, decay);
}

void fetch_resolve_rows(const int* ids, int T, int n_used, const hy4::k::FetchLayer& fl, const hy4::k::FetchScratch& fs,
                        const ling::sfetch::KTable& kt, cudaStream_t s) {
    fetch_resolve_rows_kernel<<<1, 512, 0, s>>>(ids, T, n_used, fl, fs, kt);
}

void argmax_f32(const float* logits, int n, float* scratch_val, int* scratch_idx, int* out_id, cudaStream_t s) {
    constexpr int kBlocks = 128;
    argmax_stage1_kernel<<<kBlocks, 256, 0, s>>>(logits, n, scratch_val, scratch_idx);
    argmax_stage2_kernel<<<1, 128, 0, s>>>(scratch_val, scratch_idx, kBlocks, out_id);
}

void add_rmsnorm_q8(float* x, const float* a, const float* w, int T, int E, float eps, float* cur_out, int8_t* xq,
                    float* xd, cudaStream_t s) {
    if (T <= 0) return;
    add_rmsnorm_q8_kernel<1><<<(unsigned) T, 512, 0, s>>>(x, a, nullptr, w, E, eps, cur_out, xq, xd);
}

void add2_rmsnorm_q8(float* x, const float* a, const float* b, const float* w, int T, int E, float eps, float* cur_out,
                     int8_t* xq, float* xd, cudaStream_t s) {
    if (T <= 0) return;
    add_rmsnorm_q8_kernel<2><<<(unsigned) T, 512, 0, s>>>(x, a, b, w, E, eps, cur_out, xq, xd);
}

void pack_route_cpu(const int* ids, const float* w, const int* who, int n_used, RoutePack* dst, cudaStream_t s) {
    pack_route_cpu_kernel<<<1, 32, 0, s>>>(ids, w, who, n_used, dst);
}

size_t mla_dec_wmma_part_bytes(int n_head, int max_T) {
    const size_t slots = std::max<size_t>((size_t) kMlaMaxSplits1, (size_t) std::max(1, max_T) * (size_t) kMlaMaxSplitsM);
    return slots * (size_t) n_head * (size_t) kMlaPart * sizeof(float);
}

void mla_dec_wmma_init() {
    (void) mla_dec_dev_sms();
    const int t0 = mla_dec_wmma_tile_ok<0>();
    const int t1 = mla_dec_wmma_tile_ok<1>();
    if (t0 != 0) (void) mla_dec_hg_ok<0>(t0);
    if (t1 != 0) (void) mla_dec_hg_ok<1>(t1);
    // the options' kernels set up here too, before any graph is captured
    const int u0 = mla_dec_tile<0>();
    const int u1 = mla_dec_tile<1>();
    if (u0 != 0 && u0 != t0) (void) mla_dec_hg_ok<0>(u0);
    if (u1 != 0 && u1 != t1) (void) mla_dec_hg_ok<1>(u1);
    if (u0 != 0) (void) mla_dec_hg_blocks_per_sm<0>(u0, false);
    if (u1 != 0) (void) mla_dec_hg_blocks_per_sm<1>(u1, false);
    if (g_mla_opts.kernel == 2) {
        if (mla_dec_i2_ok<0>()) (void) mla_dec_i2_blocks_per_sm<0>();
        if (mla_dec_i2_ok<1>()) (void) mla_dec_i2_blocks_per_sm<1>();
        if (g_mla_opts.unpack == 2 && mla_dec_i2_ok<2>()) (void) mla_dec_i2_blocks_per_sm<2>();
    }
}

void mla_dec_wmma_one_block(bool on) { g_mla_dec_one_block = on; }

void mla_dec_wmma_set_opts(int kernel, int splits, int tile, int combine, int unpack) {
    g_mla_opts.unpack = unpack == 2 ? 2 : 1;
    g_mla_opts.kernel = kernel == 2 ? 2 : 1;
    g_mla_opts.splits = splits == -2 ? -2 : splits < 0 ? -1 : std::min(splits, ling::mla::kMaxSplits1);
    g_mla_opts.tile = (tile == 16 || tile == 32) ? tile : 0;
    g_mla_opts.combine = combine == 2 ? 2 : 1;
}

void mla_dec_wmma_get_opts(int* kernel, int* splits, int* tile, int* combine, int* unpack) {
    if (unpack != nullptr) *unpack = g_mla_opts.unpack;
    if (kernel != nullptr) *kernel = g_mla_opts.kernel;
    if (splits != nullptr) *splits = g_mla_opts.splits;
    if (tile != nullptr) *tile = g_mla_opts.tile;
    if (combine != nullptr) *combine = g_mla_opts.combine;
}

// The LSE combine after either kernel: the default, or the wide one (LING_MLA_COMBINE=2, the same bits) where part
// and ctx are 16-byte aligned (else the default)
static void mla_dec_combine(const float* part, int n_sel_cap, const int* n_sel_dev, int n_skip, int T, int n_head,
                            int tile, int s_max, float* ctx, cudaStream_t s) {
    if (g_mla_opts.combine == 2 && (((uintptr_t) part | (uintptr_t) ctx) & 15u) == 0)
        mla_dec_wide_combine_kernel<<<dim3((unsigned) n_head, (unsigned) T, 2u), 64, 0, s>>>(
            part, n_sel_cap, n_sel_dev, n_skip, T, n_head, tile, s_max, ctx);
    else
        mla_dec_wmma_combine_kernel<<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(
            part, n_sel_cap, n_sel_dev, n_skip, T, n_head, tile, s_max, ctx);
}

// The launch mla_dec_wmma makes for T rows: kernel (0: none, 1: head-group / 8-warp, 2: one-pass), tile, splits
struct MlaDecPlan {
    int kernel = 0;
    int tile = 0;
    int s_max = 0;
    bool hg = false;
    bool halves = false;
};

// Kernel 2's instantiation for a cache: 0 FP16, 1 INT8, 2 INT8 without conversions (LING_MLA_DEC_UNPACK=2)
static int mla_dec_i2_lq(int lat_q8) { return lat_q8 == 0 ? 0 : g_mla_opts.unpack == 2 ? 2 : 1; }

static MlaDecPlan mla_dec_plan(int lat_q8, int T) {
    MlaDecPlan pl;
    const int sms = mla_dec_dev_sms();
    const int lq = mla_dec_i2_lq(lat_q8);
    if (g_mla_opts.kernel == 2 &&
        (lq == 2 ? mla_dec_i2_ok<2>() : lq == 1 ? mla_dec_i2_ok<1>() : mla_dec_i2_ok<0>())) {
        // Kernel 2: a block per split and row; splits by whole waves unless LING_MLA_DEC_SPLITS fixes them
        const int bps = lq == 2   ? mla_dec_i2_blocks_per_sm<2>()
                        : lq == 1 ? mla_dec_i2_blocks_per_sm<1>()
                                  : mla_dec_i2_blocks_per_sm<0>();
        pl.kernel = 2;
        pl.tile = kI2Bk;
        pl.s_max = ling::mla::plan_splits(g_mla_opts, T, 1, sms * bps, sms, true);
        return pl;
    }
    pl.tile = lat_q8 != 0 ? mla_dec_tile<1>() : mla_dec_tile<0>();
    if (pl.tile == 0) return pl;
    pl.kernel = 1;
    pl.hg = !g_mla_dec_one_block && (lat_q8 != 0 ? mla_dec_hg_ok<1>(pl.tile) : mla_dec_hg_ok<0>(pl.tile));
    // Splits: SMs/4 unless LING_MLA_DEC_SPLITS says otherwise (auto: whole waves of resident blocks - the head-group
    // kernel's two blocks per row and split, or the 8-warp kernel's one; ling_mla_plan.hpp)
    int slots = sms;
    if (g_mla_opts.splits < 0 && pl.hg)
        slots = sms * (lat_q8 != 0 ? mla_dec_hg_blocks_per_sm<1>(pl.tile, false)
                                   : mla_dec_hg_blocks_per_sm<0>(pl.tile, false));
    pl.s_max = ling::mla::plan_splits(g_mla_opts, T, pl.hg ? 2 : 1, slots, sms, false);
    // Halves of the context columns as blocks of their own where the head groups alone leave SMs idle (a single
    // row, or a short window, on a large GPU): the same bits, more of the GPU reading the cache
    pl.halves = pl.hg && pl.s_max * T * 2 < sms;
    return pl;
}

bool mla_dec_wmma_plan(int T, int lat_q8, int* kernel, int* tile, int* s_max, int* blocks) {
    const MlaDecPlan pl = mla_dec_plan(lat_q8, T);
    if (kernel != nullptr) *kernel = pl.kernel;
    if (tile != nullptr) *tile = pl.tile;
    if (s_max != nullptr) *s_max = pl.s_max;
    if (blocks != nullptr) *blocks = pl.s_max * T * (pl.kernel == 2 ? 1 : pl.hg ? (pl.halves ? 4 : 2) : 1);
    return pl.kernel != 0;
}

bool mla_dec_wmma(const float* q_abs, const float* q, int q_stride, int q_pe_off, const void* lat, int lat_q8,
                  const uint16_t* k_pe, int n_sel_cap, const int* n_sel_dev, int T, int n_head, int kv_lora,
                  int qk_rope, float scale, float* part, float* ctx, cudaStream_t s, int k_start) {
    if (T <= 0 || n_head != 32 || kv_lora != kMlaLora || qk_rope != 64 || k_start < 0) return false;
    // A window start (k_start): the rows see cache entries k_start .. their length - 1; the kernels take the cache
    // from there and n_skip fewer entries (0: as before)
    const int n_skip = k_start;
    if (k_start > 0) {
        const size_t rec = lat_q8 != 0 ? (size_t) kMlaLora + (size_t) (kMlaLora / 32) * 2 : (size_t) kMlaLora * 2;
        lat = (const uint8_t*) lat + (size_t) k_start * rec;
        k_pe += (size_t) k_start * 64;
    }
    const MlaDecPlan pl = mla_dec_plan(lat_q8, T);
    if (pl.kernel == 0) return false;
    const int s_max = pl.s_max;
    if (pl.kernel == 2) {
        const dim3 grid((unsigned) s_max, (unsigned) T);
        const int lq = mla_dec_i2_lq(lat_q8);
        if (lq == 2)
            mla_dec_i2_kernel<2><<<grid, 256, mla_i2_smem_bytes(), s>>>(q_abs, q, q_stride, q_pe_off, lat, k_pe,
                                                                         n_sel_cap, n_sel_dev, n_skip, T, scale,
                                                                         s_max, part);
        else if (lq == 1)
            mla_dec_i2_kernel<1><<<grid, 256, mla_i2_smem_bytes(), s>>>(q_abs, q, q_stride, q_pe_off, lat, k_pe,
                                                                         n_sel_cap, n_sel_dev, n_skip, T, scale,
                                                                         s_max, part);
        else
            mla_dec_i2_kernel<0><<<grid, 256, mla_i2_smem_bytes(), s>>>(q_abs, q, q_stride, q_pe_off, lat, k_pe,
                                                                         n_sel_cap, n_sel_dev, n_skip, T, scale,
                                                                         s_max, part);
        mla_dec_combine(part, n_sel_cap, n_sel_dev, n_skip, T, n_head, kI2Bk, s_max, ctx, s);
        return true;
    }
    const int tile = pl.tile;
    const bool hg = pl.hg;
    const dim3 grid((unsigned) s_max, (unsigned) T);
    if (hg) {
        // Halves of the context columns as blocks of their own where the head groups alone leave SMs idle (a single
        // row, or a short window, on a large GPU): the same bits, more of the GPU reading the cache
        const bool halves = pl.halves;
        const dim3 grid_hg((unsigned) s_max, (unsigned) T, halves ? 4u : 2u);
#define LING_HG(LQ, TL, NC)     mla_dec_wmma_hg_kernel<LQ, TL, NC><<<grid_hg, 128, mla_hg_smem_bytes<TL>(), s>>>(         q_abs, q, q_stride, q_pe_off, lat, k_pe, n_sel_cap, n_sel_dev, n_skip, T, scale, s_max, part)
        if (tile == 32) {
            if (lat_q8 != 0) { if (halves) LING_HG(1, 32, 2); else LING_HG(1, 32, 1); }
            else { if (halves) LING_HG(0, 32, 2); else LING_HG(0, 32, 1); }
        } else {
            if (lat_q8 != 0) { if (halves) LING_HG(1, 16, 2); else LING_HG(1, 16, 1); }
            else { if (halves) LING_HG(0, 16, 2); else LING_HG(0, 16, 1); }
        }
#undef LING_HG
    } else if (tile == 32) {
        if (lat_q8 != 0)
            mla_dec_wmma_kernel<1, 32><<<grid, 256, mla_wmma_smem_bytes<32>(), s>>>(
                q_abs, q, q_stride, q_pe_off, lat, k_pe, n_sel_cap, n_sel_dev, n_skip, T, scale, s_max, part);
        else
            mla_dec_wmma_kernel<0, 32><<<grid, 256, mla_wmma_smem_bytes<32>(), s>>>(
                q_abs, q, q_stride, q_pe_off, lat, k_pe, n_sel_cap, n_sel_dev, n_skip, T, scale, s_max, part);
    } else {
        if (lat_q8 != 0)
            mla_dec_wmma_kernel<1, 16><<<grid, 256, mla_wmma_smem_bytes<16>(), s>>>(
                q_abs, q, q_stride, q_pe_off, lat, k_pe, n_sel_cap, n_sel_dev, n_skip, T, scale, s_max, part);
        else
            mla_dec_wmma_kernel<0, 16><<<grid, 256, mla_wmma_smem_bytes<16>(), s>>>(
                q_abs, q, q_stride, q_pe_off, lat, k_pe, n_sel_cap, n_sel_dev, n_skip, T, scale, s_max, part);
    }
    mla_dec_combine(part, n_sel_cap, n_sel_dev, n_skip, T, n_head, tile, s_max, ctx, s);
    return true;
}


void kda_prep_window(const float* q_in, const float* k_in, const float* v_in, const float* f_in, const float* conv_q,
                     const float* conv_k, const float* conv_v, float* conv_state, float* conv_bak, const float* ssm_a,
                     float lb, float eps, int W, int n_head, int head_dim, int d_conv, float* q_out, float* k_out,
                     float* v_out, float* g1_out, cudaStream_t s) {
    if (W <= 0) return;
    kda_prep_window_kernel<<<dim3((unsigned) n_head, 4u), 128, 0, s>>>(
        q_in, k_in, v_in, f_in, conv_q, conv_k, conv_v, conv_state, conv_bak, ssm_a, lb, eps, W, n_head, head_dim,
        d_conv, q_out, k_out, v_out, g1_out);
}

void kda_conv_rollback(const float* conv_bak, const float* q_in, const float* k_in, const float* v_in, int a,
                       int n_head, int head_dim, int d_conv, float* conv_state, cudaStream_t s) {
    kda_conv_rollback_kernel<<<dim3((unsigned) n_head, 3u), 128, 0, s>>>(
        conv_bak, q_in, k_in, v_in, a, n_head, head_dim, d_conv, conv_state);
}

void kda_rec_window_q8(const float* q, const float* k, const float* v, const float* g1, const float* beta_raw,
                       const float* state, float* state_tmp, const float* g2, const float* norm_w, float eps, int W,
                       int n_head, int head_dim, int8_t* xq_out, float* xd_out, cudaStream_t s) {
    (void) head_dim;
    if (W <= 0) return;
    kda_rec_window_q8_kernel<<<(unsigned) n_head, 256, 0, s>>>(
        q, k, v, g1, beta_raw, state, state_tmp, g2, norm_w, eps, W, n_head, xq_out, xd_out);
}

void kda_commit_window(const float* k, const float* v, const float* g1, const float* beta_raw, float* state,
                       const float* state_tmp, int a, int W, int n_head, int head_dim, cudaStream_t s) {
    if (a == W) {
        const size_t bytes = (size_t) n_head * (size_t) head_dim * (size_t) head_dim * sizeof(float);
        cudaMemcpyAsync(state, state_tmp, bytes, cudaMemcpyDeviceToDevice, s);
        return;
    }
    kda_replay_state_kernel<<<(unsigned) n_head, 256, 0, s>>>(k, v, g1, beta_raw, state, a, n_head);
}

void pack_route_win_cpu(const int* ids, const float* w, const int* who, int n_ent, RoutePackWin dst, cudaStream_t s) {
    pack_route_win_cpu_kernel<<<1, 32, 0, s>>>(ids, w, who, n_ent, dst.ids, dst.w, dst.who);
}

// ---- part M: the lane doorbell (the protocol: ling_lane_graph.hpp) ----

__global__ void __launch_bounds__(32)
    lane_publish_kernel(const int* __restrict__ ids, const float* __restrict__ w, const int* __restrict__ who, int n_ent,
                        int* p_ids, float* p_w, int* p_who, laneg::Doorbell* db, uint32_t* counter) {
    const int i = threadIdx.x;
    // (host memory over PCIe: the stores are real stores, once each, in order)
    volatile int* v_ids = p_ids;
    volatile float* v_w = p_w;
    volatile int* v_who = p_who;
    for (int j = i; j < n_ent; j += blockDim.x) {   // (n_ent <= the pack's cap: the caller's check)
        v_ids[j] = ids[j];
        v_w[j] = w[j];
        v_who[j] = who[j];
    }
    // every thread's payload stores reach the host before the ring: the fence is each writer's own (a block fence
    // alone would only order them inside the block)
    __threadfence_system();
    __syncthreads();
    if (i == 0) {
        uint32_t g = *counter + 1u;
        if (g == 0u) g = 1u;   // (0 is the protocol's "never published")
        *counter = g;
        *(volatile uint32_t*) &db->ack = 0u;
        *(volatile uint32_t*) &db->rows = 0u;
        __threadfence_system();
        *(volatile uint32_t*) &db->seq = g;
        __threadfence_system();
    }
}

// nanoseconds on the card (the SM clock where the global timer is missing: the bound is a backstop, not a
// measurement).  HIP has neither the asm nor the same timer, so its bound is in cycles.
__device__ __forceinline__ unsigned long long lane_now_ns() {
#if defined(MAYA_USE_HIP)
    return clock64();
#else
    unsigned long long t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

__global__ void __launch_bounds__(32) lane_wait_kernel(const volatile uint32_t* ack, uint32_t* err,
                                                       unsigned long long timeout_ns) {
    const unsigned long long t0 = timeout_ns != 0ull ? lane_now_ns() : 0ull;
    while (*ack < laneg::kAcked) {
        // a poll every microsecond: a mapped read is a PCIe transaction, and a tight loop would spend the link the
        // lane's own rows travel over.  The first read finds a finished lane at once, so a short wait costs nothing.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(1000);
#endif
        if (timeout_ns != 0ull && lane_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;   // (mapped: the host fails the window instead of hanging on it)
            break;
        }
    }
    __threadfence_system();
}

// `src` is the lane's rows in mapped host memory, rewritten by the host between two replays of the same graph: read
// through volatile (no __restrict__ const, so no read-only/non-coherent load and no cached line from the last
// window), after the rows word that says they are there.
__global__ void __launch_bounds__(256) lane_add_rows_kernel(float* __restrict__ dst, const volatile float* src,
                                                            const uint32_t* rows, int n) {
    if (blockIdx.x >= *(const volatile uint32_t*) rows) return;   // (the lane answered this row, or not)
    const size_t off = (size_t) blockIdx.x * (size_t) n;
    float* d = dst + off;
    const volatile float* s = src + off;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = d[i] + s[i];
}

void lane_publish(const int* ids, const float* w, const int* who, int n_ent, RoutePackWin pack, laneg::Doorbell* db,
                  uint32_t* counter, cudaStream_t s) {
    lane_publish_kernel<<<1, 32, 0, s>>>(ids, w, who, n_ent, pack.ids, pack.w, pack.who, db, counter);
}

void lane_wait(const uint32_t* ack, uint32_t* err, unsigned long long timeout_ns, cudaStream_t s) {
    lane_wait_kernel<<<1, 1, 0, s>>>(ack, err, timeout_ns);
}

void lane_add_rows(float* dst, const float* src, const uint32_t* rows, int n, int max_rows, cudaStream_t s) {
    if (max_rows <= 0 || n <= 0) return;
    lane_add_rows_kernel<<<max_rows, 256, 0, s>>>(dst, src, rows, n);
}

#if !defined(MAYA_USE_HIP)
namespace {
// cuStreamWaitValue32 from the driver (no link to libcuda): nullptr where the driver or the runtime has none
using CuWait32 = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
CuWait32 cu_wait32() {
    static const CuWait32 f = []() -> CuWait32 {
#if CUDART_VERSION >= 12050
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            fp = nullptr;
        return (CuWait32) fp;
#else
        return nullptr;
#endif
    }();
    return f;
}
}  // namespace
#endif

#if !defined(MAYA_USE_HIP)
namespace {
using CuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);
CuDeviceGetAttribute cu_dev_attr() {
    static const CuDeviceGetAttribute f = []() -> CuDeviceGetAttribute {
#if CUDART_VERSION >= 12050
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuDeviceGetAttribute", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            fp = nullptr;
        return (CuDeviceGetAttribute) fp;
#else
        return nullptr;
#endif
    }();
    return f;
}
}  // namespace
#endif

bool lane_stream_wait_attr(int dev) {
#if defined(MAYA_USE_HIP)
    (void) dev;
    return false;
#else
    const CuDeviceGetAttribute f = cu_dev_attr();
    if (f == nullptr) return false;
    int nor = 0, nor1 = 0;
    const bool a = f(&nor, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR, (CUdevice) dev) == CUDA_SUCCESS;
    const bool b = f(&nor1, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1, (CUdevice) dev) == CUDA_SUCCESS;
    return (a && nor != 0) || (b && nor1 != 0);
#endif
}

bool lane_stream_wait(const uint32_t* ack_dev, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    (void) ack_dev;
    (void) s;
    return false;
#else
    const CuWait32 f = cu_wait32();
    if (f == nullptr) return false;
    // GEQ is the driver's cyclic compare: (int32_t)(*addr - value) >= 0, which `ack >= 1` survives on a 0/1 word
    return f((CUstream) s, (CUdeviceptr) ack_dev, (cuuint32_t) laneg::kAcked, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS;
#endif
}

bool lane_stream_wait_ok(uint32_t* ack_dev, cudaStream_t stream) {
#if defined(MAYA_USE_HIP)
    (void) ack_dev;
    (void) stream;
    return false;
#else
    if (ack_dev == nullptr || stream == nullptr || cu_wait32() == nullptr) return false;
    cudaGraph_t g = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();   // (not a capture: the driver refuses it, the spin kernel is the wait)
        return false;
    }
    const bool issued = lane_stream_wait(ack_dev, stream);
    const cudaError_t e = cudaStreamEndCapture(stream, &g);
    size_t nodes = 0;
    if (g != nullptr) {
        if (cudaGraphGetNodes(g, nullptr, &nodes) != cudaSuccess) nodes = 0;
        cudaGraphDestroy(g);
    }
    if (e != cudaSuccess) (void) cudaGetLastError();
    return issued && e == cudaSuccess && nodes > 0;   // (no node: the driver dropped the wait - never use it)
#endif
}

void top1_prob_f32(const float* logits, int n, float* scratch_val, int* scratch_idx, float* out_pair, cudaStream_t s) {
    constexpr int kBlocks = 128;
    top1_prob_s1_kernel<<<kBlocks, 256, 0, s>>>(logits, n, scratch_val, scratch_idx);
    top1_prob_s2_kernel<<<1, 128, 0, s>>>(scratch_val, scratch_idx, kBlocks, out_pair);
}

void argmax_rows_f32(const float* logits, int W, int n, float* scratch_val, int* scratch_idx, int* out_ids,
                     cudaStream_t s) {
    constexpr int kBlocks = 128;
    for (int t = 0; t < W; ++t) {
        argmax_stage1_kernel<<<kBlocks, 256, 0, s>>>(logits + (size_t) t * n, n, scratch_val, scratch_idx);
        argmax_stage2_kernel<<<1, 128, 0, s>>>(scratch_val, scratch_idx, kBlocks, out_ids + t);
    }
}

void sample_rows(const float* lg, int rows, int V, const ling::sample::Params& p, sample::Row* out, cudaStream_t s) {
    if (rows <= 0 || V <= 0) return;
    sample_rows_kernel<<<(unsigned) rows, 1024, 0, s>>>(lg, V, p, out);
}

void store_hring(const float* src, int W, int E, float* ring, int R, int pos0, cudaStream_t s) {
    if (W <= 0) return;
    store_hring_kernel<<<dim3((unsigned) ((E + 255) / 256), (unsigned) W), 256, 0, s>>>(src, E, ring, R, pos0);
}

void set_step(int* d_step, int tok, int pos, int n_kv, int rope_delta, cudaStream_t s) {
    set_step_kernel<<<1, 1, 0, s>>>(d_step, tok, pos, n_kv, rope_delta);
}

void set_step_win(int* d_step, int* d_tok, int* d_pos, const int* tokens, int W, int pos0, int rope_delta,
                  cudaStream_t s) {
    StepWinToks ts{};   // (the rows past W stay 0, as the four arguments' did)
    W = std::max(1, std::min(W, kStepWinMax));
    for (int i = 0; i < W; ++i) ts.t[i] = tokens[i];
    set_step_win_kernel<<<1, 1, 0, s>>>(d_step, d_tok, d_pos, ts, W, pos0, rope_delta);
}

void q8k_rows(const float* x, int rows, int k, int8_t* xq, float* xd, cudaStream_t s) {
    if (rows <= 0 || k <= 0) return;
    q8k_rows_kernel<<<dim3((unsigned) (k / 256), (unsigned) rows), 256, 0, s>>>(x, k, xq, xd);
}

namespace {
__global__ void ref_add_kernel(float* x, const float* a, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] + a[i] + (b ? b[i] : 0.0f);
}
__global__ void ref_rmsnorm_q8_kernel(const float* x, const float* w, int E, float eps, float* cur_out, int8_t* xq,
                                      float* xd) {
    __shared__ float s_sum[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float xv[8], wv[8];
    float ss = 0.0f;
    const int n_iter = (E + 511) >> 9;
    for (int j = 0; j < n_iter; ++j) {
        const int i = tid + j * 512;
        if (i < E) {
            xv[j] = x[i];
            wv[j] = w[i];
            ss += xv[j] * xv[j];
        }
    }
    ss = warp_sum_f(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid < 16) {
        float v = s_sum[tid];
        for (int o = 8; o > 0; o >>= 1) v += lanes16_xor_f(v, o);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float) E + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int j = 0; j < n_iter; ++j) {
        const int i = tid + j * 512;
        if (i < E) {
            const float o = xv[j] * inv * wv[j];
            if (cur_out) cur_out[i] = o;
            q8_store_warp(o, (size_t) i, xq, xd);
        }
    }
}
__global__ void ref_swiglu_unfused_kernel(const float* g, const float* u, int n, float limit, float* h_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float act = g[i] * sigmoid_exact(g[i]);
    float uv = u[i];
    if (limit > 0.0f) {
        if (act > limit) act = limit;
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    h_out[i] = act * uv;
}
__global__ void ref_q8_kernel(const float* h, int n, int8_t* xq, float* xd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q8_store_warp(h[i], (size_t) i, xq, xd);
}
}  // namespace

bool verify_fused_kernels(cudaStream_t s, std::string& err) {
    constexpr int E = 2560, FE = 768;
    const float eps = 1e-6f;
    float *dx1 = nullptr, *dx2 = nullptr, *da = nullptr, *db = nullptr, *dw = nullptr;
    float *dc1 = nullptr, *dc2 = nullptr, *dd1 = nullptr, *dd2 = nullptr;
    int8_t *dq1 = nullptr, *dq2 = nullptr;
    auto cleanup = [&] {
        cudaFree(dx1); cudaFree(dx2); cudaFree(da); cudaFree(db); cudaFree(dw);
        cudaFree(dc1); cudaFree(dc2); cudaFree(dd1); cudaFree(dd2);
        cudaFree(dq1); cudaFree(dq2);
    };
    auto alloc = [&](void** p, size_t n) -> bool { return cudaMalloc(p, n) == cudaSuccess; };
    if (!alloc((void**) &dx1, E * 4) || !alloc((void**) &dx2, E * 4) || !alloc((void**) &da, E * 4) ||
        !alloc((void**) &db, E * 4) || !alloc((void**) &dw, E * 4) || !alloc((void**) &dc1, E * 4) ||
        !alloc((void**) &dc2, E * 4) || !alloc((void**) &dd1, (E / 32) * 4) || !alloc((void**) &dd2, (E / 32) * 4) ||
        !alloc((void**) &dq1, E) || !alloc((void**) &dq2, E)) {
        cleanup();
        err = "verify_fused_kernels: cudaMalloc failed";
        return false;
    }
    std::vector<float> hx(E), ha(E), hb(E), hw(E);
    for (int i = 0; i < E; ++i) {
        hx[i] = sinf((float) i * 0.13f) * 2.5f;
        ha[i] = cosf((float) i * 0.27f) * 1.7f;
        hb[i] = sinf((float) i * 0.41f + 0.5f) * 0.9f;
        hw[i] = 0.8f + 0.4f * cosf((float) i * 0.09f);
    }
    cudaMemcpyAsync(dx1, hx.data(), E * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(dx2, hx.data(), E * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(da, ha.data(), E * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(db, hb.data(), E * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(dw, hw.data(), E * 4, cudaMemcpyHostToDevice, s);

    // 1. add_rmsnorm_q8 vs unfused add + rmsnorm_q8
    add_rmsnorm_q8(dx1, da, dw, 1, E, eps, dc1, dq1, dd1, s);
    ref_add_kernel<<<(E + 255) / 256, 256, 0, s>>>(dx2, da, nullptr, E);
    ref_rmsnorm_q8_kernel<<<1, 512, 0, s>>>(dx2, dw, E, eps, dc2, dq2, dd2);
    std::vector<float> rx1(E), rx2(E), rc1(E), rc2(E), rd1(E / 32), rd2(E / 32);
    std::vector<int8_t> rq1(E), rq2(E);
    cudaMemcpyAsync(rx1.data(), dx1, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rx2.data(), dx2, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rc1.data(), dc1, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rc2.data(), dc2, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rd1.data(), dd1, (E / 32) * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rd2.data(), dd2, (E / 32) * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rq1.data(), dq1, E, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rq2.data(), dq2, E, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    if (std::memcmp(rx1.data(), rx2.data(), E * 4) != 0 || std::memcmp(rc1.data(), rc2.data(), E * 4) != 0 ||
        std::memcmp(rq1.data(), rq2.data(), E) != 0 || std::memcmp(rd1.data(), rd2.data(), (E / 32) * 4) != 0) {
        cleanup();
        err = "verify_fused_kernels: add_rmsnorm_q8 bit mismatch vs unfused reference";
        return false;
    }

    // 2. add2_rmsnorm_q8 vs unfused add2 + rmsnorm_q8
    cudaMemcpyAsync(dx1, hx.data(), E * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(dx2, hx.data(), E * 4, cudaMemcpyHostToDevice, s);
    add2_rmsnorm_q8(dx1, da, db, dw, 1, E, eps, dc1, dq1, dd1, s);
    ref_add_kernel<<<(E + 255) / 256, 256, 0, s>>>(dx2, da, db, E);
    ref_rmsnorm_q8_kernel<<<1, 512, 0, s>>>(dx2, dw, E, eps, dc2, dq2, dd2);
    cudaMemcpyAsync(rx1.data(), dx1, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rx2.data(), dx2, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rc1.data(), dc1, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rc2.data(), dc2, E * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rd1.data(), dd1, (E / 32) * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rd2.data(), dd2, (E / 32) * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rq1.data(), dq1, E, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rq2.data(), dq2, E, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    if (std::memcmp(rx1.data(), rx2.data(), E * 4) != 0 || std::memcmp(rc1.data(), rc2.data(), E * 4) != 0 ||
        std::memcmp(rq1.data(), rq2.data(), E) != 0 || std::memcmp(rd1.data(), rd2.data(), (E / 32) * 4) != 0) {
        cleanup();
        err = "verify_fused_kernels: add2_rmsnorm_q8 bit mismatch vs unfused reference";
        return false;
    }

    // 3. swiglu_clamp_out vs unfused swiglu + q8_store
    swiglu_clamp_out(da, db, 1, FE, 5.0f, dc1, dq1, dd1, nullptr, s);
    ref_swiglu_unfused_kernel<<<(FE + 255) / 256, 256, 0, s>>>(da, db, FE, 5.0f, dc2);
    ref_q8_kernel<<<(FE + 255) / 256, 256, 0, s>>>(dc2, FE, dq2, dd2);
    cudaMemcpyAsync(rc1.data(), dc1, FE * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rc2.data(), dc2, FE * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rd1.data(), dd1, (FE / 32) * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rd2.data(), dd2, (FE / 32) * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rq1.data(), dq1, FE, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(rq2.data(), dq2, FE, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    if (std::memcmp(rc1.data(), rc2.data(), FE * 4) != 0 || std::memcmp(rq1.data(), rq2.data(), FE) != 0 ||
        std::memcmp(rd1.data(), rd2.data(), (FE / 32) * 4) != 0) {
        cleanup();
        err = "verify_fused_kernels: swiglu_clamp_out bit mismatch vs unfused reference";
        return false;
    }

    cleanup();
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace ling::k


