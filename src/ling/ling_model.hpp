// src/ling/ling_model.hpp - Ling-3.2-air (llama.cpp bailingmoe3) inference engine.
// Supports 1..N GPUs (layer split with verified peer copies), adaptive per-expert VRAM/RAM/NVMe-SSD tiers,
// GPU PCIe fetch (CUDA-graphable), AVX2 CPU lane with GPU-parity mode, double-buffered batched prefill,
// FP16 / INT8 MLA latent KV cache up to 262K context, persistent restore points, vision, and blk.42 MTP + lookup.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "hy4_kernels.cuh"
#include "hy4_lane.hpp"
#include "ling_cache_policy.hpp"
#include "ling_kernels.cuh"
#include "ling_lane_graph.hpp"
#include "ling_pf_stream.hpp"
#include "ling_prof.hpp"
#include "ling_promo.hpp"
#include "ling_restore.hpp"
#include "ling_sparse_fetch.hpp"
#include "ling_sys.hpp"
#include "ling_vision.hpp"

namespace maya {
class GgufFile;
struct TensorInfo;
}

namespace ling {

class GgufSet;   // ling_model.cu: a GGUF whole or in llama.cpp's shards
struct LaneLauncher;   // ling_model.cu: --lane-graph's graph-launch thread (a launch may block until the card is idle)

// Recoverable request-scoped routing/input error (fails the request, engine stays alive).
struct RouteError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Fatal sticky GPU error (names the first faulting kernel; engine exits cleanly for server restart).
struct GpuFaultError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class OffloadMode {
    kAuto = 0,   // measured per-PC split between GPU PCIe fetch, mix, and CPU lane
    kGpu  = 1,   // GPU adaptive VRAM cache + GPU fetch_copy (CUDA graph)
    kMix  = 2,   // GPU adaptive VRAM cache + up to mix_k_gpu misses on GPU + CPU lane for rest
    kCpu  = 3,   // GPU VRAM hits + CPU lane for all misses (no pinning required)
};

struct Config {
    int n_layers = 0;        // trunk blocks (block_count - nextn)
    int n_layer_all = 0;     // including MTP block
    int n_nextn = 0;
    int n_embd = 0, n_head = 0, vocab = 0;
    int ctx_train = 262144;  // bailingmoe3.context_length from GGUF
    int eos_id = -1;
    std::vector<int> stop_ids;  // EOS / EOT ids read from GGUF metadata & vocab
    bool is_stop_id(int tok) const {
        for (int s : stop_ids) if (s == tok) return true;
        return false;
    }
    float eps = 1e-6f;
    bool kda[64] = {};       // head_count_kv[il] == 0
    int d_conv = 0, kda_head = 0;
    float kda_lb = 0.0f;
    int kv_lora = 0, n_rot = 0, qk_head = 0, v_head = 0, qk_nope = 0;
    float rope_base = 0.0f;
    int n_expert = 0, n_used = 0, n_group = 0, n_group_used = 0;
    int n_ff = 0, n_ff_exp = 0, n_ff_shexp = 0, n_dense_lead = 0;
    float w_scale = 0.0f;
    bool w_norm = false;
    float clamp_exp[64] = {}, clamp_shexp[64] = {};
    int d_inner() const { return n_head * kda_head; }
};

struct Options {
    int ctx = 8192;
    int prefill_chunk = 2048;        // 1: token-by-token prefill; >1: attention/tile chunk size
    int prefill_block = 0;           // <= 0: derive from GPU VRAM pool & expert count; > 0: explicit macro-block cap
    bool ep_prefill = false;         // opt-in multi-GPU EP prefill relay
    double expert_vram_gib = -1.0;   // < 0: free VRAM minus headroom per GPU
    double kv_reuse_gib = -1.0;     // -1: automatic headroom, >=0: explicit per-GPU cap
    double reserve_gb = 0.0;         // extra VRAM held free per GPU (also used for 8/12/16 GB emulation)
    double pin_ram_gib = -1.0;       // < 0: derive from host available RAM; 0: off; > 0: explicit cap in GiB
    double ram_cap_gib = -1.0;       // < 0: auto (avail - 8 GiB); >= 0: cap RAM expert tier (remainder goes to NVMe SSD)
    std::vector<int> gpus = {0};     // CUDA device ordinals (layer split when size > 1)
    bool auto_sort_gpus = true;      // sort GPUs non-display & larger VRAM first by default (--no-auto-sort-gpus opts out)
    OffloadMode offload = OffloadMode::kAuto;
    int mix_k_gpu = 1;               // in kMix mode, max misses fetched on GPU per layer
    int cpu_threads = -1;            // hy4::Lane threads (-1: physical cores in affinity mask - 2)
    bool kv_q8 = false;              // INT8 MLA latent cache (672 B/layer/tok vs 1152 B FP16)
    bool use_graph = true;           // CUDA graph for single-token / windowed decode
    bool cache_warm = true;          // warm VRAM expert cache from prompt routing frequencies
    bool no_promo = false;           // disable per-token async VRAM promotions (for isolated placement checks)
    bool onepass_cuts = false;       // --onepass-cuts: the serve loop's restore points are copied out inside one prefill
                                     // pass (same chunks as the cut-by-cut calls) instead of one prefill call per cut
    cpol::Opts cpol;                 // the cache's placement rules (ling_cache_policy.hpp): --warm-min-tokens,
                                     // --warm-blend, --promo-hyst, --promo-margin, --promo-decay, --promo-budget;
                                     // the defaults are the engine as before
    int profile_save_every = 0;      // --profile-save-every N: --profile-out is written after every N serve requests
    bool host_sparse = false;        // --host-sparse: a RAM-tier layer keeps only its experts outside VRAM in RAM
                                     // (plus one spare slot); a VRAM expert that is evicted is copied back from VRAM
    // --sparse-fetch off|gpu|mix[:k] (part Y, ling_sparse_fetch.hpp): the misses of the --host-sparse layers also over the
    // GPU fetch from their host slots - gpu: all of them (no lane, decode graph allowed), mix: per layer and window the
    // k experts with the most rows (k planned from the calibration's ms per expert and --sparse-fetch-dram-gbs, or
    // fixed), the rest on the lane.  The host promotes those layers (three-phase slot protocol).  off: as before.
    sfetch::Opt sparse_fetch;
    bool sparse_fetch_given = false;   // (the option was given, also as off: the STAT line carries the sf_ fields)
    double sparse_fetch_dram_gbs = 0.0;   // what lane and fetch can draw from DRAM together (0: no limit in the plan)
    int promote_async = 0;           // --promote-async N: a CPU-lane promotion is copied into one of N spare VRAM
                                     // buffers a GPU (the victim stays resident meanwhile) and switched in between
                                     // tokens; also under --repeatable (bit-identical: only where an expert is read
                                     // from changes). 0: off (the single-slot promotion as before)
    int lookup_min_gram = 2;
    bool lookup_gate = false;
    int lookup_window = -1;          // --lookup-window N|all (H5-B): the lookup over the index (SuffixIndex), matches
                                     // starting in the last N positions (0: all); -1: the scan over 16384, as before
    int lookup_maxk = 0;             // --lookup-maxk N: the index's longest match (up to 64 tokens) and drafts of
                                     // clamp(L / 4, 3, N) tokens; 0: the scan's rule and 3 drafts
    int win_cap = 4;                 // a verify window's rows the decode buffers hold (4 .. kMaxWinCap): 8 with
                                     // --lookup-maxk above 3 (H5-B), else 4 - the buffers and the VRAM plan as before
    int mtp_window = 0;
    bool mtp_catchup_kv = false;
    bool load_mtp = false;           // also load blk.<n_layers> MTP block
    bool mtp_ram = false;            // --mtp-ram: the MTP block's experts in host RAM, their VRAM for the trunk slots
    // part W (ling_vram_plan.hpp): --vram-ledger prints the device allocations with their lifetime once at the start;
    // --pf-scratch-borrow lends the prompt's large scratch (and the drafter's catch-up buffers) from the expert pool's
    // tail for each prompt instead of keeping it in VRAM (the pool gets those bytes as slots); --decode-slack-mib N
    // sets what the last pool planner leaves free (-1: today's 1.25 / 0.75 GiB).  Defaults: as before.
    bool vram_ledger = false;
    bool pf_scratch_borrow = false;
    int decode_slack_mib = -1;
    bool thp = false;                // --thp: the host expert arena in transparent huge pages (MADV_HUGEPAGE)
    bool repeatable = false;         // --repeatable only: same answers for 1 or N GPUs and any VRAM/CPU expert split (Q8_K lane parity, no fused cross-layer norm); a normal run can differ in the last digit between 1 and N GPUs
    bool lane_parity = false;        // CPU = GPU Q8_K per-256 rounding & exact warp-lane reduction
    bool lane_mixed = false;         // --lane-mixed: a layer whose gate and up experts are of different types (Maya-L's
                                     // layers 8-11: gate IQ3_XXS, up IQ3_S) runs its experts outside VRAM on the CPU lane,
                                     // each matrix with its own rows; off: the GPU fetch from pinned RAM, as before
    // --pf-prestream: a prompt block's next MoE layer's non-resident experts are copied into a VRAM pool (up to
    // --pf-prestream-gib per GPU, taken before the K/V tile store) while this layer's last sets, the next attention
    // and its router run; its sets then take them VRAM -> VRAM (bit-identical: only where the bytes come from changes).
    // Blocks of fewer than --pf-prestream-min tokens do not stream ahead.  Off: as before.
    bool pf_prestream = false;
    double pf_prestream_gib = 0.5;
    int pf_prestream_min = 256;
    // --pf-hybrid: a block of 49..--pf-hybrid-max tokens gives the misses with the fewest rows to the CPU lane (the
    // decode lane's numerics) while the GPU streams the others, when the planner (ling_pf_stream.hpp) models at
    // least --pf-hybrid-gain less time; --pf-hybrid-rates sets its starting rates.  Off: as before.
    bool pf_hybrid = false;
    int pf_hybrid_max = 4096;
    double pf_hybrid_gain = 0.05;
    pfstream::Rates pf_rates;
    int lookahead = -1;              // -1: auto (measure & keep if faster), 0: off, 1: on
    bool direct_io = false;          // buffered SSD reads by default (wins on NVMe under cgroup caps); --direct opts in
    bool recalibrate = false;        // ignore cached per-PC calibration and re-measure
    bool no_profile = false;         // disable default expert placement profile
    std::string profile_path;        // binary LNGP expert profile path
    std::string profile_out;         // optional output path to save accumulated routing profile
    double profile_accumulate = 0.0; // --profile-accumulate TOKENS: --profile-out keeps what it held (decaying with a
                                     // half-life of TOKENS routed tokens) and adds this run's counts; 0 = off (the
                                     // file holds only this run's counts, as before)
    bool profile_readonly = false;   // --profile-readonly / LING_PROFILE_READONLY=1: --profile-out is ignored (a
                                     // measurement uses the profile and never writes it)
    std::string cal_file;            // keyed per-PC calibration file (default data/ling-calibration.txt)
    std::string restore_dir;         // opt-in directory for persistent disk restore points (empty = OFF by default)
    size_t restore_dir_max_mb = 2048; // total disk cap for restore_dir in MiB (oldest .lingrp evicted)
    size_t restore_ram_mib = 2048;   // hard RAM cap for the in-memory restore points in MiB (0: off; oldest dropped first)
    bool restore_dedup = false;      // --restore-dedup: the ring's MLA rows as content-keyed blocks (ling_snapblocks.hpp),
                                     // shared by the points that cover them; the budget counts unique bytes and the
                                     // points are weighed (shared start and longest prefix spared, covered marks first)
    std::string seam_dir;
    std::string mmproj_path;
    bool lane_graph = false;         // --lane-graph: a window's whole layer run is ONE graph, and a layer's CPU lane
                                     // sits behind a doorbell in mapped memory instead of a D2H sync + H2D copy on
                                     // the host (ling_lane_graph.hpp). Off: the layer chain waits on the host as before.
};

struct TierStats {
    unsigned long long picks = 0;
    unsigned long long vram_hits = 0;
    unsigned long long copied = 0;
    unsigned long long zero_copy = 0;
    unsigned long long cpu_lane = 0;
    unsigned long long admitted = 0;
    unsigned long long ram_fetch = 0;
    unsigned long long ssd_fetch = 0;
    unsigned long long graph_captures = 0;
    unsigned long long launches_per_tok = 0;
    unsigned long long promo_async_issued = 0;    // --promote-async: copies started into a spare buffer
    unsigned long long promo_async_switched = 0;  //  switched in between tokens
    unsigned long long promo_async_dropped = 0;   //  dropped (the tables had changed; VRAM untouched)
    unsigned long long promo_async_no_buf = 0;    //  not started: every spare buffer of the GPU in flight
    // --lane-graph: windows run as one graph with the CPU lane behind doorbells, the doorbells the lane answered, the
    // ones the card's bounded wait gave up on, and the waits that were a captured stream wait (else a spin kernel)
    unsigned long long lane_graph_windows = 0;
    unsigned long long lane_graph_served = 0;
    unsigned long long lane_graph_timeouts = 0;
    unsigned long long lane_graph_stream_waits = 0;
    // --sparse-fetch: the host-sparse layers' misses fetched by the GPU / computed by the lane (experts a layer and
    // window), and the rates measured: the lane's bytes over its time, the sampled fetch copies' bytes over theirs
    unsigned long long sf_fetch = 0, sf_lane = 0;
    double sf_lane_bytes = 0.0, sf_lane_ms = 0.0, sf_fetch_bytes = 0.0, sf_fetch_ms = 0.0;
    unsigned long long lane_graph_save_waits = 0;   // (part X) the lane waited for a victim's RAM save (should be 0)
};

class Model {
public:
    Model(const std::string& path, const Options& opt);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Config& cfg() const { return c_; }
    const std::string& info() const { return info_; }
    const std::string& start_plan_line() const { return start_plan_line_; }
    const std::string& cal_key_str() const { return cal_key_; }
    const std::string& cal_file_path() const { return cal_file_; }
    const std::string& gguf_path() const { return gguf_path_; }
    const Options& opts() const { return o_; }
    int output_dev() const { return gpus_.back().dev; }
    cudaStream_t output_stream() const { return gpus_.back().s; }
    bool has_mtp() const { return mtp_loaded_; }
    // --sparse-fetch: the mode in effect (off when no host-sparse layer takes it, whatever was asked)
    sfetch::Mode sparse_fetch_mode() const { return sf_on_ ? o_.sparse_fetch.mode : sfetch::Mode::kOff; }
    bool kv_q8() const { return o_.kv_q8; }
    const float* last_h_nextn() const { return gpus_.back().hn; }
    double last_warm_s() const { return last_warm_s_; }
    int cpu_threads_used() const { return lane_ ? lane_->threads() + 1 : 0; }
    double pcie_share() const { return pcie_share_; }
    const std::string& cal_file() const { return cal_file_; }
    const std::string& cal_key() const { return cal_key_; }
    int cpu_threads() const { return o_.cpu_threads; }
    bool direct_io_active() const {   // every shard's reader (a shard can fall back to buffered reads on its own)
        return !ssd_readers_.empty() && std::all_of(ssd_readers_.begin(), ssd_readers_.end(),
                                                    [](const auto& r) { return r->direct_active(); });
    }
    bool lookahead_active() const { return lookahead_on_; }
    double kv_gb() const { return total_kv_gb_; }
    double vram_gb() const { return total_vram_gb_; }
    double ram_gb() const { return total_ram_gb_; }
    double ssd_gb() const { return total_ssd_gb_; }
    size_t experts_all() const { return total_experts_; }
    size_t experts_vram() const { return total_vram_experts_; }
    size_t experts_ram() const { return total_ram_experts_; }
    size_t experts_ssd() const { return total_ssd_experts_; }
    int active_offload_mode() const { return (int) active_offload_; }

    // Wait for background library/kernel warmup to complete (idempotent, called automatically before compute).
    void wait_warmup();

    struct Image {
        int64_t start = 0;
        int width = 0;
        int height = 0;
        std::vector<float> rows;
    };
    const VisionGeo* vision() const { return (vision_ && vision_->loaded()) ? &vision_->geo() : nullptr; }
    const char* vision_room() const;
    size_t vision_room_bytes() const { return (vision_ && vision_->loaded()) ? vision_->max_room_bytes() : 0; }
    bool encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& out_rows, std::string& err);
    bool vlend(size_t& lent_mib, std::string& err);
    bool vreclaim(std::string& err);
    bool is_vlent() const { return vlent_; }
    void set_images(std::vector<Image> imgs);
    int rope_delta() const { return rope_delta_; }
    void set_rope_delta(int d) { rope_delta_ = d; }
    int max_ctx() const { return o_.ctx; }
    int prefill_block() const { return prefill_block_; }
    size_t kda_snapshot_bytes() const;
    // What the prompt path holds on the host right now (the drafter's segments and its token list); LING_MEMTRACE
    // prints it next to the restore points' bytes, so a long run's growth can be attributed.
    size_t prompt_host_bytes() const {
        return mtp_pf_h_host_.size() * sizeof(float) + mtp_tokens_.size() * sizeof(int);
    }
    int prefill_chunk_size() const { return gpus_.empty() ? o_.prefill_chunk : gpus_[0].pf_cap; }

    using KdaSnapshot = sys::RestoreSnapshotData;
    const sys::RestoreExpect& restore_expect() const { return restore_expect_; }
    // A restore point inside one prefill pass (--onepass-cuts): `rel` is its position relative to the call's first
    // token; with `want` every KDA layer's state and conv state are copied out after the chunk that ends there
    // (`taken` once the whole pass ran). Its MLA rows need no copy: rows below the cut are final in the cache.
    struct CutCapture {
        int rel = 0;
        bool want = false;
        bool taken = false;
        int rope_delta = 0;
        std::vector<std::vector<float>> states, convs;
    };
    // Whether the next prefill can take cuts: the batched path, no image in it and no M-RoPE offset
    bool prefill_cuts_ok() const;
    // With `from`: the KDA states are taken (moved) from a capture instead of read from the live layers.  With
    // `with_mla` false (--restore-dedup) the MLA rows are left to copy_mla_rows, which copies only the blocks the ring
    // does not hold yet.
    void save_kda_snapshot(KdaSnapshot& snap, const std::vector<int>& tokens,
                           const std::vector<std::pair<int64_t, uint64_t>>& pics, CutCapture* from = nullptr,
                           bool with_mla = true) const;
    // The MLA rows of the tokens [t0, t1) of every MLA layer, into buffers cut to that range (--restore-dedup's blocks)
    void copy_mla_rows(std::vector<std::vector<uint8_t>>& lat, std::vector<std::vector<uint16_t>>& kpe, size_t t0,
                       size_t t1) const;
    void restore_kda_snapshot(const KdaSnapshot& snap);
    // A span of one point's rows as its blocks hold them (per MLA layer, (t1 - t0) rows)
    struct MlaRowSpan {
        size_t t0 = 0, t1 = 0;
        const std::vector<std::vector<uint8_t>>* lat = nullptr;
        const std::vector<std::vector<uint16_t>>* kpe = nullptr;
    };
    // restore_kda_snapshot for a point whose MLA rows are the given spans, in token order (--restore-dedup): every
    // layer's cache gets the same bytes at the same offsets, block by block, without assembling one host buffer first
    void restore_kda_snapshot_blocks(const KdaSnapshot& snap, const std::vector<MlaRowSpan>& spans);
    // Moves whenever the cache's MLA rows below the live end may stop being the bytes they were (reset, a restore):
    // a host copy of rows [0, n) taken at epoch e is byte-identical to the card's rows [0, n) while the epoch is still e
    // (prefill and decode only ever write at or past their first position).  --restore-dedup shares blocks by it.
    uint64_t rows_epoch() const { return rows_epoch_; }
    bool save_restore_disk(const KdaSnapshot& snap, const std::string& dir, std::string& err) const;
    bool load_restore_disk(const std::string& dir, std::vector<KdaSnapshot>& out,
                           std::vector<std::string>* skipped_logs = nullptr) const;
    bool save_profile_now(const std::string& path, std::string& err) const;
    // The GPU-fetch layers' device routing counts (mixed gate/up types) into profile_counts; before a save.
    void flush_dev_profile();

    void reset();

    const float* step(int token, int pos);

    const float* prefill(const int* tokens, int n, int pos0, std::vector<float>* all_logits_host = nullptr,
                         const std::function<bool(int, int)>& on_progress = nullptr,
                         const std::atomic<bool>* stop_flag = nullptr, std::vector<CutCapture>* cut_caps = nullptr);

    const float* mtp_step(const float* h_nextn_dev, int next_token, int pos);
    void mtp_prepare(const float* h_nextn_dev, int next_token, int pos);
    void mtp_kv_row(const float* h_nextn_dev, int next_token, int pos);

    static constexpr int kMaxWin = 4;      // a verify window's rows by default (the MTP drafts' limit: up to 3)
    static constexpr int kMaxWinCap = 8;   // ... at most (Options::win_cap; the per-W graph arrays)
    int win_cap() const { return win_cap_; }
    const float* step_window(const int* tokens, int W, int pos0);
    void commit_window(int n_accept, int W, int pos0, const int* tokens);

    // Propose up to max_k draft tokens using blk.42 MTP with per-token floor + cumulative confidence cut.
    // Optionally outputs full draft distributions (for exact Leviathan rejection sampling when temp > 0).
    void mtp_draft(int base_tok, int base_pos, int max_k, float floor, std::vector<int>& drafts,
                   std::vector<float>& confs, float floor0 = 0.0f, float cum_min = 0.0f,
                   std::vector<std::vector<float>>* draft_logits_out = nullptr);

    int argmax_logits(const float* logits_dev);
    void argmax_rows(const float* logits_dev, int W, int* out_ids);

    double vram_res_frac() const { return vram_res_frac_; }
    TierStats stats() const;
    std::string detokenize_one(int id) const;
    std::string detokenize(const std::vector<int>& ids) const;

private:
    static constexpr int kPfBatch = 32;
    static constexpr int kPfPmapRing = 8;

    struct Mat {
        const uint8_t* p = nullptr;
        int type = 0;
        int k = 0, n = 0;
        size_t ld = 0;
    };

    struct Layer {
        int dev_idx = 0;
        bool kda = false;
        int kvr_slot = -1;      // this layer's place in its GPU's kept K/V tiles (prompt only; -1 = none)
        int kvr_filled = 0;     // kept tiles written so far in this prompt
        const float* attn_norm = nullptr;
        const float* ffn_norm = nullptr;
        // KDA
        Mat wq, wk, wv, wo, wf, wbeta, wg;
        const float *conv_q = nullptr, *conv_k = nullptr, *conv_v = nullptr;
        const float *dt_bias = nullptr, *ssm_a = nullptr, *ssm_a_neg = nullptr, *ssm_norm = nullptr;
        float* conv_state = nullptr;
        float* state = nullptr;
        float* conv_bak = nullptr;
        float* state_tmp = nullptr;
        float* w_kda_buf = nullptr;
        // MLA
        Mat wqm, wkva, wkb, wvb, wgate, wom;
        const float* kv_a_norm = nullptr;
        void* lat = nullptr;
        uint16_t* k_pe = nullptr;
        // Dense or Shared FFN
        Mat fg, fu, fd;
        // MoE
        const void* router_w = nullptr;
        int router_type = 0;
        const float* rb_dev = nullptr;
        int etg = 0, etu = 0, etd = 0;
        // gate and up experts of different types: the kernels' two passes (Args / SetArgs::tu), and with --lane-mixed
        // the CPU lane too (its CpuExperts has a format for each matrix)
        bool mixed_gu() const { return etu != etg; }
        int tu_arg() const { return mixed_gu() ? etu : 0; }
        size_t eg_ld = 0, eu_ld = 0, ed_ld = 0;
        size_t tr[3] = {0, 0, 0};
        size_t blob = 0;
        // GGUF file offsets for SSD-backed / file-order reads
        uint64_t gate_file_off = 0, up_file_off = 0, down_file_off = 0;
        int gate_file = 0, up_file = 0, down_file = 0;   // the shard of each (split GGUF)
        size_t eg_stride = 0, eu_stride = 0, ed_stride = 0;
        bool ssd_backed = false;
        // Expert memory tiers
        uint8_t* host_blobs = nullptr;
        size_t host_bytes = 0;
        bool host_pinned = false;
        bool host_registered = false;
        bool host_arena = false;   // (allocated by ling_sys.hpp's arena: munmap, not cudaFreeHost)
        bool host_huge = false;    // (that arena asked for transparent huge pages: --thp)
        int n_res = 0;
        size_t vram_pool_off = 0;
        hy4::k::FetchLayer fl;
        hy4::CpuExperts cex;
        std::vector<int> h_slot;
        std::vector<int> h_owner;
        std::vector<float> h_score;
        std::vector<uint32_t> pf_counts;
        std::vector<uint32_t> profile_counts;  // cumulative routing counts across session
        unsigned* d_prof = nullptr;            // (--profile-out) the GPU-fetch path's routing counts on the device
        bool score_dev = false;                // the live routing scores are fl.score (GPU-fetch path), not h_score
        bool cpu_cache_ready = false;
        int promo_pending_e = -1;
        int promo_pending_v = -1;
        int promo_pending_sl = -1;
        int promo_pending_hs = -1;           // (host_sparse) the promoted expert's host slot, freed when the copy is done
        laneg::SaveGuard lg_save;            // (--lane-graph + host_sparse) the victim whose RAM save may be in flight
        promo::Pending apromo;               // (--promote-async) the promotion in flight, switched in between tokens
        cudaEvent_t ev_promo = nullptr;
        // host_sparse: host_blobs holds host_cap slots; hslot[e] = the slot of expert e (-1: in VRAM only)
        bool sparse = false;
        int host_cap = 0;
        std::vector<int> hslot;
        std::vector<int> hfree;
        std::vector<unsigned long long> h_hptr;   // the device pointers of the host slots (fl.hptr's host copy)
        unsigned long long hptr_base = 0;
        // --sparse-fetch (part Y): this host-sparse layer's misses go (partly) over the GPU fetch; its promotion in
        // flight (ling_sparse_fetch.hpp's three phases) and the events of the two copies and of the table write between
        bool spf = false;
        sfetch::Pending sp;
        cudaEvent_t ev_sp_saved = nullptr, ev_sp_loaded = nullptr, ev_sp_go = nullptr;
        uint8_t* hb(int e) const {
            return host_blobs + (size_t) (sparse ? hslot[(size_t) e] : e) * blob;
        }
        // Lookahead prefetch transition table: next_top[prev_e] -> predicted expert in next layer
        std::vector<int16_t> la_next;
        int last_top_e = -1;
    };

    struct Gpu {
        int dev = 0;
        int numa_node = -1;
        int l0 = 0, l1 = 0;
        cudaStream_t s = nullptr;
        cudaStream_t s_copy = nullptr;
        cudaStream_t s_d2h = nullptr;
        // --sparse-fetch: the promotion copies' stream, the routing ids of the GPU-mode layers after a window (pinned,
        // (l1 - l0) x win_cap x 16, written by the window - a graph too), the table values the host writes (pinned, one
        // set a layer) and the sampled fetch timing (an event pair around one layer's fetch copy, its copy count)
        cudaStream_t s_sp = nullptr;
        cudaEvent_t ev_sp_issue = nullptr, ev_sf_ids = nullptr, ev_fc0 = nullptr, ev_fc1 = nullptr;
        int* h_sf_ids = nullptr;
        struct SpVals {
            unsigned long long hptr;
            int slot, owner;
        };
        SpVals* h_sp_vals = nullptr;
        unsigned* h_sf_nf = nullptr;
        int sf_probe_il = -1;
        bool sf_fc_pending = false;
        size_t sf_fc_blob = 0;
        cublasHandle_t blas = nullptr;
        cudaEvent_t ev_xfer = nullptr;
        cudaEvent_t ev_route = nullptr;
        cudaEvent_t ev_d2h = nullptr;
        cudaEvent_t ev_norm = nullptr;
        cudaEvent_t ev_sh = nullptr;
        cudaEvent_t ev_copy[2] = {nullptr, nullptr};
        cudaEvent_t ev_comp[2] = {nullptr, nullptr};
        uint8_t* vram_pool = nullptr;
        size_t vram_pool_bytes = 0;
        std::vector<void*> dev_allocs;
        std::vector<void*> host_allocs;
        // decode scratch
        float *x = nullptr, *cur = nullptr, *out = nullptr, *hn = nullptr;
        int8_t *xq = nullptr, *xq2 = nullptr;
        float *xd = nullptr, *xd2 = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *qc = nullptr, *kc = nullptr, *vc = nullptr;
        float *f = nullptr, *g2 = nullptr, *g1 = nullptr, *beta = nullptr, *raw_o = nullptr;
        float *qm = nullptr, *kvall = nullptr, *q_abs = nullptr, *ctxo = nullptr, *o128 = nullptr, *gate = nullptr;
        int8_t *q8n = nullptr, *q8c = nullptr;
        float *d8n = nullptr, *d8c = nullptr;
        float* mla_part = nullptr;
        float *gu = nullptr, *eh = nullptr, *shact = nullptr, *part = nullptr, *shout = nullptr, *moe = nullptr;
        float *rlog = nullptr, *d_w = nullptr, *d_cpu_out = nullptr, *logits = nullptr;
        int *d_ids = nullptr, *d_step = nullptr, *d_iota = nullptr;
        int* d_route_err = nullptr;
        int* h_route_err = nullptr;
        unsigned long long* h_stats = nullptr;
        int* d_mrope_pos = nullptr;
        int mrope_cap = 0;
        unsigned long long* d_plan = nullptr;
        int8_t *ehq = nullptr, *shq = nullptr;
        float *ehd = nullptr, *shd = nullptr;
        float* d_top = nullptr;
        float* d_arg_val = nullptr;
        int* d_arg_idx = nullptr;
        int* d_arg_out = nullptr;
        int* h_arg_out = nullptr;
        k::RoutePack* d_route_pack = nullptr;
        k::RoutePack* h_route_pack = nullptr;
        void* d_route_win = nullptr;   // (k::RoutePackWin's layout, rpk_cap_ entries an array)
        void* h_route_win = nullptr;
        int* h_neg1 = nullptr;
        int* d_pos_win = nullptr;
        int* h_pos_win = nullptr;
        int* d_tok_win = nullptr;
        int* h_tok_win = nullptr;
        int8_t* x2q = nullptr;
        float* x2d = nullptr;
        unsigned long long* grp_ptr = nullptr;
        int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
        int* d_arg_rows = nullptr;
        int* h_arg_rows = nullptr;
        float* d_top_pair = nullptr;
        float* h_top_pair = nullptr;
        hy4::k::FetchScratch fxs;
        int* h_step = nullptr;
        int* h_ids = nullptr;
        float* h_w = nullptr;
        int* h_who = nullptr;
        float* h_cur = nullptr;
        float* h_cpu_out = nullptr;
        float* h_top = nullptr;
        float* h_xfer = nullptr;
        // prefill scratch
        int pf_cap = 0;
        int* pf_tok_ids = nullptr;
        float *pf_x = nullptr, *pf_pipe_x = nullptr, *pf_cur = nullptr, *pf_out = nullptr, *pf_moe = nullptr;
        uint16_t *pf_x16 = nullptr, *pf_w16 = nullptr;
        float *pf_tmp = nullptr;
        size_t pf_tmp_bytes = 0;
        uint8_t* kvr_buf = nullptr;   // a long prompt's kept expanded MLA K/V tiles (ling_kv_reuse.hpp)
        size_t kvr_bytes = 0;
        int kvr_tiles = 0;            // tiles kept a layer
        int *pf_ids = nullptr, *pf_bounds = nullptr, *pf_tok = nullptr, *pf_row_of = nullptr;
        int *pf_pmap[2] = {nullptr, nullptr};
        float *pf_w = nullptr;
        uint8_t* pf_stage[2] = {nullptr, nullptr};
        int* h_pf_ids = nullptr;
        float* h_pf_w = nullptr;
        int h_pf_cap = 0;
        int* h_pf_pmap[kPfPmapRing] = {};
        cudaEvent_t ev_pmap[kPfPmapRing] = {};
        uint64_t pf_pmap_seq = 0;
        int* d_max_rows = nullptr;
        int* h_max_rows = nullptr;
        uint8_t* h_pf_stage[2] = {nullptr, nullptr};
        // --pf-scratch-borrow: the large prompt buffers' sizes in their carve order (pf_scratch_point), the loan's
        // total (0: no loan, the buffers are ordinary allocations) and the drafter's catch-up part at its end
        std::vector<size_t> pf_lend_sz;
        size_t pf_lend_bytes = 0;
        size_t pf_lend_mtp_bytes = 0;
        uint8_t* pf_lend_mtp = nullptr;   // (while lent: the drafter's catch-up buffers, else nullptr)
        bool pf_lent = false;
        // --vram-ledger: device bytes by allocation group, in order (dev_alloc), and the free bytes after the plan
        std::vector<std::pair<std::string, size_t>> ledger;
        size_t ledger_plan_free = 0;
        // --pf-prestream: the next layer's experts streamed ahead (a prompt's, freed with it) and what it holds
        uint8_t* pre_pool = nullptr;
        size_t pre_bytes = 0;
        pfstream::Pool pre;
        cudaEvent_t ev_pre = nullptr;   // (a host-sparse layer's prestream waits for the compute stream's swaps)
        // --pf-hybrid: pinned copies of a block's activations and of the lane's sums (h_pfh_cap tokens each)
        float* h_pfh_x = nullptr;
        float* h_pfh_o = nullptr;
        int h_pfh_cap = 0;
        cudaEvent_t ev_pfh_x = nullptr;   // (compute stream: the block's activations written - the D2H waits for it)
        cudaEvent_t ev_pfh_o = nullptr;   // (compute stream: the lane's sums uploaded - h_pfh_o may be written again)
        // --promote-async: spare buffers (max_blob_ each), a copy's end (s_copy) and the buffer's last read (s)
        uint8_t* pa_buf = nullptr;
        int* h_pa_vals = nullptr;              // pinned [n][2]: the slot / owner values a switch copies to the device
        std::vector<cudaEvent_t> pa_done, pa_free;
        promo::SparePool pa_pool;
        std::vector<Layer*> pa_pending;        // the layers with a promotion in flight, in issue order
        // CUDA graphs
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        bool graph_ready = false;
        cudaGraph_t wgraph[kMaxWinCap] = {};
        cudaGraphExec_t wgraph_exec[kMaxWinCap] = {};
        bool wgraph_ready[kMaxWinCap] = {};
        // part H: the phase profiler's event pairs (5 per probe slot: attn start/end, ffn end, lane start/end), one
        // slot per layer, one for the MTP block and one for the whole window.  Empty unless LING_PROF is on.
        std::vector<cudaEvent_t> prof_ev;
        std::vector<uint8_t> prof_live;   // bit 0 attn pair, 1 ffn pair, 2 lane pair, 3 window pair
        // part H on the GPU-fetch layers (mixed gate/up types without --lane-mixed): their VRAM table is the card's
        // (fetch_resolve admits on the device, l.h_slot is stale), so the routing and the slot table are copied
        // into this pinned buffer ahead of the resolve and read once the streams are idle (fx_collect).  One region
        // per probe slot: win_cap * n_used ids, then n_expert slots.  nullptr unless LING_PROF or LING_TRACE is on.
        int* fx_h = nullptr;
        std::vector<std::pair<int, int>> fx_pend;   // (layer, W) staged since the last collect
        // --lane-graph: one doorbell slot per layer this GPU runs (il - l0), its mapped payload regions and their
        // device aliases (ling_lane_graph.hpp has the protocol), the slot's sequence counter, and the mapped word the
        // card's bounded wait raises when a lane is gone
        struct LaneSlot {
            laneg::Doorbell* h_db = nullptr;    // the doorbell (mapped)
            laneg::Doorbell* m_db = nullptr;    //  ... and its device alias
            void* h_pack = nullptr;  // ids / w / who (k::RoutePackWin, rpk_cap_), published by lane_publish
            void* m_pack = nullptr;
            float *h_x = nullptr, *m_x = nullptr;      // the layer's input rows (the D2H copy's target)
            float *h_out = nullptr, *m_out = nullptr;  // the lane's rows (the card adds them from mapped memory)
            uint32_t* d_ctr = nullptr;                 // the slot's sequence counter, on the device
        };
        std::vector<LaneSlot> lg_slots;       // [il - l0]
        std::vector<laneg::Slot> lg_hs;       // the host half of each slot's handshake (the lane's `seen`)
        uint32_t *h_lg_err = nullptr, *m_lg_err = nullptr;   // a doorbell's bounded wait gave up (mapped)
        cudaEvent_t ev_lg_join = nullptr;     // the layer's input rows have landed in the slot's mapped x
        // what each recorded doorbell graph baked in (every layer's k_gpu at its capture: the T = 1 graph and the
        // window graphs), and the one the window now running replays - its promotions are decided with that
        laneg::CaptureSig lg_sig, lg_wsig[kMaxWinCap];
        const laneg::CaptureSig* lg_run_sig = nullptr;
    };

    struct MtpWeights {
        const float* enorm = nullptr;
        const float* hnorm = nullptr;
        const float* out_norm = nullptr;
        Mat eh_proj;
        Layer layer;
        float* emb_buf = nullptr;
        int8_t* eh_q = nullptr;
        float* eh_d = nullptr;
        float* hring = nullptr;
        float* h_tmp = nullptr;
        static constexpr int kRing = 256;
    };

    struct VlendSaved {
        Layer* l = nullptr;
        std::vector<int> owners;
        int sl_first = 0;
    };

    Config c_;
    Options o_;
    // --profile-accumulate: the profile the run adds to (--profile-out's file at start, else the placement profile)
    sys::ExpertProfile profile_base_;
    std::string gguf_path_;
    OffloadMode active_offload_ = OffloadMode::kGpu;
    std::string info_;
    std::string start_plan_line_;
    std::string cal_key_;
    std::string cal_file_;
    sys::CpuTopology cpu_topo_;
    sys::RestoreExpect restore_expect_;
    std::unique_ptr<hy4::Lane> lane_;
    std::vector<std::unique_ptr<sys::DirectGgufReader>> ssd_readers_;   // one a shard
    std::vector<Gpu> gpus_;
    std::vector<std::vector<bool>> p2p_mat_;
    std::vector<Layer> layers_;
    Mat emb_, out_w_;
    const float* out_norm_ = nullptr;
    size_t max_blob_ = 0;
    int prefill_block_ = 0;
    bool mtp_loaded_ = false;
    MtpWeights mtp_;
    bool any_host_unpinned_ = false;
    std::vector<std::string> vocab_tokens_;
    unsigned long long cpu_lane_picks_ = 0;
    unsigned long long cpu_admitted_ = 0;
    mutable unsigned long long ram_fetch_picks_ = 0;
    mutable unsigned long long ssd_fetch_picks_ = 0;
    unsigned long long graph_captures_ = 0;
    unsigned long long launches_per_tok_ = 0;
    int tok_promo_budget_ = 0;
    int pf_call_tokens_ = 0;   // the running prefill call's token count (--warm-min-tokens)
    unsigned long long pa_issued_ = 0, pa_switched_ = 0, pa_dropped_ = 0, pa_no_buf_ = 0;
    // --lane-graph: in force (init made the slots), given up on (a window was released - the plain path from here),
    // the recording in progress is the doorbell variant, and how a doorbell's wait is made
    bool lg_on_ = false, lg_dead_ = false, lg_armed_ = false, lg_wait_stream_ = false;
    int lg_rows_ = 1;                                  // the window's rows (1..4) the lane serves
    unsigned long long lg_wait_ns_ = 0, lg_host_ms_ = 0;   // the card's wait bound and the host's window bound
    unsigned long long lg_windows_ = 0, lg_served_ = 0, lg_timeouts_ = 0, lg_recaptures_ = 0;
    // part X: how a window's start completes the promotions (LING_LANE_PROMO_WAIT), and how often the lane found a
    // victim's RAM save still running when it came to read it (a protocol check: 0 with the stream wait)
    laneg::PromoWait lg_promo_wait_ = laneg::PromoWait::kStream;
    unsigned long long lg_save_waits_ = 0;
    // what the lane kept of a layer for the window's promotions (the decision inputs, in layer order)
    struct LgStore {
        bool valid = false;
        int rows = 1;
        std::vector<int> ids;
        std::vector<hy4::CpuEntry> entries;
    };
    std::vector<LgStore> lg_store_;                    // [layer]
    std::unique_ptr<LaneLauncher> lg_launch_;          // (one card: the lane graph is the single-GPU path)
    int promo_rr_ = 0;
    double last_warm_s_ = 0.0;
    double vram_res_frac_ = 1.0;
    double pcie_share_ = 0.0;
    double total_vram_gb_ = 0.0;
    double total_ram_gb_ = 0.0;
    double total_ssd_gb_ = 0.0;
    double total_kv_gb_ = 0.0;
    size_t total_experts_ = 0;
    size_t total_vram_experts_ = 0;
    size_t total_ram_experts_ = 0;
    size_t total_ssd_experts_ = 0;
    bool lookahead_on_ = false;
    double base_cpu_ms_per_exp_ = 0.0;
    // --sparse-fetch: the plan tables, whether a layer of it takes the lane (no decode graph then), the rows of the
    // last window whose ids wait for the GPU-mode layers' decisions, the calibration's rates and the STAT counters
    sfetch::KTable sf_tab_;
    bool sf_on_ = false, sf_lane_ = false;
    int sf_rows_ = 0;
    double cal_gpu_ms_ = 0.0, cal_cpu_ms_ = 0.0;
    unsigned long long sf_lane_exp_ = 0;
    double sf_lane_bytes_ = 0.0, sf_lane_ms_ = 0.0, sf_fetch_bytes_ = 0.0, sf_fetch_ms_ = 0.0;
    double cpu_ema_ms_per_exp_ = 0.0;
    int busy_pc_shift_ = 0;
    int mtp_done_ = 0;
    std::vector<int> mtp_tokens_;
    std::vector<float> mtp_pf_h_host_;  // prompt final hidden states for full-prompt MTP catch-up
    int mtp_pf_pos0_ = 0;
    std::unique_ptr<VisionTower> vision_;
    std::vector<Image> images_;
    int rope_delta_ = 0;
    uint64_t rows_epoch_ = 0;   // (rows_epoch())
    bool vlent_ = false;
    std::vector<VlendSaved> vlend_saved_;
    std::thread warmup_thread_;
    std::atomic<bool> warmup_done_{true};
    std::string last_kernel_;

    // ---- part H: phase profiler and routing trace ----
    // The counters live in ling_prof.hpp's process-wide aggregator (prof::g()); the model keeps only what a window
    // needs to be written out: the staged routing rows of the window and the same for one prefill macro block.
    bool prof_on_ = false;        // LING_PROF set (latched at construction: the run's mode never changes)
    bool prof_suspend_ = false;   // true inside a CUDA graph capture (no cudaEventRecord there)
    std::vector<uint16_t> tr_ids_;    // win_cap rows x n_moe_layers x n_used expert ids
    std::vector<uint16_t> tr_mask_;   // win_cap rows x n_moe_layers resident bitmaps
    int win_cap_ = kMaxWin;           // Options::win_cap, clamped (set first in the constructor)
    int rpk_cap_ = 32;                // the route pack's entries an array (k::RoutePackWin::cap_for(win_cap_))
    bool tr_open_ = false;            // a window is staging (ffn_moe_decode fills it)
    int tr_w_ = 0;                    // rows of that window
    int tr_pos0_ = 0;                 // its first position
    uint16_t tr_win_ = 0;             // its id (grows per window and per traced prefill block)
    std::vector<uint16_t> pf_tr_ids_;    // one macro block: B rows x n_moe_layers x n_used
    std::vector<uint16_t> pf_tr_mask_;   // B rows x n_moe_layers
    std::vector<uint32_t> pf_tr_pos_;    // B absolute positions
    bool pf_tr_open_ = false;

    int n_moe_layers() const { return c_.n_layers - c_.n_dense_lead; }
    int moe_rec_layers() const { return n_moe_layers() + (mtp_loaded_ ? 1 : 0); }
    int prof_slots() const { return c_.n_layers + 2; }
    void prof_gpu_setup();
    void prof_gpu_readout();
    void prof_gpu_free();
    void prof_trace_open();
    void tr_stage_row(int row, int il, const int* ids, int n, const std::vector<int>& h_slot);
    void tr_flush_window(int n_accept);
    // res: -1 the bits from h_slot (refreshed from the card for this block), 0 none resident, 1 all resident
    void pf_tr_stage(int il, int B, const int* ids, const std::vector<int>& h_slot, int res = -1);
    size_t fx_region() const { return (size_t) win_cap_ * (size_t) c_.n_used + (size_t) c_.n_expert; }
    void fx_setup();
    void fx_free();
    void fx_stage(Gpu& gp, const Layer& l, int il, int W);
    void fx_collect(Gpu& gp);
    void pf_tr_flush(int B);

    void* dev_alloc(Gpu& g, size_t bytes);
    const char* ledger_tag_ = "dichte Gewichte, Embedding, KV/Zustand";   // (--vram-ledger: dev_alloc's group)
    // --pf-scratch-borrow: point the large prompt buffers into base (the pool's tail) or, with nullptr, nowhere
    void pf_scratch_point(Gpu& gp, uint8_t* base);
    // the borrowed layers' residents back as they were (h_owner unchanged by the prompt) - a prompt that ends early
    void restore_borrowed_plain(const std::vector<bool>& borrowed);
    bool mtp_stage_lent_ = false;   // (mtp_stage_ carved from the loan: no cudaFree)
    double ledger_mtp_ram_gain_ = 0.0;   // (--vram-ledger: what --mtp-ram would hand the trunk, bytes)
    void kv_reuse_begin(int pos0, int n, bool mtp_device_stage);   // a prompt's kept K/V tiles: sized from free VRAM (or none)
    void kv_reuse_release();
    // --pf-prestream: a prompt's pool per GPU (from free VRAM, before the K/V tile store; freed with the prompt), and
    // the copies at a layer's end that fill it with the next MoE layer's experts
    void pf_pool_begin(int n);
    void pf_pool_release();
    void pf_prestream_next(int gi, int il, int B, bool is_last_block);
    const std::vector<bool>* pf_borrowed_ = nullptr;   // the running prompt's borrowed layers (nullptr: none)
    pfstream::LaneCal pfh_cal_;                          // --pf-hybrid: the lane's measured / modelled time
    struct PfStreamStats {   // (a prompt's; the multi-GPU stage threads add to the counters too)
        std::atomic<unsigned long long> pre_issued{0}, pre_used{0}, stage_host{0};   // experts: ahead / taken / PCIe
        unsigned long long hyb_layers = 0, hyb_experts = 0, hyb_rows = 0;            // (--pf-hybrid: one GPU only)
        double hyb_lane_s = 0.0, hyb_model_s = 0.0;
        void reset() {
            pre_issued = 0;
            pre_used = 0;
            stage_host = 0;
            hyb_layers = hyb_experts = hyb_rows = 0;
            hyb_lane_s = hyb_model_s = 0.0;
        }
    } pfs_;
    void* host_alloc(Gpu& g, size_t bytes);
    void set_dev(int dev);
    void check_token_id(int tok, const char* where) const;
    void check_route_and_fault(const char* stage);
    bool read_expert_blob(const Layer& l, int e, uint8_t* dst) const;
    // host_sparse: move expert e into VRAM slot sl (its victim v, -1 for none, copied VRAM -> a free host slot first,
    // all on stream st); and the host slot of a promoted expert back to the free list once its copy is done
    void sparse_swap(Gpu& gp, Layer& l, int e, int v, int sl, cudaStream_t st);
    void sparse_release(Layer& l, int e);
    // --sparse-fetch (part Y): setup after the offload decision; a promotion's issue (at the layer or after the
    // window), its next phase at a window boundary (wait: until it can), all of them to their end (before a prompt, a
    // loan, a reset), the boundary's work (the GPU-mode layers' decisions from the last window's ids) and the
    // window's end (the ids' event)
    void sf_setup();
    bool sp_issue(Gpu& gp, Layer& l, int e, int v, int sl);
    void sp_advance(Gpu& gp, Layer& l, int il, bool wait);
    void sf_flush();
    void sf_between();
    void sf_after_window(int W);
    bool sf_probe_begin(Gpu& gp, int il);
    void sf_probe_end(Gpu& gp);
    bool sf_gpu_layer(const Layer& l) const { return l.spf && o_.sparse_fetch.mode == sfetch::Mode::kGpu; }
    // --promote-async
    bool promo_async_layer(const Layer& l) const;
    bool promo_async_issue(Gpu& gp, Layer& l, int e, int v, int sl);
    void promo_async_switch(bool wait);   // between tokens: switch in the finished copies (wait: all of them)
    // (a layer's experts that are not in VRAM run on the CPU lane: one format for gate and up, or --lane-mixed with one
    //  for each; the parity path compares one type with the GPU's rows, so a mixed layer stays on the GPU fetch there)
    bool lane_ok(const Layer& l) const { return laneg::lane_ok_rule(l.mixed_gu(), l.cex.mixed_gu(), o_.lane_parity); }
    void run_cpu_entries(Layer& l, const std::vector<hy4::CpuEntry>& entries, const float* x, int T, float* out);
    // --lane-graph (part M, ling_lane_graph.hpp): the slots and the launch thread, the lane's serve loop of one
    // window (the doorbells, then the promotions at its end), and the layer's wait-and-add inside the graph
    void lg_init();
    bool lg_active() const { return lg_on_ && !lg_dead_; }
    void lg_serve_window();
    void lg_complete_promos();
    void lg_issue_promos();
    uint32_t lg_serve_slot(Gpu& gp, int il, uint32_t seq);
    void lg_wait_add(Gpu& gp, Gpu::LaneSlot& sl, int rows, cudaStream_t s);
    void promo_layer_block(Gpu& gp, Layer& l, int il, int W, int k_gpu, const int* ids,
                           const std::vector<hy4::CpuEntry>& entries);
    void lg_complete_promo(Gpu& gp, Layer& l);
    void lg_abort(const std::string& why);
    // the layers' k_gpu as a capture would bake them now ([il - l0]), and the drop of a recorded graph whose values
    // are not those any more (it is recorded again before its next run: graph and plain path never disagree)
    std::vector<int> lg_kgpu_now(const Gpu& gp) const;
    void lg_refresh_graph(Gpu& gp, cudaGraph_t& g, cudaGraphExec_t& ge, bool& ready, laneg::CaptureSig& sig);
    // the one test for "this layer's experts go through the CPU lane" and its GPU-fetch share, shared by the layer
    // paths, --lane-graph's slots and the window's promotions (one definition, so they never disagree)
    bool lane_layer(const Layer& l) const;
    int k_gpu_for(const Layer& l) const;
    void peer_setup_verified();
    void start_warmup_async();
    void calibrate_split_and_threads();
    void load_layer_weights(Layer& l, int il, Gpu& g, const GgufSet& gf,
                            const std::map<std::string, const maya::TensorInfo*>& want);
    void transfer_x(int g_from, int g_to, int T, bool prefill_buf);
    void transfer_buf(int g_from, int g_to, const float* p_src, float* p_dst, size_t floats);
    void transfer_bytes(int g_from, int g_to, const void* p_src, void* p_dst, size_t bytes);

    void decode_segment(int gi, bool capture_safe);
    void kda_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x);
    void mla_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x);
    void ffn_dense_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm);
    void ffn_moe_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm);
    void decode_segment_win(int gi, int W, bool capture_safe);
    void kda_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x = true);
    void mla_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x = true, int kv_start = 0);
    void ffn_dense_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm = nullptr);
    void ffn_moe_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm = nullptr);
    void mtp_prefill_prompt(const int* tokens, int n, int pos0);

    // The drafter's prompt catch-up reads a macro block's final hidden states where the block computed them (pfmem::
    // pair_span) - a tile of P tokens of device scratch for the whole prompt, not a host copy of its hidden states
    struct MtpStage {
        void* buf = nullptr;   // one allocation, carved into the pieces below
        float* hn = nullptr;   // out_norm(x) of the tile
        float* emb = nullptr;  // the next token's embedding
        float* eh = nullptr;   // [enorm(emb) | hnorm(hn)], 2 * n_embd
        uint16_t* eh16 = nullptr;
        float* x2 = nullptr;   // eh_proj(eh)
        float* n1 = nullptr;   // attn_norm(x2)
        uint16_t* n16 = nullptr;
        float* kv = nullptr;   // wkva(n1), kv_lora + n_rot
        bool active() const { return buf != nullptr; }
    };
    MtpStage mtp_stage_;
    void mtp_stage_alloc(Gpu& gl, int P);
    void mtp_stage_release();
    void mtp_stage_block(Gpu& gl, const float* h_dev, const int* tokens, int pos0, int n, int block_start, int B);

    void gemm_mat(Gpu& gp, const Mat& m, const uint16_t* a16, int T, float* out_f32);
    struct MacroBufs {
        float *x = nullptr, *cur = nullptr, *moe = nullptr, *w = nullptr;
        float *pipe_x = nullptr;
        int *ids = nullptr, *tok = nullptr, *row_of = nullptr;
    };
    void kda_prefill(Gpu& gp, Layer& l, int T, float* x_io);
    void mla_prefill(Gpu& gp, Layer& l, int T, int pos0, float* x_io, const int* mrope_pos = nullptr, int mrope_stride = 0);
    void ffn_dense_prefill(Gpu& gp, Layer& l, int il, int T, float* x_io);
    void ffn_moe_prefill_macro(int gi, Layer& l, int il, int B, bool is_last_block, bool layer_borrowed,
                               const std::vector<MacroBufs>& mbufs);
    void warm_vram_cache();

    void dump_seam_f32(Gpu& gp, const std::string& name, const float* dev, size_t n);
    void dump_seam_i32(Gpu& gp, const std::string& name, const int* dev, size_t n);
};

}  // namespace ling
