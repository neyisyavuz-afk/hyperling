// src/ling/ling_prof.hpp - Ling phase profiler and routing trace (part H).
//
// Two independent switches, each read once from the environment (never re-read: the run's mode is fixed at start):
//
//   LING_PROF=1          one line "ling prof:" per request on stderr: the decode phases as ms per window and per
//                        token, the prompt's phases as ms per 1000 prompt tokens (with the expert stream's MiB), the
//                        window/token counts, the drafts offered and accepted split by source (MTP / prompt lookup),
//                        the VRAM hit list per layer, promotions per token and the GPU's idle time while the CPU
//                        lane computed.  The GPU phases (attn_mla, attn_kda, moe, lane_idle, win_gpu) come from
//                        cudaEvent pairs recorded by the model and read at the window's end; the rest are host wall
//                        times of the phase (enqueue plus whatever it blocks on).
//   LING_TRACE=<file>    a binary trace, one record per position: phase, window, accepted flag and, for every MoE
//                        layer, its routed expert ids with a resident/miss bit (tools/ling_trace.py reads it).
//                        LING_TRACE_MAX_MB (default 512) caps a file; a full file rotates to "<file>.1".
//
// Everything in this header is host code without CUDA and without model types, so the CPU-only unit test
// (tests/ling_unit_test.cpp) exercises the aggregator and the trace writer/reader.  With both switches unset no
// counter is touched, no cudaEvent is created and no file is opened: a run is bit-identical to one without this
// header, which is the whole point of the `if (prof::enabled())` / `if (tr.on())` guards at the call sites.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ling {
namespace prof {

// ------------------------------- switches -------------------------------

inline bool enabled() {
    static const bool v = [] {
        const char* s = std::getenv("LING_PROF");
        return s != nullptr && *s != '\0' && std::strcmp(s, "0") != 0;
    }();
    return v;
}

inline const char* trace_path() {
    static const char* p = [] {
        const char* s = std::getenv("LING_TRACE");
        return (s != nullptr && *s != '\0') ? s : "";
    }();
    return p;
}

inline size_t trace_max_bytes() {
    static const size_t v = [] {
        const char* s = std::getenv("LING_TRACE_MAX_MB");
        const long long mb = (s != nullptr && *s != '\0') ? std::atoll(s) : 512;
        return (size_t) (mb > 0 ? mb : 512) << 20;
    }();
    return v;
}

inline uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// ------------------------------- phases -------------------------------

// One bucket per phase.  The order is the printed order; a bucket that never ran is left out of the line.
enum class Ph : uint8_t {
    Step,        // a whole single-token step (host wall, includes the step's own stream sync)
    StepWin,     // a whole verify window (host wall, includes the window's own stream sync)
    WinGpu,      // the same window on the GPU timeline            (GPU event pair)
    DecodeSeg,   // decode_segment() / decode_segment_win() body    (host)
    AttnMla,     // MLA attention of a decode window            (GPU event pair)
    AttnKda,     // KDA recurrence of a decode window           (GPU event pair)
    Moe,         // the FFN of one MoE layer, router to add     (GPU event pair)
    Router,      // router GEMV + router_grouped                (host)
    Resolve,     // fetch_resolve + route pack + D2H + wait     (host)
    Resident,    // the resident experts' GEMMs, enqueued       (host)
    Shared,      // the shared expert, enqueued                 (host)
    LaneWait,    // host blocked on the route pack              (host)
    LaneCpu,     // run_cpu_entries of the misses               (host)
    LaneH2d,     // the lane's results back to the card         (host)
    LaneIdle,    // GPU idle while the lane computed            (GPU event pair)
    Promo,       // VRAM promotions (promotion block)           (host)
    Ssd,         // SSD expert reads                            (host)
    MtpDraft,    // mtp_draft() whole call                      (host)
    MtpStep,     // one MTP proposal step                       (host)
    MtpCatch,    // one MTP catch-up step                       (host)
    Prefill,     // prefill() whole call                        (host)
    PfAttnMla,   // prefill attention, MLA layers               (host)
    PfAttnKda,   // prefill attention, KDA layers               (host)
    PfMoe,       // ffn_moe_prefill_macro()                     (host)
    PfStream,    // expert staging of a macro block             (host, with bytes)
    PfLane,      // the prefill CPU lane of a macro block       (host)
    PfWarm,      // the prompt's inline VRAM warm               (host)
    PfSnap,      // a restore point's save                      (host)
    PfMtp,       // mtp_prefill_prompt()                        (host)
    Sampling,    // argmax / distribution sampling              (host)
    Verify,      // the verify of a window                      (host)
    Suffix,      // the prompt-lookup drafter                   (host)
    Segment,     // one prefill segment (one cut piece)         (host)
    Commit,      // commit_window()                             (host)
    Count
};

constexpr size_t kPhases = (size_t) Ph::Count;

inline const char* phase_name(Ph p) {
    switch (p) {
        case Ph::Step: return "step";
        case Ph::StepWin: return "step_win";
        case Ph::WinGpu: return "win_gpu";
        case Ph::DecodeSeg: return "decode";
        case Ph::AttnMla: return "attn_mla";
        case Ph::AttnKda: return "attn_kda";
        case Ph::Moe: return "moe";
        case Ph::Router: return "router";
        case Ph::Resolve: return "resolve";
        case Ph::Resident: return "resident";
        case Ph::Shared: return "shared";
        case Ph::LaneWait: return "lane_wait";
        case Ph::LaneCpu: return "lane_cpu";
        case Ph::LaneH2d: return "lane_h2d";
        case Ph::LaneIdle: return "lane_idle";
        case Ph::Promo: return "promo";
        case Ph::Ssd: return "ssd";
        case Ph::MtpDraft: return "mtp_draft";
        case Ph::MtpStep: return "mtp_step";
        case Ph::MtpCatch: return "mtp_catch";
        case Ph::Prefill: return "prefill";
        case Ph::PfAttnMla: return "pf_attn_mla";
        case Ph::PfAttnKda: return "pf_attn_kda";
        case Ph::PfMoe: return "pf_moe";
        case Ph::PfStream: return "pf_stream";
        case Ph::PfLane: return "pf_lane";
        case Ph::PfWarm: return "pf_warm";
        case Ph::PfSnap: return "pf_snap";
        case Ph::PfMtp: return "pf_mtp";
        case Ph::Sampling: return "sample";
        case Ph::Verify: return "verify";
        case Ph::Suffix: return "lookup";
        case Ph::Segment: return "pf_seg";
        case Ph::Commit: return "commit";
        default: return "?";
    }
}

// The prompt's buckets: a prompt is one or a few macro blocks, not a "window", so the line gives them ms per 1000
// prompt tokens instead of ms per window (a 140k prefill would otherwise swamp the per-window figures).
inline bool is_prefill_phase(Ph p) {
    switch (p) {
        case Ph::Prefill:
        case Ph::PfAttnMla:
        case Ph::PfAttnKda:
        case Ph::PfMoe:
        case Ph::PfStream:
        case Ph::PfLane:
        case Ph::PfWarm:
        case Ph::PfSnap:
        case Ph::PfMtp:
        case Ph::Segment:
            return true;
        default:
            return false;
    }
}

// Which buckets are GPU-measured (event pairs) - the line marks them "(gpu)".
inline bool is_gpu_phase(Ph p) {
    return p == Ph::AttnMla || p == Ph::AttnKda || p == Ph::Moe || p == Ph::LaneIdle || p == Ph::WinGpu;
}

// ------------------------------- aggregator -------------------------------

// The per-request aggregator.  One instance lives in the process (g()); the unit test builds its own.  Buckets are
// atomics because a multi-GPU prefill enqueues its stages from worker threads; every call site is guarded by
// prof::enabled() so an unprofiled run pays nothing.
class Profiler {
public:
    Profiler() { clear(); }
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;

    void clear() {
        for (size_t i = 0; i < kPhases; ++i) {
            ns_[i].store(0, std::memory_order_relaxed);
            gpu_ns_[i].store(0, std::memory_order_relaxed);
            bytes_[i].store(0, std::memory_order_relaxed);
            n_[i].store(0, std::memory_order_relaxed);
        }
        req_.store(0, std::memory_order_relaxed);
        wins_.store(0, std::memory_order_relaxed);
        tokens_.store(0, std::memory_order_relaxed);
        pf_tokens_.store(0, std::memory_order_relaxed);
        draft_offers_[0].store(0, std::memory_order_relaxed);
        draft_offers_[1].store(0, std::memory_order_relaxed);
        draft_taken_[0].store(0, std::memory_order_relaxed);
        draft_taken_[1].store(0, std::memory_order_relaxed);
        draft_wins_.store(0, std::memory_order_relaxed);
        promos_.store(0, std::memory_order_relaxed);
        // (layers_total_ is the model's, not the request's: it survives begin())
        for (size_t i = 0; i < kMaxLayers; ++i) {
            l_hits_[i].store(0, std::memory_order_relaxed);
            l_picks_[i].store(0, std::memory_order_relaxed);
        }
        n_layers_.store(0, std::memory_order_relaxed);
    }

    void begin(uint64_t req) {
        clear();
        req_.store(req, std::memory_order_relaxed);
    }

    void add_ns(Ph p, uint64_t ns) {
        const size_t i = (size_t) p;
        ns_[i].fetch_add(ns, std::memory_order_relaxed);
        n_[i].fetch_add(1, std::memory_order_relaxed);
    }

    void add_gpu_ms(Ph p, double ms) {
        const size_t i = (size_t) p;
        gpu_ns_[i].fetch_add((uint64_t) (ms * 1e6 + 0.5), std::memory_order_relaxed);
        n_[i].fetch_add(1, std::memory_order_relaxed);
    }

    void add_bytes(Ph p, uint64_t bytes) { bytes_[(size_t) p].fetch_add(bytes, std::memory_order_relaxed); }

    void add_window(int tokens) {
        wins_.fetch_add(1, std::memory_order_relaxed);
        tokens_.fetch_add((uint64_t) (tokens > 0 ? tokens : 0), std::memory_order_relaxed);
    }

    // Prompt tokens of this request (the scale of the prefill buckets).
    void add_prompt_tokens(uint64_t n) { pf_tokens_.fetch_add(n, std::memory_order_relaxed); }
    uint64_t prompt_tokens() const { return pf_tokens_.load(std::memory_order_relaxed); }

    // Offered/accepted drafts of one verify window: source 0 = MTP, 1 = prompt lookup.
    void add_draft(bool lookup, int offered, int accepted) {
        const size_t s = lookup ? 1 : 0;
        draft_offers_[s].fetch_add((uint64_t) (offered > 0 ? offered : 0), std::memory_order_relaxed);
        draft_taken_[s].fetch_add((uint64_t) (accepted > 0 ? accepted : 0), std::memory_order_relaxed);
        if (offered > 0) draft_wins_.fetch_add(1, std::memory_order_relaxed);
    }

    void add_promo(uint64_t n = 1) { promos_.fetch_add(n, std::memory_order_relaxed); }

    // The model's trunk layer count: the hit list then carries one value per layer, dense ones as '-'.
    void set_layer_count(int n) { layers_total_.store(n > 0 ? (size_t) n : 0, std::memory_order_relaxed); }

    void add_layer_pick(int layer, int hits, int picks) {
        if (layer < 0 || (size_t) layer >= kMaxLayers) return;
        l_hits_[(size_t) layer].fetch_add((uint64_t) (hits > 0 ? hits : 0), std::memory_order_relaxed);
        l_picks_[(size_t) layer].fetch_add((uint64_t) (picks > 0 ? picks : 0), std::memory_order_relaxed);
        if ((size_t) (layer + 1) > n_layers_.load(std::memory_order_relaxed))
            n_layers_.store((size_t) (layer + 1), std::memory_order_relaxed);
    }

    // ---- read-back (the unit test and the line itself) ----
    static constexpr size_t kMaxLayers = 80;
    uint64_t ns(Ph p) const { return ns_[(size_t) p].load(std::memory_order_relaxed); }
    uint64_t gpu_ns(Ph p) const { return gpu_ns_[(size_t) p].load(std::memory_order_relaxed); }
    uint64_t bytes(Ph p) const { return bytes_[(size_t) p].load(std::memory_order_relaxed); }
    uint64_t count(Ph p) const { return n_[(size_t) p].load(std::memory_order_relaxed); }
    uint64_t windows() const { return wins_.load(std::memory_order_relaxed); }
    uint64_t tokens() const { return tokens_.load(std::memory_order_relaxed); }
    uint64_t offers(bool lookup) const { return draft_offers_[lookup ? 1 : 0].load(std::memory_order_relaxed); }
    uint64_t taken(bool lookup) const { return draft_taken_[lookup ? 1 : 0].load(std::memory_order_relaxed); }
    uint64_t draft_windows() const { return draft_wins_.load(std::memory_order_relaxed); }
    uint64_t promos() const { return promos_.load(std::memory_order_relaxed); }
    uint64_t layer_hits(int layer) const {
        return (layer >= 0 && (size_t) layer < kMaxLayers) ? l_hits_[(size_t) layer].load(std::memory_order_relaxed) : 0;
    }
    uint64_t layer_picks(int layer) const {
        return (layer >= 0 && (size_t) layer < kMaxLayers) ? l_picks_[(size_t) layer].load(std::memory_order_relaxed) : 0;
    }
    size_t layers_seen() const { return n_layers_.load(std::memory_order_relaxed); }

    // The one line per request.  ms/window and ms/token per phase, then drafts by source, then hits per layer.
    std::string line() const {
        const uint64_t w = windows(), t = tokens();
        const double wd = w > 0 ? (double) w : 1.0;
        const double td = t > 0 ? (double) t : 1.0;
        const uint64_t pf = prompt_tokens();
        const double pfd = pf > 0 ? (double) pf / 1000.0 : 0.0;   // (per 1000 prompt tokens)
        const uint64_t wall_ns = ns(Ph::Step) + ns(Ph::StepWin);
        char buf[4096];
        int at = std::snprintf(buf, sizeof buf,
                               "ling prof: req=%llu win=%llu tok=%llu pf=%llu tok/win=%.2f win_ms=%.2f tok_ms=%.2f | "
                               "decode ms/win,ms/tok:",
                               (unsigned long long) req_.load(std::memory_order_relaxed), (unsigned long long) w,
                               (unsigned long long) t, (unsigned long long) pf, t > 0 ? (double) t / wd : 0.0,
                               w > 0 ? (double) wall_ns / 1e6 / wd : 0.0, (double) wall_ns / 1e6 / td);
        for (size_t i = 0; i < kPhases && at > 0 && at < (int) sizeof buf; ++i) {
            const Ph p = (Ph) i;
            if (p == Ph::Count || count(p) == 0 || is_prefill_phase(p)) continue;
            const uint64_t v = is_gpu_phase(p) ? gpu_ns(p) : ns(p);
            at += std::snprintf(buf + at, sizeof buf - (size_t) at, " %s%s=%.2f,%.2f", phase_name(p),
                                is_gpu_phase(p) ? "(gpu)" : "", (double) v / 1e6 / wd, (double) v / 1e6 / td);
        }
        if (at > 0 && at < (int) sizeof buf)
            at += std::snprintf(buf + at, sizeof buf - (size_t) at, " | prefill ms/1k-pf-tok:");
        for (size_t i = 0; i < kPhases && at > 0 && at < (int) sizeof buf; ++i) {
            const Ph p = (Ph) i;
            if (p == Ph::Count || count(p) == 0 || !is_prefill_phase(p)) continue;
            const uint64_t v = ns(p);
            at += std::snprintf(buf + at, sizeof buf - (size_t) at, " %s=%.2f", phase_name(p),
                                pfd > 0.0 ? (double) v / 1e6 / pfd : 0.0);
        }
        if (at > 0 && at < (int) sizeof buf)
            at += std::snprintf(buf + at, sizeof buf - (size_t) at, " | pf_stream=%.1f MiB",
                                (double) bytes(Ph::PfStream) / 1048576.0);
        if (at > 0 && at < (int) sizeof buf)
            at += std::snprintf(buf + at, sizeof buf - (size_t) at, " | draft: win=%llu acc=%llu off=%llu (mtp %llu/%llu, "
                                                                   "lookup %llu/%llu) | promo/tok=%.3f | hits:",
                                (unsigned long long) draft_windows(), (unsigned long long) (taken(false) + taken(true)),
                                (unsigned long long) (offers(false) + offers(true)), (unsigned long long) taken(false),
                                (unsigned long long) offers(false), (unsigned long long) taken(true),
                                (unsigned long long) offers(true), (double) promos() / td);
        const size_t nl = std::max(layers_seen(), layers_total_.load(std::memory_order_relaxed));
        for (size_t i = 0; i < nl && at > 0 && at < (int) sizeof buf; ++i) {
            const uint64_t pk = layer_picks((int) i);
            if (pk == 0)
                at += std::snprintf(buf + at, sizeof buf - (size_t) at, "%s-", i == 0 ? "" : ",");
            else
                at += std::snprintf(buf + at, sizeof buf - (size_t) at, "%s%.0f", i == 0 ? "" : ",",
                                    100.0 * (double) layer_hits((int) i) / (double) pk);
        }
        return std::string(buf, at > 0 ? std::min((size_t) at, sizeof buf - 1) : 0);
    }

private:
    std::atomic<uint64_t> ns_[kPhases]{};
    std::atomic<uint64_t> gpu_ns_[kPhases]{};
    std::atomic<uint64_t> bytes_[kPhases]{};
    std::atomic<uint64_t> n_[kPhases]{};
    std::atomic<uint64_t> req_{0};
    std::atomic<uint64_t> wins_{0};
    std::atomic<uint64_t> tokens_{0};
    std::atomic<uint64_t> pf_tokens_{0};
    std::atomic<uint64_t> draft_offers_[2]{};
    std::atomic<uint64_t> draft_taken_[2]{};
    std::atomic<uint64_t> draft_wins_{0};
    std::atomic<uint64_t> promos_{0};
    std::atomic<uint64_t> l_hits_[kMaxLayers]{};
    std::atomic<uint64_t> l_picks_[kMaxLayers]{};
    std::atomic<uint64_t> n_layers_{0};
    std::atomic<size_t> layers_total_{0};
};

inline Profiler& g() {
    static Profiler p;
    return p;
}

// A host-time scope.  The constructor/destructor are the whole cost when the switch is on (two clock reads and one
// relaxed add), and nothing when it is off.
struct Scope {
    Ph p_;
    uint64_t t0_;
    explicit Scope(Ph p) : p_(p), t0_(enabled() ? now_ns() : 0) {}
    // A scope a call site can leave out (e.g. a token-by-token prefill, which must not land in the decode buckets).
    Scope(Ph p, bool also) : p_(p), t0_((also && enabled()) ? now_ns() : 0) {}
    ~Scope() {
        if (t0_ != 0) g().add_ns(p_, now_ns() - t0_);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

// The measurement point a call site adds: LING_PROF_SCOPE(LaneCpu); one per line (the name carries __LINE__).
#define LING_PROF_CAT2(a, b) a##b
#define LING_PROF_CAT(a, b) LING_PROF_CAT2(a, b)
#define LING_PROF_SCOPE(name) \
    ::ling::prof::Scope LING_PROF_CAT(ling_prof_scope_, __LINE__)(::ling::prof::Ph::name)

// ------------------------------- trace -------------------------------
//
// The file: a 48-byte fixed header, then two arrays of n_layers 4-byte values (VRAM slots, blob bytes), padded to
// 8 bytes - then fixed-size records, little endian:
//
//   0   char[8]  "LNGTRC01"
//   8   u32      version (1)
//   12  u32      header_bytes (48 + 8 * n_layers, padded to a multiple of 8)
//   16  u32      n_layers      (trunk MoE layers, plus the MTP block when it is loaded)
//   20  u32      n_dense_lead  (the dense FFN layers in front: they do not route, so they are not in a record)
//   24  u32      n_expert
//   28  u32      n_used        (experts routed per position: 8 for Ling 3.2 air)
//   32  u32      record_bytes  (8 + n_layers * (2 * n_used + 2))
//   36  u32      flags         (bit 0: prefill positions are in the file)
//   40  u64      reserved (0)
//   48  i32      slots[n_layers]      (VRAM slots per layer at start; -1: none)
//   ... u32      blob_bytes[n_layers] (bytes per expert blob of that layer)
//   ... (pad to 8)
//
// A record: u32 pos, u16 win, u8 phase (0 prefill, 1 decode, 2 draft), u8 accepted (0 no, 1 yes, 2 not applicable),
// then per layer n_used u16 expert ids followed by one u16 mask (bit i set = that expert was VRAM resident).
enum : uint8_t { kTrPrefill = 0, kTrDecode = 1, kTrDraft = 2 };
enum : uint8_t { kAccNo = 0, kAccYes = 1, kAccNa = 2 };

class Trace {
public:
    static constexpr size_t kFixedHeader = 48;

    Trace() = default;
    Trace(const Trace&) = delete;
    Trace& operator=(const Trace&) = delete;
    ~Trace() { close(); }

    // Opens the file and writes the header.  n_layers records' layer count, slots/blob_bytes one per layer.
    bool open(const std::string& path, size_t max_bytes, uint32_t n_layers, uint32_t n_dense_lead, uint32_t n_expert,
              uint32_t n_used, const std::vector<int32_t>& slots, const std::vector<uint32_t>& blob_bytes,
              std::string* err = nullptr) {
        close();
        if (n_layers == 0 || n_used == 0 || slots.size() < n_layers || blob_bytes.size() < n_layers) {
            if (err != nullptr) *err = "ling trace: header arrays do not match the layer count";
            return false;
        }
        path_ = path;
        max_bytes_ = max_bytes > 0 ? max_bytes : (512ULL << 20);
        n_layers_ = n_layers;
        n_used_ = n_used;
        record_bytes_ = 8 + n_layers * (2 * n_used + 2);
        header_.assign(header_bytes(), 0);
        std::memcpy(header_.data(), "LNGTRC01", 8);
        put_u32(header_.data() + 8, kVersion);
        put_u32(header_.data() + 12, (uint32_t) header_.size());
        put_u32(header_.data() + 16, n_layers);
        put_u32(header_.data() + 20, n_dense_lead);
        put_u32(header_.data() + 24, n_expert);
        put_u32(header_.data() + 28, n_used);
        put_u32(header_.data() + 32, (uint32_t) record_bytes_);
        put_u32(header_.data() + 36, kFlagPrefill);
        for (uint32_t i = 0; i < n_layers; ++i) {
            put_u32(header_.data() + kFixedHeader + 4 * (size_t) i, (uint32_t) slots[i]);
            put_u32(header_.data() + kFixedHeader + 4 * (size_t) n_layers + 4 * (size_t) i, blob_bytes[i]);
        }
        rec_.assign(record_bytes_, 0);
        buf_.clear();
        buf_.reserve(kBufBytes);
        written_ = 0;
        rotations_ = 0;
        return open_file(err);
    }

    bool on() const { return f_ != nullptr; }
    size_t record_bytes() const { return record_bytes_; }
    uint32_t n_layers() const { return n_layers_; }
    uint64_t rows_written() const { return rows_; }
    uint64_t bytes_written() const { return written_; }
    uint32_t rotations() const { return rotations_; }

    // One position.  ids/mask hold n_layers * n_used / n_layers entries (little endian uint16 words).
    void row(uint32_t pos, uint16_t win, uint8_t phase, uint8_t accepted, const uint16_t* ids, const uint16_t* mask) {
        if (f_ == nullptr) return;
        put_u32(rec_.data(), pos);
        rec_[4] = (uint8_t) (win & 0xff);
        rec_[5] = (uint8_t) (win >> 8);
        rec_[6] = phase;
        rec_[7] = accepted;
        size_t at = 8;
        for (uint32_t l = 0; l < n_layers_; ++l) {
            for (uint32_t j = 0; j < n_used_; ++j) {
                const uint16_t v = ids != nullptr ? ids[(size_t) l * n_used_ + j] : 0xffffu;
                rec_[at++] = (uint8_t) (v & 0xff);
                rec_[at++] = (uint8_t) (v >> 8);
            }
            const uint16_t m = mask != nullptr ? mask[l] : 0u;
            rec_[at++] = (uint8_t) (m & 0xff);
            rec_[at++] = (uint8_t) (m >> 8);
        }
        buf_.insert(buf_.end(), rec_.begin(), rec_.end());
        ++rows_;
        if (buf_.size() >= kBufBytes) flush();
    }

    void flush() {
        if (f_ == nullptr || buf_.empty()) return;
        if (written_ > 0 && written_ + buf_.size() > max_bytes_) {
            rotate();
            if (f_ == nullptr) return;
        }
        const size_t n = std::fwrite(buf_.data(), 1, buf_.size(), f_);
        written_ += n;
        buf_.clear();
        std::fflush(f_);
    }

    void close() {
        if (f_ == nullptr) return;
        flush();
        std::fclose(f_);
        f_ = nullptr;
    }

    size_t header_bytes() const { return kFixedHeader + 8 * (size_t) n_layers_; }
    const std::vector<uint8_t>& header() const { return header_; }
    static void put_u32(void* p, uint32_t v) {
        uint8_t* b = (uint8_t*) p;
        b[0] = (uint8_t) (v & 0xff);
        b[1] = (uint8_t) ((v >> 8) & 0xff);
        b[2] = (uint8_t) ((v >> 16) & 0xff);
        b[3] = (uint8_t) ((v >> 24) & 0xff);
    }
    static uint32_t get_u32(const void* p) {
        const uint8_t* b = (const uint8_t*) p;
        return (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
    }
    static constexpr uint32_t kVersion = 1;
    static constexpr uint32_t kFlagPrefill = 1;

private:
    static constexpr size_t kBufBytes = 1u << 20;

    bool open_file(std::string* err) {
        f_ = std::fopen(path_.c_str(), "wb");
        if (f_ == nullptr) {
            if (err != nullptr) *err = "ling trace: cannot open " + path_;
            return false;
        }
        if (std::fwrite(header_.data(), 1, header_.size(), f_) != header_.size()) {
            if (err != nullptr) *err = "ling trace: cannot write the header of " + path_;
            std::fclose(f_);
            f_ = nullptr;
            return false;
        }
        written_ = header_.size();
        std::fflush(f_);
        return true;
    }

    void rotate() {
        std::fclose(f_);
        f_ = nullptr;
        const std::string old = path_ + ".1";
        std::remove(old.c_str());
        std::rename(path_.c_str(), old.c_str());
        ++rotations_;
        written_ = 0;
        std::string err;
        open_file(&err);
        if (f_ == nullptr) std::fprintf(stderr, "%s\n", err.c_str());
    }

    FILE* f_ = nullptr;
    std::string path_;
    size_t max_bytes_ = 512ULL << 20;
    uint32_t n_layers_ = 0;
    uint32_t n_used_ = 0;
    size_t record_bytes_ = 0;
    uint64_t written_ = 0;
    uint64_t rows_ = 0;
    uint32_t rotations_ = 0;
    std::vector<uint8_t> header_;
    std::vector<uint8_t> buf_;
    std::vector<uint8_t> rec_;
};

// Reader for the trace (the unit test's round trip; tools/ling_trace.py reads the same bytes from Python).
struct TraceHead {
    uint32_t version = 0;
    uint32_t header_bytes = 0;
    uint32_t n_layers = 0;
    uint32_t n_dense_lead = 0;
    uint32_t n_expert = 0;
    uint32_t n_used = 0;
    uint32_t record_bytes = 0;
    uint32_t flags = 0;
    std::vector<int32_t> slots;
    std::vector<uint32_t> blob_bytes;
};

struct TraceRow {
    uint32_t pos = 0;
    uint16_t win = 0;
    uint8_t phase = 0;
    uint8_t accepted = 0;
    std::vector<uint16_t> ids;    // n_layers * n_used
    std::vector<uint16_t> mask;   // n_layers
};

class TraceReader {
public:
    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        f_ = std::fopen(path.c_str(), "rb");
        if (f_ == nullptr) {
            if (err != nullptr) *err = "ling trace: cannot open " + path;
            return false;
        }
        uint8_t fix[Trace::kFixedHeader];
        if (std::fread(fix, 1, sizeof fix, f_) != sizeof fix || std::memcmp(fix, "LNGTRC01", 8) != 0) {
            if (err != nullptr) *err = "ling trace: not a trace file (magic)";
            close();
            return false;
        }
        h_ = TraceHead{};
        h_.version = Trace::get_u32(fix + 8);
        h_.header_bytes = Trace::get_u32(fix + 12);
        h_.n_layers = Trace::get_u32(fix + 16);
        h_.n_dense_lead = Trace::get_u32(fix + 20);
        h_.n_expert = Trace::get_u32(fix + 24);
        h_.n_used = Trace::get_u32(fix + 28);
        h_.record_bytes = Trace::get_u32(fix + 32);
        h_.flags = Trace::get_u32(fix + 36);
        if (h_.version != Trace::kVersion || h_.n_layers == 0 || h_.n_used == 0 ||
            h_.header_bytes != Trace::kFixedHeader + 8 * (size_t) h_.n_layers ||
            h_.record_bytes != 8 + h_.n_layers * (2 * h_.n_used + 2)) {
            if (err != nullptr) *err = "ling trace: header does not add up";
            close();
            return false;
        }
        std::vector<uint8_t> rest(h_.header_bytes - Trace::kFixedHeader);
        if (!rest.empty() && std::fread(rest.data(), 1, rest.size(), f_) != rest.size()) {
            if (err != nullptr) *err = "ling trace: truncated header";
            close();
            return false;
        }
        h_.slots.resize(h_.n_layers);
        h_.blob_bytes.resize(h_.n_layers);
        for (uint32_t i = 0; i < h_.n_layers; ++i) {
            h_.slots[i] = (int32_t) Trace::get_u32(rest.data() + 4 * (size_t) i);
            h_.blob_bytes[i] = Trace::get_u32(rest.data() + 4 * (size_t) h_.n_layers + 4 * (size_t) i);
        }
        rec_.resize(h_.record_bytes);
        return true;
    }

    void close() {
        if (f_ != nullptr) std::fclose(f_);
        f_ = nullptr;
    }

    ~TraceReader() { close(); }

    const TraceHead& head() const { return h_; }
    uint64_t rows() const { return rows_; }

    bool next(TraceRow& out) {
        if (f_ == nullptr) return false;
        if (std::fread(rec_.data(), 1, rec_.size(), f_) != rec_.size()) return false;
        ++rows_;
        out.pos = Trace::get_u32(rec_.data());
        out.win = (uint16_t) (rec_[4] | ((uint16_t) rec_[5] << 8));
        out.phase = rec_[6];
        out.accepted = rec_[7];
        out.ids.assign((size_t) h_.n_layers * h_.n_used, 0);
        out.mask.assign(h_.n_layers, 0);
        size_t at = 8;
        for (uint32_t l = 0; l < h_.n_layers; ++l) {
            for (uint32_t j = 0; j < h_.n_used; ++j) {
                out.ids[(size_t) l * h_.n_used + j] = (uint16_t) (rec_[at] | ((uint16_t) rec_[at + 1] << 8));
                at += 2;
            }
            out.mask[l] = (uint16_t) (rec_[at] | ((uint16_t) rec_[at + 1] << 8));
            at += 2;
        }
        return true;
    }

private:
    FILE* f_ = nullptr;
    TraceHead h_{};
    std::vector<uint8_t> rec_;
    uint64_t rows_ = 0;
};

// The process's one trace writer (the model opens it once, the serve loop never sees it).
inline Trace& gtr() {
    static Trace t;
    return t;
}

}  // namespace prof
}  // namespace ling
