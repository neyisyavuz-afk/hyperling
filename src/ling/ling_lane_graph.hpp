// src/ling/ling_lane_graph.hpp - the lane doorbell's flag protocol (part M: decode with the CPU lane and no host
// work on the critical path).
//
// A decode window's whole layer run is ONE CUDA graph.  A layer whose experts partly live in RAM publishes its
// routing package (ids / weights / who) from a kernel into mapped pinned host memory and rings a doorbell; the lane
// - the thread that launched the graph - polls, computes the layer's CPU rows into mapped memory and acks; the GPU
// waits for the ack (cuStreamWaitValue32 where the driver captures one, else a one-thread spin kernel) and adds
// those rows to the layer's output.  No host sync, no D2H/H2D round trip and no launch per layer sits in the chain.
//
// The protocol, all words 32-bit, one cache line per slot (the publisher is a kernel's thread 0, its fences are
// __threadfence_system; a device's PCIe stores reach the host in program order, and x86 store-order makes the host's
// stores reach the device in order - the fences are what makes that a rule rather than an accident):
//
//   publish   payload stores ...  fence   ack = 0, rows = 0   fence   seq = next_seq(counter)      (>= 1)
//   pending   seq != 0 && seq != seen                        (the lane's half, host memory)
//   served    out stores ...      fence   rows = n           fence   ack = 1 ; seen = seq
//   release   rows = 0            fence   ack = 1            (the watchdog: the GPU runs on, the window is failed)
//
// The ack is a plain 0/1 word, not the sequence: a captured cuStreamWaitValue32 compares cyclically
// ((int32_t)(*addr - value) >= 0), so a wait of `ack >= 1` keeps working across the sequence's wrap - and the
// sequence stays the lane's own guard against serving a stale doorbell twice.
//
// This header is host code only (no CUDA): tests/ling_lane_graph_test.cpp drives the same protocol with host threads
// in place of the GPU.  The engine's other half is ling_kernels.cu's lane_publish / lane_wait / lane_add_rows, which
// write and read these words in exactly this order.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace ling::laneg {

/// One doorbell, in mapped pinned host memory - one per (GPU, layer).  64 bytes: a slot's own cache line, so a busy
/// neighbour's stores never pull its words over PCIe.
struct alignas(64) Doorbell {
    uint32_t seq;    ///< the publisher's generation (0: never published, else >= 1)
    uint32_t ack;    ///< 0 while unserved, 1 once the lane's rows are out (or the watchdog released them)
    uint32_t rows;   ///< how many rows of the slot's `out` the GPU must add (0: nothing)
    uint32_t fail;   ///< the lane gave up on this slot (diagnostics: which one)
    uint32_t pad[12];
};

/// The ack's one value: "the lane's rows are out".  A plain 0/1 word, not the sequence - see the note above.
constexpr uint32_t kAcked = 1u;

/// A slot's next generation: 1, 2, ... and 1 again after the 32-bit wrap; 0 stays "never published".
constexpr uint32_t next_seq(uint32_t v) { return (v + 1u == 0u) ? 1u : v + 1u; }

/// The host half of one slot's handshake.  `db` points into mapped memory in the engine; in the test it is a plain
/// host object that a thread publishes into (the GPU's stand-in).
class Slot {
public:
    Slot() = default;
    explicit Slot(Doorbell* db) : db_(db) {}

    Doorbell* doorbell() const { return db_; }

    /// The publisher's side (the publish kernel's stores, here with host threads so the test can drive it): the
    /// caller has written the payload already; this fences those stores in, clears the ack, and rings with the next
    /// generation of `counter`.  Returns it.
    uint32_t publish(uint32_t& counter) {
        const uint32_t g = next_seq(counter);
        counter = g;
        fence();
        store(db_->ack, 0u);
        store(db_->rows, 0u);
        fence();
        store(db_->seq, g);
        return g;
    }

    /// The generation waiting to be served (0: none).  A generation is served at most once: a doorbell the lane has
    /// already answered is not work again.
    uint32_t pending() const {
        if (db_ == nullptr) return 0u;
        const uint32_t s = load(db_->seq);
        return (s != 0u && s != seen_) ? s : 0u;
    }

    /// The lane's side: `rows` rows of the slot's `out` are written (0: this window has no lane work for the slot).
    /// `seq` is the generation `pending()` returned; if the publisher moved on meanwhile (a protocol violation), the
    /// slot is marked and the caller fails the window instead of answering the wrong generation.
    bool served(uint32_t seq, uint32_t rows) {
        fence();
        store(db_->rows, rows);
        fence();
        const bool same = load(db_->seq) == seq;
        if (!same) store(db_->fail, load(db_->fail) | 2u);
        seen_ = seq;
        store(db_->ack, kAcked);
        return same;
    }

    /// The watchdog: let the GPU's wait pass with no lane rows at all - the window is reported failed by the caller,
    /// so whatever is in `out` is never used.
    void release() {
        if (db_ == nullptr) return;
        store(db_->rows, 0u);
        fence();
        store(db_->ack, kAcked);
    }

    /// The lane gave up on this slot (bookkeeping for the report; the GPU does not read it).
    void fail(uint32_t why) { if (db_ != nullptr) store(db_->fail, load(db_->fail) | why); }
    uint32_t failed() const { return db_ == nullptr ? 0u : load(db_->fail); }
    bool acked() const { return db_ != nullptr && load(db_->ack) == kAcked; }
    uint32_t seq() const { return db_ == nullptr ? 0u : load(db_->seq); }
    uint32_t seen() const { return seen_; }
    void forget(uint32_t s) { seen_ = s; }   ///< (a fresh run: treat `s` as already served)

private:
    // volatile + a fence: the device wrote these words over PCIe, so every read must really go to memory, and the
    // payload it published before the doorbell must be read after it (the compiler and the CPU are told by fence()).
    static uint32_t load(const uint32_t& w) { return *(const volatile uint32_t*) &w; }
    static void store(uint32_t& w, uint32_t v) { *(volatile uint32_t*) &w = v; }
    static void fence() {
#if defined(__x86_64__) || defined(_M_X64)
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }

    Doorbell* db_ = nullptr;
    uint32_t seen_ = 0;   ///< the generation last served
};

/// A window's deadline (the watchdog).  `ms` from construction; 0: no deadline (the tests' long cases).
class Deadline {
public:
    explicit Deadline(unsigned long long ms = 0)
        : ms_(ms), t0_(std::chrono::steady_clock::now()) {}
    bool expired() const {
        if (ms_ == 0) return false;
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0_).count() >=
               (long long) ms_;
    }
    unsigned long long ms() const { return ms_; }

private:
    unsigned long long ms_ = 0;
    std::chrono::steady_clock::time_point t0_;
};

/// A poll loop's inter-iteration pause: one core's worth of back-off, so the lane's workers keep the machine.
inline void pause_spin(unsigned* spin) {
    if (spin != nullptr && ++*spin >= 64u) {
        *spin = 0;
        std::this_thread::yield();
        return;
    }
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#endif
}

/// One poll over `slots`: `serve(i, seq)` computes slot i's rows and returns how many rows the GPU must add.
/// Returns the number of slots served (0: nothing was waiting).
template <class Serve>
int serve_pending(std::vector<Slot>& slots, Serve&& serve) {
    int n = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        const uint32_t g = slots[i].pending();
        if (g == 0u) continue;
        const uint32_t rows = (uint32_t) serve(i, g);
        if (!slots[i].served(g, rows)) return -1;   // (the publisher moved on: the caller fails the window)
        ++n;
    }
    return n;
}

/// A layer's GPU-fetch share - how many of its CPU-side picks the card copies in itself (`k_gpu`, and with it the
/// card-side adapt of the residency).  One rule for the layer paths, the graph's capture and the window's promotions
/// (ling_model.cu's k_gpu_for is this with the engine's state): `shift` is the busy-CPU shift that run_cpu_entries
/// moves (T = 1) - which is why a caller takes the value ONCE, before its lane work, and hands it on.
constexpr int k_gpu_rule(bool repeatable, bool host_pinned, bool sparse, bool mix, int shift, int mix_k_gpu) {
    return (!repeatable && host_pinned && !sparse && (mix || shift > 0)) ? (mix_k_gpu > shift ? mix_k_gpu : shift) : 0;
}

/// The host's promotion may move a slot only where the card does not adapt the layer itself (k_gpu == 0) - two
/// movers on one slot table put two experts on one slot.  --repeatable promotes only with --promote-async.
constexpr bool promo_host_gate(bool repeatable, bool promote_async_layer, int k_gpu) {
    return (!repeatable || promote_async_layer) && k_gpu == 0;
}

/// The CPU lane has a format for the layer: one gate/up type, or (--lane-mixed, part N) a mixed pair the lane's
/// experts were set up for - never under --lane-parity (its row-wise sum has no mixed path).
constexpr bool lane_ok_rule(bool mixed_gu, bool cex_mixed_gu, bool lane_parity) {
    return !mixed_gu || (cex_mixed_gu && !lane_parity);
}

/// "This layer goes over the CPU lane" - the one definition ffn_moe_decode, ffn_moe_decode_win, lg_init and the
/// window's promotions share (part X: built on lane_ok_rule, so --lane-mixed's layers get a doorbell like any other).
constexpr bool lane_layer_rule(bool all_resident, bool lane_ok, bool offload_cpu, bool offload_mix, bool host_pinned) {
    return !all_resident && lane_ok && (offload_cpu || offload_mix || !host_pinned);
}

/// How a window's start completes the promotions the previous window's end issued (part X).
///  kStream: the decode stream waits for each copy's event ahead of the launch (cudaStreamWaitEvent) - the host does
///           not block; every publish of the window comes after the copies in stream order, so the lane is never
///           handed an expert whose host slot a copy is still writing.
///  kHost:   the host waits (cudaEventSynchronize) before it launches - part M's d0f8796c, kept for the A/B
///           (LING_LANE_PROMO_WAIT=host).
/// Both switch the promoted expert in at the same window, so the placement is the same.
enum class PromoWait { kStream, kHost };
inline PromoWait promo_wait_mode(const char* env) {
    return (env != nullptr && env[0] == 'h') ? PromoWait::kHost : PromoWait::kStream;
}

/// --host-sparse (part X): the victim of a promotion has no RAM copy until its VRAM slot is saved - a D2H copy into a
/// free host slot, issued at the previous window's end and possibly still in flight while the next window is posted.
/// The lane may compute that expert in the next window (it is a miss now) and must read the saved bytes, not the
/// slot's old content.  The guard is the lane's own check of that one copy: `arm` at the window's start (the
/// completion), and before the lane reads the victim's host slot, `settle` asks the copy's event (`query`: true when
/// done) and waits for it (`wait`) if it is still running.  With PromoWait::kStream the card cannot have published
/// before the copy was done, so `settle` never waits - its count of waits is a protocol check, 0 in a healthy run;
/// it is also what keeps a lane served outside the graph (the first token, the plain path after an abort) right.
class SaveGuard {
public:
    void arm(int victim) { v_ = victim; }
    void clear() { v_ = -1; }
    bool armed() const { return v_ >= 0; }
    bool covers(int e) const { return v_ >= 0 && e == v_; }
    /// True when the copy was still running and had to be waited for.  Disarms: the copy is done afterwards.
    template <class Query, class Wait>
    bool settle(Query&& query, Wait&& wait) {
        if (v_ < 0) return false;
        const bool done = query();
        if (!done) wait();
        v_ = -1;
        return !done;
    }

private:
    int v_ = -1;
};

/// What a recorded window graph baked in from the host's placement state: each layer's `k_gpu` at the capture
/// (index il - l0).  A graph replays that value whatever the host's state is now, so (a) the promotions after the
/// window must be decided with the captured value, not a fresh k_gpu_rule, and (b) a graph whose values differ from
/// the current ones is recorded anew before it runs again - otherwise the graph and the plain path drift apart.
struct CaptureSig {
    std::vector<int> k_gpu;
    bool valid = false;

    void record(std::vector<int> now) {
        k_gpu = std::move(now);
        valid = true;
    }
    void clear() {
        k_gpu.clear();
        valid = false;
    }
    /// The graph must be recorded again: never recorded, or a layer's share is not what it baked in.
    bool stale(const std::vector<int>& now) const { return !valid || now != k_gpu; }
    /// The captured share of layer index i; -1 (no host promotion: the gate wants 0) where nothing was captured.
    int at(int i) const { return (valid && i >= 0 && i < (int) k_gpu.size()) ? k_gpu[(size_t) i] : -1; }
};

/// The abort's drain.  A window given up on keeps running on the card: every later layer re-arms its doorbell
/// (ack = 0) and waits again, so one release would let one wait pass and leave the next one hanging (forever with a
/// captured cuStreamWaitValue32, the spin bound per layer otherwise).  This answers every generation that rings -
/// rows = 0, ack = 1, nothing is added - until `done()` says the graph is through, or `dl` runs out.
/// Returns true when the graph was seen done.
template <class Done>
bool drain_release(std::vector<Slot>& slots, Done&& done, const Deadline& dl) {
    unsigned spin = 0;
    for (auto& s : slots) s.release();   // (the generation the window failed on, whether or not it is re-read)
    for (;;) {
        for (auto& s : slots) {
            const uint32_t g = s.pending();
            if (g != 0u) (void) s.served(g, 0u);   // (a publisher that moved on meanwhile: the next sweep has it)
        }
        if (done()) return true;
        if (dl.expired()) return false;
        pause_spin(&spin);
    }
}

}  // namespace ling::laneg
