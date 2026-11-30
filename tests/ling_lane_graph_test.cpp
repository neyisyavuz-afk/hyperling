// tests/ling_lane_graph_test.cpp - the lane doorbell's flag protocol (src/ling/ling_lane_graph.hpp), driven by host
// threads in place of the GPU: a "card" thread publishes the way ling_kernels.cu's lane_publish does and waits the
// way lane_wait / a captured cuStreamWaitValue32 does; the test's own thread is the lane.
//
// Covered, as part M asks: the sequence (a generation is served once, in order, with its own payload), the overflow
// (the sequence wraps 0xFFFFFFFF -> 1 and the lane still sees the next window as new work, while a stale ack cannot
// pass a re-armed doorbell), and the abort (a lane that gives up - or a watchdog that releases a window - lets the
// GPU's bounded wait end with rows = 0 instead of hanging, and the timeout path is taken when nothing releases it).
#include "ling_lane_graph.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using ling::laneg::Deadline;
using ling::laneg::Doorbell;
using ling::laneg::next_seq;
using ling::laneg::Slot;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

// A "card": the publish a kernel does, then the wait its stream does.  `bounded_ms` is the spin kernel's own timeout
// (0: none), so a lane that never answers is a failing window and not a hanging test.
struct Card {
    Doorbell* db = nullptr;
    uint32_t counter = 0;

    void publish(uint32_t seq_payload) {
        db->seq = 0;   // (the payload region: here the seq itself stands for ids/w/who, which is all the test needs)
        Slot s(db);
        db->rows = 0xDEADu;   // (a stale rows must never look like this window's)
        s.publish(counter);
        (void) seq_payload;
    }

    // The wait: ack >= 1, or give up after `bounded_ms` (the kernel's bound) - true when the ack came.
    bool wait(uint32_t want_ack = ling::laneg::kAcked, int bounded_ms = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        Slot s(db);
        (void) s;
        for (;;) {
            if (*(volatile uint32_t*) &db->ack >= want_ack) return true;
            if (bounded_ms > 0 &&
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >=
                    bounded_ms)
                return false;
            std::this_thread::yield();
        }
    }
};

// ---------------------------------------------------------------- sequence: one generation, one serve
void test_sequence() {
    Doorbell db{};
    Slot lane(&db);
    uint32_t counter = 0;
    int served = 0, rows_seen = 0;
    for (int win = 1; win <= 5; ++win) {
        // the card publishes the window
        db.ack = 0;
        db.rows = 0xDEADu;
        db.seq = 0;
        Slot pub(&db);
        pub.publish(counter);
        check(db.seq == (uint32_t) win, "the window's generation counts 1, 2, 3, ...");
        check(db.ack == 0, "a publish re-arms the ack");
        check(db.rows == 0, "a publish clears the rows");
        const uint32_t g = lane.pending();
        check(g == (uint32_t) win, "the lane sees the new generation");
        // serve it: rows = the window's lane work (here: one row for odd windows, none for even)
        const uint32_t rows = (win & 1) ? 1u : 0u;
        check(lane.served(g, rows), "served() sees the generation it answers");
        check(db.ack == ling::laneg::kAcked, "served() acks");
        check(db.rows == rows, "served() publishes its row count");
        check(lane.pending() == 0, "a served generation is not work again");
        ++served;
        rows_seen += (int) rows;
        // a second poll must not serve it twice
        check(lane.pending() == 0, "a second poll serves nothing");
    }
    check(served == 5, "every window was served exactly once");
    check(rows_seen == 3, "the odd windows carried a row");
    // and the doorbell is one cache line wide, so a slot's words never share one with its neighbour
    check(sizeof(Doorbell) == 64, "a doorbell is 64 bytes");
}

// ---------------------------------------------------------------- overflow: 0xFFFFFFFF -> 1 is still new work
void test_overflow() {
    Doorbell db{};
    Slot lane(&db);
    uint32_t counter = 0xFFFFFFFDu;   // (2 publishes to the wrap)
    db.ack = 0;
    Slot pub(&db);
    pub.publish(counter);
    check(db.seq == 0xFFFFFFFEu, "the generation before the wrap");
    uint32_t g = lane.pending();
    check(g == 0xFFFFFFFEu, "the lane sees it");
    lane.served(g, 1);
    pub.publish(counter);
    check(db.seq == 0xFFFFFFFFu, "the last generation");
    g = lane.pending();
    check(g == 0xFFFFFFFFu, "the lane sees the last generation");
    lane.served(g, 1);
    check(db.ack == ling::laneg::kAcked, "and acks it");
    // the wrap: next_seq must skip 0, the protocol's "never published"
    check(next_seq(0xFFFFFFFFu) == 1u, "the sequence wraps to 1, not 0");
    pub.publish(counter);
    check(db.seq == 1u, "after the wrap the generation is 1 again");
    check(counter == 1u, "and the counter wrapped with it");
    check(lane.pending() == 1u, "a generation after the wrap is new work, not a repeat");
    // the ack is a constant 0/1: a wait of `ack >= 1` cannot be fooled by the cyclic comparison a captured
    // cuStreamWaitValue32 does (a sequence as the ack value would be: 0xFFFFFFFF - 1 is negative cyclically)
    lane.served(1u, 2);
    check(db.ack == 1u, "the ack stays 1 across the wrap");
    // a re-armed doorbell must not look served because the previous ack was 1
    pub.publish(counter);
    check(db.ack == 0, "the publish re-arms it");
    check(lane.pending() == 2u, "and the lane sees generation 2");
    // ... and a lane that answers a *stale* generation is caught instead of answering the wrong window
    Doorbell db2{};
    Slot lane2(&db2);
    uint32_t c2 = 0;
    Slot pub2(&db2);
    pub2.publish(c2);                 // g = 1
    const uint32_t g1 = lane2.pending();
    pub2.publish(c2);                 // g = 2, before the lane answered 1
    check(!lane2.served(g1, 1), "serving a generation the publisher has left is caught");
    check((lane2.failed() & 2u) != 0, "and marked on the slot");
}

// ---------------------------------------------------------------- abort: a release ends the wait, no hang
void test_abort() {
    // (a) the watchdog releases the window: the card's wait passes with rows = 0, i.e. no lane rows are added
    Doorbell db{};
    Slot lane(&db);
    uint32_t counter = 0;
    Slot pub(&db);
    pub.publish(counter);
    lane.release();
    Card card{&db, counter};
    check(card.wait(ling::laneg::kAcked), "a released doorbell lets the GPU's wait pass");
    check(db.rows == 0, "the release leaves no rows to add");
    check(db.ack == 1, "and the ack is up");
    // the lane must not now answer the window it was released on: the window is failed anyway, but a second ack
    // for a generation would be the stale-ack bug
    check(lane.pending() == 1u, "the released generation is still pending for the lane");

    // (b) nothing releases it: the bounded wait gives up (the spin kernel's timeout) instead of hanging
    Doorbell db2{};
    Card card2{&db2, 0};
    card2.publish(0);
    const auto t0 = std::chrono::steady_clock::now();
    check(!card2.wait(ling::laneg::kAcked, 30), "an unanswered doorbell times out");
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(ms >= 25 && ms < 2000, "and it takes about its bound");

    // (c) a slot that fails: the doorbell says which one, and `pending` still offers the work (the loop decides)
    Doorbell db3{};
    Slot lane3(&db3);
    uint32_t c3 = 0;
    Slot pub3(&db3);
    pub3.publish(c3);
    lane3.fail(4u);
    check(lane3.failed() == 4u, "a slot's failure is readable");
    check(lane3.pending() == 1u, "a failed slot's generation is still pending");

    // (d) the deadline: expired only after its interval, and 0 means never
    Deadline dl(20);
    check(!dl.expired(), "a fresh deadline has not expired");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    check(dl.expired(), "and does after its interval");
    Deadline never(0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(!never.expired(), "0 is no deadline");
}

// ---------------------------------------------------------------- a window as the engine polls it
// Four slots, three windows, the way ling_model.cu's serve loop runs: publish all slots of a window, poll them all,
// serve, and the card's waits come back with the row counts the lane decided.
void test_window() {
    std::vector<Doorbell> dbs(4);
    std::vector<Slot> lane;
    for (auto& d : dbs) lane.emplace_back(&d);
    std::vector<uint32_t> counter(4, 0);
    // the window's per-slot lane work: slot 0 and 3 have rows, 1 and 2 none (as a route's `who` decides)
    const uint32_t rows_of[4] = {1u, 0u, 0u, 2u};
    std::vector<uint32_t> got(4, 0), payload(4, 0);
    for (int win = 0; win < 3; ++win) {
        for (size_t i = 0; i < dbs.size(); ++i) {
            dbs[i].ack = 0;
            dbs[i].rows = 0xDEADu;
            dbs[i].seq = 0;
            Slot pub(&dbs[i]);
            pub.publish(counter[i]);
            payload[i] = dbs[i].seq;
        }
        int served = 0;
        for (int poll = 0; poll < 4; ++poll) {
            served += ling::laneg::serve_pending(lane, [&](size_t i, uint32_t) -> int {
                got[i] = payload[i];   // the lane's rows would be computed here
                return (int) rows_of[i];
            });
            // (a second poll in the same window must serve nothing: the generations are answered)
            served += (poll == 0) ? 0 : ling::laneg::serve_pending(lane, [&](size_t, uint32_t) { return 0; });
        }
        check(served == (int) dbs.size(), "every slot of the window was served once");
        for (size_t i = 0; i < dbs.size(); ++i) {
            check(got[i] == (uint32_t) (win + 1), "the payload served is the window's");
            check(dbs[i].rows == rows_of[i], "the row count is the lane's");
            check(dbs[i].ack == ling::laneg::kAcked, "and the ack is up");
        }
    }
}

// ---------------------------------------------------------------- the loop's pause does not spin hot
void test_pause() {
    unsigned spin = 0;
    for (int i = 0; i < 1000; ++i) ling::laneg::pause_spin(&spin);
    check(spin < 64, "the poll loop yields regularly");
}

// ---------------------------------------------------------------- M0: the promotion sees the fetch's k_gpu
// The token path takes k_gpu once, runs the layer's fetch with it, then its lane work (run_cpu_entries, T = 1), which
// may move the busy-CPU shift - and only then the promotion block.  Recomputing k_gpu there decides the promotion on
// a share the fetch never used.  Both directions are wrong: a lost promotion (0 -> 2, the placement drifts from the
// code before 75098f96) and a host promotion on a layer the card adapted this token (2 -> 0, two movers).
void test_promo_kgpu_m0() {
    using ling::laneg::k_gpu_rule;
    using ling::laneg::promo_host_gate;
    // the rule itself: kCpu with no shift = 0, the shift switches it on, kMix takes max(mix_k_gpu, shift)
    check(k_gpu_rule(false, true, false, false, 0, 1) == 0, "kCpu, no busy shift: no GPU fetch");
    check(k_gpu_rule(false, true, false, false, 2, 1) == 2, "the busy shift switches the fetch on");
    check(k_gpu_rule(false, true, false, true, 0, 1) == 1, "kMix: mix_k_gpu");
    check(k_gpu_rule(false, true, false, true, 2, 1) == 2, "kMix with shift: the larger");
    check(k_gpu_rule(true, true, false, true, 2, 1) == 0, "--repeatable: never");
    check(k_gpu_rule(false, false, false, true, 2, 1) == 0, "unpinned host: never");
    check(k_gpu_rule(false, true, true, true, 2, 1) == 0, "sparse host: never");
    check(promo_host_gate(false, false, 0) && !promo_host_gate(false, false, 2), "the gate wants k_gpu == 0");
    check(!promo_host_gate(true, false, 0) && promo_host_gate(true, true, 0), "--repeatable: only --promote-async");

    // one layer of the token path; `lane_shift` is what run_cpu_entries leaves busy_pc_shift_ at
    struct Out { int fetch_k; bool promo; };
    auto token_layer = [&](int& shift, int lane_shift, bool k_from_caller) -> Out {
        const int k = k_gpu_rule(false, true, false, false, shift, 1);   // (ffn_moe_decode: before the fetch)
        shift = lane_shift;                                              // (run_cpu_entries)
        const int k_promo = k_from_caller ? k : k_gpu_rule(false, true, false, false, shift, 1);
        return {k, promo_host_gate(false, false, k_promo)};
    };
    for (int dir = 0; dir < 2; ++dir) {
        const int before = dir == 0 ? 0 : 2, after = dir == 0 ? 2 : 0;
        int sa = before, sb = before;
        const Out fixed = token_layer(sa, after, true);
        const Out recomputed = token_layer(sb, after, false);
        // the reference (the code before 75098f96): promote exactly where the fetch did not adapt
        const bool ref = fixed.fetch_k == 0;
        check(fixed.promo == ref, "the passed k_gpu decides as the old block did");
        check(recomputed.promo != ref, "(and the recomputed one does not: the bug this guards)");
        if (dir == 1) check(!(fixed.fetch_k > 0 && fixed.promo), "no host promotion on a layer the card adapted");
    }
}

// ---------------------------------------------------------------- M2: a graph's baked k_gpu vs the host's now
// A slot table, the card's adapt (on while the graph's baked k_gpu > 0) and the host's promotion (gated on the k_gpu
// it is handed).  The busy shift moves during a window (the lane's run_cpu_entries): the graph still replays its
// capture.  Deciding the promotion with the current k_gpu puts the card's and the host's expert on one slot; the
// captured value keeps them apart, and the stale signature records the graph anew so the next window agrees with
// the plain path again.
void test_capture_sig_m2() {
    using ling::laneg::CaptureSig;
    using ling::laneg::k_gpu_rule;
    using ling::laneg::promo_host_gate;
    const int n_layers = 3;
    auto sig_now = [&](int shift) {
        std::vector<int> v((size_t) n_layers);
        for (int i = 0; i < n_layers; ++i) v[(size_t) i] = k_gpu_rule(false, true, false, false, shift, 1);
        return v;
    };
    // one window: every layer's slot 0 is the contested one; returns how many layers ended with two writers on it
    auto window = [&](const CaptureSig& g, int shift_now, bool use_capture) {
        int clashes = 0;
        for (int i = 0; i < n_layers; ++i) {
            int writers = 0;
            if (g.at(i) > 0) ++writers;   // (the card's adapt: baked into the graph)
            const int k = use_capture ? g.at(i) : k_gpu_rule(false, true, false, false, shift_now, 1);
            if (promo_host_gate(false, false, k)) ++writers;   // (the host's promotion after the window)
            clashes += writers > 1 ? 1 : 0;
        }
        return clashes;
    };
    CaptureSig g;
    check(g.stale(sig_now(0)) && g.at(0) == -1, "never recorded: stale, and no host promotion");
    g.record(sig_now(2));   // recorded while the CPU was busy: the card adapts every layer
    check(!g.stale(sig_now(2)), "the same state: the graph is reused");
    // the lane's work in this window drops the shift to 0
    check(window(g, 0, false) == n_layers, "the current k_gpu: card and host on one slot (the bug)");
    check(window(g, 0, true) == 0, "the captured k_gpu: never two writers");
    // the next window: the state moved, so the graph is recorded again and agrees with the plain path
    check(g.stale(sig_now(0)), "a moved share makes the graph stale");
    g.record(sig_now(0));
    check(!g.stale(sig_now(0)) && window(g, 0, true) == 0, "re-recorded: consistent");
    for (int i = 0; i < n_layers; ++i)
        check(promo_host_gate(false, false, g.at(i)) == promo_host_gate(false, false, sig_now(0)[(size_t) i]),
              "and the promotion is the plain path's");
    // a share that differs in one layer only is still stale
    std::vector<int> one = sig_now(0);
    one[1] = 1;
    check(g.stale(one), "one layer's change is enough");
    g.clear();
    check(g.stale(sig_now(0)), "a cleared signature is stale");
}

// ---------------------------------------------------------------- M1: an abort serves the graph to its end
// The card runs a window's six layers, each: publish, wait, add.  The lane serves two, then gives up.  The old abort
// released every doorbell once: the layer that was waiting passes, the next one re-arms (ack = 0) and waits for good
// (bounded here, so the test reports instead of hanging).  drain_release answers every later generation with
// rows = 0 until the card is through.
void test_abort_drain_m1() {
    const int n_layers = 6, fail_at = 2;
    for (int variant = 0; variant < 2; ++variant) {   // 0: the old one-shot release, 1: drain_release
        std::vector<Doorbell> dbs((size_t) n_layers);
        std::vector<Slot> lane;
        for (auto& d : dbs) lane.emplace_back(&d);
        std::atomic<bool> card_done{false};
        std::atomic<int> timed_out{-1};
        std::vector<uint32_t> rows_seen((size_t) n_layers, 0xFFFFu);
        std::thread card([&] {
            std::vector<uint32_t> ctr((size_t) n_layers, 0);
            for (int i = 0; i < n_layers; ++i) {
                Card c{&dbs[(size_t) i], ctr[(size_t) i]};
                Slot pub(&dbs[(size_t) i]);
                pub.publish(ctr[(size_t) i]);
                if (!c.wait(ling::laneg::kAcked, 300)) {
                    timed_out = i;
                    break;
                }
                rows_seen[(size_t) i] = *(volatile uint32_t*) &dbs[(size_t) i].rows;
            }
            card_done = true;
        });
        // the lane: serve the first layers, then the window fails at `fail_at` (before it is served)
        int served = 0;
        Deadline serve_dl(5000);
        while (served < fail_at && !serve_dl.expired()) {
            served += ling::laneg::serve_pending(lane, [&](size_t, uint32_t) { return 1; });
            ling::laneg::pause_spin(nullptr);
        }
        while (lane[(size_t) fail_at].pending() == 0u && !serve_dl.expired()) ling::laneg::pause_spin(nullptr);
        bool done = false;
        if (variant == 0) {
            for (auto& s : lane) s.release();
            const auto t0 = std::chrono::steady_clock::now();
            while (!card_done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
                std::this_thread::yield();
            done = card_done;
        } else {
            done = ling::laneg::drain_release(lane, [&] { return card_done.load(); }, Deadline(5000));
        }
        card.join();
        if (variant == 0) {
            check(done && timed_out == fail_at + 1, "the one-shot release leaves the next layer's wait hanging (bug)");
        } else {
            check(done, "the drain sees the graph through");
            check(timed_out == -1, "no layer's wait hangs after the abort");
            for (int i = 0; i < fail_at; ++i) check(rows_seen[(size_t) i] == 1u, "the served layers add their rows");
            for (int i = fail_at; i < n_layers; ++i) check(rows_seen[(size_t) i] == 0u, "the drained ones add none");
        }
    }
    // a card that never finishes: the drain gives up at its deadline instead of spinning for ever
    std::vector<Doorbell> dbs(1);
    std::vector<Slot> lane;
    lane.emplace_back(&dbs[0]);
    const auto t0 = std::chrono::steady_clock::now();
    const bool done = ling::laneg::drain_release(lane, [] { return false; }, Deadline(30));
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(!done && ms >= 25 && ms < 2000, "the drain is bounded");
}

// ---------------------------------------------------------------- X: lane_layer and --lane-mixed
// The one rule "this layer goes over the CPU lane": a mixed gate/up layer only where the lane has its format
// (--lane-mixed) and never under --lane-parity; all-resident layers never; with a lane mode (cpu/mix) or unpinned RAM.
void test_lane_layer_x() {
    using ling::laneg::lane_layer_rule;
    using ling::laneg::lane_ok_rule;
    check(lane_ok_rule(false, false, false) && lane_ok_rule(false, false, true), "one gate/up type: the lane's format");
    check(!lane_ok_rule(true, false, false), "a mixed layer without --lane-mixed: no lane (GPU fetch)");
    check(lane_ok_rule(true, true, false), "a mixed layer with --lane-mixed: a lane layer (part N)");
    check(!lane_ok_rule(true, true, true), "--lane-parity: no mixed lane");
    // the F2 configuration: offload cpu (host-sparse forces it), pinned RAM
    check(lane_layer_rule(false, lane_ok_rule(true, true, false), true, false, true),
          "--lane-mixed in F2: layers 8-11 get a doorbell");
    check(!lane_layer_rule(false, lane_ok_rule(true, false, false), true, false, true),
          "without --lane-mixed they stay on the GPU fetch (no doorbell)");
    check(!lane_layer_rule(true, true, true, false, true), "an all-resident layer has no lane");
    check(lane_layer_rule(false, true, false, true, true), "kMix: lane");
    check(!lane_layer_rule(false, true, false, false, true), "kGpu with pinned RAM: no lane");
    check(lane_layer_rule(false, true, false, false, false), "kGpu with pageable RAM: lane");
}

// ---------------------------------------------------------------- X: --host-sparse, a victim saved across windows
// One host-sparse layer, modelled as the engine moves it: VRAM slots, RAM slots (`hslot`, `hfree`, one spare), the
// copy stream s_copy as a FIFO thread (each op slow), a "card" thread that runs the window (an optional stream wait
// on the copies' event, then the layer's publish and the wait for the ack), and the test's thread as the lane.
//
// Window 0's end promotes expert 3 into VRAM slot 0, whose expert 0 has no RAM copy: s_copy saves slot 0 into the
// spare RAM slot (D2H), then loads expert 3 over it (H2D).  Window 1 is posted while that is still running, and its
// routing sends expert 0 - now a miss - to the lane, which reads it from the RAM slot the save is writing.
//   stream wait on  (PromoWait::kStream): the card publishes only after the copies - the lane reads the saved bytes,
//                                         its guard never waits.
//   stream wait off, guard on:            the card publishes early; the lane's own guard waits for the copy.
//   both off:                             the lane reads the slot before its save (the hazard part M stayed off for).
// Then the RAM slot freed at window 1's start (expert 3's, which the H2D may still be reading) is the next victim
// save's target at window 1's end: the FIFO keeps the read before the overwrite.
struct CopyFifo {
    struct Op {
        uint8_t* dst;
        const uint8_t* src;
        size_t n;
        std::atomic<bool>* done;   // (set after this op: the event recorded behind it)
    };
    std::vector<Op> q;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    int delay_ms = 0;
    std::thread th;
    void start() {
        th = std::thread([this] {
            for (;;) {
                Op op{};
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return stop || !q.empty(); });
                    if (q.empty()) return;
                    op = q.front();
                    q.erase(q.begin());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                std::memcpy(op.dst, op.src, op.n);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (op.done != nullptr) op.done->store(true);
            }
        });
    }
    void push(Op op) {
        std::lock_guard<std::mutex> lk(m);
        q.push_back(op);
        cv.notify_one();
    }
    void finish() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
            cv.notify_one();
        }
        th.join();
    }
};

void test_sparse_save_x() {
    const int NE = 8, NRES = 3;
    const size_t B = 512;
    const int HCAP = NE - NRES + 1;   // (the layer's host_cap: one spare RAM slot)
    auto pat = [](int e) { return (uint8_t) (0x10 + e); };
    for (int variant = 0; variant < 3; ++variant) {   // 0: stream wait + guard, 1: guard only, 2: neither
        const bool stream_wait = variant == 0, guard_on = variant != 2;
        std::vector<std::vector<uint8_t>> vram((size_t) NRES, std::vector<uint8_t>(B));
        std::vector<std::vector<uint8_t>> host((size_t) HCAP, std::vector<uint8_t>(B, 0xEE));   // (0xEE: never written)
        std::vector<int> vslot((size_t) NE, -1), hslot((size_t) NE, -1), hfree;
        for (int e = 0; e < NRES; ++e) {
            vslot[(size_t) e] = e;
            std::fill(vram[(size_t) e].begin(), vram[(size_t) e].end(), pat(e));
        }
        for (int e = NRES; e < NE; ++e) {
            hslot[(size_t) e] = e - NRES;
            std::fill(host[(size_t) (e - NRES)].begin(), host[(size_t) (e - NRES)].end(), pat(e));
        }
        hfree.push_back(HCAP - 1);
        CopyFifo cp;
        cp.delay_ms = 40;
        cp.start();
        std::atomic<bool> ev_promo{false};
        struct Pending { int e = -1, v = -1, sl = -1, a = -1; } pend;
        // sparse_swap + the promotion's bookkeeping (lg_issue_promos at a window's end)
        auto issue = [&](int best, int victim, int sl) {
            ev_promo = false;
            const int a = hslot[(size_t) best];
            vslot[(size_t) victim] = -1;   // (the victim's slot = -1 on s, before s_copy overwrites it)
            if (hslot[(size_t) victim] < 0) {
                const int b = hfree.back();
                hfree.pop_back();
                cp.push({host[(size_t) b].data(), vram[(size_t) sl].data(), B, nullptr});   // the save, D2H
                hslot[(size_t) victim] = b;
            }
            cp.push({vram[(size_t) sl].data(), host[(size_t) a].data(), B, &ev_promo});     // the load, H2D
            pend = Pending{best, victim, sl, a};
        };
        ling::laneg::SaveGuard guard;
        // lg_complete_promo at the next window's start (the host's half; the card's half is the stream wait)
        auto complete = [&] {
            guard.clear();
            if (pend.e < 0) return;
            if (guard_on) guard.arm(pend.v);
            vslot[(size_t) pend.e] = pend.sl;
            const int a = hslot[(size_t) pend.e];   // sparse_release
            hslot[(size_t) pend.e] = -1;
            hfree.push_back(a);
            pend = Pending{};
        };
        // one window: the card's publish (behind the optional stream wait) and the lane's serve of the routed misses
        unsigned long long waits = 0;
        bool read_ok = true;
        auto window = [&](const std::vector<int>& routed) {
            Doorbell db{};
            std::vector<Slot> lane;
            lane.emplace_back(&db);
            std::atomic<bool> card_done{false};
            std::thread card([&] {
                if (stream_wait)
                    while (!ev_promo.load()) std::this_thread::yield();   // (cudaStreamWaitEvent ahead of the launch)
                uint32_t ctr = 0;
                Slot pub(&db);
                pub.publish(ctr);
                Card c{&db, ctr};
                (void) c.wait(ling::laneg::kAcked, 3000);
                card_done = true;
            });
            Deadline dl(5000);
            while (!card_done && !dl.expired()) {
                ling::laneg::serve_pending(lane, [&](size_t, uint32_t) -> int {
                    int rows = 0;
                    for (int e : routed) {
                        if (vslot[(size_t) e] >= 0) continue;   // (the card's table: resident, not the lane's)
                        if (guard.covers(e) &&
                            guard.settle([&] { return ev_promo.load(); },
                                         [&] { while (!ev_promo.load()) std::this_thread::yield(); }))
                            ++waits;
                        const int hs = hslot[(size_t) e];
                        const uint8_t* p = hs >= 0 ? host[(size_t) hs].data() : nullptr;
                        bool ok = p != nullptr;
                        for (size_t i = 0; ok && i < B; ++i) ok = p[i] == pat(e);
                        read_ok = read_ok && ok;
                        ++rows;
                    }
                    return rows;
                });
                ling::laneg::pause_spin(nullptr);
            }
            card.join();
        };
        // window 0 ran; its end promotes 3 into slot 0 (victim 0, no RAM copy: saved into the spare slot)
        issue(3, 0, 0);
        const int freed_a = hslot[3];
        // window 1 is posted while the save is in flight; expert 0 is routed to the lane
        complete();
        window({0, 5});
        // window 1's end: the next promotion's victim (1) is saved into the RAM slot just freed (expert 3's)
        issue(4, 1, 1);
        const bool reuse = hslot[1] == freed_a;
        complete();
        window({1});
        while (!ev_promo.load()) std::this_thread::yield();
        cp.finish();
        bool vram_ok = true;
        for (size_t i = 0; i < B; ++i) vram_ok = vram_ok && vram[0][i] == pat(3) && vram[1][i] == pat(4);
        if (variant == 0) {
            check(read_ok, "stream wait: the lane reads the victim's saved bytes");
            check(waits == 0, "stream wait: the lane's guard never has to wait (lane_svw=0)");
        } else if (variant == 1) {
            check(read_ok, "guard only: the lane still reads the saved bytes");
            check(waits >= 1, "guard only: the guard caught the early publish");
        } else {
            check(!read_ok, "neither: the lane reads the slot before its save (the hazard, shown)");
        }
        check(reuse, "the freed RAM slot is the next victim's save target");
        check(vram_ok, "the FIFO keeps the H2D's read of a freed slot before its next save");
    }
}

}  // namespace

int main() {
    test_sequence();
    test_overflow();
    test_abort();
    test_window();
    test_pause();
    test_promo_kgpu_m0();
    test_capture_sig_m2();
    test_abort_drain_m1();
    test_lane_layer_x();
    test_sparse_save_x();
    if (g_fail != 0) {
        std::fprintf(stderr, "ling_lane_graph_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("ling_lane_graph_test: all checks passed (sequence, overflow, abort, window, pause, M0 k_gpu, M2 capture sig, M1 drain, X lane layer, X sparse save)\n");
    return 0;
}
