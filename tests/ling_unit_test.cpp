// tests/ling_unit_test.cpp - Model-free, GPU-free C++ unit tests for maya-ling:
//   1. 3/4-GPU expert slot-order regression test (n_res == n_expert preserves identity mapping under non-identity profile)
//   2. .lingrp v2 restore-point strict validation (magic, version, truncation, oversized counts, overflow, OOB tokens)
//   3. .lingrp v2 model-key enforcement (model, quant, fingerprint, context, KV format, engine version)
//   4. .lingrp folder size cap eviction & default-off check
//   5. Linux NUMA topology / cpuset builder helper
//   6. DirectGgufReader O_DIRECT + buffered + deterministic fallback + /dev/shm tmpfs
//   7. GGUF fingerprint: same size + same first 64 KiB but different quant bytes / tensor table never collide
//   8. Full-precision (F32 / F16 / BF16) dense matrices -> Q8_0 at load (ling_dense.hpp)
//  9b. --promote-async switch logic (ling_promo.hpp)
//   9. The prefill path's host memory: the drafter's catch-up pairs and the SSD tier's read stage (ling_prefill_mem.hpp)
//  11. --sparse-fetch (ling_sparse_fetch.hpp): the split planner, the kernel's selection rule on the host and the
//      host-sparse slot protocol with host threads in place of the copy engine and the kernels
//  10. The fused MLA prefill attention's arithmetic (ling_mla_pf.hpp, LING_MLA_PF=2): its tile loop and online softmax
//      (steps of 32 keys) and the cuBLAS path's (steps of 1024) against a double reference
#include "ling_dense.hpp"
#include "ling_drafting.hpp"
#include "ling_kv_reuse.hpp"
#include "ling_mla_pf.hpp"
#include "ling_mla_plan.hpp"
#include "ling_moe_plan.hpp"
#include "ling_pf_stream.hpp"
#include "ling_prefill_mem.hpp"
#include "ling_promo.hpp"
#include "ling_restore.hpp"
#include "ling_snapring.hpp"
#include "ling_sparse_fetch.hpp"
#include "ling_sys.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <vector>
#include "ling_cuts.hpp"
#include "ling_spec_helpers.hpp"
#include "ling_cache_policy.hpp"
#include "ling_prof.hpp"

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_expert_slot_order_regression() {
    constexpr int NE = 512;
    std::vector<uint32_t> prof(NE);
    for (int e = 0; e < NE; ++e) prof[(size_t) e] = (uint32_t) (e * 17 + 5);

    std::vector<int> h_slot, h_owner, ranked;
    std::vector<float> h_score;

    // Case A: All experts resident in VRAM (3-4 GPUs: n_res == n_expert == 512)
    ling::sys::plan_expert_slots(NE, NE, prof.data(), h_slot, h_owner, h_score, ranked);
    EXPECT((int) h_slot.size() == NE && (int) h_owner.size() == NE, "resident sizes");
    for (int e = 0; e < NE; ++e) {
        EXPECT(h_slot[(size_t) e] == e, "n_res==NE must preserve identity slot[%d]==%d (got %d)", e, e, h_slot[(size_t) e]);
        EXPECT(h_owner[(size_t) e] == e, "n_res==NE must preserve identity owner[%d]==%d (got %d)", e, e, h_owner[(size_t) e]);
        EXPECT(ranked[(size_t) e] == e, "n_res==NE must keep identity ranked[%d]==%d (got %d)", e, e, ranked[(size_t) e]);
    }
    EXPECT(h_score[NE - 1] > h_score[0], "scores still initialized from profile");

    // Case B: Partial VRAM offload (1-2 GPUs: n_res = 160 < 512)
    constexpr int NRES = 160;
    ling::sys::plan_expert_slots(NE, NRES, prof.data(), h_slot, h_owner, h_score, ranked);
    EXPECT((int) h_slot.size() == NE && (int) h_owner.size() == NRES, "partial sizes");
    int resident_cnt = 0;
    for (int e = 0; e < NE; ++e) {
        const bool should_res = (e >= NE - NRES);
        if (should_res) {
            EXPECT(h_slot[(size_t) e] >= 0 && h_slot[(size_t) e] < NRES, "hot expert %d must be resident", e);
            EXPECT(h_owner[(size_t) h_slot[(size_t) e]] == e, "owner bijection for expert %d", e);
            ++resident_cnt;
        } else {
            EXPECT(h_slot[(size_t) e] == -1, "cold expert %d must be non-resident (got %d)", e, h_slot[(size_t) e]);
        }
    }
    EXPECT(resident_cnt == NRES, "resident count == %d (got %d)", NRES, resident_cnt);

    // Case C: Zero-expert VRAM pool (emulated 8 GB card: n_res == 0)
    ling::sys::plan_expert_slots(NE, 0, prof.data(), h_slot, h_owner, h_score, ranked);
    for (int e = 0; e < NE; ++e) EXPECT(h_slot[(size_t) e] == -1, "n_res==0 must leave slot[%d]==-1", e);
    EXPECT(h_owner.size() == 1 && h_owner[0] == -1, "n_res==0 sentinel owner");

    // Case D: No profile (--no-profile, partial VRAM): identity prefix [0, NRES)
    ling::sys::plan_expert_slots(NE, NRES, nullptr, h_slot, h_owner, h_score, ranked);
    for (int e = 0; e < NRES; ++e) EXPECT(h_slot[(size_t) e] == e && h_owner[(size_t) e] == e, "no-profile prefix");
    for (int e = NRES; e < NE; ++e) EXPECT(h_slot[(size_t) e] == -1, "no-profile tail");

    std::printf("PASS test_expert_slot_order_regression (NE=%d, resident & partial & zero & no-profile)\n", NE);
}

static ling::sys::RestoreExpect make_test_expect(uint32_t ctx = 8192, uint32_t kv_q8 = 0) {
    ling::sys::RestoreExpect ex;
    ex.key.model_id = "Ling-3.2-air-test.gguf";
    ex.key.quant_tag = "etg=12,etd=12,emb=8,out=8";
    ex.key.engine_version = ling::sys::kRestoreEngineVersion;
    ex.key.gguf_fingerprint = 0x123456789ABCDEF0ULL;
    ex.key.ctx = ctx;
    ex.key.kv_q8 = kv_q8;
    ex.n_kda_layers = 3;
    ex.n_mla_layers = 2;
    ex.vocab = 1000;
    ex.kda_state_bytes = 64 * sizeof(float);
    ex.kda_conv_bytes = 24 * sizeof(float);
    ex.mla_lat_row_bytes = kv_q8 ? 36 : 64;
    ex.mla_kpe_row_bytes = 8 * sizeof(uint16_t);
    return ex;
}

static ling::sys::RestoreSnapshotData make_test_snap(const ling::sys::RestoreExpect& ex, const std::vector<int>& toks) {
    ling::sys::RestoreSnapshotData sp;
    sp.tokens = toks;
    sp.rope_delta = 3;
    sp.kv_q8 = (ex.key.kv_q8 != 0);
    sp.pics.push_back({1, 0xCAFEBABEULL});
    sp.states.resize(ex.n_kda_layers);
    sp.convs.resize(ex.n_kda_layers);
    for (uint32_t i = 0; i < ex.n_kda_layers; ++i) {
        sp.states[i].assign((size_t) (ex.kda_state_bytes / sizeof(float)), 0.25f * (float) (i + 1));
        sp.convs[i].assign((size_t) (ex.kda_conv_bytes / sizeof(float)), -0.5f * (float) (i + 1));
    }
    sp.mla_lat.resize(ex.n_mla_layers);
    sp.mla_kpe.resize(ex.n_mla_layers);
    for (uint32_t i = 0; i < ex.n_mla_layers; ++i) {
        sp.mla_lat[i].assign(toks.size() * (size_t) ex.mla_lat_row_bytes, (uint8_t) (0x10 + i));
        sp.mla_kpe[i].assign(toks.size() * (size_t) (ex.mla_kpe_row_bytes / sizeof(uint16_t)), (uint16_t) (0x200 + i));
    }
    return sp;
}

static void test_ram_snapshot_restore_decision() {
    for (uint32_t q8 : {0u, 1u}) {
        const auto ex = make_test_expect(8192, q8);
        auto sp = make_test_snap(ex, {10, 20, 30, 40, 50, 60, 70, 80});
        std::string reason;
        auto usable = [&] { return ling::sys::validate_snapshot_against_expect(sp, ex, reason); };
        EXPECT(usable(), "complete RAM snapshot can be restored (q8=%u)", q8);
        auto complete = sp;
        sp.mla_lat.clear();
        sp.mla_kpe.clear();
        EXPECT(!usable(), "KDA-only snapshot must fall back to prefill (q8=%u)", q8);
        sp = complete;
        sp.mla_lat[0].pop_back();
        EXPECT(!usable(), "short latent rows must fall back to prefill (q8=%u)", q8);
        sp = complete;
        sp.mla_kpe[1].pop_back();
        EXPECT(!usable(), "short position rows must fall back to prefill (q8=%u)", q8);
        sp = complete;
        sp.mla_kpe.pop_back();
        EXPECT(!usable(), "missing MLA layer must fall back to prefill (q8=%u)", q8);
    }
    std::printf("PASS test_ram_snapshot_restore_decision\n");
}

static void test_restore_validation_and_model_keys() {
    namespace fs = std::filesystem;
    const fs::path td = fs::temp_directory_path() / ("ling_rp_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(td, ec);
    fs::create_directories(td, ec);

    const auto ex = make_test_expect(8192, 0);
    const auto sp = make_test_snap(ex, {10, 20, 30, 40, 50, 60, 70, 80});

    std::string err;
    EXPECT(ling::sys::save_restore_file(sp, ex, td.string(), 64ULL << 20, err), "save valid .lingrp: %s", err.c_str());

    fs::path saved_p;
    for (const auto& de : fs::directory_iterator(td)) {
        if (de.path().extension() == ".lingrp") saved_p = de.path();
    }
    EXPECT(!saved_p.empty(), "saved .lingrp exists");

    ling::sys::RestoreSnapshotData loaded;
    std::string reason;
    EXPECT(ling::sys::load_restore_file(saved_p, ex, loaded, reason), "load valid .lingrp: %s", reason.c_str());
    EXPECT(loaded.tokens == sp.tokens && loaded.pics == sp.pics && loaded.rope_delta == sp.rope_delta, "round-trip metadata");
    EXPECT(loaded.states == sp.states && loaded.convs == sp.convs && loaded.mla_lat == sp.mla_lat && loaded.mla_kpe == sp.mla_kpe,
           "round-trip tensor payloads");

    std::ifstream rf(saved_p, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    auto write_mut = [&](const std::string& name, const std::vector<uint8_t>& bytes) {
        fs::path p = td / name;
        std::ofstream of(p, std::ios::binary);
        of.write((const char*) bytes.data(), (std::streamsize) bytes.size());
        return p;
    };

    // Bad magic (old LRP1)
    {
        auto b = raw;
        b[3] = '1';
        EXPECT(!ling::sys::load_restore_file(write_mut("bad_magic.lingrp", b), ex, loaded, reason), "reject old LRP1 magic");
    }
    // Truncated header & truncated payload
    {
        std::vector<uint8_t> b(raw.begin(), raw.begin() + 20);
        EXPECT(!ling::sys::load_restore_file(write_mut("trunc_hdr.lingrp", b), ex, loaded, reason), "reject truncated header");
    }
    {
        std::vector<uint8_t> b(raw.begin(), raw.end() - 17);
        EXPECT(!ling::sys::load_restore_file(write_mut("trunc_body.lingrp", b), ex, loaded, reason), "reject truncated payload");
    }
    // Trailing extra bytes
    {
        auto b = raw;
        b.push_back(0xAA);
        EXPECT(!ling::sys::load_restore_file(write_mut("extra_byte.lingrp", b), ex, loaded, reason), "reject trailing bytes");
    }
    // Oversized nt (refused BEFORE allocating)
    {
        auto b = raw;
        uint32_t huge = 0x7FFFFFFFu;
        std::memcpy(b.data() + 28, &huge, 4);
        EXPECT(!ling::sys::load_restore_file(write_mut("huge_nt.lingrp", b), ex, loaded, reason), "reject huge nt without OOM");
    }
    // Oversized nk (layer count mismatch)
    {
        auto b = raw;
        uint32_t bad_nk = 999999u;
        std::memcpy(b.data() + 36, &bad_nk, 4);
        EXPECT(!ling::sys::load_restore_file(write_mut("bad_nk.lingrp", b), ex, loaded, reason), "reject mismatched nk");
    }
    // Oversized KDA per-layer byte count inside body
    {
        auto b = raw;
        const size_t key_len = ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size();
        const size_t sb_off = 56 + key_len + sp.tokens.size() * 4 + sp.pics.size() * 16;
        uint64_t bad_sb = 1ULL << 40;
        std::memcpy(b.data() + sb_off, &bad_sb, 8);
        EXPECT(!ling::sys::load_restore_file(write_mut("huge_sb.lingrp", b), ex, loaded, reason), "reject huge layer sb");
    }
    // Out-of-range token ID inside file
    {
        auto b = raw;
        const size_t key_len = ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size();
        int32_t bad_tok = (int32_t) ex.vocab + 5;
        std::memcpy(b.data() + 56 + key_len, &bad_tok, 4);
        EXPECT(!ling::sys::load_restore_file(write_mut("oob_tok.lingrp", b), ex, loaded, reason), "reject OOB token id");
    }

    // Model-key mismatches: quant, KV format, context, fingerprint, model_id, engine_version
    {
        auto ex_q = ex;
        ex_q.key.quant_tag = "etg=20,etd=20,emb=8,out=8";
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_q, loaded, reason), "reject quant mismatch");
    }
    {
        auto ex_kv = make_test_expect(8192, 1);
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_kv, loaded, reason), "reject KV format mismatch");
    }
    {
        auto ex_ctx = make_test_expect(32768, 0);
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_ctx, loaded, reason), "reject context mismatch");
    }
    {
        auto ex_fp = ex;
        ex_fp.key.gguf_fingerprint ^= 1ULL;
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_fp, loaded, reason), "reject GGUF fingerprint mismatch");
        EXPECT(reason.find("fingerprint") != std::string::npos, "fingerprint mismatch says so (got '%s')", reason.c_str());
    }
    {   // a restore file written under the old fingerprint (size + first 64 KiB) carries a value the deeper one never
        // equals for the same model, so it is skipped with the usual one line
        namespace fsx = std::filesystem;
        const fsx::path probe = td / "old_fp_probe.bin";
        {
            std::ofstream pf(probe, std::ios::binary);
            const std::string blob(3u << 20, 'a');
            pf << blob;
        }
        uint64_t old_style = 1469598103934665603ULL;   // FNV-1a of (1 file, its size, its first 64 KiB): the old formula
        auto mix_old = [&](const void* p, size_t n) {
            const auto* bp = (const uint8_t*) p;
            for (size_t i = 0; i < n; ++i) old_style = (old_style ^ bp[i]) * 1099511628211ULL;
        };
        const uint64_t one = 1, sz = 3u << 20;
        mix_old(&one, 8);
        mix_old(&sz, 8);
        const std::string head(65536, 'a');
        mix_old(head.data(), head.size());
        EXPECT(old_style != ling::sys::compute_gguf_fingerprint(probe.string()), "the deeper fingerprint is not the old one");
        auto ex_old = ex;
        ex_old.key.gguf_fingerprint = old_style;
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_old, loaded, reason), "reject a file with the old-style fingerprint");
        std::error_code ec_old;
        fsx::remove(probe, ec_old);
    }
    {
        auto ex_ver = ex;
        ex_ver.key.engine_version = "maya-ling-v99";
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_ver, loaded, reason), "reject engine version mismatch");
    }
    {
        auto ex_mod = ex;
        ex_mod.key.model_id = "other-model.gguf";
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_mod, loaded, reason), "reject model_id mismatch");
    }

    std::vector<ling::sys::RestoreSnapshotData> dir_loaded;
    std::vector<std::string> skipped;
    const size_t n_ok = ling::sys::load_restore_dir(td.string(), ex, 64ULL << 20, dir_loaded, &skipped);
    EXPECT(n_ok == 1 && dir_loaded.size() == 1, "load_restore_dir loads exactly 1 valid file (got %zu)", n_ok);
    EXPECT(skipped.size() == 8, "load_restore_dir reports 8 skipped damaged files (got %zu)", skipped.size());

    fs::remove_all(td, ec);
    std::printf("PASS test_restore_validation_and_model_keys (8 corruption cases + 7 key mismatches)\n");
}

static void test_restore_dir_cap_eviction() {
    namespace fs = std::filesystem;
    const fs::path td = fs::temp_directory_path() / ("ling_rp_cap_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(td, ec);

    const auto ex = make_test_expect(8192, 0);
    const auto sp1 = make_test_snap(ex, {1, 2, 3, 4, 5, 6, 7, 8});
    const auto sp2 = make_test_snap(ex, {11, 12, 13, 14, 15, 16, 17, 18});
    const auto sp3 = make_test_snap(ex, {21, 22, 23, 24, 25, 26, 27, 28});

    uint64_t one_sz = 0;
    const uint64_t ks = ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size();
    EXPECT(ling::sys::compute_restore_file_bytes(ex, 8, 1, ks, one_sz), "compute_restore_file_bytes");
    const uint64_t cap = one_sz * 2 + 128;

    std::string err;
    EXPECT(ling::sys::save_restore_file(sp1, ex, td.string(), cap, err), "save sp1: %s", err.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(ling::sys::save_restore_file(sp2, ex, td.string(), cap, err), "save sp2: %s", err.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(ling::sys::save_restore_file(sp3, ex, td.string(), cap, err), "save sp3 evicts sp1: %s", err.c_str());

    uint64_t total_b = 0;
    size_t count = 0;
    for (const auto& de : fs::directory_iterator(td)) {
        if (de.path().extension() == ".lingrp") {
            total_b += de.file_size();
            ++count;
        }
    }
    EXPECT(count == 2 && total_b <= cap, "cap enforced: count=%zu total_b=%llu cap=%llu",
           count, (unsigned long long) total_b, (unsigned long long) cap);

    std::vector<ling::sys::RestoreSnapshotData> loaded;
    EXPECT(ling::sys::load_restore_dir(td.string(), ex, cap, loaded) == 2, "2 newest snapshots kept");
    bool saw1 = false, saw2 = false, saw3 = false;
    for (const auto& s : loaded) {
        if (s.tokens == sp1.tokens) saw1 = true;
        if (s.tokens == sp2.tokens) saw2 = true;
        if (s.tokens == sp3.tokens) saw3 = true;
    }
    EXPECT(!saw1 && saw2 && saw3, "oldest evicted, sp2 & sp3 retained");
    EXPECT(!ling::sys::save_restore_file(sp1, ex, td.string(), one_sz / 2, err), "refuse snapshot larger than cap");

    fs::remove_all(td, ec);
    std::printf("PASS test_restore_dir_cap_eviction (oldest evicted, total<=cap, oversized refused)\n");
}

static void test_numa_helpers() {
    const auto live = ling::sys::detect_cpu_topology();
    EXPECT(live.physical_cores >= 1 && live.numa_nodes >= 1, "live topology valid");
    EXPECT(!live.node_ids.empty() && !live.node_cpus.empty(), "live node_cpus populated");

    ling::sys::CpuTopology one;
    one.numa_nodes = 1;
    one.node_ids = {0};
    one.node_cpus[0] = {0, 1, 2, 3};
    std::vector<int> out;
    EXPECT(!ling::sys::build_numa_cpuset(one, 0, out), "1-node build_numa_cpuset returns false (no-op)");

    ling::sys::CpuTopology two;
    two.numa_nodes = 2;
    two.node_ids = {0, 1};
    two.node_cpus[0] = {0, 1, 2, 3};
    two.node_cpus[1] = {4, 5, 6, 7};
    EXPECT(ling::sys::build_numa_cpuset(two, 1, out) && out == std::vector<int>({4, 5, 6, 7}),
           "2-node build_numa_cpuset selects node 1 CPUs");
    EXPECT(!ling::sys::build_numa_cpuset(two, 5, out), "unknown node returns false");

    std::printf("PASS test_numa_helpers (live: %s)\n", live.summary.c_str());
}

static void test_direct_reader() {
    namespace fs = std::filesystem;
    const fs::path p = fs::temp_directory_path() / ("ling_direct_test_" + std::to_string(::getpid()) + ".bin");
    constexpr size_t N = 1u << 20;
    std::vector<uint8_t> data(N);
    for (size_t i = 0; i < N; ++i) data[i] = (uint8_t) ((i * 131 + 7) & 0xFF);
    {
        std::ofstream of(p, std::ios::binary);
        of.write((const char*) data.data(), (std::streamsize) data.size());
    }

    const std::vector<std::pair<uint64_t, size_t>> spans{
        {0, 4096}, {13, 5000}, {4095, 131073}, {500003, 300000}, {N - 19, 19}};

    auto verify_spans = [&](const ling::sys::DirectGgufReader& r, const char* tag) {
        for (const auto& sp : spans) {
            std::vector<uint8_t> dst(sp.second);
            EXPECT(r.read_span(sp.first, sp.second, dst.data()), "%s read_span off=%llu len=%zu",
                   tag, (unsigned long long) sp.first, sp.second);
            EXPECT(std::memcmp(dst.data(), data.data() + sp.first, sp.second) == 0,
                   "%s exact byte match off=%llu len=%zu", tag, (unsigned long long) sp.first, sp.second);
        }
    };

    auto verify_reader = [&](const std::string& path, bool want_direct) {
        ling::sys::DirectGgufReader r;
        std::string err;
        EXPECT(r.open(path, want_direct, err), "open %s (direct=%d): %s", path.c_str(), (int) want_direct, err.c_str());
        verify_spans(r, want_direct ? "direct" : "buffered");
        return r.direct_active();
    };
    const bool dir_tmp = verify_reader(p.string(), true);
    const bool buf_tmp = verify_reader(p.string(), false);
    EXPECT(!buf_tmp, "want_direct=false keeps direct_active=false");

    // Deterministic open-time O_DIRECT -> buffered fallback (simulates EINVAL on older tmpfs / unsupported FS).
    {
        ling::sys::DirectGgufReader r_open_refused;
        std::string err;
        EXPECT(r_open_refused.open_direct_refused_for_test(p.string(), EINVAL, err),
               "open_direct_refused_for_test: %s", err.c_str());
        EXPECT(!r_open_refused.direct_active(), "simulated O_DIRECT open EINVAL falls back to buffered");
        verify_spans(r_open_refused, "open_einval_fallback");
    }

#if !defined(_WIN32)
    // Deterministic read-time O_DIRECT -> buffered fallback (pread_direct failure marks fd refused and uses pread_full).
    {
        ling::sys::DirectGgufReader r_read_refused;
        std::string err;
        EXPECT(r_read_refused.open(p.string(), true, err), "open for read refusal test: %s", err.c_str());
        EXPECT(r_read_refused.force_direct_read_refusal_for_test(), "arm O_DIRECT read refusal");
        EXPECT(r_read_refused.direct_active(), "direct_active before refused O_DIRECT read");
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& sp = spans[i];
            std::vector<uint8_t> dst(sp.second);
            EXPECT(r_read_refused.read_span(sp.first, sp.second, dst.data()),
                   "read_refused fallback read_span off=%llu len=%zu",
                   (unsigned long long) sp.first, sp.second);
            EXPECT(std::memcmp(dst.data(), data.data() + sp.first, sp.second) == 0,
                   "read_refused fallback exact byte match");
            if (i == 0) {
                EXPECT(!r_read_refused.direct_active(),
                       "refused O_DIRECT read disables direct_active and falls back to buffered");
            }
        }
    }
#endif

    std::error_code ec;
    fs::remove(p, ec);

    bool shm_dir = false;
    if (fs::is_directory("/dev/shm", ec)) {
        const fs::path sp = fs::path("/dev/shm") / ("ling_direct_shm_" + std::to_string(::getpid()) + ".bin");
        {
            std::ofstream of(sp, std::ios::binary);
            of.write((const char*) data.data(), (std::streamsize) data.size());
        }
        // Linux >= 6.8 natively supports O_DIRECT on tmpfs while older kernels return EINVAL and fall back;
        // accept either mode as long as aligned and unaligned reads match byte-for-byte.
        shm_dir = verify_reader(sp.string(), true);
        const bool shm_buf = verify_reader(sp.string(), false);
        EXPECT(!shm_buf, "/dev/shm want_direct=false keeps direct_active=false");
        fs::remove(sp, ec);
    }

    std::printf("PASS test_direct_reader (tmp_direct=%d, shm_direct=%d, buffered & fallback verified)\n",
                (int) dir_tmp, (int) shm_dir);
}

// The OS layer's Windows paths (and Linux's, the same checks): the working set, the core count, the host arena,
// dropping copied pages of a mapped file, the PC's name, the disk check, and buffered reads from several threads.
static void test_os_layer() {
    namespace fs = std::filesystem;
    namespace os = maya::ds4::os;
#if defined(_WIN32) || defined(__linux__)
    EXPECT(ling::sys::process_rss_bytes() > 0, "process_rss_bytes() reads this process's resident bytes");
#endif
    const auto top = ling::sys::detect_cpu_topology();
    const int logical = std::max(1, (int) std::thread::hardware_concurrency());
    EXPECT(top.physical_cores >= 1 && top.physical_cores <= logical, "physical cores %d within 1..%d",
           top.physical_cores, logical);
    EXPECT(ling::sys::default_cpu_threads(top) >= 1, "default_cpu_threads >= 1");
#if defined(_WIN32)
    EXPECT(top.numa_nodes == 1 && top.node_cpus.count(0) == 1 && !top.node_cpus.at(0).empty(),
           "Windows: one node with its logical CPUs listed");
#endif
    EXPECT(!ling::sys::host_name().empty(), "host_name() not empty");

    {   // the host arena: page-aligned (cudaHostRegister pins whole pages), writable, freed
        const size_t bytes = (size_t) 3 << 20;
        auto* a = (uint8_t*) ling::sys::alloc_nohuge(bytes);
        EXPECT(a != nullptr, "alloc_nohuge(3 MiB)");
        if (a != nullptr) {
            EXPECT(((uintptr_t) a & 4095u) == 0, "alloc_nohuge is page-aligned");
            std::memset(a, 0x5a, bytes);
            EXPECT(a[0] == 0x5a && a[bytes - 1] == 0x5a, "alloc_nohuge writable end to end");
            ling::sys::free_nohuge(a, bytes);
        }
        EXPECT(ling::sys::alloc_nohuge(0) == nullptr, "alloc_nohuge(0) is nullptr");
    }
    {   // the same arena asking for huge pages (--thp): page-aligned, prefaulted, writable, freed; the report answers
        const size_t bytes = (size_t) 4 << 20;
        auto* a = (uint8_t*) ling::sys::alloc_arena(bytes, ling::sys::ArenaPages::kHuge);
        EXPECT(a != nullptr, "alloc_arena(4 MiB, kHuge)");
        if (a != nullptr) {
            EXPECT(((uintptr_t) a & 4095u) == 0, "the huge-page arena is page-aligned");
            ling::sys::prefault_arena(a, bytes, 4);
            std::memset(a + 7, 0x3c, 1024);
            EXPECT(a[7] == 0x3c && a[7 + 1023] == 0x3c, "a prefaulted arena takes its bytes");
            const uint64_t huge = ling::sys::huge_pages_bytes(a, bytes);
            EXPECT(huge <= (uint64_t) bytes, "huge_pages_bytes stays within the arena (%llu of %zu)",
                   (unsigned long long) huge, bytes);
            std::printf("  (THP mode %s: %llu KiB of the 4 MiB test arena in huge pages)\n", ling::sys::thp_mode(),
                        (unsigned long long) (huge >> 10));
            ling::sys::free_nohuge(a, bytes);
        }
        EXPECT(std::strcmp(ling::sys::thp_mode(), "") != 0, "thp_mode names a mode");
        auto* b = (uint8_t*) ling::sys::alloc_arena(bytes, ling::sys::ArenaPages::kSmall);
        EXPECT(b != nullptr, "alloc_arena(4 MiB, kSmall)");
        if (b != nullptr) ling::sys::free_nohuge(b, bytes);
        EXPECT(ling::sys::alloc_arena(0, ling::sys::ArenaPages::kHuge) == nullptr, "alloc_arena(0) is nullptr");
    }

    const fs::path p = fs::temp_directory_path() / ("ling_os_test_" + std::to_string(::getpid()) + ".bin");
    constexpr size_t N = 4u << 20;
    std::vector<uint8_t> data(N);
    for (size_t i = 0; i < N; ++i) data[i] = (uint8_t) ((i * 167 + 11) & 0xFF);
    {
        std::ofstream of(p, std::ios::binary);
        of.write((const char*) data.data(), (std::streamsize) data.size());
    }
    {   // the copied pages of a mapped file dropped: the hint taken, the bytes still the file's afterwards
        const os::fd_t fd = os::open_ro(p.string());
        EXPECT(fd != os::kBadFd, "open_ro %s", p.string().c_str());
        const auto* m = fd != os::kBadFd ? (const uint8_t*) os::map_ro(fd, N) : nullptr;
        EXPECT(m != nullptr, "map_ro the test file");
        if (m != nullptr) {
            EXPECT(std::memcmp(m, data.data(), N) == 0, "mapped bytes match before the drop");
            const size_t dropped = ling::sys::drop_copied_pages(m + 13, N - 26);
#if defined(_WIN32) || defined(__linux__)
            EXPECT(dropped > 0 && dropped <= N - 26, "drop_copied_pages took the interior pages (%zu bytes)", dropped);
#endif
            EXPECT(ling::sys::drop_copied_pages(m, 100) == 0, "a range under two pages is left alone");
            EXPECT(ling::sys::drop_copied_pages(nullptr, N) == 0, "nullptr is left alone");
            EXPECT(std::memcmp(m, data.data(), N) == 0, "mapped bytes still the file's after the drop");
            os::unmap((void*) m, N);
        }
        if (fd != os::kBadFd) os::close_fd(fd);
    }
    {   // the disk check answers (an SSD, a hard drive or "cannot tell") without failing
        std::string dev;
        const bool rot = ling::sys::is_rotational_disk(p.string(), dev);
        EXPECT(!rot || !dev.empty(), "a rotational answer names its device");
#if defined(_WIN32)
        std::string mount;
        const int sp = ling::sys::seek_penalty(p.string(), mount);
        EXPECT(sp >= -1 && sp <= 1 && rot == (sp == 1), "seek_penalty %d agrees with is_rotational_disk", sp);
        std::printf("  (temp dir disk %s: %s)\n", mount.c_str(),
                    sp == 1 ? "hard drive" : sp == 0 ? "no seek penalty (SSD)" : "cannot tell");
#else
        std::printf("  (temp dir disk: %s %s)\n", rot ? "rotational" : "not rotational / unknown", dev.c_str());
#endif
    }
    {   // buffered reads from four threads at once: each span exact (Windows: ReadFile at an offset)
        ling::sys::DirectGgufReader r;
        std::string err;
        EXPECT(r.open(p.string(), true, err), "open for threaded reads: %s", err.c_str());
#if defined(_WIN32)
        EXPECT(!r.direct_active(), "Windows: buffered reads (direct_active false)");
#endif
        std::atomic<int> bad{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t)
            th.emplace_back([&, t] {
                std::vector<uint8_t> dst;
                for (int k = 0; k < 64; ++k) {
                    const uint64_t off = ((uint64_t) (t * 977 + k * 65537) * 31) % (N - 70000);
                    const size_t len = 1 + (size_t) ((t * 7919 + k * 104729) % 69999);
                    dst.assign(len, 0);
                    if (!r.read_span(off, len, dst.data()) || std::memcmp(dst.data(), data.data() + off, len) != 0)
                        bad.fetch_add(1);
                }
            });
        for (auto& x : th) x.join();
        EXPECT(bad.load() == 0, "threaded read_span: %d bad span(s)", bad.load());
    }
    std::error_code ec;
    fs::remove(p, ec);
    std::printf("PASS test_os_layer (%s; rss %.1f MiB)\n", top.summary.c_str(),
                (double) ling::sys::process_rss_bytes() / (1024.0 * 1024.0));
}

static void test_split_gguf_fingerprint() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("ling_split_fp_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path s1 = dir / "m-00001-of-00002.gguf";
    const fs::path s2 = dir / "m-00002-of-00002.gguf";
    {
        std::ofstream f1(s1, std::ios::binary);
        f1 << "GGUF-shard-one-payload";
        std::ofstream f2(s2, std::ios::binary);
        f2 << "GGUF-shard-two-payload";
    }
    const std::vector<std::string> set_a{s1.string(), s2.string()};
    const uint64_t fp_a1 = ling::sys::compute_gguf_set_fingerprint(set_a);
    const uint64_t fp_a2 = ling::sys::compute_gguf_set_fingerprint(set_a);
    EXPECT(fp_a1 == fp_a2, "split fingerprint is deterministic");
    const uint64_t fp_one = ling::sys::compute_gguf_fingerprint(s1.string());
    EXPECT(fp_one != fp_a1, "2-shard set fingerprint differs from 1-shard fingerprint");
    {
        std::ofstream f2(s2, std::ios::binary);
        f2 << "GGUF-shard-TWO-changed";
    }
    const uint64_t fp_b = ling::sys::compute_gguf_set_fingerprint(set_a);
    EXPECT(fp_b != fp_a1, "modifying shard 2 changes split GGUF fingerprint");
    fs::remove_all(dir, ec);
    std::printf("PASS test_split_gguf_fingerprint\n");
}

// Two different quants of one model have the same size and often the same first 64 KiB: the fingerprint must tell
// them apart from bytes elsewhere in the file and from the tensor table.
static void test_gguf_fingerprint_depth() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("ling_fp_depth_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const size_t N = 6u << 20;
    std::vector<uint8_t> a(N);
    for (size_t i = 0; i < N; ++i) a[i] = (uint8_t) ((i * 2654435761u) >> 24);
    auto write = [&](const char* name, const std::vector<uint8_t>& b) {
        const fs::path p = dir / name;
        std::ofstream f(p, std::ios::binary);
        f.write((const char*) b.data(), (std::streamsize) b.size());
        return p.string();
    };
    const std::string pa = write("a.gguf", a);
    const std::string pa2 = write("a_copy.gguf", a);
    EXPECT(ling::sys::compute_gguf_fingerprint(pa) == ling::sys::compute_gguf_fingerprint(pa2), "equal files, equal fingerprint");

    // "another quant": same size, same first 64 KiB, every later byte different
    std::vector<uint8_t> q = a;
    for (size_t i = 65536; i < N; ++i) q[i] = (uint8_t) (q[i] ^ 0x5Au);
    EXPECT(ling::sys::compute_gguf_fingerprint(write("q.gguf", q)) != ling::sys::compute_gguf_fingerprint(pa),
           "same size + same first 64 KiB, other bytes after: other fingerprint");

    // the end of the file alone differs
    std::vector<uint8_t> t = a;
    t[N - 100] ^= 1;
    EXPECT(ling::sys::compute_gguf_fingerprint(write("t.gguf", t)) != ling::sys::compute_gguf_fingerprint(pa),
           "a change in the last 64 KiB: other fingerprint");

    // one sampled window changes (the middle of the file)
    std::vector<uint8_t> m = a;
    const uint64_t step = (N - ling::sys::kFpSample) / (ling::sys::kFpSamples - 1);
    m[(size_t) (step * 64 + 10)] ^= 0x80;
    EXPECT(ling::sys::compute_gguf_fingerprint(write("m.gguf", m)) != ling::sys::compute_gguf_fingerprint(pa),
           "a change inside a sampled window: other fingerprint");

    // a small file is read whole
    std::vector<uint8_t> s1(300000, 7), s2 = s1;
    s2[299999] = 8;
    EXPECT(ling::sys::compute_gguf_fingerprint(write("s1.gguf", s1)) != ling::sys::compute_gguf_fingerprint(write("s2.gguf", s2)),
           "a small file's last byte counts");

    // the tensor table
    using FT = ling::sys::FingerprintTensor;
    const uint64_t base = ling::sys::compute_gguf_fingerprint(pa);
    const std::vector<FT> tab{{"blk.0.attn_q.weight", 8, 0, 4096, 0}, {"output.weight", 14, 4096, 8192, 0},
                              {"token_embd.weight", 30, 9000, 100, 1}};
    const uint64_t f0 = ling::sys::mix_tensor_table(base, tab);
    EXPECT(f0 == ling::sys::mix_tensor_table(base, tab), "tensor-table fingerprint is deterministic");
    EXPECT(f0 != base, "the tensor table changes the fingerprint");
    auto shuffled = tab;
    std::swap(shuffled[0], shuffled[2]);
    EXPECT(f0 == ling::sys::mix_tensor_table(base, shuffled), "the order the tensors were read in does not matter");
    auto other_type = tab;
    other_type[1].type = 8;   // (the output head Q6_K -> Q8_0 at the same place)
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_type), "another tensor type: other fingerprint");
    auto other_off = tab;
    other_off[2].offset += 32;
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_off), "another tensor offset: other fingerprint");
    auto other_size = tab;
    other_size[0].elements += 32;
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_size), "another tensor size: other fingerprint");
    auto other_name = tab;
    other_name[0].name = "blk.0.attn_k.weight";
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_name), "another tensor name: other fingerprint");
    auto other_shard = tab;
    other_shard[2].shard = 0;
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_shard), "another shard: other fingerprint");
    auto fewer = tab;
    fewer.pop_back();
    EXPECT(f0 != ling::sys::mix_tensor_table(base, fewer), "a tensor fewer: other fingerprint");

    fs::remove_all(dir, ec);
    std::printf("PASS test_gguf_fingerprint_depth\n");
}

// F32 / F16 / BF16 dense matrices become Q8_0 rows (ggml's quantize_row_q8_0_ref) while the model loads.
static void test_dense_to_q8_0() {
    namespace D = ling::dense;
    bool half_ok = true;
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0) continue;   // NaN
        if (D::f32_to_f16(D::f16_to_f32((uint16_t) h)) != (uint16_t) h) { half_ok = false; break; }
    }
    EXPECT(half_ok, "every F16 value survives F16 -> F32 -> F16");
    EXPECT(D::f16_to_f32(0x3c00) == 1.0f && D::f16_to_f32(0xc000) == -2.0f && D::f16_to_f32(0x0001) == std::ldexp(1.0f, -24),
           "F16 one, minus two, smallest subnormal");
    EXPECT(D::f32_to_f16(65519.0f) == 0x7bff && D::f32_to_f16(65520.0f) == 0x7c00, "F16 rounding at the top of the range");
    EXPECT(D::f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00, "F16 ties go to even");
    EXPECT(D::bf16_to_f32(0x3f80) == 1.0f && D::bf16_to_f32(0xc040) == -3.0f, "BF16 one and minus three");

    // two rows of 64 values (2 blocks a row); small integers are exact in all three types
    const uint64_t rows = 2, k = 64;
    std::vector<float> v((size_t) (rows * k));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float) ((int) (i % 37) - 18);
    for (size_t i = 32; i < 64; ++i) v[i] = 0.0f;   // an all-zero block
    std::vector<uint8_t> f32b(v.size() * 4), f16b(v.size() * 2), bf16b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        std::memcpy(&f32b[i * 4], &v[i], 4);
        const uint16_t h = D::f32_to_f16(v[i]);
        std::memcpy(&f16b[i * 2], &h, 2);
        uint32_t bits;
        std::memcpy(&bits, &v[i], 4);
        const uint16_t b = (uint16_t) (bits >> 16);
        std::memcpy(&bf16b[i * 2], &b, 2);
    }
    const std::vector<uint8_t> q32 = D::to_q8_0(D::kF32, f32b.data(), rows * k, k, "t");
    const std::vector<uint8_t> q16 = D::to_q8_0(D::kF16, f16b.data(), rows * k, k, "t");
    const std::vector<uint8_t> qbf = D::to_q8_0(D::kBF16, bf16b.data(), rows * k, k, "t");
    EXPECT(q32.size() == D::q8_0_bytes(rows, k) && q32.size() == 2 * 2 * 34, "Q8_0 size: 2 rows x 2 blocks x 34 bytes");
    EXPECT(q32 == q16 && q32 == qbf, "F32, F16 and BF16 of the same values give the same Q8_0 bytes");

    bool layout_ok = true;
    for (size_t b = 0; b < 4; ++b) {                 // block b = row b / 2, block b % 2
        const uint8_t* blk = &q32[b * 34];
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(v[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        if (dh != D::f32_to_f16(d)) layout_ok = false;
        for (size_t j = 0; j < 32; ++j)
            if ((int8_t) blk[2 + j] != (int8_t) std::lround(v[b * 32 + j] * id)) layout_ok = false;
    }
    EXPECT(layout_ok, "scale (F16) and int8 values as ggml's quantize_row_q8_0_ref");
    const std::vector<uint8_t> zero34(34, 0);
    EXPECT(std::memcmp(&q32[34], zero34.data(), 34) == 0, "an all-zero block is all zero bytes");
    EXPECT((int8_t) q32[2 + 0] == (int8_t) std::lround(v[0] / (18.0f / 127.0f)), "the first value, quantised as expected");

    {   // dequantised values within half a step of the originals (plus the F16 scale's rounding: 127 x 2^-11 steps)
        std::vector<float> w(32 * 4);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin((float) i * 0.37f) * (1.0f + (float) (i / 32));
        std::vector<uint8_t> wb(w.size() * 4);
        std::memcpy(wb.data(), w.data(), wb.size());
        const auto q = D::to_q8_0(D::kF32, wb.data(), w.size(), 64, "w");
        bool close = true;
        for (size_t i = 0; i < w.size(); ++i) {
            const uint8_t* blk = &q[(i / 32) * 34];
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = D::f16_to_f32(dh);
            if (std::fabs(d * (float) (int8_t) blk[2 + i % 32] - w[i]) > 0.57f * d + 1e-6f) close = false;   // half a step + 127 x the F16 scale's rounding
        }
        EXPECT(close, "dequantised values within half a quantisation step (plus the F16 scale's rounding)");
    }

    auto throws = [&](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; }
        return false;
    };
    EXPECT(throws([&] { D::to_q8_0(D::kF32, f32b.data(), 40, 40, "bad_k"); }), "rows that are not a multiple of 32 values are refused");
    EXPECT(throws([&] { D::to_q8_0(8, f32b.data(), 64, 64, "not_float"); }), "a block type is not a full-precision one");
    {
        std::vector<float> bad(32, 1.0f);
        bad[5] = std::numeric_limits<float>::infinity();
        std::vector<uint8_t> bb(32 * 4);
        std::memcpy(bb.data(), bad.data(), bb.size());
        EXPECT(throws([&] { D::to_q8_0(D::kF32, bb.data(), 32, 32, "inf"); }), "a value that is not finite is refused");
    }
    EXPECT(D::to_f32(D::kF16, f16b.data(), rows * k) == v, "F16 -> F32 (the router's weights) is exact");
    EXPECT(D::is_float_type(0) && D::is_float_type(1) && D::is_float_type(30) && !D::is_float_type(8) && !D::is_float_type(14),
           "which types count as full precision");
    std::printf("PASS test_dense_to_q8_0\n");
}

// A staged expert set of a long prompt block: one hot expert can have more rows than the set scratch holds
// (P x n_used); the tiles must cover every token once and never hold more than that (5000-token prompt crash)
static void test_moe_tiles_bound_rows() {
    namespace M = ling::moe_plan;
    constexpr int NU = 8, NE = 256;
    for (int P : {64, 256}) {
        const int max_set_rows = P * NU;
        for (int B : {P, 3 * P + 17, 4096, 8192}) {
            std::vector<int> ids((size_t) B * NU);
            for (int t = 0; t < B; ++t)
                for (int j = 0; j < NU; ++j) ids[(size_t) t * NU + j] = j == 0 ? 7 : 8 + (t * 31 + j * 13) % (NE - 8);   // 7: every token, once
            std::vector<int> in_set((size_t) NE, -1);
            in_set[7] = 0;   // the set: expert 7 alone (B rows)
            in_set[200] = 1;
            long long rows = 0, seen_tokens = 0;
            int next_t0 = 0;
            for (const auto& tl : M::tiles(ids.data(), B, NU, in_set, P)) {
                EXPECT(tl.t0 == next_t0 && tl.T > 0 && tl.T <= P, "P=%d B=%d: tiles cover the block in order", P, B);
                EXPECT(tl.rows <= max_set_rows && tl.max_rows <= tl.rows, "P=%d B=%d: a tile's rows fit the scratch", P, B);
                EXPECT(tl.max_rows == tl.T, "P=%d B=%d: expert 7's rows in the tile = its tokens", P, B);
                next_t0 = tl.t0 + tl.T;
                rows += tl.rows;
                seen_tokens += tl.T;
            }
            long long want = 0;
            for (int v : ids) want += (v == 7 || v == 200) ? 1 : 0;
            EXPECT(seen_tokens == B && rows == want, "P=%d B=%d: every row once (%lld of %lld)", P, B, rows, want);
            if (B > max_set_rows) EXPECT(!M::one_pass(want, max_set_rows), "P=%d B=%d: expert 7 alone needs tiles", P, B);
        }
    }
    // the sizes that broke: one expert with more rows than P x n_used needs tiles
    EXPECT(!M::one_pass(4096, 256 * 8) && !M::one_pass(1024, 64 * 8) && M::one_pass(2048, 256 * 8),
           "B=4096 at P=256 and B=1024 at P=64 do not fit one pass; 2048 at 256 does");
    std::vector<int> none((size_t) NE, -1);
    std::vector<int> ids((size_t) 100 * NU, 3);
    for (const auto& tl : M::tiles(ids.data(), 100, NU, none, 64))
        EXPECT(tl.rows == 0 && tl.max_rows == 0, "a tile with no row of the set says so (the caller zeroes it)");
    std::printf("PASS test_moe_tiles_bound_rows\n");
}

// --drafting: auto measures at the first start; on (the setup writes mtp) drafts without measuring; off does not draft
static void test_kv_reuse_plan() {
    namespace K = ling::kv_reuse;
    const size_t GiB = 1ull << 30, tb = K::tile_bytes(32, 128, 128);
    EXPECT(tb == 16ull << 20, "tile bytes %zu", tb);
    // one chunk: nothing is read twice
    EXPECT(K::plan(4, 32, 128, 128, 0, 2048, 2048, 20 * GiB, 0, 32 * GiB).tiles_per_layer == 0, "one chunk kept tiles");
    // 64K prompt from 0 in 2048 chunks: the last chunk starts at 63488 -> 62 tiles are read again; plenty of room
    K::Plan p = K::plan(4, 32, 128, 128, 0, 65536, 2048, 20 * GiB, 1 * GiB, 32 * GiB);
    EXPECT(p.tiles_per_layer == 62 && p.bytes == 62 * tb * 4, "64K plan %d", p.tiles_per_layer);
    // a follow-up prompt that starts deep in the context: its earlier positions' tiles count too
    p = K::plan(4, 32, 128, 128, 100000, 4096, 2048, 20 * GiB, 0, 32 * GiB);
    EXPECT(p.tiles_per_layer == 99, "follow-up plan %d", p.tiles_per_layer);   // (100000 + 2048) / 1024
    // room for part: free less reserve less 1/32 of the card, split over the layers
    p = K::plan(4, 32, 128, 128, 0, 200000, 2048, 3 * GiB, 1 * GiB, 32 * GiB);
    EXPECT(p.tiles_per_layer == (int) ((2 * GiB - GiB) / 4 / tb) && p.bytes <= 3 * GiB - 2 * GiB, "partial plan %d",
           p.tiles_per_layer);
    // too little free VRAM (or none beyond the reserve): nothing kept, today's path
    EXPECT(K::plan(4, 32, 128, 128, 0, 200000, 2048, 2 * GiB, 1 * GiB, 32 * GiB).tiles_per_layer == 0, "no room");
    EXPECT(K::plan(4, 32, 128, 128, 0, 200000, 2048, (2 * GiB) + 4 * tb - 1, 1 * GiB, 32 * GiB).tiles_per_layer == 0,
           "less than a tile a layer");
    EXPECT(K::plan(0, 32, 128, 128, 0, 200000, 2048, 20 * GiB, 0, 32 * GiB).tiles_per_layer == 0, "no MLA layer");
    // an explicit budget caps the store and still leaves max(256 MiB, 1/64 of the card) for the driver / cuBLAS
    EXPECT(K::explicit_headroom(24 * GiB) == 384ull << 20 && K::explicit_headroom(8 * GiB) == 256ull << 20,
           "explicit headroom");
    p = K::plan(4, 32, 128, 128, 0, 200000, 2048, GiB, 0, 24 * GiB, GiB / 4);
    EXPECT(p.bytes == GiB / 4, "explicit budget: %zu", p.bytes);
    p = K::plan(4, 32, 128, 128, 0, 200000, 2048, GiB, GiB / 4, 24 * GiB, GiB);
    EXPECT(p.bytes == GiB - GiB / 4 - (384ull << 20), "explicit budget respects allocations and headroom: %zu", p.bytes);
    p = K::plan(4, 32, 128, 128, 0, 200000, 2048, GiB / 2, 0, 24 * GiB, GiB);
    EXPECT(p.bytes == (GiB / 2 - (384ull << 20)), "explicit budget never takes the headroom: %zu", p.bytes);
    EXPECT(K::plan(4, 32, 128, 128, 0, 200000, 2048, 384ull << 20, 0, 24 * GiB, GiB).bytes == 0,
           "explicit budget, only the headroom free");
    EXPECT(K::plan(4, 32, 128, 128, 0, 200000, 2048, GiB, 0, 24 * GiB, 0).bytes == 0, "zero budget");
    std::printf("PASS test_kv_reuse_plan\n");
}

static void test_prefill_host_memory() {
    namespace M = ling::pfmem;
    // --- the drafter's catch-up pairs: block by block the same n - 1 positions a whole-prompt pass stored ---
    M::PairSpan s = M::pair_span(0, 8, 0, 8);   // one block over the whole prompt
    EXPECT(s.p0 == 1 && s.p1 == 7 && s.count() == 7, "one block: %d..%d", s.p0, s.p1);
    int seen = 0;
    for (int blk = 0; blk < 2; ++blk) {   // two blocks of 4: 1..4 then 5..7, no gap and no overlap
        const M::PairSpan b = M::pair_span(blk * 4, 4, 0, 8);
        EXPECT(b.p0 == blk * 4 + 1, "block %d starts at %d", blk, b.p0);
        EXPECT(b.count() == (blk == 0 ? 4 : 3), "block %d count %d", blk, b.count());
        seen += b.count();
    }
    EXPECT(seen == 7, "blocks together store %d pairs, not n - 1", seen);
    // a serve segment deep in the context: positions pos0 + 1 .. pos0 + n - 1
    s = M::pair_span(16384, 16384, 16384, 16384);
    EXPECT(s.p0 == 16385 && s.p1 == 32767 && s.count() == 16383, "segment pairs %d..%d", s.p0, s.p1);
    // the block that ends the prompt stores one position fewer (its last token has no next token)
    s = M::pair_span(12, 3, 10, 5);
    EXPECT(s.p0 == 13 && s.p1 == 14 && s.count() == 2, "last block %d..%d", s.p0, s.p1);
    // the block after the prompt's last pair stores nothing, and a one-token prompt has no pair at all
    EXPECT(M::pair_span(15, 3, 10, 5).count() == 0, "past the last pair");
    EXPECT(M::pair_span(0, 1, 0, 1).count() == 0, "one-token prompt");
    EXPECT(M::pair_span(0, 0, 0, 8).count() == 0, "empty block");

    // --- the host mirror this replaces: 10 KiB a token at n_embd 2560, 2.6 GiB for a 258K prompt ---
    EXPECT(M::host_mirror_bytes(1, 2560) == 10240, "per token %zu", M::host_mirror_bytes(1, 2560));
    EXPECT(M::host_mirror_bytes(258000, 2560) == 2641920000ull, "258K prompt %zu", M::host_mirror_bytes(258000, 2560));
    EXPECT(M::host_mirror_bytes(0, 2560) == 0, "empty prompt");

    // --- the catch-up's device scratch: (4 + 2) floats + 3 halves a token * n_embd, plus the projected latent ---
    const size_t per_tok = 2560 * (6 * sizeof(float) + 3 * sizeof(uint16_t)) + (512 + 64) * sizeof(float);
    EXPECT(M::stage_bytes(1, 2560, 512, 64) == per_tok, "stage per token %zu vs %zu", M::stage_bytes(1, 2560, 512, 64),
           per_tok);
    EXPECT(M::stage_bytes(2048, 2560, 512, 64) == 2048 * per_tok, "stage for one tile");
    EXPECT(M::stage_bytes(2048, 2560, 512, 64) < 1ull << 28, "a tile stays under 256 MiB");
    EXPECT(M::stage_bytes(0, 2560, 512, 64) == 0 && M::stage_bytes(8, 0, 512, 64) == 0, "degenerate shapes");

    // --- the SSD tier's read stage: kept while layers are alike, given back on a clear drop ---
    const size_t MiB = 1ull << 20;
    EXPECT(!M::ssd_stage_release(200 * MiB, 180 * MiB), "a small change keeps the stage");
    EXPECT(!M::ssd_stage_release(200 * MiB, 60 * MiB), "just under a quarter keeps the stage");
    EXPECT(M::ssd_stage_release(400 * MiB, 40 * MiB), "a tenth of the stage is given back");
    EXPECT(M::ssd_stage_release(1400 * MiB, 180 * MiB), "a whole layer's misses are not held for later layers");
    EXPECT(!M::ssd_stage_release(48 * MiB, 1 * MiB), "a small stage is not churned token by token");
    EXPECT(!M::ssd_stage_release(0, 0), "nothing kept");
    std::printf("PASS test_prefill_host_memory\n");
}

// The serve loop reads a long prompt in segments cut every 16K tokens (ling_main.cu), and each segment in macro
// blocks.  With the drafter's catch-up on the device every block stores its own pairs, so the segments and blocks
// together must store the n - 1 pairs the old whole-prompt pass stored - no position twice and no position but a
// segment's last one missing: that one pair (hidden at pos0+n-1, token at pos0+n, which belongs to the next segment)
// is not stored today, exactly as it was not stored before (mtp_prefill_prompt's pairs = n - 1 per segment), and the
// drafter pays for it only in draft acceptance, never in the answer (the target verifies every draft).
static void test_mtp_pair_coverage_over_a_request() {
    namespace M = ling::pfmem;
    const int n = 20000;                      // one request, longer than one 16K cut
    std::vector<int> segments;                // (segment end positions: every 16K, then the prompt)
    for (int c = 16384; c < n; c += 16384) segments.push_back(c);
    segments.push_back(n);
    for (int block : {2048, 4096, 8192, 16384, 40000}) {   // (the macro blocks the plan can pick)
        std::vector<int> hits((size_t) n, 0);
        int pos0 = 0;
        for (int seg_end : segments) {
            const int seg_n = seg_end - pos0;
            for (int off = 0; off < seg_n; off += block) {
                const int B = std::min(block, seg_n - off);
                const M::PairSpan sp = M::pair_span(pos0 + off, B, pos0, seg_n);
                for (int p = sp.p0; p <= sp.p1; ++p) ++hits[(size_t) p];
            }
            pos0 = seg_end;
        }
        int missing = 0, twice = 0, missing_at_boundary = 0;
        for (int p = 1; p < n; ++p) {
            if (hits[(size_t) p] == 0) {
                ++missing;
                if (std::find(segments.begin(), segments.end(), p) != segments.end()) ++missing_at_boundary;
            } else if (hits[(size_t) p] > 1) {
                ++twice;
            }
        }
        EXPECT(twice == 0, "block %d: %d positions stored twice", block, twice);
        EXPECT(missing == missing_at_boundary, "block %d: %d of %d gaps are not at a segment boundary", block,
               missing - missing_at_boundary, missing);
        EXPECT(missing == (int) segments.size() - 1, "block %d: %d gaps for %zu segments", block, missing,
               segments.size());
        EXPECT(hits[0] == 0, "block %d stored position 0", block);
    }
    std::printf("PASS test_mtp_pair_coverage_over_a_request\n");
}

static void test_drafting_values() {
    namespace D = ling::drafting;
    for (const char* v : {"on", "mtp", "1"}) {
        const D::Choice c = D::parse(v);
        EXPECT(c.known && c.spec_k == -1 && c.load_mtp && !c.measure, "--drafting %s: drafting on, no measurement", v);
    }
    const D::Choice a = D::parse("auto");
    EXPECT(a.known && a.spec_k == -1 && a.load_mtp && a.measure, "--drafting auto: measured once, the faster kept");
    for (const char* v : {"off", "none", "0"}) {
        const D::Choice c = D::parse(v);
        EXPECT(c.known && c.spec_k == 0 && !c.load_mtp && !c.measure, "--drafting %s: no drafting", v);
    }
    EXPECT(!D::parse("sometimes").known, "an unknown value changes nothing");
    std::printf("PASS test_drafting_values\n");
}

// The restore points' RAM: the formula a budget is planned with, the exact sum a saved point costs, and the ring's
// eviction policy - oldest first, the main conversation's shared prefix spared, the cap never exceeded.
static void test_restore_ram_budget_and_eviction() {
    namespace S = ling::snap;
    const auto ex = make_test_expect(8192, 1);   // (kv_q8: 36 B latent + 16 B rotary a row a layer)
    const auto sp = make_test_snap(ex, std::vector<int>(1000, 7));
    uint64_t est = 0;
    EXPECT(ling::sys::restore_snapshot_ram_estimate(ex, 1000, 1, true, est), "estimate with MLA");
    EXPECT(est == ling::sys::restore_snapshot_ram_bytes(sp),
           "the formula equals the vectors a point saves (est=%llu actual=%llu)", (unsigned long long) est,
           (unsigned long long) ling::sys::restore_snapshot_ram_bytes(sp));
    // (1000 tokens x (36 B latent + 16 B rotary) x 2 MLA layers = 104,000 B; the KDA layer's 3 x 88 B comes on top)
    const uint64_t mla = 1000ULL * (36 + 16) * 2;
    EXPECT(est > mla, "the MLA rows are counted (est=%llu mla=%llu)", (unsigned long long) est, (unsigned long long) mla);
    uint64_t kda_only = 0;
    EXPECT(ling::sys::restore_snapshot_ram_estimate(ex, 1000, 1, false, kda_only) && kda_only + mla == est,
           "without MLA the estimate is the same point less its rows");
    EXPECT(kda_only * 10 < est, "a point without MLA is far smaller (%llu vs %llu)", (unsigned long long) kda_only,
           (unsigned long long) est);
    uint64_t big = 0;
    EXPECT(ling::sys::restore_snapshot_ram_estimate(ex, 1ULL << 40, 0, true, big), "a huge point fits in uint64");
    EXPECT(big > (1ULL << 40), "and is counted by the token (got %llu)", (unsigned long long) big);

    // the ring: 4 points of 100 tokens each (300 bytes), a budget of 1000 bytes - room for 4 of 5 after a push
    S::Point p;
    p.bytes = 300;
    auto chain = [&](size_t n) {
        std::vector<S::Point> ring(n, p);
        for (size_t i = 0; i < n; ++i) {
            ring[i].tokens = 100 * (i + 1);
            ring[i].live_prefix = true;   // (one conversation, each a prefix of the next)
        }
        return ring;
    };
    {
        const S::Limits lim{1000, 0};
        S::Point in = p;
        in.tokens = 500;
        S::Plan plan = S::plan_push(chain(4), in, lim);   // 5 x 300 > 1000: two go
        EXPECT(!plan.refuse_incoming && plan.drop.size() == 2 && plan.drop[0] == 0 && plan.drop[1] == 1,
               "oldest first: %zu dropped", plan.drop.size());
        plan = S::plan_push(chain(3), in, lim);           // 4 x 300 > 1000: one goes
        EXPECT(plan.drop.size() == 1 && plan.drop[0] == 0, "the oldest goes, the rest stays");
        plan = S::plan_push(chain(2), in, lim);           // 3 x 300 <= 1000: nothing
        EXPECT(plan.drop.empty() && !plan.refuse_incoming, "nothing over, nothing dropped");
    }
    {
        // the main conversation's point is the 4th (longest); a scout's 60-token point is the oldest and goes first,
        // then the conversation's own older points - the 4th stays to the end
        std::vector<S::Point> ring = chain(4);
        S::Point scout;
        scout.bytes = 300;
        scout.tokens = 60;
        scout.live_prefix = false;   // (another conversation)
        ring.insert(ring.begin(), scout);
        S::Point in = p;
        in.tokens = 500;
        const S::Plan plan = S::plan_push(ring, in, S::Limits{900, 0});   // 6 x 300 = 1800: three go
        EXPECT(plan.drop.size() == 3, "three make way (%zu)", plan.drop.size());
        for (size_t i : plan.drop) EXPECT(i != 4, "the main conversation's point (index 4) stays");
        EXPECT(plan.drop[0] == 0, "the scout's point goes first");
        // a protected point over a count bound: it is dropped too, the cap is hard
        const S::Plan tight = S::plan_fit(chain(3), S::Limits{1ULL << 30, 2});
        EXPECT(tight.drop.size() == 1 && tight.drop[0] == 0, "the count bound drops the oldest, the longest stays");
        const S::Plan tight2 = S::plan_fit(chain(2), S::Limits{1ULL << 30, 1});
        EXPECT(tight2.drop.size() == 1 && tight2.drop[0] == 0, "one point of two, the longest");
    }
    {
        S::Point in = p;
        in.tokens = 500;
        in.bytes = 2000;   // (over the budget alone: it could never be held)
        const S::Plan plan = S::plan_push(chain(2), in, S::Limits{1000, 0});
        EXPECT(plan.refuse_incoming && plan.drop.empty(), "a point over the budget is refused");
        const S::Plan off = S::plan_push(chain(2), p, S::Limits{0, 0});
        EXPECT(off.refuse_incoming, "no budget at all: nothing is held (--restore-ram-mib 0)");
        // (a ring loaded from disk under a budget of 0 is let go: with the ring off, nothing stays in RAM)
        const S::Plan none = S::plan_fit(chain(3), S::Limits{0, 0});
        EXPECT(none.drop.size() == 3, "no budget: the loaded points go (%zu)", none.drop.size());
    }
    {
        // the budget: the option's cap, lowered to what is free above the headroom - the cap alone when nothing is known
        const uint64_t cap = 2048ULL << 20;
        EXPECT(S::ring_budget(cap, 50ULL << 30, true, 6ULL << 30) == cap, "room above the headroom: the cap");
        EXPECT(S::ring_budget(cap, 8ULL << 30, true, 6ULL << 30) == (2ULL << 30), "tight RAM: what is left above it");
        EXPECT(S::ring_budget(cap, 5ULL << 30, true, 6ULL << 30) == 0, "below the headroom: nothing");
        EXPECT(S::ring_budget(cap, 0, false, 6ULL << 30) == cap, "nothing known: the cap alone");
        EXPECT(S::ring_budget(0, 50ULL << 30, true, 6ULL << 30) == 0, "--restore-ram-mib 0: the ring is off");
    }
    {
        // the figure that made this ring: 24 points of a 150k conversation at 4704 B a token (q8, 7 MLA layers)
        const auto cfg = []() {
            ling::sys::RestoreExpect e;
            e.n_kda_layers = 35;
            e.n_mla_layers = 7;
            e.kda_state_bytes = 128 * 8 * 8 * sizeof(float);
            e.kda_conv_bytes = 3 * (16 * 128) * 3 * sizeof(float);
            e.mla_lat_row_bytes = 512 + 32;
            e.mla_kpe_row_bytes = 64 * sizeof(uint16_t);
            return e;
        }();
        uint64_t one150 = 0;
        EXPECT(ling::sys::restore_snapshot_ram_estimate(cfg, 150000, 0, true, one150), "150k estimate");
        const uint64_t per_tok_mla = 7ULL * (544 + 128);   // (512 + 512/32 leaf bytes, 64 rotary keys of 2)
        const uint64_t kda = 35ULL * (128 * 8 * 8 * 4 + 3 * 2048 * 3 * 4);
        EXPECT(one150 == 150000ULL * per_tok_mla + kda + 150000ULL * 4,
               "150k tokens: 7 x 672 B a token plus the KDA layers plus the tokens (got %llu)",
               (unsigned long long) one150);
        EXPECT(one150 > 705000000ULL && one150 < 715000000ULL, "150k tokens with MLA is about 710 MB, 677 MiB (%llu B)",
               (unsigned long long) one150);
        // 24 of them would have been the 17 GB the count-only ring allowed; the byte cap stops at three
        uint64_t total = 0, held = 0;
        for (int n = 1; n <= 24; ++n) {
            total += one150;
            if (total <= (2048ULL << 20)) held = (uint64_t) n;
        }
        EXPECT(held == 3 && total > (2048ULL << 20), "a 2 GiB cap holds %llu points of 150k",
               (unsigned long long) held);

        // a 150k conversation prefilled in 16k steps under the 2 GiB default: no push leaves the ring over the budget,
        // the point just saved always stays, and what goes is the oldest
        const uint64_t cap = 2048ULL << 20;
        std::vector<uint64_t> lens;
        for (uint64_t nt = 16384; nt <= 9 * 16384; nt += 16384) lens.push_back(nt);
        lens.push_back(150000);
        std::vector<S::Point> ring;
        uint64_t worst = 0;
        for (uint64_t nt : lens) {
            S::Point in;
            in.tokens = nt;
            EXPECT(ling::sys::restore_snapshot_ram_estimate(cfg, nt, 0, true, in.bytes), "estimate at %llu",
                   (unsigned long long) nt);
            in.live_prefix = true;
            const S::Plan plan = S::plan_push(ring, in, S::Limits{cap, 24});
            EXPECT(!plan.refuse_incoming, "a %llu-token point fits the cap", (unsigned long long) nt);
            for (auto it = plan.drop.rbegin(); it != plan.drop.rend(); ++it) ring.erase(ring.begin() + (ptrdiff_t) *it);
            ring.push_back(in);
            uint64_t sum = 0;
            for (const auto& q : ring) sum += q.bytes;
            worst = std::max(worst, sum);
            EXPECT(sum <= cap, "the ring stays under the cap at %llu tokens (%llu of %llu B)", (unsigned long long) nt,
                   (unsigned long long) sum, (unsigned long long) cap);
            EXPECT(ring.back().tokens == nt, "the point just saved stays");
        }
        EXPECT(worst > cap * 3 / 4, "the budget is used, not just kept spare (%llu B)", (unsigned long long) worst);
        EXPECT(ring.size() >= 2, "a few points survive (%zu)", ring.size());
    }
    std::printf("PASS test_restore_ram_budget_and_eviction (estimate = saved bytes, oldest first, main prefix kept)\n");
}

// The RAM budget's sources: MemAvailable, lowered to a cgroup v2 memory.max - memory.current; nothing known stays
// unknown (the caller then holds to its own cap).
static void test_ram_budget_cgroup() {
    using ling::sys::CgroupRam;
    using ling::sys::RamBudget;
    const uint64_t gib = 1ULL << 30;

    // (a cgroup tree the test writes: /user.slice/maya.service, its parent /user.slice, then the root)
    const std::string td = (std::filesystem::temp_directory_path() / ("ling_cg_" + std::to_string(::getpid()))).string();
    std::error_code ec;
    std::filesystem::remove_all(td, ec);
    for (const char* sub : {"", "/user.slice", "/user.slice/maya.service"}) {
        std::filesystem::create_directories(td + sub, ec);
    }
    auto put = [&](const std::string& sub, const char* name, const std::string& text) {
        std::ofstream f(td + sub + "/" + name);
        f << text;
    };
    const std::string self = "0::/user.slice/maya.service\n";

    // no limit anywhere: MemAvailable as it is
    put("", "memory.max", "max\n");
    put("/user.slice", "memory.max", "max\n");
    put("/user.slice/maya.service", "memory.max", "max\n");
    CgroupRam cg = ling::sys::cgroup_ram(td, self);
    EXPECT(cg.limit == 0 && cg.left == 0, "max everywhere: no limit");
    RamBudget b = ling::sys::ram_budget_of("MemTotal: 67108864 kB\nMemAvailable: 8388608 kB\n", cg);
    EXPECT(b.known && b.available == 8 * gib && b.total == 64 * gib, "MemAvailable alone (%.1f GiB)",
           (double) b.available / (double) gib);

    // a container's limit above the free RAM: the tightest one wins and is what is left of it
    put("/user.slice", "memory.max", std::to_string(56 * gib) + "\n");
    put("/user.slice", "memory.current", std::to_string(40 * gib) + "\n");
    put("/user.slice/maya.service", "memory.max", std::to_string(4 * gib) + "\n");
    put("/user.slice/maya.service", "memory.current", std::to_string(3 * gib) + "\n");
    cg = ling::sys::cgroup_ram(td, self);
    EXPECT(cg.limit == 4 * gib && cg.left == 1 * gib, "the tightest limit on the way (limit %.1f, left %.1f GiB)",
           (double) cg.limit / (double) gib, (double) cg.left / (double) gib);
    b = ling::sys::ram_budget_of("MemTotal: 131072000 kB\nMemAvailable: 90000000 kB\n", cg);
    EXPECT(b.available == 1 * gib && b.total == 4 * gib, "the cgroup lowers both figures (avail %.1f, total %.1f GiB)",
           (double) b.available / (double) gib, (double) b.total / (double) gib);

    // the cgroup fuller than MemAvailable says, and a full one (0 left is a figure, not "unknown")
    b = ling::sys::ram_budget_of("MemTotal: 67108864 kB\nMemAvailable: 524288 kB\n", cg);
    EXPECT(b.available == 512ULL << 20, "MemAvailable stays the tighter one");
    put("/user.slice/maya.service", "memory.current", std::to_string(5 * gib) + "\n");
    cg = ling::sys::cgroup_ram(td, self);
    EXPECT(cg.limit == 4 * gib && cg.left == 0, "over the limit: nothing left");
    b = ling::sys::ram_budget_of("MemAvailable: 8388608 kB\n", cg);
    EXPECT(b.known && b.available == 0, "a full cgroup is 0 available, and known");

    // nothing to read at all: unknown, so the caller keeps its own cap
    EXPECT(!ling::sys::ram_budget_of("", CgroupRam{}).known, "no source: unknown");
    EXPECT(ling::sys::cgroup_ram(td, "1:name=systemd:/x\n").limit == 0, "a cgroup v1-only file names no v2 path");
    EXPECT(ling::sys::cgroup_ram(td, self).limit == 4 * gib, "the walk reaches the parent's limit");

    // the file cache a cgroup holds counts in memory.current and is given back under pressure: credited as left
    const std::string cache_stat = "anon 1500000000\nfile 2000000000\ninactive_file 1073741824\n"
                                   "active_file 900000000\nfile_dirty 0\nfile_writeback 0\n";
    EXPECT(ling::sys::cgroup_left(4 * gib, 3 * gib + (gib / 2), cache_stat) == 4 * gib - (3 * gib + gib / 2 - 2000000000ull),
           "all 2 GB of clean file cache are credited (left %llu)", (unsigned long long) ling::sys::cgroup_left(
                                                                      4 * gib, 3 * gib + (gib / 2), cache_stat));
    EXPECT(ling::sys::cgroup_left(4 * gib, 3 * gib + (gib / 2),
                                  "file 1073741824\nfile_dirty 1073741824\n") == gib / 2,
           "what is dirty is not credited");
    EXPECT(ling::sys::cgroup_left(4 * gib, 3 * gib + (gib / 2),
                                  "file 1073741824\nfile_writeback 268435456\n") == gib + (gib / 4),
           "nor what is on its way out");
    EXPECT(ling::sys::cgroup_left(4 * gib, gib, "file 999999999999\n") == 4 * gib,
           "claimed more than is there: all of it (usage 0)");
    EXPECT(ling::sys::cgroup_left(4 * gib, 5 * gib, "file 1073741824\n") == 0, "over the limit: nothing");
    EXPECT(ling::sys::cgroup_left(4 * gib, 3 * gib, "") == gib, "no memory.stat: nothing credited");
    // (and through the walk: the cgroup's own memory.stat is what a capped serve reads)
    put("/user.slice/maya.service", "memory.max", std::to_string(gib) + "\n");
    put("/user.slice/maya.service", "memory.current", std::to_string(gib - (256ULL << 20)) + "\n");
    put("/user.slice/maya.service", "memory.stat", "inactive_file 0\nfile_dirty 0\n");
    cg = ling::sys::cgroup_ram(td, self);
    EXPECT(cg.limit == gib && cg.left == 256ULL << 20, "the walk credits the cache of the cgroup it took");

    // the live machine: whatever it says, it is a figure or unknown, and never larger than the cgroup's own
    const RamBudget live = ling::sys::ram_budget_here();
    if (live.known && live.total != 0) {
        EXPECT(live.total >= live.available, "live: available %.1f GiB of %.1f GiB",
               (double) live.available / (double) gib, (double) live.total / (double) gib);
    }
    const CgroupRam live_cg = ling::sys::cgroup_ram_here();
    if (live_cg.limit != 0) EXPECT(live_cg.left <= live_cg.limit, "live cgroup: left <= limit");

    std::filesystem::remove_all(td, ec);
    std::printf("PASS test_ram_budget_cgroup (MemAvailable, tightest limit, unknown)\n");
}

// --promote-async: a simulated partly resident layer. Each token: the routed experts are computed where the tables
// say (VRAM or CPU lane); a promotion is decided as ffn_moe_decode does (the hottest lane expert over the coldest
// resident one not picked) and started into a spare buffer; switches happen only at the next token's start.
struct PromoSim {
    int ne, nres;
    std::vector<int> slot, owner;
    std::vector<float> score;
    ling::promo::SparePool pool;
    std::vector<ling::promo::Pending> pend;   // one a layer (one layer here: index 0)
    std::vector<int> ready_at;                // the token a buffer's copy is done (simulated time)
    int switched = 0, dropped = 0, issued = 0, no_buf = 0;
    PromoSim(int ne_, int nres_, int nbuf) : ne(ne_), nres(nres_) {
        slot.assign((size_t) ne, -1);
        owner.assign((size_t) nres, -1);
        for (int sl = 0; sl < nres; ++sl) {
            slot[(size_t) sl] = sl;
            owner[(size_t) sl] = sl;
        }
        score.assign((size_t) ne, 0.0f);
        pool.init(nbuf);
        pend.assign(1, {});
        ready_at.assign((size_t) nbuf, 0);
    }
    bool tables_ok() const {
        int n = 0;
        for (int e = 0; e < ne; ++e) {
            const int sl = slot[(size_t) e];
            if (sl < 0) continue;
            ++n;
            if (sl >= nres || owner[(size_t) sl] != e) return false;
        }
        return n == nres;
    }
    void boundary(int tok, bool wait) {
        auto& p = pend[0];
        if (!p.active()) return;
        if (!wait && ready_at[(size_t) p.buf] > tok) return;   // (copy still running: keep it)
        if (ling::promo::apply(slot, owner, p)) ++switched;
        else ++dropped;
        pool.release(p.buf);
        p = {};
    }
    // returns the token's VRAM hits; `victim_stays` checks the pending victim is still resident during the token
    int token(int tok, const std::vector<int>& ids, int copy_tokens, bool& victim_stays) {
        int hits = 0;
        auto& p = pend[0];
        if (p.active() && !(slot[(size_t) p.v] == p.sl && owner[(size_t) p.sl] == p.v)) victim_stays = false;
        std::vector<char> act((size_t) ne, 0);
        for (int e : ids) {
            hits += slot[(size_t) e] >= 0;
            act[(size_t) e] = 1;
        }
        for (auto& v : score) v *= 0.98f;
        for (int e : ids) score[(size_t) e] += 1.0f;
        if (p.active()) return hits;
        int best = -1, wv = -1, wsl = -1;
        float bs = -1.0f, ws = 1e30f;
        for (int e : ids)
            if (slot[(size_t) e] < 0 && score[(size_t) e] > bs) {
                bs = score[(size_t) e];
                best = e;
            }
        for (int sl = 0; sl < nres; ++sl) {
            const int v = owner[(size_t) sl];
            if (v < 0 || act[(size_t) v]) continue;
            if (score[(size_t) v] < ws) {
                ws = score[(size_t) v];
                wv = v;
                wsl = sl;
            }
        }
        if (best >= 0 && wv >= 0 && bs > ws) {
            const int b = pool.acquire();
            if (b < 0) {
                ++no_buf;
                return hits;
            }
            ready_at[(size_t) b] = tok + copy_tokens;
            p = ling::promo::Pending{best, wv, wsl, b};
            ++issued;
        }
        return hits;
    }
};

static void test_promote_async_switch() {
    using ling::promo::Pending;
    // apply / still_valid
    {
        std::vector<int> slot = {0, 1, -1, -1}, owner = {0, 1};
        const Pending ok{2, 1, 1, 0};
        EXPECT(ling::promo::still_valid(slot, owner, ok), "promote-async: a fresh decision is valid");
        EXPECT(ling::promo::apply(slot, owner, ok), "promote-async: a fresh decision applies");
        EXPECT(slot[1] == -1 && slot[2] == 1 && owner[1] == 2 && slot[0] == 0 && owner[0] == 0,
               "promote-async: the switch moves exactly the victim's slot to the expert");
        // the tables changed meanwhile (e.g. a prompt re-planned them): dropped, nothing changes
        const std::vector<int> s0 = slot, o0 = owner;
        EXPECT(!ling::promo::apply(slot, owner, Pending{3, 1, 1, 0}), "promote-async: victim gone -> dropped");
        EXPECT(!ling::promo::apply(slot, owner, Pending{2, 0, 0, 0}), "promote-async: expert already resident -> dropped");
        EXPECT(!ling::promo::apply(slot, owner, Pending{3, 0, 1, 0}), "promote-async: victim in another slot -> dropped");
        EXPECT(!ling::promo::apply(slot, owner, Pending{3, 0, 0, -1}), "promote-async: no buffer -> not active");
        EXPECT(!ling::promo::apply(slot, owner, Pending{9, 0, 0, 0}), "promote-async: out of range -> dropped");
        EXPECT(slot == s0 && owner == o0, "promote-async: a dropped switch leaves the tables as they were");
    }
    // the spare pool: LIFO, bounded, release of a foreign index ignored
    {
        ling::promo::SparePool pool;
        pool.init(2);
        const int a = pool.acquire(), b = pool.acquire(), c = pool.acquire();
        EXPECT(a == 0 && b == 1 && c == -1, "promote-async: two buffers, then none (got %d %d %d)", a, b, c);
        pool.release(7);
        EXPECT(pool.n_free() == 0, "promote-async: a foreign buffer index is not taken back");
        pool.release(b);
        EXPECT(pool.acquire() == b, "promote-async: the last released buffer comes back first");
        pool.init(0);
        EXPECT(pool.acquire() == -1 && pool.size() == 0, "promote-async: no buffers when off");
    }
    // eligibility: (buffers, n_res, n_exp, pinned, sparse, mixed, parity, parity types)
    {
        using ling::promo::layer_eligible;
        EXPECT(layer_eligible(2, 100, 512, true, false, false, false, false), "promote-async: a normal lane layer");
        EXPECT(!layer_eligible(0, 100, 512, true, false, false, false, true), "promote-async: off by default");
        EXPECT(!layer_eligible(2, 0, 512, true, false, false, false, true), "promote-async: no VRAM slot");
        EXPECT(!layer_eligible(2, 512, 512, true, false, false, false, true), "promote-async: all resident");
        EXPECT(!layer_eligible(2, 100, 512, false, false, false, false, true), "promote-async: not pinned");
        EXPECT(!layer_eligible(2, 100, 512, true, true, false, false, true), "promote-async: host-sparse keeps its path");
        EXPECT(!layer_eligible(2, 100, 512, true, false, true, false, true), "promote-async: mixed gate/up: GPU fetch");
        EXPECT(!layer_eligible(2, 100, 512, true, false, false, true, false), "promote-async: parity without exact types");
        EXPECT(layer_eligible(2, 100, 512, true, false, false, true, true), "promote-async: parity with exact types");
    }
    // simulated decode: tables always a bijection, the victim resident until the switch, a deterministic schedule
    // under wait (repeatable) whatever the copies' timing, and promotions do raise the hit rate
    {
        auto routes = [](int n_tok, int ne, int nu, uint32_t seed) {
            std::vector<std::vector<int>> r((size_t) n_tok);
            uint32_t x = seed;
            for (int t = 0; t < n_tok; ++t) {
                std::vector<char> used((size_t) ne, 0);
                while ((int) r[(size_t) t].size() < nu) {
                    x = x * 1664525u + 1013904223u;
                    // skewed: a hot set of experts 8..15 (none resident at the start)
                    const int e = ((x >> 8) % 4 != 0) ? 8 + (int) ((x >> 12) % 8) : (int) ((x >> 12) % (uint32_t) ne);
                    if (!used[(size_t) e]) {
                        used[(size_t) e] = 1;
                        r[(size_t) t].push_back(e);
                    }
                }
            }
            return r;
        };
        const int NE = 32, NR = 8, NU = 4, NT = 400;
        const auto r = routes(NT, NE, NU, 12345u);
        auto run = [&](int nbuf, bool wait, int copy_tokens, std::vector<std::vector<int>>* trace, int& hits_out,
                       PromoSim** keep) {
            PromoSim* sim = new PromoSim(NE, NR, nbuf);
            bool stays = true, ok = true;
            int hits = 0;
            for (int t = 0; t < NT; ++t) {
                sim->boundary(t, wait);
                ok = ok && sim->tables_ok();
                if (trace) trace->push_back(sim->slot);
                const bool use = nbuf > 0;
                if (use) hits += sim->token(t, r[(size_t) t], copy_tokens, stays);
                else
                    for (int e : r[(size_t) t]) hits += sim->slot[(size_t) e] >= 0;
            }
            EXPECT(ok, "promote-async: the slot / owner tables stay a bijection of n_res experts");
            EXPECT(stays, "promote-async: a promotion's victim stays resident until its switch");
            hits_out = hits;
            *keep = sim;
        };
        std::vector<std::vector<int>> t_fast, t_slow;
        int h_fast = 0, h_slow = 0, h_none = 0, h_nowait = 0;
        PromoSim *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr;
        run(2, true, 0, &t_fast, h_fast, &a);
        run(2, true, 3, &t_slow, h_slow, &b);   // (slow copies: wait makes the switches land the same tokens)
        run(0, true, 0, nullptr, h_none, &c);
        run(2, false, 3, nullptr, h_nowait, &d);
        EXPECT(t_fast == t_slow, "promote-async: with wait the slot tables a token do not depend on copy timing");
        EXPECT(h_fast == h_slow, "promote-async: with wait the hits do not depend on copy timing");
        EXPECT(a->issued > 0 && a->switched == a->issued && a->dropped == 0,
               "promote-async: every started promotion is switched in (issued %d switched %d dropped %d)", a->issued,
               a->switched, a->dropped);
        EXPECT(h_fast > h_none, "promote-async: promotions raise the VRAM hits (%d vs %d static)", h_fast, h_none);
        EXPECT(d->switched > 0 && d->switched <= d->issued, "promote-async: without wait slow copies switch later");
        delete a;
        delete b;
        delete c;
        delete d;
    }
}

// The MLA decode attention's split / tile / online-softmax / LSE-combine scheme (ling_kernels.cu mla_dec_wmma: both
// kernels cut a row's cache into splits of whole tiles, run an online softmax over the tiles of a split and combine
// the splits by their maxima and sums), emulated in double against a direct softmax; and the launch plan's splits
// (ling_mla_plan.hpp: SMs/4 by default, whole waves with auto).
static void mla_emulate_row(const std::vector<double>& sc, const std::vector<double>& v, int dv, int n, int tile,
                            int s_max, std::vector<double>& out) {
    const int S = ling::mla::num_splits(n, tile, s_max);
    const int n_tiles = (n + tile - 1) / tile;
    std::vector<double> pm(S), pl(S), po((size_t) S * dv, 0.0);
    for (int b = 0; b < S; ++b) {
        const int t0 = (int) (((int64_t) b * n_tiles) / S), t1 = (int) (((int64_t) (b + 1) * n_tiles) / S);
        double m = -INFINITY, l = 0.0;
        double* o = &po[(size_t) b * dv];
        for (int t = t0; t < t1; ++t) {
            double mt = -INFINITY;
            for (int c = 0; c < tile; ++c)
                if (t * tile + c < n) mt = std::max(mt, sc[t * tile + c]);
            const double mn = std::max(m, mt);
            const double al = m == -INFINITY ? 0.0 : std::exp(m - mn);
            for (int d = 0; d < dv; ++d) o[d] *= al;
            double lt = 0.0;
            for (int c = 0; c < tile; ++c) {
                const int k = t * tile + c;
                if (k >= n) continue;
                const double p = std::exp(sc[k] - mn);
                lt += p;
                for (int d = 0; d < dv; ++d) o[d] += p * v[(size_t) k * dv + d];
            }
            m = mn;
            l = l * al + lt;
        }
        pm[b] = m;
        pl[b] = l;
    }
    double M = -INFINITY;
    for (int b = 0; b < S; ++b) M = std::max(M, pm[b]);
    double L = 0.0;
    std::vector<double> w(S);
    for (int b = 0; b < S; ++b) {
        w[b] = pm[b] == -INFINITY ? 0.0 : std::exp(pm[b] - M);
        L += w[b] * pl[b];
    }
    out.assign(dv, 0.0);
    for (int d = 0; d < dv; ++d) {
        double acc = 0.0;
        for (int b = 0; b < S; ++b) acc += w[b] * po[(size_t) b * dv + d];
        out[d] = L > 0.0 ? acc / L : 0.0;
    }
}

static void test_mla_dec_split_plan() {
    namespace m = ling::mla;
    // the splits a row gets: never more than half its tiles, at least 1
    EXPECT(m::num_splits(0, 32, 20) == 0, "n=0: no splits");
    EXPECT(m::num_splits(1, 32, 20) == 1, "n=1: one split");
    EXPECT(m::num_splits(64, 32, 20) == 1, "2 tiles: one split");
    EXPECT(m::num_splits(96, 32, 20) == 2, "3 tiles: two splits");
    EXPECT(m::num_splits(150000, 32, 27) == 27, "long row: s_max");
    // default plan: SMs/4 (82 SMs: 20), whatever T
    const m::Opts def = m::parse_opts(nullptr, nullptr, nullptr);
    EXPECT(def.kernel == 1 && def.splits == 0 && def.tile == 0, "unset options: kernel 1, default splits and tile");
    for (int T = 1; T <= 4; ++T) EXPECT(m::plan_splits(def, T, 2, 82, 82, false) == 20, "default splits T=%d", T);
    // auto: whole waves (82 SMs; kernel 1 two head groups a split, 1 or 2 blocks an SM; kernel 2 one block a row)
    const m::Opts au = m::parse_opts("1", "auto", "16");
    EXPECT(au.splits == -1 && au.tile == 16, "auto/16 parsed");
    EXPECT(m::plan_splits(au, 3, 2, 82, 82, false) == 27, "W=3, 1 block/SM: 27 splits (162 of 164 slots)");
    EXPECT(m::plan_splits(au, 3, 2, 164, 82, false) == 27, "W=3, 2 blocks/SM: 27 splits (one wave)");
    EXPECT(m::plan_splits(au, 1, 2, 82, 82, false) == 41, "one row: 41 splits");
    EXPECT(m::plan_splits(def, 3, 1, 82, 82, true) == 27, "kernel 2, W=3: 27 splits");
    EXPECT(m::plan_splits(def, 1, 1, 82, 82, true) == 81, "kernel 2, one row: 81 splits (81 of 82 SMs)");
    EXPECT(m::plan_splits(def, 4, 1, 82, 82, true) == 41, "kernel 2, W=4: 41 splits (two waves)");
    EXPECT(m::plan_splits(m::parse_opts("2", "12", nullptr), 3, 1, 82, 82, true) == 12, "explicit N");
    EXPECT(m::plan_splits(m::parse_opts("2", "999", nullptr), 3, 1, 82, 82, true) == 64, "N capped at 64 for T>1");
    EXPECT(m::parse_opts("3", "x", "8").kernel == 1 && m::parse_opts("3", "x", "8").splits == 0 &&
               m::parse_opts("3", "x", "8").tile == 0, "unknown values: defaults");
    // LING_MLA_COMBINE: 2 the wide combine, anything else the default
    EXPECT(def.combine == 1, "unset LING_MLA_COMBINE: the default combine");
    EXPECT(m::parse_opts("2", nullptr, nullptr, "2").combine == 2, "LING_MLA_COMBINE=2: the wide combine");
    EXPECT(m::parse_opts("2", nullptr, nullptr, "1").combine == 1 && m::parse_opts("2", nullptr, nullptr, "3").combine == 1 &&
               m::parse_opts("2", nullptr, nullptr, "").combine == 1, "LING_MLA_COMBINE other values: the default");
    EXPECT(m::parse_opts("2", nullptr, nullptr, "2").kernel == 2 && m::parse_opts("2", nullptr, nullptr, "2").splits == 0,
           "LING_MLA_COMBINE leaves kernel and splits alone");
    EXPECT(def.unpack == 1 && m::parse_opts("2", nullptr, nullptr, nullptr, "2").unpack == 2 &&
               m::parse_opts("2", nullptr, nullptr, nullptr, "1").unpack == 1 &&
               m::parse_opts("2", nullptr, nullptr, nullptr, "x").unpack == 1,
           "LING_MLA_DEC_UNPACK: 2 the conversion-free unpacking, else as before");
    {   // LING_MLA_DEC_SPLITS=full: whole waves exactly (84 SMs of the 3090 Ti: one row 84 splits, auto 83)
        const m::Opts fu = m::parse_opts("2", "full", nullptr);
        EXPECT(fu.kernel == 2 && fu.splits == -2, "LING_MLA_DEC_SPLITS=full parsed");
        EXPECT(m::plan_splits(def, 1, 1, 84, 84, true) == 83, "kernel 2 auto, one row, 84 SMs: 83 splits (as before)");
        EXPECT(m::plan_splits(def, 2, 1, 84, 84, true) == 42, "kernel 2 auto, W=2, 84 SMs: 42 splits (as before)");
        EXPECT(m::plan_splits(def, 3, 1, 84, 84, true) == 28, "kernel 2 auto, W=3, 84 SMs: 28 splits (as before)");
        EXPECT(m::plan_splits(def, 4, 1, 84, 84, true) == 21, "kernel 2 auto, W=4, 84 SMs: 21 splits (as before)");
        EXPECT(m::plan_splits(fu, 1, 1, 84, 84, true) == 84, "full, one row, 84 SMs: 84 splits");
        EXPECT(m::plan_splits(fu, 2, 1, 84, 84, true) == 42, "full, W=2: 42 splits");
        EXPECT(m::plan_splits(fu, 3, 1, 84, 84, true) == 28, "full, W=3: 28 splits");
        EXPECT(m::plan_splits(fu, 4, 1, 84, 84, true) == 21, "full, W=4: 21 splits");
        EXPECT(m::plan_splits(fu, 1, 1, 82, 82, true) == 82, "full, one row, 82 SMs: 82 splits");
        EXPECT(m::plan_splits(fu, 3, 1, 82, 82, true) == 27, "full, W=3, 82 SMs: 27 splits (81 of 82)");
        // kernel 1 (two head groups a split), W=3, 82 SMs: 41 splits = 246 blocks, three exactly full waves
        EXPECT(m::plan_splits(m::parse_opts("1", "full", nullptr), 3, 2, 82, 82, false) == 41,
               "kernel 1 full, W=3: 41 splits (three full waves)");
        for (int T = 1; T <= 4; ++T)
            for (int slots : {28, 46, 82, 84, 108, 132, 170}) {
                const int sf = m::auto_splits(T, 1, slots, m::split_cap(T), true);
                const int sa = m::auto_splits(T, 1, slots, m::split_cap(T), false);
                auto eff = [&](int s) {
                    const long bl = (long) s * T;
                    return (double) bl / (double) (((bl + slots - 1) / slots) * slots);
                };
                EXPECT(eff(sf) >= eff(sa) - 1e-12, "full fills at least as well as auto T=%d slots=%d", T, slots);
                EXPECT(sf * T <= std::max(m::kMaxSplits1, T * m::kMaxSplitsM), "full fits the part buffer");
            }
    }
    for (int T = 1; T <= 4; ++T)
        for (int g = 1; g <= 4; g *= 2)
            for (int slots : {28, 46, 82, 108, 132, 164, 170}) {
                const int cap = m::split_cap(T);
                const int s = m::auto_splits(T, g, slots, cap);
                const long b = (long) s * T * g;
                EXPECT(s >= 1 && s <= cap, "auto in range T=%d g=%d slots=%d: %d", T, g, slots, s);
                EXPECT((double) b >= 0.95 * (double) std::min<long>(slots, (long) cap * T * g), "auto fills a wave T=%d g=%d slots=%d", T, g,
                       slots);
                EXPECT(s * T <= std::max(m::kMaxSplits1, T * m::kMaxSplitsM), "auto fits the part buffer");
            }

    // the scheme itself: double emulation against a direct softmax, every tile/split choice the plans make
    std::mt19937 rng(2911);
    std::normal_distribution<double> nd(0.0, 3.0);
    constexpr int dv = 8;
    double worst = 0.0;
    for (int n : {1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97, 1000, 4097, 20011}) {
        std::vector<double> sc(n), v((size_t) n * dv);
        for (auto& x : sc) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        double mx = -INFINITY;
        for (double x : sc) mx = std::max(mx, x);
        double sum = 0.0;
        for (double x : sc) sum += std::exp(x - mx);
        std::vector<double> ref(dv, 0.0);
        for (int k = 0; k < n; ++k)
            for (int d = 0; d < dv; ++d) ref[d] += std::exp(sc[k] - mx) / sum * v[(size_t) k * dv + d];
        for (int tile : {16, 32})
            for (int s_max : {1, 2, 20, 27, 41, 64, 82, 128}) {
                std::vector<double> out;
                mla_emulate_row(sc, v, dv, n, tile, s_max, out);
                for (int d = 0; d < dv; ++d) worst = std::max(worst, std::fabs(out[d] - ref[d]) / (1.0 + std::fabs(ref[d])));
            }
        // a window's rows (n - (T-1-t) entries) and a start offset (k_start: the last n - k_start entries) take the
        // same scheme on the shorter row
        for (int k_start : {0, 3, n / 2})
            for (int t = 0; t < 4; ++t) {
                const int nr = n - (3 - t) - k_start;
                if (nr <= 0) continue;
                std::vector<double> s2(sc.begin() + k_start, sc.begin() + k_start + nr);
                std::vector<double> v2(v.begin() + (size_t) k_start * dv, v.begin() + (size_t) (k_start + nr) * dv);
                double m2 = -INFINITY;
                for (double x : s2) m2 = std::max(m2, x);
                double z = 0.0;
                for (double x : s2) z += std::exp(x - m2);
                std::vector<double> out;
                mla_emulate_row(s2, v2, dv, nr, 32, 27, out);
                for (int d = 0; d < dv; ++d) {
                    double r = 0.0;
                    for (int k = 0; k < nr; ++k) r += std::exp(s2[k] - m2) / z * v2[(size_t) k * dv + d];
                    worst = std::max(worst, std::fabs(out[d] - r) / (1.0 + std::fabs(r)));
                }
            }
    }
    EXPECT(worst < 1e-12, "split/online-softmax/combine emulation vs direct softmax: %.3g", worst);

    // LING_MLA_DEC_UNPACK=2 (ling_kernels.cu i2_unpack8_prmt): FP16 bits 0x64 << 8 | (b ^ 0x80) minus 1152 is the int8
    // b exactly, and b * scale is exact in FP32 for every finite FP16 scale - so rounding it once to FP16 (HMUL2 there,
    // the FP32 product and F2F in i2_unpack8) gives the same bits
    {
        auto h2d = [](uint16_t h) {
            const int e = (h >> 10) & 31, f = h & 1023;
            const double v = e == 0 ? std::ldexp((double) f, -24) : std::ldexp((double) (1024 + f), e - 25);
            return (h & 0x8000) ? -v : v;
        };
        bool dec_ok = true, exact_ok = true;
        for (int byte = 0; byte < 256; ++byte) {
            const uint16_t mag = (uint16_t) (0x6400u | ((unsigned) byte ^ 0x80u));
            const double x = h2d(mag) - 1152.0;
            if (x != (double) (int8_t) (uint8_t) byte) dec_ok = false;
            for (uint32_t hs = 0; hs < 0x10000u; hs += 1) {
                if (((hs >> 10) & 31) == 31) continue;   // Inf / NaN scales
                const double sc = h2d((uint16_t) hs);
                if ((double) ((float) x * (float) sc) != x * sc) exact_ok = false;
            }
        }
        EXPECT(dec_ok, "i2_unpack8_prmt: the magic-number decode gives every int8 exactly");
        EXPECT(exact_ok, "i2_unpack8_prmt: int8 x FP16 scale is exact in FP32 (one rounding to FP16 either way)");
    }
    std::printf("PASS test_mla_dec_split_plan (default/auto splits, emulation err %.2e)\n", worst);
}

// --onepass-cuts (ling_cuts.hpp): the chunks are exactly those of the cut-by-cut calls, every cut is a chunk end,
// blocks hold whole chunks within B_max and are as few as an ordered packing allows; no cuts = a plain call
static void check_plan_invariants(const ling::cuts::Plan& p, int n, const std::vector<int>& cuts, int P, int B_max,
                                  const char* tag) {
    const int cap = std::max(P, B_max);
    const std::vector<int> kept = ling::cuts::normalize(cuts, n);
    EXPECT(p.ok, "%s: plan ok", tag);
    if (kept.empty()) {
        const ling::cuts::Plan pl = ling::cuts::plain(n, P, B_max);
        EXPECT(p.chunks == pl.chunks && p.blocks.size() == pl.blocks.size(), "%s: no cuts = plain call", tag);
    } else {
        EXPECT(p.chunks == ling::cuts::multi_call_chunks(n, kept, P), "%s: chunks = the cut-by-cut calls' chunks", tag);
    }
    int pos = 0;
    for (const auto& ch : p.chunks) {
        EXPECT(ch.off == pos && ch.len >= 1 && ch.len <= P, "%s: chunk at %d len %d (P %d)", tag, ch.off, ch.len, P);
        pos += ch.len;
    }
    EXPECT(pos == n, "%s: chunks cover %d of %d", tag, pos, n);
    int bpos = 0, cnext = 0;
    for (const auto& b : p.blocks) {
        EXPECT(b.off == bpos && b.len >= 1 && b.len <= cap, "%s: block at %d len %d (cap %d)", tag, b.off, b.len, cap);
        EXPECT(b.c0 == cnext && b.c1 > b.c0, "%s: block chunks [%d,%d) follow %d", tag, b.c0, b.c1, cnext);
        int sum = 0;
        for (int ci = b.c0; ci < b.c1 && ci < (int) p.chunks.size(); ++ci) sum += p.chunks[(size_t) ci].len;
        EXPECT(sum == b.len && p.chunks[(size_t) b.c0].off == b.off, "%s: block = whole chunks", tag);
        bpos += b.len;
        cnext = b.c1;
    }
    EXPECT(bpos == n && cnext == (int) p.chunks.size(), "%s: blocks cover all", tag);
    EXPECT(p.cuts == kept && p.cut_chunk.size() == kept.size(), "%s: every cut has its chunk", tag);
    for (size_t k = 0; k < p.cut_chunk.size() && k < kept.size(); ++k) {
        const auto& ch = p.chunks[(size_t) p.cut_chunk[k]];
        EXPECT(ch.off + ch.len == kept[k], "%s: cut %d ends chunk %d", tag, kept[k], p.cut_chunk[k]);
    }
    // fewest blocks an ordered packing of these chunks can have (DP) - next-fit must reach it
    if (!kept.empty() && p.chunks.size() <= 400) {
        const size_t m = p.chunks.size();
        std::vector<int> best(m + 1, 1 << 30);
        best[0] = 0;
        for (size_t i = 1; i <= m; ++i) {
            int sum = 0;
            for (size_t j = i; j-- > 0;) {
                sum += p.chunks[j].len;
                if (sum > cap) break;
                best[i] = std::min(best[i], best[j] + 1);
            }
        }
        EXPECT((int) p.blocks.size() == best[m], "%s: %zu blocks, fewest possible %d", tag, p.blocks.size(), best[m]);
    }
    const int lower = (n + cap - 1) / cap;
    EXPECT((int) p.blocks.size() >= lower && (int) p.blocks.size() <= lower + (int) kept.size(),
           "%s: %zu blocks within [%d, %d]", tag, p.blocks.size(), lower, lower + (int) kept.size());
}

static void test_onepass_cut_plan() {
    using namespace ling::cuts;
    // 1. no cuts: the plain call's layout (blocks of B_max, chunks of P from each block start)
    {
        const Plan p = plan(37000, {}, 2048, 16384);
        EXPECT(p.ok && p.blocks.size() == 3 && p.blocks[2].off == 32768 && p.blocks[2].len == 4232, "plain blocks");
        EXPECT(p.chunks.size() == 8 + 8 + 3 && p.chunks.back().off == 36864 && p.chunks.back().len == 136, "plain chunks");
        check_plan_invariants(p, 37000, {}, 2048, 16384, "plain");
        const Plan q = plan(37000, {0, 37000, -5, 90000}, 2048, 16384);   // only out-of-range cuts: plain too
        EXPECT(q.chunks == p.chunks && q.cuts.empty(), "out-of-range cuts dropped");
    }
    // 2. the logged turn: 3,687 new tokens, cuts at 1,849 and 3,175 (three calls 1849/1326/512 before) -> one block
    {
        const Plan p = plan(3687, {1849, 3175}, 2048, 4096);
        check_plan_invariants(p, 3687, {1849, 3175}, 2048, 4096, "turn3687");
        EXPECT(p.blocks.size() == 1 && p.chunks.size() == 3, "turn3687: 1 block, 3 chunks (got %zu/%zu)", p.blocks.size(),
               p.chunks.size());
        EXPECT(p.chunks[0].len == 1849 && p.chunks[1].len == 1326 && p.chunks[2].len == 512, "turn3687 chunk sizes");
        EXPECT(p.cut_chunk.size() == 2 && p.cut_chunk[0] == 0 && p.cut_chunk[1] == 1, "turn3687 cut chunks");
        const Plan small = plan(3687, {1849, 3175}, 2048, 2048);   // B_max = P (no borrowed VRAM): 1849 | 1326+512
        check_plan_invariants(small, 3687, {1849, 3175}, 2048, 2048, "turn3687-P");
        EXPECT(small.blocks.size() == 2 && small.blocks[1].len == 1838, "turn3687-P: 2 blocks");
    }
    // 3. serve cuts of a cold 70k prompt with shared start, tail and every 16K, as the serve loop builds them
    {
        const std::vector<size_t> sc = serve_cuts(1000, 70000, 1500, 69000, {40000, 1500, 500, 70000});
        const std::vector<size_t> want = {1500, 16384, 32768, 40000, 49152, 65536, 69000};
        EXPECT(sc == want, "serve_cuts sorted/unique/inside (got %zu)", sc.size());
        EXPECT(serve_cuts(0, 100, 0, 0, {}).empty(), "no marks, short prompt: no cut");
        EXPECT(serve_cuts(16384, 16385, 0, 0, {}).empty(), "cut at the reused end is not a cut");
        std::vector<int> rel;
        for (size_t c : sc) rel.push_back((int) (c - 1000));
        const int n = 69000;
        const Plan p = plan(n, rel, 2048, 16384);
        check_plan_invariants(p, n, rel, 2048, 16384, "cold70k");
        // the cut-by-cut way: 8 calls; here one call with as many blocks as the packing needs
        EXPECT(p.blocks.size() <= 8, "cold70k: %zu blocks (8 calls before)", p.blocks.size());
    }
    // 4. a cut inside a chunk of the plain layout: the chunk is split there (chunk boundaries start at each segment)
    {
        const Plan p = plan(5000, {100}, 2048, 8192);
        check_plan_invariants(p, 5000, {100}, 2048, 8192, "early");
        EXPECT(p.chunks.size() == 4 && p.chunks[0].len == 100 && p.chunks[1].off == 100 && p.chunks[1].len == 2048 &&
                   p.chunks[3].len == 804,
               "early cut chunks");
        const Plan q = plan(5000, {100, 100, 4999}, 2048, 1024);   // duplicate cut; B_max < P is read as P
        check_plan_invariants(q, 5000, {100, 100, 4999}, 2048, 1024, "dup");
        EXPECT(q.cuts.size() == 2 && q.chunks.back().len == 1 && q.chunks.back().off == 4999, "dup/last-token cut");
    }
    // 5. fuzz: random prompts, cuts, chunk and block caps
    {
        uint64_t st = 0x9E3779B97F4A7C15ull;
        auto rnd = [&](int m) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            return (int) (st % (uint64_t) m);
        };
        const int Ps[] = {16, 64, 512, 2048};
        for (int it = 0; it < 400; ++it) {
            const int P = Ps[rnd(4)];
            const int B_max = P << rnd(4);
            const int n = 1 + rnd(40000);
            std::vector<int> cuts;
            const int nc = rnd(7);
            for (int k = 0; k < nc; ++k) cuts.push_back(rnd(n + 10) - 5);
            char tag[64];
            std::snprintf(tag, sizeof tag, "fuzz%d", it);
            check_plan_invariants(plan(n, cuts, P, B_max), n, cuts, P, B_max, tag);
        }
    }
    // 6. capture only what can be kept; the RAM the copies hold until the pass ends
    {
        EXPECT(!want_capture(true, 1, 0, false), "RAM ring off, no disk: no copy");
        EXPECT(want_capture(false, 0, 0, true), "disk restore points: copy");
        EXPECT(want_capture(true, 80u << 20, 2048ull << 20, false), "within the budget: copy");
        EXPECT(!want_capture(true, 3000ull << 20, 2048ull << 20, false), "over the budget: no copy");
        EXPECT(!want_capture(false, 0, 2048ull << 20, false), "no estimate: no copy");
        const uint64_t b = capture_bytes(3, 35, 32ull * 128 * 128, 3ull * 4096 * 3);
        EXPECT(b == 3ull * 35 * (32ull * 128 * 128 + 3ull * 4096 * 3) * 4, "capture bytes");
    }
    std::printf("PASS test_onepass_cut_plan\n");
}




static void test_spec_helpers() {
    using namespace ling::spec;
    EXPECT(window_start(0, 0) == 0 && window_start(10, 0) == 0, "full window");
    EXPECT(window_start(7, 8) == 0 && window_start(8, 8) == 1 && window_start(200000, 32768) == 167233, "window boundaries");
    std::vector<int> h{1, 2, 3, 9, 1, 2};
    std::vector<int> d;
    suffix_draft(h, 3, 2, 2, d);
    EXPECT(d == std::vector<int>({9, 1}), "longest suffix and continuation");
    suffix_draft(h, 3, 2, 4, d);
    EXPECT(d.empty(), "minimum gram");
    {   // --lookup-min-gram above 8: hist 100..111 7 100..110, current 111 - the suffix 100..111 (12 tokens) recurs
        std::vector<int> h2;
        for (int i = 0; i < 12; ++i) h2.push_back(100 + i);
        h2.push_back(7);
        for (int i = 0; i < 11; ++i) h2.push_back(100 + i);
        suffix_draft(h2, 111, 2, 10, d);
        EXPECT(d == std::vector<int>({7, 100}), "min gram 10: the 12-token match drafts its continuation");
        suffix_draft(h2, 111, 2, 12, d);
        EXPECT(d == std::vector<int>({7, 100}), "min gram 12: still a match");
        suffix_draft(h2, 111, 2, 13, d);
        EXPECT(d.empty(), "min gram 13: no 13-token match");
        suffix_draft(h2, 111, 2, 8, d);
        EXPECT(d == std::vector<int>({7, 100}), "min gram 8: unchanged (longest up to 8 first)");
    }
    LookupGate gate;
    for (int i = 0; i < 6; ++i) gate.observe(0, 1);
    EXPECT(!gate.allow(true), "low acceptance pauses lookup");
    EXPECT(gate.allow(false), "disabled gate never blocks");
    for (int i = 0; i < 15; ++i) EXPECT(!gate.allow(true), "pause");
    EXPECT(gate.allow(true), "periodic recovery probe");
}


// part L: the cache's placement rules.  The defaults must make exactly the decisions of the code they replaced
// (the comparator and score formula are copied here from the engine as it was); the options rank, mix, hold back
// and budget as documented in ling_cache_policy.hpp.
static void test_cache_policy() {
    using namespace ling;
    const cpol::Opts def;
    EXPECT(def.is_default(), "default opts are the default");
    std::mt19937 rng(7);
    // 1. warm_order with blend 1 == the old stable_sort (counts desc, residents first on ties), many random layers
    for (int it = 0; it < 200; ++it) {
        const int NE = 64 + (int) (rng() % 200);
        std::vector<uint32_t> pf((size_t) NE);
        std::vector<int> slot((size_t) NE, -1);
        std::vector<float> sc((size_t) NE);
        for (int e = 0; e < NE; ++e) {
            pf[(size_t) e] = rng() % 6;                  // many ties
            if (rng() % 3 == 0) slot[(size_t) e] = e;
            sc[(size_t) e] = (float) (rng() % 100) * 0.1f;
        }
        std::vector<int> old((size_t) NE);
        std::iota(old.begin(), old.end(), 0);
        std::stable_sort(old.begin(), old.end(), [&](int a, int b) {
            if (pf[(size_t) a] != pf[(size_t) b]) return pf[(size_t) a] > pf[(size_t) b];
            return (slot[(size_t) a] >= 0) > (slot[(size_t) b] >= 0);
        });
        std::vector<int> now;
        cpol::warm_order(pf.data(), slot.data(), sc.data(), NE, 1.0f, now);
        EXPECT(now == old, "blend 1 ranks like the old warm (iteration %d)", it);
        // the inline warm's scores, old formula
        const int n_res = 1 + (int) (rng() % (NE - 1));
        std::vector<float> s_old((size_t) NE), s_new = sc;
        const float ref_c = std::max(1.0f, (float) pf[(size_t) old[(size_t) (n_res - 1)]]);
        for (int e = 0; e < NE; ++e) s_old[(size_t) e] = std::min(8.0f, 1.5f * (float) pf[(size_t) e] / ref_c);
        cpol::warm_scores_inline(pf.data(), now, n_res, NE, 1.0f, s_new);
        EXPECT(std::memcmp(s_old.data(), s_new.data(), (size_t) NE * sizeof(float)) == 0, "inline warm scores");
        // the borrowed restore's scores, old formula
        uint32_t mx = 0;
        for (uint32_t v : pf) mx = std::max(mx, v);
        if (mx > 0) {
            std::vector<float> n_old((size_t) NE), n_new;
            const float norm = 4.0f / (float) mx;
            for (int e = 0; e < NE; ++e) n_old[(size_t) e] = (float) pf[(size_t) e] * norm;
            cpol::warm_scores_norm(pf.data(), mx, NE, 1.0f, n_new);
            EXPECT(std::memcmp(n_old.data(), n_new.data(), (size_t) NE * sizeof(float)) == 0, "norm warm scores");
        }
    }
    // 2. blend: 0 = the decode scores alone, residents first on ties; 0.5 = both shares
    {
        const uint32_t pf[6] = {9, 0, 0, 5, 0, 0};
        const int slot[6] = {-1, 0, -1, -1, 1, -1};
        const float sc[6] = {0.0f, 4.0f, 0.0f, 0.0f, 2.0f, 2.0f};
        std::vector<int> o;
        cpol::warm_order(pf, slot, sc, 6, 0.0f, o);
        EXPECT(o[0] == 1 && o[1] == 4 && o[2] == 5, "blend 0: decode rank, resident 4 before 5 on the tie");
        cpol::warm_order(pf, slot, sc, 6, 0.5f, o);
        // keys: 0: .5*9/14=.321, 1: .5*4/8=.25, 3: .5*5/14=.179, 4: .125, 5: .125
        EXPECT(o[0] == 0 && o[1] == 1 && o[2] == 3 && o[3] == 4 && o[4] == 5, "blend 0.5 mixes both shares");
        std::vector<float> s(sc, sc + 6);
        cpol::warm_scores_inline(pf, o, 2, 6, 0.5f, s);
        // ref = pf of the 2nd ranked (expert 1) = 0 -> 1; expert 0: .5*min(8,13.5) + .5*0 = 4
        EXPECT(std::fabs(s[0] - 4.0f) < 1e-6f && std::fabs(s[1] - 2.0f) < 1e-6f, "blend keeps half the old score");
    }
    // 3. promotion test: default is best > worst (also at equal scores and at 0), hysteresis and margin hold back
    {
        const float vals[] = {0.0f, 1e-7f, 0.5f, 1.0f, 1.5f, 3.0f, 8.0f, 49.0f};
        for (float b : vals)
            for (float v : vals) EXPECT(cpol::promo_beats(b, v, def) == (b > v), "default promo %g vs %g", b, v);
        cpol::Opts h;
        h.promo_hyst = 1.5f;
        EXPECT(!cpol::promo_beats(1.4f, 1.0f, h) && cpol::promo_beats(1.6f, 1.0f, h), "hyst 1.5");
        EXPECT(cpol::promo_beats(0.1f, 0.0f, h), "hyst alone lets anything beat a zero victim");
        cpol::Opts m;
        m.promo_margin = 1.5f;
        EXPECT(!cpol::promo_beats(1.4f, 0.0f, m) && cpol::promo_beats(1.6f, 0.0f, m), "margin 1.5 vs a zero victim");
        EXPECT(!cpol::promo_beats(4.4f, 3.0f, m) && cpol::promo_beats(4.6f, 3.0f, m), "margin is additive");
        EXPECT(!m.is_default() && !h.is_default(), "changed opts are not default");
    }
    // 4. decay and warm gate
    {
        EXPECT(cpol::decay_pow(def, 1) == 0.98f, "decay W=1 is the factor itself");
        EXPECT(cpol::decay_pow(def, 3) == powf(0.98f, 3.0f), "decay W=3 like the window path");
        EXPECT(cpol::warm_due(1, def) && cpol::warm_due(33, def), "default: every call warms");
        cpol::Opts w;
        w.warm_min_tokens = 2048;
        EXPECT(!cpol::warm_due(512, w) && cpol::warm_due(2048, w) && cpol::warm_due(16384, w), "warm-min-tokens");
    }
    // 5. a tiny decode with the budget: 3 layers want to promote, budget 2 -> 2 promotions this token
    {
        cpol::Opts b;
        b.promo_budget = 2;
        int budget = b.promo_budget, done = 0;
        const float best[3] = {3.0f, 2.0f, 5.0f}, worst[3] = {1.0f, 1.0f, 1.0f};
        for (int L = 0; L < 3; ++L)
            if (budget > 0 && cpol::promo_beats(best[L], worst[L], b)) {
                --budget;
                ++done;
            }
        EXPECT(done == 2 && budget == 0, "budget caps the token's promotions");
    }
}


// ------------------------------ part H: the phase profiler's aggregator ------------------------------
// What the call sites of ling_model.cu / ling_main.cu feed it, and the line it prints: ms per window and per
// token per phase, drafts by source, promotions per token, the per-layer hit list.
static void test_prof_aggregator() {
    ling::prof::Profiler p;
    p.begin(7);
    EXPECT(p.windows() == 0 && p.tokens() == 0, "a fresh request has no windows");
    // three windows, 1 + 2 + 1 = 4 tokens, as the serve loop counts them
    p.add_window(1);
    p.add_window(2);
    p.add_window(1);
    EXPECT(p.windows() == 3 && p.tokens() == 4, "windows %llu tokens %llu", (unsigned long long) p.windows(),
           (unsigned long long) p.tokens());
    // 30 ms of a single-token step, 60 ms of a two-token window
    p.add_ns(ling::prof::Ph::Step, 30000000ull);
    p.add_ns(ling::prof::Ph::StepWin, 60000000ull);
    p.add_ns(ling::prof::Ph::StepWin, 0ull);   // a phase may be counted with 0 ns and still counted
    EXPECT(p.count(ling::prof::Ph::Step) == 1 && p.count(ling::prof::Ph::StepWin) == 2, "phase counts");
    p.add_ns(ling::prof::Ph::LaneCpu, 12000000ull);
    p.add_gpu_ms(ling::prof::Ph::AttnMla, 2.5);
    p.add_gpu_ms(ling::prof::Ph::AttnMla, 3.5);
    EXPECT(p.gpu_ns(ling::prof::Ph::AttnMla) == 6000000ull, "gpu ms add up (%llu ns)",
           (unsigned long long) p.gpu_ns(ling::prof::Ph::AttnMla));
    p.add_bytes(ling::prof::Ph::PfStream, 123456789ull);
    EXPECT(p.bytes(ling::prof::Ph::PfStream) == 123456789ull, "stream bytes");
    p.add_promo();
    p.add_promo();
    EXPECT(p.promos() == 2, "promotions");
    p.add_draft(false, 2, 1);   // MTP: 2 offered, 1 taken
    p.add_draft(false, 2, 2);
    p.add_draft(true, 3, 0);    // lookup: 3 offered, none taken
    EXPECT(p.offers(false) == 4 && p.taken(false) == 3, "mtp offers %llu taken %llu",
           (unsigned long long) p.offers(false), (unsigned long long) p.taken(false));
    EXPECT(p.offers(true) == 3 && p.taken(true) == 0, "lookup offers %llu taken %llu",
           (unsigned long long) p.offers(true), (unsigned long long) p.taken(true));
    EXPECT(p.draft_windows() == 3, "three drafting windows");
    p.add_prompt_tokens(10);                            // 10 prompt tokens: the prefill group is per 1k
    p.add_ns(ling::prof::Ph::PfMoe, 5000000ull);        // 5 ms of prefill MoE = 0.5 ms/token = 500 ms/1k
    p.add_layer_pick(0, 8, 8);
    p.add_layer_pick(1, 6, 8);
    p.add_layer_pick(2, 0, 0);   // (a dense layer of the same model: no routing picks)
    EXPECT(p.layers_seen() == 3, "three layers reported (got %zu)", p.layers_seen());
    EXPECT(p.layer_hits(1) == 6 && p.layer_picks(1) == 8, "layer 1 hits");

    const std::string line = p.line();
    EXPECT(line.rfind("ling prof: req=7 win=3 tok=4 pf=10 tok/win=1.33", 0) == 0, "the line's head: %s", line.c_str());
    EXPECT(line.find("win_ms=30.00 tok_ms=22.50") != std::string::npos, "window/token wall: %s", line.c_str());
    EXPECT(line.find("step=10.00,7.50") != std::string::npos, "a host phase is ms/win,ms/tok: %s", line.c_str());
    EXPECT(line.find("attn_mla(gpu)=2.00,1.50") != std::string::npos, "a GPU phase is marked: %s", line.c_str());
    EXPECT(line.find("lane_cpu=4.00,3.00") != std::string::npos, "lane_cpu: %s", line.c_str());
    EXPECT(line.find("draft: win=3 acc=3 off=7 (mtp 3/4, lookup 0/3)") != std::string::npos, "drafts by source: %s",
           line.c_str());
    EXPECT(line.find("promo/tok=0.500") != std::string::npos, "promotions per token: %s", line.c_str());
    EXPECT(line.find("hits:100,75,-") != std::string::npos, "hits per layer, a dense one as '-': %s", line.c_str());
    EXPECT(line.find("| prefill ms/1k-pf-tok: pf_moe=500.00") != std::string::npos, "the prefill group: %s",
           line.c_str());
    EXPECT(line.find("pf_stream=117.7 MiB") != std::string::npos, "the expert stream's bytes: %s", line.c_str());
    EXPECT(line.find("pf_moe=500.00,250.00") == std::string::npos, "a prefill phase is not in the decode list: %s",
           line.c_str());

    // a fresh begin() clears every bucket: the next request starts from zero
    p.begin(8);
    EXPECT(p.windows() == 0 && p.count(ling::prof::Ph::Step) == 0 && p.promos() == 0 && p.layers_seen() == 0,
           "begin() resets");
    EXPECT(p.line().find("req=8 win=0 tok=0") != std::string::npos, "reset line");
    std::printf("PASS test_prof_aggregator (buckets, line, drafts by source, per-layer hits)\n");
}

// ------------------------------ part H: the routing trace, round trip ------------------------------
static void test_prof_trace_roundtrip() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const long long stamp = (long long) std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path td = fs::temp_directory_path(ec) / ("ling_prof_trace_" + std::to_string(stamp));
    fs::remove_all(td, ec);
    fs::create_directories(td, ec);
    const std::string path = (td / "trace.bin").string();

    constexpr uint32_t NL = 4, ND = 2, NE = 16, NU = 8;
    const std::vector<int32_t> slots{5, 3, 0, 7};
    const std::vector<uint32_t> blobs{2350000u, 2400000u, 2450000u, 2730000u};
    ling::prof::Trace tr;
    std::string err;
    EXPECT(tr.open(path, 64u << 20, NL, ND, NE, NU, slots, blobs, &err), "open: %s", err.c_str());
    EXPECT(tr.on() && tr.record_bytes() == 8 + NL * (2 * NU + 2), "record size %zu", tr.record_bytes());

    // three rows: a prefill position, a decode position, a draft position
    const uint8_t phases[3] = {ling::prof::kTrPrefill, ling::prof::kTrDecode, ling::prof::kTrDraft};
    const uint8_t accs[3] = {ling::prof::kAccNa, ling::prof::kAccYes, ling::prof::kAccNo};
    std::vector<uint16_t> ids((size_t) NL * NU), mask(NL);
    for (int r = 0; r < 3; ++r) {
        for (uint32_t l = 0; l < NL; ++l) {
            for (uint32_t j = 0; j < NU; ++j) ids[(size_t) l * NU + j] = (uint16_t) (r * 100 + l * 10 + j);
            mask[l] = (uint16_t) ((r == 1) ? 0x00ffu : (l == 0 ? 0x0003u : 0x0000u));
        }
        tr.row((uint32_t) (1000 + r), (uint16_t) (9 + r), phases[r], accs[r], ids.data(), mask.data());
    }
    // a row with no routing data at all (a fully resident layer, or an MTP step) reads back as 0xffff
    const uint16_t* none = nullptr;
    tr.row(2000, 40, ling::prof::kTrDecode, ling::prof::kAccYes, none, none);
    tr.flush();
    EXPECT(tr.rows_written() == 4, "rows written %llu", (unsigned long long) tr.rows_written());
    tr.close();

    ling::prof::TraceReader rd;
    EXPECT(rd.open(path, &err), "reader open: %s", err.c_str());
    EXPECT(rd.head().version == ling::prof::Trace::kVersion && rd.head().n_layers == NL && rd.head().n_used == NU &&
               rd.head().n_dense_lead == ND && rd.head().n_expert == NE,
           "header fields");
    EXPECT(rd.head().record_bytes == tr.record_bytes(), "header record size");
    EXPECT(rd.head().slots == slots, "header slots");
    EXPECT(rd.head().blob_bytes == blobs, "header blob bytes");
    ling::prof::TraceRow row;
    for (int r = 0; r < 3; ++r) {
        EXPECT(rd.next(row), "row %d", r);
        EXPECT(row.pos == (uint32_t) (1000 + r) && row.win == (uint16_t) (9 + r) && row.phase == phases[r] &&
                   row.accepted == accs[r],
               "row %d fields (pos %u win %u phase %u acc %u)", r, row.pos, row.win, row.phase, row.accepted);
        bool ids_ok = row.ids.size() == (size_t) NL * NU && row.mask.size() == NL;
        for (uint32_t l = 0; l < NL && ids_ok; ++l) {
            for (uint32_t j = 0; j < NU; ++j)
                if (row.ids[(size_t) l * NU + j] != (uint16_t) (r * 100 + l * 10 + j)) ids_ok = false;
            if (row.mask[l] != ((r == 1) ? 0x00ffu : (l == 0 ? 0x0003u : 0x0000u))) ids_ok = false;
        }
        EXPECT(ids_ok, "row %d expert ids and resident bits", r);
    }
    EXPECT(rd.next(row) && row.pos == 2000u, "the fourth row");
    bool all_ff = true;
    for (uint16_t v : row.ids) all_ff = all_ff && v == 0xffffu;
    EXPECT(all_ff && row.mask.size() == NL, "a row without routing reads back as 0xffff");
    for (uint32_t l = 0; l < NL; ++l) EXPECT(row.mask[l] == 0, "no resident bits in an empty row");
    EXPECT(!rd.next(row), "the file ends after its records");
    rd.close();

    // a shorter file than the header promises (a torn write) is refused, not read as garbage
    const std::string bad = (td / "bad.bin").string();
    {
        std::ofstream of(bad, std::ios::binary);
        of.write("LNGTRC01", 8);
        const uint32_t zeros[10] = {0};
        of.write((const char*) zeros, sizeof zeros);
    }
    ling::prof::TraceReader rd2;
    EXPECT(!rd2.open(bad, &err), "a broken header is refused");
    EXPECT(!err.empty(), "and says why: %s", err.c_str());

    // rotation: a 4 KiB cap keeps the file small, moves the full one to <path>.1 and starts a new header
    const std::string rot = (td / "rot.bin").string();
    ling::prof::Trace tr2;
    EXPECT(tr2.open(rot, 4096, NL, ND, NE, NU, slots, blobs, &err), "rot open: %s", err.c_str());
    for (int r = 0; r < 200; ++r) {
        tr2.row((uint32_t) r, 1, ling::prof::kTrDecode, ling::prof::kAccYes, ids.data(), mask.data());
        if ((r % 16) == 0) tr2.flush();
    }
    tr2.close();
    EXPECT(tr2.rotations() > 0, "the capped file rotated (%u times)", tr2.rotations());
    EXPECT(fs::exists(rot + ".1"), "the previous file is kept as .1");
    EXPECT(fs::file_size(rot, ec) < (1u << 20), "the new file holds one cap at most (%llu B)",
           (unsigned long long) fs::file_size(rot, ec));
    ling::prof::TraceReader rd3;
    EXPECT(rd3.open(rot, &err), "the rotated file is still a trace: %s", err.c_str());
    uint64_t n = 0;
    while (rd3.next(row)) ++n;
    EXPECT(n > 0 && n <= 200 && rd3.head().n_layers == NL, "its rows read back (%llu)", (unsigned long long) n);

    fs::remove_all(td, ec);
    std::printf("PASS test_prof_trace_roundtrip (header, rows, resident bits, rotation, broken header)\n");
}


// The prefill's tiled MLA attention as Model::mla_prefill runs it (tiles of min(S, 1024) keys, causal rows at pos0 + t),
// each tile's update by ling::mla_pf::emulate_tile in steps of ks keys; then O / l.  Inputs FP16-exact.
static void mla_pf_run(const std::vector<float>& q, const std::vector<float>& kall, const std::vector<float>& vall,
                       int H, int T, int pos0, int ks, std::vector<float>& out) {
    namespace P = ling::mla_pf;
    namespace D = ling::dense;
    const int S = pos0 + T;
    const int BKt = std::min(S, 1024);
    const float scale = 1.0f / std::sqrt((float) P::kQK);
    std::vector<float> m((size_t) H * T, -INFINITY), l((size_t) H * T, 0.0f), o((size_t) H * T * P::kVH, 0.0f);
    std::vector<float> kt, vt;
    for (int k0 = 0; k0 < S; k0 += BKt) {
        const int BK = std::min(BKt, S - k0);
        kt.assign((size_t) H * BK * P::kQK, 0.0f);
        vt.assign((size_t) H * BK * P::kVH, 0.0f);
        for (int h = 0; h < H; ++h)
            for (int j = 0; j < BK; ++j) {
                std::memcpy(&kt[((size_t) h * BK + j) * P::kQK], &kall[((size_t) h * S + k0 + j) * P::kQK], P::kQK * 4);
                std::memcpy(&vt[((size_t) h * BK + j) * P::kVH], &vall[((size_t) h * S + k0 + j) * P::kVH], P::kVH * 4);
            }
        P::emulate_tile(q.data(), kt.data(), vt.data(), H, T, k0, BK, pos0, scale, std::min(ks, BK), m.data(), l.data(),
                        o.data(), [](float x) { return D::f16_to_f32(D::f32_to_f16(x)); });
    }
    out.resize(o.size());
    for (size_t r = 0; r < (size_t) H * T; ++r)
        for (int d = 0; d < P::kVH; ++d) out[r * P::kVH + d] = o[r * P::kVH + d] / l[r];
}

static void test_mla_pf_flash_emulation() {
    namespace P = ling::mla_pf;
    namespace D = ling::dense;
    EXPECT(P::parse_mode(nullptr) == 1 && P::parse_mode("") == 1 && P::parse_mode("1") == 1 && P::parse_mode("0") == 1,
           "LING_MLA_PF unset / 0 / 1: cuBLAS path");
    EXPECT(P::parse_mode("2") == 2 && P::parse_mode("flash") == 2, "LING_MLA_PF=2 / flash: fused kernel");
    EXPECT(P::parse_mode("3") == 3 && P::parse_mode("flash3") == 3 && P::parse_mode("4") == 1,
           "LING_MLA_PF=3 / flash3: second fused kernel; others: cuBLAS");
    EXPECT(P::shapes_ok(128, 64, 128) && !P::shapes_ok(192, 64, 128) && !P::shapes_ok(128, 64, 256), "head sizes");
    EXPECT(P::kBQ % 16 == 0 && P::kKS % 16 == 0 && 1024 % P::kKS == 0, "block / step sizes fit the WMMA tiles");

    struct Case { int H, T, pos0; float amp; bool ramp; };
    const Case cases[] = {
        {2, 37, 0, 0.5f, false},      // one partial tile, T not a multiple of 16
        {2, 100, 900, 1.0f, false},   // S = 1000 < 1024: a single tile, rows deep in it
        {2, 70, 2000, 0.5f, false},   // tiles 1024 / 1024 / 22, chunk across the last boundary
        {1, 130, 1029, 3.0f, false},  // sharp softmax, chunk starts 5 keys into tile 2
        {1, 64, 1984, 1.0f, true},    // scores grow with the key: the running max moves every step
        {1, 17, 3071, 2.0f, true},    // the chunk ends exactly on a tile boundary
    };
    std::mt19937 rng(4711);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    auto r16 = [](float x) { return D::f16_to_f32(D::f32_to_f16(x)); };
    double worst_f = 0.0, worst_c = 0.0, worst_fc = 0.0, worst_3 = 0.0;
    for (const Case& cs : cases) {
        const int H = cs.H, T = cs.T, S = cs.pos0 + cs.T;
        std::vector<float> q((size_t) H * T * P::kQK), k((size_t) H * S * P::kQK), v((size_t) H * S * P::kVH);
        for (auto& x : q) x = r16(ud(rng));
        for (auto& x : k) x = r16(cs.amp * ud(rng));
        for (auto& x : v) x = r16(ud(rng));
        if (cs.ramp)
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < T; ++t) q[((size_t) h * T + t) * P::kQK] = 2.0f;
                for (int j = 0; j < S; ++j) k[((size_t) h * S + j) * P::kQK] = r16(0.004f * (float) j);
            }
        // double reference on the same FP16 operands
        const double scale = 1.0 / std::sqrt((double) P::kQK);
        std::vector<double> ref((size_t) H * T * P::kVH, 0.0), sc(S);
        double ref_mx = 0.0;
        for (int h = 0; h < H; ++h)
            for (int t = 0; t < T; ++t) {
                const int n = cs.pos0 + t + 1;
                double mx = -INFINITY;
                for (int j = 0; j < n; ++j) {
                    double a = 0.0;
                    for (int c = 0; c < P::kQK; ++c)
                        a += (double) q[((size_t) h * T + t) * P::kQK + c] * (double) k[((size_t) h * S + j) * P::kQK + c];
                    sc[j] = a * scale;
                    mx = std::max(mx, sc[j]);
                }
                double z = 0.0;
                for (int j = 0; j < n; ++j) z += std::exp(sc[j] - mx);
                double* o = &ref[((size_t) h * T + t) * P::kVH];
                for (int j = 0; j < n; ++j) {
                    const double p = std::exp(sc[j] - mx) / z;
                    for (int d = 0; d < P::kVH; ++d) o[d] += p * (double) v[((size_t) h * S + j) * P::kVH + d];
                }
                for (int d = 0; d < P::kVH; ++d) ref_mx = std::max(ref_mx, std::fabs(o[d]));
            }
        std::vector<float> of, oc, o3;
        mla_pf_run(q, k, v, H, T, cs.pos0, P::kKS, of);       // the fused kernel's order
        mla_pf_run(q, k, v, H, T, cs.pos0, 1024, oc);         // the cuBLAS path's order
        mla_pf_run(q, k, v, H, T, cs.pos0, P::v3::kKS, o3);   // the second fused kernel's order (LING_MLA_PF=3)
        double ef = 0.0, ec = 0.0, efc = 0.0, cmx = 0.0, e3 = 0.0;
        bool finite = true;
        for (size_t i = 0; i < ref.size(); ++i) {
            finite = finite && std::isfinite(of[i]) && std::isfinite(o3[i]);
            e3 = std::max(e3, std::fabs((double) o3[i] - ref[i]));
            ef = std::max(ef, std::fabs((double) of[i] - ref[i]));
            ec = std::max(ec, std::fabs((double) oc[i] - ref[i]));
            efc = std::max(efc, std::fabs((double) of[i] - (double) oc[i]));
            cmx = std::max(cmx, std::fabs((double) oc[i]));
        }
        ef /= std::max(ref_mx, 1e-30);
        ec /= std::max(ref_mx, 1e-30);
        e3 /= std::max(ref_mx, 1e-30);
        efc /= std::max(cmx, 1e-30);
        EXPECT(e3 < 2e-3 && e3 < 2.0 * ec + 2e-4, "second fused order vs double: %.3g (cuBLAS order %.3g)", e3, ec);
        worst_3 = std::max(worst_3, e3);
        EXPECT(finite, "fused order: finite output (H=%d T=%d pos0=%d)", H, T, cs.pos0);
        EXPECT(ef < 2e-3, "fused order vs double: %.3g (H=%d T=%d pos0=%d)", ef, H, T, cs.pos0);
        EXPECT(ec < 2e-3, "cuBLAS order vs double: %.3g (H=%d T=%d pos0=%d)", ec, H, T, cs.pos0);
        EXPECT(efc < 1e-3, "fused vs cuBLAS order: %.3g (H=%d T=%d pos0=%d)", efc, H, T, cs.pos0);
        EXPECT(ef < 2.0 * ec + 2e-4, "fused order no worse than rounding noise: %.3g vs %.3g", ef, ec);
        worst_f = std::max(worst_f, ef);
        worst_c = std::max(worst_c, ec);
        worst_fc = std::max(worst_fc, efc);
    }
    std::printf("PASS test_mla_pf_flash_emulation (vs double: fused order %.2e, second fused order %.2e, cuBLAS order "
                "%.2e; fused vs cuBLAS %.2e)\n", worst_f, worst_3, worst_c, worst_fc);
}

// The second fused kernel's plan (ling_mla_pf.hpp, namespace v3): block order, the keys a block reads, and the step
// classification (skip / no mask / mask) against the brute-force causal mask over many chunk / tile shapes
static void test_mla_pf3_plan() {
    namespace V = ling::mla_pf::v3;
    EXPECT(V::kBQ == 128 && V::kKS == 64 && V::kThreads == 256, "128 rows x 8 warps, 64 keys per step");
    EXPECT(V::kSmem == 94208 && V::kSmem <= 99 * 1024, "shared memory %d B: one block per SM", V::kSmem);
    // longest-first order is a permutation
    for (int nqb : {1, 2, 5, 16, 33}) {
        std::vector<int> seen((size_t) nqb, 0);
        for (int bx = 0; bx < nqb; ++bx) ++seen[(size_t) V::qblock_of(bx, nqb)];
        EXPECT(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }), "qblock_of permutes %d", nqb);
        EXPECT(V::qblock_of(0, nqb) == nqb - 1, "deepest block first");
    }
    std::mt19937 rng(97);
    long n_full = 0, n_mask = 0, n_skip = 0, n_cases = 0;
    struct Sh { int T, pos0; };
    std::vector<Sh> shapes = {{1, 0}, {17, 0}, {128, 0}, {129, 0}, {2048, 0}, {2048, 1024}, {2048, 1000}, {777, 2043},
                              {100, 900}, {2048, 7168}, {64, 1984}, {130, 1029}, {2048, 12000}, {5, 3071}};
    for (int i = 0; i < 30; ++i) shapes.push_back({1 + (int) (rng() % 2100), (int) (rng() % 5000)});
    for (const Sh& sh : shapes) {
        const int T = sh.T, pos0 = sh.pos0, S = pos0 + T, BKt = std::min(S, 1024);
        for (int k0 = 0; k0 < S; k0 += BKt) {
            const int BK = std::min(BKt, S - k0);
            const int nqb = (T + V::kBQ - 1) / V::kBQ;
            for (int bx = 0; bx < nqb; ++bx) {
                const int qb = V::qblock_of(bx, nqb) * V::kBQ;
                const int ke = V::block_k_end(qb, T, k0, BK, pos0);
                // ke = 1 + the block's last visible key (0: none)
                int ke_bf = 0;
                for (int t = qb; t < std::min(T, qb + V::kBQ); ++t)
                    for (int j = std::max(0, ke_bf); j < BK; ++j)
                        if (V::visible(t, j, k0, BK, pos0)) ke_bf = j + 1;
                EXPECT(ke == ke_bf, "block_k_end T=%d pos0=%d k0=%d qb=%d: %d (expected %d)", T, pos0, k0, qb, ke, ke_bf);
                const int ns = V::n_steps(ke);
                for (int w = 0; w < V::kWarps; ++w) {
                    const int r0 = qb + 16 * w;
                    const int nr = std::max(0, std::min(16, T - r0));
                    for (int st = 0; st < ns; ++st) {
                        const int kb = st * V::kKS;
                        const int kind = V::step_kind(r0, nr, kb, k0, BK, pos0);
                        bool any = false, all = true;
                        for (int r = 0; r < nr; ++r)
                            for (int j = kb; j < kb + V::kKS; ++j) {
                                const bool vis = V::visible(r0 + r, j, k0, BK, pos0);
                                any = any || vis;
                                all = all && vis;
                            }
                        ++n_cases;
                        if (kind == V::kSkip) {
                            ++n_skip;
                            EXPECT(!any, "skipped step has visible keys");
                        } else if (kind == V::kFull) {
                            ++n_full;
                            EXPECT(all, "unmasked step has masked keys");
                        } else {
                            ++n_mask;
                            EXPECT(any, "masked step has no visible key (would be a skip)");
                        }
                    }
                }
            }
        }
    }
    EXPECT(n_full > 0 && n_mask > 0 && n_skip > 0, "all step kinds occur");
    // deep chunks: masked steps only on the diagonal (at most 1 + 16 / 64 rounding per warp)
    {
        const int T = 2048, pos0 = 153600, S = pos0 + T;
        long masked = 0, total = 0;
        for (int k0 = 0; k0 < S; k0 += 1024)
            for (int r0 = 0; r0 < T; r0 += 16)
                for (int kb = 0; kb < std::min(1024, S - k0); kb += V::kKS) {
                    const int kind = V::step_kind(r0, 16, kb, k0, std::min(1024, S - k0), pos0);
                    total += kind != V::kSkip;
                    masked += kind == V::kMasked;
                }
        EXPECT(masked * 100 < total, "deep chunk: %ld of %ld steps masked", masked, total);
    }
    const V::Grid g = V::grid(2048, 32, 84);
    EXPECT(g.nqb == 16 && g.blocks == 512 && g.waves == 7 && g.fill > 0.87 && g.fill < 0.88, "grid 2048 x 32 heads");
    EXPECT(std::fabs(V::chunk_flops(2, 3, 1) - 9.0 * 640.0) < 1e-9, "flops: rows at 3, 4 see 4 + 5 keys");
    std::printf("PASS test_mla_pf3_plan (%ld warp steps: %ld unmasked, %ld masked, %ld skipped)\n", n_cases, n_full,
                n_mask, n_skip);
}

// --pf-prestream (ling_pf_stream.hpp): what is streamed ahead, and that a set's stage slots hold the right bytes when
// the copies run in their stream's issue order (decisions made when issued, as the engine does), whatever the pool
// held; a pool refilled ahead of the reads issued before it would not
static void test_pf_prestream_pick() {
    namespace S = ling::pfstream;
    const int NE = 10;
    const uint32_t cnt[NE] = {5, 0, 9, 9, 1, 0, 7, 2, 3, 4};
    const int slot[NE] = {-1, 0, -1, 1, -1, -1, -1, 2, -1, -1};
    const std::vector<int> a = S::prestream_pick(cnt, slot, NE, 4);
    EXPECT((a == std::vector<int>{2, 6, 0, 9}), "most picked non-resident first (%zu)", a.size());
    const std::vector<int> b = S::prestream_pick(cnt, nullptr, NE, 3);
    EXPECT((b == std::vector<int>{2, 3, 6}), "a borrowed layer: every expert, ties by id");
    const std::vector<int> c = S::prestream_pick(nullptr, slot, NE, 100);
    EXPECT((c == std::vector<int>{0, 2, 4, 5, 6, 8, 9}), "no counts: by id, all non-resident within cap");
    EXPECT(S::prestream_pick(cnt, slot, NE, 0).empty() && S::prestream_pick(cnt, slot, 0, 4).empty(), "empty cases");
    // a host-sparse layer: an expert without a host slot is never streamed (no host bytes), the cap counts the others
    const int hslot[NE] = {0, -1, -1, 1, 2, 3, 4, 5, -1, 6};
    const std::vector<int> d = S::prestream_pick(cnt, slot, NE, 4, hslot);
    EXPECT((d == std::vector<int>{6, 0, 9, 4}), "host-sparse: skips 2 and 8 (no host slot)");
    const std::vector<int> f = S::prestream_pick(cnt, nullptr, NE, 100, hslot);
    EXPECT((f == std::vector<int>{3, 6, 0, 9, 7, 4, 5}), "host-sparse borrowed layer: only experts with a host slot");
    for (int e : f) EXPECT(hslot[e] >= 0, "picked %d without a host slot", e);
    std::printf("PASS test_pf_prestream_pick\n");
}

// The pool takes what the K/V tile store left (kv_reuse_begin plans first): a long prompt keeps its tiles, a short
// one (one chunk, no tile read twice) gives the pool its want
static void test_pf_pool_after_kv_reuse() {
    namespace S = ling::pfstream;
    namespace K = ling::kv_reuse;
    const size_t GiB = 1ull << 30, MiB = 1ull << 20, total = 24 * GiB, blob = (size_t) 5 * MiB / 2, keep = GiB;
    const size_t want = GiB / 2;
    EXPECT(S::pool_slots(10 * GiB, keep, total, want, blob) == (int) (want / blob), "room: the pool's want");
    EXPECT(S::pool_slots(keep + total / 32 + 10 * blob + 1, keep, total, want, blob) == 10, "partial pool");
    EXPECT(S::pool_slots(keep + total / 32, keep, total, want, blob) == 0, "no room beyond the reserve");
    EXPECT(S::pool_slots(10 * GiB, keep, total, want, 0) == 0, "no expert blob");
    // 200K prompt: the store plans first and takes all it may; the pool gets (almost) nothing, the tiles stay
    const size_t free0 = 6 * GiB;
    const K::Plan lp = K::plan(20, 32, 128, 128, 0, 200000, 2048, free0, keep, total);
    EXPECT(lp.tiles_per_layer > 0, "long prompt keeps tiles");
    const int ps_long = S::pool_slots(free0 - lp.bytes, keep, total, want, blob);
    EXPECT((size_t) ps_long * blob < (size_t) 20 * K::tile_bytes(32, 128, 128), "long prompt: the pool only gets "
           "what is less than a tile a layer (%d slots)", ps_long);
    // the old order (pool first) would have cost the store tiles
    const K::Plan lp_old = K::plan(20, 32, 128, 128, 0, 200000, 2048, free0 - want, keep, total);
    EXPECT(lp_old.tiles_per_layer < lp.tiles_per_layer, "pool first costs tiles (%d vs %d)", lp_old.tiles_per_layer,
           lp.tiles_per_layer);
    // one-chunk prompt: no tiles, the pool gets its want
    const K::Plan sp = K::plan(20, 32, 128, 128, 0, 2048, 2048, free0, keep, total);
    EXPECT(sp.bytes == 0 && S::pool_slots(free0 - sp.bytes, keep, total, want, blob) == (int) (want / blob),
           "short prompt: the full pool");
    // an explicit store budget leaves the rest to the pool
    const K::Plan bp = K::plan(20, 32, 128, 128, 0, 200000, 2048, free0, keep, total, 2 * GiB);
    EXPECT(bp.bytes <= 2 * GiB && S::pool_slots(free0 - bp.bytes, keep, total, want, blob) == (int) (want / blob),
           "budgeted store: the full pool");
    std::printf("PASS test_pf_pool_after_kv_reuse\n");
}

static void test_pf_stage_order() {
    namespace S = ling::pfstream;
    const int NL = 4, NE = 24, BLOB = 16, KB = 4, POOL = 7, NBLK = 3, B = 6, NU = 3;
    auto host = [&](int l, int e, int k) { return (uint8_t) ((l * 31 + e * 7 + k * 3 + 1) & 255); };
    std::mt19937 rng(1234);
    // residency per layer (layer 2: none, as a borrowed one)
    std::vector<std::vector<int>> slot((size_t) NL, std::vector<int>((size_t) NE, -1));
    for (int l = 0; l < NL; ++l)
        if (l != 2)
            for (int e = 0; e < NE; ++e)
                if (rng() % 3 == 0) slot[(size_t) l][(size_t) e] = e;
    struct Op {
        S::Copy c;
        int layer = -1;   // the host blob's layer (fills: the next layer's)
        int buf = 0;
        int check = 0;    // 1: a set's copies end here - its stage slots are compared
        std::vector<int> blist;
    };
    auto run = [&](bool bad_order, unsigned long long& pool_used, unsigned long long& host_staged) {
        S::Pool pool;
        pool.reset(NE, POOL);
        std::vector<uint32_t> counts((size_t) NL * NE, 0);
        std::vector<Op> fifo, early;
        std::mt19937 r2(99);
        pool_used = host_staged = 0;
        auto fill_next = [&](int nl, std::vector<Op>& q) {
            const int* sl = nl == 2 ? nullptr : slot[(size_t) nl].data();
            const std::vector<int> picks = S::prestream_pick(counts.data() + (size_t) nl * NE, sl, NE, pool.cap);
            for (const S::Copy& c : pool.fill(nl, picks)) {
                Op o;
                o.c = c;
                o.layer = nl;
                q.push_back(o);
            }
        };
        fill_next(0, fifo);
        for (int blk = 0; blk < NBLK; ++blk)
            for (int l = 0; l < NL; ++l) {
                std::vector<int> ids((size_t) B * NU);
                for (int t = 0; t < B; ++t) {
                    std::vector<int> pick;
                    while ((int) pick.size() < NU) {
                        const int e = (int) (r2() % (unsigned) NE);
                        if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                    }
                    for (int j = 0; j < NU; ++j) ids[(size_t) t * NU + j] = pick[(size_t) j];
                }
                std::vector<int> miss, seen((size_t) NE, 0);
                for (int e : ids) {
                    counts[(size_t) l * NE + e]++;
                    if ((l == 2 || slot[(size_t) l][(size_t) e] < 0) && !seen[(size_t) e]++) miss.push_back(e);
                }
                const bool last = blk == NBLK - 1 && l == NL - 1;
                std::vector<Op> pre;
                // the wrong order: the next layer's refill issued on a second queue that runs before this layer's reads
                if (bad_order && !last) fill_next((l + 1) % NL, early);
                for (size_t b0 = 0, bi = 0; b0 < miss.size(); b0 += KB, ++bi) {
                    const std::vector<int> bl(miss.begin() + (long) b0,
                                              miss.begin() + (long) std::min(miss.size(), b0 + KB));
                    const std::vector<S::Copy> cs = pool.stage_copies(l, bl);
                    for (size_t k = 0; k < cs.size(); ++k) {
                        Op o;
                        o.c = cs[k];
                        o.layer = l;
                        o.buf = (int) (bi & 1u);
                        if (cs[k].kind == S::Copy::kPoolToStage) ++pool_used;
                        else ++host_staged;
                        if (k + 1 == cs.size()) {
                            o.check = 1;
                            o.blist = bl;
                        }
                        fifo.push_back(o);
                    }
                }
                if (!bad_order && !last) fill_next((l + 1) % NL, fifo);
            }
        // run: (bad order) the early queue first, then the copy stream in issue order
        std::vector<uint8_t> pool_mem((size_t) POOL * BLOB, 0), stage((size_t) 2 * KB * BLOB, 0);
        int bad = 0, checks = 0;
        auto exec = [&](const Op& o) {
            uint8_t* dst = nullptr;
            if (o.c.kind == S::Copy::kHostToPool) {
                dst = pool_mem.data() + (size_t) o.c.pool_slot * BLOB;
                for (int k = 0; k < BLOB; ++k) dst[k] = host(o.layer, o.c.e, k);
                return;
            }
            dst = stage.data() + ((size_t) o.buf * KB + (size_t) o.c.stage_b) * BLOB;
            for (int k = 0; k < BLOB; ++k)
                dst[k] = o.c.kind == S::Copy::kPoolToStage ? pool_mem[(size_t) o.c.pool_slot * BLOB + k]
                                                            : host(o.layer, o.c.e, k);
            if (o.check) {
                ++checks;
                for (size_t b = 0; b < o.blist.size(); ++b)
                    for (int k = 0; k < BLOB; ++k)
                        if (stage[((size_t) o.buf * KB + b) * BLOB + k] != host(o.layer, o.blist[b], k)) {
                            ++bad;
                            k = BLOB;
                        }
            }
        };
        for (const Op& o : early) exec(o);
        for (const Op& o : fifo) exec(o);
        return std::make_pair(bad, checks);
    };
    unsigned long long used = 0, hosted = 0, used_b = 0, hosted_b = 0;
    const auto ok = run(false, used, hosted);
    EXPECT(ok.second > 0 && ok.first == 0, "issue order: every set's slots hold its experts (%d wrong of %d sets)",
           ok.first, ok.second);
    EXPECT(used > 0 && hosted > 0, "some staged from the pool (%llu), some over PCIe (%llu)", used, hosted);
    const auto wrong = run(true, used_b, hosted_b);
    EXPECT(wrong.first > 0, "a refill ahead of the reads before it is caught (%d wrong sets)", wrong.first);
    // the stage slots and their order are the set's, pool or not
    S::Pool p;
    p.reset(8, 3);
    p.fill(5, {4, 1, 7});
    const std::vector<S::Copy> cs = p.stage_copies(5, {1, 2, 4});
    EXPECT(cs.size() == 3 && cs[0].stage_b == 0 && cs[0].kind == S::Copy::kPoolToStage && cs[0].pool_slot == 1 &&
               cs[1].kind == S::Copy::kHostToStage && cs[1].e == 2 && cs[2].pool_slot == 0,
           "stage slots keep the set's order");
    EXPECT(p.stage_copies(6, {4})[0].kind == S::Copy::kHostToStage, "another layer's set never reads the pool");
    std::printf("PASS test_pf_stage_order (%d sets, %llu from the pool, %llu over PCIe)\n", ok.second, used, hosted);
}

// --pf-hybrid's split: the fewest-row misses to the lane, the best share of all subsets, the GPU's order kept,
// streamed-ahead misses never on the lane, no share without the gain
static void test_pf_hybrid_split() {
    namespace S = ling::pfstream;
    const size_t blob = 2500000, io0 = 0;
    S::Rates r;
    {
        const S::Split s = S::plan_split({}, blob, io0, r, 0.05);
        EXPECT(s.cpu.empty() && s.gpu.empty() && s.t_split == s.t_gpu_only, "no misses");
    }
    {
        std::vector<S::Miss> ms;
        for (int e = 0; e < 40; ++e) ms.push_back({e, 400, false});
        const S::Split s = S::plan_split(ms, blob, io0, r, 0.05);
        EXPECT(s.cpu.empty() && s.gpu.size() == 40, "heavy rows stay on the GPU (%zu on the lane)", s.cpu.size());
    }
    std::mt19937 rng(7);
    for (int it = 0; it < 40; ++it) {
        const int n = 10;
        std::vector<S::Miss> ms;
        for (int i = 0; i < n; ++i) ms.push_back({(i * 7 + it) % 64, 1 + (int) (rng() % 30), rng() % 5 == 0});
        S::Rates rr = r;
        rr.lane_row_s = (1 + it % 5) * 2e-6;
        const size_t io = (size_t) (it % 3) * 1000000;
        const S::Split s = S::plan_split(ms, blob, io, rr, 0.0);
        // brute force over every subset of the unstaged misses
        int nu = 0;
        for (const auto& m : ms) nu += m.staged ? 0 : 1;
        double best = S::makespan(nu, 0, 0, blob, io, rr);
        for (int mask = 1; mask < (1 << n); ++mask) {
            int k = 0;
            long long rows = 0;
            bool okm = true;
            for (int i = 0; i < n; ++i)
                if (mask & (1 << i)) {
                    if (ms[(size_t) i].staged) okm = false;
                    ++k;
                    rows += ms[(size_t) i].rows;
                }
            if (okm) best = std::min(best, S::makespan(nu, k, rows, blob, io, rr));
        }
        EXPECT(std::fabs(s.t_split - best) <= 1e-12 * best, "best share of all subsets: %.6g vs %.6g", s.t_split, best);
        std::vector<char> cpu((size_t) 64, 0);
        for (int e : s.cpu) cpu[(size_t) e] = 1;
        int max_cpu_rows = 0, min_gpu_rows = 1 << 30;
        size_t gi = 0;
        bool order = true;
        for (const auto& m : ms) {
            if (cpu[(size_t) m.e]) {
                EXPECT(!m.staged, "a streamed-ahead miss stays on the GPU");
                max_cpu_rows = std::max(max_cpu_rows, m.rows);
            } else {
                if (!m.staged) min_gpu_rows = std::min(min_gpu_rows, m.rows);
                if (gi >= s.gpu.size() || s.gpu[gi] != m.e) order = false;
                ++gi;
            }
        }
        EXPECT(order && gi == s.gpu.size(), "the GPU's misses in the given order");
        EXPECT(s.cpu.empty() || max_cpu_rows <= min_gpu_rows, "the lane has the fewest rows (%d > %d)", max_cpu_rows,
               min_gpu_rows);
        EXPECT(std::is_sorted(s.cpu.begin(), s.cpu.end()), "lane experts ascending");
    }
    {
        // a small block's spread misses: a share on the lane, worth more than the gain
        std::vector<S::Miss> ms;
        for (int e = 0; e < 160; ++e) ms.push_back({e, 1 + e % 3, false});
        const S::Split s = S::plan_split(ms, blob, (size_t) 2 * 512 * 2560 * 4, r, 0.05);
        EXPECT(!s.cpu.empty() && s.t_split <= 0.95 * s.t_gpu_only, "a share: %zu on the lane, %.2f ms vs %.2f ms",
               s.cpu.size(), s.t_split * 1e3, s.t_gpu_only * 1e3);
        EXPECT(s.cpu.size() + s.gpu.size() == 160, "every miss somewhere");
        const S::Split g = S::plan_split(ms, blob, 0, r, 0.95);
        EXPECT(g.cpu.empty() && g.t_split == g.t_gpu_only, "no share below the gain");
        const S::Split c = S::plan_split(ms, blob, 0, r, 0.0, 5);
        EXPECT(c.cpu.size() <= 5, "max_cpu caps the share");
        std::printf("PASS test_pf_hybrid_split (160 misses of 1-3 rows: %zu on the lane, %.2f -> %.2f ms modelled)\n",
                    s.cpu.size(), s.t_gpu_only * 1e3, s.t_split * 1e3);
    }
    S::LaneCal cal;
    cal.observe(0.0, 1.0);
    EXPECT(cal.n == 0 && cal.scale == 1.0, "no model time: ignored");
    for (int i = 0; i < 40; ++i) cal.observe(1.0, 2.0);
    EXPECT(std::fabs(cal.scale - 2.0) < 1e-6, "the scale follows measured / modelled (%.4f)", cal.scale);
    S::LaneCal c2;
    c2.observe(1.0, 100.0);
    EXPECT(c2.scale == 5.0, "clamped");
}

// ---- 11. --sparse-fetch: planner, selection rule, slot protocol ----
static void test_sparse_fetch_planner() {
    namespace sf = ling::sfetch;
    sf::Opt o;
    std::string err;
    EXPECT(sf::parse("off", o, err) && o.mode == sf::Mode::kOff, "parse off");
    EXPECT(sf::parse("gpu", o, err) && o.mode == sf::Mode::kGpu, "parse gpu");
    EXPECT(sf::parse("mix", o, err) && o.mode == sf::Mode::kMix && o.k == -1, "parse mix (auto)");
    EXPECT(sf::parse("mix:3", o, err) && o.mode == sf::Mode::kMix && o.k == 3, "parse mix:3");
    EXPECT(sf::parse("mix:0", o, err) && o.k == 0, "parse mix:0");
    EXPECT(!sf::parse("mix:", o, err) && !sf::parse("mix:-1", o, err) && !sf::parse("cpu", o, err) &&
               !sf::parse("mix:x", o, err),
           "parse rejects bad values");
    EXPECT(o.k == 0, "a rejected parse leaves the option as it was");

    // the calibration of the test PC (ling-v2-1, 262144): fetch 0.0909, lane 0.1076 ms per 2.6 MB expert, DDR4 ~43 GB/s
    sf::Rates r;
    r.gpu_ms = 0.0909;
    r.cpu_ms = 0.1076;
    r.blob_bytes = 2.6e6;
    r.dram_gbs = 43.0;
    const sf::KTable ta = sf::plan_table(sf::Opt{sf::Mode::kMix, -1}, r);
    EXPECT(ta.k[0] == 0, "auto: no miss, no fetch");
    EXPECT(ta.k[1] == 1, "auto: one miss goes to the faster path (the fetch), got %d", ta.k[1]);
    EXPECT(ta.k[3] == 2, "auto: 3 misses -> 2 fetched, got %d", ta.k[3]);
    for (int m = 1; m <= sf::kMaxMiss; ++m) {
        EXPECT(ta.k[m] <= m, "auto: k[%d] <= m", m);
        EXPECT(ta.k[m] >= ta.k[m - 1], "auto: k grows with m (m=%d)", m);
        // the chosen k is the modelled optimum over all k
        for (int k = 0; k <= m; ++k)
            EXPECT(sf::split_ms(r, m, ta.k[m]) <= sf::split_ms(r, m, k) + 1e-12, "auto: k[%d] optimal vs %d", m, k);
    }
    // the split with both in parallel beats the lane alone by the model's DRAM-bound share (-25..-45 %)
    const double lane8 = sf::split_ms(r, 8, 0), mix8 = sf::split_ms(r, 8, ta.k[8]);
    EXPECT(mix8 < 0.75 * lane8 && mix8 > 0.5 * lane8, "auto: 8 misses %.3f ms vs lane %.3f ms", mix8, lane8);
    // without a DRAM limit the split follows the rates: k ~ m c / (g + c)
    sf::Rates rn = r;
    rn.dram_gbs = 0.0;
    const sf::KTable tn = sf::plan_table(sf::Opt{sf::Mode::kMix, -1}, rn);
    for (int m = 1; m <= 32; ++m) {
        const double ideal = m * r.cpu_ms / (r.gpu_ms + r.cpu_ms);
        EXPECT(std::fabs((double) tn.k[m] - ideal) <= 1.0, "no DRAM limit: k[%d]=%d vs %.2f", m, tn.k[m], ideal);
    }
    // nothing measured: half and half
    const sf::KTable t0 = sf::plan_table(sf::Opt{sf::Mode::kMix, -1}, sf::Rates{});
    EXPECT(t0.k[4] == 2 && t0.k[5] == 3, "unmeasured: half");
    // fixed and the edge cases
    const sf::KTable tg = sf::plan_table(sf::Opt{sf::Mode::kGpu, -1}, r);
    const sf::KTable t2 = sf::plan_table(sf::Opt{sf::Mode::kMix, 2}, r);
    const sf::KTable tz = sf::plan_table(sf::Opt{sf::Mode::kMix, 0}, r);
    const sf::KTable tb = sf::plan_table(sf::Opt{sf::Mode::kMix, 999}, r);
    const sf::KTable to = sf::plan_table(sf::Opt{sf::Mode::kOff, -1}, r);
    for (int m = 0; m <= sf::kMaxMiss; ++m) {
        EXPECT(tg.k[m] == m, "gpu: every miss fetched");
        EXPECT(t2.k[m] == std::min(2, m), "mix:2");
        EXPECT(tz.k[m] == 0, "mix:0: all on the lane");
        EXPECT(tb.k[m] == m, "mix:999: all fetched");
        EXPECT(to.k[m] == 0, "off: none");
    }
    std::printf("PASS test_sparse_fetch_planner (auto k[1..8] = %d %d %d %d %d %d %d %d; 8 misses %.3f ms vs lane %.3f)\n",
                ta.k[1], ta.k[2], ta.k[3], ta.k[4], ta.k[5], ta.k[6], ta.k[7], ta.k[8], mix8, lane8);
}

static void test_sparse_fetch_select() {
    namespace sf = ling::sfetch;
    const int NE = 16;
    std::vector<int> slot((size_t) NE, -1);
    slot[0] = 0;
    slot[1] = 1;   // 0, 1 resident
    // a window of 3 rows x 4 picks: misses 5 (3 rows), 7 (2 rows), 3 (2 rows), 9 (1 row); resident 0 (2), 1 (1)
    const int ids[12] = {5, 0, 7, 3, 5, 7, 1, 9, 5, 3, 0, 0};
    std::vector<int> gpu, lane;
    std::vector<uint8_t> who;
    sf::KTable t2 = sf::plan_table(sf::Opt{sf::Mode::kMix, 2}, sf::Rates{});
    sf::select_rows(ids, 12, slot.data(), NE, t2, gpu, lane, who);
    EXPECT(gpu.size() == 2 && gpu[0] == 5 && gpu[1] == 3, "rank: 5 (3 rows), then 3 before 7 (2 rows, lower id)");
    EXPECT(lane.size() == 2 && lane[0] == 7 && lane[1] == 9, "the rest on the lane in rank order");
    for (int i = 0; i < 12; ++i) {
        const int e = ids[i];
        const bool want_lane = (e == 7 || e == 9);
        EXPECT((who[(size_t) i] == 1) == want_lane, "who[%d] (expert %d): every row of an expert on one side", i, e);
    }
    sf::select_rows(ids, 12, slot.data(), NE, sf::plan_table(sf::Opt{sf::Mode::kGpu, -1}, sf::Rates{}), gpu, lane, who);
    EXPECT(gpu.size() == 4 && lane.empty(), "gpu: all four misses fetched");
    for (uint8_t w : who) EXPECT(w == 0, "gpu: no lane entry");
    sf::select_rows(ids, 12, slot.data(), NE, sf::plan_table(sf::Opt{sf::Mode::kMix, 0}, sf::Rates{}), gpu, lane, who);
    EXPECT(gpu.empty() && lane.size() == 4, "mix:0: all misses on the lane");
    int nl = 0;
    for (uint8_t w : who) nl += w;
    EXPECT(nl == 8, "mix:0: the 8 miss rows on the lane, got %d", nl);
    // all resident: nothing to split
    std::vector<int> all((size_t) NE);
    for (int e = 0; e < NE; ++e) all[(size_t) e] = e;
    sf::select_rows(ids, 12, all.data(), NE, t2, gpu, lane, who);
    EXPECT(gpu.empty() && lane.empty(), "all resident");
    std::printf("PASS test_sparse_fetch_select\n");
}

namespace sfsim {
// The copy engine of the simulation: copies word by word (yielding, so the readers overlap it), in order, each job
// after its `wait` flag (an event of the compute stream) and setting its `done` flag (its own event) at the end.
struct Job {
    std::atomic<uint32_t>* src = nullptr;
    std::atomic<uint32_t>* dst = nullptr;
    int words = 0;
    std::atomic<int>* wait = nullptr;
    std::atomic<int>* done = nullptr;
    std::atomic<int>* gate = nullptr;   // (the negative control: holds the job until opened)
};
class Engine {
public:
    Engine() : th_([this] { run(); }) {}
    ~Engine() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    void push(const Job& j) {
        if (j.done) j.done->store(0);
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(j);
        }
        cv_.notify_all();
    }

private:
    void run() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                j = q_.front();
                q_.pop_front();
            }
            while (j.wait && j.wait->load() == 0) std::this_thread::yield();
            while (j.gate && j.gate->load() == 0) std::this_thread::yield();
            for (int i = 0; i < j.words; ++i) {
                j.dst[i].store(j.src[i].load());
                if ((i & 3) == 3) std::this_thread::yield();
            }
            if (j.done) j.done->store(1);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    bool stop_ = false;
    std::thread th_;
};
inline uint32_t tag(int e) { return 0xA5000000u | (uint32_t) e; }
}  // namespace sfsim

static void test_sparse_fetch_protocol_threads() {
    namespace sf = ling::sfetch;
    constexpr int NE = 48, NR = 12, HC = NE - NR + 1, WD = 64;
    std::vector<std::atomic<uint32_t>> vram((size_t) NR * WD), host((size_t) HC * WD);
    std::vector<int> slot((size_t) NE, -1), owner((size_t) NR, -1), hslot((size_t) NE, -1), hfree;
    for (int e = 0; e < NE; ++e) {
        if (e < NR) {
            slot[(size_t) e] = e;
            owner[(size_t) e] = e;
            for (int w = 0; w < WD; ++w) vram[(size_t) e * WD + w].store(sfsim::tag(e));
        } else {
            hslot[(size_t) e] = e - NR;
            for (int w = 0; w < WD; ++w) host[(size_t) (e - NR) * WD + w].store(sfsim::tag(e));
        }
    }
    hfree.push_back(HC - 1);
    for (int w = 0; w < WD; ++w) host[(size_t) (HC - 1) * WD + w].store(0xdeadbeefu);
    // the device's tables (fl.slot, fl.hptr as a host-slot index): changed only at the window boundaries, as the
    // compute stream's copies between two windows
    std::vector<int> dslot = slot, dhs = hslot;
    sf::Tables t{slot, owner, hslot, hfree};
    sf::Pending p;
    std::atomic<int> ev_saved{1}, ev_loaded{1}, ev_rel{1};
    std::atomic<int> errors{0}, reads{0};
    int done_promos = 0, flushes = 0, drops = 0;
    std::mt19937 rng(7);
    sfsim::Engine eng;

    auto boundary = [&]() {
        if (p.ph == sf::Phase::kSaving && ev_saved.load()) {
            const int e = p.e, v = p.v, sl = p.sl, a = p.a, b = p.b;
            if (sf::publish(t, p)) {
                dhs[(size_t) v] = b;    // (hptr[v] first, then slot[v] = -1: both on s, the reads after both)
                dslot[(size_t) v] = -1;
                (void) e;
                eng.push(sfsim::Job{&host[(size_t) a * WD], &vram[(size_t) sl * WD], WD, nullptr, &ev_loaded});
            }
        } else if (p.ph == sf::Phase::kLoading && ev_loaded.load()) {
            const int e = p.e, sl = p.sl;
            if (sf::finish(t, p)) {
                dslot[(size_t) e] = sl;
                dhs[(size_t) e] = -1;
                ev_rel.store(1);   // (recorded on s after the table writes: every read before them has happened)
                ++done_promos;
            }
        }
        std::string why;
        EXPECT(sf::consistent(slot, owner, hslot, hfree, HC, p, &why), "protocol: %s", why.c_str());
        for (int e = 0; e < NE; ++e) {
            EXPECT(dslot[(size_t) e] == slot[(size_t) e], "device slot table follows the host's (expert %d)", e);
            if (slot[(size_t) e] < 0) EXPECT(dhs[(size_t) e] == hslot[(size_t) e], "device hptr follows (expert %d)", e);
        }
    };
    auto flush = [&]() {   // (before a prompt, a picture's loan, a reset: every promotion driven to its end)
        while (p.active()) {
            while ((p.ph == sf::Phase::kSaving && !ev_saved.load()) || (p.ph == sf::Phase::kLoading && !ev_loaded.load()))
                std::this_thread::yield();
            boundary();
        }
    };

    for (int win = 0; win < 600; ++win) {
        const std::vector<int> snap_slot = dslot, snap_hs = dhs;
        auto reader = [&](int seed) {
            std::mt19937 rr((unsigned) (seed * 131 + win));
            for (int i = 0; i < 150; ++i) {
                const int x = (int) (rr() % NE);
                const int s = snap_slot[(size_t) x];
                const std::atomic<uint32_t>* src =
                    s >= 0 ? &vram[(size_t) s * WD] : &host[(size_t) snap_hs[(size_t) x] * WD];
                for (int w = 0; w < WD; ++w)
                    if (src[w].load() != sfsim::tag(x)) {
                        errors.fetch_add(1);
                        break;
                    }
                reads.fetch_add(1);
            }
        };
        std::thread r1(reader, 1), r2(reader, 2);
        // mid-window: the layer's decision (the plain path's promotion block runs inside the window)
        if (!p.active() && (rng() % 3) != 0) {
            std::vector<int> miss, res;
            for (int e = 0; e < NE; ++e) (slot[(size_t) e] >= 0 ? res : miss).push_back(e);
            const int e = miss[rng() % miss.size()], v = res[rng() % res.size()];
            if (sf::issue(t, p, e, v, slot[(size_t) v])) {
                eng.push(sfsim::Job{&vram[(size_t) p.sl * WD], &host[(size_t) p.b * WD], WD, &ev_rel, &ev_saved});
            }
        }
        r1.join();
        r2.join();
        boundary();
        if (win % 97 == 50) {   // a prompt / a picture's loan: nothing may be in flight
            flush();
            EXPECT(!p.active(), "flush leaves no promotion in flight");
            ++flushes;
        }
        if (win % 151 == 75) {
            // Finish any background promotion so this stale-table case runs regardless of copy-thread timing.
            flush();
            std::vector<int> miss, res;
            for (int e = 0; e < NE; ++e) (slot[(size_t) e] >= 0 ? res : miss).push_back(e);
            const bool issued = sf::issue(t, p, miss[0], res[0], slot[(size_t) res[0]]);
            EXPECT(issued, "issue the promotion for the stale-table case");
            if (issued) {
                const int b = p.b, sl = p.sl, saved_owner = owner[(size_t) sl];
                owner[(size_t) sl] = -2;   // (a foreign change, as a re-plan without the flush would be)
                EXPECT(!sf::publish(t, p) && !p.active(), "publish drops a promotion whose tables moved");
                owner[(size_t) sl] = saved_owner;
                EXPECT(std::find(hfree.begin(), hfree.end(), b) != hfree.end(), "the dropped promotion's slot is free");
                // (nothing was copied: the D2H of a started promotion is only pushed by the caller, here not at all)
                ++drops;
            }
        }
    }
    flush();
    EXPECT(errors.load() == 0, "protocol: %d reads saw a foreign or torn blob (of %d)", errors.load(), reads.load());
    EXPECT(done_promos > 100, "protocol: promotions completed: %d", done_promos);
    EXPECT(flushes >= 5 && drops >= 1, "protocol: flushes %d, drops %d", flushes, drops);

    // the spare slot: a second promotion while one holds the reserve cannot start
    {
        std::vector<int> miss, res;
        for (int e = 0; e < NE; ++e) (slot[(size_t) e] >= 0 ? res : miss).push_back(e);
        EXPECT(sf::issue(t, p, miss[0], res[0], slot[(size_t) res[0]]), "issue");
        sf::Pending p2;
        EXPECT(!sf::issue(t, p2, miss[1], res[1], slot[(size_t) res[1]]), "no second promotion without a spare slot");
        EXPECT(!sf::issue(t, p, miss[1], res[1], slot[(size_t) res[1]]), "one promotion in flight a layer");
        EXPECT(!sf::finish(t, p), "finish only after publish");
        while (!ev_saved.load()) std::this_thread::yield();
        eng.push(sfsim::Job{&vram[(size_t) p.sl * WD], &host[(size_t) p.b * WD], WD, nullptr, &ev_saved});
        while (!ev_saved.load()) std::this_thread::yield();
        flush();
    }

    // negative control: publishing before the victim's copy is done makes the reader see the slot's old bytes
    {
        std::vector<int> miss, res;
        for (int e = 0; e < NE; ++e) (slot[(size_t) e] >= 0 ? res : miss).push_back(e);
        const int v = res[0];
        std::atomic<int> gate{0}, d{0};
        EXPECT(sf::issue(t, p, miss[0], v, slot[(size_t) v]), "issue (control)");
        const int b = p.b;
        for (int w = 0; w < WD; ++w) host[(size_t) b * WD + w].store(0x11111111u);
        eng.push(sfsim::Job{&vram[(size_t) p.sl * WD], &host[(size_t) b * WD], WD, nullptr, &d, &gate});
        EXPECT(sf::publish(t, p), "publish (control, too early on purpose)");
        bool seen_bad = false;
        for (int w = 0; w < WD; ++w) seen_bad = seen_bad || host[(size_t) hslot[(size_t) v] * WD + w].load() != sfsim::tag(v);
        EXPECT(seen_bad, "negative control: an early publish is visible to a reader");
        gate.store(1);
        while (!d.load()) std::this_thread::yield();
        eng.push(sfsim::Job{&host[(size_t) p.a * WD], &vram[(size_t) p.sl * WD], WD, nullptr, &ev_loaded});
        while (!ev_loaded.load()) std::this_thread::yield();
        EXPECT(sf::finish(t, p), "finish (control)");
        std::string why;
        EXPECT(sf::consistent(slot, owner, hslot, hfree, HC, p, &why), "control tables: %s", why.c_str());
    }

    // the device pointer table as the engine keeps it
    {
        const unsigned long long base = 0x7f0000000000ull;
        const size_t blob = 4096;
        std::vector<unsigned long long> hp((size_t) NE, 0);
        for (int e = 0; e < NE; ++e)
            if (hslot[(size_t) e] >= 0) hp[(size_t) e] = base + (unsigned long long) hslot[(size_t) e] * blob;
        EXPECT(sf::hptr_consistent(hp, slot, hslot, base, blob), "hptr table");
        for (int e = 0; e < NE; ++e)
            if (slot[(size_t) e] < 0) {
                hp[(size_t) e] += blob;
                break;
            }
        EXPECT(!sf::hptr_consistent(hp, slot, hslot, base, blob), "hptr check finds a stale entry");
    }
    std::printf("PASS test_sparse_fetch_protocol_threads (%d promotions, %d reads, %d flushes, %d drops, 0 torn)\n",
                done_promos, reads.load(), flushes, drops);
}

// --restore-dedup: the ring's MLA rows as content-keyed blocks (ling_snapblocks.hpp) and the ring's weighed order
// (ling_snapring.hpp).  The byte copies are the model's, so the rows are built here; what is tested is the split into
// blocks, the keys, the references, the bytes a restore assembles (against the rows one unshared point would hold),
// and the order the points make way in.
// --restore-dedup exact (part H5-I): a point shares only blocks that are the card's own rows.  A simulated card whose
// rows depend on the computation ("lineage"), as recomputed rows agree only to rounding: every point's rows must be the
// card's bytes at its push (what the copying ring stores), shared blocks still save the copies of a continued prompt.
static void test_restore_dedup_exact_lineage() {
    using ling::snap::BlockRef;
    using ling::snap::DeviceRows;
    using ling::snap::Store;
    const ling::snap::MlaGeom geo{2, 4, 2};   // (2 MLA layers, 4 B latent + 2 B rotary a token)
    const uint32_t B = ling::snap::kBlockTokens;
    const std::vector<std::pair<int64_t, uint64_t>> no_pics;
    std::vector<int> toks((size_t) 5 * B);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int) ((i * 7919) % 1000) + 3;

    // the card: per layer rows; prefill(t0, t1, lineage) writes rows [t0, t1) of that computation
    std::vector<std::vector<uint8_t>> dlat(2, std::vector<uint8_t>((size_t) 5 * B * 4));
    std::vector<std::vector<uint16_t>> dkpe(2, std::vector<uint16_t>((size_t) 5 * B));
    uint64_t epoch = 0;
    auto prefill = [&](uint32_t t0, uint32_t t1, uint32_t lineage) {
        for (uint32_t l = 0; l < 2; ++l)
            for (uint32_t t = t0; t < t1; ++t) {
                for (uint32_t b = 0; b < 4; ++b) dlat[l][(size_t) t * 4 + b] = (uint8_t) ((t * 31 + b + l * 5) ^ (lineage * 97));
                dkpe[l][t] = (uint16_t) ((t * 13 + l) ^ (lineage * 1031));
            }
    };
    Store st(geo);
    DeviceRows dev;
    uint64_t salt = 0;
    uint64_t copied = 0;
    struct Pt {
        uint32_t n;
        std::vector<BlockRef> refs;
        std::vector<std::vector<uint8_t>> lat;   // the card's rows at the push (what the copying ring holds)
        std::vector<std::vector<uint16_t>> kpe;
    };
    auto push = [&](uint32_t n, bool exact) {
        std::vector<int> pt_toks(toks.begin(), toks.begin() + n);
        Pt p;
        p.n = n;
        p.refs = st.refs_for(pt_toks, no_pics, 0, true);
        std::vector<uint64_t> raw;
        if (exact) raw = ling::snap::exact_keys(p.refs, dev, epoch, st, salt);
        const auto span = Store::spans(n);
        for (size_t i = 0; i < p.refs.size(); ++i) {
            if (st.retain(p.refs[i].key)) continue;
            ling::snap::Block* b = st.add(p.refs[i].key, span[i].first, span[i].second);
            EXPECT(b != nullptr, "a block the store does not hold can be added");
            if (b == nullptr) continue;
            for (uint32_t l = 0; l < 2; ++l) {
                std::memcpy(b->lat[l].data(), dlat[l].data() + (size_t) b->t0 * 4, (size_t) (b->t1 - b->t0) * 4);
                std::memcpy(b->kpe[l].data(), dkpe[l].data() + b->t0, (size_t) (b->t1 - b->t0) * 2);
            }
            copied += b->t1 - b->t0;
        }
        if (exact) {
            std::vector<uint64_t> fin;
            for (const auto& r : p.refs) fin.push_back(r.key);
            dev.set(raw, fin, epoch);
        }
        p.lat.assign(2, {});
        p.kpe.assign(2, {});
        for (uint32_t l = 0; l < 2; ++l) {
            p.lat[l].assign(dlat[l].begin(), dlat[l].begin() + (ptrdiff_t) n * 4);
            p.kpe[l].assign(dkpe[l].begin(), dkpe[l].begin() + (ptrdiff_t) n);
        }
        return p;
    };
    auto same = [&](const Pt& p) {
        std::vector<std::vector<uint8_t>> lat;
        std::vector<std::vector<uint16_t>> kpe;
        std::string err;
        if (!st.assemble(p.refs, p.n, lat, kpe, err)) return false;
        return lat == p.lat && kpe == p.kpe;
    };
    auto restore = [&](const Pt& p) {
        std::vector<std::vector<uint8_t>> lat;
        std::vector<std::vector<uint16_t>> kpe;
        std::string err;
        EXPECT(st.assemble(p.refs, p.n, lat, kpe, err), "restore assembles: %s", err.c_str());
        for (uint32_t l = 0; l < 2; ++l) {
            std::copy(lat[l].begin(), lat[l].end(), dlat[l].begin());
            std::copy(kpe[l].begin(), kpe[l].end(), dkpe[l].begin());
        }
        ++epoch;
        std::vector<int> pt_toks(toks.begin(), toks.begin() + p.n);
        std::vector<uint64_t> rk, fin;
        for (const auto& r : st.refs_for(pt_toks, no_pics, 0, true)) rk.push_back(r.key);
        for (const auto& r : p.refs) fin.push_back(r.key);
        dev.set(rk, fin, epoch);
    };

    // 1. one computation, a cut and the final point: the final shares the cut's blocks
    prefill(0, 3 * B + 100, 1);
    const Pt a_cut = push(2 * B, true);
    const Pt a_fin = push(3 * B + 100, true);
    EXPECT(same(a_cut) && same(a_fin), "lineage 1: the points hold the card's rows");
    EXPECT(copied == 3 * B + 100, "a continued prompt copies only its new rows (%llu)", (unsigned long long) copied);

    // 2. the same prefix recomputed (reset, other rounding): its point must not take lineage 1's blocks
    ++epoch;
    prefill(0, 2 * B + 50, 2);
    copied = 0;
    const Pt b_fin = push(2 * B + 50, true);
    EXPECT(same(b_fin), "lineage 2: the point holds its own rows, not lineage 1's of the same tokens");
    EXPECT(copied == 2 * B + 50, "the recomputed rows are copied, not shared (%llu)", (unsigned long long) copied);
    EXPECT(same(a_cut) && same(a_fin), "lineage 1's points keep their bytes");

    // 3. restore lineage 1's final point and continue: shares its three whole blocks, copies the rest
    restore(a_fin);
    prefill(3 * B + 100, 4 * B + 10, 3);
    copied = 0;
    const Pt c_fin = push(4 * B + 10, true);
    EXPECT(same(c_fin), "after a restore the continued point holds the card's rows");
    EXPECT(copied == (4 * B + 10) - 3 * B, "restored blocks are shared (%llu copied)", (unsigned long long) copied);

    // 4. a lineage block dropped meanwhile: copied again from the card under its key, bytes right
    for (const auto& r : a_cut.refs) st.release(r.key);   // (a_cut leaves the ring)
    for (const auto& r : a_fin.refs) st.release(r.key);   // (a_fin too: blocks 0..2 now held by c_fin only)
    for (const auto& r : c_fin.refs) st.release(r.key);   // (and c_fin: every lineage-1/3 block is gone)
    prefill(4 * B + 10, 4 * B + 20, 4);
    const Pt d_fin = push(4 * B + 20, true);
    EXPECT(same(d_fin), "a dropped lineage block comes back from the card with the card's bytes");
    EXPECT(same(b_fin), "lineage 2's point is untouched");

    // 5. the epoch moved without a known lineage (a reset): nothing is shared even where the keys agree
    ++epoch;
    prefill(0, 2 * B + 50, 2);   // (the very bytes of lineage 2 - but the ring cannot know that: copied, not shared)
    copied = 0;
    const Pt e_fin = push(2 * B + 50, true);
    EXPECT(same(e_fin) && copied == 2 * B + 50, "an unknown lineage copies everything (%llu)", (unsigned long long) copied);

    // the plain keys (before H5-I) would have shared lineage 1's blocks with a recomputation: mixed rows
    {
        Store st2(geo);
        std::swap(st, st2);
        dev.clear();
        ++epoch;
        prefill(0, 2 * B, 1);
        const Pt x = push(2 * B, false);
        ++epoch;
        prefill(0, 2 * B + 50, 2);
        const Pt y = push(2 * B + 50, false);
        EXPECT(same(x) && !same(y), "plain prefix keys mix another computation's rows into a point");
        std::swap(st, st2);
    }
    std::printf("PASS test_restore_dedup_exact_lineage\n");
}

static void test_restore_dedup_blocks_and_eviction() {
    using ling::snap::BlockRef;
    using ling::snap::Kind;
    using ling::snap::Point;
    using ling::snap::Store;
    const ling::snap::MlaGeom geo{2, 36, 16};   // (2 MLA layers, 36 B latent + 16 B rotary a token)
    const uint32_t B = ling::snap::kBlockTokens;
    const std::vector<std::pair<int64_t, uint64_t>> no_pics;

    {
        // the split: whole blocks of kBlockTokens, then the rest as its own block
        const auto s10 = Store::spans(10000);
        EXPECT(s10.size() == 3 && s10[0].first == 0 && s10[0].second == B && s10[1].first == B &&
                   s10[1].second == 2 * B && s10[2].second == 10000,
               "spans of 10000 tokens: two whole blocks and the rest (%zu)", s10.size());
        const auto s8 = Store::spans(2 * B);
        EXPECT(s8.size() == 2 && s8[1].second == 2 * B, "a multiple of the block size has no rest block");
        EXPECT(Store::spans(0).empty(), "no tokens, no blocks");
    }
    {
        // the key: the token prefix up to the block's end, the pictures before it, the rotary offset and the KV format
        std::vector<int> toks((size_t) 3 * B);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int) (i % 97) + 1;
        const uint64_t k0 = ling::snap::block_key(toks, no_pics, 0, true, B);
        std::vector<int> diff = toks;
        diff[B + 7] ^= 1;
        EXPECT(ling::snap::block_key(toks, no_pics, 0, true, B) == k0, "the same prefix is the same key");
        EXPECT(ling::snap::block_key(toks, no_pics, 0, true, 2 * B) != k0, "another end is another key");
        EXPECT(ling::snap::block_key(diff, no_pics, 0, true, B) == k0, "a token beyond the block does not move it");
        EXPECT(ling::snap::block_key(diff, no_pics, 0, true, 2 * B) != ling::snap::block_key(toks, no_pics, 0, true, 2 * B),
               "a token inside the block does");
        EXPECT(ling::snap::block_key(toks, no_pics, 5, true, B) != k0, "the rotary offset is part of it");
        EXPECT(ling::snap::block_key(toks, no_pics, 0, false, B) != k0, "so is the KV format");
        const std::vector<std::pair<int64_t, uint64_t>> pic_in{{100, 0xabcdefULL}}, pic_out{{2 * B, 0xabcdefULL}};
        EXPECT(ling::snap::block_key(toks, pic_in, 0, true, B) != k0, "a picture before the end is part of it");
        EXPECT(ling::snap::block_key(toks, pic_out, 0, true, B) == k0, "a picture after the end is not");
        // (two points of one prefix share their blocks: the first block of a 3*B-token point and of a 5*B-token one)
        std::vector<int> longer((size_t) 5 * B);
        for (size_t i = 0; i < longer.size(); ++i) longer[i] = (int) (i % 97) + 1;
        std::vector<int> shorter(toks.begin(), toks.end() - 1000);   // (the last block is its own)
        Store st(geo);
        const auto a = st.refs_for(shorter, no_pics, 0, true);
        const auto b = st.refs_for(longer, no_pics, 0, true);
        EXPECT(a.size() == 3 && b.size() == 5, "blocks of %zu and %zu tokens (%zu, %zu)", shorter.size(), longer.size(),
               a.size(), b.size());
        EXPECT(a[0].key == b[0].key && a[1].key == b[1].key && a[2].key != b[2].key,
               "the whole blocks are the same key, the rest block is the shorter point's own");
    }
    {
        // one copy per block: the references, and the block freed with the last of them
        Store st(geo);
        std::vector<int> toks((size_t) 2 * B + 100);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int) (i * 3 + 1);
        const auto refs = st.refs_for(toks, no_pics, 0, true);
        const auto spans = Store::spans((uint32_t) toks.size());
        EXPECT(refs.size() == 3, "three blocks for %u tokens (%zu)", 2 * B + 100, refs.size());
        for (size_t i = 0; i < refs.size(); ++i) {
            EXPECT(refs[i].bytes == st.span_bytes(spans[i].first, spans[i].second),
                   "the reference's bytes are the span's");
            EXPECT(st.add(refs[i].key, spans[i].first, spans[i].second) != nullptr, "a block is added");
        }
        EXPECT(st.size() == 3 && st.bytes() == refs[0].bytes + refs[1].bytes + refs[2].bytes,
               "three unique blocks (%zu, %llu B)", st.size(), (unsigned long long) st.bytes());
        EXPECT(st.add(refs[0].key, 0, B) == nullptr, "the same block is never added twice");
        EXPECT(st.retain(refs[0].key) && st.find(refs[0].key)->refs == 2, "a second point holds the first block");
        EXPECT(st.release(refs[0].key) && st.find(refs[0].key) != nullptr && st.find(refs[0].key)->refs == 1,
               "one point lets go: the block stays, one reference left");
        EXPECT(st.release(refs[0].key) && st.find(refs[0].key) == nullptr, "the last lets go: it is freed");
        EXPECT(st.size() == 2 && st.bytes() == refs[1].bytes + refs[2].bytes, "two blocks left (%zu)", st.size());
        EXPECT(!st.release(refs[0].key), "releasing a block the ring does not hold");
        EXPECT(st.retain(refs[1].key) && st.retain(refs[1].key) && st.find(refs[1].key)->refs == 3,
               "three points on one block");
        EXPECT(st.release(refs[1].key) && st.release(refs[1].key) && st.find(refs[1].key) != nullptr &&
                   st.find(refs[1].key)->refs == 1,
               "two let go, one reference left");
    }
    {
        // a restore assembles exactly the bytes one unshared point would hold, byte for byte
        Store st(geo);
        const uint32_t nt = 2 * B + 777;
        std::mt19937_64 rng(0x5eed);
        std::vector<std::vector<uint8_t>> lat(geo.n_layers);
        std::vector<std::vector<uint16_t>> kpe(geo.n_layers);
        for (uint32_t i = 0; i < geo.n_layers; ++i) {
            lat[i].resize((size_t) nt * geo.lat_row_bytes);
            kpe[i].resize((size_t) nt * (geo.kpe_row_bytes / 2));
            for (auto& v : lat[i]) v = (uint8_t) rng();
            for (auto& v : kpe[i]) v = (uint16_t) rng();
        }
        std::vector<int> toks(nt);
        for (uint32_t i = 0; i < nt; ++i) toks[i] = (int) (i % 4093) + 1;
        // (what Model::copy_mla_rows does: the rows [t0, t1) of every MLA layer into the block's buffers)
        auto fill = [&](Store& s, const std::vector<BlockRef>& refs) {
            const auto spans = Store::spans(nt);
            for (size_t i = 0; i < refs.size(); ++i) {
                if (s.find(refs[i].key) != nullptr) {
                    s.retain(refs[i].key);
                    continue;
                }
                ling::snap::Block* b = s.add(refs[i].key, spans[i].first, spans[i].second);
                EXPECT(b != nullptr, "the block is added");
                if (b == nullptr) continue;
                for (uint32_t li = 0; li < geo.n_layers; ++li) {
                    std::memcpy(b->lat[li].data(), lat[li].data() + (size_t) b->t0 * geo.lat_row_bytes,
                                b->lat[li].size());
                    std::memcpy(b->kpe[li].data(), kpe[li].data() + (size_t) b->t0 * (geo.kpe_row_bytes / 2),
                                b->kpe[li].size() * sizeof(uint16_t));
                }
            }
        };
        const auto refs = st.refs_for(toks, no_pics, 0, true);
        fill(st, refs);
        std::vector<std::vector<uint8_t>> alat;
        std::vector<std::vector<uint16_t>> akpe;
        std::string err;
        EXPECT(st.assemble(refs, nt, alat, akpe, err), "assemble: %s", err.c_str());
        EXPECT(alat.size() == lat.size() && akpe.size() == kpe.size(), "every MLA layer comes back");
        EXPECT(alat == lat, "the assembled latent rows are the point's rows, byte for byte");
        EXPECT(akpe == kpe, "the assembled rotary rows are the point's rows, byte for byte");
        // (a second point of the same prefix over the same blocks: retained, not copied again)
        Store st2(geo);
        st2 = st;
        const uint64_t before = st2.bytes();
        st2.retain(refs[0].key);
        EXPECT(st2.bytes() == before && st2.find(refs[0].key)->refs == 2,
               "a shared block costs no second copy");
        // (a block the ring does not hold: no assembly)
        Store empty(geo);
        alat.clear();
        akpe.clear();
        EXPECT(!empty.assemble(refs, nt, alat, akpe, err), "assemble refuses a block it does not hold");
        EXPECT(!err.empty(), "and says why: %s", err.c_str());
        // (the list must cover the point in order: one block less, no assembly)
        std::vector<BlockRef> shortrefs(refs.begin(), refs.end() - 1);
        EXPECT(!st.assemble(shortrefs, nt, alat, akpe, err), "a list that stops short is refused");
    }
    {
        // the order: covered marks first, then oldest; the shared point of a prefix and the longest live prefix last
        constexpr uint64_t kTok = 4704;        // (what a token's MLA rows cost with 7 layers, q8: 512+32 + 128 B)
        std::deque<std::vector<int>> own;      // (a deque: Point::toks points into these and stays valid)
        auto toks_of = [&](size_t n, int salt) -> const std::vector<int>* {
            std::vector<int> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = (int) ((i * 7 + (size_t) salt * 13) % 100000) + 1;
            own.push_back(std::move(v));
            return &own.back();
        };
        auto mk = [&](size_t n, int salt, Kind kind, uint64_t shared_key, uint64_t chain) {
            Point p;
            p.tokens = n;
            p.kind = kind;
            p.shared_key = shared_key;
            p.toks = toks_of(n, salt);
            p.bytes = 5900000;   // (the KDA state of a 150k point: 75 MiB over 13 points)
            const auto spans = Store::spans((uint32_t) n);
            for (size_t i = 0; i < spans.size(); ++i)
                p.blocks.push_back({(chain << 32) | (uint64_t) (i + 1),
                                    (uint64_t) (spans[i].second - spans[i].first) * kTok + ling::snap::kBlockOverhead});
            return p;
        };
        std::vector<Point> ring;
        ring.push_back(mk(8000, 1, Kind::kShared, 0x5151, 1));    // the system+tool prefix of the conversation
        ring.push_back(mk(16384, 1, Kind::kPeriodic, 0, 1));
        ring.push_back(mk(32768, 1, Kind::kPeriodic, 0, 1));
        ring.push_back(mk(200000, 1, Kind::kFinal, 0, 1));        // the conversation's live prompt
        ring.back().live_prefix = true;
        EXPECT(ling::snap::drop_order(ring) == std::vector<size_t>({1, 2, 0, 3}),
               "covered marks (1, 2) first, the shared point before the final one, both last");
        EXPECT(!ling::snap::covered_by_longer(ring, 3) && ling::snap::covered_by_longer(ring, 1),
               "the longest point covers the marks, nothing covers it");
        EXPECT((ling::snap::spared_set(ring) == std::vector<bool>({true, false, false, true})),
               "spared: the shared point and the longest live prefix");
        // a vision call of its own (another chain): with a budget one point short, the covered marks make way
        Point vision = mk(6000, 2, Kind::kFinal, 0, 2);
        const uint64_t before = ling::snap::unique_bytes(ring, &vision);
        ling::snap::Plan plan = ling::snap::plan_push_dedup(ring, vision, ling::snap::Limits{before - 1, 24});
        EXPECT(plan.drop == std::vector<size_t>({1}), "one over: the oldest covered mark (%zu)", plan.drop.size());
        plan = ling::snap::plan_push_dedup(ring, vision, ling::snap::Limits{before - 5900000 - 1, 24});
        EXPECT(plan.drop == std::vector<size_t>({1, 2}), "two over: both covered marks make way (%zu dropped)",
               plan.drop.size());
        // and with a cap nothing else fits under, even the spared points make way - the shared point before the final one
        EXPECT(ling::snap::drop_order(ring) == std::vector<size_t>({1, 2, 0, 3}), "the order holds for the tight cap too");
        plan = ling::snap::plan_push_dedup(ring, vision, ling::snap::Limits{before / 3, 24});
        EXPECT(plan.drop.size() == 4, "all make way but the new point (%zu)", plan.drop.size());
        // the arriving point covers the conversation's marks itself: they go before an older point of another chain
        std::vector<Point> ring2;
        ring2.push_back(mk(8000, 1, Kind::kShared, 0x5151, 1));
        ring2.push_back(mk(6000, 2, Kind::kFinal, 0, 2));    // (older, but no longer point of its chain)
        ring2.push_back(mk(16384, 1, Kind::kPeriodic, 0, 1));
        ring2.push_back(mk(32768, 1, Kind::kPeriodic, 0, 1));
        Point longer = mk(200000, 1, Kind::kFinal, 0, 1);
        const uint64_t before2 = ling::snap::unique_bytes(ring2, &longer);
        plan = ling::snap::plan_push_dedup(ring2, longer, ling::snap::Limits{before2 - 1, 24});
        EXPECT(plan.drop == std::vector<size_t>({2}), "one over: the covered mark, not the older scout (%zu)",
               plan.drop.size());
        plan = ling::snap::plan_push_dedup(ring2, longer, ling::snap::Limits{before2 - 5900000 - 1, 24});
        EXPECT(plan.drop == std::vector<size_t>({2, 3}), "two over: both covered marks (%zu)", plan.drop.size());
    }
    {
        // the rebuild: the vision call and the 85k summary of a compaction push the ring over; the shared point of the
        // conversation stays, so the rebuild (the same system+tools prefix, then the new messages) restores from it
        constexpr uint64_t kTok = 4704;
        std::deque<std::vector<int>> own;
        auto toks_of = [&](size_t n, int salt) -> const std::vector<int>* {
            std::vector<int> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = (int) ((i * 11 + (size_t) salt * 17) % 200000) + 1;
            own.push_back(std::move(v));
            return &own.back();
        };
        auto mk = [&](size_t n, int salt, Kind kind, uint64_t shared_key, uint64_t chain) {
            Point p;
            p.tokens = n;
            p.kind = kind;
            p.shared_key = shared_key;
            p.toks = toks_of(n, salt);
            p.bytes = 5900000;   // (the KDA state of a 150k point: 75 MiB over 13 points)
            const auto spans = Store::spans((uint32_t) n);
            for (size_t i = 0; i < spans.size(); ++i)
                p.blocks.push_back({(chain << 32) | (uint64_t) (i + 1),
                                    (uint64_t) (spans[i].second - spans[i].first) * kTok + ling::snap::kBlockOverhead});
            return p;
        };
        std::vector<Point> ring;
        auto push = [&](const Point& p, uint64_t cap) {
            const ling::snap::Plan plan = ling::snap::plan_push_dedup(ring, p, ling::snap::Limits{cap, 24});
            EXPECT(!plan.refuse_incoming, "the point of %llu tokens fits (%llu MiB cap)", (unsigned long long) p.tokens,
                   (unsigned long long) (cap >> 20));
            for (auto it = plan.drop.rbegin(); it != plan.drop.rend(); ++it) ring.erase(ring.begin() + (ptrdiff_t) *it);
            ring.push_back(p);
            EXPECT(ling::snap::unique_bytes(ring) <= cap, "the ring stays under the cap (%llu of %llu B)",
                   (unsigned long long) ling::snap::unique_bytes(ring), (unsigned long long) cap);
        };
        // (first pass under no bound: what the whole ring would hold; then a cap 50 MiB under it - room for some of the
        // marks but not all of them)
        uint64_t cap = 8ULL << 30;
        for (int pass = 0; pass < 2; ++pass) {
            ring.clear();
            push(mk(8000, 1, Kind::kShared, 0x5151, 1), cap);
            for (size_t nt = 16384; nt <= 200000; nt += 16384) push(mk(nt, 1, Kind::kPeriodic, 0, 1), cap);
            push(mk(200000, 1, Kind::kFinal, 0, 1), cap);
            push(mk(6000, 2, Kind::kFinal, 0, 2), cap);      // a picture request in between
            push(mk(85000, 3, Kind::kFinal, 0, 3), cap);     // the compaction's summary
            if (pass == 0) cap = ling::snap::unique_bytes(ring) - (50ULL << 20);
        }
        // (the conversation's shared point is still there, and its 200k point too)
        size_t shared_at = ring.size(), final_at = ring.size();
        for (size_t i = 0; i < ring.size(); ++i) {
            if (ring[i].kind == Kind::kShared && ring[i].shared_key == 0x5151) shared_at = i;
            if (ring[i].tokens == 200000) final_at = i;
        }
        EXPECT(shared_at < ring.size(), "the shared point of the conversation survived the scout and the summary");
        EXPECT(final_at < ring.size(), "so did the conversation's longest point");
        EXPECT(ring.size() < 17, "and the ring did not keep every mark (%zu points)", ring.size());
        // the rebuild: the same prefix, then the new messages - the shared point is the longest one a rebuild matches
        const std::vector<int> prefix(ring[shared_at].toks->begin(), ring[shared_at].toks->end());
        std::vector<int> rebuild = prefix;
        for (size_t i = 0; i < 40000; ++i) rebuild.push_back((int) (i % 999) + 1);
        size_t best = ring.size(), best_len = 0;
        for (size_t i = 0; i < ring.size(); ++i) {
            const std::vector<int>& t = *ring[i].toks;
            if (t.size() >= rebuild.size() || t.size() <= best_len) continue;
            if (std::equal(t.begin(), t.end(), rebuild.begin())) {
                best = i;
                best_len = t.size();
            }
        }
        EXPECT(best < ring.size() && ring[best].kind == Kind::kShared && best_len == 8000,
               "the rebuild restores from the shared point (%zu tokens, kind %s)", best_len,
               best < ring.size() ? ling::snap::kind_name(ring[best].kind) : "none");
    }
    {
        // the budget, push after push: a 150k conversation in 16k steps under the 2 GiB default - and what dedup buys
        const ling::sys::RestoreExpect cfg = []() {
            ling::sys::RestoreExpect e;
            e.key.ctx = 262144;
            e.vocab = 155000;
            e.n_kda_layers = 35;
            e.n_mla_layers = 7;
            e.kda_state_bytes = 128 * 8 * 8 * sizeof(float);
            e.kda_conv_bytes = 3 * (16 * 128) * 3 * sizeof(float);
            e.mla_lat_row_bytes = 512 + 32;
            e.mla_kpe_row_bytes = 64 * sizeof(uint16_t);
            return e;
        }();
        const uint64_t cap = 2048ULL << 20;
        std::deque<std::vector<int>> own;
        auto toks_of = [&](size_t n) -> const std::vector<int>* {
            std::vector<int> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = (int) (i % 100000) + 1;
            own.push_back(std::move(v));
            return &own.back();
        };
        Store st(ling::snap::MlaGeom{cfg.n_mla_layers, cfg.mla_lat_row_bytes, cfg.mla_kpe_row_bytes});
        std::vector<Point> ring;        // (--restore-dedup)
        std::vector<Point> plain;       // (as before: every point its own rows)
        auto mk = [&](size_t n, Kind kind, uint64_t shared_key, uint64_t chain) {
            Point p;
            p.tokens = n;
            p.kind = kind;
            p.shared_key = shared_key;
            p.toks = toks_of(n);
            uint64_t full = 0, kda = 0;
            EXPECT(ling::sys::restore_snapshot_ram_estimate(cfg, n, 0, true, full), "the full estimate at %zu", n);
            EXPECT(ling::sys::restore_snapshot_ram_estimate(cfg, n, 0, false, kda), "the KDA-only estimate at %zu", n);
            p.bytes = kda;   // (a dedup point's own bytes: its KDA state, the tokens - its rows are the blocks)
            const auto spans = Store::spans((uint32_t) n);
            for (size_t i = 0; i < spans.size(); ++i)
                p.blocks.push_back({(chain << 32) | (uint64_t) (i + 1), st.span_bytes(spans[i].first, spans[i].second)});
            return std::make_pair(p, full);
        };
        uint64_t worst = 0, worst_plain = 0;
        for (size_t nt = 16384; nt <= 150000; nt += 16384) {
            const auto made = mk(nt, Kind::kPeriodic, 0, 1);
            const Point& p = made.first;
            Point q = p;
            q.blocks.clear();
            q.bytes = made.second;   // (without dedup: the rows as well)
            const ling::snap::Plan plan = ling::snap::plan_push_dedup(ring, p, ling::snap::Limits{cap, 24});
            EXPECT(!plan.refuse_incoming, "the point at %zu tokens fits", nt);
            for (auto it = plan.drop.rbegin(); it != plan.drop.rend(); ++it) ring.erase(ring.begin() + (ptrdiff_t) *it);
            ring.push_back(p);
            const ling::snap::Plan pplan = ling::snap::plan_push(plain, q, ling::snap::Limits{cap, 24});
            EXPECT(!pplan.refuse_incoming, "the same point without dedup fits");
            for (auto it = pplan.drop.rbegin(); it != pplan.drop.rend(); ++it) plain.erase(plain.begin() + (ptrdiff_t) *it);
            plain.push_back(q);
            const uint64_t u = ling::snap::unique_bytes(ring);
            worst = std::max(worst, u);
            EXPECT(u <= cap, "the ring stays under the cap at %zu tokens (%llu of %llu B)", nt, (unsigned long long) u,
                   (unsigned long long) cap);
            uint64_t psum = 0;
            for (const auto& a : plain) psum += a.bytes;
            worst_plain = std::max(worst_plain, psum);
            EXPECT(psum <= cap, "the ring without dedup stays under it too (%llu B)", (unsigned long long) psum);
        }
        EXPECT(ring.size() == 9, "dedup holds every point of the chain (%zu)", ring.size());
        EXPECT(plain.size() <= 3, "without it, three of ten (%zu)", plain.size());
        EXPECT(ling::snap::logical_bytes(ring) > 3 * ling::snap::unique_bytes(ring),
               "the same points would cost over three times as much unshared (%llu vs %llu B)",
               (unsigned long long) ling::snap::logical_bytes(ring), (unsigned long long) ling::snap::unique_bytes(ring));
        EXPECT(worst_plain > 3 * worst / 4, "the plain ring's budget was used (%llu B)", (unsigned long long) worst_plain);
        // (a point's own bytes are its KDA state: the rows live in the blocks)
        uint64_t kda_only = 0;
        EXPECT(ling::sys::restore_snapshot_ram_estimate(cfg, 150000, 0, false, kda_only), "the KDA-only estimate");
        ling::sys::RestoreSnapshotData sp;
        sp.tokens.assign(150000, 7);
        sp.states.assign(cfg.n_kda_layers, std::vector<float>(cfg.kda_state_bytes / sizeof(float)));
        sp.convs.assign(cfg.n_kda_layers, std::vector<float>(cfg.kda_conv_bytes / sizeof(float)));
        EXPECT(ling::sys::restore_snapshot_ram_bytes(sp) == kda_only,
               "a dedup point's own bytes are the KDA state (%llu vs %llu B)",
               (unsigned long long) ling::sys::restore_snapshot_ram_bytes(sp), (unsigned long long) kda_only);
        std::string reason;
        EXPECT(ling::sys::validate_snapshot_kda(sp, cfg, reason),
               "and it validates as a point of the ring: %s", reason.c_str());
        EXPECT(!ling::sys::validate_snapshot_against_expect(sp, cfg, reason),
               "while the full check wants the rows it no longer carries");
    }
    std::printf("PASS test_restore_dedup_blocks_and_eviction (one copy per block, the bytes back, covered marks first)\n");
}

// --profile-accumulate / the LNGP save (ling_sys.hpp): the bytes on disk as before, no temporary left behind, a short
// run never changes a layer's ranking, the weight follows the half-life, rows of one side kept, no u32 overflow
static void test_profile_accumulate() {
    namespace fs = std::filesystem;
    using ling::sys::ExpertProfile;
    const fs::path dir = fs::temp_directory_path() / ("ling_prof_acc_" + std::to_string((long) ::getpid()));
    fs::create_directories(dir);
    const int NE = 16, NMAIN = 3, NUSED = 4;
    auto mk = [&](uint32_t rows, uint32_t seed, uint32_t scale) {
        ExpertProfile p;
        p.n_moe_layers = rows;
        p.n_expert = NE;
        p.counts.resize((size_t) rows * NE);
        std::mt19937 rng(seed);
        for (auto& c : p.counts) c = (uint32_t) (rng() % 1000u) * scale;
        return p;
    };
    // bytes: LNGP, v1, rows, experts, counts - exactly the old std::ofstream writer's layout
    {
        const ExpertProfile p = mk(NMAIN + 1, 7, 3);
        const std::string path = (dir / "p.bin").string();
        std::string err;
        EXPECT(p.save(path, err), "save: %s", err.c_str());
        std::ifstream f(path, std::ios::binary);
        std::vector<char> got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<char> want;
        const char magic[4] = {'L', 'N', 'G', 'P'};
        const uint32_t hdr[3] = {1u, p.n_moe_layers, p.n_expert};
        want.insert(want.end(), magic, magic + 4);
        want.insert(want.end(), (const char*) hdr, (const char*) hdr + 12);
        want.insert(want.end(), (const char*) p.counts.data(), (const char*) p.counts.data() + p.counts.size() * 4);
        EXPECT(got == want, "LNGP bytes differ from the v1 layout (%zu vs %zu bytes)", got.size(), want.size());
        int n_files = 0;
        for (const auto& de : fs::directory_iterator(dir)) { (void) de; ++n_files; }
        EXPECT(n_files == 1, "a temporary file was left next to the profile (%d files)", n_files);
        ExpertProfile q;
        EXPECT(q.load(path, NMAIN, NE, err) && q.counts == p.counts, "load after save: %s", err.c_str());
        // overwrite keeps it whole
        const ExpertProfile p2 = mk(NMAIN, 8, 1);
        EXPECT(p2.save(path, err) && q.load(path, NMAIN, NE, err) && q.counts == p2.counts, "overwrite: %s", err.c_str());
    }
    // no base: the merge is the run itself (what a first --profile-accumulate run writes)
    {
        const ExpertProfile run = mk(NMAIN + 1, 11, 1);
        ExpertProfile out;
        ling::sys::ProfileMerge info;
        std::string err;
        EXPECT(ling::sys::merge_profile(ExpertProfile{}, run, 1e6, NMAIN, NUSED, out, info, err), "merge: %s", err.c_str());
        EXPECT(out.counts == run.counts && out.n_moe_layers == run.n_moe_layers, "no base: out != run");
    }
    // run tokens and the half-life: a run of exactly half_life tokens gives the base weight 0.5
    {
        ExpertProfile run;
        run.n_moe_layers = NMAIN;
        run.n_expert = NE;
        run.counts.assign((size_t) NMAIN * NE, 0);
        for (int r = 0; r < NMAIN; ++r) run.counts[(size_t) r * NE + (size_t) r] = 4000;   // 4000 / 4 = 1000 tokens
        EXPECT(std::fabs(ling::sys::profile_run_tokens(run, NMAIN, NUSED) - 1000.0) < 1e-9, "run tokens");
        const ExpertProfile base = mk(NMAIN, 12, 2);
        ExpertProfile out;
        ling::sys::ProfileMerge info;
        std::string err;
        EXPECT(ling::sys::merge_profile(base, run, 1000.0, NMAIN, NUSED, out, info, err), "merge: %s", err.c_str());
        EXPECT(std::fabs(info.base_weight - 0.5) < 1e-12, "weight %.6f != 0.5", info.base_weight);
        for (size_t i = 0; i < out.counts.size(); ++i) {
            const double w = std::llround(0.5 * base.counts[i] + run.counts[i]);
            EXPECT((double) out.counts[i] == w, "merged count %zu", i);
        }
        ExpertProfile zero = run;
        std::fill(zero.counts.begin(), zero.counts.end(), 0u);
        EXPECT(ling::sys::profile_run_tokens(zero, NMAIN, NUSED) == 0.0, "zero run has tokens");
    }
    // restarts that route little never change any layer's ranking (and so the placement), even many in a row
    {
        const ExpertProfile base0 = mk(NMAIN + 1, 21, 50);
        ExpertProfile cur = base0;
        for (int k = 0; k < 50; ++k) {
            ExpertProfile run;
            run.n_moe_layers = NMAIN + 1;
            run.n_expert = NE;
            run.counts.assign((size_t) (NMAIN + 1) * NE, 0);
            for (int r = 0; r <= NMAIN; ++r)   // 1 token: the n_used weakest experts of every layer
                for (int u = 0; u < NUSED; ++u) run.counts[(size_t) r * NE + (size_t) ((k + u) % NE)] += 1;
            ExpertProfile out;
            ling::sys::ProfileMerge info;
            std::string err;
            EXPECT(ling::sys::merge_profile(cur, run, 300000.0, NMAIN, NUSED, out, info, err), "merge: %s", err.c_str());
            cur = out;
        }
        for (int r = 0; r <= NMAIN; ++r) {
            std::vector<int> h_slot, h_owner, ra, rb;
            std::vector<float> h_score;
            ling::sys::plan_expert_slots(NE, NE / 2, base0.layer_counts(r), h_slot, h_owner, h_score, ra);
            ling::sys::plan_expert_slots(NE, NE / 2, cur.layer_counts(r), h_slot, h_owner, h_score, rb);
            EXPECT(std::vector<int>(ra.begin(), ra.begin() + NE / 2) == std::vector<int>(rb.begin(), rb.begin() + NE / 2),
                   "short restarts changed layer %d's VRAM set", r);
        }
    }
    // rows of one side are kept: a base with an MTP row merged with a run without MTP (and the reverse)
    {
        const ExpertProfile base = mk(NMAIN + 1, 31, 1), run = mk(NMAIN, 32, 1);
        ExpertProfile out;
        ling::sys::ProfileMerge info;
        std::string err;
        EXPECT(ling::sys::merge_profile(base, run, 1e9, NMAIN, NUSED, out, info, err), "merge: %s", err.c_str());
        EXPECT(out.n_moe_layers == (uint32_t) NMAIN + 1, "MTP row of the base dropped");
        ExpertProfile out2;
        EXPECT(ling::sys::merge_profile(run, base, 1e9, NMAIN, NUSED, out2, info, err) &&
                   out2.n_moe_layers == (uint32_t) NMAIN + 1, "MTP row of the run dropped");
        ExpertProfile other = mk(NMAIN, 33, 1);
        other.n_expert = NE / 2;
        other.counts.resize((size_t) NMAIN * (NE / 2));
        EXPECT(!ling::sys::merge_profile(other, run, 1e9, NMAIN, NUSED, out, info, err), "expert mismatch accepted");
    }
    // overflow: counts near 2^32 are scaled to <= 2^31, ranks kept
    {
        ExpertProfile base = mk(NMAIN, 41, 1), run = mk(NMAIN, 42, 1);
        for (size_t i = 0; i < base.counts.size(); ++i) base.counts[i] = 4000000000u - (uint32_t) (i * 1000003u % 3999999u);
        ExpertProfile out;
        ling::sys::ProfileMerge info;
        std::string err;
        EXPECT(ling::sys::merge_profile(base, run, 1e12, NMAIN, NUSED, out, info, err), "merge: %s", err.c_str());
        EXPECT(info.scaled < 1.0, "no scale on overflow");
        uint32_t mx = 0;
        for (uint32_t c : out.counts) mx = std::max(mx, c);
        EXPECT(mx <= 2147483648u, "overflow: max %u", mx);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("PASS test_profile_accumulate\n");
}

int main() {
    test_profile_accumulate();
    test_expert_slot_order_regression();
    test_ram_snapshot_restore_decision();
    test_restore_validation_and_model_keys();
    test_restore_dir_cap_eviction();
    test_restore_ram_budget_and_eviction();
    test_restore_dedup_blocks_and_eviction();
    test_restore_dedup_exact_lineage();
    test_ram_budget_cgroup();
    test_split_gguf_fingerprint();
    test_gguf_fingerprint_depth();
    test_dense_to_q8_0();
    test_moe_tiles_bound_rows();
    test_drafting_values();
    test_promote_async_switch();
    test_kv_reuse_plan();
    test_prefill_host_memory();
    test_mtp_pair_coverage_over_a_request();
    test_mla_dec_split_plan();
    test_mla_pf_flash_emulation();
    test_mla_pf3_plan();
    test_numa_helpers();
    test_direct_reader();
    test_os_layer();
    test_onepass_cut_plan();
    test_spec_helpers();
    test_cache_policy();
    test_prof_aggregator();
    test_prof_trace_roundtrip();
    test_pf_prestream_pick();
    test_pf_pool_after_kv_reuse();
    test_pf_stage_order();
    test_pf_hybrid_split();
    test_sparse_fetch_planner();
    test_sparse_fetch_select();
    test_sparse_fetch_protocol_threads();
    if (g_fail != 0) {
        std::fprintf(stderr, "ling_unit_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ling_unit_test PASSED\n");
    return 0;
}
