#include "ling_vram_plan.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    using namespace ling::vram_plan;
    int failures = 0;
    auto check = [&](bool ok, const char* label) {
        if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); ++failures; }
    };
    std::vector<Entry> entries_ = {{"weights", 200, always}, {"decode", 40, decode},
                                   {"prefill", 60, prefill, true}, {"vision", 50, vision, true}};
    auto d = balance(1000, 100, entries_, decode);
    check(d.fits && d.allocated == 340 && d.free == 660 && d.loaned == 0, "decode sum");
    auto p = balance(1000, 100, entries_, prefill);
    check(p.fits && p.allocated == 300 && p.free == 700 && p.loaned == 60, "prefill loan");
    check(balance(1000, 100, entries_, vision).fits, "vision loan");
    auto overlap = balance(1000, 100, entries_, prefill | vision);
    check(!overlap.fits && overlap.loaned == 110, "concurrent loans cannot overlap");
    entries_.push_back({"vision temporary", 701, vision});
    check(!balance(1000, 100, entries_, vision).fits, "physical overcommit");
    bool overflow = false;
    try { (void) balance(1000, 100, {{"overflow", std::numeric_limits<size_t>::max(), always}}, decode); }
    catch (const std::overflow_error&) { overflow = true; }
    check(overflow, "overflow rejected");

    // carve: 256-aligned offsets in order, a size 0 gets no room
    {
        const Carve c = carve({100, 0, 256, 1});
        check(c.off.size() == 4 && c.off[0] == 0 && c.off[1] == npos && c.off[2] == 256 && c.off[3] == 512 &&
                  c.total == 768, "carve offsets");
        check(carve({}).total == 0, "carve empty");
        bool of = false;
        try { (void) carve({std::numeric_limits<size_t>::max() - 10}); } catch (const std::overflow_error&) { of = true; }
        check(of, "carve overflow");
    }
    // tail: the scratch loan at the end, the macro block below it, neither past the pool
    {
        const Tail t = tail(1000, 300, 200);
        check(t.ok && t.cut == 500 && t.macro_off == 500 && t.lend_off == 800, "tail layout");
        check(t.macro_off + 300 <= t.lend_off, "macro and loan do not overlap");
        check(!tail(1000, 900, 200).ok, "tail larger than the pool");
        check(tail(1000, 0, 0).ok && tail(1000, 0, 0).cut == 1000, "empty tail");
        check(reaches(400, 200, 500) && !reaches(0, 500, 500) && !reaches(900, 0, 500), "layer reaches the cut");
        // the restore rewrites from the slot holding the cut on (blob 100, layer at 300, cut 550 -> slot 2 = 500..600)
        check(first_lent_slot(300, 100, 550) == 2 && first_lent_slot(300, 100, 500) == 2, "first lent slot");
        check(first_lent_slot(600, 100, 550) == 0 && first_lent_slot(0, 0, 10) == 0, "layer above the cut");
    }
    // lend only for a partly resident pool at least 4x the loan
    {
        check(lend_ok(4000.0, 10000, 1000), "lend ok");
        check(!lend_ok(3999.0, 10000, 1000), "pool too small for the loan");
        check(!lend_ok(10000.0, 10000, 1000), "every expert fits: no lend");
        check(!lend_ok(5000.0, 10000, 0), "nothing to lend");
        check(sparse_tail_keep(1280, 600) == 1880, "host-sparse tail keeps the loan in RAM");
        // the exception guard: armed for the macro block's borrow alone too, not only for the scratch loan
        check(loan_open(4096, false) && loan_open(0, true) && loan_open(4096, true) && !loan_open(0, false),
              "guard armed for every tail loan");
    }
    // headroom: defaults are today's plan; a slack keeps the draft block's pool and gives the rest to the trunk
    {
        const double dense = 0.35 * kGiB;
        const Headroom def = headroom(true, false, dense, -1);
        check(def.trunk == 1.25 * kGiB && def.last == 0.75 * kGiB, "default with draft block");
        check(headroom(false, false, 0.0, -1).trunk == 1.25 * kGiB, "default without draft block");
        check(headroom(true, true, dense, -1).trunk == dense + 0.25 * kGiB, "default --mtp-ram");
        const Headroom s = headroom(true, false, dense, 128);
        check(s.last == 128.0 * kMiB, "slack after the last pool");
        // the block's pool: what the trunk leaves minus its dense side minus its own reserve - unchanged
        const double block_def = def.trunk - dense - def.last, block_s = s.trunk - dense - s.last;
        check(std::fabs(block_def - block_s) < 1.0, "draft block pool keeps its size");
        check(def.trunk - s.trunk == 0.75 * kGiB - 128.0 * kMiB, "the trunk gets the difference");
        // a draft block whose dense side + KV exceeds the 0.5 GiB: the trunk keeps it all, the slack stays above it
        const double big = 0.6 * kGiB;
        const Headroom sb = headroom(true, false, big, 128);
        check(sb.trunk == big + 128.0 * kMiB && sb.last == 128.0 * kMiB, "large dense side: trunk keeps dense + slack");
        check(sb.trunk - big - sb.last >= 0.0, "large dense side: the block's dense tensors fit");
        check(headroom(true, true, dense, 64).trunk == dense + 64.0 * kMiB, "--mtp-ram slack");
        check(headroom(false, false, 0.0, 0).trunk == 0.0, "slack 0");
        check(slots_for(1.5 * kGiB, 2u << 20) == 768 && slots_for(-1.0, 4) == 0 && slots_for(1.0, 0) == 0, "slots");
    }
    // the ledger: the scratch on loan leaves the decode its room; a picture and a prompt never at once
    {
        const size_t MiB = 1u << 20;
        std::vector<Row> rows = {{"dichte Gewichte + KV", 4600 * MiB, Life::permanent},
                                 {"Fensterpuffer", 120 * MiB, Life::decode},
                                 {"Prefill-Scratch klein", 2 * MiB, Life::prefill},
                                 {"Prefill-Scratch + MTP-Nachlauf", 700 * MiB, Life::prefill_loan},
                                 {"Makroblock (bis zu)", 500 * MiB, Life::prefill_loan},
                                 {"Bildraum", 681 * MiB, Life::vision_loan},
                                 {"mrope", 3 * MiB, Life::dynamic}};
        const size_t cap = 24000 * MiB, pool = 18000 * MiB;
        const std::vector<Entry> es = entries(rows);
        const Balance bd = balance(cap, pool, es, decode), bp = balance(cap, pool, es, prefill),
                      bv = balance(cap, pool, es, vision);
        check(bd.free == cap - pool - 4722 * MiB && bd.loaned == 0, "ledger decode");
        check(bp.loaned == 1200 * MiB && bp.free == bd.free - 3 * MiB && bp.fits, "ledger prefill");
        check(bv.loaned == 681 * MiB && bv.fits, "ledger vision");
        const std::vector<std::string> t = table(rows, cap, pool, bd.free);
        check(t.size() == rows.size() + 4, "table lines");
        check(t.back().find("Bild und Prefill zugleich: passt") != std::string::npos, "table balance line");
        // a pool smaller than both loans: concurrent use is reported, never silently assumed
        const std::vector<std::string> t2 = table(rows, cap, 1000 * MiB, 0);
        check(t2.back().find("UEBERBUCHT") != std::string::npos, "table: prefill loan larger than the pool");
    }
    if (failures == 0) std::printf("ling_vram_plan_test: all passed\n");
    return failures != 0;
}
