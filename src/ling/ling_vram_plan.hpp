#pragma once

// CPU-only VRAM accounting for maya-ling (part W): the device ledger (--vram-ledger), the prompt's scratch lent from
// the expert pool's tail (--pf-scratch-borrow) and the planner reserve that stays free in the decode
// (--decode-slack-mib).  No CUDA here: the model feeds it sizes, the unit test checks the sums and the overlaps.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ling::vram_plan {

constexpr double kMiB = 1048576.0;
constexpr double kGiB = 1073741824.0;

enum Phase : unsigned { decode = 1, prefill = 2, vision = 4, always = 7 };

struct Entry {
    std::string name;
    size_t bytes;
    unsigned phases;
    // A loan occupies part of the pool, rather than a second device allocation.
    bool pool_loan = false;
};

struct Balance {
    size_t allocated = 0; // physical device bytes, including the pool once
    size_t loaned = 0;    // simultaneously occupied pool bytes
    size_t free = 0;
    bool fits = false;
};

inline size_t checked_add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("VRAM ledger overflow");
    return a + b;
}

inline size_t align256(size_t b) { return checked_add(b, 255u) & ~(size_t) 255u; }

// active is a set of simultaneous phases, e.g. prefill | vision. A loan can
// share storage with the pool, but never with another simultaneously live loan.
inline Balance balance(size_t capacity, size_t pool, const std::vector<Entry>& entries, unsigned active) {
    Balance result;
    result.allocated = pool;
    for (const Entry& e : entries) {
        if (!(e.phases & active)) continue;
        if (e.pool_loan) result.loaned = checked_add(result.loaned, e.bytes);
        else result.allocated = checked_add(result.allocated, e.bytes);
    }
    result.fits = result.loaned <= pool && result.allocated <= capacity;
    result.free = result.allocated <= capacity ? capacity - result.allocated : 0;
    return result;
}

// ---- One region carved into buffers, each 256-byte aligned, in the given order (a size 0 gets no room) ----
constexpr size_t npos = std::numeric_limits<size_t>::max();
struct Carve {
    std::vector<size_t> off;   // per buffer; npos for a size 0
    size_t total = 0;
};

inline Carve carve(const std::vector<size_t>& sizes) {
    Carve c;
    c.off.reserve(sizes.size());
    for (size_t s : sizes) {
        if (s == 0) {
            c.off.push_back(npos);
            continue;
        }
        c.off.push_back(c.total);
        c.total = checked_add(c.total, align256(s));
    }
    return c;
}

// ---- The pool's tail: the prompt's scratch loan at the very end, the macro block's buffers right below it ----
struct Tail {
    size_t cut = 0;        // first borrowed byte (a layer whose residents reach past it lends them)
    size_t macro_off = 0;  // the macro block's buffers [macro_off, lend_off)
    size_t lend_off = 0;   // the scratch loan [lend_off, pool)
    bool ok = false;
};

inline Tail tail(size_t pool, size_t macro, size_t lend) {
    Tail t;
    const size_t need = checked_add(macro, lend);
    if (need > pool) return t;
    t.cut = pool - need;
    t.macro_off = t.cut;
    t.lend_off = pool - lend;
    t.ok = true;
    return t;
}

// A layer's residents [off, off + bytes) of the pool: does a loan from cut on reach them?
inline bool reaches(size_t off, size_t bytes, size_t cut) { return bytes > 0 && off + bytes > cut; }

// The first of a layer's slots (blob bytes each, from off) that a loan from cut on overwrites - the slot holding byte
// cut, as vlend counts it; 0 when the whole layer lies above the cut.
inline size_t first_lent_slot(size_t off, size_t blob, size_t cut) {
    if (off >= cut || blob == 0) return 0;
    return (cut - off) / blob;
}

// Lend the scratch at all?  Only while the pool cannot hold every expert of its layers (then no layer is fully
// resident, so every borrowed layer has its experts in RAM or on the SSD to come back from), and only for a pool at
// least four times the loan (the macro block's own rule for its borrow).
inline bool lend_ok(double budget, size_t all_experts, size_t lend) {
    return lend > 0 && budget < (double) all_experts && budget >= 4.0 * (double) lend;
}

// Is a prompt's tail loan open, so that an exception before its restore must put the borrowed layers back?  The macro
// block's borrow alone counts as much as the scratch loan.
inline bool loan_open(size_t macro, bool lend) { return macro > 0 || lend; }

// --host-sparse keeps the pool's tail whole in RAM (the macro block and a picture borrow it): the loan on top.
inline size_t sparse_tail_keep(size_t base, size_t lend) { return checked_add(base, lend); }

// ---- The planner reserves: the trunk's pool plan, and the draft block's own pool plan after it ----
struct Headroom {
    double trunk = 0.0;   // left free by the trunk's pool plan
    double last = 0.0;    // left free by the draft block's pool plan (a draft block with VRAM experts only)
};

// slack_mib < 0: today's plan (1.25 GiB after the trunk's pool, 0.75 GiB after the draft block's pool; --mtp-ram: the
// block's dense side + KV and 0.25 GiB).  slack_mib >= 0: the last planner leaves slack_mib free; with a draft block
// in VRAM the trunk's reserve shrinks by the same amount, so the block's own pool keeps its size and the difference
// becomes trunk slots (a dense side + KV above 0.5 GiB: the trunk keeps that much plus slack_mib).
inline Headroom headroom(bool mtp_block, bool mtp_ram, double mtp_dense_kv, int slack_mib) {
    Headroom h;
    if (slack_mib < 0) {
        h.trunk = (mtp_block && mtp_ram) ? mtp_dense_kv + 0.25 * kGiB : 1.25 * kGiB;
        h.last = (mtp_block && !mtp_ram) ? 0.75 * kGiB : 0.0;
        return h;
    }
    const double s = (double) slack_mib * kMiB;
    if (!mtp_block) {
        h.trunk = s;
    } else if (mtp_ram) {
        h.trunk = mtp_dense_kv + s;
    } else {
        // (the 0.5 GiB the trunk's default reserve keeps above the block's: its dense side + KV and its pool - a
        //  block whose dense side + KV alone is larger keeps that instead, so its dense tensors still fit above s)
        h.trunk = std::max(1.25 * kGiB - 0.75 * kGiB, mtp_dense_kv) + s;
        h.last = s;
    }
    return h;
}

inline size_t slots_for(double bytes, size_t blob) {
    if (blob == 0 || bytes <= 0.0) return 0;
    return (size_t) (bytes / (double) blob);
}

// ---- The ledger (--vram-ledger): one table at the start ----
enum class Life { permanent, decode, prefill, prefill_loan, vision_loan, dynamic };

inline const char* life_name(Life l) {
    switch (l) {
        case Life::permanent: return "dauerhaft";
        case Life::decode: return "dauerhaft (Decode)";
        case Life::prefill: return "dauerhaft (Prefill)";
        case Life::prefill_loan: return "Prefill, Leihe Pool-Ende";
        case Life::vision_loan: return "Bild, Leihe Pool-Ende";
        case Life::dynamic: return "Prefill, aus freiem Rest";
    }
    return "?";
}

struct Row {
    std::string name;
    size_t bytes;
    Life life;
};

// Physical rows (dauerhaft / Decode / Prefill) are device allocations; the loans live inside the pool; the dynamic
// rows are what a prompt allocates from the free rest (an estimate; kv_reuse and the prestream pool take what is left).
inline std::vector<Entry> entries(const std::vector<Row>& rows) {
    std::vector<Entry> out;
    for (const Row& r : rows) {
        switch (r.life) {
            case Life::permanent:
            case Life::decode:
            case Life::prefill: out.push_back({r.name, r.bytes, always, false}); break;
            case Life::prefill_loan: out.push_back({r.name, r.bytes, prefill, true}); break;
            case Life::vision_loan: out.push_back({r.name, r.bytes, vision, true}); break;
            case Life::dynamic: out.push_back({r.name, r.bytes, prefill, false}); break;
        }
    }
    return out;
}

inline std::string fmt_mib(size_t b) {
    char s[32];
    std::snprintf(s, sizeof s, "%9.1f", (double) b / kMiB);
    return s;
}

// The table's lines (the caller adds its prefix).  capacity: what the card offers this process (total minus
// --reserve-gb); pool: the trunk's expert pool; free_now: cudaMemGetInfo at the end of the start.
inline std::vector<std::string> table(const std::vector<Row>& rows, size_t capacity, size_t pool, size_t free_now) {
    std::vector<std::string> out;
    out.push_back("      MiB  Lebensdauer               Posten");
    for (const Row& r : rows) {
        char line[256];
        std::snprintf(line, sizeof line, "%s  %-25s %s", fmt_mib(r.bytes).c_str(), life_name(r.life), r.name.c_str());
        out.push_back(line);
    }
    {
        char line[256];
        std::snprintf(line, sizeof line, "%s  %-25s %s", fmt_mib(pool).c_str(), life_name(Life::permanent),
                      "Expertenpool (Trunk)");
        out.push_back(line);
    }
    const std::vector<Entry> es = entries(rows);
    const Balance d = balance(capacity, pool, es, decode);
    const Balance p = balance(capacity, pool, es, prefill);
    const Balance v = balance(capacity, pool, es, vision);
    const Balance pv = balance(capacity, pool, es, prefill | vision);
    char line[400];
    std::snprintf(line, sizeof line, "%s  frei nach Plan im Decode (Kapazitaet %.1f MiB); gemessen am Start %.1f MiB",
                  fmt_mib(d.free).c_str(), (double) capacity / kMiB, (double) free_now / kMiB);
    out.push_back(line);
    std::snprintf(line, sizeof line,
                  "Prefill: Leihe %.1f MiB des Pools, frei nach Plan %.1f MiB (%s); Bild: Leihe %.1f MiB (%s); "
                  "Bild und Prefill zugleich: %s",
                  (double) p.loaned / kMiB, (double) p.free / kMiB, p.fits ? "passt" : "UEBERBUCHT",
                  (double) v.loaned / kMiB, v.fits ? "passt" : "UEBERBUCHT",
                  pv.fits ? "passt" : "passt nicht (laufen nacheinander: das Bild leiht vor dem Prompt und gibt zurueck)");
    out.push_back(line);
    return out;
}

} // namespace ling::vram_plan
