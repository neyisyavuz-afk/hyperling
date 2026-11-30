// src/ling/ling_snapblocks.hpp - the restore ring's MLA rows as content-keyed blocks (--restore-dedup).
//
// A restore point's MLA rows are rows 0..pos of every MLA layer, and the points of one conversation are prefixes of the
// same prompt: row i is byte-identical in every point that covers it (4.9 KiB a token, so a 200k conversation's 13
// points held the same rows about 13 times - 7 GiB of near-duplicates).  With --restore-dedup a point holds only its
// KDA state, its tokens and a list of references to blocks of kBlockTokens tokens; a block is keyed by the hash of the
// token ids 0..its end (plus the pictures that start before its end, the rotary offset and the KV format), so saving
// copies only the blocks no point holds yet, and a block is freed when its last reference goes.
//
// Pure host code (no CUDA): the byte copies are the model's (Model::copy_mla_rows, Model::restore_kda_snapshot_blocks),
// everything here - the keys, the references, the assembly a disk save needs - is unit-tested without a GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace ling::snap {

/// The tokens one block covers: 4096 keeps a block of a 150k prompt at 4 MiB (7 MLA layers), a point's list short
/// (37 blocks at 150k), and the rows a block adds small against what the ring saves.
inline constexpr uint32_t kBlockTokens = 4096;

/// What a block costs on top of its rows: the Block, its two vectors and their entries.
inline constexpr uint64_t kBlockOverhead = 256;

/// The per-layer row sizes the blocks are cut with (RestoreExpect's mla_* fields).
struct MlaGeom {
    uint32_t n_layers = 0;        // MLA layers
    uint64_t lat_row_bytes = 0;   // bytes a token holds in one layer's latent rows
    uint64_t kpe_row_bytes = 0;   // bytes a token holds in one layer's rotary key rows (2 B an entry)
};

/// What a point's block list holds: the block's key and what it costs - so a plan can weigh the unique bytes without
/// the store (the ring's policy stays pure).
struct BlockRef {
    uint64_t key = 0;
    uint64_t bytes = 0;
};

/// One block: the rows [t0, t1) of every MLA layer, and how many points hold it.
struct Block {
    uint64_t key = 0;
    uint32_t t0 = 0, t1 = 0;
    uint32_t refs = 0;
    uint64_t bytes = 0;                       // its rows plus the block's own bookkeeping
    std::vector<std::vector<uint8_t>> lat;    // per MLA layer: (t1 - t0) * lat_row_bytes
    std::vector<std::vector<uint16_t>> kpe;   // per MLA layer: (t1 - t0) * kpe_row_bytes / 2
};

inline uint64_t fnv_mix(uint64_t h, const void* p, size_t n) {
    const auto* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

/// A block's identity from the hash of its token prefix: the pictures that start before its end (their encodings are
/// what its rows hold), the rotary offset (M-RoPE moves every row) and the KV format (q8 changes the row's layout).
inline uint64_t block_key_from(uint64_t prefix, const std::vector<std::pair<int64_t, uint64_t>>& pics, uint32_t t1,
                               int rope_delta, bool kv_q8) {
    uint64_t h = prefix;
    for (const auto& pr : pics) {
        if (pr.first < 0 || (uint64_t) pr.first >= (uint64_t) t1) continue;
        h = fnv_mix(h, &pr.first, sizeof pr.first);
        h = fnv_mix(h, &pr.second, sizeof pr.second);
    }
    const uint32_t end = t1;
    h = fnv_mix(h, &end, sizeof end);            // (the end, so a block never equals a longer prefix that may collide)
    const int32_t rd = rope_delta;
    h = fnv_mix(h, &rd, sizeof rd);
    const uint8_t q = kv_q8 ? 1 : 0;
    h = fnv_mix(h, &q, sizeof q);
    return h;
}

/// The hash of the token ids [0, t1).
inline uint64_t prefix_hash(const std::vector<int>& toks, uint32_t t1) {
    uint64_t h = 1469598103934665603ULL;
    const uint32_t n = std::min<uint32_t>(t1, (uint32_t) toks.size());
    for (uint32_t i = 0; i < n; ++i) h = (h ^ (uint64_t) (uint32_t) toks[i]) * 1099511628211ULL;
    return h;
}

/// One block's key, standalone (a point's shared prefix, a single block).
inline uint64_t block_key(const std::vector<int>& toks, const std::vector<std::pair<int64_t, uint64_t>>& pics,
                          int rope_delta, bool kv_q8, uint32_t t1) {
    return block_key_from(prefix_hash(toks, t1), pics, t1, rope_delta, kv_q8);
}

/// The ring's blocks: every distinct block once, with the points' references counted.  The keys are content hashes,
/// so a point that shares a prefix with another shares its blocks without a lookup by tokens.
class Store {
  public:
    Store() = default;
    explicit Store(const MlaGeom& g) : geom_(g) {}
    const MlaGeom& geom() const { return geom_; }
    bool on() const { return geom_.n_layers > 0 && (geom_.lat_row_bytes != 0 || geom_.kpe_row_bytes != 0); }

    /// The spans a point of `nt` tokens references: kBlockTokens each, then the rest as its own block (nothing when nt
    /// is a multiple of the block size).
    static std::vector<std::pair<uint32_t, uint32_t>> spans(uint32_t nt) {
        std::vector<std::pair<uint32_t, uint32_t>> out;
        for (uint32_t t0 = 0; t0 < nt; t0 += kBlockTokens) out.push_back({t0, std::min(nt, t0 + kBlockTokens)});
        return out;
    }

    /// What a span costs in RAM: its rows for every MLA layer, plus the block's bookkeeping.
    uint64_t span_bytes(uint32_t t0, uint32_t t1) const {
        const uint64_t n = t1 > t0 ? (uint64_t) (t1 - t0) : 0;
        return n * (uint64_t) geom_.n_layers * (geom_.lat_row_bytes + geom_.kpe_row_bytes) + kBlockOverhead;
    }

    /// The blocks a point of `toks` references (key and cost each), in token order.  The prefix is hashed in one pass,
    /// so a point of 200k tokens costs one walk over its ids, not one per block.
    std::vector<BlockRef> refs_for(const std::vector<int>& toks, const std::vector<std::pair<int64_t, uint64_t>>& pics,
                                   int rope_delta, bool kv_q8) const {
        std::vector<BlockRef> out;
        if (!on()) return out;
        uint64_t h = 1469598103934665603ULL;
        uint32_t done = 0;
        for (const auto& sp : spans((uint32_t) toks.size())) {
            for (uint32_t i = done; i < sp.second; ++i) h = (h ^ (uint64_t) (uint32_t) toks[i]) * 1099511628211ULL;
            done = sp.second;
            out.push_back({block_key_from(h, pics, sp.second, rope_delta, kv_q8), span_bytes(sp.first, sp.second)});
        }
        return out;
    }

    Block* find(uint64_t key) {
        for (Block& b : blocks_)
            if (b.key == key) return &b;
        return nullptr;
    }
    const Block* find(uint64_t key) const {
        for (const Block& b : blocks_)
            if (b.key == key) return &b;
        return nullptr;
    }

    /// Adds a block with its buffers allocated and its rows still to be filled (one point holds it: refs 1).  Nullptr
    /// if the ring holds that block already (a caller then only retains it).  The pointer stays valid across later
    /// adds and releases (a deque).
    Block* add(uint64_t key, uint32_t t0, uint32_t t1) {
        if (find(key) != nullptr || t1 <= t0) return nullptr;
        Block b;
        b.key = key;
        b.t0 = t0;
        b.t1 = t1;
        b.refs = 1;
        b.bytes = span_bytes(t0, t1);
        b.lat.resize(geom_.n_layers);
        b.kpe.resize(geom_.n_layers);
        const uint64_t n = t1 - t0;
        for (uint32_t i = 0; i < geom_.n_layers; ++i) {
            b.lat[i].resize((size_t) (n * geom_.lat_row_bytes));
            b.kpe[i].resize((size_t) (n * (geom_.kpe_row_bytes / sizeof(uint16_t))));
        }
        blocks_.push_back(std::move(b));
        return &blocks_.back();
    }

    /// One more point holds the block.  False: the ring does not hold it (a caller's key and store disagree).
    bool retain(uint64_t key) {
        Block* b = find(key);
        if (b == nullptr) return false;
        ++b->refs;
        return true;
    }

    /// One point lets the block go; the last reference frees its rows.  False: the ring does not hold it.
    bool release(uint64_t key) {
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            if (it->key != key) continue;
            if (it->refs > 0) --it->refs;
            if (it->refs == 0) blocks_.erase(it);
            return true;
        }
        return false;
    }

    size_t size() const { return blocks_.size(); }
    /// What the blocks hold now (unique bytes: every block once).
    uint64_t bytes() const {
        uint64_t n = 0;
        for (const Block& b : blocks_) n += b.bytes;
        return n;
    }
    /// The rows the references to `blocks` name, in token order, as one unshared snapshot holds them: per MLA layer
    /// nt * row bytes (a disk save needs that shape).  False on a block the ring does not hold, a list that does not
    /// cover [0, nt) in order, or a size that does not fit.
    bool assemble(const std::vector<BlockRef>& blocks, uint32_t nt, std::vector<std::vector<uint8_t>>& lat,
                  std::vector<std::vector<uint16_t>>& kpe, std::string& err) const {
        lat.assign(geom_.n_layers, {});
        kpe.assign(geom_.n_layers, {});
        if (!on()) {
            err = "no MLA rows to assemble";
            return false;
        }
        for (uint32_t i = 0; i < geom_.n_layers; ++i) {
            lat[i].assign((size_t) ((uint64_t) nt * geom_.lat_row_bytes), 0);
            kpe[i].assign((size_t) ((uint64_t) nt * (geom_.kpe_row_bytes / sizeof(uint16_t))), 0);
        }
        uint32_t at = 0;
        for (const BlockRef& r : blocks) {
            const Block* b = find(r.key);
            if (b == nullptr) {
                err = "block " + std::to_string(r.key) + " not in the ring";
                return false;
            }
            if (b->t0 != at || b->t1 <= b->t0 || b->t1 > nt) {
                err = "block " + std::to_string(r.key) + " covers [" + std::to_string(b->t0) + ", " +
                      std::to_string(b->t1) + ") where [" + std::to_string(at) + ", " + std::to_string(nt) + ") was due";
                return false;
            }
            at = b->t1;
            for (uint32_t i = 0; i < geom_.n_layers; ++i) {
                const size_t lat_off = (size_t) ((uint64_t) b->t0 * geom_.lat_row_bytes);
                const size_t kpe_off = (size_t) ((uint64_t) b->t0 * (geom_.kpe_row_bytes / sizeof(uint16_t)));
                if (lat[i].size() < lat_off + b->lat[i].size() || kpe[i].size() < kpe_off + b->kpe[i].size()) {
                    err = "block " + std::to_string(r.key) + " is too large for " + std::to_string(nt) + " tokens";
                    return false;
                }
                if (!b->lat[i].empty()) std::memcpy(lat[i].data() + lat_off, b->lat[i].data(), b->lat[i].size());
                if (!b->kpe[i].empty()) std::memcpy(kpe[i].data() + kpe_off, b->kpe[i].data(),
                                                   b->kpe[i].size() * sizeof(uint16_t));
            }
        }
        if (at != nt) {
            err = "the blocks stop at " + std::to_string(at) + " of " + std::to_string(nt) + " tokens";
            return false;
        }
        return true;
    }

    void clear() { blocks_.clear(); }

  private:
    MlaGeom geom_;
    std::deque<Block> blocks_;
};

/// The rows on the card as the ring knows them (exact sharing): while `epoch` is the model's rows epoch, the card's rows
/// of span i are byte-identical to the block `fin[i]`, whose prefix key is `raw[i]`.  Set when a point was copied out
/// (its spans) or restored from its blocks; any reset or other restore moves the epoch and voids it.
///
/// Why: a block key names a token prefix, not the bytes.  The same prefix computed twice (a cold rebuild, a side request
/// from an earlier point, a different cut layout) gives rows that agree only to rounding - sharing the older block
/// would give the new point rows that never sat beside its KDA state.  With the lineage, a point shares only blocks
/// that are the card's own rows, so every point holds the same bytes the copying ring would (bit-identical restores).
struct DeviceRows {
    std::vector<uint64_t> raw, fin;
    uint64_t epoch = 0;
    bool valid = false;
    void clear() {
        raw.clear();
        fin.clear();
        valid = false;
    }
    void set(std::vector<uint64_t> raw_keys, std::vector<uint64_t> fin_keys, uint64_t rows_epoch) {
        raw = std::move(raw_keys);
        fin = std::move(fin_keys);
        epoch = rows_epoch;
        valid = raw.size() == fin.size();
    }
};

/// A key for rows of the same prefix that are not the stored block's bytes (another computation of it).
inline uint64_t salted_key(uint64_t raw, uint64_t salt) {
    uint64_t h = raw;
    h = fnv_mix(h, &salt, sizeof salt);
    const uint8_t tag = 0x5a;
    return fnv_mix(h, &tag, sizeof tag);
}

/// The final keys of an incoming point's blocks.  On entry `refs` holds the raw prefix keys (Store::refs_for); span i
/// keeps the card's block when the card's rows there are a known block of that prefix (`dev`, valid at `epoch_now`),
/// takes the raw key when the store holds no block of that prefix, and a fresh salted key when it holds one the card's
/// rows are not (then the point gets its own copy, as the copying ring would).  Returns the raw keys.
inline std::vector<uint64_t> exact_keys(std::vector<BlockRef>& refs, const DeviceRows& dev, uint64_t epoch_now,
                                        const Store& st, uint64_t& salt) {
    std::vector<uint64_t> raw(refs.size());
    const bool dev_ok = dev.valid && dev.epoch == epoch_now;
    for (size_t i = 0; i < refs.size(); ++i) {
        const uint64_t r = refs[i].key;
        raw[i] = r;
        if (dev_ok && i < dev.raw.size() && dev.raw[i] == r) {
            refs[i].key = dev.fin[i];   // (the card's own rows: shared, or copied anew under that key if it was dropped)
            continue;
        }
        if (st.find(r) == nullptr) continue;
        uint64_t k = r;
        do k = salted_key(r, ++salt);
        while (k == r || st.find(k) != nullptr);
        refs[i].key = k;
    }
    return raw;
}

}  // namespace ling::snap
