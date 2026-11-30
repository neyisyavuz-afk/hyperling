// src/ling/ling_promo.hpp - --promote-async: the host-side bookkeeping of a VRAM promotion that is copied off the
// critical path and switched in only between tokens (or before a prompt). GPU-free, unit tested (ling_unit_test).
//
// The copy RAM -> VRAM goes into a spare buffer of the GPU (a double buffer next to the layer's slots), not into the
// victim's slot: the victim stays resident and keeps being computed from VRAM while the copy runs. At the next token
// boundary a finished copy is switched in (one device-to-device copy into the victim's slot, then the slot table),
// a decision that no longer matches the tables is dropped (nothing in VRAM was touched yet). Either way an expert is
// computed by the same kernel from the same bytes; only where it is read from changes.
#pragma once

#include <vector>

namespace ling::promo {

/// One promotion in flight: expert `e` copied into spare buffer `buf`, to take slot `sl` from victim `v`
struct Pending {
    int e = -1, v = -1, sl = -1, buf = -1;
    bool active() const { return buf >= 0; }
};

/// A GPU's spare buffers. LIFO, so the order buffers are handed out in depends only on the decisions (repeatable).
class SparePool {
public:
    void init(int n) {
        n_ = n > 0 ? n : 0;
        free_.clear();
        for (int b = n_ - 1; b >= 0; --b) free_.push_back(b);
    }
    int acquire() {
        if (free_.empty()) return -1;
        const int b = free_.back();
        free_.pop_back();
        return b;
    }
    void release(int b) {
        if (b >= 0 && b < n_) free_.push_back(b);
    }
    int size() const { return n_; }
    int n_free() const { return (int) free_.size(); }

private:
    int n_ = 0;
    std::vector<int> free_;
};

/// The decision still matches the host tables: the victim holds its slot and the expert is not resident
inline bool still_valid(const std::vector<int>& slot, const std::vector<int>& owner, const Pending& p) {
    if (!p.active() || p.e < 0 || p.v < 0 || p.sl < 0 || p.e == p.v) return false;
    if ((size_t) p.e >= slot.size() || (size_t) p.v >= slot.size() || (size_t) p.sl >= owner.size()) return false;
    return slot[(size_t) p.v] == p.sl && owner[(size_t) p.sl] == p.v && slot[(size_t) p.e] < 0;
}

/// Switch a finished promotion into the host tables (the caller then copies the buffer into the slot and the two
/// slot entries to the device, in that order on the compute stream). false: dropped, the tables are unchanged.
inline bool apply(std::vector<int>& slot, std::vector<int>& owner, const Pending& p) {
    if (!still_valid(slot, owner, p)) return false;
    slot[(size_t) p.v] = -1;
    slot[(size_t) p.e] = p.sl;
    owner[(size_t) p.sl] = p.e;
    return true;
}

/// A layer may promote with --promote-async: partly resident, its experts in pinned RAM (whole, not host-sparse),
/// on the CPU lane (gate and up of one type) and - under lane parity (--repeatable) - with CPU arithmetic that is
/// bit-identical to the GPU's for its types, so moving an expert CPU -> GPU does not change a digit.
inline bool layer_eligible(int n_buffers, int n_res, int n_expert, bool host_pinned, bool host_sparse, bool mixed_gu,
                           bool lane_parity, bool parity_types_ok) {
    if (n_buffers <= 0 || n_res <= 0 || n_res >= n_expert || !host_pinned || host_sparse || mixed_gu) return false;
    return !lane_parity || parity_types_ok;
}

}  // namespace ling::promo
