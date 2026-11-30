// src/ling/ling_model.cu - Ling-3.2-air (bailingmoe3) loader, decode (CUDA graph / GPU cache / CPU lane),
// double-buffered batched prefill (KDA + MLA WMMA + grouped MoE), multi-GPU layer split, and optional MTP block.
#include "ling_model.hpp"

#include "ling_cuts.hpp"
#include "ling_dense.hpp"
#include "ling_spec_helpers.hpp"
#include "ling_kernels.cuh"
#include "ling_kv_reuse.hpp"
#include "ling_mla_pf.hpp"
#include "ling_moe_plan.hpp"
#include "ling_parity.hpp"
#include "ling_prefill_mem.hpp"
#include "ling_sys.hpp"
#include "ling_vram_plan.hpp"
#include "ds4_iq.cuh"
#include "hy4_kernels.cuh"
#include "maya/kernels/glm_batch.hpp"
#include "maya/kernels/glmd_batch.hpp"
#include "maya/kernels/glmd_dec.hpp"
#include "maya/artifact/gguf_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess)                                                                                         \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x);                     \
    } while (0)

#define CKBLAS(x)                                                                                                      \
    do {                                                                                                               \
        cublasStatus_t s_ = (x);                                                                                       \
        if (s_ != CUBLAS_STATUS_SUCCESS)                                                                               \
            throw std::runtime_error("cuBLAS error " + std::to_string((int) s_) + " at " #x);                         \
    } while (0)

namespace ling {

namespace iq = maya::ds4::gguf::iq;
namespace hy = hy4::k;
namespace glmb = maya::kernels::glmb;

// --lane-graph: the window's graph is launched by its own thread.  A cudaGraphLaunch can block until the card's work
// completes (measured; Strata's HostGraphLaunch carries the same note), and this graph's work waits for the host's
// doorbells - launching where they are served would then deadlock (a deadlock seen in practice).  So one persistent thread a card: the
// decode thread posts (graph, stream), starts serving, and asks `done()` - never the launch's completion.
struct LaneLauncher {
    LaneLauncher(int dev, cudaStream_t s) : dev_(dev), stream_(s) {
        cudaSetDevice(dev_);
        CK(cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming));
        th_ = std::thread([this] { loop(); });
    }
    ~LaneLauncher() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        if (ev_ != nullptr) cudaEventDestroy(ev_);
    }
    LaneLauncher(const LaneLauncher&) = delete;
    LaneLauncher& operator=(const LaneLauncher&) = delete;

    /// One window's graph: the call is handed to the launch thread and returns at once.
    void post(cudaGraphExec_t g) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            graph_ = g;
            job_ = true;
            error_ = cudaSuccess;
            // (under the lock, before the worker can see job_: a store after notify could land behind its clear)
            pending_.store(true, std::memory_order_release);
        }
        cv_.notify_one();
    }
    /// False while the launch call has not returned, and while the window still runs.
    bool pending() const { return pending_.load(std::memory_order_acquire); }
    /// The window's graph completed (its last node is done); the launch's error is `error()`.
    bool done() {
        if (pending()) return false;
        const cudaError_t q = cudaEventQuery(ev_);
        if (q == cudaErrorNotReady) {
            (void) cudaGetLastError();   // (not ready is not an error)
            return false;
        }
        if (q != cudaSuccess) {
            (void) cudaGetLastError();
            error_ = q;
        }
        return true;
    }
    /// The launch's error (cudaSuccess while the call is still to return, so a caller may ask before `done`).
    cudaError_t error() const { return pending() ? cudaSuccess : error_; }
    /// The launch thread is idle again (bounded by the caller).
    bool idle() const { return !pending(); }

private:
    void loop() {
        cudaSetDevice(dev_);   // (a thread's own current device; the primary context is shared)
        for (;;) {
            cudaGraphExec_t g = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return job_ || quit_; });
                if (quit_) return;
                g = graph_;
                job_ = false;
            }
            const cudaError_t e = cudaGraphLaunch(g, stream_);
            error_ = e;
            if (e == cudaSuccess) error_ = cudaEventRecord(ev_, stream_);
            else (void) cudaGetLastError();
            pending_.store(false, std::memory_order_release);
        }
    }

    int dev_ = 0;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_ = nullptr;
    std::thread th_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool job_ = false, quit_ = false;
    cudaGraphExec_t graph_ = nullptr;
    cudaError_t error_ = cudaSuccess;
    std::atomic<bool> pending_{false};
};

static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// A GGUF whole or in llama.cpp's shards (NAME-00001-of-0000N.gguf ...): the tensors of every shard in one list, each
// read from the shard that holds it; metadata from the first shard.  Any shard's name opens the whole set; each shard's
// split.no / split.count must agree with its name, and the tensor names must be unique across the set.
class GgufSet {
public:
    explicit GgufSet(const std::string& path) {
        namespace fs = std::filesystem;
        const fs::path p(path);
        const std::string base = p.filename().string();
        static const std::regex shard_re(R"(^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$)");
        std::smatch m;
        int n = 1;
        if (std::regex_match(base, m, shard_re)) {
            const int no = std::stoi(m[2].str());
            n = std::stoi(m[3].str());
            if (n < 1 || no < 1 || no > n)
                throw std::runtime_error("GGUF: " + base + ": shard " + m[2].str() + " of " + m[3].str() + " is out of range");
            for (int i = 1; i <= n; ++i) {
                char tail[32];
                std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, n);
                paths_.push_back((p.parent_path() / (m[1].str() + tail)).string());
            }
        } else {
            paths_.push_back(path);
        }
        size_t total = 0;
        for (size_t f = 0; f < paths_.size(); ++f) {
            if (n > 1 && !fs::exists(paths_[f]))
                throw std::runtime_error("GGUF: shard " + std::to_string(f + 1) + " of " + std::to_string(n) +
                                         " is missing: " + paths_[f]);
            files_.push_back(std::make_unique<maya::GgufFile>(paths_[f]));
            const maya::MetaValue* sc = files_.back()->get("split.count");
            const maya::MetaValue* sn = files_.back()->get("split.no");
            const uint64_t count = (sc != nullptr && sc->is_num()) ? sc->u : 1;
            const uint64_t no = (sn != nullptr && sn->is_num()) ? sn->u : 0;
            if (count != (uint64_t) n || no != (uint64_t) f)
                throw std::runtime_error("GGUF: " + paths_[f] + ": its split metadata says shard " + std::to_string(no + 1) +
                                         " of " + std::to_string(count) + ", its name shard " + std::to_string(f + 1) +
                                         " of " + std::to_string(n) +
                                         (n == 1 && count > 1 ? " (open a split model by its -NNNNN-of-NNNNN.gguf name)" : ""));
            total += files_.back()->tensors().size();
        }
        all_.reserve(total);
        owner_.reserve(total);
        for (size_t f = 0; f < files_.size(); ++f)
            for (const auto& t : files_[f]->tensors()) {
                if (!index_.emplace(t.name, all_.size()).second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " appears twice (" + paths_[f] + ")");
                all_.push_back(t);
                owner_.push_back((int) f);
            }
        const maya::MetaValue* tc = files_[0]->get("split.tensors.count");
        if (tc != nullptr && tc->is_num() && tc->u != (uint64_t) all_.size())
            throw std::runtime_error("GGUF: the shards hold " + std::to_string(all_.size()) + " tensors, split.tensors.count says " +
                                     std::to_string(tc->u));
    }
    const std::vector<maya::TensorInfo>& tensors() const { return all_; }
    const uint8_t* tensor_data(const maya::TensorInfo& t) const { return files_[(size_t) file_of(t)]->tensor_data(t); }
    uint64_t tensor_file_offset(const maya::TensorInfo& t) const {
        return files_[(size_t) file_of(t)]->data_start() + t.offset;
    }
    int file_of(const maya::TensorInfo& t) const {
        const auto it = index_.find(t.name);
        if (it == index_.end()) throw std::runtime_error("GGUF: " + t.name + ": not a tensor of this file set");
        return owner_[it->second];
    }
    const std::vector<std::string>& paths() const { return paths_; }
    const maya::MetaValue* get(const std::string& key) const { return files_[0]->get(key); }
    bool get_full(const std::string& key, maya::MetaValue& out) const { return files_[0]->get_full(key, out); }

private:
    std::vector<std::unique_ptr<maya::GgufFile>> files_;
    std::vector<std::string> paths_;
    std::vector<maya::TensorInfo> all_;
    std::vector<int> owner_;
    std::unordered_map<std::string, size_t> index_;
};

// ------------------------------ metadata ------------------------------

static double req_num(const GgufSet& g, const std::string& key) {
    const maya::MetaValue* v = g.get(key);
    if (v == nullptr || !v->is_num()) throw std::runtime_error("GGUF: missing key " + key);
    return v->num();
}

static double opt_num(const GgufSet& g, const std::string& key, double dflt) {
    const maya::MetaValue* v = g.get(key);
    return v != nullptr && v->is_num() ? v->num() : dflt;
}

static std::vector<double> get_array(const GgufSet& g, const std::string& key, bool required) {
    maya::MetaValue v;
    if (!g.get_full(key, v)) {
        if (required) throw std::runtime_error("GGUF: missing key " + key);
        return {};
    }
    std::vector<double> out;
    out.reserve((size_t) v.count);
    for (const auto& e : v.items) out.push_back(e.num());
    if ((int64_t) out.size() != (int64_t) v.count) throw std::runtime_error("GGUF: could not read all of " + key);
    return out;
}

static Config parse_config(const GgufSet& g) {
    const std::string a = "bailingmoe3.";
    Config c;
    c.n_layer_all = (int) req_num(g, a + "block_count");
    c.n_nextn = (int) opt_num(g, a + "nextn_predict_layers", 0);
    c.n_layers = c.n_layer_all - c.n_nextn;
    if (c.n_layers < 1 || c.n_layers > 64) throw std::runtime_error("GGUF: implausible block_count");
    c.n_embd = (int) req_num(g, a + "embedding_length");
    c.n_head = (int) req_num(g, a + "attention.head_count");
    const std::vector<double> kv = get_array(g, a + "attention.head_count_kv", true);
    if ((int) kv.size() != c.n_layer_all) throw std::runtime_error("GGUF: head_count_kv not per block");
    for (int il = 0; il < c.n_layers; ++il) c.kda[il] = kv[(size_t) il] == 0.0;
    c.eps = (float) req_num(g, a + "attention.layer_norm_rms_epsilon");
    c.kv_lora = (int) req_num(g, a + "attention.kv_lora_rank");
    c.qk_head = (int) req_num(g, a + "attention.key_length_mla");
    c.v_head = (int) req_num(g, a + "attention.value_length_mla");
    c.n_rot = (int) req_num(g, a + "rope.dimension_count");
    c.qk_nope = c.qk_head - c.n_rot;
    c.rope_base = (float) req_num(g, a + "rope.freq_base");
    if ((int) req_num(g, a + "attention.key_length") != c.kv_lora + c.n_rot)
        throw std::runtime_error("GGUF: attention.key_length != kv_lora_rank + rope dims");
    c.d_conv = (int) req_num(g, a + "ssm.conv_kernel");
    c.kda_head = (int) req_num(g, a + "kda.head_dim");
    c.kda_lb = (float) req_num(g, a + "kda.gate_lower_bound");
    if (opt_num(g, a + "kda.safe_gate", 1) == 0.0 || c.kda_lb >= 0.0f)
        throw std::runtime_error("GGUF: bailingmoe3 needs the safe KDA gate with a negative lower bound");
    c.n_expert = (int) req_num(g, a + "expert_count");
    c.n_used = (int) req_num(g, a + "expert_used_count");
    c.n_group = (int) opt_num(g, a + "expert_group_count", 0);
    c.n_group_used = (int) opt_num(g, a + "expert_group_used_count", 0);
    if ((int) req_num(g, a + "expert_gating_func") != 2)
        throw std::runtime_error("GGUF: only sigmoid gating (expert_gating_func 2) is implemented");
    c.n_ff = (int) req_num(g, a + "feed_forward_length");
    c.n_ff_exp = (int) req_num(g, a + "expert_feed_forward_length");
    c.n_ff_shexp = (int) opt_num(g, a + "expert_shared_feed_forward_length", 0);
    if (c.n_ff_shexp == 0)
        c.n_ff_shexp = c.n_ff_exp * std::max(1, (int) req_num(g, a + "expert_shared_count"));
    c.n_dense_lead = (int) req_num(g, a + "leading_dense_block_count");
    c.w_scale = (float) opt_num(g, a + "expert_weights_scale", 0.0);
    c.w_norm = opt_num(g, a + "expert_weights_norm", 0) != 0.0;
    c.ctx_train = (int) opt_num(g, a + "context_length", 262144);
    c.eos_id = (int) opt_num(g, "tokenizer.ggml.eos_token_id", -1);
    auto add_stop = [&](int id) {
        if (id >= 0 && std::find(c.stop_ids.begin(), c.stop_ids.end(), id) == c.stop_ids.end())
            c.stop_ids.push_back(id);
    };
    add_stop(c.eos_id);
    add_stop((int) opt_num(g, "tokenizer.ggml.eot_token_id", -1));
    const std::vector<double> ce = get_array(g, a + "swiglu_clamp_exp", false);
    const std::vector<double> cs = get_array(g, a + "swiglu_clamp_shexp", false);
    if ((!ce.empty() && (int) ce.size() != c.n_layer_all) || (!cs.empty() && (int) cs.size() != c.n_layer_all))
        throw std::runtime_error("GGUF: swiglu_clamp_* not per block");
    for (int il = 0; il < c.n_layer_all && il < 64; ++il) {
        c.clamp_exp[il] = ce.empty() ? 0.0f : (float) ce[(size_t) il];
        c.clamp_shexp[il] = cs.empty() ? 0.0f : (float) cs[(size_t) il];
    }
    return c;
}

static size_t tensor_bytes(const maya::TensorInfo& t) {
    int be = 0, bb = 0;
    if (!maya::block_geometry(t.type, be, bb)) throw std::runtime_error("GGUF: unknown type in " + t.name);
    const uint64_t n = t.elements();
    if (n % (uint64_t) be != 0) throw std::runtime_error("GGUF: ragged tensor " + t.name);
    return (size_t) (n / (uint64_t) be) * (size_t) bb;
}

static void expect_shape(const maya::TensorInfo& t, std::initializer_list<int64_t> ne) {
    size_t i = 0;
    for (int64_t d : ne) {
        const int64_t have = i < t.shape.size() ? (int64_t) t.shape[i] : 1;
        if (d >= 0 && have != d) throw std::runtime_error("GGUF: " + t.name + ": unexpected shape");
        ++i;
    }
}

static const std::unordered_map<uint32_t, uint8_t>& gpt2_unicode_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> map = [] {
        std::unordered_map<uint32_t, uint8_t> m;
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xa1; b <= 0xac; ++b) bs.push_back(b);
        for (int b = 0xae; b <= 0xff; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) m[(uint32_t) cs[i]] = (uint8_t) bs[i];
        return m;
    }();
    return map;
}

static std::string decode_gpt2_token(const std::string& tok) {
    const auto& u2b = gpt2_unicode_to_byte();
    std::string out;
    out.reserve(tok.size());
    const unsigned char* s = (const unsigned char*) tok.data();
    size_t i = 0, n = tok.size();
    while (i < n) {
        uint32_t cp = 0;
        size_t len = 1;
        if ((s[i] & 0x80u) == 0) {
            cp = s[i];
        } else if ((s[i] & 0xe0u) == 0xc0u && i + 1 < n) {
            cp = ((s[i] & 0x1fu) << 6) | (s[i + 1] & 0x3fu);
            len = 2;
        } else if ((s[i] & 0xf0u) == 0xe0u && i + 2 < n) {
            cp = ((s[i] & 0x0fu) << 12) | ((s[i + 1] & 0x3fu) << 6) | (s[i + 2] & 0x3fu);
            len = 3;
        } else if ((s[i] & 0xf8u) == 0xf0u && i + 3 < n) {
            cp = ((s[i] & 0x07u) << 18) | ((s[i + 1] & 0x3fu) << 12) | ((s[i + 2] & 0x3fu) << 6) | (s[i + 3] & 0x3fu);
            len = 4;
        }
        auto it = u2b.find(cp);
        if (it != u2b.end()) out.push_back((char) it->second);
        else out.append(tok, i, len);
        i += len;
    }
    return out;
}

// ------------------------------ helpers ------------------------------

void Model::set_dev(int dev) { CK(cudaSetDevice(dev)); }

void Model::check_token_id(int tok, const char* where) const {
    if (tok < 0 || tok >= c_.vocab) {
        throw std::runtime_error(std::string(where) + ": token id " + std::to_string(tok) +
                                 " out of range [0, " + std::to_string(c_.vocab) + ")");
    }
}

void* Model::dev_alloc(Gpu& g, size_t bytes) {
    set_dev(g.dev);
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    g.dev_allocs.push_back(p);
    if (o_.vram_ledger) {   // (by group, in the order the groups come)
        if (g.ledger.empty() || g.ledger.back().first != ledger_tag_) g.ledger.push_back({ledger_tag_, 0});
        g.ledger.back().second += std::max<size_t>(bytes, 16);
    }
    return p;
}

void* Model::host_alloc(Gpu& g, size_t bytes) {
    set_dev(g.dev);
    void* p = nullptr;
    CK(cudaMallocHost(&p, std::max<size_t>(bytes, 16)));
    g.host_allocs.push_back(p);
    return p;
}

// One line, the first time a full-precision matrix is turned into Q8_0 (not one for each of the layers' matrices).
static void note_dense_converted(const maya::TensorInfo& t) {
    static std::atomic<bool> said{false};
    if (said.exchange(true)) return;
    std::fprintf(stderr, "ling load: %s is %s - full-precision matrices are quantised to Q8_0 as they load "
                 "(the format the kernels read)\n", t.name.c_str(), std::string(t.type_name()).c_str());
}

void Model::load_layer_weights(Layer& l, int il, Gpu& g, const GgufSet& gf,
                               const std::map<std::string, const maya::TensorInfo*>& want) {
    set_dev(g.dev);
    auto at = [&](const std::string& n) -> const maya::TensorInfo& { return *want.at(n); };
    auto dev_copy = [&](const maya::TensorInfo& t) -> const uint8_t* {
        const size_t bytes = tensor_bytes(t);
        void* p = dev_alloc(g, bytes);
        CK(cudaMemcpyAsync(p, gf.tensor_data(t), bytes, cudaMemcpyHostToDevice, g.s));
        return (const uint8_t*) p;
    };
    auto dev_float = [&](const maya::TensorInfo& t) -> const float* {
        if (t.type != 0) throw std::runtime_error("GGUF: " + t.name + ": F32 expected");
        return (const float*) dev_copy(t);
    };
    // an F32 / F16 / BF16 matrix: Q8_0 rows from the load on (ling_dense.hpp), the type the kernels read
    auto dev_q8 = [&](const maya::TensorInfo& t, int k) -> const uint8_t* {
        note_dense_converted(t);
        const std::vector<uint8_t> q = ling::dense::to_q8_0((int) t.type, gf.tensor_data(t), t.elements(), (uint64_t) k, t.name);
        void* p = dev_alloc(g, q.size());
        CK(cudaMemcpyAsync(p, q.data(), q.size(), cudaMemcpyHostToDevice, g.s));
        CK(cudaStreamSynchronize(g.s));   // (q ends here)
        return (const uint8_t*) p;
    };
    auto dev_mat = [&](const maya::TensorInfo& t, int k, int n) -> Mat {
        expect_shape(t, {k, n});
        Mat m;
        if (ling::dense::is_float_type((int) t.type)) {
            m.p = dev_q8(t, k);
            m.type = ling::dense::kQ8_0;
        } else {
            if (!iq::mv_supported((int) t.type))
                throw std::runtime_error("GGUF: " + t.name + ": type " + std::string(t.type_name()) + " not supported");
            m.p = dev_copy(t);
            m.type = (int) t.type;
        }
        m.k = k;
        m.n = n;
        m.ld = iq::row_bytes(m.type, k);
        return m;
    };

    const Config& c = c_;
    const int E = c.n_embd, H = c.n_head, DI = c.d_inner(), KL = c.kv_lora, R = c.n_rot;
    const std::string b = "blk." + std::to_string(il) + ".";

    l.attn_norm = dev_float(at(b + "attn_norm.weight"));
    l.ffn_norm = dev_float(at(b + "ffn_norm.weight"));

    if (l.kda) {
        l.wq = dev_mat(at(b + "attn_q.weight"), E, DI);
        l.wk = dev_mat(at(b + "attn_k.weight"), E, DI);
        l.wv = dev_mat(at(b + "attn_v.weight"), E, DI);
        l.wo = dev_mat(at(b + "attn_output.weight"), DI, E);
        l.wf = dev_mat(at(b + "ssm_f_a.weight"), E, DI);
        l.wbeta = dev_mat(at(b + "ssm_beta.weight"), E, H);
        l.wg = dev_mat(at(b + "ssm_g_a.weight"), E, DI);
        l.conv_q = dev_float(at(b + "ssm_conv1d_q.weight"));
        l.conv_k = dev_float(at(b + "ssm_conv1d_k.weight"));
        l.conv_v = dev_float(at(b + "ssm_conv1d_v.weight"));
        l.dt_bias = dev_float(at(b + "ssm_dt.bias"));
        l.ssm_norm = dev_float(at(b + "ssm_norm.weight"));
        const maya::TensorInfo& ta = at(b + "ssm_a");
        l.ssm_a = dev_float(ta);
        std::vector<float> a_neg(ta.elements());
        std::memcpy(a_neg.data(), gf.tensor_data(ta), a_neg.size() * sizeof(float));
        for (float& v : a_neg) v = -v;
        void* pa = dev_alloc(g, a_neg.size() * sizeof(float));
        CK(cudaMemcpyAsync(pa, a_neg.data(), a_neg.size() * sizeof(float), cudaMemcpyHostToDevice, g.s));
        CK(cudaStreamSynchronize(g.s));
        l.ssm_a_neg = (const float*) pa;

        const size_t cs = (size_t) 3 * (size_t) (c.d_conv - 1) * (size_t) DI * sizeof(float);
        l.conv_state = (float*) dev_alloc(g, cs);
        CK(cudaMemsetAsync(l.conv_state, 0, cs, g.s));
        const size_t st = (size_t) H * (size_t) c.kda_head * (size_t) c.kda_head * sizeof(float);
        l.state = (float*) dev_alloc(g, st);
        CK(cudaMemsetAsync(l.state, 0, st, g.s));
        // Always allocate window KDA scratch so prompt lookup works without --mtp and trunk VRAM plan is MTP-invariant
        l.conv_bak = (float*) dev_alloc(g, cs);
        l.state_tmp = (float*) dev_alloc(g, st);
        const size_t wb = ((size_t) 6 * win_cap_ * DI + (size_t) win_cap_ * H) * sizeof(float);
        l.w_kda_buf = (float*) dev_alloc(g, wb);
    } else {
        l.wqm = dev_mat(at(b + "attn_q.weight"), E, H * c.qk_head);
        l.wkva = dev_mat(at(b + "attn_kv_a_mqa.weight"), E, KL + R);
        l.kv_a_norm = dev_float(at(b + "attn_kv_a_norm.weight"));
        const maya::TensorInfo& tk = at(b + "attn_k_b.weight");
        const maya::TensorInfo& tv = at(b + "attn_v_b.weight");
        expect_shape(tk, {c.qk_nope, KL, H});
        expect_shape(tv, {KL, c.v_head, H});
        l.wkb = dev_mat(tk, c.qk_nope, KL);
        l.wvb = dev_mat(tv, KL, c.v_head);
        l.wgate = dev_mat(at(b + "attn_gate.weight"), E, H);
        l.wom = dev_mat(at(b + "attn_output.weight"), H * c.v_head, E);
        const size_t lat_row_bytes = o_.kv_q8 ? (size_t) KL + (size_t) (KL / 32) * 2 : (size_t) KL * sizeof(uint16_t);
        l.lat = dev_alloc(g, (size_t) o_.ctx * lat_row_bytes);
        l.k_pe = (uint16_t*) dev_alloc(g, (size_t) o_.ctx * (size_t) R * sizeof(uint16_t));
    }

    if (il < c.n_dense_lead) {
        l.fg = dev_mat(at(b + "ffn_gate.weight"), E, c.n_ff);
        l.fu = dev_mat(at(b + "ffn_up.weight"), E, c.n_ff);
        l.fd = dev_mat(at(b + "ffn_down.weight"), c.n_ff, E);
    } else {
        const maya::TensorInfo& tr = at(b + "ffn_gate_inp.weight");
        expect_shape(tr, {E, c.n_expert});
        if (tr.type != 0 && tr.type != 30 && tr.type != 1)
            throw std::runtime_error("GGUF: " + tr.name + ": F32, F16 or BF16 expected");
        if (tr.type == 1) {                      // F16 -> F32 is exact; the kernels read the router in F32 or BF16
            const std::vector<float> rf = ling::dense::to_f32(1, gf.tensor_data(tr), tr.elements());
            void* rp = dev_alloc(g, rf.size() * sizeof(float));
            CK(cudaMemcpyAsync(rp, rf.data(), rf.size() * sizeof(float), cudaMemcpyHostToDevice, g.s));
            CK(cudaStreamSynchronize(g.s));
            l.router_w = (const uint8_t*) rp;
            l.router_type = 0;
        } else {
            l.router_w = dev_copy(tr);
            l.router_type = (int) tr.type;
        }
        const maya::TensorInfo& tb = at(b + "exp_probs_b.bias");
        expect_shape(tb, {c.n_expert});
        l.rb_dev = dev_float(tb);
        l.fg = dev_mat(at(b + "ffn_gate_shexp.weight"), E, c.n_ff_shexp);
        l.fu = dev_mat(at(b + "ffn_up_shexp.weight"), E, c.n_ff_shexp);
        l.fd = dev_mat(at(b + "ffn_down_shexp.weight"), c.n_ff_shexp, E);
    }
}

// ------------------------------ constructor ------------------------------

Model::Model(const std::string& path, const Options& opt) : o_(opt), gguf_path_(path) {
    win_cap_ = std::max(kMaxWin, std::min(kMaxWinCap, o_.win_cap));   // (before any window buffer is sized)
    rpk_cap_ = k::RoutePackWin::cap_for(win_cap_);
    o_.win_cap = win_cap_;
    if (o_.gpus.empty()) o_.gpus = {0};
    if (o_.repeatable) {
        o_.lane_parity = true;
        o_.use_graph = false;
        o_.cache_warm = false;
        o_.lookahead = 0;
    }
    if (sys::systemd_oomd_active()) {
        std::fprintf(stderr, "maya-ling: WARNING systemd-oomd is active; large host expert arenas may trigger early OOM kills\n");
    }
    {
        std::string hdd_dev;
        if (sys::is_rotational_disk(path, hdd_dev)) {
            std::fprintf(stderr, "maya-ling: WARNING model file %s sits on rotational disk (%s); expect slow expert reads\n",
                         path.c_str(), hdd_dev.c_str());
        }
    }
    cpu_topo_ = sys::detect_cpu_topology();
    if (o_.cpu_threads < 0) o_.cpu_threads = sys::default_cpu_threads(cpu_topo_);

    // Default GPU auto-sort (disable with --no-auto-sort-gpus): headless cards first, then larger VRAM first
    // (bucketed to 512 MiB so identical cards keep their original index order).
    if (o_.auto_sort_gpus && o_.gpus.size() > 1) {
        struct GpuRank { int dev; int display; uint64_t vram_bucket; };
        std::vector<GpuRank> rk;
        for (int d : o_.gpus) {
            cudaSetDevice(d);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            int tmo = 0;   // (cudaDeviceProp lost kernelExecTimeoutEnabled in CUDA 13; the attribute is in 12 and 13)
            int disp = (cudaDeviceGetAttribute(&tmo, cudaDevAttrKernelExecTimeout, d) == cudaSuccess && tmo) ? 1 : 0;
            const uint64_t bucket = (tb > 0 ? (uint64_t) tb : (uint64_t) fb) >> 29;
            rk.push_back({d, disp, bucket});
        }
        std::stable_sort(rk.begin(), rk.end(), [](const GpuRank& a, const GpuRank& b) {
            if (a.display != b.display) return a.display < b.display;
            return a.vram_bucket > b.vram_bucket;
        });
        o_.gpus.clear();
        for (const auto& r : rk) o_.gpus.push_back(r.dev);
    }
    auto gf_u = std::make_unique<GgufSet>(path);
    GgufSet& gf = *gf_u;
    const maya::MetaValue* arch = gf.get("general.architecture");
    if (arch == nullptr || arch->s != "bailingmoe3")
        throw std::runtime_error("GGUF: not a bailingmoe3 file (" + path + ")");
    c_ = parse_config(gf);
    const Config& c = c_;

    if (o_.ctx < 1) throw std::runtime_error("maya-ling: --ctx must be >= 1");
    {
        maya::MetaValue vt;
        if (gf.get_full("tokenizer.ggml.tokens", vt) && !vt.items.empty()) {
            vocab_tokens_.reserve(vt.items.size());
            for (size_t i = 0; i < vt.items.size(); ++i) {
                const std::string& ts = vt.items[i].s;
                vocab_tokens_.push_back(ts);
                if (ts == "<|role_end|>" || ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>") {
                    const int id = (int) i;
                    if (std::find(c_.stop_ids.begin(), c_.stop_ids.end(), id) == c_.stop_ids.end())
                        c_.stop_ids.push_back(id);
                }
            }
        }
    }

    std::map<std::string, const maya::TensorInfo*> want;
    auto add = [&](const std::string& n) { want[n] = nullptr; };
    add("token_embd.weight");
    add("output_norm.weight");
    add("output.weight");
    for (int il = 0; il < c.n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        add(b + "attn_norm.weight");
        add(b + "ffn_norm.weight");
        if (c.kda[il]) {
            for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight",
                                  "ssm_f_a.weight", "ssm_dt.bias", "ssm_a", "ssm_beta.weight", "ssm_g_a.weight",
                                  "ssm_norm.weight"})
                add(b + n);
        } else {
            for (const char* n : {"attn_q.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
                                  "attn_k_b.weight", "attn_v_b.weight", "attn_gate.weight", "attn_output.weight"})
                add(b + n);
        }
        if (il < c.n_dense_lead) {
            for (const char* n : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) add(b + n);
        } else {
            for (const char* n : {"ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_exps.weight",
                                  "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                                  "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
                add(b + n);
        }
    }

    const std::string mtp_prefix = "blk." + std::to_string(c.n_layers) + ".";
    std::map<std::string, const maya::TensorInfo*> mtp_want;
    if (o_.load_mtp && c.n_nextn >= 1) {
        for (const char* n : {"attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_kv_a_mqa.weight",
                              "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_gate.weight",
                              "attn_output.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_exps.weight",
                              "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                              "ffn_up_shexp.weight", "ffn_down_shexp.weight", "nextn.enorm.weight",
                              "nextn.hnorm.weight", "nextn.eh_proj.weight", "layer_output_norm.weight"})
            mtp_want[mtp_prefix + n] = nullptr;
    }

    int mtp_count = 0;
    for (const auto& t : gf.tensors()) {
        auto it = want.find(t.name);
        if (it != want.end()) {
            it->second = &t;
            continue;
        }
        if (t.name.compare(0, mtp_prefix.size(), mtp_prefix) == 0) {
            ++mtp_count;
            auto mit = mtp_want.find(t.name);
            if (mit != mtp_want.end()) mit->second = &t;
            continue;
        }
        throw std::runtime_error("GGUF: unexpected tensor " + t.name);
    }
    for (const auto& kv : want)
        if (kv.second == nullptr) throw std::runtime_error("GGUF: missing tensor " + kv.first);
    if (o_.load_mtp && c.n_nextn >= 1) {
        for (const auto& kv : mtp_want)
            if (kv.second == nullptr) throw std::runtime_error("GGUF: missing MTP tensor " + kv.first);
    }

    const int ngpu = (int) o_.gpus.size();
    gpus_.resize((size_t) ngpu);
    const int n_moe = std::max(0, c.n_layers - c.n_dense_lead);
    for (int gi = 0; gi < ngpu; ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        gp.dev = o_.gpus[(size_t) gi];
        set_dev(gp.dev);
#ifndef MAYA_USE_HIP
        cudaSetDeviceFlags(cudaDeviceMapHost);
#endif
        cudaGetLastError();
        CK(cudaStreamCreateWithFlags(&gp.s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&gp.s_copy, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&gp.s_d2h, cudaStreamNonBlocking));
        CKBLAS(cublasCreate(&gp.blas));
        CKBLAS(cublasSetStream(gp.blas, gp.s));
        CK(cudaEventCreateWithFlags(&gp.ev_xfer, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&gp.ev_route, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&gp.ev_d2h, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&gp.ev_norm, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&gp.ev_sh, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            CK(cudaEventCreateWithFlags(&gp.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.ev_comp[b], cudaEventDisableTiming));
        }
        for (int r = 0; r < kPfPmapRing; ++r)
            if (gp.ev_pmap[r]) cudaEventDestroy(gp.ev_pmap[r]);
        for (int b = 0; b < 2; ++b) {
            CK(cudaEventRecord(gp.ev_copy[b], gp.s_copy));
            CK(cudaEventRecord(gp.ev_comp[b], gp.s));
        }
        for (int r = 0; r < kPfPmapRing; ++r) {
            CK(cudaEventCreateWithFlags(&gp.ev_pmap[r], cudaEventDisableTiming));
            CK(cudaEventRecord(gp.ev_pmap[r], gp.s_copy));
        }
        char bus_id[64] = {};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, gp.dev) == cudaSuccess) {
            gp.numa_node = sys::gpu_numa_node(bus_id);
        }
        if (gp.numa_node < 0 && !cpu_topo_.node_ids.empty()) gp.numa_node = cpu_topo_.node_ids[0];
        const int m0 = (n_moe * gi) / ngpu;
        const int m1 = (n_moe * (gi + 1)) / ngpu;
        gp.l0 = gi == 0 ? 0 : (c.n_dense_lead + m0);
        gp.l1 = c.n_dense_lead + m1;
    }
    if (ngpu > 1) {
        std::ostringstream go;
        for (int gi = 0; gi < ngpu; ++gi) {
            if (gi > 0) go << ",";
            go << gpus_[(size_t) gi].dev;
        }
        std::fprintf(stderr, "ling gpus: order=[%s] auto_sort=%s\n", go.str().c_str(),
                     o_.auto_sort_gpus ? "on" : "off");
    }
    if (cpu_topo_.numa_nodes > 1) {
        std::ostringstream nm;
        for (int gi = 0; gi < ngpu; ++gi) {
            if (gi > 0) nm << ",";
            nm << "gpu" << gpus_[(size_t) gi].dev << "->n" << gpus_[(size_t) gi].numa_node;
        }
        std::fprintf(stderr, "ling numa: %s; pinning GPU workers & host expert arenas (%s)\n",
                     cpu_topo_.summary.c_str(), nm.str().c_str());
    } else {
        std::fprintf(stderr,
                     "ling numa: %s; single-node host (hy4::Lane pins CPU workers to physical cores; cross-node pinning inactive)\n",
                     cpu_topo_.summary.c_str());
    }

    // Startup bit-for-bit self-check of fused kernels (refuses start on any mismatch)
    {
        set_dev(gpus_[0].dev);
        std::string ferr;
        if (!k::verify_fused_kernels(gpus_[0].s, ferr)) {
            throw std::runtime_error("maya-ling: fused kernel self-check FAILED: " + ferr);
        }
    }

    p2p_mat_.assign((size_t) ngpu, std::vector<bool>((size_t) ngpu, false));
    for (int gi = 0; gi < ngpu; ++gi) p2p_mat_[(size_t) gi][(size_t) gi] = true;
    if (ngpu > 1) peer_setup_verified();

    const int E = c.n_embd, H = c.n_head, DI = c.d_inner(), KL = c.kv_lora, R = c.n_rot, FE = c.n_ff_exp;

    // Embeddings & output head (async on GPU streams - zero NULL-stream copies)
    {
        const maya::TensorInfo& te = *want.at("token_embd.weight");
        if (te.shape.size() != 2 || (int) te.shape[0] != E)
            throw std::runtime_error("GGUF: unexpected token_embd shape");
        c_.vocab = (int) te.shape[1];
        c_.stop_ids.erase(
            std::remove_if(c_.stop_ids.begin(), c_.stop_ids.end(), [&](int id) { return id < 0 || id >= c_.vocab; }),
            c_.stop_ids.end());
        if ((c_.eos_id < 0 || c_.eos_id >= c_.vocab) && !c_.stop_ids.empty()) c_.eos_id = c_.stop_ids[0];
        set_dev(gpus_[0].dev);
        void* pe = dev_alloc(gpus_[0], tensor_bytes(te));
        CK(cudaMemcpyAsync(pe, gf.tensor_data(te), tensor_bytes(te), cudaMemcpyHostToDevice, gpus_[0].s));
        emb_ = {(const uint8_t*) pe, (int) te.type, E, c_.vocab, 0};

        Gpu& glast = gpus_.back();
        set_dev(glast.dev);
        const maya::TensorInfo& ton = *want.at("output_norm.weight");
        if (ton.type != 0) throw std::runtime_error("GGUF: output_norm F32 expected");
        void* pon = dev_alloc(glast, tensor_bytes(ton));
        CK(cudaMemcpyAsync(pon, gf.tensor_data(ton), tensor_bytes(ton), cudaMemcpyHostToDevice, glast.s));
        out_norm_ = (const float*) pon;

        const maya::TensorInfo& tow = *want.at("output.weight");
        expect_shape(tow, {E, c_.vocab});
        if (ling::dense::is_float_type((int) tow.type)) {   // F32 / F16 / BF16 head: Q8_0 rows (ling_dense.hpp)
            note_dense_converted(tow);
            const std::vector<uint8_t> q = ling::dense::to_q8_0((int) tow.type, gf.tensor_data(tow), tow.elements(), (uint64_t) E, tow.name);
            void* pow = dev_alloc(glast, q.size());
            CK(cudaMemcpyAsync(pow, q.data(), q.size(), cudaMemcpyHostToDevice, glast.s));
            CK(cudaStreamSynchronize(glast.s));
            out_w_ = {(const uint8_t*) pow, ling::dense::kQ8_0, E, c_.vocab, iq::row_bytes(ling::dense::kQ8_0, E)};
        } else {
            if (!iq::mv_supported((int) tow.type))
                throw std::runtime_error("GGUF: output.weight type " + std::string(tow.type_name()) + " not supported");
            void* pow = dev_alloc(glast, tensor_bytes(tow));
            CK(cudaMemcpyAsync(pow, gf.tensor_data(tow), tensor_bytes(tow), cudaMemcpyHostToDevice, glast.s));
            out_w_ = {(const uint8_t*) pow, (int) tow.type, E, c_.vocab, iq::row_bytes((int) tow.type, E)};
        }
    }

    // Load trunk layers in parallel across GPUs (1 thread per GPU)
    layers_.resize((size_t) c.n_layers);
    if (ngpu > 1) {
        std::vector<std::thread> lthreads;
        std::mutex err_mu;
        std::string load_err;
        for (int gi = 0; gi < ngpu; ++gi) {
            lthreads.emplace_back([&, gi] {
                try {
                    Gpu& gp = gpus_[(size_t) gi];
                    (void) sys::pin_thread_to_numa_node(cpu_topo_, gp.numa_node);
                    for (int il = gp.l0; il < gp.l1; ++il) {
                        Layer& l = layers_[(size_t) il];
                        l.dev_idx = gi;
                        l.kda = c.kda[il];
                        load_layer_weights(l, il, gp, gf, want);
                    }
                    set_dev(gp.dev);
                    CK(cudaStreamSynchronize(gp.s));
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (load_err.empty()) load_err = e.what();
                }
            });
        }
        for (auto& th : lthreads) th.join();
        if (!load_err.empty()) throw std::runtime_error(load_err);
    } else {
        Gpu& gp = gpus_[0];
        for (int il = gp.l0; il < gp.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            l.dev_idx = 0;
            l.kda = c.kda[il];
            load_layer_weights(l, il, gp, gf, want);
        }
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }

    max_blob_ = 0;
    int quant_tg = -1, quant_td = -1;
    std::string quant_mix;   // (the layers whose up's type is not the gate's, and that type: restore / calibration keys)
    for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
        Layer& l = layers_[(size_t) il];
        const std::string b = "blk." + std::to_string(il) + ".";
        const maya::TensorInfo& tg = *want.at(b + "ffn_gate_exps.weight");
        const maya::TensorInfo& tu = *want.at(b + "ffn_up_exps.weight");
        const maya::TensorInfo& td = *want.at(b + "ffn_down_exps.weight");
        expect_shape(tg, {E, FE, c.n_expert});
        expect_shape(tu, {E, FE, c.n_expert});
        expect_shape(td, {FE, E, c.n_expert});
        // (gate and up of different types - Maya-M / Maya-L give a few layers a larger up: the kernels' two passes,
        //  the gate's sums then the up's; such a layer's experts never take the CPU lane, which has one type for both)
        if (!iq::expert_supported((int) tg.type) || !iq::expert_supported((int) tu.type) ||
            !iq::down_supported((int) td.type))
            throw std::runtime_error("GGUF: " + b + "expert type not supported");
        if (tg.type != tu.type) {
            if (FE > E)   // (the prompt sets keep the gate's F32 sums in their down output's rows: n_ff <= n_embd)
                throw std::runtime_error("GGUF: " + b + "gate and up expert types differ (n_ff > n_embd)");
            quant_mix += b + std::to_string((int) tu.type) + ";";
        }
        l.etg = (int) tg.type;
        l.etu = (int) tu.type;
        l.etd = (int) td.type;
        quant_tg = l.etg;
        quant_td = l.etd;
        l.eg_ld = iq::row_bytes(l.etg, E);
        l.eu_ld = iq::row_bytes(l.etu, E);
        l.ed_ld = iq::row_bytes(l.etd, FE);
        l.eg_stride = l.eg_ld * (size_t) FE;
        l.eu_stride = l.eu_ld * (size_t) FE;
        l.ed_stride = l.ed_ld * (size_t) E;
        l.gate_file_off = gf.tensor_file_offset(tg);
        l.up_file_off = gf.tensor_file_offset(tu);
        l.down_file_off = gf.tensor_file_offset(td);
        l.gate_file = gf.file_of(tg);
        l.up_file = gf.file_of(tu);
        l.down_file = gf.file_of(td);
        l.tr[0] = 0;
        l.tr[1] = align256(l.eg_stride);
        l.tr[2] = align256(l.tr[1] + l.eu_stride);
        l.blob = align256(l.tr[2] + l.ed_stride);
        max_blob_ = std::max(max_blob_, l.blob);
    }

    // Verify loaded expert quant formats against ggml-cpu at first use
    if (quant_tg >= 0) {
        std::string vmsg;
        bool ok_g = par::verify_format_once(quant_tg, vmsg);
        std::fprintf(stderr, "ling cpu-check: %s (%s)\n", vmsg.c_str(), ok_g ? "exact" : "ggml-fallback");
        if (quant_td != quant_tg) {
            bool ok_d = par::verify_format_once(quant_td, vmsg);
            std::fprintf(stderr, "ling cpu-check: %s (%s)\n", vmsg.c_str(), ok_d ? "exact" : "ggml-fallback");
        }
    }

    // ---- The draft block's expert geometry, before any VRAM is handed out ----
    // (its expert blob is larger than the trunk's - the block keeps the file's Q4_K where the trunk runs IQ - so
    //  the fetch stage is sized with it, and a --mtp-ram plan knows what its expert tier would have asked for)
    size_t mtp_blob = 0, mtp_exp_bytes = 0;
    bool mtp_experts = false;
    if (o_.load_mtp && c.n_nextn >= 1 && !mtp_want.empty()) {
        const maya::TensorInfo& tg = *mtp_want.at(mtp_prefix + "ffn_gate_exps.weight");
        const maya::TensorInfo& tu = *mtp_want.at(mtp_prefix + "ffn_up_exps.weight");
        const maya::TensorInfo& td = *mtp_want.at(mtp_prefix + "ffn_down_exps.weight");
        expect_shape(tg, {E, FE, c.n_expert});
        expect_shape(tu, {E, FE, c.n_expert});
        expect_shape(td, {FE, E, c.n_expert});
        if (!iq::expert_supported((int) tg.type) || !iq::expert_supported((int) tu.type) ||
            !iq::down_supported((int) td.type))
            throw std::runtime_error("GGUF: " + mtp_prefix + "expert type not supported");
        if (tg.type != tu.type) {   // (as the trunk's layers: two passes on the GPU, never the CPU lane)
            if (FE > E)
                throw std::runtime_error("GGUF: " + mtp_prefix + "gate and up expert types differ (n_ff > n_embd)");
            quant_mix += mtp_prefix + std::to_string((int) tu.type) + ";";
        }
        Layer& m = mtp_.layer;
        m.etg = (int) tg.type;
        m.etu = (int) tu.type;
        m.etd = (int) td.type;
        m.eg_ld = iq::row_bytes(m.etg, E);
        m.eu_ld = iq::row_bytes(m.etu, E);
        m.ed_ld = iq::row_bytes(m.etd, FE);
        m.eg_stride = m.eg_ld * (size_t) FE;
        m.eu_stride = m.eu_ld * (size_t) FE;
        m.ed_stride = m.ed_ld * (size_t) E;
        m.gate_file_off = gf.tensor_file_offset(tg);
        m.up_file_off = gf.tensor_file_offset(tu);
        m.down_file_off = gf.tensor_file_offset(td);
        m.gate_file = gf.file_of(tg);
        m.up_file = gf.file_of(tu);
        m.down_file = gf.file_of(td);
        m.tr[0] = 0;
        m.tr[1] = align256(m.eg_stride);
        m.tr[2] = align256(m.tr[1] + m.eu_stride);
        m.blob = align256(m.tr[2] + m.ed_stride);
        mtp_blob = m.blob;
        mtp_exp_bytes = m.blob * (size_t) c.n_expert;
        mtp_experts = true;
    }

    // Allocate trunk decode + window + prefill scratch BEFORE MTP load so trunk plan is 100% invariant to --mtp!
    const size_t reserve_b = o_.reserve_gb > 0.0 ? (size_t) (o_.reserve_gb * (double) (1ULL << 30)) : 0u;
    int P = std::max(1, std::min(o_.prefill_chunk, o_.ctx));
    if (o_.repeatable) {
        P = std::min(P, 512);
    } else {
        size_t min_free_b = (size_t) -1;
        for (const auto& gp : gpus_) {
            set_dev(gp.dev);
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                const size_t eff = fb > reserve_b ? fb - reserve_b : 0u;
                min_free_b = std::min(min_free_b, eff);
            }
        }
        if (min_free_b < (size_t) 3ULL << 30) P = std::min(P, 128);
        else if (min_free_b < (size_t) 6ULL << 30) P = std::min(P, 256);
        else if (min_free_b < (size_t) 10ULL << 30) P = std::min(P, 512);
        else if (min_free_b < (size_t) 14ULL << 30) P = std::min(P, 1024);
    }
    const size_t mla_part_b = std::max(glmd::mla_dec_part_bytes(H), k::mla_dec_wmma_part_bytes(H, win_cap_));
    const size_t max_w16_elems = std::max<size_t>(
        {(size_t) H * c.qk_head * (size_t) E, (size_t) c.n_ff * (size_t) E, (size_t) H * (size_t) KL * c.qk_nope,
         (size_t) H * (size_t) c.v_head * (size_t) KL, (size_t) DI * (size_t) E});
    // Always allocate Wcap = win_cap (~18 MiB at 4) so prompt lookup works without MTP and trunk VRAM plan is
    // MTP-invariant!  (win_cap 8 with --lookup-maxk above 3: about twice that, the expert pool takes what is left)
    const int Wcap = win_cap_;
    static_assert(kMaxWinCap <= k::kStepWinMax, "set_step_win takes a window's tokens");
    if (Wcap > kMaxWin && Wcap * c.n_used > rpk_cap_)   // (4 rows: the pack as before)
        throw std::runtime_error("a window of " + std::to_string(Wcap) + " rows x " + std::to_string(c.n_used) +
                                 " experts exceeds the route pack (" + std::to_string(rpk_cap_) + ")");
    // (--pf-scratch-borrow: the large prompt buffers are only sized here - pf_lend_sz, in pf_scratch_point's order -
    //  and lent from the pool's tail for each prompt; the drafter's catch-up buffers join the loan on the last GPU)
    const bool will_mtp = o_.load_mtp && c.n_nextn >= 1 && !mtp_want.empty();
    const bool lend_scratch = o_.pf_scratch_borrow && !o_.repeatable && !o_.lane_parity;
    for (int gi = 0; gi < ngpu; ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        set_dev(gp.dev);
        ledger_tag_ = "Decode-/Fensterpuffer, Fetch-Stage, Tabellen";
        gp.x = (float*) dev_alloc(gp, (size_t) Wcap * E * 4);
        gp.cur = (float*) dev_alloc(gp, (size_t) Wcap * E * 4);
        gp.out = (float*) dev_alloc(gp, (size_t) Wcap * E * 4);
        gp.hn = (float*) dev_alloc(gp, (size_t) E * 4);
        gp.xq = (int8_t*) dev_alloc(gp, (size_t) Wcap * E);
        gp.xd = (float*) dev_alloc(gp, (size_t) Wcap * (E / 32) * 4);
        gp.xq2 = (int8_t*) dev_alloc(gp, (size_t) Wcap * std::max(DI, H * c.v_head));
        gp.xd2 = (float*) dev_alloc(gp, (size_t) Wcap * (std::max(DI, H * c.v_head) / 32) * 4);
        gp.q = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.k = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.v = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.qc = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.kc = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.vc = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.f = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.g2 = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.g1 = (float*) dev_alloc(gp, (size_t) Wcap * DI * 4);
        gp.beta = (float*) dev_alloc(gp, (size_t) Wcap * H * 4);
        gp.raw_o = (float*) dev_alloc(gp, (size_t) DI * 4);
        gp.qm = (float*) dev_alloc(gp, (size_t) Wcap * H * c.qk_head * 4);
        gp.kvall = (float*) dev_alloc(gp, (size_t) Wcap * (KL + R) * 4);
        gp.q_abs = (float*) dev_alloc(gp, (size_t) Wcap * H * KL * 4);
        gp.ctxo = (float*) dev_alloc(gp, (size_t) Wcap * H * KL * 4);
        gp.o128 = (float*) dev_alloc(gp, (size_t) Wcap * H * c.v_head * 4);
        gp.gate = (float*) dev_alloc(gp, (size_t) Wcap * H * 4);
        gp.q8n = (int8_t*) dev_alloc(gp, (size_t) Wcap * H * c.qk_nope);
        gp.d8n = (float*) dev_alloc(gp, (size_t) Wcap * H * (c.qk_nope / 32) * 4);
        gp.q8c = (int8_t*) dev_alloc(gp, (size_t) Wcap * H * KL);
        gp.d8c = (float*) dev_alloc(gp, (size_t) Wcap * H * (KL / 32) * 4);
        gp.mla_part = (float*) dev_alloc(gp, mla_part_b);
        gp.gu = (float*) dev_alloc(gp, (size_t) Wcap * std::max(2 * c.n_ff, 2 * c.n_ff_shexp) * 4);
        const size_t eh_rows = (size_t) Wcap * 16;
        gp.eh = (float*) dev_alloc(gp, std::max(eh_rows * (size_t) FE, (size_t) Wcap * c.n_ff) * 4);
        gp.shact = (float*) dev_alloc(gp, (size_t) Wcap * c.n_ff_shexp * 4);
        gp.part = (float*) dev_alloc(gp, eh_rows * (size_t) E * 4);
        gp.shout = (float*) dev_alloc(gp, (size_t) Wcap * E * 4);
        gp.moe = (float*) dev_alloc(gp, (size_t) Wcap * E * 4);
        gp.rlog = (float*) dev_alloc(gp, (size_t) Wcap * c.n_expert * 4);
        gp.d_w = (float*) dev_alloc(gp, (size_t) Wcap * 16 * 4);
        gp.d_ids = (int*) dev_alloc(gp, (size_t) Wcap * 16 * 4);
        gp.d_route_err = (int*) dev_alloc(gp, sizeof(int));
        gp.h_route_err = (int*) host_alloc(gp, sizeof(int));
        *gp.h_route_err = 0;
        CK(cudaMemsetAsync(gp.d_route_err, 0, sizeof(int), gp.s));
        gp.h_stats = (unsigned long long*) host_alloc(gp, 8 * sizeof(unsigned long long));
        gp.d_plan = (unsigned long long*) dev_alloc(gp, (size_t) 16 * sizeof(unsigned long long));
        gp.d_cpu_out = (float*) dev_alloc(gp, (size_t) Wcap * E * 4);
        gp.ehq = (int8_t*) dev_alloc(gp, std::max(eh_rows * (size_t) FE, (size_t) Wcap * c.n_ff));
        gp.ehd = (float*) dev_alloc(gp, (std::max(eh_rows * (size_t) FE, (size_t) Wcap * c.n_ff) / 32) * 4);
        gp.shq = (int8_t*) dev_alloc(gp, (size_t) Wcap * c.n_ff_shexp);
        gp.shd = (float*) dev_alloc(gp, (size_t) Wcap * (c.n_ff_shexp / 32) * 4);
        gp.x2q = (int8_t*) dev_alloc(gp, (size_t) 2 * Wcap * E);
        gp.x2d = (float*) dev_alloc(gp, (size_t) 2 * Wcap * (E / 32) * 4);
        gp.grp_ptr = (unsigned long long*) dev_alloc(gp, (size_t) Wcap * 16 * sizeof(unsigned long long));
        gp.grp_start = (int*) dev_alloc(gp, (size_t) (Wcap * 16 + 1) * sizeof(int));
        gp.grp_ent = (int*) dev_alloc(gp, (size_t) Wcap * 16 * sizeof(int));
        gp.n_groups = (int*) dev_alloc(gp, sizeof(int));
        gp.d_pos_win = (int*) dev_alloc(gp, (size_t) Wcap * sizeof(int));
        gp.h_pos_win = (int*) host_alloc(gp, (size_t) Wcap * sizeof(int));
        gp.d_tok_win = (int*) dev_alloc(gp, (size_t) Wcap * sizeof(int));
        gp.h_tok_win = (int*) host_alloc(gp, (size_t) Wcap * sizeof(int));
        gp.d_route_win = dev_alloc(gp, k::RoutePackWin::bytes(rpk_cap_));
        gp.h_route_win = host_alloc(gp, k::RoutePackWin::bytes(rpk_cap_));
        if (gi == ngpu - 1) {
            gp.logits = (float*) dev_alloc(gp, (size_t) Wcap * c_.vocab * 4);
            gp.d_top = (float*) dev_alloc(gp, 2 * sizeof(float));
            gp.d_arg_val = (float*) dev_alloc(gp, 256 * sizeof(float));
            gp.d_arg_idx = (int*) dev_alloc(gp, 128 * sizeof(int));
            gp.d_arg_out = (int*) dev_alloc(gp, sizeof(int));
            gp.h_arg_out = (int*) host_alloc(gp, sizeof(int));
            gp.d_arg_rows = (int*) dev_alloc(gp, (size_t) Wcap * sizeof(int));
            gp.h_arg_rows = (int*) host_alloc(gp, (size_t) Wcap * sizeof(int));
            gp.d_top_pair = (float*) dev_alloc(gp, 2 * sizeof(float));
            gp.h_top_pair = (float*) host_alloc(gp, 2 * sizeof(float));
        }
        gp.d_step = (int*) dev_alloc(gp, k::kStepInts * sizeof(int));
        gp.d_iota = (int*) dev_alloc(gp, (size_t) o_.ctx * sizeof(int));
        k::fill_iota(gp.d_iota, o_.ctx, gp.s);
        k::mla_dec_wmma_init();

        gp.fxs.eptr = (unsigned long long*) dev_alloc(gp, (size_t) c.n_expert * sizeof(unsigned long long));
        gp.fxs.who = (int*) dev_alloc(gp, (size_t) Wcap * 16 * sizeof(int));
        gp.fxs.src = (unsigned long long*) dev_alloc(gp, (size_t) Wcap * 16 * sizeof(unsigned long long));
        gp.fxs.dst = (unsigned long long*) dev_alloc(gp, (size_t) Wcap * 16 * sizeof(unsigned long long));
        gp.fxs.nf = (unsigned*) dev_alloc(gp, sizeof(unsigned));
        gp.fxs.n_stage = std::max(c.n_used * 2, 16);
        // (one stage slot per expert blob: the draft block's blob is larger than the trunk's, and a stage slot
        //  must hold it whole - the slots are laid out at fl.blob's stride, not at the trunk's)
        gp.fxs.stage = (uint8_t*) dev_alloc(gp, (size_t) gp.fxs.n_stage * std::max(max_blob_, mtp_blob));
        gp.fxs.stats = (unsigned long long*) dev_alloc(gp, 8 * sizeof(unsigned long long));
        CK(cudaMemsetAsync(gp.fxs.stats, 0, 8 * sizeof(unsigned long long), gp.s));
        if (o_.promote_async > 0) {   // (before the expert pool is sized: the pool takes what is left)
            const int nb = o_.promote_async;
            ledger_tag_ = "Promote-Puffer (--promote-async)";
            gp.pa_buf = (uint8_t*) dev_alloc(gp, (size_t) nb * max_blob_);
            ledger_tag_ = "Decode-/Fensterpuffer, Fetch-Stage, Tabellen";
            gp.h_pa_vals = (int*) host_alloc(gp, (size_t) nb * 2 * sizeof(int));
            gp.pa_done.assign((size_t) nb, nullptr);
            gp.pa_free.assign((size_t) nb, nullptr);
            for (int b = 0; b < nb; ++b) {
                CK(cudaEventCreateWithFlags(&gp.pa_done[(size_t) b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&gp.pa_free[(size_t) b], cudaEventDisableTiming));
            }
            gp.pa_pool.init(nb);
            gp.pa_pending.clear();
        }

        gp.d_route_pack = (k::RoutePack*) dev_alloc(gp, sizeof(k::RoutePack));
        gp.h_route_pack = (k::RoutePack*) host_alloc(gp, sizeof(k::RoutePack));
        gp.h_neg1 = (int*) host_alloc(gp, sizeof(int));
        *gp.h_neg1 = -1;
        gp.h_step = (int*) host_alloc(gp, 3 * sizeof(int));
        gp.h_ids = (int*) host_alloc(gp, (size_t) Wcap * 16 * sizeof(int));
        gp.h_w = (float*) host_alloc(gp, (size_t) Wcap * 16 * sizeof(float));
        gp.h_who = (int*) host_alloc(gp, (size_t) Wcap * 16 * sizeof(int));
        gp.h_cur = (float*) host_alloc(gp, (size_t) Wcap * E * 4);
        gp.h_cpu_out = (float*) host_alloc(gp, (size_t) Wcap * E * 4);
        gp.h_top = (float*) host_alloc(gp, 2 * sizeof(float));
        if (ngpu > 1) gp.h_xfer = (float*) host_alloc(gp, (size_t) P * (size_t) E * 4);

        if (P > 1) {
            ledger_tag_ = "Prefill-Scratch (klein)";
            // (a large prompt buffer: an allocation, or with --pf-scratch-borrow only its size, for the loan)
            auto pf_big = [&](size_t bytes) -> void* {
                if (lend_scratch) {
                    gp.pf_lend_sz.push_back(bytes);
                    return nullptr;
                }
                ledger_tag_ = "Prefill-Scratch (gross)";
                void* r = dev_alloc(gp, bytes);
                ledger_tag_ = "Prefill-Scratch (klein)";
                return r;
            };
            gp.pf_cap = P;
            gp.pf_tok_ids = (int*) dev_alloc(gp, (size_t) P * sizeof(int));
            gp.pf_x = (float*) pf_big((size_t) P * E * 4);
            if (ngpu >= 2) gp.pf_pipe_x = (float*) pf_big((size_t) P * E * 4);
            else if (lend_scratch) gp.pf_lend_sz.push_back(0);
            gp.pf_cur = (float*) pf_big((size_t) P * E * 4);
            gp.pf_out = (float*) pf_big((size_t) P * E * 4);
            gp.pf_moe = (float*) pf_big((size_t) P * E * 4);
            gp.pf_x16 = (uint16_t*) pf_big((size_t) P * std::max({DI, c.n_ff, H * c.v_head}) * sizeof(uint16_t));
            gp.pf_w16 = (uint16_t*) pf_big(max_w16_elems * sizeof(uint16_t));
            const size_t kda_b = (size_t) P * ((size_t) 8 * DI + (size_t) H) * 4 + 4096;
            const size_t mla_b_old = (size_t) P * ((size_t) H * c.qk_head * 6 + (size_t) (KL + R) * 4 +
                                                   (size_t) H * KL * 10 + (size_t) H * c.v_head * 4 + (size_t) H * 4) +
                                     4096;
            const size_t bq_max = (size_t) std::min(P, 256);
            const size_t bk_max = 1024;
            const size_t mla_b_tiled =
                (size_t) P * ((size_t) H * c.qk_head * 4 + (size_t) (KL + R) * 4 + (size_t) H * 4 +
                              (size_t) H * (size_t) (c.qk_nope + R) * 2 + (size_t) H * c.v_head * 4 + (size_t) H * 8) +
                (size_t) H * KL * (size_t) (c.qk_nope + c.v_head) * 2 +
                bk_max * ((size_t) KL * 2 + (size_t) H * (size_t) (c.qk_nope + c.v_head) * 2) +
                (size_t) H * bq_max * bk_max * 6 + 65536;
            const size_t mla_b = std::max(mla_b_old, mla_b_tiled);
            const size_t ffn_b = (size_t) P * (size_t) 2 * std::max(c.n_ff, c.n_ff_shexp) * 4 + 4096;
            const size_t moe_b = (size_t) P * ((size_t) c.n_expert * 4 + (size_t) c.n_used * FE * 2 +
                                               (size_t) c.n_used * E * 4) +
                                 4096;
            gp.pf_tmp_bytes = std::max({kda_b, mla_b, ffn_b, moe_b});
            gp.pf_tmp = (float*) pf_big(gp.pf_tmp_bytes);
            gp.pf_ids = (int*) dev_alloc(gp, (size_t) P * c.n_used * sizeof(int));
            gp.pf_w = (float*) dev_alloc(gp, (size_t) P * c.n_used * sizeof(float));
            gp.pf_bounds = (int*) dev_alloc(gp, (size_t) (c.n_expert + 1) * sizeof(int));
            gp.pf_tok = (int*) dev_alloc(gp, (size_t) P * c.n_used * sizeof(int));
            gp.pf_row_of = (int*) dev_alloc(gp, (size_t) P * c.n_used * sizeof(int));
            gp.d_max_rows = (int*) dev_alloc(gp, sizeof(int));
            gp.h_max_rows = (int*) host_alloc(gp, sizeof(int));
            for (int b = 0; b < 2; ++b) {
                gp.pf_pmap[b] = (int*) dev_alloc(gp, (size_t) c.n_expert * sizeof(int));
                gp.pf_stage[b] = (uint8_t*) pf_big((size_t) kPfBatch * max_blob_);
                gp.h_pf_stage[b] = (uint8_t*) host_alloc(gp, (size_t) kPfBatch * max_blob_);
            }
            for (int r = 0; r < kPfPmapRing; ++r) {
                gp.h_pf_pmap[r] = (int*) host_alloc(gp, (size_t) c.n_expert * sizeof(int));
            }
            if (lend_scratch) {
                // (the drafter's catch-up on the last GPU: the device stage of mtp_stage_alloc, or the host mirror's
                //  four tiles of mtp_prefill_prompt - one prompt uses one of them, so the larger is lent)
                size_t mtp_part = 0;
                if (will_mtp && gi == ngpu - 1) {
                    const size_t pd = (size_t) P, e = (size_t) E;
                    const size_t host_tiles =
                        vram_plan::carve({pd * 2 * e * 4, pd * 2 * e * 2, pd * e * 4, pd * e * 4}).total;
                    const size_t dev_stage =   // (mtp_stage_alloc's pieces, in its order, each 256-aligned)
                        vram_plan::carve({pd * e * 4, pd * e * 4, pd * e * 4, pd * e * 4, pd * 2 * e * 4, pd * 2 * e * 2,
                                          pd * e * 2, pd * ((size_t) KL + (size_t) R) * 4}).total;
                    mtp_part = std::max(dev_stage, host_tiles);
                }
                gp.pf_lend_sz.push_back(mtp_part);
                gp.pf_lend_mtp_bytes = mtp_part;
                gp.pf_lend_bytes = vram_plan::carve(gp.pf_lend_sz).total;
            }
        }
        CK(cudaStreamSynchronize(gp.s));
    }

    // ---- Plan per-expert VRAM tier for TRUNK layers FIRST (100% invariant to --mtp) ----
    const size_t lat_row_bytes = o_.kv_q8 ? (size_t) KL + (size_t) (KL / 32) * 2 : (size_t) KL * sizeof(uint16_t);
    const size_t kv_per_mla = (size_t) o_.ctx * (lat_row_bytes + (size_t) R * sizeof(uint16_t));
    const size_t kda_per_layer = ((size_t) 3 * (size_t) (c.d_conv - 1) * (size_t) DI +
                                  (size_t) H * (size_t) c.kda_head * (size_t) c.kda_head) *
                                 sizeof(float);
    // (--mtp-ram: what the draft block still loads into VRAM - every tensor of its block except the three expert
    //  tensors, plus its one MLA layer of KV - and a 0.25 GiB margin. Its expert tier gets no VRAM then, and the
    //  difference to the 1.25 GiB headroom is handed to the trunk below.)
    // (--decode-slack-mib N: the last planner leaves N MiB instead - ling_vram_plan.hpp's headroom; -1: as before)
    double mtp_ram_headroom = 1.25 * (double) (1ULL << 30);
    uint64_t mtp_dense = 0;
    if (mtp_experts) {
        const std::string ge = mtp_prefix + "ffn_gate_exps.weight";
        const std::string ue = mtp_prefix + "ffn_up_exps.weight";
        const std::string de = mtp_prefix + "ffn_down_exps.weight";
        for (const auto& tv : mtp_want) {
            if (tv.first == ge || tv.first == ue || tv.first == de) continue;
            mtp_dense += tensor_bytes(*tv.second);
        }
        mtp_dense += kv_per_mla;   // (this block's one MLA layer: lat + k_pe, as load_layer_weights allocates them)
    }
    const vram_plan::Headroom plan_hr =
        vram_plan::headroom(mtp_experts, o_.mtp_ram, (double) mtp_dense, o_.decode_slack_mib);
    if (mtp_experts && !o_.mtp_ram)   // (--vram-ledger: what --mtp-ram would hand the trunk instead)
        ledger_mtp_ram_gain_ =
            plan_hr.trunk - vram_plan::headroom(true, true, (double) mtp_dense, o_.decode_slack_mib).trunk;
    if (o_.mtp_ram && mtp_experts) {
        mtp_ram_headroom = plan_hr.trunk;
        std::fprintf(stderr,
                     "ling mtp: --mtp-ram: experts (%.2f GiB) out of VRAM, %.2f GiB of the 1.25 GiB headroom stays "
                     "for the trunk (dense+KV %.2f GiB, margin 0.25 GiB)\n",
                     (double) mtp_exp_bytes / (double) (1ULL << 30),
                     (1.25 * (double) (1ULL << 30) - mtp_ram_headroom) / (double) (1ULL << 30),
                     (double) mtp_dense / (double) (1ULL << 30));
    }
    std::vector<size_t> gpu_vram_used((size_t) ngpu, 0);
    size_t total_vram_experts = 0, total_experts = 0;
    double total_kv_b = 0.0;
    for (int gi = 0; gi < ngpu; ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        set_dev(gp.dev);
        size_t free_b = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b, &total_b));
        // (--pf-scratch-borrow: the prompt scratch is lent from this pool's tail only when the pool cannot hold all of
        //  this GPU's experts and is at least 4x the loan - else it is allocated here, before the pool, as before)
        if (gp.pf_lend_bytes > 0) {
            size_t moe_all = 0;
            for (int il = std::max(gp.l0, c.n_dense_lead); il < gp.l1; ++il)
                moe_all += layers_[(size_t) il].blob * (size_t) c.n_expert;
            const size_t eff0 = free_b > reserve_b ? free_b - reserve_b : 0u;
            const double budget0 = o_.expert_vram_gib >= 0.0 ? o_.expert_vram_gib * (double) (1ULL << 30)
                                                             : std::max(0.0, (double) eff0 - plan_hr.trunk);
            if (!vram_plan::lend_ok(budget0, moe_all, gp.pf_lend_bytes)) {
                const size_t mtp_al = gp.pf_lend_mtp_bytes > 0 ? vram_plan::align256(gp.pf_lend_mtp_bytes) : 0;
                ledger_tag_ = "Prefill-Scratch (gross)";
                uint8_t* base = (uint8_t*) dev_alloc(gp, gp.pf_lend_bytes - mtp_al);
                pf_scratch_point(gp, base);
                gp.pf_lend_mtp = nullptr;
                std::fprintf(stderr,
                             "ling vram: --pf-scratch-borrow: GPU%d keeps its prompt scratch (%.2f GiB) in VRAM - the "
                             "pool would hold every expert or be smaller than 4x the loan\n",
                             gp.dev, (double) (gp.pf_lend_bytes - mtp_al) / (double) (1ULL << 30));
                gp.pf_lend_bytes = 0;
                gp.pf_lend_mtp_bytes = 0;
                CK(cudaMemGetInfo(&free_b, &total_b));
            } else {
                std::fprintf(stderr,
                             "ling vram: --pf-scratch-borrow: GPU%d lends %.2f GiB of prompt scratch (the drafter's "
                             "catch-up %.2f GiB of it) from the pool's tail for each prompt; the pool holds it as slots "
                             "meanwhile\n",
                             gp.dev, (double) gp.pf_lend_bytes / (double) (1ULL << 30),
                             (double) gp.pf_lend_mtp_bytes / (double) (1ULL << 30));
            }
        }
        const size_t eff_free_b = free_b > reserve_b ? free_b - reserve_b : 0u;
        size_t gpu_kv_b = 0;
        for (int il = gp.l0; il < gp.l1; ++il) gpu_kv_b += c.kda[il] ? kda_per_layer : kv_per_mla;
        total_kv_b += (double) gpu_kv_b;
        const double used_before_gib = (double) (total_b - free_b) / (double) (1ULL << 30);
        const double kv_gib = (double) gpu_kv_b / (double) (1ULL << 30);
        const double eff_free_gib = (double) eff_free_b / (double) (1ULL << 30);
        // Exact format matched by serve/server.py StrataEngine._context_cost and serve/test_engine_contract.py
        std::fprintf(stderr,
                     "CUDA%d VRAM before the expert pool: used %.2f GiB, free %.2f GiB (reserve %.2f GiB), "
                     "state/KV (%d ctx) %.2f GiB\n",
                     gp.dev, used_before_gib, eff_free_gib, o_.reserve_gb, o_.ctx, kv_gib);

        // Leave 1.25 GiB headroom (includes optional MTP dense+KV ~0.35 GiB on last GPU so MTP never changes trunk plan!)
        // (--mtp-ram: the draft block keeps only its dense tensors and its KV in VRAM - what the file's tensor
        //  sizes bound from above, the conversions to Q8_0 only shrink them - plus a small margin. The headroom
        //  that would have held its expert pool becomes trunk slots on this GPU; an explicit choice, not the
        //  default, so a plan without the flag stays what it always was.)
        const double headroom = plan_hr.trunk;   // (as before without --decode-slack-mib: 1.25 GiB, --mtp-ram above)
        double budget = o_.expert_vram_gib >= 0.0 ? o_.expert_vram_gib * (double) (1ULL << 30)
                                                  : std::max(0.0, (double) eff_free_b - headroom);
        size_t gpu_moe_bytes = 0;
        for (int il = std::max(gp.l0, c.n_dense_lead); il < gp.l1; ++il)
            gpu_moe_bytes += layers_[(size_t) il].blob * (size_t) c.n_expert;
        const double frac = gpu_moe_bytes > 0 ? std::min(1.0, budget / (double) gpu_moe_bytes) : 0.0;
        for (int il = std::max(gp.l0, c.n_dense_lead); il < gp.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            int nr = std::min(c.n_expert, (int) std::floor(frac * c.n_expert));
            while (nr > 0 && (double) nr * (double) l.blob > budget) --nr;
            l.n_res = nr;
            budget -= (double) nr * (double) l.blob;
            l.vram_pool_off = gpu_vram_used[(size_t) gi];
            gpu_vram_used[(size_t) gi] += (size_t) nr * l.blob;
            total_vram_experts += (size_t) nr;
            total_experts += (size_t) c.n_expert;
        }
        gp.vram_pool_bytes = gpu_vram_used[(size_t) gi];
        if (gp.vram_pool_bytes > 0) {
            ledger_tag_ = "Expertenpool (Trunk)";
            gp.vram_pool = (uint8_t*) dev_alloc(gp, gp.vram_pool_bytes);
        }
    }
    total_kv_gb_ = total_kv_b / (double) (1ULL << 30);

    {
        char spb[256];
        std::snprintf(spb, sizeof spb, "ling start-plan: ctx=%d kv=%s trunk_vram_slots=%zu/%zu reserve_gb=%.2f",
                      o_.ctx, o_.kv_q8 ? "q8" : "f16", total_vram_experts, total_experts, o_.reserve_gb);
        start_plan_line_ = spb;
        std::fprintf(stderr, "%s\n", start_plan_line_.c_str());
    }

    // ---- Load optional MTP block AFTER trunk pool planning (NEVER alters trunk kv or trunk n_res!) ----
    if (o_.load_mtp && c.n_nextn >= 1 && !mtp_want.empty()) {
        Gpu& glast = gpus_.back();
        set_dev(glast.dev);
        ledger_tag_ = "MTP-Block dicht + KV";
        size_t mtp_free0 = 0, mtp_total0 = 0;   // (--mtp-ram: what the block's dense side really costs, against the plan)
        if (o_.mtp_ram) CK(cudaMemGetInfo(&mtp_free0, &mtp_total0));
        auto at = [&](const std::string& n) -> const maya::TensorInfo& { return *mtp_want.at(n); };
        auto dev_copy = [&](const maya::TensorInfo& t) -> const uint8_t* {
            void* p = dev_alloc(glast, tensor_bytes(t));
            CK(cudaMemcpyAsync(p, gf.tensor_data(t), tensor_bytes(t), cudaMemcpyHostToDevice, glast.s));
            return (const uint8_t*) p;
        };
        mtp_.enorm = (const float*) dev_copy(at(mtp_prefix + "nextn.enorm.weight"));
        mtp_.hnorm = (const float*) dev_copy(at(mtp_prefix + "nextn.hnorm.weight"));
        mtp_.out_norm = (const float*) dev_copy(at(mtp_prefix + "layer_output_norm.weight"));
        const maya::TensorInfo& teh = at(mtp_prefix + "nextn.eh_proj.weight");
        expect_shape(teh, {2 * E, E});
        if (ling::dense::is_float_type((int) teh.type)) {    // F32 / F16 / BF16: Q8_0 rows (ling_dense.hpp)
            note_dense_converted(teh);
            const std::vector<uint8_t> q = ling::dense::to_q8_0((int) teh.type, gf.tensor_data(teh), teh.elements(), (uint64_t) (2 * E), teh.name);
            void* pq = dev_alloc(glast, q.size());
            CK(cudaMemcpyAsync(pq, q.data(), q.size(), cudaMemcpyHostToDevice, glast.s));
            CK(cudaStreamSynchronize(glast.s));
            mtp_.eh_proj = {(const uint8_t*) pq, ling::dense::kQ8_0, 2 * E, E, iq::row_bytes(ling::dense::kQ8_0, 2 * E)};
        } else {
            if (!iq::mv_supported((int) teh.type))
                throw std::runtime_error("GGUF: " + teh.name + ": type " + std::string(teh.type_name()) + " not supported");
            mtp_.eh_proj = {dev_copy(teh), (int) teh.type, 2 * E, E, iq::row_bytes((int) teh.type, 2 * E)};
        }
        mtp_.layer.dev_idx = ngpu - 1;
        mtp_.layer.kda = false;
        load_layer_weights(mtp_.layer, c.n_layers, glast, gf, mtp_want);
        // (the expert geometry - types, strides, tr, blob - is set above, before the scratch and the trunk pool)
        mtp_.emb_buf = (float*) dev_alloc(glast, (size_t) E * 4);
        mtp_.eh_q = (int8_t*) dev_alloc(glast, (size_t) 2 * E);
        mtp_.eh_d = (float*) dev_alloc(glast, (size_t) (2 * E / 32) * 4);
        mtp_.hring = (float*) dev_alloc(glast, (size_t) MtpWeights::kRing * (size_t) E * sizeof(float));
        CK(cudaMemsetAsync(mtp_.hring, 0, (size_t) MtpWeights::kRing * (size_t) E * sizeof(float), glast.s));
        mtp_.h_tmp = (float*) dev_alloc(glast, (size_t) E * sizeof(float));
        if (o_.mtp_ram) {
            // (--mtp-ram: no expert pool in VRAM at all. The block's experts are packed into the host arena below
            //  like the trunk's non-resident ones - the CPU lane computes them, or the fetch stage copies them
            //  from pinned RAM - and the VRAM they would have taken is in this GPU's trunk slots already.)
            mtp_.layer.n_res = 0;
            size_t free1 = 0, total1 = 0;
            CK(cudaMemGetInfo(&free1, &total1));
            std::fprintf(stderr,
                         "ling mtp: --mtp-ram: no VRAM expert pool for the block (%d experts, %.2f GiB, packed "
                         "into the host tier below); its dense side took %.2f GiB, the plan kept %.2f GiB\n",
                         c.n_expert, (double) mtp_exp_bytes / (double) (1ULL << 30),
                         (double) (mtp_free0 > free1 ? mtp_free0 - free1 : 0) / (double) (1ULL << 30),
                         (1.25 * (double) (1ULL << 30) - mtp_ram_headroom) / (double) (1ULL << 30));
        } else {
            size_t fb = 0, tb = 0;
            CK(cudaMemGetInfo(&fb, &tb));
            const size_t eff_fb = fb > reserve_b ? fb - reserve_b : 0u;
            const double mtp_headroom = plan_hr.last;   // (0.75 GiB as before; --decode-slack-mib: N MiB)
            const double mtp_budget = std::max(0.0, (double) eff_fb - mtp_headroom);
            int mnr = std::min(c.n_expert, (int) std::floor(mtp_budget / (double) mtp_.layer.blob));
            mtp_.layer.n_res = std::max(0, mnr);
            if (mtp_.layer.n_res > 0) {
                ledger_tag_ = "MTP-Expertenpool";
                mtp_.layer.fl.vram = (uint8_t*) dev_alloc(glast, (size_t) mtp_.layer.n_res * mtp_.layer.blob);
                mtp_.layer.vram_pool_off = 0;
            }
        }
        CK(cudaStreamSynchronize(glast.s));
        mtp_loaded_ = true;
    }
    ledger_tag_ = "Slot-Tabellen, Zeiger, Lane (nach dem Plan)";
    for (auto& gp : gpus_) {   // (--vram-ledger: what the last planner left)
        if (!o_.vram_ledger) break;
        set_dev(gp.dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) gp.ledger_plan_free = fb;
    }

    // ---- Derive prefill macro-block size from GPUs' VRAM pool, host RAM, and GGUF expert count ----
    {
        auto macro_bytes_est = [&](int B) -> size_t {
            const size_t x_cnt = (ngpu >= 2 && !o_.ep_prefill) ? 4u : 3u;
            return align256((size_t) B * E * sizeof(float)) * x_cnt +
                   align256((size_t) B * c.n_used * sizeof(int)) * 3 +
                   align256((size_t) B * c.n_used * sizeof(float)) + 2048;
        };
        size_t min_pool = gpus_[0].vram_pool_bytes;
        for (int gi = 1; gi < ngpu; ++gi) min_pool = std::min(min_pool, gpus_[(size_t) gi].vram_pool_bytes);
        const int exp_sat = std::max(P, 256 * c.n_expert / std::max(1, c.n_used));
        const int auto_cap = std::min(o_.ctx, exp_sat);
        int derived = P;
        if (o_.repeatable) {
            derived = P;
        } else if (o_.prefill_block > 0) {
            derived = std::max(P, std::min(o_.prefill_block, std::max(P, o_.ctx)));
        } else if (min_pool > 0) {
            const uint64_t avail_r = hy4::ram_available();
            const size_t host_cap = avail_r > 0 ? (size_t) std::min<uint64_t>(avail_r / 256, 64ULL << 20) : (8ULL << 20);
            int b = P;
            while (b <= auto_cap / 2) {
                const int next_b = b * 2;
                const size_t need_v = macro_bytes_est(next_b);
                const size_t need_h = (size_t) next_b * (size_t) c.n_used * (sizeof(int) + sizeof(float)) * (size_t) ngpu;
                if (need_v * 4 <= min_pool && need_h <= host_cap) {
                    b = next_b;
                } else {
                    break;
                }
            }
            derived = b;
        }
        prefill_block_ = derived;
        for (int gi = 0; gi < ngpu; ++gi) {
            Gpu& gp = gpus_[(size_t) gi];
            set_dev(gp.dev);
            gp.h_pf_cap = std::max(P, prefill_block_);
            gp.h_pf_ids = (int*) host_alloc(gp, (size_t) gp.h_pf_cap * c.n_used * sizeof(int));
            gp.h_pf_w = (float*) host_alloc(gp, (size_t) gp.h_pf_cap * c.n_used * sizeof(float));
        }
    }

    // ---- Load optional binary expert placement profile ("LNGP", refuses mismatched expert count) ----
    sys::ExpertProfile profile;
    bool has_profile = false;
    std::string prof_path = o_.profile_path;
    if (!o_.no_profile && prof_path.empty()) {
        if (const char* ep = std::getenv("LING_PROFILE")) {
            prof_path = ep;
        } else if (std::filesystem::exists("data/expert-profile-ling32.bin")) {
            prof_path = "data/expert-profile-ling32.bin";
        }
    }
    if (!o_.no_profile && !prof_path.empty()) {
        std::string perr;
        if (!profile.load(prof_path, c.n_layers - c.n_dense_lead, c.n_expert, perr)) {
            throw std::runtime_error("maya-ling: " + perr);
        }
        has_profile = true;
        std::fprintf(stderr, "ling profile: loaded %s (%u moe layers x %u experts)\n",
                     prof_path.c_str(), profile.n_moe_layers, profile.n_expert);
    }
    if (!o_.profile_out.empty() && o_.profile_accumulate > 0.0) {
        // (--profile-accumulate: the base is what --profile-out holds now - that is what a save replaces; without a
        //  usable file there, the profile this run was placed with; else nothing)
        std::string berr;
        const int n_main = c.n_layers - c.n_dense_lead;
        std::error_code bec;
        if (std::filesystem::exists(o_.profile_out, bec) && profile_base_.load(o_.profile_out, n_main, c.n_expert, berr)) {
            std::fprintf(stderr, "ling profile: --profile-accumulate base %s (half-life %.0f tokens)\n",
                         o_.profile_out.c_str(), o_.profile_accumulate);
        } else {
            profile_base_ = sys::ExpertProfile{};
            if (!berr.empty()) std::fprintf(stderr, "ling profile: --profile-accumulate ignores %s\n", berr.c_str());
            if (has_profile) {
                profile_base_ = profile;
                std::fprintf(stderr, "ling profile: --profile-accumulate base %s (the placement profile)\n",
                             prof_path.c_str());
            } else {
                std::fprintf(stderr, "ling profile: --profile-accumulate starts empty\n");
            }
        }
    }

    // ---- Plan RAM vs NVMe SSD expert tiers (MADV_NOHUGEPAGE, 8 GiB RAM spare, O_DIRECT fallback) ----
    struct PackTask {
        Layer* l;
        const maya::TensorInfo *tg, *tu, *td;
        int il;
        int moe_idx;
        uint64_t min_off;
        int file_idx;   // the shard of tg (split GGUF)
    };
    std::vector<PackTask> tasks;
    for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const maya::TensorInfo* tg = want.at(b + "ffn_gate_exps.weight");
        const maya::TensorInfo* tu = want.at(b + "ffn_up_exps.weight");
        const maya::TensorInfo* td = want.at(b + "ffn_down_exps.weight");
        tasks.push_back({&layers_[(size_t) il], tg, tu, td, il, il - c.n_dense_lead, gf.tensor_file_offset(*tg),
                         gf.file_of(*tg)});
    }
    if (mtp_loaded_) {
        const maya::TensorInfo* tg = mtp_want.at(mtp_prefix + "ffn_gate_exps.weight");
        const maya::TensorInfo* tu = mtp_want.at(mtp_prefix + "ffn_up_exps.weight");
        const maya::TensorInfo* td = mtp_want.at(mtp_prefix + "ffn_down_exps.weight");
        tasks.push_back({&mtp_.layer, tg, tu, td, c.n_layers, c.n_layers - c.n_dense_lead, gf.tensor_file_offset(*tg),
                         gf.file_of(*tg)});
    }

    // Sort tasks in ascending file-offset order for sequential file-order warm-up!
    std::vector<size_t> file_order(tasks.size());
    std::iota(file_order.begin(), file_order.end(), 0);
    std::sort(file_order.begin(), file_order.end(),
              [&](size_t a, size_t b) {
                  return std::make_pair(tasks[a].file_idx, tasks[a].min_off) <
                         std::make_pair(tasks[b].file_idx, tasks[b].min_off);   // (per shard, then offset)
              });

    const uint64_t avail_ram = hy4::ram_available();
    const uint64_t total_ram = hy4::ram_total();
    const uint64_t ram_spare = 8ULL << 30;
    uint64_t ram_budget_bytes = (avail_ram > ram_spare) ? (avail_ram - ram_spare) : 0ULL;
    if (o_.ram_cap_gib >= 0.0) {
        const uint64_t cap_b = (uint64_t) (o_.ram_cap_gib * (double) (1ULL << 30));
        ram_budget_bytes = (avail_ram > 0) ? std::min(ram_budget_bytes, cap_b) : cap_b;
    }

    size_t planned_ram_bytes = 0, planned_ssd_bytes = 0;
    size_t ram_slots_cnt = 0, ssd_slots_cnt = 0;
    bool any_ssd = false;

    // The CPU lane's formats, for a layer with experts outside VRAM: the gate's and the down's types - and with
    // --lane-mixed its up's too, the up's own rows (CpuExperts::init(tg, tu, td)).  A mixed layer without that option,
    // or whose two types this build has no rows for, keeps the GPU fetch from pinned RAM, as before.
    for (size_t idx : file_order) {
        Layer& l = *tasks[idx].l;
        if (l.n_res == c.n_expert || (l.mixed_gu() && !o_.lane_mixed)) continue;
        std::string err;
        if (l.cex.init(l.etg, l.mixed_gu() ? l.etu : 0, l.etd, E, FE, err)) continue;
        if (!l.mixed_gu())
            throw std::runtime_error("cpu lane init failed on layer " + std::to_string(tasks[idx].il) + ": " + err);
        std::fprintf(stderr, "ling cpu lane: layer %d (gate %d / up %d): %s - its experts stay on the GPU fetch\n",
                     tasks[idx].il, l.etg, l.etu, err.c_str());
    }

    // --host-sparse: a layer whose VRAM experts lie outside the pool's tail (the part the prompt's macro-block and a
    // picture may borrow, restored from RAM) keeps only its other experts in RAM, plus one spare slot for an eviction.
    // (--pf-scratch-borrow: the prompt's scratch loan sits at the very end of that tail - kept in RAM on top)
    auto sparse_tail_keep_of = [&](const Gpu& g) {
        return vram_plan::sparse_tail_keep((size_t) 1280 << 20, g.pf_lend_bytes);
    };
    size_t arena_bytes = 0;   // (the host arena as a whole, for the huge-page report after the pinning below)
    const sys::ArenaPages arena_pages = o_.thp ? sys::ArenaPages::kHuge : sys::ArenaPages::kSmall;
    for (size_t idx : file_order) {
        Layer& l = *tasks[idx].l;
        if (l.n_res == c.n_expert) continue;
        {
            const Gpu& lg = gpus_[(size_t) l.dev_idx];
            const size_t sparse_tail_keep = sparse_tail_keep_of(lg);
            l.sparse = o_.host_sparse && !o_.repeatable && !o_.lane_parity && tasks[idx].il < c.n_layers &&
                       (!l.mixed_gu() || l.cex.mixed_gu()) && l.n_res > 0 && lg.vram_pool_bytes > sparse_tail_keep &&
                       l.vram_pool_off + (size_t) l.n_res * l.blob <= lg.vram_pool_bytes - sparse_tail_keep;
            l.host_cap = l.sparse ? (c.n_expert - l.n_res + 1) : c.n_expert;
        }
        const size_t bytes = l.blob * (size_t) l.host_cap;
        const size_t non_vram = (size_t) (c.n_expert - l.n_res);
        if (planned_ram_bytes + bytes <= ram_budget_bytes) {
            l.host_bytes = bytes;
            l.host_blobs = (uint8_t*) sys::alloc_arena(bytes, arena_pages);
            if (l.host_blobs != nullptr) {
                // (--thp: every page present while the arena is still private and unpinned - after the pin below
                //  a 2 MiB page cannot be formed any more, ling_sys.hpp's prefault_arena)
                if (o_.thp) sys::prefault_arena(l.host_blobs, bytes, o_.cpu_threads);
                if (cpu_topo_.numa_nodes > 1 && gpus_[(size_t) l.dev_idx].numa_node >= 0) {
                    (void) hy4::Lane::move_to_node(l.host_blobs, bytes, gpus_[(size_t) l.dev_idx].numa_node);
                }
                l.host_arena = true;
                l.host_huge = o_.thp;
                l.ssd_backed = false;
                planned_ram_bytes += bytes;
                ram_slots_cnt += non_vram;
                arena_bytes += bytes;
                continue;
            }
        }
        l.host_blobs = nullptr;
        l.host_bytes = 0;
        l.sparse = false;
        l.host_cap = 0;
        l.ssd_backed = true;
        any_ssd = true;
        planned_ssd_bytes += non_vram * l.blob;
        ssd_slots_cnt += non_vram;
    }

    if (any_ssd) {
        std::string derr;
        ssd_readers_.clear();
        for (const std::string& p : gf.paths()) {
            ssd_readers_.push_back(std::make_unique<sys::DirectGgufReader>());
            if (!ssd_readers_.back()->open(p, o_.direct_io, derr)) throw std::runtime_error("maya-ling: " + derr);
        }
        if (!tasks.empty()) {
            auto& r0 = *ssd_readers_[(size_t) tasks[file_order[0]].file_idx];
            const size_t cal_cb = r0.calibrate_chunk(tasks[file_order[0]].min_off, std::min<size_t>(max_blob_, 2u << 20));
            for (auto& r : ssd_readers_) r->set_chunk_bytes(cal_cb);
            const char* io_tag = direct_io_active() ? "on" : (o_.direct_io ? "fallback-buffered" : "off (buffered)");
            std::fprintf(stderr, "ling ssd: O_DIRECT=%s chunk=%zu KiB ssd_slots=%zu (%.2f GiB) ram_slots=%zu (%.2f GiB)\n",
                         io_tag, cal_cb >> 10, ssd_slots_cnt,
                         (double) planned_ssd_bytes / (double) (1ULL << 30), ram_slots_cnt,
                         (double) planned_ram_bytes / (double) (1ULL << 30));
        }
    }

    // Pack RAM-tier layers in file-offset order
    {
        const int nt = std::min<int>((int) tasks.size(), std::max(1, std::min(16, o_.cpu_threads)));
        std::atomic<size_t> next{0};
        auto worker = [&] {
            while (true) {
                const size_t pos_i = next.fetch_add(1);
                if (pos_i >= file_order.size()) break;
                const PackTask& tk = tasks[file_order[pos_i]];
                Layer& l = *tk.l;
                if (l.host_blobs == nullptr) continue;
                const uint8_t* sg = gf.tensor_data(*tk.tg);
                const uint8_t* su = gf.tensor_data(*tk.tu);
                const uint8_t* sd = gf.tensor_data(*tk.td);
                if (l.sparse) {   // (the same plan as the VRAM fill below: its residents are not kept in RAM)
                    std::vector<int> hs, ho, rk;
                    std::vector<float> hsc;
                    const uint32_t* pc = has_profile ? profile.layer_counts(tk.moe_idx) : nullptr;
                    sys::plan_expert_slots(c.n_expert, l.n_res, pc, hs, ho, hsc, rk);
                    l.hslot.assign((size_t) c.n_expert, -1);
                    int next_slot = 0;
                    for (int e = 0; e < c.n_expert; ++e)
                        if (hs[(size_t) e] < 0) l.hslot[(size_t) e] = next_slot++;
                    l.hfree.clear();
                    for (int sl = next_slot; sl < l.host_cap; ++sl) l.hfree.push_back(sl);
                }
                for (int e = 0; e < c.n_expert; ++e) {
                    if (l.sparse && l.hslot[(size_t) e] < 0) continue;
                    uint8_t* dst = l.hb(e);
                    std::memcpy(dst + l.tr[0], sg + (size_t) e * l.eg_stride, l.eg_stride);
                    std::memcpy(dst + l.tr[1], su + (size_t) e * l.eu_stride, l.eu_stride);
                    std::memcpy(dst + l.tr[2], sd + (size_t) e * l.ed_stride, l.ed_stride);
                }
                // (the copied source pages out of RAM: Linux MADV_DONTNEED, Windows VirtualUnlock - ling_sys.hpp)
                (void) sys::drop_copied_pages(sg, (size_t) c.n_expert * l.eg_stride);
                (void) sys::drop_copied_pages(su, (size_t) c.n_expert * l.eu_stride);
                (void) sys::drop_copied_pages(sd, (size_t) c.n_expert * l.ed_stride);
            }
        };
        std::vector<std::thread> threads;
        for (int i = 0; i < nt; ++i) threads.emplace_back(worker);
        for (auto& th : threads) th.join();
    }

    // Pin packed host buffers when GPU/mix/auto wants UVA DMA (and within safe host_pin_cap)
    const double est_vram_frac =
        total_experts > 0 ? (double) total_vram_experts / (double) total_experts : 1.0;
    const uint64_t ram_headroom = std::max<uint64_t>(8ULL << 30, total_ram / 10);
    const uint64_t host_pin_cap =
        (avail_ram > ram_headroom)
            ? std::min<uint64_t>(avail_ram - ram_headroom, (uint64_t) (0.75 * (double) avail_ram))
            : 0ULL;
    const bool mode_uses_pin = !any_ssd && (o_.offload == OffloadMode::kGpu || o_.offload == OffloadMode::kMix ||
                                            o_.offload == OffloadMode::kAuto);
    bool want_pin = false;
    double pin_budget = 0.0;
    if (o_.pin_ram_gib > 0.0) {
        want_pin = true;
        pin_budget = o_.pin_ram_gib * (double) (1ULL << 30);
        if (avail_ram > 0) pin_budget = std::min(pin_budget, 0.75 * (double) avail_ram);
    } else if (o_.pin_ram_gib < 0.0 && mode_uses_pin) {
        want_pin = (host_pin_cap > 0);
        pin_budget = (double) host_pin_cap;
    }
    size_t pin_bytes = 0, page_bytes = 0;
    for (size_t idx : file_order) {
        Layer& l = *tasks[idx].l;
        // (--mtp-ram: the draft block's experts are the one tier that may stay pageable without moving the whole
        //  engine to the CPU lane - a pageable block runs on the CPU lane by itself (use_lane: !host_pinned), and
        //  a failed pin of its 1.7 GiB must not take the trunk's pinned fetch away)
        const bool mtp_tier = o_.mtp_ram && mtp_loaded_ && &l == &mtp_.layer;
        if (l.host_blobs == nullptr) {
            if (l.n_res < c.n_expert && !mtp_tier) any_host_unpinned_ = true;
            continue;
        }
        // (a layer whose gate and up are of different types is pinned whatever the mode and the budget, where the CPU
        //  lane has no format for it: its experts outside VRAM then run on the GPU from pinned RAM, never on the lane,
        //  which would read the up with the gate's type.  With --lane-mixed and a format for each matrix, the lane takes
        //  them, and the layer is pinned by the mode's rules like every other)
        if ((want_pin && (double) l.host_bytes <= pin_budget) ||
            (l.mixed_gu() && l.n_res < c.n_expert && !lane_ok(l))) {
            set_dev(gpus_[(size_t) l.dev_idx].dev);
            if (cudaHostRegister(l.host_blobs, l.host_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                l.host_pinned = true;
                l.host_registered = true;
                pin_budget -= (double) l.host_bytes;
                pin_bytes += l.host_bytes;
            } else {
                cudaGetLastError();
                pin_budget = 0.0;
                if (!mtp_tier) any_host_unpinned_ = true;
                page_bytes += l.host_bytes;
            }
        } else {
            if (!mtp_tier) any_host_unpinned_ = true;
            page_bytes += l.host_bytes;
        }
    }

    // (--thp: what the arena's huge pages hold now - khugepaged and the fault path do the forming, the pack and
    //  the pin above only see the result; a run reports it, the measurement decides whether it was worth it)
    size_t arena_huge_bytes = 0;
    if (o_.thp && arena_bytes > 0) {
        for (const auto& t : tasks) {
            if (t.l->host_blobs != nullptr && t.l->host_huge)
                arena_huge_bytes += (size_t) sys::huge_pages_bytes(t.l->host_blobs, t.l->host_bytes);
        }
    }

    // Populate initial VRAM slots by profile rank (in ascending file-offset order!), async on gp.s
    for (size_t idx : file_order) {
        const PackTask& tk = tasks[idx];
        Layer& l = *tk.l;
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        l.pf_counts.assign((size_t) c.n_expert, 0);
        l.profile_counts.assign((size_t) c.n_expert, 0);
        l.la_next.assign((size_t) c.n_expert, -1);

        std::vector<int> ranked;
        const uint32_t* pc = has_profile ? profile.layer_counts(tk.moe_idx) : nullptr;
        sys::plan_expert_slots(c.n_expert, l.n_res, pc, l.h_slot, l.h_owner, l.h_score, ranked);

        l.fl.n_res = l.n_res;
        l.fl.n_exp = c.n_expert;
        l.fl.blob = l.blob;
        l.fl.slot = (int*) dev_alloc(gp, (size_t) c.n_expert * sizeof(int));
        l.fl.owner = (int*) dev_alloc(gp, (size_t) std::max(1, l.n_res) * sizeof(int));
        l.fl.score = (float*) dev_alloc(gp, (size_t) c.n_expert * sizeof(float));
        CK(cudaMemcpyAsync(l.fl.score, l.h_score.data(), (size_t) c.n_expert * sizeof(float), cudaMemcpyHostToDevice, gp.s));
        CK(cudaEventCreateWithFlags(&l.ev_promo, cudaEventDisableTiming));
        if (!o_.profile_out.empty()) {
            // (the routing counts of the paths that do not read the route back - GPU fetch, all experts in VRAM -
            //  are kept on the card and added to profile_counts before a save: flush_dev_profile)
            l.d_prof = (unsigned*) dev_alloc(gp, (size_t) c.n_expert * sizeof(unsigned));
            CK(cudaMemsetAsync(l.d_prof, 0, (size_t) c.n_expert * sizeof(unsigned), gp.s));
        }

        if (l.n_res > 0) {
            if (tk.il < c.n_layers) l.fl.vram = gp.vram_pool + l.vram_pool_off;
            std::vector<std::pair<int, int>> copies;
            copies.reserve((size_t) l.n_res);
            for (int sl = 0; sl < l.n_res; ++sl) {
                const int e = ranked[(size_t) sl];
                l.h_slot[(size_t) e] = sl;
                l.h_owner[(size_t) sl] = e;
                copies.push_back({e, sl});
            }
            std::sort(copies.begin(), copies.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            if (l.host_blobs != nullptr && !l.sparse) {
                for (const auto& cp : copies) {
                    CK(cudaMemcpyAsync(l.fl.vram + (size_t) cp.second * l.blob,
                                       l.host_blobs + (size_t) cp.first * l.blob, l.blob, cudaMemcpyHostToDevice, gp.s));
                }
            } else {
                if (l.sparse) {   // (the plan must be the one the pack used: no resident may have a host slot)
                    for (const auto& cp : copies)
                        if (l.hslot[(size_t) cp.first] >= 0)
                            throw std::runtime_error("host-sparse: layer " + std::to_string(tk.il) +
                                                     " VRAM plan differs from the packed plan");
                }
                const uint8_t* sg = gf.tensor_data(*tk.tg);
                const uint8_t* su = gf.tensor_data(*tk.tu);
                const uint8_t* sd = gf.tensor_data(*tk.td);
                std::vector<uint8_t> tmp(l.blob);
                for (const auto& cp : copies) {
                    const int e = cp.first;
                    std::memcpy(tmp.data() + l.tr[0], sg + (size_t) e * l.eg_stride, l.eg_stride);
                    std::memcpy(tmp.data() + l.tr[1], su + (size_t) e * l.eu_stride, l.eu_stride);
                    std::memcpy(tmp.data() + l.tr[2], sd + (size_t) e * l.ed_stride, l.ed_stride);
                    CK(cudaMemcpyAsync(l.fl.vram + (size_t) cp.second * l.blob, tmp.data(), l.blob,
                                       cudaMemcpyHostToDevice, gp.s));
                    CK(cudaStreamSynchronize(gp.s));
                }
            }
        }
        CK(cudaMemcpyAsync(l.fl.slot, l.h_slot.data(), (size_t) c.n_expert * sizeof(int), cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(l.fl.owner, l.h_owner.data(), (size_t) std::max(1, l.n_res) * sizeof(int),
                           cudaMemcpyHostToDevice, gp.s));

        std::vector<unsigned long long> hptr((size_t) c.n_expert, 0ull);
        if (l.host_blobs != nullptr && l.host_pinned) {
            void* dev_p = nullptr;
            CK(cudaHostGetDevicePointer(&dev_p, l.host_blobs, 0));
            const unsigned long long base = (unsigned long long) (uintptr_t) dev_p;
            l.hptr_base = base;
            for (int e = 0; e < c.n_expert; ++e) {
                if (!l.sparse) hptr[(size_t) e] = base + (unsigned long long) e * l.blob;
                else if (l.hslot[(size_t) e] >= 0)
                    hptr[(size_t) e] = base + (unsigned long long) l.hslot[(size_t) e] * l.blob;
            }
            if (l.sparse) l.h_hptr = hptr;
        }
        unsigned long long* d_hptr =
            (unsigned long long*) dev_alloc(gp, (size_t) c.n_expert * sizeof(unsigned long long));
        CK(cudaMemcpyAsync(d_hptr, hptr.data(), (size_t) c.n_expert * sizeof(unsigned long long),
                           cudaMemcpyHostToDevice, gp.s));
        CK(cudaStreamSynchronize(gp.s));
        l.fl.hptr = d_hptr;

        if (l.n_res < c.n_expert && l.mixed_gu() && !lane_ok(l)) {
            // (the CPU lane has no format for this layer's two types: its other experts run on the GPU, fetched from
            //  pinned RAM - never computed with the gate's type for the up)
            if (l.host_blobs == nullptr || !l.host_pinned)
                throw std::runtime_error("layer " + std::to_string(tk.il) +
                                         ": its gate and up experts are of different types, and the experts that are "
                                         "not in VRAM must be in pinned RAM for this (more VRAM or --pin-ram-gib helps)");
        } else if (l.n_res < c.n_expert) {
            if (l.host_blobs != nullptr) {
                l.cex.gate = l.host_blobs + l.tr[0];
                l.cex.up = l.host_blobs + l.tr[1];
                l.cex.down = l.host_blobs + l.tr[2];
                l.cex.step = l.blob;
            }
            l.cex.limit = c.clamp_exp[tk.il] > 1e-6f ? -c.clamp_exp[tk.il] : 0.0f;
        }
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }

    // ---- part H: latched switches (LING_PROF / LING_TRACE), events and the trace header ----
    // Off by default and latched here: a run without the switches creates no event, opens no file and takes no other
    // path through the code, so its output is bit-identical to the run before this part existed.
    prof_on_ = prof::enabled();
    if (prof_on_) prof::g().set_layer_count(c_.n_layers);
    prof_gpu_setup();
    prof_trace_open();
    fx_setup();

    const std::vector<std::string> gf_paths = gf.paths();
    std::vector<sys::FingerprintTensor> fp_tensors;   // (the restore points' file fingerprint reads the tensor table)
    fp_tensors.reserve(gf.tensors().size());
    for (const auto& t : gf.tensors())
        fp_tensors.push_back({t.name, t.type, t.offset, t.elements(), (uint32_t) gf.file_of(t)});
    gf_u.reset();  // unmap GGUF now that VRAM and RAM tensors are copied (RAM counted once)

    // Build keyed calibration ID: host|model|quant|ctx|gpus|driver|kernel_hash
    {
        std::ostringstream gstr;
        for (int gi = 0; gi < ngpu; ++gi) {
            if (gi > 0) gstr << ",";
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, gpus_[(size_t) gi].dev);
            gstr << gpus_[(size_t) gi].dev << ":" << dp.major << dp.minor;
        }
        int drv = 0;
        cudaDriverGetVersion(&drv);
        // (a file whose layers' up types differ from their gate's: those layers and types in the keys, as a short
        //  hash - the keys of every other file stay as they were, their restore points and measurements kept)
        std::string mix_tag;
        if (!quant_mix.empty()) {
            uint64_t hsh = 1469598103934665603ull;
            for (unsigned char ch : quant_mix) hsh = (hsh ^ ch) * 1099511628211ull;
            char hx[24];
            std::snprintf(hx, sizeof hx, "%016llx", (unsigned long long) hsh);
            mix_tag = std::string("mix") + hx;
        }
        const std::string qtag =
            std::to_string(quant_tg) + "_" + std::to_string(quant_td) + (mix_tag.empty() ? "" : "_" + mix_tag);
        const std::string khash = "ling-v2-" + std::to_string(o_.kv_q8 ? 1 : 0);
        const std::string canon_name =
            std::filesystem::path(gf_paths.empty() ? path : gf_paths[0]).filename().string();
        cal_key_ = sys::cal_key(sys::host_name(), canon_name, qtag, o_.ctx,
                                gstr.str(), std::to_string(drv), khash);
        {
            uint32_t n_kda = 0, n_mla = 0;
            for (int il = 0; il < c.n_layers; ++il) {
                if (c.kda[il]) ++n_kda;
                else ++n_mla;
            }
            restore_expect_.key.model_id = canon_name;
            restore_expect_.key.quant_tag = "etg=" + std::to_string(quant_tg) + ",etd=" + std::to_string(quant_td) +
                                            ",emb=" + std::to_string(emb_.type) + ",out=" + std::to_string(out_w_.type) +
                                            (mix_tag.empty() ? "" : ",etu=" + mix_tag);
            restore_expect_.key.engine_version = sys::kRestoreEngineVersion;
            // (the files' sampled bytes, then the tensor table: names, types, offsets, sizes)
            restore_expect_.key.gguf_fingerprint =
                sys::mix_tensor_table(sys::compute_gguf_set_fingerprint(gf_paths), std::move(fp_tensors));
            restore_expect_.key.ctx = (uint32_t) o_.ctx;
            restore_expect_.key.kv_q8 = o_.kv_q8 ? 1u : 0u;
            restore_expect_.n_kda_layers = n_kda;
            restore_expect_.n_mla_layers = n_mla;
            restore_expect_.vocab = (uint32_t) c_.vocab;
            restore_expect_.kda_state_bytes = (uint64_t) c.n_head * (uint64_t) c.kda_head * (uint64_t) c.kda_head * sizeof(float);
            restore_expect_.kda_conv_bytes = (uint64_t) 3 * (uint64_t) c.d_inner() * (uint64_t) (c.d_conv - 1) * sizeof(float);
            restore_expect_.mla_lat_row_bytes =
                o_.kv_q8 ? ((uint64_t) c.kv_lora + (uint64_t) (c.kv_lora / 32) * 2ULL)
                         : ((uint64_t) c.kv_lora * sizeof(uint16_t));
            restore_expect_.mla_kpe_row_bytes = (uint64_t) c.n_rot * sizeof(uint16_t);
        }
        cal_file_ = o_.cal_file.empty() ? (std::getenv("LING_CAL_FILE") ? std::string(std::getenv("LING_CAL_FILE"))
                                                                        : std::string("data/ling-calibration.txt"))
                                        : o_.cal_file;
    }

    vram_res_frac_ = est_vram_frac;
    total_experts_ = total_experts;
    total_vram_experts_ = total_vram_experts;
    total_ram_experts_ = ram_slots_cnt;
    total_ssd_experts_ = ssd_slots_cnt;
    total_ram_gb_ = (double) planned_ram_bytes / (double) (1ULL << 30);
    total_ssd_gb_ = (double) planned_ssd_bytes / (double) (1ULL << 30);

    size_t vram_sum = 0;
    for (int gi = 0; gi < ngpu; ++gi) {
        set_dev(gpus_[(size_t) gi].dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) vram_sum += (tb - fb);
    }
    total_vram_gb_ = (double) vram_sum / (double) (1ULL << 30);

    // Initialize CPU lane (threads = affinity physical cores - 2)
    if (total_vram_experts < total_experts || any_ssd || o_.offload == OffloadMode::kCpu || o_.offload == OffloadMode::kMix) {
        const int workers = std::max(0, o_.cpu_threads - 1);
        lane_ = std::make_unique<hy4::Lane>(workers);
    }

    // host_sparse layers: their misses run on the CPU lane only (the GPU-fetch path adapts VRAM slots in the kernel,
    // overwriting an expert that has no RAM copy)
    bool any_sparse = false;
    for (const auto& ly : layers_) any_sparse = any_sparse || ly.sparse;
    // --sparse-fetch (part Y): the card does not admit on such a layer (fetch_resolve_rows only reads its table) and the
    // host promotes it, so the offload stays as asked / measured - unless a sparse layer cannot take the fetch (its
    // experts not pinned): then no layer does, as before
    if (any_sparse && o_.sparse_fetch.mode != sfetch::Mode::kOff) {
        bool all_ok = true;
        int n_spf = 0;
        for (auto& ly : layers_) {
            if (!ly.sparse) continue;
            ly.spf = ly.host_pinned && ly.hptr_base != 0 && ly.fl.hptr != nullptr && !ly.h_hptr.empty() &&
                     (o_.sparse_fetch.mode == sfetch::Mode::kGpu || lane_ok(ly));
            all_ok = all_ok && ly.spf;
            n_spf += ly.spf ? 1 : 0;
        }
        if (!all_ok) {
            for (auto& ly : layers_) ly.spf = false;
            std::fprintf(stderr, "ling sparse-fetch: off - a host-sparse layer's experts are not in pinned RAM (the "
                                 "fetch reads them through the mapped arena)\n");
        } else {
            sf_on_ = true;
            std::fprintf(stderr, "ling sparse-fetch: mode=%s on %d host-sparse layers (offload %s stays as asked)\n",
                         sfetch::mode_name(o_.sparse_fetch.mode), n_spf,
                         o_.offload == OffloadMode::kAuto ? "auto"
                                                          : (o_.offload == OffloadMode::kGpu
                                                                 ? "gpu"
                                                                 : (o_.offload == OffloadMode::kMix ? "mix" : "cpu")));
        }
    }
    if (any_sparse && !sf_on_ && o_.offload != OffloadMode::kCpu) {
        std::fprintf(stderr, "ling host-sparse: offload=cpu (requested %s)\n",
                     o_.offload == OffloadMode::kAuto ? "auto" : (o_.offload == OffloadMode::kGpu ? "gpu" : "mix"));
        o_.offload = OffloadMode::kCpu;
    }
    // Choose / calibrate GPU-fetch vs CPU-lane split (saved per PC in cal_file_)
    if (o_.offload == OffloadMode::kAuto) {
        if (total_vram_experts == total_experts) {
            active_offload_ = OffloadMode::kGpu;
            pcie_share_ = 1.0;
        } else if (any_host_unpinned_ || any_ssd) {
            active_offload_ = OffloadMode::kCpu;
            pcie_share_ = 0.0;
        } else {
            calibrate_split_and_threads();
        }
    } else {
        active_offload_ = o_.offload;
        if (active_offload_ == OffloadMode::kGpu && (any_host_unpinned_ || any_ssd)) active_offload_ = OffloadMode::kCpu;
        pcie_share_ = (active_offload_ == OffloadMode::kGpu) ? 1.0 : (active_offload_ == OffloadMode::kMix ? 0.35 : 0.0);
    }
    if (o_.lookahead == 1) lookahead_on_ = true;
    else if (o_.lookahead == 0) lookahead_on_ = false;
    sf_setup();   // (--sparse-fetch: after the offload mode and the calibration's rates)

    // --lane-graph: the doorbell slots and the launch thread (after the offload mode is settled: it decides which
    // layers have a CPU lane at all)
    lg_init();

    if (!o_.mmproj_path.empty()) {
        vision_ = std::make_unique<VisionTower>();
        std::string verr;
        if (!vision_->load(o_.mmproj_path, gpus_[0].dev, verr)) {
            throw std::runtime_error("maya-ling: vision load failed: " + verr);
        }
    }

    // Launch background cuBLAS + kernel warm-up (first request waits cleanly for it)
    start_warmup_async();

    const char* mode_name = active_offload_ == OffloadMode::kGpu ? "gpu"
                            : active_offload_ == OffloadMode::kMix ? "mix"
                                                                   : "cpu";
    const uint64_t rss_now = sys::process_rss_bytes();
    std::fprintf(stderr, "ling ram: planned=%.2f GiB (pinned=%.2f pageable=%.2f) rss=%.2f GiB ssd=%.2f GiB\n",
                 total_ram_gb_, (double) pin_bytes / (double) (1ULL << 30), (double) page_bytes / (double) (1ULL << 30),
                 (double) rss_now / (double) (1ULL << 30), total_ssd_gb_);
    if (o_.thp && arena_bytes > 0) {
        std::fprintf(stderr, "ling ram: THP %s: %.2f of %.2f GiB of the expert arena in huge pages (%s)\n",
                     sys::thp_mode(), (double) arena_huge_bytes / (double) (1ULL << 30),
                     (double) arena_bytes / (double) (1ULL << 30),
                     arena_huge_bytes == 0 ? "none formed: the kernel's THP mode, the alignment or the pin refused them"
                                           : "formed at fault time or by khugepaged before the pin");
    }
    if (o_.mtp_ram && mtp_experts) {
        const char* where = mtp_.layer.host_blobs != nullptr ? "host RAM" : (mtp_.layer.ssd_backed ? "the SSD" : "nowhere");
        std::fprintf(stderr,
                     "ling mtp: --mtp-ram: %d experts (%.2f GiB) in %s, none in VRAM; trunk slots %zu/%zu%s\n",
                     c.n_expert, (double) mtp_exp_bytes / (double) (1ULL << 30), where, total_vram_experts,
                     total_experts,
                     mtp_.layer.ssd_backed ? " - the block's tier did not fit the RAM budget (--ram-cap-gib, "
                                             "--pin-ram-gib), and a block read from the SSD drafts slowly" : "");
    } else if (o_.mtp_ram) {
        std::fprintf(stderr, "ling mtp: --mtp-ram without a draft block in the file: ignored\n");
    }

    if (o_.vram_ledger) {
        // --vram-ledger: every device allocation by group with its lifetime, the loans of the pool's tail, and what
        // stays free - one table a GPU (ling_vram_plan.hpp).  (Waits for the warm-up: its cuBLAS state counts too.)
        wait_warmup();
        using vram_plan::Life;
        size_t pool_bytes_all = 0, pool_slots_all = 0;
        for (const auto& l : layers_)
            if (l.n_res > 0 && &l != &mtp_.layer) {
                pool_bytes_all += (size_t) l.n_res * l.blob;
                pool_slots_all += (size_t) l.n_res;
            }
        const size_t avg_blob = pool_slots_all > 0 ? pool_bytes_all / pool_slots_all : max_blob_;
        for (int gi = 0; gi < ngpu; ++gi) {
            Gpu& gp = gpus_[(size_t) gi];
            set_dev(gp.dev);
            size_t fb = 0, tb = 0;
            CK(cudaMemGetInfo(&fb, &tb));
            std::vector<vram_plan::Row> rows;
            size_t tagged = 0;
            for (const auto& kv : gp.ledger) {
                tagged += kv.second;
                if (kv.first == "Expertenpool (Trunk)") continue;
                Life life = Life::permanent;
                if (kv.first.rfind("Decode", 0) == 0 || kv.first.rfind("Promote", 0) == 0) life = Life::decode;
                else if (kv.first.rfind("Prefill", 0) == 0) life = Life::prefill;
                bool merged = false;
                for (auto& r : rows)
                    if (r.name == kv.first) {
                        r.bytes += kv.second;
                        merged = true;
                    }
                if (!merged) rows.push_back({kv.first, kv.second, life});
            }
            const size_t used = tb - fb;
            rows.push_back({"ohne dev_alloc (CUDA-Kontext, cuBLAS, Vision-Turm, Graphen; gemessen)",
                            used > tagged ? used - tagged : 0, Life::permanent});
            if (gp.pf_lend_bytes > 0)
                rows.push_back({"Prefill-Scratch gross + MTP-Nachlauf (--pf-scratch-borrow)", gp.pf_lend_bytes,
                                Life::prefill_loan});
            if (prefill_block_ > gp.pf_cap) {
                const size_t B = (size_t) prefill_block_;
                const size_t macro = vram_plan::align256(B * (size_t) E * 4) * ((ngpu >= 2 && !o_.ep_prefill) ? 4u : 3u) +
                                     vram_plan::align256(B * (size_t) c.n_used * 4) * 3 +
                                     vram_plan::align256(B * (size_t) c.n_used * 4) + 2048;
                rows.push_back({"Makroblock-Puffer (bis zu, je Prompt nach Platz)", macro, Life::prefill_loan});
            }
            if (gi == 0 && vision_ && vision_->loaded())
                rows.push_back({"Bildraum (encode_image)", vision_->max_room_bytes(), Life::vision_loan});
            if (mtp_loaded_ && gi == ngpu - 1 && gp.pf_lend_mtp_bytes == 0)
                rows.push_back({"MTP-Nachlauf (Stufe)", pfmem::stage_bytes(gp.pf_cap, E, c.kv_lora, c.n_rot),
                                Life::dynamic});
            rows.push_back({"M-RoPE-Tabelle (nur mit Bild, bei voller Laenge)", (size_t) 3 * (size_t) o_.ctx * 4,
                            Life::dynamic});
            rows.push_back({"K/V-Kachelspeicher (O/ZB), P-Pool (--pf-prestream): nehmen den Rest", 0, Life::dynamic});
            const size_t cap = tb > reserve_b ? tb - reserve_b : 0u;
            for (const std::string& line : vram_plan::table(rows, cap, gp.vram_pool_bytes, fb))
                std::fprintf(stderr, "ling vram-ledger: GPU%d | %s\n", gp.dev, line.c_str());
            std::fprintf(stderr,
                         "ling vram-ledger: GPU%d | frei nach dem letzten Pool-Plan %.1f MiB (Planreserve %s), "
                         "Pool %zu MiB = %zu Slots zu je ~%.2f MiB\n",
                         gp.dev, (double) gp.ledger_plan_free / vram_plan::kMiB,
                         o_.decode_slack_mib < 0 ? "wie bisher" : (std::to_string(o_.decode_slack_mib) + " MiB").c_str(),
                         gp.vram_pool_bytes >> 20, vram_plan::slots_for((double) gp.vram_pool_bytes, avg_blob),
                         (double) avg_blob / vram_plan::kMiB);
            if (gp.pf_lend_bytes > 0)
                std::fprintf(stderr, "ling vram-ledger: GPU%d | --pf-scratch-borrow: ~%zu Slots aus der Leihe\n",
                             gp.dev, vram_plan::slots_for((double) gp.pf_lend_bytes, avg_blob));
            if (gi == ngpu - 1 && ledger_mtp_ram_gain_ > 0.0)
                std::fprintf(stderr,
                             "ling vram-ledger: GPU%d | Variante --mtp-ram: +%.2f GiB fuer den Trunk, ~%zu Slots mehr "
                             "(die eigenen Slots des MTP-Blocks entfallen)\n",
                             gp.dev, ledger_mtp_ram_gain_ / vram_plan::kGiB,
                             vram_plan::slots_for(ledger_mtp_ram_gain_, avg_blob));
        }
    }
    if (o_.decode_slack_mib >= 0) {
        // (a small planner reserve: the warning whether or not --vram-ledger is on)
        for (auto& gp : gpus_) {
            set_dev(gp.dev);
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            if (fb < reserve_b + ((size_t) 64 << 20))
                std::fprintf(stderr,
                             "ling vram: WARNING GPU%d: --decode-slack-mib %d leaves only %.1f MiB above the reserve "
                             "after the start - a prompt's allocations from the free rest may fail (raise it)\n",
                             gp.dev, o_.decode_slack_mib,
                             (double) (fb > reserve_b ? fb - reserve_b : 0) / vram_plan::kMiB);
        }
        // (the drafter's catch-up takes from the free rest without a loan on the last GPU - no --pf-scratch-borrow,
        //  or the loan was declined there)
        if (mtp_loaded_ && gpus_.back().pf_lend_mtp_bytes == 0)
            std::fprintf(stderr,
                         "ling vram: WARNING --decode-slack-mib %d without a scratch loan on the last GPU (%s): the "
                         "drafter's prompt catch-up still allocates from the free rest (its host-mirror path stops "
                         "on a failed cudaMalloc)\n",
                         o_.decode_slack_mib, o_.pf_scratch_borrow ? "--pf-scratch-borrow declined it" :
                                                                       "no --pf-scratch-borrow");
    }

    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "maya-ling: %dL (%d KDA + %d MLA), E=%d H=%d, %d GPU, offload=%s graph=%s pf=%d/%d, "
                  "VRAM=%zu/%zu (%.1f%%, %.2f GiB), RAM=%zu (%.2f GiB), SSD=%zu (%.2f GiB), kv=%s, repeatable=%d",
                  c.n_layers, c.n_layers - 7, 7, E, H, ngpu, mode_name,
                  (o_.use_graph && active_offload_ == OffloadMode::kGpu && o_.seam_dir.empty()) ? "on" : "off", P,
                  prefill_block_, total_vram_experts, total_experts,
                  total_experts > 0 ? 100.0 * (double) total_vram_experts / (double) total_experts : 0.0,
                  total_vram_gb_, ram_slots_cnt, total_ram_gb_, ssd_slots_cnt, total_ssd_gb_,
                  o_.kv_q8 ? "q8" : "f16", o_.repeatable ? 1 : 0);
    info_ = buf;
    if (o_.promote_async > 0) {
        int n_pa = 0, n_lane_part = 0;
        for (const auto& l : layers_) {
            if (l.n_res > 0 && l.n_res < c.n_expert && !l.mixed_gu()) ++n_lane_part;
            if (promo_async_layer(l)) ++n_pa;
        }
        std::fprintf(stderr,
                     "INFO --promote-async %d: %d spare buffer(s) of %.2f MiB a GPU; %d of %d partly resident "
                     "CPU-lane layers promote off the critical path (switch between tokens%s)\n",
                     o_.promote_async, o_.promote_async, (double) max_blob_ / (double) (1ULL << 20), n_pa, n_lane_part,
                     o_.repeatable ? ", waited for: repeatable" : "");
    }
    if (!o_.cpol.is_default()) {
        std::fprintf(stderr,
                     "INFO cache policy: warm-min-tokens=%d warm-blend=%.2f promo-hyst=%.2f promo-margin=%.2f "
                     "promo-decay=%.4f promo-budget=%d%s\n",
                     o_.cpol.warm_min_tokens, o_.cpol.warm_blend, o_.cpol.promo_hyst, o_.cpol.promo_margin,
                     o_.cpol.promo_decay, o_.cpol.promo_budget,
                     o_.no_promo ? " (--no-promo: no warm, no promotion - the options do nothing)"
                                 : (o_.repeatable && o_.promote_async <= 0 ? " (--repeatable: no promotion)" : ""));
    }
    if (!o_.profile_out.empty())
        std::fprintf(stderr, "INFO --profile-out %s: every MoE layer counted (GPU-fetch layers on the card)%s\n",
                     o_.profile_out.c_str(), o_.profile_save_every > 0 ? ", saved every few requests" : "");
}

Model::~Model() {
    wait_warmup();
    lg_launch_.reset();   // (--lane-graph: the launch thread has to be gone before any stream is torn down)
    if (prof_on_) prof_gpu_free();
    fx_free();
    for (auto& gp : gpus_)   // (--sparse-fetch: no promotion copy may outlive the host arena it reads or writes)
        if (gp.s_sp != nullptr) {
            set_dev(gp.dev);
            (void) cudaStreamSynchronize(gp.s_sp);
        }
    prof::gtr().close();
    if (!o_.profile_out.empty()) {
        std::string perr;
        try {
            flush_dev_profile();
        } catch (const std::exception&) {
            // (a failed device read leaves the host counts: the lane layers' rows are still worth saving)
        }
        (void) save_profile_now(o_.profile_out, perr);
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        cudaStreamSynchronize(gp.s);
        cudaStreamSynchronize(gp.s_copy);
        if (gp.graph_exec != nullptr) cudaGraphExecDestroy(gp.graph_exec);
        if (gp.graph != nullptr) cudaGraphDestroy(gp.graph);
        for (int wi = 0; wi < kMaxWinCap; ++wi) {
            if (gp.wgraph_exec[wi] != nullptr) cudaGraphExecDestroy(gp.wgraph_exec[wi]);
            if (gp.wgraph[wi] != nullptr) cudaGraphDestroy(gp.wgraph[wi]);
        }
    }
    auto free_layer_host = [&](Layer& l) {
        if (l.host_blobs == nullptr) return;
        if (l.host_registered) {
            set_dev(gpus_[(size_t) l.dev_idx].dev);
            cudaHostUnregister(l.host_blobs);
        }
        if (l.host_arena) {
            sys::free_nohuge(l.host_blobs, l.host_bytes);
        } else if (l.host_pinned && !l.host_registered) {
            cudaFreeHost(l.host_blobs);
        } else {
            hy4::ram_free(l.host_blobs, l.host_bytes);
        }
    };
    for (auto& l : layers_) {
        if (l.ev_promo != nullptr) {
            set_dev(gpus_[(size_t) l.dev_idx].dev);
            cudaEventDestroy(l.ev_promo);
        }
        for (cudaEvent_t ev : {l.ev_sp_saved, l.ev_sp_loaded, l.ev_sp_go})
            if (ev != nullptr) {
                set_dev(gpus_[(size_t) l.dev_idx].dev);
                cudaEventDestroy(ev);
            }
        free_layer_host(l);
    }
    if (mtp_loaded_) free_layer_host(mtp_.layer);

    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        if (gp.d_mrope_pos != nullptr) cudaFree(gp.d_mrope_pos);
        for (void* p : gp.dev_allocs) cudaFree(p);
        for (void* p : gp.host_allocs) cudaFreeHost(p);
        for (int b = 0; b < 2; ++b) {
            if (gp.ev_copy[b] != nullptr) cudaEventDestroy(gp.ev_copy[b]);
            if (gp.ev_comp[b] != nullptr) cudaEventDestroy(gp.ev_comp[b]);
        }
        if (gp.ev_xfer != nullptr) cudaEventDestroy(gp.ev_xfer);
        if (gp.ev_route != nullptr) cudaEventDestroy(gp.ev_route);
        if (gp.ev_d2h != nullptr) cudaEventDestroy(gp.ev_d2h);
        if (gp.ev_norm != nullptr) cudaEventDestroy(gp.ev_norm);
        if (gp.ev_sh != nullptr) cudaEventDestroy(gp.ev_sh);
        if (gp.ev_pre != nullptr) cudaEventDestroy(gp.ev_pre);
        if (gp.ev_pfh_x != nullptr) cudaEventDestroy(gp.ev_pfh_x);
        if (gp.ev_pfh_o != nullptr) cudaEventDestroy(gp.ev_pfh_o);
        for (cudaEvent_t ev : gp.pa_done)
            if (ev != nullptr) cudaEventDestroy(ev);
        for (cudaEvent_t ev : gp.pa_free)
            if (ev != nullptr) cudaEventDestroy(ev);
        if (gp.blas != nullptr) cublasDestroy(gp.blas);
        for (cudaEvent_t ev : {gp.ev_sp_issue, gp.ev_sf_ids, gp.ev_fc0, gp.ev_fc1})
            if (ev != nullptr) cudaEventDestroy(ev);
        if (gp.s_sp != nullptr) cudaStreamDestroy(gp.s_sp);
        if (gp.s_d2h != nullptr) cudaStreamDestroy(gp.s_d2h);
        if (gp.s_copy != nullptr) cudaStreamDestroy(gp.s_copy);
        if (gp.s != nullptr) cudaStreamDestroy(gp.s);
    }
}

void Model::reset() {
    ++rows_epoch_;   // (the rows get recomputed from position 0: no earlier host copy names them any more)
    const Config& c = c_;
    const int DI = c.d_inner(), H = c.n_head;
    const size_t cs = (size_t) 3 * (size_t) (c.d_conv - 1) * (size_t) DI * sizeof(float);
    const size_t st = (size_t) H * (size_t) c.kda_head * (size_t) c.kda_head * sizeof(float);
    for (auto& l : layers_) {
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        if (l.kda) {
            CK(cudaMemsetAsync(l.conv_state, 0, cs, gp.s));
            CK(cudaMemsetAsync(l.state, 0, st, gp.s));
        }
        std::fill(l.pf_counts.begin(), l.pf_counts.end(), 0);
    }
    promo_async_switch(true);
    sf_flush();
    mtp_done_ = 0;
    mtp_tokens_.clear();
    rope_delta_ = 0;
    images_.clear();
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }
}

void Model::wait_warmup() {
    if (warmup_thread_.joinable()) warmup_thread_.join();
}

void Model::start_warmup_async() {
    warmup_done_.store(false);
    warmup_thread_ = std::thread([this] {
        try {
            for (auto& gp : gpus_) {
                set_dev(gp.dev);
                const float alpha = 1.0f, beta = 0.0f;
                if (gp.pf_x16 && gp.pf_w16 && gp.pf_out) {
                    (void) cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 16, 64, &alpha, gp.pf_w16, CUDA_R_16F,
                                        64, gp.pf_x16, CUDA_R_16F, 64, &beta, gp.pf_out, CUDA_R_32F, 64,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                } else if (gp.pf_lend_bytes > 0) {   // (--pf-scratch-borrow: the same warm-up on three small buffers)
                    void *w = nullptr, *x = nullptr, *o = nullptr;
                    if (cudaMalloc(&w, 64 * 64 * 2) == cudaSuccess && cudaMalloc(&x, 64 * 16 * 2) == cudaSuccess &&
                        cudaMalloc(&o, 64 * 16 * 4) == cudaSuccess) {
                        (void) cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 16, 64, &alpha, w, CUDA_R_16F, 64,
                                            x, CUDA_R_16F, 64, &beta, o, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    cudaGetLastError();
                    CK(cudaStreamSynchronize(gp.s));
                    if (w) cudaFree(w);
                    if (x) cudaFree(x);
                    if (o) cudaFree(o);
                }
                CK(cudaStreamSynchronize(gp.s));
            }
        } catch (...) {
        }
        warmup_done_.store(true);
    });
}

void Model::peer_setup_verified() {
    const int ngpu = (int) gpus_.size();
    constexpr size_t kProbeBytes = 4ULL << 20;
    constexpr size_t kWords = kProbeBytes / 4;
    std::vector<uint32_t> pat(kWords), back(kWords);
    std::vector<void*> pbuf((size_t) ngpu, nullptr);
    for (int gi = 0; gi < ngpu; ++gi) {
        set_dev(gpus_[(size_t) gi].dev);
        CK(cudaMalloc(&pbuf[(size_t) gi], kProbeBytes));
    }
    std::string summary;
    for (int gi = 0; gi < ngpu; ++gi) {
        for (int gj = 0; gj < ngpu; ++gj) {
            if (gi == gj) continue;
            const bool adjacent = (std::abs(gi - gj) == 1) || (gi == 0 && gj == ngpu - 1) || (gi == ngpu - 1 && gj == 0);
            if (!adjacent) continue;
            Gpu& ga = gpus_[(size_t) gi];
            Gpu& gb = gpus_[(size_t) gj];
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, gb.dev, ga.dev) != cudaSuccess) can = 0;
            (void) cudaGetLastError();
            bool enabled = false;
            if (can) {
                set_dev(gb.dev);
                const cudaError_t pe = cudaDeviceEnablePeerAccess(ga.dev, 0);
                (void) cudaGetLastError();
                enabled = (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled);
            }
            for (size_t i = 0; i < kWords; ++i)
                pat[i] = (uint32_t) (i * 2654435761u) ^ (0x9e3779b9u + (uint32_t) (gi * 64 + gj));
            set_dev(ga.dev);
            CK(cudaMemcpyAsync(pbuf[(size_t) gi], pat.data(), kProbeBytes, cudaMemcpyHostToDevice, ga.s));
            CK(cudaStreamSynchronize(ga.s));
            set_dev(gb.dev);
            CK(cudaMemsetAsync(pbuf[(size_t) gj], 0, kProbeBytes, gb.s));
            CK(cudaStreamSynchronize(gb.s));
            bool ok = false;
            if (enabled) {
                const cudaError_t ce = cudaMemcpyPeerAsync(pbuf[(size_t) gj], gb.dev, pbuf[(size_t) gi], ga.dev,
                                                           kProbeBytes, gb.s);
                cudaError_t se = cudaSuccess;
                if (ce == cudaSuccess) {
                    const auto t0 = std::chrono::steady_clock::now();
                    while ((se = cudaStreamQuery(gb.s)) == cudaErrorNotReady) {
                        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 20.0) break;
                        std::this_thread::yield();
                    }
                }
                (void) cudaGetLastError();
                if (ce == cudaSuccess && se == cudaSuccess) {
                    CK(cudaMemcpyAsync(back.data(), pbuf[(size_t) gj], kProbeBytes, cudaMemcpyDeviceToHost, gb.s));
                    CK(cudaStreamSynchronize(gb.s));
                    size_t wrong = 0;
                    for (size_t i = 0; i < kWords; ++i) wrong += (back[i] != pat[i]);
                    ok = (wrong == 0);
                }
                if (!ok) {
                    set_dev(gb.dev);
                    (void) cudaDeviceDisablePeerAccess(ga.dev);
                    (void) cudaGetLastError();
                }
            }
            p2p_mat_[(size_t) gi][(size_t) gj] = ok;
            if (!summary.empty()) summary += ", ";
            summary += "CUDA" + std::to_string(ga.dev) + "->CUDA" + std::to_string(gb.dev) +
                       (ok ? " peer(verified)" : " host-stage");
        }
    }
    for (int gi = 0; gi < ngpu; ++gi) {
        set_dev(gpus_[(size_t) gi].dev);
        cudaFree(pbuf[(size_t) gi]);
    }
    std::fprintf(stderr, "ling peer: %s\n", summary.c_str());
}

void Model::calibrate_split_and_threads() {
    if (!o_.recalibrate && !cal_file_.empty()) {
        auto m = sys::cal_load(cal_file_, cal_key_);
        if (m.count("mode") && m.count("gpu_ms") && m.count("cpu_ms")) {
            const std::string& md = m["mode"];
            active_offload_ = (md == "gpu") ? OffloadMode::kGpu : (md == "mix" ? OffloadMode::kMix : OffloadMode::kCpu);
            if (m.count("mix_k")) o_.mix_k_gpu = std::max(1, std::atoi(m["mix_k"].c_str()));
            if (m.count("cpu_ms")) base_cpu_ms_per_exp_ = std::atof(m["cpu_ms"].c_str());
            cal_gpu_ms_ = std::atof(m["gpu_ms"].c_str());   // (--sparse-fetch's split plan)
            cal_cpu_ms_ = std::atof(m["cpu_ms"].c_str());
            if (m.count("lookahead") && o_.lookahead < 0) lookahead_on_ = (m["lookahead"] == "1");
            pcie_share_ = (active_offload_ == OffloadMode::kGpu) ? 1.0 : (active_offload_ == OffloadMode::kMix ? 0.35 : 0.0);
            std::fprintf(stderr, "ling split-mode: cached gpu_fetch=%s ms/exp cpu_lane=%s ms/exp -> mode=%s (mix_k=%d, key=%s)\n",
                         m["gpu_ms"].c_str(), m["cpu_ms"].c_str(), md.c_str(), o_.mix_k_gpu, cal_key_.c_str());
            return;
        }
    }
    Layer* probe = nullptr;
    for (int il = c_.n_dense_lead; il < c_.n_layers; ++il) {
        if (layers_[(size_t) il].n_res < c_.n_expert && layers_[(size_t) il].host_blobs != nullptr &&
            layers_[(size_t) il].host_pinned && !layers_[(size_t) il].mixed_gu()) {   // (a layer with a CPU lane)
            probe = &layers_[(size_t) il];
            break;
        }
    }
    if (!probe || !lane_) {
        active_offload_ = (vram_res_frac_ >= 0.65 && !any_host_unpinned_) ? OffloadMode::kGpu : OffloadMode::kCpu;
        pcie_share_ = (active_offload_ == OffloadMode::kGpu) ? 1.0 : 0.0;
        return;
    }
    Gpu& gp = gpus_[(size_t) probe->dev_idx];
    set_dev(gp.dev);
    // (--sparse-fetch keeps the offload of a host-sparse run, so the probe can be such a layer: its arena holds only
    //  host_cap slots - the probe's experts are slots 0..k-1, never past them)
    const int kProbeK = probe->sparse ? std::max(1, std::min(4, probe->host_cap)) : 4;
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < kProbeK; ++k)
            CK(cudaMemcpyAsync(gp.fxs.stage + (size_t) k * probe->blob, probe->host_blobs + (size_t) k * probe->blob,
                               probe->blob, cudaMemcpyHostToDevice, gp.s_copy));
    CK(cudaStreamSynchronize(gp.s_copy));
    const auto tg0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < kProbeK; ++k)
            CK(cudaMemcpyAsync(gp.fxs.stage + (size_t) k * probe->blob, probe->host_blobs + (size_t) k * probe->blob,
                               probe->blob, cudaMemcpyHostToDevice, gp.s_copy));
    CK(cudaStreamSynchronize(gp.s_copy));
    const double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count() /
                          (16.0 * (double) kProbeK);

    std::vector<float> hx((size_t) c_.n_embd, 0.05f), ho((size_t) c_.n_embd, 0.0f);
    std::vector<hy4::CpuEntry> ents;
    for (int k = 0; k < kProbeK; ++k) ents.push_back({0, k, 0.25f});
    for (int r = 0; r < 3; ++r) hy4::cpu_experts(*lane_, probe->cex, ents, hx.data(), 1, ho.data());
    const auto tc0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 16; ++r) hy4::cpu_experts(*lane_, probe->cex, ents, hx.data(), 1, ho.data());
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() /
                          (16.0 * (double) kProbeK);
    base_cpu_ms_per_exp_ = cpu_ms;
    cpu_ema_ms_per_exp_ = cpu_ms;
    cal_gpu_ms_ = gpu_ms;   // (--sparse-fetch's split plan)
    cal_cpu_ms_ = cpu_ms;

    const double est_miss = std::max(0.05, (double) c_.n_used * (1.0 - std::min(0.99, vram_res_frac_ * 1.35)));
    const double cost_gpu = est_miss * gpu_ms;
    const double cost_cpu = est_miss * cpu_ms + 0.12;
    const char* md = "cpu";
    if (cost_gpu <= cost_cpu) {
        active_offload_ = OffloadMode::kGpu;
        md = "gpu";
        pcie_share_ = 1.0;
    } else if (gpu_ms < cpu_ms * 1.5 && est_miss >= 2.0) {
        active_offload_ = OffloadMode::kMix;
        o_.mix_k_gpu = 1;
        md = "mix";
        pcie_share_ = 0.25;
    } else {
        active_offload_ = OffloadMode::kCpu;
        md = "cpu";
        pcie_share_ = 0.0;
    }
    char gbuf[32], cbuf[32];
    std::snprintf(gbuf, sizeof gbuf, "%.4f", gpu_ms);
    std::snprintf(cbuf, sizeof cbuf, "%.4f", cpu_ms);
    std::map<std::string, std::string> rec = {
        {"mode", md}, {"gpu_ms", gbuf}, {"cpu_ms", cbuf},
        {"mix_k", std::to_string(o_.mix_k_gpu)}, {"threads", std::to_string(o_.cpu_threads)},
        {"lookahead", lookahead_on_ ? "1" : "0"},
    };
    if (!cal_file_.empty()) sys::cal_save(cal_file_, cal_key_, rec);
    std::fprintf(stderr, "ling split-mode: measured gpu_fetch=%.4f ms/exp cpu_lane=%.4f ms/exp (est_miss=%.2f) -> mode=%s (mix_k=%d)\n",
                 gpu_ms, cpu_ms, est_miss, md, o_.mix_k_gpu);
}

void Model::check_route_and_fault(const char* stage) {
    if (int ke = hy4::k::errors(); ke > 0) {
        throw GpuFaultError(std::string("GPU kernel launch fault in ") + stage + " (first fault: " +
                            hy4::k::first_fault() + ")");
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            throw GpuFaultError(std::string("CUDA fault in ") + stage + " (last kernel: " +
                                (last_kernel_.empty() ? stage : last_kernel_) + "): " + cudaGetErrorString(le));
        }
        CK(cudaMemcpyAsync(gp.h_route_err, gp.d_route_err, sizeof(int), cudaMemcpyDeviceToHost, gp.s));
        CK(cudaStreamSynchronize(gp.s));
        if (*gp.h_route_err != 0) {
            *gp.h_route_err = 0;
            CK(cudaMemsetAsync(gp.d_route_err, 0, sizeof(int), gp.s));
            CK(cudaStreamSynchronize(gp.s));
            throw RouteError(std::string("router produced NaN/Inf or out-of-range expert id during ") + stage);
        }
    }
    // part H: every stream is idle here, so the window's event pairs (and the GPU-fetch layers' staged routing) can
    // be read without a sync of their own.
    if (prof_on_) prof_gpu_readout();
    for (auto& gp : gpus_) fx_collect(gp);
}

// ------------------------------ part H: phase profiler and routing trace ------------------------------

void Model::prof_gpu_setup() {
    if (!prof_on_) return;
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        gp.prof_ev.assign((size_t) prof_slots() * 5, nullptr);
        for (auto& e : gp.prof_ev) CK(cudaEventCreate(&e));
        gp.prof_live.assign((size_t) prof_slots(), 0);
    }
}

void Model::prof_gpu_free() {
    for (auto& gp : gpus_) {
        if (gp.prof_ev.empty()) continue;
        set_dev(gp.dev);
        for (auto* e : gp.prof_ev)
            if (e != nullptr) cudaEventDestroy(e);
        gp.prof_ev.clear();
        gp.prof_live.clear();
    }
}

// Reads the window's event pairs.  Called from check_route_and_fault, i.e. right after a step or a window has
// synchronised its streams: the events have run, so this adds no sync of its own.  A pair whose second event has not
// run yet (a split across GPUs) keeps its live bit and is picked up by the next readout.
void Model::prof_gpu_readout() {
    if (!prof_on_) return;
    for (auto& gp : gpus_) {
        if (gp.prof_ev.empty()) continue;
        set_dev(gp.dev);
        for (int sl = 0; sl < prof_slots(); ++sl) {
            uint8_t& live = gp.prof_live[(size_t) sl];
            if (live == 0) continue;
            const size_t base = (size_t) sl * 5;
            if ((live & 1u) != 0 && cudaEventQuery(gp.prof_ev[base + 1]) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, gp.prof_ev[base + 0], gp.prof_ev[base + 1]) == cudaSuccess) {
                    const bool kda = sl < c_.n_layers && c_.kda[sl];
                    prof::g().add_gpu_ms(kda ? prof::Ph::AttnKda : prof::Ph::AttnMla, (double) ms);
                }
                live &= (uint8_t) ~1u;
            }
            if ((live & 2u) != 0 && cudaEventQuery(gp.prof_ev[base + 2]) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, gp.prof_ev[base + 1], gp.prof_ev[base + 2]) == cudaSuccess)
                    prof::g().add_gpu_ms(prof::Ph::Moe, (double) ms);
                live &= (uint8_t) ~2u;
            }
            if ((live & 4u) != 0 && cudaEventQuery(gp.prof_ev[base + 4]) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, gp.prof_ev[base + 3], gp.prof_ev[base + 4]) == cudaSuccess)
                    prof::g().add_gpu_ms(prof::Ph::LaneIdle, (double) ms);
                live &= (uint8_t) ~4u;
            }
            if ((live & 8u) != 0 && cudaEventQuery(gp.prof_ev[base + 1]) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, gp.prof_ev[base + 0], gp.prof_ev[base + 1]) == cudaSuccess)
                    prof::g().add_gpu_ms(prof::Ph::WinGpu, (double) ms);
                live &= (uint8_t) ~8u;
            }
        }
    }
}

void Model::prof_trace_open() {
    const char* path = prof::trace_path();
    if (path == nullptr || *path == '\0') return;
    const int M = moe_rec_layers();
    if (M <= 0 || c_.n_used <= 0) return;
    std::vector<int32_t> slots((size_t) M, -1);
    std::vector<uint32_t> blobs((size_t) M, 0);
    for (int il = c_.n_dense_lead; il < c_.n_layers; ++il) {
        const Layer& l = layers_[(size_t) il];
        const int k = il - c_.n_dense_lead;
        slots[(size_t) k] = l.n_res;
        blobs[(size_t) k] = (uint32_t) l.blob;
    }
    if (mtp_loaded_) {
        slots[(size_t) (M - 1)] = mtp_.layer.n_res;
        blobs[(size_t) (M - 1)] = (uint32_t) mtp_.layer.blob;
    }
    std::string err;
    if (!prof::gtr().open(path, prof::trace_max_bytes(), (uint32_t) M, (uint32_t) c_.n_dense_lead,
                          (uint32_t) c_.n_expert, (uint32_t) c_.n_used, slots, blobs, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return;
    }
    std::fprintf(stderr, "ling trace: %s (%d layers x %d experts, %zu B/record, cap %.0f MiB)\n", path, M, c_.n_used,
                 prof::gtr().record_bytes(), (double) prof::trace_max_bytes() / 1048576.0);
    if (gpus_.size() > 1)
        std::fprintf(stderr, "ling trace: prefill positions are not recorded on a multi-GPU split (decode is)\n");
    tr_ids_.assign((size_t) win_cap_ * (size_t) M * (size_t) c_.n_used, 0xffffu);
    tr_mask_.assign((size_t) win_cap_ * (size_t) M, 0);
}

void Model::tr_stage_row(int row, int il, const int* ids, int n, const std::vector<int>& h_slot) {
    if (!tr_open_ || ids == nullptr || row < 0 || row >= tr_w_) return;
    const int k = il - c_.n_dense_lead;
    const int M = moe_rec_layers();
    if (k < 0 || k >= M) return;
    const size_t NU = (size_t) c_.n_used;
    uint16_t* dst = tr_ids_.data() + ((size_t) row * (size_t) M + (size_t) k) * NU;
    uint16_t mask = 0;
    for (int j = 0; j < (int) NU; ++j) {
        const int e = j < n ? ids[j] : -1;
        dst[(size_t) j] = (uint16_t) (e >= 0 && e < 0xfffe ? e : 0xffff);
        if (e >= 0 && (size_t) e < h_slot.size() && h_slot[(size_t) e] >= 0) mask |= (uint16_t) (1u << j);
    }
    tr_mask_[(size_t) row * (size_t) M + (size_t) k] = mask;
}

void Model::tr_flush_window(int n_accept) {
    if (!tr_open_ || !prof::gtr().on() || tr_w_ <= 0) return;
    const size_t M = (size_t) moe_rec_layers();
    const size_t NU = (size_t) c_.n_used;
    for (int t = 0; t < tr_w_; ++t) {
        const uint8_t phase = t == 0 ? prof::kTrDecode : prof::kTrDraft;
        const uint8_t acc = t < n_accept ? prof::kAccYes : prof::kAccNo;
        prof::gtr().row((uint32_t) (tr_pos0_ + t), tr_win_, phase, acc,
                        tr_ids_.data() + (size_t) t * M * NU, tr_mask_.data() + (size_t) t * M);
    }
    ++tr_win_;
    tr_open_ = false;
}

// part H on the GPU-fetch layers: the card owns their VRAM table (fetch_resolve_fast admits misses on the device and
// l.h_slot is not kept), so the host table would mark their picks as misses.  With LING_PROF or LING_TRACE on, the
// window's ids and the slot table as the resolve finds them are copied (async, same stream) into a pinned region and
// turned into trace rows / hit counts once the streams are idle - no sync of its own, nothing at all when both are off.
void Model::fx_setup() {
    if (!prof_on_ && !prof::gtr().on()) return;
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        void* p = nullptr;
        CK(cudaHostAlloc(&p, (size_t) prof_slots() * fx_region() * sizeof(int), cudaHostAllocDefault));
        gp.fx_h = (int*) p;
        gp.fx_pend.clear();
    }
}

void Model::fx_free() {
    for (auto& gp : gpus_) {
        if (gp.fx_h == nullptr) continue;
        set_dev(gp.dev);
        cudaFreeHost(gp.fx_h);
        gp.fx_h = nullptr;
        gp.fx_pend.clear();
    }
}

void Model::fx_stage(Gpu& gp, const Layer& l, int il, int W) {
    if (gp.fx_h == nullptr || prof_suspend_ || il < 0 || il >= prof_slots() - 1 || W < 1 || W > win_cap_) return;
    if (!prof_on_ && !tr_open_) return;   // (a trace-only run outside a staged window: nothing to record)
    // (one region a layer: a second pass before the collect - the MTP block's catch-up steps - would overwrite the
    //  first one's bytes under its entry, so it is left out of the counts instead)
    for (const auto& pw : gp.fx_pend)
        if (pw.first == il) return;
    const int NU = c_.n_used, NE = c_.n_expert;
    int* reg = gp.fx_h + (size_t) il * fx_region();
    int* reg_slot = reg + (size_t) win_cap_ * (size_t) NU;
    CK(cudaMemcpyAsync(reg, gp.d_ids, (size_t) W * NU * sizeof(int), cudaMemcpyDeviceToHost, gp.s));
    if (l.n_res > 0)
        CK(cudaMemcpyAsync(reg_slot, l.fl.slot, (size_t) NE * sizeof(int), cudaMemcpyDeviceToHost, gp.s));
    else
        std::fill(reg_slot, reg_slot + NE, -1);
    gp.fx_pend.emplace_back(il, W);
}

void Model::fx_collect(Gpu& gp) {
    if (gp.fx_h == nullptr || gp.fx_pend.empty()) return;
    const int NU = c_.n_used, NE = c_.n_expert;
    std::vector<int> slot((size_t) NE);
    for (const auto& pw : gp.fx_pend) {
        const int il = pw.first, W = pw.second;
        const int* reg = gp.fx_h + (size_t) il * fx_region();
        const int* reg_slot = reg + (size_t) win_cap_ * (size_t) NU;
        slot.assign(reg_slot, reg_slot + NE);
        if (tr_open_)
            for (int t = 0; t < W && t < tr_w_; ++t) tr_stage_row(t, il, reg + (size_t) t * NU, NU, slot);
        if (prof_on_) {
            int hits = 0;
            for (int i = 0; i < W * NU; ++i) {
                const int e = reg[i];
                if (e >= 0 && e < NE && slot[(size_t) e] >= 0) ++hits;
            }
            prof::g().add_layer_pick(il, hits, W * NU);
        }
    }
    gp.fx_pend.clear();
}

void Model::pf_tr_stage(int il, int B, const int* ids, const std::vector<int>& h_slot, int res) {
    if (!pf_tr_open_ || gpus_.size() > 1 || ids == nullptr) return;   // (multi-GPU: the block is filled from stage threads)
    const int k = il - c_.n_dense_lead;
    const int M = moe_rec_layers();
    if (k < 0 || k >= M) return;
    const size_t NU = (size_t) c_.n_used;
    for (int t = 0; t < B; ++t) {
        uint16_t* dst = pf_tr_ids_.data() + ((size_t) t * (size_t) M + (size_t) k) * NU;
        uint16_t mask = 0;
        for (int j = 0; j < (int) NU; ++j) {
            const int e = ids[(size_t) t * NU + (size_t) j];
            dst[(size_t) j] = (uint16_t) (e >= 0 && e < 0xfffe ? e : 0xffff);
            const bool in_vram = res >= 0 ? res > 0 : ((size_t) e < h_slot.size() && h_slot[(size_t) e] >= 0);
            if (e >= 0 && in_vram) mask |= (uint16_t) (1u << j);
        }
        pf_tr_mask_[(size_t) t * (size_t) M + (size_t) k] = mask;
    }
}

void Model::pf_tr_flush(int B) {
    if (!pf_tr_open_ || !prof::gtr().on()) {
        pf_tr_open_ = false;
        return;
    }
    const size_t M = (size_t) moe_rec_layers();
    const size_t NU = (size_t) c_.n_used;
    for (int t = 0; t < B; ++t) {
        prof::gtr().row((uint32_t) pf_tr_pos_[(size_t) t], tr_win_, prof::kTrPrefill, prof::kAccNa,
                        pf_tr_ids_.data() + (size_t) t * M * NU, pf_tr_mask_.data() + (size_t) t * M);
    }
    ++tr_win_;
    pf_tr_open_ = false;
}

bool Model::read_expert_blob(const Layer& l, int e, uint8_t* dst) const {
    if (l.host_blobs != nullptr) {
        if (l.sparse && l.hslot[(size_t) e] < 0) return false;   // (only in VRAM: the callers never ask for one)
        std::memcpy(dst, l.hb(e), l.blob);
        ++ram_fetch_picks_;
        return true;
    }
    const size_t nr = ssd_readers_.size();
    if (!l.ssd_backed || (size_t) l.gate_file >= nr || (size_t) l.up_file >= nr || (size_t) l.down_file >= nr) return false;
    const bool ok =
        ssd_readers_[(size_t) l.gate_file]->read_span(l.gate_file_off + (uint64_t) e * l.eg_stride, l.eg_stride, dst + l.tr[0]) &&
        ssd_readers_[(size_t) l.up_file]->read_span(l.up_file_off + (uint64_t) e * l.eu_stride, l.eu_stride, dst + l.tr[1]) &&
        ssd_readers_[(size_t) l.down_file]->read_span(l.down_file_off + (uint64_t) e * l.ed_stride, l.ed_stride, dst + l.tr[2]);
    if (ok) ++ssd_fetch_picks_;
    return ok;
}

void Model::sparse_swap(Gpu& gp, Layer& l, int e, int v, int sl, cudaStream_t st) {
    const int a = l.hslot[(size_t) e];
    if (a < 0) throw std::runtime_error("host-sparse: promoting an expert that has no RAM copy");
    if (v >= 0 && l.hslot[(size_t) v] < 0) {
        if (l.hfree.empty()) throw std::runtime_error("host-sparse: no free RAM slot for an evicted expert");
        const int b = l.hfree.back();
        l.hfree.pop_back();
        CK(cudaMemcpyAsync(l.host_blobs + (size_t) b * l.blob, l.fl.vram + (size_t) sl * l.blob, l.blob,
                           cudaMemcpyDeviceToHost, st));
        l.hslot[(size_t) v] = b;
        if (!l.h_hptr.empty() && l.fl.hptr != nullptr) {
            l.h_hptr[(size_t) v] = l.hptr_base + (unsigned long long) b * l.blob;
            CK(cudaMemcpyAsync(const_cast<unsigned long long*>(l.fl.hptr) + v, &l.h_hptr[(size_t) v], sizeof(unsigned long long), cudaMemcpyHostToDevice, st));
        }
    }
    CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) a * l.blob, l.blob,
                       cudaMemcpyHostToDevice, st));
    (void) gp;
}

void Model::sparse_release(Layer& l, int e) {
    const int a = l.hslot[(size_t) e];
    if (a < 0) return;
    l.hslot[(size_t) e] = -1;
    l.hfree.push_back(a);
    if (!l.h_hptr.empty()) l.h_hptr[(size_t) e] = 0ull;   // (device copy left as is: only the lane reads RAM here)
    l.promo_pending_hs = -1;
}

// ---- --sparse-fetch (part Y, ling_sparse_fetch.hpp) ----

void Model::sf_setup() {
    if (!sf_on_) return;
    if ((cal_gpu_ms_ <= 0.0 || cal_cpu_ms_ <= 0.0) && !cal_file_.empty()) {
        // (an explicit --offload skips the calibration: the split plan still takes its saved rates when there are any)
        auto m = sys::cal_load(cal_file_, cal_key_);
        if (m.count("gpu_ms") && m.count("cpu_ms")) {
            cal_gpu_ms_ = std::atof(m["gpu_ms"].c_str());
            cal_cpu_ms_ = std::atof(m["cpu_ms"].c_str());
        }
    }
    sfetch::Rates r;
    r.gpu_ms = cal_gpu_ms_;
    r.cpu_ms = cal_cpu_ms_;
    r.blob_bytes = (double) max_blob_;
    r.dram_gbs = o_.sparse_fetch_dram_gbs;
    sf_tab_ = sfetch::plan_table(o_.sparse_fetch, r);
    sf_lane_ = false;
    for (const auto& l : layers_)
        if (l.spf && lane_layer(l)) sf_lane_ = true;
    const bool gpu_mode = o_.sparse_fetch.mode == sfetch::Mode::kGpu;
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        int n_here = 0;
        for (int il = gp.l0; il < gp.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            if (!l.spf) continue;
            ++n_here;
            if (gp.sf_probe_il < 0) {
                gp.sf_probe_il = il;
                gp.sf_fc_blob = l.blob;
            }
            CK(cudaEventCreateWithFlags(&l.ev_sp_saved, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&l.ev_sp_loaded, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&l.ev_sp_go, cudaEventDisableTiming));
        }
        if (n_here == 0) continue;
        const size_t nl = (size_t) std::max(1, gp.l1 - gp.l0);
        CK(cudaStreamCreateWithFlags(&gp.s_sp, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&gp.ev_sp_issue, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&gp.ev_sf_ids, cudaEventDisableTiming));
        CK(cudaEventCreate(&gp.ev_fc0));
        CK(cudaEventCreate(&gp.ev_fc1));
        gp.h_sp_vals = (Gpu::SpVals*) host_alloc(gp, nl * sizeof(Gpu::SpVals));
        gp.h_sf_nf = (unsigned*) host_alloc(gp, sizeof(unsigned));
        if (gpu_mode) gp.h_sf_ids = (int*) host_alloc(gp, nl * (size_t) win_cap_ * (size_t) c_.n_used * sizeof(int));
    }
    std::string ks;
    for (int m = 1; m <= 8; ++m) ks += (m > 1 ? " " : "") + std::to_string((int) sf_tab_.k[m]);
    std::fprintf(stderr,
                 "ling sparse-fetch: %s%s - fetched of 1..8 misses: %s (gpu %.4f / lane %.4f ms per expert%s); decode "
                 "graph %s\n",
                 sfetch::mode_name(o_.sparse_fetch.mode),
                 o_.sparse_fetch.mode == sfetch::Mode::kMix ? (o_.sparse_fetch.k >= 0 ? " (fixed k)" : " (planned)") : "",
                 ks.c_str(), cal_gpu_ms_, cal_cpu_ms_,
                 o_.sparse_fetch_dram_gbs > 0.0 ? (", DRAM " + std::to_string(o_.sparse_fetch_dram_gbs) + " GB/s").c_str()
                                                : "",
                 (o_.use_graph && active_offload_ == OffloadMode::kGpu && !any_host_unpinned_ && !sf_lane_ &&
                  o_.seam_dir.empty())
                     ? "on"
                     : "off (a layer serves the lane, or the offload is not gpu)");
}

// Phase 1: the victim's bytes VRAM -> the reserved host slot, on the promotion stream after everything the compute
// stream holds now (the last read of that slot's previous holder - a finished promotion's or a prompt's swap)
bool Model::sp_issue(Gpu& gp, Layer& l, int e, int v, int sl) {
    sfetch::Tables t{l.h_slot, l.h_owner, l.hslot, l.hfree};
    if (gp.s_sp == nullptr || !sfetch::issue(t, l.sp, e, v, sl)) return false;
    CK(cudaEventRecord(gp.ev_sp_issue, gp.s));
    CK(cudaStreamWaitEvent(gp.s_sp, gp.ev_sp_issue, 0));
    CK(cudaMemcpyAsync(l.host_blobs + (size_t) l.sp.b * l.blob, l.fl.vram + (size_t) sl * l.blob, l.blob,
                       cudaMemcpyDeviceToHost, gp.s_sp));
    CK(cudaEventRecord(l.ev_sp_saved, gp.s_sp));
    return true;
}

// Phases 2 and 3 at a window boundary (wait: each copy waited for - a flush).  The table writes go on the compute
// stream, so the next window's kernels see them and no earlier kernel does.
void Model::sp_advance(Gpu& gp, Layer& l, int il, bool wait) {
    if (!l.sp.active()) return;
    auto ready = [&](cudaEvent_t ev) -> bool {
        if (wait) {
            CK(cudaEventSynchronize(ev));
            return true;
        }
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) {
            (void) cudaGetLastError();   // (not ready is not an error)
            return false;
        }
        CK(q);
        return true;
    };
    sfetch::Tables t{l.h_slot, l.h_owner, l.hslot, l.hfree};
    Gpu::SpVals& hv = gp.h_sp_vals[(size_t) (il - gp.l0)];
    if (l.sp.ph == sfetch::Phase::kSaving) {
        if (!ready(l.ev_sp_saved)) return;
        const int v = l.sp.v, sl = l.sp.sl, a = l.sp.a, b = l.sp.b;
        if (!sfetch::publish(t, l.sp)) return;   // (dropped: the tables moved - not on any path that flushes first)
        hv.hptr = l.hptr_base + (unsigned long long) b * l.blob;
        l.h_hptr[(size_t) v] = hv.hptr;
        CK(cudaMemcpyAsync(const_cast<unsigned long long*>(l.fl.hptr) + v, &hv.hptr, sizeof(unsigned long long),
                           cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(l.fl.slot + v, gp.h_neg1, sizeof(int), cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(l.fl.owner + sl, gp.h_neg1, sizeof(int), cudaMemcpyHostToDevice, gp.s));
        CK(cudaEventRecord(l.ev_sp_go, gp.s));
        CK(cudaStreamWaitEvent(gp.s_sp, l.ev_sp_go, 0));   // (no kernel reads vram[sl] after this point)
        CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) a * l.blob, l.blob,
                           cudaMemcpyHostToDevice, gp.s_sp));
        CK(cudaEventRecord(l.ev_sp_loaded, gp.s_sp));
        if (!wait) return;
    }
    if (l.sp.ph == sfetch::Phase::kLoading) {
        if (!ready(l.ev_sp_loaded)) return;
        const int e = l.sp.e, sl = l.sp.sl;
        if (!sfetch::finish(t, l.sp)) return;
        hv.slot = sl;
        hv.owner = e;
        l.h_hptr[(size_t) e] = 0ull;   // (device entry left: a resident expert's pointer is never read)
        CK(cudaMemcpyAsync(l.fl.slot + e, &hv.slot, sizeof(int), cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(l.fl.owner + sl, &hv.owner, sizeof(int), cudaMemcpyHostToDevice, gp.s));
        ++cpu_admitted_;
    }
}

void Model::sf_flush() {
    if (!sf_on_) return;
    for (auto& gp : gpus_) {
        if (gp.s_sp == nullptr) continue;
        set_dev(gp.dev);
        for (int il = gp.l0; il < gp.l1; ++il)
            if (layers_[(size_t) il].spf) sp_advance(gp, layers_[(size_t) il], il, true);
        gp.sf_fc_pending = false;
    }
    sf_rows_ = 0;   // (the last window's ids are not decided on after a prompt, a loan or a reset)
}

void Model::sf_between() {
    if (!sf_on_) return;
    const int NU = c_.n_used, NE = c_.n_expert;
    for (auto& gp : gpus_) {
        if (gp.s_sp == nullptr) continue;
        set_dev(gp.dev);
        for (int il = gp.l0; il < gp.l1; ++il)
            if (layers_[(size_t) il].spf) sp_advance(gp, layers_[(size_t) il], il, false);
        if (gp.sf_fc_pending) {   // (the sampled fetch copy of an earlier window)
            const cudaError_t q = cudaEventQuery(gp.ev_fc1);
            if (q == cudaSuccess) {
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, gp.ev_fc0, gp.ev_fc1));
                sf_fetch_ms_ += (double) ms;
                sf_fetch_bytes_ += (double) *gp.h_sf_nf * (double) gp.sf_fc_blob;
                gp.sf_fc_pending = false;
            } else if (q == cudaErrorNotReady) {
                (void) cudaGetLastError();
            } else {
                CK(q);
            }
        }
    }
    if (sf_rows_ <= 0) return;
    // --sparse-fetch gpu: the promotion decisions of the last window, from its routing ids (no route read back
    // inside the window, so the window can be a graph); the same block as the lane path's, all misses candidates
    const int W = sf_rows_;
    sf_rows_ = 0;
    std::vector<hy4::CpuEntry> cands;
    for (auto& gp : gpus_) {
        if (gp.h_sf_ids == nullptr) continue;
        set_dev(gp.dev);
        CK(cudaEventSynchronize(gp.ev_sf_ids));
        for (int il = std::max(gp.l0, c_.n_dense_lead); il < gp.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            if (!sf_gpu_layer(l)) continue;
            const int* ids = gp.h_sf_ids + (size_t) (il - gp.l0) * (size_t) win_cap_ * (size_t) NU;
            cands.clear();
            for (int i = 0; i < W * NU; ++i) {
                const int e = ids[i];
                if (e >= 0 && e < NE && l.h_slot[(size_t) e] < 0) cands.push_back({i / NU, e, 0.0f});
            }
            promo_layer_block(gp, l, il, W, 0, ids, cands);
        }
    }
}

void Model::sf_after_window(int W) {
    if (!sf_on_) return;
    bool any = false;
    for (auto& gp : gpus_) {
        if (gp.h_sf_ids == nullptr) continue;
        set_dev(gp.dev);
        CK(cudaEventRecord(gp.ev_sf_ids, gp.s));
        any = true;
    }
    if (any) sf_rows_ = W;
}

// The sampled fetch timing: one layer a GPU (the first --sparse-fetch layer), outside a graph capture, one window
// at a time - an event pair around its fetch copy and the copy count, read at the next boundary
bool Model::sf_probe_begin(Gpu& gp, int il) {
    if (!o_.sparse_fetch_given || prof_suspend_ || il != gp.sf_probe_il || gp.sf_fc_pending || gp.ev_fc0 == nullptr)
        return false;
    // (the copy count first: the resolve wrote it, and the end event then covers its read-back too)
    CK(cudaMemcpyAsync(gp.h_sf_nf, gp.fxs.nf, sizeof(unsigned), cudaMemcpyDeviceToHost, gp.s));
    CK(cudaEventRecord(gp.ev_fc0, gp.s));
    return true;
}

void Model::sf_probe_end(Gpu& gp) {
    CK(cudaEventRecord(gp.ev_fc1, gp.s));
    gp.sf_fc_pending = true;
}

bool Model::promo_async_layer(const Layer& l) const {
    const bool types_ok = par::supported(l.etg) && par::supported(l.etd);
    return promo::layer_eligible(o_.promote_async, l.n_res, c_.n_expert, l.host_blobs != nullptr && l.host_pinned,
                                 l.sparse, l.mixed_gu(), o_.lane_parity, types_ok);
}

// --promote-async: expert e copied RAM -> a spare buffer on s_copy; the victim v keeps slot sl (and is still computed
// from it) until promo_async_switch() puts the copy there between tokens. One promotion in flight a layer.
bool Model::promo_async_issue(Gpu& gp, Layer& l, int e, int v, int sl) {
    if (l.apromo.active()) return false;
    const int b = gp.pa_pool.acquire();
    if (b < 0) {
        ++pa_no_buf_;
        return false;
    }
    // (the buffer's last switch read it on s: the copy over it waits for that read)
    CK(cudaStreamWaitEvent(gp.s_copy, gp.pa_free[(size_t) b], 0));
    CK(cudaMemcpyAsync(gp.pa_buf + (size_t) b * max_blob_, l.hb(e), l.blob, cudaMemcpyHostToDevice, gp.s_copy));
    CK(cudaEventRecord(gp.pa_done[(size_t) b], gp.s_copy));
    l.apromo = promo::Pending{e, v, sl, b};
    gp.pa_pending.push_back(&l);
    ++pa_issued_;
    return true;
}

// Between tokens (step / step_window, before any layer runs) and before a prompt, a picture's VRAM loan or a reset:
// each finished copy is put into its victim's slot (device-to-device on s, after every earlier read of the victim
// on s) and the slot table follows on s, so the next token's kernels see either the old expert or the new one,
// whole. wait: every copy in flight is waited for (--repeatable: the switches then do not depend on timing).
void Model::promo_async_switch(bool wait) {
    if (o_.promote_async <= 0) return;
    for (auto& gp : gpus_) {
        if (gp.pa_pending.empty()) continue;
        set_dev(gp.dev);
        std::vector<Layer*> keep;
        for (Layer* lp : gp.pa_pending) {
            Layer& l = *lp;
            const promo::Pending p = l.apromo;
            if (!p.active()) continue;
            cudaEvent_t done = gp.pa_done[(size_t) p.buf];
            if (wait) {
                CK(cudaEventSynchronize(done));
            } else {
                const cudaError_t q = cudaEventQuery(done);
                if (q == cudaErrorNotReady) {
                    (void) cudaGetLastError();   // (not ready is not an error: clear it)
                    keep.push_back(lp);
                    continue;
                }
                CK(q);
            }
            if (promo::apply(l.h_slot, l.h_owner, p)) {
                // (the pinned values of this buffer: its last switch's copies are done, they came before pa_free)
                CK(cudaEventSynchronize(gp.pa_free[(size_t) p.buf]));
                int* hv = gp.h_pa_vals + (size_t) p.buf * 2;
                hv[0] = p.sl;
                hv[1] = p.e;
                CK(cudaMemcpyAsync(l.fl.vram + (size_t) p.sl * l.blob, gp.pa_buf + (size_t) p.buf * max_blob_, l.blob,
                                   cudaMemcpyDeviceToDevice, gp.s));
                CK(cudaMemcpyAsync(l.fl.slot + p.v, gp.h_neg1, sizeof(int), cudaMemcpyHostToDevice, gp.s));
                CK(cudaMemcpyAsync(l.fl.slot + p.e, &hv[0], sizeof(int), cudaMemcpyHostToDevice, gp.s));
                if (l.fl.owner != nullptr)
                    CK(cudaMemcpyAsync(l.fl.owner + p.sl, &hv[1], sizeof(int), cudaMemcpyHostToDevice, gp.s));
                ++pa_switched_;
                ++cpu_admitted_;
            } else {
                ++pa_dropped_;
            }
            CK(cudaEventRecord(gp.pa_free[(size_t) p.buf], gp.s));
            gp.pa_pool.release(p.buf);
            l.apromo = promo::Pending{};
        }
        gp.pa_pending.swap(keep);
    }
}

void Model::run_cpu_entries(Layer& l, const std::vector<hy4::CpuEntry>& entries, const float* x, int T, float* out) {
    if (!lane_ok(l))   // (a mixed layer the lane has no format for: its callers keep those on the GPU fetch)
        throw std::runtime_error("cpu lane: a layer whose gate and up experts are of different types");
    if (entries.empty()) {
        std::fill(out, out + (size_t) T * c_.n_embd, 0.0f);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int E = c_.n_embd, FE = c_.n_ff_exp;
    if (l.host_blobs != nullptr) {
        ram_fetch_picks_ += (unsigned long long) entries.size();
        if (o_.lane_parity && par::supported(l.etg) && par::supported(l.etd)) {
            thread_local std::vector<const uint8_t*> gp_v, up_v, dp_v;
            gp_v.resize((size_t) c_.n_expert);
            up_v.resize((size_t) c_.n_expert);
            dp_v.resize((size_t) c_.n_expert);
            for (const auto& ce : entries) {
                const uint8_t* b = l.host_blobs + (size_t) ce.e * l.blob;
                gp_v[(size_t) ce.e] = b + l.tr[0];
                up_v[(size_t) ce.e] = b + l.tr[1];
                dp_v[(size_t) ce.e] = b + l.tr[2];
            }
            par::cpu_experts_parity(*lane_, l.etg, l.etd, E, FE, l.cex.limit, entries, gp_v.data(), up_v.data(),
                                    dp_v.data(), x, T, out);
        } else if (l.sparse) {
            // (host slots, not expert ids; an expert evicted this token is still on its way VRAM -> RAM: wait for it)
            thread_local std::vector<hy4::CpuEntry> mapped;
            mapped.clear();
            mapped.reserve(entries.size());
            bool wait_victim = false;
            for (const auto& ce : entries) {
                const int hs = l.hslot[(size_t) ce.e];
                if (hs < 0) throw std::runtime_error("host-sparse: CPU lane asked for an expert that is only in VRAM");
                if (ce.e == l.promo_pending_v) wait_victim = true;
                mapped.push_back({ce.t, hs, ce.w});
            }
            if (wait_victim) CK(cudaEventSynchronize(l.ev_promo));
            // (--lane-graph, part X: a victim whose save the window's start ordered before the card - settled here
            //  before its host slot is read; a wait counts as a protocol miss, lane_svw=)
            if (l.lg_save.armed()) {
                bool reads_victim = false;
                for (const auto& ce : entries) reads_victim = reads_victim || l.lg_save.covers(ce.e);
                if (reads_victim &&
                    l.lg_save.settle(
                        [&] {
                            const cudaError_t q = cudaEventQuery(l.ev_promo);
                            if (q == cudaErrorNotReady) {
                                (void) cudaGetLastError();
                                return false;
                            }
                            CK(q);
                            return true;
                        },
                        [&] { CK(cudaEventSynchronize(l.ev_promo)); }))
                    ++lg_save_waits_;
            }
            hy4::cpu_experts(*lane_, l.cex, mapped, x, T, out);
            if (o_.sparse_fetch_given) {   // (--sparse-fetch's STAT: the lane's distinct experts, bytes and time)
                int n_uniq = 0;
                for (size_t i = 0; i < mapped.size(); ++i) {
                    bool seen = false;
                    for (size_t j = 0; j < i && !seen; ++j) seen = mapped[j].e == mapped[i].e;
                    n_uniq += seen ? 0 : 1;
                }
                sf_lane_exp_ += (unsigned long long) n_uniq;
                sf_lane_bytes_ += (double) n_uniq * (double) l.blob;
                sf_lane_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        } else {
            hy4::cpu_experts(*lane_, l.cex, entries, x, T, out);
        }
    } else {
        std::vector<int> uniq;
        uniq.reserve(entries.size());
        for (const auto& ce : entries) {
            if (std::find(uniq.begin(), uniq.end(), ce.e) == uniq.end()) uniq.push_back(ce.e);
        }
        // The SSD tier's read stage: one buffer per calling thread, reused from call to call, so a decode does not
        // read a layer's misses into a fresh allocation every token.  A layer whose misses were far wider than the
        // next one's gives the difference back (pfmem::ssd_stage_release) instead of holding a whole tier's worth of
        // expert bytes for the rest of the run.
        struct SsdStage {
            uint8_t* p = nullptr;
            size_t cap = 0;
            ~SsdStage() { std::free(p); }
        };
        thread_local SsdStage stage;
        const size_t need = uniq.size() * l.blob;
        if (stage.cap < need || pfmem::ssd_stage_release(stage.cap, need)) {
            std::free(stage.p);
            stage.p = need > 0 ? (uint8_t*) std::malloc(need) : nullptr;
            stage.cap = stage.p != nullptr ? need : 0;
            if (stage.p == nullptr) throw std::bad_alloc();
        }
        uint8_t* ssd_p = stage.p;
        std::atomic<bool> io_ok{true};
        auto rd = [&, ssd_p](int idx) {
            if (!read_expert_blob(l, uniq[(size_t) idx], ssd_p + (size_t) idx * l.blob)) io_ok.store(false);
        };
        {
            LING_PROF_SCOPE(Ssd);   // (part H: the misses that had to come off the SSD)
            if (lane_ && uniq.size() >= 2) lane_->parallel_for((int) uniq.size(), rd);
            else for (int i = 0; i < (int) uniq.size(); ++i) rd(i);
        }
        if (!io_ok.load()) throw std::runtime_error("SSD expert read failed");

        std::vector<hy4::CpuEntry> remapped;
        remapped.reserve(entries.size());
        for (const auto& ce : entries) {
            const int local = (int) (std::find(uniq.begin(), uniq.end(), ce.e) - uniq.begin());
            remapped.push_back({ce.t, local, ce.w});
        }
        if (o_.lane_parity && par::supported(l.etg) && par::supported(l.etd)) {
            std::vector<const uint8_t*> gp_v(uniq.size()), up_v(uniq.size()), dp_v(uniq.size());
            for (size_t i = 0; i < uniq.size(); ++i) {
                const uint8_t* b = ssd_p + i * l.blob;
                gp_v[i] = b + l.tr[0];
                up_v[i] = b + l.tr[1];
                dp_v[i] = b + l.tr[2];
            }
            par::cpu_experts_parity(*lane_, l.etg, l.etd, E, FE, l.cex.limit, remapped, gp_v.data(), up_v.data(),
                                    dp_v.data(), x, T, out);
        } else {
            hy4::CpuExperts tmp = l.cex;
            tmp.gate = ssd_p + l.tr[0];
            tmp.up = ssd_p + l.tr[1];
            tmp.down = ssd_p + l.tr[2];
            tmp.step = l.blob;
            hy4::cpu_experts(*lane_, tmp, remapped, x, T, out);
        }
    }
    if (T == 1 && !o_.repeatable && l.host_blobs != nullptr) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
                          (double) entries.size();
        if (cpu_ema_ms_per_exp_ <= 0.0) cpu_ema_ms_per_exp_ = ms;
        else cpu_ema_ms_per_exp_ = 0.92 * cpu_ema_ms_per_exp_ + 0.08 * ms;
        if (base_cpu_ms_per_exp_ > 0.0 && l.host_pinned) {
            if (cpu_ema_ms_per_exp_ > base_cpu_ms_per_exp_ * 2.0) busy_pc_shift_ = 2;
            else if (cpu_ema_ms_per_exp_ < base_cpu_ms_per_exp_ * 1.35) busy_pc_shift_ = 0;
        }
    }
}

void Model::flush_dev_profile() {
    std::vector<unsigned> tmp((size_t) c_.n_expert);
    auto one = [&](Layer& l) {
        if (l.d_prof == nullptr || l.profile_counts.size() != (size_t) c_.n_expert) return;
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
        CK(cudaMemcpy(tmp.data(), l.d_prof, tmp.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        CK(cudaMemset(l.d_prof, 0, tmp.size() * sizeof(unsigned)));
        for (size_t e = 0; e < tmp.size(); ++e) l.profile_counts[e] += tmp[e];
    };
    for (int il = c_.n_dense_lead; il < c_.n_layers; ++il) one(layers_[(size_t) il]);
    if (mtp_loaded_) one(mtp_.layer);
}

bool Model::save_profile_now(const std::string& path, std::string& err) const {
    const int n_main = c_.n_layers - c_.n_dense_lead;
    const int n_moe = n_main + (mtp_loaded_ ? 1 : 0);
    sys::ExpertProfile pr;
    pr.n_moe_layers = (uint32_t) n_moe;
    pr.n_expert = (uint32_t) c_.n_expert;
    pr.counts.assign((size_t) n_moe * (size_t) c_.n_expert, 0);
    for (int il = c_.n_dense_lead; il < c_.n_layers; ++il) {
        const auto& pc = layers_[(size_t) il].profile_counts;
        if (pc.size() == (size_t) c_.n_expert)
            std::copy(pc.begin(), pc.end(), pr.counts.begin() + (size_t) (il - c_.n_dense_lead) * c_.n_expert);
    }
    if (mtp_loaded_ && mtp_.layer.profile_counts.size() == (size_t) c_.n_expert) {
        std::copy(mtp_.layer.profile_counts.begin(), mtp_.layer.profile_counts.end(),
                  pr.counts.begin() + (size_t) (c_.n_layers - c_.n_dense_lead) * c_.n_expert);
    }
    // (a run that routed nothing - started and stopped before any decode - would replace the profile with zeros,
    //  i.e. with no placement at all: the file on disk stays as it is)
    if (sys::profile_run_tokens(pr, n_main, c_.n_used) <= 0.0) {
        std::fprintf(stderr, "ling profile: nothing routed in this run, %s kept\n", path.c_str());
        return true;
    }
    if (o_.profile_accumulate <= 0.0) return pr.save(path, err);
    sys::ExpertProfile out;
    sys::ProfileMerge info;
    if (!sys::merge_profile(profile_base_, pr, o_.profile_accumulate, n_main, c_.n_used, out, info, err)) return false;
    if (!out.save(path, err)) return false;
    std::fprintf(stderr, "ling profile: saved %s (this run %.0f tokens/layer, earlier profile weight %.3f%s)\n",
                 path.c_str(), info.run_tokens, info.base_weight, info.scaled < 1.0 ? ", scaled down" : "");
    return true;
}

// ------------------------------ seam dumps ------------------------------

void Model::dump_seam_f32(Gpu& gp, const std::string& name, const float* dev, size_t n) {
    if (o_.seam_dir.empty()) return;
    set_dev(gp.dev);
    std::vector<float> tmp(n);
    CK(cudaMemcpyAsync(tmp.data(), dev, n * 4, cudaMemcpyDeviceToHost, gp.s));
    CK(cudaStreamSynchronize(gp.s));
    const std::string path = o_.seam_dir + "/" + name + ".f32";
    FILE* f = std::fopen(path.c_str(), "ab");
    if (f == nullptr) throw std::runtime_error("cannot open seam file " + path);
    std::fwrite(tmp.data(), 4, n, f);
    std::fclose(f);
}

void Model::dump_seam_i32(Gpu& gp, const std::string& name, const int* dev, size_t n) {
    if (o_.seam_dir.empty()) return;
    set_dev(gp.dev);
    std::vector<int> tmp(n);
    CK(cudaMemcpyAsync(tmp.data(), dev, n * 4, cudaMemcpyDeviceToHost, gp.s));
    CK(cudaStreamSynchronize(gp.s));
    const std::string path = o_.seam_dir + "/" + name + ".i32";
    FILE* f = std::fopen(path.c_str(), "ab");
    if (f == nullptr) throw std::runtime_error("cannot open seam file " + path);
    std::fwrite(tmp.data(), 4, n, f);
    std::fclose(f);
}

// ------------------------------ multi-GPU transfer ------------------------------

void Model::transfer_bytes(int g_from, int g_to, const void* p_src, void* p_dst, size_t bytes) {
    if (bytes == 0) return;
    Gpu& src = gpus_[(size_t) g_from];
    Gpu& dst = gpus_[(size_t) g_to];
    if (p2p_mat_[(size_t) g_from][(size_t) g_to]) {
        set_dev(src.dev);
        CK(cudaEventRecord(src.ev_xfer, src.s));
        set_dev(dst.dev);
        CK(cudaStreamWaitEvent(dst.s, src.ev_xfer, 0));
        CK(cudaMemcpyPeerAsync(p_dst, dst.dev, p_src, src.dev, bytes, dst.s));
        CK(cudaEventRecord(dst.ev_xfer, dst.s));
        set_dev(src.dev);
        CK(cudaStreamWaitEvent(src.s, dst.ev_xfer, 0));
        set_dev(dst.dev);
        return;
    }
    const size_t chunk = (size_t) std::max(1, src.pf_cap) * (size_t) c_.n_embd * sizeof(float);
    const uint8_t* sp = (const uint8_t*) p_src;
    uint8_t* dp = (uint8_t*) p_dst;
    for (size_t off = 0; off < bytes; off += chunk) {
        const size_t n = std::min(chunk, bytes - off);
        set_dev(src.dev);
        CK(cudaMemcpyAsync(src.h_xfer, sp + off, n, cudaMemcpyDeviceToHost, src.s));
        CK(cudaEventRecord(src.ev_xfer, src.s));
        set_dev(dst.dev);
        CK(cudaStreamWaitEvent(dst.s, src.ev_xfer, 0));
        CK(cudaMemcpyAsync(dp + off, src.h_xfer, n, cudaMemcpyHostToDevice, dst.s));
        CK(cudaEventRecord(dst.ev_xfer, dst.s));
        set_dev(src.dev);
        CK(cudaStreamWaitEvent(src.s, dst.ev_xfer, 0));
        set_dev(dst.dev);
    }
}

void Model::transfer_buf(int g_from, int g_to, const float* p_src, float* p_dst, size_t floats) {
    transfer_bytes(g_from, g_to, p_src, p_dst, floats * sizeof(float));
}

void Model::transfer_x(int g_from, int g_to, int T, bool prefill_buf) {
    Gpu& src = gpus_[(size_t) g_from];
    Gpu& dst = gpus_[(size_t) g_to];
    transfer_buf(g_from, g_to, prefill_buf ? src.pf_x : src.x, prefill_buf ? dst.pf_x : dst.x,
                 (size_t) T * (size_t) c_.n_embd);
}

// ------------------------------ single-token decode ------------------------------

void Model::kda_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x) {
    const Config& c = c_;
    const int DI = c.d_inner(), H = c.n_head;
    cudaStream_t s = gp.s;
    iq::MvJob j[6];
    auto mk = [&](const Mat& m, float* y, const float* bias = nullptr) {
        return iq::MvJob{m.p, m.ld, m.type, m.k, m.n, 1, gp.xq, gp.xd, y, (size_t) m.n, bias, 1.0f};
    };
    j[0] = mk(l.wq, gp.q);
    j[1] = mk(l.wk, gp.k);
    j[2] = mk(l.wv, gp.v);
    j[3] = mk(l.wf, gp.f, l.dt_bias);
    j[4] = mk(l.wbeta, gp.beta);
    j[5] = mk(l.wg, gp.g2);
    if (!iq::mv(j, 6, s)) throw std::runtime_error("kda: type not supported");

    k::kda_prep_full(gp.q, gp.k, gp.v, gp.f, l.conv_q, l.conv_k, l.conv_v, l.conv_state, l.ssm_a, c.kda_lb, c.eps, H,
                     c.kda_head, c.d_conv, gp.qc, gp.kc, gp.vc, gp.g1, s);
    if (seam) dump_seam_f32(gp, "kda_gate-" + std::to_string(il), gp.g1, (size_t) DI);

    k::kda_rec_q8(gp.qc, gp.kc, gp.vc, gp.g1, gp.beta, l.state, gp.g2, l.ssm_norm, c.eps, H, c.kda_head, gp.xq2, gp.xd2,
                  seam ? gp.raw_o : nullptr, s);
    if (seam) dump_seam_f32(gp, "attn_output-" + std::to_string(il), gp.raw_o, (size_t) DI);

    iq::MvJob o{l.wo.p, l.wo.ld, l.wo.type, l.wo.k, l.wo.n, 1, gp.xq2, gp.xd2, gp.out, (size_t) l.wo.n, nullptr, 1.0f};
    if (!iq::mv(&o, 1, s)) throw std::runtime_error("kda: output type not supported");
    if (seam) dump_seam_f32(gp, "kda_out-" + std::to_string(il), gp.out, (size_t) c.n_embd);
    if (add_to_x) hy::add(gp.x, gp.out, (size_t) c.n_embd, s);
}

void Model::mla_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x, int kv_start) {
    const Config& c = c_;
    const int H = c.n_head, KL = c.kv_lora, R = c.n_rot;
    cudaStream_t s = gp.s;
    iq::MvJob j[3];
    auto mk = [&](const Mat& m, float* y) {
        return iq::MvJob{m.p, m.ld, m.type, m.k, m.n, 1, gp.xq, gp.xd, y, (size_t) m.n, nullptr, 1.0f};
    };
    j[0] = mk(l.wqm, gp.qm);
    j[1] = mk(l.wkva, gp.kvall);
    j[2] = mk(l.wgate, gp.gate);
    if (!iq::mv(j, 3, s)) throw std::runtime_error("mla: type not supported");

    k::mla_q_prep(gp.qm, 1, H, c.qk_head, c.qk_nope, R, gp.d_step + 1, 0, c.rope_base, gp.q8n, gp.d8n, nullptr, s, gp.d_step + 3);
    iq::MvJob kb{l.wkb.p, l.wkb.ld, l.wkb.type, c.qk_nope, KL, 1, gp.q8n, gp.d8n, gp.q_abs, (size_t) KL, nullptr, 1.0f};
    if (!iq::mv_heads(kb, H, (size_t) KL * l.wkb.ld, (size_t) c.qk_nope, (size_t) (c.qk_nope / 32), (size_t) KL, s))
        throw std::runtime_error("mla: k_b type not supported");

    k::kv_store_split(gp.kvall, 1, KL, R, l.kv_a_norm, c.eps, gp.d_step + 1, 0, c.rope_base, l.lat, o_.kv_q8, l.k_pe, s, gp.d_step + 3);

    const size_t row_bytes = o_.kv_q8 ? (size_t) KL + (size_t) (KL / 32) * 2 : (size_t) KL * sizeof(uint16_t);
    const void* lat = (const uint8_t*) l.lat + (size_t) kv_start * row_bytes;
    const uint16_t* k_pe = l.k_pe + (size_t) kv_start * R;
    if (!k::mla_dec_wmma(gp.q_abs, gp.qm, c.qk_head, c.qk_nope, lat, o_.kv_q8 ? 1 : 0, k_pe, o_.ctx - kv_start,
                         gp.d_step + 2, 1, H, KL, R, 1.0f / sqrtf((float) c.qk_head), gp.mla_part, gp.ctxo, s)) {
        if (!glmd::mla_dec(gp.q_abs, gp.qm, c.qk_head, c.qk_nope, lat, o_.kv_q8 ? 1 : 0, k_pe, gp.d_iota, o_.ctx - kv_start,
                           gp.d_step + 2, H, KL, R, 1.0f / sqrtf((float) c.qk_head), gp.mla_part, gp.ctxo, s))
            throw std::runtime_error("mla: mla_dec refused shape");
    }

    hy::q8_heads(gp.ctxo, (size_t) H * KL, (size_t) KL, 1, H, KL, gp.q8c, gp.d8c, s);
    iq::MvJob vb{l.wvb.p, l.wvb.ld, l.wvb.type, KL, c.v_head, 1, gp.q8c, gp.d8c, gp.o128, (size_t) c.v_head, nullptr,
                 1.0f};
    if (!iq::mv_heads(vb, H, (size_t) c.v_head * l.wvb.ld, (size_t) KL, (size_t) (KL / 32), (size_t) c.v_head, s))
        throw std::runtime_error("mla: v_b type not supported");
    if (seam) dump_seam_f32(gp, "kqv_out-" + std::to_string(il), gp.o128, (size_t) H * c.v_head);

    k::head_gate_out(gp.o128, gp.gate, 1, H, c.v_head, gp.xq2, gp.xd2, nullptr, s);
    iq::MvJob o{l.wom.p, l.wom.ld, l.wom.type, l.wom.k, l.wom.n, 1, gp.xq2, gp.xd2, gp.out, (size_t) l.wom.n, nullptr,
                1.0f};
    if (!iq::mv(&o, 1, s)) throw std::runtime_error("mla: output type not supported");
    if (seam) dump_seam_f32(gp, "mla_out-" + std::to_string(il), gp.out, (size_t) c.n_embd);
    if (add_to_x) hy::add(gp.x, gp.out, (size_t) c.n_embd, s);
}

void Model::ffn_dense_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm) {
    const Config& c = c_;
    cudaStream_t s = gp.s;
    iq::MvJob j[2] = {
        {l.fg.p, l.fg.ld, l.fg.type, l.fg.k, l.fg.n, 1, gp.xq, gp.xd, gp.gu, (size_t) l.fg.n, nullptr, 1.0f},
        {l.fu.p, l.fu.ld, l.fu.type, l.fu.k, l.fu.n, 1, gp.xq, gp.xd, gp.gu + c.n_ff, (size_t) l.fu.n, nullptr, 1.0f},
    };
    if (!iq::mv(j, 2, s)) throw std::runtime_error("ffn: type not supported");
    k::swiglu_clamp_out(gp.gu, gp.gu + c.n_ff, 1, c.n_ff, c.clamp_shexp[il], seam ? gp.eh : nullptr, gp.ehq, gp.ehd,
                        nullptr, s);
    iq::MvJob d{l.fd.p, l.fd.ld, l.fd.type, l.fd.k, l.fd.n, 1, gp.ehq, gp.ehd, gp.out, (size_t) l.fd.n, nullptr, 1.0f};
    if (!iq::mv(&d, 1, s)) throw std::runtime_error("ffn: down type not supported");
    if (next_norm != nullptr && !seam) {
        k::add_rmsnorm_q8(gp.x, gp.out, next_norm, 1, c.n_embd, c.eps, gp.cur, gp.xq, gp.xd, s);
    } else {
        hy::add(gp.x, gp.out, (size_t) c.n_embd, s);
    }
}

// ------------------------------ --lane-graph (part M) ------------------------------
//
// One window's whole layer run is a single graph; a layer whose experts partly live in RAM hangs its CPU lane
// behind a doorbell (ling_lane_graph.hpp's protocol) instead of stopping the card for a D2H copy, a host compute and
// an H2D copy.  The decode thread, which launched the graph, is the lane: it polls the doorbells of the layers the
// card has reached, computes those layers' rows into mapped memory and acks; the card's stream waits for the ack.
//
// What stays outside the graph - and why:
//  * a promotion's copies and the completion of the previous one (`promo_pending`): they move VRAM slots that the
//    captured graph's addresses cannot follow, and they are between windows anyway (a window's layer only touches its
//    own layer's tables, so a copy that lands by the window's end is the same residency the plain path has at that
//    layer of the next token);
//  * the staging of the next token (`k::set_step`) and the head/sampling, as before.

bool Model::lane_layer(const Layer& l) const {
    // (--sparse-fetch: gpu - every miss fetched, no lane; mix - the split's rest on the lane, whatever the offload)
    if (l.spf) return o_.sparse_fetch.mode == sfetch::Mode::kMix && l.n_res < c_.n_expert;
    // (the same test ffn_moe_decode / ffn_moe_decode_win make: --lane-graph must not see a different set of lanes)
    // (lane_ok: a mixed gate/up layer only with --lane-mixed, part N)
    return laneg::lane_layer_rule(l.n_res >= c_.n_expert, lane_ok(l), active_offload_ == OffloadMode::kCpu,
                                  active_offload_ == OffloadMode::kMix, l.host_pinned);
}

int Model::k_gpu_for(const Layer& l) const {
    return laneg::k_gpu_rule(o_.repeatable, l.host_pinned, l.sparse, active_offload_ == OffloadMode::kMix, busy_pc_shift_,
                             o_.mix_k_gpu);
}

void Model::lg_init() {
    lg_on_ = false;
    if (!o_.lane_graph) return;
    auto off = [&](const char* why) {
        std::fprintf(stderr, "ling lane-graph: off (%s) - the plain lane path, as without --lane-graph\n", why);
    };
    if (!o_.use_graph) return off("--no-graph/--repeatable: there is no graph to put the doorbells in");
    if (gpus_.size() != 1) return off("a layer split's transfer between the stages must be enqueued behind the "
                                       "previous stage's launch, which the launch thread owns - the single-card path "
                                       "only");
    if (o_.lane_parity) return off("--lane-parity/--repeatable sums the lane's rows in order on the card (its own "
                                   "path, not this one)");
    // (--host-sparse, part X: no longer a reason to stay off.  Its host slots move only between windows - the
    //  completion before the launch, the promotion after the graph is done - and a victim's RAM save, the one copy
    //  that writes a host slot the lane may read next, is ordered before the window's publishes (PromoWait) and
    //  checked by the lane itself (Layer::lg_save).  See lg_complete_promo.)
    if (active_offload_ == OffloadMode::kGpu) return off("--offload gpu: no layer takes the CPU lane");
    // (F3 integration: --sparse-fetch moves the host-sparse layers' misses through its own slot protocol and split
    //  (part Y); the lane graph's doorbells and promotion ordering (part X) were built and checked without it)
    if (sf_on_) return off("--sparse-fetch: the host-sparse layers take Y's fetch/lane split, not the lane graph");
    if (c_.n_embd % 4 != 0) return off("n_embd is not a multiple of 4 (the mapped regions' alignment)");
    // (the decode's graph is off in these two, so the doorbells would never be recorded - said here, not silently)
    if (any_host_unpinned_) return off("a layer's experts sit in pageable (unpinned) host memory: the decode takes no "
                                       "graph there");
    if (!o_.seam_dir.empty()) return off("LING_SEAM_DIR dumps every layer from the host: the decode takes no graph");
    Gpu& gp = gpus_[0];
    set_dev(gp.dev);
    // the layers that take the lane, one doorbell each
    int n_slots = 0;
    for (int il = gp.l0; il < gp.l1; ++il) n_slots += lane_layer(layers_[(size_t) il]) ? 1 : 0;
    if (n_slots == 0) return off("no layer of this configuration has a CPU lane");
    const int W = win_cap_;
    const size_t E = (size_t) c_.n_embd;
    const size_t x_bytes = align256((size_t) W * E * sizeof(float));
    const size_t db_bytes = align256(sizeof(laneg::Doorbell));
    const size_t pk_bytes = align256(k::RoutePackWin::bytes(rpk_cap_));
    gp.lg_slots.assign((size_t) (gp.l1 - gp.l0), Gpu::LaneSlot{});
    gp.lg_hs.assign((size_t) (gp.l1 - gp.l0), laneg::Slot{});
    for (int il = gp.l0; il < gp.l1; ++il) {
        Gpu::LaneSlot& sl = gp.lg_slots[(size_t) (il - gp.l0)];
        gp.lg_hs[(size_t) (il - gp.l0)] = laneg::Slot{};
        if (!lane_layer(layers_[(size_t) il])) continue;
        void* h = nullptr;
        CK(cudaHostAlloc(&h, db_bytes + pk_bytes + 2 * x_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        gp.host_allocs.push_back(h);
        void* m = nullptr;
        CK(cudaHostGetDevicePointer(&m, h, 0));
        uint8_t* hb = (uint8_t*) h;
        uint8_t* mb = (uint8_t*) m;
        size_t off = 0;
        sl.h_db = (laneg::Doorbell*) (hb + off);
        sl.m_db = (laneg::Doorbell*) (mb + off);
        off += db_bytes;
        sl.h_pack = (void*) (hb + off);
        sl.m_pack = (void*) (mb + off);
        off += pk_bytes;
        sl.h_x = (float*) (hb + off);
        sl.m_x = (float*) (mb + off);
        off += x_bytes;
        sl.h_out = (float*) (hb + off);
        sl.m_out = (float*) (mb + off);
        std::memset(hb, 0, db_bytes + pk_bytes + 2 * x_bytes);
        sl.d_ctr = (uint32_t*) dev_alloc(gp, sizeof(uint32_t));
        CK(cudaMemsetAsync(sl.d_ctr, 0, sizeof(uint32_t), gp.s));
        gp.lg_hs[(size_t) (il - gp.l0)] = laneg::Slot{sl.h_db};
    }
    CK(cudaStreamSynchronize(gp.s));
    // the card's bounded wait's word (mapped) - one a window
    {
        void* h = nullptr;
        CK(cudaHostAlloc(&h, 256, cudaHostAllocMapped | cudaHostAllocPortable));
        gp.host_allocs.push_back(h);
        std::memset(h, 0, 256);
        void* m = nullptr;
        CK(cudaHostGetDevicePointer(&m, h, 0));
        gp.h_lg_err = (uint32_t*) h;
        gp.m_lg_err = (uint32_t*) m;
    }
    CK(cudaEventCreateWithFlags(&gp.ev_lg_join, cudaEventDisableTiming));
    // how the card waits: cuStreamWaitValue32 where a captured one really lands in the graph (asked at init with a
    // throwaway capture: CUDA has no public node type for a stream memory operation), else the one-thread spin kernel
    const char* wenv = std::getenv("LING_LANE_WAIT");
    const std::string wmode = wenv != nullptr ? wenv : "auto";
    bool stream_ok = false;
    if (wmode != "spin") {
        const bool attr_ok = k::lane_stream_wait_attr(gp.dev);
        cudaStream_t probe = nullptr;
        if (cudaStreamCreateWithFlags(&probe, cudaStreamNonBlocking) == cudaSuccess) {
            stream_ok = attr_ok && k::lane_stream_wait_ok(gp.m_lg_err, probe);
            cudaStreamDestroy(probe);
        }
        if (attr_ok && !stream_ok)
            std::fprintf(stderr, "ling lane-graph: the driver does not capture cuStreamWaitValue32 into a graph - "
                                 "the one-thread spin kernel is the wait\n");
    }
    lg_wait_stream_ = stream_ok;
    const char* menv = std::getenv("LING_LANE_WAIT_MS");
    lg_host_ms_ = menv != nullptr ? (unsigned long long) std::max(1, std::atoi(menv)) : 20000ull;
    const char* senv = std::getenv("LING_LANE_SPIN_MS");
    lg_wait_ns_ = (senv != nullptr ? (unsigned long long) std::max(0, std::atoi(senv)) : 60000ull) * 1000000ull;
    lg_promo_wait_ = laneg::promo_wait_mode(std::getenv("LING_LANE_PROMO_WAIT"));
    int n_sparse = 0, n_mixed = 0;
    for (int il = gp.l0; il < gp.l1; ++il) {
        const Layer& ly = layers_[(size_t) il];
        if (!lane_layer(ly)) continue;
        n_sparse += ly.sparse ? 1 : 0;
        n_mixed += ly.mixed_gu() ? 1 : 0;
    }
    lg_store_.assign((size_t) c_.n_layers, LgStore{});
    lg_launch_ = std::make_unique<LaneLauncher>(gp.dev, gp.s);
    lg_on_ = true;
    std::fprintf(stderr, "ling lane-graph: one graph a window (%d doorbells, %d host-sparse, %d mixed gate/up, "
                         "lane = the decode thread, wait = %s, promotions = %s, bounds %llu ms host / %llu ms card)\n",
                 n_slots, n_sparse, n_mixed, lg_wait_stream_ ? "captured cuStreamWaitValue32" : "one-thread spin kernel",
                 lg_promo_wait_ == laneg::PromoWait::kStream ? "stream wait" : "host wait",
                 (unsigned long long) lg_host_ms_, (unsigned long long) (lg_wait_ns_ / 1000000ull));
}

// The lane's half of one doorbell: the entries `who` sends here, computed into the slot's mapped rows.  The very
// loop ffn_moe_decode's plain path runs, on the same bytes - only its caller is the poll loop instead of the layer.
uint32_t Model::lg_serve_slot(Gpu& gp, int il, uint32_t seq) {
    (void) seq;
    Layer& l = layers_[(size_t) il];
    Gpu::LaneSlot& sl = gp.lg_slots[(size_t) (il - gp.l0)];
    const int W = lg_rows_;
    const int NU = c_.n_used;
    const k::RoutePackWin rp(sl.h_pack, rpk_cap_);
    std::vector<hy4::CpuEntry> entries;
    entries.reserve((size_t) (W * NU));
    for (int t = 0; t < W; ++t) {
        for (int j2 = 0; j2 < NU; ++j2) {
            const int idx = t * NU + j2;
            const int eid = rp.ids[idx];
            if (eid >= 0 && eid < c_.n_expert && !l.profile_counts.empty()) ++l.profile_counts[(size_t) eid];
            if (rp.who[idx] == 1) entries.push_back({t, eid, rp.w[idx]});
        }
    }
    // part H: the trace's rows and the layer's VRAM hit rate, as the plain path stages them (the host table: a lane
    // layer's slots are the host's)
    for (int t = 0; t < W; ++t) tr_stage_row(t, il, rp.ids + (size_t) t * NU, NU, l.h_slot);
    if (prof_on_) {
        int hits = 0;
        for (int i = 0; i < W * NU; ++i) {
            const int e = rp.ids[i];
            if (e >= 0 && (size_t) e < l.h_slot.size() && l.h_slot[(size_t) e] >= 0) ++hits;
        }
        prof::g().add_layer_pick(il, hits, W * NU);
    }
    if (!entries.empty()) cpu_lane_picks_ += (unsigned long long) entries.size();
    {
        LING_PROF_SCOPE(LaneCpu);
        run_cpu_entries(l, entries, sl.h_x, W, sl.h_out);   // (zeroes every row: the card adds them all or none)
    }
    LgStore& st = lg_store_[(size_t) il];
    st.valid = true;
    st.rows = W;
    st.ids.assign(rp.ids, rp.ids + W * NU);
    st.entries = entries;
    ++lg_served_;
    return entries.empty() ? 0u : (uint32_t) W;
}

// The card's half of one doorbell: the wait for the lane's ack, then the add of its rows (both inside the graph).
void Model::lg_wait_add(Gpu& gp, Gpu::LaneSlot& sl, int rows, cudaStream_t s) {
    if (lg_wait_stream_) {
        if (!k::lane_stream_wait(&sl.m_db->ack, s))
            throw std::runtime_error("lane-graph: the driver refused a captured cuStreamWaitValue32 "
                                     "(LING_LANE_WAIT=spin makes the wait a kernel)");
    } else {
        k::lane_wait(&sl.m_db->ack, gp.m_lg_err, lg_wait_ns_, s);
    }
    k::lane_add_rows(gp.moe, sl.m_out, &sl.m_db->rows, c_.n_embd, rows, s);
}

// A window's doorbells, until its graph is done.  The lane serves here, on the thread that posted the launch: a
// window that cannot be served is released and failed (the plain path takes over) instead of hanging the card.
void Model::lg_serve_window() {
    Gpu& gp = gpus_[0];
    set_dev(gp.dev);
    laneg::Deadline dl(lg_host_ms_);
    unsigned spin = 0;
    try {
        for (;;) {
            const int n = laneg::serve_pending(gp.lg_hs, [&](size_t i, uint32_t g) -> uint32_t {
                return lg_serve_slot(gp, gp.l0 + (int) i, g);
            });
            if (n < 0)
                throw std::runtime_error("a doorbell answered a generation its layer had already left (the publish "
                                         "and the ack are out of step)");
            // (the error first: a launch that failed leaves the previous window's event, which queries as complete)
            if (lg_launch_->error() != cudaSuccess)
                throw std::runtime_error(std::string("the window's graph failed to launch: ") +
                                         cudaGetErrorString(lg_launch_->error()));
            if (lg_launch_->done()) break;
            if (dl.expired())
                throw std::runtime_error("the window's doorbells were not served within " + std::to_string(lg_host_ms_) +
                                         " ms (LING_LANE_WAIT_MS)");
            laneg::pause_spin(&spin);
        }
    } catch (const std::exception& e) {
        lg_abort(std::string("the lane failed in the window: ") + e.what());
    }
    ++lg_windows_;
    if (*gp.h_lg_err != 0u) {   // (the card's own bound: a lane that was too slow to answer at all)
        *gp.h_lg_err = 0u;
        lg_abort("a doorbell's wait on the card ran out (" + std::to_string(lg_wait_ns_ / 1000000ull) +
                 " ms, LING_LANE_SPIN_MS) - the window is failed");
    }
}

// Marks the path dead and serves the window's graph to its end with empty answers: a graph given up on still runs
// its remaining layers, and each re-arms its doorbell (ack = 0) and waits again - a one-shot release would let one
// wait pass and hang the next (for good with a captured cuStreamWaitValue32).  laneg::drain_release answers every
// generation that rings with rows = 0 until the launch is done and the stream idle (bounded: 5 s, then the card is
// reported as possibly still blocked); the caller's exception ends the request.  From here on decode_segment takes
// the plain lane path, so a broken window never repeats.
void Model::lg_abort(const std::string& why) {
    lg_dead_ = true;
    ++lg_timeouts_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (auto& gp : gpus_) {
        if (gp.s == nullptr) continue;
        set_dev(gp.dev);
        auto done = [&]() -> bool {
            if (lg_launch_ != nullptr && !lg_launch_->idle()) return false;   // (the launch call has not returned)
            const cudaError_t q = cudaStreamQuery(gp.s);
            if (q != cudaErrorNotReady) return true;
            (void) cudaGetLastError();   // (not ready is not an error)
            return false;
        };
        if (!laneg::drain_release(gp.lg_hs, done, laneg::Deadline(5000)))
            std::fprintf(stderr, "ling lane-graph: the failed window's graph did not finish within 5 s of the abort - "
                                 "the card may still wait on one of its doorbells\n");
    }
    // (part X: the window's save guards end with it.  The plain path from here reads a lane layer's experts only
    //  after its route pack's D2H on gp.s, which is behind the window start's stream wait on the copies)
    for (auto& ly : layers_) ly.lg_save.clear();
    std::fprintf(stderr, "ling lane-graph: %s - the plain lane path from here\n", why.c_str());
    throw std::runtime_error(why);
}

// The completion of a layer's pending promotion (ffn_moe_decode's block, moved to the window's start).  It waits
// for the copy: lg_issue_promos issued it microseconds ago at the previous window's end, so a query would nearly
// always find it in flight and switch the expert in one window later than the plain path does (whose copy has a
// whole token to land before the layer asks again).  The wait is one blob's H2D at most per layer (host-sparse: the
// victim's D2H save before it, on the same stream).
//
// Who waits (part X, laneg::PromoWait): by default the decode stream - cudaStreamWaitEvent ahead of the window's
// launch, so the host goes on to post the launch and the card starts the window once the copies are in.  Everything
// below that is enqueued on gp.s (the slot table, the owner) and the whole window come after the copy in stream order.
// --host-sparse's host bookkeeping follows at once, and is safe there:
//  * sparse_release frees the promoted expert's RAM slot while the H2D may still read it.  Its next writer is a later
//    victim save - on s_copy (FIFO behind this H2D) after the window, or on gp.s in a prefill's commit (behind the
//    stream wait) - and the lane never reads it for this expert again: card and host tables both say VRAM.
//  * the victim's save lands in a host slot the lane may read in this window (the victim is a miss now).  Every
//    publish of the window is behind the stream wait, so the lane is not asked before the save is done;
//    Layer::lg_save makes the lane check it anyway (an event query, run_cpu_entries) - for the plain lane path that
//    a first token or an aborted window takes, and as the protocol's guard.
void Model::lg_complete_promo(Gpu& gp, Layer& l) {
    l.lg_save.clear();   // (a guard is one window's: from this start to the window's end)
    if (l.promo_pending_e < 0) return;
    if (lg_promo_wait_ == laneg::PromoWait::kHost) CK(cudaEventSynchronize(l.ev_promo));
    else CK(cudaStreamWaitEvent(gp.s, l.ev_promo, 0));
    if (l.sparse && l.promo_pending_v >= 0) l.lg_save.arm(l.promo_pending_v);
    const int pe = l.promo_pending_e, psl = l.promo_pending_sl;
    l.h_slot[(size_t) pe] = psl;
    l.h_owner[(size_t) psl] = pe;
    CK(cudaMemcpyAsync(l.fl.slot + pe, &l.h_slot[(size_t) pe], sizeof(int), cudaMemcpyHostToDevice, gp.s));
    // (the device owner too: a picture's VRAM loan reads it to put the slot's expert back)
    CK(cudaMemcpyAsync(l.fl.owner + psl, &l.h_owner[(size_t) psl], sizeof(int), cudaMemcpyHostToDevice, gp.s));
    if (l.sparse) sparse_release(l, pe);
    l.promo_pending_e = -1;
    l.promo_pending_v = -1;
    l.promo_pending_sl = -1;
    ++cpu_admitted_;
}

// The layer's promotion block: its scores, its round-robin gate and its copy.  One definition for all three callers -
// the token path, the window path and --lane-graph's window end - so the policy (the decay, the round-robin window, the
// budget, the hysteresis a part L adds) can never drift between them.  `ids` is the layer's W*NU routing ids in the
// pack's order, `entries` its CPU-lane picks; W = 1 is the token path's form, W > 1 the window path's.
// `k_gpu` is the layer's GPU-fetch share AS ITS FETCH USED IT: the caller's value from before its lane work (T = 1's
// run_cpu_entries moves busy_pc_shift_, so a fresh k_gpu_for here could disagree with the fetch that just ran), and
// for --lane-graph the value the window's graph was recorded with.
void Model::promo_layer_block(Gpu& gp, Layer& l, int il, int W, int k_gpu, const int* ids,
                              const std::vector<hy4::CpuEntry>& entries) {
    const bool pa_layer = promo_async_layer(l);
    if (!laneg::promo_host_gate(o_.repeatable, pa_layer, k_gpu)) return;   // (--repeatable: only with --promote-async)
    if (!(l.n_res > 0 && l.n_res < c_.n_expert) || l.host_blobs == nullptr || !l.host_pinned) return;
    LING_PROF_SCOPE(Promo);   // (part H)
    if (!l.cpu_cache_ready) {
        if ((int) l.h_owner.size() != l.n_res) l.h_owner.assign((size_t) l.n_res, -1);
        if ((int) l.h_score.size() != c_.n_expert) l.h_score.assign((size_t) c_.n_expert, 0.0f);
        for (int e = 0; e < c_.n_expert; ++e) {
            const int sl = l.h_slot[(size_t) e];
            if (sl >= 0 && sl < l.n_res) l.h_owner[(size_t) sl] = e;
        }
        l.cpu_cache_ready = true;
    }
    const int NE = c_.n_expert;
    const int n_ent = W * c_.n_used;
    bool rr_eligible = false;
    // (part L: the decay is --promo-decay, the victim test cpol::promo_beats - --promo-hyst / --promo-margin)
    if (W == 1) {   // (ffn_moe_decode, the token path)
        const float dec1 = o_.cpol.promo_decay;
        for (int e = 0; e < NE; ++e) l.h_score[(size_t) e] *= dec1;
        const int layer_dist = (il - promo_rr_ + c_.n_layers) % c_.n_layers;
        rr_eligible = (tok_promo_budget_ > 0) && (layer_dist < 40);
    } else {        // (ffn_moe_decode_win, the window path)
        const float dec_w = powf(o_.cpol.promo_decay, (float) W);
        for (int e = 0; e < NE; ++e) l.h_score[(size_t) e] *= dec_w;
        rr_eligible = tok_promo_budget_ > 0;
    }
    uint8_t active_mask[512] = {};
    for (int i = 0; i < n_ent; ++i) {
        const int e = ids[i];
        l.h_score[(size_t) e] += 1.0f;
        if (e >= 0 && e < 512) active_mask[e] = 1;
    }
    if (!entries.empty() && l.promo_pending_e < 0 && !l.apromo.active() && !l.sp.active() && rr_eligible) {
        int best_m = -1;
        float best_ms = -1.0f;
        for (const auto& ce : entries) {
            const float sc_e = l.h_score[(size_t) ce.e];
            if (sc_e > best_ms) {
                best_ms = sc_e;
                best_m = ce.e;
            }
        }
        int worst_v = -1, worst_sl = -1;
        float worst_vs = 1e30f;
        for (int sl = 0; sl < l.n_res; ++sl) {
            const int ve = l.h_owner[(size_t) sl];
            if (ve < 0 || (ve < 512 && active_mask[ve])) continue;
            const float sv = l.h_score[(size_t) ve];
            if (sv < worst_vs) {
                worst_vs = sv;
                worst_v = ve;
                worst_sl = sl;
            }
        }
        if (best_m >= 0 && worst_v >= 0 && cpol::promo_beats(best_ms, worst_vs, o_.cpol) && pa_layer) {
            // --promote-async: into a spare buffer, the victim stays resident until the switch between tokens
            if (promo_async_issue(gp, l, best_m, worst_v, worst_sl)) --tok_promo_budget_;
        } else if (best_m >= 0 && worst_v >= 0 && cpol::promo_beats(best_ms, worst_vs, o_.cpol) && l.spf) {
            // --sparse-fetch: the three phases (ling_sparse_fetch.hpp) - the victim saved first, the tables between
            // windows only
            if (sp_issue(gp, l, best_m, worst_v, worst_sl)) {
                --tok_promo_budget_;
                if (prof_on_) prof::g().add_promo();
            }
        } else if (best_m >= 0 && worst_v >= 0 && cpol::promo_beats(best_ms, worst_vs, o_.cpol)) {
            // Race-free eviction: mark victim slot=-1 on s BEFORE s_copy overwrites worst_sl!
            l.h_slot[(size_t) worst_v] = -1;
            l.h_owner[(size_t) worst_sl] = -1;
            CK(cudaMemcpyAsync(l.fl.slot + worst_v, gp.h_neg1, sizeof(int), cudaMemcpyHostToDevice, gp.s));
            CK(cudaEventRecord(gp.ev_comp[0], gp.s));
            CK(cudaStreamWaitEvent(gp.s_copy, gp.ev_comp[0], 0));
            if (l.sparse) {
                sparse_swap(gp, l, best_m, worst_v, worst_sl, gp.s_copy);
                l.promo_pending_hs = l.hslot[(size_t) best_m];
            } else {
                CK(cudaMemcpyAsync(l.fl.vram + (size_t) worst_sl * l.blob, l.host_blobs + (size_t) best_m * l.blob,
                                   l.blob, cudaMemcpyHostToDevice, gp.s_copy));
            }
            CK(cudaEventRecord(l.ev_promo, gp.s_copy));
            l.promo_pending_e = best_m;
            l.promo_pending_v = worst_v;
            l.promo_pending_sl = worst_sl;
            --tok_promo_budget_;
            if (prof_on_) prof::g().add_promo();   // (part H: promotions per token)
        }
    }
}

// The two halves of the plain path's per-layer promotion block, at the two points where they keep its timing.  A
// copy issued at the end of a window is in flight through the next one, exactly as the plain path's copy issued at a
// layer is in flight through the rest of the token; its completion has to be in place *before* the next window's
// fetch_resolve of that layer, or the residency the card routes on would be a window behind.

std::vector<int> Model::lg_kgpu_now(const Gpu& gp) const {
    std::vector<int> v((size_t) std::max(0, gp.l1 - gp.l0), 0);
    for (int il = gp.l0; il < gp.l1; ++il)
        if (il >= c_.n_dense_lead) v[(size_t) (il - gp.l0)] = k_gpu_for(layers_[(size_t) il]);
    return v;
}

// A recorded doorbell graph replays the k_gpu (and the card-side adapt) it was captured with.  When the host's state
// moved since (busy_pc_shift_ is moved by the lane's own run_cpu_entries), the graph is dropped here and recorded
// again before it runs: deciding the window's promotions with the current value instead would put the card's adapt
// and the host's promotion on one slot table (two experts on one slot), and keeping the old graph alone would let
// the lane graph's placement drift from the plain path's.  The window still running at a change keeps its own value
// (lg_issue_promos takes the captured one), so both halves of one window always agree.
void Model::lg_refresh_graph(Gpu& gp, cudaGraph_t& g, cudaGraphExec_t& ge, bool& ready, laneg::CaptureSig& sig) {
    if (!ready || !sig.stale(lg_kgpu_now(gp))) return;
    if (ge != nullptr) CK(cudaGraphExecDestroy(ge));
    if (g != nullptr) CK(cudaGraphDestroy(g));
    ge = nullptr;
    g = nullptr;
    ready = false;
    sig.clear();
    if (lg_recaptures_++ == 0)
        std::fprintf(stderr, "ling lane-graph: a layer's GPU-fetch share moved (busy CPU) - the window's graph is "
                             "recorded again (counted in graphs=)\n");
}

void Model::lg_complete_promos() {
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        for (int il = gp.l0; il < gp.l1; ++il)
            if (lane_layer(layers_[(size_t) il])) lg_complete_promo(gp, layers_[(size_t) il]);
    }
}

void Model::lg_issue_promos() {
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        for (int il = gp.l0; il < gp.l1; ++il) {
            // (the window's graph is done - lg_serve_window saw its launch's event - and it ran behind the copies'
            // stream wait: every victim save of the window's start has landed)
            layers_[(size_t) il].lg_save.clear();
            LgStore& st = lg_store_[(size_t) il];
            if (!st.valid) continue;
            // (the k_gpu the graph that just ran was recorded with - not k_gpu_for now: the lane's run_cpu_entries
            // may have moved busy_pc_shift_ inside the window, and the card adapted with the baked value)
            const int k_cap = gp.lg_run_sig != nullptr ? gp.lg_run_sig->at(il - gp.l0) : -1;
            promo_layer_block(gp, layers_[(size_t) il], il, st.rows, k_cap, st.ids.data(), st.entries);
            st.valid = false;
        }
    }
}


void Model::ffn_moe_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm) {
    const Config& c = c_;
    const int E = c.n_embd, FE = c.n_ff_exp, FS = c.n_ff_shexp, NU = c.n_used;
    cudaStream_t s = gp.s;

    const bool use_lane = lane_layer(l);
    Gpu::LaneSlot* lgsl = (lg_armed_ && use_lane) ? &gp.lg_slots[(size_t) (il - gp.l0)] : nullptr;

    // ---- part H ----
    // The layer's FFN pair on the GPU timeline closes on every path out of this function (the FFN start is the
    // attention's end event, recorded by decode_segment / mtp_step); the lane pair brackets the host's lane work.
    const bool probe = prof_on_ && !prof_suspend_ && !gp.prof_ev.empty() && il >= 0 && il < prof_slots() - 1;
    auto ev = [&](int which) {
        if (!probe) return;
        CK(cudaEventRecord(gp.prof_ev[(size_t) il * 5 + (size_t) which], s));
        if (which == 4) gp.prof_live[(size_t) il] |= 4u;
    };
    struct FfnEnd {
        Gpu& g;
        int il;
        bool on;
        ~FfnEnd() {
            if (!on) return;
            (void) cudaEventRecord(g.prof_ev[(size_t) il * 5 + 2], g.s);
            g.prof_live[(size_t) il] |= 2u;
        }
    } ffn_end{gp, il, probe};

    auto run_shared = [&](cudaStream_t st) {
        LING_PROF_SCOPE(Shared);
        iq::MvJob sj[2] = {
            {l.fg.p, l.fg.ld, l.fg.type, E, FS, 1, gp.xq, gp.xd, gp.gu, (size_t) FS, nullptr, 1.0f},
            {l.fu.p, l.fu.ld, l.fu.type, E, FS, 1, gp.xq, gp.xd, gp.gu + FS, (size_t) FS, nullptr, 1.0f},
        };
        if (!iq::mv(sj, 2, st)) throw std::runtime_error("moe: shared gate/up type not supported");
        k::swiglu_clamp_out(gp.gu, gp.gu + FS, 1, FS, c.clamp_shexp[il], seam ? gp.shact : nullptr, gp.shq, gp.shd,
                            nullptr, st);
        if (seam && c.clamp_shexp[il] > 1e-6f)
            dump_seam_f32(gp, "ffn_swiglu_limited-" + std::to_string(il), gp.shact, (size_t) FS);
        iq::MvJob sd{l.fd.p, l.fd.ld, l.fd.type, FS, E, 1, gp.shq, gp.shd, gp.shout, (size_t) E, nullptr, 1.0f};
        if (!iq::mv(&sd, 1, st)) throw std::runtime_error("moe: shared down type not supported");
    };

    auto finish_add = [&] {
        if (seam) {
            dump_seam_f32(gp, "ffn_moe_out-" + std::to_string(il), gp.moe, (size_t) E);
            dump_seam_f32(gp, "ffn_shexp-" + std::to_string(il), gp.shout, (size_t) E);
        }
        if (next_norm != nullptr && !seam) {
            k::add2_rmsnorm_q8(gp.x, gp.moe, gp.shout, next_norm, 1, E, c.eps, gp.cur, gp.xq, gp.xd, s);
        } else {
            k::add2(gp.x, gp.moe, gp.shout, E, s);
        }
    };

    // Lane parity (--repeatable): re-quantise gp.cur to Q8_K into xq/xd BEFORE ev_norm. The shared expert below
    // reads xq/xd on s_copy; doing this later on s (as before) raced with it, so the shared expert saw the norm's
    // quants on some steps and Q8_K ones on others (#1224 repeatable). Every path now gives it the Q8_K quants.
    if (o_.lane_parity) k::q8k_rows(gp.cur, 1, E, gp.xq, gp.xd, s);

    // In kCpu mode, start copying gp.cur (10 KB) to host on dedicated s_d2h IMMEDIATELY (overlaps router + fetch_resolve!)
    if (use_lane) {
        CK(cudaEventRecord(gp.ev_norm, s));
        CK(cudaStreamWaitEvent(gp.s_d2h, gp.ev_norm, 0));
        // (--lane-graph: into the layer's slot, whose rows the lane reads; the fork joins before the publish)
        CK(cudaMemcpyAsync(lgsl != nullptr ? lgsl->h_x : gp.h_cur, gp.cur, (size_t) E * sizeof(float),
                           cudaMemcpyDeviceToHost, gp.s_d2h));
        if (lgsl != nullptr) CK(cudaEventRecord(gp.ev_lg_join, gp.s_d2h));
    } else if (!seam) {
        // In kGpu / full-VRAM mode, overlap shared expert on s_copy with router + fetch_resolve + fetch_copy!
        CK(cudaEventRecord(gp.ev_norm, s));
        CK(cudaStreamWaitEvent(gp.s_copy, gp.ev_norm, 0));
        run_shared(gp.s_copy);
        CK(cudaEventRecord(gp.ev_sh, gp.s_copy));
    }

    {
        LING_PROF_SCOPE(Router);
        if (l.router_type == 0)
            hy::gemv_f32w((const float*) l.router_w, (size_t) E, E, c.n_expert, gp.cur, (size_t) E, 1, gp.rlog,
                          (size_t) c.n_expert, 1.0f, s);
        else
            hy::gemv_bf16w((const uint16_t*) l.router_w, (size_t) E, E, c.n_expert, gp.cur, (size_t) E, 1, gp.rlog,
                           (size_t) c.n_expert, 1.0f, s);

        last_kernel_ = "router_grouped";
        k::router_grouped(gp.rlog, l.rb_dev, 1, c.n_expert, NU, c.n_group, c.n_group_used, c.w_norm, c.w_scale, gp.d_ids,
                          gp.d_w, s, gp.d_route_err);
    }
    if (seam) dump_seam_i32(gp, "ffn_moe_topk-" + std::to_string(il), gp.d_ids, (size_t) NU);

    iq::Args a;
    a.plan_ptr = gp.d_plan;
    a.tr[0] = l.tr[0];
    a.tr[1] = l.tr[1];
    a.tr[2] = l.tr[2];
    a.n_embd = E;
    a.n_ff = FE;
    a.limit = c.clamp_exp[il] > 1e-6f ? -c.clamp_exp[il] : 0.0f;
    a.xq = gp.xq;
    a.xd = gp.xd;
    a.h = gp.eh;
    a.hq = gp.ehq;
    a.hd = gp.ehd;
    a.part = gp.part;
    a.tg = l.etg;
    a.tu = l.tu_arg();   // (0: the gate's type; else gate and up in two passes)
    a.td = l.etd;
    a.act = iq::kActSwiglu;
    a.pexp = o_.lane_parity ? 1 : 0;

    if (l.n_res == c.n_expert) {
        if (l.d_prof != nullptr) k::count_ids(gp.d_ids, NU, c.n_expert, l.d_prof, s);
        {
            LING_PROF_SCOPE(Resident);
            hy::plan_experts(gp.d_ids, NU, l.fl.vram, l.blob, gp.d_plan, s);
            if (!iq::gate_up(a, NU, 1, s)) throw std::runtime_error("moe: gate_up failed");
            if (seam && c.clamp_exp[il] > 1e-6f)
                dump_seam_f32(gp, "ffn_moe_swiglu_limited-" + std::to_string(il), gp.eh, (size_t) NU * FE);
            if (o_.lane_parity) k::q8k_rows(gp.eh, NU, FE, gp.ehq, gp.ehd, s);
            else hy::q8_rows(gp.eh, (size_t) FE, NU, FE, gp.ehq, gp.ehd, s);
            if (!iq::down(a, NU, 1, s)) throw std::runtime_error("moe: down failed");
            hy::moe_sum(gp.part, 1, NU, E, gp.d_w, gp.moe, s);
        }
        if (prof_on_) prof::g().add_layer_pick(il, NU, NU);   // (every expert of this layer is resident)
        if (seam) run_shared(s);
        else CK(cudaStreamWaitEvent(s, gp.ev_sh, 0));
        finish_add();
        return;
    }

    if (!use_lane) {
        // (--promote-async under --repeatable: the cache may admit too - a VRAM slot, a staging slot and pinned RAM
        //  feed the same kernel the same bytes)
        l.score_dev = !l.spf;   // (--sparse-fetch: the host keeps the scores - it promotes the layer)
        if (l.d_prof != nullptr) k::count_ids(gp.d_ids, NU, c.n_expert, l.d_prof, s);
        fx_stage(gp, l, il, 1);   // (part H: the routing and the VRAM table as the resolve finds them)
        {
            LING_PROF_SCOPE(Resolve);
            if (l.spf) {
                // (--sparse-fetch gpu: every miss fetched from its host slot, the table only read; the ids for the
                //  host's promotion decision after the window)
                k::fetch_resolve_rows(gp.d_ids, 1, NU, l.fl, gp.fxs, sf_tab_, s);
                if (gp.h_sf_ids != nullptr)
                    CK(cudaMemcpyAsync(gp.h_sf_ids + (size_t) (il - gp.l0) * (size_t) win_cap_ * (size_t) NU, gp.d_ids,
                                       (size_t) NU * sizeof(int), cudaMemcpyDeviceToHost, s));
            } else {
                k::fetch_resolve_fast(gp.d_ids, 1, NU, l.fl, gp.fxs, -1,
                                      l.n_res > 0 && (!o_.repeatable || o_.promote_async > 0) && !o_.no_promo,
                                      o_.cpol.promo_decay, s);
            }
            const bool probe_fc = l.spf && sf_probe_begin(gp, il);
            hy::fetch_copy(gp.fxs, l.blob, 32, s);
            if (probe_fc) sf_probe_end(gp);
        }
        {
            LING_PROF_SCOPE(Resident);
            hy::plan_experts(gp.d_ids, NU, nullptr, 0, gp.d_plan, s, nullptr, gp.d_w, gp.fxs.eptr, gp.fxs.who);
            if (!iq::gate_up(a, NU, 1, s)) throw std::runtime_error("moe: gate_up failed");
            if (seam && c.clamp_exp[il] > 1e-6f)
                dump_seam_f32(gp, "ffn_moe_swiglu_limited-" + std::to_string(il), gp.eh, (size_t) NU * FE);
            if (o_.lane_parity) k::q8k_rows(gp.eh, NU, FE, gp.ehq, gp.ehd, s);
            else hy::q8_rows(gp.eh, (size_t) FE, NU, FE, gp.ehq, gp.ehd, s);
            if (!iq::down(a, NU, 1, s)) throw std::runtime_error("moe: down failed");
            hy::moe_sum(gp.part, 1, NU, E, gp.d_w, gp.moe, s);
        }
        if (seam) run_shared(s);
        else CK(cudaStreamWaitEvent(s, gp.ev_sh, 0));
        finish_add();
        return;
    }

    // Complete any finished race-free async background VRAM promotion from an earlier token (zero stall!)
    // (--lane-graph: the completion is lg_complete_promos', before the window: the slot's addresses are the capture's)
    if (lgsl == nullptr && l.promo_pending_e >= 0 && cudaEventQuery(l.ev_promo) == cudaSuccess) {
        const int pe = l.promo_pending_e, psl = l.promo_pending_sl;
        l.h_slot[(size_t) pe] = psl;
        l.h_owner[(size_t) psl] = pe;
        CK(cudaMemcpyAsync(l.fl.slot + pe, &l.h_slot[(size_t) pe], sizeof(int), cudaMemcpyHostToDevice, s));
        // (the device owner too: a picture's VRAM loan reads it to put the slot's expert back)
        CK(cudaMemcpyAsync(l.fl.owner + psl, &l.h_owner[(size_t) psl], sizeof(int), cudaMemcpyHostToDevice, s));
        if (l.sparse) sparse_release(l, pe);
        l.promo_pending_e = -1;
        l.promo_pending_v = -1;
        l.promo_pending_sl = -1;
        ++cpu_admitted_;
    }

    // (--sparse-fetch mix: the split by rows, no card adapt - k_gpu 0 for the host's promotion gate)
    const int k_gpu = l.spf ? 0 : k_gpu_for(l);
    const bool adapt = (k_gpu > 0 && l.n_res > 0 && !o_.repeatable && !o_.no_promo);
    const bool fetch_on = k_gpu > 0 || l.spf;
    l.score_dev = false;
    {
        LING_PROF_SCOPE(Resolve);
        if (l.spf) k::fetch_resolve_rows(gp.d_ids, 1, NU, l.fl, gp.fxs, sf_tab_, s);
        else k::fetch_resolve_fast(gp.d_ids, 1, NU, l.fl, gp.fxs, k_gpu, adapt, o_.cpol.promo_decay, s);
        if (lgsl != nullptr) {
            // part M: the pack goes straight into the layer's mapped slot and rings the doorbell - no D2H copy, no
            // host
            CK(cudaStreamWaitEvent(s, gp.ev_lg_join, 0));   // (the slot's input rows have landed; the fork rejoins)
            k::lane_publish(gp.d_ids, gp.d_w, gp.fxs.who, NU, k::RoutePackWin(lgsl->m_pack, rpk_cap_), lgsl->m_db, lgsl->d_ctr, s);
        } else {
            k::pack_route_cpu(gp.d_ids, gp.d_w, gp.fxs.who, NU, gp.d_route_pack, s);
            CK(cudaEventRecord(gp.ev_route, s));

            // Single 96-byte D2H transfer on dedicated s_d2h (NEVER blocked by s_copy background H2D promos!)
            CK(cudaStreamWaitEvent(gp.s_d2h, gp.ev_route, 0));
            CK(cudaMemcpyAsync(gp.h_route_pack, gp.d_route_pack, sizeof(k::RoutePack), cudaMemcpyDeviceToHost, gp.s_d2h));
            CK(cudaEventRecord(gp.ev_d2h, gp.s_d2h));
        }
    }

    if (fetch_on) {
        const bool probe_fc = l.spf && sf_probe_begin(gp, il);
        hy::fetch_copy(gp.fxs, l.blob, 32, s);
        if (probe_fc) sf_probe_end(gp);
    }
    if (l.n_res > 0 || fetch_on) {
        LING_PROF_SCOPE(Resident);
        hy::plan_experts(gp.d_ids, NU, nullptr, 0, gp.d_plan, s, nullptr, o_.lane_parity ? gp.rlog : gp.d_w, gp.fxs.eptr, gp.fxs.who);
        if (!iq::gate_up(a, NU, 1, s)) throw std::runtime_error("moe: gate_up failed");
        if (seam && c.clamp_exp[il] > 1e-6f)
            dump_seam_f32(gp, "ffn_moe_swiglu_limited-" + std::to_string(il), gp.eh, (size_t) NU * FE);
        if (o_.lane_parity) k::q8k_rows(gp.eh, NU, FE, gp.ehq, gp.ehd, s);
        else hy::q8_rows(gp.eh, (size_t) FE, NU, FE, gp.ehq, gp.ehd, s);
        if (!iq::down(a, NU, 1, s)) throw std::runtime_error("moe: down failed");
        if (!o_.lane_parity) hy::moe_sum(gp.part, 1, NU, E, gp.d_w, gp.moe, s);
    } else if (!o_.lane_parity) {
        CK(cudaMemsetAsync(gp.moe, 0, (size_t) E * sizeof(float), s));
    }
    run_shared(s);

    if (lgsl != nullptr) {
        // part M: the wait for the lane's ack and the add of its rows, both on the card - nothing on the host
        lg_wait_add(gp, *lgsl, 1, s);
        finish_add();
        return;
    }

    // part H: the GPU is idle from the end of the shared expert until the lane's results come back - the lane pair
    // measures exactly that gap on the timeline (the host's own share of it is lane_wait/lane_cpu/lane_h2d).
    ev(3);
    {
        LING_PROF_SCOPE(LaneWait);
        CK(cudaEventSynchronize(gp.ev_d2h));
    }
    const k::RoutePack& rp = *gp.h_route_pack;
    std::vector<hy4::CpuEntry> entries;
    std::vector<int> entry_slots;
    entries.reserve((size_t) NU);
    entry_slots.reserve((size_t) NU);
    for (int j2 = 0; j2 < NU; ++j2) {
        const int eid = rp.ids[j2];
        if (eid >= 0 && eid < c.n_expert && !l.profile_counts.empty()) ++l.profile_counts[(size_t) eid];
        if (rp.who[j2] == 1) {
            entries.push_back({o_.lane_parity ? (int) entry_slots.size() : 0, eid, o_.lane_parity ? 1.0f : rp.w[j2]});
            entry_slots.push_back(j2);
        }
    }
    // part H: the trace's routing row for this position and the layer's VRAM hit rate
    tr_stage_row(0, il, rp.ids, NU, l.h_slot);
    if (prof_on_) {
        int hits = 0;
        for (int j2 = 0; j2 < NU; ++j2) {
            const int e = rp.ids[j2];
            if (e >= 0 && (size_t) e < l.h_slot.size() && l.h_slot[(size_t) e] >= 0) ++hits;
        }
        prof::g().add_layer_pick(il, hits, NU);
    }
    if (lookahead_on_ && il + 1 < gp.l1 && !o_.repeatable && rp.ids[0] >= 0 && rp.ids[0] < c.n_expert) {
        Layer& nxt = layers_[(size_t) (il + 1)];
        const int cur_top = rp.ids[0];
        if (l.last_top_e >= 0 && l.last_top_e < c.n_expert && !l.la_next.empty()) {
            const int pred = l.la_next[(size_t) cur_top];
#if defined(__GNUC__) || defined(__clang__)
            if (pred >= 0 && pred < c.n_expert && nxt.h_slot[(size_t) pred] < 0 && nxt.host_blobs != nullptr &&
                (!nxt.sparse || nxt.hslot[(size_t) pred] >= 0)) {
                __builtin_prefetch(nxt.hb(pred), 0, 3);
                __builtin_prefetch(nxt.hb(pred) + nxt.tr[2], 0, 3);
            }
#endif
        }
        if (il > gp.l0 && il > c.n_dense_lead) {
            Layer& prev = layers_[(size_t) (il - 1)];
            if (prev.last_top_e >= 0 && prev.last_top_e < c.n_expert && !prev.la_next.empty())
                prev.la_next[(size_t) prev.last_top_e] = (int16_t) cur_top;
        }
        l.last_top_e = cur_top;
    }
    if (!entries.empty()) {
        cpu_lane_picks_ += (unsigned long long) entries.size();
        if (o_.lane_parity) {
            // Compute each CPU expert unweighted into its own row, copy into gp.part[j2], then sum all 0..NU-1 in order
            std::vector<float> h_x_rep(entry_slots.size() * (size_t) E);
            for (size_t k = 0; k < entry_slots.size(); ++k)
                std::memcpy(h_x_rep.data() + k * (size_t) E, gp.h_cur, (size_t) E * sizeof(float));
            std::vector<float> h_part_cpu(entry_slots.size() * (size_t) E, 0.0f);
            {
                LING_PROF_SCOPE(LaneCpu);
                run_cpu_entries(l, entries, h_x_rep.data(), (int) entry_slots.size(), h_part_cpu.data());
            }
            {
                LING_PROF_SCOPE(LaneH2d);
                for (size_t k = 0; k < entry_slots.size(); ++k) {
                    CK(cudaMemcpyAsync(gp.part + (size_t) entry_slots[k] * E, h_part_cpu.data() + k * (size_t) E,
                                       (size_t) E * sizeof(float), cudaMemcpyHostToDevice, s));
                }
                CK(cudaStreamSynchronize(s));
                hy::moe_sum(gp.part, 1, NU, E, gp.d_w, gp.moe, s);
            }
        } else {
            {
                LING_PROF_SCOPE(LaneCpu);
                run_cpu_entries(l, entries, gp.h_cur, 1, gp.h_cpu_out);
            }
            LING_PROF_SCOPE(LaneH2d);
            CK(cudaMemcpyAsync(gp.d_cpu_out, gp.h_cpu_out, (size_t) E * sizeof(float), cudaMemcpyHostToDevice, s));
            hy::add(gp.moe, gp.d_cpu_out, (size_t) E, s);
        }
    } else if (o_.lane_parity) {
        hy::moe_sum(gp.part, 1, NU, E, gp.d_w, gp.moe, s);
    }
    ev(4);   // (closes the lane's idle pair)

    if (l.spf) {   // (--sparse-fetch: every miss of the token is a candidate, the fetched ones too)
        std::vector<hy4::CpuEntry> cands;
        for (int j2 = 0; j2 < NU; ++j2) {
            const int e = rp.ids[j2];
            if (e >= 0 && e < c.n_expert && l.h_slot[(size_t) e] < 0) cands.push_back({0, e, 0.0f});
        }
        promo_layer_block(gp, l, il, 1, 0, rp.ids, cands);
    } else {
        promo_layer_block(gp, l, il, 1, k_gpu, rp.ids, entries);   // (k_gpu: before run_cpu_entries)
    }

    finish_add();
}

void Model::decode_segment(int gi, bool capture_safe) {
    Gpu& gp = gpus_[(size_t) gi];
    const Config& c = c_;
    const int E = c.n_embd;
    const bool seam = !capture_safe && !o_.seam_dir.empty();
    cudaStream_t s = gp.s;
    LING_PROF_SCOPE(DecodeSeg);

    // part H probes: an event pair around each layer's attention and its FFN, and one around the whole segment.  A
    // graph capture may not record events, so the probes are off there (the run's mode is then the graph's own).
    prof_suspend_ = capture_safe;
    const bool probe = prof_on_ && !capture_safe && !gp.prof_ev.empty();
    const int wslot = prof_slots() - 1;
    auto ev = [&](int slot, int which) {
        if (!probe) return;
        CK(cudaEventRecord(gp.prof_ev[(size_t) slot * 5 + (size_t) which], s));
        if (which == 1) gp.prof_live[(size_t) slot] |= 1u;   // (the attention pair end: live bit 0)
    };
    if (probe) {
        CK(cudaEventRecord(gp.prof_ev[(size_t) wslot * 5 + 0], s));
        gp.prof_live[(size_t) wslot] |= 8u;
    }

    if (gi == 0) {
        if (!k::emb_rows(emb_.p, emb_.type, emb_.k, gp.d_step, 1, gp.x, s))
            throw std::runtime_error("emb_rows: type not supported");
        if (seam) dump_seam_f32(gp, "model.input_embed", gp.x, (size_t) E);
    }

    bool normed = false;
    for (int il = gp.l0; il < gp.l1; ++il) {
        Layer& l = layers_[(size_t) il];
        if (!normed) {
            hy::rmsnorm(gp.x, (size_t) E, 1, E, l.attn_norm, c.eps, gp.cur, (size_t) E, s, {gp.xq, gp.xd});
        }
        if (seam) dump_seam_f32(gp, "attn_norm-" + std::to_string(il), gp.cur, (size_t) E);
        const bool fuse_attn = !seam;
        ev(il, 0);
        if (l.kda) kda_decode(gp, l, il, seam, !fuse_attn);
        else mla_decode(gp, l, il, seam, !fuse_attn);
        ev(il, 1);   // (attention end = FFN start: the pair 1->2 is written by ffn_moe_decode's end)
        if (fuse_attn) {
            k::add_rmsnorm_q8(gp.x, gp.out, l.ffn_norm, 1, E, c.eps, gp.cur, gp.xq, gp.xd, s);
        } else {
            if (seam) dump_seam_f32(gp, "ffn_inp-" + std::to_string(il), gp.x, (size_t) E);
            hy::rmsnorm(gp.x, (size_t) E, 1, E, l.ffn_norm, c.eps, gp.cur, (size_t) E, s, {gp.xq, gp.xd});
        }
        const float* next_norm = nullptr;
        if (!seam && !o_.repeatable && !o_.lane_parity) {
            if (il + 1 < gp.l1) next_norm = layers_[(size_t) (il + 1)].attn_norm;
            else if (gi == (int) gpus_.size() - 1) next_norm = out_norm_;
        }
        if (il < c.n_dense_lead) ffn_dense_decode(gp, l, il, seam, next_norm);
        else ffn_moe_decode(gp, l, il, seam, next_norm);
        normed = (next_norm != nullptr);
        if (seam) dump_seam_f32(gp, "l_out-" + std::to_string(il), gp.x, (size_t) E);
    }

    if (gi == (int) gpus_.size() - 1) {
        if (!normed) {
            hy::rmsnorm(gp.x, (size_t) E, 1, E, out_norm_, c.eps, gp.cur, (size_t) E, s, {gp.xq, gp.xd});
        }
        if (mtp_loaded_) CK(cudaMemcpyAsync(gp.hn, gp.cur, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
        if (seam) dump_seam_f32(gp, "result_norm", gp.cur, (size_t) E);
        iq::MvJob j{out_w_.p, out_w_.ld, out_w_.type, out_w_.k, out_w_.n, 1, gp.xq, gp.xd, gp.logits, (size_t) out_w_.n,
                    nullptr, 1.0f};
        if (!iq::mv(&j, 1, s)) throw std::runtime_error("output: type not supported");
    }
    if (probe) CK(cudaEventRecord(gp.prof_ev[(size_t) wslot * 5 + 1], s));   // (bit 8 already set: the window pair)
}

const float* Model::step(int token, int pos) {
    wait_warmup();
    prof::Scope step_scope(prof::Ph::Step, !prof_suspend_);
    check_token_id(token, "step");
    promo_async_switch(o_.repeatable);   // (between tokens: before any layer of this one)
    if (lg_active()) lg_complete_promos();   // (--lane-graph: the layer's block, at the two points of the window)
    tok_promo_budget_ = (o_.no_promo || (o_.repeatable && o_.promote_async <= 0)) ? 0 : o_.cpol.promo_budget;
    promo_rr_ = c_.n_dense_lead + ((pos * 7) % std::max(1, c_.n_layers - c_.n_dense_lead));
    sf_between();   // (--sparse-fetch: the promotions' next phases, the last window's decisions)
    // part H: this token is its own window for the routing trace (one position, accepted by definition)
    tr_open_ = prof::gtr().on();
    tr_w_ = 1;
    tr_pos0_ = pos;
    const int ngpu = (int) gpus_.size();
    const bool lg = lg_active();
    const bool graph_ok = o_.use_graph && (active_offload_ == OffloadMode::kGpu || lg) && !any_host_unpinned_ &&
                          o_.seam_dir.empty() && !sf_lane_;   // (--sparse-fetch mix: a layer serves the lane)
    bool lg_launched = false;
    lg_rows_ = 1;   // (the lane's slots hold this window's rows)

    for (int gi = 0; gi < ngpu; ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        set_dev(gp.dev);
        k::set_step(gp.d_step, token, pos, pos + 1, rope_delta_, gp.s);
        if (gi > 0) transfer_x(gi - 1, gi, 1, false);

        if (graph_ok) {
            if (lg) lg_refresh_graph(gp, gp.graph, gp.graph_exec, gp.graph_ready, gp.lg_sig);
            if (!gp.graph_ready) {
                if (pos == 0) {
                    lg_armed_ = false;   // (not captured: the plain lane path, which the host serves as it goes)
                    decode_segment(gi, true);
                } else {
                    lg_armed_ = lg;      // (--lane-graph: record the doorbell variant)
                    lg_rows_ = 1;
                    if (lg) gp.lg_sig.record(lg_kgpu_now(gp));   // (what the capture below bakes in)
                    CK(cudaStreamBeginCapture(gp.s, cudaStreamCaptureModeThreadLocal));
                    decode_segment(gi, true);
                    CK(cudaStreamEndCapture(gp.s, &gp.graph));
                    lg_armed_ = false;
                    CK(cudaGraphInstantiate(&gp.graph_exec, gp.graph, nullptr, nullptr, 0));
                    gp.graph_ready = true;
                    ++graph_captures_;
                    if (lg) {
                        gp.lg_run_sig = &gp.lg_sig;
                        lg_launch_->post(gp.graph_exec);   // (the launch thread: this one serves the doorbells)
                        lg_launched = true;
                    } else {
                        CK(cudaGraphLaunch(gp.graph_exec, gp.s));
                    }
                }
            } else if (lg) {
                gp.lg_run_sig = &gp.lg_sig;
                lg_launch_->post(gp.graph_exec);
                lg_launched = true;
            } else {
                CK(cudaGraphLaunch(gp.graph_exec, gp.s));
            }
        } else {
            lg_armed_ = false;
            decode_segment(gi, false);
        }
    }
    if (lg_launched) {
        lg_serve_window();
        lg_issue_promos();
    }
    if (mtp_loaded_) {
        Gpu& gl = gpus_.back();
        set_dev(gl.dev);
        k::store_hring(gl.hn, 1, c_.n_embd, mtp_.hring, MtpWeights::kRing, pos, gl.s);
        if ((int) mtp_tokens_.size() <= pos) mtp_tokens_.resize((size_t) (pos + 1), 0);
        mtp_tokens_[(size_t) pos] = token;
    }
    launches_per_tok_ = graph_ok ? (unsigned long long) ngpu * 2ULL : (unsigned long long) c_.n_layers * 14ULL;
    sf_after_window(1);
    check_route_and_fault("decode");
    if (tr_open_) tr_flush_window(1);
    return gpus_.back().logits;
}

// ------------------------------ batched prefill ------------------------------

void Model::gemm_mat(Gpu& gp, const Mat& m, const uint16_t* a16, int T, float* out_f32) {
    if (!iq::f16_rows(m.type, m.p, m.k, m.n, gp.pf_w16, m.k, gp.s))
        throw std::runtime_error("prefill: f16_rows failed for type " + std::to_string(m.type));
    const float alpha = 1.0f, beta = 0.0f;
    CKBLAS(cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, m.n, T, m.k, &alpha, gp.pf_w16, CUDA_R_16F, m.k, a16,
                        CUDA_R_16F, m.k, &beta, out_f32, CUDA_R_32F, m.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Model::kda_prefill(Gpu& gp, Layer& l, int T, float* x_io) {
    const Config& c = c_;
    const int E = c.n_embd, DI = c.d_inner(), H = c.n_head;
    cudaStream_t s = gp.s;

    float* pf_q = gp.pf_tmp;
    float* pf_k = pf_q + (size_t) T * DI;
    float* pf_v = pf_k + (size_t) T * DI;
    float* pf_qc = pf_v + (size_t) T * DI;
    float* pf_kc = pf_qc + (size_t) T * DI;
    float* pf_vc = pf_kc + (size_t) T * DI;
    float* pf_f = pf_vc + (size_t) T * DI;
    float* pf_g2 = pf_f + (size_t) T * DI;
    float* pf_beta = pf_g2 + (size_t) T * DI;

    hy::to_f16(gp.pf_cur, (size_t) E, T, E, gp.pf_x16, (size_t) E, s);
    gemm_mat(gp, l.wq, gp.pf_x16, T, pf_q);
    gemm_mat(gp, l.wk, gp.pf_x16, T, pf_k);
    gemm_mat(gp, l.wv, gp.pf_x16, T, pf_v);
    gemm_mat(gp, l.wf, gp.pf_x16, T, pf_f);
    gemm_mat(gp, l.wg, gp.pf_x16, T, pf_g2);
    gemm_mat(gp, l.wbeta, gp.pf_x16, T, pf_beta);

    const float* proj3[3] = {pf_q, pf_k, pf_v};
    const float* cw3[3] = {l.conv_q, l.conv_k, l.conv_v};
    float* out3[3] = {pf_qc, pf_kc, pf_vc};
    glmb::kda_conv(proj3, cw3, l.conv_state, out3, T, DI, c.d_conv, s);
    glmb::kda_conv_state(proj3, l.conv_state, T, DI, c.d_conv, s);

    if (T >= 16) {
        glmb::kda_rec_split(pf_qc, pf_kc, pf_vc, pf_f, l.dt_bias, l.ssm_a_neg, c.kda_lb, pf_beta, l.state, pf_g2,
                            l.ssm_norm, c.eps, H, T, gp.pf_x16, s, 4);
    } else {
        glmb::kda_rec(pf_qc, pf_kc, pf_vc, pf_f, l.dt_bias, l.ssm_a_neg, c.kda_lb, pf_beta, l.state, pf_g2, l.ssm_norm,
                      c.eps, H, T, gp.pf_x16, s);
    }
    gemm_mat(gp, l.wo, gp.pf_x16, T, gp.pf_out);
    hy::add(x_io, gp.pf_out, (size_t) T * E, s);
}

void Model::mla_prefill(Gpu& gp, Layer& l, int T, int pos0, float* x_io, const int* mrope_pos, int mrope_stride) {
    const int mhw = vision_ ? (vision_->geo().mrope_section[1] + vision_->geo().mrope_section[2]) : 24;
    const Config& c = c_;
    const int E = c.n_embd, H = c.n_head, KL = c.kv_lora, R = c.n_rot;
    const int QN = c.qk_nope, VH = c.v_head;
    cudaStream_t s = gp.s;

    auto align_ptr = [](uint8_t* p) -> uint8_t* {
        return (uint8_t*) (((uintptr_t) p + 255u) & ~uintptr_t(255u));
    };

    const int S_total = pos0 + T;
    // Unabsorbed tiled cuBLAS dense MLA wins massively whenever T >= 64 or total context <= 2048;
    // for tiny agent re-reads (T < 64) at deep context (> 2048), absorbed avoids expanding full KV.
    const bool use_tiled = (T >= 64 || S_total <= 2048);

    if (!use_tiled) {
        uint8_t* curp = (uint8_t*) gp.pf_tmp;
        float* pf_qm = (float*) curp;
        curp = align_ptr(curp + (size_t) T * H * c.qk_head * 4);
        uint16_t* pf_qm16 = (uint16_t*) curp;
        curp = align_ptr(curp + (size_t) T * H * c.qk_head * 2);
        float* pf_kvall = (float*) curp;
        curp = align_ptr(curp + (size_t) T * (KL + R) * 4);
        float* pf_qabs = (float*) curp;
        curp = align_ptr(curp + (size_t) T * H * KL * 4);
        float* pf_ctx = (float*) curp;
        curp = align_ptr(curp + (size_t) T * H * KL * 4);
        uint16_t* pf_ctx16 = (uint16_t*) curp;
        curp = align_ptr(curp + (size_t) T * H * KL * 2);
        float* pf_o128 = (float*) curp;
        curp = align_ptr(curp + (size_t) T * H * VH * 4);
        float* pf_gate = (float*) curp;

        hy::to_f16(gp.pf_cur, (size_t) E, T, E, gp.pf_x16, (size_t) E, s);
        gemm_mat(gp, l.wqm, gp.pf_x16, T, pf_qm);
        gemm_mat(gp, l.wkva, gp.pf_x16, T, pf_kvall);
        gemm_mat(gp, l.wgate, gp.pf_x16, T, pf_gate);

        k::mla_q_prep(pf_qm, T, H, c.qk_head, QN, R, nullptr, pos0, c.rope_base, nullptr, nullptr, pf_qm16, s, nullptr, mrope_pos, mhw, mrope_stride);

        if (!iq::f16_rows(l.wkb.type, l.wkb.p, QN, KL * H, gp.pf_w16, QN, s))
            throw std::runtime_error("mla prefill: k_b f16_rows failed");
        const float alpha = 1.0f, beta = 0.0f;
        CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, KL, T, QN, &alpha, gp.pf_w16, CUDA_R_16F,
                                          QN, (long long) KL * QN, pf_qm16, CUDA_R_16F, H * c.qk_head,
                                          (long long) c.qk_head, &beta, pf_qabs, CUDA_R_32F, H * KL, (long long) KL, H,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

        k::kv_store_split(pf_kvall, T, KL, R, l.kv_a_norm, c.eps, nullptr, pos0, c.rope_base, l.lat, o_.kv_q8, l.k_pe,
                          s, nullptr, mrope_pos, mhw, mrope_stride);

        glmd::MlaPrompt mp;
        mp.q_abs = pf_qabs;
        mp.q = pf_qm;
        mp.q_stride = c.qk_head;
        mp.q_pe_off = QN;
        mp.lat = l.lat;
        mp.lat_q8 = o_.kv_q8 ? 1 : 0;
        mp.k_pe = l.k_pe;
        mp.walk = glmd::AttnWalk::Dense;
        mp.p0 = pos0;
        mp.T = T;
        mp.n_head = H;
        mp.kv_lora = KL;
        mp.qk_rope = R;
        mp.scale = 1.0f / sqrtf((float) c.qk_head);
        mp.ctx = pf_ctx;
        if (!glmd::mla_prompt_wmma(mp, s)) {
            if (!glmd::mla_prompt_f32(mp, s)) throw std::runtime_error("mla prefill: attention failed");
        }

        hy::to_f16(pf_ctx, (size_t) H * KL, T, H * KL, pf_ctx16, (size_t) H * KL, s);
        if (!iq::f16_rows(l.wvb.type, l.wvb.p, KL, VH * H, gp.pf_w16, KL, s))
            throw std::runtime_error("mla prefill: v_b f16_rows failed");
        CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, VH, T, KL, &alpha, gp.pf_w16, CUDA_R_16F,
                                          KL, (long long) VH * KL, pf_ctx16, CUDA_R_16F, H * KL, (long long) KL, &beta,
                                          pf_o128, CUDA_R_32F, H * VH, (long long) VH, H, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));

        k::head_gate_out(pf_o128, pf_gate, T, H, VH, nullptr, nullptr, gp.pf_x16, s);
        gemm_mat(gp, l.wom, gp.pf_x16, T, gp.pf_out);
        hy::add(x_io, gp.pf_out, (size_t) T * E, s);
        return;
    }

    // ---- Unabsorbed Tiled cuBLAS Dense MLA ----
    const int BQ_tile = std::min(T, 256);
    const int BK_tile = std::min(S_total, 1024);

    uint8_t* curp = (uint8_t*) gp.pf_tmp;
    float* pf_qm = (float*) curp;
    curp = align_ptr(curp + (size_t) T * H * c.qk_head * 4);
    float* pf_kvall = (float*) curp;
    curp = align_ptr(curp + (size_t) T * (KL + R) * 4);
    float* pf_gate = (float*) curp;
    curp = align_ptr(curp + (size_t) T * H * 4);
    uint16_t* q_nope16 = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * T * QN * 2);
    uint16_t* q_pe16 = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * T * R * 2);
    uint16_t* wkb16 = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * KL * QN * 2);
    uint16_t* wvb16 = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * VH * KL * 2);
    uint16_t* lat16_buf = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) BK_tile * KL * 2);
    uint16_t* K_nope16 = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * BK_tile * QN * 2);
    uint16_t* V16 = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * BK_tile * VH * 2);
    float* S_buf = (float*) curp;
    curp = align_ptr(curp + (size_t) H * BQ_tile * BK_tile * 4);
    uint16_t* P16_buf = (uint16_t*) curp;
    curp = align_ptr(curp + (size_t) H * BQ_tile * BK_tile * 2);
    float* O_acc = (float*) curp;
    curp = align_ptr(curp + (size_t) H * T * VH * 4);
    float* m_buf = (float*) curp;
    curp = align_ptr(curp + (size_t) H * T * 4);
    float* l_buf = (float*) curp;

    hy::to_f16(gp.pf_cur, (size_t) E, T, E, gp.pf_x16, (size_t) E, s);
    gemm_mat(gp, l.wqm, gp.pf_x16, T, pf_qm);
    gemm_mat(gp, l.wkva, gp.pf_x16, T, pf_kvall);
    gemm_mat(gp, l.wgate, gp.pf_x16, T, pf_gate);

    k::mla_q_split_rope_f16(pf_qm, T, H, c.qk_head, QN, R, pos0, c.rope_base, q_nope16, q_pe16, s, mrope_pos, mhw, mrope_stride);
    k::kv_store_split(pf_kvall, T, KL, R, l.kv_a_norm, c.eps, nullptr, pos0, c.rope_base, l.lat, o_.kv_q8, l.k_pe, s, nullptr, mrope_pos, mhw, mrope_stride);

    if (!iq::f16_rows(l.wkb.type, l.wkb.p, QN, KL * H, wkb16, QN, s))
        throw std::runtime_error("mla prefill: k_b f16_rows failed");
    if (!iq::f16_rows(l.wvb.type, l.wvb.p, KL, VH * H, wvb16, KL, s))
        throw std::runtime_error("mla prefill: v_b f16_rows failed");

    k::mla_init_state(m_buf, l_buf, O_acc, H, T, VH, s);

    const float one = 1.0f, zero = 0.0f;
    const float scale = 1.0f / sqrtf((float) c.qk_head);

    // LING_MLA_PF=2|3 (ling_mla_pf.hpp): a fused attention kernel per tile instead of the cuBLAS calls (3: the second
    // kernel, else the first); unset: as before
    static const int pf_mode = mla_pf::parse_mode(std::getenv("LING_MLA_PF"));
    const bool pf_shapes = pf_mode >= 2 && mla_pf::shapes_ok(QN, R, VH);
    const bool pf3 = pf_shapes && pf_mode == 3 && k::mla_pf3_ok();
    const bool pf_flash = !pf3 && pf_shapes && k::mla_pf_flash_ok();
    if (pf_mode >= 2) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "ling prefill: MLA attention %s (LING_MLA_PF=%d)\n",
                         pf3 ? "fused kernel v3" : pf_flash && pf_mode == 3 ? "fused kernel (v3 not available here)" :
                         pf_flash ? "fused kernel" :
                         "cuBLAS path (fused kernel not available for this device/shape)", pf_mode);
        }
    }

    // Kept tiles (ling_kv_reuse.hpp): a full tile expanded once in this prompt is read from the store by the later
    // chunks; it is written by the same GEMM as the scratch tile, so the same bits
    const bool kvr = l.kvr_slot >= 0 && gp.kvr_buf != nullptr && BK_tile == kv_reuse::kTile;
    const size_t kvr_tb = kv_reuse::tile_bytes(H, QN, VH);
    for (int k0 = 0; k0 < S_total; k0 += BK_tile) {
        const int BK = std::min(BK_tile, S_total - k0);
        const int tile = k0 / BK_tile;
        const bool kept = kvr && BK == kv_reuse::kTile && tile < gp.kvr_tiles && tile <= l.kvr_filled;
        uint16_t* K_nope_cur = K_nope16;
        uint16_t* V_cur = V16;
        if (kept) {
            uint8_t* base = gp.kvr_buf + ((size_t) l.kvr_slot * (size_t) gp.kvr_tiles + (size_t) tile) * kvr_tb;
            K_nope_cur = (uint16_t*) base;
            V_cur = (uint16_t*) (base + (size_t) H * kv_reuse::kTile * QN * 2);
        }
        if (!kept || tile == l.kvr_filled) {
            const uint16_t* lat16_cur = nullptr;
            if (o_.kv_q8) {
                k::lat_q8_to_f16(l.lat, k0, BK, KL, lat16_buf, s);
                lat16_cur = lat16_buf;
            } else {
                lat16_cur = (const uint16_t*) l.lat + (size_t) k0 * KL;
            }

            // Expand K_nope[H, BK, QN] = wkb[H, KL, QN]^T_col * lat[BK, KL]
            CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_N, CUBLAS_OP_N, QN, BK, KL, &one, wkb16, CUDA_R_16F,
                                              QN, (long long) KL * QN, lat16_cur, CUDA_R_16F, KL, 0LL, &zero,
                                              K_nope_cur, CUDA_R_16F, QN, (long long) BK * QN, H, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT));
            // Expand V[H, BK, VH] = wvb[H, VH, KL] * lat[BK, KL]
            CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, VH, BK, KL, &one, wvb16, CUDA_R_16F,
                                              KL, (long long) VH * KL, lat16_cur, CUDA_R_16F, KL, 0LL, &zero, V_cur,
                                              CUDA_R_16F, VH, (long long) BK * VH, H, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT));
            if (kept) l.kvr_filled = tile + 1;
        }

        const uint16_t* kpe_cur = l.k_pe + (size_t) k0 * R;

        if (pf3) {   // LING_MLA_PF=3: the same with the second kernel (S/P in registers, 128 rows per block)
            k::mla_pf3(q_nope16, q_pe16, K_nope_cur, V_cur, kpe_cur, H, T, k0, BK, pos0, scale, m_buf, l_buf, O_acc, s);
            continue;
        }
        if (pf_flash) {   // LING_MLA_PF=2: scores, softmax and P.V of every query row in one kernel, S/P on chip
            k::mla_pf_flash(q_nope16, q_pe16, K_nope_cur, V_cur, kpe_cur, H, T, k0, BK, pos0, scale, m_buf, l_buf,
                            O_acc, s);
            continue;
        }

        for (int q0 = 0; q0 < T; q0 += BQ_tile) {
            const int BQ = std::min(BQ_tile, T - q0);
            if (pos0 + q0 + BQ - 1 < k0) continue;   // strictly upper-triangular causal skip

            // S[H, BQ, BK] = scale * (K_nope @ Q_nope^T + K_pe @ Q_pe^T)
            CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, BK, BQ, QN, &scale, K_nope_cur,
                                              CUDA_R_16F, QN, (long long) BK * QN, q_nope16 + (size_t) q0 * QN,
                                              CUDA_R_16F, QN, (long long) T * QN, &zero, S_buf, CUDA_R_32F, BK,
                                              (long long) BQ * BK, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, BK, BQ, R, &scale, kpe_cur, CUDA_R_16F,
                                              R, 0LL, q_pe16 + (size_t) q0 * R, CUDA_R_16F, R, (long long) T * R, &one,
                                              S_buf, CUDA_R_32F, BK, (long long) BQ * BK, H, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT));

            k::mla_online_softmax(S_buf, H, T, q0, BQ, k0, BK, pos0, m_buf, l_buf, O_acc, VH, P16_buf, s);

            // O_acc[H, q0..q0+BQ, VH] += V[H, BK, VH] * P16[H, BQ, BK]
            CKBLAS(cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_N, CUBLAS_OP_N, VH, BQ, BK, &one, V_cur, CUDA_R_16F, VH,
                                              (long long) BK * VH, P16_buf, CUDA_R_16F, BK, (long long) BQ * BK, &one,
                                              O_acc + (size_t) q0 * VH, CUDA_R_32F, VH, (long long) T * VH, H,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    k::mla_o_finalize_gate(O_acc, l_buf, pf_gate, T, H, VH, gp.pf_x16, s);
    gemm_mat(gp, l.wom, gp.pf_x16, T, gp.pf_out);
    hy::add(x_io, gp.pf_out, (size_t) T * E, s);
}

void Model::ffn_dense_prefill(Gpu& gp, Layer& l, int il, int T, float* x_io) {
    const Config& c = c_;
    const int E = c.n_embd, FF = c.n_ff;
    cudaStream_t s = gp.s;
    float* pf_g = gp.pf_tmp;
    float* pf_u = pf_g + (size_t) T * FF;
    hy::to_f16(gp.pf_cur, (size_t) E, T, E, gp.pf_x16, (size_t) E, s);
    gemm_mat(gp, l.fg, gp.pf_x16, T, pf_g);
    gemm_mat(gp, l.fu, gp.pf_x16, T, pf_u);
    k::swiglu_clamp_out(pf_g, pf_u, T, FF, c.clamp_shexp[il], nullptr, nullptr, nullptr, gp.pf_x16, s);
    gemm_mat(gp, l.fd, gp.pf_x16, T, gp.pf_out);
    hy::add(x_io, gp.pf_out, (size_t) T * E, s);
}

void Model::ffn_moe_prefill_macro(int gi, Layer& l, int il, int B, bool is_last_block, bool layer_borrowed,
                                  const std::vector<MacroBufs>& mbufs) {
    Gpu& gp = gpus_[(size_t) gi];
    const MacroBufs& mb = mbufs[(size_t) gi];
    const Config& c = c_;
    const int E = c.n_embd, FE = c.n_ff_exp, FS = c.n_ff_shexp, NU = c.n_used, NE = c.n_expert;
    const int P = gp.pf_cap;
    const int ngpu = (int) gpus_.size();
    const int max_set_rows = P * NU;
    const int n_res_eff = (layer_borrowed || ((o_.repeatable || o_.lane_parity) && l.n_res < NE)) ? 0 : l.n_res;
    // Repeatable / lane parity, all experts in VRAM: run them in the same sorted sets of <= kPfBatch experts a
    // partly resident layer stages (weights read in place), so a token's expert outputs are added in the same groups
    // and the answer does not depend on whether every expert fit in VRAM (#1224 repeatable)
    const bool rep_sets = (o_.repeatable || o_.lane_parity) && !layer_borrowed && n_res_eff == NE;
    cudaStream_t s = gp.s;
    cudaStream_t sc = gp.s_copy;

    auto align_ptr = [](uint8_t* p) -> uint8_t* {
        return (uint8_t*) (((uintptr_t) p + 255u) & ~uintptr_t(255u));
    };
    auto scratch_ptrs = [&](Gpu& g, uint16_t*& h16, float*& y) {
        uint8_t* curp = (uint8_t*) g.pf_tmp;
        curp = align_ptr(curp + (size_t) P * NE * 4);
        h16 = (uint16_t*) curp;
        curp = align_ptr(curp + (size_t) max_set_rows * FE * 2);
        y = (float*) curp;
    };

    set_dev(gp.dev);

    // 1. RMSNorm + Router across all B tokens (tiled by P to reuse pf_tmp for router logits)
    LING_PROF_SCOPE(PfMoe);
    for (int t0 = 0; t0 < B; t0 += P) {
        const int T = std::min(P, B - t0);
        float* x_t = mb.x + (size_t) t0 * E;
        float* cur_t = mb.cur + (size_t) t0 * E;
        int* ids_t = mb.ids + (size_t) t0 * NU;
        float* w_t = mb.w + (size_t) t0 * NU;
        float* pf_rlog = gp.pf_tmp;
        hy::rmsnorm(x_t, (size_t) E, T, E, l.ffn_norm, c.eps, cur_t, (size_t) E, s);
        if (l.router_type == 0) {
            const float alpha = 1.0f, beta = 0.0f;
            CKBLAS(cublasSgemm(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, NE, T, E, &alpha, (const float*) l.router_w, E, cur_t,
                               E, &beta, pf_rlog, NE));
        } else {
            hy::gemv_bf16w((const uint16_t*) l.router_w, (size_t) E, E, NE, cur_t, (size_t) E, T, pf_rlog, (size_t) NE,
                           1.0f, s);
        }
        last_kernel_ = "router_grouped_prefill";
        k::router_grouped(pf_rlog, l.rb_dev, T, NE, NU, c.n_group, c.n_group_used, c.w_norm, c.w_scale, ids_t, w_t, s, gp.d_route_err);
    }

    // 2. Read back routing IDs and identify hits vs misses
    std::vector<int> miss_list;
    std::vector<int> chunk_counts((size_t) NE, 0);
    // (--pf-hybrid: a block the lane may take a share of - its routing weights are read back as the tiny path's)
    const bool hyb_may = o_.pf_hybrid && lane_ && ngpu == 1 && B > 48 && B <= o_.pf_hybrid_max && !o_.repeatable &&
                         !o_.lane_parity && l.host_pinned && l.host_blobs != nullptr && lane_ok(l);
    int vram_hits = 0;
    int vram_max_rows = 0;
    if (n_res_eff < NE || rep_sets) {
        if (n_res_eff > 0 && !rep_sets) {
            CK(cudaMemcpyAsync(l.h_slot.data(), l.fl.slot, (size_t) NE * sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        CK(cudaMemcpyAsync(gp.h_pf_ids, mb.ids, (size_t) B * NU * sizeof(int), cudaMemcpyDeviceToHost, s));
        if ((lane_ && B <= 48) || hyb_may) {
            CK(cudaMemcpyAsync(gp.h_pf_w, mb.w, (size_t) B * NU * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
        CK(cudaStreamSynchronize(s));
        // Recency-weight prompt expert counts across macro-blocks so tail document warms decode cache
        for (int e = 0; e < NE; ++e) l.pf_counts[(size_t) e] >>= 1;
        // (part H: the block's row for this layer; h_slot was just read from the card unless the block treats the
        //  layer as all-miss (n_res_eff 0) or as all-resident (rep_sets) - then the bits say so)
        pf_tr_stage(il, B, gp.h_pf_ids, l.h_slot, rep_sets ? 1 : (n_res_eff > 0 ? -1 : 0));
        for (int i = 0; i < B * NU; ++i) {
            const int e = gp.h_pf_ids[i];
            l.pf_counts[(size_t) e]++;
            const int cnt = ++chunk_counts[(size_t) e];
            if (n_res_eff > 0 && !rep_sets && l.h_slot[(size_t) e] >= 0) {
                ++vram_hits;
                if (cnt > vram_max_rows) vram_max_rows = cnt;
            } else if (cnt == 1) {
                miss_list.push_back(e);
            }
        }
    } else {
        vram_hits = B * NU;
    }

    // 3. Inline D2D cache warming plan on last macro-block (skipped for borrowed layers, restored post-prefill)
    // (--warm-min-tokens: a shorter prefill call leaves the placement, its counts carry over to the next call)
    const bool warm_inline = is_last_block && !layer_borrowed && o_.cache_warm && !o_.no_promo &&
                             n_res_eff > 0 && n_res_eff < NE && l.host_blobs != nullptr &&
                             cpol::warm_due(pf_call_tokens_, o_.cpol);
    std::vector<int> promote_slot;
    std::vector<int> new_slot;
    std::vector<uint8_t> promoted_done;
    std::vector<int> victim_of;   // (host_sparse) the expert a VRAM slot held before the warm plan
    bool do_warm_commit = false;
    if (warm_inline) {
        uint32_t max_c = 0;
        for (uint32_t v : l.pf_counts) max_c = std::max(max_c, v);
        if (max_c > 0) {
            do_warm_commit = true;
            // (--warm-blend < 1: the decode's scores share the rank; a GPU-fetch layer's live scores are on the card)
            const float blend = o_.cpol.warm_blend;
            if (blend < 1.0f) {
                if ((int) l.h_score.size() != NE) l.h_score.assign((size_t) NE, 0.0f);
                if (l.score_dev) {
                    CK(cudaMemcpyAsync(l.h_score.data(), l.fl.score, (size_t) NE * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
                    CK(cudaStreamSynchronize(s));
                }
            }
            std::vector<int> order;
            cpol::warm_order(l.pf_counts.data(), l.h_slot.data(), blend < 1.0f ? l.h_score.data() : nullptr, NE,
                             blend, order);
            std::vector<uint8_t> want_e((size_t) NE, 0);
            for (int i = 0; i < n_res_eff; ++i) want_e[(size_t) order[(size_t) i]] = 1;

            new_slot = l.h_slot;
            promote_slot.assign((size_t) NE, -1);
            promoted_done.assign((size_t) NE, 0);
            std::vector<int> free_slots;
            l.h_owner.assign((size_t) n_res_eff, -1);
            victim_of.assign((size_t) n_res_eff, -1);
            for (int e = 0; e < NE; ++e) {
                const int sl = new_slot[(size_t) e];
                if (sl >= 0) {
                    if (want_e[(size_t) e]) {
                        l.h_owner[(size_t) sl] = e;
                    } else {
                        free_slots.push_back(sl);
                        if (sl < n_res_eff) victim_of[(size_t) sl] = e;
                        new_slot[(size_t) e] = -1;
                    }
                }
            }
            size_t fi = 0;
            for (int i = 0; i < n_res_eff; ++i) {
                const int e = order[(size_t) i];
                if (new_slot[(size_t) e] >= 0) continue;
                const int sl = free_slots[fi++];
                new_slot[(size_t) e] = sl;
                l.h_owner[(size_t) sl] = e;
                promote_slot[(size_t) e] = sl;
            }
            cpol::warm_scores_inline(l.pf_counts.data(), order, n_res_eff, NE, blend, l.h_score);
        }
    }

    auto run_set_on = [&](Gpu& g, const MacroBufs& gb, int t0, int T_sub, const uint8_t* wbase, const int* slot_map,
                          int n_slots, int max_rows, bool accumulate) {
        if (max_rows <= 0 && n_res_eff < NE) return;
        uint16_t* h16 = nullptr;
        float* y = nullptr;
        scratch_ptrs(g, h16, y);
        const int* ids_p = gb.ids + (size_t) t0 * NU;
        const float* w_p = gb.w + (size_t) t0 * NU;
        const float* cur_p = gb.cur + (size_t) t0 * E;
        float* moe_p = gb.moe + (size_t) t0 * E;
        hy::moe_sort(ids_p, T_sub, NU, NE, g.pf_bounds, gb.tok, gb.row_of, g.s, slot_map, nullptr, n_slots);
        if (max_rows <= 0) {
            k::max_rows_from_bounds(g.pf_bounds, n_slots, g.d_max_rows, g.s);
            CK(cudaMemcpyAsync(g.h_max_rows, g.d_max_rows, sizeof(int), cudaMemcpyDeviceToHost, g.s));
            CK(cudaStreamSynchronize(g.s));
            max_rows = *g.h_max_rows;
            if (max_rows <= 0) return;
        }
        iq::SetArgs a;
        a.wbase = wbase;
        a.stride = l.blob;
        a.tr[0] = l.tr[0];
        a.tr[1] = l.tr[1];
        a.tr[2] = l.tr[2];
        a.bounds = g.pf_bounds;
        a.row0 = 0;
        a.max_rows = max_rows;
        a.n_exp = n_slots;
        a.n_embd = E;
        a.n_ff = FE;
        a.limit = c.clamp_exp[il] > 1e-6f ? -c.clamp_exp[il] : 0.0f;
        a.xf = cur_p;
        a.idx = gb.tok;
        a.ldx = E;
        a.h = h16;
        a.ldo = FE;
        a.tg = l.etg;
        a.tu = l.tu_arg();   // (0: the gate's type; else gate and up in two passes)
        // (two passes: the gate's F32 sums [rows][n_ff] between them, in the down output's rows - [rows][n_embd],
        //  n_ff <= n_embd, the load's check - which the down writes only after the up's pass has read them)
        if (l.mixed_gu()) a.graw = y;
        a.td = l.etd;
        a.act = iq::kActSwiglu;
        if (!iq::set_gate_up(a, g.s)) throw std::runtime_error("moe prefill: set_gate_up failed");
        iq::SetArgs d = a;
        d.xf = nullptr;
        d.idx = nullptr;
        d.xh = h16;
        d.ldx = FE;
        d.h = nullptr;
        d.y = y;
        d.ldo = E;
        if (!iq::set_down(d, g.s)) throw std::runtime_error("moe prefill: set_down failed");
        hy::moe_combine(y, gb.row_of, w_p, T_sub, NU, E, moe_p, g.s, accumulate);
    };

    // A staged set over the block: one pass when its rows fit the set scratch (max_set_rows), else P tokens a tile
    // (one expert alone can have up to B rows - ling_moe_plan.hpp)
    auto run_staged = [&](Gpu& g, const MacroBufs& gb, int buf, const std::vector<int>& blist, int bmax, bool accumulate) {
        long long rows = 0;
        for (int e : blist) rows += chunk_counts[(size_t) e];
        if (ling::moe_plan::one_pass(rows, max_set_rows)) {
            run_set_on(g, gb, 0, B, rep_sets ? l.fl.vram : g.pf_stage[buf], g.pf_pmap[buf], rep_sets ? NE : (int) blist.size(), bmax, accumulate);
            return;
        }
        std::vector<int> in_set((size_t) NE, -1);
        for (size_t b = 0; b < blist.size(); ++b) in_set[(size_t) blist[b]] = (int) b;
        for (const auto& tl : ling::moe_plan::tiles(gp.h_pf_ids, B, NU, in_set, P)) {
            if (tl.max_rows > 0) {
                run_set_on(g, gb, tl.t0, tl.T, rep_sets ? l.fl.vram : g.pf_stage[buf], g.pf_pmap[buf], rep_sets ? NE : (int) blist.size(), tl.max_rows,
                           accumulate);
            } else if (!accumulate) {
                CK(cudaMemsetAsync(gb.moe + (size_t) tl.t0 * E, 0, (size_t) tl.T * E * sizeof(float), g.s));
            }
        }
    };

    // Pack an expert list into row-bounded batches (each <= kPfBatch experts AND <= max_set_rows total rows; an
    // expert with more rows than that is a batch of its own, run in tiles by run_staged)
    auto make_batches = [&](const std::vector<int>& elist) {
        std::vector<std::vector<int>> out;
        std::vector<int> cur;
        int cur_rows = 0;
        for (int e : elist) {
            const int rc = chunk_counts[(size_t) e];
            if (!cur.empty() && ((int) cur.size() >= kPfBatch || cur_rows + rc > max_set_rows)) {
                out.push_back(std::move(cur));
                cur.clear();
                cur_rows = 0;
            }
            cur.push_back(e);
            cur_rows += rc;
        }
        if (!cur.empty()) out.push_back(std::move(cur));
        return out;
    };

    auto stage_batch_on = [&](Gpu& g, const std::vector<std::vector<int>>& batches, size_t bi) {
        LING_PROF_SCOPE(PfStream);
        const int buf = (int) (bi & 1u);
        const uint64_t seq = g.pf_pmap_seq++;
        const int ring = (int) (seq % (uint64_t) kPfPmapRing);
        const auto& blist = batches[bi];
        const int Bn = (int) blist.size();
        set_dev(g.dev);
        // Unconditionally wait on ev_comp[buf] so layer il+1 never overwrites pf_stage[buf]/pf_pmap[buf]
        // while layer il is still executing run_set_on on g.s.
        CK(cudaStreamWaitEvent(g.s_copy, g.ev_comp[buf], 0));
        if (seq >= (uint64_t) kPfPmapRing) CK(cudaEventSynchronize(g.ev_pmap[ring]));
        int* pmap_h = g.h_pf_pmap[ring];
        std::fill(pmap_h, pmap_h + NE, -1);
        for (int b = 0; b < Bn; ++b) pmap_h[blist[(size_t) b]] = rep_sets ? blist[(size_t) b] : b;   // (VRAM slot e)
        CK(cudaMemcpyAsync(g.pf_pmap[buf], pmap_h, (size_t) NE * sizeof(int), cudaMemcpyHostToDevice, g.s_copy));
        CK(cudaEventRecord(g.ev_pmap[ring], g.s_copy));
        if (rep_sets) {
            // weights stay where they are in VRAM: nothing to stage
        } else if (l.host_pinned && g.pre_pool != nullptr && g.pre.layer == il) {
            // (--pf-prestream: the experts the pool holds VRAM -> VRAM into the same stage slots, the others as below)
            for (const pfstream::Copy& cp : g.pre.stage_copies(il, blist)) {
                uint8_t* dst = g.pf_stage[buf] + (size_t) cp.stage_b * l.blob;
                if (cp.kind == pfstream::Copy::kPoolToStage) {
                    CK(cudaMemcpyAsync(dst, g.pre_pool + (size_t) cp.pool_slot * max_blob_, l.blob,
                                       cudaMemcpyDeviceToDevice, g.s_copy));
                    ++pfs_.pre_used;
                } else {
                    CK(cudaMemcpyAsync(dst, l.hb(cp.e), l.blob, cudaMemcpyHostToDevice, g.s_copy));
                    ++pfs_.stage_host;
                }
            }
        } else if (l.host_pinned) {
            for (int b = 0; b < Bn; ++b) {
                const int e = blist[(size_t) b];
                CK(cudaMemcpyAsync(g.pf_stage[buf] + (size_t) b * l.blob, l.hb(e), l.blob,
                                   cudaMemcpyHostToDevice, g.s_copy));
            }
        } else {
            CK(cudaEventSynchronize(g.ev_copy[buf]));
            LING_PROF_SCOPE(Ssd);
            std::atomic<bool> rd_ok{true};
            auto cp = [&](int b) {
                const int e = blist[(size_t) b];
                uint8_t* dst = g.h_pf_stage[buf] + (size_t) b * l.blob;
                if (l.host_blobs != nullptr) {
                    std::memcpy(dst, l.hb(e), l.blob);
                    ++ram_fetch_picks_;
                } else {
                    if (!read_expert_blob(l, e, dst)) rd_ok.store(false);
                }
            };
            if (lane_ && Bn >= 2) lane_->parallel_for(Bn, cp);
            else for (int b = 0; b < Bn; ++b) cp(b);
            if (!rd_ok.load()) throw std::runtime_error("prefill SSD expert read failed");
            CK(cudaMemcpyAsync(g.pf_stage[buf], g.h_pf_stage[buf], (size_t) Bn * l.blob, cudaMemcpyHostToDevice,
                               g.s_copy));
        }
        CK(cudaEventRecord(g.ev_copy[buf], g.s_copy));
        if (prof::enabled()) prof::g().add_bytes(prof::Ph::PfStream, (uint64_t) Bn * (uint64_t) l.blob);
    };

    if (o_.repeatable || o_.lane_parity) std::sort(miss_list.begin(), miss_list.end());
    const bool cpu_miss = !o_.repeatable && !o_.lane_parity && !miss_list.empty() && lane_ && B <= 48 && lane_ok(l);
    const bool use_ep = !o_.repeatable && !o_.lane_parity && o_.ep_prefill && !cpu_miss && ngpu >= 2 && B >= 256 &&
                        (int) miss_list.size() >= 32 && l.host_pinned;

    // --pf-hybrid: the misses with the fewest rows to the CPU lane, the others staged as before (ling_pf_stream.hpp);
    // the block's activations go to the host now, on the copy stream the decode uses (the compute stream is idle)
    std::vector<int> hyb_cpu;
    double hyb_model_s = 0.0;
    long long hyb_rows = 0;
    if (hyb_may && !cpu_miss && !use_ep && !miss_list.empty()) {
        std::vector<pfstream::Miss> ms;
        ms.reserve(miss_list.size());
        for (int e : miss_list) ms.push_back({e, chunk_counts[(size_t) e], gp.pre_pool != nullptr && gp.pre.holds(il, e)});
        pfstream::Rates r = o_.pf_rates;
        r.cpu_scale = pfh_cal_.scale;
        const size_t io = (size_t) 2 * (size_t) B * (size_t) E * sizeof(float);
        pfstream::Split sp = pfstream::plan_split(ms, l.blob, io, r, o_.pf_hybrid_gain);
        if (!sp.cpu.empty() && gp.h_pfh_cap == 0) {   // (once: the largest block it can see, <= --pf-hybrid-max)
            const int cap = std::max(B, std::min(o_.pf_hybrid_max, gp.h_pf_cap));
            gp.h_pfh_x = (float*) host_alloc(gp, (size_t) cap * E * sizeof(float));
            gp.h_pfh_o = (float*) host_alloc(gp, (size_t) cap * E * sizeof(float));
            gp.h_pfh_cap = cap;
            set_dev(gp.dev);
            CK(cudaEventCreateWithFlags(&gp.ev_pfh_x, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.ev_pfh_o, cudaEventDisableTiming));
        }
        if (!sp.cpu.empty() && gp.h_pfh_cap >= B) {
            hyb_cpu = std::move(sp.cpu);
            hyb_rows = sp.cpu_rows;
            hyb_model_s = pfstream::lane_model_s((int) hyb_cpu.size(), hyb_rows, l.blob, r);
            miss_list = std::move(sp.gpu);
            set_dev(gp.dev);
            // (mb.cur is written on the compute stream: the copy on s_d2h waits for it explicitly, not only through
            // the routing read-back's synchronize; and h_pfh_x is not read by an earlier layer's lane any more - that
            // ran synchronously on this thread)
            CK(cudaEventRecord(gp.ev_pfh_x, s));
            CK(cudaStreamWaitEvent(gp.s_d2h, gp.ev_pfh_x, 0));
            CK(cudaMemcpyAsync(gp.h_pfh_x, mb.cur, (size_t) B * E * sizeof(float), cudaMemcpyDeviceToHost, gp.s_d2h));
        }
    }

    // 4. Partition misses across owner GPU + idle helper GPUs (EP Prefill Relay)
    std::vector<std::vector<int>> gpu_misses((size_t) ngpu);
    if (!cpu_miss && !miss_list.empty()) {
        if (!use_ep) {
            gpu_misses[(size_t) gi] = miss_list;
        } else {
            std::vector<int> free_misses;
            free_misses.reserve(miss_list.size());
            for (int e : miss_list) {
                if (do_warm_commit && promote_slot[(size_t) e] >= 0) gpu_misses[(size_t) gi].push_back(e);
                else free_misses.push_back(e);
            }
            const size_t total_m = miss_list.size();
            const size_t owner_target = (n_res_eff > NE / 2) ? (total_m * 42) / (size_t) (100 * (ngpu - 1) + 42)
                                                             : total_m / (size_t) ngpu;
            std::vector<int> helpers;
            for (int hj = 0; hj < ngpu; ++hj)
                if (hj != gi) helpers.push_back(hj);
            size_t h_rr = 0;
            for (int e : free_misses) {
                if (gpu_misses[(size_t) gi].size() < owner_target) {
                    gpu_misses[(size_t) gi].push_back(e);
                } else {
                    gpu_misses[(size_t) helpers[h_rr % helpers.size()]].push_back(e);
                    ++h_rr;
                }
            }
        }
    }

    std::vector<std::vector<std::vector<int>>> gpu_batches((size_t) ngpu);
    for (int gj = 0; gj < ngpu; ++gj) {
        if (!gpu_misses[(size_t) gj].empty()) gpu_batches[(size_t) gj] = make_batches(gpu_misses[(size_t) gj]);
    }

    // 5. Kick off DMA batch 0 on ALL active GPUs immediately + send cur/ids/w to helpers
    for (int gj = 0; gj < ngpu; ++gj) {
        if (!gpu_batches[(size_t) gj].empty()) {
            stage_batch_on(gpus_[(size_t) gj], gpu_batches[(size_t) gj], 0);
        }
    }
    for (int hj = 0; hj < ngpu; ++hj) {
        if (hj == gi || gpu_batches[(size_t) hj].empty()) continue;
        const MacroBufs& hb = mbufs[(size_t) hj];
        transfer_bytes(gi, hj, mb.cur, hb.cur, (size_t) B * E * sizeof(float));
        transfer_bytes(gi, hj, mb.ids, hb.ids, (size_t) B * NU * sizeof(int));
        transfer_bytes(gi, hj, mb.w, hb.w, (size_t) B * NU * sizeof(float));
    }

    // Queue all helper GPU batches asynchronously before owner runs so all GPUs and PCIe links overlap
    for (int hj = 0; hj < ngpu; ++hj) {
        if (hj == gi || gpu_batches[(size_t) hj].empty()) continue;
        Gpu& hg = gpus_[(size_t) hj];
        const MacroBufs& hb = mbufs[(size_t) hj];
        const auto& hbatches = gpu_batches[(size_t) hj];
        set_dev(hg.dev);
        for (size_t bi = 0; bi < hbatches.size(); ++bi) {
            const int buf = (int) (bi & 1u);
            const auto& blist = hbatches[bi];
            int bmax = 0;
            for (int e : blist) bmax = std::max(bmax, chunk_counts[(size_t) e]);
            CK(cudaStreamWaitEvent(hg.s, hg.ev_copy[buf], 0));
            run_staged(hg, hb, buf, blist, bmax, bi > 0);
            CK(cudaEventRecord(hg.ev_comp[buf], hg.s));
            if (bi + 1 < hbatches.size()) stage_batch_on(hg, hbatches, bi + 1);
        }
    }

    // 6. Owner GPU: Shared expert (tiled by P, accumulated directly into mb.x) overlapped with DMA batch 0
    set_dev(gp.dev);
    for (int t0 = 0; t0 < B; t0 += P) {
        const int T = std::min(P, B - t0);
        float* sh_g = gp.pf_tmp;
        float* sh_u = sh_g + (size_t) T * FS;
        hy::to_f16(mb.cur + (size_t) t0 * E, (size_t) E, T, E, gp.pf_x16, (size_t) E, s);
        gemm_mat(gp, l.fg, gp.pf_x16, T, sh_g);
        gemm_mat(gp, l.fu, gp.pf_x16, T, sh_u);
        k::swiglu_clamp_out(sh_g, sh_u, T, FS, c.clamp_shexp[il], nullptr, nullptr, nullptr, gp.pf_x16, s);
        gemm_mat(gp, l.fd, gp.pf_x16, T, gp.pf_out);
        hy::add(mb.x + (size_t) t0 * E, gp.pf_out, (size_t) T * E, s);
    }

    // 7. Owner GPU: VRAM-resident hits (greedily pack max tokens per pass up to max_set_rows to cut redundant dequant)
    bool accum = false;
    if (vram_hits > 0) {
        const int* vslot = (n_res_eff == NE) ? nullptr : l.fl.slot;
        if (vram_hits <= max_set_rows) {
            run_set_on(gp, mb, 0, B, l.fl.vram, vslot, n_res_eff, n_res_eff == NE ? 0 : vram_max_rows, false);
        } else if (n_res_eff == NE) {
            for (int t0 = 0; t0 < B; t0 += P) {
                const int T = std::min(P, B - t0);
                run_set_on(gp, mb, t0, T, l.fl.vram, nullptr, NE, 0, false);
            }
        } else {
            std::vector<int> scnt((size_t) NE, 0);
            int t0 = 0;
            while (t0 < B) {
                std::fill(scnt.begin(), scnt.end(), 0);
                int sub_rows = 0, sub_max = 0, t1 = t0;
                while (t1 < B) {
                    int tok_hits = 0;
                    for (int j = 0; j < NU; ++j)
                        if (l.h_slot[(size_t) gp.h_pf_ids[t1 * NU + j]] >= 0) ++tok_hits;
                    if (t1 > t0 && sub_rows + tok_hits > max_set_rows) break;
                    sub_rows += tok_hits;
                    for (int j = 0; j < NU; ++j) {
                        const int e = gp.h_pf_ids[t1 * NU + j];
                        if (l.h_slot[(size_t) e] >= 0) sub_max = std::max(sub_max, ++scnt[(size_t) e]);
                    }
                    ++t1;
                }
                const int T = t1 - t0;
                if (sub_max == 0) {
                    CK(cudaMemsetAsync(mb.moe + (size_t) t0 * E, 0, (size_t) T * E * sizeof(float), s));
                } else {
                    run_set_on(gp, mb, t0, T, l.fl.vram, vslot, n_res_eff, sub_max, false);
                }
                t0 = t1;
            }
        }
        accum = true;
    }

    // 8. Tiny-prompt CPU lane fast path
    if (cpu_miss) {
        std::vector<float> h_x((size_t) B * E);
        std::vector<float> h_o((size_t) B * E);
        CK(cudaMemcpyAsync(h_x.data(), mb.cur, (size_t) B * E * 4, cudaMemcpyDeviceToHost, sc));
        CK(cudaStreamSynchronize(sc));
        std::vector<hy4::CpuEntry> entries;
        entries.reserve((size_t) B * NU);
        for (int t = 0; t < B; ++t) {
            for (int j = 0; j < NU; ++j) {
                const int e = gp.h_pf_ids[t * NU + j];
                if (n_res_eff == 0 || l.h_slot[(size_t) e] < 0) entries.push_back({t, e, gp.h_pf_w[t * NU + j]});
            }
        }
        {
            LING_PROF_SCOPE(PfLane);
            run_cpu_entries(l, entries, h_x.data(), B, h_o.data());
        }
        CK(cudaMemcpyAsync(gp.pf_out, h_o.data(), (size_t) B * E * 4, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
        if (accum) hy::add(mb.moe, gp.pf_out, (size_t) B * E, s);
        else CK(cudaMemcpyAsync(mb.moe, gp.pf_out, (size_t) B * E * 4, cudaMemcpyDeviceToDevice, s));
        accum = true;
    }

    // 9. Owner GPU: cold staging batches + inline D2D cache promotion
    const auto& obatches = gpu_batches[(size_t) gi];
    if (!obatches.empty()) {
        for (size_t bi = 0; bi < obatches.size(); ++bi) {
            const int buf = (int) (bi & 1u);
            const auto& blist = obatches[bi];
            int bmax = 0;
            for (int e : blist) bmax = std::max(bmax, chunk_counts[(size_t) e]);
            CK(cudaStreamWaitEvent(s, gp.ev_copy[buf], 0));
            run_staged(gp, mb, buf, blist, bmax, accum);
            if (do_warm_commit) {
                for (size_t b = 0; b < blist.size(); ++b) {
                    const int e = blist[b];
                    const int sl = promote_slot[(size_t) e];
                    if (sl >= 0 && !l.sparse) {   // (sparse: the slot's expert is saved first, at the commit)
                        CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, gp.pf_stage[buf] + b * l.blob, l.blob,
                                           cudaMemcpyDeviceToDevice, s));
                        promoted_done[(size_t) e] = 1;
                    }
                }
            }
            CK(cudaEventRecord(gp.ev_comp[buf], s));
            accum = true;
            if (bi + 1 < obatches.size()) stage_batch_on(gp, obatches, bi + 1);
        }
        if (!l.host_pinned) CK(cudaEventSynchronize(gp.ev_comp[(obatches.size() - 1) & 1u]));
    }

    // --pf-prestream: the next layer's experts behind this layer's copies (they move while the GPU computes)
    pf_prestream_next(gi, il, B, is_last_block);

    // --pf-hybrid: the lane's share while the GPU streams and runs the rest; its sums added into the block's MoE
    if (!hyb_cpu.empty()) {
        std::vector<uint8_t> on_cpu((size_t) NE, 0);
        for (int e : hyb_cpu) on_cpu[(size_t) e] = 1;
        std::vector<hy4::CpuEntry> entries;
        entries.reserve((size_t) hyb_rows);
        for (int t = 0; t < B; ++t)
            for (int j = 0; j < NU; ++j) {
                const int e = gp.h_pf_ids[t * NU + j];
                if (on_cpu[(size_t) e]) entries.push_back({t, e, gp.h_pf_w[t * NU + j]});
            }
        CK(cudaStreamSynchronize(gp.s_d2h));
        // (the last layer's sums are uploaded from h_pfh_o on the compute stream: the lane writes it only after them)
        CK(cudaEventSynchronize(gp.ev_pfh_o));
        const auto tl0 = std::chrono::steady_clock::now();
        run_cpu_entries(l, entries, gp.h_pfh_x, B, gp.h_pfh_o);
        const double lane_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        pfh_cal_.observe(hyb_model_s, lane_s);
        ++pfs_.hyb_layers;
        pfs_.hyb_experts += hyb_cpu.size();
        pfs_.hyb_rows += (unsigned long long) entries.size();
        pfs_.hyb_lane_s += lane_s;
        pfs_.hyb_model_s += hyb_model_s;
        set_dev(gp.dev);
        for (int t0 = 0; t0 < B; t0 += P) {
            const int T = std::min(P, B - t0);
            if (accum) {
                CK(cudaMemcpyAsync(gp.pf_out, gp.h_pfh_o + (size_t) t0 * E, (size_t) T * E * sizeof(float),
                                   cudaMemcpyHostToDevice, s));
                hy::add(mb.moe + (size_t) t0 * E, gp.pf_out, (size_t) T * E, s);
            } else {
                CK(cudaMemcpyAsync(mb.moe + (size_t) t0 * E, gp.h_pfh_o + (size_t) t0 * E,
                                   (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, s));
            }
        }
        CK(cudaEventRecord(gp.ev_pfh_o, s));
        accum = true;
    }
    if (!accum) CK(cudaMemsetAsync(mb.moe, 0, (size_t) B * E * 4, s));

    // 10. Gather helper GPU partial MoE outputs back into owner mb.moe (tiled by P through gp.pf_out)
    for (int hj = 0; hj < ngpu; ++hj) {
        if (hj == gi || gpu_batches[(size_t) hj].empty()) continue;
        const MacroBufs& hb = mbufs[(size_t) hj];
        for (int t0 = 0; t0 < B; t0 += P) {
            const int T = std::min(P, B - t0);
            transfer_buf(hj, gi, hb.moe + (size_t) t0 * E, gp.pf_out, (size_t) T * E);
            set_dev(gp.dev);
            hy::add(mb.moe + (size_t) t0 * E, gp.pf_out, (size_t) T * E, s);
        }
        set_dev(gp.dev);
        CK(cudaEventRecord(gp.ev_xfer, s));
        set_dev(gpus_[(size_t) hj].dev);
        CK(cudaStreamWaitEvent(gpus_[(size_t) hj].s, gp.ev_xfer, 0));
    }

    set_dev(gp.dev);
    if (do_warm_commit) {
        LING_PROF_SCOPE(PfWarm);
        for (int e = 0; e < NE; ++e) {
            const int sl = promote_slot[(size_t) e];
            if (sl >= 0 && l.sparse) {
                sparse_swap(gp, l, e, victim_of[(size_t) sl], sl, s);
                sparse_release(l, e);   // (same stream: the next swap's VRAM -> RAM copy into it comes after)
            } else if (sl >= 0 && !promoted_done[(size_t) e]) {
                CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) e * l.blob, l.blob,
                                   cudaMemcpyHostToDevice, s));
            }
        }
        l.h_slot = std::move(new_slot);
        CK(cudaMemcpyAsync(l.fl.slot, l.h_slot.data(), (size_t) NE * sizeof(int), cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(l.fl.owner, l.h_owner.data(), (size_t) n_res_eff * sizeof(int), cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(l.fl.score, l.h_score.data(), (size_t) NE * sizeof(float), cudaMemcpyHostToDevice, s));
        std::fill(l.pf_counts.begin(), l.pf_counts.end(), 0);
    }

    hy::add(mb.x, mb.moe, (size_t) B * E, s);
}

void Model::warm_vram_cache() {
    last_warm_s_ = 0.0;
    if (!o_.cache_warm || o_.repeatable || o_.no_promo) return;
    const auto t0 = std::chrono::steady_clock::now();
    const Config& c = c_;
    const int NE = c.n_expert;

    // Step 1: read back current slot maps asynchronously across all GPUs
    for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
        Layer& l = layers_[(size_t) il];
        if (l.n_res <= 0 || l.n_res >= NE || l.host_blobs == nullptr || l.sparse) continue;
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        CK(cudaMemcpyAsync(l.h_slot.data(), l.fl.slot, (size_t) NE * sizeof(int), cudaMemcpyDeviceToHost, gp.s_copy));
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s_copy));
    }

    // Step 2: compute updates on host and queue H2D warm copies concurrently across GPUs
    std::vector<std::vector<int>> owners((size_t) c.n_layers);
    std::vector<std::vector<float>> scores((size_t) c.n_layers);
    for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
        Layer& l = layers_[(size_t) il];
        if (l.n_res <= 0 || l.n_res >= NE || l.host_blobs == nullptr || l.sparse) continue;
        uint32_t max_c = 0;
        for (uint32_t v : l.pf_counts) max_c = std::max(max_c, v);
        if (max_c == 0) continue;

        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);

        std::vector<int> order((size_t) NE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (l.pf_counts[(size_t) a] != l.pf_counts[(size_t) b])
                return l.pf_counts[(size_t) a] > l.pf_counts[(size_t) b];
            return (l.h_slot[(size_t) a] >= 0) > (l.h_slot[(size_t) b] >= 0);
        });

        std::vector<uint8_t> want_e((size_t) NE, 0);
        for (int i = 0; i < l.n_res; ++i) want_e[(size_t) order[(size_t) i]] = 1;

        std::vector<int> free_slots;
        auto& h_owner = owners[(size_t) il];
        h_owner.assign((size_t) l.n_res, -1);
        for (int e = 0; e < NE; ++e) {
            const int sl = l.h_slot[(size_t) e];
            if (sl >= 0) {
                if (want_e[(size_t) e]) {
                    h_owner[(size_t) sl] = e;
                } else {
                    free_slots.push_back(sl);
                    l.h_slot[(size_t) e] = -1;
                }
            }
        }
        size_t fi = 0;
        for (int i = 0; i < l.n_res; ++i) {
            const int e = order[(size_t) i];
            if (l.h_slot[(size_t) e] >= 0) continue;
            const int sl = free_slots[fi++];
            l.h_slot[(size_t) e] = sl;
            h_owner[(size_t) sl] = e;
            CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) e * l.blob, l.blob,
                               cudaMemcpyHostToDevice, gp.s_copy));
        }

        auto& sc = scores[(size_t) il];
        sc.resize((size_t) NE);
        const float norm = 4.0f / (float) max_c;
        for (int e = 0; e < NE; ++e) sc[(size_t) e] = (float) l.pf_counts[(size_t) e] * norm;
        CK(cudaMemcpyAsync(l.fl.slot, l.h_slot.data(), (size_t) NE * sizeof(int), cudaMemcpyHostToDevice, gp.s_copy));
        CK(cudaMemcpyAsync(l.fl.owner, h_owner.data(), (size_t) l.n_res * sizeof(int), cudaMemcpyHostToDevice,
                           gp.s_copy));
        CK(cudaMemcpyAsync(l.fl.score, sc.data(), (size_t) NE * sizeof(float), cudaMemcpyHostToDevice, gp.s_copy));
        std::fill(l.pf_counts.begin(), l.pf_counts.end(), 0);
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s_copy));
    }
    last_warm_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// --pf-scratch-borrow: the large prompt buffers into base, in the order the constructor sized them (pf_lend_sz:
// pf_x, pf_pipe_x, pf_cur, pf_out, pf_moe, pf_x16, pf_w16, pf_tmp, pf_stage[0], pf_stage[1], the drafter's catch-up);
// base nullptr: none of them is anywhere (between prompts)
void Model::pf_scratch_point(Gpu& gp, uint8_t* base) {
    const vram_plan::Carve cv = vram_plan::carve(gp.pf_lend_sz);
    auto at = [&](size_t i) -> void* {
        if (base == nullptr || i >= cv.off.size() || cv.off[i] == vram_plan::npos) return nullptr;
        return base + cv.off[i];
    };
    gp.pf_x = (float*) at(0);
    gp.pf_pipe_x = (float*) at(1);
    gp.pf_cur = (float*) at(2);
    gp.pf_out = (float*) at(3);
    gp.pf_moe = (float*) at(4);
    gp.pf_x16 = (uint16_t*) at(5);
    gp.pf_w16 = (uint16_t*) at(6);
    gp.pf_tmp = (float*) at(7);
    gp.pf_stage[0] = (uint8_t*) at(8);
    gp.pf_stage[1] = (uint8_t*) at(9);
    gp.pf_lend_mtp = (uint8_t*) at(10);
}

// A prompt that ends before its restore (an exception): the borrowed layers' residents back exactly as they were -
// the prompt never changes a borrowed layer's owners (its sets take none of its VRAM experts, nothing promotes)
void Model::restore_borrowed_plain(const std::vector<bool>& borrowed) {
    for (int il = c_.n_dense_lead; il < c_.n_layers && il < (int) borrowed.size(); ++il) {
        if (!borrowed[(size_t) il]) continue;
        Layer& l = layers_[(size_t) il];
        if (l.n_res <= 0 || (l.host_blobs == nullptr && !l.ssd_backed) || l.sparse) continue;
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        cudaDeviceSynchronize();
        cudaGetLastError();
        std::vector<int> owners((size_t) l.n_res, -1);   // (the card's owners, as vlend reads them)
        if (cudaMemcpy(owners.data(), l.fl.owner, (size_t) l.n_res * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        // (the host tables from the card's: a restore that threw half-way may have re-planned them on the host only)
        std::vector<int> slots((size_t) c_.n_expert, -1);
        if (cudaMemcpy(slots.data(), l.fl.slot, (size_t) c_.n_expert * sizeof(int), cudaMemcpyDeviceToHost) ==
            cudaSuccess) {
            l.h_slot = slots;
            l.h_owner = owners;
        } else {
            cudaGetLastError();
        }
        std::vector<uint8_t> tmp;
        for (int sl = 0; sl < l.n_res; ++sl) {
            const int e = owners[(size_t) sl];
            if (e < 0 || e >= c_.n_expert) continue;
            if (l.host_blobs != nullptr) {
                cudaMemcpy(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) e * l.blob, l.blob,
                           cudaMemcpyHostToDevice);
            } else {
                tmp.resize(l.blob);
                if (read_expert_blob(l, e, tmp.data()))
                    cudaMemcpy(l.fl.vram + (size_t) sl * l.blob, tmp.data(), l.blob, cudaMemcpyHostToDevice);
            }
        }
    }
}

void Model::kv_reuse_release() {
    for (auto& l : layers_) {
        l.kvr_slot = -1;
        l.kvr_filled = 0;
    }
    for (auto& gp : gpus_) {
        if (gp.kvr_buf == nullptr) continue;
        set_dev(gp.dev);
        if (cudaFree(gp.kvr_buf) != cudaSuccess) cudaGetLastError();
        gp.kvr_buf = nullptr;
        gp.kvr_bytes = 0;
        gp.kvr_tiles = 0;
    }
}

void Model::kv_reuse_begin(int pos0, int n, bool mtp_device_stage) {
    kv_reuse_release();
    static const bool off = [] {
        const char* e = std::getenv("LING_KV_REUSE");
        return e != nullptr && e[0] == '0';
    }();
    if (off) return;
    const Config& c = c_;
    const int E = c.n_embd;
    const size_t reserve_b = o_.reserve_gb > 0.0 ? (size_t) (o_.reserve_gb * (double) (1ULL << 30)) : 0u;
    for (int gi = 0; gi < (int) gpus_.size(); ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        int n_mla = 0;
        for (int il = gp.l0; il < gp.l1; ++il)
            if (!layers_[(size_t) il].kda) ++n_mla;
        if (n_mla == 0) continue;
        set_dev(gp.dev);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, gp.dev) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        if (prop.integrated) continue;   // an APU's "VRAM" is the RAM the experts and the page cache use
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        // What this prompt still allocates itself: the M-RoPE table, and the drafter's prompt buffers on the last GPU
        // (its catch-up's device scratch, one tile of pf_cap tokens - or, where the hidden states are mirrored on the
        // host instead, the drafter's own per-tile buffers)
        size_t keep = reserve_b + (size_t) 3 * (size_t) n * sizeof(int);
        if (mtp_loaded_ && gi == (int) gpus_.size() - 1 && gp.pf_lend_mtp == nullptr) {   // (lent: in the loan)
            keep += mtp_device_stage ? pfmem::stage_bytes(gp.pf_cap, E, c.kv_lora, c.n_rot)
                                     : (size_t) gp.pf_cap * (size_t) E * (2 * 4 + 2 * 2 + 4 + 4);
        }
        const size_t budget = o_.kv_reuse_gib < 0 ? SIZE_MAX :
            (size_t) std::min(o_.kv_reuse_gib * (double) (1ULL << 30), (double) fb);
        const kv_reuse::Plan pl = kv_reuse::plan(n_mla, c.n_head, c.qk_nope, c.v_head, pos0, n, gp.pf_cap, fb, keep, tb, budget);
        if (pl.tiles_per_layer <= 0) continue;
        void* buf = nullptr;
        if (cudaMalloc(&buf, pl.bytes) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        gp.kvr_buf = (uint8_t*) buf;
        gp.kvr_bytes = pl.bytes;
        gp.kvr_tiles = pl.tiles_per_layer;
        std::fprintf(stderr, "ling prompt: GPU%d keeps %d expanded K/V tiles a layer for %d MLA layers (%.2f GiB)\n",
                     gp.dev, pl.tiles_per_layer, n_mla, (double) pl.bytes / (double) (1ULL << 30));
        int slot = 0;
        for (int il = gp.l0; il < gp.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            if (!l.kda) l.kvr_slot = slot++;
        }
    }
}

// --pf-prestream: one pool a GPU for the prompt, from the VRAM the K/V tile store left free (kv_reuse_begin runs
// first: the same reserve and the prompt's own allocations kept free, plus 1/32 of the card for the driver / BLAS;
// pfstream::pool_slots)
void Model::pf_pool_begin(int n) {
    pf_pool_release();
    pfs_.reset();
    if (!o_.pf_prestream || o_.repeatable || o_.lane_parity || o_.pf_prestream_gib <= 0.0 || max_blob_ == 0) return;
    if (n < std::max(1, o_.pf_prestream_min)) return;
    const Config& c = c_;
    const int E = c.n_embd;
    const size_t reserve_b = o_.reserve_gb > 0.0 ? (size_t) (o_.reserve_gb * (double) (1ULL << 30)) : 0u;
    for (int gi = 0; gi < (int) gpus_.size(); ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        bool any = false;
        for (int il = std::max(gp.l0, c.n_dense_lead); il < gp.l1; ++il) {
            const Layer& l = layers_[(size_t) il];
            if (l.host_blobs != nullptr && l.host_pinned) any = true;
        }
        if (!any) continue;
        set_dev(gp.dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        size_t keep = reserve_b + (size_t) 3 * (size_t) n * sizeof(int);
        if (mtp_loaded_ && gi == (int) gpus_.size() - 1 && gp.pf_lend_mtp == nullptr)   // (lent: in the loan)
            keep += pfmem::stage_bytes(gp.pf_cap, E, c.kv_lora, c.n_rot);
        const size_t want = (size_t) (o_.pf_prestream_gib * (double) (1ULL << 30));
        const int slots = pfstream::pool_slots(fb, keep, tb, want, max_blob_);
        if (slots <= 0) continue;
        void* buf = nullptr;
        if (cudaMalloc(&buf, (size_t) slots * max_blob_) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        if (gp.ev_pre == nullptr) CK(cudaEventCreateWithFlags(&gp.ev_pre, cudaEventDisableTiming));
        gp.pre_pool = (uint8_t*) buf;
        gp.pre_bytes = (size_t) slots * max_blob_;
        gp.pre.reset(c.n_expert, slots);
        std::fprintf(stderr, "ling prompt: GPU%d streams up to %d experts of the next layer ahead (%.2f GiB)\n", gp.dev,
                     slots, (double) gp.pre_bytes / (double) (1ULL << 30));
    }
}

void Model::pf_pool_release() {
    for (auto& gp : gpus_) {
        if (gp.pre_pool == nullptr) continue;
        set_dev(gp.dev);
        cudaStreamSynchronize(gp.s_copy);   // (its last copies read or write the pool)
        if (cudaFree(gp.pre_pool) != cudaSuccess) cudaGetLastError();
        gp.pre_pool = nullptr;
        gp.pre_bytes = 0;
        gp.pre.reset(0, 0);
    }
}

// At the end of layer il's MoE (its sets' copies all issued): the next MoE layer of this GPU - the first one again for
// the next block - has its non-resident experts copied into the pool, behind il's copies on the copy stream.  An
// expert's bytes never change, so what the pool holds stays valid until it is refilled.
void Model::pf_prestream_next(int gi, int il, int B, bool is_last_block) {
    Gpu& gp = gpus_[(size_t) gi];
    if (gp.pre_pool == nullptr || gp.pre.cap <= 0 || B < o_.pf_prestream_min) return;
    const Config& c = c_;
    const int NE = c.n_expert;
    const int first = std::max(gp.l0, c.n_dense_lead);
    int nl = il + 1;
    if (nl >= gp.l1) {
        if (is_last_block) return;
        nl = first;
    }
    if (nl < first || nl >= gp.l1 || nl == il) return;
    Layer& n = layers_[(size_t) nl];
    if (n.host_blobs == nullptr || !n.host_pinned) return;
    const bool borrowed = pf_borrowed_ != nullptr && (size_t) nl < pf_borrowed_->size() && (*pf_borrowed_)[(size_t) nl];
    if (!borrowed && n.n_res >= NE) return;
    if (gp.pre.layer == nl) return;   // (one layer a GPU: it holds them already)
    const int* slot = (borrowed || n.n_res <= 0 || (int) n.h_slot.size() != NE) ? nullptr : n.h_slot.data();
    // (host-sparse: an expert without a host slot lives only in VRAM - n.hb() would point at no blob of it)
    const int* hslot = n.sparse && (int) n.hslot.size() == NE ? n.hslot.data() : nullptr;
    if (n.sparse && hslot == nullptr) return;
    const std::vector<int> picks = pfstream::prestream_pick(n.pf_counts.data(), slot, NE, gp.pre.cap, hslot);
    if (picks.empty()) return;
    set_dev(gp.dev);
    if (n.sparse) {
        // (a host slot's bytes can still be on their way from VRAM - a swap on the compute stream: after them)
        CK(cudaEventRecord(gp.ev_pre, gp.s));
        CK(cudaStreamWaitEvent(gp.s_copy, gp.ev_pre, 0));
    }
    for (const pfstream::Copy& cp : gp.pre.fill(nl, picks))
        CK(cudaMemcpyAsync(gp.pre_pool + (size_t) cp.pool_slot * max_blob_, n.hb(cp.e), n.blob, cudaMemcpyHostToDevice,
                           gp.s_copy));
    pfs_.pre_issued += (unsigned long long) picks.size();
}

const float* Model::prefill(const int* tokens, int n, int pos0, std::vector<float>* all_logits_host,
                            const std::function<bool(int, int)>& on_progress,
                            const std::atomic<bool>* stop_flag, std::vector<CutCapture>* cut_caps) {
    wait_warmup();
    LING_PROF_SCOPE(Prefill);
    if (n <= 0) throw std::runtime_error("prefill: empty prompt");
    if (cut_caps != nullptr && !cut_caps->empty() && (!prefill_cuts_ok() || all_logits_host != nullptr))
        throw std::logic_error("prefill: cuts need the batched path without images or all-logits output");
    for (int i = 0; i < n; ++i) check_token_id(tokens[i], "prefill");
    pf_call_tokens_ = n;        // (--warm-min-tokens: the warm of this call's last macro block asks for it)
    sf_flush();   // (--sparse-fetch: every promotion to its end first)
    promo_async_switch(true);   // (before the prompt reads and re-plans the slot tables)
    for (auto& l : layers_) {
        if (l.promo_pending_e >= 0) {
            Gpu& gp = gpus_[(size_t) l.dev_idx];
            set_dev(gp.dev);
            CK(cudaEventSynchronize(l.ev_promo));
            const int pe = l.promo_pending_e, psl = l.promo_pending_sl;
            l.h_slot[(size_t) pe] = psl;
            l.h_owner[(size_t) psl] = pe;
            CK(cudaMemcpyAsync(l.fl.slot + pe, &l.h_slot[(size_t) pe], sizeof(int), cudaMemcpyHostToDevice, gp.s));
            CK(cudaMemcpyAsync(l.fl.owner + psl, &l.h_owner[(size_t) psl], sizeof(int), cudaMemcpyHostToDevice, gp.s));
            if (l.sparse) sparse_release(l, pe);
            l.promo_pending_e = -1;
            l.promo_pending_v = -1;
            l.promo_pending_sl = -1;
            ++cpu_admitted_;
        }
        l.cpu_cache_ready = false;
    }
    last_warm_s_ = 0.0;
    if (n == 1 || o_.prefill_chunk <= 1 || !o_.seam_dir.empty()) {
        const float* lg = nullptr;
        std::vector<float> row;
        if (all_logits_host != nullptr) row.resize((size_t) c_.vocab);
        for (int i = 0; i < n; ++i) {
            lg = step(tokens[i], pos0 + i);
            if (on_progress && ((i + 1) == n || ((i + 1) % 64) == 0)) {
                set_dev(output_dev());
                CK(cudaStreamSynchronize(output_stream()));
                if (!on_progress(i + 1, n)) return nullptr;
            }
            if (all_logits_host != nullptr) {
                set_dev(output_dev());
                CK(cudaMemcpyAsync(row.data(), lg, (size_t) c_.vocab * 4, cudaMemcpyDeviceToHost, output_stream()));
                CK(cudaStreamSynchronize(output_stream()));
                all_logits_host->insert(all_logits_host->end(), row.begin(), row.end());
            }
        }
        return lg;
    }

    const Config& c = c_;
    const int E = c.n_embd, NU = c.n_used, NE = c.n_expert, ngpu = (int) gpus_.size();
    const int P = gpus_[0].pf_cap;
    const auto t_pf_start = std::chrono::steady_clock::now();
    std::vector<double> free_before_gib((size_t) ngpu, 0.0);
    for (int gi = 0; gi < ngpu; ++gi) {
        set_dev(gpus_[(size_t) gi].dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) free_before_gib[(size_t) gi] = (double) fb / (double) (1ULL << 30);
    }
    // Expanded K/V tiles of earlier chunks kept for the later ones, in VRAM the plan left free; freed when the prompt
    // ends (every return and exception), so decode and the expert pool never see it.  Planned further down, once the
    // macro-block size and the drafter's own per-prompt buffers are known (keeping room for them).

    // Build 3D M-RoPE position table [3][n] if this prompt has multimodal images (body-diagonal symmetry).
    bool use_mrope = false;
    if (!images_.empty() || rope_delta_ != 0) {
        use_mrope = true;
        std::vector<int> h_mrope((size_t) 3 * (size_t) n, 0);
        int st_idx = pos0 + rope_delta_;
        const int merge_f = vision_ ? vision_->geo().factor() : 32;
        int i = 0;
        while (i < n) {
            const int64_t gpos = (int64_t) pos0 + i;
            const Image* hit = nullptr;
            for (const auto& im : images_) {
                if (im.start == gpos && !im.rows.empty()) {
                    hit = &im;
                    break;
                }
            }
            if (hit != nullptr) {
                const int gh = hit->height / merge_f;
                const int gw = hit->width / merge_f;
                const int ntok = gh * gw;
                const int t_idx = st_idx;
                for (int r = 0; r < gh; ++r) {
                    for (int col = 0; col < gw; ++col) {
                        const int k = r * gw + col;
                        if (i + k < n) {
                            h_mrope[(size_t) (i + k)] = t_idx;
                            h_mrope[(size_t) n + (size_t) (i + k)] = r - (gh - 1) / 2 + t_idx;
                            h_mrope[(size_t) 2 * (size_t) n + (size_t) (i + k)] = col - (gw - 1) / 2 + t_idx;
                        }
                    }
                }
                st_idx = t_idx + 1;
                i += std::max(1, ntok);
            } else {
                h_mrope[(size_t) i] = st_idx;
                h_mrope[(size_t) n + (size_t) i] = st_idx;
                h_mrope[(size_t) 2 * (size_t) n + (size_t) i] = st_idx;
                ++st_idx;
                ++i;
            }
        }
        rope_delta_ = st_idx - (pos0 + n);
        for (int gi = 0; gi < ngpu; ++gi) {
            Gpu& gp = gpus_[(size_t) gi];
            set_dev(gp.dev);
            if (gp.mrope_cap < n) {
                if (gp.d_mrope_pos != nullptr) CK(cudaFree(gp.d_mrope_pos));
                CK(cudaMalloc(&gp.d_mrope_pos, (size_t) 3 * (size_t) n * sizeof(int)));
                gp.mrope_cap = n;
            }
            CK(cudaMemcpyAsync(gp.d_mrope_pos, h_mrope.data(), (size_t) 3 * (size_t) n * sizeof(int),
                               cudaMemcpyHostToDevice, gp.s));
        }
    }

    bool any_offloaded = false;
    for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
        if (layers_[(size_t) il].n_res < NE && layers_[(size_t) il].host_blobs != nullptr) {
            any_offloaded = true;
            break;
        }
    }

    // Use stage pipelining across GPUs when ngpu >= 2 and we have >= 2 blocks (no all_logits_host sync)
    // Choose optimal macro-block size:
    // - 1 GPU: maximize B up to 16384 to minimize repeated PCIe cold expert loads.
    // - 2+ GPUs: on n >= 8192, prefer B such that n / B >= 2*ngpu (e.g. B=8192 for 32K -> 4 pipelined stages = 80%
    //   parallel overlap; B=4096 for 8K -> 2 stages = 67% overlap; B=16384 for >=64K -> 90%+ overlap!).
    const bool want_pipe_buf = (ngpu >= 2 && all_logits_host == nullptr && !o_.ep_prefill);
    auto macro_bytes_for = [&](int B, bool with_pipe) -> size_t {
        const size_t x_cnt = with_pipe ? 4u : 3u;
        return align256((size_t) B * E * sizeof(float)) * x_cnt +
               align256((size_t) B * NU * sizeof(int)) * 3 +
               align256((size_t) B * NU * sizeof(float)) + 2048;
    };

    int B_max = P;
    size_t borrow_bytes = 0;
    bool has_pipe_x = false;
    std::vector<bool> layer_borrowed((size_t) c.n_layers, false);
    if (!o_.repeatable && !o_.lane_parity && (any_offloaded || ngpu >= 2) && n > P && prefill_block_ > P) {
        int want_cap = std::min(std::min(prefill_block_, gpus_[0].h_pf_cap), ((n + P - 1) / P) * P);
        if (ngpu >= 2 && !o_.ep_prefill && all_logits_host == nullptr) {
            // Keep at least 2 blocks per stage-pipeline depth so multi-GPU stages overlap cleanly
            const int pipe_cap = std::max(P, ((n / std::max(2, ngpu) + P - 1) / P) * P);
            if (n > P * 2) want_cap = std::min(want_cap, pipe_cap);
        }
        int top_cand = P;
        while (top_cand <= want_cap / 2) top_cand *= 2;
        for (int cand = top_cand; cand > P; cand >>= 1) {
            const bool need_pipe = want_pipe_buf && (n > cand);
            const size_t need = macro_bytes_for(cand, need_pipe);
            bool fits = true;
            for (int gi = 0; gi < ngpu; ++gi) {
                const Gpu& gp = gpus_[(size_t) gi];
                // (--pf-scratch-borrow: the scratch loan sits above the macro block's buffers - pf_lend_bytes, else 0)
                if (gp.vram_pool == nullptr || need * 4 > gp.vram_pool_bytes ||
                    need + gp.pf_lend_bytes > gp.vram_pool_bytes) {
                    fits = false;
                    break;
                }
                const size_t cut = gp.vram_pool_bytes - need - gp.pf_lend_bytes;
                for (int il = std::max(gp.l0, c.n_dense_lead); il < gp.l1; ++il) {
                    const Layer& l = layers_[(size_t) il];
                    if (l.n_res > 0 && l.vram_pool_off + (size_t) l.n_res * l.blob > cut &&
                        ((l.host_blobs == nullptr && !l.ssd_backed) || l.sparse)) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) break;
            }
            if (fits) {
                B_max = cand;
                borrow_bytes = need;
                has_pipe_x = need_pipe;
                break;
            }
        }
    }

    // --pf-scratch-borrow: the prompt's large buffers lent from the pool's very end (below them the macro block's, if
    // it borrows too); the layers whose residents reach into either are borrowed for the prompt and come back with
    // the macro block's restore below - after the drafter's catch-up, which still uses the loan
    bool lend_any = false;
    for (const auto& gp : gpus_)
        if (gp.pf_lend_bytes > 0) lend_any = true;
    if (lend_any && vlent_) {   // (a picture's loan of the same tail first goes back: one loan at a time)
        std::string verr;
        std::fprintf(stderr, "ling vram: --pf-scratch-borrow: VRECLAIM before the prompt (the picture's loan was open)\n");
        if (!vreclaim(verr)) throw std::runtime_error("prefill: vreclaim before the scratch loan failed: " + verr);
    }
    std::vector<size_t> tail_cut((size_t) ngpu, 0);
    // (an exception between the first borrowed byte and the restore - the macro block's borrow as well as the scratch
    //  loan: the borrowed layers' residents back as they were and the loan closed; without it the tail's slots would
    //  keep the prompt's bytes under their experts' names and the decode would compute with them)
    struct PfLendEnd {
        Model* m;
        const std::vector<bool>* borrowed;
        bool armed;
        ~PfLendEnd() noexcept {
            if (!armed) return;
            try {   // (runs while an exception unwinds: nothing may leave it)
                m->mtp_stage_release();
                m->restore_borrowed_plain(*borrowed);
            } catch (...) {
                std::fprintf(stderr, "ling prefill: the borrowed layers' restore after an exception failed too\n");
            }
            for (auto& gp : m->gpus_) {
                if (!gp.pf_lent) continue;
                m->pf_scratch_point(gp, nullptr);
                gp.pf_lent = false;
            }
        }
    } pf_lend_end{this, &layer_borrowed, vram_plan::loan_open(borrow_bytes, lend_any)};
    if (borrow_bytes > 0 || lend_any) {
        for (int gi = 0; gi < ngpu; ++gi) {
            Gpu& gp = gpus_[(size_t) gi];
            if (borrow_bytes == 0 && gp.pf_lend_bytes == 0) continue;
            const vram_plan::Tail t = vram_plan::tail(gp.vram_pool_bytes, borrow_bytes, gp.pf_lend_bytes);
            if (!t.ok || gp.vram_pool == nullptr) throw std::logic_error("prefill: the pool's tail cannot hold the loan");
            tail_cut[(size_t) gi] = t.cut;
            for (int il = std::max(gp.l0, c.n_dense_lead); il < gp.l1; ++il) {
                const Layer& l = layers_[(size_t) il];
                if (l.n_res > 0 && l.vram_pool_off + (size_t) l.n_res * l.blob > t.cut) {
                    layer_borrowed[(size_t) il] = true;
                    if (gp.pf_lend_bytes > 0 && ((l.host_blobs == nullptr && !l.ssd_backed) || l.sparse))
                        throw std::logic_error("prefill: --pf-scratch-borrow reaches layer " + std::to_string(il) +
                                               ", whose VRAM experts have no copy to come back from");
                }
            }
            if (gp.pf_lend_bytes > 0) {
                set_dev(gp.dev);
                CK(cudaDeviceSynchronize());   // (no decode copy or kernel may still touch the tail's slots)
                pf_scratch_point(gp, gp.vram_pool + t.lend_off);
                gp.pf_lent = true;
            }
        }
    }

    std::vector<MacroBufs> mbufs((size_t) ngpu);
    if (borrow_bytes > 0) {
        for (int gi = 0; gi < ngpu; ++gi) {
            Gpu& gp = gpus_[(size_t) gi];
            const size_t cut = tail_cut[(size_t) gi];
            uint8_t* p = gp.vram_pool + cut;
            auto take = [&](size_t bytes) -> uint8_t* {
                uint8_t* r = p;
                p += align256(bytes);
                return r;
            };
            mbufs[(size_t) gi].x = (float*) take((size_t) B_max * E * sizeof(float));
            mbufs[(size_t) gi].pipe_x = has_pipe_x ? (float*) take((size_t) B_max * E * sizeof(float)) : nullptr;
            mbufs[(size_t) gi].cur = (float*) take((size_t) B_max * E * sizeof(float));
            mbufs[(size_t) gi].moe = (float*) take((size_t) B_max * E * sizeof(float));
            mbufs[(size_t) gi].ids = (int*) take((size_t) B_max * NU * sizeof(int));
            mbufs[(size_t) gi].w = (float*) take((size_t) B_max * NU * sizeof(float));
            mbufs[(size_t) gi].tok = (int*) take((size_t) B_max * NU * sizeof(int));
            mbufs[(size_t) gi].row_of = (int*) take((size_t) B_max * NU * sizeof(int));
        }
    } else {
        const bool can_resident_pipe = (want_pipe_buf && !o_.repeatable && !o_.lane_parity && n > P &&
                                        gpus_[0].pf_pipe_x != nullptr);
        if (can_resident_pipe) has_pipe_x = true;
        for (int gi = 0; gi < ngpu; ++gi) {
            Gpu& gp = gpus_[(size_t) gi];
            mbufs[(size_t) gi] = {gp.pf_x, gp.pf_cur, gp.pf_moe, gp.pf_w,
                                  can_resident_pipe ? gp.pf_pipe_x : nullptr,
                                  gp.pf_ids, gp.pf_tok, gp.pf_row_of};
        }
    }

    // The macro blocks and attention chunks. Without cuts: blocks of B_max, chunks of P (a plain call). With cuts
    // (--onepass-cuts): each segment between two cuts chunked from its own start, as the cut-by-cut calls did, so KDA
    // and MLA see the same chunk boundaries; blocks packed from whole chunks (ling_cuts.hpp).
    std::vector<int> cut_rel;
    if (cut_caps != nullptr)
        for (const auto& cc : *cut_caps) cut_rel.push_back(cc.rel);
    const cuts::Plan lay = cut_rel.empty() ? cuts::plain(n, P, B_max) : cuts::plan(n, cut_rel, P, B_max);
    if (!lay.ok || lay.blocks.empty()) throw std::logic_error("prefill: no chunk plan");
    // chunk index -> capture to fill after it (-1: none); KDA layer -> its index among the KDA layers
    std::vector<int> chunk_cap(lay.chunks.size(), -1);
    std::vector<int> kda_idx((size_t) c.n_layers, -1);
    const size_t cap_st_elems = (size_t) c.n_head * (size_t) c.kda_head * (size_t) c.kda_head;
    const size_t cap_cs_elems = (size_t) 3 * (size_t) c.d_inner() * (size_t) (c.d_conv - 1);
    if (cut_caps != nullptr && !cut_caps->empty()) {
        int nk = 0;
        for (int il = 0; il < c.n_layers; ++il)
            if (layers_[(size_t) il].kda) kda_idx[(size_t) il] = nk++;
        for (auto& cc : *cut_caps) {
            cc.taken = false;
            cc.rope_delta = rope_delta_;
            cc.states.clear();
            cc.convs.clear();
        }
        for (size_t k = 0; k < lay.cuts.size(); ++k) {
            for (size_t ci = 0; ci < cut_caps->size(); ++ci) {
                CutCapture& cc = (*cut_caps)[ci];
                if (cc.rel != lay.cuts[k]) continue;
                if (cc.want && nk > 0) {
                    cc.states.assign((size_t) nk, std::vector<float>(cap_st_elems));
                    cc.convs.assign((size_t) nk, std::vector<float>(cap_cs_elems));
                    chunk_cap[(size_t) lay.cut_chunk[k]] = (int) ci;
                }
                break;   // (a repeated position is one cut; its later entries stay empty and are never taken)
            }
        }
    }
    // After the chunk that ends at a cut: this KDA layer's state as it stands there (a pageable copy on the layer's
    // stream: it returns once the copy is done, so the next chunk cannot overwrite it first)
    auto capture_kda = [&](Gpu& gp, const Layer& l, int il, int ci) {
        const int k = chunk_cap[(size_t) ci];
        if (k < 0) return;
        CutCapture& cc = (*cut_caps)[(size_t) k];
        const int ki = kda_idx[(size_t) il];
        CK(cudaMemcpyAsync(cc.states[(size_t) ki].data(), l.state, cap_st_elems * sizeof(float), cudaMemcpyDeviceToHost,
                           gp.s));
        CK(cudaMemcpyAsync(cc.convs[(size_t) ki].data(), l.conv_state, cap_cs_elems * sizeof(float),
                           cudaMemcpyDeviceToHost, gp.s));
    };

    const int n_blocks = (int) lay.blocks.size();
    const bool use_stage_pipe = (ngpu >= 2 && n_blocks >= 2 && has_pipe_x && all_logits_host == nullptr && !o_.ep_prefill);

    // The drafter's prompt catch-up (blk.42's latent cache over the prompt): a macro block hands its token pairs
    // (pfmem::pair_span) straight from the device buffer the trunk computed its hidden states in, so a prompt's
    // hidden states never go through the host.  The multi-GPU stage pipeline is the exception - each stage runs in a
    // thread of its own and the embedding matrix lives on GPU 0 only - there the segment's normalized hidden states
    // are still mirrored on the host and the catch-up runs at its end (mtp_prefill_prompt).
    // Both are freed with the prompt, on every return and exception (prompt_bufs).  LING_MTP_PF_HOST=1 keeps the old
    // host mirror in place (an A/B on the card: same prompt, both paths, the same draft acceptance and text).
    static const bool mtp_host_mirror_forced = [] {
        const char* e = std::getenv("LING_MTP_PF_HOST");
        return e != nullptr && e[0] == '1';
    }();
    const bool mtp_stage_wanted = mtp_loaded_ && !use_stage_pipe && !mtp_host_mirror_forced;
    bool mtp_inline = false;
    struct PromptBufs {
        Model* m;
        bool stage = false, host = false;
        ~PromptBufs() {
            if (stage) m->mtp_stage_release();
            if (host) {
                m->mtp_pf_h_host_.clear();
                m->mtp_pf_h_host_.shrink_to_fit();
            }
        }
    } prompt_bufs{this, false, false};
    struct KvReuseEnd {
        Model* m;
        ~KvReuseEnd() { m->kv_reuse_release(); }
    } kv_reuse_end{this};
    // --pf-prestream / --pf-hybrid: the pool (from what the K/V tile store's plan left) and the prompt's counts
    struct PfStreamEnd {
        Model* m;
        ~PfStreamEnd() {
            m->pf_pool_release();
            m->pf_borrowed_ = nullptr;
            const PfStreamStats& st = m->pfs_;
            if (st.pre_issued > 0 || st.hyb_layers > 0)
                std::fprintf(stderr,
                             "ling pf-stream: %llu experts streamed ahead, %llu of them staged from the pool, %llu over "
                             "PCIe at the sets; hybrid %llu layers, %llu experts / %llu rows on the lane in %.3f s "
                             "(model %.3f s, scale %.2f)\n",
                             (unsigned long long) st.pre_issued, (unsigned long long) st.pre_used,
                             (unsigned long long) st.stage_host, st.hyb_layers, st.hyb_experts, st.hyb_rows,
                             st.hyb_lane_s, st.hyb_model_s, m->pfh_cal_.scale);
        }
    } pf_stream_end{this};
    pf_borrowed_ = &layer_borrowed;
    kv_reuse_begin(pos0, n, mtp_stage_wanted);   // (first: at long prompts its tiles are worth more than the pool)
    pf_pool_begin(n);
    if (mtp_stage_wanted) {
        mtp_stage_alloc(gpus_.back(), P);
        prompt_bufs.stage = mtp_stage_.active();
        mtp_inline = mtp_stage_.active();
    }
    if (mtp_loaded_ && !mtp_inline) {
        mtp_pf_h_host_.assign((size_t) n * (size_t) E, 0.0f);
        mtp_pf_pos0_ = pos0;
        prompt_bufs.host = true;
    }

    auto run_gpu_stage = [&](int gi, int blk, bool is_last, float* x_buf) {
        Gpu& gp = gpus_[(size_t) gi];
        const cuts::Block& bl = lay.blocks[(size_t) blk];
        const int off = bl.off, B = bl.len;
        std::vector<MacroBufs> local_mb = mbufs;
        local_mb[(size_t) gi].x = x_buf;
        const int cp0 = pos0 + off;
        set_dev(gp.dev);
        // part H: one trace macro block (single GPU: this lambda runs on the calling thread, one block after the other)
        if (gi == 0 && prof::gtr().on() && ngpu == 1) {
            const size_t M = (size_t) moe_rec_layers();
            const size_t NU = (size_t) c.n_used;
            const size_t need = (size_t) B * M * NU;
            if (pf_tr_ids_.size() < need) pf_tr_ids_.assign(need, 0xffffu);
            if (pf_tr_mask_.size() < (size_t) B * M) pf_tr_mask_.assign((size_t) B * M, 0);
            if (pf_tr_pos_.size() < (size_t) B) pf_tr_pos_.assign((size_t) B, 0);
            std::fill(pf_tr_ids_.begin(), pf_tr_ids_.begin() + (ptrdiff_t) need, 0xffffu);
            std::fill(pf_tr_mask_.begin(), pf_tr_mask_.begin() + (ptrdiff_t) ((size_t) B * M), 0);
            for (int t = 0; t < B; ++t) pf_tr_pos_[(size_t) t] = (uint32_t) (cp0 + t);
            pf_tr_open_ = true;
        }
        if (gi == 0) {
            for (int t0 = 0; t0 < B; t0 += P) {
                const int T = std::min(P, B - t0);
                CK(cudaMemcpyAsync(gp.pf_tok_ids, tokens + off + t0, (size_t) T * sizeof(int),
                                   cudaMemcpyHostToDevice, gp.s));
                if (!k::emb_rows(emb_.p, emb_.type, emb_.k, gp.pf_tok_ids, T, x_buf + (size_t) t0 * E, gp.s))
                    throw std::runtime_error("prefill: emb_rows failed");
            }
            if (!images_.empty()) {
                for (const auto& im : images_) {
                    const int64_t ntok = (int64_t) (im.rows.size() / (size_t) E);
                    const int64_t a0 = std::max<int64_t>(im.start, (int64_t) cp0);
                    const int64_t a1 = std::min<int64_t>(im.start + ntok, (int64_t) (cp0 + B));
                    if (a1 > a0) {
                        const int64_t dst_off = a0 - (int64_t) cp0;
                        const int64_t src_off = a0 - im.start;
                        CK(cudaMemcpyAsync(x_buf + (size_t) dst_off * E, im.rows.data() + (size_t) src_off * E,
                                           (size_t) (a1 - a0) * (size_t) E * sizeof(float), cudaMemcpyHostToDevice,
                                           gp.s));
                    }
                }
            }
        }
        // (--pf-prestream: the prompt's first block streams its first MoE layer ahead too, under the attention
        //  before it; later blocks get it from the last layer of the block before)
        if (blk == 0) pf_prestream_next(gi, std::max(gp.l0, c.n_dense_lead) - 1, B, false);
        for (int il = gp.l0; il < gp.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            set_dev(gp.dev);
            for (int ci = bl.c0; ci < bl.c1; ++ci) {
                const int t0 = lay.chunks[(size_t) ci].off - off;
                const int T = lay.chunks[(size_t) ci].len;
                float* x_t = x_buf + (size_t) t0 * E;
                hy::rmsnorm(x_t, (size_t) E, T, E, l.attn_norm, c.eps, gp.pf_cur, (size_t) E, gp.s);
                if (l.kda) {
                    {
                        LING_PROF_SCOPE(PfAttnKda);
                        kda_prefill(gp, l, T, x_t);
                    }
                    capture_kda(gp, l, il, ci);
                } else {
                    LING_PROF_SCOPE(PfAttnMla);
                    mla_prefill(gp, l, T, cp0 + t0, x_t, use_mrope ? (gp.d_mrope_pos + (cp0 - pos0) + t0) : nullptr,
                                use_mrope ? n : 0);
                }
            }
            if (il < c.n_dense_lead) {
                for (int ci = bl.c0; ci < bl.c1; ++ci) {
                    const int t0 = lay.chunks[(size_t) ci].off - off;
                    const int T = lay.chunks[(size_t) ci].len;
                    float* x_t = x_buf + (size_t) t0 * E;
                    hy::rmsnorm(x_t, (size_t) E, T, E, l.ffn_norm, c.eps, gp.pf_cur, (size_t) E, gp.s);
                    ffn_dense_prefill(gp, l, il, T, x_t);
                }
            } else {
                ffn_moe_prefill_macro(gi, l, il, B, is_last, layer_borrowed[(size_t) il], local_mb);
            }
        }
        if (gi == ngpu - 1 && mtp_inline) {
            // the block's own token pairs, straight from the hidden states in x_buf (no host round trip)
            set_dev(gp.dev);
            mtp_stage_block(gp, x_buf, tokens, pos0, n, cp0, B);
        } else if (gi == ngpu - 1 && mtp_loaded_ && mtp_pf_h_host_.size() >= (size_t) (off + B) * (size_t) E) {
            set_dev(gp.dev);
            for (int t0 = 0; t0 < B; t0 += P) {
                const int T = std::min(P, B - t0);
                hy::rmsnorm(x_buf + (size_t) t0 * E, (size_t) E, T, E, out_norm_, c.eps, gp.pf_cur, (size_t) E, gp.s);
                CK(cudaMemcpyAsync(mtp_pf_h_host_.data() + (size_t) (off + t0) * E, gp.pf_cur,
                                   (size_t) T * (size_t) E * sizeof(float), cudaMemcpyDeviceToHost, gp.s));
            }
            CK(cudaStreamSynchronize(gp.s));
        }
        if (gi == ngpu - 1 && is_last && all_logits_host == nullptr) {
            set_dev(gp.dev);
            if (mtp_loaded_) {
                const int k_save = std::min(B, MtpWeights::kRing);
                const int s0 = B - k_save;
                hy::rmsnorm(x_buf + (size_t) s0 * E, (size_t) E, k_save, E, out_norm_, c.eps, local_mb[(size_t) gi].cur,
                            (size_t) E, gp.s);
                k::store_hring(local_mb[(size_t) gi].cur, k_save, E, mtp_.hring, MtpWeights::kRing, cp0 + s0, gp.s);
            }
            hy::rmsnorm(x_buf + (size_t) (B - 1) * E, (size_t) E, 1, E, out_norm_, c.eps, gp.hn, (size_t) E, gp.s,
                        {gp.xq, gp.xd});
            iq::MvJob j{out_w_.p, out_w_.ld, out_w_.type, E, c.vocab, 1, gp.xq, gp.xd, gp.logits, (size_t) c.vocab,
                        nullptr, 1.0f};
            if (!iq::mv(&j, 1, gp.s)) throw std::runtime_error("prefill: output failed");
        }
        // part H: the block's trace rows are complete once its last layer has staged its routing
        if (gi == ngpu - 1 && pf_tr_open_) pf_tr_flush(B);
    };

    if (use_stage_pipe) {
        // Multi-GPU macro-block stage pipeline: 1 worker thread per GPU stage, ping-pong [0/1] x buffers.
        // Stage gi produces block m into slot (m & 1), transfers it into stage gi+1's slot (m & 1), and signals
        // stage gi+1 while immediately starting block m+1 into slot ((m+1) & 1)!
        struct Link {
            std::mutex mu;
            std::condition_variable cv;
            int ready[2] = {-1, -1};      // block index ready for consumer in slot s
            int consumed[2] = {-1, -1};   // last block index consumer finished reading from slot s
        };
        std::vector<Link> links((size_t) (ngpu - 1));
        std::exception_ptr err_ptr;
        std::mutex err_mu;
        std::atomic<bool> pipe_abort{false};
        auto wake_all = [&] {
            pipe_abort.store(true, std::memory_order_release);
            for (auto& lnk : links) {
                std::lock_guard<std::mutex> lk(lnk.mu);
                lnk.cv.notify_all();
            }
        };
        auto check_stop = [&]() -> bool {
            if (pipe_abort.load(std::memory_order_acquire) ||
                (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed))) {
                wake_all();
                return true;
            }
            return false;
        };

        auto stage_worker = [&](int gi) {
            try {
                Gpu& gp = gpus_[(size_t) gi];
                (void) sys::pin_thread_to_numa_node(cpu_topo_, gp.numa_node);
                float* x_slots[2] = {mbufs[(size_t) gi].x, mbufs[(size_t) gi].pipe_x};
                for (int blk = 0; blk < n_blocks; ++blk) {
                    if (check_stop()) break;
                    const int slot = blk & 1;
                    const int off = lay.blocks[(size_t) blk].off;
                    const int B = lay.blocks[(size_t) blk].len;
                    const bool is_last = (blk + 1 == n_blocks);

                    if (gi > 0) {
                        Link& in_link = links[(size_t) (gi - 1)];
                        {
                            std::unique_lock<std::mutex> lk(in_link.mu);
                            while (!(in_link.ready[slot] == blk || pipe_abort.load(std::memory_order_acquire) ||
                                     (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)))) {
                                in_link.cv.wait_for(lk, std::chrono::milliseconds(15));
                            }
                        }
                        if (check_stop()) break;
                    }

                    run_gpu_stage(gi, blk, is_last, x_slots[slot]);
                    if (check_stop()) break;
                    if (gi == ngpu - 1 && on_progress) {
                        set_dev(gpus_.back().dev);
                        CK(cudaStreamSynchronize(gpus_.back().s));
                        if (!on_progress(off + B, n)) {
                            wake_all();
                            break;
                        }
                    }

                    if (gi + 1 < ngpu) {
                        // Wait until next stage finished using x_slots_next[slot] from blk - 2
                        Link& out_link = links[(size_t) gi];
                        if (blk >= 2) {
                            {
                                std::unique_lock<std::mutex> lk(out_link.mu);
                                while (!(out_link.consumed[slot] >= blk - 2 || pipe_abort.load(std::memory_order_acquire) ||
                                         (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)))) {
                                    out_link.cv.wait_for(lk, std::chrono::milliseconds(15));
                                }
                            }
                            if (check_stop()) break;
                        }
                        Gpu& gn = gpus_[(size_t) (gi + 1)];
                        float* dst_p = (slot == 0) ? mbufs[(size_t) (gi + 1)].x : mbufs[(size_t) (gi + 1)].pipe_x;
                        const size_t bytes = (size_t) B * E * sizeof(float);
                        set_dev(gp.dev);
                        CK(cudaStreamSynchronize(gp.s));
                        if (p2p_mat_[(size_t) gi][(size_t) (gi + 1)]) {
                            CK(cudaMemcpyPeerAsync(dst_p, gn.dev, x_slots[slot], gp.dev, bytes, gp.s));
                            CK(cudaStreamSynchronize(gp.s));
                        } else {
                            const size_t chunk = (size_t) std::max(1, gp.pf_cap) * (size_t) E * sizeof(float);
                            const uint8_t* sp = (const uint8_t*) x_slots[slot];
                            uint8_t* dp = (uint8_t*) dst_p;
                            for (size_t bo = 0; bo < bytes; bo += chunk) {
                                const size_t nb = std::min(chunk, bytes - bo);
                                set_dev(gp.dev);
                                CK(cudaMemcpyAsync(gp.h_xfer, sp + bo, nb, cudaMemcpyDeviceToHost, gp.s));
                                CK(cudaStreamSynchronize(gp.s));
                                set_dev(gn.dev);
                                CK(cudaMemcpyAsync(dp + bo, gp.h_xfer, nb, cudaMemcpyHostToDevice, gn.s_copy));
                                CK(cudaStreamSynchronize(gn.s_copy));
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(out_link.mu);
                            out_link.ready[slot] = blk;
                        }
                        out_link.cv.notify_all();
                    }

                    if (gi > 0) {
                        if (gi + 1 == ngpu) {
                            set_dev(gp.dev);
                            CK(cudaStreamSynchronize(gp.s));
                        }
                        Link& in_link = links[(size_t) (gi - 1)];
                        {
                            std::lock_guard<std::mutex> lk(in_link.mu);
                            in_link.consumed[slot] = blk;
                        }
                        in_link.cv.notify_all();
                    }
                }
                set_dev(gp.dev);
                CK(cudaStreamSynchronize(gp.s));
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err_ptr) err_ptr = std::current_exception();
                wake_all();
            }
        };

        std::vector<std::thread> threads;
        threads.reserve((size_t) ngpu);
        for (int gi = 0; gi < ngpu; ++gi) threads.emplace_back(stage_worker, gi);
        for (auto& th : threads) th.join();
        if (err_ptr) std::rethrow_exception(err_ptr);
    } else {
        std::vector<float> row_tmp;
        if (all_logits_host != nullptr) row_tmp.resize((size_t) c_.vocab);

        bool nonpipe_abort = false;
        for (int blk = 0; blk < n_blocks && !nonpipe_abort; ++blk) {
            const int off = lay.blocks[(size_t) blk].off;
            const int B = lay.blocks[(size_t) blk].len;
            const bool is_last = (blk + 1 == n_blocks);
            for (int gi = 0; gi < ngpu; ++gi) {
                if (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)) {
                    nonpipe_abort = true;
                    break;
                }
                if (gi > 0) {
                    transfer_buf(gi - 1, gi, mbufs[(size_t) (gi - 1)].x, mbufs[(size_t) gi].x, (size_t) B * E);
                }
                run_gpu_stage(gi, blk, is_last, mbufs[(size_t) gi].x);
                if (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)) {
                    nonpipe_abort = true;
                    break;
                }
                if (gi == ngpu - 1 && on_progress) {
                    set_dev(gpus_.back().dev);
                    CK(cudaStreamSynchronize(gpus_.back().s));
                    if (!on_progress(off + B, n)) {
                        nonpipe_abort = true;
                        break;
                    }
                }
                if (gi == ngpu - 1 && all_logits_host != nullptr) {
                    Gpu& gp = gpus_[(size_t) gi];
                    set_dev(gp.dev);
                    for (int t = 0; t < B; ++t) {
                        hy::rmsnorm(mbufs[(size_t) gi].x + (size_t) t * E, (size_t) E, 1, E, out_norm_, c.eps, gp.hn,
                                    (size_t) E, gp.s, {gp.xq, gp.xd});
                        iq::MvJob j{out_w_.p, out_w_.ld, out_w_.type, E, c.vocab, 1, gp.xq, gp.xd, gp.logits,
                                    (size_t) c.vocab, nullptr, 1.0f};
                        if (!iq::mv(&j, 1, gp.s)) throw std::runtime_error("prefill: output failed");
                        CK(cudaMemcpyAsync(row_tmp.data(), gp.logits, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                           gp.s));
                        CK(cudaStreamSynchronize(gp.s));
                        all_logits_host->insert(all_logits_host->end(), row_tmp.begin(), row_tmp.end());
                    }
                }
            }
        }
        for (auto& gp : gpus_) {
            set_dev(gp.dev);
            CK(cudaStreamSynchronize(gp.s));
        }
    }

    // Drop the prompt tile store (and the prestream pool) before restoring the borrowed expert layers.
    kv_reuse_release();
    pf_pool_release();

    // --pf-scratch-borrow: the drafter's host-mirror catch-up still runs in the loan (pf_x / pf_cur / pf_x16 / pf_tmp
    // and its own tiles) - so it comes first here, and the loan's layers are restored after it
    bool mtp_caught_up = false, stopped_early = false;
    if (lend_any) {
        stopped_early = stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed);
        if (!stopped_early && mtp_loaded_) {
            if ((int) mtp_tokens_.size() < pos0 + n) mtp_tokens_.resize((size_t) (pos0 + n), 0);
            for (int i = 0; i < n; ++i) mtp_tokens_[(size_t) (pos0 + i)] = tokens[i];
            if (mtp_inline) mtp_done_ = pos0 + n - 1;
            else mtp_prefill_prompt(tokens, n, pos0);
            mtp_caught_up = true;
        }
        mtp_stage_release();   // (its lent stage: forgotten, the tail goes back to the experts)
        for (auto& gp : gpus_) {
            set_dev(gp.dev);
            CK(cudaDeviceSynchronize());
        }
    }

    // Restore the 1-2 borrowed tail layers (warming them directly from pf_counts if cache_warm is enabled)
    if (borrow_bytes > 0 || lend_any) {
        const auto t_r0 = std::chrono::steady_clock::now();
        std::vector<std::vector<uint8_t>> ssd_keep;   // (SSD-tier blobs on their way to the card)
        for (int il = c.n_dense_lead; il < c.n_layers; ++il) {
            if (!layer_borrowed[(size_t) il]) continue;
            Layer& l = layers_[(size_t) il];
            if (l.n_res <= 0 || (l.host_blobs == nullptr && !l.ssd_backed)) continue;
            Gpu& gp = gpus_[(size_t) l.dev_idx];
            set_dev(gp.dev);
            // (the slot tables as the card holds them: a GPU-fetch layer's decode promotes on the device - fl.slot and
            //  fl.owner can be ahead of h_slot / h_owner, as warm_vram_cache reads them back too)
            if ((int) l.h_slot.size() != NE) l.h_slot.assign((size_t) NE, -1);
            if ((int) l.h_owner.size() != l.n_res) l.h_owner.assign((size_t) l.n_res, -1);
            CK(cudaMemcpyAsync(l.h_slot.data(), l.fl.slot, (size_t) NE * sizeof(int), cudaMemcpyDeviceToHost,
                               gp.s_copy));
            CK(cudaMemcpyAsync(l.h_owner.data(), l.fl.owner, (size_t) l.n_res * sizeof(int), cudaMemcpyDeviceToHost,
                               gp.s_copy));
            CK(cudaStreamSynchronize(gp.s_copy));

            uint32_t max_c = 0;
            for (uint32_t v : l.pf_counts) max_c = std::max(max_c, v);
            std::vector<int> pick;
            pick.reserve((size_t) l.n_res);
            // (--warm-min-tokens: a short call puts the residents back as they were and keeps its counts)
            const bool warm_skip = o_.cache_warm && max_c > 0 && !cpol::warm_due(pf_call_tokens_, o_.cpol);
            const float blend = o_.cpol.warm_blend;
            const bool warm_now = o_.cache_warm && max_c > 0 && !warm_skip;
            if (warm_now) {
                if (blend < 1.0f) {
                    if ((int) l.h_score.size() != NE) l.h_score.assign((size_t) NE, 0.0f);
                    if (l.score_dev) {
                        CK(cudaMemcpyAsync(l.h_score.data(), l.fl.score, (size_t) NE * sizeof(float),
                                           cudaMemcpyDeviceToHost, gp.s_copy));
                        CK(cudaStreamSynchronize(gp.s_copy));
                    }
                }
                std::vector<int> order;
                cpol::warm_order(l.pf_counts.data(), l.h_slot.data(), blend < 1.0f ? l.h_score.data() : nullptr, NE,
                                 blend, order);
                for (int i = 0; i < l.n_res; ++i) pick.push_back(order[(size_t) i]);
                l.h_slot.assign((size_t) NE, -1);
                l.h_owner.assign((size_t) l.n_res, -1);
                for (int sl = 0; sl < l.n_res; ++sl) {
                    const int e = pick[(size_t) sl];
                    l.h_slot[(size_t) e] = sl;
                    l.h_owner[(size_t) sl] = e;
                }
            }
            // (no warm: the residents and their slots stay as they were - only the slots the loan overwrote, from the
            //  cut on, get their owners' bytes back, as vreclaim does; a warm re-plans the layer, so all of it)
            const int sl_first =
                warm_now ? 0 : (int) vram_plan::first_lent_slot(l.vram_pool_off, l.blob, tail_cut[(size_t) l.dev_idx]);
            for (int sl = sl_first; sl < l.n_res; ++sl) {
                const int e = l.h_owner[(size_t) sl];
                if (e < 0 || e >= NE) continue;
                if (l.host_blobs != nullptr) {
                    CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) e * l.blob, l.blob,
                                       cudaMemcpyHostToDevice, gp.s_copy));
                } else {
                    // (SSD tier: read into a buffer kept until the copies' sync below - no sync per slot)
                    ssd_keep.emplace_back(l.blob);
                    if (read_expert_blob(l, e, ssd_keep.back().data())) {
                        CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, ssd_keep.back().data(), l.blob,
                                           cudaMemcpyHostToDevice, gp.s_copy));
                    }
                }
            }
            if (warm_now && blend < 1.0f) {
                cpol::warm_scores_norm(l.pf_counts.data(), max_c, NE, blend, l.h_score);
            } else if (warm_skip) {
                // (the scores stay; a GPU-fetch layer's live ones are on the card and go back unchanged)
                if ((int) l.h_score.size() != NE) l.h_score.assign((size_t) NE, 0.0f);
                if (l.score_dev) {
                    CK(cudaMemcpyAsync(l.h_score.data(), l.fl.score, (size_t) NE * sizeof(float),
                                       cudaMemcpyDeviceToHost, gp.s_copy));
                    CK(cudaStreamSynchronize(gp.s_copy));
                }
            } else {
                l.h_score.assign((size_t) NE, 0.0f);
                if (max_c > 0) {
                    const float norm = 4.0f / (float) max_c;
                    for (int e = 0; e < NE; ++e) l.h_score[(size_t) e] = (float) l.pf_counts[(size_t) e] * norm;
                }
            }
            CK(cudaMemcpyAsync(l.fl.slot, l.h_slot.data(), (size_t) NE * sizeof(int), cudaMemcpyHostToDevice,
                               gp.s_copy));
            CK(cudaMemcpyAsync(l.fl.owner, l.h_owner.data(), (size_t) l.n_res * sizeof(int), cudaMemcpyHostToDevice,
                               gp.s_copy));
            CK(cudaMemcpyAsync(l.fl.score, l.h_score.data(), (size_t) NE * sizeof(float), cudaMemcpyHostToDevice,
                               gp.s_copy));
            if (!warm_skip) std::fill(l.pf_counts.begin(), l.pf_counts.end(), 0);
        }
        for (auto& gp : gpus_) {
            set_dev(gp.dev);
            CK(cudaStreamSynchronize(gp.s_copy));
        }
        last_warm_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
    }
    if (lend_any) {   // (the loan is closed: no prompt buffer points anywhere until the next prompt)
        for (auto& gp : gpus_) {
            if (!gp.pf_lent) continue;
            pf_scratch_point(gp, nullptr);
            gp.pf_lent = false;
        }
    }
    pf_lend_end.armed = false;   // (restored: the macro block's borrow and the scratch loan alike)
    if (lend_any ? stopped_early : (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed))) {
        return nullptr;
    }
    check_route_and_fault("prefill");
    if (cut_caps != nullptr)
        for (auto& cc : *cut_caps) cc.taken = cc.want && !cc.states.empty();
    if (mtp_loaded_ && !mtp_caught_up) {
        if ((int) mtp_tokens_.size() < pos0 + n) mtp_tokens_.resize((size_t) (pos0 + n), 0);
        for (int i = 0; i < n; ++i) mtp_tokens_[(size_t) (pos0 + i)] = tokens[i];
        if (mtp_inline) mtp_done_ = pos0 + n - 1;   // (every pair of the segment went to the drafter's cache)
        else mtp_prefill_prompt(tokens, n, pos0);
    }
    {
        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_start).count();
        std::ostringstream vbefore, vafter;
        vbefore.setf(std::ios::fixed); vbefore.precision(2);
        vafter.setf(std::ios::fixed); vafter.precision(2);
        for (int gi = 0; gi < ngpu; ++gi) {
            set_dev(gpus_[(size_t) gi].dev);
            size_t fb = 0, tb = 0;
            double fa = 0.0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) fa = (double) fb / (double) (1ULL << 30);
            if (gi > 0) { vbefore << ","; vafter << ","; }
            vbefore << free_before_gib[(size_t) gi];
            vafter << fa;
        }
        const double warm_ms = last_warm_s_ * 1000.0;
        const double idle_pct = pf_ms > 0.0 ? std::min(100.0, 100.0 * warm_ms / pf_ms) : 0.0;
        std::fprintf(stderr,
                     "ling prompt: tok=%d pos0=%d B=%d P=%d total=%.1fms (compute=%.1fms warm=%.1fms, %.1f t/s) "
                     "free_vram_before=[%s] free_vram_after=[%s] idle=%.1f%% rss=%.2fGiB mtp=%s\n",
                     n, pos0, B_max, P, pf_ms, std::max(0.0, pf_ms - warm_ms), warm_ms,
                     pf_ms > 0.0 ? 1000.0 * (double) n / pf_ms : 0.0, vbefore.str().c_str(), vafter.str().c_str(), idle_pct,
                     (double) sys::process_rss_bytes() / (double) (1ULL << 30),
                     mtp_loaded_ ? (mtp_inline ? "device" : "host-mirror") : "off");
        if (n >= 1024 && B_max < 512) {
            std::fprintf(stderr, "ling prompt: WARNING tiny prefill window (B=%d for n=%d tokens)\n", B_max, n);
        }
    }
    return gpus_.back().logits;
}

// ------------------------------ windowed decode & MTP speculative loop ------------------------------

void Model::kda_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x) {
    (void) il;
    const Config& c = c_;
    const int DI = c.d_inner(), H = c.n_head;
    cudaStream_t s = gp.s;
    float* q_buf = l.w_kda_buf;
    float* k_buf = q_buf + (size_t) win_cap_ * DI;
    float* v_buf = k_buf + (size_t) win_cap_ * DI;
    float* kc_buf = v_buf + (size_t) win_cap_ * DI;
    float* vc_buf = kc_buf + (size_t) win_cap_ * DI;
    float* g1_buf = vc_buf + (size_t) win_cap_ * DI;
    float* beta_buf = g1_buf + (size_t) win_cap_ * DI;

    iq::MvJob j[6];
    auto mk = [&](const Mat& m, float* y, const float* bias = nullptr) {
        return iq::MvJob{m.p, m.ld, m.type, m.k, m.n, W, gp.xq, gp.xd, y, (size_t) m.n, bias, 1.0f};
    };
    j[0] = mk(l.wq, q_buf);
    j[1] = mk(l.wk, k_buf);
    j[2] = mk(l.wv, v_buf);
    j[3] = mk(l.wf, gp.f, l.dt_bias);
    j[4] = mk(l.wbeta, beta_buf);
    j[5] = mk(l.wg, gp.g2);
    if (!iq::mv(j, 6, s)) throw std::runtime_error("kda_win: type not supported");

    k::kda_prep_window(q_buf, k_buf, v_buf, gp.f, l.conv_q, l.conv_k, l.conv_v, l.conv_state, l.conv_bak, l.ssm_a,
                       c.kda_lb, c.eps, W, H, c.kda_head, c.d_conv, gp.qc, kc_buf, vc_buf, g1_buf, s);
    k::kda_rec_window_q8(gp.qc, kc_buf, vc_buf, g1_buf, beta_buf, l.state, l.state_tmp, gp.g2, l.ssm_norm, c.eps, W, H,
                         c.kda_head, gp.xq2, gp.xd2, s);

    iq::MvJob o{l.wo.p, l.wo.ld, l.wo.type, l.wo.k, l.wo.n, W, gp.xq2, gp.xd2, gp.out, (size_t) l.wo.n, nullptr, 1.0f};
    if (!iq::mv(&o, 1, s)) throw std::runtime_error("kda_win: output type not supported");
    if (add_to_x) hy::add(gp.x, gp.out, (size_t) W * c.n_embd, s);
}

void Model::mla_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x) {
    (void) il;
    const Config& c = c_;
    const int H = c.n_head, KL = c.kv_lora, R = c.n_rot;
    cudaStream_t s = gp.s;

    iq::MvJob j[3] = {
        {l.wqm.p, l.wqm.ld, l.wqm.type, l.wqm.k, l.wqm.n, W, gp.xq, gp.xd, gp.qm, (size_t) l.wqm.n, nullptr, 1.0f},
        {l.wkva.p, l.wkva.ld, l.wkva.type, l.wkva.k, l.wkva.n, W, gp.xq, gp.xd, gp.kvall, (size_t) l.wkva.n, nullptr, 1.0f},
        {l.wgate.p, l.wgate.ld, l.wgate.type, l.wgate.k, l.wgate.n, W, gp.xq, gp.xd, gp.gate, (size_t) l.wgate.n, nullptr, 1.0f},
    };
    if (!iq::mv(j, 3, s)) throw std::runtime_error("mla_win: type not supported");

    k::mla_q_prep(gp.qm, W, H, c.qk_head, c.qk_nope, R, gp.d_pos_win, 0, c.rope_base, gp.q8n, gp.d8n, nullptr, s, gp.d_step + 3);
    iq::MvJob kb{l.wkb.p, l.wkb.ld, l.wkb.type, c.qk_nope, KL, W, gp.q8n, gp.d8n, gp.q_abs, (size_t) H * KL, nullptr, 1.0f};
    if (!iq::mv_heads(kb, H, (size_t) KL * l.wkb.ld, (size_t) W * c.qk_nope, (size_t) W * (c.qk_nope / 32), (size_t) KL, s))
        throw std::runtime_error("mla_win: k_b type not supported");

    k::kv_store_split(gp.kvall, W, KL, R, l.kv_a_norm, c.eps, gp.d_pos_win, 0, c.rope_base, l.lat, o_.kv_q8, l.k_pe, s, gp.d_step + 3);

    if (!k::mla_dec_wmma(gp.q_abs, gp.qm, c.qk_head, c.qk_nope, l.lat, o_.kv_q8 ? 1 : 0, l.k_pe, o_.ctx,
                         gp.d_step + 2, W, H, KL, R, 1.0f / sqrtf((float) c.qk_head), gp.mla_part, gp.ctxo, s)) {
#if defined(MAYA_USE_HIP)
        // AMD (no tensor-core window kernel): each row on the token path's kernel with its own cache length
        // (set_step_win's counts) - the rows a verify window gets are the ones the tokens get one at a time
        for (int t = 0; t < W; ++t)
            if (!glmd::mla_dec(gp.q_abs + (size_t) t * H * KL, gp.qm + (size_t) t * H * c.qk_head, c.qk_head, c.qk_nope,
                               l.lat, o_.kv_q8 ? 1 : 0, l.k_pe, gp.d_iota, o_.ctx, gp.d_step + k::kStepWinCounts + t, H,
                               KL, R, 1.0f / sqrtf((float) c.qk_head), gp.mla_part, gp.ctxo + (size_t) t * H * KL, s))
                throw std::runtime_error("mla_win: mla_dec refused shape");
#else
        throw std::runtime_error("mla_win: mla_dec_wmma failed");
#endif
    }

    hy::q8_heads(gp.ctxo, (size_t) H * KL, (size_t) KL, W, H, KL, gp.q8c, gp.d8c, s);
    iq::MvJob vb{l.wvb.p, l.wvb.ld, l.wvb.type, KL, c.v_head, W, gp.q8c, gp.d8c, gp.o128, (size_t) H * c.v_head, nullptr, 1.0f};
    if (!iq::mv_heads(vb, H, (size_t) c.v_head * l.wvb.ld, (size_t) W * KL, (size_t) W * (KL / 32), (size_t) c.v_head, s))
        throw std::runtime_error("mla_win: v_b type not supported");

    k::head_gate_out(gp.o128, gp.gate, W, H, c.v_head, gp.xq2, gp.xd2, nullptr, s);
    iq::MvJob o{l.wom.p, l.wom.ld, l.wom.type, l.wom.k, l.wom.n, W, gp.xq2, gp.xd2, gp.out, (size_t) l.wom.n, nullptr, 1.0f};
    if (!iq::mv(&o, 1, s)) throw std::runtime_error("mla_win: output type not supported");
    if (add_to_x) hy::add(gp.x, gp.out, (size_t) W * c.n_embd, s);
}

void Model::ffn_dense_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm) {
    const Config& c = c_;
    cudaStream_t s = gp.s;
    iq::MvJob j[2] = {
        {l.fg.p, l.fg.ld, l.fg.type, l.fg.k, l.fg.n, W, gp.xq, gp.xd, gp.gu, (size_t) l.fg.n, nullptr, 1.0f},
        {l.fu.p, l.fu.ld, l.fu.type, l.fu.k, l.fu.n, W, gp.xq, gp.xd, gp.gu + (size_t) W * c.n_ff, (size_t) l.fu.n, nullptr, 1.0f},
    };
    if (!iq::mv(j, 2, s)) throw std::runtime_error("ffn_win: type not supported");
    k::swiglu_clamp_out(gp.gu, gp.gu + (size_t) W * c.n_ff, W, c.n_ff, c.clamp_shexp[il], nullptr, gp.ehq, gp.ehd, nullptr, s);
    iq::MvJob d{l.fd.p, l.fd.ld, l.fd.type, l.fd.k, l.fd.n, W, gp.ehq, gp.ehd, gp.out, (size_t) l.fd.n, nullptr, 1.0f};
    if (!iq::mv(&d, 1, s)) throw std::runtime_error("ffn_win: down type not supported");
    if (next_norm != nullptr) k::add_rmsnorm_q8(gp.x, gp.out, next_norm, W, c.n_embd, c.eps, gp.cur, gp.xq, gp.xd, s);
    else hy::add(gp.x, gp.out, (size_t) W * c.n_embd, s);
}

void Model::ffn_moe_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm) {
    const Config& c = c_;
    const int E = c.n_embd, FE = c.n_ff_exp, FS = c.n_ff_shexp, NU = c.n_used;
    cudaStream_t s = gp.s;
    const bool use_lane = lane_layer(l);
    Gpu::LaneSlot* lgsl = (lg_armed_ && use_lane) ? &gp.lg_slots[(size_t) (il - gp.l0)] : nullptr;

    // ---- part H ---- (see ffn_moe_decode: the FFN pair and the lane pair of this layer)
    const bool probe = prof_on_ && !prof_suspend_ && !gp.prof_ev.empty() && il >= 0 && il < prof_slots() - 1;
    auto ev = [&](int which) {
        if (!probe) return;
        CK(cudaEventRecord(gp.prof_ev[(size_t) il * 5 + (size_t) which], s));
        if (which == 4) gp.prof_live[(size_t) il] |= 4u;
    };
    struct FfnEnd {
        Gpu& g;
        int il;
        bool on;
        ~FfnEnd() {
            if (!on) return;
            (void) cudaEventRecord(g.prof_ev[(size_t) il * 5 + 2], g.s);
            g.prof_live[(size_t) il] |= 2u;
        }
    } ffn_end{gp, il, probe};

    auto run_shared = [&](cudaStream_t st) {
        LING_PROF_SCOPE(Shared);
        iq::MvJob sj[2] = {
            {l.fg.p, l.fg.ld, l.fg.type, E, FS, W, gp.xq, gp.xd, gp.gu, (size_t) FS, nullptr, 1.0f},
            {l.fu.p, l.fu.ld, l.fu.type, E, FS, W, gp.xq, gp.xd, gp.gu + (size_t) W * FS, (size_t) FS, nullptr, 1.0f},
        };
        if (!iq::mv(sj, 2, st)) throw std::runtime_error("moe_win: shared gate/up failed");
        k::swiglu_clamp_out(gp.gu, gp.gu + (size_t) W * FS, W, FS, c.clamp_shexp[il], nullptr, gp.shq, gp.shd, nullptr, st);
        iq::MvJob sd{l.fd.p, l.fd.ld, l.fd.type, FS, E, W, gp.shq, gp.shd, gp.shout, (size_t) E, nullptr, 1.0f};
        if (!iq::mv(&sd, 1, st)) throw std::runtime_error("moe_win: shared down failed");
    };

    auto finish_add = [&] {
        if (next_norm != nullptr) k::add2_rmsnorm_q8(gp.x, gp.moe, gp.shout, next_norm, W, E, c.eps, gp.cur, gp.xq, gp.xd, s);
        else k::add2(gp.x, gp.moe, gp.shout, (int64_t) W * E, s);
    };

    // Lane parity: Q8_K quants into xq/xd before the shared expert starts on s_copy (see ffn_moe_decode).
    if (o_.lane_parity) k::q8k_rows(gp.cur, W, E, gp.xq, gp.xd, s);

    if (use_lane) {
        CK(cudaEventRecord(gp.ev_norm, s));
        CK(cudaStreamWaitEvent(gp.s_d2h, gp.ev_norm, 0));
        // (--lane-graph: into the layer's slot, whose rows the lane reads; the fork joins before the publish)
        CK(cudaMemcpyAsync(lgsl != nullptr ? lgsl->h_x : gp.h_cur, gp.cur, (size_t) W * E * sizeof(float),
                           cudaMemcpyDeviceToHost, gp.s_d2h));
        if (lgsl != nullptr) CK(cudaEventRecord(gp.ev_lg_join, gp.s_d2h));
    } else {
        CK(cudaEventRecord(gp.ev_norm, s));
        CK(cudaStreamWaitEvent(gp.s_copy, gp.ev_norm, 0));
        run_shared(gp.s_copy);
        CK(cudaEventRecord(gp.ev_sh, gp.s_copy));
    }

    {
        LING_PROF_SCOPE(Router);
        if (l.router_type == 0)
            hy::gemv_f32w((const float*) l.router_w, (size_t) E, E, c.n_expert, gp.cur, (size_t) E, W, gp.rlog, (size_t) c.n_expert, 1.0f, s);
        else
            hy::gemv_bf16w((const uint16_t*) l.router_w, (size_t) E, E, c.n_expert, gp.cur, (size_t) E, W, gp.rlog, (size_t) c.n_expert, 1.0f, s);
        last_kernel_ = "router_grouped_win";
        k::router_grouped(gp.rlog, l.rb_dev, W, c.n_expert, NU, c.n_group, c.n_group_used, c.w_norm, c.w_scale, gp.d_ids, gp.d_w, s, gp.d_route_err);
    }

    hy::dup_rows_q8(gp.xq, gp.xd, W, E, gp.x2q, gp.x2d, s);
    iq::Args a;
    a.grp_ptr = gp.grp_ptr;
    a.grp_start = gp.grp_start;
    a.grp_ent = gp.grp_ent;
    a.n_groups = gp.n_groups;
    a.tr[0] = l.tr[0];
    a.tr[1] = l.tr[1];
    a.tr[2] = l.tr[2];
    a.n_embd = E;
    a.n_ff = FE;
    a.limit = c.clamp_exp[il] > 1e-6f ? -c.clamp_exp[il] : 0.0f;
    a.xq = gp.x2q;
    a.xd = gp.x2d;
    a.h = gp.eh;
    a.hq = gp.ehq;
    a.hd = gp.ehd;
    a.part = gp.part;
    a.tg = l.etg;
    a.tu = l.tu_arg();   // (0: the gate's type; else gate and up in two passes)
    a.td = l.etd;
    a.act = iq::kActSwiglu;
    a.pexp = o_.lane_parity ? 1 : 0;
    const int groups = std::min(W * NU, c.n_expert);

    if (l.n_res == c.n_expert) {
        if (l.d_prof != nullptr) k::count_ids(gp.d_ids, W * NU, c.n_expert, l.d_prof, s);
        {
            LING_PROF_SCOPE(Resident);
            hy::group_experts(gp.d_ids, W, NU, c.n_expert, l.fl.vram, l.blob, gp.grp_ptr, gp.grp_start, gp.grp_ent, gp.n_groups, s);
            if (!iq::gate_up(a, groups, W, s)) throw std::runtime_error("moe_win: gate_up failed");
            if (o_.lane_parity) k::q8k_rows(gp.eh, W * 16, FE, gp.ehq, gp.ehd, s);
            else hy::q8_rows(gp.eh, (size_t) FE, W * 16, FE, gp.ehq, gp.ehd, s);
            if (!iq::down(a, groups, W, s)) throw std::runtime_error("moe_win: down failed");
            hy::moe_sum(gp.part, W, NU, E, gp.d_w, gp.moe, s);
        }
        if (prof_on_) prof::g().add_layer_pick(il, W * NU, W * NU);   // (every expert of this layer is resident)
        CK(cudaStreamWaitEvent(s, gp.ev_sh, 0));
        finish_add();
        return;
    }

    if (!use_lane) {
        l.score_dev = !l.spf;   // (--sparse-fetch: the host keeps the scores - it promotes the layer)
        if (l.d_prof != nullptr) k::count_ids(gp.d_ids, W * NU, c.n_expert, l.d_prof, s);
        fx_stage(gp, l, il, W);   // (part H: the routing and the VRAM table as the resolve finds them)
        {
            LING_PROF_SCOPE(Resolve);
            if (l.spf) {
                // (--sparse-fetch gpu: see ffn_moe_decode)
                k::fetch_resolve_rows(gp.d_ids, W, NU, l.fl, gp.fxs, sf_tab_, s);
                if (gp.h_sf_ids != nullptr)
                    CK(cudaMemcpyAsync(gp.h_sf_ids + (size_t) (il - gp.l0) * (size_t) win_cap_ * (size_t) NU, gp.d_ids,
                                       (size_t) W * NU * sizeof(int), cudaMemcpyDeviceToHost, s));
            } else {
                k::fetch_resolve_fast(gp.d_ids, W, NU, l.fl, gp.fxs, -1,
                                      l.n_res > 0 && (!o_.repeatable || o_.promote_async > 0), o_.cpol.promo_decay, s);
            }
            const bool probe_fc = l.spf && sf_probe_begin(gp, il);
            hy::fetch_copy(gp.fxs, l.blob, 32, s);
            if (probe_fc) sf_probe_end(gp);
        }
        {
            LING_PROF_SCOPE(Resident);
            hy::group_experts(gp.d_ids, W, NU, c.n_expert, nullptr, 0, gp.grp_ptr, gp.grp_start, gp.grp_ent, gp.n_groups,
                              s, nullptr, gp.d_w, gp.fxs.eptr, gp.fxs.who);
            if (!iq::gate_up(a, groups, W, s)) throw std::runtime_error("moe_win: gate_up failed");
            if (o_.lane_parity) k::q8k_rows(gp.eh, W * 16, FE, gp.ehq, gp.ehd, s);
            else hy::q8_rows(gp.eh, (size_t) FE, W * 16, FE, gp.ehq, gp.ehd, s);
            if (!iq::down(a, groups, W, s)) throw std::runtime_error("moe_win: down failed");
            hy::moe_sum(gp.part, W, NU, E, gp.d_w, gp.moe, s);
        }
        CK(cudaStreamWaitEvent(s, gp.ev_sh, 0));
        finish_add();
        return;
    }

    // Complete any finished background promotion from an earlier step
    // (--lane-graph: the completion is lg_complete_promos', before the window)
    if (lgsl == nullptr && l.promo_pending_e >= 0 && cudaEventQuery(l.ev_promo) == cudaSuccess) {
        const int pe = l.promo_pending_e, psl = l.promo_pending_sl;
        l.h_slot[(size_t) pe] = psl;
        l.h_owner[(size_t) psl] = pe;
        CK(cudaMemcpyAsync(l.fl.slot + pe, &l.h_slot[(size_t) pe], sizeof(int), cudaMemcpyHostToDevice, s));
        // (the device owner too: a picture's VRAM loan reads it to put the slot's expert back)
        CK(cudaMemcpyAsync(l.fl.owner + psl, &l.h_owner[(size_t) psl], sizeof(int), cudaMemcpyHostToDevice, s));
        if (l.sparse) sparse_release(l, pe);
        l.promo_pending_e = -1;
        l.promo_pending_v = -1;
        l.promo_pending_sl = -1;
        ++cpu_admitted_;
    }

    const int k_gpu = l.spf ? 0 : k_gpu_for(l);   // (--sparse-fetch mix: see ffn_moe_decode)
    const bool adapt = (k_gpu > 0 && l.n_res > 0 && !o_.repeatable && !o_.no_promo);
    const bool fetch_on = k_gpu > 0 || l.spf;
    l.score_dev = false;
    {
        LING_PROF_SCOPE(Resolve);
        if (l.spf) k::fetch_resolve_rows(gp.d_ids, W, NU, l.fl, gp.fxs, sf_tab_, s);
        else k::fetch_resolve_fast(gp.d_ids, W, NU, l.fl, gp.fxs, k_gpu, adapt, o_.cpol.promo_decay, s);
        if (lgsl != nullptr) {
            // part M: the pack goes straight into the layer's mapped slot and rings the doorbell - no D2H copy, no
            // host
            CK(cudaStreamWaitEvent(s, gp.ev_lg_join, 0));   // (the slot's input rows have landed; the fork rejoins)
            k::lane_publish(gp.d_ids, gp.d_w, gp.fxs.who, W * NU, k::RoutePackWin(lgsl->m_pack, rpk_cap_), lgsl->m_db, lgsl->d_ctr, s);
        } else {
            k::pack_route_win_cpu(gp.d_ids, gp.d_w, gp.fxs.who, W * NU, k::RoutePackWin(gp.d_route_win, rpk_cap_), s);
            CK(cudaEventRecord(gp.ev_route, s));

            CK(cudaStreamWaitEvent(gp.s_d2h, gp.ev_route, 0));
            CK(cudaMemcpyAsync(gp.h_route_win, gp.d_route_win, k::RoutePackWin::bytes(rpk_cap_), cudaMemcpyDeviceToHost,
                               gp.s_d2h));
            CK(cudaEventRecord(gp.ev_d2h, gp.s_d2h));
        }
    }

    if (fetch_on) {
        const bool probe_fc = l.spf && sf_probe_begin(gp, il);
        hy::fetch_copy(gp.fxs, l.blob, 32, s);
        if (probe_fc) sf_probe_end(gp);
    }
    if (l.n_res > 0 || fetch_on) {
        LING_PROF_SCOPE(Resident);
        hy::group_experts(gp.d_ids, W, NU, c.n_expert, nullptr, 0, gp.grp_ptr, gp.grp_start, gp.grp_ent, gp.n_groups,
                          s, nullptr, o_.lane_parity ? gp.rlog : gp.d_w, gp.fxs.eptr, gp.fxs.who);
        if (!iq::gate_up(a, groups, W, s)) throw std::runtime_error("moe_win: gate_up failed");
        if (o_.lane_parity) k::q8k_rows(gp.eh, W * 16, FE, gp.ehq, gp.ehd, s);
        else hy::q8_rows(gp.eh, (size_t) FE, W * 16, FE, gp.ehq, gp.ehd, s);
        if (!iq::down(a, groups, W, s)) throw std::runtime_error("moe_win: down failed");
        if (!o_.lane_parity) hy::moe_sum(gp.part, W, NU, E, gp.d_w, gp.moe, s);
    } else if (!o_.lane_parity) {
        CK(cudaMemsetAsync(gp.moe, 0, (size_t) W * E * sizeof(float), s));
    }
    run_shared(s);

    if (lgsl != nullptr) {
        // part M: the wait for the lane's ack and the add of its rows, both on the card - nothing on the host
        lg_wait_add(gp, *lgsl, W, s);
        finish_add();
        return;
    }

    // part H: the GPU is idle between the shared expert and the lane's results (see ffn_moe_decode)
    ev(3);
    {
        LING_PROF_SCOPE(LaneWait);
        CK(cudaEventSynchronize(gp.ev_d2h));
    }
    const k::RoutePackWin rp(gp.h_route_win, rpk_cap_);
    std::vector<hy4::CpuEntry> entries;
    std::vector<int> entry_slots;
    entries.reserve((size_t) (W * NU));
    entry_slots.reserve((size_t) (W * NU));
    for (int t = 0; t < W; ++t) {
        for (int j2 = 0; j2 < NU; ++j2) {
            const int idx = t * NU + j2;
            const int eid = rp.ids[idx];
            if (eid >= 0 && eid < c.n_expert && !l.profile_counts.empty()) ++l.profile_counts[(size_t) eid];
            if (rp.who[idx] == 1) {
                entries.push_back({o_.lane_parity ? (int) entry_slots.size() : t, eid, o_.lane_parity ? 1.0f : rp.w[idx]});
                entry_slots.push_back(idx);
            }
        }
    }
    // part H: one trace row per window position, and this layer's VRAM hit rate
    if (prof::gtr().on() || prof_on_) {
        for (int t = 0; t < W; ++t) tr_stage_row(t, il, rp.ids + (size_t) t * NU, NU, l.h_slot);
    }
    if (prof_on_) {
        int hits = 0;
        for (int t = 0; t < W * NU; ++t) {
            const int e = rp.ids[t];
            if (e >= 0 && (size_t) e < l.h_slot.size() && l.h_slot[(size_t) e] >= 0) ++hits;
        }
        prof::g().add_layer_pick(il, hits, W * NU);
    }
    if (!entries.empty()) {
        cpu_lane_picks_ += (unsigned long long) entries.size();
        if (o_.lane_parity) {
            std::vector<float> h_x_rep(entry_slots.size() * (size_t) E);
            for (size_t k = 0; k < entry_slots.size(); ++k) {
                const int t = entry_slots[k] / NU;
                std::memcpy(h_x_rep.data() + k * (size_t) E, gp.h_cur + (size_t) t * E, (size_t) E * sizeof(float));
            }
            std::vector<float> h_part_cpu(entry_slots.size() * (size_t) E, 0.0f);
            {
                LING_PROF_SCOPE(LaneCpu);
                run_cpu_entries(l, entries, h_x_rep.data(), (int) entry_slots.size(), h_part_cpu.data());
            }
            {
                LING_PROF_SCOPE(LaneH2d);
                for (size_t k = 0; k < entry_slots.size(); ++k) {
                    CK(cudaMemcpyAsync(gp.part + (size_t) entry_slots[k] * E, h_part_cpu.data() + k * (size_t) E,
                                       (size_t) E * sizeof(float), cudaMemcpyHostToDevice, s));
                }
                CK(cudaStreamSynchronize(s));
                hy::moe_sum(gp.part, W, NU, E, gp.d_w, gp.moe, s);
            }
        } else {
            {
                LING_PROF_SCOPE(LaneCpu);
                run_cpu_entries(l, entries, gp.h_cur, W, gp.h_cpu_out);
            }
            LING_PROF_SCOPE(LaneH2d);
            CK(cudaMemcpyAsync(gp.d_cpu_out, gp.h_cpu_out, (size_t) W * E * sizeof(float), cudaMemcpyHostToDevice, s));
            hy::add(gp.moe, gp.d_cpu_out, (size_t) W * E, s);
        }
    } else if (o_.lane_parity) {
        hy::moe_sum(gp.part, W, NU, E, gp.d_w, gp.moe, s);
    }
    ev(4);   // (closes the lane's idle pair)

    // Async background promotion (same race-free policy as T=1)
    if (l.spf) {   // (--sparse-fetch: every miss of the window is a candidate, the fetched ones too)
        std::vector<hy4::CpuEntry> cands;
        for (int i = 0; i < W * NU; ++i) {
            const int e = rp.ids[i];
            if (e >= 0 && e < c.n_expert && l.h_slot[(size_t) e] < 0) cands.push_back({i / NU, e, 0.0f});
        }
        promo_layer_block(gp, l, il, W, 0, rp.ids, cands);
    } else {
        promo_layer_block(gp, l, il, W, k_gpu, rp.ids, entries);   // (k_gpu: the fetch's)
    }

    finish_add();
}

void Model::decode_segment_win(int gi, int W, bool capture_safe) {
    Gpu& gp = gpus_[(size_t) gi];
    const Config& c = c_;
    const int E = c.n_embd;
    cudaStream_t s = gp.s;
    LING_PROF_SCOPE(DecodeSeg);

    // part H probes (see decode_segment): pairs per layer's attention and FFN plus one around the segment, off inside a
    // graph capture.
    prof_suspend_ = capture_safe;
    const bool probe = prof_on_ && !capture_safe && !gp.prof_ev.empty();
    const int wslot = prof_slots() - 1;
    auto ev = [&](int slot, int which) {
        if (!probe) return;
        CK(cudaEventRecord(gp.prof_ev[(size_t) slot * 5 + (size_t) which], s));
        if (which == 1) gp.prof_live[(size_t) slot] |= 1u;   // (the attention pair end: live bit 0)
    };
    if (probe) {
        CK(cudaEventRecord(gp.prof_ev[(size_t) wslot * 5 + 0], s));
        gp.prof_live[(size_t) wslot] |= 8u;
    }

    if (gi == 0) {
        if (!k::emb_rows(emb_.p, emb_.type, emb_.k, gp.d_tok_win, W, gp.x, s))
            throw std::runtime_error("emb_rows_win: type not supported");
    }

    bool normed = false;
    for (int il = gp.l0; il < gp.l1; ++il) {
        Layer& l = layers_[(size_t) il];
        if (!normed) hy::rmsnorm(gp.x, (size_t) E, W, E, l.attn_norm, c.eps, gp.cur, (size_t) E, s, {gp.xq, gp.xd});
        ev(il, 0);
        if (l.kda) kda_decode_win(gp, l, il, W, false);
        else mla_decode_win(gp, l, il, W, false);
        ev(il, 1);   // (the pair 1->2 is closed at the end of ffn_moe_decode_win)
        k::add_rmsnorm_q8(gp.x, gp.out, l.ffn_norm, W, E, c.eps, gp.cur, gp.xq, gp.xd, s);
        const float* next_norm = nullptr;
        if (!o_.repeatable && !o_.lane_parity) {
            if (il + 1 < gp.l1) next_norm = layers_[(size_t) (il + 1)].attn_norm;
            else if (gi == (int) gpus_.size() - 1) next_norm = out_norm_;
        }
        if (il < c.n_dense_lead) ffn_dense_decode_win(gp, l, il, W, next_norm);
        else ffn_moe_decode_win(gp, l, il, W, next_norm);
        normed = (next_norm != nullptr);
    }

    if (gi == (int) gpus_.size() - 1) {
        if (!normed) hy::rmsnorm(gp.x, (size_t) E, W, E, out_norm_, c.eps, gp.cur, (size_t) E, s, {gp.xq, gp.xd});
        iq::MvJob j{out_w_.p, out_w_.ld, out_w_.type, out_w_.k, out_w_.n, W, gp.xq, gp.xd, gp.logits, (size_t) out_w_.n,
                    nullptr, 1.0f};
        if (!iq::mv(&j, 1, s)) throw std::runtime_error("output_win: type not supported");
    }
    if (probe) CK(cudaEventRecord(gp.prof_ev[(size_t) wslot * 5 + 1], s));   // (bit 8 already set: the window pair)
}

const float* Model::step_window(const int* tokens, int W, int pos0) {
    wait_warmup();
    if (W <= 1) return step(tokens[0], pos0);
    if (W > win_cap_)
        throw std::runtime_error("step_window requires W <= " + std::to_string(win_cap_) +
                                 " (a longer window: --lookup-maxk above 3 sizes the buffers for 8)");
    for (int t = 0; t < W; ++t) check_token_id(tokens[t], "step_window");
    LING_PROF_SCOPE(StepWin);
    // part H: the window stages W routing rows; the serve loop's commit_window writes them out (it knows how many of
    // the drafts were accepted).
    tr_open_ = prof::gtr().on();
    tr_w_ = W;
    tr_pos0_ = pos0;
    promo_async_switch(o_.repeatable);
    if (lg_active()) lg_complete_promos();   // (--lane-graph: the layer's block, at the two points of the window)
    tok_promo_budget_ = (o_.no_promo || (o_.repeatable && o_.promote_async <= 0)) ? 0 : o_.cpol.promo_budget;
    promo_rr_ = c_.n_dense_lead + ((pos0 * 7) % std::max(1, c_.n_layers - c_.n_dense_lead));
    sf_between();   // (--sparse-fetch: the promotions' next phases, the last window's decisions)
    const int ngpu = (int) gpus_.size();
    const bool lg = lg_active();
    const bool graph_ok = o_.use_graph && (active_offload_ == OffloadMode::kGpu || lg) && !any_host_unpinned_ &&
                          o_.seam_dir.empty() && !sf_lane_;   // (--sparse-fetch mix: a layer serves the lane)
    const int wi = W - 1;
    bool lg_launched = false;
    lg_rows_ = W;   // (the lane's slots hold this window's rows)

    for (int gi = 0; gi < ngpu; ++gi) {
        Gpu& gp = gpus_[(size_t) gi];
        set_dev(gp.dev);
        k::set_step_win(gp.d_step, gp.d_tok_win, gp.d_pos_win, tokens, W, pos0, rope_delta_, gp.s);
        if (gi > 0) transfer_x(gi - 1, gi, W, false);

        if (graph_ok) {
            if (lg) lg_refresh_graph(gp, gp.wgraph[wi], gp.wgraph_exec[wi], gp.wgraph_ready[wi], gp.lg_wsig[wi]);
            if (!gp.wgraph_ready[wi]) {
                lg_armed_ = lg;   // (--lane-graph: record the doorbell variant)
                lg_rows_ = W;
                if (lg) gp.lg_wsig[wi].record(lg_kgpu_now(gp));   // (what the capture below bakes in)
                CK(cudaStreamBeginCapture(gp.s, cudaStreamCaptureModeThreadLocal));
                decode_segment_win(gi, W, true);
                CK(cudaStreamEndCapture(gp.s, &gp.wgraph[wi]));
                lg_armed_ = false;
                CK(cudaGraphInstantiate(&gp.wgraph_exec[wi], gp.wgraph[wi], nullptr, nullptr, 0));
                gp.wgraph_ready[wi] = true;
                ++graph_captures_;
                if (lg) {
                    gp.lg_run_sig = &gp.lg_wsig[wi];
                    lg_launch_->post(gp.wgraph_exec[wi]);
                    lg_launched = true;
                } else {
                    CK(cudaGraphLaunch(gp.wgraph_exec[wi], gp.s));
                }
            } else if (lg) {
                lg_rows_ = W;
                gp.lg_run_sig = &gp.lg_wsig[wi];
                lg_launch_->post(gp.wgraph_exec[wi]);
                lg_launched = true;
            } else {
                CK(cudaGraphLaunch(gp.wgraph_exec[wi], gp.s));
            }
        } else {
            lg_armed_ = false;
            decode_segment_win(gi, W, false);
        }
    }
    if (lg_launched) {
        lg_serve_window();
        lg_issue_promos();
    }
    Gpu& gl = gpus_.back();
    set_dev(gl.dev);
    if (mtp_loaded_) k::store_hring(gl.cur, W, c_.n_embd, mtp_.hring, MtpWeights::kRing, pos0, gl.s);
    sf_after_window(W);
    check_route_and_fault("step_window");
    return gl.logits;
}

void Model::commit_window(int n_accept, int W, int pos0, const int* tokens) {
    if (W <= 1) return;
    LING_PROF_SCOPE(Commit);
    const Config& c = c_;
    const int DI = c.d_inner(), H = c.n_head;
    for (int il = 0; il < c.n_layers; ++il) {
        Layer& l = layers_[(size_t) il];
        if (!l.kda) continue;
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        float* q_buf = l.w_kda_buf;
        float* k_buf = q_buf + (size_t) win_cap_ * DI;
        float* v_buf = k_buf + (size_t) win_cap_ * DI;
        float* kc_buf = v_buf + (size_t) win_cap_ * DI;
        float* vc_buf = kc_buf + (size_t) win_cap_ * DI;
        float* g1_buf = vc_buf + (size_t) win_cap_ * DI;
        float* beta_buf = g1_buf + (size_t) win_cap_ * DI;
        if (n_accept < W) {
            k::kda_conv_rollback(l.conv_bak, q_buf, k_buf, v_buf, n_accept, H, c.kda_head, c.d_conv, l.conv_state, gp.s);
        }
        k::kda_commit_window(kc_buf, vc_buf, g1_buf, beta_buf, l.state, l.state_tmp, n_accept, W, H, c.kda_head, gp.s);
    }
    if (mtp_loaded_) {
        if ((int) mtp_tokens_.size() < pos0 + n_accept) mtp_tokens_.resize((size_t) (pos0 + n_accept), 0);
        for (int t = 0; t < n_accept; ++t) mtp_tokens_[(size_t) (pos0 + t)] = tokens[t];
    }
    if (tr_open_) tr_flush_window(n_accept);   // the trace's draft rows carry the verify's verdict
}

void Model::argmax_rows(const float* logits_dev, int W, int* out_ids) {
    Gpu& gl = gpus_.back();
    set_dev(gl.dev);
    k::argmax_rows_f32(logits_dev, W, c_.vocab, gl.d_arg_val, gl.d_arg_idx, gl.d_arg_rows, gl.s);
    CK(cudaMemcpyAsync(gl.h_arg_rows, gl.d_arg_rows, (size_t) W * sizeof(int), cudaMemcpyDeviceToHost, gl.s));
    CK(cudaStreamSynchronize(gl.s));
    for (int t = 0; t < W; ++t) out_ids[t] = gl.h_arg_rows[t];
}

void Model::mtp_prefill_prompt(const int* tokens, int n, int pos0) {
    LING_PROF_SCOPE(PfMtp);
    if (!mtp_loaded_ || n <= 1 || mtp_pf_h_host_.size() < (size_t) (n - 1) * (size_t) c_.n_embd) {
        mtp_done_ = pos0 + std::max(0, n - 1);
        return;
    }
    const Config& c = c_;
    const int E = c.n_embd, KL = c.kv_lora, R = c.n_rot;
    Gpu& g0 = gpus_[0];
    Gpu& gl = gpus_.back();
    const int P = std::max(1, gl.pf_cap);
    const int pairs = n - 1;
    float *tmp_eh = nullptr, *tmp_h = nullptr, *tmp_emb = nullptr;
    uint16_t* tmp_eh16 = nullptr;
    set_dev(gl.dev);
    // (--pf-scratch-borrow: the four tiles from the prompt's loan - its catch-up part was sized for them)
    const vram_plan::Carve tiles = vram_plan::carve({(size_t) P * (size_t) (2 * E) * sizeof(float),
                                                     (size_t) P * (size_t) (2 * E) * sizeof(uint16_t),
                                                     (size_t) P * (size_t) E * sizeof(float),
                                                     (size_t) P * (size_t) E * sizeof(float)});
    const bool tiles_lent = gl.pf_lent && gl.pf_lend_mtp != nullptr && tiles.total <= gl.pf_lend_mtp_bytes;
    if (tiles_lent) {
        tmp_eh = (float*) (gl.pf_lend_mtp + tiles.off[0]);
        tmp_eh16 = (uint16_t*) (gl.pf_lend_mtp + tiles.off[1]);
        tmp_h = (float*) (gl.pf_lend_mtp + tiles.off[2]);
        tmp_emb = (float*) (gl.pf_lend_mtp + tiles.off[3]);
    } else {
        CK(cudaMalloc(&tmp_eh, (size_t) P * (size_t) (2 * E) * sizeof(float)));
        CK(cudaMalloc(&tmp_eh16, (size_t) P * (size_t) (2 * E) * sizeof(uint16_t)));
        CK(cudaMalloc(&tmp_h, (size_t) P * (size_t) E * sizeof(float)));
        CK(cudaMalloc(&tmp_emb, (size_t) P * (size_t) E * sizeof(float)));
    }

    for (int off = 0; off < pairs; off += P) {
        const int T = std::min(P, pairs - off);
        set_dev(g0.dev);
        CK(cudaMemcpyAsync(g0.pf_tok_ids, tokens + off + 1, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, g0.s));
        if (!k::emb_rows(emb_.p, emb_.type, emb_.k, g0.pf_tok_ids, T, g0.dev == gl.dev ? tmp_emb : g0.pf_out, g0.s))
            throw std::runtime_error("mtp_prefill: emb_rows failed");
        if (g0.dev != gl.dev) {
            transfer_buf(0, (int) gpus_.size() - 1, g0.pf_out, tmp_emb, (size_t) T * (size_t) E);
        } else {
            set_dev(gl.dev);
        }
        CK(cudaMemcpyAsync(tmp_h, mtp_pf_h_host_.data() + (size_t) off * (size_t) E,
                           (size_t) T * (size_t) E * sizeof(float), cudaMemcpyHostToDevice, gl.s));
        hy::rmsnorm(tmp_emb, (size_t) E, T, E, mtp_.enorm, c.eps, tmp_eh, (size_t) (2 * E), gl.s);
        hy::rmsnorm(tmp_h, (size_t) E, T, E, mtp_.hnorm, c.eps, tmp_eh + E, (size_t) (2 * E), gl.s);
        hy::to_f16(tmp_eh, (size_t) (2 * E), T, 2 * E, tmp_eh16, (size_t) (2 * E), gl.s);
        gemm_mat(gl, mtp_.eh_proj, tmp_eh16, T, gl.pf_x);
        hy::rmsnorm(gl.pf_x, (size_t) E, T, E, mtp_.layer.attn_norm, c.eps, gl.pf_cur, (size_t) E, gl.s);
        hy::to_f16(gl.pf_cur, (size_t) E, T, E, gl.pf_x16, (size_t) E, gl.s);
        gemm_mat(gl, mtp_.layer.wkva, gl.pf_x16, T, gl.pf_tmp);
        k::kv_store_split(gl.pf_tmp, T, KL, R, mtp_.layer.kv_a_norm, c.eps, nullptr, pos0 + off + 1, c.rope_base,
                          mtp_.layer.lat, o_.kv_q8, mtp_.layer.k_pe, gl.s);
    }
    CK(cudaStreamSynchronize(gl.s));
    if (!tiles_lent) {
        cudaFree(tmp_eh);
        cudaFree(tmp_eh16);
        cudaFree(tmp_h);
        cudaFree(tmp_emb);
    }
    mtp_pf_h_host_.clear();
    mtp_pf_h_host_.shrink_to_fit();
    mtp_done_ = pos0 + pairs;
}

// ------------------------------ The drafter's prompt catch-up on the device ------------------------------

// One tile's worth of device scratch for mtp_stage_block: a prompt's hidden states are handed over where the trunk
// computed them, so the only buffers are hn / emb / eh / eh16 / x2 / n1 / n16 / kv for pf_cap tokens (pfmem::
// stage_bytes).  One allocation, carved 256-byte aligned; released with the prompt (mtp_stage_release).
void Model::mtp_stage_alloc(Gpu& gl, int P) {
    mtp_stage_release();
    const Config& c = c_;
    const size_t bytes = pfmem::stage_bytes(P, c.n_embd, c.kv_lora, c.n_rot);
    if (bytes == 0) return;
    set_dev(gl.dev);
    void* p = nullptr;
    // (the pieces below, each 256-aligned: stage_bytes counts them unpadded, so a P whose pieces are not multiples of
    //  256 bytes would carve past an allocation of stage_bytes - allocate the carved total)
    const size_t pd = (size_t) std::max(1, P), e = (size_t) c.n_embd;
    const size_t carved = std::max(bytes, vram_plan::carve({pd * e * 4, pd * e * 4, pd * e * 4, pd * e * 4,
                                                            pd * 2 * e * 4, pd * 2 * e * 2, pd * e * 2,
                                                            pd * ((size_t) c.kv_lora + (size_t) c.n_rot) * 4})
                                                  .total);
    if (gl.pf_lent && gl.pf_lend_mtp != nullptr && carved <= gl.pf_lend_mtp_bytes) {
        p = gl.pf_lend_mtp;   // (--pf-scratch-borrow: carved from the prompt's loan)
        mtp_stage_lent_ = true;
    }
    if (p == nullptr && cudaMalloc(&p, carved) != cudaSuccess) {   // (the caller mirrors the hidden states on the host instead)
        cudaGetLastError();
        return;
    }
    uint8_t* cur = (uint8_t*) p;
    auto take = [&](size_t n) -> void* {
        void* r = cur;
        cur += (n + 255u) & ~(size_t) 255u;
        return r;
    };
    mtp_stage_.buf = p;
    mtp_stage_.hn = (float*) take(pd * e * sizeof(float));
    mtp_stage_.emb = (float*) take(pd * e * sizeof(float));
    mtp_stage_.x2 = (float*) take(pd * e * sizeof(float));
    mtp_stage_.n1 = (float*) take(pd * e * sizeof(float));
    mtp_stage_.eh = (float*) take(pd * 2 * e * sizeof(float));
    mtp_stage_.eh16 = (uint16_t*) take(pd * 2 * e * sizeof(uint16_t));
    mtp_stage_.n16 = (uint16_t*) take(pd * e * sizeof(uint16_t));
    mtp_stage_.kv = (float*) take(pd * ((size_t) c.kv_lora + (size_t) c.n_rot) * sizeof(float));
}

void Model::mtp_stage_release() {
    if (mtp_stage_.buf == nullptr) return;
    Gpu& gl = gpus_.back();
    set_dev(gl.dev);
    if (mtp_stage_lent_) mtp_stage_lent_ = false;   // (part of the prompt's loan: nothing to free)
    else if (cudaFree(mtp_stage_.buf) != cudaSuccess) cudaGetLastError();
    mtp_stage_ = MtpStage{};
}

// A macro block's token pairs into the drafter's latent cache (blk.42): at position p the MTP block reads
// out_norm(hidden at p - 1) and the embedding of token p - exactly the pair a whole-prompt pass took from its host
// mirror (mtp_prefill_prompt), block by block (pfmem::pair_span).  h_dev: the block's final hidden states, on gl.
void Model::mtp_stage_block(Gpu& gl, const float* h_dev, const int* tokens, int pos0, int n, int block_start, int B) {
    if (!mtp_stage_.active() || h_dev == nullptr || tokens == nullptr) return;
    const Config& c = c_;
    const int E = c.n_embd, KL = c.kv_lora, R = c.n_rot;
    const int P = std::max(1, gl.pf_cap);
    const pfmem::PairSpan span = pfmem::pair_span(block_start, B, pos0, n);
    if (span.count() == 0) return;
    Gpu& g0 = gpus_[0];
    for (int p0 = span.p0; p0 <= span.p1; p0 += P) {
        const int T = std::min(P, span.p1 - p0 + 1);
        const float* h_src = h_dev + (size_t) (p0 - 1 - block_start) * (size_t) E;
        const int* tok_src = tokens + (p0 - pos0);
        set_dev(g0.dev);
        CK(cudaMemcpyAsync(g0.pf_tok_ids, tok_src, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, g0.s));
        float* emb_dst = (g0.dev == gl.dev) ? mtp_stage_.emb : g0.pf_out;
        if (!k::emb_rows(emb_.p, emb_.type, emb_.k, g0.pf_tok_ids, T, emb_dst, g0.s))
            throw std::runtime_error("mtp prompt: emb_rows failed");
        if (g0.dev != gl.dev) transfer_buf(0, (int) gpus_.size() - 1, g0.pf_out, mtp_stage_.emb, (size_t) T * (size_t) E);
        set_dev(gl.dev);
        hy::rmsnorm(h_src, (size_t) E, T, E, out_norm_, c.eps, mtp_stage_.hn, (size_t) E, gl.s);
        hy::rmsnorm(mtp_stage_.emb, (size_t) E, T, E, mtp_.enorm, c.eps, mtp_stage_.eh, (size_t) (2 * E), gl.s);
        hy::rmsnorm(mtp_stage_.hn, (size_t) E, T, E, mtp_.hnorm, c.eps, mtp_stage_.eh + E, (size_t) (2 * E), gl.s);
        hy::to_f16(mtp_stage_.eh, (size_t) (2 * E), T, 2 * E, mtp_stage_.eh16, (size_t) (2 * E), gl.s);
        gemm_mat(gl, mtp_.eh_proj, mtp_stage_.eh16, T, mtp_stage_.x2);
        hy::rmsnorm(mtp_stage_.x2, (size_t) E, T, E, mtp_.layer.attn_norm, c.eps, mtp_stage_.n1, (size_t) E, gl.s);
        hy::to_f16(mtp_stage_.n1, (size_t) E, T, E, mtp_stage_.n16, (size_t) E, gl.s);
        gemm_mat(gl, mtp_.layer.wkva, mtp_stage_.n16, T, mtp_stage_.kv);
        k::kv_store_split(mtp_stage_.kv, T, KL, R, mtp_.layer.kv_a_norm, c.eps, nullptr, p0, c.rope_base,
                          mtp_.layer.lat, o_.kv_q8, mtp_.layer.k_pe, gl.s);
    }
}

void Model::mtp_draft(int base_tok, int base_pos, int max_k, float floor, std::vector<int>& drafts,
                      std::vector<float>& confs, float floor0, float cum_min,
                      std::vector<std::vector<float>>* draft_logits_out) {
    drafts.clear();
    confs.clear();
    if (draft_logits_out) draft_logits_out->clear();
    if (!mtp_loaded_ || max_k <= 0 || base_pos <= 0) return;
    wait_warmup();
    LING_PROF_SCOPE(MtpDraft);
    check_token_id(base_tok, "mtp_draft");
    Gpu& gl = gpus_.back();
    const int E = c_.n_embd;

    const int lo = std::max(mtp_done_, std::max(0, base_pos - MtpWeights::kRing + 1));
    for (int p = lo; p < base_pos - 1; ++p) {
        if (p + 1 >= (int) mtp_tokens_.size()) break;
        LING_PROF_SCOPE(MtpCatch);
        const float* h_p = mtp_.hring + (size_t) (p % MtpWeights::kRing) * E;
        const int next_t = mtp_tokens_[(size_t) (p + 1)];
        if (o_.mtp_catchup_kv) mtp_kv_row(h_p, next_t, p + 1);
        else (void) mtp_step(h_p, next_t, p + 1);
        if (!o_.seam_dir.empty()) {
            const int row = p + 1;
            const size_t lat_bytes = o_.kv_q8 ? (size_t) c_.kv_lora + (size_t) (c_.kv_lora / 32) * 2
                                                : (size_t) c_.kv_lora * sizeof(uint16_t);
            const size_t pe_bytes = (size_t) c_.n_rot * sizeof(uint16_t);
            std::vector<uint8_t> bytes(lat_bytes + pe_bytes);
            CK(cudaMemcpyAsync(bytes.data(), (const uint8_t*) mtp_.layer.lat + (size_t) row * lat_bytes,
                               lat_bytes, cudaMemcpyDeviceToHost, gl.s));
            CK(cudaMemcpyAsync(bytes.data() + lat_bytes, mtp_.layer.k_pe + (size_t) row * c_.n_rot,
                               pe_bytes, cudaMemcpyDeviceToHost, gl.s));
            CK(cudaStreamSynchronize(gl.s));
            const std::string path = o_.seam_dir + "/mtp-kv-" + std::to_string(row) + ".bin";
            FILE* f = std::fopen(path.c_str(), "ab");
            if (!f) throw std::runtime_error("cannot open seam file " + path);
            const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), f);
            std::fclose(f);
            if (written != bytes.size()) throw std::runtime_error("cannot write seam file " + path);
        }
    }

    int cur_tok = base_tok;
    const float* cur_h = mtp_.hring + (size_t) ((base_pos - 1) % MtpWeights::kRing) * E;
    float cum_p = 1.0f;
    for (int i = 0; i < max_k; ++i) {
        const int p_mtp = base_pos + i;
        if (p_mtp >= o_.ctx - 1) break;
        const float* lg = mtp_step(cur_h, cur_tok, p_mtp);
        set_dev(gl.dev);
        k::top1_prob_f32(lg, c_.vocab, gl.d_arg_val, gl.d_arg_idx, gl.d_top_pair, gl.s);
        CK(cudaMemcpyAsync(gl.h_top_pair, gl.d_top_pair, 2 * sizeof(float), cudaMemcpyDeviceToHost, gl.s));
        CK(cudaStreamSynchronize(gl.s));
        if (prof_on_) prof_gpu_readout();   // (the MTP block's pairs end here, at its own sync)
        fx_collect(gl);                      // (the MTP block's hit count, when it is a GPU-fetch layer)
        int id = 0;
        std::memcpy(&id, &gl.h_top_pair[0], sizeof(int));
        const float prob = gl.h_top_pair[1];
        if (id < 0 || id >= c_.vocab || !std::isfinite(prob)) break;
        if (i == 0 && floor0 > 0.0f && prob < floor0) break;
        cum_p *= prob;
        if (i > 0 && cum_min > 0.0f && cum_p < cum_min) break;
        drafts.push_back(id);
        confs.push_back(prob);
        if (draft_logits_out) {
            std::vector<float> row((size_t) c_.vocab);
            CK(cudaMemcpyAsync(row.data(), lg, (size_t) c_.vocab * sizeof(float), cudaMemcpyDeviceToHost, gl.s));
            CK(cudaStreamSynchronize(gl.s));
            draft_logits_out->push_back(std::move(row));
        }
        if (prob < floor || (cum_min > 0.0f && cum_p < cum_min) || i + 1 == max_k) break;
        CK(cudaMemcpyAsync(mtp_.h_tmp, gl.hn, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, gl.s));
        cur_h = mtp_.h_tmp;
        cur_tok = id;
    }
    mtp_done_ = base_pos;
}

// ------------------------------ MTP block ------------------------------

void Model::mtp_prepare(const float* h_nextn_dev, int next_token, int pos) {
    if (!mtp_loaded_) throw std::runtime_error("mtp_step called without --mtp");
    check_token_id(next_token, "mtp_step");
    const Config& c = c_;
    const int E = c.n_embd;
    Gpu& g0 = gpus_[0];
    Gpu& gl = gpus_.back();

    set_dev(g0.dev);
    k::set_step(g0.d_step, next_token, pos, pos + 1, rope_delta_, g0.s);
    if (!k::emb_rows(emb_.p, emb_.type, emb_.k, g0.d_step, 1, g0.dev == gl.dev ? mtp_.emb_buf : g0.out, g0.s))
        throw std::runtime_error("mtp: emb_rows failed");
    if (g0.dev != gl.dev) {
        transfer_buf(0, (int) gpus_.size() - 1, g0.out, mtp_.emb_buf, (size_t) E);
    } else {
        set_dev(gl.dev);
    }

    k::set_step(gl.d_step, next_token, pos, pos + 1, rope_delta_, gl.s);

    k::concat_norm_eh(mtp_.emb_buf, mtp_.enorm, h_nextn_dev, mtp_.hnorm, c.eps, E, nullptr, mtp_.eh_q, mtp_.eh_d, gl.s);
    iq::MvJob eh{mtp_.eh_proj.p, mtp_.eh_proj.ld, mtp_.eh_proj.type, 2 * E, E, 1, mtp_.eh_q, mtp_.eh_d, gl.x,
                 (size_t) E, nullptr, 1.0f};
    if (!iq::mv(&eh, 1, gl.s)) throw std::runtime_error("mtp: eh_proj failed");

    hy::rmsnorm(gl.x, (size_t) E, 1, E, mtp_.layer.attn_norm, c.eps, gl.cur, (size_t) E, gl.s, {gl.xq, gl.xd});
}

void Model::mtp_kv_row(const float* h_nextn_dev, int next_token, int pos) {
    mtp_prepare(h_nextn_dev, next_token, pos);
    Gpu& gl = gpus_.back();
    Layer& l = mtp_.layer;
    auto mk = [&](const Mat& m, float* y) {
        return iq::MvJob{m.p, m.ld, m.type, m.k, m.n, 1, gl.xq, gl.xd, y, (size_t) m.n, nullptr, 1.0f};
    };
    // Keep the same group: iq::mv selects kernels using all jobs' shapes and alignment.
    iq::MvJob j[3] = {mk(l.wqm, gl.qm), mk(l.wkva, gl.kvall), mk(l.wgate, gl.gate)};
    if (!iq::mv(j, 3, gl.s)) throw std::runtime_error("mtp: kv projection failed");
    k::kv_store_split(gl.kvall, 1, c_.kv_lora, c_.n_rot, l.kv_a_norm, c_.eps, gl.d_step + 1, 0,
                      c_.rope_base, l.lat, o_.kv_q8, l.k_pe, gl.s, gl.d_step + 3);
}

const float* Model::mtp_step(const float* h_nextn_dev, int next_token, int pos) {
    LING_PROF_SCOPE(MtpStep);   // (part H: the whole draft step, its preparation included)
    mtp_prepare(h_nextn_dev, next_token, pos);
    Gpu& gl = gpus_.back();
    const Config& c = c_;
    const int E = c.n_embd;
    const int start = spec::window_start(pos, o_.mtp_window);
    if (start) k::set_step(gl.d_step, next_token, pos, pos + 1 - start, rope_delta_, gl.s);
    // part H: the MTP block is a layer of its own in the probes (slot n_layers); its FFN pair is closed inside
    // ffn_moe_decode, which the MTP block calls with il == n_layers.
    const bool probe = prof_on_ && !prof_suspend_ && !gl.prof_ev.empty();
    if (probe) CK(cudaEventRecord(gl.prof_ev[(size_t) c.n_layers * 5 + 0], gl.s));
    mla_decode(gl, mtp_.layer, c.n_layers, false, true, start);
    if (probe) {
        CK(cudaEventRecord(gl.prof_ev[(size_t) c.n_layers * 5 + 1], gl.s));
        gl.prof_live[(size_t) c.n_layers] |= 1u;
    }
    hy::rmsnorm(gl.x, (size_t) E, 1, E, mtp_.layer.ffn_norm, c.eps, gl.cur, (size_t) E, gl.s, {gl.xq, gl.xd});
    ffn_moe_decode(gl, mtp_.layer, c.n_layers, false);

    hy::rmsnorm(gl.x, (size_t) E, 1, E, mtp_.out_norm, c.eps, gl.hn, (size_t) E, gl.s, {gl.xq, gl.xd});
    iq::MvJob outj{out_w_.p, out_w_.ld, out_w_.type, E, c.vocab, 1, gl.xq, gl.xd, gl.logits, (size_t) c.vocab, nullptr,
                   1.0f};
    if (!iq::mv(&outj, 1, gl.s)) throw std::runtime_error("mtp: output failed");
    return gl.logits;
}

// ------------------------------ utilities ------------------------------

int Model::argmax_logits(const float* logits_dev) {
    Gpu& gl = gpus_.back();
    set_dev(gl.dev);
    k::argmax_f32(logits_dev, c_.vocab, gl.d_arg_val, gl.d_arg_idx, gl.d_arg_out, gl.s);
    CK(cudaMemcpyAsync(gl.h_arg_out, gl.d_arg_out, sizeof(int), cudaMemcpyDeviceToHost, gl.s));
    CK(cudaStreamSynchronize(gl.s));
    return *gl.h_arg_out;
}

TierStats Model::stats() const {
    TierStats st;
    for (const auto& gp : gpus_) {
        cudaSetDevice(gp.dev);
        CK(cudaMemcpyAsync(gp.h_stats, gp.fxs.stats, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, gp.s));
        CK(cudaStreamSynchronize(gp.s));
        st.picks += gp.h_stats[0];
        st.vram_hits += gp.h_stats[1];
        st.copied += gp.h_stats[2];
        st.zero_copy += gp.h_stats[3];
        st.cpu_lane += gp.h_stats[4];
        st.admitted += gp.h_stats[5];
        st.sf_fetch += gp.h_stats[7];
    }
    st.sf_lane = sf_lane_exp_;
    st.sf_lane_bytes = sf_lane_bytes_;
    st.sf_lane_ms = sf_lane_ms_;
    st.sf_fetch_bytes = sf_fetch_bytes_;
    st.sf_fetch_ms = sf_fetch_ms_;
    if (st.cpu_lane == 0) st.cpu_lane = cpu_lane_picks_;
    st.admitted += cpu_admitted_;
    st.ram_fetch = ram_fetch_picks_ + st.copied;
    st.ssd_fetch = ssd_fetch_picks_;
    st.graph_captures = graph_captures_;
    st.launches_per_tok = launches_per_tok_;
    st.promo_async_issued = pa_issued_;
    st.promo_async_switched = pa_switched_;
    st.promo_async_dropped = pa_dropped_;
    st.promo_async_no_buf = pa_no_buf_;
    st.lane_graph_windows = lg_windows_;
    st.lane_graph_served = lg_served_;
    st.lane_graph_timeouts = lg_timeouts_;
    st.lane_graph_stream_waits = lg_wait_stream_ ? 1 : 0;
    st.lane_graph_save_waits = lg_save_waits_;
    return st;
}

std::string Model::detokenize_one(int id) const {
    if (id < 0 || (size_t) id >= vocab_tokens_.size()) return "";
    return decode_gpt2_token(vocab_tokens_[(size_t) id]);
}

std::string Model::detokenize(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += detokenize_one(id);
    return out;
}


// ------------------------------ Vision (lent-VRAM arena, zero permanent VRAM) ------------------------------

const char* Model::vision_room() const {
    if (!vision_ || !vision_->loaded()) return "none";
    const Gpu& g0 = gpus_[0];
    if (g0.vram_pool != nullptr && g0.vram_pool_bytes >= vision_->max_room_bytes()) return "tail";
    return "free";
}

void Model::set_images(std::vector<Image> imgs) {
    images_ = std::move(imgs);
}

bool Model::encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& out_rows, std::string& err) {
    if (!vision_ || !vision_->loaded()) {
        err = "vision tower not loaded (pass --mmproj PATH)";
        return false;
    }
    sf_flush();   // (--sparse-fetch: every promotion to its end first)
    promo_async_switch(true);   // (the loan saves and later restores the slot owners: none may change meanwhile)
    Gpu& g0 = gpus_[0];
    set_dev(g0.dev);
    CK(cudaStreamSynchronize(g0.s));
    CK(cudaStreamSynchronize(g0.s_copy));

    const size_t need = vision_->room_of(width, height);
    uint8_t* lent = nullptr;
    size_t lent_bytes = 0;
    size_t cut = g0.vram_pool_bytes;
    struct RestoreLayer {
        Layer* l;
        std::vector<int> owners;
        int sl_first;
    };
    std::vector<RestoreLayer> to_restore;

    if (g0.vram_pool != nullptr && g0.vram_pool_bytes >= need) {
        cut = g0.vram_pool_bytes - need;
        bool can_lend = true;
        for (int il = std::max(g0.l0, c_.n_dense_lead); il < g0.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            if (l.n_res <= 0) continue;
            const size_t end_off = l.vram_pool_off + (size_t) l.n_res * l.blob;
            if (end_off <= cut) continue;
            if ((l.host_blobs == nullptr && !l.ssd_backed) || l.sparse) {
                can_lend = false;
                break;
            }
            const int sl_first = l.vram_pool_off >= cut ? 0 : (int) ((cut - l.vram_pool_off) / l.blob);
            RestoreLayer rl{&l, std::vector<int>((size_t) l.n_res, -1), sl_first};
            CK(cudaMemcpyAsync(rl.owners.data(), l.fl.owner, (size_t) l.n_res * sizeof(int), cudaMemcpyDeviceToHost, g0.s));
            to_restore.push_back(std::move(rl));
        }
        CK(cudaStreamSynchronize(g0.s));
        if (can_lend) {
            lent = g0.vram_pool + cut;
            lent_bytes = need;
        } else {
            to_restore.clear();
        }
    }

    const bool ok = vision_->encode(rgb, width, height, out_rows, err, lent, lent_bytes);

    // Restore every borrowed resident expert slot from host_blobs before any subsequent prefill/decode
    if (lent != nullptr && !to_restore.empty()) {
        set_dev(g0.dev);
        for (const auto& rl : to_restore) {
            Layer& l = *rl.l;
            for (int sl = rl.sl_first; sl < l.n_res; ++sl) {
                const int e = rl.owners[(size_t) sl];
                if (e >= 0 && e < c_.n_expert) {
                    if (l.host_blobs != nullptr) {
                        CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) e * l.blob, l.blob,
                                           cudaMemcpyHostToDevice, g0.s));
                    } else {
                        std::vector<uint8_t> tmp(l.blob);
                        if (read_expert_blob(l, e, tmp.data())) {
                            CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, tmp.data(), l.blob,
                                               cudaMemcpyHostToDevice, g0.s));
                            CK(cudaStreamSynchronize(g0.s));
                        }
                    }
                }
            }
        }
        CK(cudaStreamSynchronize(g0.s));
    }
    return ok;
}


// ------------------------------ VLEND / VRECLAIM (Serve Contract) ------------------------------

bool Model::vlend(size_t& lent_mib, std::string& err) {
    lent_mib = 0;
    if (!vision_ || !vision_->loaded()) {
        err = "no vision tower loaded (text-only start)";
        return false;
    }
    if (vlent_) {
        lent_mib = vision_->max_room_bytes() >> 20;
        return true;
    }
    sf_flush();   // (--sparse-fetch: every promotion to its end first)
    promo_async_switch(true);   // (the loan saves and later restores the slot owners: none may change meanwhile)
    Gpu& g0 = gpus_[0];
    set_dev(g0.dev);
    CK(cudaStreamSynchronize(g0.s));
    CK(cudaStreamSynchronize(g0.s_copy));
    const size_t need = vision_->max_room_bytes();
    vlend_saved_.clear();
    if (g0.vram_pool != nullptr && g0.vram_pool_bytes >= need) {
        const size_t cut = g0.vram_pool_bytes - need;
        for (int il = std::max(g0.l0, c_.n_dense_lead); il < g0.l1; ++il) {
            Layer& l = layers_[(size_t) il];
            if (l.n_res <= 0) continue;
            const size_t end_off = l.vram_pool_off + (size_t) l.n_res * l.blob;
            if (end_off <= cut) continue;
            if (l.sparse) {   // (its VRAM experts are not in RAM: they could not be put back)
                vlend_saved_.clear();
                err = "host-sparse: the picture's room reaches a layer whose VRAM experts are not kept in RAM";
                return false;
            }
            const int sl_first = l.vram_pool_off >= cut ? 0 : (int) ((cut - l.vram_pool_off) / l.blob);
            VlendSaved vs{&l, std::vector<int>((size_t) l.n_res, -1), sl_first};
            CK(cudaMemcpyAsync(vs.owners.data(), l.fl.owner, (size_t) l.n_res * sizeof(int), cudaMemcpyDeviceToHost, g0.s));
            vlend_saved_.push_back(std::move(vs));
        }
        CK(cudaStreamSynchronize(g0.s));
    }
    vlent_ = true;
    lent_mib = need >> 20;
    return true;
}

bool Model::vreclaim(std::string& err) {
    (void) err;
    if (!vlent_) return true;
    promo_async_switch(true);
    sf_flush();
    Gpu& g0 = gpus_[0];
    set_dev(g0.dev);
    for (const auto& vs : vlend_saved_) {
        Layer& l = *vs.l;
        for (int sl = vs.sl_first; sl < l.n_res; ++sl) {
            const int e = vs.owners[(size_t) sl];
            if (e >= 0 && e < c_.n_expert) {
                if (l.host_blobs != nullptr) {
                    CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, l.host_blobs + (size_t) e * l.blob, l.blob,
                                       cudaMemcpyHostToDevice, g0.s));
                } else {
                    std::vector<uint8_t> tmp(l.blob);
                    if (read_expert_blob(l, e, tmp.data())) {
                        CK(cudaMemcpyAsync(l.fl.vram + (size_t) sl * l.blob, tmp.data(), l.blob,
                                           cudaMemcpyHostToDevice, g0.s));
                        CK(cudaStreamSynchronize(g0.s));
                    }
                }
            }
        }
    }
    CK(cudaStreamSynchronize(g0.s));
    vlend_saved_.clear();
    vlent_ = false;
    return true;
}

// ------------------------------ Persistent KDA + MLA Restore Points ------------------------------

size_t Model::kda_snapshot_bytes() const {
    const Config& c = c_;
    size_t n_kda = 0;
    for (int il = 0; il < c.n_layers; ++il)
        if (c.kda[il]) ++n_kda;
    const size_t st_elems = (size_t) c.n_head * (size_t) c.kda_head * (size_t) c.kda_head;
    const size_t cs_elems = (size_t) 3 * (size_t) c.d_inner() * (size_t) (c.d_conv - 1);
    return n_kda * (st_elems + cs_elems) * sizeof(float);
}

bool Model::prefill_cuts_ok() const {
    return !gpus_.empty() && o_.prefill_chunk > 1 && o_.seam_dir.empty() && images_.empty() && rope_delta_ == 0;
}

void Model::save_kda_snapshot(KdaSnapshot& snap, const std::vector<int>& tokens,
                              const std::vector<std::pair<int64_t, uint64_t>>& pics, CutCapture* from,
                              bool with_mla) const {
    const Config& c = c_;
    const size_t st_elems = (size_t) c.n_head * (size_t) c.kda_head * (size_t) c.kda_head;
    const size_t cs_elems = (size_t) 3 * (size_t) c.d_inner() * (size_t) (c.d_conv - 1);
    const size_t lat_row_b = o_.kv_q8 ? (size_t) c.kv_lora + (size_t) (c.kv_lora / 32) * 2
                                      : (size_t) c.kv_lora * sizeof(uint16_t);
    const size_t n_tok = tokens.size();
    snap.tokens = tokens;
    snap.pics = pics;
    snap.rope_delta = from != nullptr ? from->rope_delta : rope_delta_;
    snap.kv_q8 = o_.kv_q8;
    size_t ki = 0;
    if (from != nullptr && (!from->taken || from->states.size() != restore_expect_.n_kda_layers ||
                            from->convs.size() != restore_expect_.n_kda_layers))
        throw std::logic_error("save_kda_snapshot: incomplete cut capture");
    snap.states.clear();
    snap.convs.clear();
    snap.mla_lat.clear();
    snap.mla_kpe.clear();
    for (int il = 0; il < c.n_layers; ++il) {
        const Layer& l = layers_[(size_t) il];
        const Gpu& gp = gpus_[(size_t) l.dev_idx];
        cudaSetDevice(gp.dev);
        if (l.kda && from != nullptr) {
            // (copied out during the pass, after the chunk that ends at this cut)
            snap.states.push_back(std::move(from->states[ki]));
            snap.convs.push_back(std::move(from->convs[ki]));
            ++ki;
        } else if (l.kda) {
            std::vector<float> sv(st_elems), cv(cs_elems);
            CK(cudaMemcpyAsync(sv.data(), l.state, st_elems * sizeof(float), cudaMemcpyDeviceToHost, gp.s));
            CK(cudaMemcpyAsync(cv.data(), l.conv_state, cs_elems * sizeof(float), cudaMemcpyDeviceToHost, gp.s));
            snap.states.push_back(std::move(sv));
            snap.convs.push_back(std::move(cv));
        } else if (n_tok > 0 && with_mla) {
            std::vector<uint8_t> lv(n_tok * lat_row_b);
            std::vector<uint16_t> kv(n_tok * (size_t) c.n_rot);
            CK(cudaMemcpyAsync(lv.data(), l.lat, lv.size(), cudaMemcpyDeviceToHost, gp.s));
            CK(cudaMemcpyAsync(kv.data(), l.k_pe, kv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, gp.s));
            snap.mla_lat.push_back(std::move(lv));
            snap.mla_kpe.push_back(std::move(kv));
        }
    }
    for (const auto& gp : gpus_) {
        cudaSetDevice(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }
}

void Model::restore_kda_snapshot(const KdaSnapshot& snap) {
    ++rows_epoch_;   // (before any check: whatever happens below, the rows are no longer what they were)
    const Config& c = c_;
    const size_t st_elems = (size_t) c.n_head * (size_t) c.kda_head * (size_t) c.kda_head;
    const size_t cs_elems = (size_t) 3 * (size_t) c.d_inner() * (size_t) (c.d_conv - 1);
    std::string reason;
    if (!sys::validate_snapshot_against_expect(snap, restore_expect_, reason))
        throw std::runtime_error("restore_kda_snapshot: " + reason);
    if (snap.kv_q8 != o_.kv_q8 || snap.states.size() != restore_expect_.n_kda_layers ||
        snap.convs.size() != restore_expect_.n_kda_layers) {
        throw std::runtime_error("restore_kda_snapshot: layer or KV format mismatch");
    }
    for (size_t i = 0; i < snap.states.size(); ++i) {
        if (snap.states[i].size() != st_elems || snap.convs[i].size() != cs_elems)
            throw std::runtime_error("restore_kda_snapshot: KDA buffer size mismatch");
    }
    size_t ki = 0, mi = 0;
    for (int il = 0; il < c.n_layers; ++il) {
        Layer& l = layers_[(size_t) il];
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        if (l.kda) {
            CK(cudaMemcpyAsync(l.state, snap.states[ki].data(), st_elems * sizeof(float), cudaMemcpyHostToDevice, gp.s));
            CK(cudaMemcpyAsync(l.conv_state, snap.convs[ki].data(), cs_elems * sizeof(float), cudaMemcpyHostToDevice, gp.s));
            ++ki;
        } else {
            CK(cudaMemcpyAsync(l.lat, snap.mla_lat[mi].data(), snap.mla_lat[mi].size(), cudaMemcpyHostToDevice, gp.s));
            CK(cudaMemcpyAsync(l.k_pe, snap.mla_kpe[mi].data(), snap.mla_kpe[mi].size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, gp.s));
            ++mi;
        }
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }
    rope_delta_ = snap.rope_delta;
    images_.clear();
    mtp_done_ = 0;
    mtp_tokens_ = snap.tokens;
}

void Model::copy_mla_rows(std::vector<std::vector<uint8_t>>& lat, std::vector<std::vector<uint16_t>>& kpe, size_t t0,
                          size_t t1) const {
    const Config& c = c_;
    const size_t lat_row_b = o_.kv_q8 ? (size_t) c.kv_lora + (size_t) (c.kv_lora / 32) * 2
                                      : (size_t) c.kv_lora * sizeof(uint16_t);
    const size_t kpe_row = (size_t) c.n_rot;
    const size_t n = t1 > t0 ? t1 - t0 : 0;
    // (resize, not assign: a block's buffers come allocated at their size from the store - kept, not made twice;
    // every byte is overwritten below)
    lat.resize(restore_expect_.n_mla_layers);
    kpe.resize(restore_expect_.n_mla_layers);
    size_t mi = 0;
    for (int il = 0; il < c.n_layers && mi < lat.size(); ++il) {
        const Layer& l = layers_[(size_t) il];
        if (l.kda) continue;
        const Gpu& gp = gpus_[(size_t) l.dev_idx];
        cudaSetDevice(gp.dev);
        lat[mi].resize(n * lat_row_b);
        kpe[mi].resize(n * kpe_row);
        if (n > 0) {
            CK(cudaMemcpyAsync(lat[mi].data(), (const uint8_t*) l.lat + t0 * lat_row_b, n * lat_row_b,
                               cudaMemcpyDeviceToHost, gp.s));
            CK(cudaMemcpyAsync(kpe[mi].data(), l.k_pe + t0 * kpe_row, n * kpe_row * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, gp.s));
        }
        ++mi;
    }
    for (const auto& gp : gpus_) {
        cudaSetDevice(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }
}

void Model::restore_kda_snapshot_blocks(const KdaSnapshot& snap, const std::vector<MlaRowSpan>& spans) {
    ++rows_epoch_;   // (before any check: whatever happens below, the rows are no longer what they were)
    const Config& c = c_;
    const size_t st_elems = (size_t) c.n_head * (size_t) c.kda_head * (size_t) c.kda_head;
    const size_t cs_elems = (size_t) 3 * (size_t) c.d_inner() * (size_t) (c.d_conv - 1);
    const size_t lat_row_b = o_.kv_q8 ? (size_t) c.kv_lora + (size_t) (c.kv_lora / 32) * 2
                                      : (size_t) c.kv_lora * sizeof(uint16_t);
    const size_t kpe_row = (size_t) c.n_rot;
    std::string reason;
    if (!sys::validate_snapshot_kda(snap, restore_expect_, reason))
        throw std::runtime_error("restore_kda_snapshot: " + reason);
    if (snap.kv_q8 != o_.kv_q8 || snap.states.size() != restore_expect_.n_kda_layers ||
        snap.convs.size() != restore_expect_.n_kda_layers) {
        throw std::runtime_error("restore_kda_snapshot: layer or KV format mismatch");
    }
    for (size_t i = 0; i < snap.states.size(); ++i) {
        if (snap.states[i].size() != st_elems || snap.convs[i].size() != cs_elems)
            throw std::runtime_error("restore_kda_snapshot: KDA buffer size mismatch");
    }
    // the spans are the point's rows in token order, whole, and each layer's buffers are exactly its rows
    size_t at = 0;
    for (const MlaRowSpan& s : spans) {
        if (s.lat == nullptr || s.kpe == nullptr || s.t0 != at || s.t1 < s.t0 || s.t1 > snap.tokens.size() ||
            s.lat->size() != restore_expect_.n_mla_layers || s.kpe->size() != restore_expect_.n_mla_layers)
            throw std::runtime_error("restore_kda_snapshot: the row spans do not cover the point");
        for (uint32_t i = 0; i < restore_expect_.n_mla_layers; ++i) {
            if ((*s.lat)[i].size() != (s.t1 - s.t0) * lat_row_b || (*s.kpe)[i].size() != (s.t1 - s.t0) * kpe_row)
                throw std::runtime_error("restore_kda_snapshot: a row span's buffers are not its rows");
        }
        at = s.t1;
    }
    if (at != snap.tokens.size()) throw std::runtime_error("restore_kda_snapshot: the row spans stop short");
    size_t ki = 0, mi = 0;
    for (int il = 0; il < c.n_layers; ++il) {
        Layer& l = layers_[(size_t) il];
        Gpu& gp = gpus_[(size_t) l.dev_idx];
        set_dev(gp.dev);
        if (l.kda) {
            CK(cudaMemcpyAsync(l.state, snap.states[ki].data(), st_elems * sizeof(float), cudaMemcpyHostToDevice, gp.s));
            CK(cudaMemcpyAsync(l.conv_state, snap.convs[ki].data(), cs_elems * sizeof(float), cudaMemcpyHostToDevice, gp.s));
            ++ki;
        } else {
            for (const MlaRowSpan& s : spans) {
                const size_t n = s.t1 - s.t0;
                if (n == 0) continue;
                CK(cudaMemcpyAsync((uint8_t*) l.lat + s.t0 * lat_row_b, (*s.lat)[mi].data(), n * lat_row_b,
                                   cudaMemcpyHostToDevice, gp.s));
                CK(cudaMemcpyAsync(l.k_pe + s.t0 * kpe_row, (*s.kpe)[mi].data(), n * kpe_row * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, gp.s));
            }
            ++mi;
        }
    }
    for (auto& gp : gpus_) {
        set_dev(gp.dev);
        CK(cudaStreamSynchronize(gp.s));
    }
    rope_delta_ = snap.rope_delta;
    images_.clear();
    mtp_done_ = 0;
    mtp_tokens_ = snap.tokens;
}

bool Model::save_restore_disk(const KdaSnapshot& snap, const std::string& dir, std::string& err) const {
    if (dir.empty() || snap.tokens.empty() || snap.mla_lat.empty()) return false;
    const uint64_t cap_b = (uint64_t) o_.restore_dir_max_mb * (1ULL << 20);
    return sys::save_restore_file(snap, restore_expect_, dir, cap_b, err);
}

bool Model::load_restore_disk(const std::string& dir, std::vector<KdaSnapshot>& out,
                              std::vector<std::string>* skipped_logs) const {
    if (dir.empty()) return false;
    const uint64_t cap_b = (uint64_t) o_.restore_dir_max_mb * (1ULL << 20);
    return sys::load_restore_dir(dir, restore_expect_, cap_b, out, skipped_logs) > 0;
}

}  // namespace ling
