#include <filesystem>
#include <sstream>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <deque>
#include <csignal>
#include <condition_variable>
#include <atomic>
#include <fstream>
#include <cstring>
// src/ling/ling_main.cu - maya-ling CLI for Ling-3.2-air (bailingmoe3).
#include "ling_cuts.hpp"
#include "ling_drafting.hpp"
#include "ling_spec_helpers.hpp"
#include <climits>
#include "ling_model.hpp"
#include "ling_parity.hpp"
#include "ling_snapring.hpp"
#include "ling_sample.hpp"
#include "ling_sys.hpp"
#include "ds4_watchdog.hpp"

#include "hy4_kernels.cuh"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <numeric>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int> parse_ints(const std::string& buf) {
    std::vector<int> ids;
    const char* p = buf.c_str();
    while (*p != '\0') {
        if (*p == '-' || std::isdigit((unsigned char) *p)) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end != p) {
                ids.push_back((int) v);
                p = end;
                continue;
            }
        }
        ++p;
    }
    return ids;
}

std::vector<int> read_ids(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string buf((size_t) std::max(0L, sz), '\0');
    if (sz > 0) {
        const size_t got = std::fread(buf.data(), 1, (size_t) sz, f);
        buf.resize(got);
    }
    std::fclose(f);
    return parse_ints(buf);
}

// Run a subprocess directly via argument-list execvp (no shell interpolation, safe with quotes and $(...)).
static bool run_argv_exec(const std::vector<std::string>& argv, std::string* captured_stdout, bool quiet_stderr,
                          int& exit_code, std::string& err) {
    exit_code = -1;
    if (argv.empty() || argv[0].empty()) {
        err = "empty argv";
        return false;
    }
#if defined(_WIN32)
    (void) captured_stdout;
    (void) quiet_stderr;
    err = "subprocess exec is not supported on Windows; pass --prompt-ids / --mmi1 directly";
    return false;
#else
    int pipefd[2] = {-1, -1};
    if (captured_stdout != nullptr) {
        captured_stdout->clear();
        if (::pipe(pipefd) != 0) {
            err = std::string("pipe failed: ") + std::strerror(errno);
            return false;
        }
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        if (pipefd[0] >= 0) ::close(pipefd[0]);
        if (pipefd[1] >= 0) ::close(pipefd[1]);
        err = std::string("fork failed: ") + std::strerror(e);
        return false;
    }
    if (pid == 0) {
        if (pipefd[0] >= 0) ::close(pipefd[0]);
        if (pipefd[1] >= 0) {
            (void) ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
        }
        if (quiet_stderr) {
            const int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                (void) ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
        }
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }
    if (pipefd[1] >= 0) ::close(pipefd[1]);
    if (pipefd[0] >= 0) {
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof buf);
            if (n > 0) {
                captured_stdout->append(buf, (size_t) n);
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
        ::close(pipefd[0]);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            err = std::string("waitpid failed: ") + std::strerror(errno);
            return false;
        }
    }
    if (WIFEXITED(status)) {
        exit_code = WEXITSTATUS(status);
        return true;
    }
    err = "child terminated by signal";
    return false;
#endif
}

std::vector<int> tokenize(const std::string& bin, const std::string& gguf, const std::string& text) {
    std::string out, err;
    int rc = -1;
    if (!run_argv_exec({bin, "--ids", "-m", gguf, "-p", text}, &out, true, rc, err)) {
        throw std::runtime_error("cannot run " + bin + ": " + err);
    }
    if (rc != 0) throw std::runtime_error(bin + " failed - use --prompt-ids");
    std::vector<int> ids = parse_ints(out);
    if (ids.empty()) throw std::runtime_error(bin + " returned no ids - use --prompt-ids");
    return ids;
}

int sample_host(std::vector<float>& logits, float temp, int top_k, float top_p, std::mt19937& rng) {
    const int V = (int) logits.size();
    if (temp <= 0.0f) return (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<int> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        idx.resize((size_t) k);
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
    const float max_l = logits[(size_t) idx[0]];
    std::vector<float> probs((size_t) k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp((logits[(size_t) idx[(size_t) i]] - max_l) / temp);
        sum += probs[(size_t) i];
    }
    for (int i = 0; i < k; ++i) probs[(size_t) i] = (float) (probs[(size_t) i] / sum);
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 1;
        for (int i = 0; i < k; ++i) {
            cum += probs[(size_t) i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        probs.resize((size_t) keep);
        idx.resize((size_t) keep);
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return idx[(size_t) dist(rng)];
}

void print_mem(const std::vector<int>& gpus) {
    for (int d : gpus) {
        cudaSetDevice(d);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            std::fprintf(stderr, "GPU%d VRAM: %.2f / %.2f GiB used\n", d,
                         (double) (tot - fr) / (double) (1ULL << 30), (double) tot / (double) (1ULL << 30));
        }
    }
#ifdef __linux__
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        double rss_gib = 0.0, hwm_gib = 0.0;
        while (std::fgets(line, sizeof line, f)) {
            unsigned long kb = 0;
            if (std::sscanf(line, "VmRSS: %lu kB", &kb) == 1) rss_gib = (double) kb / (1024.0 * 1024.0);
            if (std::sscanf(line, "VmHWM: %lu kB", &kb) == 1) hwm_gib = (double) kb / (1024.0 * 1024.0);
        }
        std::fclose(f);
        if (rss_gib > 0.0) std::fprintf(stderr, "Host RAM: %.2f GiB RSS (peak %.2f GiB)\n", rss_gib, hwm_gib);
    }
#elif defined(_WIN32)
    {   // (Windows: the working set and its peak - the same line)
        PROCESS_MEMORY_COUNTERS pm{};
        pm.cb = sizeof pm;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pm, pm.cb) && pm.WorkingSetSize > 0)
            std::fprintf(stderr, "Host RAM: %.2f GiB RSS (peak %.2f GiB)\n",
                         (double) pm.WorkingSetSize / (double) (1ULL << 30),
                         (double) pm.PeakWorkingSetSize / (double) (1ULL << 30));
    }
#endif
}

}  // namespace


#ifdef _WIN32
#include <io.h>
static long ling_read_stdin(char* buf, size_t n) { return (long) _read(0, buf, (unsigned) n); }
#else
static long ling_read_stdin(char* buf, size_t n) { return (long) ::read(0, buf, n); }
#endif

struct CliPic {
    int64_t start = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
    uint64_t hash = 0;
};

// Cap total raw RGB bytes across all pictures in a single request (256 MiB ~= twenty-one 2048x2048 images).
static constexpr size_t kMaxRequestPicBytes = 256ULL << 20;

static bool path_within_temp_dir(const std::string& path, std::string& err) {
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path(), ec);
    if (ec) {
        err = "cannot resolve temp directory";
        return false;
    }
    const std::filesystem::path target = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
    if (ec) {
        err = path + ": cannot resolve picture path";
        return false;
    }
    auto bi = base.begin(), ti = target.begin();
    for (; bi != base.end(); ++bi, ++ti) {
        if (ti == target.end() || *bi != *ti) {
            err = path + ": GENI picture file must reside inside temp directory";
            return false;
        }
    }
    return true;
}

static bool read_mmi1_file(const std::string& path, std::vector<CliPic>& out, std::string& err,
                           bool restrict_temp = false) {
    out.clear();
    if (restrict_temp && !path_within_temp_dir(path, err)) return false;
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t n = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "MMI1", 4) != 0 || !f.read((char*) &n, 4) || n < 0 || n > 4096) {
        err = path + ": invalid MMI1 picture file";
        return false;
    }
    size_t total_bytes = 0;
    for (int i = 0; i < n; ++i) {
        CliPic q;
        int64_t st = 0;
        int32_t wh[2] = {0, 0};
        if (!f.read((char*) &st, 8) || !f.read((char*) wh, 8) || wh[0] <= 0 || wh[1] <= 0 ||
            (int64_t) wh[0] * (int64_t) wh[1] > (1LL << 26)) {
            err = path + ": invalid or truncated picture " + std::to_string(i);
            return false;
        }
        const uint64_t px = (uint64_t) wh[0] * (uint64_t) wh[1];
        const uint64_t pic_bytes_u64 = px * 3ULL;
        if (pic_bytes_u64 > (uint64_t) (kMaxRequestPicBytes - total_bytes)) {
            err = path + ": total picture bytes exceed limit (" + std::to_string(kMaxRequestPicBytes >> 20) + " MiB)";
            return false;
        }
        total_bytes += (size_t) pic_bytes_u64;
        q.start = st;
        q.width = wh[0];
        q.height = wh[1];
        q.rgb.resize((size_t) pic_bytes_u64);
        if (!f.read((char*) q.rgb.data(), (std::streamsize) q.rgb.size())) {
            err = path + ": truncated pixel data for picture " + std::to_string(i);
            return false;
        }
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const uint8_t* b, size_t k) { for (size_t j = 0; j < k; ++j) h = (h ^ b[j]) * 1099511628211ull; };
        mix((const uint8_t*) wh, 8);
        mix(q.rgb.data(), q.rgb.size());
        q.hash = h;
        out.push_back(std::move(q));
    }
    return true;
}

static bool read_ppm_or_image(const std::string& path, const ling::VisionGeo& g, CliPic& out, std::string& err) {
    // Fast native binary PPM (P6) reader; falls back to Python Pillow bicubic smart-resize via direct execvp (no shell).
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open image: " + path;
        return false;
    }
    char m[2] = {};
    f.read(m, 2);
    if (m[0] == 'P' && m[1] == '6') {
        auto next_tok = [&]() -> std::string {
            std::string s;
            char ch;
            while (f.get(ch)) {
                if (ch == '#') {
                    while (f.get(ch) && ch != '\n') {}
                } else if (!std::isspace((unsigned char) ch)) {
                    s.push_back(ch);
                    break;
                }
            }
            while (f.get(ch) && !std::isspace((unsigned char) ch)) s.push_back(ch);
            return s;
        };
        const int w = std::atoi(next_tok().c_str());
        const int h = std::atoi(next_tok().c_str());
        const int mv = std::atoi(next_tok().c_str());
        if (w <= 0 || h <= 0 || mv != 255) {
            err = path + ": invalid P6 PPM header";
            return false;
        }
        const uint64_t pic_bytes_u64 = (uint64_t) w * (uint64_t) h * 3ULL;
        if ((uint64_t) w * (uint64_t) h > (1ULL << 26) || pic_bytes_u64 > (uint64_t) kMaxRequestPicBytes) {
            err = path + ": picture bytes exceed limit (" + std::to_string(kMaxRequestPicBytes >> 20) + " MiB)";
            return false;
        }
        out.width = w;
        out.height = h;
        out.rgb.resize((size_t) pic_bytes_u64);
        if (!f.read((char*) out.rgb.data(), (std::streamsize) out.rgb.size())) {
            err = path + ": truncated P6 PPM";
            return false;
        }
        return true;
    }
    f.close();
#if defined(_WIN32)
    err = "non-PPM --image decoding is not supported on Windows; pass a factor-32 P6 PPM / MMI1 file";
    return false;
#else
    std::string tmpl = (std::filesystem::temp_directory_path() / "ling_img_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    const int tmp_fd = ::mkstemp(tmpl_buf.data());
    if (tmp_fd < 0) {
        err = std::string("cannot create temp image file: ") + std::strerror(errno);
        return false;
    }
    ::close(tmp_fd);
    const std::string tmp(tmpl_buf.data());
    struct TempGuard {
        std::string p;
        ~TempGuard() { if (!p.empty()) std::remove(p.c_str()); }
    } tmp_guard{tmp};

    const char* py_code =
        "import math,struct,sys; from PIL import Image,ImageOps; "
        "im=ImageOps.exif_transpose(Image.open(sys.argv[1])); "
        "bg=Image.new('RGB',im.size,(255,255,255)); "
        "im=Image.alpha_composite(bg.convert('RGBA'),im.convert('RGBA')).convert('RGB') if im.mode in ('RGBA','LA','PA') else im.convert('RGB'); "
        "h,w=im.height,im.width; f=int(sys.argv[3]); mn,mx=int(sys.argv[4]),int(sys.argv[5]); "
        "rh=max(f,round(h/f)*f); rw=max(f,round(w/f)*f); "
        "s=math.sqrt(mx/(h*w)) if rh*rw>mx else (math.sqrt(mn/(h*w)) if rh*rw<mn else 1.0); "
        "rh=max(f,(math.floor(h*s/f) if rh*rw>mx else math.ceil(h*s/f))*f) if s!=1.0 else rh; "
        "rw=max(f,(math.floor(w*s/f) if rh*rw>mx else math.ceil(w*s/f))*f) if s!=1.0 else rw; "
        "im=im.resize((rw,rh),Image.BICUBIC) if (rw,rh)!=im.size else im; "
        "open(sys.argv[2],'wb').write(struct.pack('<4siqii',b'MMI1',1,0,rw,rh)+im.tobytes())";
    const char* py_exe = std::getenv("LING_PYTHON");
    const std::string py_bin = (py_exe && *py_exe) ? std::string(py_exe) : std::string("python3");
    int rc = -1;
    std::string exec_err;
    if (!run_argv_exec({py_bin, "-c", py_code, path, tmp, std::to_string(g.factor()),
                        std::to_string(g.min_pixels), std::to_string(g.max_pixels)},
                       nullptr, false, rc, exec_err) ||
        rc != 0) {
        err = "image decode failed (install Pillow or pass a factor-32 P6 PPM / MMI1 file)";
        return false;
    }
    std::vector<CliPic> pics;
    const bool ok = read_mmi1_file(tmp, pics, err);
    if (!ok || pics.empty()) return false;
    out = std::move(pics[0]);
    return true;
#endif
}



namespace {

static std::atomic<bool> g_sig_quit{false};
static std::atomic<bool> g_wd_busy{false};
static std::atomic<uint64_t> g_wd_beats{0};
static std::atomic<const char*> g_wd_stage{"idle"};

static void ling_sig_handler(int) {
    g_sig_quit.store(true);
}

static void beat(const char* stage = nullptr) {
    if (stage != nullptr) g_wd_stage.store(stage);
    g_wd_beats.fetch_add(1, std::memory_order_relaxed);
}

static void log_env_settings() {
    // Only variables something reads: the CUDA runtime reads CUDA_VISIBLE_DEVICES, the rest are read with getenv in
    // src/ling (the cache and drafting are the --kv / --drafting flags; MAYA_ENGINE_QUIT_S is the server's).
    // serve/test_ling_shared.py checks that every name here is read.
    static const char* kVars[] = {
        "CUDA_VISIBLE_DEVICES", "LING_PROFILE", "LING_PROFILE_READONLY", "LING_CAL_FILE", "LING_SEAM_DIR",
        "LING_WATCHDOG_S", "LING_PYTHON", "LING_SAMPLE_CHECK", "LING_PROF", "LING_TRACE", "LING_TRACE_MAX_MB",
        "LING_PROMPT_SPLIT"
    };
    std::ostringstream os;
    os << "ling env:";
    for (const char* k : kVars) {
        const char* v = std::getenv(k);
        os << " " << k << "=" << (v && *v ? v : "<unset>");
    }
    std::fprintf(stderr, "%s\n", os.str().c_str());
}

struct DraftDecision {
    bool use_mtp = false;
    bool use_lookup = true;
    int base_k = 1;
    int max_k = 2;
    float cum_min = 0.25f;
    double gain_pct = 0.0;
};

// Calibrate drafting once per PC on 3 short synthetic probes (chat / code / tool-call) and persist in keyed cal file.
static DraftDecision calibrate_drafting(ling::Model& model, bool force_recal) {
    DraftDecision dec;
    dec.use_lookup = true;
    if (!model.has_mtp() || model.opts().repeatable) {
        dec.use_mtp = false;
        return dec;
    }
    const std::string& cf = model.cal_file();
    const std::string& ck = model.cal_key();
    if (!force_recal && !cf.empty()) {
        auto rec = ling::sys::cal_load(cf, ck);
        if (rec.count("draft_mtp") && rec.count("draft_gain")) {
            dec.use_mtp = (rec["draft_mtp"] == "1");
            dec.base_k = rec.count("draft_k") ? std::max(1, std::atoi(rec["draft_k"].c_str())) : 1;
            dec.max_k = std::min(ling::Model::kMaxWin - 1, dec.base_k + 1);
            dec.gain_pct = std::atof(rec["draft_gain"].c_str());
            std::fprintf(stderr, "ling draft-cal: cached mtp=%d base_k=%d gain=%+.1f%% lookup=1 (key=%s)\n",
                         dec.use_mtp ? 1 : 0, dec.base_k, dec.gain_pct, ck.c_str());
            return dec;
        }
    }
    const int V = model.cfg().vocab;
    // 3 short domain probes (chat / code / tool-call style token patterns)
    const std::vector<std::vector<int>> probes = {
        {1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100},
        {1, 150, 250, 350, 450, 150, 250, 350, 450, 550, 650, 750},
        {1, 120, 220, 320, 420, 520, 620, 720, 820, 920, 1020, 1120},
    };
    auto time_mode = [&](int mk) -> double {
        double tot_s = 0.0;
        int tot_tok = 0;
        for (const auto& raw : probes) {
            std::vector<int> pr;
            for (int x : raw) pr.push_back(x % std::max(16, V - 16));
            model.reset();
            const float* lg = model.prefill(pr.data(), (int) pr.size(), 0);
            int cur = model.argmax_logits(lg);
            int pos = (int) pr.size();
            const auto t0 = std::chrono::steady_clock::now();
            int prod = 0;
            std::vector<int> dr;
            std::vector<float> cfv;
            while (prod < 16 && pos < model.max_ctx() - 2) {
                if (mk == 0) {
                    lg = model.step(cur, pos++);
                    cur = model.argmax_logits(lg);
                    ++prod;
                } else {
                    model.mtp_draft(cur, pos, mk, 0.45f, dr, cfv, 0.25f, 0.25f);
                    const int K = (int) dr.size();
                    if (K == 0) {
                        lg = model.step(cur, pos++);
                        cur = model.argmax_logits(lg);
                        ++prod;
                    } else {
                        int wt[ling::Model::kMaxWin];
                        wt[0] = cur;
                        for (int i = 0; i < K; ++i) wt[1 + i] = dr[(size_t) i];
                        const float* wl = model.step_window(wt, 1 + K, pos);
                        int pred[ling::Model::kMaxWin];
                        model.argmax_rows(wl, 1 + K, pred);
                        int kept = 0;
                        while (kept < K && pred[kept] == dr[(size_t) kept]) ++kept;
                        model.commit_window(1 + kept, 1 + K, pos, wt);
                        pos += 1 + kept;
                        prod += 1 + kept;
                        cur = pred[kept];
                    }
                }
            }
            tot_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            tot_tok += prod;
        }
        model.reset();
        return tot_s > 0.0 ? (double) tot_tok / tot_s : 0.0;
    };
    const double tps0 = time_mode(0);
    const double tps1 = time_mode(1);
    const double tps2 = time_mode(2);
    const double best_mtp = std::max(tps1, tps2);
    const double gain = tps0 > 0.0 ? 100.0 * (best_mtp - tps0) / tps0 : 0.0;
    dec.gain_pct = gain;
    dec.use_mtp = (gain >= 3.0);
    dec.base_k = (tps2 > tps1 * 1.02) ? 2 : 1;
    dec.max_k = std::min(ling::Model::kMaxWin - 1, dec.base_k + 1);
    if (!cf.empty()) {
        auto rec = ling::sys::cal_load(cf, ck);
        char gb[32];
        std::snprintf(gb, sizeof gb, "%.2f", gain);
        rec["draft_mtp"] = dec.use_mtp ? "1" : "0";
        rec["draft_k"] = std::to_string(dec.base_k);
        rec["draft_gain"] = gb;
        ling::sys::cal_save(cf, ck, rec);
    }
    std::fprintf(stderr, "ling draft-cal: measured none=%.2f mtp1=%.2f mtp2=%.2f t/s -> gain=%+.1f%% keep_mtp=%d base_k=%d\n",
                 tps0, tps1, tps2, gain, dec.use_mtp ? 1 : 0, dec.base_k);
    return dec;
}

}  // namespace

namespace {

struct ServeLines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::atomic<bool> stop{false};
    std::atomic<bool> wrap{false};
    bool eof = false;

    void start() {
        std::thread([this] {
            std::string buf;
            char chunk[4096];
            for (;;) {
                const long n = ling_read_stdin(chunk, sizeof chunk);
                if (n <= 0) break;
                buf.append(chunk, (size_t) n);
                for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                    std::string l = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                        stop.store(true);
                        continue;
                    }
                    if (l == "WRAP") {
                        wrap.store(true);
                        continue;
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back(std::move(l));
                    cv.notify_one();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        }).detach();
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        while (q.empty() && !eof && !g_sig_quit.load()) {
            cv.wait_for(lk, std::chrono::milliseconds(50));
        }
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

struct ServeReq {
    int max_new = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    uint64_t seed = 0;
    int pen_n = 64;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
    int64_t think_budget = 0;
    int think_end = -1;
    int spec = -2;         // -2 = inherit default, 0 = off, >0 = fixed, -1 = auto
    int suffix_draft = -1; // -1 = inherit default, 0 = off, 1 = on
    float spec_cum = -1.0f;
    std::vector<size_t> marks;
    size_t shared_mark = 0;
    size_t tail_mark = 0;
    std::string file;
    std::vector<int> ids;

    // the request's sampling as the sampler takes it (ling_sample.hpp)
    ling::sample::Params samp() const {
        ling::sample::Params p;
        p.temperature = temperature;
        p.top_p = top_p;
        p.min_p = min_p;
        p.top_k = top_k;
        p.pen_n = pen_n;
        p.pen_repeat = pen_repeat;
        p.pen_freq = pen_freq;
        p.pen_present = pen_present;
        return p;
    }
};

static bool parse_serve_gen(const std::string& line, ServeReq& r) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    std::istringstream is(line.substr(geni ? 5 : 4));
    if (!(is >> r.max_new)) return false;
    for (std::string tok; is >> tok;) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (geni && r.file.empty()) {
                r.file = tok;
                continue;
            }
            auto push_id = [&](const std::string& s_id) -> bool {
                if (s_id.empty()) return false;
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(s_id.c_str(), &end, 10);
                if (errno == ERANGE || end == s_id.c_str() || *end != '\0' || v < INT_MIN || v > INT_MAX)
                    return false;
                r.ids.push_back((int) v);
                return true;
            };
            std::string cur;
            for (char ch : tok) {
                if (ch == ',') {
                    if (!push_id(cur)) return false;
                    cur.clear();
                } else {
                    cur.push_back(ch);
                }
            }
            if (!push_id(cur)) return false;
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "spec") {
            const int sv = std::atoi(v.c_str());
            if (sv == 1) r.spec = -1;  // spec=1 enables engine drafting (spec=0 disables it)
            else if (sv <= 0) r.spec = 0;
            else r.spec = std::min(sv, ling::Model::kMaxWin - 1);
        } else if (k == "suffix_draft" || k == "lookup") {
            r.suffix_draft = std::atoi(v.c_str()) != 0 ? 1 : 0;
        } else if (k == "spec_cum") {
            r.spec_cum = std::strtof(v.c_str(), nullptr);
        } else if (k == "shared") {
            r.shared_mark = (size_t) std::max(0, std::atoi(v.c_str()));
        } else if (k == "tail") {
            r.tail_mark = (size_t) std::max(0, std::atoi(v.c_str()));
        } else if (k == "marks") {
            for (int mv : parse_ints(v)) if (mv > 0) r.marks.push_back((size_t) mv);
        }
    }
    return !r.ids.empty();
}

static bool has_penalties(const ServeReq& r) {
    return ling::sample::penalised(r.samp());
}

// LING_SAMPLE_CHECK: the card's distribution of a row against the host's - the same ids in the same order (true),
// and the largest difference of their probabilities in max_dp (the card's exp() may differ from the host's in its
// last bit, and only there)
static bool same_dist(const std::vector<std::pair<int, double>>& a, const std::vector<std::pair<int, double>>& b,
                      double& max_dp) {
    if (a.size() != b.size()) return false;
    bool same = true;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].first != b[i].first) same = false;
        const double d = std::fabs(a[i].second - b[i].second);
        if (d > max_dp) max_dp = d;
    }
    return same;
}

static int serve_loop(ling::Model& model, int default_spec_k, float default_floor, float default_cum,
                      int default_lookup, bool recalibrate_draft, bool draft_measure, bool gpu_sample) {
    const ling::Config& c = model.cfg();
    const bool has_mtp = model.has_mtp();

#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, ling_sig_handler);
    std::signal(SIGTERM, ling_sig_handler);

    // Watchdog thread: detects stalled prefill/decode stage and names it before exiting with code 3
    double wd_limit_s = 600.0;
    if (const char* ws = std::getenv("LING_WATCHDOG_S")) wd_limit_s = std::atof(ws);
    std::atomic<bool> wd_stop{false};
    std::thread wd_thread([&] {
        maya::ds4::StallRule rule{wd_limit_s};
        const auto t_boot = std::chrono::steady_clock::now();
        while (!wd_stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (wd_stop.load()) break;
            const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot).count();
            if (rule.stalled(g_wd_busy.load(), g_wd_beats.load(), now_s)) {
                const char* stg = g_wd_stage.load();
                std::fprintf(stderr, "maya-ling: WATCHDOG stalled > %.0fs in stage '%s' (issue #29); aborting\n",
                             wd_limit_s, stg ? stg : "unknown");
                std::fflush(stderr);
                ::_exit(3);
            }
        }
    });
    struct WdJoin {
        std::atomic<bool>& stop;
        std::thread& th;
        ~WdJoin() {
            stop.store(true);
            if (th.joinable()) th.join();
        }
    } wd_guard{wd_stop, wd_thread};

    // PC-measured auto-drafting decision when default_spec_k < 0
    DraftDecision cal_dec;
    if (has_mtp && default_spec_k < 0 && draft_measure) {
        cal_dec = calibrate_drafting(model, recalibrate_draft);
    } else if (has_mtp && default_spec_k < 0) {   // --drafting on: drafts by the auto rule's window, nothing measured
        cal_dec.use_mtp = true;
        cal_dec.use_lookup = false;
        std::fprintf(stderr, "ling draft-cal: not measured (--drafting on) mtp=1 base_k=%d max_k=%d\n", cal_dec.base_k,
                     cal_dec.max_k);
    } else {
        cal_dec.use_mtp = has_mtp && (default_spec_k > 0);
        cal_dec.use_lookup = (default_lookup != 0);
        cal_dec.base_k = std::max(1, default_spec_k);
        cal_dec.max_k = std::max(1, default_spec_k);
    }
    if (default_lookup == 0) cal_dec.use_lookup = false;
    else if (default_lookup == 1) cal_dec.use_lookup = true;

    const size_t cache_mib = (model.experts_vram() > 0 && model.vram_gb() > 0.0)
                                 ? (size_t) std::llround(model.vram_gb() * 1024.0)
                                 : 0u;
    const int vis_on = model.vision() != nullptr ? 1 : 0;
    const int vis_lend = (vis_on && std::strcmp(model.vision_room(), "tail") == 0) ? 1 : 0;
    const char* spec_str = cal_dec.use_mtp ? (cal_dec.use_lookup ? "mtp+lookup" : "mtp")
                                           : (cal_dec.use_lookup ? "lookup" : "off");

    std::printf("INFO engine=ling arch=bailingmoe3 engine_kind=ling model=Ling-3.2-air context=%d ctx=%d kv=%s "
                "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f dspark=0 mtp=%d spec=%s vision=%d vision_lend=%d "
                "experts=%zu vram_slots=%zu ram_slots=%zu ssd_slots=%zu expert_slots=%zu expert_cache_mib=%zu "
                "cpu_threads=%d pcie_share=%.2f\n",
                model.max_ctx(), model.max_ctx(), model.kv_q8() ? "q8" : "f16",
                model.vram_gb(), model.ram_gb(), model.ssd_gb(),
                (has_mtp && (default_spec_k != 0)) ? 1 : 0, spec_str, vis_on, vis_lend,
                model.experts_all(), model.experts_vram(), model.experts_ram(), model.experts_ssd(),
                model.experts_vram(), cache_mib, model.cpu_threads(), model.pcie_share());
    if (const ling::VisionGeo* vg = model.vision()) {
        std::printf("INFO vision=ling image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n",
                    vg->image_token, vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels,
                    vg->min_pixels, model.vision_room(), model.vision_room_bytes() >> 20);
    }
    std::printf("READY %d stop pause\n", model.max_ctx());
    std::fflush(stdout);
    std::fprintf(stderr, "maya generate: maya-ling serve (GEN/GENI/VLEND/VRECLAIM/STOP/WRAP/QUIT)\n");
    std::fprintf(stderr, "ling sample: %s\n",
                 gpu_sample ? "gpu (top_k and top_p on the card, its candidates to the host)"
                            : "host (each row's distribution on the host)");

    ServeLines& in = *new ServeLines;
    in.start();

    auto now_ms = []() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto is_eos = [&](int tok) -> bool { return c.is_stop_id(tok); };

    // Restore points: in-memory rolling cache + optional disk persistence across restarts.  The ring's RAM is a hard
    // budget of its own (--restore-ram-mib, default 2048 MiB), sized from what this process may still take (a cgroup's
    // memory.max first, else MemAvailable) and from what a point really holds - MLA rows included, which a count-only
    // ring left out (24 points of 150k tokens came to 17 GiB).
    const std::string& rdir = model.opts().restore_dir;
    const ling::sys::RestoreExpect& rex = model.restore_expect();
    const ling::sys::RamBudget ramb = ling::sys::ram_budget_here();
    const ling::sys::CgroupRam snap_cg = ling::sys::cgroup_ram_here();
    const uint64_t snap_headroom = std::max<uint64_t>(4ULL << 30, ramb.total / 10);
    const uint64_t snap_cap = (uint64_t) model.opts().restore_ram_mib << 20;
    const uint64_t snap_budget = ling::snap::ring_budget(snap_cap, ramb.available, ramb.known, snap_headroom);
    uint64_t snap_full_est = 0;   // (what one point at the full context holds, with MLA: the budget line's scale)
    (void) ling::sys::restore_snapshot_ram_estimate(rex, (uint64_t) model.max_ctx(), 0, true, snap_full_est);
    {
        char budget_txt[64], avail_txt[64], cg_txt[96];
        if (snap_budget == 0) std::snprintf(budget_txt, sizeof budget_txt, "off");
        else std::snprintf(budget_txt, sizeof budget_txt, "%llu MiB", (unsigned long long) (snap_budget >> 20));
        if (ramb.known) std::snprintf(avail_txt, sizeof avail_txt, "%.1f GiB", (double) ramb.available / 1073741824.0);
        else std::snprintf(avail_txt, sizeof avail_txt, "unknown");
        if (snap_cg.limit == 0) std::snprintf(cg_txt, sizeof cg_txt, "none");
        else std::snprintf(cg_txt, sizeof cg_txt, "%.1f GiB, %.1f GiB left", (double) snap_cg.limit / 1073741824.0,
                           (double) snap_cg.left / 1073741824.0);
        std::fprintf(stderr,
                     "ling restore: in-RAM restore points %s (--restore-ram-mib %zu MiB; available %s, headroom %.1f GiB, "
                     "cgroup %s; a point's KDA state is %.0f MiB, with its MLA rows at %d tokens %.0f MiB)\n",
                     budget_txt, model.opts().restore_ram_mib, avail_txt, (double) snap_headroom / 1073741824.0, cg_txt,
                     (double) model.kda_snapshot_bytes() / 1048576.0, model.max_ctx(),
                     (double) snap_full_est / 1048576.0);
    }
    bool dedup = model.opts().restore_dedup;   // --restore-dedup: the MLA rows as shared blocks, the ring weighed
    // (the ring's blocks: one copy of the rows the points share - the model copies them in and out, never this)
    ling::snap::Store blocks(ling::snap::MlaGeom{rex.n_mla_layers, rex.mla_lat_row_bytes, rex.mla_kpe_row_bytes});
    if (dedup && !blocks.on()) {
        std::fprintf(stderr,
                     "ling restore: --restore-dedup needs MLA layers to share - the ring copies its rows as before\n");
        dedup = false;
    }
    if (dedup) {
        std::fprintf(stderr,
                     "ling restore: dedup on (the MLA rows of %d layers as blocks of %u tokens, keyed by the token prefix, "
                     "the pictures before its end, the rotary offset and the KV format; the budget counts unique bytes, the "
                     "shared point of every system+tool prefix and the longest live prefix are spared)\n",
                     (int) rex.n_mla_layers, (unsigned) ling::snap::kBlockTokens);
    }
    // One restore point of the ring: its KDA state and the prompt it covers, and - with --restore-dedup - the blocks its
    // MLA rows live in (instead of a copy of the rows per point).
    struct RingPoint {
        ling::Model::KdaSnapshot snap;
        std::vector<ling::snap::BlockRef> blocks;
        ling::snap::Kind kind = ling::snap::Kind::kFinal;
        uint64_t shared_key = 0;
    };
    std::deque<RingPoint> snaps;
    auto ram_of = [&](const RingPoint& s) { return ling::sys::restore_snapshot_ram_bytes(s.snap); };
    // (the ring's bytes: every block once - a disk-loaded point's own rows are its own, its block list is empty)
    auto ring_unique = [&]() -> uint64_t {
        uint64_t n = dedup ? blocks.bytes() : 0;
        for (const auto& s : snaps) n += ram_of(s);
        return n;
    };
    auto ring_logical = [&]() -> uint64_t {
        uint64_t n = 0;
        for (const auto& s : snaps) {
            n += ram_of(s);
            for (const auto& b : s.blocks) n += b.bytes;
        }
        return n;
    };
    uint64_t ring_blocks = 0;
    auto common_prefix = [](const std::vector<int>& a, const std::vector<int>& b) -> size_t {
        const size_t m = std::min(a.size(), b.size());
        size_t n = 0;
        while (n < m && a[n] == b[n]) ++n;
        return n;
    };
    auto ring_points = [&](const std::vector<int>& live) {
        std::vector<ling::snap::Point> ring;
        ring.reserve(snaps.size());
        for (const auto& s : snaps) {
            ling::snap::Point p;
            p.bytes = ram_of(s);
            p.tokens = s.snap.tokens.size();
            p.live_prefix = !live.empty() && common_prefix(s.snap.tokens, live) == s.snap.tokens.size();
            p.kind = s.kind;
            p.shared_key = s.shared_key;
            p.blocks = s.blocks;
            p.toks = &s.snap.tokens;   // (stable: the ring is a deque)
            ring.push_back(std::move(p));
        }
        return ring;
    };
    auto drop_points = [&](std::vector<size_t> idx) {
        std::sort(idx.begin(), idx.end());   // (the plans hand them out ascending; erased from the back)
        for (auto it = idx.rbegin(); it != idx.rend(); ++it) {
            for (const auto& b : snaps[(size_t) *it].blocks) blocks.release(b.key);
            snaps.erase(snaps.begin() + (ptrdiff_t) *it);
        }
    };
    const ling::snap::Limits snap_limits{snap_budget, 24};
    if (!rdir.empty()) {
        std::vector<ling::Model::KdaSnapshot> disk_snaps;
        std::vector<std::string> skipped;
        (void) model.load_restore_disk(rdir, disk_snaps, &skipped);
        for (const auto& sline : skipped) std::fprintf(stderr, "%s\n", sline.c_str());
        // (load_restore_dir hands them newest first; the ring keeps its points oldest first, as every push appends)
        for (auto it = disk_snaps.rbegin(); it != disk_snaps.rend(); ++it)
            snaps.push_back(RingPoint{std::move(*it), {}, ling::snap::Kind::kFinal, 0});
        uint64_t loaded_b = 0;
        for (const auto& s : snaps) loaded_b += ram_of(s);
        std::fprintf(stderr, "ling restore: disk restore points enabled at %s (cap %zu MiB, loaded %zu, %.0f MiB in RAM)\n",
                     rdir.c_str(), model.opts().restore_dir_max_mb, snaps.size(), (double) loaded_b / 1048576.0);
        if (loaded_b > snap_budget) {
            drop_points(ling::snap::plan_fit(ring_points({}), snap_limits).drop);
            std::fprintf(stderr, "ling restore: %zu kept of the loaded points (over the %llu MiB RAM budget)\n",
                         snaps.size(), (unsigned long long) (snap_budget >> 20));
        }
    }
    std::vector<int> live_tokens;
    // --lookup-window / --lookup-maxk (H5-B): the prompt lookup over an index of live_tokens' grams - kept across
    // requests (a request's sync drops what changed and adds the rest)
    const bool lk_index_on = model.opts().lookup_window >= 0 || model.opts().lookup_maxk > 0;
    const int lk_window = model.opts().lookup_window >= 0 ? model.opts().lookup_window : 16384;
    const int lk_maxk = model.opts().lookup_maxk;
    ling::spec::SuffixIndex lk_index;
    lk_index.configure(model.opts().lookup_min_gram);
    if (lk_index_on)
        std::fprintf(stderr, "ling lookup: index over %s, %s, drafts up to %d (window rows %d)\n",
                     model.opts().lookup_window == 0 ? "the whole context" : (std::to_string(lk_window) + " positions").c_str(),
                     lk_maxk > 0 ? "longest match up to 64" : "the scan's match rule",
                     lk_maxk > 0 ? std::min(lk_maxk, model.win_cap() - 1) : ling::Model::kMaxWin - 1, model.win_cap());
    std::vector<std::pair<int64_t, uint64_t>> live_pics;
    // (--restore-dedup: which blocks the card's rows are, so a point shares only its own lineage's rows - exact)
    ling::snap::DeviceRows dev_rows;
    uint64_t key_salt = 0;
    // LING_PROMPT_SPLIT=1 (or LING_PROF): one stderr line per request splitting the prompt clock (part H5-I)
    static const bool prompt_split = [] {
        const char* e = std::getenv("LING_PROMPT_SPLIT");
        return (e != nullptr && e[0] != '\0' && e[0] != '0') || ling::prof::enabled();
    }();
    struct SnapAcct {
        double ms = 0.0;
        uint64_t d2h = 0;   // MLA row bytes copied off the card
        int pushes = 0;
    } acct;
    // (--restore-dedup: which kind of point served a request - a shared hit is the rebuild's: system+tools, no prefill)
    uint64_t hits[5] = {0, 0, 0, 0, 0};
    auto hits_line = [&]() {
        return "hits_final=" + std::to_string(hits[(size_t) ling::snap::Kind::kFinal]) +
               " hits_shared=" + std::to_string(hits[(size_t) ling::snap::Kind::kShared]) +
               " hits_tail=" + std::to_string(hits[(size_t) ling::snap::Kind::kTail]) +
               " hits_mark=" + std::to_string(hits[(size_t) ling::snap::Kind::kMark]) +
               " hits_periodic=" + std::to_string(hits[(size_t) ling::snap::Kind::kPeriodic]);
    };

    auto pics_match_prefix = [](const std::vector<std::pair<int64_t, uint64_t>>& a,
                                const std::vector<std::pair<int64_t, uint64_t>>& b, size_t prefix_len) -> bool {
        std::vector<std::pair<int64_t, uint64_t>> fa, fb;
        for (const auto& p : a) if ((size_t) p.first < prefix_len) fa.push_back(p);
        for (const auto& p : b) if ((size_t) p.first < prefix_len) fb.push_back(p);
        return fa == fb;
    };

    // `cap`: the KDA states were copied out during a one-pass prefill (--onepass-cuts) instead of being read now
    auto push_snap = [&](const std::vector<int>& toks, const std::vector<std::pair<int64_t, uint64_t>>& pics,
                         ling::snap::Kind kind, bool persist_disk, ling::Model::CutCapture* cap = nullptr) {
        if (toks.size() < 8) return;
        LING_PROF_SCOPE(PfSnap);
        struct AcctEnd {   // (every return below counts: the point's time, refused or kept)
            SnapAcct& a;
            std::chrono::steady_clock::time_point t0;
            ~AcctEnd() {
                a.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        } acct_end{acct, std::chrono::steady_clock::now()};
        ++acct.pushes;
        for (const auto& s : snaps) {
            if (s.snap.tokens.size() == toks.size() && s.snap.tokens == toks && s.snap.pics == pics) return;
        }
        const bool to_disk = persist_disk && !rdir.empty();
        const int rope_delta = cap != nullptr ? cap->rope_delta : model.rope_delta();
        ling::snap::Point pt;
        pt.tokens = toks.size();
        pt.kind = kind;
        std::vector<uint64_t> raw_keys;
        if (dedup) {
            pt.blocks = blocks.refs_for(toks, pics, rope_delta, model.opts().kv_q8);
            raw_keys = ling::snap::exact_keys(pt.blocks, dev_rows, model.rows_epoch(), blocks, key_salt);
            if (kind == ling::snap::Kind::kShared)   // (the system+tool prefix's identity, for the newest-one rule)
                pt.shared_key = ling::snap::block_key(toks, pics, rope_delta, model.opts().kv_q8, (uint32_t) toks.size());
        }
        bool admitted = false;
        if (snap_budget > 0 && ling::sys::restore_snapshot_ram_estimate(rex, pt.tokens, pics.size(), !dedup, pt.bytes)) {
            const std::vector<ling::snap::Point> ring = ring_points(toks);
            const ling::snap::Plan plan = dedup ? ling::snap::plan_push_dedup(ring, pt, snap_limits)
                                                : ling::snap::plan_push(ring, pt, snap_limits);
            admitted = !plan.refuse_incoming;
            if (!admitted) {
                const uint64_t need = dedup ? ling::snap::own_bytes(pt) : pt.bytes;
                std::fprintf(stderr, "ling restore: a restore point of %.0f MiB (%zu tokens) is over the %llu MiB RAM budget\n",
                             (double) need / 1048576.0, toks.size(), (unsigned long long) (snap_budget >> 20));
            } else if (!plan.drop.empty()) {
                if (dedup) {
                    std::fprintf(stderr, "ling restore: %zu restore point(s) make way (%s; the ring %.0f MiB unique, "
                                         "%.0f MiB if nothing were shared)\n",
                                 plan.drop.size(), kind_name(kind), (double) ring_unique() / 1048576.0,
                                 (double) ring_logical() / 1048576.0);
                }
                drop_points(plan.drop);
            }
        }
        if (!admitted && !to_disk) return;
        ling::Model::KdaSnapshot sp;
        // (the KDA state always; with --restore-dedup the rows are the blocks, only a disk file needs them stitched)
        model.save_kda_snapshot(sp, toks, pics, cap, /*with_mla=*/!(dedup && admitted));
        if (!(dedup && admitted)) acct.d2h += (uint64_t) toks.size() * rex.n_mla_layers * (rex.mla_lat_row_bytes + rex.mla_kpe_row_bytes);
        std::vector<ling::snap::BlockRef> got;
        if (dedup && admitted) {
            const std::vector<std::pair<uint32_t, uint32_t>> span = ling::snap::Store::spans((uint32_t) toks.size());
            for (size_t i = 0; i < pt.blocks.size(); ++i) {
                if (blocks.retain(pt.blocks[i].key)) continue;   // (a point of the ring holds that block already)
                ling::snap::Block* b = blocks.add(pt.blocks[i].key, span[i].first, span[i].second);
                if (b == nullptr) {   // (cannot happen: the key is not held, the span not empty - but never take the engine down)
                    std::fprintf(stderr, "ling restore: dedup cannot add a block of [%u, %u) - the rows stay uncopied\n",
                                 span[i].first, span[i].second);
                    continue;
                }
                model.copy_mla_rows(b->lat, b->kpe, b->t0, b->t1);   // (copied once for every point that shares it)
                acct.d2h += (uint64_t) (b->t1 - b->t0) * rex.n_mla_layers * (rex.mla_lat_row_bytes + rex.mla_kpe_row_bytes);
            }
            ring_blocks = blocks.size();
            got = std::move(pt.blocks);
            {   // (the card's rows are now exactly these blocks)
                std::vector<uint64_t> fin(got.size());
                for (size_t i = 0; i < got.size(); ++i) fin[i] = got[i].key;
                dev_rows.set(std::move(raw_keys), std::move(fin), model.rows_epoch());
            }
        }
        if (to_disk) {
            std::string serr;
            if (dedup && admitted) {
                std::string aerr;
                if (!blocks.assemble(got, (uint32_t) toks.size(), sp.mla_lat, sp.mla_kpe, aerr)) {
                    std::fprintf(stderr, "ling restore: skipping save: %s\n", aerr.c_str());
                } else if (!model.save_restore_disk(sp, rdir, serr) && !serr.empty()) {
                    std::fprintf(stderr, "ling restore: skipping save: %s\n", serr.c_str());
                }
                sp.mla_lat.clear();
                sp.mla_lat.shrink_to_fit();
                sp.mla_kpe.clear();
                sp.mla_kpe.shrink_to_fit();
            } else if (!model.save_restore_disk(sp, rdir, serr) && !serr.empty()) {
                std::fprintf(stderr, "ling restore: skipping save: %s\n", serr.c_str());
            }
        }
        if (admitted) snaps.push_back(RingPoint{std::move(sp), std::move(got), kind, pt.shared_key});
    };

    std::vector<float> h_logits((size_t) c.vocab);
    // --sampling gpu: the window's rows' candidates as the card leaves them (kMaxWin rows at most), and its answer
    // (LING_SAMPLE_CHECK: the host's reference beside it)
    const bool sample_check = std::getenv("LING_SAMPLE_CHECK") != nullptr;
    struct CudaRows {
        ling::k::SampleRow* p = nullptr;
        ~CudaRows() {
            if (p != nullptr) cudaFree(p);
        }
    } samp_buf;
    std::vector<ling::k::SampleRow> h_samp((size_t) model.win_cap());
    if (gpu_sample || sample_check) {
        cudaSetDevice(model.output_dev());
        if (cudaMalloc(&samp_buf.p, sizeof(ling::k::SampleRow) * (size_t) model.win_cap()) != cudaSuccess) {
            samp_buf.p = nullptr;
            std::fprintf(stderr, "ling sample: no room for the card's candidates - the host's distributions\n");
        }
    }
    uint64_t req_counter = 0;
    std::string line;

    // Host memory a long run adds, attributed (LING_MEMTRACE=1): the restore points' bytes, what the prompt path
    // holds, and the process' RSS - so a run's growth can be assigned instead of guessed at.
    static const bool memtrace = [] {
        const char* e = std::getenv("LING_MEMTRACE");
        return e != nullptr && e[0] != '0';
    }();
    auto snaps_bytes = [&]() -> size_t {
        size_t b = (size_t) (dedup ? blocks.bytes() : 0);
        for (const auto& s : snaps) {
            b += s.snap.tokens.size() * sizeof(int);
            for (const auto& v : s.snap.states) b += v.size() * sizeof(float);
            for (const auto& v : s.snap.convs) b += v.size() * sizeof(float);
            for (const auto& v : s.snap.mla_lat) b += v.size();
            for (const auto& v : s.snap.mla_kpe) b += v.size() * sizeof(uint16_t);
        }
        return b;
    };
    auto trace_mem = [&](const char* at) {
        if (!memtrace) return;
        std::fprintf(stderr,
                     "ling mem: %s rss=%.2fGiB restore_points=%zu:%.2fGiB restore_logical=%.2fGiB prompt_host=%.1fMiB "
                     "live_tokens=%zu\n",
                     at, (double) ling::sys::process_rss_bytes() / (double) (1ULL << 30), snaps.size(),
                     (double) snaps_bytes() / (double) (1ULL << 30), (double) ring_logical() / (double) (1ULL << 30),
                     (double) model.prompt_host_bytes() / (double) (1ULL << 20), live_tokens.size());
    };

    while (!g_sig_quit.load() && in.next(line)) {
        if (line == "QUIT") break;
        if (line == "VLEND") {
            size_t mib = 0;
            std::string verr;
            if (model.vlend(mib, verr)) std::printf("VLENT %zu\n", mib);
            else std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "VRECLAIM") {
            std::string verr;
            if (model.vreclaim(verr)) std::printf("VRECLAIMED\n");
            else std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR unsupported command '%s'\n", line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            continue;
        }
        in.stop.store(false);
        in.wrap.store(false);
        g_wd_busy.store(true);
        beat("parse");

        ServeReq r;
        if (!parse_serve_gen(line, r) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
            std::printf("ERR bad GEN syntax\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
            std::fflush(stdout);
            g_wd_busy.store(false);
            continue;
        }
        if ((int) r.ids.size() >= model.max_ctx()) {
            std::printf("ERR prompt length %zu exceeds max context %d\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                        r.ids.size(), model.max_ctx(), r.ids.size());
            std::fflush(stdout);
            g_wd_busy.store(false);
            continue;
        }
        {
            int bad_pos = -1, bad_id = 0;
            for (size_t idx = 0; idx < r.ids.size(); ++idx) {
                if (r.ids[idx] < 0 || r.ids[idx] >= c.vocab) {
                    bad_pos = (int) idx;
                    bad_id = r.ids[idx];
                    break;
                }
            }
            if (bad_pos >= 0) {
                std::printf("ERR token id %d at index %d out of range [0, %d)\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                            bad_id, bad_pos, c.vocab, r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
        }

        std::vector<CliPic> cli_pics;
        std::vector<std::pair<int64_t, uint64_t>> req_pic_sig;
        if (!r.file.empty()) {
            beat("vision_read");
            std::string err;
            if (!read_mmi1_file(r.file, cli_pics, err, /*restrict_temp=*/true)) {
                std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", err.c_str(), r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
            req_pic_sig.reserve(cli_pics.size());
            for (const auto& q : cli_pics) req_pic_sig.push_back({q.start, q.hash});
        }

        const double t0 = now_ms();
        const bool prof_req = ling::prof::enabled();
        acct = SnapAcct{};
        uint64_t restore_h2d = 0;
        double t_sel = 0.0, t_rest = 0.0, t_cuts = 0.0, seg_ms = 0.0;
        if (prof_req) ling::prof::g().begin(req_counter + 1);   // (part H: one line per request)
        size_t reused = 0;
        const bool can_reuse_live =
            !live_tokens.empty() && live_tokens.size() < r.ids.size() &&
            std::equal(live_tokens.begin(), live_tokens.end(), r.ids.begin()) &&
            pics_match_prefix(live_pics, req_pic_sig, live_tokens.size());
        if (can_reuse_live) {
            reused = live_tokens.size();
            t_sel = now_ms();
        } else {
            int best_snap = -1;
            size_t best_len = 0;
            for (int si = 0; si < (int) snaps.size(); ++si) {
                const auto& sp = snaps[(size_t) si].snap;
                std::string reason;
                const bool ok = dedup && !snaps[(size_t) si].blocks.empty()
                                    ? ling::sys::validate_snapshot_kda(sp, model.restore_expect(), reason)
                                    : ling::sys::validate_snapshot_against_expect(sp, model.restore_expect(), reason);
                // (--restore-dedup: the point's rows are the blocks it references - a block missing, no restore)
                bool rows_there = true;
                if (ok && dedup && !snaps[(size_t) si].blocks.empty())
                    for (const auto& b : snaps[(size_t) si].blocks)
                        if (blocks.find(b.key) == nullptr) rows_there = false;
                if (ok && rows_there && sp.tokens.size() < r.ids.size() && sp.tokens.size() > best_len &&
                    std::equal(sp.tokens.begin(), sp.tokens.end(), r.ids.begin()) &&
                    pics_match_prefix(sp.pics, req_pic_sig, sp.tokens.size())) {
                    best_len = sp.tokens.size();
                    best_snap = si;
                }
            }
            t_sel = now_ms();
            if (best_snap >= 0) {
                const RingPoint& rp = snaps[(size_t) best_snap];
                std::vector<ling::Model::MlaRowSpan> rows;
                bool rows_ok = true;
                if (dedup && !rp.blocks.empty()) {
                    const std::vector<std::pair<uint32_t, uint32_t>> span =
                        ling::snap::Store::spans((uint32_t) rp.snap.tokens.size());
                    rows.reserve(rp.blocks.size());
                    for (size_t i = 0; i < rp.blocks.size() && rows_ok; ++i) {
                        const ling::snap::Block* b = i < span.size() ? blocks.find(rp.blocks[i].key) : nullptr;
                        if (b == nullptr) rows_ok = false;   // (the selection saw them all: a ring changed under it)
                        else rows.push_back(ling::Model::MlaRowSpan{b->t0, b->t1, &b->lat, &b->kpe});
                    }
                }
                if (!rows_ok) {
                    model.reset();
                    reused = 0;
                } else {
                    beat("restore");
                    if (dedup && !rp.blocks.empty()) {
                        model.restore_kda_snapshot_blocks(rp.snap, rows);
                        std::vector<ling::snap::BlockRef> raw =
                            blocks.refs_for(rp.snap.tokens, rp.snap.pics, rp.snap.rope_delta, rp.snap.kv_q8);
                        std::vector<uint64_t> rk(raw.size()), fin(rp.blocks.size());
                        for (size_t i = 0; i < raw.size(); ++i) rk[i] = raw[i].key;
                        for (size_t i = 0; i < rp.blocks.size(); ++i) fin[i] = rp.blocks[i].key;
                        dev_rows.set(std::move(rk), std::move(fin), model.rows_epoch());
                    } else {
                        model.restore_kda_snapshot(rp.snap);
                    }
                    restore_h2d = (uint64_t) rp.snap.tokens.size() * rex.n_mla_layers *
                                  (rex.mla_lat_row_bytes + rex.mla_kpe_row_bytes);
                    ++hits[(size_t) rp.kind];
                    reused = best_len;
                }
            } else {
                model.reset();
                reused = 0;
            }
        }

        t_rest = now_ms();
        std::vector<ling::Model::Image> mimgs;
        if (!cli_pics.empty()) {
            beat("vision_encode");
            std::string err;
            bool vis_ok = true;
            for (const auto& q : cli_pics) {
                if ((size_t) q.start >= reused) {
                    ling::Model::Image im;
                    im.start = q.start;
                    im.width = q.width;
                    im.height = q.height;
                    if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, err)) {
                        vis_ok = false;
                        break;
                    }
                    mimgs.push_back(std::move(im));
                }
            }
            if (!vis_ok) {
                std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", err.c_str(), r.ids.size());
                std::fflush(stdout);
                live_tokens.clear();
                live_pics.clear();
                g_wd_busy.store(false);
                continue;
            }
        }
        model.set_images(std::move(mimgs));

        // Build restore-point cut positions within the unread part of the prompt:
        // shared start (system+tools), explicit marks, last user turn (tail), and every 16K tokens.
        const std::vector<size_t> inner_cuts =
            ling::cuts::serve_cuts(reused, r.ids.size(), r.shared_mark, r.tail_mark, r.marks);
        std::vector<size_t> cuts = inner_cuts;
        cuts.push_back(r.ids.size());
        auto persist_cut = [&](size_t seg_end) {
            return seg_end == r.shared_mark || seg_end == r.tail_mark || (seg_end % 16384 == 0) ||
                   std::find(r.marks.begin(), r.marks.end(), seg_end) != r.marks.end();
        };
        // (what a cut's restore point is, for --restore-dedup's order: the shared start and the last user turn first)
        auto cut_kind = [&](size_t seg_end) {
            if (seg_end == r.shared_mark) return ling::snap::Kind::kShared;
            if (seg_end == r.tail_mark) return ling::snap::Kind::kTail;
            if (std::find(r.marks.begin(), r.marks.end(), seg_end) != r.marks.end()) return ling::snap::Kind::kMark;
            return ling::snap::Kind::kPeriodic;
        };
        auto pics_before = [&](size_t seg_end) {
            std::vector<std::pair<int64_t, uint64_t>> pp_out;
            for (const auto& pp : req_pic_sig) if ((size_t) pp.first < seg_end) pp_out.push_back(pp);
            return pp_out;
        };
        // --onepass-cuts: the new tokens in one prefill call, the restore points copied out inside it
        const bool onepass = model.opts().onepass_cuts && !inner_cuts.empty() && model.prefill_cuts_ok();

        t_cuts = now_ms();
        bool cancelled = false;
        bool fatal_gpu = false;
        const float* logits = nullptr;
        size_t cur_pos = reused;
        auto on_pp = [&](int done_rel, int /*tot_rel*/) -> bool {
            beat("prefill");
            const double ms = now_ms() - t0;
            const size_t done_abs = cur_pos + (size_t) done_rel;
            const size_t tot_new = done_abs - reused;
            std::printf("PP %zu %zu %.1f %.1f %zu\n", done_abs, r.ids.size(), ms,
                        ms > 0.0 ? 1000.0 * (double) tot_new / ms : 0.0, reused);
            std::fflush(stdout);
            if (in.stop.load() || g_sig_quit.load()) {
                cancelled = true;
                return false;
            }
            return true;
        };
        try {
            if (onepass) {
                std::vector<ling::Model::CutCapture> caps;
                caps.reserve(inner_cuts.size());
                for (size_t cp : inner_cuts) {
                    ling::Model::CutCapture cc;
                    cc.rel = (int) (cp - reused);
                    uint64_t est = 0;
                    bool est_ok = ling::sys::restore_snapshot_ram_estimate(rex, cp, pics_before(cp).size(), !dedup, est);
                    if (est_ok && dedup)   // (with --restore-dedup a point holds its KDA state and the rows' blocks)
                        for (const auto& sp : ling::snap::Store::spans((uint32_t) cp))
                            est += blocks.span_bytes(sp.first, sp.second);
                    cc.want = ling::cuts::want_capture(est_ok, est, snap_budget, persist_cut(cp) && !rdir.empty());
                    caps.push_back(std::move(cc));
                }
                if (prof_req) ling::prof::g().add_prompt_tokens((uint64_t) (r.ids.size() - reused));   // (the prefill buckets' scale)
                beat("prefill");
                LING_PROF_SCOPE(Segment);
                const double seg_t0 = now_ms();
                logits = model.prefill(r.ids.data() + reused, (int) (r.ids.size() - reused), (int) reused, nullptr,
                                       on_pp, &in.stop, &caps);
                seg_ms += now_ms() - seg_t0;
                if (cancelled || in.stop.load() || g_sig_quit.load() || logits == nullptr) {
                    cancelled = true;
                } else {
                    cur_pos = r.ids.size();
                    for (size_t k = 0; k < inner_cuts.size(); ++k) {
                        if (!caps[k].taken) continue;
                        const size_t seg_end = inner_cuts[k];
                        std::vector<int> pref(r.ids.begin(), r.ids.begin() + (ptrdiff_t) seg_end);
                        push_snap(pref, pics_before(seg_end), cut_kind(seg_end), persist_cut(seg_end), &caps[k]);
                        caps[k].states.clear();
                        caps[k].states.shrink_to_fit();
                        caps[k].convs.clear();
                        caps[k].convs.shrink_to_fit();
                    }
                }
            } else {
                for (size_t seg_end : cuts) {
                    const int seg_n = (int) (seg_end - cur_pos);
                    if (seg_n <= 0) continue;
                    if (prof_req) ling::prof::g().add_prompt_tokens((uint64_t) seg_n);   // (the prefill buckets' scale)
                    beat("prefill");
                    LING_PROF_SCOPE(Segment);
                    const double seg_t0 = now_ms();
                    logits = model.prefill(r.ids.data() + cur_pos, seg_n, (int) cur_pos, nullptr, on_pp, &in.stop);
                    seg_ms += now_ms() - seg_t0;
                    if (in.stop.load() || g_sig_quit.load() || logits == nullptr) {
                        cancelled = true;
                        break;
                    }
                    cur_pos = seg_end;
                    if (seg_end < r.ids.size()) {
                        // Save intermediate restore point (shared start / last user turn / every 16K), persisted to disk if configured
                        std::vector<int> pref(r.ids.begin(), r.ids.begin() + (ptrdiff_t) seg_end);
                        push_snap(pref, pics_before(seg_end), cut_kind(seg_end), persist_cut(seg_end));
                    }
                }
            }
        } catch (const ling::GpuFaultError& e) {
            std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            fatal_gpu = true;
        } catch (const ling::RouteError& e) {
            std::printf("ERR route error: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        } catch (const std::exception& e) {
            std::printf("ERR prefill failed: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        }
        if (fatal_gpu) {
            g_wd_busy.store(false);
            return 3;
        }
        const double t1 = now_ms();
        const double prompt_ms = t1 - t0;
        if (cancelled || logits == nullptr) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), prompt_ms, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        }

        // Emit guaranteed final PP line
        std::printf("PP %zu %zu %.1f %.1f %zu\n", r.ids.size(), r.ids.size(), prompt_ms,
                    prompt_ms > 0.0 ? 1000.0 * (double) (r.ids.size() - reused) / prompt_ms : 0.0, reused);
        std::fflush(stdout);

        live_tokens = r.ids;
        live_pics = req_pic_sig;
        const SnapAcct acct_in = acct;
        push_snap(live_tokens, live_pics, ling::snap::Kind::kFinal, !rdir.empty());
        if (prompt_split) {
            // (prompt_ms = select + restore + vision/cuts + prefill calls + inner points + rest; the final point is
            // taken after the prompt clock, on the way to the first token - its own field)
            const double inner = acct_in.ms;
            const double rest = prompt_ms - (t_sel - t0) - (t_rest - t_sel) - (t_cuts - t_rest) - seg_ms - inner;
            std::fprintf(stderr,
                         "ling prompt-split: req=%llu n=%zu reused=%zu prompt_ms=%.1f select=%.1f restore=%.1f "
                         "restore_mib=%.0f vision_cuts=%.1f prefill=%.1f snap_inner=%.1f snap_inner_n=%d "
                         "snap_inner_mib=%.0f rest=%.1f snap_final=%.1f snap_final_mib=%.0f dedup=%d\n",
                         (unsigned long long) (req_counter + 1), r.ids.size(), reused, prompt_ms, t_sel - t0,
                         t_rest - t_sel, (double) restore_h2d / 1048576.0, t_cuts - t_rest, seg_ms, inner,
                         acct_in.pushes, (double) acct_in.d2h / 1048576.0, rest, acct.ms - acct_in.ms,
                         (double) (acct.d2h - acct_in.d2h) / 1048576.0, dedup ? 1 : 0);
        }
        if (dedup) {
            std::printf("RING points=%zu blocks=%llu unique_mib=%.0f logical_mib=%.0f %s\n", snaps.size(),
                        (unsigned long long) ring_blocks, (double) ring_unique() / 1048576.0,
                        (double) ring_logical() / 1048576.0, hits_line().c_str());
            std::fflush(stdout);
        }
        trace_mem("prompt");

        const ling::TierStats st0 = model.stats();
        ++req_counter;
        std::mt19937_64 rng(r.seed != 0 ? r.seed : (0x9E3779B97F4A7C15ull * req_counter));

        const int max_new = std::min(r.max_new > 0 ? r.max_new : model.max_ctx(),
                                     std::max(0, model.max_ctx() - (int) r.ids.size() - 1));
        const int eff_spec = (r.spec == -2) ? default_spec_k : r.spec;
        const bool req_mtp = has_mtp && !has_penalties(r) &&
                             ((eff_spec > 0) || (eff_spec < 0 && cal_dec.use_mtp));
        const bool req_lookup = !has_penalties(r) && !model.opts().repeatable &&
                                ((r.suffix_draft >= 0) ? (r.suffix_draft != 0) : (cal_dec.use_lookup && eff_spec != 0));
        const bool use_spec = req_mtp || req_lookup;
        const bool auto_spec = (eff_spec < 0);
        const int base_k = auto_spec ? cal_dec.base_k : (eff_spec > 0 ? eff_spec : 2);
        const int max_k_lim = auto_spec ? cal_dec.max_k : (eff_spec > 0 ? eff_spec : 3);
        const float f0 = auto_spec ? 0.25f : 0.0f;
        const float cum_cut = r.spec_cum >= 0.0f ? r.spec_cum : default_cum;

        // this request's sampling, and whether the card takes its distributions (--sampling gpu: its top_k and top_p
        // on the card, its candidates to the host)
        const ling::sample::Params sp = r.samp();
        const bool card = gpu_sample && samp_buf.p != nullptr && !ling::sample::penalised(sp) && sp.top_k > 0 &&
                          sp.top_k <= ling::sample::kCandMax && sp.temperature > 0.0f;
        if (gpu_sample && samp_buf.p != nullptr && !card) {
            std::fprintf(stderr, "ling sample: this request keeps the host's distributions (%s)\n",
                         ling::sample::penalised(sp) ? "penalties"
                         : !(sp.temperature > 0.0f) ? "a temperature of 0"
                         : sp.top_k <= 0           ? "no top_k"
                                                   : "a top_k above 64");
        }
        int chk_rows = 0, chk_bad = 0;
        double chk_dp = 0.0;

        auto fetch_row = [&](const float* dev_lg) {
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
        };
        // The distribution of `rows` rows of logits (the window's or one row's): with --sampling gpu its top_k
        // candidates and the distribution over them are the card's (k::sample_rows), so only kCandMax ids and their
        // probabilities come back; without, or for a row the card leaves to us (a value that is not finite, more tied
        // candidates than kCandMax), the whole row is built as before.
        auto dists_for = [&](const float* dev_lg, int rows, const std::vector<int>& hist) {
            std::vector<std::vector<std::pair<int, double>>> out((size_t) rows);
            if (card) {
                cudaSetDevice(model.output_dev());
                ling::k::sample_rows(dev_lg, rows, c.vocab, sp, samp_buf.p, model.output_stream());
                cudaMemcpyAsync(h_samp.data(), samp_buf.p, (size_t) rows * sizeof(ling::k::SampleRow),
                                cudaMemcpyDeviceToHost, model.output_stream());
                cudaStreamSynchronize(model.output_stream());
                bool left = false;
                for (int t = 0; t < rows; ++t) {
                    const ling::k::SampleRow& s = h_samp[(size_t) t];
                    if (s.n <= 0) {
                        left = true;
                        break;
                    }
                    out[(size_t) t].reserve((size_t) s.n);
                    for (int i = 0; i < s.n; ++i) out[(size_t) t].push_back({s.id[i], s.p[i]});
                }
                if (!left) {
                    if (sample_check) {
                        // LING_SAMPLE_CHECK: the host's own distribution of the same rows against the card's
                        std::vector<float> h_rows((size_t) rows * (size_t) c.vocab);
                        cudaMemcpyAsync(h_rows.data(), dev_lg, h_rows.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        for (int t = 0; t < rows; ++t) {
                            const auto ref = ling::sample::dist_row(h_rows.data() + (size_t) t * c.vocab, c.vocab, sp,
                                                                    hist);
                            if (!same_dist(ref, out[(size_t) t], chk_dp)) ++chk_bad;
                            ++chk_rows;
                        }
                    }
                    return out;
                }
                for (auto& d : out) d.clear();
            }
            for (int t = 0; t < rows; ++t) {
                fetch_row(dev_lg + (size_t) t * c.vocab);
                out[(size_t) t] = ling::sample::dist_row(h_logits.data(), c.vocab, sp, hist);
            }
            return out;
        };
        auto sample_one = [&](const float* dev_lg, const std::vector<int>& hist) -> int {
            LING_PROF_SCOPE(Sampling);
            if (r.temperature <= 0.0f && !has_penalties(r)) return model.argmax_logits(dev_lg);
            const auto d = dists_for(dev_lg, 1, hist);
            return ling::sample::draw_from_dist(d[0], rng);
        };

        int produced = 0;
        int pos = (int) r.ids.size();
        const char* finish = "length";
        unsigned long long d_off = 0, d_acc = 0, d_rounds = 0;
        double draft_ms_tot = 0.0, verify_ms_tot = 0.0;
        bool in_think = (r.think_budget > 0 && r.think_end >= 0);

        auto emit_stat = [&]() {
            const double dms = now_ms() - t1;
            const ling::TierStats st = model.stats();
            const unsigned long long dp = st.picks - st0.picks;
            const unsigned long long dh = st.vram_hits - st0.vram_hits;
            const unsigned long long dram = st.ram_fetch - st0.ram_fetch;
            const unsigned long long dssd = st.ssd_fetch - st0.ssd_fetch;
            const unsigned long long dpro = st.admitted - st0.admitted;
            const double per_tok = produced > 0 ? 1.0 / (double) produced : 0.0;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.2f disk=%.2f promo=%.2f "
                        "vram_used=%zu vram_slots=%zu ram_used=%zu ram_slots=%zu ssd_slots=%zu "
                        "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f kv_gb=%.3f "
                        "draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=%.1f verify_ms=%.1f "
                        "vision_room=%s graphs=%llu launches=%llu lane_win=%llu lane_srv=%llu lane_to=%llu lane_wait=%s lane_svw=%llu",
                        dms > 0.0 ? 1000.0 * (double) produced / dms : 0.0,
                        produced > 0 ? dms / (double) produced : 0.0,
                        dp > 0 ? (double) dh / (double) dp : 1.0,
                        (double) dram * per_tok, (double) dssd * per_tok, (double) dpro * per_tok,
                        model.experts_vram(), model.experts_vram(), model.experts_ram(), model.experts_ram(),
                        model.experts_ssd(), model.vram_gb(), model.ram_gb(), model.ssd_gb(), model.kv_gb(),
                        d_rounds, d_acc, d_off, draft_ms_tot, verify_ms_tot,
                        model.vision_room(), st.graph_captures, st.launches_per_tok, st.lane_graph_windows,
                        st.lane_graph_served, st.lane_graph_timeouts,
                        st.lane_graph_stream_waits != 0 ? "stream" : "spin", st.lane_graph_save_waits);
            if (model.opts().sparse_fetch_given) {
                // (--sparse-fetch, part Y: the host-sparse layers' misses a token fetched by the GPU / computed by the
                //  lane (experts, a layer and window each), the lane's rate and the sampled fetch copies' rate)
                const double lms = st.sf_lane_ms - st0.sf_lane_ms, fms = st.sf_fetch_ms - st0.sf_fetch_ms;
                std::printf(" sf_mode=%s sf_gpu=%.2f sf_cpu=%.2f sf_lane_gbs=%.1f sf_fetch_gbs=%.1f",
                            ling::sfetch::mode_name(model.sparse_fetch_mode()),
                            (double) (st.sf_fetch - st0.sf_fetch) * per_tok, (double) (st.sf_lane - st0.sf_lane) * per_tok,
                            lms > 0.0 ? (st.sf_lane_bytes - st0.sf_lane_bytes) / (lms * 1e6) : 0.0,
                            fms > 0.0 ? (st.sf_fetch_bytes - st0.sf_fetch_bytes) / (fms * 1e6) : 0.0);
            }
            std::printf("\n");
            std::fflush(stdout);
        };

        auto emit_token = [&](int tok) -> bool {
            std::printf("T %d\n", tok);
            std::fflush(stdout);
            ++produced;
            beat("decode");
            if (is_eos(tok)) {
                finish = "stop";
                return false;
            }
            if (in_think && tok == r.think_end) in_think = false;
            if ((produced & 7) == 0) emit_stat();
            if (in.stop.load() || g_sig_quit.load()) {
                finish = "cancel";
                return false;
            }
            return produced < max_new;
        };

        try {
            if (max_new > 0) {
                int cur_tok = sample_one(logits, live_tokens);
                bool alive = emit_token(cur_tok);

                if (!use_spec) {
                    while (alive && pos < model.max_ctx() - 1) {
                        if (in_think && (produced >= r.think_budget || in.wrap.load())) {
                            cur_tok = r.think_end;
                            in_think = false;
                            in.wrap.store(false);
                            alive = emit_token(cur_tok);
                            if (!alive) break;
                        }
                        logits = model.step(cur_tok, pos++);
                        if (prof_req) ling::prof::g().add_window(1);
                        live_tokens.push_back(cur_tok);
                        cur_tok = sample_one(logits, live_tokens);
                        alive = emit_token(cur_tok);
                    }
                } else {
                    int streak = 0, pause = 0, wait_p = 16;
                    double acc_ema = 0.65;
                    ling::spec::LookupGate lookup_gate;
                    std::vector<int> drafts;
                    std::vector<float> confs;
                    if (lk_index_on && req_lookup) {
                        LING_PROF_SCOPE(Suffix);
                        lk_index.sync_full(live_tokens);   // (this request's history: once, then window by window)
                    }
                    while (alive && pos < model.max_ctx() - 1) {
                        if (in_think && (produced >= r.think_budget || in.wrap.load())) {
                            cur_tok = r.think_end;
                            in_think = false;
                            in.wrap.store(false);
                            alive = emit_token(cur_tok);
                            if (!alive) break;
                        }
                        const int rem = std::min(max_new - produced, model.max_ctx() - 1 - pos);
                        const int think_rem = in_think ? std::max(0, (int) (r.think_budget - produced)) : rem;
                        const int cap_k = std::min({ling::Model::kMaxWin - 1, rem - 1, std::max(0, think_rem - 1)});

                        drafts.clear();
                        const double td0 = now_ms();
                        bool lookup_used = false;
                        if (lk_index_on) {
                            // (H5-B: drafts up to --lookup-maxk, the window's rows permitting)
                            const int lk_cap = std::min({lk_maxk > 0 ? std::min(lk_maxk, model.win_cap() - 1)
                                                                     : ling::Model::kMaxWin - 1,
                                                         rem - 1, std::max(0, think_rem - 1)});
                            if (lk_cap > 0 && req_lookup && lookup_gate.allow(model.opts().lookup_gate)) {
                                LING_PROF_SCOPE(Suffix);
                                lk_index.sync_append(live_tokens);
                                const int mg = model.opts().lookup_min_gram;
                                const int L = lk_index.draft(live_tokens, cur_tok, lk_cap, lk_window,
                                                             lk_maxk > 0 ? 64 : std::max(8, mg), lk_maxk > 0 ? 256 : 0,
                                                             drafts);
                                if (lk_maxk > 0 && L > 0)
                                    drafts.resize(std::min(drafts.size(), (size_t) ling::spec::adaptive_k(L, lk_maxk)));
                                lookup_used = !drafts.empty();
                            }
                        } else if (cap_k > 0 && req_lookup && lookup_gate.allow(model.opts().lookup_gate)) {
                            LING_PROF_SCOPE(Suffix);
                            ling::spec::suffix_draft(live_tokens, cur_tok, cap_k, model.opts().lookup_min_gram, drafts);
                            lookup_used = !drafts.empty();
                        }
                        const bool src_lookup = !drafts.empty();   // (part H: whose drafts this window verifies)
                        if (drafts.empty() && cap_k > 0 && req_mtp) {
                            int want_k = base_k;
                            if (auto_spec) {
                                if (pause > 0) { --pause; want_k = 0; }
                                else want_k = std::min(max_k_lim, base_k + (streak >= 2 ? 1 : 0));
                            }
                            want_k = std::min(want_k, cap_k);
                            if (want_k > 0) {
                                model.mtp_draft(cur_tok, pos, want_k, default_floor, drafts, confs, f0, cum_cut);
                            }
                        }
                        draft_ms_tot += now_ms() - td0;

                        const int K = (int) drafts.size();
                        if (K == 0) {
                            logits = model.step(cur_tok, pos++);
                            if (prof_req) ling::prof::g().add_window(1);
                            live_tokens.push_back(cur_tok);
                            cur_tok = sample_one(logits, live_tokens);
                            alive = emit_token(cur_tok);
                            continue;
                        }
                        int win_toks[ling::Model::kMaxWinCap];
                        win_toks[0] = cur_tok;
                        for (int i = 0; i < K; ++i) win_toks[1 + i] = drafts[(size_t) i];
                        const int W = 1 + K;
                        const double tv0 = now_ms();
                        int kept = 0;
                        int bonus_tok = 0;
                        const float* wlogits = nullptr;
                        {
                            // part H: the window itself (the GPU work of a verify) in its own bucket
                            LING_PROF_SCOPE(Verify);
                            wlogits = model.step_window(win_toks, W, pos);
                        }
                        if (r.temperature <= 0.0f) {
                            int pred[ling::Model::kMaxWinCap];
                            model.argmax_rows(wlogits, W, pred);
                            while (kept < K && pred[kept] == drafts[(size_t) kept]) ++kept;
                            bonus_tok = pred[kept];
                        } else {
                            // Exact lossless rejection sampling for deterministic drafter q(x)=delta(x, d):
                            // accept d with prob p(d); else draw from p(x | x != d).
                            const auto dists = dists_for(wlogits, W, live_tokens);
                            std::uniform_real_distribution<double> u01(0.0, 1.0);
                            bool rejected = false;
                            for (int i = 0; i < K; ++i) {
                                const auto& dist = dists[(size_t) i];
                                double pd = 0.0;
                                for (const auto& kv : dist) {
                                    if (kv.first == drafts[(size_t) i]) { pd = kv.second; break; }
                                }
                                if (u01(rng) < pd) {
                                    ++kept;
                                } else {
                                    bonus_tok = ling::sample::draw_from_dist(dist, rng, drafts[(size_t) i]);
                                    rejected = true;
                                    break;
                                }
                            }
                            if (!rejected) bonus_tok = ling::sample::draw_from_dist(dists[(size_t) K], rng);
                        }
                        verify_ms_tot += now_ms() - tv0;

                        const int n_accept = 1 + kept;
                        model.commit_window(n_accept, W, pos, win_toks);
                        if (prof_req) {
                            ling::prof::g().add_window(n_accept);
                            ling::prof::g().add_draft(src_lookup, K, kept);
                        }
                        for (int t = 0; t < n_accept; ++t) live_tokens.push_back(win_toks[t]);
                        pos += n_accept;
                        if (lookup_used && model.opts().lookup_gate) lookup_gate.observe(kept, K);
                        d_off += (unsigned long long) K;
                        d_acc += (unsigned long long) kept;
                        ++d_rounds;

                        if (auto_spec && req_mtp) {
                            streak = (kept == K) ? (streak + 1) : 0;
                            const double step_rate = (double) kept / (double) K;
                            acc_ema = 0.85 * acc_ema + 0.15 * step_rate;
                            if (acc_ema < 0.25) {
                                pause = wait_p;
                                wait_p = std::min(wait_p * 2, 128);
                                acc_ema = 0.55;
                            } else if (kept > 0) {
                                wait_p = 16;
                            }
                        }

                        for (int i = 0; i < kept && alive; ++i) alive = emit_token(drafts[(size_t) i]);
                        if (!alive) break;
                        cur_tok = bonus_tok;
                        alive = emit_token(cur_tok);
                    }
                }
            }
        } catch (const ling::GpuFaultError& e) {
            std::printf("ERR %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            g_wd_busy.store(false);
            return 3;
        } catch (const ling::RouteError& e) {
            std::printf("ERR route error: %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        } catch (const std::exception& e) {
            std::printf("ERR decode failed: %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        }

        if (produced > 0 && (produced & 7) != 0) emit_stat();
        push_snap(live_tokens, live_pics, ling::snap::Kind::kFinal, false);
        trace_mem("end");

        const double decode_ms = now_ms() - t1;
        const ling::TierStats st1 = model.stats();
        const unsigned long long dh = st1.vram_hits - st0.vram_hits;
        const unsigned long long dp = st1.picks - st0.picks;
        std::fprintf(stderr, "ling stat: decode %.2f ms/tok (%.2f t/s) prompt %.1f ms\n",
                     produced > 0 ? decode_ms / (double) produced : 0.0,
                     decode_ms > 0.0 ? 1000.0 * (double) produced / decode_ms : 0.0, prompt_ms);
        if (sample_check && chk_rows > 0) {
            std::fprintf(stderr, "ling sample check: %d rows, %d differ from the host's, max |dp| %.2e\n", chk_rows,
                         chk_bad, chk_dp);
        }
        if (prof_req) std::fprintf(stderr, "%s\n", ling::prof::g().line().c_str());
        std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %zu %llu %llu\n", produced, r.ids.size(), prompt_ms, decode_ms,
                    finish, d_acc, d_off, reused, dh, dp);
        std::fflush(stdout);
        // --profile-save-every N: the learnt routing profile on disk every N requests (written to .tmp, then renamed),
        // not only when the server stops - a killed server keeps what it counted up to its last save
        const int pse = model.opts().profile_save_every;
        if (pse > 0 && !model.opts().profile_out.empty() && req_counter % (uint64_t) pse == 0) {
            std::string perr;
            try {
                model.flush_dev_profile();
                if (!model.save_profile_now(model.opts().profile_out, perr))
                    std::fprintf(stderr, "ling profile: save failed: %s\n", perr.c_str());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "ling profile: save failed: %s\n", e.what());
            }
        }
        g_wd_busy.store(false);
    }
    return 0;
}

}  // namespace

// The command line's short form (--help prints it to stdout; a wrong argument prints it to stderr after the reason)
static void print_usage(FILE* f) {
    std::fprintf(f,
                 "maya-ling --gguf MODEL.gguf [--prompt-ids ids.txt | --prompt text [--tokenize-bin PATH]] [--serve]\n"
                 "          [--n-predict N] [--ctx|--max-context N] [--prefill-chunk N] [--prefill-block N] [--no-ep] [--gpus 0[,1]]\n"
                 "          [--offload auto|gpu|mix|cpu] [--mix-k-gpu N] [--kv fp16|q8] [--lane-mixed] [--host-sparse]\n"
                 "          [--sparse-fetch off|gpu|mix[:K] [--sparse-fetch-dram-gbs F]]\n"
                 "          [--kv-reuse-gib F] [--pf-prestream [--pf-prestream-gib F] [--pf-prestream-min N]]\n"
                 "          [--pf-hybrid [--pf-hybrid-max N] [--pf-hybrid-gain F] [--pf-hybrid-rates P,D,L,ROW_US[,CALL_US]]]\n"
                 "          [--expert-vram-gib F] [--pin-ram-gib F] [--no-graph] [--no-cache-warm] [--promote-async N] [--mtp-ram] [--thp]\n"
                 "          [--vram-ledger] [--pf-scratch-borrow] [--decode-slack-mib N]\n"
                 "          [--warm-min-tokens N] [--warm-blend F] [--promo-hyst F] [--promo-margin F] [--promo-decay F]\n"
                 "          [--promo-budget N] [--profile-out PATH [--profile-save-every N] [--profile-accumulate TOKENS]] [--profile-readonly]\n"
                 "          [--temp F] [--top-k N] [--top-p F] [--seed N] [--print-text] [--no-stop] [--sampling host|gpu]\n"
                 "          [--mtp-catchup full|kv] [--mtp-window N] [--lookup-min-gram 2..16] [--lookup-gate on|off] [--lookup-window N|all] [--lookup-maxk 1..7] [--mtp] [--mtp-check] [--spec-k 0|1|2|3|auto] [--drafting auto|on|off] [--draft-floor F]\n"
                 "          [--cpu-threads N] [--mmproj PATH] [--image PATH | --mmi1 PATH] [--vision-dump-emb PATH]\n"
                 "          [--restore-dir DIR [--restore-dir-max-mb N]] [--restore-ram-mib N] [--restore-dedup] [--onepass-cuts] [--lane-graph]\n"
                 "(docs/LING.md: setting it up and its options)\n");
}

int main(int argc, char** argv) {
    std::string gguf, ids_file, prompt, tok_bin = "llama-tokenize";
    ling::Options opt;
    int n_predict = 0;
    float temp = 0.0f, top_p = 0.95f;
    int top_k = 40;
    unsigned seed = 42;
    bool print_text = false, no_stop = false, mtp_check = false, serve_mode = false;
    bool gpu_sample = false;     // --sampling gpu: top_k and top_p on the card (default: the whole row to the host)
    int spec_k = 0;           // 0=off, 1..3=fixed max drafts, -1=auto
    bool draft_measure = true;   // spec_k -1: measured at the first start (--drafting auto), or used as is (on)
    int lookup_mode = -1;     // -1=auto (on where wins), 0=off, 1=on
    float draft_floor = 0.50f;
    float draft_cum = 0.25f;
    bool bench_lane = false;
    std::string dump_decode_logits;
    std::string mmi1_file, image_file, vision_dump_emb;

    // (a wrong argument: the reason and the usage, exit code 2 - it used to be thrown outside main's try block, which
    // ended the program in abort(), 0xC0000409 on Windows)
    try {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(stdout);
            return 0;
        }
        auto val = [&](const char* name) -> std::string {
            if (++i >= argc) throw std::runtime_error(std::string(name) + ": a value expected");
            return argv[i];
        };
        if (a == "--gguf" || a == "--model" || a == "-m") gguf = val(a.c_str());
        else if (a == "--prompt-ids") ids_file = val("--prompt-ids");
        else if (a == "--prompt") {
            prompt = val("--prompt");
            print_text = true;
        } else if (a == "--tokenize-bin") tok_bin = val("--tokenize-bin");
        else if (a == "--n-predict") n_predict = std::atoi(val("--n-predict").c_str());
        else if (a == "--ctx" || a == "--max-context") opt.ctx = std::atoi(val(a.c_str()).c_str());
        else if (a == "--prefill-chunk") opt.prefill_chunk = std::atoi(val("--prefill-chunk").c_str());
        else if (a == "--prefill-block") opt.prefill_block = std::atoi(val("--prefill-block").c_str());
        else if (a == "--no-ep") opt.ep_prefill = false;
        else if (a == "--ep") opt.ep_prefill = true;
        else if (a == "--expert-vram-gib") opt.expert_vram_gib = std::atof(val("--expert-vram-gib").c_str());
        else if (a == "--pin-ram-gib") opt.pin_ram_gib = std::atof(val("--pin-ram-gib").c_str());
        else if (a == "--mtp-ram") opt.mtp_ram = true;
        else if (a == "--vram-ledger") opt.vram_ledger = true;
        else if (a == "--pf-scratch-borrow") opt.pf_scratch_borrow = true;
        else if (a == "--decode-slack-mib") {
            const std::string value = val("--decode-slack-mib");
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end != '\0' || parsed < 0 || parsed > (1L << 20)) {
                std::fprintf(stderr, "--decode-slack-mib requires a whole number of MiB >= 0\n");
                return 1;
            }
            opt.decode_slack_mib = (int) parsed;
        }
        else if (a == "--thp") opt.thp = true;
        else if (a == "--gpus" || a == "--device") opt.gpus = parse_ints(val(a.c_str()));
        else if (a == "--offload") {
            const std::string m = val("--offload");
            if (m == "auto") opt.offload = ling::OffloadMode::kAuto;
            else if (m == "gpu") opt.offload = ling::OffloadMode::kGpu;
            else if (m == "mix") opt.offload = ling::OffloadMode::kMix;
            else if (m == "cpu") opt.offload = ling::OffloadMode::kCpu;
            else throw std::runtime_error("unknown --offload " + m);
        } else if (a == "--mix-k-gpu") opt.mix_k_gpu = std::atoi(val("--mix-k-gpu").c_str());
        else if (a == "--cpu-threads") opt.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--kv") {
            const std::string m = val("--kv");
            if (m == "fp16" || m == "f16") opt.kv_q8 = false;
            else if (m == "q8" || m == "int8") opt.kv_q8 = true;
            else throw std::runtime_error("unknown --kv " + m);
        } else if (a == "--no-graph") opt.use_graph = false;
        else if (a == "--no-cache-warm") opt.cache_warm = false;
        else if (a == "--mtp") opt.load_mtp = true;
        else if (a == "--mtp-window") {
            const std::string v = val("--mtp-window");
            size_t used = 0; long n = std::stol(v, &used);
            if (used != v.size() || n < 0 || n > INT_MAX) throw std::runtime_error("invalid --mtp-window " + v);
            opt.mtp_window = (int) n;
        } else if (a == "--mtp-catchup") {
            const std::string v = val("--mtp-catchup");
            if (v == "kv") opt.mtp_catchup_kv = true;
            else if (v == "full") opt.mtp_catchup_kv = false;
            else throw std::runtime_error("unknown --mtp-catchup " + v);
        } else if (a == "--mtp-check") {
            opt.load_mtp = true;
            mtp_check = true;
        } else if (a == "--spec-k") {
            const std::string v = val("--spec-k");
            if (v == "auto") {
                spec_k = -1;
                opt.load_mtp = true;
            } else {
                // (up to 7 here; the window's rows cap it below - 3 unless --lookup-maxk above 3 sized them for 8)
                spec_k = std::max(0, std::min(ling::Model::kMaxWinCap - 1, std::atoi(v.c_str())));
                if (spec_k > 0) opt.load_mtp = true;
            }
        } else if (a == "--draft-floor") {
            draft_floor = (float) std::atof(val("--draft-floor").c_str());
        } else if (a == "--mmproj") {
            opt.mmproj_path = val("--mmproj");
        } else if (a == "--mmi1") {
            mmi1_file = val("--mmi1");
        } else if (a == "--image") {
            image_file = val("--image");
        } else if (a == "--vision-dump-emb") {
            vision_dump_emb = val("--vision-dump-emb");
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--drafting") {
            const ling::drafting::Choice d = ling::drafting::parse(val("--drafting"));
            if (d.known) {
                spec_k = d.spec_k;
                if (d.load_mtp) opt.load_mtp = true;
                draft_measure = d.measure;
            }
        } else if (a == "--vision") {
            const std::string v = val("--vision");
            if (v == "off" || v == "0") opt.mmproj_path.clear();
        } else if (a == "--kv-reuse-gib") {
            const std::string value = val("--kv-reuse-gib");
            char* end = nullptr;
            const double parsed = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) {
                std::fprintf(stderr, "--kv-reuse-gib requires a finite nonnegative number\n");
                return 1;
            }
            opt.kv_reuse_gib = parsed;
        } else if (a == "--reserve-gb") opt.reserve_gb = std::atof(val("--reserve-gb").c_str());
        else if (a == "--ram-cap-gib") opt.ram_cap_gib = std::atof(val("--ram-cap-gib").c_str());
        else if (a == "--repeatable") opt.repeatable = true;
        else if (a == "--lane-parity") opt.lane_parity = true;
        else if (a == "--lane-mixed") opt.lane_mixed = true;
        else if (a == "--no-promo") opt.no_promo = true;
        else if (a == "--host-sparse") opt.host_sparse = true;
        else if (a == "--sparse-fetch") {
            std::string err;
            if (!ling::sfetch::parse(val("--sparse-fetch"), opt.sparse_fetch, err)) throw std::runtime_error(err);
            opt.sparse_fetch_given = true;
        } else if (a == "--sparse-fetch-dram-gbs")
            opt.sparse_fetch_dram_gbs = std::max(0.0, std::atof(val("--sparse-fetch-dram-gbs").c_str()));
        else if (a == "--promote-async") opt.promote_async = std::max(0, std::min(64, std::atoi(val("--promote-async").c_str())));
        else if (a == "--onepass-cuts") opt.onepass_cuts = true;
        else if (a == "--pf-prestream") opt.pf_prestream = true;
        else if (a == "--pf-prestream-gib") {
            const std::string value = val("--pf-prestream-gib");
            char* end = nullptr;
            const double parsed = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) {
                std::fprintf(stderr, "--pf-prestream-gib requires a finite nonnegative number\n");
                return 1;
            }
            opt.pf_prestream_gib = parsed;
        } else if (a == "--pf-prestream-min") opt.pf_prestream_min = std::max(1, std::atoi(val("--pf-prestream-min").c_str()));
        else if (a == "--pf-hybrid") opt.pf_hybrid = true;
        else if (a == "--pf-hybrid-max") opt.pf_hybrid_max = std::max(49, std::atoi(val("--pf-hybrid-max").c_str()));
        else if (a == "--pf-hybrid-gain") opt.pf_hybrid_gain = std::max(0.0, std::min(0.9, std::atof(val("--pf-hybrid-gain").c_str())));
        else if (a == "--pf-hybrid-rates") {
            // PCIe GB/s, DDR GB/s, lane GB/s, lane us a row[, lane us a call]
            const std::string value = val("--pf-hybrid-rates");
            double v[5] = {opt.pf_rates.pcie_bps / 1e9, opt.pf_rates.ram_bps / 1e9, opt.pf_rates.lane_bps / 1e9,
                           opt.pf_rates.lane_row_s * 1e6, opt.pf_rates.lane_call_s * 1e6};
            int k = 0;
            size_t p0 = 0;
            bool ok = true;
            while (p0 <= value.size() && k < 5) {
                const size_t p1 = std::min(value.find(',', p0), value.size());
                const std::string f = value.substr(p0, p1 - p0);
                char* end = nullptr;
                const double d = std::strtod(f.c_str(), &end);
                if (f.empty() || *end != '\0' || !std::isfinite(d) || d <= 0.0) ok = false;
                else v[k] = d;
                ++k;
                p0 = p1 + 1;
            }
            if (!ok || k < 4 || p0 <= value.size()) {
                std::fprintf(stderr, "--pf-hybrid-rates wants PCIE_GBS,DDR_GBS,LANE_GBS,ROW_US[,CALL_US] (positive)\n");
                return 1;
            }
            opt.pf_rates.pcie_bps = v[0] * 1e9;
            opt.pf_rates.ram_bps = v[1] * 1e9;
            opt.pf_rates.lane_bps = v[2] * 1e9;
            opt.pf_rates.lane_row_s = v[3] * 1e-6;
            opt.pf_rates.lane_call_s = v[4] * 1e-6;
        }
        else if (a == "--lane-graph") opt.lane_graph = true;
        else if (a == "--auto-sort-gpus") opt.auto_sort_gpus = true;
        else if (a == "--no-auto-sort-gpus") opt.auto_sort_gpus = false;
        else if (a == "--direct") opt.direct_io = true;
        else if (a == "--no-direct") opt.direct_io = false;
        else if (a == "--recalibrate") opt.recalibrate = true;
        else if (a == "--no-profile") opt.no_profile = true;
        else if (a == "--profile") opt.profile_path = val("--profile");
        else if (a == "--profile-out") opt.profile_out = val("--profile-out");
        else if (a == "--profile-accumulate") {
            const std::string value = val("--profile-accumulate");
            char* end = nullptr;
            const double parsed = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0 || parsed > 1e12) {
                std::fprintf(stderr, "--profile-accumulate: expected a half-life in tokens >= 0 (0 = off), got '%s'\n",
                             value.c_str());
                return 1;
            }
            opt.profile_accumulate = parsed;
        }
        else if (a == "--profile-readonly") opt.profile_readonly = true;
        else if (a == "--profile-save-every") opt.profile_save_every = std::max(0, std::atoi(val("--profile-save-every").c_str()));
        // the VRAM expert cache's placement rules (src/ling/ling_cache_policy.hpp; defaults = the engine before them)
        else if (a == "--warm-min-tokens") opt.cpol.warm_min_tokens = std::max(0, std::atoi(val("--warm-min-tokens").c_str()));
        else if (a == "--warm-blend") opt.cpol.warm_blend = std::max(0.0f, std::min(1.0f, (float) std::atof(val("--warm-blend").c_str())));
        else if (a == "--promo-hyst") opt.cpol.promo_hyst = std::max(0.0f, (float) std::atof(val("--promo-hyst").c_str()));
        else if (a == "--promo-margin") opt.cpol.promo_margin = std::max(0.0f, (float) std::atof(val("--promo-margin").c_str()));
        else if (a == "--promo-decay") opt.cpol.promo_decay = std::max(0.5f, std::min(1.0f, (float) std::atof(val("--promo-decay").c_str())));
        else if (a == "--promo-budget") opt.cpol.promo_budget = std::max(0, std::min(4096, std::atoi(val("--promo-budget").c_str())));
        else if (a == "--cal-file") opt.cal_file = val("--cal-file");
        else if (a == "--restore-dir") opt.restore_dir = val("--restore-dir");
        else if (a == "--restore-dir-max-mb") opt.restore_dir_max_mb = (size_t) std::max(0, std::atoi(val("--restore-dir-max-mb").c_str()));
        else if (a == "--restore-ram-mib") opt.restore_ram_mib = (size_t) std::max(0, std::atoi(val("--restore-ram-mib").c_str()));
        else if (a == "--restore-dedup") opt.restore_dedup = true;
        else if (a == "--lookahead") {
            const std::string v = val("--lookahead");
            opt.lookahead = (v == "on" || v == "1") ? 1 : (v == "off" || v == "0" ? 0 : -1);
        } else if (a == "--lookup-min-gram") {
            const std::string v = val("--lookup-min-gram");
            size_t used = 0; long n = std::stol(v, &used);
            if (used != v.size() || n < 2 || n > 16) throw std::runtime_error("invalid --lookup-min-gram " + v);
            opt.lookup_min_gram = (int) n;
        } else if (a == "--lookup-window") {
            const std::string v = val("--lookup-window");
            if (v == "all") {
                opt.lookup_window = 0;
            } else {
                size_t used = 0;
                long n = -1;
                try { n = std::stol(v, &used); } catch (...) { used = 0; }
                if (used != v.size() || n < 16 || n > (1L << 30)) throw std::runtime_error("invalid --lookup-window " + v);
                opt.lookup_window = (int) n;
            }
        } else if (a == "--lookup-maxk") {
            const std::string v = val("--lookup-maxk");
            size_t used = 0;
            long n = -1;
            try { n = std::stol(v, &used); } catch (...) { used = 0; }
            if (used != v.size() || n < 1 || n > ling::Model::kMaxWinCap - 1)
                throw std::runtime_error("invalid --lookup-maxk " + v);
            opt.lookup_maxk = (int) n;
            opt.win_cap = n > ling::Model::kMaxWin - 1 ? ling::Model::kMaxWinCap : ling::Model::kMaxWin;
        } else if (a == "--lookup-gate") {
            const std::string v = val("--lookup-gate");
            if (v == "on") opt.lookup_gate = true;
            else if (v == "off") opt.lookup_gate = false;
            else throw std::runtime_error("invalid --lookup-gate " + v);
        } else if (a == "--lookup") {
            const std::string v = val("--lookup");
            lookup_mode = (v == "on" || v == "1") ? 1 : (v == "off" || v == "0" ? 0 : -1);
        } else if (a == "--draft-cum") draft_cum = (float) std::atof(val("--draft-cum").c_str());
        else if (a == "--prefill") (void) val("--prefill");  // accepted for contract compatibility
        else if (a == "--bench-lane") bench_lane = true;
        else if (a == "--dump-decode-logits") dump_decode_logits = val("--dump-decode-logits");
        else if (a == "--temp") temp = (float) std::atof(val("--temp").c_str());
        else if (a == "--top-k") top_k = std::atoi(val("--top-k").c_str());
        else if (a == "--top-p") top_p = (float) std::atof(val("--top-p").c_str());
        else if (a == "--sampling") {
            const std::string m = val("--sampling");
            if (m == "host") gpu_sample = false;
            else if (m == "gpu") gpu_sample = true;
            else throw std::runtime_error("unknown --sampling " + m);
        } else if (a == "--seed") seed = (unsigned) std::strtoul(val("--seed").c_str(), nullptr, 10);
        else if (a == "--print-text") print_text = true;
        else if (a == "--no-stop") no_stop = true;
        else throw std::runtime_error("unknown argument " + a);
    }
    spec_k = std::min(spec_k, opt.win_cap - 1);   // (default rows 4: --spec-k 0..3 as before)
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-ling: %s\n", e.what());
        print_usage(stderr);
        return 2;
    }

    if (bench_lane) {
        const bool ok = ling::par::bench_lane_verify(300);
        return ok ? 0 : 1;
    }
    log_env_settings();
    if (gguf.empty() || (!serve_mode && ids_file.empty() && prompt.empty() && vision_dump_emb.empty())) {
        print_usage(stderr);
        return 1;
    }

    if (const char* sd = std::getenv("LING_SEAM_DIR")) opt.seam_dir = sd;
    if (const char* ro = std::getenv("LING_PROFILE_READONLY"); ro != nullptr && ro[0] != '\0' && std::strcmp(ro, "0") != 0)
        opt.profile_readonly = true;
    if (opt.profile_readonly && !opt.profile_out.empty()) {
        // (a measurement: the placement profile is read as given and no run writes it - not at a stop, not every N)
        std::fprintf(stderr, "INFO --profile-readonly: --profile-out %s ignored, the profile is not written\n",
                     opt.profile_out.c_str());
        opt.profile_out.clear();
    }

    try {
        const auto t_load0 = std::chrono::steady_clock::now();
        ling::Model model(gguf, opt);
        const double load_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::fprintf(stderr, "%s\nload: %.2f s\n", model.info().c_str(), load_s);
        print_mem(opt.gpus);
        if (serve_mode)
            return serve_loop(model, spec_k, draft_floor, draft_cum, lookup_mode, opt.recalibrate, draft_measure,
                              gpu_sample);

        if (!vision_dump_emb.empty()) {
            const ling::VisionGeo* vg = model.vision();
            if (!vg) throw std::runtime_error("--vision-dump-emb requires --mmproj PATH");
            CliPic pic;
            std::string verr;
            if (!mmi1_file.empty()) {
                std::vector<CliPic> vp;
                if (!read_mmi1_file(mmi1_file, vp, verr) || vp.empty()) throw std::runtime_error(verr);
                pic = std::move(vp[0]);
            } else if (!image_file.empty()) {
                if (!read_ppm_or_image(image_file, *vg, pic, verr)) throw std::runtime_error(verr);
            } else {
                throw std::runtime_error("--vision-dump-emb requires --image or --mmi1");
            }
            std::vector<float> rows;
            const auto tv0 = std::chrono::steady_clock::now();
            if (!model.encode_image(pic.rgb.data(), pic.width, pic.height, rows, verr)) throw std::runtime_error(verr);
            const double vms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3;
            std::ofstream of(vision_dump_emb, std::ios::binary);
            of.write((const char*) rows.data(), (std::streamsize) (rows.size() * sizeof(float)));
            std::fprintf(stderr, "vision: %dx%d -> %zu tokens (%zu floats) in %.1f ms (room=%s)\n",
                         pic.width, pic.height, rows.size() / (size_t) model.cfg().n_embd, rows.size(), vms,
                         model.vision_room());
            return 0;
        }

        std::vector<int> ids = !ids_file.empty() ? read_ids(ids_file) : tokenize(tok_bin, gguf, prompt);

        if (!mmi1_file.empty() || !image_file.empty()) {
            const ling::VisionGeo* vg = model.vision();
            if (!vg) throw std::runtime_error("--image / --mmi1 requires --mmproj PATH");
            std::vector<CliPic> pics;
            std::string verr;
            if (!mmi1_file.empty()) {
                if (!read_mmi1_file(mmi1_file, pics, verr)) throw std::runtime_error(verr);
            } else {
                CliPic pic;
                if (!read_ppm_or_image(image_file, *vg, pic, verr)) throw std::runtime_error(verr);
                // Expand single <|image_pad|> placeholder in ids if present; otherwise insert <|vision_start|>...<|vision_end|> before user text
                const int ntok = vg->tokens(pic.width, pic.height);
                std::vector<int> expanded;
                bool found = false;
                for (size_t k = 0; k < ids.size(); ++k) {
                    if (!found && ids[k] == vg->image_token) {
                        pic.start = (int64_t) expanded.size();
                        for (int j = 0; j < ntok; ++j) expanded.push_back(vg->image_token);
                        found = true;
                    } else {
                        expanded.push_back(ids[k]);
                    }
                }
                if (!found) {
                    // Wrap with standard Ling chat template if raw prompt was passed
                    expanded.clear();
                    expanded.push_back(vg->image_start);
                    pic.start = (int64_t) expanded.size();
                    for (int j = 0; j < ntok; ++j) expanded.push_back(vg->image_token);
                    expanded.push_back(vg->image_end);
                    expanded.insert(expanded.end(), ids.begin(), ids.end());
                }
                ids = std::move(expanded);
                pics.push_back(std::move(pic));
            }
            std::vector<ling::Model::Image> mimgs;
            for (const auto& q : pics) {
                ling::Model::Image im;
                im.start = q.start;
                im.width = q.width;
                im.height = q.height;
                const auto tv0 = std::chrono::steady_clock::now();
                if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, verr)) throw std::runtime_error(verr);
                const double vms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3;
                std::fprintf(stderr, "vision: %dx%d (%zu tok) encoded in %.1f ms (room=%s)\n",
                             q.width, q.height, im.rows.size() / (size_t) model.cfg().n_embd, vms, model.vision_room());
                mimgs.push_back(std::move(im));
            }
            model.set_images(std::move(mimgs));
        }
        if (ids.empty()) throw std::runtime_error("empty prompt");
        if ((int) ids.size() + n_predict > opt.ctx) throw std::runtime_error("sequence does not fit --ctx");

        const ling::Config& c = model.cfg();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= c.vocab) {
                throw std::runtime_error("prompt token id " + std::to_string(ids[i]) + " at index " +
                                         std::to_string(i) + " out of range [0, " + std::to_string(c.vocab) + ")");
            }
        }
        const char* lo = std::getenv("LING_LOGITS_OUT");
        FILE* lf = lo != nullptr ? std::fopen(lo, "wb") : nullptr;
        if (lo != nullptr && lf == nullptr) throw std::runtime_error(std::string("cannot open ") + lo);

        if (mtp_check) {
            const char* mlo = std::getenv("LING_MTP_LOGITS_OUT");
            FILE* mlf = mlo != nullptr ? std::fopen(mlo, "wb") : nullptr;
            std::vector<float> h_log((size_t) c.vocab);
            float* d_hn_copy = nullptr;
            cudaSetDevice(model.output_dev());
            cudaMalloc(&d_hn_copy, (size_t) c.n_embd * 4);
            for (size_t t = 0; t < ids.size(); ++t) {
                const float* lg = model.step(ids[t], (int) t);
                if (lf != nullptr) {
                    cudaMemcpyAsync(h_log.data(), lg, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                    model.output_stream());
                    cudaStreamSynchronize(model.output_stream());
                    std::fwrite(h_log.data(), 4, (size_t) c.vocab, lf);
                }
                if (t + 1 < ids.size()) {
                    cudaMemcpyAsync(d_hn_copy, model.last_h_nextn(), (size_t) c.n_embd * 4, cudaMemcpyDeviceToDevice,
                                    model.output_stream());
                    const float* mlg = model.mtp_step(d_hn_copy, ids[t + 1], (int) t + 1);
                    if (mlf != nullptr) {
                        cudaMemcpyAsync(h_log.data(), mlg, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        std::fwrite(h_log.data(), 4, (size_t) c.vocab, mlf);
                    }
                }
            }
            cudaFree(d_hn_copy);
            if (mlf != nullptr) std::fclose(mlf);
            if (lf != nullptr) std::fclose(lf);
            std::fprintf(stderr, "mtp-check: completed %zu trunk + %zu MTP positions\n", ids.size(),
                         ids.size() > 0 ? ids.size() - 1 : 0);
            return 0;
        }

        std::vector<float> all_logits;
        const bool prof_req = ling::prof::enabled();   // (part H: the one-shot run is one request)
        if (prof_req) {
            ling::prof::g().begin(1);
            ling::prof::g().add_prompt_tokens((uint64_t) ids.size());
        }
        const auto t_pf0 = std::chrono::steady_clock::now();
        const float* logits = model.prefill(ids.data(), (int) ids.size(), 0, lf != nullptr ? &all_logits : nullptr);
        cudaSetDevice(model.output_dev());
        cudaStreamSynchronize(model.output_stream());
        FILE* dlf = !dump_decode_logits.empty() ? std::fopen(dump_decode_logits.c_str(), "wb") : nullptr;
        auto dump_one_logit = [&](const float* dev_lg) {
            if (dlf == nullptr) return;
            std::vector<float> hlg((size_t) c.vocab);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(hlg.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            std::fwrite(hlg.data(), sizeof(float), (size_t) c.vocab, dlf);
        };
        dump_one_logit(logits);
        const double pf_total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        const double warm_s = model.last_warm_s();
        const double pf_compute_s = std::max(1e-6, pf_total_s - warm_s);
        std::fprintf(stderr, "prompt: %zu tokens in %.3f s (%.1f t/s; compute %.3f s = %.1f t/s, cache warm %.3f s)\n",
                     ids.size(), pf_total_s, (double) ids.size() / pf_total_s, pf_compute_s,
                     (double) ids.size() / pf_compute_s, warm_s);
        if (lf != nullptr && !all_logits.empty()) {
            std::fwrite(all_logits.data(), 4, all_logits.size(), lf);
        }

        std::vector<int> out;
        std::vector<float> h_logits;
        if (temp > 0.0f || lf != nullptr) h_logits.resize((size_t) c.vocab);
        std::mt19937 rng(seed);
        int pos = (int) ids.size();
        unsigned long long spec_drafted = 0, spec_accepted = 0, spec_steps = 0;
        const bool use_spec = (spec_k != 0) && model.has_mtp() && lf == nullptr;
        const auto t_dec0 = std::chrono::steady_clock::now();

        auto pick_token = [&](const float* lg_row) -> int {
            if (temp <= 0.0f) return model.argmax_logits(lg_row);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), lg_row, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            return sample_host(h_logits, temp, top_k, top_p, rng);
        };
        auto emit_tok = [&](int tok) -> bool {
            if (!no_stop && c.is_stop_id(tok)) return false;
            out.push_back(tok);
            if (print_text) {
                const std::string piece = model.detokenize_one(tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            return true;
        };

        if (!use_spec) {
            for (int g = 0; g < n_predict; ++g) {
                const int next_id = pick_token(logits);
                if (!emit_tok(next_id)) break;
                if (g + 1 < n_predict || lf != nullptr || dlf != nullptr) {
                    logits = model.step(next_id, pos++);
                    if (prof_req) ling::prof::g().add_window(1);
                    dump_one_logit(logits);
                    if (lf != nullptr) {
                        cudaSetDevice(model.output_dev());
                        cudaMemcpyAsync(h_logits.data(), logits, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        std::fwrite(h_logits.data(), 4, (size_t) c.vocab, lf);
                    }
                }
            }
        } else {
            // Adaptive speculative window controller (Playbook ch. 08: Extra streak + break-even backoff)
            const bool auto_spec = (spec_k < 0);
            const bool high_vram = model.vram_res_frac() >= 0.65;
            const int base_k = auto_spec ? (high_vram ? 1 : 2) : spec_k;
            const int max_k_lim = auto_spec ? 2 : spec_k;
            const float f0 = auto_spec ? 0.25f : 0.0f;
            int streak = 0, pause = 0, wait_p = 16;
            double acc_ema = 0.65;

            int cur_tok = pick_token(logits);
            bool alive = (n_predict > 0) && emit_tok(cur_tok);
            std::vector<int> drafts;
            std::vector<float> confs;
            while (alive && (int) out.size() < n_predict && pos < opt.ctx - 1) {
                const int rem = std::min(n_predict - (int) out.size(), opt.ctx - 1 - pos);
                int want_k = base_k;
                if (auto_spec) {
                    if (pause > 0) {
                        --pause;
                        want_k = 0;
                    } else {
                        want_k = std::min(max_k_lim, base_k + (streak >= 2 ? 1 : 0));
                    }
                }
                want_k = std::min(want_k, std::min(model.win_cap() - 1, rem - 1));
                drafts.clear();
                if (want_k > 0) {
                    model.mtp_draft(cur_tok, pos, want_k, draft_floor, drafts, confs, f0);
                }
                const int K = (int) drafts.size();
                if (K == 0) {
                    logits = model.step(cur_tok, pos++);
                    if (prof_req) ling::prof::g().add_window(1);
                dump_one_logit(logits);
                    cur_tok = pick_token(logits);
                    alive = emit_tok(cur_tok);
                    ++spec_steps;
                    continue;
                }
                int win_toks[ling::Model::kMaxWinCap];
                win_toks[0] = cur_tok;
                for (int i = 0; i < K; ++i) win_toks[1 + i] = drafts[(size_t) i];
                const int W = 1 + K;
                const float* wlogits = model.step_window(win_toks, W, pos);

                int pred[ling::Model::kMaxWinCap];
                if (temp <= 0.0f) {
                    model.argmax_rows(wlogits, W, pred);
                } else {
                    for (int t = 0; t < W; ++t) pred[t] = pick_token(wlogits + (size_t) t * c.vocab);
                }

                int kept = 0;
                while (kept < K && pred[kept] == drafts[(size_t) kept]) ++kept;
                const int n_accept = 1 + kept;  // trunk positions [pos .. pos + kept] accepted
                model.commit_window(n_accept, W, pos, win_toks);
                if (prof_req) {
                    ling::prof::g().add_window(n_accept);
                    ling::prof::g().add_draft(false, K, kept);
                }
                pos += n_accept;

                spec_drafted += (unsigned long long) K;
                spec_accepted += (unsigned long long) kept;
                ++spec_steps;

                if (auto_spec) {
                    streak = (kept == K) ? (streak + 1) : 0;
                    const double step_rate = (double) kept / (double) K;
                    acc_ema = 0.85 * acc_ema + 0.15 * step_rate;
                    const double be = 0.25;
                    if (acc_ema < be) {
                        pause = wait_p;
                        wait_p = std::min(wait_p * 2, 128);
                        acc_ema = 0.55;
                    } else if (kept > 0) {
                        wait_p = 16;
                    }
                }

                // Emit accepted drafts + bonus token pred[kept]
                for (int i = 0; i < kept && (int) out.size() < n_predict; ++i) {
                    alive = emit_tok(drafts[(size_t) i]);
                    if (!alive) break;
                }
                if (!alive || (int) out.size() >= n_predict) break;
                cur_tok = pred[kept];
                alive = emit_tok(cur_tok);
            }
        }
        cudaSetDevice(model.output_dev());
        cudaStreamSynchronize(model.output_stream());
        const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (print_text && !out.empty()) {
            std::printf("\n");
            std::fflush(stdout);
        }

        if (!out.empty()) {
            std::fprintf(stderr, "decode: %zu tokens in %.3f s (%.2f t/s)\n", out.size(), dec_s,
                         dec_s > 0.0 ? (double) out.size() / dec_s : 0.0);
            if (!print_text) {
                std::printf("ids:");
                for (int id : out) std::printf(" %d", id);
                std::printf("\n");
            }
        }

        if (use_spec && spec_steps > 0) {
            std::fprintf(stderr, "speculative (MTP): %llu/%llu drafts accepted (%.1f%%), avg %.2f tok/step (%llu steps)\n",
                         spec_accepted, spec_drafted,
                         spec_drafted > 0 ? 100.0 * (double) spec_accepted / (double) spec_drafted : 0.0,
                         (double) out.size() / (double) spec_steps, spec_steps);
        }
        const ling::TierStats st = model.stats();
        if (st.picks > 0) {
            std::fprintf(stderr,
                         "expert tier (decode): %llu/%llu VRAM hits (%.1f%%), %llu copied, %llu admitted, %llu cpu-lane\n",
                         st.vram_hits, st.picks, 100.0 * (double) st.vram_hits / (double) st.picks, st.copied,
                         st.admitted, st.cpu_lane);
        }
        if (model.opts().sparse_fetch_given)
            std::fprintf(stderr, "sparse-fetch (%s): %llu misses fetched, %llu on the lane (experts a layer and window), "
                                 "lane %.1f GB/s, fetch %.1f GB/s (sampled)\n",
                         ling::sfetch::mode_name(model.sparse_fetch_mode()), st.sf_fetch, st.sf_lane,
                         st.sf_lane_ms > 0.0 ? st.sf_lane_bytes / (st.sf_lane_ms * 1e6) : 0.0,
                         st.sf_fetch_ms > 0.0 ? st.sf_fetch_bytes / (st.sf_fetch_ms * 1e6) : 0.0);
        if (model.opts().promote_async > 0)
            std::fprintf(stderr, "promote-async: %llu started, %llu switched in between tokens, %llu dropped, %llu without a free buffer\n",
                         st.promo_async_issued, st.promo_async_switched, st.promo_async_dropped, st.promo_async_no_buf);
        if (int ke = hy4::k::errors(); ke > 0)
            std::fprintf(stderr, "WARNING: %d kernel launch errors (%s)\n", ke, hy4::k::first_fault().c_str());
        if (prof_req) std::fprintf(stderr, "%s\n", ling::prof::g().line().c_str());
        if (lf != nullptr) std::fclose(lf);
        if (dlf != nullptr) std::fclose(dlf);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-ling: %s\n", e.what());
        return 1;
    }
    return 0;
}
