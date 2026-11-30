# HyperLing

**Ling 3.2 Air at full speed on one 24 GB GPU + 64 GB RAM - a Project Maya fork.**

```
git clone https://github.com/neyisyavuz-afk/hyperling
cd hyperling
./hyperling.sh
```

That is all (Linux, NVIDIA card with 24 GB, 64 GB RAM, the NVIDIA driver and the CUDA toolkit 12.4 or newer). The first
run checks the PC, builds the engine, downloads the model (59 GB, plus a 0.9 GB vision file), writes the configuration
with HyperLing's recommended options and starts the server: an OpenAI-compatible API and Maya's dashboard on
http://localhost:8080. Later runs start it right away. Details under "Quickstart" below.

HyperLing is a fork of [Project Maya](https://github.com/mw00/project-maya) v1.1.84 that changes only Maya's Ling
engine (`maya-ling`, `src/ling`) and the parts of the server it needs. The goal is one consumer PC - a 24 GB
NVIDIA card and a 64 GB RAM budget - running Ling 3.2 Air's largest Maya quant (Maya-L, IQ3_S, 59.2 GB) over its
full 262,144-token context at 80+ tokens/s.

## vs. Project Maya v1.1.84

Decode in tokens/s from the v0.1.0 release's CLI measurements, one run per entry at system load 3–7.
Maya used the fastest tested configuration within the 54 GiB limit (`--ram-cap-gib 32` with `--restore-dir`).
The dash marks an unmeasured depth.

| Context depth | 40k | 80k | 140k | 150k | 200k | 250k |
|---|---:|---:|---:|---:|---:|---:|
| Project Maya v1.1.84 | 47.4 | 31.4 | 33.9 | — | 25.0 | 16.5 |
| HyperLing v0.1.0 | 121.9 | 107.4 | 96.9 | 99.4 | 83.0 | 91.2 |
| v0.1.0 / Maya | 2.6× | 3.4× | 2.9× | — | 3.3× | 5.5× |

![CLI decode comparison between Project Maya and HyperLing v0.1.0](assets/hyperling-decode-cli.svg)

## v0.2.0 vs v0.1.0

Long-context gate through the OpenAI-compatible server, with a fixed expert profile and the median of three runs
per version and depth. The v0.1.0 comparison uses the v0.1.0 engine and profile under the same server as v0.2.0.
TTFT is time to first token.

| Context depth | v0.1.0 decode (tok/s) | v0.2.0 decode (tok/s) | Decode change | v0.1.0 TTFT (s) | v0.2.0 TTFT (s) | TTFT change |
|---|---:|---:|---:|---:|---:|---:|
| 40k | 110.4 | 117.5 | +6.4% | 16.2 | 15.1 | −6.8% |
| 80k | 103.7 | 112.8 | +8.8% | 25.6 | 21.3 | −16.8% |
| 140k | 90.8 | 110.1 | +21.3% | 46.9 | 36.5 | −22.2% |
| 150k | 89.9 | 105.5 | +17.4% | 11.1 | 8.6 | −22.5% |
| 200k | 85.2 | 96.8 | +13.6% | 67.7 | 50.4 | −25.6% |
| 250k | 87.4 | 95.7 | +9.5% | 79.4 | 57.6 | −27.5% |

![OpenAI server gate decode comparison between HyperLing v0.1.0 and v0.2.0](assets/hyperling-decode.svg)

**Estimated v0.2.0 decode speedup over Maya v1.1.84** is 2.74× at 40k, 3.72× at 80k, 3.47× at 140k, 3.77× at 200k
and 6.05× at 250k. Each estimate multiplies the CLI ratio (v0.1.0 / Maya) by the server-gate ratio
(v0.2.0 / v0.1.0) at that depth. The methods differ, so the product is an approximation. Maya has no 150k result.

Both comparisons used a single RTX 3090 Ti 24 GB at 350 W with the gpu-unlock kernel module loaded
(including the Maya baseline), a Ryzen 9 5900X and 128 GB DDR4-3200. The engine ran in a systemd scope capped at
54 GiB to represent the memory available on a 64 GB PC. Testing covered this machine and the Ling-3.2-air Maya-L
IQ3_S quant with q8 KV and a 262,144-token context window. [gpu-unlock](https://github.com/Zagitta/gpu-unlock)

Lookup drafting uses exact rejection sampling. Greedy output was bit-identical across the tested lookup settings.

The recommended profile ran the whole 262,144-token window without an OOM under the 54 GiB limit. Stock Maya
v1.1.84 was OOM-killed with `--ram-cap-gib` set to 42 or 46 under that limit and needed `--restore-dir` for recall
after a side request (see C below).

> "Ling" (Ling-3.2-air) is a model by [inclusionAI](https://huggingface.co/inclusionAI/Ling-3.2-air). HyperLing is an
> independent project. It is **not** affiliated with, endorsed by or supported by inclusionAI / Ant Group or by
> Project Maya and its maintainers. Please report problems with this fork here, not upstream.

HyperLing is developed for KIste - a local AI office assistant for trades businesses (https://kiste-ai.de).

Everything else - the other engines, the setup, the dashboard, the models Maya supports - is Maya's, unchanged.
Maya's own README is [README.maya.md](README.maya.md); its docs are in [docs/](docs/README.md).

## What the fork changes

The table shows engine defaults and which options the recommended profile enables. Correctness fixes apply
automatically.

| Part | What it does | Option (default) |
|---|---|---|
| A | The RAM tier holds only the experts that are not in VRAM (plus one spare slot), instead of whole layers; an evicted VRAM expert is copied back to RAM. With a 54 GiB limit this keeps all experts in RAM (no SSD reads). | `--host-sparse` (off) |
| B | The RAM restore points (conversation checkpoints) are budgeted in the RAM they really hold, MLA rows included, and the budget reads a cgroup v2 `memory.max` (systemd, containers), crediting clean file cache. | `--restore-ram-mib N` (engine's own budget); cgroup reading *fix* |
| C | A RAM restore point always carries the MLA layers' rows; an incomplete point is skipped. Without `--restore-dir`, a conversation resumed after another request could otherwise lose its early context. | *fix* |
| D | Prefill memory: the drafter's catch-up no longer mirrors the prompt's hidden states on the host, the SSD tier's read buffer is returned after use, and `LING_MEMTRACE=1` attributes host memory. | *fix* (memory only); `LING_MEMTRACE` (off) |
| E | Sampling on the card: top-k / top-p built on the GPU, only the candidates (up to 64) read back. Same ids; requests it cannot handle stay on the host. `LING_SAMPLE_CHECK=1` compares with the host. | `--sampling gpu` (host) |
| F | CPU-lane promotions copied into spare VRAM buffers and switched in between tokens; plus a fix that writes the slot's device owner after a promotion. | `--promote-async N` (0); owner write *fix* |
| G | The MTP draft block's experts stay in RAM so their VRAM goes to the trunk; transparent huge pages for the host arena. | `--mtp-ram` (off), `--thp` (off) |
| I | MLA decode: split by waves and 16-row tiles as options, and a one-pass tensor-core decode kernel (I2). | `LING_MLA_DEC=2`, `LING_MLA_DEC_TILE`, `LING_MLA_DEC_SPLITS` (v1 kernel) |
| J | MTP catch-up writes only the KV row (no attention / MoE / head), an optional attention window for the draft block, a lookup gate without a history copy. | `--mtp-catchup kv` (full), `--mtp-window N` (0 = full), `--lookup-gate` |
| K | A request's new tokens in one prefill pass, its restore points copied out inside that pass. | `--onepass-cuts` (off) |
| L | The VRAM expert cache's placement rules as options (warm, blend, hysteresis, additive margin, decay, budget), the routing profile also counting the GPU-fetch layers, `--profile-save-every N`, and `tools/ling_cache_sim.py` to replay a trace offline. | `--warm-min-tokens 0`, `--warm-blend 1`, `--promo-hyst 1`, `--promo-margin 0`, `--promo-decay 0.98`, `--promo-budget 32` |
| N | The CPU lane also runs the layers whose gate and up have different quant types (Maya-L blk 8-11), bit-identical to ggml-cpu. | `--lane-mixed` (off) |
| O | A fused prefill MLA attention kernel, and a cap for the prefill K/V tile cache per GPU. | `LING_MLA_PF=2` (cuBLAS path), `--kv-reuse-gib G` |
| P | Prefill: the next MoE layer's missing experts are streamed into a VRAM pool ahead of time (P1); small blocks split misses between the GPU stream and the CPU lane (P2). | `--pf-prestream` (off), `--pf-hybrid` (off) |
| R | Server: a request that forces a tool call keeps the free request's prompt for Ling (thinking closed in the prefill only), so an agent's forced "write notes" turn reuses the cached prefix instead of reading the whole context again. | always (Ling only) |
| S | The phase profiler (`LING_PROF=1`) and routing trace (`LING_TRACE=file`, read by `tools/ling_trace.py`), and the lane graph (M, rebased): a window's layer sweep as one CUDA graph with the CPU lane behind doorbells. | `--lane-graph` (off), `LING_PROF` / `LING_TRACE` (off) |
| U | Server: a tool value the model wrote without `</arg_value>` ends at the next `<arg_key>`, not inside the value; optional empty values can be left out by schema. | always (Ling only); `MAYA_LING_EMPTY_ARGS` (see ZH) |
| W | A VRAM ledger per GPU (`--vram-ledger`), the prompt's scratch and the MTP catch-up lent from the pool's tail (`--pf-scratch-borrow`), a reserve for a dense MTP block (`--decode-slack-mib`). | all off |
| X | `--lane-graph` with `--host-sparse`: the window's start orders the promotion copies with a stream event, a save guard holds the lane back from a victim slot still being copied; mixed gate/up layers get a doorbell with `--lane-mixed`. | with `--lane-graph` |
| Y | `--sparse-fetch off\|gpu\|mix[:k]`: a host-sparse layer's misses fetched by the card, or split between card and lane by the calibration (8 misses: 0.53 instead of 0.86 ms in the model). | `off` |
| ZA / H5-I | `--restore-dedup` shares 4096-token MLA blocks from the current device rows and copies recomputed rows as needed. In the ring test model, a 200k conversation keeps 16 points in 1394 MiB where the copying ring keeps 3 in 1322 MiB. `LING_PROMPT_SPLIT=1` logs prompt timings. | Dedup in the profile, timing opt-in |
| ZB | A second fused prefill MLA kernel, `LING_MLA_PF=3` (Q, S and P in registers, cp.async double buffer): 1.5x the `=2` path, checked against cuBLAS and FP64. | `LING_MLA_PF=3` in the profile |
| ZD | `--lookup-min-gram` up to 16; the suffix search starts at max(8, min_gram), so a high minimum still finds its match. | `--lookup-min-gram 10` in the profile |
| ZF | Server: Ling's own answer tokens as the history (`MAYA_LING_AS_WRITTEN`), a leaked call kept with its repaired ids. | `1` in the profile |
| ZG | Two I3 ideas as options in the I2 decode: `LING_MLA_COMBINE=2` (wider, prefetching LSE combine), `LING_MLA_DEC_SPLITS=full`, `LING_MLA_DEC_UNPACK=2` (q8 unpack without conversion instructions). Combine and unpack are bit-identical to kernel 2; full splits change the rounding at T=1 (84 instead of 83 splits). | in the profile |
| ZH | Server: Ling's empty optional arguments by schema, `typed` by default (no empty value where the schema takes no string); `all` and `keep` on request. | `typed` (no env) |
| H5-B | The lookup's gram index over the whole context (`--lookup-window N\|all`) and an adaptive draft length (`--lookup-maxk 1..7`); verify windows up to 8 rows. | off; `win_cap` 4 |
| H5-C | `--profile-accumulate TOKENS` blends a run's counts into the saved profile (half-life in tokens); `--profile-readonly`; every save atomic. | off; readonly off |
| Z | `MAYA_REQ_DUMP` (off) records requests; `tools/ling_replay.py`, `ling_replay_build.py` and `ling_logsplit.py` replay a session and split its log. No recording ships with the repo. | off |

Still open after v0.2.0: the ZC measurement package (`--mtp-ram`, `--pf-hybrid`, `--promote-async`, `--mtp-window`
are measured only in part), the upstream pull requests listed under "Upstream", and `--bench` numbers.

## Measured speed

The comparisons above ran on Linux with CUDA 13.4 (`sm_86`, Release build) and PCIe 4.0 x16. In the
server gate the prompt lengths were 40,000, 82,327, 140,502, 150,000, 210,638 and 258,162 tokens.
Decode is the engine-reported generation rate. The table reports the TTFT for each workload at its own
context depth.

The earlier CLI measurements also recorded these intermediate builds (decode tokens/s):

| Build / config | 40k | 80k | 140k | 150k | 200k | 250k |
|---|---:|---:|---:|---:|---:|---:|
| HyperLing A–G (`--host-sparse`, cap 40) | 72.1 | 61.3 | 50.0 | 50.6 | 44.2 | 41.1 |
| + I2 decode kernel | 86.0 | — | 75.0 | — | — | — |
| + J, K, E | 99.9 | — | 86.4 | — | — | — |

Other figures from the same machine:

- RAM tier with `--host-sparse`: 38.8 GiB instead of 51.3 GiB, no expert read from the SSD; peak anonymous memory
  46 GiB in the gate, no OOM inside the 54 GiB limit. v1.1.84 with `--ram-cap-gib` 42 or 46 was OOM-killed there.
- MLA decode kernel I2, 140k context, 3 rows (drafting): 459 us instead of 1874 us per layer (4.08x, 63.7 TFLOPS).
- Fused prefill MLA kernel (O): 1.75-1.82x the cuBLAS path's attention time at every depth measured.
- Forced tool call after a 60k conversation (R): 60,056 of 60,060 prompt tokens from the cache, 2.0 s, instead
  of 29.9 s cold.

## How the answers were checked

- **Bit-identical to v1.1.84:** greedy output with `--host-sparse` (drafting off, `--no-promo`), same sha256 as the
  stock engine. `--lane-mixed`: 60 cases against ggml-cpu, every float equal (`ling_lane_mixed_test`).
  `--sampling gpu`: 0 differences, largest |dp| = 0 over the test rows, ties, -0.0, top_k 1/5/20/64
  (`ling_sample_test`). Placement options (L, F, P1) change where an expert is computed, never which experts or
  weights.
- **Against an FP64 reference, not bit-identical:** I2 (`LING_MLA_DEC=2`): 252 cases (q8 and f16 KV, n up to
  262,144, T 1-4), worst error 1.31x the default kernel's own error against FP64; the logit KL divergence to the
  v1 kernel at 100k (1e-2) is the same size as from re-tiling alone. O (`LING_MLA_PF=2`): 8 cases against cuBLAS
  and FP64, relative error <= 1e-3. ZB (`LING_MLA_PF=3`): the bench checks it against cuBLAS and the same FP64
  reference (`ling_mla_ref::mla_pf_row`). `--onepass-cuts`: same top-1 expected; not bitwise where a mini segment
  (<= 48 tokens) used to take the CPU lane.
- **Bit-identical by construction, checked on the CPU:** `LING_MLA_COMBINE=2` and `LING_MLA_DEC_UNPACK=2`
  compute kernel 2's operands with kernel 2's instructions in the same order (the unpacker's table is checked for
  all 256 byte values against every finite FP16 scale); `--restore-dedup` keeps exactly the bytes the copying ring
  would (a point whose prefix was computed in another epoch gets its own copy). `LING_MLA_DEC_SPLITS=full` only
  regroups the same partials: 84 instead of 83 splits at T=1, so its sum rounds differently, as an explicit 84 does.
- **Lookup drafting:** the model checks every proposal with exact rejection sampling. Greedy output was
  bit-identical across the tested lookup settings (min-gram 2, 8, 10, 12 and lookup off, 512 tokens, with
  speculative verification enabled). Disabling drafting entirely changes the verification window's numerics.
- **Recall test** for the restore points (C): a code at the start of a 60k conversation, another request from
  position 0 in between, then the question: v1.1.84 without `--restore-dir` 0/3, HyperLing 3/3 (6/6 over two
  configs).
- CPU unit tests: `ling_unit_test`, `ling_sample_test`, `ling_lane_mixed_test`, `ling_lane_graph_test`,
  `ling_lookup_index_test`, `ling_vram_plan_test`, `serve/test_ling_forced_tool.py`, `serve/test_ling_call_tokens.py`,
  `serve/test_ling_as_written.py`, `serve/test_req_dump.py`, `tools/test_ling_replay.py`.

## Quickstart

**You need:** Linux; one NVIDIA card with 24 GB (RTX 3090, 3090 Ti, 4090, 5090 or larger; maya-ling runs from the
V100 / RTX 20 on); 64 GB RAM; the NVIDIA driver and the CUDA toolkit 12.4 or newer (`nvcc`); a C++ compiler
(`g++`), `git`, Python 3.10+ with `venv`; about 62 GB free disk for the model. Measured with CUDA 13.4 and driver
595.

```
git clone https://github.com/neyisyavuz-afk/hyperling
cd hyperling
./hyperling.sh
```

`./hyperling.sh` checks the card's VRAM and the RAM (a clear message and the plain-Maya alternative when they are
too small), then runs Maya's own setup with HyperLing's profile:
`./maya.sh --setup --model ling-3.2-air-maya-l --context 262144 --engine-profile configs/ling-3.2-air-24gb-64gb.json --yes --download-model`.
That setup checks the CUDA toolkit and the compiler, builds `maya-ling`, downloads the model, writes
`maya-ling-3.2-air-maya-l.json` and starts the server. Later runs of `./hyperling.sh` start the server with that
config; `./hyperling.sh --setup` sets up again (it keeps what you changed by hand). Options go through to Maya's
setup, for example `--models-dir DIR` (where the model goes), `--port N`, `--host 0.0.0.0 --api-key KEY`,
`--no-start`; `MAYA_BUILD_JOBS=N` limits the compile's parallel jobs.

**The model**, downloaded by the setup (pinned, sha256-checked, an interrupted download goes on where it stopped):

| | |
|---|---|
| Repository | [peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF) (Project Maya's quants) |
| Revision | [`eb1c04217e13453bf509f2c62d6688eb1757d844`](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF/tree/eb1c04217e13453bf509f2c62d6688eb1757d844) |
| Quant | Maya-L, IQ3_S: `Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf` (49,602,151,040 bytes) + `Ling-3.2-air-Maya-L-IQ3_S-00002-of-00002.gguf` (9,581,612,064 bytes) = 59.2 GB |
| Vision file | `vision/Ling-3.2-air-mmproj-BF16.gguf` (869,332,480 bytes) |
| Original model | [inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air), MIT License |

Files you already have: `./hyperling.sh --model-dir <folder with the .gguf files>` (checked by size and sha256).

**The recommended configuration** is [configs/ling-3.2-air-24gb-64gb.json](configs/ling-3.2-air-24gb-64gb.json), the
one measured above ("F3"). The setup lays it over the config it writes. These are the engine options, plus the
environment `LING_MLA_DEC=2 LING_MLA_PF=3 LING_MLA_COMBINE=2 LING_MLA_DEC_UNPACK=2 LING_MLA_DEC_SPLITS=full
MAYA_LING_AS_WRITTEN=1`:

```
--max-context 262144 --kv q8 --drafting on --cpu-threads 10 --ram-cap-gib 40 --pin-ram-gib 40
--host-sparse --spec-k 2 --mtp-catchup kv --onepass-cuts --sampling gpu --restore-ram-mib 7168
--pf-prestream --lane-mixed --promo-margin 2 --promo-decay 0.995 --warm-blend 0.5
--lookup-min-gram 10 --restore-dedup --profile-accumulate 1000000
```

`MAYA_LING_EMPTY_ARGS` and `LING_PROMPT_SPLIT` are deliberately not set: the engine's `typed` default applies for
Ling's empty optional arguments, and the prompt-split line is a measurement aid (`LING_PROMPT_SPLIT=1`).

The setup adds the model files, `--mmproj`, `--cal-file` and the learnt routing profile (`--profile-out`, read back
with `--profile` on the next setup).

- `--restore-dir` is not needed (C). Leave `--thp` off: it made giving the GPU back to another process take 229 s.
- The cache rules (`--promo-margin 2 --promo-decay 0.995 --warm-blend 0.5`) were chosen with the offline simulator
  on synthetic sessions; `LING_TRACE` plus `tools/ling_cache_sim.py --validate` now re-check them on real sessions.
- `--restore-dedup` shares the MLA rows of the restore ring; the 7 GiB budget holds more points, and a conversation
  that keeps many checkpoints costs less RAM. Without it the ring copies as before.
- **Other PCs:** with less RAM lower `--ram-cap-gib` / `--pin-ram-gib` / `--restore-ram-mib` in the config (a setup
  again keeps them), or use a smaller quant with plain Maya (`./maya.sh --setup --model ling-3.2-air-maya-s`).
  `HYPERLING_SKIP_CHECKS=1 ./hyperling.sh` skips HyperLing's VRAM/RAM check.

**Use it:** any OpenAI-compatible client against `http://localhost:8080/v1` (model `ling-3.2-air`; `GET /v1/models`
names it), or the dashboard in the browser. Maya's docs: [docs/LING.md](docs/LING.md), [docs/SETUP.md](docs/SETUP.md).

**Build by hand** (developers; the setup does this for you):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86 -DMAYA_BUILD_TESTS=ON
cmake --build build --target maya-ling ling_unit_test
./build/ling_unit_test
```

Use your card's architecture (`86` = RTX 30, `89` = RTX 40, `120` = RTX 50).

## Scope & support

HyperLing is built and tuned for one class of PC: one 24 GB NVIDIA card and 64 GB RAM, tested on an RTX 3090 Ti with a
Ryzen 9 5900X under Linux. Other PCs may work with adjusted settings ("Other PCs" above), but are not tested. Issues
and pull requests are welcome; support is best effort.

## Known limits

- Measured on one machine only (RTX 3090 Ti, 5900X, 128 GB DDR4-3200, Linux, gpu-unlock module loaded). Windows, AMD
  and multi-GPU builds compile Maya's code paths, but HyperLing's options are untested there.
- Not measured yet: `--mtp-ram`, `--pf-hybrid`, `--promote-async` (expected to do little with `--host-sparse`),
  `--mtp-window`.
- The recommended profile leaves `--lane-graph`, `--sparse-fetch`, `--pf-scratch-borrow` and `--vram-ledger` off.
- I2, O and ZB are not bit-identical to the default kernels (rounding noise, see above); compare runs within one mode.
- The 7 GiB restore ring keeps peak memory inside the 54 GiB limit: little headroom for other work.
- The speed of an agent workload depends on the model's own behaviour (Ling reasons at length); the gate measures the
  engine, not the task.

## Upstream

HyperLing is based on Maya v1.1.84 (tag `v1.1.84`). Maya v1.1.85 has no Ling engine changes; later Maya releases are
merged as they come. The history is one commit per part on top of `v1.1.84`, so each change can be read, reverted or
offered upstream on its own. Fixes that help every Maya user (C, the cgroup reading of B, D, the owner fix of F, R)
are meant to go to Project Maya as pull requests.

The dashboard's update check (About > Updates, `serve/update.py`) asks GitHub for the latest release of the
repository this folder was cloned from: a HyperLing checkout sees only HyperLing releases, never Maya's. To follow a
new Maya release, wait for HyperLing to merge it.

Versions: `HYPERLING_VERSION` is HyperLing's own series (releases tagged `v0.1.0`, `v0.1.1`, `v0.2.0`, ...); `VERSION`
stays the Maya release HyperLing is based on (1.1.84). The update check compares `HYPERLING_VERSION` with the tags.

## Credits and license

- [Project Maya](https://github.com/mw00/project-maya) by Peasant Smith (@mw00), @needmorevram and the Maya
  contributors: everything this fork is built on, including `maya-ling` itself.
- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors (MIT): the additive promotion
  margin (`--promo-margin`, after Strata's `--adapt-min-gain`) and the threaded graph launch of part M follow
  Strata's design. Maya itself started from Strata; its notice is in [LICENSE](LICENSE).
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): the CPU lane's arithmetic, as in Maya.
- The MLA decode and prefill kernels follow ideas from [FlashAttention-2](https://github.com/Dao-AILab/flash-attention)
  (online softmax, tiled split-K decode) and [FlashMLA](https://github.com/deepseek-ai/FlashMLA) (one KV tile shared
  by all heads, the latent row as K and V); they are written from scratch on raw `mma.sync` / `cp.async` - no code
  is taken from either.
- [gpu-unlock](https://github.com/Zagitta/gpu-unlock) (kernel module): loaded for every measurement, HyperLing's and
  the baseline's alike; it raises GA10x's FP16/BF16 issue rate. Not part of the engine.
- [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) by inclusionAI (MIT); Maya's quants are made from
  inclusionAI's released weights and keep its license. No model weights are in this repository.

HyperLing is open source under the [MIT License](LICENSE), like Maya. The notices in [LICENSE](LICENSE) and
`third_party/` stay with every copy. Files Maya carries from model vendors keep their own licenses:
`LICENSE.deepseek-v41` (DeepSeek's encoding code and fixtures, MIT), `LICENSE.hy4-flash` (Tencent's Hy4-flash chat
template), `LICENSE.minimax-m31` (MiniMax's chat templates; non-commercial use is free, commercial use has
conditions) and `LICENSE.qwen-community-1.0` (Qwen's terms, shown by the setup). HyperLing does not change any of
those files.
