# Running Ling-3.2-air

What works today, and what does not yet. Ling-3.2-air runs on its own engine, `maya-ling` (`src/ling`), which
alesha-pro contributed (PR #1224).

## 1. The model

[inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (MIT), architecture `bailingmoe3`:

| | |
| --- | --- |
| Layers | 42: 35 with a constant-size recurrent state (KDA), 7 with a latent KV cache (MLA) |
| Experts | 40 of the layers route: 512 experts a layer, 8 a token |
| Draft block | the model's own MTP block (block 42), where the file carries it |
| Pictures | a vision tower, as a separate `mmproj` GGUF |
| Context | up to 262,144 tokens |

## 2. Where it runs

| | |
| --- | --- |
| NVIDIA, Linux | V100 / RTX 20 and newer (compute capability 7.0 on), one GPU or several |
| NVIDIA, Windows | the same cards (`START-MAYA.bat --setup --model ling-3.2-air-maya-s`); the experts read from the SSD go through Windows' file cache (no unbuffered reads there) |
| AMD, Linux | one RDNA 3 / 3.5 / 4 GPU (gfx11 / gfx12): a Radeon RX 7000 / 9000 or PRO card of 8 GB or more, or a Ryzen AI Max APU (Strix / Gorgon Halo), whose memory is the RAM |
| CPU | AVX2 (the experts that are not in VRAM are computed on the CPU) |
| AMD on Windows, Mac; several AMD GPUs; older AMD GPUs | not yet: the setup says so in one line and stops |

On AMD the engine is the same program built with ROCm (HIP), as the other models' AMD engines are. Run by Maya's
team on a Gorgon Halo (Radeon 8065S, gfx1151, Ubuntu, ROCm 7.14); Radeon RX 7000 / 9000 cards build the same engine
but have not been run here yet. On an APU the GPU's share is the PC's memory less max(8 GB, 10%) for the system
(and no more than Linux lets the GPU take: `ttm.pages_limit`, see [AMD_MAYA.md](AMD_MAYA.md)).

## 3. Setting it up

```
./maya.sh --setup --model ling-3.2-air-maya-s
./maya.sh --setup --backend hip --model ling-3.2-air-maya-s     # an AMD GPU
```

| Size | Setup id | File |
| --- | --- | --- |
| Ling-3.2-air · Maya-S | `ling-3.2-air-maya-s` | `Ling-3.2-air-Maya-S-IQ2_XXS.gguf`, 36.9 GB |
| Ling-3.2-air · Maya-M | `ling-3.2-air-maya-m` | `Ling-3.2-air-Maya-M-IQ2_S.gguf`, 46.0 GB |
| Ling-3.2-air · Maya-L | `ling-3.2-air-maya-l` | `Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf` and `-00002-of-00002`, 59.2 GB |

The file is pinned in `tools/ling/download.json` by size and sha256, and checked after the download and when a copy
is already in the folder (`--model-dir <folder>` names a folder that has it).

Any other GGUF of the model (one file, or a split set by its first shard):

```
./maya.sh --setup --model ling-3.2-air --model-dir <folder with the .gguf>
```

A Maya size gets its own config (`maya-ling-3.2-air-maya-s.json`), a file of your own `maya-ling-3.2-air.json`.
Running the setup again keeps what you set by hand in the config (engine flags such as `--cpu-threads` or
`--reserve-gb`, the port, the API key, your variables) and leaves a `.bak` of the config before.

## 4. What the setup chooses, and what the engine measures

Nothing here is a fixed number for one machine: the setup reads the PC, and the engine measures on it.

- **The size**: the one you name; with none named, the largest downloadable size whose file and cache fit this PC's
  VRAM and RAM without reading experts from the SSD.
- **The context**: recommended from the cards' VRAM (the full 262,144 stays on offer). The cache is small for this
  model: 8,064 bytes a token in FP16, 4,704 in 8-bit rows.
- **The fit**: one planner (`tools/ling_fit.py`) for the setup and the Models page: what goes into VRAM on each
  GPU, what is computed from RAM, what is read from the SSD. "Runs slowly" and "does not fit" are said before
  anything is downloaded; `--force-fit` goes on anyway.
- **Several GPUs**: the layers are split across them, the cards ordered by the engine (a card driving a display
  last). Tensor parallel is not there yet.
- **Expert placement**: at its first start the engine measures how to split the experts between GPU, CPU and SSD on
  this PC and keeps the result in its calibration file, beside the model (`maya-ling/ling-calibration.txt`).
  `./maya.sh --calibrate` clears it, and the next start measures again.
- **Drafting**: `--drafting auto` by default. Where the file has the model's draft block, the engine measures once
  whether drafting makes answers faster on this PC and keeps the faster. `--drafting off` turns it off;
  `--drafting on` turns it on without measuring. A file without the draft block runs without it. The Models page
  offers On and Off (they write `--drafting on` / `--drafting off`); a setup's `auto` shows there as On and stays
  `auto` until one of them is picked.
  Optional engine arguments: `--mtp-catchup kv` only writes MTP KV rows when catching up (default `full`);
  `--mtp-window N` restricts MTP attention to the last N rows (default 0, full context). `--lookup-min-gram N`
  sets the minimum lookup match length from 2 through 8 (default 2); `--lookup-gate on` pauses lookup when its
  acceptance EMA falls below 0.25 and probes again after 16 rounds (default off). Verification remains enabled.
  `--lookup-window N|all` looks the match up in an index of the context's grams instead of scanning the last 16384
  positions (`all`: the whole context; `16384` drafts exactly what the scan drafts). `--lookup-maxk N` (1 through 7)
  takes the longest match (up to 64 tokens) and drafts clamp(L / 4, 3, N) tokens for a match of L; above 3 the verify
  window's buffers are sized for 8 rows (some 30 to 45 MiB more VRAM, `--vram-ledger` shows them; the expert pool
  takes what is left). Both off by default: the scan as before. The acceptance is the same exact rejection sampling
  either way.
- **The cache format**: FP16 rows by default. `--kv q8` in the config's arguments halves the cache (8-bit rows); the
  engine has no measured choice between the two yet.

### The host tier's pages, and the draft block's experts

Two flags are off by default and change only where the model's bytes sit:

- `--thp`: the RAM expert arena asks the kernel for transparent huge pages (`madvise(MADV_HUGEPAGE)`; without the
  flag it asks for `MADV_NOHUGEPAGE`) and is faulted in once before it is pinned - after a pin a 2 MiB page can no
  longer be formed. The start line reports what came of it (`ling ram: THP madvise: 31.42 of 37.05 GiB of the
  expert arena in huge pages`); with the kernel's THP mode `never` nothing changes. The bytes are the same; the
  CPU lane's and a pinned fetch's page-table walk gets shorter.
- `--mtp-ram`: the draft block's experts stay out of VRAM. They are packed into the host arena like the trunk's
  non-resident experts (the CPU lane computes them; with a pinned arena the fetch stage copies them from RAM), and
  the VRAM their pool would have taken goes to the trunk layers' slots in the plan. It costs draft speed, never
  answer quality - a draft is verified before it is accepted - and it needs room in the RAM tier (1.7 GB for
  Maya-L). `ling mtp: --mtp-ram: ...` and `ling mtp: experts in host RAM ...` say how much of the headroom the
  plan kept and what the block's dense side really took.
- `--vram-ledger`: one table a GPU at the end of the start (`ling vram-ledger: GPU0 | ...`): every device
  allocation by group with its lifetime (always / decode / prefill), the loans of the expert pool's tail (the prompt's
  scratch, the macro block's buffers, a picture's room), what a prompt still takes from the free rest (the drafter's
  catch-up without a loan, the M-RoPE table, the K/V tile store and the prestream pool), the free bytes after the
  last pool plan and as measured, and what `--mtp-ram` would hand the trunk. Only a log.
- `--pf-scratch-borrow`: the prompt's large buffers (activations, FP16 copies, attention/MoE scratch, the two
  staging buffers, and on the last GPU the drafter's catch-up tiles) are not kept in VRAM: each prompt lends them
  from the very end of the expert pool, above the macro block's own borrow, and the layers reaching into it are
  restored after the prompt (after the drafter's catch-up) exactly like the macro block's - a promotion, with the
  warm of `--cache-warm`. The pool gets those bytes as slots for the decode. Only while the pool cannot hold all of
  its GPU's experts and is at least 4x the loan, else the buffers stay ordinary allocations. With `--host-sparse`
  the tail kept in RAM grows by the loan. Every prompt of two or more tokens pays the restore of the borrowed layers
  (the slots the loan overwrote, over PCIe). Not bit-identical: in the prompt the borrowed layers take their VRAM
  experts through the staging sets like non-resident ones, so the summation order of those layers can differ from a
  run without the loan - compare against the FP64 reference / KLD with a tolerance, not token for token.
- `--decode-slack-mib N`: what the last pool planner leaves free (without it: 1.25 GiB after the trunk's pool, 0.75
  GiB after the draft block's own pool, `--mtp-ram` 0.25 GiB above its dense side). With a draft block in VRAM the
  trunk's reserve shrinks by the same amount, so the block's pool keeps its size and the rest becomes trunk slots
  (a block whose dense side + KV exceeds 0.5 GiB: the trunk keeps that plus N).
  What is allocated after the plan (tables, lane graph, vision tower, cuBLAS) still comes off it - `--vram-ledger`
  shows both numbers. Without `--pf-scratch-borrow` the prompt's own allocations take from the same rest.

Without either flag a plan is what it was, `--mtp` loaded or not: the trunk's KV and its VRAM slots stay
independent of the draft block (`tools/ling_fit.py`'s invariant).

### The VRAM expert cache's rules

Which experts hold the VRAM slots changes only where an expert is computed (a slot or the CPU lane), never what. The
rules live in `src/ling/ling_cache_policy.hpp`; every default is the engine as it was:

- `--warm-min-tokens N` (0): a prefill call shorter than N tokens leaves the placement as the decode left it; its
  routing counts carry over into the next call's warm. With 0 every call re-ranks the cache, also a 33-token tool
  result or the serve loop's 512-token tail call.
- `--warm-blend a` (1): the warm ranks by `a * prompt share + (1 - a) * decode score share` instead of the prompt
  counts alone (residents first on ties), and the new scores keep `(1 - a)` of the old ones.
- `--promo-hyst g` (1), `--promo-margin m` (0): a CPU-lane expert takes a resident's slot only when
  `score(best) > g * score(victim) + m`. The margin is Strata's `--adapt-min-gain` rule (MIT, Niko1221 and the Strata
  contributors).
- `--promo-decay d` (0.98): the routing scores' decay per position (CPU-lane scores and the GPU-fetch path's).
- `--promo-budget n` (32): promotions a token over all layers.
- `--profile-out PATH [--profile-save-every N]`: the learnt routing profile, now with the GPU-fetch layers (mixed
  gate/up types, blk 8-11, counted on the card); with N > 0 the server writes it after every N requests (`.tmp`, then
  renamed), not only when it stops.

`--no-promo` turns warm and promotions off whatever these say; `--repeatable` keeps promotions off (unless
`--promote-async`). `tools/ling_cache_sim.py` replays a routing trace (`LING_TRACE`, from HyperLing v0.2.0) or a synthetic session against
these rules and prints hit rate, promotions, PCIe and RAM bytes per token for each setting.

### A window as one graph, with the CPU lane behind a doorbell

`--lane-graph` (off by default) is for the case the engine normally has to walk around: a layer whose experts partly
live in RAM needs the CPU lane's rows before it can finish, so without the flag every layer stops the card for a
D2H copy of the routing package, a host compute and an H2D copy - and the graph is off entirely (14 launches a layer
in the log's `launches=`).

With the flag the whole layer run of a window (all layers, and for a draft window's W = 1..4 rows) is ONE graph:

- the routing package (ids, weights, who) is written by a kernel into mapped pinned host memory and the slot's
  doorbell is rung (a sequence word; `src/ling/ling_lane_graph.hpp` has the protocol);
- the decode thread - which launched the graph - is the lane: it polls the doorbells the card has reached, computes
  those layers' rows into mapped memory and acks;
- the card's stream waits for the ack (`cuStreamWaitValue32` where the driver really captures one into a graph,
  else a one-thread spin kernel), then adds those rows where the copy path added them: the same fp32 add, per
  element, so the answer is bit-identical;
- a promotion's copies and the completion of the previous one are between windows, not inside the graph.

The launch runs on its own thread: a `cudaGraphLaunch` may block until the card's work completes, and the card's
work here waits for the doorbells, so launching where they are served would deadlock. A window whose doorbells are
not served in time (20 s, `LING_LANE_WAIT_MS`) is released and failed - the request ends, and the plain lane path
takes over - instead of hanging the card; the card's own bound is `LING_LANE_SPIN_MS` (60 s). `LING_LANE_WAIT=spin`
forces the spin kernel, `=stream` insists on the stream wait. `STAT`'s `lane_win=` counts the windows that ran this
way, `lane_srv=` the doorbells answered, `lane_to=` the ones given up on, and `lane_wait=` names the wait.

The flag needs one card, `--no-graph` off, and neither `--lane-parity` nor `--repeatable`; it says which of those it
met and keeps the plain path otherwise. It works with `--host-sparse` and `--lane-mixed` (whose mixed gate/up layers
get a doorbell like the others): a host-sparse layer's RAM slots move only between windows, and the one copy that
writes a RAM slot the lane may read next - a promotion's victim being saved from VRAM - is ordered before the next
window's doorbells. By default the card's stream waits for the copies of the previous window's promotions ahead of the
launch (`LING_LANE_PROMO_WAIT=host` makes the host wait instead, as before); the lane checks the victim's copy itself
before it reads it, and `STAT`'s `lane_svw=` counts the times it found one still running (0 in a healthy run). Quality is untouched: the same kernels read the same bytes
in the same order, and the lane's rows enter the sum where they entered it before.

## 5. Defaults, template, thinking, tools

- **Sampling**: the model's own `generation_config.json` - temperature 1.0, top-p 0.95, top-k 20; no min-p and no
  penalties. Written into the config at every setup; a value you change on the Settings page is followed.
  `--sampling gpu` in the config's arguments builds each row's distribution on the card instead: its top-k candidates
  and the top-p cut over them, with only those candidates (up to 64) read back, so the whole row of 157,184 logits no
  longer goes over PCIe - the same ids, and the same probabilities to the rounding of the card's exponential (the
  draws are the host's own). Off by default; requests with penalties, with `top_k` 0 or above 64, and rows holding a
  value that is not finite keep the host's own distribution. `LING_SAMPLE_CHECK=1` prints, per request, how the card's
  distribution compared with the host's over that request's rows.
- **Chat template**: inclusionAI's `chat_template.jinja`, the official text (`tools/ling/chat_template.jinja` adds a
  licence line above it). A `chat_template.jinja` you put in the model's folder is used instead.
- **Thinking**: the template has one switch, on by default. Maya offers Off and High; Off is really off (the
  template's "detailed thinking off").
- **Tool calls**: in the template's own format (`<tools>` signatures in the system turn, `<tool_call>` blocks in
  the answer), read back by the server into the API's tool-call form.
- **Empty optional arguments** (`MAYA_LING_EMPTY_ARGS`, on as `typed` without any setting): Ling writes every optional
  parameter of a call and leaves the ones it does not use empty - `profile_offset` as `""` for an integer, measured in
  real agent jobs (Ling: 15 of 544 and 22 of 373 calls in two samples; two other models in the same harness: 0 of
  1,209 and 4 of 1,889, those 4 deliberate).
  The server leaves `""` of an optional parameter whose schema admits no string and has no default value out of the
  call, so the tool gets its default instead of a type error. `all` also leaves out `""`, `{}` and `[]` of any
  optional parameter with `default: null` (opt-in: a client may mean those as values); `keep` turns it off. Required
  parameters and those with a default value are never touched. See
  [SETTINGS.md](SETTINGS.md).
- **Loop guard**: on by default, as for every model (`"loop_guard": false` in the config turns it off).

## 6. Pictures

Pictures work: the setup downloads the model's vision file (`Ling-3.2-air-mmproj-BF16.gguf`, 0.9 GB, from Maya's
repo, pinned by size and sha256) beside the model and turns pictures on. An `mmproj` GGUF of Ling-3.2-air already
beside the model is used as it is. No VRAM is kept for it: the engine borrows room only while a picture is read.
`--no-vision` leaves pictures off (nothing is downloaded).

## 7. Restore points

The serve loop keeps restore points of the conversation's prompt in RAM - at the shared start, the last user turn,
every 16k tokens and the prompt's end - and continues from the longest one a request shares instead of reading the
prefix again. Their RAM is a hard budget, `--restore-ram-mib` (default 2048, `0` turns the ring off): a point costs
its tokens (the KDA state always, the MLA rows when the points carry them - about 705 MiB at 150k tokens), the oldest
points make way when the budget is reached, and the point on the main conversation's longest shared prefix stays, so
a scout or compacting request in between does not cost the conversation its place. The budget is taken from the
tighter of `/proc/meminfo`'s `MemAvailable` and the cgroup v2 `memory.max` less `memory.current`, the cgroup's clean
inactive file cache credited (a service or container limit is in no meminfo), less a headroom of max(4 GiB, a tenth
of the RAM); the start line `ling restore: in-RAM restore points ...` names what it came to.

`LING_PROMPT_SPLIT=1` (also on with `LING_PROF`) prints one line per request that splits the prompt clock:
`ling prompt-split: ... prompt_ms= select= restore= restore_mib= vision_cuts= prefill= snap_inner= snap_inner_n=
snap_inner_mib= rest= snap_final= snap_final_mib= dedup=` - the restore point search, the restore, the prefill calls,
the restore points taken inside the prompt clock (count and MLA MiB copied off the card), the rest, and the final
point, which is taken after the prompt clock on the way to the first token.

Restore points on disk are off by default. `--restore-dir <folder>` in the config's arguments turns them on
(`--restore-dir-max-mb`, default 2048, caps the folder; the oldest files go first; the points loaded at a start count
against `--restore-ram-mib` too). The files hold the conversation's tokens in plain form.

`--restore-dedup` (default off) stores the points' MLA rows as blocks of 4096 tokens instead of one copy per point.
The points of a conversation are prefixes of the same prompt, so row i is the same row in every point that covers it -
a 200k conversation's 13 points held the same 4.9 KiB a token thirteen times (about 7 GiB). A block is keyed by the
hash of the token ids 0..its end, the pictures that start before that end, the rotary offset and the KV format; saving
a point copies only the blocks no point holds yet, and a block is freed with its last reference. A point keeps its KDA
state, its tokens and the list of blocks. What follows from that:

- The budget (`--restore-ram-mib`) counts *unique* bytes, so a ring of the same cap holds several times the points
  (a 150k conversation: 9 points instead of 3 under the 2 GiB default) - or the same points in a fifth of the RAM.
- The points make way by worth, not by age alone: the longest live prefix and the newest shared point of every
  distinct system+tool prefix stay (a compaction's rebuild passes exactly that prefix), the intermediate marks that a
  longer point of the same conversation covers go first, then the oldest, as before.
- The start line names the mode, and every request prints `RING points=... blocks=... unique_mib=... logical_mib=...
  hits_shared=... ...` - the ring's RAM against what the same points would cost unshared, and how often which kind of
  point served a request. `LING_MEMTRACE=1` adds `restore_logical` to its line.
- The states restored are the same bytes, only stored differently: a block is copied in row range by row range, so
  the cache a restore fills is the one the unshared copy filled.
- A point shares only blocks that are the card's own rows (the engine follows which blocks the cache holds since the
  last reset or restore). The same token prefix computed again - a cold rebuild, a side request continued from an
  earlier point - gives rows that agree only to rounding; such a point gets its own copy instead of an older
  computation's block, so every point holds exactly the bytes the unshared ring would hold.
- What it saves on the way to the first token: without it every restore point copies all its rows off the card
  (a 150k point 0.7 GiB, about 0.25 s per GiB; a warm turn takes one or two plus the final one), with it only the
  rows no point holds yet (the new tokens and at most one partial block).
- A point loaded from `--restore-dir` keeps its own rows (its block list is empty) until it is dropped; a disk save
  under dedup stitches the point's rows once, for the file only.

## 8. Not there yet

- One answer at a time: no `--parallel`.
- No tensor parallel.
- AMD on Windows, Mac, and several AMD GPUs at once.
- Windows: one node's CPU pinning only (a PC with several NUMA nodes runs as one); `--image` on the engine's own
  command line takes PPM files only (the server's pictures are not affected).
- The same answer on one GPU and on several holds with `--repeatable` only; a normal run can differ in the last
  digits between layouts.

## 9. Benchmark

`./maya.sh --bench` knows the model: it reads the config the setup wrote and prints one line with the prompt read
and the answer speed for this PC.

### Prefill expanded KV reuse

`--kv-reuse-gib F` sets an explicit per-GPU cap in GiB for the temporary expanded MLA K/V tile store. The store uses currently free VRAM, after the configured reserve and expected prompt allocations; it is released after the prefill. A value of `0` disables the store. Without this option, the automatic planner also leaves one thirty-second of total VRAM free for the driver and BLAS. An explicit cap replaces that extra headroom, so choose a conservative value and retain sufficient workspace for the driver and BLAS. `LING_KV_REUSE=0` disables reuse regardless of the cap.

`LING_MLA_PF=2` (or `LING_MLA_PF=flash`) computes the prefill's MLA attention per expanded K/V tile with one fused kernel instead of the cuBLAS score GEMMs, softmax kernel and P.V GEMM: scores and probabilities stay on chip instead of passing through global memory. The arithmetic is the cuBLAS path's (FP16 operands, FP32 accumulation, P rounded to FP16), only the order of the sums differs (online softmax in steps of 32 keys instead of 1024), so the output differs by rounding only. Default off. `ling_mla_pf_bench` checks it against the cuBLAS path and a double reference and times both per prefill block.

`LING_MLA_PF=3` (or `LING_MLA_PF=flash3`) uses a second fused kernel for the same step: `mma.sync` with scores and probabilities in registers (no shared-memory round trip), 128 query rows per block, 64 keys per step double-buffered with `cp.async`, the causal mask only in diagonal steps. Same arithmetic and types (FP16 operands, FP32 accumulation and softmax, P rounded to FP16), another order of the sums, so again rounding differences only. Needs sm_80+ and 92 KB shared memory per block; otherwise it falls back to `=2`, then to cuBLAS. Default off. `ling_mla_pf_bench` checks and times it next to the other two (`--paths cublas,2,3`).

### Prefill expert stream (`--pf-prestream`, `--pf-hybrid`)

`--pf-prestream` copies, at the end of a prompt block's MoE layer, the next MoE layer's experts that are not resident (most picked in earlier blocks first) into a VRAM pool, behind the layer's own staging copies on the same copy stream. They move while the layer's last sets, the next layer's attention and its router run; the next layer's sets then copy those experts VRAM to VRAM into the same stage slots instead of over PCIe. Sets, slots and kernels are unchanged, so the output is bit-identical. The pool takes up to `--pf-prestream-gib F` (default 0.5) per GPU from free VRAM before the expanded K/V tile store plans its own, leaving the reserve, the prompt's own allocations and 1/32 of the card free, and is released with the prompt. Blocks shorter than `--pf-prestream-min N` (default 256) do not stream ahead. Pinned-RAM layers only (not the SSD tier); a host-sparse layer's copies wait for the compute stream's swaps. Off under `--repeatable` / `--lane-parity`.

`--pf-hybrid` lets a block of 49 to `--pf-hybrid-max N` (default 4096) tokens hand the misses with the fewest rows to the CPU lane (the decode lane and its numerics) while the GPU streams and runs the others. Both read the same DDR; a planner (`src/ling/ling_pf_stream.hpp`) models the makespan of PCIe, lane and DDR for every share and takes one only when it is at least `--pf-hybrid-gain F` (default 0.05) below the GPU alone. `--pf-hybrid-rates PCIE_GBS,DDR_GBS,LANE_GBS,ROW_US[,CALL_US]` sets the starting rates (default 24,40,38,4,300); the lane's part is scaled by its measured times. One GPU only, pinned-RAM layers only. The results differ from the GPU path by the lane's rounding, as the decode's lane does. Each prompt ends with a `ling pf-stream:` line (experts streamed ahead, taken from the pool, staged over PCIe; hybrid layers, experts, rows, lane time against the model).
