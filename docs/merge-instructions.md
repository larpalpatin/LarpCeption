# Merge & Optimization Instructions (`super4-gpu-only`)

This document records hard-won correctness invariants, rejected CPU optimizations that caused regressions or conflicts, and the exact event-driven verification workflow so future optimization merges never re-introduce known bugs or regressions.

---

## 1. Golden Baseline & Safety Rules

- **Active release branch:** `super4-gpu-only`
  - **Current verified HEAD (post-Round 6):** `3b956ca` (Stages 7.1–7.3: `332c919`, `6fd6423`, `3b956ca`)
  - **Pre-Round 6 safety bookmark:** `super4-gpu-only-pre-round6` @ `7857e8d` (post-Round 5 `7932538` + docs)
  - **Pre-Round 5 safety bookmark:** `super4-gpu-only-pre-round5` @ `4d2b3fb` (based on `28b04c3` + `5cec609`)
- **Ignore legacy commit `20cc614`:** It was an accidental revert of 5 innocent Stage 4.1 shader files and has been dropped.
- **Never touch or delete:**
  - `%LOCALAPPDATA%\larp\cache\pipelines\blobs-windows-v1-*` (99k+ pre-warmed pipeline blobs)
  - Backup binaries (`larp-v1.2.0-rea-super2*.exe`, `larp-v1.2.0-rea-super3.exe`, `larp-v1.2.0-rea-super4*.exe`)
  - Branches `super3-true-engineering`, `super4-gpu-only-pre-round5`, and `super4-gpu-only-pre-round6`
- **Always set DXC 1.10+ env vars for builds/tests on Windows (required for both SM 6.6 and SM 6.10 `6_10/` dual-compile):**
  ```powershell
  $env:DXC = "C:\Users\omeru\OneDrive\Desktop\EPS\tools\dxc\bin\x64\dxc.exe"
  $env:LARP_DXIL = "C:\Users\omeru\OneDrive\Desktop\EPS\tools\dxc\bin\x64\dxil.dll"
  $env:DXC_6_10 = $env:DXC
  ```

---

## 2. Hard Shader Correctness Rule — NEVER Contract Unfused RDNA2 `v_mac_f32` / `v_mad*_f32` into DXIL `FMad`

### Root Cause (Bisected to `f3f9f55`, Fixed in `5cec609`)
- **Symptom:** Fast-moving black patches on Jason's skin, tank top, arms, neck, and shorts when walking forward (`W`) on the opening porch (Series S / DLSS Quality 1440p on NVIDIA).
- **Exact cause:** On AMD RDNA2 (Xbox Series S/X):
  - **`v_fmac_f32` / `v_fma_f32`** are **fused** multiply-add (single rounding, infinite intermediate precision) → **SAFE** to lower to DXIL `FMad` (`dx.op.tertiary.f32` opcode `46`).
  - **`v_mac_f32`**, **`v_mac_legacy_f32`**, **`v_mad_f32`**, **`v_madak_f32`**, **`v_madmk_f32`**, and **`v_mad_legacy_f32`** are **UNFUSED** (`round(a * b) + c`, two roundings).
  - Lowering these unfused instructions to DXIL `FMad` (either directly in `lower.rs` or via `mark_fmad_candidate` / `flm3::fuse_fmad_candidates`) causes NVIDIA's compiler to emit fused `FFMA`. When character skin/cloth shaders subtract a rounded product (e.g. normal/tangent reconstruction), `fma(a, b, -round(a * b))` produces a tiny negative rounding residual where unfused `round(a * b) - round(a * b) == 0.0`, which feeds `sqrt`/`rsq` → `NaN` → black patches.

### Rules for Future Shader Merges (`crates/larp-shader/src/emit/lower.rs`)
- **DO NOT** lower `v_mac_f32`, `v_mac_legacy_f32`, `v_mad_f32`, `v_madak_f32`, `v_madmk_f32`, or `v_mad_legacy_f32` to `self.fmad(...)`. Always emit separate `Bin::Mul` + `Bin::Add`.
- **DO NOT** call `self.s.m.mark_fmad_candidate(...)` on `v_mac_legacy_f32` or `v_mad_legacy_f32` (so `flm3::fuse_fmad_candidates` never contracts them into `FMad`).
- **SAFE TO KEEP (all visually verified clean in isolation):**
  - `v_fmac_f32` / `v_fma_f32` → `self.fmad(...)`
  - FLM3 `legacy_mul_is_plain` + non-finite taint analysis replacing `legacy_mul` with plain `Bin::Mul` (keeps the GPU speedup without FMA contraction)
  - SM 6.2 native `half` ALU (`LARP_NATIVE_F16`)
  - Bit-exact short f32→f16 narrowing (`LARP_F16_NATIVE` / `f16_short`)
  - `fmf::ARCP` on `v_rcp_f32` / `v_rcp_f16` (with `#3251` quantized-rcp guard)
  - `bfe_u5`, `med3` constant-bounds fast path, `max_min` `OEQ` signed-zero fixup, `4x rawLoad` coalescing, `U07 #73` folds, and `bounded_loops`

---

## 3. Rejected / Regressive CPU-Only Optimizations (Do NOT Re-Port or Re-Enable)

During Round 4–5 benchmarking and bisection (`8ab2847`, `ec42b8f`, `3b8f883`), the following CPU-side optimizations from upstream/experimental stages caused CPU frame-time regressions, lock/allocator conflicts, or instability with our existing REA stack and were **permanently stripped** from `super4-gpu-only`. **Do not re-merge or re-enable them** without independent A/B frame-time proof on the exact Series S benchmark:

### From Stage 4.3 (`e28637f` — CPU parts rejected; GPU root-sig cache kept in `b41bdbb`)
- **`DynamicSlots` bitset**
- **TLSF fast-reject allocator path**
- **`WaitOnAddress` sync replacement**
- **Monotonic heap pass**

### From Stage 4.4 (`a5f2639` — CPU parts rejected; GPU RT batching & `twin_barrier_actions` kept in `8855e62`/`4412a53`)
- **Depth-twin `TwinSync`** (conflicted with existing barrier/recording paths)
- **Tail coalescing**
- **Lazy replay**
- **Zero-QI**

### From Stage 4.5 (`4276645` — entire CPU-only commit rejected)
- **Win11 EcoQoS opt-out**
- **O(1) XMA cursor**
- **`DRAINED` condvar & 90s breaker**
- **64-shard `PLACED_TEXTURES` & streaming/lock trims**

### From Stage 5.3 (`0c42ec1` — entire commit reverted in `ec42b8f` due to CPU regression)
- **4K dirty tracking & `cold_skip`**
- **64-shard `watch` table**
- **Tiered slabs (`slabs`)**
- **`placeline`**
- **Seqlocks**
- **`mimalloc` global allocator replacement** (conflicted with Windows commit headroom / `ramtrim` / M4 allocator trim)

### From Stage 5.4 (`750dca2` — CPU parts stripped in `3b8f883`; only GPU RT/Load4/clamp barrier + startup `DiskIndex::scan`/`boost_maker` kept in `8855e62`/`28b04c3`)
- **`TableCache`** (descriptor table caching)
- **DXR `LiveSlab` & `lean_post_build`**
- **SDMA overlap**
- **`sendprep`**
- **`copy_stream`**
- **`PreludeSends`**
- **`twinskip`**
- **`fence_wait` changes**
- **Deferred detile**

### From Round 5 Audit (Rejected Regressions & Safety Traps — Do NOT Re-Port)
- **Zero-GS `TOPO(19)` rectangle expansion (`R02 933fdc1` + 5 rect VS / `tiled_light_rect.hlsli`):** A/B benchmarked on RTX 4070 Ti SUPER (`R16 842d510`) and proven to regress FPS by **-1.9 to -2.2 FPS** (extra compute dispatches + barriers cost more than `rect_list_gs`). Keep `456f02b52910aabc.pixel.hlsl` only.
- **`a6a6702e5c2a8ba9.mesh.hlsl` (`R16`):** Regressed FPS by **-1.5 to -2.2 FPS** in R16's own benchmarks (`39.28/42.77` → `37.77/41.03`).
- **`div_denom_matches` `FAST_MATH` `0x1f` (`R16 c649091`):** Sets LLVM `fast` (`UnsafeAlgebra | NoNaNs | NoInfs`) on `Bin::Mul`/`Add`/`Sub`, violating §2 (allows NVIDIA FFMA contraction on unfused `v_mac`/`v_mad` and turns `0 * rsqrt(0)` into poison).
- **Recalled/broken shaders (`R02`/`R16`):** `8dd8d739` (eave shadow strobe), `b7a81f5b` (mesh cutouts), v0.9.27 volumetric/shadow shaders, and `FAST_MUL_LEGACY`.
- **`LARP_SHED_DXIL` (`R27 03ad2d8`):** Demoted by R27 itself (`b9bae8e`) because shedding translated DXIL caused water flicker.
- **Round 5 CPU-only opts conflicting with §3:** `SubmissionTail` deferred close (`R16 3ffdd9d`), `EverySlotCache`/`ByteViewCache` (`R16 4b9b8c1` CPU part), `b19c0e1` thin-thread `draw.rs` memoization (`R07`), `TLSF` fast-refusal (`R06 5713004`), 64-shard `views/flat` & 4 KiB `o3` (`R13`), Zero-QI (`R16 c649091`).

### From Round 6 Audit (Rejected Regressions & Safety Traps — Do NOT Re-Port)
- **`R08 fb68f8a` `sendprep` / `LARP_ASYNC_SUBMIT`:** Conflicts directly with §3 (`sendprep`) and REA's synchronous submit ordering.
- **`R10` `vodka` `perf/city-cpu-sprint2` (`list/thin.rs`, `EverySlotCache`, `WaitOnAddress`, `TableCache`) & `R02` seqlocks/64-shard `views/flat`:** Directly on the §3 rejected CPU-regression list.
- **`R05` `VICBLOB2` pipeline blob cache format:** Would invalidate/conflict with §1's protected `%LOCALAPPDATA%\larp\cache\pipelines\blobs-windows-v1-*` cache.
- **`R01 9ab93c2` blanket `Rule::LocalWaves` Wave32 & `R05` blanket `precise` stripping across 70 shaders:** Risks §2 float/skin/cloth regressions; instead keep `precise` intact and apply only `-Gis` (excluding `min16*` shaders) + `ByteAddressBuffer` `Load2/3/4` vectorization and handle hoisting.
- **`R07` `insertq_thunk.rs`:** Intel-only SSE4a software thunk; AMD Zen 3 (5700X3D) executes `insertq` natively in hardware.
- **`R05 f9711f2` BCPack rewrite:** Redundant — `crates/larp-formats/src/bcpack/` already implements 16-lane branchless AVX2 (`avx2.rs`) + `bc7_fast.rs`, and changing `IDENTITY` would invalidate the decoded texture store.

### From `skuza-oss/vodka` Audit (`v0.4.14` → `v0.5.2` @ `9ce1d88`, audited 2026-12-10)
- **Unverified `+27.1%` CPU Sprint Claims (`v0.5.0` `perf/city-cpu-sprint2`, Waves 1–8 `8d16ed3`..`9ac7af7`):**
  - Vodka committed **zero** raw benchmark logs, CSVs, profiles, or benchmark scripts to its repository, and every CPU sprint commit (`Wave 1`–`Wave 8`, `Phase 1`–`Phase 4`) has an empty commit body with no per-wave A/B attribution.
  - The release-note `+27.1%` figure was measured end-to-end on a **6C/12T** CPU against an older baseline (`v0.4.15`) missing optimizations `larp-v1.2.0-rea` already ships, and within hours required `v0.5.1` (`f57e5a4`) and `v0.5.2` (`9ce1d88`) hotfixes for audio crackling, `SPIN_MARGIN` (`250 µs`) frame-pacing stutter, `1 ms` `WaitOnAddress` wakeup storms, Streamline 4-buffer pacing sawtooth, and `thin.rs` COM UAF crashes (`0xC0000005` in `nvwgf2umx.dll`).
- **Do NOT Port from `vodka`:**
  - `list/thin.rs` deferred MT command lists, `sendprep`, `WaitOnAddress` fence replacement, `TableCache`, `EverySlotCache` / `byte_views` / `own_table_cache` (bloats hot `draw.rs::State`, violates §3), Zero-GS `TOPO(19)` rect shaders (`tiled_light_rect.hlsli` + 5 rect VS shaders — proven **−1.9 to −2.2 FPS** regression in §3), and Fat LTO (`x86-64-v3`, proven **`+3.0 ms`** regression on 5700X3D).
  - **Shader status:** `vodka v0.5.2` (`182` files) is behind our `super4-gpu-only` (`199` files) and lacks our Stage 6.5 SM 6.10 `RT_FETCH`, Stage 7.1 Wave 15G-52/54 DXIL & foliage passes, and Stage 7.3 `Load2/3/4` + `_hb_*` compute vectorization.

### From Batch C Audit on `0dc09d4` (CPU Optimization Frontier Reached — Dead End)
- **Keep `0dc09d4` clean (`~20.2–20.4 ms` / `~49 FPS` pure CPU on 5700X3D, `drop=0/0`).** Fresh PDB-matched profiling (`reaprof-0dc09d4.txt`) and isolated 4-leg 720p DLSS Ultra Performance A/B tests proved the remaining Wave 3 CPU roadmap is a dead end:
  - **`win32u.dll+0x60e4` (`0.15%`, already down 21×) & remaining `18,990` TLS thunks (`0.12%` / `~0.02 ms`):** Already negligible; do not chase.
  - **`LARP_JOB_FUTEX_V2` (`sysdep_wake_workers`/`sysdep_worker_wait` 3-state futex & bounded spinner):** `SPIN=16` yielded only `-0.21 ms` (within noise); spinning (`SPIN=256` or `MAX_SPINNERS=2, LONG_SPIN=512`) burned `2.35%` CPU to save `0.97%` `ntdll` syscalls (`-0.08 ms` net). Reverted.
  - **`LARP_DRAW_STAND_FAST` (`draw.rs:stage_lists` in-place stand fast path + lazy `SCRATCH_VIEWED`):** Measured `-0.04 ms` span / `-0.07 ms` busy (matches `0.49%` = `0.07 ms` theoretical ceiling). Reverted.
  - **`LARP_LPT_TAIL_SORT` (tail sorting after `cap6` in `subrender.rs`):** Bulk tail sort deadlocked all 8 workers in `GAME+0x4d9f49c` (descriptor ring starvation); 2:1 FIFO-interleaved tail LPT pushed unready `dep_sem != 0` phases later and regressed `frame_ms +0.28 ms` (`span +2.25 ms`, `imbal +1.90 ms`). Confirms `cap6` is optimal. Reverted.
  - See `docs/rea-cpu-handoff.md` Section 3 item 10 & Section 5 for full numbers.

---

## 4. Hard REA Invariants (Must Survive Every Merge)

Verify all 18 invariants remain present and active after any merge:
1. Camera / Raw Input dedicated thread (`LARP_RAWINPUT_THREAD`)
2. DLSS / DLSS-FG LH + `hudless`
3. `LARP_ASYNC_DSP`
4. `libopus` (`crates/larp-hle/lib/opus.lib`)
5. `libdeflate` (`crates/larp-deflate`)
6. `bufahead`
7. `cullfirst`
8. `ramtrim`
9. ReBAR `heapfeed`
10. 8-thread `subrender` (`LARP_SUBRENDER_WORKERS`)
11. `joinwake` & `recguard`
12. `NvidiaShadowPolicy`
13. `setnames`
14. `viking_drop`
15. `card_pool`
16. `crates/larp-gpu/src/rt/opt.rs`
17. `USER_ZERO`
18. `cargo test --workspace` passes with **0 failures**

---

## 5. Mandatory Event-Driven Visual & Shader Verification Protocol

Never claim a rendering or shader optimization is clean without screenshot proof of Jason moving (`W`) on the opening porch, and **never use fixed wall-clock timers** to guess when loading or shader compilation has finished.

### Launch Profile (Standard Verification)
- Binary launched against `game_scarlett_master.exe` with:
  `run <game_exe> --console series-s --execute -- -skipToIIS`
- Required environment:
  - `LARP_CACHE_DIR=%LOCALAPPDATA%\larp\cache` (read/reuse translated shaders; auto-keyed by `larp_shader::sources()` hash)
  - `LARP_DATA_DIR=C:\Users\omeru\OneDrive\Desktop\EPS\larp-bench-run\data` (reuses existing save/settings so the game skips first-time setup screens and lands straight on IIS)
  - `LARP_DLSS_PATH=<bin>\dlss`, `LARP_STREAMLINE_DIR=<bin>\streamline`, `LARP_SHADER_REPLACE=<bin>\shader-replace`
  - `LARP_PIPELINE_CACHE_DIR=%TEMP%\larp-bisect-<tag>` (fresh isolated pipeline dir — **never** point tests at `%LOCALAPPDATA%\larp\cache\pipelines`)
  - `LARP_PIPELINE_WAIT=0`, `LARP_PIPELINE_WAIT_MS=8`
  - `LARP_UPSCALER=dlss`, `LARP_UPSCALER_SCALE=quality`, `LARP_DLSS_PRESET=L`, `LARP_FG_BACKEND=streamline`
  - `LARP_SUBRENDER_WORKERS=8`, `LARP_SKIP_INTRO=1`, `LARP_RECOMP=0`
  - `LARP_CAPTURE=<capture_dir>` (writes D3D12 backbuffer PNGs on demand whenever an empty `now` file is created in `<capture_dir>`)

### Event-Driven State Machine (No Blind Timers)
Tail `larp.exe` stderr and parse `larp_gpu::host`'s periodic frame-stats line:
```regex
(\d+)\s+draws/frame;\s+dropped per frame:\s+(\d+)\s+without a host pipeline\s+\((\d+)\s+being made\)
```

1. **`BOOT` → `MENU`**: Wait until `draws >= 5` (IIS / start menu is live).
2. **`MENU` → `LOADING`**: Pulse `Enter` / pad `A` every 2s until the menu dismisses (`draws <= 2`, `draws >= 50`, or `making >= 65000` after at least one pulse).
3. **`LOADING` → `WAIT_SHADERS`**: Wait until `draws >= 200` (3D open world has started rendering).
4. **`WAIT_SHADERS` → `WALK_AND_CAPTURE`**: Wait until the opening wide establishing pan (`~11,700 draws/frame`) cuts to playable Jason on the porch (`200 <= draws < 9000`) **AND** `dropped == 0` for **2 consecutive 5-second ticks**. This explicitly guarantees all shaders in the porch scene have compiled and rendered.
5. **`WALK_AND_CAPTURE`**: Drop a `now` file for 1 standing frame, then hold `W` for ~4.5s while dropping `now` files every ~1.1s for 4 walking frames, then cleanly terminate `larp.exe` and visually inspect the PNGs.

### Temporary Bisect Hooks (Strict Cleanup Rule)
- Do **not** use background `SetForegroundWindow`/`SendInput` (Windows blocks focus stealing).
- If an automated bisect needs live in-process input or cold-cache fast booting:
  - Inject `VK_RETURN` + `A` / `VK_W` + `left_y = 1.0` via a temporary `LARP_AUTO_KEYS_FILE` wrapper in `gameinput/script.rs`, bypass `holding_input()` in `gameinput.rs` when `LARP_AUTO_KEYS_FILE` is set, and optionally skip background `self.queued` pops in `pipeline/make.rs::Queue::pop` so workers compile only actually-requested scene pipelines in parallel instead of OOM-thrashing on 82k unused startup pipelines.
- **MANDATORY:** Revert **100%** of any temporary bisect hook (`git checkout -- .`) and verify `git status` is clean before committing and building the final release binary.

---

## 6. Already Implemented Ledger (Avoid Redundant Re-Auditing)

Every engineering feat below is **already implemented and verified** on `super4-gpu-only` as of `3b956ca` (visually verified clean via §5 Jason-walking porch protocol — 5 frames standing + walking `W`, 46.0 fps / 21.8 ms/frame @ 1440p DLSS Quality, `usable=117 refused=0`, `cargo test --workspace` 0 failures):

### Pre-Round 5 Baseline (`4d2b3fb` and earlier)
- `R32_UINT ↔ R9G9B9E5` relaxed format casting (`formatviews.rs`), `BUFFER_MEMBERS` shared alias pool (`poolheap.rs`), 64 KiB reserved tiled buffers (`sparse.rs`)
- Zero-copy FSR bridge (`fsr.rs`), VRR/late-frame pacing (`frame.rs`), DLSS/DLSS-FG LH + `hudless`
- HWRT `WaveActiveBallot` reuse & `SYNC_CLEAR_UAV`, `RAY_QUERY_PROCEED_CAP=512`, `rt/opt.rs`
- Ended-view live guard, `normalize_placed_desc`, `OnceLock Hosted::made`, compute-first pipeline queue
- RDNA Wave32 + pixel handle-hoist cap, branchless `listed_shift`, FLM3 `legacy_mul_is_plain`, `LARP_NATIVE_F16` / `f16_short`, `4x rawLoad` coalescing, `bounded_loops`, `U07 #73` folds

### Round 5 Engineering Merge (`97769c2` → `7932538`, audited 2026-12-10 across 30 most recent `git.gtahub.st` repos)
- **`97769c2` (Stage 6.1 — Correctness & Stability):**
  - RTX 50 square-shadow fix (`rounded_point_samples.rs` / `#4426`)
  - Stream-pause budget loan (`ROOM_LOOK` + `STREAMING_PAUSE` / `#2203`)
  - CLOCK second-chance ownerless descriptor eviction + `2 << 20` cap (`#3438`)
  - Monotonic `fence.rs` (`fetch_max`) + `Ended::drop` staged descriptor nulling
  - Wave32 `tile_word_w` race fix in `559d9f0184e15fe3.compute.hlsl`
  - Non-ReBAR `heapfeed` `GAP_MOST = 0` default (keeps contiguous `gap == 0` merging without bridging unannounced gaps)
  - `HostPipeline::exposure_wait` compute UAV barrier before `214cae4f6e1ef745`
- **`434550e` (Stage 6.2A — FMA/NaN-Safe DXIL Compiler Passes):**
  - `fold_simple_diamonds`, `sink_to_lca`, auto `batch_slots` for `v_readlane_b32`
  - Entry-block `sampler_handles` cache + `lane_pairs`, `raw_srv_heap_handles` + `fixed_every` LICM
  - `canonical_cmp` (`#3625`), bounded `UiToFp`/`SiToFp` & range-redundant `FMax`/`FMin`/`fcmp` folding
  - Addrspace-3-only LDS uniformity + uniform wave-op folding + `is_host_table_read`
  - `tile_balance.rs` (`7b2c3c1db2298f44` loop-bound clamp `hi = min(hi, 11)`)
- **`1b747dd` (Stage 6.2B — Extended Wave64→Wave32 Lane Pairing):**
  - LDS- & barrier-capable lane pairing (`ravana` architecture, expanding paired shaders from 10 → 35)
- **`9a33a3a` (Stage 6.3 — DXR/HWRT Overhaul & SM 6.10 Plumbing):**
  - SM 6.10 `RT_FETCH` (`CommittedTriangleObjectPositions()`) dual-compile (`6_10/` + `6_10/heap-2097152/`) & runtime `D3D_SHADER_MODEL(0x6A)` probe (`rt.rs` skips positions pool copies when `!positions_read()`)
  - `packed_indices_header`, FXC `-O3`, 128-thread coalesced `TRIANGLES` + LDS `Store4` `TRIANGLES_F32_I16_NOTF`
  - Immutable static BLAS `Arc<Range>` sharing, dynamic BLAS format-53 packed IB decode cache (`DecodedIbKey`)
  - Default-ON `LARP_RT_FAST_BUILD_TLAS=1` (keeping static BLAS `PREFER_FAST_TRACE`), targeted `INSTANCES` pre-barriers
  - Auto-compaction of rehydrated static BLASes (`LARP_RT_OWN_COMPACTION`)
- **`8a1d28d` (Stage 6.4 — Barriers, Memory, Root-Sig Cache & Detile):**
  - Persistent root-signature creation-order cache (`pipeline/roots.rs`, `root-signatures.bin` / `VICROOT1`)
  - Lazy depth-plane twin allocation (`OnceLock` `plane_if_made`) + `LARP_TWIN_ASKED_GATE`
  - Enhanced GPU barrier fusion (`record_buffers_and_textures`, `is_noop_rar_texture`, tighter `LAYOUT_COMMON` twin scoping) + copyback barrier fusion
  - Multi-order alias-pool VRAM packing (`poolheap.rs::pack_alias_heaps`)
  - O(1) wave-batched `mips_send` barriers (`emit_mips_waves`)
  - Multi-threaded large (`>= 8 MiB`) texture detile (`larp-formats/src/texture.rs`, `#3635`)
- **`7932538` (Stage 6.5 — Verified HLSL Shader Replacements):**
  - 38 verified new files (31 `.hlsl` + 7 `.hlsli`: 12 compute, 15 pixel, 4 foliage/ped mesh `5bd95fde`/`f841ad74`/`89a62261`/`adc5c689`)
  - Unified `[WaveSize(32)]` SSRP GI (`2dc364df`), `trace_shadow_rays`/`f22a76fc` `precise` stripping, `96ccb14e` wave-butterfly (eliminating `groupshared`), `191ecaed` hoisted descriptors
  - SM 6.10 `RT_FETCH` + dead `u252` removal on all 6 HWRT shaders (`08e50a38`, `0fa0a1fc`, `381ef164`, `41d94341`, `6d7fe774`, `8e5d070d`)
  - `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` across 47 triangle-only `RayQuery` shaders (`usable=117 refused=0` at runtime)

### Round 6 Engineering Merge (`332c919` → `3b956ca`, audited 2026-12-10 across 30 most recent `git.gtahub.st` repos)
- **`332c919` (Stage 7.1 — DXIL Compiler Passes & Foliage/RT Shader Throughput):**
  - Wave 15G-52 DXIL optimizer (`crates/larp-shader/src/emit/bitcode/opt.rs`): `simplify_select_trees`, `narrow_guarded_selects`, `Key::MemRead` SRV-only `rawBufferLoad` / `textureLoad` / `sample` CSE (`is_annotated_srv` UAV guard + `stores_to_textures` kill), `fixed_texture_read` & `is_slot_table_shift_or_stride_read` LICM hoisting, plus `dx.op.unary.*` `83..=86` quad-derivative guard in `fold_simple_diamonds()`
  - Wave 15G-54 foliage voxel raymarch (`shaders/replace/prop_foliage_gbuffer.hlsli`, `d9fcb8a4425fc59b.pixel.hlsl`): Kill #2 / IGN dither hoisting, 2-op `QuadReadAcrossX`/`QuadReadAcrossY` `quad_any`, `(oz, oy, ox)` unit-stride X loop with `cachedWordOff`/`cachedWord` word-sharing, and empty-volume (`0xffffffff`) early skip
  - Coalesced 16-byte `Store4` + `groupshared uint gs[128u * 9u]` in general `TRIANGLES` compute shader (`crates/larp-gpu/src/rt.rs`)
- **`6fd6423` (Stage 7.2 — VRAM & Streaming Architecture):**
  - Whole-VRAM streamed geometry on `>= 14 GiB` GPUs (`crates/larp-gpu/src/sparse.rs`, `#5499`): bypasses reserved-resource sparse tiling for `Class::Geometry` when `host.adapter_memory() >= 14 GiB`
  - Mapped empty D3D12MA texture heaps (`crates/larp-gpu/d3d12ma/*`, `texheap.rs`, `cardmem.rs`, `#4256`): keeps up to 512 MiB of empty texture heaps mapped across streaming transitions and trims them once per frame in `cardmem::look()` outside the `LOOK` mutex
- **`3b956ca` (Stage 7.3 — Hardening, RTAS Barriers, DLSS Reactive Mask, `-Gis`, MVFG & Compute Shader Vectorization):**
  - `VIEW_CONSTANT` SMEM `T#` page-fault guard & `DONE_FRAME` Acquire/Release serialization (`crates/larp-shader/src/emit/{shader.rs,mod.rs,lower.rs}`, `crates/larp-gpu/src/{descriptor/host.rs,draw.rs}`, `#87` / `#5504`): separates CBVs from textures/nulls in `SLOT_STRIDES`, clears/publishes strides with Release fences around descriptor writes, prevents `addr + 4*k` 32-bit wrap when `shift.is_some()`, and serializes concurrent recording threads in `State::heap_buffers`
  - RTAS barrier completeness & cross-queue ordering (`crates/larp-gpu/src/{host.rs,rt.rs}`, `#5507`, `#5464`, `#5484`, `#82`): `Touch::meet` cross-queue RT write ordering (`rt_read`/`rt_write`), `PERFORM_UPDATE` compatibility validation (`build_flags` + `geom_sig`), `pre_copy_uav_targets` dest AS + positions pool barriers in `rt::copied` & `compact_own`, and pre-build UAV barrier when `!pre_decode_ordered`
  - DLSS reactive mask (`crates/larp-gpu/src/{fsr.rs,dlss.rs}`): transitions and passes the title's reactive mask (`0xD8`) as `DLSS.Input.Bias.Current.Color.Mask` (`LARP_DLSS_REACTIVE=0` disables)
  - IEEE strictness `-Gis` in `apps/larp/build.rs` (auto-skipped only for `min16*` shaders like `19acd330dacc8f32.pixel.hlsl` to satisfy DXIL validation)
  - MVFG shader unrolling & squared-distance/cached-depth optimizations (`crates/larp-gpu/src/{mvfg.hlsl,mvfg.rs}` + `all_passes_compile` test)
  - 54 replacement compute shaders upgraded with 2,124 `ByteAddressBuffer` `Load2`/`Load3`/`Load4` vectorizations and 2,424 hoisted `ByteAddressBuffer _hb_*` handles while preserving 100% of `precise`, `RT_FETCH`, `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`, `WaveSize`, and `view_heap_layout.hlsli`

### Round 7 Engineering Merge (`dc70259` → `b8164b8`, verified 2026-12-11)
Verified with `cargo test --workspace` (**999 passed, 0 failed**), **18/18 REA invariants**, `missing_wide_variants=0` (`120/120` base + `heap-2097152`), `ID3D12Device15=true`, and **5-frame standing + walking (`W`) porch visual parity** (`drop=0/0`, `usable=116 refused=0`, `0` black patches/NaNs/flicker):
- **`dc70259` (Stage 8.1 — Vodka `v0.5.2` Stability, Pacing, Memory & Feature Pack):**
  - `slfg.rs` / `host.rs` / `dlssfg.rs`: Reverted `LARP_SL_BUFFERS` default `4 → 2`, added `LARP_VSYNC=1` (`vsync_supported()`), and `#5673` `graphics_queue_lock` (`with_queue`).
  - `pipeline/blobs.rs` + `pipeline/make.rs`: `ByteGate` (`min(256 MiB, commit_headroom / 8)` Condvar backpressure, PR `#153`) + worker `waits_for_room()`.
  - `cardmem.rs`: `UPSCALER_ROOM` (`512 MiB` headroom under 80% cap on `< SHARE_UNDER` GPUs when FG active, PR `#150`).
  - `pipeline.rs` + `pipeline/host.rs`: Automatic fallback to unreplaced translated DXIL (`Shader::unreplaced_translated`, Vodka `490597c`).
  - `xess.rs` + `xefg.rs` + `dlss.rs` + `larp-hle` + `larp-game` + `apps/larp`: Intel XeSS 3.0.2 SR (`dlss::XESS = 4`) + XeSS FG (`LARP_XESS_FG=2..4`).
  - `apps/larp/src/weather.rs` + `hooks.rs`: Opt-in Dynamic Weather Fix (`LARP_WEATHER_FIX=1`, atomic 11-hook install/rollback).
  - `larp-hle/src/modules/dsp.rs`: FTZ/DAZ (`console_float_mode()`) on `larp-dsp`.
- **`279a939` (Stage 8.2 — Batch A Part 1: CPU & Serial Submit Tail):**
  - `draw.rs`: `#5664` atomic `CLAIMED_FRAME` / `COMPLETED_FRAME` (`LARP_HEAP_PASS_CLAIM`).
  - `host.rs` + `pieces.rs` + `texevents.rs` + `mips.rs` + `heapfeed.rs`: `Loom C63` WDDM `gfx_batch` (`LARP_WDDM_BATCH`), `Loom C60` universal `UploadPool` v2 (`LARP_UPLOAD_POOL`, preserving ReBAR VRAM `scratch_buffer` outside system-RAM pool), and `Wave 15G-57` `slots_showing_batch`.
  - `allocators.rs`: `#5573` per-thread affine `Home` pools (`LARP_ALLOCATOR_AFFINE`) preserving Wave 5A-1 `SPIKE_LISTS_OPT = 512` / `FREE_CAP_OPT = 96`.
  - `rt.rs` + `rt/opt.rs`: `Wave 15G-57` `RangeOwner` COW + cached `GPU_UPLOAD` `LiveBuffer` (`LARP_RT_LIVE_CACHE`).
- **`60500be` (Stage 8.3 — Batch A Part 2: Parallel RT BLAS/TLAS, Deep & CopyBatch Barriers, Smart Indirect Split):**
  - `barriers.rs` + `list.rs` + `host.rs` + `dlss.rs`: `Loom C51/C56/C67B` `PendingBarriers`, `defer_rt_post_barrier`, `flush_for_dispatch` (with mandatory `D3D12_COMMAND_LIST_TYPE_COMPUTE` validation guard), `refine_textures`, `Wait::BufferCopyBefore/After`, and `CopyBatchBarriers` (`LARP_DEEP_BARRIERS`, `LARP_COPY_BATCH_BARRIERS`).
  - `rt.rs`: `Loom C50A/C66/C67A` parallel pure-BLAS/pure-TLAS & compaction overlap (`LARP_RT_PARALLEL_BLAS`) + lazy `give_sizes` barrier.
  - `indirect.rs` + `draw.rs`: Upgraded `SPLIT` `2 → 4` + `Loom C52/C53` resolution-aware `split_parts` (`LARP_SMART_SPLIT`) + zero-count early-outs.
- **`b8164b8` (Stage 8.4 — Batch B: Shaders, 2M Wide Heap Fix, `t252` Shift Packing, DXIL Opts & Shader D2):**
  - Shaders: Fixed `missing_wide_variants=0` (`eae3498e6553afa8` & `f8425d3c03df62a0` `#include "view_heap_layout.hlsli"` + removed orphan `0aa7934094794dbf.compute.dxil`); applied `Wave 15G-55` (`6318f669e4f17d65.pixel.hlsl`) and `Wave 15G-56` (`f22a76fcb967ee59.compute.hlsl` dead LDS removal, `trace_shadow_rays.hlsli` dead `zero_term` `sqrt` + `* (1.0f / 32767.0f)`, and mesh maxima clamp in `lower.rs`).
  - `descriptor/host.rs`, `draw.rs`, `shader_replace.rs`, `larp-shader`: `t252` bits `28..29` raw-view shift packing (preserving `R04 e5e38979` `VIEW_LIMIT` null-slot clamp on all table list words), branched 16-bit straddling raw load guard, `factor_select_i1` & `learn(Op::Select)` enhancements.
  - `larp-shader/src/emit/bitcode/d2.rs`: `ciips/ATLAS` Shader D2 passes (`BARRIER`, `LDSRANGE`, `WAVESPLIT`, `DESCHOIST`, `MEMFENCE`; `LARP_SHADER_D2`, default ON, `=0` disables; `pass_guard_in_heap_shifts` kept OFF) with DXIL `dx.op.barrier(80, 1)` validation guard and constant-folded `(x + k) + 1` matching.

### Also Already Implemented (Do Not Re-Audit / Re-Port from `vodka` or Other Forks)
- **Active in-tree RAGE 9 / Larp CPU Waves 1–5** (see `docs/rea-cpu-handoff.md` for full table & A/B proof): dynamic EMA LPT + `cap6` `dep_sem` hoisting, 4-way `phase=1` lighting split, 2-way `phase=11` split, `.pdata`+`iced-x86` TLS guard/thunk elision + keep-index native scaled TLS (`53,246 → 18,990` thunks), per-thread L1 PSO cache (`0xb5a5d0`), 44/44 `lock add ±0x4000000`, `0x4d9f200` `shr eax, 2`, Padé `[7/6]` `tanf`, `0x4da9ec0` AVX2 128B `vptest` scan, command-allocator pool headroom (`allocators.rs`), lock-free TLS `heapfeed` counters + 128B unrolled AVX2 `safecopy`, `descriptor.rs` `named_words` double-hash fix, and coarsened `descriptor/stage.rs` `touch`.
- **Parity items already present in `larp-v1.2.0-rea` (also seen in `vodka v0.4.14–v0.5.2`):** 128B unrolled AVX2 `safecopy`, minimal-span `SetGraphicsRoot32BitConstants` (`constant_span`), direct `list7.OMSetDepthBounds` (zero-QI), VB/IB dedup, DLSS `pre_exposure`/jitter/scale sanitization, intact `precise` on `2561af9577c47289.compute.hlsl`, `O(1) mips_send`, `OnceLock Hosted::made`, `HDR10` (`hdr.rs`), `libdeflate`, `libopus`, `CLZERO` patching, parallel detile (`#3635`), per-worker `ReOpenFile` DirectStorage (`#3951`), `fold_simple_diamonds`, `simplify_cfg`, and `20s` stall stack dumps. *(Note: our `opt.rs` does not have `narrow_raw_loads`, so we are unaffected by `vodka` PR `#142` RTX 50 white cutscenes.)*

---

## 7. Next-Cycle Roadmap & Deferred Candidates (GPU, Shaders, RT, VRAM & Hardening)

CPU optimization is already handled separately (`docs/rea-cpu-handoff.md`); focus future 30-repo `git.gtahub.st` sweeps strictly on **GPU, shaders, RT, VRAM, and stability/hardening**. Check these **first**:

### Priority 1 — Verified Bugs & High-Value Hardening (From `vodka v0.5.0–v0.5.2` Audit)
1. **Preserve `Structure::compactable` Across In-Place RT Updates (`vodka v0.5.2` `9ce1d88`, PR `#154` / `#66` — Cars Vanishing When Shot/Crashed):**
   - Confirmed bug still present at `crates/larp-gpu/src/rt.rs:3917`: in-place updates strip `ALLOW_COMPACTION` from D3D12 build flags and currently overwrite `Structure::compactable = false`, causing subsequent compaction copies to fail (`C_COMPACT_UNFLAGGED` / size refusal).
   - Surgical ~15-line fix: `flags & ALLOW_COMPACTION != 0 || (updating && prev_compactable)` + unit test.
2. **Streamline DLSS-G 2-Buffer Pacing Revert & Hardening (`vodka v0.5.2` `9ce1d88`, `#156/#157/#161`):**
   - Our `crates/larp-gpu/src/slfg.rs:187` currently defaults `LARP_SL_BUFFERS=4` (from `vodka v0.5.0` `4da4a90`). `vodka v0.5.2` reverted back to default `2` because 4-buffer broke RTX 50 hardware flip metering and caused sync-present mutex sawtooth / camera jumpiness / random FG cut-outs.
   - Port the `v0.5.2` fixes: restore default `LARP_SL_BUFFERS=2`, expand `COPY_SLOTS = 12`, persist `slDLSSGSetOptions` step-down, auto-promote Reflex `Off → On` while FG is active, handle `ResizeBuffers` cleanly, and add explicit `LARP_VSYNC=1` (`Present(1, 0)` via `is_vsync_support_available`).
3. **16 GB RAM Commit-Headroom Protection During Cold Pipeline Compiles (`vodka v0.5.0` `5120b1b` + `v0.5.2` PR `#153`, `#129/#149`):**
   - Bound `pipeline/blobs.rs` writer queue to `min(256 MiB, commit_headroom / 8)` with `Condvar` backpressure and throttle bulk compile workers in `pipeline/make.rs` on low Windows commit headroom (`LARP_PIPELINE_WORKERS` override). Directly targets our 16 GB RAM machine (observed `< 4 GiB` commit headroom during Round 6 cold-cache verification).
4. **Tight-Budget `UPSCALER_ROOM` (`vodka v0.5.2` PR `#150`) & Foreign `shader-replace` Fallback (`490597c`):**
   - Reserve `512 MiB` under the 80% placement cap in `cardmem.rs` on `< 12 GiB` VRAM cards whenever FG/RR is active.
   - Auto-fallback in `pipeline/host.rs` to unreplaced translated DXIL if D3D12 refuses a root signature or PSO using a replacement shader.

### Priority 2 — GPU Architecture & Shader Unlock Candidates
5. **Activate SM 6.10 `RT_FETCH` via Agility SDK 1.621+ & Driver:**
   - All 6 SM 6.10 `.dxil` replacements (`6_10/` & `6_10/heap-2097152/`) and runtime `rt.rs` bypass logic are already compiled and deployed (`replacements_at_6_10=6`), but current `bin\D3D12\D3D12Core.dll` / driver reports `shader model 6.10 supported=false`.
   - Updating `D3D12Core.dll` to Agility SDK 1.621+ on a SM 6.10-capable NVIDIA driver will immediately unlock zero-copy `CommittedTriangleObjectPositions()`, eliminating the 512 MiB RT positions pool and copy dispatches with zero Rust changes.
6. **Unlock 2M Wide View Heap (`heap-2097152`) by Resolving `missing_wide_variants=3`:**
   - Runtime startup currently logs `host view heaps: hold 1000000 views ... missing_wide_variants=3` because 3 legacy shaders (`0aa7934094794dbf.compute.hlsl`, `eae3498e6553afa8.compute.hlsl`, `f8425d3c03df62a0.compute.hlsl`) do not `#include "view_heap_layout.hlsli"` (they don't reference heap-limit constants).
   - Either mark view-heap-independent replacements in `apps/larp/build.rs` / `shader_replace.rs` or emit matching `heap-2097152` copies so `descriptor/host.rs` can enable 2M view heaps cleanly instead of clamping title slots past `606782`.
7. **Adaptive RT Build Cost Budgeting & TDR Pacing (`ravana` `structures/{budget,cost,timing,frozen}.rs`):**
   - Auto-compaction of rehydrated BLASes is done, while full EWMA GPU-timestamp-calibrated build pacing (6 ms/frame cap, 50 ms in-flight cap, 64 MiB deferred snapshot ring, `WANTED_FIRST` TLAS-miss priority, TDR quarantine) was deferred due to architectural size. Worth porting if high-speed streaming induces RT build spikes or TDRs.
8. **Idempotent Static BLAS Rehydrate Deduplication (`ReVIctory` `88e5e59`):**
   - Deferred because `rt.rs::rehydrated` runs synchronously and `watch.rs` lacks a lock-free `unchanged_by_bits` dirty-range query. Worth adding once `watch.rs` exposes a minimal dirty-range check (without introducing any rejected §3 4K/64-shard `watch` rewrites).
9. **Long-Session `> 12 GiB` VRAM Cap & Sky Artifact Guard:**
   - `DropItLikeItsHot` `6b9db2a` (`kept_auto_cap` `target / 24` + 85% empty `texheap` release) to prevent 40–100 min VRAM creep on 16–24 GiB cards.
   - `ravana` LDS zero-initialization pass on `070a5e1b3f1bd670` if `-65504` sky artifacts are ever observed.

### Priority 3 — Optional GPU/Rendering Feature Additions (Only If Requested)
10. **Optional Feature Additions (`vodka`):**
    - **Intel XeSS 3.0.2 SR + XeSS FG (2×–4×)** (`xefg.rs`, works on NVIDIA GPUs).
    - **Ray Reconstruction** (`rr/` + `rr/convert.rs` persistent descriptor heap ring).
    - **Dynamic Weather Fix** (`weather.rs`, opt-in `LARP_WEATHER_FIX=1`, LarpCity `#3715`).

### What to Watch For in the Next 30-Repo `git.gtahub.st` Audit
- Expanded LDS/barrier-capable Wave64→Wave32 lane-pairing coverage beyond the current 35 shaders.
- New NVIDIA-benchmarked hand-written HLSL compute/pixel/mesh replacements (must beat translated DXIL in A/B testing, preserve §2 float rules, and pass §5 visual verification).
- DXR 1.2 (SER / Opacity Micromaps) or further SM 6.10 shader-replacement conversions.
- New upstream GPU/driver crash fixes (RTX 50 / Blackwell, streaming deadlocks, D3D12 barrier validation).
