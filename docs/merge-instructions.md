# Merge & Optimization Instructions (`super4-gpu-only`)

This document records hard-won correctness invariants, rejected CPU optimizations that caused regressions or conflicts, and the exact event-driven verification workflow so future optimization merges never re-introduce known bugs or regressions.

---

## 1. Golden Baseline & Safety Rules

- **Active release branch:** `super4-gpu-only` (based on `28b04c3` + `5cec609`).
- **Ignore legacy commit `20cc614`:** It was an accidental revert of 5 innocent Stage 4.1 shader files and has been dropped.
- **Never touch or delete:**
  - `%LOCALAPPDATA%\larp\cache\pipelines\blobs-windows-v1-*` (99k+ pre-warmed pipeline blobs)
  - Backup binaries (`larp-v1.2.0-rea-super2*.exe`, `larp-v1.2.0-rea-super3.exe`)
  - Branch `super3-true-engineering`
- **Always set DXC env vars for builds/tests on Windows:**
  ```powershell
  $env:DXC = "C:\Users\omeru\OneDrive\Desktop\EPS\tools\dxc\bin\x64\dxc.exe"
  $env:LARP_DXIL = "C:\Users\omeru\OneDrive\Desktop\EPS\tools\dxc\bin\x64\dxil.dll"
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
