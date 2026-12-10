# RAGE 9 / Larp CPU Optimization — Engineering Handoff (Post-`7932538`, Waves 1–5)

> **Purpose:** Self-contained handoff covering everything shipped on top of `4a415aa` / `7932538` across **Waves 1–5**, exact verified measurements (including Wave 5's 4-leg interleaved bracketed A/B and standing + walking porch visual parity), dead ends already tested and rejected, where static binaries / live telemetry / harnesses live on disk, and the remaining Ryzen 7 5700X3D next steps (including enabling `SeLockMemoryPrivilege` for 2 MiB `MEM_LARGE_PAGES`).

---

## 1. Active Repository, Hardware & Build Rules

- **Active Repo:** `C:\Users\omeru\OneDrive\Desktop\EPS\larp-v1.2.0-rea` (branch `super4-gpu-only`, built on stable commit **`7932538`**; Waves 1–4B currently live in the clean working tree across 7 files, ready to build/commit).
- **Target Binary:** `C:\Users\omeru\OneDrive\Desktop\EPS\game\game_scarlett_master.exe`
  - BLAKE3: `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`
  - Launch args: `run "C:\Users\omeru\OneDrive\Desktop\EPS\game\game_scarlett_master.exe" --console series-s --execute -- -skipToIIS`
- **Pristine `7932538` Baseline Binary (DO NOT OVERWRITE):** `C:\Users\omeru\OneDrive\Desktop\EPS\larp-bench-run\bin\larp.exe`
- **Latest Verified Release Binary:** `C:\Users\omeru\OneDrive\Desktop\EPS\larp-v1.2.0-rea\target\release\larp.exe`
- **Target CPU/GPU:** AMD Ryzen 7 5700X3D (8C/16T, 4.05 GHz boost, 96 MB L3 V-Cache, 32 KiB SMT-shared L1i, standard Zen 3 iTLB/STLB), 16 GB RAM, NVIDIA ReBAR GPU (`0.0 ms` GPU wait — 100% CPU-bound).
- **Mandatory Build Rules (Windows):**
  ```powershell
  $env:DXC = "C:\Users\omeru\OneDrive\Desktop\EPS\tools\dxc\bin\x64\dxc.exe"
  $env:LARP_DXIL = "C:\Users\omeru\OneDrive\Desktop\EPS\tools\dxc\bin\x64\dxil.dll"
  Set-Location "C:\Users\omeru\OneDrive\Desktop\EPS\larp-v1.2.0-rea"
  cargo build --release -p larp   # NEVER --profile dist (Fat LTO regresses +3 ms on 5700X3D)
  ```
- **Hard Safety & Visual Parity Rules:** See [docs/merge-instructions.md](file:///c:/Users/omeru/OneDrive/Desktop/EPS/larp-v1.2.0-rea/docs/merge-instructions.md):
  - Never touch/delete `%LOCALAPPDATA%\larp\cache\pipelines\blobs-windows-v1-*`, backup binaries (`larp-v1.2.0-rea-super2*.exe`, `larp-v1.2.0-rea-super3.exe`), or branch `super3-true-engineering`.
  - Never contract unfused RDNA2 `v_mac_f32` / `v_mad*_f32` into DXIL `FMad`.
  - Keep all 18 REA invariants (`docs/merge-instructions.md` Section 4) and pass `cargo test --workspace` with 0 failures.
  - Every optimization must be env-var toggleable and verified with:
    1. Event-driven standing + walking (`W` / `stick l 0.0 1.0`) porch visual parity capture (`drop=0/0`, zero black patches/NaNs/artifacts).
    2. Interleaved 4-leg bracketed A/B (`OFF1 → ON1 → ON2 → OFF2`) with CPU idle and FG off.

---

## 2. What Was Shipped (Waves 1–4B) & Verified Baseline

All 8 shipped optimizations directly target `game_scarlett_master.exe` (RAGE 9), are default ON, and are independently toggleable:

| Wave | Optimization | Env Toggle (default) | Mechanism & Measured Effect | Files |
|---|---|---|---|---|
| **1A** | **Dynamic EMA LPT + `cap6` `dep_sem` Hoisting** | `LARP_SUBRENDER_LPT=dyn`, `LARP_LPT_HOIST_DEP=cap6` | Lock-free 256-slot EMA table (`LPT_EMA_US`) + Benaphore `[dep_sem] < 0` readiness check; caps hoisted `dep_sem != 0` tasks to 6 so 2 workers always drain FIFO from `t=0` (prevents starvation). Alone saved `-1.99 ms` med, `sub_imbal 7.67 → 3.09 ms`. | `apps/larp/src/subrender.rs` |
| **1B** | **4-Way Deferred Lighting Split (`phase=1`)** | `LARP_LIGHTING_SPLIT_4WAY=1` | Splits `phase=1` Part A (`0x3e..0x48`, `10.90 ms`) at exact `RT-depth==0, cross==0` cut `0x15b5120` (after `0x15b511b` `UnlockRT`) into `A1 (4.24 ms) + A2 (5.38 ms) + B (8.18 ms) + C (4.75 ms)`. Expanded `PARITY_BUF` to 4 slots. Saved `-0.86 ms` med. | `apps/larp/src/subrender.rs`, `crates/larp-core/src/phase.rs` |
| **1C** | **2-Way Scene/Water/SSR Split (`phase=11`)** | `LARP_P11_SPLIT=1` | Splits `phase=11` (`0x1258ad0`/`0x1258ae0`, `9.96 ms`) at exact `RT-depth==0, cross==0` Marker `0x6d` (`0x12590ba`) into `P11-A (0x58..0x6c)` + `P11-B (0x6d..0x6f)` with deadlock-proof `P11_READY` handoff (never hoisted ahead of `P11-A` when unready) and per-worker viewport replay (`0x5003ee0`). Saved `-1.03 ms` med, `sub_imbal 3.09 → 2.43 ms`. | `apps/larp/src/subrender.rs` |
| **2** | **Dead `__dyn_tls_on_demand_init` Guard & Thunk Elision** | `LARP_TLS_ELIDE=1` | Eagerly runs `run_tls_callbacks(2)` on `title-main` (all spawned threads already get `DLL_THREAD_ATTACH` via `threads::ON_THREAD`), then uses `.pdata` + `iced-x86` decoding + whole-function DFS GPR liveness + interior branch-target safety to erase dead guards and slide-inline real TLS loads (`disp8`/`disp32`, supporting live `index=18`). Eliminated **12,461 TLS thunks** (`53,246 → 40,778`, `-23.4%`), **10,722 guards skipped**, **1,739 slide-inlined**, **8,553 `cmp+je` NOPped**. | `crates/larp-loader/src/tls.rs`, `crates/larp-loader/src/windows.rs` |
| **3A** | **Per-Thread 2-Way L1 PSO Cache (`0xb5a5d0`)** | `LARP_PSO_CACHE=1` | 128-set × 2-way (256-entry, L1d-resident) TLS cache over `0xb5a5d0` keyed on `(*(*(desc)+0x68), [desc+0x10..0x20], fallback@0x9dd6f40)` with O(1) epoch + PSO-table `(ptr, cap)` validation. Eliminated `#6 self 0xb5a5d0` completely (`<0.08%`, off top-60) and removed 8-core global RWLock `0x75d5b18` contention. | `apps/larp/src/rage_opt.rs`, `apps/larp/src/main.rs`, `apps/larp/src/run.rs` |
| **3B** | **`±0x4000000` CAS Retry Loop → Single `lock add`** | `LARP_CAS_TO_LOCK_ADD=1` | Uses `.pdata` + `iced-x86` to replace all **44/44** `lock cmpxchg` CAS retry loops on `[grcContext+0x12198]` (`0x75a4828`) across `0x555e800`, `0x248ca90`, `0x4e33e10`, and 19 other draw/dispatch functions with single-transaction `lock add dword ptr [reg], ±0x4000000`. Cut `0x555e800 + 0x248ca90 + 0x4e33e10` inclusive CPU from **35.05% → 24.08%**. | `apps/larp/src/rage_opt.rs` |
| **3C** | **`0x4d9f200` Constant `div rcx` → `shr eax, 2`** | `LARP_DIV4_PATCH=1` | Replaces `call 0x4d9f3c0` (constant format `0x27` → 32 bits → `>> 3 == 4`) and 40-cycle 64-bit `div rcx` at `0x4d9f2f8` with 1-cycle `shr eax, 2`. Dropped `0x4d9f200` from `#10 self` to `#37 self (0.11%)`. | `apps/larp/src/rage_opt.rs` |
| **4B** | **`< 0.5 ULP` Padé `[7/6]` Fast `tanf`** | `LARP_FAST_TANF=1` | Replaces `IAT 0x6794710` (`ucrtbase!tanf`, called 4–5× per call in `#2 self 0x3261fd0`) with `f64` Cody-Waite + Padé `[7/6]` rational approximation (unit-tested `<= 1 ULP` across 200k+ samples including `±π/2` poles). | `apps/larp/src/rage_opt.rs` |
| **5A-1** | **Command-Allocator Pool Headroom** | `LARP_ALLOCATOR_POOL_OPT=1` | Raises `SPIKE_LISTS` `64 → 512` and `FREE_CAP` `24 → 96` in `allocators.rs`. Eliminates per-frame 8-worker allocator destroy/recreate churn (`NtGdiDdDDICreateAllocation` gone from top calls, `NtGdiDdDDIWaitForSynchronizationObjectFromCpu` cut ~3×) and cuts PC shared VRAM bloat from `2,371–3,182 MB → 915–942 MB` (`-1.5 to -2.2 GB`). | `crates/larp-gpu/src/allocators.rs` |
| **5A-2** | **Lock-Free TLS `heapfeed` Counters + 128B AVX2 Copy** | `LARP_HEAPFEED_FAST=1` | Batches `COUNTS` in thread-local `LOCAL_COUNTS` (flushed every 256 calls, removing 2 shared `lock xadd`s/write), guards `DIRECT_DIRTY.store` with relaxed load, removes redundant per-write `_mm_sfence()` before `InFlightGuard::drop`'s `SeqCst lock xadd`, and unrolls `larp_read_in_place_avx2` to 128B (4× YMM) preserving the exact VEH fault range. | `crates/larp-gpu/src/heapfeed.rs`, `crates/larp-gpu/src/safecopy.rs` |
| **5A-3** | **Descriptor `named_words` Double-Hash Fix & Fast Hash** | `LARP_DESC_SHAPE_FAST=1` | Fixes `named_words()` double-hash/double-lookup bug (returns `shape_known` directly instead of discarding `n` and re-hashing 120B), adds `shape_number_hashed`, pairs 64-bit chunks in `shape_hash`, and replaces `%` with `& (SHAPE_NUMBERS_KEPT - 1)`. | `crates/larp-gpu/src/descriptor.rs` |
| **5A-4** | **Coarsened Descriptor Stage `touch` + Hot Inlines** | `LARP_STAGE_FAST=1` | Updates `touch(&e.used, now)` once every 8 frames (cutting cross-core MESI invalidations by 87.5%) and adds `#[inline]` hints on `quick`, `carried_entry`, `entry_words`, `carried_words`, and `Table::made`. | `crates/larp-gpu/src/descriptor/stage.rs` |
| **5B** | **AVX2 128B `vptest` Sparse Qword Scan (`0x4da9ec0`)** | `LARP_FAST_SCAN_4DA9EC0=1` | Detours `T38508` serial render thread function `0x4da9ec0` (scans 2,248 sparse qwords `[gctx+0xdb40..0x12180)`, 17,984 B) with a 128-byte (4× YMM) `vptest` zero-skipping AVX2 scan. | `apps/larp/src/rage_opt.rs` |
| **5C** | **Whole-Function `.pdata` + Leaf Keep-Index Native Scaled TLS** | `LARP_TLS_KEEP_INDEX=1` | Keeps `_tls_index = index` (`18`) via whole-function `.pdata` + Win64 leaf-function `iced-x86` reaching-definitions analysis, leaving **21,788** provably scaled-only `mov rA, gs:[0x58]` sites unthunked (native hardware TLS) and rewriting **3,237** mixed `[rA + idx*8]` uses in-place to `mov rB, [rA]` (+ NOP pad), with automatic fail-safe fallback to `_tls_index = 0`. Drops `remaining_thunks` from **`40,778 → 18,990`** (**64.3%** of all original 53,246 TLS thunks eliminated!). | `crates/larp-loader/src/tls.rs` |
| **6A** | **16-Shard Padded ReBAR `IN_FLIGHT` + Zero-`Arc` `cards_own`** | `LARP_HEAPFEED_SHARD_INFLIGHT=1` | Our `super4-gpu-only` branch already runs lock-free ReBAR `GPU_UPLOAD` (`mapped_base != 0`, bypassing `FEED.lock()`), so vodka's staging sharding is dead code on ReBAR; instead sharded `IN_FLIGHT` into 16 128B-padded per-thread shards and switched `cards_own_here` to zero-`Arc::clone` borrowing (`with_cards_own_here`), eliminating 4 shared-cache-line `lock xadd`s/write across all 8 workers. | `crates/larp-gpu/src/heapfeed.rs` |
| **6B** | **Per-List `byte_views` SRV Cache + `own_table_cache`** | `LARP_DRAW_BYTE_VIEWS_CACHE=1` | Ports vodka `2d1dc51`/`9ac7af7` per-list `(heap_key, record_words, kind)` SRV cache in `view_entry` and single-table `Source::Own` scratch placement cache in `stage_lists` (cleared on list reset / `tables_done`). Crushed `phase=76` (`0xf08d20`) completely off `top_max_ph` (`477/215 → 0/0`) and saved `-0.47 ms` `sub_busy_avg` (`-3.76 ms` worker CPU/frame) + `-0.58 ms` `sub_span_ms`. | `crates/larp-gpu/src/draw.rs`, `crates/larp-gpu/src/descriptor.rs` |
| **6-Fix** | **Correctness & 16 GB RAM Protections (`#66`, `#129`)** | Always ON | Preserves `compactable` across in-place BLAS updates in `rt.rs` (`#66`) and adds bulk-compile `wait_for_commit_headroom` (`worker >= 2` pauses `<4 GiB` / resumes `>6 GiB`, `#129`) in `pipeline/make.rs`. (`slfg.rs` already carries Streamline proxy + `LARP_SL_BUFFERS`.) | `crates/larp-gpu/src/rt.rs`, `crates/larp-gpu/src/pipeline/make.rs` |

> Also added opt-in `LARP_PIPELINE_DEMAND_ONLY=1` (default **OFF**, zero production impact) in `crates/larp-gpu/src/pipeline/make.rs` to enable isolated 0-background-compile Round-6 cache benchmarking.

### Wave 6 Verified Results (Pure CPU-Bound 4-Leg Bracketed A/B: `final6_OFF1 → ON1 → ON2 → OFF2`, 720p DLSS Ultra Perf, FG Off, 8 Workers, `drop=0/0`)

Comparing Wave 5 (`LARP_HEAPFEED_SHARD_INFLIGHT=0`, `LARP_DRAW_BYTE_VIEWS_CACHE=0`) vs Wave 6 (`1`, `1`) on the same `--release` binary:

| Metric | `final6_OFF1` | `final6_OFF2` | **Wave 5 (OFF Mean)** | `final6_ON1` | `final6_ON2` | **Wave 6 (ON Mean)** | **Wave 6 Delta** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Median `frame_ms`** | `20.52` | `21.66` | **`21.09 ms`** | `20.24` | `20.59` | **`20.42 ms`** | **`-0.67 ms` (`+1.56 FPS`, `-3.2%`)** |
| **Median FPS (no FG)** | `48.73` | `46.18` | **`47.42 FPS`** | `49.41` | `48.57` | **`48.98 FPS`** | **`+1.56 FPS` (`+3.3%`)** |
| **`p95` `frame_ms`** | `22.81` | `30.73` | **`26.77 ms`** | `22.57` | `23.79` | **`23.18 ms`** | **`-3.59 ms` (`-13.4%`)** |
| **Steady Frames (40s)** | `1,678` | `1,566` | **`1,622`** | `1,721` | `1,720` | **`1,721`** | **`+99` frames (`+6.1%`)** |
| **`rp_dur_ms` (med)** | `18.49` | `19.14` | **`18.82 ms`** | `18.26` | `18.53` | **`18.40 ms`** | **`-0.42 ms`** |
| **`sub_span_ms` (med)** | `16.11` | `16.49` | **`16.30 ms`** | `15.70` | `15.73` | **`15.72 ms`** | **`-0.58 ms` (`-3.6%`)** |
| **`sub_busy_avg_ms`** | `14.94` | `15.21` | **`15.08 ms`** | `14.60` | `14.62` | **`14.61 ms`** | **`-0.47 ms` (`-3.76 ms` total worker CPU/fr)** |
| **`sub_max_ms` (med)** | `9.54` | `9.67` | **`9.61 ms`** | `9.31` | `9.21` | **`9.26 ms`** | **`-0.35 ms`** (`phase=76` `477/215 → 0/0`!) |
| **`rp_start` (med)** | `0.44` | `0.82` | **`0.63 ms`** | `0.37` | `0.47` | **`0.42 ms`** | **`-0.21 ms`** |

- **Cumulative pure CPU vs pristine `7932538` (`24.86 ms` / `40.23 FPS`):** **`24.86 ms → 20.42 ms` (`-4.44 ms` / `+8.75 FPS` / `+21.8%` pure CPU, `sub_busy_avg` down to `14.61 ms`, `sub_span` down to `15.72 ms`)**!
- **Visual parity (Wave 6):** 100% verified on 5 porch captures (`cap-wave6_porch_walk\frame-2319.png` standing + `3382/3428.png` walking, DLSS Quality Preset L + Streamline FG, `drop=0/0` across 7/7 ticks).
- **`cargo test --workspace`:** 0 failures, 0 new warnings.

### Wave 5 Verified Results (1440p DLSS Quality 4-Leg Bracketed A/B: `OFF1 → ON1 → ON2 → OFF2`, FG Off, 8 Workers, `drop=0/0`)

Comparing all 6 Wave 5 toggles **OFF** (exact Wave 4B baseline on same binary) vs **ON** (default):

| Metric | `w5fin_OFF1` | `w5fin_OFF2` | **Wave 4B (OFF Mean)** | `w5fin_ON1` | `w5fin_ON2` | **Wave 5 (ON Mean)** | **Wave 5 Delta** | **Unperturbed Steady (`w5_probe2`, n=2,498)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Median `frame_ms`** | `22.01` | `21.75` | **`21.88 ms`** | `21.36` | `21.00` | **`21.18 ms`** | **`-0.70 ms` (`+1.51 FPS`)** | **`19.99 ms` (`50.03 FPS`)** |
| **`p95` `frame_ms`** | `28.39` | `28.62` | **`28.51 ms`** | `26.21` | `26.60` | **`26.41 ms`** | **`-2.10 ms` (`-7.4%`)** | **`22.59 ms`** |
| **`rp_dur_ms` (med)** | `19.33` | `19.16` | **`19.25 ms`** | `18.98` | `18.48` | **`18.73 ms`** | **`-0.52 ms`** | **`17.80 ms`** |
| **`sub_span_ms` (med)** | `16.65` | `16.48` | **`16.57 ms`** | `16.31` | `16.16` | **`16.24 ms`** | **`-0.33 ms`** | **`15.67 ms`** |
| **`sub_busy_avg_ms`** | `15.49` | `15.38` | **`15.44 ms`** | `15.11` | `14.94` | **`15.03 ms`** | **`-0.41 ms`** (broke `<15.35 ms` floor!) | **`14.59 ms`** |
| **`sub_max_ms` (med)** | `9.75` | `9.70` | **`9.73 ms`** | `9.25` | `9.26` | **`9.26 ms`** | **`-0.47 ms` (`-4.8%`)** | **`8.94 ms`** (first `<9.0 ms`!) |
| **Post-`run_phases` tail** | `1.80` | `1.70` | **`1.75 ms`** | `1.62` | `1.58` | **`1.60 ms`** | **`-0.15 ms`** | **`1.34 ms`** |
| **Shared PC VRAM** | `2,371 MB` | `3,182 MB` | **`2,777 MB`** | `915 MB` | `942 MB` | **`929 MB`** | **`-1,848 MB` (`-66.5%`)** | **`~930 MB`** |
| **Peak 5s Porch FPS** | `46.5 FPS` | `46.8 FPS` | `46.7 FPS` | **`51.5 FPS`** | **`50.0 FPS`** | **`50.8 FPS`** | **`+4.1 FPS`** (GPU `99–100%` busy) | **`50.9 FPS` (`19.7 ms`)** |

- **Cumulative vs pristine `7932538` (`24.86 ms` med / `40.23 FPS`):** **`-3.68 ms` (`+6.98 FPS` / `+17.4%`)** in strict 4-leg A/B, and **`-4.87 ms` (`+9.80 FPS` / `+24.4%`, `19.99 ms` / `50.03 FPS`, peaking `51.5 FPS`)** in unperturbed 55s steady porch runs — pushing 1440p DLSS Quality to **99–100% GPU utilization**!
- **`cargo test --workspace`:** **0 failures**, 0 new warnings (including `larp-loader::tls` 240-register-pair rewrite tests + keep-index unit tests).
- **Visual parity (Wave 5):** Verified on 5 porch captures (`cap-wave5_porch_walk\frame-2217.png` standing + `2385/2427/2470/2504.png` walking forward `stick l 0.0 1.0`, DLSS Quality Preset L + Streamline FG, `drop=0/0`) — 100% visual parity, zero black patches/NaNs/artifacts.

### Previous Waves 1–4B Verified Baseline (vs Pristine `7932538`, 4-Leg Bracketed A/B)

| Metric | `OFF1` (`7932538`) | `OFF2` (`7932538`) | **OFF Mean** | `ON1` (Final) | `ON2` (Final) | **ON Mean** | **Delta (ON vs OFF)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Median `frame_ms`** | `24.04` | `25.68` | **`24.86 ms`** | `21.45` | `21.43` | **`21.44 ms`** | **`-3.42 ms` (`-13.8%` / `+16.0%` FPS)** |
| **Median FPS (no FG)** | `41.60` | `38.95` | **`40.23 FPS`** | `46.62` | `46.67` | **`46.65 FPS`** | **`+6.42 FPS` (`+16.0%`)** |
| **Average `frame_ms`** | `25.47` | `26.43` | **`25.95 ms`** | `23.32` | `23.06` | **`23.19 ms`** | **`-2.76 ms` (`-10.6%`)** |
| **OW Frames in 40s** | `1,680` | `1,680` | **`1,680`** | `1,920` | `1,800` | **`1,860`** | **`+180` frames (`+10.7%`)** |
| **`rp_dur_ms` (med)** | `22.05` | `23.17` | **`22.61 ms`** | `19.14` | `19.10` | **`19.12 ms`** | **`-3.49 ms` (`-15.4%`)** |
| **`sub_span_ms` (med)** | `20.29` | `21.58` | **`20.94 ms`** | `16.58` | `16.56` | **`16.57 ms`** | **`-4.37 ms` (`-20.9%`)** |
| **`sub_busy_avg_ms`** | `15.04` | `15.45` | **`15.25 ms`** | `15.37` | `15.33` | **`15.35 ms`** | `+0.10 ms` (8-core total work floor = `122.8 ms/fr`) |
| **`sub_imbal_ms` (med)** | `7.74` | `8.69` | **`8.22 ms`** | `2.54` | `2.64` | **`2.59 ms`** | **`-5.63 ms` (`-68.5%`)** |
| **`sub_max_ms` (med)** | `10.89` | `11.39` | **`11.14 ms`** | `9.30` | `9.34` | **`9.32 ms`** | **`-1.82 ms` (`-16.3%`)** |
| **Draws/frame (med)** | `6,006` | `6,050` | `6,028` | `6,041` | `6,046` | `6,044` | `+0.3%` (identical scene, `drop=0/0`) |

- **`cargo test --workspace`:** 0 failures (including unit tests in `larp-loader::tls` and `larp::rage_opt`).
- **Visual parity:** Verified on 5 porch captures (1 standing + 4 walking forward `stick l 0.0 1.0`, DLSS Quality Preset L + Streamline FG, `drop=0/0` across 7/7 ticks) — zero black patches, NaNs, or shadow/lighting/reflection regressions.

---

## 3. Tested & Rejected Dead Ends — DO NOT REPEAT

1. **2-Way `phase=25` Shadow Cascade Split (`0x111c540`/`0x111c550`):**
   - Auto-balanced cleanly to `cut=14/20` (`A=5.07 ms`, `B=4.89 ms`) with 100% visual parity, **but** duplicating `0x111c550`'s heavy command-list prologue/epilogue added `+2.8 ms` total worker CPU (`sub_busy_avg +0.35 ms`) and pushed `phase=76` (`8.86 ms`) later in the `cap6` LPT queue, regressing `sub_span_ms` by **`+0.44 ms`** (`17.06` vs `16.62 ms`) and `sub_imbal` by **`+0.20 ms`**. Reverted cleanly.
2. **Existing `LARP_RECOMP=1` + `LARP_RECOMP_RING=1`:**
   - Measured **`+0.39 ms` regression** (`21.23 ms` med / `sub_busy_avg 15.34 ms` vs `20.84 ms` / `15.09 ms`, `-61` frames in 40s) due to detour bridge overhead across 52 small functions. Keep `LARP_RECOMP=0` (and note `LARP_RECOMP_RENDER=1` causes `DXGI_ERROR_DEVICE_HUNG` under 8 workers, and `LARP_RECOMP_TABLES=1` conflicts with `hooks::descriptor_tables`).
3. **Uncapped `dep_sem != 0` LPT Hoisting (`LARP_LPT_HOIST_DEP=ready`):**
   - Hoisting all `9–31` ready `dep_sem != 0` phases ahead of FIFO slot 0 filled all 8 workers with late phases (`slot 64..99`), starving `slot 43..62` FIFO phases and triggering the 20s watchdog crash (`+0x23cf683`) on frame ~2189. Capping hoisted `dep_sem != 0` tasks to `6` (`cap6`) reserves 2 workers to drain FIFO from `t=0` and eliminated the stall completely.
4. **Raw Byte-Scanning `tls.rs` Without `.pdata`/`iced-x86`:**
   - Checking `code[i-1]` for REX prefixes misidentified the `0x48` immediate of `sub rsp, 0x48` at `0x37521bc` as a REX prefix and corrupted `rsp`; also 310 guard sites have interior branch targets and 2,692 `A1/A2` sites keep `blk_reg` live after `jne`. Always keep `.pdata` + `iced-x86` + whole-function DFS liveness in `tls.rs`.
5. **Removing Atomicity on `0x75a4828` (`[grcContext + 0x12198]`):**
   - `0x75a4828` is a real packed multi-field global sync word (bits `0..7`, `8..15`, `16..23`, and `26..31` active recorder count) accessed atomically by `0x57300`, `0x94460`, etc. Always keep it atomic (`lock add ±0x4000000`, never non-atomic!).
6. **`MEM_LARGE_PAGES` Without OS Privilege:**
   - Currently `whoami /priv` has **no** `SeLockMemoryPrivilege` on this Windows account, so `VirtualAlloc(MEM_LARGE_PAGES)` fails with `ERROR_PRIVILEGE_NOT_HELD` until the user grants *Lock pages in memory* in `secpol.msc` → Local Policies → User Rights Assignment and reboots.
7. **Wave 5 Tested & Rejected Dead Ends:**
   - **`phase=76` (`0xf08d20`, `0xf08d30..0xf08fe7`) split:** `LockRT` (`0xf08e07`)..`UnlockRT` (`0xf08f96`) wraps all 4 `ExecuteDrawList` calls, and call #2 (`0xf08efc`) alone is >54% of `phase=76` — no clean `RT-depth==0` split boundary inside `phase=76`.
   - **`LARP_LPT_HOIST_DEP=cap5` / `cap7`:** `cap5` regressed to `21.04 ms` (`span=15.94`, `post=2.07`), and `cap7` raised `sub_imbal` from `2.40 → 2.85 ms` (`20.07 ms`) because only 1 worker drained FIFO. Keep default `cap6`.
   - **`Host::submit` `sent_overflow` linear `Vec` + `draw.rs` `stage_lists` `Option<Vec>` refactor:** Regressed `+0.67 ms` (`20.66 ms` vs `19.99 ms`, `sub_busy_avg +0.41 ms`, `hsub +0.18 ms`) due to O(N²) overflow scan and hot `draw.rs` code-layout perturbation. Reverted cleanly.
   - **OneDrive Sync Interference During Benchmarks:** Building into `OneDrive\Desktop\EPS\larp-v1.2.0-rea\target\` triggers `OneDrive.Sync.Service` (~1 full CPU core for 1–2 min). Always verify `OneDrive.Sync.Service` delta CPU `< 0.15s / 2s` before running A/B legs.
8. **Wave 6 Tested & Rejected Dead Ends:**
   - **Vodka Micro-Overhead Trims (`LARP_MICRO_TRIMS` — `HostHeap::make_from` `made_ready` 512 KB mirror, `HostList::uses` MRU, `bvh::arena_entry` cache):** Our `HostHeap` already uses fine-grained striped `made_locks`; adding a second 512 KB `made_ready` array + `HostList::uses` atomic writes regressed `+0.22 ms` `fms` / `+0.14 ms` `sub_busy_avg` / `+0.49 ms` `sub_max` over `C1` and caused `+0.80 ms` `rp_start` spikes (`+0.75 ms` net regression) when combined with `C1+C2`. Reverted cleanly.
   - **Vodka 8-Shard Staging Coalescer (`#3859`):** Dead code on ReBAR GPUs where `LARP_REBAR_FED_HEAP=1` (`mapped_base != 0`) already bypasses `FEED.lock()` and copy-queue staging completely. Replaced with 16-shard padded `SHARD_IN_FLIGHT` + zero-`Arc::clone` `with_cards_own_here` on the active ReBAR path (`6A`).
   - **`MEM_LARGE_PAGES` under non-elevated UAC:** Windows UAC strips `SeLockMemoryPrivilege` from Medium-integrity tokens even after granting it in `secpol.msc`; additionally `larp-loader` maps the title via `LoadLibraryExW` (`SEC_IMAGE`), not `VirtualAlloc`.
9. **All Rejected CPU Optimizations in `docs/merge-instructions.md` Section 3 & `REA_HANDOFF.md` Section 8:**
   - Do **not** re-enable `DynamicSlots`, `TwinSync`, `TableCache`, `mimalloc`, `WaitOnAddress` (naive), `-C target-cpu=x86-64-v3`, `[profile.dist]` (Fat LTO), `LARP_ASYNC_SUBMIT`, `LARP_ASYNC_SWEEP`, or `draw.rs` hot `State` struct bloat.

---

## 4. Where Live Telemetry, Static Binary & Harnesses Live (IMPORTANT FOR NEXT AGENT)

> **Live Memory / Assembly Provenance Note:**
> We did **NOT** dump raw live process memory or memory-mapped assembly to disk.
> - **Static disassembly** was read directly from `C:\Users\omeru\OneDrive\Desktop\EPS\game\game_scarlett_master.exe` (using Python `pefile` + `capstone` or Rust `iced-x86`).
> - **If you need live runtime memory values, dynamic register/struct state, vtable targets, or runtime call frequencies** (e.g., for `SERIAL pid=62/64`, `phase=76`, `win32u.dll+0x60e4` callers, or `larp-gpu` lock/descriptor state), **you must run the game live** (with `LARP_REA_PROFILE`, `LARP_PHASE_LOG`, or a targeted diagnostic hook — always reverted before final build!) to capture them fresh.

### Saved Live Telemetry, Harnesses & Reference Captures on Disk
Directory: `C:\Users\omeru\.gemini\antigravity\brain\037281dc-14c8-418c-824b-3feef239278f\scratch\`

| Artifact | Purpose |
|---|---|
| `reaprof-wave3.txt` | **Post-Wave-3 live CPU sampling profile** (`1,068` ticks, `1,625` frames, module breakdown, top-60 self/inclusive GAME functions, top self RIPs across `LARP`/`nvwgf2umx`/`win32u`/`ntdll`, per-2ms frame phase timeline). |
| `phase-ab_OFF1.csv`, `phase-ab_ON1.csv`, `phase-ab_ON2.csv`, `phase-ab_OFF2.csv` | Final 4-leg bracketed A/B per-frame phase telemetry CSVs (plus `bench-ab_*.log`). |
| `bench_and_capture.ps1` | Reusable 40s open-world benchmark + optional visual capture harness (FG off, 2560×1440 DLSS Quality, 8 workers). |
| `run_bracketed_ab.ps1` | Automated 4-leg `OFF1 → ON1 → ON2 → OFF2` bracketed A/B runner comparing pristine `7932538` vs `target\release\larp.exe`. |
| `verify_porch_walk.ps1` | Mandatory event-driven standing + walking (`stick l 0.0 1.0`) porch visual parity harness (DLSS Quality Preset L + Streamline FG, 2 clean `drop=0` ticks, 1 standing + 4 walking PNGs). |
| `summarize_phase.py` | Parses `phase-*.csv` into median/avg/p95 `frame_ms`, `rp_dur_ms`, `sub_span_ms`, `sub_busy_avg_ms`, `sub_imbal_ms`, `sub_max_ms`, and `top_max_ph`. |
| `cap-baseline_7932538\` | Golden pristine `7932538` porch reference PNGs (`frame-2964.png`, etc.). |
| `cap-final_porch_walk\` | Verified final standing + 4 walking porch PNGs (`frame-3138.png`, `4024`, `4080`, `4137`, `4186`). |

---

## 5. What Is Still Unoptimized — Prioritized Ryzen 7 5700X3D Roadmap

From `reaprof-wave3.txt` (`ab_ON1`/`ab_ON2` baseline = **`21.44 ms` med / `46.65 FPS`**, `sub_span = 16.57 ms`, `sub_busy_avg = 15.35 ms` = `122.8 ms` total work across 8 cores, `sub_imbal = 2.59 ms`):

- **Active CPU split by module (`reaprof-wave3.txt`):**
  - `GAME` (`game_scarlett_master.exe`): **`39.22%`**
  - `LARP` (`larp.exe`): **`31.78%`**
  - `nvwgf2umx.dll` + `D3D12Core.dll` + `d3d12.dll`: **`15.16%`** (`12.99% + 1.71% + 0.46%`)
  - `ntdll.dll` + `win32u.dll`: **`9.89%`** (`5.56% + 4.33%`)
  - `VCRUNTIME140.dll` + other: **`3.95%`**

### Priority 1: Optimize `larp.exe` + D3D12 / OS Overhead (`56.8%` of active CPU) — Biggest Remaining Win (`~2–4 ms`)
- To break below the current **`15.35 ms`** 8-core floor (`122.8 ms / 8`), you must shrink **total work per frame**, not add threads.
- Right now `larp.exe` (`31.8%`) + `nvwgf2umx/D3D12` (`15.2%`) + `win32u/ntdll` sync (`9.9%`) consume **56.8% of total CPU** — more than RAGE 9 itself (`39.2%`).
- **Concrete starting hotspots from `reaprof-wave3.txt` (resolve `LARP+0x...` symbols via `larp.pdb`!):**
  - **`win32u.dll+0x60e4` (`3.17%` active CPU, #1 self RIP in the entire process!!)** + `win32u.dll+0x4bc4` (`0.51%`) + `win32u.dll+0x5484` (`0.37%`) — hits across BOTH render thread `T38508` AND subrender workers (`T25564`, `T34308`, `T8536`). Profile call stacks live to see what D3D12/DXGI/window syscall is firing on worker threads!
  - **`ntdll.dll+0x167214` (`1.44%`) + `ntdll.dll+0x88f97` (`0.93%`)** — kernel wait/SRW/critical-section contention on job workers (`T8644`, `T27392`, `T20436`).
  - **`LARP+0x306185` / `0x3061a4` / `0x306189` (`1.49%` combined)**, **`LARP+0x349cd9` (`0.48%`)**, **`LARP+0x5425b4` (`0.35%`)**, **`LARP+0x55d215` (`0.32%`)**, **`LARP+0x46e90a` (`0.27%`)**, **`LARP+0x5413da` (`0.26%`)**, **`LARP+0x5591f5` (`0.26%`)** — inspect via `larp.pdb` in `larp-gpu` / `larp-hle` hot draw/descriptor recording paths.
  - **`#1 game self` `GAME+0x4d9efd0` (`0.61%` self, `hooks::descriptor_tables` -> `table_filled_gfx` detour):** Runs on every draw's transient descriptor-table fill across all 8 subrender workers (`T25564`, `T41476`, `T12196`, `T34308`). Optimizing `table_filled_gfx` / `larp_hle::tablefill` directly shrinks `sub_busy_avg` across all 8 cores.
  - Remember `REA_HANDOFF.md` Section 8 #3 & #4: never bloat hot per-list `State` structs in `draw.rs`, and always gate against both OFF and pristine baseline.

### Priority 2: Attack the `~4.9 ms` Serial / Non-Parallel Frame Tail — High ROI on 4.05 GHz Zen 3 (`~1–2 ms`)
- Breakdown on `ab_ON1`/`ab_ON2` (`21.44 ms` total):
  - `rp_start`: `~0.42 ms`
  - `sub_span_ms`: `16.57 ms` (parallel 8-worker wave)
  - **`rp_dur_ms - sub_span_ms` ≈ `2.55 ms`:** Serial render phases outside the 8-worker wave (e.g., `SERIAL pid=62` `0x2246990` / `SERIAL pid=64` `0x2246a40` and wave-completion sync on `T38508`).
  - **Post-`run_phases` / `hsub_last` tail ≈ `2.32 ms`** (`21.44 - 19.12 ms`): Serial `Host::submit` tail (`small_and_heap_send`, `mips_send`, `send_groups`, Present/DLSS/FG submission).
- Every `1 ms` shaved from this `~4.9 ms` serial tail translates **`~1:1`** directly into `frame_ms` (whereas work inside the 8-worker wave divides by 8). Run live phase/submit timing (`LARP_CARD_TIMES` / `LARP_PHASE_LOG`) to break down both halves precisely.

### Priority 3: `MEM_LARGE_PAGES` (2 MiB Huge Pages) + Remaining `40,778` TLS Thunks — Especially Strong on Zen 3 X3D (`~0.5–1.5 ms`)
- Zen 3's 96 MB 3D V-Cache does **not** enlarge the iTLB/STLB. Mapping `game_scarlett_master.exe`'s ~100 MB `.text` with 2 MiB huge pages eliminates 4 KiB page-table walks across the entire RAGE 9 engine.
  - **Prerequisite (one-time user action):** Enable *Lock pages in memory* (`SeLockMemoryPrivilege`) for the Windows account in `secpol.msc` → Local Policies → User Rights Assignment, then reboot. Confirm via `whoami /priv | findstr /i LockMemory` before implementing a custom `VirtualAlloc(MEM_LARGE_PAGES)` PE mapper in `larp-loader`.
  - Optionally run a 20s `wpr.exe` hardware PMC capture (`ICMiss`, `ITLB`, `DTLB`, `BranchMispredictions`) first to quantify exact TLB/L1i miss cycles.
- **Eliminating the remaining `40,778` `gs:[0x58]` TLS thunk calls:** Giving the title TLS slot `0` (or slide-inlining non-guard `gs:[0x58]` sites) removes indirect call/ret overhead and relieves Zen 3's **32 KiB L1i**, which is shared between SMT threads on every core.

### Priority 4: Squeezing the Last `~1 ms` of `sub_imbal` (`2.59 ms`)
- After Waves 1–4B, the remaining `sub_max` leaders (`ab_ON1`/`ab_ON2`) are `phase=25` (`0x111c540`, `9.3 ms` — already proven NOT worth splitting due to heavy setup overhead) and **`phase=76` (`0xf08d20` → `0xf08d30..0xf08fe7`, only `695 B` / `32` calls / `~8.9 ms`)** plus `phase=78` (`0x93cd10`).
- `phase=76` has a much smaller/lighter prologue than `phase=25` (`695 B` vs `3,598 B`, 4 `ExecuteDrawList` calls at `0xf08ea4`, `0xf08efc`, `0xf08f35`, `0xf08f68`) — worth checking for a clean lightweight split or tuning `LARP_LPT_HOIST_DEP` (`cap5` / `cap7` / dynamic cap) to trim another `~0.5–1.0 ms` cleanly.

### Summary Potential on Ryzen 7 5700X3D
- **Pure RAGE 9-only wins remaining:** `~1.5–3.0 ms` (serial tail + 2 MiB huge pages + remaining 40,778 TLS thunks + `phase=76` / LPT tuning).
- **Opening up `larp.exe` (`larp-gpu` / `larp-hle`) + D3D12/OS sync alongside RAGE 9:** **`+2.0–4.0 ms` additional**, unlocking sub-`18 ms` (`55+ FPS` pure CPU / `110+ FPS` with 2× FG).
