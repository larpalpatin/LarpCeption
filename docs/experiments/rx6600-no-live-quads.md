# LarpCeption AMD NO_LIVE_QUADS experiment

## Result and scope

The final session reached scene rendering with `LARP_NO_LIVE_QUADS=all` and frame generation off. It recorded poor performance, substantial streaming-budget refusals, missing host pipelines and a user report of poor textures and unusual sunlight. The recorded ending was a window-close suspension, not a logged GPU crash. This is one observational run, not proof of general stability or of a causal fix.

Analysis date: 9 December 2026. Session identifier: `larpception-amd-quads-20261209-010323`. Evidence reviewed read-only: the session's stderr, stdout, 348 telemetry samples, observation record, environment snapshot and build metadata, plus the isolated source provenance report. References below use stderr line numbers from the final 1,537-line log. Raw logs, machine paths, driver details, game-derived blobs, saves and binaries are intentionally excluded from this report. Only this text report was created for contribution; no publication or binary distribution was performed.

## Source provenance and configuration

The isolated build derives from source identifier `7c8c211bbf4c1c01c075bc22a9d800dc6d8e8f16`, with the NO_LIVE_QUADS policy port and associated parser/cache-key work adapted from:

- [a27760f: original port](https://github.com/gamingwithhomie/larp/commit/a27760fec1b31460f9b51bf7032176c7ba0c3f9d), credited in provenance to gamingwithhomie; discovery, bisection and first patch by Dyll-Dot (#353), confirmation by Skilletz-ttv (#430).
- [7fa542a: native Windows AMD default](https://github.com/gamingwithhomie/larp/commit/7fa542a24eb7c44d03e92bb4d2a7755ec2f48b71).
- [d7200c7: canonical policy parsing](https://github.com/gamingwithhomie/larp/commit/d7200c7947d0a20af885cc2b5afedd18253b160d).

The provenance records changes to three existing source files: pixel-shader emission/policy, host eligibility detection, and shader-cache policy keys. It records ten focused policy tests, 70 offline regression tests (27 GPU/benchmark cases filtered out), one pipeline-blob scoping test, a successful dist build, and verification of 869 unchanged original-source files. These are provenance assertions, not tests rerun for this report. An initially invalid synthetic fixture was corrected before the final passing suite.

Build metadata: Rust 1.98.1, dist profile, `-C target-cpu=native`, no PGO. Executable SHA-256: `FD8DE43E9D902B82C7BEC46EA61104F0E418EFD91419F4568779AF99D0E38041`. This hash identifies the experiment; no executable is included.

The log identifies an AMD Radeon RX 6600, 8,147 MB advertised VRAM, and explicitly confirms the effective NO_LIVE_QUADS policy `all` (line 51). Output was 1664×936, FSR performance mode, sharpening 0.6, a 30 FPS target, streamed texture detail two levels down, and a requested 2,500 MB streaming pool. Environment overrides made frame generation **off**, despite the saved settings containing `2x`; stdout confirms it was off at startup. The observation record says settings were not changed. Other existing workarounds and settings were active, so this is not an isolated A/B comparison of one policy change.

## Exact timing and phase separation

All local times below are **9 December 2026, BRT (UTC−03:00)**. Stderr timestamps are UTC; the UTC equivalent is included for key boundaries. Decimal precision reproduces log timestamps, not independently measured timing accuracy.

| Event | BRT | Evidence |
| --- | --- | --- |
| First process telemetry | 01:03:23.2217121 | First telemetry record; not a process-creation timestamp |
| First timestamped stderr event | 01:03:23.510992 | 04:03:23.510992Z, line 1 |
| Initial pipeline queue completed; title receives input | 01:14:58.389336 | 04:14:58.389336Z, line 679: `made=60621`, `resident_graphics=3` |
| Render-phase pipeline preparation completed | **01:29:18.598638** | **04:29:18.598638Z**, line 1240: 22,571 queued at phase start; `ms=800733` |
| First scene-transition/rendering evidence | 01:29:35.108421–01:29:40.202399 | Lines 1254–1265: 195 then 1,200 draws/frame; loading stall and streaming activation |
| First sustained high-draw gameplay sample | **01:29:50.560035** | Line 1271: 5,868 draws/frame, 11.3 FPS |
| User visual/performance observation | **01:31:12.0745190** | Observation record, explicit −03:00 offset |
| Window closed | 01:36:34.591380 | 04:36:34.591380Z, line 1535 |
| Final event: ending, suspended | **01:36:34.629833** | **04:36:34.629833Z**, line 1537 |

First-to-last stderr duration: **33 min 11.118841 s**. The telemetry span is 01:03:23.2217121–01:36:33.4646299 (33 min 10.2429178 s). Neither is an exact process lifetime.

The initial queue completion is not the final preparation boundary. First stderr to final preparation completion took **25 min 55.087646 s**, including initial compilation and subsequent render-phase preparation. The latter reports **13 min 20.733 s** of holding the title. From final preparation completion to recorded ending was only **7 min 16.031195 s**, including transitions and low-draw intervals. Consequently, this session does **not** support a claim of 15 minutes of stable gameplay.

There is no explicit gameplay-start marker in the observation file. The following exact **sample windows** are conservative proxies for gameplay, selected from sustained scene-level draw counts, not authoritative input or scene-state timestamps:

| Included FPS sample window (BRT, inclusive) | Samples | Log evidence |
| --- | ---: | --- |
| 01:29:50.560035–01:33:37.836374 | 44 | Lines 1271–1421; roughly 1,916–8,455 draws/frame, including pipeline stalls |
| 01:34:24.022830–01:35:44.259173 | 16 | Lines 1452–1503; roughly 6,268–9,785 draws/frame |

The sum of these first-to-last sample spans is **5 min 7.512682 s**; it is not a measured amount of continuous player control. The intervals near 01:33:43–01:34:18 and 01:35:54–01:36:30 show about 76–84 draws/frame and a 30 FPS cap. Their state is not explicitly labeled; they are treated as possible menus/pauses or other low-draw states and excluded. The mixed transition entry at 01:35:49 is also excluded, as are all compilation/loading entries before the selected windows.

## Gameplay FPS and limitations

For the **60 included log FPS entries only**:

| Statistic | FPS |
| --- | ---: |
| Arithmetic mean of logged FPS values | **8.73** |
| Median of logged FPS values | **8.95** |
| Minimum | **0.8** |
| Maximum | **12.0** |
| Entries below 10 FPS | **39 / 60** |

These are statistics of approximately five-second diagnostic entries, not a frame-weighted or duration-weighted benchmark, and the logger's FPS averaging semantics have not been independently validated. They are not 1%/0.1% low measurements. Selection by draw activity cannot prove active gameplay throughout; the first and last entries may straddle a state transition. Stalls remain included rather than being discarded to improve the result.

The 0.8 FPS entry at 01:32:08 coincides with a pipeline creation wait of about 3,434 ms; entries at 01:31:09 and 01:31:14 show 2.9 and 1.8 FPS and concurrent pipeline waits. The log's accumulated blocked-time counter eventually reaches 16,080.059 ms (line 1467); concurrent thread waits may overlap, so this is not 16.08 seconds of unique wall-clock freezing. Most non-stall gameplay entries report approximately 97–100% card busy. These observations suggest multiple performance constraints but do not establish a single bottleneck or quantify the policy's cost.

## Memory pressure and streaming refusals

The title's streaming pool was reduced from **3,977 MB to 2,500 MB** at launch (line 84), with category budgets scaled down. This title-level pool differs from the operating system's GPU residency budget and from host process memory.

Across the selected gameplay sample endpoints, stderr card-memory reports range from **7,318–7,393 MB in use**, against a changing **6,979–7,078 MB budget**, plus **1,000–1,219 MB shared**. These ranges include intervening low-draw entries; they document persistent pressure after scene rendering began, not just the selected gameplay entries. The card count frequently exceeds its reported budget, but that does not by itself prove an out-of-memory crash.

The 52 telemetry records whose timestamps fall inside the two selected gameplay windows report:

| Counter | Observed range |
| --- | --- |
| Process working set | 11,739,639,808–13,250,719,744 bytes (10.93–12.34 GiB) |
| Process private bytes | 21,434,437,632–22,157,201,408 bytes (19.96–20.64 GiB) |
| Available system memory | 8,581–10,361 reported MB |
| System commit | 38,460,702,720–39,369,113,600 bytes (35.82–36.66 GiB) |
| System commit limit | 43,414,593,536–44,495,384,576 bytes (40.43–41.44 GiB) |
| GPU dedicated counter | 6,930,149,376–7,355,895,808 bytes (6.45–6.85 GiB) |
| GPU shared counter | 1,477,279,744–2,092,593,152 bytes (1.38–1.95 GiB) |

Telemetry GPU counters and runtime card-memory counters differ in scope, accounting and sampling time; they should not be added together or treated as identical. Private bytes are committed process memory, not resident RAM.

Seven streaming summaries report the following title-budget refusals. The first covers “since the start”; later records describe the preceding reporting interval as “last 60 s.” Actual timestamp gaps are slightly longer than 60 s.

| BRT report time | Refused attempts | Logged aggregate requested MB | Streaming pool in use / budget (MB) |
| --- | ---: | ---: | --- |
| 01:29:36.118438 | 10,485 | 1,525.4 | 2,499.9 / 2,500.0 |
| 01:30:36.643748 | 4,719,285 | 1,127,882.1 | 2,361.6 / 2,500.0 |
| 01:31:37.407270 | 10,926,412 | 2,173,521.8 | 2,465.0 / 2,500.0 |
| 01:32:38.267373 | 10,765,749 | 4,038,880.2 | 2,499.9 / 2,500.0 |
| 01:33:38.954698 | 35,581,623 | 7,530,912.8 | 2,500.0 / 2,500.0 |
| 01:34:38.998215 | 52,405,378 | 9,122,269.3 | 2,500.0 / 2,500.0 |
| 01:35:39.908976 | 58,880,600 | 11,405,625.7 | 2,484.5 / 2,500.0 |

Sum of reported refusal counts: **173,289,532 attempts**. These counters include **repeated retries**. Neither attempt counts nor aggregate requested MB measure unique assets, unique missing bytes, VRAM capacity required, or bytes transferred. They cover the reporting intervals, including possible pauses; they are not gameplay-filtered counters. All seven summaries report **zero arena-room refusals**. No final partial-interval summary appears before exit.

The runtime explicitly warns that budget refusal may cause lower-detail or missing streamed models/textures. That warning and the selected two-level texture reduction are relevant to the visual report, but this run cannot apportion responsibility among settings, streaming, untranslated shaders and other rendering issues.

## Missing pipelines, visual observations and other errors

Four compute shader hashes fail translation during preparation (lines 156–157, 623, 625): two unsupported divergent 16-bit float wave sums, and two unsupported lane-mask-as-data uses. The latter two also prevent replacement shaders from being used because their binding interface depends on translation (lines 622, 624). Six pipelines are explicitly omitted by the existing AMD breakable-glass prepass workaround (lines 1141–1158). These are six logged omissions, not six observed crash events.

Gameplay summaries commonly report **14 dropped operations per frame without a host pipeline**, occasionally 15 or fewer during transitions/stalls. A dispatch is explicitly dropped at 01:29:35 (line 1260). These numbers are per-frame diagnostic counts, not counts of unique missing pipeline objects. A zero “being made” count does not mean all rendering work succeeded. No evidence maps a particular missing pipeline to the reported sun or texture defects.

At **01:31:12.0745190 BRT**, the user recorded **poor textures, strange solar lighting, and approximately 11 FPS**, with no settings changes. This is a timestamped human observation, not a screenshot-based assessment. No images are included in the session directory reviewed, so visual severity and the precise affected effects cannot be independently assessed here.

Other diagnostics include ignored unknown settings keys, unavailable optional components, a refused background-processing request (`0x887A002D`), a null unordered buffer view, and an audio-output warning at shutdown. The background-processing refusal was logged at initialization and execution continued; it is not a terminal device-removal event. No terminal `DEVICE_HUNG`, `DEVICE_REMOVED`, panic, or ERROR-level event is present in the final stderr log. The shutdown sequence is explicitly window closed → constraining/suspending → ending (suspended), with an intervening no-audio-output warning. An OS exit status or independent crash report was not present in the reviewed session evidence, so the conclusion is limited to the recorded lifecycle.

## Earlier failures and interpretation

The following baseline history was supplied with the analysis request; its original logs and parent-session history were unavailable for verification:

1. Original CPU-native local fork, FG 2×: crashed after shader compilation and approximately 18 seconds of subsequent execution.
2. Second FG 2× run: crashed after approximately 75 seconds.
3. Third run with FG off: crashed after approximately 50 seconds, reported `DEVICE_HUNG`.

Those approximate durations have no available timestamp anchors and must not be pooled with the measured final-session durations or presented as controlled comparative benchmarks. FG off was already reported in an earlier failure, so turning FG off alone cannot explain the final result. The final patched run reached gameplay and its recorded ending followed window closure, but changes in preparation, caches, scene, timing and other active workarounds remain uncontrolled. The evidence supports further investigation of NO_LIVE_QUADS alongside streaming and translation limitations; it does not prove that this policy eliminated the earlier GPU hangs, fixed visual correctness, or achieved sustained playable performance.

## Follow-up visual description

After the session, the tester clarified: sunlight/daylight is too dark; block-shaped areas have a different brightness from surrounding image regions when turning toward a newly viewed area. These are user observations without screenshots or a verified mapping to a shader. Host: Ryzen 5 1600 AF, RX 6600 8 GB, 32 GB RAM; Windows 10 Pro build 19045; AMD driver 32.0.21045.29003. See rx6600-no-live-quads-excerpts.txt for curated log evidence. Full logs and local hashes are retained privately.

