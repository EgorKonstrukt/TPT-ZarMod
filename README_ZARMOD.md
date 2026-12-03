# TPT-ZarMod — Powder Toy Ultimata fork with max performance

Fork of [Bowserinator/TPT-Ultimata-Mod](https://github.com/Bowserinator/TPT-Ultimata-Mod) focused on
multithreading + SIMD with runtime instruction-set selection.

## What is optimized

* **ThreadPool** (`src/common/ZarPerf/ThreadPool.h/.cpp`) — fixed pool, work-stealing queue,
  `ParallelFor(begin, end, fn)` with automatic chunking. Global pool sized to
  `hardware_concurrency` (capped at 64), reconfigurable at runtime.
* **SIMD dispatch** (`SimdDispatch.h/.cpp`) — runtime CPUID detection:
  `Scalar / SSE2 / SSE3 / SSSE3 / SSE4.1 / SSE4.2 / AVX / AVX2 / AVX512 / NEON`,
  `Auto` resolves to host best. MSVC (`__cpuid` + `XCR0`) and GCC/Clang (`cpuid.h` + `xgetbv`)
  paths, ARM NEON via compile-time detection.
* **SIMD kernels** (`SimdKernels*.cpp`) — vectorized float-array ops used by sim:
  `Fill / Copy / Scale / AddScaled / Add / Clamp / PressureUpdate / VelocityUpdate`.
  Real intrinsics: SSE2 (`_mm_`), AVX (`_mm256_`), AVX2 (unrolled 2x), AVX512 (`_mm512_`),
  NEON (`vld1q/vst1q`). Each ISA in its own TU so it can be built with
  `-mavx / -mavx2 / -mavx512f` or `/arch:AVX / AVX2 / AVX512`. Scalar fallback always available.
  Dispatcher in `SimdKernels.cpp` selects by `GetActiveSimd()`.
* **Air** (`src/simulation/Air.cpp`) — `update_air` / `update_airh` row-parallel via
  `ParallelFor`. Edge scaling, pressure-from-velocity, velocity-from-pressure and main
  advection (reads `vx/vy/pv`, writes `ovx/ovy/opv`) are data-parallel. Final copies use
  `Kernels::CopyFloat` (SIMD `memcpy`).
* **Gravity FFT** (`src/simulation/Gravity.cpp`) — convolution loop
  (`th_gravmapbigt * ptgrav`) parallelized. All temporaries made thread-local.
* **Renderer** (`src/graphics/Renderer.cpp`) — `render_parts` split into
  `render_parts_range(s,e)` (thread-private locals, benign `vid`/`graphicscache` races,
  atomic `foundElements`) + dispatch (pre grid once, then parallel ranges, threshold 4096);
  `draw_air` / `draw_grav_zones` row-parallel (distinct 4x4 blocks, no overlap).
* **BeforeSim** (`src/simulation/Simulation.cpp`) — time-dilation tick and
  `emap` / `bmap_blockair` recompute parallelized over rows.
* **Particles MT** (`Simulation::UpdateParticlesMT`) — pre once (moving solids, density,
  stress, circuits), then index-range split across workers (`skipPre=true`).
  `create_part` / `kill_part` / `create_gain_photon` protected by `allocMutex` (freelist,
  vehicles); `pmap` / `photons` / `vx/vy` / temps are benign races (aligned floats/ints).
  `GameController::Update` uses MT when threads>1, else single. Threshold 4096 parts.
* **Low-level** — `FastRng.h` thread-local xorshift32 (no shared `RNG` cache line);
  heat path uses `ZarPerf::Chance` + skips 8 neighbor writes when `pt==temp` (1.6M writes saved
  for uniform DUST); `_mm_prefetch`/`__builtin_prefetch` of `parts[i+8]` in main loop;
  `Particle` padded 56→64B (`alignas(64)`) to kill MT false sharing; `/arch:AVX2`
  (`-mavx2 -mfma`) globally via `zar_avx2` option for auto-vectorization (needs 2013+ CPU).
* **Startup** (`src/PowderToySDL.cpp`) — `ZarPerf::InitPerf()` from env:
  `ZARMOD_THREADS` (1..64, 0=auto) and `ZARMOD_SIMD` (0=Auto … 10=NEON).
  Prints `[ZarMod] threads=N simd=NAME host=NAME`.
* **UI** (`src/gui/options/*`) — Options → “ZarMod Performance”:
  `SIMD Instruction Set` dropdown (Auto/Scalar/SSE2/…/AVX512/NEON) and
  `Worker Threads` dropdown (Auto/1/2/4/6/8/12/16/32). Persisted via
  `Client` prefs `Perf.SimdLevel` / `Perf.ThreadCount`, applied live to
  `ZarPerf::SetSimdLevel` / `SetGlobalThreadCount`.

## Build (Windows MSVC, tested)

```powershell
$env:VSLANG='1033'; $env:PYTHONUTF8='1'; chcp 65001 | Out-Null
pip install meson ninja
meson setup build --buildtype=release -Dx86_sse=auto
meson compile -C build
.\build\powder.exe
```

`VSLANG=1033` forces English `cl` output (meson 1.12 fails on Russian locale).

## Self-test (headless, no SDL)

```powershell
# build with vcvars; the AVX512 TU gets real /arch:AVX512 codegen so the
# self-test also proves the AVX512 kernels execute correctly (it asserts
# ZarPerf::Avx512CodegenActive() and checks every SIMD level bit-exactly).
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cd /d A:\DEV\TPT-ZarMod\build
cl /nologo /std:c++17 /EHsc /O2 /c ..\src\common\ZarPerf\SimdKernels_AVX512.cpp /Fo:avx512kern.obj /arch:AVX512
cl /nologo /std:c++17 /EHsc /O2 /DZAR_REQUIRE_AVX512_CODEGEN /I src ..\test_zarperf.cpp ..\src\common\ZarPerf\ThreadPool.cpp ..\src\common\ZarPerf\SimdDispatch.cpp ..\src\common\ZarPerf\SimdKernels.cpp ..\src\common\ZarPerf\SimdKernels_AVX.cpp ..\src\common\ZarPerf\SimdKernels_AVX2.cpp ..\src\common\ZarPerf\SimdKernels_NEON.cpp ..\src\common\ZarPerf\PerfConfig.cpp avx512kern.obj /Fe:test_zarperf.exe
.\test_zarperf.exe
```

Expected: `ALL TESTS PASSED`, host `AVX512` on modern CPU, threads = HW.
MT bench typically prints `SPEEDUP: 7-9x` on an idle 12-thread box
(heat-stencil workload, 200k cells); the in-test gate is >2x so the suite
stays green on loaded machines too.

Run with override:

```powershell
$env:ZARMOD_THREADS='4'; $env:ZARMOD_SIMD='8'; .\build\powder.exe
# log: [ZarMod] threads=4 simd=AVX2 host=AVX512
```

## PGO (profile-guided optimization, `-Dzar_pgo`)

Meson upstream `b_pgo` is unusable with MSVC here: it injects `/link /GENPROFILE`
into `cl` compile lines (`LINK : fatal error D8003`), so ZarMod carries its own
switch instead. PGD/PGC files live next to the link in `build/`.

```powershell
$env:PYTHONUTF8='1'; $env:VSLANG='1033'; chcp 65001 | Out-Null
cmd /c '"<VS>\VC\Auxiliary\Build\vcvars64.bat" >NUL && cd /d A:\DEV\TPT-ZarMod && meson setup --reconfigure build -Dzar_pgo=generate && meson compile -C build'
# profile: tick the PGO workload so every hot path is sampled.
# IMPORTANT: run under vcvars (needs pgort140.dll) and exit CLEANLY —
# killing the process discards the .pgc data. ZARMOD_QUIT_AFTER makes the
# instrumented binary exit by itself after N engine ticks.
cmd /c '"<VS>\VC\Auxiliary\Build\vcvars64.bat" >NUL && cd /d A:\DEV\TPT-ZarMod\build && set ZARMOD_QUIT_AFTER=6000 && powder.exe open ..\pgo_workload.cps'
# check build\*.pgc exists, then:
cmd /c '"<VS>\VC\Auxiliary\Build\vcvars64.bat" >NUL && cd /d A:\DEV\TPT-ZarMod && meson setup --reconfigure build -Dzar_pgo=use && meson compile -C build'
```

`pgo_workload.cps` (repo root, generated by `pgo_workload.py`) packs ~30k
particles into one save: a falling DUST pile (UpdateParticles + heat + render),
a WATR pool, burning FIRE (life-dec/kill paths), a live METL/SPRK/BTRY grid with
PSCN/NSCN stubs (SPRK conduction table + FloodINST + lock-free freelist churn),
an INST block with a SPRK seed, and ELEC dots (photon map + ELEC update).
File layout mirrors `GameSave::serialiseOPS` (12-byte header + bzip2 BSON).

Measured on this machine (12 threads, AVX512 host): instrumented run of
6000 engine ticks over the workload produced a 4.9 MB `.pgc`; the use-link
consumed it as `2851 of 27831 (10.24%) profiled functions compiled for speed,
27831 of 27831 (100%) optimized using profile data`.

Notes:

* Keep `b_pgo=off` — the two switches are mutually exclusive.
* The profile run must execute the *instrumented* binary from the generate step;
  run it from `build/` so `pgo-powder.pgd`/`.pgc` land next to the link.
* PGO link uses `/LTCG:PGINSTRUMENT` / `/LTCG:PGOPTIMIZE` + plain `/OPT:REF`
  `/OPT:ICF`; the regular `/LTCG` is dropped while PGO is on (duplicate LTCG
  variants make the linker warn/fail). Small build tools (toarray, makeico)
  keep plain `/LTCG` so their `/GL` objects still link.

## Notes

* Particle loop MT (`UpdateParticlesMT`, skipPre, lock-free pfree + atomic elementCount) (pmap/pfree/elementCount are
  not thread-safe). Multithreading covers Air, Gravity FFT, BeforeSim grids and renderer-ready
  kernels — safe and measurable.
* `RecalcFreeParticles` is parallel: per-chunk thread-local accumulators
  (`lastUsed`, particle count, free-slot lists), lock-free `free_particle_index`
  pushes during the scan, then a serial merge that drains the freelist stack
  down to the pre-scan head and chains drained kills + per-chunk empties +
  the never-scanned tail. Freelist order is irrelevant for correctness.
  Threshold 4096 particles, serial path below it.
* SPRK conduction (`Element_SPRK_update`) uses a compile-time O(1) table
  (`src/simulation/SPRKConduct.h`): the activation switch with side effects
  stays inline; the sender+receiver switch pair is replaced by a lookup
  (`No`/`Yes`/`Dynamic`), with a tiny dynamic fallback for temp/pv/tmp-gated
  pairs (NTCT/PTCT vs NSCN, QRTZ temp/pv, NBLE tmp). JUNC positional rule is
  pre-filtered inline with the original expression.
* AVX512 TU builds everywhere (scalar fallback when `__AVX512F__` undefined),
  real 16-wide path when compiled with AVX512 flags
  (`ZarPerf::Avx512CodegenActive()` reports ground truth per binary).
  `-Dzar_avx512=true` turns on `/arch:AVX512` (MSVC, x86-64 only) or
  `-mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma` (GCC) for the whole build.
  Default is off for portability (needs 2017+ CPU); self-test asserts real
  codegen when built with `/arch:AVX512` (verified `zmm` via dumpbin).

## Electricity (SPRK/ELEC/WIRE/PSCN/NSCN)

* Lock-free pfree Treiber stack (atomic CAS) + atomic elementCount relaxed, vehicles under lock only.
* ELEC/SPRK use thread-local FastRng.
* flood_prop bitmap thread-local reused (no malloc per spark).
* CIRCUITS::update_all_circuits parallel over circuits, deletion serial.

## Computer FPS (713+ @52k)

* Parallel threshold 512 (grids single, no overhead at 700+ FPS).
* Air active-skip: scalar early-exit on max(|vx|,|vy|,|pv|,|fvx|,|fvy|) and max(|hv-ambient|) — skips 3x3 kernel+advection when settled.
* Air coupling: skip redundant vx/vy writes (avoids MT cache bouncing on 14k air grid for static WIRE/METL).
* Recalc/render prefetch parts[i+8].
* Renderer range + draw_air/zones row-parallel.
* Bench 8-9x MT speedup on the heat-stencil micro-benchmark (200k cells,
  12 threads; 2-3x under heavy desktop load — the assert threshold stays at
  2x so loaded machines don't flake), powder threads=12 AVX512.
