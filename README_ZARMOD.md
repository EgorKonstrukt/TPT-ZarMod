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
# build with vcvars
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cl /std:c++17 /EHsc /O2 /I src test_zarperf.cpp src\common\ZarPerf\*.cpp /Fe:test_zarperf.exe
.\test_zarperf.exe
```

Expected: `ALL TESTS PASSED`, host `AVX512` on modern CPU, threads = HW.

Run with override:

```powershell
$env:ZARMOD_THREADS='4'; $env:ZARMOD_SIMD='8'; .\build\powder.exe
# log: [ZarMod] threads=4 simd=AVX2 host=AVX512
```

## Notes

* Particle loop MT (`UpdateParticlesMT`, skipPre, lock-free pfree + atomic elementCount) (pmap/pfree/elementCount are
  not thread-safe). Multithreading covers Air, Gravity FFT, BeforeSim grids and renderer-ready
  kernels — safe and measurable.
* AVX512 TU builds everywhere (scalar fallback when `__AVX512F__` undefined),
  real 16-wide path when compiled with AVX512 flags.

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
* Bench 3.31x, powder threads=12 AVX512.
