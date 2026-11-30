
# CEPARCO Integrating Project
## Performance Study of Register-Width for K-Means Clustering: Scalar C versus XMM and YMM SIMD Implementations
**1st Term AY 2026–2027 | S01 Group 2**

**Members:**
- Daniel Jedrick C. Dabuit
- Ethan Daniel B. Magbatoc
- Jose Bryan L. Perez
- Tara Ysabel P. Uy

---

# Milestone #3: Final Project Report (Week 13)
**GitHub Repository:** [View Source Code](https://github.com/tartar121/CEPARCO-IntegratingProject)

**Final Demo Video:** [Watch Final Presentation Video](https://drive.google.com/file/d/14V9AvoTsooTbESM8W65f6amCKICqMVuZ/view?usp=sharing)

## 0. Abstract

This study evaluates how x86-64 SIMD register width impacts the performance of Lloyd's K-Means clustering on a single CPU core. Using a fixed structure-of-arrays (`X[]`, `Y[]`) single-precision (`float32`) layout, identical synthetic Gaussian datasets, and deterministic empty-cluster handling, we compare a strict scalar C baseline (`assign_c`) against 128-bit XMM (`assign_xmm`, 4 floats/instruction) and 256-bit YMM (`assign_ymm`, 8 floats/instruction) NASM assembly kernels, as well as MSVC auto-vectorized C (`assign_autovec`, `/arch:AVX2`).

Across 20 `(N, K)` configurations spanning `N ∈ [2^10, 2^24]` and `K ∈ {4, 8, 16, 32}` in `Release | x64`, all implementations achieved bit-exact label equivalence with scalar C (0 mismatches).

YMM achieved a **4.19x geometric mean whole-run speedup (6.80x assignment-only)**, while XMM achieved **2.90x (3.71x assignment-only)**.

Compiler auto-vectorization at AVX2 width reached 72%-86% of YMM performance on cache-resident grids (`N ≤ 65,536`) but degraded to 23%-53% at `N ≥ 2^20` due to K repeated passes over DRAM.

Finally, Policy B empty-cluster relocation reduced empty-cluster events from 120 to 15 and reduced final inertia by 0.47%, with approximately 0.52-0.89 ms SIMD runtime overhead.

---

## 1. Milestone #3 Deliverable Checklist

- [x] **YMM assignment kernel (`ymm.asm`) completed and verified** 0 label mismatches against Scalar C across all unit, boundary, and sweep tests.
- [x] **Auto-vectorized C build (`AutoVectorized | x64`, `/arch:AVX2`) compared against hand-written kernels** verified via `/FAcs` listing `kmeans.cod`: 256-bit YMM instructions emitted, zero `vfmadd` instructions.
- [x] **Boundary sizes tested**. `N ∈ {7, 1003, 1005}` verified with real return-code aggregation; `Boundary Size Tests: PASS`.
- [x] **Full benchmarks across all N and K under controlled protocol** `Release | x64` primary, `Debug | x64` secondary, 3 repeats per cell exported to `results/`.
- [x] **Empty-cluster results measured** event counts, Policy B extra runtime cost, and effect on `double` inertia.
- [x] **GitHub repository updated** with source code, parallel algorithm discussion, sequential vs. parallel comparisons, and reverse-chronological README.
- [ ] **Optional extensions omitted** vectorized centroid update, CUDA port, and conference paper.

---

## 2. Parallel Design & Protocol Clarifications

### 2.1 Register-Width Parallelism & Kernel Design

"Parallel execution" in this study refers strictly to **single-core SIMD data-level parallelism**, with the thread pinned to one CPU core using `SetThreadAffinityMask` to isolate register width without multi-threading variance.

1. **Structure-of-Arrays Layout & Squared Distance:** Coordinates are stored in separate 32-byte aligned `float` arrays (`X[]` and `Y[]`) and compared using squared Euclidean distance:

   `d² = (x - cx)² + (y - cy)²`

   The implementation avoids `sqrtf` and uses separate multiply and add instructions (no FMA) so floating-point rounding matches scalar C.

2. **Scalar C Baseline (`assign_c`):** Compiled in `Release | x64` with `-DSCALAR_BUILD` and `#pragma loop(no_vector)` to disable auto-vectorization.

3. **128-bit XMM Kernel (`assign_xmm` in `xmm.asm`):** Broadcasts each centroid `(cx, cy)` across 4 lanes (`xmm0-xmm15`), tracks winning cluster indices in integer registers (`vpaddd`), updates minimum squared distances branch-free using `vcmpps` and `vblendvps`, and processes `N mod 4` remainder elements in `assign_tail_c`.

4. **256-bit YMM Kernel (`assign_ymm` in `ymm.asm`):** Uses the identical centroid-broadcast algorithm widened to 8 lanes (`ymm0-ymm15`), tracking cluster indices in float registers and converting via `vcvttps2dq`, with `N mod 8` remainder elements handled by `assign_tail_c`.

5. **Compiler Auto-Vectorized C (`assign_autovec`):** Uses a centroid-outer loop structure compiled under `AutoVectorized | x64` (`/O2 /arch:AVX2`).

### 2.2 Required Execution & Measurement Clarifications

- **Fixed-Iteration Execution:** In timing mode (`FIXED_ITERS > 0`), convergence checking is disabled (`TOL = 0.0f`) so every version executes the exact same iteration count and floating-point work. In correctness mode (`FIXED_ITERS == 0`), the loop terminates when maximum centroid movement drops below `TOL` or reaches `MAX_ITER`. For the N × K sweep, iterations scale from 100 (small grids) down to 5 (for `N ≥ 2^20, K = 32`), and timed runs scale from 30 down to 5. Exact counts are recorded per row in `results/`.

- **Timing Boundaries:** All timings use `QueryPerformanceCounter` after touching allocated arrays to avoid page faults. Whole-run timing measures the complete fixed-iteration K-Means loop (assignment + centroid accumulation/division + empty-cluster handling), excluding data generation, heap allocation, and final inertia calculation. Assignment-only timing isolates repeated direct calls to `AssignFn` over fixed centroids. Each sweep cell executes 3 independent repeats and reports the median across repeats (`sweep_<build>_<timestamp>.csv`) alongside raw trial rows (`_runs.csv`).

- **Empty-Cluster Relocation Semantics (Policy A vs. Policy B):**
  - **Policy A:** An empty cluster (`count == 0`) retains its previous coordinates.
  - **Policy B:** An empty cluster is relocated to the data point with the largest squared distance (`min_d2`) computed during the assignment pass immediately preceding the update (ties broken by lowest point index). The relocated point retains its old cluster label until the next assignment step, and the relocation shift counts toward convergence movement.

- **Final Inertia Calculation:** After the K-Means loop completes, one extra untimed assignment pass runs on the final centroids, and all squared distances (`min_d2[i]`) are summed in `double` precision.

### 2.3 Build Attribution & Assembly Verification

- **`Release | x64`:** Primary benchmark supplying Scalar C, XMM, and YMM rows (`SCALAR_BUILD` defined; `/arch:AVX2` omitted).
  - Source: `results/sweep_Release_20261130_231349.csv`

- **`AutoVectorized | x64`:** Supplies the AUTOVEC (AVX2) row benchmarked against Release Scalar C. Inspection of the `/FAcs` compiler listing (`kmeans.cod`) confirmed 256-bit YMM instructions (`vsubps`, `vmulps`, `vaddps`, `vcmpps`) in `assign_autovec` and zero `vfmadd` instructions anywhere in the assignment functions.
  - Source: `results/sweep_AutoVectorized-AVX2_20261130_232739.csv`
  - Because this configuration omits `SCALAR_BUILD`, its internal C baseline runs slower than Release Scalar C. Its internal C/XMM/YMM speedups are therefore excluded.

- **`Debug | x64`:** Secondary unoptimized (`/Od`) comparison illustrating baseline inflation.
  - Source: `results/sweep_Debug_20261130_233820.csv`

---

## 3. Experimental Setup & Verification

### 3.1 Test Platform

- **CPU:** Intel Core i5-13420H (13th Gen, pinned to 1 core during benchmarks)
- **RAM:** 16.0 GB (32-byte aligned allocations via `_aligned_malloc`)
- **OS & Toolchain:** Windows 11, Visual Studio 2022/2026, NASM (`C:\nasm\nasm.exe`)

### Screenshots

Hardware Specifications

![Test Machine](screenshots/testmachine.png)

Unit & Boundary Tests (from `consolerun_emptycluster.txt`)

![Tests & Boundaries](screenshots/boundarysize1.png)
![Tests & Boundaries2](screenshots/boundarysize2.png)
![Tests & Boundaries3](screenshots/boundarysize3.png)

Timing & Bandwidth (from `consolerun_emptycluster.txt`)

![Timing & Bandwidth](screenshots/timing_memory.png)

Empty-Cluster Experiment (from `consolerun_emptycluster.txt`)

![Empty Cluster](screenshots/emptycluster.png)

Sweep (Release) Console Output

![Sweep Release1](screenshots/sweep_release1.png)
![Sweep Release2](screenshots/sweep_release2.png)
![Sweep Release3](screenshots/sweep_release3.png)

Sweep (Debug) Console Output

![Sweep Release1](screenshots/sweep_debug1.png)
![Sweep Release2](screenshots/sweep_debug2.png)

Sweep (AutoVectorized) Console Output

![Sweep Release1](screenshots/sweep_autovec1.png)
![Sweep Release2](screenshots/sweep_autovec2.png)

*Note: Console timings vary slightly between runs. All tables below quote the saved logs and median CSVs in `results/`.*

### 3.2 Correctness & Boundary Verification

All **6 unit tests** pass:

1. Test 1: Hand-worked example, convergence.
2. Test 2: Duplicate points and empty clusters.
3. Test 3: Fixed iterations.
4. Test 4: Policy B relocation.
5. Test 5: Five-point example, Policy A.
6. Test 5: Five-point example, Policy B.

Boundary Size Tests at odd lengths `N ∈ {7, 1003, 1005}` also passed, verifying scalar tail handling with 0 label mismatches against C.

Across all 20 `(N, K)` cells in all three sweeps, every version recorded **0 label mismatches (`valid = 1`)**.

**Test Output:**

```text
--------------- TESTS
Test 1 (hand-worked example, converges): PASS
Test 2 (duplicate points / empty clusters): PASS
Test 3 (fixed iterations): PASS
Test 4 (Policy B relocation): PASS
Test 5 (five-point example, Policy A): PASS
Test 5 (five-point example, Policy B): PASS
----------------------------------------------
Boundary Size Tests (N = 7, 1003, 1005): PASS
(0 label mismatches across XMM, YMM, AUTOVEC)
```


---

## 4. Benchmark Results

### 4.1 Primary Sweep: Release | x64 & AUTOVEC (AVX2) vs. Scalar C

**Median of 3 Repeats**

Sources:
- `results/sweep_Release_20261130_231349.csv`
- `results/sweep_AutoVectorized-AVX2_20261130_232739.csv`

| N (Power of 2 / Actual) | K | Iters | Runs | Scalar C Whole (ms) | XMM Whole (ms) | YMM Whole (ms) | Whole XMM | Whole YMM | Whole AUTOVEC (AVX2) | Assign XMM | Assign YMM | Assign AUTOVEC (AVX2) | AUTOVEC / YMM Whole |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2¹⁰ (1,024) | 4 | 100 | 30 | 0.497 | 0.191 | 0.150 | **2.63x** | **3.35x** | 2.53x | 4.45x | 8.39x | 5.90x | 85.0% |
| 2¹⁰ (1,024) | 8 | 100 | 30 | 0.713 | 0.284 | 0.195 | **2.52x** | **3.67x** | 2.72x | 3.67x | 7.03x | 4.78x | 81.2% |
| 2¹⁰ (1,024) | 16 | 100 | 30 | 1.179 | 0.461 | 0.295 | **2.49x** | **3.86x** | 2.91x | 2.96x | 5.66x | 3.78x | 79.3% |
| 2¹⁰ (1,024) | 32 | 100 | 30 | 2.118 | 0.864 | 0.504 | **2.42x** | **4.17x** | 3.06x | 2.53x | 4.97x | 3.41x | 74.8% |
| 2¹³ (8,192) | 4 | 100 | 30 | 4.510 | 1.540 | 1.299 | **2.97x** | **3.52x** | 2.84x | 4.32x | 8.22x | 4.76x | 86.1% |
| 2¹³ (8,192) | 8 | 100 | 30 | 6.517 | 2.238 | 1.594 | **2.86x** | **3.98x** | 3.01x | 3.88x | 7.37x | 4.51x | 78.5% |
| 2¹³ (8,192) | 16 | 100 | 30 | 10.187 | 3.735 | 2.397 | **2.73x** | **4.25x** | 3.04x | 3.19x | 6.10x | 3.89x | 75.5% |
| 2¹³ (8,192) | 32 | 100 | 30 | 22.419 | 7.078 | 4.124 | **3.22x** | **5.45x** | 3.92x | 3.43x | 6.65x | 4.39x | 72.2% |
| 2¹⁶ (65,536) | 4 | 100 | 30 | 37.354 | 12.404 | 10.009 | **3.01x** | **3.74x** | 2.86x | 4.52x | 8.60x | 4.84x | 85.5% |
| 2¹⁶ (65,536) | 8 | 100 | 30 | 55.234 | 17.979 | 12.954 | **3.06x** | **4.31x** | 3.12x | 3.87x | 7.43x | 4.42x | 78.8% |
| 2¹⁶ (65,536) | 16 | 100 | 20 | 88.740 | 30.404 | 19.506 | **2.91x** | **4.55x** | 3.26x | 3.53x | 6.74x | 4.31x | 74.6% |
| 2¹⁶ (65,536) | 32 | 64 | 16 | 120.381 | 36.777 | 21.202 | **3.29x** | **5.67x** | 4.04x | 3.65x | 7.06x | 4.65x | 72.1% |
| 2²⁰ (1,048,576) | 4 | 32 | 16 | 196.138 | 65.556 | 55.743 | **2.98x** | **3.49x** | 1.71x | 4.42x | 6.52x | 1.67x | 52.8% |
| 2²⁰ (1,048,576) | 8 | 16 | 16 | 144.140 | 47.828 | 34.467 | **3.04x** | **4.22x** | 1.54x | 3.95x | 7.02x | 1.51x | 40.2% |
| 2²⁰ (1,048,576) | 16 | 8 | 16 | 115.919 | 39.900 | 25.550 | **2.92x** | **4.50x** | 1.41x | 3.67x | 6.91x | 1.47x | 32.8% |
| 2²⁰ (1,048,576) | 32 | 5 | 12 | 150.886 | 46.117 | 27.114 | **3.28x** | **5.54x** | 1.54x | 3.71x | 7.05x | 1.59x | 28.4% |
| 2²⁴ (16,777,216) | 4 | 5 | 6 | 475.007 | 171.209 | 155.445 | **2.77x** | **3.06x** | 1.40x | 4.14x | 5.20x | 1.27x | 50.6% |
| 2²⁴ (16,777,216) | 8 | 5 | 5 | 716.498 | 242.782 | 184.917 | **2.95x** | **3.87x** | 1.25x | 3.93x | 6.59x | 1.20x | 34.6% |
| 2²⁴ (16,777,216) | 16 | 5 | 5 | 1,170.225 | 404.413 | 265.139 | **2.88x** | **4.41x** | 1.11x | 3.43x | 6.70x | 1.13x | 26.4% |
| 2²⁴ (16,777,216) | 32 | 5 | 5 | 2,448.441 | 744.226 | 443.643 | **3.29x** | **5.50x** | 1.24x | 3.62x | 6.96x | 1.20x | 22.9% |
| **Geometric Mean (20 Cells)** | - | - | - | - | - | - | **2.90x** | **4.19x** | **2.24x** | **3.71x** | **6.80x** | **2.77x** | - |

### 4.2 Empty-Cluster Experiment (N = 65,536, K = 16)

Source: `results/consolerun_emptycluster.txt`

The experiment duplicates point 0 across indices `0..K-1` to force `K-1 = 15` initial empty clusters.

| Metric / Implementation | Policy A (Retain Empty) | Policy B (Relocate to Farthest) | Difference / Impact |
|---|---:|---:|---|
| **Empty-Cluster Events (100 iters)** | 120 | **15** | **-87.5%** (15 initial empties resolved in iter 1) |
| **Final Inertia (`double`)** | 16,155,769.50 | **16,079,186.21** | **-0.47%** (lower clustering distortion) |
| **Convergence (100 iters)** | Not converged | Not converged | Identical across C, XMM, YMM, AUTOVEC |
| **XMM Fixed-20-Iter Time (ms)** | 6.13 | 6.75 | **+0.62 ms** relocation overhead |
| **YMM Fixed-20-Iter Time (ms)** | 4.21 | 4.73 | **+0.52 ms** relocation overhead |
| **AUTOVEC Fixed-20-Iter Time (ms)** | 4.53 | 5.42 | **+0.89 ms** relocation overhead |
| **Scalar C Fixed-20-Iter Time (ms)** | 15.88 | 19.94 | **+4.06 ms** (inflated by branch predictability under Policy A) |

### 4.3 Secondary Sweep: Debug | x64 (`/Od` Unoptimized Baseline)

Source: `results/sweep_Debug_20261130_233820.csv`

**Geometric Mean Speedups (Debug | x64):**

- Whole-run XMM: **5.77x**
- Whole-run YMM: **7.15x**
- Assignment-only XMM: **13.54x**
- Assignment-only YMM: **25.13x**
- AUTOVEC: **0.79x** (unvectorized under `/Od`)

**Takeaway:** Because `xmm.asm` and `ymm.asm` execute identical machine code in Debug and Release while `/Od` leaves C unoptimized with heavy memory traffic, Debug inflates SIMD speedups. `Release | x64` is the primary baseline.

---


## 5. Discussion, Limitations & AHA Moments

### 5.1 Performance Analysis

- **Super-Linear Assignment Speedups (>4x XMM, >8x YMM):** At `N = 65,536, K = 4`, assignment-only speedup reaches **4.52x (XMM)** and **8.60x (YMM)**. Because scalar C relies on conditional minimum-tracking branches and executes fewer than one element per cycle, the nominal 4x/8x register-width ceiling is generous.

- **Amdahl's Law Cap from Sequential Centroid Update:** YMM achieves a **6.80x** geometric mean speedup in assignment-only timing versus **4.19x** in whole-run timing because centroid accumulation (`ClusterSums`) and division remain scalar C across all builds. Consequently, whole-run speedup rises with K (from **3.06x at K = 4** to **5.50x at K = 32** for `N = 2^24`) as the parallel `O(NK)` assignment step dominates runtime.

- **Cache Locality vs. Memory-Pass Collapse in Auto-Vectorization:** On cache-resident grids (`N ≤ 65,536`), `assign_autovec` (AVX2) reaches **72%–86%** of YMM whole-run speed. Once data spills out of L2/L3 cache (`N ≥ 2^20`), AUTOVEC drops to **23%–53%** of YMM because its centroid-outer loop streams `X`, `Y`, `min_d2`, and `labels` from DRAM K times per iteration, whereas XMM and YMM load each point once and broadcast centroids in registers.

### 5.2 AHA Moments

1. **Unvectorized Stages Bound End-to-End Speedup:** Even an 8.6x faster assignment kernel yields approximately 3.7x whole-run gain at small K until the `O(NK)` distance workload outweighs the scalar centroid update.

2. **Traversal Order Governs Large-N Scaling:** Compiler auto-vectorization matched YMM closely inside L2/L3 cache but became DRAM bandwidth-bound at `N ≥ 2^20` due to K repeated memory passes.

3. **A Flawed Baseline Misleads:** Measuring `AutoVectorized | x64` against its own internal C baseline initially inflated XMM/YMM speedups because that configuration omitted `SCALAR_BUILD`. Cross-referencing against `Release | x64` Scalar C isolated compiler auto-vectorization performance.

4. **Tests Must Be Able to Fail:** `boundary_tests()` originally ignored the return values of `xmm_vs_c_check`, `ymm_vs_c_check`, and `autovec_vs_c_check` and printed `PASS` unconditionally. Aggregating return flags ensured genuine verification.

### 5.3 Limitations & What Is Not Working

1. **Scalar Centroid Update:** Centroid accumulation and division remain sequential C in all builds, limiting whole-run speedup at small K.

2. **Single-Core Execution:** Parallelism is restricted to single-core SIMD register width (`xmm`/`ymm`); multi-threading was out of scope.

3. **Reduced Iterations at N = 2^24:** Large-grid sweeps used 5 iterations and 5 repeats to keep runtime tractable, increasing the relative share of per-run loop overhead.

4. **Single-Case Empty-Cluster Dataset:** The empty-cluster benchmark tests one synthetic duplicate-centroid configuration (`N = 65,536, K = 16`) and infers Policy B cost from whole-loop time difference rather than an isolated inner timer.

5. **Boundary Test K Coverage:** Odd-size boundary tests (`N = 7, 1003, 1005`) exercised `K = 4` under Policy A rather than sweeping `K ∈ {1, 3, 32}`.

6. **Optional Stretch Goals Omitted:** Vectorized centroid update, CUDA GPU port, and conference paper were left unimplemented to prioritize CPU SIMD benchmarking.

---

## 6. Conclusion

Hand-written 128-bit XMM and 256-bit YMM assembly assignment kernels preserved bit-exact label equivalence with scalar C across all unit tests, odd boundary sizes, and 20 `(N, K)` configurations while delivering **2.90x (XMM)** and **4.19x (YMM)** geometric mean whole-run speedups (**3.71x and 6.80x assignment-only**).

YMM outperformed XMM in every tested configuration, and point-outer register tiling prevented the DRAM bandwidth bottleneck seen in compiler auto-vectorization at `N ≥ 2^20`.

Policy B relocation cut empty-cluster events from 120 to 15 and lowered final inertia by 0.47%, with approximately 0.52-0.89 ms SIMD overhead.

---

## 7. AI Usage Declaration and Acknowledgements
In accordance with course policy, all AI assistance used during development, debugging, and reporting is declared below.

- **Kernels:** `xmm.asm` and `ymm.asm` were written entirely by **Daniel Jedrick C. Dabuit** without AI-generated kernel code. They are adapted from our earlier CEPARCO SIMD project ([`xmm.asm`](https://github.com/ethanndaniel/CEPARCO-SIMD/blob/master/FinalProject/xmm.asm), [`ymm.asm`](https://github.com/ethanndaniel/CEPARCO-SIMD/blob/master/FinalProject/ymm.asm)): the NASM layout, Win64 calling convention, and register handling carry over from that project, while the K-means assignment logic (squared distance, compare-and-blend minimum, label and smallest-distance stores, and leftover handling) was written specifically for this project.
- **Who wrote what:**
  - **Ethan Daniel B. Magbatoc:** Project setup, input validation, array allocation, Gaussian data generation, initial scalar C K-means implementation with core pinning, initial compiler auto-vectorized C implementation (`assign_autovec`) and build configuration, and initial boundary size test harness (`N = 7, 1003, 1005`).
  - **Jose Bryan L. Perez:** Policy B (empty-cluster relocation) in `kmeans.c`.
  - **Daniel Jedrick C. Dabuit:** Hand-written XMM and YMM assembly kernels (`xmm.asm`, `ymm.asm`) and their C wrappers (`assign_xmm`, `assign_ymm`).
  - **Tara Ysabel P. Uy:** Double-precision centroid update with `ClusterSums`, K-means loop with function-pointer assignment step, `double` inertia calculation, known-answer unit tests, `xorshift32` PRNG, timing harness, memory-bandwidth copy test, boundary test return-code fixes, automated multi-repeat N x K CSV sweep integration, and empty-cluster experiment runs.
- **Prior work:** The centroid-oriented design (comparing a vector of points against one centroid at a time) follows Al Hasib et al. [7]. Lloyd [1], Hamerly [6], and Nielsen and Nock [9] are cited in the project proposal.
- **AI tools used:**
  - **Claude (Anthropic):** Used by Tara for code review, debugging explanations, and non-kernel harness code (specifically the `boundary_tests()` return-value aggregation and the `run_sweep()` automated multi-repeat N x K benchmark and CSV export driver). Earlier used by Jose for suggestions on implementing Policy B and by Daniel for guidance and bug checking while writing the XMM and YMM kernels.
  - **ChatGPT (OpenAI):** Used by Ethan for suggestions and implementation assistance with the Box-Muller transform and Gaussian blob generator, and in Milestone #3 for guidance in configuring the `AutoVectorized | x64` (`/arch:AVX2`) build. Used by Tara in earlier milestones for reviewing project status, discussing benchmark results, and documentation suggestions.
- **AI assistance and verification:** AI tools served strictly as supplementary resources for guidance, code review, non-kernel test/benchmark harness utilities, and documentation. Group members authored all assembly kernels (`xmm.asm`, `ymm.asm`) and remained responsible for implementing, integrating, executing, and verifying all builds, assembly listings, and saved experiment logs.

---

# Milestone #2: Project Update (Week 10)

**Demo Video:** [Watch here](https://drive.google.com/file/d/1_cX4iw7ey9juJdPuwinqxErgC44phIvX/view?usp=sharing)

> **Status:** All six Milestone #2 deliverables are complete. The scalar C baseline, empty-cluster Policies A and B (verified on both forced-empty test datasets), memory-bandwidth copy test, and both the XMM (128-bit) and YMM (256-bit) assignment kernels are implemented, verified with 0 label mismatches against scalar C, and timed on the validation dataset (`N = 1024`, `K = 4`). The auto-vectorized C build, boundary sizes, and full `N` and `K` sweep remain for Week 13. This update follows the revised proposal below (`CEPARCO_Group2_ProjectProposalRevised.pdf`).

## Where We Are

| Component | Status | Notes |
| :--- | :-: | :--- |
| Data generator | Done | Own xorshift32 + Box-Muller, so one `SEED` gives the same data with any compiler |
| Timing harness | Done | `QueryPerformanceCounter`, 1 warm-up + 30 runs: mean, median, standard deviation, minimum; fixed-iteration mode |
| Memory-bandwidth copy test | Done | Single-thread 256 MB copy (`29.06 GB/s` best, `26.23 GB/s` mean on test machine) |
| Scalar C baseline | Done | Vectorizer off with `#pragma loop(no_vector)`; Release listing checked: scalar instructions only, no FMA |
| Policies A and B | Done | Both in C; verified on both forced-empty datasets: Test 2 & 4 (duplicate points) and Test 5 (Nielsen & Nock [9] 5-point example) |
| XMM kernel (128-bit) | Working | 0 label mismatches and `0` centroid difference vs scalar C at `N = 1024`; boundary sizes TODO |
| YMM kernel (256-bit) | Working | 0 label mismatches and `0` centroid difference vs scalar C at `N = 1024`; `vzeroupper` added; boundary sizes TODO |
| Auto-vectorized C build | TODO | Separate build with `/arch:AVX2`, plus FMA check on the disassembly (Week 13) |
| XMM / YMM timing and speedups | Preliminary | Whole-run and assignment-only preliminary timings recorded at `N = 1024`, `K = 4`; full sweep TODO |
| Full `N` and `K` sweep | TODO | Week 13 (`N = 2^16, 2^20, 2^24`, `K = 4, 8, 16, 32`, and boundary sizes `N = 7, 1003, 1005`) |

## Results So Far (Based on the Video)

### Test Machine (Preliminary Week 10 Run)

| Item | Value |
| :--- | :--- |
| Device | Huawei MateBook D 16 (`LAPTOP-TARA`) |
| CPU | 13th Gen Intel Core i5-13420H (2.10 GHz base, up to 4.60 GHz boost; 8 cores / 12 threads; AVX2 supported) |
| Cache | 12 MB Intel Smart Cache (L3) |
| RAM | 16.0 GB LPDDR4X (4267 MT/s) |
| OS | Windows 11 Home Single Language (Version 26H2, 64-bit) |
| IDE / Compiler | Visual Studio 2022 (MSVC v143), x64 Release (`/O2`) |
| Assembler | NASM (`nasm -f win64`) |

![Test machine](screenshots/testmachine.png)

### Preliminary Week 10 Output (N = 1024, K = 4)
Release x64, `N = 1024`, `K = 4`, `SEED = 67`, Policy A (`FIXED_ITERS = 100` for timing):

```text
-------------------------------------------------
TESTS
Test 1 (hand-worked example, converges): PASS
Test 2 (duplicate points / empty clusters): PASS
Test 3 (fixed iterations): PASS
Test 4 (Policy B relocation): PASS
Test 5 (five-point example, Policy A): PASS
Test 5 (five-point example, Policy B): PASS
-------------------------------------------------

XMM K-Means vs C
Iterations: C = 2, XMM = 2
Label mismatches vs C: 0 of 1024 (match 100.0000%)
Max centroid difference: 0
Inertia: C = 199666.0206, XMM = 199666.0206
XMM validity: PASS

YMM K-Means vs C
Iterations: C = 2, YMM = 2
Label mismatches vs C: 0 of 1024 (match 100.0000%)
Max centroid difference: 0
Inertia: C = 199666.0206, YMM = 199666.0206
YMM validity: PASS

7. Timing: C vs XMM vs YMM (N = 1024, K = 4, 30 runs)

Whole run (assignment + update), 100 iterations
Version     Mean ms  Median ms  StdDev ms     Min ms   Speedup
C             0.508      0.485      0.066      0.457     1.00x
XMM           0.237      0.189      0.164      0.181     2.15x
YMM           0.150      0.147      0.008      0.142     3.38x

Assignment step only (one call)
Version     Mean ms     Min ms   Speedup  Efficiency
C            0.0049     0.0032     1.00x        100%
XMM          0.0009     0.0008     5.70x        143%
YMM          0.0005     0.0004     9.74x        122%

8. Memory Bandwidth (copy, 256 MB, 10 runs)
Best: 29.75 GB/s
Mean: 22.55 GB/s
```

> **Note:** `N = 1024` (`2^10`) is our small validation size, so these timings are preliminary. Whole-run speedup (`2.08x` XMM, `3.28x` YMM) is lower than assignment-only speedup (`4.71x` XMM, `10.82x` YMM) due to Amdahl's law, because the centroid update step remains sequential. Full benchmarks across `N = 2^16, 2^20, 2^24` and `K = 4, 8, 16, 32` will be measured in Week 13 under the controlled protocol in the proposal below.

## Implementation Notes (current code)

- **One shared loop.** The assignment step is passed to `kmeans()` as a function pointer (`assign_c`, `assign_xmm`, `assign_ymm`, one signature). The centroid update, convergence check, and empty-cluster handling are shared C code, so only the assignment step differs between versions.
- **Two modes.** `FIXED_ITERS > 0` is timing mode: exactly `FIXED_ITERS` iterations, no convergence check (`TOL = 0`). `FIXED_ITERS == 0` is correctness mode: stops when the largest centroid movement is `<= TOL` or at `MAX_ITER`. `FIXED_ITERS = 100` is our own choice for timing runs (the proposal does not fix a number); every version uses the same value, and it may be lowered for the largest sizes, in which case the value is reported with the results.
- **Double-precision sums.** Per-cluster sums are accumulated in `double`, in buffers allocated once (`ClusterSums`), so the sums stay accurate for large `N`.
- **Reproducible data.** The dataset comes from our own xorshift32 generator plus Box-Muller (not `rand()`), so one `SEED` gives the same points with any compiler. Currently `SEED = 67`.
- **Policy B rules as implemented.** An empty cluster has a count of 0 after the update step. Empty clusters, in ascending index order, each take the farthest not-yet-used point using the smallest squared distances stored by the assignment step that just ran; ties go to the lowest point index. Only the centroid moves (labels, sums, and counts are unchanged), and the jump counts toward the convergence movement.
- **Final inertia.** Computed outside the timed region by one extra assignment pass with the final centroids, then summing the stored smallest squared distances in `double`.
- **Leftover points.** The kernels process full blocks of 4 (XMM) or 8 (YMM) points and call the scalar C function `assign_tail_c` for the remaining `N % 4` or `N % 8` points. The YMM kernel executes `vzeroupper` before that call and before returning, to avoid AVX / SSE transition penalties.
- **Timed region (current).** `benchmark_kmeans()` times the whole `kmeans()` loop (`FIXED_ITERS = 100`, `TOL = 0`), while `benchmark_assign()` isolates only the assignment kernel (`assign_c`, `assign_xmm`, `assign_ymm`). Data generation, centroid resets, the inertia pass, and printing are outside the timer.
- **Input.** The dataset is generated internally from `SEED`; reading points from a file is not implemented yet.

## How to Compile

### Visual Studio (Windows, x64)

1. Open `FinalProject.sln` in Visual Studio 2022 (platform toolset **v143**).
2. Choose **x64**, then **Release** (primary, used for all timings) or **Debug** (secondary).
3. NASM assembles `xmm.asm` and `ymm.asm` through a custom build step (`nasm -f win64`) that is set for both Debug|x64 and Release|x64. The project expects NASM at `C:\nasm\nasm.exe`; change the path in the Custom Build Tool settings if it is installed elsewhere.
4. Build and run.

The scalar baseline uses `#pragma loop(no_vector)`, which is MSVC-specific, so the project is built with Visual Studio. A GCC command-line build has not been set up or tested.

**Requirements:** NASM, Visual Studio 2022 (MSVC v143), Windows x64, and a CPU that supports SSE and AVX2.

## How to Run

Build in **Release | x64** and run (`Ctrl+F5` in Visual Studio, or `x64\Release\FinalProject.exe`).

The program currently:
1. Runs the known-answer unit tests (hand-worked example, duplicate-point empty clusters, fixed iterations, Policy B relocation, and the Nielsen & Nock 5-point example under Policies A and B)
2. Validates the inputs and allocates 32-byte aligned `X[]` and `Y[]` arrays
3. Generates the Gaussian-blob dataset from `SEED` and initializes centroids to the first `K` points
4. Pins the thread to CPU Core 0
5. Runs sequential scalar C K-means to convergence and prints iterations, convergence, empty-cluster events, inertia, and final centroids
6. Runs the XMM and YMM versions on the same data and checks them against scalar C (label match, largest centroid difference, inertia, PASS/FAIL)
7. Times C, XMM, and YMM in fixed-iteration mode (1 warm-up + 30 runs) for both the whole run and the assignment step alone
8. Measures single-thread memory-copy bandwidth (256 MB, 10 runs)

_TODO for Week 13: sweep over the planned `N` and `K`, boundary sizes (`N = 7, 1003, 1005`), and the auto-vectorized C (`/arch:AVX2`) build._

## Week 10 Checklist

**Mid-project (Week 10) target**
- [x] Data generator and timing code completed, including fixed-iteration mode, aligned memory, thread pinning, and the timing harness (warm-up, 30 runs, mean / median / standard deviation / minimum).
- [x] Sequential scalar C K-means completed with compiler vectorization disabled and verified on a small hand-worked example.
- [x] Empty-cluster Policies A and B implemented in C and verified on both forced-empty test datasets (duplicate-point dataset and Nielsen & Nock 5-point example [9]).
- [x] Memory-bandwidth copy test completed.
- [x] XMM assignment kernel working and producing the same labels as the C version (checked at `N = 1024`).
- [x] YMM kernel implemented and verified against scalar C (`N = 1024`).
- [x] Preliminary C versus XMM (and YMM) timing results recorded.

_**TODO for Week 13:** sweep over the planned `N` and `K`, boundary sizes (`N = 7, 1003, 1005`), and the auto-vectorized C (`/arch:AVX2`) build._

## Program Output Screenshot

![PO1](screenshots/programoutput1.png)
![PO2](screenshots/programoutput2.png)
![PO3](screenshots/programoutput3.png)

## Project Files

| File | Description |
| :--- | :--- |
| `FinalProject.sln`, `FinalProject/` | Visual Studio solution and project |
| `FinalProject/main.c` | Known-answer tests, input validation, data generation, timing harness, bandwidth test, driver |
| `FinalProject/kmeans.c`, `kmeans.h` | Scalar C k-means, update step, empty-cluster Policies A and B, inertia, XMM / YMM wrappers and checks |
| `FinalProject/xmm.asm`, `ymm.asm` | NASM assignment kernels (128-bit and 256-bit) |
| `Project Proposal Files/` | Original proposal, revised proposal, and proposal slides (PDF) |
| `README.md` | This file |

## AI Usage Declaration and Acknowledgements

- **Kernels:** `xmm.asm` and `ymm.asm` were written by Daniel Jedrick Dabuit. They are adapted from the kernels of our earlier CEPARCO SIMD project ([xmm.asm](https://github.com/ethanndaniel/CEPARCO-SIMD/blob/master/FinalProject/xmm.asm), [ymm.asm](https://github.com/ethanndaniel/CEPARCO-SIMD/blob/master/FinalProject/ymm.asm)): the NASM layout, Win64 calling convention, and register handling come from that project, and the k-means assignment logic (distance, compare-and-blend minimum, label and smallest-distance stores, leftover handling) was written for this project.
- **Who wrote what:**
  - Ethan Daniel B. Magbatoc: project setup, input validation, array allocation, Gaussian data generation, and the first scalar C k-means with core pinning.
  - Jose Bryan L. Perez: Policy B (empty-cluster relocation) in `kmeans.c`.
  - Daniel Jedrick C. Dabuit: the XMM and YMM kernels and their C wrappers (`assign_xmm`, `assign_ymm`).
  - Tara Ysabel P. Uy: the double-precision centroid update with `ClusterSums`, the k-means loop with the function-pointer assignment step, inertia, the known-answer tests, the xorshift32 PRNG, the timing harness, the bandwidth test, the build and signature fixes.
- **Prior work:** the centroid-oriented design (compare a group of points with one centroid at a time) follows Al Hasib et al. [7]. Lloyd [1], Hamerly [6], and Nielsen and Nock [9] are cited in the proposal below.
- **AI tools used:**
  - Claude (Anthropic) was used by Tara (code review and suggestions for the timing harness, the xorshift32 PRNG, and the memory-bandwidth test), by Jose (suggestions on implementing Policy B), and by Daniel (guidance and bug checking while writing the XMM and YMM kernels).
  - ChatGPT was used by Ethan (suggestions and implementation help for the Box-Muller transform and the Gaussian blob generator) and by Tara (review of the project status and suggestions for the group questions).

---
> Note: The proposal below is preserved as originally submitted.
> Its TODOs and unchecked milestones reflect the project status
> at proposal time and are superseded by the Final Report above.

# Project Proposal (Revised)

_This is the revised proposal that was submitted to our professor (`CEPARCO_Group2_ProjectProposalRevised.pdf`)._

## Project Proposal Video Pitch
- ~~**(old) Video pitch (5-8 min):** [Watch here](https://drive.google.com/file/d/17PanjDcpvq3jb04gxR7asMjCW3-3cH5n/view?usp=sharing)~~
- **(new/revised) Video pitch:** [Watch here](https://)
---

## Abstract
This project investigates how SIMD register-width optimization techniques affect the performance of K-means clustering on an x86-64 CPU. It compares four implementations: scalar C as the baseline, compiler auto-vectorized C, an SSE XMM-register kernel (128-bit, four single-precision values per instruction), and an AVX2 YMM-register kernel (256-bit, eight values per instruction).

All versions use identical datasets, initial centroids, parameters, and empty-cluster handling rules to ensure a controlled comparison. Experiments vary the number of data points (`N`), the number of clusters (`K`), and the implementation to investigate how workload size and computational demand affect performance. The results will show the benefits and limitations of wider SIMD registers and loop optimizations for K-means clustering on the CPU.

---

## Introduction

K-means clustering sorts a set of points into `K` groups. Each group has a center called a **centroid**, and every point belongs to the group of its nearest centroid. The algorithm repeats two steps until the centroids stop moving:

1. **Assignment:** give every point the label of its nearest centroid.
2. **Update:** move each centroid to the average position of the points with its label.

The assignment step needs the distance from every point to every centroid (`N x K` distances per iteration). Each point's distance calculation is independent of the others, which makes it a good fit for **SIMD** (Single Instruction, Multiple Data), where one instruction works on several numbers at once.

The distance used is the squared Euclidean distance between a point `(x, y)` and a centroid `(cx, cy)`:

```text
d2 = (x - cx)^2 + (y - cy)^2
```

The square root is skipped because it never changes which centroid is the nearest. The project uses Lloyd's algorithm without algorithmic distance-pruning methods, so all versions perform the same `N x K` distance comparisons per iteration.

---

## Task

Implement k-means clustering on 2D points in four versions and compare them:

| # | Version | File | Points per step |
|---|---|---|---:|
| 1 | Sequential scalar C (baseline; compiler vectorization disabled with `#pragma loop(no_vector)`) | `kmeans.c` (`assign_c`) | 1 |
| 2 | Compiler auto-vectorized C (AVX2 build) | C built with `/arch:AVX2` (TODO) | Compiler-dependent |
| 3 | x86-64 SIMD using XMM registers (128-bit, AVX/VEX encoding) | `xmm.asm` (`xmm_assign_kernel`, called through `assign_xmm`) | 4 |
| 4 | x86-64 SIMD using YMM registers (256-bit, AVX2) | `ymm.asm` (`ymm_assign_kernel`, called through `assign_ymm`) | 8 |

The goal is to find out how register width and compiler vectorization affect run time, and how the speedup depends on the number of points (`N`) and clusters (`K`). The scalar C implementation is the baseline; the auto-vectorized C build provides a comparison against compiler-generated SIMD code.

Optional, only if time allows after the CUDA lecture: a CUDA (SIMT) version of the same step.

---

## Requirements

### C Program

The C program is responsible for:
- Collecting the inputs (or generating the dataset)
- Allocating memory
- Choosing the initial centroids
- Running the scalar C baseline and the auto-vectorized C version
- Calling the x86-64 assembly kernels
- Implementing centroid updates, convergence checks, and empty-cluster handling
- Checking correctness and timing each stage
- Printing outputs and benchmark statistics
  
### x86-64 Assembly Kernels

The assembly kernels are responsible for the **assignment step**:
- Loading several points into a register
- Computing the squared distance to each centroid
- Keeping the smallest distance and its centroid number
- Storing the labels and each point's smallest squared distance
- Leftover points (`N` not a multiple of 4 or 8) are finished by a scalar C function (`assign_tail_c`) that the kernels call

### SIMD Requirement
- Packed SIMD registers: XMM (128-bit) and YMM (256-bit)
- Packed SIMD floating-point instructions (`vsubps`, `vmulps`, `vaddps`, `vcmpltps`, `vblendvps`)
- Instruction details are checked against the Intel Intrinsics Guide [4] and the Intel Software Developer's Manual [5]

### Processes in the Project

| Process | Language | Parallelized? |
| :--- | :--- | :-: |
| Data generation and input checking | C | No |
| Initial centroid selection | C | No |
| **Assignment step** (distance + nearest centroid) | C / ASM | **Yes** |
| Cluster counting (members per cluster) | C | No; performed as part of the update workflow |
| Centroid recomputation (divide sums by counts) | C | No |
| Convergence check | C | No |
| Empty-cluster detection and relocation | C | No; sequential and separately counted/timed |
| Timing and accuracy checking | C | No |

---

## Input Format

The first line has the number of points (`N`) and the number of clusters (`K`). The next `N` lines each have the `x` and `y` of one point.

```text
N, K
x, y
x, y
...
```

For benchmarking, the program generates synthetic Gaussian blobs using a fixed seed (`SEED`) so every implementation receives identical data. The initial centroids are the first `K` points in the array.

**Input rules:**
- `X[]` and `Y[]` must have the same length.
- `N >= K >= 1`.
- Every coordinate must be a finite numerical value.
- The same seed, data, starting centroids, and parameters must be used for all implementations.
  
**Internal inputs:**

| Name | Meaning |
| :--- | :--- |
| `X[]`, `Y[]` | float32 coordinates, stored in **two separate arrays** so a register can load several x values (or y values) in one go |
| `MAX_ITER` | Most iterations allowed |
| `TOL` | Convergence threshold on centroid movement |
| `SEED` | Fixed random seed so every version receives identical data and initial centroids |
| `EMPTY_POLICY` | Empty-cluster handling: Policy A (keep the previous centroid) or Policy B (relocate) |
| `FIXED_ITERS` | Number of iterations in timing mode; timing mode uses `TOL = 0` so every version performs the same work |

For correctness tests, the algorithm can run until convergence or `MAX_ITER`. For timing tests, use a fixed iteration count with `TOL = 0` so differences in convergence do not change the amount of work.

**Planned benchmark sizes:** `N = 2^16`, `2^20`, and `2^24`, with `K = 4, 8, 16, 32`. Add smaller sizes down to `N = 2^10` to exercise lower cache levels, and boundary sizes `N = 7, 1003, 1005` with representative `K` values to test leftover-point handling.

### Example Input

```text
6, 2
1.0, 1.0
1.5, 2.0
1.2, 0.8
8.0, 8.0
9.0, 9.5
8.5, 9.0
```

---

## Output Format

The program outputs:
- The label of every point, the number of members in each cluster, and the final centroids.
- Execution time per stage for each implementation: initial centroid selection, assignment with member counting, centroid recomputation, and full runtime.
- Similarity score against scalar C, the largest centroid difference, and inertia.
- Number of empty-cluster events and the extra time by Policy B.
- Benchmark statistics, speedup, efficiency, points processed per second, and measured memory bandwidth.


### Example Output

```text
Labels: 0 0 0 1 1 1
Cluster 0: 3 points, centroid (1.23, 1.27)
Cluster 1: 3 points, centroid (8.50, 8.83)
Similarity Score: 100%
Inertia: 2.62
```

_(This example was worked out by hand and will be used as the first test case.)_

---

## Runtime Assessment

The run is timed in four parts:

| Part | What it covers | Where it runs |
| :--- | :--- | :--- |
| Initial centroid assessment | Picking the starting centroids | C |
| Clustering and member count | The assignment step, then counting the members of each cluster | ASM kernel (assignment) |
| Centroid recomputation | Summing the points of each cluster and dividing to get the new centroids | C (ASM if time permits) |
| Full runtime and accuracy check | Whole run, plus comparing the results with the C version | C |

---

## Correctness Check

The C version is the answer key. The XMM and YMM results are compared against it:

- **Similarity Score** is the percentage of points that got the same label as in the C version. It should be **100%**.
- **Centroid difference** is the largest difference between any centroid and the C centroid. Small differences are allowed (relative `1e-4`), because adding numbers in a different order can change the last digits.
- **Inertia** is the sum of the squared distances of all points to their centroids. It is reported for each version.
- **Empty-cluster checks:** all implementations must apply the same policy and produce matching labels, counts, and centroids for the forced empty-cluster tests.

Labels should match exactly because every version computes the distance in the same order, uses separate multiply and add instructions (no FMA), and sends ties to the lower centroid number.

**Empty-cluster handling**

A cluster is empty when no point is assigned to it, making its mean undefined. Two policies are planned:

- **Policy A (default, keep):** leave the empty cluster's centroid at its previous position and count the event.
- **Policy B (relocate):** move an empty centroid to the point with the largest squared distance from its assigned centroid; ties go to the lowest point index. If multiple clusters are empty, use the next farthest points in order.

The assignment kernel stores each point's smallest squared distance, so Policy B can scan those distances without doing extra distance calculations. Empty-cluster detection checks the cluster member counts after each update. The scan runs only when an empty cluster exists.

Two datasets will force empty-cluster cases: (1) the five-point example described by Nielsen and Nock [9], using `N = 5`, `K = 3`, and initial centroids `(0.03, 0.92)`, `(0.66, 0.79)`, and `(0.6, 0.85)`; and (2) a duplicate-point case with `N = 8`, the first three points identical, and `K = 3`, so clusters 1 and 2 are empty because ties go to centroid 0.


**Result**

---

## Performance Results

Each size is run **30 times** (after one warm-up run) and the average execution time is recorded, for both **Debug** and **Release**. Only the clustering is timed. Timing uses `QueryPerformanceCounter`.

**Controlled benchmark settings** (one factor changes at a time):

- **Identical work:** same data, seed, starting centroids, and parameters. Timing mode uses `FIXED_ITERS` with `TOL = 0`; convergence runs are used only for correctness.
- **Timed region:** only the clustering is timed, per iteration and in total, excluding data loading and setup. The assignment kernel is also timed on its own. No input/output inside the timer.
- **Memory:** 32-byte aligned arrays, touched once before timing so page faults are not measured.
- **Repetitions:** one warm-up run, then 30 timed runs. Report the mean, median, standard deviation, and minimum.
- **System:** one thread pinned to one core; laptop plugged in, high-performance power plan, background applications closed. The Turbo Boost state is recorded and, if the system allows, fixed. CPU model, cache sizes, compiler version, and flags are recorded.
- **Build:** Release (`/O2`) is primary and Debug is secondary. Scalar C is built with the vectorizer disabled (`#pragma loop(no_vector)`). A second C build lets the compiler auto-vectorize (`/arch:AVX2`). The disassembly is checked to confirm that no fused multiply-add is emitted and that the expected vector width is used.
- **Sweeps:** `N = 2^16, 2^20, 2^24` and `K = 4, 8, 16, 32`, with smaller `N` down to `2^10` so the data also fit in the lower cache levels, plus boundary sizes `N = 7, 1003, 1005`.
- **Memory ceiling:** a single-thread copy test measures practical memory bandwidth, so measured throughput can be compared with it to tell memory-limited runs from compute-limited ones.
- **Validity:** a run counts only if its labels match the C version exactly. Mismatches are reported, never averaged in.

### Release, whole run

| **N** | **K** | **Scalar C Avg Time** | **Auto-vectorized C Avg Time** | **XMM Avg Time** | **YMM Avg Time** | **Speedup Auto-C** | **Speedup XMM** | **Speedup YMM** |
|---|---:|---|---|---|---|---|---|---|
| 2^16 | 8 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 2^20 | 8 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 2^24 | 8 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### Release, assignment step only

| **N** | **K** | **Scalar C Avg Time** | **Auto-vectorized C Avg Time** | **XMM Avg Time** | **YMM Avg Time** | **Speedup Auto-C** | **Speedup XMM** | **Speedup YMM** |
|---|---:|---|---|---|---|---|---|---|
| 2^20 | 8 | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### Geometric Mean of Speedup

The **geometric mean** is a fair way to average speedups across different sizes.

| **Metric** | **Auto-vectorized C** | **XMM** | **YMM** |
|---|---|---|---|
| Assignment step geometric mean speedup | TODO | TODO | TODO |
| Whole run geometric mean speedup | TODO | TODO | TODO |
| Assignment step efficiency | N/A | TODO | TODO |
| Whole run efficiency | N/A | TODO | TODO |

_TODO: repeat the tables for Debug._

---

## Performance Analysis

_TODO. Questions to answer once the results are in:_
- Which version is fastest, and why?
- Is the assignment step **memory-bound or compute-bound**? (Memory-bound means the CPU waits for data from RAM, compute-bound means it is busy doing math. For large `N`, memory speed may become the limit and XMM and YMM may end up close together.)
- Why isn't the speedup the ideal 4x (XMM) and 8x (YMM)? (Memory speed, the leftover loop, the sequential parts, cache effects.)
- How does the speedup change with `K`? A bigger `K` means more math per point, so the SIMD advantage should grow.
- How much of the total time is the assignment step, and what does that say about the best possible total speedup (Amdahl's law)?
- Debug vs Release.

---

## Parallelization Plan

1. **Data layout:** keep the data in separate `X[]` and `Y[]` arrays so one load fills a register with neighboring values.
2. **Remove the square root:** compare squared distances only.
3. **Broadcast:** for each centroid, copy `cx` and `cy` into every slot of a register.
4. **Distance:** compute `dx = X - cx`, `dy = Y - cy`, then `d2 = dx*dx + dy*dy` for all points in the register at once, using separate multiply and add instructions (no fused multiply-add).
5. **Branch-free minimum:** keep the smallest `d2` so far and the centroid index that produced it, using a compare and blend instead of a conditional jump. Ties go to the lowest centroid index. Store each point's minimum squared distance for inertia and empty-cluster relocation.
6. **Centroid loop:** iterate over the `K` centroids sequentially, then store the labels for the group of points.
7. **Leftover points:** when `N` is not a multiple of 4 (XMM) or 8 (YMM), finish the remaining points with a scalar loop. For `N = 1003`, YMM processes 125 groups of 8 (1000 points), then handles the final 3 points in the scalar loop.
8. **Width variants:** XMM processes 4 points per step and YMM processes 8, using the same kernel design with a different register width, loop stride, and leftover size.
9. **Compare implementations:** build scalar C with compiler vectorization disabled, a separate auto-vectorized C version, and the hand-written XMM and YMM kernels.

**Why the update step is harder.** Many points add into the same cluster total, so they are not independent. One possible optimization is to process one cluster at a time: compare labels against that cluster's number, mask out other points, and sum the rest. This requires `K` passes and may only be worthwhile for small `K`; centroid accumulation is a secondary target if time permits.

**Empty-cluster policies.** Policy A keeps the previous centroid when a cluster is empty. Policy B relocates empty centroids to the farthest points from their assigned centroids, selecting points deterministically and using the lowest index to break ties. The same policy must be used for every implementation in a given comparison.

---

## Related Works

- **Lloyd's algorithm** is the standard K-means formulation [1] and is the algorithm implemented in this project.
- **Algorithmic accelerations:** Hamerly [6] uses distance bounds and the triangle inequality to skip distance calculations while preserving Lloyd's answer. scikit-learn [8] uses Lloyd's algorithm by default and also offers an Elkan variant, which reduces distance calculations at the cost of an additional `n_samples x n_clusters` array. This project retains full Lloyd's algorithm so every version computes the same `N x K` distances; only the cost of each distance calculation changes with the implementation.
- **SIMD implementations:** Al Hasib et al. [7] present a vectorized K-means algorithm using block data layout, an in-register argmin, SIMD compression, and OpenMP. Their study evaluates 128-bit SSE and 512-bit AVX-512, reporting a 4.5x improvement for their compressed SSE version on Haswell with one thread. It also reports that compiler auto-vectorization can remain below ideal speedups. The paper does not show its 256-bit AVX2 results, making direct measurement of XMM and YMM widths a useful focus for this project.
- **GPU implementations:** FAISS [2] and NVIDIA cuVS [3] provide GPU-based similarity search and clustering. A CUDA (SIMT) version is optional because this project targets CPU SIMD registers.
- **How ours differs:** this project does not claim a new K-means algorithm. Its contribution is a controlled measurement of register width for exact Lloyd's K-means using float32 data and a single thread. It compares scalar C, compiler auto-vectorized C, hand-written 128-bit XMM, and hand-written 256-bit YMM implementations with the same data layout and empty-cluster policy. It investigates where speedup comes from and what limits it, including memory bandwidth and sequential stages.

---

## Milestones

| Milestone | Week | What we hand in |
| :--- | :-: | :--- |
| #1 Project proposal | 6 | Proposal document and 5-8 minute video pitch, in this public repo |
| #2 Mid-project update demo | 10 | See the list below |
| #3 Complete submission and demo | 13 | Source code, discussion of the parallel algorithms, sequential vs parallel timing, optional paper |

**Final (Week 13) target**
- [ ] YMM assignment kernel completed and verified.
- [ ] Auto-vectorized C build compared against the hand-written kernels.
- [ ] Boundary sizes tested.
- [ ] Full benchmarks across planned `N` and `K` under the controlled protocol, with Release primary and Debug secondary.
- [ ] Empty-cluster results documented: event counts, cost of Policy B, and effect on inertia.
- [ ] Optional vectorized centroid update and optional CUDA version.
- [ ] GitHub repository with source code, discussion of the parallel algorithms, and sequential-versus-parallel execution-time comparison.
- [ ] Optional conference paper.

---

## References

1. S. P. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, vol. 28, no. 2, pp. 129-137, 1982. [PDF](https://www.stat.cmu.edu/~rnugent/PCMI2016/papers/LloydKMeans.pdf)
2. J. Johnson, M. Douze, and H. Jégou, "Billion-scale similarity search with GPUs," *IEEE Trans. Big Data*, vol. 7, no. 3, pp. 535-547, 2021. [arXiv](https://arxiv.org/abs/1702.08734)
3. NVIDIA cuVS, "K-Means" clustering guide. [Link](https://docs.nvidia.com/cuvs/user-guide/api-guides/clustering-guide/k-means)
4. Intel, *Intel Intrinsics Guide*. [Link](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
5. Intel, *Intel 64 and IA-32 Architectures Software Developer's Manual*. [Link](https://www.intel.com/content/www/us/en/content-details/825743/intel-64-and-ia-32-architectures-software-developer-s-manual-combined-volumes-1-2a-2b-2c-2d-3a-3b-3c-3d-and-4.html)
6. G. Hamerly, "Making k-means even faster," *Proc. 2010 SIAM International Conference on Data Mining (SDM)*, pp. 130-140, 2010. [PDF](https://cs.baylor.edu/~hamerly/papers/sdm_2010.pdf)
7. A. Al Hasib, J. M. Cebrian, and L. Natvig, "A vectorized k-means algorithm for compressed datasets: design and experimental analysis," *J. Supercomputing*, vol. 74, pp. 2705-2728, 2018. [DOI](https://doi.org/10.1007/s11227-018-2310-0)
8. scikit-learn developers, "sklearn.cluster.KMeans" documentation. [Link](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
9. F. Nielsen and R. Nock, "Further heuristics for k-means: The merge-and-split heuristic and the (k,l)-means," arXiv:1406.6314, 2014. [PDF](https://arxiv.org/pdf/1406.6314)

---

## Submitted By

- [Daniel Jedrick C. Dabuit](https://github.com/danueli)
- [Ethan Daniel B. Magbatoc](https://github.com/ethanndaniel)
- [Jose Bryan L. Perez](https://github.com/JoseBryanPerez)
- [Tara Ysabel P. Uy](https://github.com/tartar121)
