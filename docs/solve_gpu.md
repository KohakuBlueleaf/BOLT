# The solve on an NVIDIA GPU

This file describes the CUDA port of the solve scope and the configuration that gives the
fastest first frame. All switches are environment variables read at start-up. Every new path
defaults off, so a build without these variables runs the existing code.

## What is timed

`scope_replay` times one solve scope between `SCOPE_BEGIN` and `SCOPE_END`:

1. **Channels**: the cells' operators `B` and `H` on the device.
2. **Kept relation**: the transport `G` between cell entries, built on the device.
3. **Loop**: the iterative solve of the field.
4. **Correction**: the accepted-or-rejected correction trials.

Everything the scope needs from outside it is the same as on the CPU. Before `SCOPE_BEGIN`
only kernels and modules are loaded, and immutable re-encodings of the scene (descriptors
that do not depend on the lamp or on any result of the scope) are prepared. The scope pays
for their upload. Nothing is cached between frames.

The reference measurement is Workshop at 480 × 270, cold first frame, standard solve, on one
NVIDIA L4 (CUDA 13.0, `sm_89`).

## Building

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBOLT_LOAD_TABLES=ON -DBOLT_WITH_CUDA_SOLVE=ON -DBOLT_WITH_CUDA_ASSEMBLY=ON \
  -DBOLT_WITH_CUDA_READ=ON -DBOLT_WITH_CUDA_KEPT=ON -DBOLT_KEPT4_BOUNDS=ON \
  -DBOLT_WITH_CUDA_ANSWER=ON
cmake --build build --target scope_replay_fp32 -j
```

## Running

```bash
# set the configuration below first
build/scope_replay.fp32 workshop 480 270 standard 1 -
```

The program prints `SCOPE_MS` with the channels, kept, loop and correction times and the scope
total, and `SCOPE_END` with the round counts.

## Quality gate

Every change was accepted only if the picture passed against the one-thread CPU picture with
all switches off: at least 90% identical 8-bit pixels and a PSNR of at least 35 dB. The
configuration below gives 94.89% identical pixels and 65.69 dB (largest 8-bit difference 2).
Speed was judged by off/on/off runs of the same binary in one job.

## Result

| Measurement | Scope | Kept relation |
|---|---:|---:|
| First recorded step of the port | 1,050.9 ms | 1,008.2 ms |
| Final configuration, unprofiled | **243.2 ms** | **215.4 ms** |

The final run spent 6.9 ms in channels, 15.4 ms in the loop and 5.4 ms in the correction.

## Optimisations in the final configuration

Each row is one adopted change. The times are off / on / off from the measurement that
accepted it, so they come from different binaries and are not additive.

### Kept relation: traversal

| Switch | Change | Measured effect |
|---|---|---|
| `BOLT_KEPT_SWEEP=1` with `_KINDS`, `_GRAPH`, `_WARP`, `_FRONTIER`, `BOLT_KEPT_LOCATE_GRID=1` | Batched sweep: both passes' beams in one device queue. Each round crosses all beams, sorts them by (cell, face) and answer kind, runs one kernel per kind on a contiguous range, then compacts. The round loop stays on the device in a CUDA graph. | Replaces the per-line recursive wave, in which 3 to 4 lanes of a warp were busy |
| `BOLT_KEPT_ROULETTE=1` | Russian roulette with a weight threshold of 2⁻¹⁰ and an age rule | Kept 1,008.2 → 804.8 ms |
| (always on) | Masked cells are handled as an answer kind, so every visit gets the same checks and roulette | Picture 95.47% → 96.53% |
| `BOLT_KEPT_SWEEP_DEVICE_SHARES=1` | Shares computed on the device; the conditional device graph and frontier cleanup | Scope 282.0 / 269.3 / 277.3 ms |
| `BOLT_KEPT_PACKED_ROUTE=1` | Route candidate records packed before the scope, which halves dependent candidate loads | Enter + route 69.5 / 65.8 / 71.1 ms |
| `BOLT_KEPT_ENTER_INTERIOR=1` | Scalar Enter stops at the first polygon with a strictly positive margin; full tie handling otherwise | Traversal −5.1 ms; scope 275.9 / 265.7 / 267.4 ms |

### Kept relation: scene data and roots

| Switch | Change | Measured effect |
|---|---|---|
| `BOLT_KEPT_SCENE=1` | One 174 MB upload, kernels loaded before the scope, immutable descriptors prepared before it, roots generated on the device | Scope 872.3 / 479.2 / 844.8 ms |
| (always on) | Surface laws through the unified program interface as a flat table, with lobes merged; the back end never reads material data | Kept 427.9 → 385.2 ms |
| `BOLT_DEPOSIT_WIRE=1 BOLT_KEPT_T1=1` | Deposit producer split from the roots, with an independent public root | First Enter 100 → 48 ms; scope 357.4 / 315.1 / 358.6 ms |

### Kept relation: building and publishing `G`

| Switch | Change | Measured effect |
|---|---|---|
| `BOLT_KEPT_SWEEP_T3=1` | A list of exceptions replaces the host scan of all 369,345 origins | Scope 429.2 / 384.7 / 438.6 ms |
| `BOLT_KEPT_SWEEP_DEVICE_T3=1` | Delivery and ledger on the device; target rows published early | Scope 305.0 / 287.4 / 300.3 ms |
| `BOLT_KEPT_T3_PATCH_DEVICE=1` (`BOLT_KEPT_T3_PINNED=0`) | Patch assembly on the device | Scope 336.8 / 270.2 / 291.6 ms |
| `BOLT_KEPT_T3_LATE_PATCH=1` | The base target is published first and the CPU patch is applied as a late sparse delta | Final target ready 241.8 / 233.1 / 270.9 ms |
| `BOLT_KEPT_T3_DIRECT=1` | Results are written into prepared vectors and downloaded in one batch on the producer's stream, so the vectors are not grown inside the scope | Copy 17.1 / 7.6 / 17.9 ms; scope 280.1 / 264.8 / 281.1 ms |
| (always on) | Mixed FP32 operator groups (`SparseBlock`, `DenseGroup`, `LowRankGroup`) used directly on the GPU; sparse-only scenes do no extra work | Scope 281.1 / 267.6 / 271.6 ms |

### Channels, moments, loop and correction

| Switch | Change | Measured effect |
|---|---|---|
| `BOLT_OPERATOR_WIRE=1` | Compact upload of `B` and `H`: immutable descriptors packed before the scope, transfer and expansion inside it | 158.1 → 73.5 MB; channels 17.5 → 6.9 ms |
| `BOLT_MOMENT_LAYOUT=parallel` | The moment plan is built in parallel: per-cell sizes, one prefix, then writes into disjoint final spans | Moment plan 232.5 → 87.2 ms; scope 270.4 / 256.5 / 271.8 ms |
| `BOLT_LOOP_COLOUR=1` | Two-colour structured loop | Loop 26.1 / 15.9 / 25.7 ms |
| `BOLT_CORRECTION_FULL=0 BOLT_CORRECTION_FUSE=1` | The correction stops at the first negative value | Correction 7.44 → 5.43 ms |

## Measured but not adopted

These changes passed the gate but did not shorten the scope, so they stay off:

- Prepared graph instantiation.
- Paired visits per thread.
- Whole-warp cooperative visits.
- Two-queue Enter scheduling.
- Early and per-cell retry dispatch.
- In-scope stack preset.
- Same-origin Law pairing.
- Pre-scope (D2) moment plan.

In addition, first-boundary projection found no eligible crossing on Workshop, so it was
dropped.
