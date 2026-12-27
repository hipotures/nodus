# Nodus

Zero-dependency Rust CDCL + AVX-512 XOR SAT solver designed for in-process integration (such as [`filum`](https://github.com/hipotures/filum)) and certified LRAT proof generation on AMD Zen 4 CPUs.

## AMD Ryzen 9 7950X3D: CCD0 / CCD1 Pinning

Nodus targets dual-CCD AMD Ryzen 7950X3D servers, where the two 8-core chiplets share one NUMA node (`node0`) but have asymmetric L3 cache and frequency characteristics:

| Chiplet | Physical CPUs | SMT Siblings | L3 Cache | `amd_pstate_prefcore_ranking` (sample) | Best Workload |
|---|---:|---:|---:|---:|---|
| **CCD0** | `0-7` | `16-23` | **96 MiB** (3D V-Cache) | `166–201` (`cpu7` / `cpu0`) | **Memory/cache-bound SAT solving** (large CNFs) |
| **CCD1** | `8-15` | `24-31` | 32 MiB | **`211–236`** (`cpu15` / `cpu8`) | **Compute/register-bound loops** (e.g. SWAR search) or extra SAT workers |

Both chiplets report the same peak `cpuinfo_max_freq` (`5,763,356 kHz`), while Linux `amd_pstate` exposes higher preferred-core rankings on CCD1.

### Why CCD pinning matters for SAT

On large SAT instances, watched-clause Boolean constraint propagation (BCP) dominates solver time: in [`filum`'s instrumented profile](https://github.com/hipotures/filum/blob/main/results/research/timing.csv) (Nodus `042bb90`), **BCP accounted for 74.98% of solver time on S1 groups B and C and 76.91% on S2** (with conflict analysis at 12.80% / 9.91% and inprocessing at 7.06% / 7.56%).

Keeping a solver's threads inside a single CCD avoids cross-CCD L3/Fabric traffic, and placing cache-heavy SAT workers on **CCD0** exploits the 3× larger L3 cache:

- **Large SAT suites ([`filum`](https://github.com/hipotures/filum) S1 & S2, 8 threads, CCD0 vs CCD1):**
  - Across all five S1 8-thread LPT sweeps (72 windows each), **CCD0 processed 11.9%–19.2% more conflicts** and used less total worker time on every sweep (`A1`: 52 vs 49 solved, `140.75 s` vs `147.45 s`; `A2`: 53 vs 50, `136.54 s` vs `144.48 s`; `A4`: +19.2% conflicts, `138.83 s` vs `141.28 s`; `A4b`: +17.5%, `140.64 s` vs `148.25 s`; `A4c`: 53 vs 50, `136.56 s` vs `143.00 s`).
  - On S2 (8 hard CNFs, `14,809–38,753` vars and `309,693–1,311,348` clauses), **CCD0 processed +17.7% more conflicts** (`A0`: 5.55M vs 4.72M) and **+19.8%** (`AN`: 5.36M vs 4.47M).
- **Compute-bound workloads (SWAR evolutionary search, `filum` S3, 8 threads):**
  - **CCD1 was 5.7%–8.2% faster** than CCD0 across all three workloads (`hunter_N18L77D12`: `2.417` vs `2.234 Msteps/s`; `hunter_N20L91D12`: `0.469` vs `0.444`; `ruin_N17L71D12_el3`: `7.521` vs `7.058`).
- **Small CNFs (fits in 32 MiB L3):**
  - On Nodus's 24-CNF regression corpus (`1,064–2,815` vars, ~95–253 KB per file), CCD0's extra L3 does not dominate — see the benchmark table below.
- **Heterogeneous hybrid split (SAT + evolutionary generator on one host):**
  - Put SAT workers on CCD0 first, then spill into CCD1 while reserving 2 physical CCD1 cores for compute-bound generation. In [`filum`'s Wave 2 split test](https://github.com/hipotures/filum/blob/main/RESULTS_WAVE2.md), **`14+2` (`0-7,8-13` SAT | `14-15` evolution)** reached **265.8 UNSAT/min**, **1.80×** faster than `8+8` (`148.0/m`) and **1.15×** faster than `12+4` (`230.9/m`).

### How Nodus implements pinning

Nodus has built-in, zero-dependency Linux CPU affinity support in [`src/sat_parallel.rs`](src/sat_parallel.rs):

1. **Topology discovery (`discover_cpus`):** reads `/sys/devices/system/cpu/online` and groups logical CPUs into physical cores via `topology/thread_siblings_list` (preventing two workers from landing on SMT siblings of the same core before physical cores are filled).
2. **Automatic CCD0 detection (`PinMode::Ccd0`):** scans `cache/index3/size` and `cache/index3/shared_cpu_list` to find the largest L3 domain (96 MiB on 7950X3D) and orders CPUs as:
   1. CCD0 physical cores (`0-7`)
   2. CCD0 SMT siblings (`16-23`)
   3. Remaining physical cores (`8-15`)
   4. Remaining SMT siblings (`24-31`)
3. **Thread pinning (`pin_current_thread`):** calls Linux `sched_setaffinity(2)` on each worker inside `PortfolioSolver`'s persistent pinned worker pool.

Available CLI modes (`--pin`):
- `off` (default): leave OS scheduling unchanged.
- `ccd0` (alias `vcache`): prefer physical cores on the largest L3 CCD first.
- `physical` (alias `phys`): spread across all physical cores (`0-15`) before using SMT siblings (`16-31`).

```bash
# Portfolio pinned to 3D V-Cache CCD0 (cores 0-7)
./target/release/nodus problem.cnf --threads 8 --pin ccd0

# Portfolio across all 16 physical cores (0-15)
./target/release/nodus problem.cnf --threads 16 --pin physical

# Explicit CCD1 run (for comparisons or when CCD0 is reserved for another job)
taskset -c 8-15 ./target/release/nodus problem.cnf --threads 8 --pin off
```

Inspect your host's topology before pinning manually:

```bash
for c in 0 7 8 15; do
  echo "cpu$c: sib=$(cat /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list) \
L3=$(cat /sys/devices/system/cpu/cpu$c/cache/index3/size) \
prefcore=$(cat /sys/devices/system/cpu/cpu$c/cpufreq/amd_pstate_prefcore_ranking)"
done
```

## Benchmark Results

### 24-CNF corpus (`042bb90`, Ryzen 9 7950X3D)

Measured with `./target/release/nodus-bench` on [`bench/cnfs_sat`](bench/cnfs_sat) (12 CNFs) and [`bench/cnfs_unsat`](bench/cnfs_unsat) (12 CNFs) against Kissat (`--timeout-s 10`, `xor=true`, 0 mismatches, 0 timeouts). These formulas have `1,064–2,815` variables and fit comfortably inside both CCDs' L3 caches.

| Configuration | Nodus Total | SAT (12) | UNSAT (12) | Conflicts | Agg. Mprops/s | Kissat Wall | Wall Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1T` (`--pin off`) | `673.7 ms` | `272.5 ms` | `401.2 ms` | `61,035` | `21.7` | `1,484.2 ms` | `0.45×` |
| `8T` CCD0 (`taskset -c 0-7 --pin ccd0`) | `817.3 ms` | `445.8 ms` | `371.5 ms` | `52,554` | `136.0` | `1,589.8 ms` | `0.51×` |
| `8T` CCD1 (`taskset -c 8-15 --pin off`) | `625.7 ms` | `288.6 ms` | `337.1 ms` | `41,136` | `138.3` | `1,437.6 ms` | `0.44×` |
| `16T` physical (`--pin physical`) | `660.1 ms` | `339.7 ms` | `320.4 ms` | `38,667` | `257.2` | `1,473.4 ms` | `0.45×` |

> Parallel runs are nondeterministic because of clause-sharing timing; on this small corpus `1T` already avoids Kissat's ~20 ms per-invocation startup tax and matches `16T` wall time. For cache-pressure workloads where CCD0 consistently pulls ahead, see the `filum` S1/S2 results above.

### Recorded multi-suite benchmarks (commit `7801c5d`)

From the `7801c5d` commit message (`0` mismatches, 99 external `lrat-check` passes):

| Suite | Config | Nodus | vs Kissat | Notes |
|---|---|---:|---:|---|
| [`cnfs_hard`](bench/cnfs_hard) (12 CNFs, 15 s) | `1T --no-xor` | `100.01 s` | `1.06×` | UNSAT 8: `39.97 s`; TO: `5` vs `4` |
| [`cnfs_hard`](bench/cnfs_hard) (12 CNFs, 15 s) | `16T phys --no-xor` | `78.82 s` | `0.84×` | UNSAT 8: `20.73 s` (`0.60×`); TO: `3` vs `4` |
| [`cnfs_hard`](bench/cnfs_hard) (12 CNFs, 15 s) | `16T phys --xor` | `75.88 s` | `0.81×` | UNSAT 8: `18.85 s` (`0.55×`); TO: `3` vs `4` |
| F2 XOR suite (14 CNFs, 10 s) | `16T phys --xor` | `145.6 ms` | **`103.9×` faster** | TO: `0` vs `1` |
| `recta h4+ probe6` (6 CNFs, 15 s) | `16T phys --no-xor` | `69.68 s` | `0.88×` | UNSAT 2: `9.53 s` (`0.50×`) |
| 24-CNF (15 s) | `1T` (12/8 tier2) | `1,461.9 ms` | `0.99×` | UNSAT 12: `551.8 ms` (`0.67×`) |

## Architecture & Modules

- [`src/sat_core.rs`](src/sat_core.rs) — CDCL core with binary-first BCP, VMTF/VSIDS focused–stable switching, OTFS, 3-tier LBD management, and incremental assumptions.
- [`src/sat_inproc.rs`](src/sat_inproc.rs) — deferred inprocessing (vivification, Tarjan SCC/ELS, failed-literal probing & root-HBR, AVX-512 subsumption, BVE).
- [`src/sat_xor.rs`](src/sat_xor.rs) — automatic DIMACS XOR extraction and AVX-512 (`VPXORQ`) Gauss-Jordan elimination.
- [`src/sat_sweep.rs`](src/sat_sweep.rs) — bounded local SAT-sweeping (`kitten`-style) with 64-bit simulation filtering and optional LRAT proofs.
- [`src/sat_sym.rs`](src/sat_sym.rs) — pure-Rust 1-WL static symmetry breaking (`enable_sym_break`).
- [`src/sat_proof.rs`](src/sat_proof.rs) — compile-time-gated (`const PROOF: bool`) LRAT proof streaming (`lrat-check` compatible).
- [`src/sat_parallel.rs`](src/sat_parallel.rs) — persistent pinned `PortfolioSolver` with budgeted priority-bucket clause sharing and Linux CCD0/physical pinning.
- [`src/sat_telemetry.rs`](src/sat_telemetry.rs) — optional Visualis v1 atomic spool telemetry (`--visualis-spool` / `--no-telemetry`).

See [DESIGN.md](DESIGN.md) for the original architecture specification and design notes.

## Build & Run

```bash
# Native Zen 4 release build
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Test suite
cargo test --release

# Solve a DIMACS CNF (exit codes: 10 = SAT, 20 = UNSAT, 0 = INTERRUPTED)
./target/release/nodus problem.cnf --time-limit 30 --threads 8 --pin ccd0 --lrat proof.lrat

# Run the built-in Kissat comparison harness
./target/release/nodus-bench --timeout-s 10 --threads 8 --pin ccd0 "$(which kissat)" bench/cnfs_sat bench/cnfs_unsat
```

## License

[CC0 1.0 Universal](LICENSE).
