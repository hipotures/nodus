# Nodus

Zero-dependency Rust CDCL + AVX-512 XOR SAT solver designed for in-process integration (such as [`filum`](https://github.com/hipotures/filum)) and certified LRAT proof generation on AMD Zen 4 CPUs.

## Tensor completion over F₂

Use [`nodus::tensor_f2`](src/tensor_f2.rs) for in-process, bit-packed tensor rank searches. It handles up to 32 coordinates per axis, including symmetric matrix products SS2 through SS5. The module builds the AND and parity constraints, orders terms, handles zero padding and checks reconstructed SAT models. No DIMACS export is needed.

```rust
use nodus::tensor_f2::{Answer, TensorF2};

let mut residual = TensorF2::symmetric(4);
let fixed = [0x007, 0x009, 0x0007];
residual.toggle(fixed); // Subtract one fixed term over F₂.
match residual.complete(30, 2_000, 16) { // length cap, solve milliseconds, workers
    Answer::Verified(mut terms) => {
        terms.push(fixed);
        assert!(TensorF2::symmetric(4).verified(&terms));
    }
    Answer::Unsat => println!("No completion under this constraint according to the solver"),
    Answer::Unknown => println!("Unresolved"),
}
```

For arbitrary inputs, start with `TensorF2::zero([a,b,c])`. Entry `bits[i*b+j]` packs the output coordinates, least significant bit first. For symmetric inputs the upper triangle is indexed row by row. The output is row-major. Use `toggle([x,y,z])` for a simple tensor. Solve budgets exclude encoding and verification.

For resumable partitions, use `complete_ordered` with `Encoding::NativeXor` or `Encoding::ChainCnf`. Prefixes refer to the **padded sorted** list of terms on `support()`, in A, B, C order with increasing coordinate indices. Within a block of equal prefixes, split by the number of zero bits in the next coordinate. Include both endpoints. A returned witness drops zero terms. A negative result applies only to the specified residual, rank cap and prefixes. These calls do not produce proof certificates. Keep timeouts open.

Run `cargo test --lib tensor_f2` for exhaustive small cases, planted examples and prefix checks. For the separate F₂/F₃ file encoder and proof workflow see the sibling workspace `tensor-rank-lower-bounds/crates/frontier-orch/src/encoder.rs`. For a consumer with mixed projections and resumable coverage, see the sibling checkout `adaptive-tensor-search/crates/ss4-core`.

### Automatic binary tensor reduction

Use [tensor_f2::reduce](src/tensor_f2/reduce.rs) to discover substitution covers without hard-coded tensor axes. The native SAT encoder also selects contraction rank constraints automatically. The chain CNF check omits those extra constraints.

```rust
use nodus::tensor_f2::{TensorF2, reduce::{self, Bound, Budget}};
let t = TensorF2::symmetric(3);
let cap = 14;
if let Some(plan) = reduce::discover(&t, cap, &[], Budget::default()) {
    let report = plan.refine(cap, 4096, 4, 125);
    if report.result == Bound::Excluded {
        println!("Every projection failed at the reduced target");
    }
}
```

The optional decomposition seed orders candidate planes by the number of terms touched. For each eligible mode the reducer selects independent slices, enumerates reduced row echelon spaces of up to three dual directions, checks their independence in the flattening image and requires the largest flattening rank to survive every graph projection. A k-dimensional choice on support of dimension n has 2^(k(n-k)) images. The projected cap is lower by k. In any feasible decomposition the k evaluations have full row rank, so some k columns are invertible. Their span is the kernel of one enumerated map. The original decomposition need not survive the other maps.

The quotient filter is bounded to matrices of at most 64 entries, an axis sum up to 16, and gap at most five. Larger cases stay open. The SAT fallback runs only on sparse surviving children. Timeouts, exhausted budgets and a missing plan cannot exclude the parent. Projected models have their own type and require lifting and verification before any parent claim. The fallback uses two encodings for negative decisions without a proof certificate. `cargo test --lib tensor_f2` includes planted two- and three-direction cases, dependent support, permutations, and exhaustive binary cubes.

### Dense one-step covers

Use [reduce::family::Family](src/tensor_f2/reduce/family.rs) with a mixed plan and the child goal. Each child owns its projected tensor. Calling its `inspect` method shares one scan over the parent's final slice space when the projected axis is A or B, its dimension is 4 through 11 and the final slice dimension is at most 18. Projecting by a line drops a slice rank exactly when that line lies in its row space (column space for A). A rank-three slice therefore contributes only on seven lines. Subtract the kernel dimension from both the total and low-rank span dimensions. Unsupported plans or changes of the tracked final axis use scalar inspection.

When the projected slice space contains no rank-one matrix, all pairs of distinct simple matrices sharing a quotient label differ by a rank-two slice. Each such slice has three unordered decompositions. The [class count test](src/tensor_f2/reduce/family/weights.rs) counts those pairs to bound the number of simple matrices available in a feasible quotient. At deficit three it can also rule out all candidate three-spaces. Incomplete lists, a dimension drop or an inconclusive bound fall back to the existing search. This shortcut can exclude but cannot supply a model.

### Concision, centroid and Koszul bounds

[centroid.rs](src/tensor_f2/centroid.rs) first selects independent coordinate slices on all three modes. Each compact factor has a linear injection back into the input coordinates. `centroid::split(&t)` computes the centroid by streamed binary elimination. The matrices act on factor columns, so the convention for the three actions is (X transpose, Y transpose, Z). On a concise tensor the centroid commutes. The kernel of the linear map u ↦ u² + u gives the idempotents. Successive intersections of their images and kernels produce pairwise orthogonal primitive projectors. `Block::expand` returns the block in original coordinates. The zero tensor has an empty list. `Split::automorphisms` samples invertible basis elements and their translates by the identity. Its maps act in concise coordinates and do not by themselves remove search branches.

Let wᵢ be the largest flattening rank in block i. Eliminating wᵢ independent factors of that block in the corresponding mode and restricting to the remaining blocks gives a substitution bound. For certified block bounds bᵢ, use sum(wᵢ) + max(0, max(bᵢ − wᵢ)). Do not add independent improvements. A block can be peeled when an explicit decomposition matches wᵢ. The implementation recognizes every concise 1 × m × m block and its permutations, as well as blocks with a widest mode having simple slices. The other blocks stay together. The reconstructed terms are checked in the input coordinates.

[koszul.rs](src/tensor_f2/koszul.rs) evaluates exterior flattenings after concision. A simple tensor contributes rank binom(m − 1, p). The filter checks all six orders with all interior degrees, discards uncompetitive ceilings, skips transposed duplicates and stops at a certified exclusion. The default budget limits each matrix dimension to 256, with a hard implementation limit of 4096. Every returned test lists the mode order, degree, dimensions, raw rank and divisor.

```rust
use nodus::tensor_f2::{TensorF2, centroid, koszul};
let t = TensorF2::symmetric(3);
let cap = 14;
let bounds = koszul::filter(&t, cap, 256);
let node = centroid::prepare(&t, cap, 256);
assert!(node.bound >= bounds.bound);
if node.bound <= cap {
    if let Some(block) = &node.remaining {
        let residual_cap = cap - node.removed.len();
        // Search block.tensor at residual_cap. Use node.restore(&t, &terms)
        // after successful completion on this residual.
        assert!(block.width() <= residual_cap);
    }
}
```

`TensorF2::complete` performs this preparation on an unrestricted input. `Plan::refine` runs it on projected children before quotient checks and sparse SAT. `complete_ordered` keeps the supplied coordinates because changing a basis would change the meaning of its sorted prefixes. Any lifted projection is still local to the projected problem.

### Mixed projections and bounded quotient search

Use `nodus::tensor_f2::reduce::mixed::discover(&t, cap, k, pilots)` for sequential cuts on at least two modes, with k equal to two or three. It tries coordinate directions and low-rank contractions. It prefers supported dimensions and smaller quotient deficits, then a smaller measured fraction of nonzero matrices of rank at most two in the last slice space. Pilot statistics only order plans. Each stage compacts the tensor and checks its actual flattening rank after projection. The full cover has `plan.branches()` nominal entries. If a mode shrinks, repeated images may occur. A missing child, a partial sample or any undecided child prevents exclusion by that plan. No projected model is a parent witness.

For the quotient test let L be the slice space and d the target minus its dimension. Simple generators in any given class modulo L differ by matrices in L. The span H of the zero class and all such differences contributes at most dim H to a feasible span, on top of at most 2^d − 1 representatives. This gives a joint bound even when different classes contribute dependent differences. If a positive-weight basis is not forced, the bounded search also considers occupied zero-weight labels. At each step it measures the actual span of the classes already selected. Exhausting the node budget always defers the decision. `reduce::diagnose` reconstructs and checks covers against the supplied tensor. The older LightLabels enum value remains available for compatibility.

### Adaptive mixed projections

Use [ReductionTree](src/tensor_f2/reduce/adaptive.rs) to inspect a concise image with a bounded quotient search. Mixed projections retain the original axis mapping so a further cut can follow the same mode after reordering. Only unresolved prefixes can receive another substitution. A verified model blocks this plan and remains local to its image. The default fail_fast setting stops on a prefix model. Disable it for full coverage diagnostics. Exclude a parent only after every required branch is excluded.

For a slice space L of dimension d and target r, let H span the elements of L of matrix rank at most two. Two simple matrices in the same coset differ by an element of H. A simple basis for a covering space of dimension s therefore needs s ≤ dim H + 2^(s−d) − 1. The right side minus s is nondecreasing for s ≥ d, so failure at r rules out every s ≤ r. The Gray scan skips d > 18 and uncompetitive bounds. A scan stopped as soon as H is large enough reports only a lower bound on its dimension.

The quotient traversal records the work after node 4096 in the same pass. Elapsed time helps price future budgets. SAT symmetry discovery separately uses deterministic node and attempt limits, with stable tie breaking.

### Two-slice bounds

`reduce::pencil::bound` works in all three orientations. It strengthens the three contraction ranks with the two intersections of kernel images. The calculation uses binary elimination and returns a lower bound. Preparation and bounded quotient search both use it. A BFS test compares it with all 262,144 binary 2 × 3 × 3 ranks.

### Lazy subspace capacity

Use `reduce::subspace::separate(t, axis, cap, pivots)` on axes of dimension 2 through 7 at caps up to 64. The packing LP starts with contraction ranks. It adds violated pencil rows and tests quotients by spans of heavy factors on demand. A simplex dictionary proposes weights for at most eight rounds of separation. A cut requires `Certificate::verify` to rebuild every projection, check integer coverage of every nonzero vector, and show that weighted capacity is strictly below the required mass. All missing certificates are inconclusive. The solver uses no external LP library.

### Profile completion

`reduce::profile::complete` fixes a multiset on one axis. A failed completion only rules out this profile. For every dual form it tests the residual rank against the active terms left. Equality restricts both factor spaces, and a candidate must lower the rank by one. With one spare term the rank must not increase. The search branches on the smallest product domain.

`profile::search` covers all admissible lengths and sorted multisets, including repeated factors. `profile::resolve` first runs lazy separation and reuses the selected inequalities even if the LP was inconclusive. The profile budget counts recursive multiset nodes and attempted pairs. Selected axes must have dimension 2 through 7 and profiles at most 32 terms. Limits leave the result open.

### Lifting quotient models

`reduce::lift::model` takes the original input, a one-step mixed plan, a branch index, and a decomposition of that exact child. It undoes sorting and compression, searches the free kernel bits in Gray order and factors the missing contraction into the spare terms. Every success is verified on the original tensor. A failed fixed lift carries no parent bound.

`lift::cover` combines the ordinary reducer with this constructive search for compact axes of dimension 2 through 7. When necessary it enumerates all parent profiles containing the branch kernel, retaining repeated factors. This covers other decompositions and nonminimal projections. Every branch must be excluded before returning a parent exclusion. The profile budget is shared, with separate bounds on the child reducer and on each fixed lift.

### Multiplicity cuts across one-step covers

[Capacity](src/tensor_f2/reduce/capacity.rs) is a separate inference for unrestricted rank. Start with `Capacity::new(&plan, r)` for a single substitution in a compact mode of dimension 2 through 16. For every proven exclusion at cap g call `record(&plan, index, g)`. A branch with kernel x kills every term carrying x, so its exclusion limits the multiplicity to r − g − 1. Only the strongest bound for x matters. Plans must share the same compact tensor and axis. Omit unknowns, local models and restricted searches.

Call `inspect(&tree, budget)` to spend up to budget extra child checks, or `refine` with a custom exclusion oracle. The reducer chooses a contraction h from the span of recorded masks. Its rank k requires at least k active terms. If allowing at most m − 1 copies of each active vector cannot supply k terms, at least one must occur m times. Test its quotient at r − m. Every returned cut lists the exact child premises. Use `Cut::check` with a verifier for those premises. This checks the arithmetic and branch identities, without certifying the child solver itself. Failure to derive a cut leaves the parent open.

`Mixed::first` and `Mixed::second` recover nested one-step plans without sorting the intermediate coordinates. In a two-step cover, a second-stage proof belongs to its particular first-stage child. It can supply a first-stage exclusion only at the cap it actually proves. Use `refine_nested` for the outer pass to query live rows even when several directions remain and only one term is forced.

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
