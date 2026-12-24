# Nodus — In-Process CDCL + XOR SAT Solver in Rust

## 1. Objective & Target Workload

Build a zero-dependency (std-only core), high-throughput CDCL SAT solver in Rust designed for direct **in-process** integration with `recta` (`sat_lns`, `sat_lns_f2`) and proof-producing runs (`tensor-rank-lower-bounds` / Lean 4 LRAT verification).

### Target Hardware
- **CPU:** AMD Ryzen 9 7950X3D (Zen 4, full-speed 512-bit AVX-512, 16 physical cores, **96 MB 3D V-Cache on CCD0**).
- **Build profile:** `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `panic = "abort"`.

### Structural Properties of Target CNFs
Empirical profiling on real `recta` SAT-LNS-F2 windows (`d16-c5-153`, `q_rem = 3..=8`):
- **82–88% of clauses are binary** (fixed-pool `K` MUX implications, sequential-counter AMO/EO, symmetry breaking).
- **Heavy linear XOR structure** (`val[g][c] = opa ^ opb` expanded into 4-clause patterns) and auxiliary Tseitin variables with low occurrence counts.
- **Bimodal runtime distribution:**
  - *Short LNS windows (`q2..q8`):* solved in 0.3–25 ms. External Kissat pays a fixed ~20 ms startup/fork/DIMACS/preprocessing tax per window.
  - *Hard windows (`q9..q15`) & lower-bound proofs:* require deep conflict reduction (inprocessing, binary-graph SCC/probing, native F2 Gaussian elimination, and optional multi-threaded clause sharing).

---

## 2. Empirical Baseline (Regression Reference)

All prototypes below are located in this directory (`cdcl_bench.rs`, `cdcl_bench_v2.rs`, `cdcl_bench_v3.rs`) and benchmarked against Kissat on the 24-CNF corpus (`cnfs_sat/`, `cnfs_unsat/`, 0 mismatches, 100% model-verified):

| Engine | Total (24 CNFs) | 12 × SAT | 12 × UNSAT | Conflicts | BCP Throughput | Key Observation |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Kissat (`wall` / `proc`) | `1478 ms` / `1400 ms` | `670 ms` | `808 ms` | `57,428` | — | ~20 ms fixed startup tax per invocation |
| Prototype `v1` (plain CDCL) | `2385 ms` (`1.62x`) | `1644 ms` | `742 ms` | `215,688` | `10.9 Mprops/s` | Arena bloat; `sat/11` took `109k` conflicts |
| Prototype `v2` (bin-first + GC + rephase) | `1271 ms` (`0.86x`) | **`294 ms`** | `977 ms` | `124,578` | `21.8 Mprops/s` | Beat Kissat overall; `sat/11` dropped `13.1x` (`115 ms`) |
| Prototype `v3` (`v2` + vivification @1.5k) | `1446 ms` (`0.98x`) | `657 ms` | **`788 ms`** | `117,731` | **`23.6 Mprops/s`** | Cut `unsat/11` conflicts in half (`40.6k -> 20.9k`); early irredundant vivification regressed `sat/11` |

### Core Architectural Rule: Two-Gear "Zero Startup Tax"
1. **Gear 1 (`conflicts < 1500`):** Zero upfront preprocessing (no BVE, no probing, no vivification before search). Rely on ultra-fast binary-first BCP and in-process invocation to preserve the **10–70x win** over external Kissat on short LNS windows.
2. **Gear 2 (`conflicts >= 1500`):** Progressively activate lightweight learnt-clause vivification, binary-graph SCC/probing, AVX-512 subsumption/BVE, and irredundant vivification (delayed until `>= 8000` conflicts).

---

## 3. Architecture & Module Breakdown

Organize as a clean Cargo workspace (or single crate with tightly scoped modules for maximum LTO inlining) with zero external runtime dependencies in the solver core:

### Module 1: `sat_core` (CDCL Engine)
- **Compact memory layout (3D V-Cache friendly):**
  - Flat `arena: Vec<u32>` for clauses of length `>= 3`; 16-byte `ClauseHdr` (`start`, `len`, `lbd`, `used`, `flags`, `signature: u64` optional side-array for AVX-512).
  - **Dedicated binary watch lists (`bin_watches: Vec<Vec<u32>>`):** 4 bytes per watch, zero arena indirection.
  - **Two-head binary-first BCP:** drain `qhead_bin` completely before advancing `qhead` on long watches (`Watch { blocker: u32, cref: u32 }`).
  - `const`-generic `propagate::<const IGNORE: bool, const PROOF: bool>(...)` so vivification and LRAT logging compile out completely on the hot path.
- **Decision heuristics & modes:**
  - **Focused mode:** VMTF (Variable Move-To-Front queue, O(1) bump, zero heap maintenance) + Glucose EMA restarts + saved phase.
  - **Stable mode:** VSIDS binary heap (decay `0.99`) + Luby/reluctant-doubling restarts + target phase.
  - Periodic rephasing cycle (`best`, `target`, `invert`, `all-false`, `walk`).
- **Conflict analysis & clause DB:**
  - 1-UIP with recursive minimization and on-the-fly self-subsuming resolution (OTFS).
  - 3-tier LBD management (`core <= 2` permanent, `tier2 <= 6` with usage decay, `local` halved at `reduce_db`) + LBD promotion during resolution.
  - Level-0 arena compaction with literal strengthening and automatic promotion of shortened 2-clauses into deduplicated `bin_watches`.
- **Incremental API:** full support for `solve_with_assumptions(&[Lit], budget)` and `failed_assumptions()` so overlapping SAT-LNS windows can reuse learnt clauses in-process.

### Module 2: `sat_inproc` (Deferred Inprocessing + Zen 4 AVX-512)
Triggered only at level 0 after Gear-2 conflict thresholds, strictly bounded by propagation budgets (effort-scaled to search propagations):
- **Tiered Vivification:**
  - *Tier A (`conflicts >= 2000`):* learnt clauses (`lbd <= 6`) sorted by `(lbd, len)`.
  - *Tier B (`conflicts >= 8000`):* irredundant clauses (strictly shorter replacement only; never delete an unreplaced irredundant clause).
- **Binary Implication Graph (BIG) Reductions (high leverage at 85% binary clauses):**
  - **Tarjan SCC (Equivalent Literal Substitution):** collapse strongly connected components in `bin_watches` and rewrite clauses/watches in one compaction pass.
  - **Hyper-Binary Resolution / Failed-Literal Probing:** focus on high-activity variables to surface level-0 units and binary clauses early on hard UNSAT.
- **AVX-512 Subsumption & Self-Subsuming Resolution (`#[target_feature(enable = "avx512f")]`):**
  - Maintain a 64-bit abstraction bitmask (`sig[c] |= 1u64 << (var & 63)`) per long clause in a contiguous 64-byte-aligned `Vec<u64>`.
  - Necessary condition for clause `A` to subsume `B`: `(sig[A] & !sig[B]) == 0`.
  - Screen 8 candidate clauses per cycle using `_mm512_andnot_si512` + `_mm512_test_epi64_mask` (portable scalar fallback when AVX-512 is unavailable). Rejects >99% of non-subsuming pairs before touching clause literals.
- **Bounded Variable Elimination (BVE):**
  - Target low-occurrence auxiliary variables (`pos_occ * neg_occ <= limit`, bounded resolvent growth), maintaining a reconstruction stack for model recovery on SAT.

### Module 3: `sat_xor` (Automatic DIMACS XOR Extraction + Native F2 Gaussian Elimination)
Primary differentiator over general CNF solvers on XOR-rich benchmarks and F2 linear systems:
- **Automatic DIMACS XOR Extraction (core deliverable):** Detect 4-clause (3-var) and n-ary parity gates directly from generic DIMACS CNF input (as well as explicit `solver.add_xor(&[u32], rhs: bool)` calls), merging overlapping parity chains into a compact F2 linear system.
- **AVX-512 Bit-Packed Matrix Engine:**
  - Store XOR rows in 64-byte-aligned `Vec<__m512i>` blocks (512 variables per SIMD word).
  - Row elimination runs with `_mm512_xor_si512` (`VPXORQ`) + `_mm512_tzcnt`/bitscan.
  - Maintain 2 watched unassigned variables per active XOR row (CryptoMiniSat/BIRD-style Gauss-Jordan elimination). On assignment of a watched variable, pivot in-place; if a row reduces to 1 variable -> propagate with lazy XOR conflict clause; if 0 variables with `rhs = 1` -> conflict with on-demand reason clause for 1-UIP analysis.

### Module 4: `sat_proof`, `sat_parallel`, & `sat_telemetry`
- **LRAT Proof Streaming (`const PROOF: bool`):**
  - Assign monotonically increasing 64-bit clause IDs; record antecedent IDs during 1-UIP, vivification, and deletions; stream binary or ASCII LRAT directly to a `BufWriter` (compatible with Lean 4 `lrat_check` / `cake_lpr`). Zero memory/CPU cost when `PROOF == false`.
- **Execution Modes:**
  - *Batch LNS mode:* spawn `N` independent `Solver` instances across threads (zero shared state, zero `fork` overhead).
  - *Portfolio mode (for hard single instances):* `N` workers with diversified configs (VMTF/VSIDS mix, rephase schedules, random seeds), exchanging short learnt clauses (`LBD <= 3`, `len <= 8`) via lock-free bounded ring buffers. Optional CPU affinity pinning to CCD0 (3D V-Cache cores 0..7) or physical cores (`--pin ccd0|physical|off`).
- **Visualis Telemetry:**
  - Non-blocking periodic emitter using the canonical **Visualis v1 atomic spool protocol** (`$VISUALIS_SPOOL/definitions/` + `$VISUALIS_SPOOL/pending/` published atomically via `renameat2`, matching `recta-telemetry`; disabled via `--no-telemetry`), emitting: `conflicts`, `conflicts_per_s`, `mprops_per_s`, `decisions`, `restarts`, `mode` (`focused`/`stable`), `lbd_fast`, `lbd_slow`, `clauses_core`, `clauses_tier2`, `clauses_local`, `bin_clauses`, `viv_strengthened`, `viv_units`, `xor_props`.

---

## 4. Public Rust API Sketch (`recta` Integration)

```rust
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Lit(u32); // var << 1 | sign

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SolveStatus {
    Sat,
    Unsat,
    Interrupted,
}

pub struct SolveBudget {
    pub max_conflicts: Option<u64>,
    pub max_propagations: Option<u64>,
    pub timeout_ms: Option<u64>,
}

pub struct SolverConfig {
    pub enable_inproc: bool,
    pub enable_xor: bool,
    pub gear2_conflict_threshold: u64, // default: 1500
    pub seed: u64,
}

impl Solver {
    pub fn new(n_vars: usize, cfg: SolverConfig) -> Self;
    pub fn reserve_vars(&mut self, n_vars: usize);
    pub fn add_clause(&mut self, lits: &[Lit]);
    pub fn add_xor(&mut self, vars: &[u32], rhs: bool);
    pub fn solve(&mut self, budget: SolveBudget) -> SolveStatus;
    pub fn solve_with_assumptions(&mut self, assumps: &[Lit], budget: SolveBudget) -> SolveStatus;
    pub fn value(&self, lit: Lit) -> Option<bool>;
    pub fn failed_assumptions(&self) -> &[Lit];
    pub fn stats(&self) -> SolverStats;
}
```

---

## 5. Phased Roadmap & Hard Acceptance Gates

Each phase MUST pass 100% verdict agreement against Kissat + full clause model verification on SAT + randomized fuzzing (200 small random 3-SAT/XOR CNFs + DRAT/LRAT check on UNSAT) before moving to the next phase.

1. **Phase 1 — Hardened `sat_core`:**
   - Implement VMTF + VSIDS mode switching, binary-first BCP, OTFS, 3-tier LBD + arena GC, incremental assumptions.
   - **Gate:** `<= 0.75x` Kissat wall time on the 24-CNF suite (`cnfs_sat/` + `cnfs_unsat/`), `>= 25 Mprops/s`, `0` mismatches.
2. **Phase 2 — Deferred `sat_inproc` (AVX-512):**
   - Implement tiered vivification (`learnt @2k`, `irredundant @8k`), Tarjan SCC (ELS), AVX-512 8-wide subsumption/SSR, BVE with model reconstruction.
   - **Gate:** `<= 0.45x` Kissat wall time on the 24-CNF suite; beat Kissat on a hard benchmark set (`C5_PT` `q9..q12` UNSAT windows, 0.5–5 s each).
3. **Phase 3 — Automatic DIMACS XOR Extraction + Native `sat_xor` (AVX-512 `VPXORQ`):**
   - Implement automatic 4-clause/n-ary XOR extraction from generic DIMACS CNFs + AVX-512 Gauss-Jordan XOR propagator; wire `Solver` in-process into `recta/scripts/sat_lns_f2.rs`.
   - **Gate:** `>= 3.0x` end-to-end speedup over external Kissat on `C5_PT` (`q9..q12`) and `C5_L`/`C5_R` LNS sweeps.
4. **Phase 4 — Proof Streaming, Portfolio, & Visualis Telemetry:**
   - Add `const PROOF: bool` LRAT writer (verified by `cake_lpr` / `lrat_check`), CCD0-pinned multi-threaded portfolio with LBD<=3 clause sharing, and Visualis spool telemetry.
   - **Gate:** 100% LRAT-verified UNSAT proofs on the 12-CNF `cnfs_unsat/` set with `< 5%` overhead when `PROOF == false`.

---

## 6. Reference Verification Commands

```bash
# Build native Zen 4 binary
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Run fast 24-CNF regression benchmark against Kissat
./target/release/nodus-bench "$HOME/bin/kissat" \
  "$HOME/tmp/sat_bench/cnfs_sat" \
  "$HOME/tmp/sat_bench/cnfs_unsat"
```
