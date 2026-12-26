//! Phase 6 pure-Rust multi-family differential fuzz & soundness test suite.
//!
//! Covers 5 non-`sat_lns_f2` families deterministically (seeded xorshift64):
//! 1. Random 3-SAT at phase transition (`n = 30..=65`, `m/n ≈ 4.26`).
//! 2. Pigeonhole Principle (`PHP(6,5)`, `PHP(7,6)`) & Graph Coloring (AMO+ALO cliques).
//! 3. Tseitin XOR graphs & Mixed CNF+XOR systems (pure DIMACS + explicit `add_xor` + incremental).
//! 4. Bit-vector arithmetic (adder equivalence miters, commutativity miters, factoring SAT/UNSAT).
//! 5. Incremental & assumption-core stress fuzz (`add_clause`, `add_xor`, `freeze_var`,
//!    `solve_with_assumptions`, `failed_assumptions` core soundness).

use nodus::dimacs::verify_model;
use nodus::{
    Lit, LratWriter, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver,
    SolverConfig,
};
use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Deterministic PRNG (xorshift64)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }

    fn coin(&mut self) -> bool {
        (self.next() & 1) != 0
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.range(i + 1);
            slice.swap(i, j);
        }
    }

    fn distinct_vars(&mut self, n_vars: usize, k: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(k);
        while out.len() < k {
            let v = self.range(n_vars) as u32;
            if !out.contains(&v) {
                out.push(v);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Shared LRAT buffer & external checker helper (matches `tests/phase4_lrat.rs`)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn lrat_check_bin() -> Option<PathBuf> {
    let home = env::var("HOME").ok()?;
    let p = PathBuf::from(home).join("bin/lrat-check");
    if p.exists() { Some(p) } else { None }
}

fn format_dimacs(n_vars: usize, clauses: &[Vec<Lit>]) -> String {
    let mut s = format!("p cnf {n_vars} {}\n", clauses.len());
    for cl in clauses {
        for &l in cl {
            let _ = write!(s, "{} ", l.to_dimacs());
        }
        s.push_str("0\n");
    }
    s
}

fn proof_derives_empty_clause(proof_text: &str) -> bool {
    proof_text.lines().any(|raw| {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('c') {
            return false;
        }
        let mut it = line.split_whitespace();
        let _id = it.next();
        it.next() == Some("0")
    })
}

fn run_external_lrat_check(bin: &Path, cnf_path: &Path, proof_text: &str, tag: &str) {
    let tmp_proof = env::temp_dir().join(format!("nodus_p6_{}_{}.lrat", std::process::id(), tag));
    fs::write(&tmp_proof, proof_text).unwrap();
    let out = Command::new(bin)
        .arg(cnf_path)
        .arg(&tmp_proof)
        .output()
        .expect("failed to execute lrat-check");
    let _ = fs::remove_file(&tmp_proof);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("VERIFIED"),
        "lrat-check failed on {:?} ({tag}):\nstdout: {stdout}\nstderr: {stderr}",
        cnf_path
    );
}

fn check_lrat_proof_if_unsat(
    tag: &str,
    n_vars: usize,
    clauses: &[Vec<Lit>],
    expected: SolveStatus,
    cfg: SolverConfig,
    budget: SolveBudget,
    ext_checker: &Option<PathBuf>,
) {
    let buf = SharedBuf::default();
    let mut solver = Solver::new(n_vars, cfg);
    solver.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for cl in clauses {
        solver.add_clause(cl);
    }
    let st = solver.solve(budget);
    assert_eq!(st, expected, "{tag}: PROOF mode status mismatch");

    if st == SolveStatus::Sat {
        assert!(
            verify_model(clauses, |l| solver.value(l)),
            "{tag}: PROOF mode returned invalid SAT model"
        );
        return;
    }

    solver.flush_lrat().unwrap();
    let proof_bytes = buf.0.lock().unwrap().clone();
    let proof_text = String::from_utf8(proof_bytes).unwrap();
    assert!(
        proof_derives_empty_clause(&proof_text),
        "{tag}: LRAT proof did not derive empty clause"
    );

    if let Some(bin) = ext_checker {
        let tmp_cnf = env::temp_dir().join(format!("nodus_p6_{}_{}.cnf", std::process::id(), tag));
        fs::write(&tmp_cnf, format_dimacs(n_vars, clauses)).unwrap();
        run_external_lrat_check(bin, &tmp_cnf, &proof_text, tag);
        let _ = fs::remove_file(&tmp_cnf);
    }
}

/// Cross-check a pure CNF instance across:
/// 1T (`enable_xor = false`), 1T (`enable_xor = true`),
/// `PortfolioSolver` (`portfolio_threads` with `PinMode::Off`),
/// and `PROOF == true` (verified with `$HOME/bin/lrat-check` when UNSAT).
fn cross_check_cnf(
    tag: &str,
    n_vars: usize,
    clauses: &[Vec<Lit>],
    portfolio_threads: usize,
    gear2_threshold: u64,
    budget: SolveBudget,
    ext_checker: &Option<PathBuf>,
) -> SolveStatus {
    let cfg_no_xor = SolverConfig {
        enable_xor: false,
        gear2_conflict_threshold: gear2_threshold,
        ..SolverConfig::default()
    };
    let mut s_no_xor = Solver::new(n_vars, cfg_no_xor);
    for cl in clauses {
        s_no_xor.add_clause(cl);
    }
    let st_no_xor = s_no_xor.solve(budget);
    assert_ne!(st_no_xor, SolveStatus::Interrupted, "{tag}: 1T(no-xor) timed out");
    if st_no_xor == SolveStatus::Sat {
        assert!(
            verify_model(clauses, |l| s_no_xor.value(l)),
            "{tag}: 1T(no-xor) returned invalid SAT model"
        );
    }

    let cfg_xor = SolverConfig {
        enable_xor: true,
        gear2_conflict_threshold: gear2_threshold,
        ..SolverConfig::default()
    };
    let mut s_xor = Solver::new(n_vars, cfg_xor);
    for cl in clauses {
        s_xor.add_clause(cl);
    }
    let st_xor = s_xor.solve(budget);
    assert_eq!(st_xor, st_no_xor, "{tag}: 1T(xor) vs 1T(no-xor) mismatch");
    if st_xor == SolveStatus::Sat {
        assert!(
            verify_model(clauses, |l| s_xor.value(l)),
            "{tag}: 1T(xor) returned invalid SAT model"
        );
    }

    let mut ps = PortfolioSolver::new(
        n_vars,
        PortfolioConfig {
            threads: portfolio_threads,
            pin: PinMode::Off,
            base_config: cfg_xor,
        },
    );
    for cl in clauses {
        ps.add_clause(cl);
    }
    let st_par = ps.solve(budget);
    assert_eq!(st_par, st_no_xor, "{tag}: portfolio({portfolio_threads}T) mismatch");
    if st_par == SolveStatus::Sat {
        assert!(
            verify_model(clauses, |l| ps.value(l)),
            "{tag}: portfolio({portfolio_threads}T) returned invalid SAT model"
        );
    }

    check_lrat_proof_if_unsat(tag, n_vars, clauses, st_no_xor, cfg_xor, budget, ext_checker);
    st_no_xor
}

// ---------------------------------------------------------------------------
// Formula generators
// ---------------------------------------------------------------------------

fn push_xor_clauses(clauses: &mut Vec<Vec<Lit>>, vars: &[u32], rhs: bool) {
    let k = vars.len();
    assert!((1..=4).contains(&k));
    for mask in 0u32..(1u32 << k) {
        let parity = (mask.count_ones() & 1) == 1;
        if parity != rhs {
            let mut cl = Vec::with_capacity(k);
            for (j, &v) in vars.iter().enumerate() {
                let assigned_true = ((mask >> j) & 1) == 1;
                cl.push(Lit::from_var(v, assigned_true));
            }
            clauses.push(cl);
        }
    }
}

fn xor_satisfied<F>(vars: &[u32], rhs: bool, value_fn: F) -> bool
where
    F: Fn(Lit) -> Option<bool>,
{
    let mut parity = false;
    for &v in vars {
        match value_fn(Lit::pos(v)) {
            Some(b) => parity ^= b,
            None => return false,
        }
    }
    parity == rhs
}

fn gen_php(pigeons: usize, holes: usize) -> (usize, Vec<Vec<Lit>>) {
    let n_vars = pigeons * holes;
    let mut clauses = Vec::new();
    // ALO: every pigeon enters at least one hole.
    for i in 0..pigeons {
        clauses.push((0..holes).map(|j| Lit::pos((i * holes + j) as u32)).collect());
    }
    // AMO: no hole holds two pigeons.
    for j in 0..holes {
        for i1 in 0..pigeons {
            for i2 in (i1 + 1)..pigeons {
                clauses.push(vec![
                    Lit::neg((i1 * holes + j) as u32),
                    Lit::neg((i2 * holes + j) as u32),
                ]);
            }
        }
    }
    (n_vars, clauses)
}

fn gen_graph_coloring(
    n_verts: usize,
    edges: &[(usize, usize)],
    k_colors: usize,
) -> (usize, Vec<Vec<Lit>>) {
    let n_vars = n_verts * k_colors;
    let mut clauses = Vec::new();
    // ALO + AMO per vertex.
    for u in 0..n_verts {
        clauses.push(
            (0..k_colors)
                .map(|c| Lit::pos((u * k_colors + c) as u32))
                .collect(),
        );
        for c1 in 0..k_colors {
            for c2 in (c1 + 1)..k_colors {
                clauses.push(vec![
                    Lit::neg((u * k_colors + c1) as u32),
                    Lit::neg((u * k_colors + c2) as u32),
                ]);
            }
        }
    }
    // Edge conflicts.
    for &(u, v) in edges {
        for c in 0..k_colors {
            clauses.push(vec![
                Lit::neg((u * k_colors + c) as u32),
                Lit::neg((v * k_colors + c) as u32),
            ]);
        }
    }
    (n_vars, clauses)
}

fn verify_coloring<F>(n_verts: usize, edges: &[(usize, usize)], k_colors: usize, value_fn: F) -> bool
where
    F: Fn(Lit) -> Option<bool>,
{
    let mut colors = Vec::with_capacity(n_verts);
    for u in 0..n_verts {
        let mut chosen = None;
        for c in 0..k_colors {
            if value_fn(Lit::pos((u * k_colors + c) as u32)) == Some(true) {
                if chosen.is_some() {
                    return false;
                }
                chosen = Some(c);
            }
        }
        match chosen {
            Some(c) => colors.push(c),
            None => return false,
        }
    }
    edges.iter().all(|&(u, v)| colors[u] != colors[v])
}

fn gen_tseitin_3reg_dimacs(rng: &mut Rng, n_verts: usize, unsat: bool) -> (usize, Vec<Vec<Lit>>) {
    assert!(n_verts >= 6 && n_verts % 2 == 0);
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    let mut n_edges = 0u32;
    for u in 0..n_verts {
        let v = (u + 1) % n_verts;
        let e = n_edges;
        n_edges += 1;
        adj[u].push(e);
        adj[v].push(e);
    }
    let mut perm: Vec<usize> = (0..n_verts).collect();
    rng.shuffle(&mut perm);
    for pair in perm.chunks_exact(2) {
        let e = n_edges;
        n_edges += 1;
        adj[pair[0]].push(e);
        adj[pair[1]].push(e);
    }
    let mut clauses = Vec::new();
    let mut total_charge = false;
    for (u, inc) in adj.iter().enumerate() {
        let charge = if u + 1 < n_verts {
            let c = rng.coin();
            total_charge ^= c;
            c
        } else if unsat {
            !total_charge
        } else {
            total_charge
        };
        push_xor_clauses(&mut clauses, inc, charge);
    }
    (n_edges as usize, clauses)
}

fn gen_tseitin_4reg_dimacs(rng: &mut Rng, n_verts: usize, unsat: bool) -> (usize, Vec<Vec<Lit>>) {
    assert!(n_verts >= 8 && n_verts % 2 == 0);
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(n_verts * 2);

    // Hamiltonian cycle keeps graph connected.
    for u in 0..n_verts {
        let v = (u + 1) % n_verts;
        let e = if u < v { (u, v) } else { (v, u) };
        edge_set.insert(e);
        edges.push(e);
    }

    // Two edge-disjoint random perfect matchings.
    let mut perm: Vec<usize> = (0..n_verts).collect();
    for m_idx in 0..2 {
        let mut ok = false;
        for _ in 0..64 {
            rng.shuffle(&mut perm);
            let mut candidate = Vec::with_capacity(n_verts / 2);
            let mut clean = true;
            for pair in perm.chunks_exact(2) {
                let (u, v) = (pair[0], pair[1]);
                let e = if u < v { (u, v) } else { (v, u) };
                if edge_set.contains(&e) {
                    clean = false;
                    break;
                }
                candidate.push(e);
            }
            if clean {
                for e in candidate {
                    edge_set.insert(e);
                    edges.push(e);
                }
                ok = true;
                break;
            }
        }
        if !ok {
            if m_idx == 0 {
                for u in 0..(n_verts / 2) {
                    let e = (u, u + n_verts / 2);
                    if edge_set.insert(e) {
                        edges.push(e);
                    }
                }
            } else if n_verts % 4 == 0 {
                let mut k = 0;
                while k < n_verts {
                    for &(u, v) in &[(k, k + 2), (k + 1, k + 3)] {
                        if edge_set.insert((u, v)) {
                            edges.push((u, v));
                        }
                    }
                    k += 4;
                }
            }
        }
    }

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    for (idx, &(u, v)) in edges.iter().enumerate() {
        let e = idx as u32;
        adj[u].push(e);
        adj[v].push(e);
    }
    let mut clauses = Vec::new();
    let mut total_charge = false;
    for (u, inc) in adj.iter().enumerate() {
        let charge = if u + 1 < n_verts {
            let c = rng.coin();
            total_charge ^= c;
            c
        } else if unsat {
            !total_charge
        } else {
            total_charge
        };
        push_xor_clauses(&mut clauses, inc, charge);
    }
    (edges.len(), clauses)
}

// ---------------------------------------------------------------------------
// Pure-Rust Tseitin bit-vector circuit builder
// ---------------------------------------------------------------------------

struct Circuit {
    n_vars: usize,
    clauses: Vec<Vec<Lit>>,
}

impl Circuit {
    fn new() -> Self {
        Self {
            n_vars: 0,
            clauses: Vec::new(),
        }
    }

    fn new_var(&mut self) -> u32 {
        let v = self.n_vars as u32;
        self.n_vars += 1;
        v
    }

    fn new_vec(&mut self, width: usize) -> Vec<u32> {
        (0..width).map(|_| self.new_var()).collect()
    }

    fn add_const(&mut self, val: bool) -> u32 {
        let v = self.new_var();
        self.clauses.push(vec![Lit::from_var(v, !val)]);
        v
    }

    fn add_and(&mut self, a: u32, b: u32) -> u32 {
        let o = self.new_var();
        self.clauses.push(vec![Lit::neg(o), Lit::pos(a)]);
        self.clauses.push(vec![Lit::neg(o), Lit::pos(b)]);
        self.clauses.push(vec![Lit::pos(o), Lit::neg(a), Lit::neg(b)]);
        o
    }

    fn add_or(&mut self, a: u32, b: u32) -> u32 {
        let o = self.new_var();
        self.clauses.push(vec![Lit::pos(o), Lit::neg(a)]);
        self.clauses.push(vec![Lit::pos(o), Lit::neg(b)]);
        self.clauses.push(vec![Lit::neg(o), Lit::pos(a), Lit::pos(b)]);
        o
    }

    fn add_xor(&mut self, a: u32, b: u32) -> u32 {
        let o = self.new_var();
        self.clauses.push(vec![Lit::neg(a), Lit::neg(b), Lit::neg(o)]);
        self.clauses.push(vec![Lit::neg(a), Lit::pos(b), Lit::pos(o)]);
        self.clauses.push(vec![Lit::pos(a), Lit::neg(b), Lit::pos(o)]);
        self.clauses.push(vec![Lit::pos(a), Lit::pos(b), Lit::neg(o)]);
        o
    }

    fn add_ite(&mut self, sel: u32, t: u32, f: u32) -> u32 {
        let o = self.new_var();
        self.clauses.push(vec![Lit::neg(sel), Lit::neg(t), Lit::pos(o)]);
        self.clauses.push(vec![Lit::neg(sel), Lit::pos(t), Lit::neg(o)]);
        self.clauses.push(vec![Lit::pos(sel), Lit::neg(f), Lit::pos(o)]);
        self.clauses.push(vec![Lit::pos(sel), Lit::pos(f), Lit::neg(o)]);
        o
    }

    fn add_half_adder(&mut self, a: u32, b: u32) -> (u32, u32) {
        (self.add_xor(a, b), self.add_and(a, b))
    }

    fn add_full_adder(&mut self, a: u32, b: u32, cin: u32) -> (u32, u32) {
        let axb = self.add_xor(a, b);
        let sum = self.add_xor(axb, cin);
        let c1 = self.add_and(a, b);
        let c2 = self.add_and(axb, cin);
        let cout = self.add_or(c1, c2);
        (sum, cout)
    }

    fn add_ripple_adder(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        assert_eq!(a.len(), b.len());
        let w = a.len();
        let mut out = Vec::with_capacity(w + 1);
        let (s0, mut c) = self.add_half_adder(a[0], b[0]);
        out.push(s0);
        for i in 1..w {
            let (si, ci) = self.add_full_adder(a[i], b[i], c);
            out.push(si);
            c = ci;
        }
        out.push(c);
        out
    }

    fn add_carry_select_adder(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        assert_eq!(a.len(), b.len());
        let w = a.len();
        let mut out = Vec::with_capacity(w + 1);
        let mut cin = self.add_const(false);
        let mut i = 0;
        while i + 1 < w {
            if i == 0 {
                let (s0, c0) = self.add_half_adder(a[0], b[0]);
                let (s1, c1) = self.add_full_adder(a[1], b[1], c0);
                out.push(s0);
                out.push(s1);
                cin = c1;
            } else {
                let c_zero = self.add_const(false);
                let c_one = self.add_const(true);
                let (s0_0, cm0) = self.add_full_adder(a[i], b[i], c_zero);
                let (s1_0, co0) = self.add_full_adder(a[i + 1], b[i + 1], cm0);
                let (s0_1, cm1) = self.add_full_adder(a[i], b[i], c_one);
                let (s1_1, co1) = self.add_full_adder(a[i + 1], b[i + 1], cm1);
                out.push(self.add_ite(cin, s0_1, s0_0));
                out.push(self.add_ite(cin, s1_1, s1_0));
                cin = self.add_ite(cin, co1, co0);
            }
            i += 2;
        }
        if i < w {
            let (s, c) = self.add_full_adder(a[i], b[i], cin);
            out.push(s);
            cin = c;
        }
        out.push(cin);
        out
    }

    fn add_multiplier(&mut self, a: &[u32], b: &[u32]) -> Vec<u32> {
        assert!(!a.is_empty() && !b.is_empty());
        let mut acc: Vec<u32> = Vec::with_capacity(a.len() + b.len());
        for (i, &bi) in b.iter().enumerate() {
            let pp: Vec<u32> = a.iter().map(|&aj| self.add_and(aj, bi)).collect();
            if i == 0 {
                acc = pp;
            } else {
                let mut carry: Option<u32> = None;
                for (j, &ppj) in pp.iter().enumerate() {
                    let pos = i + j;
                    if pos < acc.len() {
                        match carry {
                            None => {
                                let (s, c) = self.add_half_adder(acc[pos], ppj);
                                acc[pos] = s;
                                carry = Some(c);
                            }
                            Some(cin) => {
                                let (s, c) = self.add_full_adder(acc[pos], ppj, cin);
                                acc[pos] = s;
                                carry = Some(c);
                            }
                        }
                    } else {
                        assert_eq!(pos, acc.len());
                        match carry {
                            None => acc.push(ppj),
                            Some(cin) => {
                                let (s, c) = self.add_half_adder(ppj, cin);
                                acc.push(s);
                                carry = Some(c);
                            }
                        }
                    }
                }
                if let Some(c) = carry {
                    acc.push(c);
                }
            }
        }
        acc
    }

    fn constrain_eq_const(&mut self, bits: &[u32], val: u64) {
        assert!(bits.len() >= 64 || (val >> bits.len()) == 0);
        for (i, &b) in bits.iter().enumerate() {
            let want = if i < 64 { ((val >> i) & 1) != 0 } else { false };
            self.clauses.push(vec![Lit::from_var(b, !want)]);
        }
    }

    fn constrain_ge_2(&mut self, bits: &[u32]) {
        assert!(bits.len() >= 2);
        self.clauses
            .push(bits[1..].iter().map(|&v| Lit::pos(v)).collect());
    }

    fn assert_outputs_differ(&mut self, xs: &[u32], ys: &[u32]) {
        let len = xs.len().max(ys.len());
        let mut diffs = Vec::with_capacity(len);
        for i in 0..len {
            let xi = if i < xs.len() { xs[i] } else { self.add_const(false) };
            let yi = if i < ys.len() { ys[i] } else { self.add_const(false) };
            diffs.push(self.add_xor(xi, yi));
        }
        self.clauses
            .push(diffs.into_iter().map(Lit::pos).collect());
    }
}

fn read_bits<F>(bits: &[u32], value_fn: F) -> u64
where
    F: Fn(Lit) -> Option<bool>,
{
    let mut val = 0u64;
    for (i, &b) in bits.iter().enumerate() {
        if value_fn(Lit::pos(b)) == Some(true) {
            val |= 1u64 << i;
        }
    }
    val
}

// ---------------------------------------------------------------------------
// Test 1: Random 3-SAT at phase transition (n = 30..=65, m/n ≈ 4.26)
// ---------------------------------------------------------------------------

#[test]
fn test_diff_40_random_3sat_phase_transition() {
    let ext_checker = lrat_check_bin();
    let mut rng = Rng::new(0x6353_4154_2026_0040);
    let budget = SolveBudget {
        timeout_ms: Some(15_000),
        ..Default::default()
    };
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    for case in 0..40 {
        let n_vars = 30 + rng.range(36); // 30..=65
        let n_clauses = ((n_vars as f64) * 4.26).round() as usize;
        let mut clauses = Vec::with_capacity(n_clauses);
        for _ in 0..n_clauses {
            let vs = rng.distinct_vars(n_vars, 3);
            clauses.push(vec![
                Lit::from_var(vs[0], rng.coin()),
                Lit::from_var(vs[1], rng.coin()),
                Lit::from_var(vs[2], rng.coin()),
            ]);
        }
        let threads = if case % 2 == 0 { 4 } else { 8 };
        let g2 = if case % 2 == 0 { 50 } else { 1500 };
        let st = cross_check_cnf(
            &format!("3sat_{case}"),
            n_vars,
            &clauses,
            threads,
            g2,
            budget,
            &ext_checker,
        );
        if st == SolveStatus::Sat {
            sat_cnt += 1;
        } else {
            unsat_cnt += 1;
        }
    }

    assert!(
        sat_cnt >= 5 && unsat_cnt >= 5,
        "expected both SAT ({sat_cnt}) and UNSAT ({unsat_cnt}) phase-transition 3-SAT cases"
    );
}

// ---------------------------------------------------------------------------
// Test 2: PHP(6,5), PHP(7,6) & Graph Coloring (AMO+ALO cliques)
// ---------------------------------------------------------------------------

#[test]
fn test_diff_php_and_graph_coloring() {
    let ext_checker = lrat_check_bin();
    let budget = SolveBudget {
        timeout_ms: Some(15_000),
        ..Default::default()
    };

    // Pigeonhole principle UNSAT instances.
    for &(pigeons, holes) in &[(6usize, 5usize), (7usize, 6usize)] {
        let (n_vars, clauses) = gen_php(pigeons, holes);
        let st = cross_check_cnf(
            &format!("php_{pigeons}_{holes}"),
            n_vars,
            &clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        assert_eq!(st, SolveStatus::Unsat, "PHP({pigeons},{holes}) must be UNSAT");
    }

    // Deterministic clique & cycle coloring cases.
    let k4_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let k5_edges = [
        (0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
        (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
    ];
    let c5_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)];
    let w6_edges = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 1),
    ];
    let petersen_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        (5, 7), (7, 9), (9, 6), (6, 8), (8, 5),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
    ];

    let det_cases: &[(&str, usize, &[(usize, usize)], usize, SolveStatus)] = &[
        ("col_k4_k3", 4, &k4_edges, 3, SolveStatus::Unsat),
        ("col_k4_k4", 4, &k4_edges, 4, SolveStatus::Sat),
        ("col_k5_k4", 5, &k5_edges, 4, SolveStatus::Unsat),
        ("col_c5_k2", 5, &c5_edges, 2, SolveStatus::Unsat),
        ("col_c5_k3", 5, &c5_edges, 3, SolveStatus::Sat),
        ("col_w6_k3", 6, &w6_edges, 3, SolveStatus::Unsat),
        ("col_petersen_k3", 10, &petersen_edges, 3, SolveStatus::Sat),
    ];

    for &(name, nv, edges, k, expected) in det_cases {
        let (n_vars, clauses) = gen_graph_coloring(nv, edges, k);
        let st = cross_check_cnf(name, n_vars, &clauses, 4, 50, budget, &ext_checker);
        assert_eq!(st, expected, "{name}: unexpected coloring status");
        if st == SolveStatus::Sat {
            let mut s = Solver::new(n_vars, SolverConfig::default());
            for cl in &clauses {
                s.add_clause(cl);
            }
            assert_eq!(s.solve(budget), SolveStatus::Sat);
            assert!(
                verify_coloring(nv, edges, k, |l| s.value(l)),
                "{name}: invalid graph coloring"
            );
        }
    }

    // 12 random k-coloring graphs (both SAT and UNSAT).
    let mut rng = Rng::new(0xC010_2026_1234_5678);
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;
    for case in 0..12 {
        let nv = 8 + rng.range(9); // 8..=16
        let k = if case % 2 == 0 { 3 } else { 4 };
        let density_pct = if k == 3 { 32 + rng.range(24) } else { 48 + rng.range(24) };
        let mut edges = Vec::new();
        for u in 0..nv {
            for v in (u + 1)..nv {
                if rng.range(100) < density_pct {
                    edges.push((u, v));
                }
            }
        }
        let (n_vars, clauses) = gen_graph_coloring(nv, &edges, k);
        let st = cross_check_cnf(
            &format!("col_rand_{case}"),
            n_vars,
            &clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        if st == SolveStatus::Sat {
            sat_cnt += 1;
        } else {
            unsat_cnt += 1;
        }
    }
    assert!(
        sat_cnt >= 2 && unsat_cnt >= 2,
        "expected both SAT ({sat_cnt}) and UNSAT ({unsat_cnt}) random coloring cases"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Tseitin XOR graphs & Mixed CNF+XOR systems
// ---------------------------------------------------------------------------

#[test]
fn test_diff_30_tseitin_and_mixed_cnf_xor() {
    let mut rng = Rng::new(0x75E1_7111_F2F2_0030);
    let budget = SolveBudget {
        timeout_ms: Some(15_000),
        ..Default::default()
    };
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    // 15 pure-DIMACS Tseitin & CNF-encoded XOR instances (automatic XOR extraction).
    for case in 0..15 {
        let (n_vars, clauses) = if case < 5 {
            gen_tseitin_3reg_dimacs(&mut rng, 8 + 2 * (case % 3), case % 2 == 0)
        } else if case < 8 {
            gen_tseitin_4reg_dimacs(&mut rng, 8, case % 2 == 1)
        } else {
            let nv = 20 + rng.range(14);
            let mut cls = Vec::new();
            let n_xors = 6 + rng.range(8);
            for _ in 0..n_xors {
                let k = if rng.coin() { 3 } else { 4 };
                let vs = rng.distinct_vars(nv, k);
                push_xor_clauses(&mut cls, &vs, rng.coin());
            }
            let n_3sat = nv + rng.range(nv);
            for _ in 0..n_3sat {
                let vs = rng.distinct_vars(nv, 3);
                cls.push(vec![
                    Lit::from_var(vs[0], rng.coin()),
                    Lit::from_var(vs[1], rng.coin()),
                    Lit::from_var(vs[2], rng.coin()),
                ]);
            }
            (nv, cls)
        };

        let cfg_no_xor = SolverConfig {
            enable_xor: false,
            gear2_conflict_threshold: 5,
            ..SolverConfig::default()
        };
        let cfg_xor = SolverConfig {
            enable_xor: true,
            gear2_conflict_threshold: 5,
            ..SolverConfig::default()
        };

        let mut s_no = Solver::new(n_vars, cfg_no_xor);
        let mut s_yes = Solver::new(n_vars, cfg_xor);
        let mut ps = PortfolioSolver::new(
            n_vars,
            PortfolioConfig {
                threads: 4,
                pin: PinMode::Off,
                base_config: cfg_xor,
            },
        );
        for cl in &clauses {
            s_no.add_clause(cl);
            s_yes.add_clause(cl);
            ps.add_clause(cl);
        }

        let st_no = s_no.solve(budget);
        let st_yes = s_yes.solve(budget);
        let st_par = ps.solve(budget);
        assert_ne!(st_no, SolveStatus::Interrupted, "tseitin_dimacs_{case}: no-xor timeout");
        assert_eq!(st_yes, st_no, "tseitin_dimacs_{case}: 1T(xor) mismatch");
        assert_eq!(st_par, st_no, "tseitin_dimacs_{case}: portfolio mismatch");

        if st_no == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(verify_model(&clauses, |l| s_no.value(l)));
            assert!(verify_model(&clauses, |l| s_yes.value(l)));
            assert!(verify_model(&clauses, |l| ps.value(l)));
        } else {
            unsat_cnt += 1;
        }
    }

    // 15 explicit `add_xor` (arity 2..=6, with occasional duplicate vars) + 3-SAT instances.
    for case in 0..15 {
        let nv = 18 + rng.range(16);
        let mut xors: Vec<(Vec<u32>, bool)> = Vec::new();
        let mut clauses: Vec<Vec<Lit>> = Vec::new();

        let n_xors = 5 + rng.range(10);
        for xi in 0..n_xors {
            let k = 2 + rng.range(5); // 2..=6
            let mut vs = rng.distinct_vars(nv, k);
            // Exercise duplicate variable cancellation mod 2 on select equations.
            if xi == 0 && case % 3 == 0 {
                let dup = rng.range(nv) as u32;
                vs.push(dup);
                vs.push(dup);
            }
            xors.push((vs, rng.coin()));
        }
        let n_cls = nv / 2 + rng.range(nv);
        for _ in 0..n_cls {
            let vs = rng.distinct_vars(nv, 3);
            clauses.push(vec![
                Lit::from_var(vs[0], rng.coin()),
                Lit::from_var(vs[1], rng.coin()),
                Lit::from_var(vs[2], rng.coin()),
            ]);
        }

        let cfg_no_xor = SolverConfig {
            enable_xor: false,
            gear2_conflict_threshold: 5,
            ..SolverConfig::default()
        };
        let cfg_xor = SolverConfig {
            enable_xor: true,
            gear2_conflict_threshold: 5,
            ..SolverConfig::default()
        };

        let mut s_no = Solver::new(nv, cfg_no_xor);
        let mut s_yes = Solver::new(nv, cfg_xor);
        let mut ps = PortfolioSolver::new(
            nv,
            PortfolioConfig {
                threads: 4,
                pin: PinMode::Off,
                base_config: cfg_xor,
            },
        );
        for (vs, rhs) in &xors {
            s_no.add_xor(vs, *rhs);
            s_yes.add_xor(vs, *rhs);
            ps.add_xor(vs, *rhs);
        }
        for cl in &clauses {
            s_no.add_clause(cl);
            s_yes.add_clause(cl);
            ps.add_clause(cl);
        }

        let st_no = s_no.solve(budget);
        let st_yes = s_yes.solve(budget);
        let st_par = ps.solve(budget);
        assert_ne!(st_no, SolveStatus::Interrupted, "mixed_xor_{case}: no-xor timeout");
        assert_eq!(st_yes, st_no, "mixed_xor_{case}: 1T(xor) mismatch");
        assert_eq!(st_par, st_no, "mixed_xor_{case}: portfolio mismatch");

        if st_no == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(verify_model(&clauses, |l| s_no.value(l)));
            assert!(verify_model(&clauses, |l| s_yes.value(l)));
            assert!(verify_model(&clauses, |l| ps.value(l)));
            for (vs, rhs) in &xors {
                assert!(
                    xor_satisfied(vs, *rhs, |l| s_no.value(l)),
                    "mixed_xor_{case}: no-xor violated parity"
                );
                assert!(
                    xor_satisfied(vs, *rhs, |l| s_yes.value(l)),
                    "mixed_xor_{case}: xor violated parity"
                );
                assert!(
                    xor_satisfied(vs, *rhs, |l| ps.value(l)),
                    "mixed_xor_{case}: portfolio violated parity"
                );
            }
        } else {
            unsat_cnt += 1;
        }
    }

    assert!(sat_cnt >= 5 && unsat_cnt >= 5, "expected SAT ({sat_cnt}) and UNSAT ({unsat_cnt})");

    // Incremental `add_xor` + `solve` + `solve_with_assumptions` + BVE + restarts check.
    let nv = 24usize;
    let inc_cfg = SolverConfig {
        enable_inproc: true,
        enable_bve: true,
        enable_xor: true,
        gear2_conflict_threshold: 5,
        restart_min_confs: 4,
        ..SolverConfig::default()
    };
    let mut inc = Solver::new(nv, inc_cfg);
    let mut all_clauses: Vec<Vec<Lit>> = Vec::new();
    let mut all_xors: Vec<(Vec<u32>, bool)> = Vec::new();

    for v in 0..6u32 {
        inc.freeze_var(v);
    }

    for round in 0..6 {
        let k = 3 + (round % 3);
        let vs = rng.distinct_vars(nv, k);
        let rhs = rng.coin();
        inc.add_xor(&vs, rhs);
        all_xors.push((vs, rhs));

        for _ in 0..8 {
            let cvs = rng.distinct_vars(nv, 3);
            let cl = vec![
                Lit::from_var(cvs[0], rng.coin()),
                Lit::from_var(cvs[1], rng.coin()),
                Lit::from_var(cvs[2], rng.coin()),
            ];
            inc.add_clause(&cl);
            all_clauses.push(cl);
        }

        let assumps: Vec<Lit> = (0..3u32)
            .map(|_| Lit::from_var(rng.range(6) as u32, rng.coin()))
            .collect();
        let st_inc = inc.solve_with_assumptions(&assumps, budget);

        let mut ref_s = Solver::new(
            nv,
            SolverConfig {
                enable_inproc: false,
                enable_bve: false,
                enable_xor: false,
                ..SolverConfig::default()
            },
        );
        for (vs, rhs) in &all_xors {
            ref_s.add_xor(vs, *rhs);
        }
        for cl in &all_clauses {
            ref_s.add_clause(cl);
        }
        let st_ref = ref_s.solve_with_assumptions(&assumps, budget);
        assert_eq!(st_inc, st_ref, "incremental XOR round {round}: status mismatch");

        if st_inc == SolveStatus::Sat {
            assert!(verify_model(&all_clauses, |l| inc.value(l)));
            for (vs, rhs) in &all_xors {
                assert!(xor_satisfied(vs, *rhs, |l| inc.value(l)));
            }
            for &a in &assumps {
                assert_eq!(inc.value(a), Some(true));
            }
        } else {
            let core = inc.failed_assumptions();
            assert!(core.iter().all(|l| assumps.contains(l)));
            let core_st = ref_s.solve_with_assumptions(core, budget);
            assert_eq!(core_st, SolveStatus::Unsat, "incremental XOR round {round}: unsound core");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: Bit-vector arithmetic (adder miters, multiplier miters & factoring)
// ---------------------------------------------------------------------------

#[test]
fn test_diff_bitvec_adders_and_multipliers() {
    let ext_checker = lrat_check_bin();
    let budget = SolveBudget {
        timeout_ms: Some(15_000),
        ..Default::default()
    };

    // 1. Adder equivalence miters (ripple-carry vs carry-select, UNSAT).
    for &width in &[4usize, 6usize, 8usize] {
        let mut c = Circuit::new();
        let a = c.new_vec(width);
        let b = c.new_vec(width);
        let r = c.add_ripple_adder(&a, &b);
        let s = c.add_carry_select_adder(&a, &b);
        c.assert_outputs_differ(&r, &s);
        let st = cross_check_cnf(
            &format!("adder_eq_{width}b"),
            c.n_vars,
            &c.clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        assert_eq!(st, SolveStatus::Unsat, "{width}-bit adder miter must be UNSAT");
    }

    // 2. Buggy 6-bit adder miter (flip bit 3 of carry-select sum -> SAT counterexample).
    {
        let mut c = Circuit::new();
        let a = c.new_vec(6);
        let b = c.new_vec(6);
        let r = c.add_ripple_adder(&a, &b);
        let mut s = c.add_carry_select_adder(&a, &b);
        let one = c.add_const(true);
        s[3] = c.add_xor(s[3], one);
        c.assert_outputs_differ(&r, &s);
        let st = cross_check_cnf(
            "adder_buggy_6b",
            c.n_vars,
            &c.clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        assert_eq!(st, SolveStatus::Sat);
        let mut solver = Solver::new(c.n_vars, SolverConfig::default());
        for cl in &c.clauses {
            solver.add_clause(cl);
        }
        assert_eq!(solver.solve(budget), SolveStatus::Sat);
        let av = read_bits(&a, |l| solver.value(l));
        let bv = read_bits(&b, |l| solver.value(l));
        let rv = read_bits(&r, |l| solver.value(l));
        let sv = read_bits(&s, |l| solver.value(l));
        assert_eq!(rv, av + bv);
        assert_ne!(rv, sv);
    }

    // 3. Multiplier commutativity miter: mul(a, b) != mul(b, a) (UNSAT).
    for &width in &[3usize, 4usize] {
        let mut c = Circuit::new();
        let a = c.new_vec(width);
        let b = c.new_vec(width);
        let p1 = c.add_multiplier(&a, &b);
        let p2 = c.add_multiplier(&b, &a);
        c.assert_outputs_differ(&p1, &p2);
        let st = cross_check_cnf(
            &format!("mul_comm_{width}x{width}"),
            c.n_vars,
            &c.clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        assert_eq!(st, SolveStatus::Unsat, "{width}x{width} mul commutativity must be UNSAT");
    }

    // 4. Multiplier identity miter: mul(a, 1) != a (UNSAT).
    {
        let mut c = Circuit::new();
        let a = c.new_vec(6);
        let one = c.new_vec(6);
        c.constrain_eq_const(&one, 1);
        let p = c.add_multiplier(&a, &one);
        c.assert_outputs_differ(&p, &a);
        let st = cross_check_cnf(
            "mul_ident_6b",
            c.n_vars,
            &c.clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        assert_eq!(st, SolveStatus::Unsat);
    }

    // 5. Factoring SAT & UNSAT instances (`a >= 2, b >= 2`).
    let fact_cases: &[(usize, u64, SolveStatus)] = &[
        (4, 14, SolveStatus::Sat),    // 2 * 7
        (4, 13, SolveStatus::Unsat),  // prime
        (4, 143, SolveStatus::Sat),   // 11 * 13
        (4, 169, SolveStatus::Sat),   // 13 * 13
        (4, 179, SolveStatus::Unsat), // prime
        (4, 221, SolveStatus::Unsat), // 13 * 17 (17 does not fit in 4 bits)
        (5, 31, SolveStatus::Unsat),  // Mersenne prime
        (5, 253, SolveStatus::Sat),   // 11 * 23
        (5, 961, SolveStatus::Sat),   // 31 * 31
        (6, 1073, SolveStatus::Sat),  // 29 * 37
    ];

    for &(width, target, expected) in fact_cases {
        let mut c = Circuit::new();
        let a = c.new_vec(width);
        let b = c.new_vec(width);
        c.constrain_ge_2(&a);
        c.constrain_ge_2(&b);
        let prod = c.add_multiplier(&a, &b);
        c.constrain_eq_const(&prod, target);
        let st = cross_check_cnf(
            &format!("mul_fact_{width}x{width}_{target}"),
            c.n_vars,
            &c.clauses,
            4,
            50,
            budget,
            &ext_checker,
        );
        assert_eq!(st, expected, "factor {width}x{width}={target} unexpected status");
        if st == SolveStatus::Sat {
            let mut solver = Solver::new(c.n_vars, SolverConfig::default());
            for cl in &c.clauses {
                solver.add_clause(cl);
            }
            assert_eq!(solver.solve(budget), SolveStatus::Sat);
            let av = read_bits(&a, |l| solver.value(l));
            let bv = read_bits(&b, |l| solver.value(l));
            assert!(av >= 2 && bv >= 2 && av * bv == target);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 5: Incremental & assumption-core stress fuzz (30 multi-round sessions)
// ---------------------------------------------------------------------------

#[test]
fn test_diff_30_incremental_assumption_core_sessions() {
    let mut rng = Rng::new(0x1AC2_E3E4_C02E_0030);
    let budget = SolveBudget {
        timeout_ms: Some(15_000),
        ..Default::default()
    };
    let mut sat_rounds = 0usize;
    let mut unsat_rounds = 0usize;
    let mut non_empty_cores = 0usize;

    for session in 0..30 {
        let n_vars = 20 + rng.range(16); // 20..=35
        let n_assump_pool = 6 + rng.range(4); // 6..=9
        let cfg = match session % 3 {
            0 => SolverConfig {
                enable_inproc: true,
                enable_bve: true,
                enable_factor: true,
                enable_congruence: true,
                enable_sweep: false,
                enable_xor: true,
                gear2_conflict_threshold: 10,
                restart_min_confs: 4,
                ..SolverConfig::default()
            },
            1 => SolverConfig {
                enable_inproc: true,
                enable_bve: true,
                enable_factor: false,
                enable_congruence: false,
                enable_sweep: true,
                enable_xor: true,
                gear2_conflict_threshold: 15,
                ..SolverConfig::default()
            },
            _ => SolverConfig {
                enable_inproc: true,
                enable_bve: true,
                enable_factor: true,
                enable_congruence: true,
                enable_sweep: true,
                enable_xor: false,
                restart_min_confs: 5,
                ..SolverConfig::default()
            },
        };

        let mut solver = Solver::new(n_vars, cfg);
        let mut base_clauses: Vec<Vec<Lit>> = Vec::new();
        let mut base_xors: Vec<(Vec<u32>, bool)> = Vec::new();

        // Freeze initial assumption pool (except one var on every 5th session to exercise
        // mid-session `freeze_var` restoration after BVE).
        let defer_freeze_var = if session % 5 == 0 {
            Some((n_assump_pool - 1) as u32)
        } else {
            None
        };
        for v in 0..n_assump_pool as u32 {
            if Some(v) != defer_freeze_var {
                solver.freeze_var(v);
            }
        }

        for round in 0..6 {
            if round == 2 {
                if let Some(dv) = defer_freeze_var {
                    solver.freeze_var(dv);
                }
            }

            // Add random 2/3-SAT clauses (plus occasional tautology or duplicate literal).
            let add_cls = 8 + rng.range(10);
            for ci in 0..add_cls {
                let cl = if ci == 0 && session % 4 == 0 && round == 1 {
                    let v = rng.range(n_vars) as u32;
                    vec![Lit::pos(v), Lit::neg(v)]
                } else if rng.range(4) == 0 {
                    let vs = rng.distinct_vars(n_vars, 2);
                    vec![Lit::from_var(vs[0], rng.coin()), Lit::from_var(vs[1], rng.coin())]
                } else {
                    let vs = rng.distinct_vars(n_vars, 3);
                    vec![
                        Lit::from_var(vs[0], rng.coin()),
                        Lit::from_var(vs[1], rng.coin()),
                        Lit::from_var(vs[2], rng.coin()),
                    ]
                };
                solver.add_clause(&cl);
                base_clauses.push(cl);
            }

            // Mix in incremental XOR constraints.
            let n_new_xors = 1 + rng.range(2);
            for _ in 0..n_new_xors {
                let k = 2 + rng.range(4); // 2..=5
                let vs = rng.distinct_vars(n_vars, k);
                let rhs = rng.coin();
                solver.add_xor(&vs, rhs);
                base_xors.push((vs, rhs));
            }

            // Build assumptions from frozen pool (skipping deferred var before round 2).
            let max_pool = if round < 2 && defer_freeze_var.is_some() {
                n_assump_pool - 1
            } else {
                n_assump_pool
            };
            let n_assumps = 3 + rng.range(4);
            let mut assumps: Vec<Lit> = Vec::with_capacity(n_assumps);
            for _ in 0..n_assumps {
                let v = rng.range(max_pool) as u32;
                assumps.push(Lit::from_var(v, rng.coin()));
            }

            let st = solver.solve_with_assumptions(&assumps, budget);
            assert_ne!(st, SolveStatus::Interrupted, "session {session} round {round}: timeout");

            // Reference clean CDCL solver (no inproc, no XOR engine) for exact ground truth.
            let mut ref_solver = Solver::new(
                n_vars,
                SolverConfig {
                    enable_inproc: false,
                    enable_bve: false,
                    enable_factor: false,
                    enable_congruence: false,
                    enable_sweep: false,
                    enable_xor: false,
                    ..SolverConfig::default()
                },
            );
            for cl in &base_clauses {
                ref_solver.add_clause(cl);
            }
            for (vs, rhs) in &base_xors {
                ref_solver.add_xor(vs, *rhs);
            }

            let ref_st = ref_solver.solve_with_assumptions(&assumps, budget);
            assert_eq!(
                st, ref_st,
                "session {session} round {round}: incremental vs ref status mismatch"
            );

            if st == SolveStatus::Sat {
                sat_rounds += 1;
                assert!(
                    verify_model(&base_clauses, |l| solver.value(l)),
                    "session {session} round {round}: base clause violated"
                );
                for (vs, rhs) in &base_xors {
                    assert!(
                        xor_satisfied(vs, *rhs, |l| solver.value(l)),
                        "session {session} round {round}: base XOR violated"
                    );
                }
                for &a in &assumps {
                    assert_eq!(
                        solver.value(a),
                        Some(true),
                        "session {session} round {round}: assumption {a:?} not satisfied"
                    );
                }
            } else {
                unsat_rounds += 1;
                let core = solver.failed_assumptions();
                if !core.is_empty() {
                    non_empty_cores += 1;
                }
                for &l in core {
                    assert!(
                        assumps.contains(&l),
                        "session {session} round {round}: core lit {l:?} not in assumptions"
                    );
                }
                let core_st = ref_solver.solve_with_assumptions(core, budget);
                assert_eq!(
                    core_st,
                    SolveStatus::Unsat,
                    "session {session} round {round}: failed_assumptions core is SAT!"
                );
            }
        }
    }

    assert!(
        sat_rounds >= 10 && unsat_rounds >= 10 && non_empty_cores >= 5,
        "expected rich coverage: sat={sat_rounds}, unsat={unsat_rounds}, non_empty_cores={non_empty_cores}"
    );
}
