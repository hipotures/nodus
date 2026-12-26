//! Pure-Rust multi-family generalization benchmark suite & runner.
//!
//! Generates deterministic medium-scale CNFs across 5 non-`sat_lns_f2` families:
//! - `3sat`: Random 3-SAT at the phase transition (`m/n ≈ 4.26`).
//! - `php`: Pigeonhole Principle (`PHP(8,7)`, `PHP(9,8)`, `PHP(10,9)`).
//! - `coloring`: Graph coloring (Mycielski triangle-free UNSAT + random graphs).
//! - `tseitin`: Pure-DIMACS 3-regular and 4-regular Tseitin XOR formulas.
//! - `bitvec`: Adder equivalence miter, multiplier commutativity miter, factoring SAT/UNSAT.
//!
//! Writes DIMACS CNFs to `--out-dir` (default `/tmp/nodus-gen-bench`), runs `nodus` 1T,
//! optionally `nodus` portfolio (`--threads <N> --pin <mode>`), and optionally external
//! `--kissat <path>` with timeout, verifies all SAT models and `mismatches = 0`, and
//! prints per-instance and per-family comparison tables.

use nodus::dimacs::{parse_dimacs_file, verify_model};
use nodus::{
    Lit, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver, SolverConfig,
};
use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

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
// Multi-family CNF generators
// ---------------------------------------------------------------------------

struct BenchSpec {
    family: &'static str,
    name: &'static str,
    path: PathBuf,
}

fn write_dimacs(path: &Path, n_vars: usize, clauses: &[Vec<Lit>], comment: &str) -> io::Result<()> {
    let mut out = String::with_capacity(clauses.len() * 16 + comment.len() + 64);
    out.push_str("c ");
    out.push_str(comment);
    out.push('\n');
    let _ = writeln!(out, "p cnf {n_vars} {}", clauses.len());
    for cl in clauses {
        for &l in cl {
            let _ = write!(out, "{} ", l.to_dimacs());
        }
        out.push_str("0\n");
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, out)
}

fn push_xor_clauses(clauses: &mut Vec<Vec<Lit>>, vars: &[u32], rhs: bool) {
    let k = vars.len();
    assert!((1..=4).contains(&k));
    for mask in 0u32..(1u32 << k) {
        let parity = (mask.count_ones() & 1) == 1;
        if parity != rhs {
            let mut cl = Vec::with_capacity(k);
            for (j, &v) in vars.iter().enumerate() {
                cl.push(Lit::from_var(v, ((mask >> j) & 1) == 1));
            }
            clauses.push(cl);
        }
    }
}

fn gen_random_3sat(seed: u64, n_vars: usize, ratio: f64) -> (usize, Vec<Vec<Lit>>) {
    let mut rng = Rng::new(seed);
    let m = ((n_vars as f64) * ratio).round() as usize;
    let mut clauses = Vec::with_capacity(m);
    for _ in 0..m {
        let vs = rng.distinct_vars(n_vars, 3);
        clauses.push(vec![
            Lit::from_var(vs[0], rng.coin()),
            Lit::from_var(vs[1], rng.coin()),
            Lit::from_var(vs[2], rng.coin()),
        ]);
    }
    (n_vars, clauses)
}

fn gen_php(pigeons: usize, holes: usize) -> (usize, Vec<Vec<Lit>>) {
    let n_vars = pigeons * holes;
    let mut clauses = Vec::new();
    for i in 0..pigeons {
        clauses.push((0..holes).map(|j| Lit::pos((i * holes + j) as u32)).collect());
    }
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

fn mycielski_graph(order: usize) -> (usize, Vec<(usize, usize)>) {
    assert!(order >= 2);
    let mut n = 2usize;
    let mut edges = vec![(0usize, 1usize)];
    for _ in 2..order {
        let mut next_edges = edges.clone();
        for &(u, v) in &edges {
            next_edges.push((u, n + v));
            next_edges.push((v, n + u));
        }
        let apex = 2 * n;
        for u in 0..n {
            next_edges.push((n + u, apex));
        }
        n = apex + 1;
        edges = next_edges;
    }
    (n, edges)
}

fn gen_random_graph(seed: u64, n_verts: usize, edge_pct: usize) -> Vec<(usize, usize)> {
    let mut rng = Rng::new(seed);
    let mut edges = Vec::new();
    for u in 0..n_verts {
        for v in (u + 1)..n_verts {
            if rng.range(100) < edge_pct {
                edges.push((u, v));
            }
        }
    }
    edges
}

fn gen_graph_coloring(
    n_verts: usize,
    edges: &[(usize, usize)],
    k_colors: usize,
) -> (usize, Vec<Vec<Lit>>) {
    let n_vars = n_verts * k_colors;
    let mut clauses = Vec::new();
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

fn gen_tseitin_3reg(seed: u64, n_verts: usize, unsat: bool) -> (usize, Vec<Vec<Lit>>) {
    assert!(n_verts >= 6 && n_verts % 2 == 0);
    let mut rng = Rng::new(seed);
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

fn gen_tseitin_4reg(seed: u64, n_verts: usize, unsat: bool) -> (usize, Vec<Vec<Lit>>) {
    assert!(n_verts >= 8 && n_verts % 2 == 0);
    let mut rng = Rng::new(seed);
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(n_verts * 2);

    for u in 0..n_verts {
        let v = (u + 1) % n_verts;
        let e = if u < v { (u, v) } else { (v, u) };
        edge_set.insert(e);
        edges.push(e);
    }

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
// Bit-vector Tseitin circuit builder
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

fn gen_adder_miter(width: usize) -> (usize, Vec<Vec<Lit>>) {
    let mut c = Circuit::new();
    let a = c.new_vec(width);
    let b = c.new_vec(width);
    let r = c.add_ripple_adder(&a, &b);
    let s = c.add_carry_select_adder(&a, &b);
    c.assert_outputs_differ(&r, &s);
    (c.n_vars, c.clauses)
}

fn gen_mul_comm_miter(width: usize) -> (usize, Vec<Vec<Lit>>) {
    let mut c = Circuit::new();
    let a = c.new_vec(width);
    let b = c.new_vec(width);
    let p1 = c.add_multiplier(&a, &b);
    let p2 = c.add_multiplier(&b, &a);
    c.assert_outputs_differ(&p1, &p2);
    (c.n_vars, c.clauses)
}

fn gen_mul_factor(width: usize, target: u64) -> (usize, Vec<Vec<Lit>>) {
    let mut c = Circuit::new();
    let a = c.new_vec(width);
    let b = c.new_vec(width);
    c.constrain_ge_2(&a);
    c.constrain_ge_2(&b);
    let prod = c.add_multiplier(&a, &b);
    c.constrain_eq_const(&prod, target);
    (c.n_vars, c.clauses)
}

fn generate_suite(out_dir: &Path, only: Option<&str>) -> io::Result<Vec<BenchSpec>> {
    let mut specs = Vec::new();
    let mut emit = |family: &'static str,
                    name: &'static str,
                    comment: &str,
                    build: &dyn Fn() -> (usize, Vec<Vec<Lit>>)|
     -> io::Result<()> {
        if let Some(f) = only {
            if !family.contains(f) && !name.contains(f) {
                return Ok(());
            }
        }
        let path = out_dir.join(family).join(format!("{name}.cnf"));
        let (n_vars, clauses) = build();
        write_dimacs(&path, n_vars, &clauses, comment)?;
        specs.push(BenchSpec { family, name, path });
        Ok(())
    };

    // 1. Random 3-SAT phase transition (m/n ≈ 4.26).
    emit("3sat", "3sat_n150_s1", "Random 3-SAT n=150 m/n=4.26 seed=1", &|| {
        gen_random_3sat(0x35A7_0150_0001, 150, 4.26)
    })?;
    emit("3sat", "3sat_n200_s2", "Random 3-SAT n=200 m/n=4.26 seed=2", &|| {
        gen_random_3sat(0x35A7_0200_0002, 200, 4.26)
    })?;
    emit("3sat", "3sat_n240_s3", "Random 3-SAT n=240 m/n=4.26 seed=3", &|| {
        gen_random_3sat(0x35A7_0240_0003, 240, 4.26)
    })?;
    emit("3sat", "3sat_n280_s4", "Random 3-SAT n=280 m/n=4.26 seed=4", &|| {
        gen_random_3sat(0x35A7_0280_0004, 280, 4.26)
    })?;

    // 2. Pigeonhole Principle (UNSAT).
    emit("php", "php_8_7", "PHP(8,7) UNSAT", &|| gen_php(8, 7))?;
    emit("php", "php_9_8", "PHP(9,8) UNSAT", &|| gen_php(9, 8))?;
    emit("php", "php_10_9", "PHP(10,9) UNSAT", &|| gen_php(10, 9))?;

    // 3. Graph Coloring (Mycielski triangle-free UNSAT + random graphs).
    emit("coloring", "myciel4_k3", "Mycielski M4 k=3 UNSAT", &|| {
        let (nv, e) = mycielski_graph(4);
        gen_graph_coloring(nv, &e, 3)
    })?;
    emit("coloring", "myciel5_k4", "Mycielski M5 k=4 UNSAT", &|| {
        let (nv, e) = mycielski_graph(5);
        gen_graph_coloring(nv, &e, 4)
    })?;
    emit("coloring", "rand_n36_k3", "Random graph n=36 p=14% k=3", &|| {
        let e = gen_random_graph(0xC010_0036_0003, 36, 14);
        gen_graph_coloring(36, &e, 3)
    })?;
    emit("coloring", "rand_n45_k4", "Random graph n=45 p=20% k=4", &|| {
        let e = gen_random_graph(0xC010_0045_0004, 45, 20);
        gen_graph_coloring(45, &e, 4)
    })?;

    // 4. Tseitin XOR graphs (pure DIMACS).
    emit("tseitin", "3reg_v120_uns", "3-regular Tseitin 120 verts UNSAT", &|| {
        gen_tseitin_3reg(0x75E1_0120_0001, 120, true)
    })?;
    emit("tseitin", "3reg_v200_uns", "3-regular Tseitin 200 verts UNSAT", &|| {
        gen_tseitin_3reg(0x75E1_0200_0002, 200, true)
    })?;
    emit("tseitin", "3reg_v200_sat", "3-regular Tseitin 200 verts SAT", &|| {
        gen_tseitin_3reg(0x75E1_0200_0003, 200, false)
    })?;
    emit("tseitin", "4reg_v80_uns", "4-regular Tseitin 80 verts UNSAT", &|| {
        gen_tseitin_4reg(0x75E1_0080_0004, 80, true)
    })?;

    // 5. Bit-vector arithmetic (adder & multiplier miters + factoring).
    emit("bitvec", "add_eq_16b", "16-bit ripple vs carry-select adder miter UNSAT", &|| {
        gen_adder_miter(16)
    })?;
    emit("bitvec", "mul_comm_6x6", "6x6 multiplier commutativity miter UNSAT", &|| {
        gen_mul_comm_miter(6)
    })?;
    emit("bitvec", "mul_fact_7x7_sat", "7x7 factoring 113*127=14351 SAT", &|| {
        gen_mul_factor(7, 113 * 127)
    })?;
    emit("bitvec", "mul_fact_7x7_uns", "7x7 factoring Mersenne prime 8191 UNSAT", &|| {
        gen_mul_factor(7, 8191)
    })?;
    emit("bitvec", "mul_fact_8x8_sat", "8x8 factoring 241*251=60491 SAT", &|| {
        gen_mul_factor(8, 241 * 251)
    })?;

    Ok(specs)
}

// ---------------------------------------------------------------------------
// Runner & reporting
// ---------------------------------------------------------------------------

fn status_tag(st: SolveStatus) -> &'static str {
    match st {
        SolveStatus::Sat => "SAT",
        SolveStatus::Unsat => "UNS",
        SolveStatus::Interrupted => "TO!",
    }
}

fn run_kissat(kissat_bin: &str, path: &Path, timeout_s: u64) -> (SolveStatus, f64, u64) {
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .arg(format!("{timeout_s}s"))
        .arg(kissat_bin)
        .arg(path)
        .output()
        .expect("failed to execute kissat");
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let status = match out.status.code().unwrap_or(124) {
        10 => SolveStatus::Sat,
        20 => SolveStatus::Unsat,
        _ => SolveStatus::Interrupted,
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut confs = 0u64;
    for line in stdout.lines() {
        if line.starts_with("c conflicts:") {
            if let Some(tok) = line.split_whitespace().nth(2) {
                if let Ok(c) = tok.parse::<u64>() {
                    confs = c;
                }
            }
        }
    }
    (status, wall_ms, confs)
}

#[derive(Default)]
struct FamilyAgg {
    family: String,
    count: usize,
    sat: usize,
    unsat: usize,
    to_1t: usize,
    to_pt: usize,
    to_k: usize,
    ms_1t: f64,
    ms_pt: f64,
    ms_k: f64,
    mismatches: usize,
}

fn print_usage() {
    eprintln!(
        "Usage: nodus-gen-bench [OPTIONS]\n\
         \n\
         Options:\n\
         \x20 --out-dir <path>           Output directory for generated CNFs (default: /tmp/nodus-gen-bench)\n\
         \x20 --timeout-s <N>            Per-instance solver timeout in seconds (default: 10)\n\
         \x20 --threads <N>              Also run N-thread PortfolioSolver when N > 1 (default: 1)\n\
         \x20 --pin <off|ccd0|physical>  CPU pinning mode for portfolio run (default: off)\n\
         \x20 --kissat <path>            Optional external kissat binary for comparison\n\
         \x20 --only <substr>            Filter generated instances by family or name substring\n\
         \x20 --no-xor                   Disable native XOR solver in nodus\n\
         \x20 --sym-break                Enable static 1-WL symmetry breaking (1T & Portfolio)\n\
         \x20 --gen-only                 Generate CNFs and exit without solving\n\
         \x20 -h, --help                 Show this help message"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = PathBuf::from("/tmp/nodus-gen-bench");
    let mut timeout_s = 10u64;
    let mut threads = 1usize;
    let mut pin = PinMode::Off;
    let mut kissat_bin: Option<String> = None;
    let mut only: Option<String> = None;
    let mut enable_xor = true;
    let mut sym_break = false;
    let mut gen_only = false;

    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            print_usage();
            return;
        } else if arg == "--out-dir" && i + 1 < args.len() {
            out_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--out-dir=") {
            out_dir = PathBuf::from(val);
            i += 1;
        } else if arg == "--timeout-s" && i + 1 < args.len() {
            timeout_s = args[i + 1].parse().expect("invalid --timeout-s");
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--timeout-s=") {
            timeout_s = val.parse().expect("invalid --timeout-s");
            i += 1;
        } else if arg == "--threads" && i + 1 < args.len() {
            threads = args[i + 1].parse::<usize>().expect("invalid --threads").max(1);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--threads=") {
            threads = val.parse::<usize>().expect("invalid --threads").max(1);
            i += 1;
        } else if arg == "--pin" && i + 1 < args.len() {
            pin = PinMode::parse(&args[i + 1]).expect("invalid --pin (off|ccd0|physical)");
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--pin=") {
            pin = PinMode::parse(val).expect("invalid --pin (off|ccd0|physical)");
            i += 1;
        } else if arg == "--kissat" && i + 1 < args.len() {
            kissat_bin = Some(args[i + 1].clone());
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--kissat=") {
            kissat_bin = Some(val.to_string());
            i += 1;
        } else if arg == "--only" && i + 1 < args.len() {
            only = Some(args[i + 1].clone());
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--only=") {
            only = Some(val.to_string());
            i += 1;
        } else if arg == "--no-xor" {
            enable_xor = false;
            i += 1;
        } else if arg == "--xor" {
            enable_xor = true;
            i += 1;
        } else if arg == "--sym-break" {
            sym_break = true;
            i += 1;
        } else if arg == "--gen-only" {
            gen_only = true;
            i += 1;
        } else {
            eprintln!("Unknown argument: {arg}");
            print_usage();
            std::process::exit(1);
        }
    }

    let specs =
        generate_suite(&out_dir, only.as_deref()).expect("failed to generate benchmark CNFs");
    if specs.is_empty() {
        eprintln!("No benchmark instances matched filter.");
        std::process::exit(1);
    }

    println!(
        "Generated {} CNFs in {} | xor={} sym_break={} timeout={}s threads={} pin={:?} kissat={}",
        specs.len(),
        out_dir.display(),
        enable_xor,
        sym_break,
        timeout_s,
        threads,
        pin,
        kissat_bin.as_deref().unwrap_or("none")
    );
    if gen_only {
        return;
    }

    let run_pt = threads > 1;
    let has_k = kissat_bin.is_some();

    let mut header = format!(
        "{:<26} {:>5} {:>6} | {:>4} {:>9} {:>8}",
        "family/instance", "vars", "cls", "1T", "1T_ms", "1T_conf"
    );
    if run_pt {
        let _ = write!(
            header,
            " | {:>4} {:>9} {:>8}",
            format!("{threads}T"),
            "PT_ms",
            "PT_conf"
        );
    }
    if has_k {
        let _ = write!(header, " | {:>4} {:>9} {:>8} | {:>6}", "kis", "k_ms", "k_conf", "1T/k");
        if run_pt {
            let _ = write!(header, " {:>6}", "PT/k");
        }
    }
    let sep_len = header.len();
    println!("{header}");
    println!("{}", "-".repeat(sep_len));

    let budget = SolveBudget {
        timeout_ms: Some(timeout_s * 1000),
        ..Default::default()
    };
    let base_cfg = SolverConfig {
        enable_xor,
        enable_sym_break: sym_break,
        ..SolverConfig::default()
    };

    let mut families: Vec<FamilyAgg> = Vec::new();
    let mut total_mismatches = 0usize;

    for spec in &specs {
        let inst = parse_dimacs_file(&spec.path).expect("failed to parse generated CNF");

        // 1T run.
        let t0 = Instant::now();
        let (sym_n_vars, sym_clauses) = if sym_break {
            let sym = nodus::sat_sym::break_symmetries(inst.n_vars, &inst.clauses);
            (sym.n_vars, sym.clauses)
        } else {
            (inst.n_vars, Vec::new())
        };
        let mut s1 = Solver::new(sym_n_vars, base_cfg);
        for cl in &inst.clauses {
            s1.add_clause(cl);
        }
        for cl in &sym_clauses {
            s1.add_clause(cl);
        }
        let st1 = s1.solve(budget);
        let ms1 = t0.elapsed().as_secs_f64() * 1e3;
        let stats1 = s1.stats();
        if st1 == SolveStatus::Sat {
            let model_1t: Vec<Option<bool>> = (0..inst.n_vars)
                .map(|v| s1.value(Lit::pos(v as u32)))
                .collect();
            assert!(
                verify_model(&inst.clauses, |l| {
                    model_1t
                        .get(l.var_idx())
                        .copied()
                        .flatten()
                        .map(|val| val ^ l.is_neg())
                }),
                "INVALID 1T MODEL on {:?}",
                spec.path
            );
        }

        // Optional NT portfolio run.
        let mut stp = SolveStatus::Interrupted;
        let mut msp = 0.0f64;
        let mut confsp = 0u64;
        if run_pt {
            let tp = Instant::now();
            let mut ps = PortfolioSolver::new(
                inst.n_vars,
                PortfolioConfig {
                    threads,
                    pin,
                    base_config: base_cfg,
                },
            );
            for cl in &inst.clauses {
                ps.add_clause(cl);
            }
            stp = ps.solve(budget);
            msp = tp.elapsed().as_secs_f64() * 1e3;
            confsp = ps.stats().conflicts;
            if stp == SolveStatus::Sat {
                assert!(
                    verify_model(&inst.clauses, |l| ps.value(l)),
                    "INVALID {threads}T MODEL on {:?}",
                    spec.path
                );
            }
        }

        // Optional Kissat run.
        let (stk, msk, confsk) = if let Some(ref kbin) = kissat_bin {
            run_kissat(kbin, &spec.path, timeout_s)
        } else {
            (SolveStatus::Interrupted, 0.0, 0)
        };

        // Cross-check statuses for mismatches.
        let mut row_mismatch = false;
        if run_pt
            && st1 != SolveStatus::Interrupted
            && stp != SolveStatus::Interrupted
            && st1 != stp
        {
            row_mismatch = true;
            eprintln!("MISMATCH on {}/{}: 1T={st1:?} {threads}T={stp:?}", spec.family, spec.name);
        }
        if has_k
            && st1 != SolveStatus::Interrupted
            && stk != SolveStatus::Interrupted
            && st1 != stk
        {
            row_mismatch = true;
            eprintln!("MISMATCH on {}/{}: 1T={st1:?} kissat={stk:?}", spec.family, spec.name);
        }
        if has_k
            && run_pt
            && stp != SolveStatus::Interrupted
            && stk != SolveStatus::Interrupted
            && stp != stk
        {
            row_mismatch = true;
            eprintln!(
                "MISMATCH on {}/{}: {threads}T={stp:?} kissat={stk:?}",
                spec.family, spec.name
            );
        }
        if row_mismatch {
            total_mismatches += 1;
        }

        // Print row.
        let label = format!("{}/{}", spec.family, spec.name);
        let mut row = format!(
            "{:<26} {:>5} {:>6} | {:>4} {:>8.1}ms {:>8}",
            label,
            inst.n_vars,
            inst.clauses.len(),
            status_tag(st1),
            ms1,
            stats1.conflicts
        );
        if run_pt {
            let _ = write!(row, " | {:>4} {:>8.1}ms {:>8}", status_tag(stp), msp, confsp);
        }
        if has_k {
            let _ = write!(
                row,
                " | {:>4} {:>8.1}ms {:>8} | {:>5.2}x",
                status_tag(stk),
                msk,
                confsk,
                ms1 / msk.max(0.01)
            );
            if run_pt {
                let _ = write!(row, " {:>5.2}x", msp / msk.max(0.01));
            }
        }
        println!("{row}");

        // Aggregate per family.
        let fam = if let Some(pos) = families.iter().position(|f| f.family == spec.family) {
            &mut families[pos]
        } else {
            families.push(FamilyAgg {
                family: spec.family.to_string(),
                ..Default::default()
            });
            families.last_mut().unwrap()
        };
        fam.count += 1;
        fam.ms_1t += ms1;
        fam.ms_pt += msp;
        fam.ms_k += msk;
        if st1 == SolveStatus::Interrupted {
            fam.to_1t += 1;
        }
        if run_pt && stp == SolveStatus::Interrupted {
            fam.to_pt += 1;
        }
        if has_k && stk == SolveStatus::Interrupted {
            fam.to_k += 1;
        }
        let known = if st1 != SolveStatus::Interrupted {
            st1
        } else if run_pt && stp != SolveStatus::Interrupted {
            stp
        } else {
            stk
        };
        match known {
            SolveStatus::Sat => fam.sat += 1,
            SolveStatus::Unsat => fam.unsat += 1,
            SolveStatus::Interrupted => {}
        }
        if row_mismatch {
            fam.mismatches += 1;
        }
    }

    // Per-family summary table.
    println!("{}", "=".repeat(sep_len));
    let mut fh = format!(
        "{:<12} {:>3} {:>9} | {:>10} {:>4}",
        "family", "n", "sat/u/to1", "1T_ms", "mism"
    );
    if run_pt {
        let _ = write!(fh, " | {:>10} {:>4}", format!("{threads}T_ms"), "toPT");
    }
    if has_k {
        let _ = write!(fh, " | {:>10} {:>4} | {:>6}", "k_ms", "toK", "1T/k");
        if run_pt {
            let _ = write!(fh, " {:>6}", "PT/k");
        }
    }
    println!("{fh}");
    println!("{}", "-".repeat(fh.len()));

    let mut tot = FamilyAgg::default();
    for fam in &families {
        let mut line = format!(
            "{:<12} {:>3} {:>2}/{:>2}/{:>2} | {:>9.1}ms {:>4}",
            fam.family, fam.count, fam.sat, fam.unsat, fam.to_1t, fam.ms_1t, fam.mismatches
        );
        if run_pt {
            let _ = write!(line, " | {:>9.1}ms {:>4}", fam.ms_pt, fam.to_pt);
        }
        if has_k {
            let _ = write!(
                line,
                " | {:>9.1}ms {:>4} | {:>5.2}x",
                fam.ms_k,
                fam.to_k,
                fam.ms_1t / fam.ms_k.max(0.01)
            );
            if run_pt {
                let _ = write!(line, " {:>5.2}x", fam.ms_pt / fam.ms_k.max(0.01));
            }
        }
        println!("{line}");

        tot.count += fam.count;
        tot.sat += fam.sat;
        tot.unsat += fam.unsat;
        tot.to_1t += fam.to_1t;
        tot.to_pt += fam.to_pt;
        tot.to_k += fam.to_k;
        tot.ms_1t += fam.ms_1t;
        tot.ms_pt += fam.ms_pt;
        tot.ms_k += fam.ms_k;
        tot.mismatches += fam.mismatches;
    }
    println!("{}", "-".repeat(fh.len()));
    let mut tline = format!(
        "{:<12} {:>3} {:>2}/{:>2}/{:>2} | {:>9.1}ms {:>4}",
        "TOTAL", tot.count, tot.sat, tot.unsat, tot.to_1t, tot.ms_1t, total_mismatches
    );
    if run_pt {
        let _ = write!(tline, " | {:>9.1}ms {:>4}", tot.ms_pt, tot.to_pt);
    }
    if has_k {
        let _ = write!(
            tline,
            " | {:>9.1}ms {:>4} | {:>5.2}x",
            tot.ms_k,
            tot.to_k,
            tot.ms_1t / tot.ms_k.max(0.01)
        );
        if run_pt {
            let _ = write!(tline, " {:>5.2}x", tot.ms_pt / tot.ms_k.max(0.01));
        }
    }
    println!("{tline}");

    if total_mismatches > 0 {
        std::process::exit(2);
    }
}
