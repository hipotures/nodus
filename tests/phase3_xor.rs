//! Phase 3 unit, AVX-512 equivalence, randomized fuzz, and Tseitin/GF(2) XOR tests.

use nodus::dimacs::verify_model;
use nodus::sat_xor::{
    AlignedBlock512, XorEq, extract_xors_from_clauses, xor_rows, xor_rows_scalar,
};
use nodus::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::env;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.range(i + 1);
            slice.swap(i, j);
        }
    }
}

fn find_kissat() -> PathBuf {
    let home = env::var("HOME").expect("HOME not set");
    let p = PathBuf::from(home).join("bin/kissat");
    assert!(p.exists(), "kissat binary not found at {}", p.display());
    p
}

fn solve_with_kissat(kissat: &PathBuf, n_vars: usize, clauses: &[Vec<Lit>]) -> SolveStatus {
    let mut dimacs = String::with_capacity(clauses.len() * 16 + 32);
    dimacs.push_str(&format!("p cnf {} {}\n", n_vars, clauses.len()));
    for cl in clauses {
        for &l in cl {
            dimacs.push_str(&format!("{} ", l.to_dimacs()));
        }
        dimacs.push_str("0\n");
    }
    let mut child = Command::new(kissat)
        .arg("-q")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to spawn kissat");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(dimacs.as_bytes())
        .unwrap();
    let status = child.wait().unwrap();
    match status.code() {
        Some(10) => SolveStatus::Sat,
        Some(20) => SolveStatus::Unsat,
        other => panic!("unexpected kissat exit code: {:?}", other),
    }
}

/// Encode `vars[0] ^ ... ^ vars[k-1] = rhs` (k in 1..=4) into `2^(k-1)` clauses.
fn push_xor_clauses(clauses: &mut Vec<Vec<Lit>>, vars: &[u32], rhs: bool) {
    let k = vars.len();
    assert!(k >= 1 && k <= 4);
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

#[test]
fn test_dimacs_xor_extraction_3var_and_4var() {
    let mut rng = Rng::new(0x5050_3434_9999);
    let mut clauses: Vec<Vec<Lit>> = Vec::new();

    // 3-var XOR: v2 ^ v5 ^ v9 = true
    push_xor_clauses(&mut clauses, &[9, 2, 5], true);
    // 3-var XOR: v0 ^ v1 ^ v2 = false
    push_xor_clauses(&mut clauses, &[1, 0, 2], false);
    // 4-var XOR: v3 ^ v4 ^ v7 ^ v8 = true
    push_xor_clauses(&mut clauses, &[8, 3, 7, 4], true);
    // 4-var XOR: v10 ^ v11 ^ v12 ^ v13 = false
    push_xor_clauses(&mut clauses, &[12, 10, 13, 11], false);
    // Incomplete 3-var noise (only 3 clauses out of 4) — must NOT be extracted.
    clauses.push(vec![Lit::pos(20), Lit::pos(21), Lit::pos(22)]);
    clauses.push(vec![Lit::neg(20), Lit::neg(21), Lit::pos(22)]);
    clauses.push(vec![Lit::neg(20), Lit::pos(21), Lit::neg(22)]);

    // Shuffle clauses and literal order within each clause.
    for cl in &mut clauses {
        rng.shuffle(cl);
    }
    rng.shuffle(&mut clauses);

    let raw: Vec<Vec<u32>> = clauses
        .iter()
        .map(|cl| cl.iter().map(|l| l.code()).collect())
        .collect();
    let (mut eqs, contra) = extract_xors_from_clauses(raw.iter().map(|c| c.as_slice()));
    assert!(!contra);
    eqs.sort_by(|a, b| a.vars.cmp(&b.vars));

    assert_eq!(
        eqs,
        vec![
            XorEq {
                vars: vec![0, 1, 2],
                rhs: false
            },
            XorEq {
                vars: vec![2, 5, 9],
                rhs: true
            },
            XorEq {
                vars: vec![3, 4, 7, 8],
                rhs: true
            },
            XorEq {
                vars: vec![10, 11, 12, 13],
                rhs: false
            },
        ]
    );

    // Adding contradictory 3-var XOR over (0, 1, 2) with rhs=true must detect contradiction.
    let mut bad = clauses.clone();
    push_xor_clauses(&mut bad, &[0, 1, 2], true);
    let raw_bad: Vec<Vec<u32>> = bad
        .iter()
        .map(|cl| cl.iter().map(|l| l.code()).collect())
        .collect();
    let (_, contra2) = extract_xors_from_clauses(raw_bad.iter().map(|c| c.as_slice()));
    assert!(contra2);
}

#[test]
fn test_avx512_vs_scalar_xor_rows_equivalence() {
    assert_eq!(std::mem::align_of::<AlignedBlock512>(), 64);
    let mut rng = Rng::new(0xA512_F2F2_7950);

    for &n_blocks in &[1usize, 2, 3, 7, 16] {
        let mut a_scalar = vec![AlignedBlock512::default(); n_blocks];
        let mut b = vec![AlignedBlock512::default(); n_blocks];
        for i in 0..n_blocks {
            for k in 0..8 {
                a_scalar[i].0[k] = rng.next_u64();
                b[i].0[k] = rng.next_u64();
            }
        }
        let mut a_simd = a_scalar.clone();
        xor_rows_scalar(&mut a_scalar, &b);
        xor_rows(&mut a_simd, &b);
        assert_eq!(a_scalar, a_simd, "AVX-512 vs scalar mismatch at n_blocks={n_blocks}");
    }
}

#[test]
fn fuzz_200_mixed_3sat_and_xor_against_kissat() {
    let kissat = find_kissat();
    let mut rng = Rng::new(0x3030_F2F2_2026_0003u64);
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    // 100 pure-DIMACS mixed 3-SAT + 3-var/4-var XOR-CNF instances with aggressive Gear-2 threshold.
    for case in 0..100 {
        let n_vars = 22 + rng.range(18); // 22..39 vars
        let mut clauses = Vec::new();
        let n_xors = (n_vars as f64 * (0.55 + (case % 6) as f64 * 0.08)) as usize;
        for _ in 0..n_xors {
            let k = if rng.bool() { 3 } else { 4 };
            let mut vars = Vec::with_capacity(k);
            while vars.len() < k {
                let v = rng.range(n_vars) as u32;
                if !vars.contains(&v) {
                    vars.push(v);
                }
            }
            push_xor_clauses(&mut clauses, &vars, rng.bool());
        }
        let n_3sat = rng.range(n_vars * 2);
        for _ in 0..n_3sat {
            clauses.push(vec![
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
            ]);
        }

        let cfg = SolverConfig {
            enable_inproc: true,
            enable_xor: true,
            gear2_conflict_threshold: 5,
            ..Default::default()
        };
        let mut solver = Solver::new(n_vars, cfg);
        for cl in &clauses {
            solver.add_clause(cl);
        }
        let n_res = solver.solve(SolveBudget::default());
        let k_res = solve_with_kissat(&kissat, n_vars, &clauses);
        assert_eq!(n_res, k_res, "pure-DIMACS XOR mismatch on case {case}");
        if n_res == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(
                verify_model(&clauses, |l| solver.value(l)),
                "invalid model on pure-DIMACS XOR case {case}"
            );
        } else {
            unsat_cnt += 1;
        }
    }

    // 100 explicit `add_xor` (arity 3..6) + 3-SAT instances cross-checked via CNF encoding in Kissat.
    for case in 0..100 {
        let n_vars = 20 + rng.range(16);
        let mut xors: Vec<(Vec<u32>, bool)> = Vec::new();
        let mut sat_clauses: Vec<Vec<Lit>> = Vec::new();

        let n_xors = (n_vars as f64 * (0.6 + (case % 5) as f64 * 0.1)) as usize;
        for _ in 0..n_xors {
            let k = 3 + rng.range(4); // 3..6
            let mut vars = Vec::with_capacity(k);
            while vars.len() < k {
                let v = rng.range(n_vars) as u32;
                if !vars.contains(&v) {
                    vars.push(v);
                }
            }
            xors.push((vars, rng.bool()));
        }
        for _ in 0..rng.range(n_vars) {
            sat_clauses.push(vec![
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
            ]);
        }

        // Solve with Nodus native `add_xor`.
        let mut solver = Solver::new(n_vars, SolverConfig::default());
        for (vars, rhs) in &xors {
            solver.add_xor(vars, *rhs);
        }
        for cl in &sat_clauses {
            solver.add_clause(cl);
        }
        let n_res = solver.solve(SolveBudget::default());

        // Build equivalent CNF for Kissat.
        let mut k_vars = n_vars;
        let mut k_clauses = sat_clauses.clone();
        for (vars, rhs) in &xors {
            let mut cur = vars.clone();
            while cur.len() > 4 {
                let aux = k_vars as u32;
                k_vars += 1;
                push_xor_clauses(&mut k_clauses, &[cur[0], cur[1], cur[2], aux], false);
                let mut next = vec![aux];
                next.extend_from_slice(&cur[3..]);
                cur = next;
            }
            push_xor_clauses(&mut k_clauses, &cur, *rhs);
        }
        let k_res = solve_with_kissat(&kissat, k_vars, &k_clauses);
        assert_eq!(n_res, k_res, "explicit add_xor mismatch on case {case}");
        if n_res == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(verify_model(&sat_clauses, |l| solver.value(l)));
            for (vars, rhs) in &xors {
                let par = vars
                    .iter()
                    .fold(false, |acc, &v| acc ^ solver.value(Lit::pos(v)).unwrap());
                assert_eq!(par, *rhs, "explicit XOR violated on case {case}");
            }
        } else {
            unsat_cnt += 1;
        }
    }

    assert!(sat_cnt > 30 && unsat_cnt > 30);
}

/// Generate a pure-DIMACS Tseitin formula on a 3-regular graph with `n_verts` vertices (even).
/// Each edge is a Boolean variable; each vertex enforces parity of its 3 incident edges.
/// If `unsat == true`, total vertex charge is odd -> UNSAT (exponentially hard for plain CDCL!).
fn gen_tseitin_3reg_dimacs(rng: &mut Rng, n_verts: usize, unsat: bool) -> (usize, Vec<Vec<Lit>>) {
    assert!(n_verts % 2 == 0 && n_verts >= 6);
    // Build a simple 3-regular graph: Hamiltonian cycle + random chord matching.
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
    for u in 0..n_verts {
        let charge = if u + 1 < n_verts {
            let c = rng.bool();
            total_charge ^= c;
            c
        } else {
            if unsat { !total_charge } else { total_charge }
        };
        push_xor_clauses(&mut clauses, &adj[u], charge);
    }
    (n_edges as usize, clauses)
}

#[test]
fn test_tseitin_pure_dimacs_sat_and_unsat() {
    let mut rng = Rng::new(0x75E1_7111_0001);

    // 100-vertex 3-regular UNSAT Tseitin (150 vars, 400 clauses):
    // Exponentially hard for CDCL without Gauss-Jordan, instant with Gear-2 XOR extraction!
    let (n_vars, clauses) = gen_tseitin_3reg_dimacs(&mut rng, 100, true);
    let mut solver = Solver::new(n_vars, SolverConfig::default());
    for cl in &clauses {
        solver.add_clause(cl);
    }
    let st = solver.solve(SolveBudget {
        timeout_ms: Some(5000),
        ..Default::default()
    });
    assert_eq!(st, SolveStatus::Unsat);
    let stats = solver.stats();
    assert!(
        stats.xor_extracted_eqs >= 100 && stats.xor_components >= 1,
        "expected XOR extraction on Tseitin, got stats={stats:?}"
    );
    assert!(
        stats.conflicts <= 2000,
        "expected instant RREF UNSAT right after Gear-2 entry, got {} conflicts",
        stats.conflicts
    );

    // 100-vertex 3-regular SAT Tseitin: must find a valid model satisfying all 400 clauses!
    let (n_vars_s, clauses_s) = gen_tseitin_3reg_dimacs(&mut rng, 100, false);
    let mut solver_s = Solver::new(n_vars_s, SolverConfig::default());
    for cl in &clauses_s {
        solver_s.add_clause(cl);
    }
    let st_s = solver_s.solve(SolveBudget {
        timeout_ms: Some(5000),
        ..Default::default()
    });
    assert_eq!(st_s, SolveStatus::Sat);
    assert!(verify_model(&clauses_s, |l| solver_s.value(l)));
}
