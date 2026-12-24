//! Phase 1 unit, incremental assumption, XOR encoding, and randomized fuzz tests
//! cross-checked against Kissat.

use nodus::dimacs::verify_model;
use nodus::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::env;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Deterministic xorshift64* PRNG (zero dependencies).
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

fn gen_random_3sat(rng: &mut Rng, n_vars: usize, n_clauses: usize) -> Vec<Vec<Lit>> {
    let mut clauses = Vec::with_capacity(n_clauses);
    for _ in 0..n_clauses {
        let mut cl = Vec::with_capacity(3);
        for _ in 0..3 {
            let v = rng.range(n_vars) as u32;
            cl.push(Lit::from_var(v, rng.bool()));
        }
        clauses.push(cl);
    }
    clauses
}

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

fn gen_random_xor_cnf(rng: &mut Rng, n_vars: usize, n_xors: usize, n_extra_3sat: usize) -> Vec<Vec<Lit>> {
    let mut clauses = Vec::new();
    for _ in 0..n_xors {
        let k = 2 + rng.range(3); // 2, 3, or 4
        let mut vars = Vec::with_capacity(k);
        while vars.len() < k {
            let v = rng.range(n_vars) as u32;
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
        let rhs = rng.bool();
        push_xor_clauses(&mut clauses, &vars, rhs);
    }
    clauses.extend(gen_random_3sat(rng, n_vars, n_extra_3sat));
    clauses
}

#[test]
fn fuzz_200_random_3sat_and_xor_against_kissat() {
    let kissat = find_kissat();
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABEu64);
    let mut sat_count = 0usize;
    let mut unsat_count = 0usize;

    // 120 random 3-SAT instances around phase transition (ratio ~4.0..4.6)
    for case in 0..120 {
        let n_vars = 25 + rng.range(35); // 25..59 vars
        let ratio = 3.8 + (case % 10) as f64 * 0.1;
        let n_clauses = (n_vars as f64 * ratio) as usize;
        let clauses = gen_random_3sat(&mut rng, n_vars, n_clauses);

        let mut solver = Solver::new(n_vars, SolverConfig::default());
        for cl in &clauses {
            solver.add_clause(cl);
        }
        let n_res = solver.solve(SolveBudget::default());
        let k_res = solve_with_kissat(&kissat, n_vars, &clauses);
        assert_eq!(n_res, k_res, "3-SAT mismatch on case {case}");
        if n_res == SolveStatus::Sat {
            sat_count += 1;
            assert!(
                verify_model(&clauses, |l| solver.value(l)),
                "invalid 3-SAT model on case {case}"
            );
        } else {
            unsat_count += 1;
        }
    }

    // 100 random XOR-encoded + 3-SAT hybrid instances
    for case in 0..100 {
        let n_vars = 18 + rng.range(22); // 18..39 vars
        let n_xors = (n_vars as f64 * (0.65 + (case % 6) as f64 * 0.08)) as usize;
        let n_3sat = rng.range(n_vars);
        let clauses = gen_random_xor_cnf(&mut rng, n_vars, n_xors, n_3sat);

        let mut solver = Solver::new(n_vars, SolverConfig::default());
        for cl in &clauses {
            solver.add_clause(cl);
        }
        let n_res = solver.solve(SolveBudget::default());
        let k_res = solve_with_kissat(&kissat, n_vars, &clauses);
        assert_eq!(n_res, k_res, "XOR-CNF mismatch on case {case}");
        if n_res == SolveStatus::Sat {
            sat_count += 1;
            assert!(
                verify_model(&clauses, |l| solver.value(l)),
                "invalid XOR-CNF model on case {case}"
            );
        } else {
            unsat_count += 1;
        }
    }

    assert!(sat_count > 30 && unsat_count > 30, "expected both SAT and UNSAT cases");
}

#[test]
fn test_incremental_assumptions_and_failed_core() {
    // Chain: x0 => x1 => x2, and x3 => ~x2.
    // Clauses: (~x0 v x1), (~x1 v x2), (~x3 v ~x2), (x4 v x5)
    let mut solver = Solver::new(6, SolverConfig::default());
    let x: Vec<Lit> = (0..6).map(Lit::pos).collect();
    solver.add_clause(&[!x[0], x[1]]);
    solver.add_clause(&[!x[1], x[2]]);
    solver.add_clause(&[!x[3], !x[2]]);
    solver.add_clause(&[x[4], x[5]]);

    // Assuming x0, x4, x3 should be UNSAT with failed core subset of {x0, x3} (not x4).
    let st = solver.solve_with_assumptions(&[x[0], x[4], x[3]], SolveBudget::default());
    assert_eq!(st, SolveStatus::Unsat);
    let core = solver.failed_assumptions().to_vec();
    assert!(core.contains(&x[0]) && core.contains(&x[3]), "core={core:?}");
    assert!(!core.contains(&x[4]), "irrelevant assumption x4 in core={core:?}");

    // Solver must remain usable after assumption-induced UNSAT!
    let st2 = solver.solve_with_assumptions(&[x[0], !x[3]], SolveBudget::default());
    assert_eq!(st2, SolveStatus::Sat);
    assert_eq!(solver.value(x[0]), Some(true));
    assert_eq!(solver.value(x[1]), Some(true));
    assert_eq!(solver.value(x[2]), Some(true));
    assert_eq!(solver.value(x[3]), Some(false));

    // Add a permanent clause (~x0 v ~x4) and test again.
    solver.add_clause(&[!x[0], !x[4]]);
    let st3 = solver.solve_with_assumptions(&[x[0], x[4]], SolveBudget::default());
    assert_eq!(st3, SolveStatus::Unsat);
    let core3 = solver.failed_assumptions();
    assert!(core3.contains(&x[0]) && core3.contains(&x[4]));

    // Plain solve must still be SAT.
    let st4 = solver.solve(SolveBudget::default());
    assert_eq!(st4, SolveStatus::Sat);
}

#[test]
fn test_add_xor_api_long_and_short() {
    // System:
    // v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 = 1
    // v0 ^ v1 ^ v2 = 0
    // v3 ^ v4 ^ v5 = 1  -> consistent (SAT)
    let mut s = Solver::new(6, SolverConfig::default());
    s.add_xor(&[0, 1, 2, 3, 4, 5], true);
    s.add_xor(&[0, 1, 2], false);
    s.add_xor(&[3, 4, 5], true);
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
    let vals: Vec<bool> = (0..6).map(|v| s.value(Lit::pos(v)).unwrap()).collect();
    assert_eq!(vals.iter().fold(false, |a, &b| a ^ b), true);
    assert_eq!(vals[0] ^ vals[1] ^ vals[2], false);
    assert_eq!(vals[3] ^ vals[4] ^ vals[5], true);

    // Adding v3 ^ v4 ^ v5 = 0 makes it UNSAT.
    s.add_xor(&[3, 4, 5], false);
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
}

#[test]
fn test_budget_max_conflicts() {
    // Pigeonhole principle PHP(6, 5) — UNSAT, needs > 10 conflicts.
    let n_pigeons = 6usize;
    let n_holes = 5usize;
    let var = |p: usize, h: usize| -> Lit { Lit::pos((p * n_holes + h) as u32) };
    let mut s = Solver::new(n_pigeons * n_holes, SolverConfig::default());
    for p in 0..n_pigeons {
        let cl: Vec<Lit> = (0..n_holes).map(|h| var(p, h)).collect();
        s.add_clause(&cl);
    }
    for h in 0..n_holes {
        for p1 in 0..n_pigeons {
            for p2 in (p1 + 1)..n_pigeons {
                s.add_clause(&[!var(p1, h), !var(p2, h)]);
            }
        }
    }
    let st = s.solve(SolveBudget {
        max_conflicts: Some(5),
        ..Default::default()
    });
    assert_eq!(st, SolveStatus::Interrupted);

    // Solving without budget completes and proves UNSAT.
    let st2 = s.solve(SolveBudget::default());
    assert_eq!(st2, SolveStatus::Unsat);
}
