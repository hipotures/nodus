//! Phase 5D tests: Bounded Clause Factoring, extension-variable incremental safety,
//! and 200+ randomized mixed biclique / 3-SAT / XOR fuzzing against Kissat.

use nodus::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
}

fn kissat_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/user".to_string());
    PathBuf::from(home).join("bin/kissat")
}

fn solve_with_kissat(n_vars: usize, clauses: &[Vec<Lit>]) -> Option<bool> {
    let kpath = kissat_path();
    if !kpath.exists() {
        return None;
    }
    let mut dimacs = format!("p cnf {} {}\n", n_vars, clauses.len());
    for cl in clauses {
        for &l in cl {
            let v = l.var_idx() + 1;
            if l.is_neg() {
                dimacs.push_str(&format!("-{} ", v));
            } else {
                dimacs.push_str(&format!("{} ", v));
            }
        }
        dimacs.push_str("0\n");
    }
    let mut child = Command::new(kpath)
        .arg("-q")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(ref mut stdin) = child.stdin {
        let _ = stdin.write_all(dimacs.as_bytes());
    }
    let status = child.wait().ok()?;
    match status.code() {
        Some(10) => Some(true),
        Some(20) => Some(false),
        _ => None,
    }
}

fn verify_model(solver: &Solver, clauses: &[Vec<Lit>]) {
    for (ci, cl) in clauses.iter().enumerate() {
        let sat = cl.iter().any(|&l| solver.value(l) == Some(true));
        assert!(
            sat,
            "Clause {} {:?} NOT satisfied by model!",
            ci,
            cl.iter()
                .map(|l| (l.var_idx(), l.is_neg(), solver.value(*l)))
                .collect::<Vec<_>>()
        );
    }
}

fn push_biclique_ternary(
    clauses: &mut Vec<Vec<Lit>>,
    l_set: &[Lit],
    q_pairs: &[(Lit, Lit)],
) {
    for &l in l_set {
        for &(q0, q1) in q_pairs {
            clauses.push(vec![l, q0, q1]);
        }
    }
}

fn push_xor_clauses(clauses: &mut Vec<Vec<Lit>>, vars: &[u32], rhs: bool) {
    let k = vars.len();
    for mask in 0u32..(1u32 << k) {
        if ((mask.count_ones() & 1) == 1) != rhs {
            let mut cl = Vec::with_capacity(k);
            for (j, &v) in vars.iter().enumerate() {
                cl.push(Lit::from_var(v, ((mask >> j) & 1) == 1));
            }
            clauses.push(cl);
        }
    }
}

#[test]
fn test_factor_biclique_end_to_end_and_incremental_new_vars() {
    // Build multiple 4x5 = 20 ternary bicliques over variables 0..56 plus a hard-enough
    // satisfiable random 3-SAT core so factoring triggers naturally in Gear 2 (>= 2500 confs).
    // Then add brand-new clauses referencing external variables 56, 57, 58 (the exact IDs
    // that factoring allocates internally!) and verify incremental SAT/UNSAT + model soundness.
    let mut cfg = SolverConfig::default();
    cfg.enable_factor = true;
    cfg.enable_inproc = true;
    cfg.enable_bve = true;
    cfg.gear2_conflict_threshold = 0;

    // 4x5 = 20 clauses (L = 0..4, Q = 5 pairs in 4..14)
    let mut clauses: Vec<Vec<Lit>> = Vec::new();
    let l_set: Vec<Lit> = (0..4u32).map(|v| Lit::from_var(v, false)).collect();
    let q_pairs: Vec<(Lit, Lit)> = (0..5u32)
        .map(|j| (Lit::from_var(4 + 2 * j, false), Lit::from_var(5 + 2 * j, true)))
        .collect();
    push_biclique_ternary(&mut clauses, &l_set, &q_pairs);

    // Second 3x4 = 12 biclique on vars 14..25
    let l2: Vec<Lit> = (14..17u32).map(|v| Lit::from_var(v, true)).collect();
    let q2: Vec<(Lit, Lit)> = (0..4u32)
        .map(|j| (Lit::from_var(17 + 2 * j, false), Lit::from_var(18 + 2 * j, false)))
        .collect();
    push_biclique_ternary(&mut clauses, &l2, &q2);

    // Add a disjoint PHP(5,4) guarded by a selector? No — add a satisfiable 3-SAT block on
    // vars 25..105 that forces several thousand conflicts (if a seed solves quickly, we still
    // verify exact verdict & model!).
    let base_vars = 25usize;
    let extra_n = 80usize;
    let n_orig = base_vars + extra_n;
    let mut rng = Rng(0x5D_FAC7_0001_CAFE);
    let m_clauses = (extra_n as f64 * 4.22) as usize;
    for _ in 0..m_clauses {
        let mut vs = [0u32; 3];
        vs[0] = (base_vars + rng.usize(extra_n)) as u32;
        loop {
            vs[1] = (base_vars + rng.usize(extra_n)) as u32;
            if vs[1] != vs[0] {
                break;
            }
        }
        loop {
            vs[2] = (base_vars + rng.usize(extra_n)) as u32;
            if vs[2] != vs[0] && vs[2] != vs[1] {
                break;
            }
        }
        clauses.push(vec![
            Lit::from_var(vs[0], rng.bool()),
            Lit::from_var(vs[1], rng.bool()),
            Lit::from_var(vs[2], rng.bool()),
        ]);
    }

    let mut solver = Solver::new(n_orig, cfg);
    for cl in &clauses {
        solver.add_clause(cl);
    }

    let status1 = solver.solve(SolveBudget::default());
    let k1 = solve_with_kissat(n_orig, &clauses);
    if let Some(ksat) = k1 {
        assert_eq!(status1 == SolveStatus::Sat, ksat, "Initial verdict mismatch vs Kissat");
    }
    if status1 == SolveStatus::Sat {
        verify_model(&solver, &clauses);
    }

    // Incremental step: add brand-new variables starting EXACTLY at `n_orig` (where factoring
    // allocates its fresh internal extension variables!) and test `solve_with_assumptions`.
    if status1 == SolveStatus::Sat {
        let v_new0 = n_orig as u32;
        let v_new1 = v_new0 + 1;
        let v_new2 = v_new0 + 2;
        let inc1 = vec![Lit::from_var(v_new0, false), Lit::from_var(v_new1, false)];
        let inc2 = vec![Lit::from_var(v_new0, true), Lit::from_var(v_new2, false)];
        // Couple new external variables back to biclique vars!
        let inc3 = vec![Lit::from_var(v_new1, true), Lit::from_var(0, false)];
        let inc4 = vec![Lit::from_var(v_new2, true), Lit::from_var(0, true)];
        for cl in [&inc1, &inc2, &inc3, &inc4] {
            solver.add_clause(cl);
            clauses.push(cl.clone());
        }
        let n_after = (v_new2 + 1) as usize;

        // First solve with assumption `v_new0 = true` -> forces `v_new2 = true` -> forces `v0 = false`.
        let a_sat = [Lit::from_var(v_new0, false)];
        let s2 = solver.solve_with_assumptions(&a_sat, SolveBudget::default());
        let mut with_a = clauses.clone();
        with_a.push(vec![a_sat[0]]);
        if let Some(ksat) = solve_with_kissat(n_after, &with_a) {
            assert_eq!(s2 == SolveStatus::Sat, ksat, "Incremental SAT assumption mismatch");
        }
        if s2 == SolveStatus::Sat {
            verify_model(&solver, &with_a);
        }

        // Now force contradiction on the new variables: `v_new1 = true` AND `v_new2 = true` -> `v0 & ~v0` UNSAT!
        let a_unsat = [Lit::from_var(v_new1, false), Lit::from_var(v_new2, false)];
        let s3 = solver.solve_with_assumptions(&a_unsat, SolveBudget::default());
        assert_eq!(s3, SolveStatus::Unsat, "Expected UNSAT from contradictory new-var assumptions");
        let failed = solver.failed_assumptions();
        assert!(!failed.is_empty(), "Expected non-empty failed assumptions");
        for &fl in failed {
            assert!(a_unsat.contains(&fl));
        }

        // Verify base formula (without assumptions) still matches Kissat.
        let s4 = solver.solve(SolveBudget::default());
        if let Some(ksat) = solve_with_kissat(n_after, &clauses) {
            assert_eq!(s4 == SolveStatus::Sat, ksat, "Post-assumption verdict mismatch");
        }
        if s4 == SolveStatus::Sat {
            verify_model(&solver, &clauses);
        }
    }
}

#[test]
fn fuzz_200_factor_bve_biclique_3sat_xor_vs_kissat() {
    let mut rng = Rng(0xFACC_7081_2026_5D01);
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    for case in 0..200usize {
        let n_vars = 24 + rng.usize(40);
        let mut clauses: Vec<Vec<Lit>> = Vec::new();

        // Inject 1..3 biclique blocks (binary or ternary) so factoring fires frequently.
        let n_bi = 1 + rng.usize(3);
        for _ in 0..n_bi {
            let m = 2 + rng.usize(3); // 2..=4
            let n = 3 + rng.usize(3); // 3..=5
            let is_bin = rng.bool();
            let mut l_set = Vec::with_capacity(m);
            for _ in 0..m {
                l_set.push(Lit::from_var(rng.usize(n_vars) as u32, rng.bool()));
            }
            if is_bin {
                for _ in 0..n {
                    let q = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
                    for &l in &l_set {
                        clauses.push(vec![l, q]);
                    }
                }
            } else {
                for _ in 0..n {
                    let q0 = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
                    let q1 = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
                    for &l in &l_set {
                        clauses.push(vec![l, q0, q1]);
                    }
                }
            }
        }

        // Mix in random 3-SAT clauses near phase transition.
        let m_3sat = (n_vars as f64 * (2.2 + (rng.usize(25) as f64) * 0.1)) as usize;
        for _ in 0..m_3sat {
            let a = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            let b = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            let c = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            clauses.push(vec![a, b, c]);
        }

        // Mix in 0..4 small 3-var or 4-var XOR constraints encoded in pure DIMACS.
        let n_xor = rng.usize(5);
        for _ in 0..n_xor {
            let k = if rng.bool() { 3 } else { 4 };
            let mut vs = Vec::with_capacity(k);
            while vs.len() < k {
                let v = rng.usize(n_vars) as u32;
                if !vs.contains(&v) {
                    vs.push(v);
                }
            }
            push_xor_clauses(&mut clauses, &vs, rng.bool());
        }

        let mut cfg = SolverConfig::default();
        cfg.enable_factor = true;
        cfg.enable_inproc = true;
        cfg.enable_bve = true;
        cfg.enable_shrink = true;
        cfg.chrono_threshold = 20;
        cfg.gear2_conflict_threshold = 0; // stress Gear-2 factoring + BVE aggressively
        cfg.seed = 0x1000 + case as u64;

        let mut solver = Solver::new(n_vars, cfg);
        for cl in &clauses {
            solver.add_clause(cl);
        }

        let st = solver.solve(SolveBudget::default());
        assert_ne!(st, SolveStatus::Interrupted, "case {} interrupted", case);

        if let Some(ksat) = solve_with_kissat(n_vars, &clauses) {
            assert_eq!(
                st == SolveStatus::Sat,
                ksat,
                "case {}: verdict mismatch (nodus={:?}, kissat_sat={})",
                case,
                st,
                ksat
            );
        }

        match st {
            SolveStatus::Sat => {
                sat_cnt += 1;
                verify_model(&solver, &clauses);
            }
            SolveStatus::Unsat => {
                unsat_cnt += 1;
            }
            SolveStatus::Interrupted => unreachable!(),
        }
    }
    assert!(sat_cnt > 0 && unsat_cnt > 0, "expected both SAT ({}) and UNSAT ({})", sat_cnt, unsat_cnt);
}
