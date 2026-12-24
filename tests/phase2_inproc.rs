//! Phase 2 inprocessing unit & randomized fuzz tests:
//! - AVX-512 vs scalar subsumption screening equivalence
//! - Tarjan SCC (ELS) & transitive reduction
//! - BVE with AND/XOR/ITE gate detection & full model reconstruction
//! - Randomized 3-SAT & XOR-CNF fuzzing with aggressive Gear-2 threshold against Kissat
//! - Incremental solving safety with active inprocessing & frozen/restored variables

use nodus::dimacs::verify_model;
use nodus::sat_inproc::{
    AlignedSigBlock, clause_signature, screen_subsumption_blocks, screen_subsumption_scalar,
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

#[test]
fn test_avx512_vs_scalar_subsumption_equivalence() {
    assert_eq!(std::mem::align_of::<AlignedSigBlock>(), 64);
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);

    for &len in &[0usize, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257, 1000] {
        let mut raw = Vec::with_capacity(len);
        let n_blocks = (len + 7) / 8;
        let mut blocks = vec![AlignedSigBlock::default(); n_blocks];
        for i in 0..len {
            // Mix sparse (2-6 bits) and dense signatures so hits occur reliably.
            let mut sig = 0u64;
            let n_bits = 2 + rng.range(10);
            for _ in 0..n_bits {
                sig |= 1u64 << rng.range(64);
            }
            raw.push(sig);
            blocks[i / 8].0[i & 7] = sig;
        }

        for _ in 0..25 {
            let mut sig_a = 0u64;
            for _ in 0..(1 + rng.range(4)) {
                sig_a |= 1u64 << rng.range(64);
            }
            let mut out_scalar = Vec::new();
            let mut out_simd = Vec::new();
            screen_subsumption_scalar(sig_a, &raw, &mut out_scalar);
            screen_subsumption_blocks(sig_a, &blocks, len, &mut out_simd);
            assert_eq!(out_scalar, out_simd, "AVX-512 vs scalar mismatch at len={len}");
        }
    }

    // Verify clause_signature helper.
    let s1 = clause_signature(&[Lit::pos(0).code(), Lit::neg(5).code()]);
    let s2 = clause_signature(&[Lit::neg(0).code(), Lit::pos(5).code(), Lit::pos(12).code()]);
    assert_eq!(s1 & !s2, 0);
}

#[test]
fn test_scc_els_and_transitive_reduction_soundness() {
    // Build an equivalence cycle x0 -> x1 -> x2 -> x0 plus transitive edge x0 -> x3, x3 -> x4, x0 -> x4,
    // plus a small hard subproblem (PHP(4,3) or random 3-SAT) so Gear 2 triggers at threshold=5.
    let mut rng = Rng::new(0x5CC5_5CC5_0001);
    let n_vars = 32usize;
    let mut clauses: Vec<Vec<Lit>> = Vec::new();
    let x = |i: u32| Lit::pos(i);

    // Cycle: x0 <=> x1 <=> x2
    clauses.push(vec![!x(0), x(1)]);
    clauses.push(vec![!x(1), x(2)]);
    clauses.push(vec![!x(2), x(0)]);
    // Transitive triangle: x0 -> x3 -> x4 and redundant x0 -> x4
    clauses.push(vec![!x(0), x(3)]);
    clauses.push(vec![!x(3), x(4)]);
    clauses.push(vec![!x(0), x(4)]);

    // Add satisfiable clauses linking x0..x31 so search takes > 5 conflicts.
    for _ in 0..95 {
        let a = rng.range(n_vars) as u32;
        let b = rng.range(n_vars) as u32;
        let c = rng.range(n_vars) as u32;
        clauses.push(vec![
            Lit::from_var(a, rng.bool()),
            Lit::from_var(b, rng.bool()),
            Lit::from_var(c, rng.bool()),
        ]);
    }

    let kissat = find_kissat();
    let expected = solve_with_kissat(&kissat, n_vars, &clauses);

    let cfg = SolverConfig {
        enable_inproc: true,
        gear2_conflict_threshold: 5,
        ..Default::default()
    };
    let mut solver = Solver::new(n_vars, cfg);
    for cl in &clauses {
        solver.add_clause(cl);
    }
    let got = solver.solve(SolveBudget::default());
    assert_eq!(got, expected);
    if got == SolveStatus::Sat {
        assert!(verify_model(&clauses, |l| solver.value(l)));
        // Equivalent literals must agree in the reconstructed model.
        assert_eq!(solver.value(x(0)), solver.value(x(1)));
        assert_eq!(solver.value(x(1)), solver.value(x(2)));
    }
}

#[test]
fn test_bve_gate_elimination_and_model_reconstruction() {
    // Construct a circuit with AND, XOR, and ITE gates + extra constraints so Gear 2 triggers,
    // and verify full SAT model reconstruction against ALL original clauses.
    let mut clauses: Vec<Vec<Lit>> = Vec::new();
    let v = |i: u32| Lit::pos(i);

    // Inputs: 0..6
    // AND gate: v6 <=> v0 & v1
    clauses.push(vec![!v(6), v(0)]);
    clauses.push(vec![!v(6), v(1)]);
    clauses.push(vec![v(6), !v(0), !v(1)]);

    // XOR gate: v7 <=> v2 ^ v3
    clauses.push(vec![v(7), v(2), !v(3)]);
    clauses.push(vec![v(7), !v(2), v(3)]);
    clauses.push(vec![!v(7), v(2), v(3)]);
    clauses.push(vec![!v(7), !v(2), !v(3)]);

    // ITE gate: v8 <=> if v4 then v5 else v6
    clauses.push(vec![!v(4), !v(5), v(8)]);
    clauses.push(vec![!v(4), v(5), !v(8)]);
    clauses.push(vec![v(4), !v(6), v(8)]);
    clauses.push(vec![v(4), v(6), !v(8)]);

    // Output constraints: v7 v v8, ~v6 v v7
    clauses.push(vec![v(7), v(8)]);
    clauses.push(vec![!v(6), v(7)]);

    // Add a small SAT 3-SAT block on vars 9..35 to ensure > 50 conflicts and trigger BVE.
    let mut rng = Rng::new(0xB7E0_1234_5678);
    let n_vars = 40usize;
    let model_seed: Vec<bool> = (0..n_vars).map(|_| rng.bool()).collect();
    for _ in 0..150 {
        let mut cl = Vec::with_capacity(3);
        let mut sat_by_seed = false;
        for _ in 0..3 {
            let var = 9 + rng.range(n_vars - 9) as u32;
            let neg = rng.bool();
            if model_seed[var as usize] ^ neg {
                sat_by_seed = true;
            }
            cl.push(Lit::from_var(var, neg));
        }
        if !sat_by_seed {
            let last = cl.pop().unwrap();
            cl.push(!last);
        }
        clauses.push(cl);
    }

    let cfg = SolverConfig {
        enable_inproc: true,
        gear2_conflict_threshold: 5,
        ..Default::default()
    };
    let mut solver = Solver::new(n_vars, cfg);
    for cl in &clauses {
        solver.add_clause(cl);
    }
    let st = solver.solve(SolveBudget::default());
    assert_eq!(st, SolveStatus::Sat);
    assert!(
        verify_model(&clauses, |l| solver.value(l)),
        "BVE model reconstruction failed against original clauses"
    );
}

#[test]
fn fuzz_200_phase2_inproc_against_kissat() {
    let kissat = find_kissat();
    let mut rng = Rng::new(0xCAFE_F00D_2026_0002u64);
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    // 100 random 3-SAT + 100 random XOR/hybrid CNFs with aggressive Gear-2 threshold
    // (10 conflicts) so SCC, transitive reduction, probing, vivification, AVX-512 subsumption,
    // and BVE all execute heavily and are verified against Kissat + original clauses.
    for case in 0..200 {
        let n_vars = 30 + rng.range(25);
        let mut clauses = Vec::new();
        if case < 100 {
            let ratio = 4.0 + (case % 6) as f64 * 0.1;
            let n_cl = (n_vars as f64 * ratio) as usize;
            for _ in 0..n_cl {
                clauses.push(vec![
                    Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                    Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                    Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                ]);
            }
        } else {
            // Mix binary implications (for SCC/transred) + 3-var XOR gates (for BVE/vivify) + 3-SAT.
            for _ in 0..(n_vars / 2) {
                let a = rng.range(n_vars) as u32;
                let b = rng.range(n_vars) as u32;
                if a != b {
                    clauses.push(vec![
                        Lit::from_var(a, rng.bool()),
                        Lit::from_var(b, rng.bool()),
                    ]);
                }
            }
            for _ in 0..(n_vars / 2) {
                let a = rng.range(n_vars) as u32;
                let mut b = rng.range(n_vars) as u32;
                let mut c = rng.range(n_vars) as u32;
                if b == a {
                    b = (a + 1) % n_vars as u32;
                }
                if c == a || c == b {
                    c = (b + 1) % n_vars as u32;
                }
                if c == a {
                    c = (c + 1) % n_vars as u32;
                }
                let rhs = rng.bool();
                for mask in 0u32..8 {
                    if ((mask.count_ones() & 1) == 1) != rhs {
                        clauses.push(vec![
                            Lit::from_var(a, (mask & 1) != 0),
                            Lit::from_var(b, (mask & 2) != 0),
                            Lit::from_var(c, (mask & 4) != 0),
                        ]);
                    }
                }
            }
            for _ in 0..n_vars {
                clauses.push(vec![
                    Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                    Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                    Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                ]);
            }
        }

        let cfg = SolverConfig {
            enable_inproc: true,
            gear2_conflict_threshold: 10,
            ..Default::default()
        };
        let mut solver = Solver::new(n_vars, cfg);
        for cl in &clauses {
            solver.add_clause(cl);
        }
        let n_res = solver.solve(SolveBudget::default());
        let k_res = solve_with_kissat(&kissat, n_vars, &clauses);
        assert_eq!(n_res, k_res, "Phase 2 mismatch on case {case}");
        if n_res == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(
                verify_model(&clauses, |l| solver.value(l)),
                "Phase 2 invalid reconstructed model on case {case}"
            );
        } else {
            unsat_cnt += 1;
        }
    }

    assert!(sat_cnt > 20 && unsat_cnt > 20);
}

#[test]
fn test_incremental_safety_with_active_inproc() {
    let kissat = find_kissat();
    let mut rng = Rng::new(0x1C2E_5AFE_0007);
    let n_vars = 30usize;
    let mut base_clauses = Vec::new();
    for _ in 0..105 {
        base_clauses.push(vec![
            Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
            Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
            Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
        ]);
    }

    let cfg = SolverConfig {
        enable_inproc: true,
        gear2_conflict_threshold: 5,
        ..Default::default()
    };
    let mut solver = Solver::new(n_vars, cfg);
    for cl in &base_clauses {
        solver.add_clause(cl);
    }

    // First solve without assumptions (allows BVE / ELS to eliminate vars).
    let st0 = solver.solve(SolveBudget::default());
    assert_eq!(st0, solve_with_kissat(&kissat, n_vars, &base_clauses));
    if st0 == SolveStatus::Sat {
        assert!(verify_model(&base_clauses, |l| solver.value(l)));
    }

    // Now run 20 incremental assumption queries + clause additions.
    for step in 0..20 {
        let mut assumps = Vec::new();
        for _ in 0..3 {
            let v = rng.range(n_vars) as u32;
            assumps.push(Lit::from_var(v, rng.bool()));
        }
        let mut check_clauses = base_clauses.clone();
        for &a in &assumps {
            check_clauses.push(vec![a]);
        }
        let expected = solve_with_kissat(&kissat, n_vars, &check_clauses);
        let got = solver.solve_with_assumptions(&assumps, SolveBudget::default());
        assert_eq!(got, expected, "incremental mismatch at step {step}");
        if got == SolveStatus::Sat {
            assert!(
                verify_model(&check_clauses, |l| solver.value(l)),
                "incremental invalid model at step {step}"
            );
        }

        // Occasionally add a new clause referencing arbitrary vars.
        if step % 5 == 0 {
            let extra = vec![
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
                Lit::from_var(rng.range(n_vars) as u32, rng.bool()),
            ];
            base_clauses.push(extra.clone());
            solver.add_clause(&extra);
        }
    }
}
