use nodus::dimacs::verify_model;
use nodus::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gen_range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn kissat_path() -> Option<PathBuf> {
    let home = env::var("HOME").ok()?;
    let p = PathBuf::from(home).join("bin/kissat");
    if p.exists() { Some(p) } else { None }
}

fn solve_with_kissat(
    kissat: &PathBuf,
    n_vars: usize,
    clauses: &[Vec<Lit>],
    tag: &str,
) -> SolveStatus {
    let tmp = env::temp_dir().join(format!("nodus_p5a_{}_{}.cnf", std::process::id(), tag));
    let mut s = format!("p cnf {} {}\n", n_vars, clauses.len());
    for cl in clauses {
        for &l in cl {
            s.push_str(&format!("{} ", l.to_dimacs()));
        }
        s.push_str("0\n");
    }
    fs::write(&tmp, s).unwrap();
    let out = Command::new(kissat).arg(&tmp).output().unwrap();
    let _ = fs::remove_file(&tmp);
    match out.status.code() {
        Some(10) => SolveStatus::Sat,
        Some(20) => SolveStatus::Unsat,
        _ => SolveStatus::Interrupted,
    }
}

fn encode_xor3(a: u32, b: u32, c: u32, rhs: bool) -> Vec<Vec<Lit>> {
    let vars = [a, b, c];
    let mut out = Vec::with_capacity(4);
    for mask in 0u32..8 {
        let parity = (mask.count_ones() & 1) == 1;
        if parity != rhs {
            let mut cl = Vec::with_capacity(3);
            for (j, &v) in vars.iter().enumerate() {
                cl.push(Lit::from_var(v, ((mask >> j) & 1) == 1));
            }
            out.push(cl);
        }
    }
    out
}

#[test]
fn test_shrink_and_chrono_fuzz_160_vs_kissat() {
    let kissat = kissat_path();
    let mut rng = Rng(0x5A5A_1234_9999_BEEF);
    let mut total_shrink_removed = 0u64;
    let mut total_chrono_bt = 0u64;
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    for case in 0..160 {
        let n_vars = 32 + rng.gen_range(34);
        let ratio = if case % 2 == 0 { 4.25 } else { 4.65 };
        let n_clauses = ((n_vars as f64) * ratio) as usize;
        let mut clauses = Vec::with_capacity(n_clauses + 24);

        for _ in 0..n_clauses {
            let v0 = rng.gen_range(n_vars) as u32;
            let mut v1 = rng.gen_range(n_vars) as u32;
            while v1 == v0 {
                v1 = rng.gen_range(n_vars) as u32;
            }
            let mut v2 = rng.gen_range(n_vars) as u32;
            while v2 == v0 || v2 == v1 {
                v2 = rng.gen_range(n_vars) as u32;
            }
            clauses.push(vec![
                Lit::from_var(v0, (rng.next() & 1) != 0),
                Lit::from_var(v1, (rng.next() & 1) != 0),
                Lit::from_var(v2, (rng.next() & 1) != 0),
            ]);
        }

        if case % 4 == 0 {
            let n_xors = 3 + rng.gen_range(4);
            for _ in 0..n_xors {
                let a = rng.gen_range(n_vars) as u32;
                let mut b = rng.gen_range(n_vars) as u32;
                while b == a {
                    b = rng.gen_range(n_vars) as u32;
                }
                let mut c = rng.gen_range(n_vars) as u32;
                while c == a || c == b {
                    c = rng.gen_range(n_vars) as u32;
                }
                clauses.extend(encode_xor3(a, b, c, (rng.next() & 1) != 0));
            }
        }

        // Alternate aggressive chrono_threshold (2) to stress-test out-of-order levels
        // and standard threshold (100) to stress-test block-wise shrinking heavily.
        let cfg = SolverConfig {
            gear2_conflict_threshold: 100,
            enable_shrink: true,
            enable_reason_bump: true,
            chrono_threshold: if case % 2 == 0 { 2 } else { 100 },
            ..Default::default()
        };
        let mut solver = Solver::new(n_vars, cfg);
        for cl in &clauses {
            solver.add_clause(cl);
        }
        let status = solver.solve(SolveBudget::default());
        assert_ne!(status, SolveStatus::Interrupted);
        let st = solver.stats();
        total_shrink_removed += st.shrink_removed;
        total_chrono_bt += st.chrono_backtracks;

        if status == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(
                verify_model(&clauses, |l| solver.value(l)),
                "Phase 5A invalid model on case {case}"
            );
        } else {
            unsat_cnt += 1;
        }

        if let Some(ref kb) = kissat {
            let k_status = solve_with_kissat(kb, n_vars, &clauses, &format!("c{case}"));
            assert_eq!(
                status, k_status,
                "Phase 5A vs Kissat mismatch on case {case}: nodus={status:?}, kissat={k_status:?}"
            );
        }
    }

    assert!(sat_cnt > 15 && unsat_cnt > 15);
    assert!(
        total_shrink_removed > 0,
        "expected block-wise shrinking to remove literals during fuzzing"
    );
    assert!(
        total_chrono_bt > 0,
        "expected chronological backtracking to trigger during fuzzing"
    );
}
