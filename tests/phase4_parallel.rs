use nodus::dimacs::verify_model;
use nodus::sat_parallel::discover_cpus;
use nodus::{
    Lit, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, SolverConfig,
};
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

fn solve_with_kissat(kissat: &PathBuf, n_vars: usize, clauses: &[Vec<Lit>], tag: &str) -> SolveStatus {
    let tmp = env::temp_dir().join(format!("nodus_p4_par_{}_{}.cnf", std::process::id(), tag));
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
fn test_cpu_topology_discovery() {
    let ccd0 = discover_cpus(PinMode::Ccd0);
    let phys = discover_cpus(PinMode::Physical);
    let off = discover_cpus(PinMode::Off);
    assert!(off.is_empty());
    if cfg!(target_os = "linux") {
        assert!(!ccd0.is_empty(), "expected non-empty CCD0 CPU list on Linux");
        assert!(!phys.is_empty(), "expected non-empty physical CPU list on Linux");
    }
}

#[test]
fn test_portfolio_fuzz_vs_kissat() {
    let kissat = kissat_path();
    let mut rng = Rng(0xDEAD_BEEF_CAFE_4242);
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    for case in 0..120 {
        let n_vars = 28 + rng.gen_range(28);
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

        // Mix in 3-var XOR clauses on every 3rd case.
        if case % 3 == 0 {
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

        let threads = if case % 2 == 0 { 4 } else { 8 };
        let pin = if case % 4 == 0 {
            PinMode::Ccd0
        } else {
            PinMode::Off
        };
        let mut ps = PortfolioSolver::new(
            n_vars,
            PortfolioConfig {
                threads,
                pin,
                base_config: SolverConfig {
                    gear2_conflict_threshold: 50,
                    ..Default::default()
                },
            },
        );
        for cl in &clauses {
            ps.add_clause(cl);
        }
        let status = ps.solve(SolveBudget::default());
        assert_ne!(status, SolveStatus::Interrupted);

        if status == SolveStatus::Sat {
            sat_cnt += 1;
            assert!(
                verify_model(&clauses, |l| ps.value(l)),
                "Portfolio returned invalid model on case {case}"
            );
        } else {
            unsat_cnt += 1;
        }

        if let Some(ref kb) = kissat {
            let k_status = solve_with_kissat(kb, n_vars, &clauses, &format!("c{case}"));
            assert_eq!(
                status, k_status,
                "Portfolio vs Kissat mismatch on case {case}: nodus={status:?}, kissat={k_status:?}"
            );
        }
    }

    assert!(sat_cnt > 10 && unsat_cnt > 10, "expected both SAT ({sat_cnt}) and UNSAT ({unsat_cnt})");
}
