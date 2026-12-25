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

#[test]
fn test_portfolio_in_memory_concurrent_2x2_and_timeout() {
    use std::thread;
    use std::time::Instant;

    // 1. Two concurrent 2-thread PinMode::Off portfolios running purely in-memory
    //    (add_clause + add_xor + model() + num_vars()) — one SAT, one UNSAT.
    let h_sat = thread::spawn(|| {
        let mut ps = PortfolioSolver::new(
            6,
            PortfolioConfig {
                threads: 2,
                pin: PinMode::Off,
                base_config: SolverConfig::default(),
            },
        );
        // x0 ^ x1 ^ x2 = 1, x2 ^ x3 ^ x4 = 0, x4 | x5, !x0 | x5
        ps.add_xor(&[0, 1, 2], true);
        ps.add_xor(&[2, 3, 4], false);
        ps.add_clause(&[Lit::pos(4), Lit::pos(5)]);
        ps.add_clause(&[Lit::neg(0), Lit::pos(5)]);
        assert_eq!(ps.num_vars(), 6);
        let st = ps.solve(SolveBudget {
            timeout_ms: Some(5_000),
            ..Default::default()
        });
        assert_eq!(st, SolveStatus::Sat);
        let m = ps.model().expect("SAT must return Some(model)");
        assert_eq!(m.len(), 6);
        assert!(m[0] ^ m[1] ^ m[2]);
        assert!(!(m[2] ^ m[3] ^ m[4]));
        assert!(m[4] || m[5]);
        assert!(!m[0] || m[5]);
        assert_eq!(ps.value(Lit::pos(5)), Some(m[5]));
    });

    let h_unsat = thread::spawn(|| {
        let mut ps = PortfolioSolver::new(
            4,
            PortfolioConfig {
                threads: 2,
                pin: PinMode::Off,
                base_config: SolverConfig::default(),
            },
        );
        ps.add_xor(&[0, 1, 2], false);
        ps.add_xor(&[0, 1, 2], true);
        let st = ps.solve(SolveBudget {
            timeout_ms: Some(5_000),
            ..Default::default()
        });
        assert_eq!(st, SolveStatus::Unsat);
        assert!(ps.model().is_none());
    });

    h_sat.join().expect("SAT portfolio panicked");
    h_unsat.join().expect("UNSAT portfolio panicked");

    // 2. Wall-clock timeout enforcement on PHP(11, 10) (110 vars, hard UNSAT for CDCL).
    let pigeons = 11usize;
    let holes = 10usize;
    let mut ps = PortfolioSolver::new(
        pigeons * holes,
        PortfolioConfig {
            threads: 2,
            pin: PinMode::Off,
            base_config: SolverConfig::default(),
        },
    );
    for i in 0..pigeons {
        let cl: Vec<Lit> = (0..holes).map(|j| Lit::pos((i * holes + j) as u32)).collect();
        ps.add_clause(&cl);
    }
    for j in 0..holes {
        for i1 in 0..pigeons {
            for i2 in (i1 + 1)..pigeons {
                ps.add_clause(&[
                    Lit::neg((i1 * holes + j) as u32),
                    Lit::neg((i2 * holes + j) as u32),
                ]);
            }
        }
    }
    let t0 = Instant::now();
    let st = ps.solve(SolveBudget {
        timeout_ms: Some(40),
        ..Default::default()
    });
    let elapsed_ms = t0.elapsed().as_millis();
    assert_eq!(st, SolveStatus::Interrupted, "expected timeout on PHP(11,10)");
    assert!(elapsed_ms < 2_000, "timeout overshot badly: {} ms", elapsed_ms);
}
