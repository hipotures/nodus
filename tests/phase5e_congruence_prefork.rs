//! Phase 5E tests: Gate-based congruence closure (AND/OR, XOR, ITE) and
//! shared pre-fork portfolio simplification soundness against Kissat.

use nodus::{Lit, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver, SolverConfig};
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

fn verify_model<F: Fn(Lit) -> Option<bool>>(clauses: &[Vec<Lit>], val: F) {
    for (ci, cl) in clauses.iter().enumerate() {
        assert!(
            cl.iter().any(|&l| val(l) == Some(true)),
            "Clause {} {:?} NOT satisfied by model!",
            ci,
            cl.iter()
                .map(|l| (l.var_idx(), l.is_neg(), val(*l)))
                .collect::<Vec<_>>()
        );
    }
}

fn add_and_gate(clauses: &mut Vec<Vec<Lit>>, out: Lit, inputs: &[Lit]) {
    let mut big = Vec::with_capacity(inputs.len() + 1);
    big.push(out);
    for &inp in inputs {
        big.push(!inp);
        clauses.push(vec![!out, inp]);
    }
    clauses.push(big);
}

fn add_or_gate(clauses: &mut Vec<Vec<Lit>>, out: Lit, inputs: &[Lit]) {
    let mut big = Vec::with_capacity(inputs.len() + 1);
    big.push(!out);
    for &inp in inputs {
        big.push(inp);
        clauses.push(vec![out, !inp]);
    }
    clauses.push(big);
}

fn add_xor2_gate(clauses: &mut Vec<Vec<Lit>>, out: Lit, a: Lit, b: Lit) {
    clauses.push(vec![out, a, !b]);
    clauses.push(vec![out, !a, b]);
    clauses.push(vec![!out, a, b]);
    clauses.push(vec![!out, !a, !b]);
}

fn add_ite_gate(clauses: &mut Vec<Vec<Lit>>, out: Lit, c: Lit, t: Lit, e: Lit) {
    clauses.push(vec![!c, !t, out]);
    clauses.push(vec![c, !e, out]);
    clauses.push(vec![!c, t, !out]);
    clauses.push(vec![c, e, !out]);
}

#[test]
fn test_congruence_duplicate_subcircuits_prefork_and_single() {
    // Build a circuit with duplicate AND, OR, XOR, and ITE gates (> 2000 clauses total via
    // duplicated bicliques + filler so portfolio pre-fork fires deterministically!).
    let mut clauses: Vec<Vec<Lit>> = Vec::new();
    let a = Lit::pos(0);
    let b = Lit::pos(1);
    let c = Lit::pos(2);
    let d = Lit::pos(3);

    // Duplicate AND
    add_and_gate(&mut clauses, Lit::pos(4), &[a, b, c]);
    add_and_gate(&mut clauses, Lit::pos(5), &[c, a, b]);
    // Duplicate OR (equivalent via De Morgan)
    add_or_gate(&mut clauses, Lit::pos(6), &[a, !d]);
    add_or_gate(&mut clauses, Lit::pos(7), &[!d, a]);
    // Duplicate XOR (opposite polarity)
    add_xor2_gate(&mut clauses, Lit::pos(8), b, c);
    add_xor2_gate(&mut clauses, Lit::neg(9), b, c);
    // Duplicate ITE (swapped condition polarity)
    add_ite_gate(&mut clauses, Lit::pos(10), a, b, d);
    add_ite_gate(&mut clauses, Lit::pos(11), !a, d, b);

    // Add cascading gates over the outputs!
    add_and_gate(&mut clauses, Lit::pos(12), &[Lit::pos(4), Lit::pos(6)]);
    add_and_gate(&mut clauses, Lit::pos(13), &[Lit::pos(5), Lit::pos(7)]);
    // Constrain final outputs to force non-trivial assignment
    clauses.push(vec![Lit::pos(12), Lit::pos(8)]);
    clauses.push(vec![Lit::pos(13), !Lit::pos(9)]);
    clauses.push(vec![Lit::pos(10), Lit::pos(11)]);

    // Pad with bicliques + random clauses to >= 2000 clauses so PortfolioSolver pre-fork triggers!
    let mut n_vars = 14usize;
    let mut rng = Rng(0x5E_C066_0001_BEEF);
    while clauses.len() < 2100 {
        let base = n_vars as u32;
        n_vars += 12;
        for i in 0..4u32 {
            for j in 0..4u32 {
                clauses.push(vec![
                    Lit::from_var(base + i, false),
                    Lit::from_var(base + 4 + 2 * j, rng.bool()),
                    Lit::from_var(base + 5 + 2 * j, rng.bool()),
                ]);
            }
        }
    }

    // Portfolio 4T with pre-fork congruence + factoring + BVE
    let mut ps = PortfolioSolver::new(
        n_vars,
        PortfolioConfig {
            threads: 4,
            pin: PinMode::Off,
            base_config: SolverConfig::default(),
        },
    );
    for cl in &clauses {
        ps.add_clause(cl);
    }
    let st = ps.solve(SolveBudget::default());
    assert_eq!(st, SolveStatus::Sat);
    verify_model(&clauses, |l| ps.value(l));
    let stats = ps.stats();
    assert!(
        stats.congruent_merged >= 3,
        "expected >= 3 congruence merges in pre-fork, got {}",
        stats.congruent_merged
    );

    // Single-thread solver verification too
    let mut s1 = Solver::new(n_vars, SolverConfig::default());
    for cl in &clauses {
        s1.add_clause(cl);
    }
    assert_eq!(s1.solve(SolveBudget::default()), SolveStatus::Sat);
    verify_model(&clauses, |l| s1.value(l));

    // Now force contradiction between duplicate gates: x8 == x9 (impossible since x8 = ~x9!)
    clauses.push(vec![Lit::pos(8), !Lit::pos(9)]);
    clauses.push(vec![!Lit::pos(8), Lit::pos(9)]);
    let mut ps2 = PortfolioSolver::new(
        n_vars,
        PortfolioConfig {
            threads: 4,
            pin: PinMode::Off,
            base_config: SolverConfig::default(),
        },
    );
    for cl in &clauses {
        ps2.add_clause(cl);
    }
    assert_eq!(ps2.solve(SolveBudget::default()), SolveStatus::Unsat);
}

#[test]
fn fuzz_150_portfolio_prefork_congruence_factor_bve_vs_kissat() {
    let mut rng = Rng(0x5E_F09C_1500_2026);
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    for case in 0..150usize {
        // Use ~45-70 vars with ~2000+ clauses (including bicliques + duplicate gates + 3-SAT)
        // or ~120-200 vars sparse so every case crosses `clauses.len() >= 2000` and triggers
        // shared pre-fork simplification (SCC -> Congruence -> Factor -> BVE) on 4 or 8 threads!
        let n_vars = 60 + rng.usize(40);
        let mut clauses: Vec<Vec<Lit>> = Vec::new();

        // Inject 2..5 random duplicate gate pairs (AND/OR/XOR/ITE)
        let n_dup = 2 + rng.usize(4);
        let mut next_g = n_vars;
        for _ in 0..n_dup {
            let g1 = Lit::pos(next_g as u32);
            let g2 = Lit::pos((next_g + 1) as u32);
            next_g += 2;
            let a = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            let mut b = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            while b.var_idx() == a.var_idx() {
                b = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            }
            let mut c = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            while c.var_idx() == a.var_idx() || c.var_idx() == b.var_idx() {
                c = Lit::from_var(rng.usize(n_vars) as u32, rng.bool());
            }
            match rng.usize(4) {
                0 => {
                    add_and_gate(&mut clauses, g1, &[a, b]);
                    add_and_gate(&mut clauses, g2, &[b, a]);
                }
                1 => {
                    add_or_gate(&mut clauses, g1, &[a, b]);
                    add_or_gate(&mut clauses, g2, &[b, a]);
                }
                2 => {
                    add_xor2_gate(&mut clauses, g1, a, b);
                    add_xor2_gate(&mut clauses, if rng.bool() { g2 } else { !g2 }, a, b);
                }
                _ => {
                    add_ite_gate(&mut clauses, g1, a, b, c);
                    add_ite_gate(&mut clauses, g2, !a, c, b);
                }
            }
        }
        let total_vars = next_g;

        // Inject 2..4 biclique blocks to trigger pre-fork bounded clause factoring.
        // For even (SAT-leaning) cases, plant a random target assignment on the base vars
        // and orient filler clauses so they are satisfied by it, guaranteeing real SAT models
        // reconstructed through pre-fork congruence + factoring + BVE!
        let sat_planted = (case & 1) == 0;
        let planted: Vec<bool> = (0..total_vars).map(|_| rng.bool()).collect();
        let make_lit = |v: usize, neg: bool| Lit::from_var(v as u32, neg);

        let n_bi = 2 + rng.usize(3);
        for _ in 0..n_bi {
            let m = 3 + rng.usize(2); // 3..=4
            let n = 4 + rng.usize(2); // 4..=5
            let l_set: Vec<Lit> = (0..m)
                .map(|_| {
                    let v = rng.usize(n_vars);
                    // On SAT-planted cases, ensure at least one polarity doesn't falsify every clause.
                    let neg = if sat_planted { !planted[v] } else { rng.bool() };
                    make_lit(v, neg)
                })
                .collect();
            for _ in 0..n {
                let q0 = make_lit(rng.usize(n_vars), rng.bool());
                let q1 = make_lit(rng.usize(n_vars), rng.bool());
                for &l in &l_set {
                    clauses.push(vec![l, q0, q1]);
                }
            }
        }

        // Fill with random 3-SAT/4-SAT clauses up to >= 2050 clauses.
        let core_3sat = if sat_planted {
            (n_vars as f64 * 2.5) as usize
        } else {
            (n_vars as f64 * 4.4) as usize
        };
        for _ in 0..core_3sat {
            let mut cl = vec![
                make_lit(rng.usize(n_vars), rng.bool()),
                make_lit(rng.usize(n_vars), rng.bool()),
                make_lit(rng.usize(n_vars), rng.bool()),
            ];
            if sat_planted && !cl.iter().any(|&l| planted[l.var_idx()] ^ l.is_neg()) {
                let v = cl[0].var_idx();
                cl[0] = make_lit(v, !planted[v]);
            }
            clauses.push(cl);
        }
        while clauses.len() < 2050 {
            let k = if !sat_planted && rng.usize(4) == 0 { 4 } else { 6 };
            let mut cl = Vec::with_capacity(k);
            for _ in 0..k {
                cl.push(make_lit(rng.usize(total_vars), rng.bool()));
            }
            if sat_planted && !cl.iter().any(|&l| planted[l.var_idx()] ^ l.is_neg()) {
                // Only adjust base vars (not gate outputs `n_vars..total_vars`) so gates stay functional!
                let v = rng.usize(n_vars);
                cl[0] = make_lit(v, !planted[v]);
            }
            clauses.push(cl);
        }

        let threads = if (case % 3) == 0 { 8 } else { 4 };
        let mut ps = PortfolioSolver::new(
            total_vars,
            PortfolioConfig {
                threads,
                pin: PinMode::Off,
                base_config: SolverConfig::default(),
            },
        );
        for cl in &clauses {
            ps.add_clause(cl);
        }
        let st = ps.solve(SolveBudget {
            timeout_ms: Some(10_000),
            ..SolveBudget::default()
        });
        assert_ne!(st, SolveStatus::Interrupted, "case {} interrupted", case);

        if let Some(ksat) = solve_with_kissat(total_vars, &clauses) {
            assert_eq!(
                st == SolveStatus::Sat,
                ksat,
                "case {} ({}T): verdict mismatch (nodus={:?}, kissat_sat={})",
                case,
                threads,
                st,
                ksat
            );
        }

        match st {
            SolveStatus::Sat => {
                sat_cnt += 1;
                verify_model(&clauses, |l| ps.value(l));
            }
            SolveStatus::Unsat => {
                unsat_cnt += 1;
            }
            SolveStatus::Interrupted => unreachable!(),
        }
    }
    assert!(
        sat_cnt > 0 && unsat_cnt > 0,
        "expected both SAT ({}) and UNSAT ({})",
        sat_cnt,
        unsat_cnt
    );
}
