//! Soundness regression tests for `inproc_trans_red` cyclic witness preservation
//! and the two `recta` `rank-lns` repro CNFs (`m19` and `m20`).

use nodus::dimacs::{parse_dimacs_file, verify_model};
use nodus::{Lit, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::path::Path;

fn solve_and_verify_1t(n_vars: usize, clauses: &[Vec<Lit>], cfg: SolverConfig, timeout_ms: u64) -> SolveStatus {
    let mut s = Solver::new(n_vars, cfg);
    for cl in clauses {
        s.add_clause(cl);
    }
    let st = s.solve(SolveBudget {
        timeout_ms: Some(timeout_ms),
        ..Default::default()
    });
    if matches!(st, SolveStatus::Sat) {
        assert!(
            verify_model(clauses, |l| Some(s.value(l).unwrap_or(false))),
            "1T Solver returned Sat with an invalid model!"
        );
    }
    st
}

fn solve_and_verify_pf(
    n_vars: usize,
    clauses: &[Vec<Lit>],
    threads: usize,
    enable_xor: bool,
    timeout_ms: u64,
) -> SolveStatus {
    let pcfg = PortfolioConfig {
        threads,
        pin: PinMode::Off,
        base_config: SolverConfig {
            enable_xor,
            ..Default::default()
        },
    };
    let mut p = PortfolioSolver::new(n_vars, pcfg);
    for cl in clauses {
        p.add_clause(cl);
    }
    let st = p.solve(SolveBudget {
        timeout_ms: Some(timeout_ms),
        ..Default::default()
    });
    if matches!(st, SolveStatus::Sat) {
        let model = p.model().expect("PortfolioSolver Sat must provide model");
        assert!(
            verify_model(clauses, |l| {
                let v = l.var_idx();
                let val = model.get(v).copied().unwrap_or(false);
                Some(if l.is_neg() { !val } else { val })
            }),
            "PortfolioSolver returned Sat with an invalid model!"
        );
    }
    st
}

/// Regression for the `inproc_trans_red` cyclic-witness bug:
/// `a -> b`, `a -> c`, `b -> c`, `c -> b` previously deleted BOTH `a -> b` and `a -> c`
/// (and their contrapositives), disconnecting `a` from `{b, c}`.
#[test]
fn trans_red_preserves_cyclic_implication_witness() {
    let a = Lit::pos(0);
    let b = Lit::pos(1);
    let c = Lit::pos(2);
    // Base implications: a->b, a->c, b<->c.
    // Pad with enough irrelevant variables/conflicts or simply verify that after inproc,
    // `a & !b & !c` remains strictly UNSAT.
    let mut clauses = vec![
        vec![!a, b], // a -> b
        vec![!a, c], // a -> c
        vec![!b, c], // b -> c
        vec![!c, b], // c -> b
        vec![a],
        vec![!b],
        vec![!c],
    ];
    let st = solve_and_verify_1t(
        3,
        &clauses,
        SolverConfig {
            gear2_conflict_threshold: 0,
            ..Default::default()
        },
        2000,
    );
    assert!(matches!(st, SolveStatus::Unsat));

    // Also test a 3-cycle `b -> c -> d -> b` with `a -> {b, c, d}`, plus force `a & !b & !c & !d`.
    let d = Lit::pos(3);
    clauses = vec![
        vec![!a, b],
        vec![!a, c],
        vec![!a, d],
        vec![!b, c],
        vec![!c, d],
        vec![!d, b],
        vec![a],
        vec![!b, !c],
        vec![!b, !d],
        vec![!b],
    ];
    // Add a small unsatisfiable delay core so Gear-2 inprocessing definitely fires.
    let base = 4usize;
    for i in 0..4 {
        let p = Lit::pos((base + i) as u32);
        clauses.push(vec![!a, p, b]);
    }
    let st2 = solve_and_verify_1t(
        base + 4,
        &clauses,
        SolverConfig {
            gear2_conflict_threshold: 0,
            enable_bve: false,
            enable_factor: false,
            enable_congruence: false,
            ..Default::default()
        },
        2000,
    );
    assert!(matches!(st2, SolveStatus::Unsat));
}

#[test]
fn recta_repro_m19_and_m20_are_unsat_1t_and_portfolio() {
    for path in [
        "tests/fixtures/nodus_bad_model_legu_m19_r10.cnf",
        "tests/fixtures/nodus_bad_model_legv_m20_r10.cnf",
    ] {
        let inst = parse_dimacs_file(Path::new(path)).unwrap();
        for enable_xor in [true, false] {
            for seed in [0u64, 42, 1337, 0x9E37_79B9_7F4A_7C15] {
                let st = solve_and_verify_1t(
                    inst.n_vars,
                    &inst.clauses,
                    SolverConfig {
                        enable_xor,
                        seed,
                        ..Default::default()
                    },
                    10_000,
                );
                assert!(
                    matches!(st, SolveStatus::Unsat),
                    "expected UNSAT on {path} (xor={enable_xor}, seed={seed}), got {st:?}"
                );
            }
            let st_pf = solve_and_verify_pf(inst.n_vars, &inst.clauses, 4, enable_xor, 10_000);
            assert!(
                matches!(st_pf, SolveStatus::Unsat),
                "expected UNSAT on {path} Portfolio(4T, xor={enable_xor}), got {st_pf:?}"
            );
        }
    }
}

/// Targeted stress fuzz combining XOR chains, binary implication cycles (2- and 3-cycles),
/// and random clauses to stress `trans_red`, `probe_hbr`, `vivify`, `subsumption`, `bve`,
/// `factor`, `congruence`, and `sat_xor` simultaneously.
#[test]
fn targeted_xor_and_binary_cycle_fuzz_soundness() {
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for trial in 0..24 {
        let n_vars = 60 + (next_u64() as usize) % 40;
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        // Inject explicit 2-cycles and 3-cycles of binary implications with shared roots.
        let n_roots = 8;
        for r in 0..n_roots {
            let root = if (next_u64() & 1) == 0 {
                Lit::pos(r as u32)
            } else {
                Lit::neg(r as u32)
            };
            let b = Lit::pos((n_roots + 3 * r) as u32);
            let c = Lit::pos((n_roots + 3 * r + 1) as u32);
            let d = Lit::pos((n_roots + 3 * r + 2) as u32);
            clauses.push(vec![!root, b]);
            clauses.push(vec![!root, c]);
            clauses.push(vec![!b, c]);
            clauses.push(vec![!c, b]);
            if (next_u64() & 1) == 0 {
                clauses.push(vec![!root, d]);
                clauses.push(vec![!c, d]);
                clauses.push(vec![!d, b]);
            }
        }
        // Inject 3-var XOR parity gadgets (4-clause CNF) overlapping the cycle vars.
        let n_xors = 18 + (next_u64() as usize) % 16;
        for _ in 0..n_xors {
            let v0 = (next_u64() as usize) % n_vars;
            let mut v1 = (next_u64() as usize) % n_vars;
            while v1 == v0 { v1 = (next_u64() as usize) % n_vars; }
            let mut v2 = (next_u64() as usize) % n_vars;
            while v2 == v0 || v2 == v1 { v2 = (next_u64() as usize) % n_vars; }
            let rhs = (next_u64() & 1) != 0;
            let vs = [v0 as u32, v1 as u32, v2 as u32];
            for mask in 0..8u8 {
                if ((mask.count_ones() & 1) != 0) == rhs {
                    clauses.push(vec![
                        if mask & 1 != 0 { Lit::neg(vs[0]) } else { Lit::pos(vs[0]) },
                        if mask & 2 != 0 { Lit::neg(vs[1]) } else { Lit::pos(vs[1]) },
                        if mask & 4 != 0 { Lit::neg(vs[2]) } else { Lit::pos(vs[2]) },
                    ]);
                }
            }
        }
        // Add random 3-clauses near the phase transition.
        let n_rand = (n_vars * 3) / 2;
        for _ in 0..n_rand {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                let l = if (next_u64() & 1) == 0 { Lit::pos(v) } else { Lit::neg(v) };
                if !lits.iter().any(|x: &Lit| x.var_idx() == l.var_idx()) {
                    lits.push(l);
                }
            }
            clauses.push(lits);
        }

        let st_off = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                enable_xor: false,
                gear2_conflict_threshold: 100,
                seed: trial,
                ..Default::default()
            },
            3000,
        );
        let st_on = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                enable_xor: true,
                gear2_conflict_threshold: 100,
                seed: trial,
                ..Default::default()
            },
            3000,
        );
        let st_pf = solve_and_verify_pf(n_vars, &clauses, 4, true, 3000);
        // Every non-Interrupted verdict across modes must agree 100%.
        if !matches!(st_off, SolveStatus::Interrupted) && !matches!(st_on, SolveStatus::Interrupted) {
            assert_eq!(
                matches!(st_off, SolveStatus::Sat),
                matches!(st_on, SolveStatus::Sat),
                "trial {trial}: xor=false ({st_off:?}) != xor=true ({st_on:?})"
            );
        }
        if !matches!(st_off, SolveStatus::Interrupted) && !matches!(st_pf, SolveStatus::Interrupted) {
            assert_eq!(
                matches!(st_off, SolveStatus::Sat),
                matches!(st_pf, SolveStatus::Sat),
                "trial {trial}: 1T xor=false ({st_off:?}) != 4T xor=true ({st_pf:?})"
            );
        }
    }
}

#[test]
fn xor_compact_wide_and_adaptive_retire_differential_fuzz() {
    // 1. Wide component (> 64 cols: 6x6 torus has 36*2=72 edge vars) exercising the flat
    //    AlignedBlock512 AVX-512 slab.
    let (w, h) = (6usize, 6usize);
    let n_wide = w * h * 2;
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); w * h];
    let mut e = 0u32;
    for y in 0..h {
        for x in 0..w {
            let u = y * w + x;
            let vr = y * w + (x + 1) % w;
            let vd = ((y + 1) % h) * w + x;
            adj[u].push(e);
            adj[vr].push(e);
            e += 1;
            adj[u].push(e);
            adj[vd].push(e);
            e += 1;
        }
    }
    let mut wide_clauses = Vec::new();
    for v in 0..(w * h) {
        let rhs = v + 1 == w * h;
        let vs = &adj[v];
        for mask in 0..16u8 {
            if ((mask.count_ones() & 1) != 0) != rhs {
                wide_clauses.push(vec![
                    if mask & 1 != 0 { Lit::neg(vs[0]) } else { Lit::pos(vs[0]) },
                    if mask & 2 != 0 { Lit::neg(vs[1]) } else { Lit::pos(vs[1]) },
                    if mask & 4 != 0 { Lit::neg(vs[2]) } else { Lit::pos(vs[2]) },
                    if mask & 8 != 0 { Lit::neg(vs[3]) } else { Lit::pos(vs[3]) },
                ]);
            }
        }
    }
    let wide_st = solve_and_verify_1t(
        n_wide,
        &wide_clauses,
        SolverConfig {
            enable_xor: true,
            gear2_conflict_threshold: 0,
            ..Default::default()
        },
        5000,
    );
    assert_eq!(wide_st, SolveStatus::Unsat, "wide 72-var 6x6 torus Tseitin must be UNSAT");

    // 2. High-component (>= 16 independent XOR components) + 3-SAT noise exercising
    //    `unass_u64`/`true_u64` sync, backtrack undo, and `maybe_retire_unproductive_xors`.
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for trial in 0..24u64 {
        let n_comps = 18usize;
        let n_vars = n_comps * 6;
        let mut clauses = Vec::new();
        for c in 0..n_comps {
            let base = (c * 6) as u32;
            for r in 0..2u32 {
                let vs = [base + r, base + r + 2, base + r + 3];
                let rhs = (next_u64() & 1) != 0;
                for mask in 0..8u8 {
                    if ((mask.count_ones() & 1) != 0) != rhs {
                        clauses.push(vec![
                            if mask & 1 != 0 { Lit::neg(vs[0]) } else { Lit::pos(vs[0]) },
                            if mask & 2 != 0 { Lit::neg(vs[1]) } else { Lit::pos(vs[1]) },
                            if mask & 4 != 0 { Lit::neg(vs[2]) } else { Lit::pos(vs[2]) },
                        ]);
                    }
                }
            }
        }
        // Cross-component random 3-SAT noise.
        for _ in 0..(n_vars * 2) {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                let l = if (next_u64() & 1) == 0 { Lit::pos(v) } else { Lit::neg(v) };
                if !lits.iter().any(|x: &Lit| x.var_idx() == l.var_idx()) {
                    lits.push(l);
                }
            }
            clauses.push(lits);
        }
        let st_off = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                enable_xor: false,
                gear2_conflict_threshold: 50,
                seed: 1000 + trial,
                ..Default::default()
            },
            3000,
        );
        let st_on = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                enable_xor: true,
                gear2_conflict_threshold: 50,
                seed: 1000 + trial,
                ..Default::default()
            },
            3000,
        );
        let st_pf = solve_and_verify_pf(n_vars, &clauses, 4, true, 3000);
        if !matches!(st_off, SolveStatus::Interrupted) && !matches!(st_on, SolveStatus::Interrupted) {
            assert_eq!(st_off, st_on, "trial {trial}: xor=false != xor=true");
        }
        if !matches!(st_off, SolveStatus::Interrupted) && !matches!(st_pf, SolveStatus::Interrupted) {
            assert_eq!(st_off, st_pf, "trial {trial}: 1T != 4T portfolio");
        }
    }
}

#[test]
fn portfolio_4t_8t_16t_matches_1t_on_mixed_circuits() {
    let mut state = 0xDEAD_BEEF_F00D_1234u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for trial in 0..8u64 {
        let n_vars = 32usize;
        let mut clauses = Vec::new();
        // Mix AND gates, short cycles, and random 3-SAT near the phase transition.
        for g in 0..6u32 {
            let o = 24 + g;
            let a = (g * 3) % 24;
            let b = (g * 3 + 1) % 24;
            clauses.push(vec![Lit::neg(o), Lit::pos(a)]);
            clauses.push(vec![Lit::neg(o), Lit::pos(b)]);
            clauses.push(vec![Lit::pos(o), Lit::neg(a), Lit::neg(b)]);
        }
        for _ in 0..105 {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                let l = if (next_u64() & 1) == 0 { Lit::pos(v) } else { Lit::neg(v) };
                if !lits.iter().any(|x: &Lit| x.var_idx() == l.var_idx()) {
                    lits.push(l);
                }
            }
            clauses.push(lits);
        }
        let st_1t = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig { seed: 42 + trial, ..Default::default() },
            5000,
        );
        for threads in [4usize, 8, 16] {
            let st_mt = solve_and_verify_pf(n_vars, &clauses, threads, true, 5000);
            if !matches!(st_1t, SolveStatus::Interrupted)
                && !matches!(st_mt, SolveStatus::Interrupted)
            {
                assert_eq!(st_1t, st_mt, "trial {trial}: 1T != {threads}T portfolio");
            }
        }
    }
}
