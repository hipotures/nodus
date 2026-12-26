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
            for enable_xor in [false, true] {
                let st_mt = solve_and_verify_pf(n_vars, &clauses, threads, enable_xor, 5000);
                if !matches!(st_1t, SolveStatus::Interrupted)
                    && !matches!(st_mt, SolveStatus::Interrupted)
                {
                    assert_eq!(
                        st_1t, st_mt,
                        "trial {trial}: 1T != {threads}T portfolio (xor={enable_xor})"
                    );
                }
            }
        }
    }
}

#[test]
fn fuzz_portfolio_xor_decoupled_shared_space_4t_8t_16t() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/user".into());
    let kissat = Path::new(&home).join("bin/kissat");

    let mut state = 0xD0C0_91EA_CAFE_55AAu64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;
    // Stress mixed XOR + Tseitin + cyclic binary + BVE/cong/factor/probe/sweep + active clause sharing
    // across 4T, 8T, and 16T with BOTH enable_xor = false and enable_xor = true!
    for trial in 0..16usize {
        let n_vars = 40 + (next_u64() as usize) % 24;
        let sat_planted = (trial & 1) == 0;
        let planted: Vec<bool> = (0..n_vars).map(|_| (next_u64() & 1) != 0).collect();
        let mut clauses: Vec<Vec<Lit>> = Vec::new();

        // Inject cyclic binary implications respecting planted assignment on even trials.
        for i in 0..16usize {
            let a = i % n_vars;
            let b = (i + 1) % n_vars;
            let la = Lit::from_var(a as u32, !planted[a]);
            let lb = Lit::from_var(b as u32, planted[b]);
            clauses.push(vec![la, lb]);
        }

        // Inject 6..10 3-var XOR parity equations encoded in pure DIMACS.
        let n_xor = 6 + (next_u64() as usize) % 5;
        for _ in 0..n_xor {
            let mut vs = [0u32; 3];
            vs[0] = (next_u64() as u32) % (n_vars as u32);
            loop {
                vs[1] = (next_u64() as u32) % (n_vars as u32);
                if vs[1] != vs[0] {
                    break;
                }
            }
            loop {
                vs[2] = (next_u64() as u32) % (n_vars as u32);
                if vs[2] != vs[0] && vs[2] != vs[1] {
                    break;
                }
            }
            let rhs = if sat_planted {
                planted[vs[0] as usize] ^ planted[vs[1] as usize] ^ planted[vs[2] as usize]
            } else {
                (next_u64() & 1) != 0
            };
            for mask in 0u32..8 {
                if ((mask.count_ones() & 1) == 1) != rhs {
                    clauses.push(vec![
                        Lit::from_var(vs[0], ((mask >> 0) & 1) == 1),
                        Lit::from_var(vs[1], ((mask >> 1) & 1) == 1),
                        Lit::from_var(vs[2], ((mask >> 2) & 1) == 1),
                    ]);
                }
            }
        }

        // Add random 3-SAT clauses (with a biclique on trial % 2 == 0).
        let n_rand = if sat_planted { n_vars * 2 } else { n_vars * 3 };
        for _ in 0..n_rand {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                if !lits.iter().any(|x: &Lit| x.var_idx() == v as usize) {
                    lits.push(Lit::from_var(v, (next_u64() & 1) != 0));
                }
            }
            if sat_planted && !lits.iter().any(|l| planted[l.var_idx()] ^ l.is_neg()) {
                let v0 = lits[0].var_idx();
                lits[0] = Lit::from_var(v0 as u32, !planted[v0]);
            }
            clauses.push(lits);
        }

        let st_1t = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                gear2_conflict_threshold: 0,
                seed: 5000 + trial as u64,
                ..Default::default()
            },
            5000,
        );
        for threads in [4usize, 8, 16] {
            for enable_xor in [false, true] {
                let st_mt = solve_and_verify_pf(n_vars, &clauses, threads, enable_xor, 5000);
                if !matches!(st_1t, SolveStatus::Interrupted)
                    && !matches!(st_mt, SolveStatus::Interrupted)
                {
                    assert_eq!(
                        st_1t, st_mt,
                        "xor decoupled trial {trial}: 1T != {threads}T (xor={enable_xor})"
                    );
                }
            }
        }

        if kissat.exists() && !matches!(st_1t, SolveStatus::Interrupted) {
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            let mut child = Command::new(&kissat)
                .arg("-q")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            child.stdin.as_mut().unwrap().write_all(dimacs.as_bytes()).unwrap();
            let k_st = match child.wait().unwrap().code() {
                Some(10) => SolveStatus::Sat,
                Some(20) => SolveStatus::Unsat,
                _ => SolveStatus::Interrupted,
            };
            if k_st != SolveStatus::Interrupted {
                assert_eq!(st_1t, k_st, "xor decoupled trial {trial}: nodus != kissat");
            }
        }

        match st_1t {
            SolveStatus::Sat => sat_cnt += 1,
            SolveStatus::Unsat => unsat_cnt += 1,
            SolveStatus::Interrupted => {}
        }
    }
    assert!(sat_cnt > 0 && unsat_cnt > 0, "sat={sat_cnt}, unsat={unsat_cnt}");
}

#[test]
fn fuzz_high_binary_mux_implications_probe_hbr_vs_kissat() {
    use nodus::LratWriter;
    use std::io::Write;
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct MemBuf(Arc<Mutex<Vec<u8>>>);
    impl Write for MemBuf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/user".into());
    let kissat = Path::new(&home).join("bin/kissat");
    let lrat_check = Path::new(&home).join("bin/lrat-check");

    let mut state = 0xB1A6_9B0B_E55E_0001u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;
    for trial in 0..60usize {
        let n_vars = 22 + (next_u64() as usize) % 18;
        let sat_planted = (trial & 1) == 0;
        let planted: Vec<bool> = (0..n_vars).map(|_| (next_u64() & 1) != 0).collect();
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        // ~65% binary clauses (mux/implication chains & diamonds matching recta h4+ density).
        let n_bin = if sat_planted {
            n_vars * 2 + (next_u64() as usize) % n_vars
        } else {
            n_vars * 2 + (next_u64() as usize) % (n_vars * 2)
        };
        for _ in 0..n_bin {
            let v0 = (next_u64() as u32) % (n_vars as u32);
            let mut v1 = (next_u64() as u32) % (n_vars as u32);
            while v1 == v0 {
                v1 = (next_u64() as u32) % (n_vars as u32);
            }
            let mut cl = vec![
                Lit::from_var(v0, (next_u64() & 1) != 0),
                Lit::from_var(v1, (next_u64() & 1) != 0),
            ];
            if sat_planted && !cl.iter().any(|l| planted[l.var_idx()] ^ l.is_neg()) {
                cl[0] = Lit::from_var(v0, !planted[v0 as usize]);
            }
            clauses.push(cl);
        }
        // ~35% ternary clauses (XOR-like and HBR-triggering constraints).
        let n_tri = n_bin / 2;
        for _ in 0..n_tri {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                if !lits.iter().any(|x: &Lit| x.var_idx() == v as usize) {
                    lits.push(Lit::from_var(v, (next_u64() & 1) != 0));
                }
            }
            if sat_planted && !lits.iter().any(|l| planted[l.var_idx()] ^ l.is_neg()) {
                let v0 = lits[0].var_idx();
                lits[0] = Lit::from_var(v0 as u32, !planted[v0]);
            }
            clauses.push(lits);
        }

        let st_1t = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                gear2_conflict_threshold: 0,
                seed: 7000 + trial as u64,
                ..Default::default()
            },
            5000,
        );
        let st_pf = solve_and_verify_pf(n_vars, &clauses, 4, false, 5000);
        assert_eq!(st_1t, st_pf, "trial {trial}: 1T != 4T portfolio");

        if kissat.exists() {
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            let mut child = Command::new(&kissat)
                .arg("-q")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            child.stdin.as_mut().unwrap().write_all(dimacs.as_bytes()).unwrap();
            let kcode = child.wait().unwrap().code();
            let k_st = match kcode {
                Some(10) => SolveStatus::Sat,
                Some(20) => SolveStatus::Unsat,
                _ => SolveStatus::Interrupted,
            };
            if k_st != SolveStatus::Interrupted {
                assert_eq!(st_1t, k_st, "trial {trial}: nodus != kissat");
            }
        }

        if st_1t == SolveStatus::Sat {
            sat_cnt += 1;
        } else if st_1t == SolveStatus::Unsat {
            unsat_cnt += 1;
            if lrat_check.exists() {
                let buf = MemBuf::default();
                let mut sp = Solver::new(n_vars, SolverConfig::default());
                sp.attach_lrat(LratWriter::new(Box::new(buf.clone())));
                for cl in &clauses {
                    sp.add_clause(cl);
                }
                assert_eq!(sp.solve(SolveBudget::default()), SolveStatus::Unsat);
                sp.flush_lrat().unwrap();
                let tmp = std::env::temp_dir().join(format!("nodus_reg_hbr_{trial}"));
                let _ = std::fs::create_dir_all(&tmp);
                let cnf_p = tmp.join("t.cnf");
                let lrat_p = tmp.join("t.lrat");
                let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
                for cl in &clauses {
                    for &l in cl {
                        dimacs.push_str(&format!("{} ", l.to_dimacs()));
                    }
                    dimacs.push_str("0\n");
                }
                std::fs::write(&cnf_p, dimacs).unwrap();
                std::fs::write(&lrat_p, buf.0.lock().unwrap().as_slice()).unwrap();
                let out = Command::new(&lrat_check)
                    .arg(&cnf_p)
                    .arg(&lrat_p)
                    .output()
                    .unwrap();
                let _ = std::fs::remove_dir_all(&tmp);
                assert!(
                    out.status.success(),
                    "trial {trial}: lrat-check failed: {}",
                    String::from_utf8_lossy(&out.stdout)
                );
            }
        }
    }
    assert!(sat_cnt > 0 && unsat_cnt > 0, "sat={sat_cnt}, unsat={unsat_cnt}");
}

#[test]
fn fuzz_sweep_miter_and_cyclic_circuits_vs_kissat() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/user".into());
    let kissat = Path::new(&home).join("bin/kissat");

    let mut state = 0x5EE9_C12C_017E_0002u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for trial in 0..40usize {
        // Construct equivalent/miter subcircuits (absorption, XOR cancellation, cyclic binary)
        // plus random ternary clauses so sweeping fires heavily on both SAT and UNSAT.
        let n_inputs = 12usize;
        let mut next_v = n_inputs as u32;
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        for i in 0..6u32 {
            let a = i % (n_inputs as u32);
            let b = (i + 3) % (n_inputs as u32);
            let mid = next_v;
            let out = next_v + 1;
            next_v += 2;
            if (i & 1) == 0 {
                // mid = a | b, out = a & mid  (=> out <=> a)
                clauses.push(vec![Lit::neg(mid), Lit::pos(a), Lit::pos(b)]);
                clauses.push(vec![Lit::pos(mid), Lit::neg(a)]);
                clauses.push(vec![Lit::pos(mid), Lit::neg(b)]);
                clauses.push(vec![Lit::neg(out), Lit::pos(a)]);
                clauses.push(vec![Lit::neg(out), Lit::pos(mid)]);
                clauses.push(vec![Lit::pos(out), Lit::neg(a), Lit::neg(mid)]);
            } else {
                // mid = a ^ b, out = mid ^ b  (=> out <=> a)
                clauses.push(vec![Lit::pos(mid), Lit::pos(a), Lit::neg(b)]);
                clauses.push(vec![Lit::pos(mid), Lit::neg(a), Lit::pos(b)]);
                clauses.push(vec![Lit::neg(mid), Lit::pos(a), Lit::pos(b)]);
                clauses.push(vec![Lit::neg(mid), Lit::neg(a), Lit::neg(b)]);
                clauses.push(vec![Lit::pos(out), Lit::pos(mid), Lit::neg(b)]);
                clauses.push(vec![Lit::pos(out), Lit::neg(mid), Lit::pos(b)]);
                clauses.push(vec![Lit::neg(out), Lit::pos(mid), Lit::pos(b)]);
                clauses.push(vec![Lit::neg(out), Lit::neg(mid), Lit::neg(b)]);
            }
            if trial % 3 == 0 && i == 0 {
                // Miter contradiction on odd trials
                clauses.push(vec![Lit::pos(out), Lit::pos(a)]);
                clauses.push(vec![Lit::neg(out), Lit::neg(a)]);
            }
        }
        let n_vars = next_v as usize;
        // Add random ternary clauses over inputs & outputs
        let n_tri = 25 + (next_u64() as usize) % 25;
        for _ in 0..n_tri {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                if !lits.iter().any(|x: &Lit| x.var_idx() == v as usize) {
                    lits.push(Lit::from_var(v, (next_u64() & 1) != 0));
                }
            }
            clauses.push(lits);
        }

        let st_1t = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                gear2_conflict_threshold: 0,
                seed: 9000 + trial as u64,
                ..Default::default()
            },
            5000,
        );
        let st_pf = solve_and_verify_pf(n_vars, &clauses, 4, false, 5000);
        assert_eq!(st_1t, st_pf, "sweep trial {trial}: 1T != 4T portfolio");

        if kissat.exists() {
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            let mut child = Command::new(&kissat)
                .arg("-q")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            child.stdin.as_mut().unwrap().write_all(dimacs.as_bytes()).unwrap();
            let k_st = match child.wait().unwrap().code() {
                Some(10) => SolveStatus::Sat,
                Some(20) => SolveStatus::Unsat,
                _ => SolveStatus::Interrupted,
            };
            if k_st != SolveStatus::Interrupted {
                assert_eq!(st_1t, k_st, "sweep trial {trial}: nodus != kissat");
            }
        }
    }
}

#[test]
fn bug4_bug5_incremental_xor_and_assumptions_compact_and_wide() {
    // 1. Compact component (<= 64 vars): incremental add_xor + assumptions + failed core check.
    let mut s = Solver::new(
        8,
        SolverConfig {
            enable_xor: true,
            enable_bve: true,
            enable_factor: true,
            ..Default::default()
        },
    );
    s.add_xor(&[0, 1, 2], false);
    s.add_xor(&[1, 2, 3], true); // => 0 ^ 3 = 1
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
    let c1 = s.stats().xor_components;
    assert_eq!(c1, 1);

    // Assumptions forcing 0 = false, 3 = false contradict 0 ^ 3 = 1.
    let st_assump = s.solve_with_assumptions(&[Lit::neg(0), Lit::neg(3)], SolveBudget::default());
    assert_eq!(st_assump, SolveStatus::Unsat);
    let core = s.failed_assumptions();
    assert!(!core.is_empty(), "expected non-empty failed assumptions core");

    // Incremental add_xor must rebuild cleanly without duplicating xor_components.
    s.add_xor(&[3, 4, 5], false);
    let st_sat = s.solve(SolveBudget::default());
    assert_eq!(st_sat, SolveStatus::Sat);
    let b = |v: u32| s.value(Lit::pos(v)).unwrap();
    assert_eq!(b(0) ^ b(1) ^ b(2), false);
    assert_eq!(b(1) ^ b(2) ^ b(3), true);
    assert_eq!(b(3) ^ b(4) ^ b(5), false);
    assert_eq!(s.stats().xor_components, 2); // c1 (1) + 1 fresh rebuilt component (1)

    // 2. Wide component (> 64 vars, exercises AVX-512 AlignedBlock512 slab) with assumptions.
    let n_wide = 72usize;
    let mut sw = Solver::new(
        n_wide,
        SolverConfig {
            enable_xor: true,
            enable_bve: true,
            enable_factor: true,
            ..Default::default()
        },
    );
    for i in 0..70u32 {
        sw.add_xor(&[i, i + 1, i + 2], (i % 3) == 0);
    }
    assert_eq!(sw.solve(SolveBudget::default()), SolveStatus::Sat);
    for i in 0..70u32 {
        let parity = sw.value(Lit::pos(i)).unwrap()
            ^ sw.value(Lit::pos(i + 1)).unwrap()
            ^ sw.value(Lit::pos(i + 2)).unwrap();
        assert_eq!(parity, (i % 3) == 0, "wide XOR eq {i} violated");
    }
    // Add a wide equation tying 0..72 together incrementally, then verify with assumptions.
    let all_vars: Vec<u32> = (0..n_wide as u32).collect();
    let expected_rhs = (0..n_wide as u32).fold(false, |acc, v| acc ^ sw.value(Lit::pos(v)).unwrap());
    sw.add_xor(&all_vars, !expected_rhs);
    // Note: adding an XOR on 72 vars with opposite parity over the chain may still be SAT
    // by changing the 2 free variables (v0, v1); verify whatever model is returned satisfies ALL eqs!
    let st_w2 = sw.solve(SolveBudget::default());
    if st_w2 == SolveStatus::Sat {
        for i in 0..70u32 {
            let parity = sw.value(Lit::pos(i)).unwrap()
                ^ sw.value(Lit::pos(i + 1)).unwrap()
                ^ sw.value(Lit::pos(i + 2)).unwrap();
            assert_eq!(parity, (i % 3) == 0);
        }
        let tot = (0..n_wide as u32).fold(false, |acc, v| acc ^ sw.value(Lit::pos(v)).unwrap());
        assert_eq!(tot, !expected_rhs);
    }
}

#[test]
fn chrono_threshold_1_vs_disabled_differential_fuzz() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/user".into());
    let kissat = Path::new(&home).join("bin/kissat");

    let mut state = 0xC420_7E57_9A1B_0007u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;
    for trial in 0..24usize {
        let n_vars = 28 + (next_u64() as usize) % 24;
        let sat_planted = (trial & 1) == 0;
        let planted: Vec<bool> = (0..n_vars).map(|_| (next_u64() & 1) != 0).collect();
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        let n_cl = if sat_planted {
            (n_vars * 41) / 10
        } else {
            (n_vars * 46) / 10
        };
        for _ in 0..n_cl {
            let mut lits = Vec::with_capacity(3);
            while lits.len() < 3 {
                let v = (next_u64() as u32) % (n_vars as u32);
                if !lits.iter().any(|x: &Lit| x.var_idx() == v as usize) {
                    lits.push(Lit::from_var(v, (next_u64() & 1) != 0));
                }
            }
            if sat_planted && !lits.iter().any(|l| planted[l.var_idx()] ^ l.is_neg()) {
                let v0 = lits[0].var_idx();
                lits[0] = Lit::from_var(v0 as u32, !planted[v0]);
            }
            clauses.push(lits);
        }

        let st_chrono = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                chrono_threshold: 1,
                enable_xor: false,
                seed: 3100 + trial as u64,
                ..Default::default()
            },
            3000,
        );
        let st_nono = solve_and_verify_1t(
            n_vars,
            &clauses,
            SolverConfig {
                chrono_threshold: u32::MAX,
                enable_xor: false,
                seed: 3100 + trial as u64,
                ..Default::default()
            },
            3000,
        );
        if st_chrono != SolveStatus::Interrupted && st_nono != SolveStatus::Interrupted {
            assert_eq!(
                st_chrono, st_nono,
                "chrono trial {trial}: chrono=1 ({st_chrono:?}) != disabled ({st_nono:?})"
            );
        }
        if kissat.exists() && st_chrono != SolveStatus::Interrupted {
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            let mut child = Command::new(&kissat)
                .arg("-q")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            child.stdin.as_mut().unwrap().write_all(dimacs.as_bytes()).unwrap();
            let k_st = match child.wait().unwrap().code() {
                Some(10) => SolveStatus::Sat,
                Some(20) => SolveStatus::Unsat,
                _ => SolveStatus::Interrupted,
            };
            if k_st != SolveStatus::Interrupted {
                assert_eq!(st_chrono, k_st, "chrono trial {trial}: nodus != kissat");
            }
        }
        match st_chrono {
            SolveStatus::Sat => sat_cnt += 1,
            SolveStatus::Unsat => unsat_cnt += 1,
            SolveStatus::Interrupted => {}
        }
    }
    assert!(sat_cnt > 0 && unsat_cnt > 0, "sat={sat_cnt}, unsat={unsat_cnt}");
}

#[test]
fn incremental_xor_after_bve_elimination_soundness() {
    // 1. UNSAT variant: var 0 is inside a single length-3 explicit XOR (skipped by init_xor_engine
    //    because component size < 2 and len < 5), eliminated by BVE in round 1, then a second
    //    explicit XOR creates a size-2 component referencing var 0 in round 2.
    let cfg = SolverConfig {
        enable_xor: true,
        enable_bve: true,
        enable_inproc: true,
        ..Default::default()
    };
    let mut s = Solver::new(8, cfg);
    s.add_xor(&[0, 1, 2], true);
    for v in 1..8u32 {
        s.freeze_var(v);
    }
    s.add_clause(&[Lit::pos(0), Lit::pos(5)]);
    s.add_clause(&[Lit::neg(0), Lit::pos(6)]);
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);

    s.add_xor(&[2, 3, 4], false);
    s.add_clause(&[Lit::neg(5)]);
    s.add_clause(&[Lit::neg(6)]);
    assert_eq!(
        s.solve(SolveBudget::default()),
        SolveStatus::Unsat,
        "incremental XOR after BVE elimination must be UNSAT"
    );

    // 2. SAT variant: verify reconstructed model satisfies ALL explicit XORs and clauses.
    let mut s2 = Solver::new(8, cfg);
    s2.add_xor(&[0, 1, 2], true);
    for v in 1..8u32 {
        s2.freeze_var(v);
    }
    let extra_clauses = vec![
        vec![Lit::pos(0), Lit::pos(5)],
        vec![Lit::neg(0), Lit::pos(6)],
    ];
    for cl in &extra_clauses {
        s2.add_clause(cl);
    }
    assert_eq!(s2.solve(SolveBudget::default()), SolveStatus::Sat);
    s2.add_xor(&[2, 3, 4], false);
    assert_eq!(s2.solve(SolveBudget::default()), SolveStatus::Sat);
    let m: Vec<bool> = (0..8u32)
        .map(|v| s2.value(Lit::pos(v)).unwrap_or(false))
        .collect();
    assert!(m[0] ^ m[1] ^ m[2], "first XOR violated in SAT model: {m:?}");
    assert!(
        !(m[2] ^ m[3] ^ m[4]),
        "second XOR violated in SAT model: {m:?}"
    );
    assert!(
        verify_model(&extra_clauses, |l| {
            let v = m[l.var_idx()];
            Some(if l.is_neg() { !v } else { v })
        }),
        "extra clauses violated in SAT model: {m:?}"
    );
}

#[test]
fn dimacs_parser_rejects_literal_overflow() {
    use nodus::dimacs::try_parse_dimacs_bytes;
    assert!(
        try_parse_dimacs_bytes(b"p cnf 2 1\n4294967296 1 0\n").is_err(),
        "u32 overflow literal must be rejected instead of wrapping to 0"
    );
    assert!(
        try_parse_dimacs_bytes(b"p cnf 2 1\n-4294967297 1 0\n").is_err(),
        "negative u32 overflow literal must be rejected"
    );
    assert!(
        try_parse_dimacs_bytes(b"p cnf 2 1\n1073741824 1 0\n").is_err(),
        "variable index exceeding Reason tag limit (0x3FFF_FFFF) must be rejected"
    );
    assert!(
        try_parse_dimacs_bytes(b"p cnf 1073741824 1\n1 0\n").is_err(),
        "header variable count exceeding 0x3FFF_FFFF must be rejected"
    );
    // Sanity: valid CNF still parses cleanly.
    let inst = try_parse_dimacs_bytes(b"p cnf 2 1\n1 -2 0\n").unwrap();
    assert_eq!(inst.n_vars, 2);
    assert_eq!(inst.clauses.len(), 1);
}
