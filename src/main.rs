//! DIMACS CLI for Nodus (`nodus <file.cnf>`).
//! Standard SAT competition exit codes: 10 = SAT, 20 = UNSAT, 0 = INTERRUPTED.

use nodus::dimacs::{parse_dimacs_file, verify_model};
use nodus::{
    Lit, LratWriter, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver,
    SolverConfig, TelemetryConfig, TelemetrySession, VisualisPublisher,
};
use std::env;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, Instant};

fn usage() {
    eprintln!(
        "Usage: nodus <file.cnf> [--time-limit <sec>] [--timeout-ms <ms>] [--print-model] \
         [--threads <N>] [--pin <off|ccd0|physical>] [--lrat <path>] [--xor|--no-xor] \
         [--unsat] [--seed <u64>] \
         [--visualis-spool <dir>] [--experiment-id <id>] [--session-id <id>] \
         [--session-title <title>] [--group-id <id>] [--group-title <title>] \
         [--telemetry-interval-s <f>] [--no-telemetry]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(1);
    }

    let mut cnf_path: Option<PathBuf> = None;
    let mut timeout_ms: Option<u64> = None;
    let mut print_model = false;
    let mut threads: usize = 1;
    let mut pin = PinMode::Off;
    let mut lrat_path: Option<PathBuf> = None;
    let mut enable_xor: Option<bool> = None;
    let mut unsat_mode = false;
    let mut seed: Option<u64> = None;
    let mut visualis_spool: Option<PathBuf> = None;
    let mut experiment_id: Option<String> = None;
    let mut session_id: Option<String> = None;
    let mut session_title: Option<String> = None;
    let mut group_id: Option<String> = None;
    let mut group_title: Option<String> = None;
    let mut telemetry_interval_s: f64 = 5.0;
    let mut no_telemetry = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--time-limit" => {
                i += 1;
                if i < args.len() {
                    if let Ok(sec) = args[i].parse::<f64>() {
                        timeout_ms = Some((sec.max(0.0) * 1000.0).round() as u64);
                    }
                }
            }
            "--timeout-ms" => {
                i += 1;
                if i < args.len() {
                    timeout_ms = args[i].parse().ok();
                }
            }
            "--print-model" => print_model = true,
            "--threads" => {
                i += 1;
                if i < args.len() {
                    threads = args[i].parse().unwrap_or(1).max(1);
                }
            }
            "--pin" => {
                i += 1;
                if i < args.len() {
                    pin = PinMode::parse(&args[i]).unwrap_or_else(|| {
                        eprintln!("Invalid --pin value '{}' (expected off|ccd0|physical)", args[i]);
                        process::exit(1);
                    });
                }
            }
            "--lrat" => {
                i += 1;
                if i < args.len() {
                    lrat_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--xor" => enable_xor = Some(true),
            "--no-xor" => enable_xor = Some(false),
            "--unsat" => unsat_mode = true,
            "--seed" => {
                i += 1;
                if i < args.len() {
                    seed = args[i].parse().ok();
                }
            }
            "--visualis-spool" => {
                i += 1;
                if i < args.len() {
                    visualis_spool = Some(PathBuf::from(&args[i]));
                }
            }
            "--experiment-id" => {
                i += 1;
                if i < args.len() {
                    experiment_id = Some(args[i].clone());
                }
            }
            "--session-id" => {
                i += 1;
                if i < args.len() {
                    session_id = Some(args[i].clone());
                }
            }
            "--session-title" => {
                i += 1;
                if i < args.len() {
                    session_title = Some(args[i].clone());
                }
            }
            "--group-id" => {
                i += 1;
                if i < args.len() {
                    group_id = Some(args[i].clone());
                }
            }
            "--group-title" => {
                i += 1;
                if i < args.len() {
                    group_title = Some(args[i].clone());
                }
            }
            "--telemetry-interval-s" => {
                i += 1;
                if i < args.len() {
                    telemetry_interval_s = args[i].parse::<f64>().unwrap_or(5.0).max(0.05);
                }
            }
            "--no-telemetry" => no_telemetry = true,
            "-h" | "--help" => {
                usage();
                process::exit(0);
            }
            other if !other.starts_with('-') && cnf_path.is_none() => {
                cnf_path = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    let Some(cnf_path) = cnf_path else {
        usage();
        process::exit(1);
    };

    let inst = match parse_dimacs_file(&cnf_path) {
        Ok(inst) => inst,
        Err(e) => {
            eprintln!("Failed to read {}: {e}", cnf_path.display());
            process::exit(1);
        }
    };

    // Resolve Visualis spool: explicit flag overrides VISUALIS_SPOOL env; --no-telemetry disables all writes.
    let eff_spool = if no_telemetry {
        None
    } else {
        visualis_spool.or_else(|| {
            env::var_os("VISUALIS_SPOOL")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
    };

    let mut telemetry: Option<VisualisPublisher> = if let Some(spool_dir) = eff_spool {
        let stem = Path::new(&cnf_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("nodus");
        let exp_id = experiment_id.unwrap_or_else(|| format!("nodus_{stem}"));
        let default_title = format!("Nodus SAT ({stem})");
        let session = if let Some(sid) = session_id {
            Some(TelemetrySession {
                id: sid,
                title: session_title.unwrap_or_else(|| default_title.clone()),
                group_id: group_id.unwrap_or_else(|| "nodus-sat".to_string()),
                group_title: group_title.unwrap_or_else(|| "Nodus SAT".to_string()),
            })
        } else {
            TelemetrySession::from_env(&default_title, "nodus-sat", "Nodus SAT")
        };
        let cfg = TelemetryConfig {
            spool_dir,
            experiment_id: exp_id,
            title: default_title,
            interval: Duration::from_secs_f64(telemetry_interval_s),
            threads,
            session,
        };
        match VisualisPublisher::init(cfg) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("c WARNING: failed to initialize Visualis telemetry: {e}");
                None
            }
        }
    } else {
        None
    };

    let t0 = Instant::now();
    let budget = SolveBudget {
        timeout_ms,
        ..Default::default()
    };

    // LRAT proof generation always runs single-threaded for deterministic RUP chain logging.
    let use_portfolio = threads > 1 && lrat_path.is_none();
    let (status, st, model_vals): (SolveStatus, nodus::SolverStats, Vec<Option<bool>>) =
        if use_portfolio {
            let mut base_config = if unsat_mode {
                SolverConfig::unsat()
            } else {
                SolverConfig::default()
            };
            base_config.enable_sym_break = true;
            if let Some(x) = enable_xor {
                base_config.enable_xor = x;
            }
            if let Some(s) = seed {
                base_config.seed = s;
            }
            let pcfg = PortfolioConfig {
                threads,
                pin,
                base_config,
            };
            let mut ps = PortfolioSolver::new(inst.n_vars, pcfg);
            if let Some(pub_) = telemetry.take() {
                ps.attach_telemetry(pub_);
            }
            for cl in &inst.clauses {
                ps.add_clause(cl);
            }
            let status = ps.solve(budget);
            let mut st = ps.stats();
            let mv = if status == SolveStatus::Sat {
                (0..inst.n_vars as u32)
                    .map(|v| ps.value(Lit::pos(v)))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(pub_) = ps.telemetry_mut() {
                // Report aggregate multi-thread totals on terminal portfolio telemetry.
                st.conflicts = st.agg_conflicts.max(st.conflicts);
                st.propagations = st.agg_propagations.max(st.propagations);
                st.decisions = st.agg_decisions.max(st.decisions);
                st.restarts = st.agg_restarts.max(st.restarts);
                st.viv_strengthened = st.agg_viv_strengthened.max(st.viv_strengthened);
                st.xor_props = st.agg_xor_props.max(st.xor_props);
                let _ = pub_.emit_terminal(status, &st);
            }
            (status, st, mv)
        } else {
            if pin != PinMode::Off {
                let cpus = nodus::sat_parallel::discover_cpus(pin);
                if let Some(&cpu) = cpus.first() {
                    nodus::sat_parallel::pin_current_thread(cpu);
                }
            }
            let (sym_n_vars, sym_clauses) = if lrat_path.is_none() {
                let sym = nodus::sat_sym::break_symmetries(inst.n_vars, &inst.clauses);
                (sym.n_vars, sym.clauses)
            } else {
                (inst.n_vars, Vec::new())
            };
            let mut cfg = if unsat_mode {
                SolverConfig::unsat()
            } else {
                SolverConfig::default()
            };
            if let Some(x) = enable_xor {
                cfg.enable_xor = x;
            }
            if let Some(s) = seed {
                cfg.seed = s;
            }
            let mut solver = Solver::new(sym_n_vars, cfg);
            if let Some(ref lp) = lrat_path {
                let f = match File::create(lp) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("Failed to create LRAT file {}: {e}", lp.display());
                        process::exit(1);
                    }
                };
                solver.attach_lrat(LratWriter::new(Box::new(f)));
            }
            if let Some(pub_) = telemetry.take() {
                solver.attach_telemetry(pub_);
            }
            for cl in &inst.clauses {
                solver.add_clause(cl);
            }
            for cl in &sym_clauses {
                solver.add_clause(cl);
            }
            let status = solver.solve(budget);
            if let Err(e) = solver.flush_lrat() {
                eprintln!("Failed to flush LRAT proof: {e}");
                process::exit(1);
            }
            let st = solver.stats();
            if let Some(pub_) = solver.telemetry_mut() {
                let _ = pub_.emit_terminal(status, &st);
            }
            let mv = if status == SolveStatus::Sat {
                (0..inst.n_vars as u32)
                    .map(|v| solver.value(Lit::pos(v)))
                    .collect()
            } else {
                Vec::new()
            };
            (status, st, mv)
        };

    let elapsed_s = t0.elapsed().as_secs_f64();
    let mps = (st.propagations as f64 / 1e6) / elapsed_s.max(1e-9);

    println!(
        "c nodus time: {:.4}s | threads: {} | conflicts: {} | props: {} ({:.1} Mprops/s) | decisions: {} | restarts: {} | otfs: {} | shared: {}",
        elapsed_s,
        if use_portfolio { threads } else { 1 },
        st.conflicts,
        st.propagations,
        mps,
        st.decisions,
        st.restarts,
        st.otfs_strengthened,
        st.shared_imported
    );
    println!(
        "c inproc: scc={} trans={} probe(u={},hbr={}) viv(s={},d={},u={}) sub(s={},ssr={}) bve={} fact={} cong={} sw(u={},eq={}) xor(eqs={},comps={},props={},confl={})",
        st.scc_merged,
        st.trans_red_removed,
        st.probe_units,
        st.probe_hbr,
        st.viv_strengthened,
        st.viv_deleted,
        st.viv_units,
        st.subsumed,
        st.ssr_strengthened,
        st.bve_eliminated,
        st.factored_vars,
        st.congruent_merged,
        st.swept_units,
        st.swept_equivs,
        st.xor_extracted_eqs,
        st.xor_components,
        st.xor_props,
        st.xor_conflicts
    );

    match status {
        SolveStatus::Sat => {
            let eval_fn = |l: Lit| -> Option<bool> {
                let v = model_vals.get(l.var_idx()).copied().flatten()?;
                Some(if l.is_neg() { !v } else { v })
            };
            if !verify_model(&inst.clauses, eval_fn) {
                eprintln!("c ERROR: model verification failed!");
                process::exit(2);
            }
            println!("s SATISFIABLE");
            if print_model {
                print!("v");
                for v in 0..inst.n_vars as u32 {
                    let lit = match eval_fn(Lit::pos(v)) {
                        Some(true) => (v as i32) + 1,
                        _ => -((v as i32) + 1),
                    };
                    print!(" {lit}");
                }
                println!(" 0");
            }
            process::exit(10);
        }
        SolveStatus::Unsat => {
            println!("s UNSATISFIABLE");
            process::exit(20);
        }
        SolveStatus::Interrupted => {
            println!("s UNKNOWN");
            process::exit(0);
        }
    }
}
