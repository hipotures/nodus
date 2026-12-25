//! A/B benchmark harness comparing `nodus` in-process (1-thread or multi-threaded portfolio)
//! against external `kissat`.
//!
//! Usage:
//!   nodus-bench [--timeout-s <N>] [--threads <N>] [--pin <off|ccd0|physical>] <kissat_bin> <cnf_dir1> [cnf_dir2 ...]

use nodus::dimacs::{parse_dimacs_file, verify_model};
use nodus::{
    PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver, SolverConfig,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn run_kissat(kissat_bin: &str, path: &Path, timeout_s: u64) -> (SolveStatus, f64, f64, u64) {
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .arg(format!("{timeout_s}s"))
        .arg(kissat_bin)
        .arg(path)
        .output()
        .expect("failed to run kissat");
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let status = match out.status.code().unwrap_or(124) {
        10 => SolveStatus::Sat,
        20 => SolveStatus::Unsat,
        _ => SolveStatus::Interrupted,
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut proc_ms = wall_ms;
    let mut confs = 0u64;
    for line in stdout.lines() {
        if line.starts_with("c process-time:") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if let Some(pos) = toks.iter().position(|&t| t == "seconds") {
                if pos > 0 {
                    if let Ok(sec) = toks[pos - 1].parse::<f64>() {
                        proc_ms = sec * 1e3;
                    }
                }
            }
        } else if line.starts_with("c conflicts:") {
            if let Some(tok) = line.split_whitespace().nth(2) {
                if let Ok(c) = tok.parse::<u64>() {
                    confs = c;
                }
            }
        }
    }
    (status, wall_ms, proc_ms, confs)
}

fn collect_cnfs(dirs: &[String]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for d in dirs {
        let p = Path::new(d);
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("cnf") {
            files.push(p.to_path_buf());
            continue;
        }
        for entry in fs::read_dir(d).expect("failed to read dir") {
            let p = entry.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) == Some("cnf") {
                files.push(p);
            }
        }
    }
    files.sort();
    files
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut timeout_s = 5u64;
    let mut threads = 1usize;
    let mut pin = PinMode::Off;
    let mut enable_xor = true;
    let mut positional = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--timeout-s" && i + 1 < args.len() {
            timeout_s = args[i + 1].parse().expect("invalid timeout");
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--timeout-s=") {
            timeout_s = val.parse().expect("invalid timeout");
            i += 1;
        } else if args[i] == "--threads" && i + 1 < args.len() {
            threads = args[i + 1].parse::<usize>().expect("invalid threads").max(1);
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--threads=") {
            threads = val.parse::<usize>().expect("invalid threads").max(1);
            i += 1;
        } else if args[i] == "--pin" && i + 1 < args.len() {
            pin = PinMode::parse(&args[i + 1]).expect("invalid --pin (off|ccd0|physical)");
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--pin=") {
            pin = PinMode::parse(val).expect("invalid --pin (off|ccd0|physical)");
            i += 1;
        } else if args[i] == "--no-xor" {
            enable_xor = false;
            i += 1;
        } else if args[i] == "--xor" {
            enable_xor = true;
            i += 1;
        } else {
            positional.push(args[i].clone());
            i += 1;
        }
    }
    if positional.len() < 2 {
        eprintln!(
            "Usage: nodus-bench [--timeout-s <N>] [--threads <N>] [--pin <off|ccd0|physical>] <kissat_bin> <cnf_dir1> [cnf_dir2 ...]"
        );
        std::process::exit(1);
    }

    let kissat_bin = &positional[0];
    let dirs = &positional[1..];
    let files = collect_cnfs(dirs);

    println!(
        "Config: threads={} pin={:?} xor={} timeout={}s",
        threads, pin, enable_xor, timeout_s
    );
    println!(
        "{:<22} {:>5} {:>5} {:>4} | {:>9} {:>8} {:>6} {:>7} {:>11} | {:>9} {:>9} {:>8} | {:>6}",
        "instance", "vars", "bin%", "res",
        "nod_ms", "n_conf", "Mp/s", "aggMp", "sh(acc/drp)",
        "k_wall", "k_proc", "k_conf", "ratio"
    );
    println!("{}", "-".repeat(134));

    let mut tot_nodus = 0.0;
    let mut tot_sat_nodus = 0.0;
    let mut tot_unsat_nodus = 0.0;
    let mut tot_kwall = 0.0;
    let mut tot_sat_kwall = 0.0;
    let mut tot_unsat_kwall = 0.0;
    let mut tot_kproc = 0.0;
    let mut tot_nconf = 0u64;
    let mut tot_kconf = 0u64;
    let mut tot_props = 0u64;
    let mut tot_agg_props = 0u64;
    let mut tot_otfs = 0u64;
    let mut tot_shared = 0u64;
    let mut tot_shared_drop = 0u64;
    let mut tot_pf_ms = 0.0f64;
    let mut tot_pf_scc = 0u64;
    let mut tot_pf_cong = 0u64;
    let mut tot_pf_fact = 0u64;
    let mut tot_pf_bve = 0u64;
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;
    let mut nodus_to = 0usize;
    let mut kissat_to = 0usize;
    let mut mismatches = 0usize;

    for p in &files {
        let inst = parse_dimacs_file(p).expect("failed to parse CNF");
        let bin_cnt = inst.clauses.iter().filter(|c| c.len() == 2).count();
        let bin_pct = 100.0 * bin_cnt as f64 / inst.clauses.len().max(1) as f64;

        let t0 = Instant::now();
        let budget = SolveBudget {
            timeout_ms: Some(timeout_s * 1000),
            ..Default::default()
        };
        let base_cfg = SolverConfig {
            enable_xor,
            ..SolverConfig::default()
        };
        let (n_stat, st, model_ok) = if threads == 1 {
            let mut solver = Solver::new(inst.n_vars, base_cfg);
            for cl in &inst.clauses {
                solver.add_clause(cl);
            }
            let st_res = solver.solve(budget);
            let ok = if st_res == SolveStatus::Sat {
                verify_model(&inst.clauses, |l| solver.value(l))
            } else {
                true
            };
            (st_res, solver.stats(), ok)
        } else {
            let mut ps = PortfolioSolver::new(
                inst.n_vars,
                PortfolioConfig {
                    threads,
                    pin,
                    base_config: base_cfg,
                },
            );
            for cl in &inst.clauses {
                ps.add_clause(cl);
            }
            let st_res = ps.solve(budget);
            let ok = if st_res == SolveStatus::Sat {
                verify_model(&inst.clauses, |l| ps.value(l))
            } else {
                true
            };
            (st_res, ps.stats(), ok)
        };
        let nodus_ms = t0.elapsed().as_secs_f64() * 1e3;

        assert!(model_ok, "INVALID MODEL on {:?}", p);
        if n_stat == SolveStatus::Interrupted {
            nodus_to += 1;
        }

        let (k_stat, k_wall, k_proc, k_conf) = run_kissat(kissat_bin, p, timeout_s);
        if k_stat == SolveStatus::Interrupted {
            kissat_to += 1;
        }
        if n_stat != SolveStatus::Interrupted
            && k_stat != SolveStatus::Interrupted
            && n_stat != k_stat
        {
            mismatches += 1;
            eprintln!("MISMATCH on {:?}: nodus={:?} kissat={:?}", p, n_stat, k_stat);
        }

        tot_nodus += nodus_ms;
        tot_kwall += k_wall;
        tot_kproc += k_proc;
        tot_nconf += st.conflicts;
        tot_kconf += k_conf;
        tot_props += st.propagations;
        tot_agg_props += st.agg_propagations;
        tot_otfs += st.otfs_strengthened;
        tot_shared += st.shared_imported;
        tot_shared_drop += st.shared_dropped;
        tot_pf_ms += st.prefork_ms;
        tot_pf_scc += st.scc_merged;
        tot_pf_cong += st.congruent_merged;
        tot_pf_fact += st.factored_vars;
        tot_pf_bve += st.bve_eliminated;

        match k_stat {
            SolveStatus::Sat => {
                sat_cnt += 1;
                tot_sat_nodus += nodus_ms;
                tot_sat_kwall += k_wall;
            }
            SolveStatus::Unsat => {
                unsat_cnt += 1;
                tot_unsat_nodus += nodus_ms;
                tot_unsat_kwall += k_wall;
            }
            SolveStatus::Interrupted => {}
        }

        let mps = (st.propagations as f64 / 1e6) / (nodus_ms / 1e3).max(1e-6);
        let agg_mps = (st.agg_propagations as f64 / 1e6) / (nodus_ms / 1e3).max(1e-6);
        let tag = match n_stat {
            SolveStatus::Sat => "SAT",
            SolveStatus::Unsat => "UNS",
            SolveStatus::Interrupted => "TO!",
        };
        let parent = p
            .parent()
            .and_then(|pp| pp.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .trim_start_matches("cnfs_");
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let short_stem = stem
            .strip_prefix("sat_lns_f2_t_")
            .or_else(|| stem.rsplit('_').next())
            .unwrap_or(stem);
        let label = format!("{parent}/{short_stem}");
        let sh_col = if threads > 1 {
            format!("{}/{}", st.shared_imported, st.shared_dropped)
        } else {
            format!("{}/{}", st.xor_extracted_eqs, st.xor_components)
        };
        println!(
            "{:<22} {:>5} {:>4.0}% {:>4} | {:>8.2}ms {:>8} {:>6.1} {:>7.1} {:>11} | {:>8.2}ms {:>8.2}ms {:>8} | {:>5.2}x",
            label,
            inst.n_vars,
            bin_pct,
            tag,
            nodus_ms,
            st.conflicts,
            mps,
            agg_mps,
            sh_col,
            k_wall,
            k_proc,
            k_conf,
            nodus_ms / k_wall.max(0.01)
        );
    }

    println!("{}", "-".repeat(134));
    let total_mps = (tot_props as f64 / 1e6) / (tot_nodus / 1e3).max(1e-6);
    let total_agg_mps = (tot_agg_props as f64 / 1e6) / (tot_nodus / 1e3).max(1e-6);
    let per_thr_mps = total_agg_mps / (threads as f64);
    if sat_cnt > 0 {
        println!(
            "SAT ({} CNFs):   nodus={:.1}ms | kissat wall={:.1}ms | ratio={:.2}x",
            sat_cnt,
            tot_sat_nodus,
            tot_sat_kwall,
            tot_sat_nodus / tot_sat_kwall.max(0.01)
        );
    }
    if unsat_cnt > 0 {
        println!(
            "UNSAT ({} CNFs): nodus={:.1}ms | kissat wall={:.1}ms | ratio={:.2}x",
            unsat_cnt,
            tot_unsat_nodus,
            tot_unsat_kwall,
            tot_unsat_nodus / tot_unsat_kwall.max(0.01)
        );
    }
    println!(
        "TOTAL ({} CNFs, mismatches={}, TO: nodus={}/kissat={}): nodus={:.1}ms ({} conf, win={:.1} / agg={:.1} / per-thr={:.1} Mprops/s, otfs={}, shared={}/{}) | kissat wall={:.1}ms, proc={:.1}ms ({} conf) | wall ratio={:.2}x",
        files.len(),
        mismatches,
        nodus_to,
        kissat_to,
        tot_nodus,
        tot_nconf,
        total_mps,
        total_agg_mps,
        per_thr_mps,
        tot_otfs,
        tot_shared,
        tot_shared_drop,
        tot_kwall,
        tot_kproc,
        tot_kconf,
        tot_nodus / tot_kwall.max(0.01)
    );

    if threads > 1 && tot_pf_ms > 0.0 {
        println!(
            "PREFORK: total={:.1}ms (avg={:.1}ms/CNF) | scc={} cong={} fact={} bve={}",
            tot_pf_ms,
            tot_pf_ms / (files.len() as f64).max(1.0),
            tot_pf_scc,
            tot_pf_cong,
            tot_pf_fact,
            tot_pf_bve
        );
    }
    if mismatches > 0 {
        std::process::exit(2);
    }
}
