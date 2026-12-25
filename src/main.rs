//! Minimal DIMACS CLI for Nodus (`nodus <file.cnf>`).
//! Standard SAT competition exit codes: 10 = SAT, 20 = UNSAT, 0 = INTERRUPTED.

use nodus::dimacs::{parse_dimacs_file, verify_model};
use nodus::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::env;
use std::path::Path;
use std::process;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: nodus <file.cnf> [--timeout-ms <ms>] [--print-model]");
        process::exit(1);
    }

    let cnf_path = Path::new(&args[1]);
    let mut timeout_ms: Option<u64> = None;
    let mut print_model = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--timeout-ms" => {
                i += 1;
                if i < args.len() {
                    timeout_ms = args[i].parse().ok();
                }
            }
            "--print-model" => print_model = true,
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    let inst = match parse_dimacs_file(cnf_path) {
        Ok(inst) => inst,
        Err(e) => {
            eprintln!("Failed to read {}: {e}", cnf_path.display());
            process::exit(1);
        }
    };

    let t0 = Instant::now();
    let mut solver = Solver::new(inst.n_vars, SolverConfig::default());
    for cl in &inst.clauses {
        solver.add_clause(cl);
    }

    let status = solver.solve(SolveBudget {
        timeout_ms,
        ..Default::default()
    });
    let elapsed_s = t0.elapsed().as_secs_f64();
    let st = solver.stats();
    let mps = (st.propagations as f64 / 1e6) / elapsed_s.max(1e-9);

    println!(
        "c nodus time: {:.4}s | conflicts: {} | props: {} ({:.1} Mprops/s) | decisions: {} | restarts: {} | otfs: {}",
        elapsed_s, st.conflicts, st.propagations, mps, st.decisions, st.restarts, st.otfs_strengthened
    );
    println!(
        "c inproc: scc={} trans={} probe(u={},hbr={}) viv(s={},d={},u={}) sub(s={},ssr={}) bve={} xor(eqs={},comps={},props={},confl={})",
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
        st.xor_extracted_eqs,
        st.xor_components,
        st.xor_props,
        st.xor_conflicts
    );

    match status {
        SolveStatus::Sat => {
            if !verify_model(&inst.clauses, |l| solver.value(l)) {
                eprintln!("c ERROR: model verification failed!");
                process::exit(2);
            }
            println!("s SATISFIABLE");
            if print_model {
                print!("v");
                for v in 0..inst.n_vars as u32 {
                    let lit = match solver.value(Lit::pos(v)) {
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
