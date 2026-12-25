use nodus::sat_telemetry::fresh_uuid_hex;
use nodus::{
    Lit, SolveBudget, SolveStatus, Solver, SolverConfig, TelemetryConfig, TelemetrySession,
    VisualisPublisher,
};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

fn visualis_bin() -> Option<PathBuf> {
    if let Ok(home) = env::var("HOME") {
        for rel in [".local/bin/visualis", "bin/visualis"] {
            let p = PathBuf::from(&home).join(rel);
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

#[test]
fn test_visualis_atomic_spool_roundtrip_and_validate() {
    let spool = env::temp_dir().join(format!(
        "nodus_vis_test_{}_{}",
        std::process::id(),
        &fresh_uuid_hex()[..8]
    ));
    fs::create_dir_all(&spool).unwrap();

    let exp_id = "nodus_test_exp_v1".to_string();
    let mut pub_ = VisualisPublisher::init(TelemetryConfig {
        spool_dir: spool.clone(),
        experiment_id: exp_id.clone(),
        title: "Nodus Telemetry Test".to_string(),
        interval: Duration::from_millis(1),
        threads: 1,
        session: Some(TelemetrySession {
            id: "nodus_test_session_v1".to_string(),
            title: "Nodus Test Session".to_string(),
            group_id: "nodus-sat".to_string(),
            group_title: "Nodus SAT".to_string(),
        }),
    })
    .unwrap();

    // Build a small UNSAT CNF (pigeonhole 4->3) to exercise solver + telemetry.
    let mut solver = Solver::new(12, SolverConfig::default());
    // 4 pigeons, 3 holes: var(p, h) = p*3 + h
    for p in 0..4u32 {
        solver.add_clause(&[Lit::pos(p * 3), Lit::pos(p * 3 + 1), Lit::pos(p * 3 + 2)]);
    }
    for h in 0..3u32 {
        for p1 in 0..4u32 {
            for p2 in (p1 + 1)..4u32 {
                solver.add_clause(&[Lit::neg(p1 * 3 + h), Lit::neg(p2 * 3 + h)]);
            }
        }
    }
    pub_.emit_sample("running", &solver.stats()).unwrap();
    let status = solver.solve(SolveBudget::default());
    assert_eq!(status, SolveStatus::Unsat);
    pub_.emit_terminal(status, &solver.stats()).unwrap();

    let exp_dir = spool.join(&exp_id);
    let def_path = exp_dir.join("definitions/00000001.json");
    let pending_dir = exp_dir.join("pending");
    assert!(def_path.exists(), "missing definitions/00000001.json");

    let mut pending_files: Vec<PathBuf> = fs::read_dir(&pending_dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    pending_files.sort();
    assert!(
        pending_files.len() >= 2,
        "expected >= 2 measurement files, found {}",
        pending_files.len()
    );

    if let Some(vis) = visualis_bin() {
        let mut cmd = Command::new(&vis);
        cmd.arg("validate").arg("--check-layout").arg(&def_path);
        for pf in &pending_files {
            cmd.arg(pf);
        }
        let out = cmd.output().expect("failed to execute visualis validate");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "visualis validate --check-layout failed:\nstdout: {stdout}\nstderr: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&spool);
}

#[test]
fn test_cli_no_telemetry_writes_zero_files() {
    let bin = env!("CARGO_BIN_EXE_nodus");
    let spool = env::temp_dir().join(format!(
        "nodus_vis_notel_{}_{}",
        std::process::id(),
        &fresh_uuid_hex()[..8]
    ));
    let cnf = env::temp_dir().join(format!(
        "nodus_vis_notel_{}_{}.cnf",
        std::process::id(),
        &fresh_uuid_hex()[..8]
    ));
    fs::create_dir_all(&spool).unwrap();
    fs::write(&cnf, "p cnf 2 2\n1 2 0\n-1 2 0\n").unwrap();

    let out = Command::new(bin)
        .arg(&cnf)
        .arg("--visualis-spool")
        .arg(&spool)
        .arg("--experiment-id")
        .arg("should_not_exist")
        .arg("--no-telemetry")
        .env("VISUALIS_SPOOL", &spool)
        .output()
        .expect("failed to run nodus CLI");
    assert_eq!(out.status.code(), Some(10));

    let entries: Vec<_> = fs::read_dir(&spool).unwrap().collect();
    assert!(
        entries.is_empty(),
        "expected zero files written with --no-telemetry, found {:?}",
        entries
    );

    let _ = fs::remove_file(&cnf);
    let _ = fs::remove_dir_all(&spool);
}
