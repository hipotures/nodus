use nodus::dimacs::parse_dimacs_file;
use nodus::{Lit, LratWriter, SolveBudget, SolveStatus, Solver, SolverConfig};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

/// Shared in-memory buffer implementing `Write + Send` for LRAT unit tests.
#[derive(Clone, Default)]
struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Strict independent pure-Rust LRAT verifier.
///
/// Checks every addition line in exact listed hint order:
/// - Every hint ID must exist in the active clause database.
/// - Under the negation of the derived clause, every hint prior to the final
///   conflict hint must be strictly unit (1 unassigned, 0 satisfied), and the
///   final hint must be falsified (0 unassigned, 0 satisfied).
/// - Deletions remove clause IDs from the active database.
/// - Final proof must derive the empty clause `[]`.
fn verify_lrat_strict(
    n_vars: usize,
    orig_clauses: &[Vec<Lit>],
    proof_text: &str,
) -> Result<(), String> {
    let mut db: HashMap<u64, Vec<i32>> = HashMap::with_capacity(orig_clauses.len() * 2);
    let mut max_id = 0u64;
    let mut has_empty = false;
    for (idx, cl) in orig_clauses.iter().enumerate() {
        let id = (idx + 1) as u64;
        let dcl: Vec<i32> = cl.iter().map(|l| l.to_dimacs()).collect();
        if dcl.is_empty() {
            has_empty = true;
        }
        db.insert(id, dcl);
        max_id = id;
    }

    let mut assign = vec![0i8; n_vars + 2];
    let mut trail: Vec<usize> = Vec::with_capacity(256);

    for (line_no, raw_line) in proof_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 3 {
            return Err(format!("line {}: malformed LRAT line '{}'", line_no + 1, line));
        }
        let id: u64 = toks[0]
            .parse()
            .map_err(|_| format!("line {}: bad clause id '{}'", line_no + 1, toks[0]))?;

        if toks[1] == "d" {
            for &t in &toks[2..] {
                if t == "0" {
                    break;
                }
                let del_id: u64 = t
                    .parse()
                    .map_err(|_| format!("line {}: bad del id '{}'", line_no + 1, t))?;
                db.remove(&del_id);
            }
            continue;
        }

        if id <= max_id {
            return Err(format!(
                "line {}: non-monotonic clause id {} <= {}",
                line_no + 1,
                id,
                max_id
            ));
        }

        // Parse literals until first "0", then hints until second "0".
        let mut i = 1usize;
        let mut lits = Vec::new();
        while i < toks.len() && toks[i] != "0" {
            let l: i32 = toks[i]
                .parse()
                .map_err(|_| format!("line {}: bad literal '{}'", line_no + 1, toks[i]))?;
            let v = l.unsigned_abs() as usize;
            if v >= assign.len() {
                assign.resize(v + 1, 0);
            }
            lits.push(l);
            i += 1;
        }
        if i >= toks.len() || toks[i] != "0" {
            return Err(format!("line {}: missing 0 after literals", line_no + 1));
        }
        i += 1;
        let mut hints = Vec::new();
        while i < toks.len() && toks[i] != "0" {
            let h: i64 = toks[i]
                .parse()
                .map_err(|_| format!("line {}: bad hint '{}'", line_no + 1, toks[i]))?;
            if h <= 0 {
                return Err(format!(
                    "line {}: RAT negative hint {} not expected for RUP step",
                    line_no + 1,
                    h
                ));
            }
            hints.push(h as u64);
            i += 1;
        }
        if i >= toks.len() || toks[i] != "0" {
            return Err(format!("line {}: missing trailing 0 after hints", line_no + 1));
        }

        // Assume negation of `lits` (every lit in `lits` set FALSE).
        trail.clear();
        let mut tautology = false;
        for &l in &lits {
            let v = l.unsigned_abs() as usize;
            let want_val: i8 = if l > 0 { -1 } else { 1 };
            if assign[v] == -want_val {
                tautology = true;
                break;
            }
            if assign[v] == 0 {
                assign[v] = want_val;
                trail.push(v);
            }
        }

        let mut conflict = tautology;
        if !conflict {
            for &hid in &hints {
                let hcl = db.get(&hid).ok_or_else(|| {
                    format!(
                        "line {} (clause {}): hint {} not found in active DB",
                        line_no + 1,
                        id,
                        hid
                    )
                })?;
                let mut sat = false;
                let mut unass_lit = 0i32;
                let mut unass_cnt = 0usize;
                for &hl in hcl {
                    let v = hl.unsigned_abs() as usize;
                    if v >= assign.len() {
                        assign.resize(v + 1, 0);
                    }
                    let a = assign[v];
                    let val = if hl > 0 { a } else { -a };
                    if val == 1 {
                        sat = true;
                        break;
                    } else if val == 0 {
                        unass_lit = hl;
                        unass_cnt += 1;
                    }
                }
                if sat {
                    return Err(format!(
                        "line {} (clause {}): hint {} is already satisfied",
                        line_no + 1,
                        id,
                        hid
                    ));
                }
                if unass_cnt == 0 {
                    conflict = true;
                    break;
                } else if unass_cnt == 1 {
                    let v = unass_lit.unsigned_abs() as usize;
                    assign[v] = if unass_lit > 0 { 1 } else { -1 };
                    trail.push(v);
                } else {
                    return Err(format!(
                        "line {} (clause {}): hint {} is not unit ({} unassigned)",
                        line_no + 1,
                        id,
                        hid,
                        unass_cnt
                    ));
                }
            }
        }

        for &v in &trail {
            assign[v] = 0;
        }
        trail.clear();

        if !conflict {
            return Err(format!(
                "line {} (clause {}): RUP check failed (no conflict reached)",
                line_no + 1,
                id
            ));
        }

        if lits.is_empty() {
            has_empty = true;
        }
        db.insert(id, lits);
        max_id = id;
    }

    if !has_empty {
        return Err("LRAT proof did not derive the empty clause".to_string());
    }
    Ok(())
}

fn lrat_check_bin() -> Option<PathBuf> {
    let home = env::var("HOME").ok()?;
    let p = PathBuf::from(home).join("bin/lrat-check");
    if p.exists() { Some(p) } else { None }
}

fn run_external_lrat_check(bin: &Path, cnf_path: &Path, proof_text: &str, tag: &str) {
    let tmp_proof = env::temp_dir().join(format!("nodus_p4_{}_{}.lrat", std::process::id(), tag));
    fs::write(&tmp_proof, proof_text).unwrap();
    let out = Command::new(bin)
        .arg(cnf_path)
        .arg(&tmp_proof)
        .output()
        .expect("failed to execute lrat-check");
    let _ = fs::remove_file(&tmp_proof);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("VERIFIED"),
        "lrat-check failed on {:?}:\nstdout: {}\nstderr: {}",
        cnf_path,
        stdout,
        stderr
    );
}

#[test]
fn test_lrat_all_12_bench_unsat() {
    let unsat_dir = Path::new("bench/cnfs_unsat");
    if !unsat_dir.exists() {
        return;
    }
    let ext_checker = lrat_check_bin();
    let mut files: Vec<PathBuf> = fs::read_dir(unsat_dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("cnf") {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    files.sort();
    assert_eq!(files.len(), 12, "expected 12 UNSAT CNFs in bench/cnfs_unsat");

    for (idx, p) in files.iter().enumerate() {
        let inst = parse_dimacs_file(p).unwrap();
        let buf = SharedBuf::default();
        let mut solver = Solver::new(inst.n_vars, SolverConfig::default());
        solver.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &inst.clauses {
            solver.add_clause(cl);
        }
        let status = solver.solve(SolveBudget::default());
        assert_eq!(status, SolveStatus::Unsat, "expected UNSAT on {:?}", p);
        solver.flush_lrat().unwrap();

        let proof_bytes = buf.0.lock().unwrap().clone();
        let proof_text = String::from_utf8(proof_bytes).unwrap();
        verify_lrat_strict(inst.n_vars, &inst.clauses, &proof_text)
            .unwrap_or_else(|e| panic!("strict LRAT verify failed on {:?}: {}", p, e));

        if let Some(ref bin) = ext_checker {
            run_external_lrat_check(bin, p, &proof_text, &format!("unsat_{idx}"));
        }
    }
}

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

#[test]
fn test_lrat_50_random_unsat_fuzz() {
    let ext_checker = lrat_check_bin();
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut verified_unsat = 0usize;
    let mut attempt = 0usize;

    while verified_unsat < 50 && attempt < 500 {
        attempt += 1;
        let n_vars = 18 + rng.gen_range(22);
        let n_clauses = ((n_vars as f64) * 4.8) as usize;
        let mut clauses = Vec::with_capacity(n_clauses + 4);

        // Inject occasional tautology and unit clauses to test original clause ID alignment.
        if attempt % 5 == 0 {
            let v = rng.gen_range(n_vars) as u32;
            clauses.push(vec![Lit::pos(v), Lit::neg(v)]);
        }
        if attempt % 7 == 0 {
            let v = rng.gen_range(n_vars) as u32;
            clauses.push(vec![Lit::from_var(v, (rng.next() & 1) != 0)]);
        }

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

        let buf = SharedBuf::default();
        let mut solver = Solver::new(n_vars, SolverConfig::default());
        solver.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            solver.add_clause(cl);
        }
        let status = solver.solve(SolveBudget::default());
        if status != SolveStatus::Unsat {
            continue;
        }
        solver.flush_lrat().unwrap();

        let proof_bytes = buf.0.lock().unwrap().clone();
        let proof_text = String::from_utf8(proof_bytes).unwrap();
        verify_lrat_strict(n_vars, &clauses, &proof_text)
            .unwrap_or_else(|e| panic!("strict LRAT failed on fuzz #{verified_unsat}: {e}"));

        if let Some(ref bin) = ext_checker {
            let tmp_cnf =
                env::temp_dir().join(format!("nodus_p4_fuzz_{}_{}.cnf", std::process::id(), verified_unsat));
            let mut s = format!("p cnf {} {}\n", n_vars, clauses.len());
            for cl in &clauses {
                for &l in cl {
                    s.push_str(&format!("{} ", l.to_dimacs()));
                }
                s.push_str("0\n");
            }
            fs::write(&tmp_cnf, s).unwrap();
            run_external_lrat_check(bin, &tmp_cnf, &proof_text, &format!("fuzz_{verified_unsat}"));
            let _ = fs::remove_file(&tmp_cnf);
        }
        verified_unsat += 1;
    }

    assert_eq!(verified_unsat, 50, "expected 50 verified random UNSAT proofs");
}
