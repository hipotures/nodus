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
                if db.remove(&del_id).is_none() {
                    return Err(format!(
                        "line {}: deleting unknown or already-deleted clause id {}",
                        line_no + 1,
                        del_id
                    ));
                }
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
        let mut hints: Vec<i64> = Vec::new();
        while i < toks.len() && toks[i] != "0" {
            let h: i64 = toks[i]
                .parse()
                .map_err(|_| format!("line {}: bad hint '{}'", line_no + 1, toks[i]))?;
            if h == 0 {
                break;
            }
            hints.push(h);
            i += 1;
        }
        if i >= toks.len() || toks[i] != "0" {
            return Err(format!("line {}: missing trailing 0 after hints", line_no + 1));
        }

        // Split hints into optional leading RUP prefix (positive IDs) and RAT blocks
        // starting at each negative witness clause ID `-wid`.
        let mut rup_prefix: Vec<u64> = Vec::new();
        let mut rat_blocks: Vec<(u64, Vec<u64>)> = Vec::new();
        let mut in_rat = false;
        for &h in &hints {
            if h < 0 {
                in_rat = true;
                rat_blocks.push(((-h) as u64, Vec::new()));
            } else if in_rat {
                rat_blocks.last_mut().unwrap().1.push(h as u64);
            } else {
                rup_prefix.push(h as u64);
            }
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
            for &hid in &rup_prefix {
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

        if !conflict && !lits.is_empty() {
            // Verify RAT on pivot `lits[0]`: every active clause containing `-pivot`
            // must appear as a negative witness (or be tautological with `lits`).
            let pivot = lits[0];
            let neg_pivot = -pivot;
            let base_trail_len = trail.len();
            let mut witnessed = std::collections::HashSet::new();
            for (wid, whints) in &rat_blocks {
                let wcl = db.get(wid).ok_or_else(|| {
                    format!(
                        "line {} (clause {}): RAT witness {} not found in active DB",
                        line_no + 1,
                        id,
                        wid
                    )
                })?;
                if !wcl.contains(&neg_pivot) {
                    return Err(format!(
                        "line {} (clause {}): RAT witness {} missing -pivot {}",
                        line_no + 1,
                        id,
                        wid,
                        neg_pivot
                    ));
                }
                witnessed.insert(*wid);
                let mut w_conflict = false;
                for &wl in wcl {
                    if wl == neg_pivot {
                        continue;
                    }
                    let v = wl.unsigned_abs() as usize;
                    if v >= assign.len() {
                        assign.resize(v + 1, 0);
                    }
                    let want_val: i8 = if wl > 0 { -1 } else { 1 };
                    if assign[v] == -want_val {
                        w_conflict = true;
                        break;
                    }
                    if assign[v] == 0 {
                        assign[v] = want_val;
                        trail.push(v);
                    }
                }
                if !w_conflict {
                    for &hid in whints {
                        let hcl = db.get(&hid).ok_or_else(|| {
                            format!(
                                "line {} (clause {}): RAT hint {} not found",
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
                                "line {} (clause {}): RAT hint {} already satisfied",
                                line_no + 1,
                                id,
                                hid
                            ));
                        }
                        if unass_cnt == 0 {
                            w_conflict = true;
                            break;
                        } else if unass_cnt == 1 {
                            let v = unass_lit.unsigned_abs() as usize;
                            assign[v] = if unass_lit > 0 { 1 } else { -1 };
                            trail.push(v);
                        } else {
                            return Err(format!(
                                "line {} (clause {}): RAT hint {} not unit ({} unass)",
                                line_no + 1,
                                id,
                                hid,
                                unass_cnt
                            ));
                        }
                    }
                }
                for &v in &trail[base_trail_len..] {
                    assign[v] = 0;
                }
                trail.truncate(base_trail_len);
                if !w_conflict {
                    return Err(format!(
                        "line {} (clause {}): RAT check failed for witness {}",
                        line_no + 1,
                        id,
                        wid
                    ));
                }
            }
            for (&cid, c) in &db {
                if c.contains(&neg_pivot) && !witnessed.contains(&cid) {
                    return Err(format!(
                        "line {} (clause {}): missing RAT witness for active clause {} containing {}",
                        line_no + 1,
                        id,
                        cid,
                        neg_pivot
                    ));
                }
            }
            conflict = true;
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

fn check_proof_case(name: &str, n_vars: usize, clauses: &[Vec<Lit>], expect_cong: bool, expect_fact: bool) {
    let ext_checker = lrat_check_bin();
    let buf = SharedBuf::default();
    let mut cfg = SolverConfig::default();
    if expect_fact && !expect_cong {
        cfg.enable_congruence = false;
    }
    let mut solver = Solver::new(n_vars, cfg);
    solver.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for cl in clauses {
        solver.add_clause(cl);
    }
    let status = solver.solve(SolveBudget::default());
    assert_eq!(status, SolveStatus::Unsat, "{name}: expected UNSAT");
    solver.flush_lrat().unwrap();
    let st = solver.stats();
    if expect_cong {
        assert!(st.congruent_merged > 0, "{name}: expected congruent_merged > 0, got {}", st.congruent_merged);
    }
    if expect_fact {
        assert!(st.factored_vars > 0, "{name}: expected factored_vars > 0, got {}", st.factored_vars);
    }
    let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    verify_lrat_strict(n_vars, clauses, &proof_text)
        .unwrap_or_else(|e| panic!("strict LRAT failed on {name}: {e}"));
    if let Some(ref bin) = ext_checker {
        let tmp_cnf = env::temp_dir().join(format!("nodus_p3_{}_{}.cnf", std::process::id(), name));
        let mut s = format!("p cnf {} {}\n", n_vars, clauses.len());
        for cl in clauses {
            for &l in cl {
                s.push_str(&format!("{} ", l.to_dimacs()));
            }
            s.push_str("0\n");
        }
        fs::write(&tmp_cnf, s).unwrap();
        run_external_lrat_check(bin, &tmp_cnf, &proof_text, name);
        let _ = fs::remove_file(&tmp_cnf);
    }
}

fn push_xor_gate(cl: &mut Vec<Vec<Lit>>, out: u32, inputs: &[u32]) {
    let k = inputs.len();
    for mask in 0u32..(1u32 << k) {
        let par = (mask.count_ones() & 1) != 0;
        let mut c = vec![if par { Lit::pos(out) } else { Lit::neg(out) }];
        for (j, &v) in inputs.iter().enumerate() {
            c.push(if ((mask >> j) & 1) != 0 { Lit::neg(v) } else { Lit::pos(v) });
        }
        cl.push(c);
    }
}

#[test]
fn test_lrat_certified_congruence_and_factor() {
    // 1. Duplicate AND + XOR2 + ITE + XOR3 gates with mismatching output assertions (UNSAT).
    let mut cl1 = Vec::new();
    let (a, b, c, o1, o2, x1, x2, i1, i2, t1, t2) = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    // o1 = a & b, o2 = a & b, o1 != o2
    for o in [o1, o2] {
        cl1.push(vec![Lit::neg(o), Lit::pos(a)]);
        cl1.push(vec![Lit::neg(o), Lit::pos(b)]);
        cl1.push(vec![Lit::pos(o), Lit::neg(a), Lit::neg(b)]);
    }
    // x1 = a ^ b, x2 = a ^ b
    push_xor_gate(&mut cl1, x1, &[a, b]);
    push_xor_gate(&mut cl1, x2, &[a, b]);
    // i1 = ITE(a, b, c), i2 = ITE(a, b, c)
    for o in [i1, i2] {
        cl1.push(vec![Lit::neg(a), Lit::neg(b), Lit::pos(o)]);
        cl1.push(vec![Lit::pos(a), Lit::neg(c), Lit::pos(o)]);
        cl1.push(vec![Lit::neg(a), Lit::pos(b), Lit::neg(o)]);
        cl1.push(vec![Lit::pos(a), Lit::pos(c), Lit::neg(o)]);
    }
    // t1 = a ^ b ^ c, t2 = a ^ b ^ c
    push_xor_gate(&mut cl1, t1, &[a, b, c]);
    push_xor_gate(&mut cl1, t2, &[a, b, c]);
    // Force t1 != t2 (and o1 == o2, x1 == x2, i1 == i2) so congruence derives UNSAT.
    cl1.push(vec![Lit::pos(t1), Lit::pos(t2)]);
    cl1.push(vec![Lit::neg(t1), Lit::neg(t2)]);
    check_proof_case("cong_and_xor2_ite_xor3", 11, &cl1, true, false);

    // 2. Immediate congruence contradiction (x <=> ~x).
    let mut cl2 = Vec::new();
    cl2.push(vec![Lit::neg(2), Lit::pos(0)]);
    cl2.push(vec![Lit::neg(2), Lit::pos(1)]);
    cl2.push(vec![Lit::pos(2), Lit::neg(0), Lit::neg(1)]);
    // ~2 <=> (0 & 1)
    cl2.push(vec![Lit::pos(2), Lit::pos(0)]);
    cl2.push(vec![Lit::pos(2), Lit::pos(1)]);
    cl2.push(vec![Lit::neg(2), Lit::neg(0), Lit::neg(1)]);
    check_proof_case("cong_and_contradiction", 3, &cl2, false, false);

    // 3. Explicit 4x5 biclique factoring UNSAT (exercises RAT steps + negative witnesses).
    let mut cl3 = Vec::new();
    let ls: Vec<u32> = (0..4).collect();
    let qs: Vec<Vec<Lit>> = (0..5)
        .map(|j| {
            let v1 = 4 + 2 * j as u32;
            let v2 = 5 + 2 * j as u32;
            vec![Lit::pos(v1), Lit::pos(v2)]
        })
        .collect();
    for &l in &ls {
        for q in &qs {
            let mut c = vec![Lit::pos(l)];
            c.extend_from_slice(q);
            cl3.push(c);
        }
        // Force every l in L false so all 5 quotient clauses must hold.
        cl3.push(vec![Lit::neg(l)]);
    }
    // Wait: force every q[j] false so (l_0 | l_1 | l_2 | l_3) and ~l_i make it UNSAT.
    // Specifically: keep biclique intact and add a contradicting PHP-like / 2-var core on qs!
    let mut cl3b = Vec::new();
    for &l in &ls {
        for q in &qs {
            let mut c = vec![Lit::pos(l)];
            c.extend_from_slice(q);
            cl3b.push(c);
        }
    }
    // Add a non-binary 3-var UNSAT core on (0, 1, 2) so certified Tarjan SCC does not
    // resolve the contradiction before biclique factoring runs.
    for mask in 0u32..8 {
        cl3b.push(vec![
            if (mask & 1) != 0 { Lit::pos(0) } else { Lit::neg(0) },
            if (mask & 2) != 0 { Lit::pos(1) } else { Lit::neg(1) },
            if (mask & 4) != 0 { Lit::pos(2) } else { Lit::neg(2) },
        ]);
    }
    check_proof_case("factor_4x5_biclique_rat", 14, &cl3b, false, true);

    // 4. Genuine search-driven 4x5 biclique UNSAT (forces solver to search over factored x!).
    let mut cl4 = Vec::new();
    for &l in &ls {
        for q in &qs {
            let mut c = vec![Lit::pos(l)];
            c.extend_from_slice(q);
            cl4.push(c);
        }
    }
    // Force all l_i equal to ~z and all q_j literals false when z=0, and force z=0 via 3-var clauses.
    let z = 14u32;
    for &l in &ls {
        cl4.push(vec![Lit::neg(l), Lit::pos(z)]);
        cl4.push(vec![Lit::pos(l), Lit::neg(z)]);
    }
    for j in 0..5u32 {
        let v1 = 4 + 2 * j;
        let v2 = 5 + 2 * j;
        cl4.push(vec![Lit::neg(v1), Lit::neg(v2)]);
    }
    // Force every pair in q0 false using a small unsatisfiable core on (4, 5, z).
    cl4.push(vec![Lit::pos(4), Lit::neg(z)]);
    cl4.push(vec![Lit::pos(5), Lit::neg(z)]);
    cl4.push(vec![Lit::neg(4), Lit::pos(z)]);
    cl4.push(vec![Lit::neg(5), Lit::pos(z)]);
    check_proof_case("factor_4x5_search_rat", 15, &cl4, false, true);
}

#[test]
fn test_lrat_probe_failed_literals_and_dominator_hbr() {
    let run_case = |label: &str, n_vars: usize, clauses: &[Vec<Lit>], expect_unit: bool, expect_hbr: bool| {
        let buf = SharedBuf::default();
        let writer = LratWriter::new(Box::new(buf.clone()));
        let mut s = Solver::new(
            n_vars,
            SolverConfig {
                enable_congruence: false,
                enable_factor: false,
                enable_sweep: false,
                ..Default::default()
            },
        );
        s.attach_lrat(writer);
        for cl in clauses {
            s.add_clause(cl);
        }
        let st = s.solve(SolveBudget::default());
        assert_eq!(st, SolveStatus::Unsat, "{label}: expected UNSAT");
        s.flush_lrat().unwrap();
        let stats = s.stats();
        if expect_unit {
            assert!(
                stats.probe_units > 0,
                "{label}: expected probe_units > 0, got {}",
                stats.probe_units
            );
        }
        if expect_hbr {
            assert!(
                stats.probe_hbr > 0,
                "{label}: expected probe_hbr > 0, got {}",
                stats.probe_hbr
            );
        }
        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(n_vars, clauses, &proof_text)
            .unwrap_or_else(|e| panic!("{label}: strict LRAT failed: {e}"));
        let lrat_check = PathBuf::from(env::var("HOME").unwrap_or_else(|_| "/home/user".into()))
            .join("bin/lrat-check");
        if lrat_check.exists() {
            let tmp_dir = env::temp_dir().join(format!("nodus_lrat_probe_{label}"));
            let _ = fs::create_dir_all(&tmp_dir);
            let cnf_path = tmp_dir.join("case.cnf");
            let lrat_path = tmp_dir.join("case.lrat");
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            fs::write(&cnf_path, dimacs).unwrap();
            fs::write(&lrat_path, &proof_text).unwrap();
            let out = Command::new(&lrat_check)
                .arg(&cnf_path)
                .arg(&lrat_path)
                .output()
                .expect("failed to execute lrat-check");
            let _ = fs::remove_dir_all(&tmp_dir);
            assert!(
                out.status.success(),
                "{label}: lrat-check failed: {}",
                String::from_utf8_lossy(&out.stdout)
            );
        }
    };

    // 1. Failed-literal probing: p -> a, p -> b, (!a | !b) => !p; similarly !p -> c, !p -> d, (!c | !d) => p.
    //    Together probing derives UNSAT with verified LRAT RUP unit chains.
    let (p, a, b, c, d) = (0u32, 1u32, 2u32, 3u32, 4u32);
    let cl_failed = vec![
        vec![Lit::neg(p), Lit::pos(a)],
        vec![Lit::neg(p), Lit::pos(b)],
        vec![Lit::neg(a), Lit::neg(b)],
        vec![Lit::pos(p), Lit::pos(c)],
        vec![Lit::pos(p), Lit::pos(d)],
        vec![Lit::neg(c), Lit::neg(d)],
    ];
    run_case("probe_failed_unit", 5, &cl_failed, true, false);

    // 2. Dominator HBR on non-conflicting probe `r`:
    //    r -> dom -> {x, y}, ternary (!x | !y | q) learns HBR (!dom | q) without conflict.
    //    Make the formula UNSAT using an independent contradiction on `q` and a 3-SAT core on (a, b, c)
    //    gated by `!q`, so `q` is forced false only during search (after HBR fires cleanly!).
    let (r, dom, x, y, q, a, b) = (0u32, 1u32, 2u32, 3u32, 4u32, 5u32, 6u32);
    let cl_hbr = vec![
        vec![Lit::neg(r), Lit::pos(dom)],
        vec![Lit::neg(dom), Lit::pos(x)],
        vec![Lit::neg(dom), Lit::pos(y)],
        vec![Lit::neg(x), Lit::neg(y), Lit::pos(q)],
        // Make !r also non-conflicting yet imply q via ternary clause -> double-lookahead backbone unit q!
        vec![Lit::pos(r), Lit::pos(a)],
        vec![Lit::pos(r), Lit::pos(b)],
        vec![Lit::neg(a), Lit::neg(b), Lit::pos(q)],
        // Under q=true, a 2-var XOR on (7, 8) is unsatisfiable (no binary contradiction during BCP).
        vec![Lit::neg(q), Lit::pos(7), Lit::pos(8)],
        vec![Lit::neg(q), Lit::neg(7), Lit::pos(8)],
        vec![Lit::neg(q), Lit::pos(7), Lit::neg(8)],
        vec![Lit::neg(q), Lit::neg(7), Lit::neg(8)],
    ];
    run_case("probe_dominator_hbr", 9, &cl_hbr, true, true);
}

#[test]
fn test_lrat_sweep_equiv_and_unit_proofs() {
    let run_sweep_case = |label: &str, n_vars: usize, clauses: &[Vec<Lit>], expect_equiv: bool| {
        let buf = SharedBuf::default();
        let writer = LratWriter::new(Box::new(buf.clone()));
        let mut s = Solver::new(
            n_vars,
            SolverConfig {
                enable_congruence: false,
                enable_factor: false,
                enable_sweep: true,
                ..Default::default()
            },
        );
        s.attach_lrat(writer);
        for cl in clauses {
            s.add_clause(cl);
        }
        let st = s.solve(SolveBudget::default());
        assert_eq!(st, SolveStatus::Unsat, "{label}: expected UNSAT");
        s.flush_lrat().unwrap();
        let stats = s.stats();
        if expect_equiv {
            assert!(
                stats.swept_equivs > 0 || stats.swept_units > 0,
                "{label}: expected swept_equivs > 0 or swept_units > 0, got eq={} u={}",
                stats.swept_equivs,
                stats.swept_units
            );
        } else {
            assert!(
                stats.swept_units > 0 || stats.swept_equivs > 0,
                "{label}: expected sweep to fire, got eq={} u={}",
                stats.swept_equivs,
                stats.swept_units
            );
        }
        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(n_vars, clauses, &proof_text)
            .unwrap_or_else(|e| panic!("{label}: strict LRAT failed: {e}"));
        let lrat_check = PathBuf::from(env::var("HOME").unwrap_or_else(|_| "/home/user".into()))
            .join("bin/lrat-check");
        if lrat_check.exists() {
            let tmp_dir = env::temp_dir().join(format!("nodus_lrat_sweep_{label}"));
            let _ = fs::create_dir_all(&tmp_dir);
            let cnf_path = tmp_dir.join("case.cnf");
            let lrat_path = tmp_dir.join("case.lrat");
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            fs::write(&cnf_path, dimacs).unwrap();
            fs::write(&lrat_path, &proof_text).unwrap();
            let out = Command::new(&lrat_check)
                .arg(&cnf_path)
                .arg(&lrat_path)
                .output()
                .expect("failed to execute lrat-check");
            let _ = fs::remove_dir_all(&tmp_dir);
            assert!(
                out.status.success(),
                "{label}: lrat-check failed: {}",
                String::from_utf8_lossy(&out.stdout)
            );
        }
    };

    // Multi-conflict XOR cancellation miter with ZERO binary clauses (so probing skips it
    // and Kitten sweeping MUST prove it via multi-step local CDCL + certified LRAT proof!):
    // x = a ^ b, y = x ^ b  (=> y <=> a), plus (a ^ y) forced true via a ternary-only gadget
    // using helper `d` so `a != y` has zero binary clauses.
    let (a, b, x, y, p, q) = (0u32, 1u32, 2u32, 3u32, 4u32, 5u32);
    let mut cl_xor = Vec::new();
    push_xor_gate(&mut cl_xor, x, &[a, b]);
    push_xor_gate(&mut cl_xor, y, &[x, b]);
    // Encode `y != a` as ternary clauses using helper `p`: forbids y == a for both p=0 and p=1.
    cl_xor.push(vec![Lit::pos(y), Lit::pos(a), Lit::pos(p)]);
    cl_xor.push(vec![Lit::neg(y), Lit::neg(a), Lit::pos(p)]);
    cl_xor.push(vec![Lit::pos(y), Lit::pos(a), Lit::neg(p)]);
    cl_xor.push(vec![Lit::neg(y), Lit::neg(a), Lit::neg(p)]);
    let _ = q;
    run_sweep_case("sweep_xor_cancel_miter", 5, &cl_xor, true);
}

#[test]
fn test_lrat_bug2_incremental_add_clause_after_factor() {
    let buf = SharedBuf::default();
    let mut s = Solver::new(
        14,
        SolverConfig {
            enable_factor: true,
            enable_congruence: false,
            enable_sweep: false,
            ..Default::default()
        },
    );
    s.attach_lrat(LratWriter::new(Box::new(buf.clone())));

    let mut init_clauses: Vec<Vec<Lit>> = Vec::new();
    // 4x5 biclique: L = {0..4}, Q = {(4, ~5), (6, ~7), (8, ~9), (10, ~11), (12, ~13)}.
    for i in 0..4u32 {
        for j in 0..5u32 {
            let cl = vec![
                Lit::pos(i),
                Lit::pos(4 + 2 * j),
                Lit::neg(5 + 2 * j),
            ];
            s.add_clause(&cl);
            init_clauses.push(cl);
        }
    }
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
    assert_eq!(s.stats().factored_vars, 1);
    assert_eq!(s.num_vars(), 14);
    s.flush_lrat().unwrap();
    let p1_end = buf.0.lock().unwrap().len();

    // Force all L literals false (forcing the internal factoring extension var x = 14 true).
    let mut prior_clauses = init_clauses.clone();
    for i in 0..4u32 {
        let cl = vec![Lit::neg(i)];
        s.add_clause(&cl);
        prior_clauses.push(cl);
    }
    // Add external var 14 negated: must NOT collide with internal factoring ext var 14!
    s.add_clause(&[Lit::neg(14)]);
    assert_eq!(s.num_vars(), 15);
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
    assert_eq!(s.value(Lit::neg(14)), Some(true));
    for cl in &prior_clauses {
        assert!(cl.iter().any(|&l| s.value(l) == Some(true)));
    }
    s.flush_lrat().unwrap();
    let p2_end = buf.0.lock().unwrap().len();

    // Now contradict external var 14 -> UNSAT.
    s.add_clause(&[Lit::pos(14)]);
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    s.flush_lrat().unwrap();

    // Strictly check monotonicity and no-double-deletion across all 3 incremental phases,
    // inserting the incremental clause IDs at the exact points where `add_clause` ran.
    let all_bytes = buf.0.lock().unwrap().clone();
    let p1 = String::from_utf8(all_bytes[..p1_end].to_vec()).unwrap();
    let p2 = String::from_utf8(all_bytes[p1_end..p2_end].to_vec()).unwrap();
    let p3 = String::from_utf8(all_bytes[p2_end..].to_vec()).unwrap();

    let mut active: std::collections::HashSet<u64> = (1..=(init_clauses.len() as u64)).collect();
    let mut max_id = init_clauses.len() as u64;
    let check_phase = |text: &str, active: &mut std::collections::HashSet<u64>, max_id: &mut u64| {
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('c') {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            let id: u64 = toks[0].parse().unwrap();
            if toks[1] == "d" {
                for &t in &toks[2..] {
                    if t == "0" {
                        break;
                    }
                    let did: u64 = t.parse().unwrap();
                    assert!(active.remove(&did), "double or unknown LRAT delete {did} in '{line}'");
                }
            } else {
                assert!(id > *max_id, "non-monotonic LRAT id {id} <= {}", *max_id);
                *max_id = id;
                active.insert(id);
            }
        }
    };

    check_phase(&p1, &mut active, &mut max_id);
    // 5 incremental clauses added between solve #1 and solve #2 (`-1..-4`, `-16`).
    for _ in 0..5 {
        max_id += 1;
        active.insert(max_id);
    }
    let ext_neg_id = max_id;
    check_phase(&p2, &mut active, &mut max_id);
    // 1 incremental clause added between solve #2 and solve #3 (`+16`).
    max_id += 1;
    let ext_pos_id = max_id;
    active.insert(ext_pos_id);
    check_phase(&p3, &mut active, &mut max_id);

    // Final proof line must derive the empty clause directly from `(ext_neg_id, ext_pos_id)`.
    let last_line = p3.lines().rev().find(|l| !l.trim().is_empty()).expect("expected empty clause line in p3");
    let toks: Vec<&str> = last_line.split_whitespace().collect();
    assert_eq!(toks[1], "0", "expected empty clause in '{last_line}'");
    let hints: Vec<u64> = toks[2..toks.len() - 1].iter().map(|t| t.parse().unwrap()).collect();
    assert!(hints.contains(&ext_neg_id) && hints.contains(&ext_pos_id), "unexpected hints {hints:?} for ({ext_neg_id}, {ext_pos_id})");
}

#[test]
fn test_lrat_bug6_respects_disable_sweep_and_inproc() {
    let (a, b, x, y, p) = (0u32, 1u32, 2u32, 3u32, 4u32);
    let mut cl_xor = Vec::new();
    push_xor_gate(&mut cl_xor, x, &[a, b]);
    push_xor_gate(&mut cl_xor, y, &[x, b]);
    cl_xor.push(vec![Lit::pos(y), Lit::pos(a), Lit::pos(p)]);
    cl_xor.push(vec![Lit::neg(y), Lit::neg(a), Lit::pos(p)]);
    cl_xor.push(vec![Lit::pos(y), Lit::pos(a), Lit::neg(p)]);
    cl_xor.push(vec![Lit::neg(y), Lit::neg(a), Lit::neg(p)]);

    let buf = SharedBuf::default();
    let mut s = Solver::new(
        5,
        SolverConfig {
            enable_inproc: false,
            enable_congruence: false,
            enable_factor: false,
            enable_sweep: false,
            ..Default::default()
        },
    );
    s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for cl in &cl_xor {
        s.add_clause(cl);
    }
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    s.flush_lrat().unwrap();
    let st = s.stats();
    assert_eq!(st.swept_units, 0);
    assert_eq!(st.swept_equivs, 0);
    assert_eq!(st.probe_units, 0);
    assert_eq!(st.probe_hbr, 0);

    let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    verify_lrat_strict(5, &cl_xor, &proof_text)
        .unwrap_or_else(|e| panic!("strict LRAT failed on bug6 flags test: {e}"));
    if let Some(ref bin) = lrat_check_bin() {
        let tmp_cnf = env::temp_dir().join(format!("nodus_bug6_{}.cnf", std::process::id()));
        let mut dimacs = format!("p cnf 5 {}\n", cl_xor.len());
        for cl in &cl_xor {
            for &l in cl {
                dimacs.push_str(&format!("{} ", l.to_dimacs()));
            }
            dimacs.push_str("0\n");
        }
        fs::write(&tmp_cnf, dimacs).unwrap();
        run_external_lrat_check(bin, &tmp_cnf, &proof_text, "bug6_flags");
        let _ = fs::remove_file(&tmp_cnf);
    }
}

#[test]
fn test_lrat_congruence_xor3_contradiction() {
    // Two contradictory 3-input XOR gates (t1 = a^b^c, t2 = ~(a^b^c)) with t1 == t2,
    // followed by a second unrelated contradictory pair (x1 = d&e, x2 = ~(d&e), x1 == x2).
    // Regression test ensuring `xor3` contradiction sets `found_contra = true` and uses O(1) ID sync.
    let mut cl = Vec::new();
    let (a, b, c, t1, t2) = (0, 1, 2, 3, 4);
    let (d, e, x1, x2) = (5, 6, 7, 8);
    // t1 = a ^ b ^ c
    push_xor_gate(&mut cl, t1, &[a, b, c]);
    // t2 = ~(a ^ b ^ c)
    for mask in 0..8u8 {
        let bit_a = (mask & 1) != 0;
        let bit_b = ((mask >> 1) & 1) != 0;
        let bit_c = ((mask >> 2) & 1) != 0;
        let rhs = !(bit_a ^ bit_b ^ bit_c);
        cl.push(vec![
            if bit_a { Lit::neg(a) } else { Lit::pos(a) },
            if bit_b { Lit::neg(b) } else { Lit::pos(b) },
            if bit_c { Lit::neg(c) } else { Lit::pos(c) },
            if rhs { Lit::pos(t2) } else { Lit::neg(t2) },
        ]);
    }
    // Assert t1 == t2
    cl.push(vec![Lit::neg(t1), Lit::pos(t2)]);
    cl.push(vec![Lit::pos(t1), Lit::neg(t2)]);
    // Second contradictory pair after t1/t2
    cl.push(vec![Lit::neg(x1), Lit::pos(d)]);
    cl.push(vec![Lit::neg(x1), Lit::pos(e)]);
    cl.push(vec![Lit::pos(x1), Lit::neg(d), Lit::neg(e)]);
    cl.push(vec![Lit::pos(x2), Lit::pos(d)]);
    cl.push(vec![Lit::pos(x2), Lit::pos(e)]);
    cl.push(vec![Lit::neg(x2), Lit::neg(d), Lit::neg(e)]);
    cl.push(vec![Lit::neg(x1), Lit::pos(x2)]);
    cl.push(vec![Lit::pos(x1), Lit::neg(x2)]);

    check_proof_case("cong_xor3_contradiction", 9, &cl, true, false);
}

#[test]
fn test_lrat_probe_re_cfl_failed_literal() {
    // Construct a CNF exercising double-lookahead probing + HBR binaries under PROOF == true:
    // Both p and ~p imply u, while ~p creates an HBR binary closing a conflict under p.
    // Even if probe order varies, the solver must prove UNSAT with a valid LRAT proof.
    let (p, a, b, u, x, y) = (0, 1, 2, 3, 4, 5);
    let cl = vec![
        // p -> a -> u
        vec![Lit::neg(p), Lit::pos(a)],
        vec![Lit::neg(a), Lit::pos(u)],
        // ~p -> b -> u
        vec![Lit::pos(p), Lit::pos(b)],
        vec![Lit::neg(b), Lit::pos(u)],
        // Extra ternary structure triggering HBR under ~p and conflict under p & x/y
        vec![Lit::pos(p), Lit::neg(b), Lit::pos(x)],
        vec![Lit::neg(x), Lit::neg(a)],
        vec![Lit::neg(u), Lit::pos(y)],
        vec![Lit::neg(u), Lit::neg(y)],
    ];
    let buf = SharedBuf::default();
    let mut s = Solver::new(
        6,
        SolverConfig {
            enable_congruence: false,
            enable_factor: false,
            enable_sweep: false,
            ..Default::default()
        },
    );
    s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for c in &cl {
        s.add_clause(c);
    }
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    s.flush_lrat().unwrap();
    let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    verify_lrat_strict(6, &cl, &proof_text)
        .unwrap_or_else(|e| panic!("strict LRAT failed on probe re_cfl test: {e}"));
    if let Some(ref bin) = lrat_check_bin() {
        let tmp_cnf = env::temp_dir().join(format!("nodus_probe_recfl_{}.cnf", std::process::id()));
        let mut dimacs = format!("p cnf 6 {}\n", cl.len());
        for c in &cl {
            for &l in c {
                dimacs.push_str(&format!("{} ", l.to_dimacs()));
            }
            dimacs.push_str("0\n");
        }
        fs::write(&tmp_cnf, dimacs).unwrap();
        run_external_lrat_check(bin, &tmp_cnf, &proof_text, "probe_re_cfl");
        let _ = fs::remove_file(&tmp_cnf);
    }
}

#[test]
fn test_lrat_vivify_php76_during_search() {
    // Pigeonhole PHP(7,6): 7 pigeons into 6 holes (42 vars, 133 clauses).
    // With congruence/factor/sweep disabled, CDCL exceeds the Gear-2 vivification threshold
    // (>= 2000 conflicts) and exercises `run_vivify_impl::<true>()` end-to-end.
    let pigeons = 7usize;
    let holes = 6usize;
    let n_vars = pigeons * holes;
    let v = |p: usize, h: usize| -> u32 { (p * holes + h) as u32 };
    let mut cl: Vec<Vec<Lit>> = Vec::new();
    for p in 0..pigeons {
        cl.push((0..holes).map(|h| Lit::pos(v(p, h))).collect());
    }
    for h in 0..holes {
        for p1 in 0..pigeons {
            for p2 in (p1 + 1)..pigeons {
                cl.push(vec![Lit::neg(v(p1, h)), Lit::neg(v(p2, h))]);
            }
        }
    }

    let buf = SharedBuf::default();
    let mut s = Solver::new(
        n_vars,
        SolverConfig {
            enable_inproc: true,
            enable_congruence: false,
            enable_factor: false,
            enable_sweep: false,
            ..Default::default()
        },
    );
    s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for c in &cl {
        s.add_clause(c);
    }
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    s.flush_lrat().unwrap();

    let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    verify_lrat_strict(n_vars, &cl, &proof_text)
        .unwrap_or_else(|e| panic!("strict LRAT failed on vivify PHP(7,6) test: {e}"));
    if let Some(ref bin) = lrat_check_bin() {
        let tmp_cnf = env::temp_dir().join(format!("nodus_vivify_php76_{}.cnf", std::process::id()));
        let mut dimacs = format!("p cnf {n_vars} {}\n", cl.len());
        for c in &cl {
            for &l in c {
                dimacs.push_str(&format!("{} ", l.to_dimacs()));
            }
            dimacs.push_str("0\n");
        }
        fs::write(&tmp_cnf, dimacs).unwrap();
        run_external_lrat_check(bin, &tmp_cnf, &proof_text, "vivify_php76");
        let _ = fs::remove_file(&tmp_cnf);
    }
}

#[test]
fn test_lrat_empty_input_clause() {
    for (n_vars, clauses, expected_orig_id) in [
        (3usize, vec![vec![]], 1u64),
        (
            3usize,
            vec![
                vec![Lit::pos(0), Lit::pos(1)],
                vec![],
                vec![Lit::neg(0), Lit::neg(1)],
            ],
            2u64,
        ),
    ] {
        let buf = SharedBuf::default();
        let mut s = Solver::new(n_vars, SolverConfig::default());
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for c in &clauses {
            s.add_clause(c);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        s.flush_lrat().unwrap();

        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(
            !proof_text.trim().is_empty(),
            "LRAT proof must not be empty for CNF containing empty clause"
        );
        let expected_suffix = format!(" 0 {expected_orig_id} 0");
        assert!(
            proof_text.trim().ends_with(&expected_suffix),
            "unexpected empty-clause LRAT proof: {proof_text:?}"
        );
        verify_lrat_strict(n_vars, &clauses, &proof_text)
            .unwrap_or_else(|e| panic!("strict LRAT failed on empty input clause: {e}"));
    }
}

#[test]
fn test_lrat_shrink_and_periodic_probe_gear2() {
    let pigeons = 9usize;
    let holes = 8usize;
    let n_vars = pigeons * holes;
    let v = |p: usize, h: usize| -> u32 { (p * holes + h) as u32 };
    let mut cl: Vec<Vec<Lit>> = Vec::new();
    for p in 0..pigeons {
        cl.push((0..holes).map(|h| Lit::pos(v(p, h))).collect());
    }
    for h in 0..holes {
        for p1 in 0..pigeons {
            for p2 in (p1 + 1)..pigeons {
                cl.push(vec![Lit::neg(v(p1, h)), Lit::neg(v(p2, h))]);
            }
        }
    }

    let buf = SharedBuf::default();
    let mut s = Solver::new(
        n_vars,
        SolverConfig {
            enable_inproc: true,
            enable_shrink: true,
            enable_congruence: false,
            enable_factor: false,
            enable_sweep: false,
            gear2_conflict_threshold: 50,
            ..Default::default()
        },
    );
    s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for c in &cl {
        s.add_clause(c);
    }
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    s.flush_lrat().unwrap();

    let st = s.stats();
    eprintln!(
        "php9_8 gear2 lrat: conflicts={} shrink_removed={} probe_u={} probe_hbr={} viv_s={} viv_d={}",
        st.conflicts, st.shrink_removed, st.probe_units, st.probe_hbr, st.viv_strengthened, st.viv_deleted
    );
    assert!(
        st.shrink_removed > 0,
        "expected LRAT-certified shrink_learnt_clause to fire in Gear 2"
    );

    let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    verify_lrat_strict(n_vars, &cl, &proof_text)
        .unwrap_or_else(|e| panic!("strict LRAT failed on gear2 shrink+probe test: {e}"));
}

fn lrat_check_frontier_bin() -> Option<PathBuf> {
    let p = PathBuf::from("/home/user/DEV/tensor-rank-lower-bounds/work/bin/lrat-check-frontier");
    if p.exists() {
        Some(p)
    } else {
        lrat_check_bin()
    }
}

fn push_xor_eq_cnf(cl: &mut Vec<Vec<Lit>>, vars: &[u32], rhs: bool) {
    let k = vars.len();
    for mask in 0u32..(1u32 << k) {
        let parity = (mask.count_ones() & 1) == 1;
        if parity != rhs {
            let mut c = Vec::with_capacity(k);
            for (j, &v) in vars.iter().enumerate() {
                c.push(Lit::from_var(v, ((mask >> j) & 1) == 1));
            }
            cl.push(c);
        }
    }
}

fn verify_xor_lrat_case(
    name: &str,
    n_vars: usize,
    clauses: &[Vec<Lit>],
    explicit_xors: &[(&[u32], bool)],
    expect_xor_eqs: bool,
    expect_xor_props: bool,
    enable_inproc: bool,
) -> (u64, u64, u64, u64) {
    let buf = SharedBuf::default();
    let mut s = Solver::new(
        n_vars,
        SolverConfig {
            enable_xor: true,
            enable_inproc,
            enable_congruence: false,
            enable_factor: false,
            enable_sweep: false,
            gear2_conflict_threshold: 0,
            ..Default::default()
        },
    );
    s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
    for cl in clauses {
        s.add_clause(cl);
    }
    for &(vs, rhs) in explicit_xors {
        s.add_xor(vs, rhs);
    }
    assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat, "{name}: expected UNSAT");
    s.flush_lrat().unwrap();
    let st = s.stats();
    if expect_xor_eqs {
        assert!(
            st.xor_extracted_eqs > 0,
            "{name}: expected xor_extracted_eqs > 0, got {}",
            st.xor_extracted_eqs
        );
    }
    if expect_xor_props {
        assert!(
            st.xor_props > 0,
            "{name}: expected xor_props > 0, got {}",
            st.xor_props
        );
    }

    let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    // Build full original clause list (explicit `add_xor` encodes into CNF clauses after `clauses`).
    let mut all_clauses: Vec<Vec<Lit>> = clauses.to_vec();
    let mut next_var = n_vars as u32;
    fn encode_reduced(cl: &mut Vec<Vec<Lit>>, reduced: &[u32], rhs: bool, next_var: &mut u32) {
        match reduced.len() {
            0 => {}
            1 => cl.push(vec![Lit::from_var(reduced[0], !rhs)]),
            2..=4 => push_xor_eq_cnf(cl, reduced, rhs),
            _ => {
                let aux = *next_var;
                *next_var += 1;
                push_xor_eq_cnf(cl, &[reduced[0], reduced[1], reduced[2], aux], false);
                let mut rest = vec![aux];
                rest.extend_from_slice(&reduced[3..]);
                encode_reduced(cl, &rest, rhs, next_var);
            }
        }
    }
    fn encode_ref(cl: &mut Vec<Vec<Lit>>, vars: &[u32], rhs: bool, next_var: &mut u32) {
        let mut sorted = vars.to_vec();
        sorted.sort_unstable();
        let mut reduced = Vec::new();
        let mut i = 0;
        while i < sorted.len() {
            if i + 1 < sorted.len() && sorted[i] == sorted[i + 1] {
                i += 2;
            } else {
                reduced.push(sorted[i]);
                i += 1;
            }
        }
        encode_reduced(cl, &reduced, rhs, next_var);
    }
    for &(vs, rhs) in explicit_xors {
        encode_ref(&mut all_clauses, vs, rhs, &mut next_var);
    }

    verify_lrat_strict(next_var as usize, &all_clauses, &proof_text)
        .unwrap_or_else(|e| panic!("{name}: strict LRAT failed: {e}\n--- PROOF ---\n{proof_text}\n--- END ---"));

    if let Some(ref bin) = lrat_check_frontier_bin() {
        let tmp_cnf = env::temp_dir().join(format!("nodus_xor_lrat_{}_{}.cnf", std::process::id(), name));
        let mut dimacs = format!("p cnf {} {}\n", next_var, all_clauses.len());
        for cl in &all_clauses {
            for &l in cl {
                dimacs.push_str(&format!("{} ", l.to_dimacs()));
            }
            dimacs.push_str("0\n");
        }
        fs::write(&tmp_cnf, dimacs).unwrap();
        run_external_lrat_check(bin, &tmp_cnf, &proof_text, name);
        let _ = fs::remove_file(&tmp_cnf);
    }
    (st.conflicts, st.xor_extracted_eqs, st.xor_props, st.xor_conflicts)
}

#[test]
fn test_lrat_xor_tree_and_search_unsat() {
    // 1. Tree XOR (cycle_rank = 0): k=3 + k=4 chain with contradictory parity sum.
    //    Use two coupled branch variables (z0, z1) so conflict #1 learns a non-unit binary
    //    clause, forcing a restart and triggering `init_xor_engine_impl::<true>()`.
    let (z0, z1) = (8u32, 9u32);
    let mut cl1_unsat = Vec::new();
    push_xor_eq_cnf(&mut cl1_unsat, &[0, 1, 2], true);
    push_xor_eq_cnf(&mut cl1_unsat, &[2, 3, 4, 5], false);
    push_xor_eq_cnf(&mut cl1_unsat, &[5, 6, 7], false); // sum = 1
    // Tie x0=x1=x3=x4=x6=x7=z0 when z1=0 or z1=1 (adds non-unit conflict depth).
    for v in [0u32, 1, 3, 4, 6, 7] {
        cl1_unsat.push(vec![Lit::neg(v), Lit::pos(z0), Lit::pos(z1)]);
        cl1_unsat.push(vec![Lit::pos(v), Lit::neg(z0), Lit::pos(z1)]);
        cl1_unsat.push(vec![Lit::neg(v), Lit::pos(z0), Lit::neg(z1)]);
        cl1_unsat.push(vec![Lit::pos(v), Lit::neg(z0), Lit::neg(z1)]);
    }
    // Pure-tree clause-extracted components (`cycle_rank == 0`, no explicit `add_xor`) are
    // still counted in `xor_extracted_eqs` but intentionally skipped from `xor_matrices`
    // because clause BCP is already deductively complete on trees.
    let st1 = verify_xor_lrat_case("xor_tree_search_unsat", 10, &cl1_unsat, &[], true, false, false);
    eprintln!("xor_tree_search_unsat: confs={} eqs={} props={} confl={}", st1.0, st1.1, st1.2, st1.3);

    // 2. Tree XOR with explicit level-0 RREF contradiction (using `add_xor` so RREF runs immediately
    //    at `conflicts == 0` with `PROOF == true`).
    let mut cl2 = Vec::new();
    push_xor_eq_cnf(&mut cl2, &[0, 1, 2], true);
    push_xor_eq_cnf(&mut cl2, &[2, 3, 4, 5], false);
    push_xor_eq_cnf(&mut cl2, &[5, 6, 7], false);
    push_xor_eq_cnf(&mut cl2, &[0, 1, 8], false);
    push_xor_eq_cnf(&mut cl2, &[3, 4, 9], false);
    push_xor_eq_cnf(&mut cl2, &[6, 7, 10], false);
    cl2.push(vec![Lit::neg(8)]);
    cl2.push(vec![Lit::neg(9)]);
    cl2.push(vec![Lit::neg(10)]);
    let st2 = verify_xor_lrat_case(
        "xor_tree_level0_unsat",
        11,
        &cl2,
        &[(&[0, 1, 2], true)],
        true,
        false,
        false,
    );
    eprintln!("xor_tree_level0_unsat: confs={} eqs={} props={} confl={}", st2.0, st2.1, st2.2, st2.3);
}

#[test]
fn test_lrat_xor_cyclic_tseitin_and_explicit_add_xor() {
    // 1. Cycle rank = 1: 3-cycle of k=3 equations:
    //    (a, b, x0) = 0, (b, c, x1) = 0, (c, a, x2) = 1 => x0 ^ x1 ^ x2 = 1.
    //    Couple with a tiny 2-var conflict forcing x0=x1=x2=0 during search (not level-0 probe).
    let (a, b, c, x0, x1, x2, z, w) = (0, 1, 2, 3, 4, 5, 6, 7);
    let mut cl_c1 = Vec::new();
    push_xor_eq_cnf(&mut cl_c1, &[a, b, x0], false);
    push_xor_eq_cnf(&mut cl_c1, &[b, c, x1], false);
    push_xor_eq_cnf(&mut cl_c1, &[c, a, x2], true);
    // Tie x0=x1=x2=z and force z=0 via (z => w, z => ~w)
    for x in [x0, x1, x2] {
        cl_c1.push(vec![Lit::neg(x), Lit::pos(z)]);
        cl_c1.push(vec![Lit::pos(x), Lit::neg(z)]);
    }
    cl_c1.push(vec![Lit::neg(z), Lit::pos(w)]);
    cl_c1.push(vec![Lit::neg(z), Lit::neg(w)]);
    let st1 = verify_xor_lrat_case("xor_tseitin_cycle1", 8, &cl_c1, &[], true, false, false);
    eprintln!("xor_tseitin_cycle1: confs={} eqs={} props={} confl={}", st1.0, st1.1, st1.2, st1.3);

    // 2. Cycle rank = 2: Theta graph (4 eqs of k=3, 7 vars => b_1 = 12 - (4+7-1) = 2).
    //    Sum: x0 ^ x1 = 1; tie x0 = x1 via binary clauses (triggers Tier-2a depth <= 2!).
    let mut cl_c2 = Vec::new();
    push_xor_eq_cnf(&mut cl_c2, &[0, 1, 2], false);
    push_xor_eq_cnf(&mut cl_c2, &[0, 1, 3], false);
    push_xor_eq_cnf(&mut cl_c2, &[2, 4, 5], false);
    push_xor_eq_cnf(&mut cl_c2, &[3, 4, 6], true);
    cl_c2.push(vec![Lit::neg(5), Lit::pos(6)]);
    cl_c2.push(vec![Lit::pos(5), Lit::neg(6)]);
    let st2 = verify_xor_lrat_case("xor_tseitin_cycle2", 7, &cl_c2, &[], true, false, false);
    eprintln!("xor_tseitin_cycle2: confs={} eqs={} props={} confl={}", st2.0, st2.1, st2.2, st2.3);

    // 3. Cycle rank = 3: K4 Tseitin formula (4 vertices, 6 edges, all deg 3, odd charge => UNSAT).
    //    b_1 = 12 - (4 + 6 - 1) = 3.
    let mut cl_c3 = Vec::new();
    push_xor_eq_cnf(&mut cl_c3, &[0, 1, 2], false);
    push_xor_eq_cnf(&mut cl_c3, &[0, 3, 4], false);
    push_xor_eq_cnf(&mut cl_c3, &[1, 3, 5], false);
    push_xor_eq_cnf(&mut cl_c3, &[2, 4, 5], true);
    let st3 = verify_xor_lrat_case("xor_tseitin_cycle3_k4", 6, &cl_c3, &[], true, false, false);
    eprintln!("xor_tseitin_cycle3_k4: confs={} eqs={} props={} confl={}", st3.0, st3.1, st3.2, st3.3);

    // 4. Explicit `add_xor` API (k=2, k=3, k=4, k=6) with LRAT + lrat-check-frontier.
    let explicit: &[(&[u32], bool)] = &[
        (&[0, 1], false),
        (&[1, 2, 3], false),
        (&[2, 3, 4, 5], false),
        (&[0, 4, 5, 6, 7, 8], true),
        (&[6, 7, 8], false),
    ];
    let st4 = verify_xor_lrat_case(
        "xor_explicit_add_xor_k2_to_k6",
        9,
        &[],
        explicit,
        true,
        false,
        false,
    );
    eprintln!("xor_explicit_add_xor_k2_to_k6: confs={} eqs={} props={} confl={}", st4.0, st4.1, st4.2, st4.3);
}

#[test]
fn test_lrat_xor_deep_search_cyclic_fuzz() {
    // 25 search-driven cyclic XOR (cycle_rank 1..4) + random 3-SAT UNSAT formulas.
    // Explicitly exercises `Reason::Xor`, `Conflict::Xor`, `collect_min_hints_dfs`,
    // `shrink_learnt_clause` abort on `r.is_xor()`, `reduce_db_and_compact::<true>`,
    // and Tier-2a bounded cyclic splitting!
    let mut rng = Rng(0xA5A5_5A5A_DEAD_BEEF);
    let mut verified = 0usize;
    let mut total_props = 0u64;
    let mut total_confls = 0u64;
    let mut attempt = 0usize;

    while verified < 25 && attempt < 250 {
        attempt += 1;
        let n_vars = 18usize;
        let n_eqs = 4 + rng.gen_range(5); // 4..=8 equations -> small connected cyclic systems
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        let mut used_keys: Vec<Vec<u32>> = Vec::new();

        // Build overlapping k=3/k=4 XOR equations restricted to vars 0..10 to create cycles.
        let xor_pool = 10usize;
        for _ in 0..n_eqs {
            let k = if (rng.next() & 1) == 0 { 3 } else { 4 };
            let mut vs: Vec<u32> = Vec::with_capacity(k);
            while vs.len() < k {
                let v = rng.gen_range(xor_pool) as u32;
                if !vs.contains(&v) {
                    vs.push(v);
                }
            }
            vs.sort_unstable();
            if used_keys.contains(&vs) {
                continue;
            }
            used_keys.push(vs.clone());
            push_xor_eq_cnf(&mut clauses, &vs, (rng.next() & 1) != 0);
        }

        // Add random 3-SAT clauses coupling XOR vars with extra free vars to drive deep CDCL search.
        for _ in 0..55 {
            let mut vs: Vec<u32> = Vec::with_capacity(3);
            while vs.len() < 3 {
                let v = rng.gen_range(n_vars) as u32;
                if !vs.contains(&v) {
                    vs.push(v);
                }
            }
            clauses.push(vec![
                Lit::from_var(vs[0], (rng.next() & 1) != 0),
                Lit::from_var(vs[1], (rng.next() & 1) != 0),
                Lit::from_var(vs[2], (rng.next() & 1) != 0),
            ]);
        }

        let buf = SharedBuf::default();
        let mut s = Solver::new(
            n_vars,
            SolverConfig {
                enable_xor: true,
                enable_inproc: true,
                enable_congruence: false,
                enable_factor: false,
                enable_sweep: false,
                gear2_conflict_threshold: 0,
                ..Default::default()
            },
        );
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            s.add_clause(cl);
        }
        if s.solve(SolveBudget::default()) != SolveStatus::Unsat {
            continue;
        }
        s.flush_lrat().unwrap();
        let st = s.stats();
        if st.xor_props == 0 && st.xor_conflicts == 0 {
            continue;
        }
        total_props += st.xor_props;
        total_confls += st.xor_conflicts;

        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(n_vars, &clauses, &proof_text).unwrap_or_else(|e| {
            panic!("strict LRAT failed on cyclic XOR fuzz #{verified} (attempt {attempt}): {e}\n--- PROOF ---\n{proof_text}\n--- END ---")
        });
        if let Some(ref bin) = lrat_check_frontier_bin() {
            let tmp_cnf = env::temp_dir().join(format!(
                "nodus_xor_fuzz_{}_{}.cnf",
                std::process::id(),
                verified
            ));
            let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    dimacs.push_str(&format!("{} ", l.to_dimacs()));
                }
                dimacs.push_str("0\n");
            }
            fs::write(&tmp_cnf, dimacs).unwrap();
            run_external_lrat_check(bin, &tmp_cnf, &proof_text, &format!("xor_fuzz_{verified}"));
            let _ = fs::remove_file(&tmp_cnf);
        }
        verified += 1;
    }

    eprintln!(
        "xor cyclic deep-search fuzz: verified={verified} total_xor_props={total_props} total_xor_confls={total_confls}"
    );
    assert_eq!(verified, 25, "expected 25 verified cyclic XOR UNSAT proofs with active XOR props/conflicts");
    assert!(total_props > 0, "expected total_xor_props > 0 in cyclic XOR fuzz");
    assert!(total_confls > 0, "expected total_xor_confls > 0 in cyclic XOR fuzz");
}

#[test]
fn test_lrat_xor_real_kg3_ss3_if_present() {
    let base_dir = Path::new("/home/user/DEV/tensor-rank-lower-bounds/work/opt_swarm/base_cache");
    let checker = lrat_check_frontier_bin();
    if !base_dir.exists() || checker.is_none() {
        return;
    }
    let checker = checker.unwrap();

    // Load two real F2 tensor-rank base bodies with deterministic unit assumptions
    // producing non-trivial UNSAT proofs (> 1500 conflicts so Gear-2 XOR extraction fires).
    let cases = [
        (
            "kg3_f2_r13_m1_b000_m1",
            vec![2i32, -15, -28, 3, 16],
        ),
        (
            "ss3_f2_r11_b000_m1",
            vec![2i32, -13, 24, -35, 46, -57, 3],
        ),
    ];

    for (base_name, units) in cases {
        let meta_path = base_dir.join(format!("{base_name}.meta.json"));
        let body_path = base_dir.join(format!("{base_name}.body"));
        if !meta_path.exists() || !body_path.exists() {
            continue;
        }
        let meta_text = fs::read_to_string(&meta_path).unwrap();
        let n_vars: usize = meta_text
            .split("\"n_vars\"")
            .nth(1)
            .unwrap()
            .split(':')
            .nth(1)
            .unwrap()
            .split(|c: char| !c.is_ascii_digit())
            .find(|s| !s.is_empty())
            .unwrap()
            .parse()
            .unwrap();
        let body_text = fs::read_to_string(&body_path).unwrap();
        let mut lines: Vec<String> = body_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        for u in units {
            lines.push(format!("{u} 0"));
        }
        let cnf_path = env::temp_dir().join(format!("nodus_real_{}_{}.cnf", std::process::id(), base_name));
        let mut cnf = format!("p cnf {n_vars} {}\n", lines.len());
        for l in &lines {
            cnf.push_str(l);
            cnf.push('\n');
        }
        fs::write(&cnf_path, cnf).unwrap();

        let inst = parse_dimacs_file(&cnf_path).unwrap();
        for enable_xor in [true, false] {
            let buf = SharedBuf::default();
            let mut s = Solver::new(
                inst.n_vars,
                SolverConfig {
                    enable_xor,
                    gear2_conflict_threshold: if enable_xor { 0 } else { 1500 },
                    ..Default::default()
                },
            );
            s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
            for cl in &inst.clauses {
                s.add_clause(cl);
            }
            assert_eq!(
                s.solve(SolveBudget::default()),
                SolveStatus::Unsat,
                "{base_name} xor={enable_xor}: expected UNSAT"
            );
            s.flush_lrat().unwrap();
            let st = s.stats();
            eprintln!(
                "real {base_name} xor={enable_xor}: confs={} eqs={} comps={} props={} confl={}",
                st.conflicts, st.xor_extracted_eqs, st.xor_components, st.xor_props, st.xor_conflicts
            );
            if enable_xor {
                assert!(st.xor_extracted_eqs > 0, "{base_name}: expected xor_extracted_eqs > 0");
            }
            let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
            run_external_lrat_check(
                &checker,
                &cnf_path,
                &proof_text,
                &format!("{base_name}_{enable_xor}"),
            );
        }
        let _ = fs::remove_file(&cnf_path);
    }
}

#[test]
fn test_lrat_certified_tarjan_scc_multipass_congruence_and_unsat() {
    let ext_checker = lrat_check_bin();

    // Case 1: 4-node binary implication equivalence cycle (a -> b -> c -> d -> a)
    // coupled with a 2-var XOR contradiction on (e, f) gated by `a` and `~c` so failed-literal
    // probing does not immediately kill `a`, exercising certified Tarjan SCC + clause rewriting
    // (duplicates, tautology, level-0 unit simplification) under `SolverConfig::unsat()`.
    {
        let (a, b, c, d, e, f, g) = (0u32, 1, 2, 3, 4, 5, 6);
        let clauses = vec![
            // a -> b -> c -> d -> a
            vec![Lit::neg(a), Lit::pos(b)],
            vec![Lit::neg(b), Lit::pos(c)],
            vec![Lit::neg(c), Lit::pos(d)],
            vec![Lit::neg(d), Lit::pos(a)],
            // Long clauses rewritten under SCC (with dup & tautology)
            vec![Lit::pos(a), Lit::pos(c), Lit::pos(e)],
            vec![Lit::neg(b), Lit::neg(d), Lit::pos(f)],
            vec![Lit::pos(a), Lit::neg(d), Lit::pos(e)], // tautology after SCC
            // Non-binary UNSAT core on (e, f, g) — 8 full 3-SAT clauses (no failed-literal conflict)
            vec![Lit::pos(e), Lit::pos(f), Lit::pos(g)],
            vec![Lit::pos(e), Lit::pos(f), Lit::neg(g)],
            vec![Lit::pos(e), Lit::neg(f), Lit::pos(g)],
            vec![Lit::pos(e), Lit::neg(f), Lit::neg(g)],
            vec![Lit::neg(e), Lit::pos(f), Lit::pos(g)],
            vec![Lit::neg(e), Lit::pos(f), Lit::neg(g)],
            vec![Lit::neg(e), Lit::neg(f), Lit::pos(g)],
            vec![Lit::neg(e), Lit::neg(f), Lit::neg(g)],
        ];
        let buf = SharedBuf::default();
        let mut s = Solver::new(7, SolverConfig::unsat());
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            s.add_clause(cl);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        s.flush_lrat().unwrap();
        let st = s.stats();
        assert!(st.scc_merged >= 3, "expected scc_merged >= 3, got {}", st.scc_merged);
        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(7, &clauses, &proof_text)
            .unwrap_or_else(|err| panic!("strict LRAT failed on scc_cycle: {err}"));
        if let Some(ref bin) = ext_checker {
            let tmp_cnf = env::temp_dir().join(format!("nodus_p3_scc_cycle_{}.cnf", std::process::id()));
            let mut txt = format!("p cnf 7 {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    txt.push_str(&format!("{} ", l.to_dimacs()));
                }
                txt.push_str("0\n");
            }
            fs::write(&tmp_cnf, txt).unwrap();
            run_external_lrat_check(bin, &tmp_cnf, &proof_text, "scc_cycle");
            let _ = fs::remove_file(&tmp_cnf);
        }
    }

    // Case 2: Contradictory SCC (x -> y -> ~x -> ~y -> x) with multi-hop paths.
    {
        let (x, y, z) = (0u32, 1, 2);
        let clauses = vec![
            vec![Lit::neg(x), Lit::pos(y)],
            vec![Lit::neg(y), Lit::pos(z)],
            vec![Lit::neg(z), Lit::neg(x)],
            vec![Lit::pos(x), Lit::neg(y)],
            vec![Lit::pos(y), Lit::pos(x)],
        ];
        let buf = SharedBuf::default();
        let mut s = Solver::new(3, SolverConfig::unsat());
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            s.add_clause(cl);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        s.flush_lrat().unwrap();
        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(3, &clauses, &proof_text)
            .unwrap_or_else(|err| panic!("strict LRAT failed on scc_contra: {err}"));
        if let Some(ref bin) = ext_checker {
            let tmp_cnf = env::temp_dir().join(format!("nodus_p3_scc_contra_{}.cnf", std::process::id()));
            let mut txt = format!("p cnf 3 {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    txt.push_str(&format!("{} ", l.to_dimacs()));
                }
                txt.push_str("0\n");
            }
            fs::write(&tmp_cnf, txt).unwrap();
            run_external_lrat_check(bin, &tmp_cnf, &proof_text, "scc_contra");
            let _ = fs::remove_file(&tmp_cnf);
        }
    }

    // Case 3: Level-0 compaction before multi-pass congruence + certified SCC:
    // fixed literal `f` is falsified at level 0, hiding two AND gates `o1 = a & b`, `o2 = a & b`
    // inside 4-literal clauses `(o | ~a | ~b | f)`. Once compacted, pass 1 merges `o1 == o2`,
    // which unlocks pass 2 merging `p1 == p2` where `p1 = o1 & c`, `p2 = o2 & c`.
    {
        let (f, a, b, c, o1, o2, p1, p2) = (0u32, 1, 2, 3, 4, 5, 6, 7);
        let mut clauses = vec![vec![Lit::neg(f)]];
        for o in [o1, o2] {
            clauses.push(vec![Lit::neg(o), Lit::pos(a), Lit::pos(f)]);
            clauses.push(vec![Lit::neg(o), Lit::pos(b), Lit::pos(f)]);
            clauses.push(vec![Lit::pos(o), Lit::neg(a), Lit::neg(b), Lit::pos(f)]);
        }
        // Pass-2 AND gates whose inputs become identical only after pass 1 merges o1 == o2.
        clauses.push(vec![Lit::neg(p1), Lit::pos(o1)]);
        clauses.push(vec![Lit::neg(p1), Lit::pos(c)]);
        clauses.push(vec![Lit::pos(p1), Lit::neg(o1), Lit::neg(c)]);
        clauses.push(vec![Lit::neg(p2), Lit::pos(o2)]);
        clauses.push(vec![Lit::neg(p2), Lit::pos(c)]);
        clauses.push(vec![Lit::pos(p2), Lit::neg(o2), Lit::neg(c)]);
        // Assert p1 != p2
        clauses.push(vec![Lit::pos(p1), Lit::pos(p2)]);
        clauses.push(vec![Lit::neg(p1), Lit::neg(p2)]);

        let buf = SharedBuf::default();
        let mut cfg = SolverConfig::unsat();
        cfg.enable_factor = false;
        let mut s = Solver::new(8, cfg);
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            s.add_clause(cl);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        s.flush_lrat().unwrap();
        let st = s.stats();
        assert!(st.congruent_merged >= 2, "expected multi-pass congruent_merged >= 2, got {}", st.congruent_merged);
        assert!(st.scc_merged >= 1, "expected scc_merged >= 1, got {}", st.scc_merged);
        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(8, &clauses, &proof_text)
            .unwrap_or_else(|err| panic!("strict LRAT failed on multipass_cong: {err}"));
        if let Some(ref bin) = ext_checker {
            let tmp_cnf = env::temp_dir().join(format!("nodus_p3_mp_cong_{}.cnf", std::process::id()));
            let mut txt = format!("p cnf 8 {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    txt.push_str(&format!("{} ", l.to_dimacs()));
                }
                txt.push_str("0\n");
            }
            fs::write(&tmp_cnf, txt).unwrap();
            run_external_lrat_check(bin, &tmp_cnf, &proof_text, "multipass_cong");
            let _ = fs::remove_file(&tmp_cnf);
        }
    }
}

#[test]
fn test_lrat_certified_otfs_and_vivify_prefix_sharing() {
    let frontier_checker = PathBuf::from(
        "/home/user/DEV/tensor-rank-lower-bounds/work/bin/lrat-check-frontier",
    );
    let checker = if frontier_checker.is_file() {
        Some(frontier_checker)
    } else {
        lrat_check_bin()
    };

    let tmp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("p4_otfs_test");
    let _ = fs::create_dir_all(&tmp_dir);

    let mut total_otfs = 0u64;
    let mut total_viv_str = 0u64;
    let mut total_viv_del = 0u64;

    // 1. Overconstrained random 3-SAT and 4-SAT instances with seeded PRNG under `--unsat`
    //    (triggers certified OTFS on both len==3 and len>=4 clauses, deduped binaries,
    //    and prefix-sharing vivification when gear2 threshold is lowered).
    let mut state: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let specs: &[(usize, usize, usize, u64)] = &[
        // (n_vars, k_len, n_clauses, gear2_thresh)
        (28, 3, 180, 100),
        (30, 3, 195, 100),
        (32, 3, 210, 100),
        (34, 3, 225, 100),
        (36, 3, 240, 100),
        (24, 4, 340, 100),
        (26, 4, 370, 100),
        (28, 4, 400, 100),
        (30, 3, 165, 50),
        (32, 3, 175, 50),
        (34, 3, 185, 50),
        (36, 3, 195, 50),
        (38, 3, 205, 50),
        (40, 3, 215, 50),
        (35, 3, 185, 20),
        (40, 3, 210, 20),
        (42, 3, 220, 20),
        (45, 3, 230, 20),
        // Mixed 3+4 SAT instances (similar clause shape to tensor-rank CNFs)
        (28, 34, 240, 20),
        (30, 34, 260, 20),
        (32, 34, 280, 20),
        (34, 34, 300, 20),
        (36, 34, 320, 20),
        (38, 34, 340, 20),
    ];

    for (idx, &(n_vars, k_spec, n_clauses, g2)) in specs.iter().enumerate() {
        let mut clauses: Vec<Vec<Lit>> = Vec::with_capacity(n_clauses);
        for _ in 0..n_clauses {
            let k = if k_spec == 34 {
                if (next_u64() & 1) == 0 { 3 } else { 4 }
            } else {
                k_spec
            };
            let mut cl = Vec::with_capacity(k);
            let mut used = Vec::with_capacity(k);
            while cl.len() < k {
                let v = (next_u64() as usize % n_vars) as u32;
                if used.contains(&v) {
                    continue;
                }
                used.push(v);
                let l = if (next_u64() & 1) == 0 {
                    Lit::pos(v)
                } else {
                    Lit::neg(v)
                };
                cl.push(l);
            }
            clauses.push(cl);
        }

        let buf = SharedBuf::default();
        let mut cfg = SolverConfig::unsat();
        cfg.gear2_conflict_threshold = g2;
        cfg.enable_xor = false;
        cfg.enable_factor = false;
        cfg.enable_congruence = false;
        let mut s = Solver::new(n_vars, cfg);
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            s.add_clause(cl);
        }
        let status = s.solve(SolveBudget::default());
        if status != SolveStatus::Unsat {
            continue;
        }
        s.flush_lrat().unwrap();
        let st = s.stats();
        total_otfs += st.otfs_strengthened;
        total_viv_str += st.viv_strengthened;
        total_viv_del += st.viv_deleted;

        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(n_vars, &clauses, &proof_text)
            .unwrap_or_else(|err| panic!("strict LRAT failed on p4_case_{idx}: {err}"));
        if let Some(ref bin) = checker {
            let cnf_path = tmp_dir.join(format!("p4_case_{idx}_{}.cnf", std::process::id()));
            let mut txt = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    txt.push_str(&format!("{} ", l.to_dimacs()));
                }
                txt.push_str("0\n");
            }
            fs::write(&cnf_path, txt).unwrap();
            run_external_lrat_check(bin, &cnf_path, &proof_text, &format!("p4_case_{idx}"));
            let _ = fs::remove_file(&cnf_path);
        }
    }

    // 2. Pigeonhole PHP(6,5) with low gear2 threshold (triggers massive OTFS + vivification).
    for (p, h) in [(5usize, 4usize), (6usize, 5usize)] {
        let n_vars = p * h;
        let var = |i: usize, j: usize| (i * h + j) as u32;
        let mut clauses: Vec<Vec<Lit>> = Vec::new();
        for i in 0..p {
            clauses.push((0..h).map(|j| Lit::pos(var(i, j))).collect());
        }
        for j in 0..h {
            for i1 in 0..p {
                for i2 in (i1 + 1)..p {
                    clauses.push(vec![Lit::neg(var(i1, j)), Lit::neg(var(i2, j))]);
                }
            }
        }
        let buf = SharedBuf::default();
        let mut cfg = SolverConfig::unsat();
        cfg.gear2_conflict_threshold = 20;
        cfg.enable_xor = false;
        let mut s = Solver::new(n_vars, cfg);
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &clauses {
            s.add_clause(cl);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        s.flush_lrat().unwrap();
        let st = s.stats();
        total_otfs += st.otfs_strengthened;
        total_viv_str += st.viv_strengthened;
        total_viv_del += st.viv_deleted;

        let proof_text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_lrat_strict(n_vars, &clauses, &proof_text)
            .unwrap_or_else(|err| panic!("strict LRAT failed on php_{p}_{h}: {err}"));
        if let Some(ref bin) = checker {
            let cnf_path = tmp_dir.join(format!("p4_php_{p}_{h}_{}.cnf", std::process::id()));
            let mut txt = format!("p cnf {n_vars} {}\n", clauses.len());
            for cl in &clauses {
                for &l in cl {
                    txt.push_str(&format!("{} ", l.to_dimacs()));
                }
                txt.push_str("0\n");
            }
            fs::write(&cnf_path, txt).unwrap();
            run_external_lrat_check(bin, &cnf_path, &proof_text, &format!("php_{p}_{h}"));
            let _ = fs::remove_file(&cnf_path);
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    eprintln!(
        "phase4 LRAT summary: otfs_strengthened={total_otfs} viv_strengthened={total_viv_str} viv_deleted={total_viv_del}"
    );
    assert!(
        total_otfs > 100,
        "expected >100 certified OTFS events across phase4 LRAT suite, got {total_otfs}"
    );
}
