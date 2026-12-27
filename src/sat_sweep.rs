//! Bounded local SAT-sweeping engine (`kitten`-style) with 64-bit simulation
//! signature filtering and certified LRAT RUP proof extraction.
//!
//! Operates strictly on small local clause neighborhoods (`<= 256` vars) with a
//! tight tick budget per query, discovering equivalent literals (`a <=> b` or
//! `a <=> ~b`) and backbone units (`a` or `~a`) that are fed straight into
//! `inproc_tarjan_scc` and level-0 propagation.

use crate::sat_core::{
    CLAUSE_HDR_WORDS, Reason, Solver, meta_is_deleted, meta_is_learnt,
};
use crate::sat_proof::ClauseId;
use std::collections::HashMap;

const LOCAL_REASON_ASSUMP: u32 = u32::MAX;
const LOCAL_REASON_DECISION: u32 = u32::MAX - 1;

#[derive(Clone)]
struct LocalClause {
    lits: Vec<u32>,
    global_id: ClauseId,
    /// Global level-0 unit LRAT IDs for literals stripped when importing this clause.
    global_lvl0_hints: Vec<ClauseId>,
    /// True if this clause was learnt during the current local query (temp proof ID).
    is_learnt: bool,
    /// Index into `local_proof_steps` when `is_learnt` and `PROOF == true`.
    proof_slot: usize,
}

#[derive(Clone)]
struct LocalProofStep {
    /// Derived clause literals (already unioned with negated assumptions, in global lit codes).
    global_lits: Vec<u32>,
    /// Each hint is either `HintRef::Global(id)` or `HintRef::Temp(step_idx)`.
    hints: Vec<HintRef>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HintRef {
    Global(ClauseId),
    Temp(usize),
}

struct Kitten {
    n_vars: usize,
    local_to_global: Vec<u32>,
    clauses: Vec<LocalClause>,
    watches: Vec<Vec<(u32, u32)>>, // (blocker, cid)
    values: Vec<i8>,
    level: Vec<u32>,
    reason: Vec<u32>, // cid, LOCAL_REASON_ASSUMP, or LOCAL_REASON_DECISION
    trail: Vec<u32>,
    trail_lim: Vec<usize>,
    trail_pos: Vec<usize>,
    qhead: usize,
    seen: Vec<u8>,
    seen_list: Vec<usize>,
    proof_steps: Vec<LocalProofStep>,
    saved_assumps: Vec<u32>,
    neg_assumps_global: Vec<u32>,
    base_clause_count: usize,
    base_n_vars: usize,
}

enum LocalResult {
    Sat,
    Unsat,
    Unknown,
}

impl Kitten {
    fn new(local_to_global: Vec<u32>) -> Self {
        let n = local_to_global.len();
        Self {
            n_vars: n,
            local_to_global,
            clauses: Vec::with_capacity(512),
            watches: vec![Vec::new(); 2 * n],
            values: vec![0; 2 * n],
            level: vec![0; n],
            reason: vec![LOCAL_REASON_DECISION; n],
            trail: Vec::with_capacity(n),
            trail_lim: Vec::with_capacity(64),
            trail_pos: vec![0; n],
            qhead: 0,
            seen: vec![0; n],
            seen_list: Vec::with_capacity(64),
            proof_steps: Vec::new(),
            saved_assumps: Vec::new(),
            neg_assumps_global: Vec::new(),
            base_clause_count: 0,
            base_n_vars: n,
        }
    }

    fn add_clause(&mut self, lits: Vec<u32>, global_id: ClauseId, global_lvl0_hints: Vec<ClauseId>) {
        if lits.len() < 2 {
            return;
        }
        let cid = self.clauses.len() as u32;
        let l0 = lits[0];
        let l1 = lits[1];
        self.watches[(l0 ^ 1) as usize].push((l1, cid));
        self.watches[(l1 ^ 1) as usize].push((l0, cid));
        self.clauses.push(LocalClause {
            lits,
            global_id,
            global_lvl0_hints,
            is_learnt: false,
            proof_slot: usize::MAX,
        });
    }

    fn finalize_base(&mut self) {
        self.base_clause_count = self.clauses.len();
        self.base_n_vars = self.n_vars;
    }

    fn reset_query(&mut self) {
        // Remove learnt clauses and their watch entries.
        if self.clauses.len() > self.base_clause_count {
            let base = self.base_clause_count as u32;
            for ws in &mut self.watches {
                ws.retain(|&(_, cid)| cid < base);
            }
            self.clauses.truncate(self.base_clause_count);
        }
        self.values.fill(0);
        self.level.fill(0);
        self.reason.fill(LOCAL_REASON_DECISION);
        self.trail.clear();
        self.trail_lim.clear();
        self.qhead = 0;
        self.proof_steps.clear();
        self.saved_assumps.clear();
        self.neg_assumps_global.clear();
    }

    #[inline]
    fn enqueue(&mut self, lit: u32, lvl: u32, reason: u32) {
        let v = (lit >> 1) as usize;
        self.values[lit as usize] = 1;
        self.values[(lit ^ 1) as usize] = -1;
        self.level[v] = lvl;
        self.reason[v] = reason;
        self.trail_pos[v] = self.trail.len();
        self.trail.push(lit);
    }

    #[inline]
    fn decision_level(&self) -> u32 {
        self.trail_lim.len() as u32
    }

    fn backtrack(&mut self, target_lvl: u32) {
        if self.decision_level() <= target_lvl {
            return;
        }
        let lim = self.trail_lim[target_lvl as usize];
        for &lit in self.trail[lim..].iter().rev() {
            let v = (lit >> 1) as usize;
            self.values[v << 1] = 0;
            self.values[(v << 1) | 1] = 0;
            self.reason[v] = LOCAL_REASON_DECISION;
        }
        self.trail.truncate(lim);
        self.trail_lim.truncate(target_lvl as usize);
        self.qhead = lim;
    }

    fn propagate(&mut self, ticks: &mut u64) -> Option<u32> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let cur_lvl = self.level[(p >> 1) as usize];
            let mut ws = std::mem::take(&mut self.watches[p as usize]);
            let mut j = 0usize;
            let mut confl = None;
            let ws_len = ws.len();
            let mut i = 0usize;
            while i < ws_len {
                *ticks += 1;
                let (blocker, cid) = ws[i];
                i += 1;
                if self.values[blocker as usize] == 1 {
                    ws[j] = (blocker, cid);
                    j += 1;
                    continue;
                }
                let cl = &mut self.clauses[cid as usize];
                let false_lit = p ^ 1;
                if cl.lits[0] == false_lit {
                    cl.lits.swap(0, 1);
                }
                let first = cl.lits[0];
                if self.values[first as usize] == 1 {
                    ws[j] = (first, cid);
                    j += 1;
                    continue;
                }
                let mut found = false;
                for k in 2..cl.lits.len() {
                    let cand = cl.lits[k];
                    if self.values[cand as usize] != -1 {
                        cl.lits[1] = cand;
                        cl.lits[k] = false_lit;
                        self.watches[(cand ^ 1) as usize].push((first, cid));
                        found = true;
                        break;
                    }
                }
                if found {
                    continue;
                }
                ws[j] = (first, cid);
                j += 1;
                if self.values[first as usize] == -1 {
                    confl = Some(cid);
                    break;
                }
                self.enqueue(first, cur_lvl, cid);
            }
            while i < ws_len {
                ws[j] = ws[i];
                j += 1;
                i += 1;
            }
            ws.truncate(j);
            self.watches[p as usize] = ws;
            if confl.is_some() {
                return confl;
            }
        }
        None
    }

    #[inline]
    fn clause_hint_ref(&self, cid: u32) -> HintRef {
        let cl = &self.clauses[cid as usize];
        if cl.is_learnt {
            HintRef::Temp(cl.proof_slot)
        } else {
            HintRef::Global(cl.global_id)
        }
    }

    /// Collect all level-0 LRAT hints required to justify the given seed local level-0 vars
    /// (excluding assumption literals, which are already negated in every derived LRAT clause).
    fn collect_lvl0_hints(
        &self,
        seed_cids: &[u32],
        global_lvl0: &mut Vec<ClauseId>,
        lvl0_pos: &mut Vec<usize>,
        mark: &mut [bool],
    ) {
        global_lvl0.clear();
        lvl0_pos.clear();
        for &cid in seed_cids {
            let cl = &self.clauses[cid as usize];
            for &gid in &cl.global_lvl0_hints {
                if gid != 0 && !global_lvl0.contains(&gid) {
                    global_lvl0.push(gid);
                }
            }
            for &l in &cl.lits {
                let lv = (l >> 1) as usize;
                if self.level[lv] == 0 {
                    let r = self.reason[lv];
                    if r != LOCAL_REASON_ASSUMP && r != LOCAL_REASON_DECISION && !mark[lv] {
                        mark[lv] = true;
                        lvl0_pos.push(self.trail_pos[lv]);
                    }
                }
            }
        }
        let mut qi = 0usize;
        while qi < lvl0_pos.len() {
            let pos = lvl0_pos[qi];
            qi += 1;
            let lit = self.trail[pos];
            let v = (lit >> 1) as usize;
            let r = self.reason[v];
            if r == LOCAL_REASON_ASSUMP || r == LOCAL_REASON_DECISION {
                continue;
            }
            let cl = &self.clauses[r as usize];
            for &gid in &cl.global_lvl0_hints {
                if gid != 0 && !global_lvl0.contains(&gid) {
                    global_lvl0.push(gid);
                }
            }
            for &l in &cl.lits {
                if l == lit {
                    continue;
                }
                let lv = (l >> 1) as usize;
                if self.level[lv] == 0 {
                    let r2 = self.reason[lv];
                    if r2 != LOCAL_REASON_ASSUMP && r2 != LOCAL_REASON_DECISION && !mark[lv] {
                        mark[lv] = true;
                        lvl0_pos.push(self.trail_pos[lv]);
                    }
                }
            }
        }
        for &pos in lvl0_pos.iter() {
            mark[(self.trail[pos] >> 1) as usize] = false;
        }
        lvl0_pos.sort_unstable();
    }

    fn record_lvl0_conflict_proof(&mut self, confl_cid: u32) {
        let mut global_lvl0 = Vec::new();
        let mut lvl0_pos = Vec::new();
        let mut mark = vec![false; self.n_vars];
        self.collect_lvl0_hints(&[confl_cid], &mut global_lvl0, &mut lvl0_pos, &mut mark);
        let mut hints: Vec<HintRef> = Vec::with_capacity(global_lvl0.len() + lvl0_pos.len() + 1);
        for gid in global_lvl0 {
            hints.push(HintRef::Global(gid));
        }
        for pos in lvl0_pos {
            let v = (self.trail[pos] >> 1) as usize;
            let r = self.reason[v];
            hints.push(self.clause_hint_ref(r));
        }
        hints.push(self.clause_hint_ref(confl_cid));
        let global_lits = self.neg_assumps_global.clone();
        self.proof_steps.push(LocalProofStep { global_lits, hints });
    }

    /// Solve local formula under `assumps` (all placed at local level 0).
    /// Returns `Sat` (model in `self.values`), `Unsat` (proof in `self.proof_steps` if `PROOF`),
    /// or `Unknown` (tick/conflict budget exceeded).
    fn solve_under<const PROOF: bool>(
        &mut self,
        assumps: &[u32],
        tick_limit: u64,
        confl_limit: u32,
    ) -> LocalResult {
        self.reset_query();
        self.saved_assumps.extend_from_slice(assumps);
        for &a in assumps {
            let gv = self.local_to_global[(a >> 1) as usize];
            let g_neg = (gv << 1) | ((a & 1) ^ 1);
            if !self.neg_assumps_global.contains(&g_neg) {
                self.neg_assumps_global.push(g_neg);
            }
        }

        for &a in assumps {
            match self.values[a as usize] {
                -1 => {
                    // Contradictory assumption pair (e.g. a and !a): trivially UNSAT.
                    if PROOF {
                        // Should never be queried for a == !b in practice; mark empty.
                        return LocalResult::Unknown;
                    }
                    return LocalResult::Unsat;
                }
                0 => self.enqueue(a, 0, LOCAL_REASON_ASSUMP),
                _ => {}
            }
        }

        let mut ticks = 0u64;
        let mut confs = 0u32;
        let mut learnt: Vec<u32> = Vec::with_capacity(32);
        let mut res_cids: Vec<u32> = Vec::with_capacity(32);
        let mut used_lvl0_cids: Vec<u32> = Vec::with_capacity(32);
        let mut global_lvl0 = Vec::with_capacity(16);
        let mut lvl0_pos = Vec::with_capacity(32);
        let mut mark = vec![false; self.n_vars];

        loop {
            if ticks >= tick_limit {
                return LocalResult::Unknown;
            }
            if let Some(confl_cid) = self.propagate(&mut ticks) {
                confs += 1;
                let cur_lvl = self.decision_level();
                if cur_lvl == 0 {
                    if PROOF {
                        self.record_lvl0_conflict_proof(confl_cid);
                    }
                    return LocalResult::Unsat;
                }
                if confs > confl_limit {
                    return LocalResult::Unknown;
                }

                // Pure 1-UIP conflict analysis (no minimization/shrinking for exact LRAT RUP).
                learnt.clear();
                learnt.push(0);
                self.seen_list.clear();
                res_cids.clear();
                used_lvl0_cids.clear();
                if PROOF {
                    used_lvl0_cids.push(confl_cid);
                }

                let mut counter = 0usize;
                for &q in &self.clauses[confl_cid as usize].lits {
                    let qv = (q >> 1) as usize;
                    let lv = self.level[qv];
                    if lv == 0 {
                        continue;
                    }
                    if self.seen[qv] == 0 {
                        self.seen[qv] = 1;
                        self.seen_list.push(qv);
                        if lv == cur_lvl {
                            counter += 1;
                        } else {
                            learnt.push(q);
                        }
                    }
                }

                let mut idx = self.trail.len();
                let uip = loop {
                    let p = loop {
                        idx -= 1;
                        let cand = self.trail[idx];
                        if self.seen[(cand >> 1) as usize] != 0 {
                            break cand;
                        }
                    };
                    counter -= 1;
                    if counter == 0 {
                        break p ^ 1;
                    }
                    let pv = (p >> 1) as usize;
                    let r = self.reason[pv];
                    debug_assert!(r != LOCAL_REASON_DECISION && r != LOCAL_REASON_ASSUMP);
                    if PROOF {
                        res_cids.push(r);
                        used_lvl0_cids.push(r);
                    }
                    for &q in &self.clauses[r as usize].lits {
                        if q == p {
                            continue;
                        }
                        let qv = (q >> 1) as usize;
                        let lv = self.level[qv];
                        if lv == 0 {
                            continue;
                        }
                        if self.seen[qv] == 0 {
                            self.seen[qv] = 1;
                            self.seen_list.push(qv);
                            if lv == cur_lvl {
                                counter += 1;
                            } else {
                                learnt.push(q);
                            }
                        }
                    }
                };
                learnt[0] = uip;
                for &v in &self.seen_list {
                    self.seen[v] = 0;
                }
                self.seen_list.clear();

                // Compute backtrack level and place highest-level falsified literal at learnt[1].
                let mut bt_lvl = 0u32;
                if learnt.len() >= 2 {
                    let mut best_i = 1usize;
                    let mut best_l = self.level[(learnt[1] >> 1) as usize];
                    for k in 2..learnt.len() {
                        let lk = self.level[(learnt[k] >> 1) as usize];
                        if lk > best_l {
                            best_l = lk;
                            best_i = k;
                        }
                    }
                    learnt.swap(1, best_i);
                    bt_lvl = best_l;
                }

                let proof_slot = if PROOF {
                    self.collect_lvl0_hints(&used_lvl0_cids, &mut global_lvl0, &mut lvl0_pos, &mut mark);
                    let mut hints: Vec<HintRef> = Vec::with_capacity(
                        global_lvl0.len() + lvl0_pos.len() + res_cids.len() + 1,
                    );
                    for &gid in &global_lvl0 {
                        hints.push(HintRef::Global(gid));
                    }
                    for &pos in &lvl0_pos {
                        let lv = (self.trail[pos] >> 1) as usize;
                        hints.push(self.clause_hint_ref(self.reason[lv]));
                    }
                    for &rcid in res_cids.iter().rev() {
                        hints.push(self.clause_hint_ref(rcid));
                    }
                    hints.push(self.clause_hint_ref(confl_cid));

                    let mut global_lits: Vec<u32> = Vec::with_capacity(learnt.len() + self.neg_assumps_global.len());
                    for &l in &learnt {
                        let gv = self.local_to_global[(l >> 1) as usize];
                        let gl = (gv << 1) | (l & 1);
                        if !global_lits.contains(&gl) {
                            global_lits.push(gl);
                        }
                    }
                    for &na in &self.neg_assumps_global {
                        if !global_lits.contains(&na) {
                            global_lits.push(na);
                        }
                    }
                    let slot = self.proof_steps.len();
                    self.proof_steps.push(LocalProofStep { global_lits, hints });
                    slot
                } else {
                    usize::MAX
                };

                self.backtrack(bt_lvl);
                if learnt.len() == 1 {
                    let cid = self.clauses.len() as u32;
                    self.clauses.push(LocalClause {
                        lits: learnt.clone(),
                        global_id: 0,
                        global_lvl0_hints: Vec::new(),
                        is_learnt: true,
                        proof_slot,
                    });
                    if self.values[uip as usize] == -1 {
                        if PROOF {
                            self.record_lvl0_conflict_proof(cid);
                        }
                        return LocalResult::Unsat;
                    }
                    if self.values[uip as usize] == 0 {
                        self.enqueue(uip, 0, cid);
                    }
                } else {
                    let cid = self.clauses.len() as u32;
                    let l0 = learnt[0];
                    let l1 = learnt[1];
                    self.watches[(l0 ^ 1) as usize].push((l1, cid));
                    self.watches[(l1 ^ 1) as usize].push((l0, cid));
                    self.clauses.push(LocalClause {
                        lits: learnt.clone(),
                        global_id: 0,
                        global_lvl0_hints: Vec::new(),
                        is_learnt: true,
                        proof_slot,
                    });
                    self.enqueue(l0, bt_lvl, cid);
                }
            } else {
                // Pick first unassigned variable (deterministic; tiny neighborhood).
                let mut pick = None;
                for v in 0..self.n_vars {
                    if self.values[v << 1] == 0 {
                        pick = Some((v as u32) << 1);
                        break;
                    }
                }
                match pick {
                    Some(lit) => {
                        self.trail_lim.push(self.trail.len());
                        self.enqueue(lit, self.decision_level(), LOCAL_REASON_DECISION);
                    }
                    None => return LocalResult::Sat,
                }
            }
        }
    }

    /// Run 64-bit parallel random clause-walk simulation to compute candidate equivalence
    /// signatures across the local neighborhood.
    fn simulate_signatures(&self, seed: u64) -> Vec<u64> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || -> u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut sig: Vec<u64> = (0..self.n_vars).map(|_| next_u64()).collect();
        // Fast 4-pass bit-parallel unit/constraint propagation over 64 lanes simultaneously.
        for _pass in 0..4 {
            for cl in &self.clauses {
                let mut sat = 0u64;
                for &l in &cl.lits {
                    let s = sig[(l >> 1) as usize];
                    sat |= if (l & 1) == 0 { s } else { !s };
                }
                let unsat = !sat;
                if unsat == 0 {
                    continue;
                }
                // Flip the first literal in any lane where the clause is currently falsified.
                let l0 = cl.lits[0];
                let v0 = (l0 >> 1) as usize;
                if (l0 & 1) == 0 {
                    sig[v0] |= unsat;
                } else {
                    sig[v0] &= !unsat;
                }
            }
        }
        sig
    }
}

/// Discovered global lemma from sweeping: `(lits, optional_temp_proof_steps)`.
struct SweptLemma {
    lits: Vec<u32>,
    proof_steps: Vec<LocalProofStep>,
}

impl Solver {
    /// Emit a buffered `Kitten` proof into `self.lrat` and return the final clause's global ID.
    fn emit_kitten_proof(&mut self, steps: &[LocalProofStep]) -> ClauseId {
        let mut temp_to_global: Vec<ClauseId> = Vec::with_capacity(steps.len());
        let mut del_ids: Vec<ClauseId> = Vec::with_capacity(steps.len());
        let mut hint_buf: Vec<ClauseId> = Vec::with_capacity(32);

        for (si, step) in steps.iter().enumerate() {
            hint_buf.clear();
            for &hr in &step.hints {
                let gid = match hr {
                    HintRef::Global(id) => id,
                    HintRef::Temp(ti) => temp_to_global[ti],
                };
                hint_buf.push(gid);
            }
            let new_id = self.alloc_clause_id();
            if let Some(ref mut w) = self.lrat {
                w.add_clause(new_id, &step.global_lits, &hint_buf);
            }
            temp_to_global.push(new_id);
            if si + 1 < steps.len() {
                del_ids.push(new_id);
            }
        }
        if !del_ids.is_empty() {
            if let Some(ref mut w) = self.lrat {
                w.delete_clauses(&del_ids);
            }
        }
        *temp_to_global.last().unwrap_or(&0)
    }

    /// Bounded local SAT-sweeping (`kitten`-style): extracts local 2-hop neighborhoods
    /// around high-incidence variables, filters candidate equivalences/units with 64-bit
    /// bit-parallel simulation signatures, proves true equivalences/units via bounded local
    /// CDCL, and feeds discovered equivalences directly into `inproc_tarjan_scc`.
    pub(crate) fn run_sweep(&mut self) -> usize {
        self.run_sweep_impl::<false>()
    }

    /// Run a single bounded sweep round capped at `max_roots` neighborhoods (used for
    /// auto-probing sweeping during search without committing to ongoing sweep cost).
    pub(crate) fn run_sweep_bounded(&mut self, max_roots: usize) -> usize {
        self.run_sweep_impl_inner::<false>(max_roots)
    }

    pub(crate) fn run_sweep_impl<const PROOF: bool>(&mut self) -> usize {
        let max_roots = if self.conflicts == 0 { 10usize } else { 12usize };
        self.run_sweep_impl_inner::<PROOF>(max_roots)
    }

    fn run_sweep_impl_inner<const PROOF: bool>(&mut self, max_roots: usize) -> usize {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok {
            return 0;
        }
        let pre_len0 = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_len0, Some(&cfl));
            }
            self.ok = false;
            return 0;
        }
        if PROOF && self.trail.len() > pre_len0 {
            self.log_level0_props_and_conflict(pre_len0, None);
        }

        let max_local_vars = 96usize;
        let max_local_clauses = 384usize;
        let query_ticks = 1500u64;
        let query_confls = if PROOF { 24u32 } else { 32u32 };

        // Build compact adjacency list from live binary + ternary irredundant clauses.
        let mut adj_score: Vec<(usize, u32)> = Vec::new();
        let mut tri_refs: Vec<Vec<u32>> = vec![Vec::new(); self.n_vars];
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) || meta_is_learnt(meta) {
                continue;
            }
            let len = self.arena[base] as usize;
            if len != 3 {
                continue;
            }
            let start = base + CLAUSE_HDR_WORDS;
            let mut skip = false;
            for k in 0..3 {
                let l = self.arena[start + k];
                if self.eliminated[(l >> 1) as usize] || self.values[l as usize] == 1 {
                    skip = true;
                    break;
                }
            }
            if skip {
                continue;
            }
            for k in 0..3 {
                let v = (self.arena[start + k] >> 1) as usize;
                if self.values[v << 1] == 0 {
                    tri_refs[v].push(cref);
                }
            }
        }

        for v in 0..self.n_vars {
            if self.eliminated[v] || self.values[v << 1] != 0 {
                continue;
            }
            let bdeg = self.bin_watches[v << 1].len() + self.bin_watches[(v << 1) | 1].len();
            let tdeg = tri_refs[v].len();
            if bdeg + tdeg >= 3 {
                adj_score.push((tdeg * 3 + bdeg, v as u32));
            }
        }
        if adj_score.is_empty() {
            return 0;
        }
        adj_score.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut covered = vec![false; self.n_vars];
        let mut global_to_local = vec![u32::MAX; self.n_vars];
        let mut discovered: Vec<SweptLemma> = Vec::new();
        let mut total_equiv_pairs = 0usize;
        let mut total_units = 0usize;
        let mut roots_done = 0usize;
        let mut sim_seed = self.cfg.seed ^ self.conflicts.wrapping_mul(0xBF58_476D_1CE4_E5B9);

        for &(_, root) in &adj_score {
            if roots_done >= max_roots || discovered.len() >= 128 {
                break;
            }
            if covered[root as usize]
                || self.eliminated[root as usize]
                || self.values[(root as usize) << 1] != 0
            {
                continue;
            }
            roots_done += 1;

            // BFS local neighborhood up to `max_local_vars` variables.
            let mut local_vars: Vec<u32> = Vec::with_capacity(max_local_vars);
            global_to_local[root as usize] = 0;
            local_vars.push(root);
            covered[root as usize] = true;

            let mut bi = 0usize;
            while bi < local_vars.len() && local_vars.len() < max_local_vars {
                let gv = local_vars[bi];
                bi += 1;
                for &p in &[gv << 1, (gv << 1) | 1] {
                    for &w in &self.bin_watches[p as usize] {
                        let wv = (w >> 1) as usize;
                        if !self.eliminated[wv]
                            && self.values[wv << 1] == 0
                            && global_to_local[wv] == u32::MAX
                            && local_vars.len() < max_local_vars
                        {
                            global_to_local[wv] = local_vars.len() as u32;
                            local_vars.push(wv as u32);
                            covered[wv] = true;
                        }
                    }
                }
                for &cref in &tri_refs[gv as usize] {
                    let base = cref as usize;
                    let start = base + CLAUSE_HDR_WORDS;
                    for k in 0..3 {
                        let wv = (self.arena[start + k] >> 1) as usize;
                        if !self.eliminated[wv]
                            && self.values[wv << 1] == 0
                            && global_to_local[wv] == u32::MAX
                            && local_vars.len() < max_local_vars
                        {
                            global_to_local[wv] = local_vars.len() as u32;
                            local_vars.push(wv as u32);
                            covered[wv] = true;
                        }
                    }
                }
            }

            if local_vars.len() < 3 {
                for &gv in &local_vars {
                    global_to_local[gv as usize] = u32::MAX;
                }
                continue;
            }

            // Build `Kitten` containing only clauses whose unassigned literals lie inside `local_vars`.
            let mut kitten = Kitten::new(local_vars.clone());
            // Binary clauses (normalized a < b).
            for &gv in &local_vars {
                for &p in &[gv << 1, (gv << 1) | 1] {
                    let a = p ^ 1;
                    let bw = &self.bin_watches[p as usize];
                    for (wi, &b) in bw.iter().enumerate() {
                        if a >= b {
                            continue;
                        }
                        let bv = (b >> 1) as usize;
                        if self.eliminated[bv] || self.values[bv << 1] != 0 {
                            continue;
                        }
                        let lb = global_to_local[bv];
                        if lb == u32::MAX {
                            continue;
                        }
                        if kitten.clauses.len() >= max_local_clauses {
                            break;
                        }
                        let la = global_to_local[gv as usize];
                        let gid = if PROOF { self.bin_ids[p as usize][wi] } else { 0 };
                        kitten.add_clause(
                            vec![(la << 1) | (a & 1), (lb << 1) | (b & 1)],
                            gid,
                            Vec::new(),
                        );
                    }
                }
            }
            // Ternary irredundant clauses (deduped via `seen_cref` hash/list).
            let mut seen_crefs: Vec<u32> = Vec::new();
            'tri_fill: for &gv in &local_vars {
                for &cref in &tri_refs[gv as usize] {
                    if kitten.clauses.len() >= max_local_clauses {
                        break 'tri_fill;
                    }
                    if seen_crefs.contains(&cref) {
                        continue;
                    }
                    let base = cref as usize;
                    let start = base + CLAUSE_HDR_WORDS;
                    let mut local_lits: Vec<u32> = Vec::with_capacity(3);
                    let mut lvl0_h: Vec<ClauseId> = Vec::new();
                    let mut ok_cl = true;
                    for k in 0..3 {
                        let gl = self.arena[start + k];
                        let gvar = (gl >> 1) as usize;
                        match self.eval(gl) {
                            1 => {
                                ok_cl = false;
                                break;
                            }
                            -1 => {
                                if PROOF {
                                    let uid = self.unit_id[gvar];
                                    if uid != 0 && !lvl0_h.contains(&uid) {
                                        lvl0_h.push(uid);
                                    }
                                }
                            }
                            _ => {
                                let lv = global_to_local[gvar];
                                if lv == u32::MAX || self.eliminated[gvar] {
                                    ok_cl = false;
                                    break;
                                }
                                local_lits.push((lv << 1) | (gl & 1));
                            }
                        }
                    }
                    if ok_cl && local_lits.len() >= 2 {
                        seen_crefs.push(cref);
                        let gid = if PROOF { self.clause_id(cref) } else { 0 };
                        kitten.add_clause(local_lits, gid, lvl0_h);
                    }
                }
            }

            if kitten.clauses.len() < 3 {
                for &gv in &local_vars {
                    global_to_local[gv as usize] = u32::MAX;
                }
                continue;
            }
            kitten.finalize_base();

            // Fast local satisfiability check: if the local neighborhood itself is UNSAT,
            // emit its certified empty-clause proof and terminate immediately!
            let base_res = kitten.solve_under::<PROOF>(&[], query_ticks, query_confls);
            let base_model = match base_res {
                LocalResult::Unsat => {
                    if PROOF {
                        let steps = std::mem::take(&mut kitten.proof_steps);
                        self.emit_kitten_proof(&steps);
                        self.lrat_empty_emitted = true;
                    }
                    self.swept_units += 1;
                    self.ok = false;
                    for &gv in &local_vars {
                        global_to_local[gv as usize] = u32::MAX;
                    }
                    return total_units + total_equiv_pairs + 1;
                }
                LocalResult::Sat => Some(kitten.values.clone()),
                LocalResult::Unknown => None,
            };

            // Simulate 64-bit signatures and partition into candidate backbone/equivalence buckets.
            sim_seed = sim_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut sig = kitten.simulate_signatures(sim_seed);
            // Seed lane 0 with the exact local SAT model (if available) to prune false pairs early.
            if let Some(ref bm) = base_model {
                for v2 in 0..kitten.n_vars {
                    if bm[v2 << 1] == 1 {
                        sig[v2] |= 1;
                    } else {
                        sig[v2] &= !1;
                    }
                }
            }
            let mut refine_lane = if base_model.is_some() { 1u32 } else { 0u32 };
            let mut queries_left = 48usize;

            // 1. Check backbone unit candidates (all-0 or all-1 signature).
            for lv in 0..kitten.n_vars {
                if queries_left == 0 || discovered.len() >= 128 {
                    break;
                }
                let s = sig[lv];
                if s != 0 && s != u64::MAX {
                    continue;
                }
                let gv = local_vars[lv];
                if self.values[(gv as usize) << 1] != 0 {
                    continue;
                }
                let want_lit = if s == u64::MAX { (lv as u32) << 1 } else { ((lv as u32) << 1) | 1 };
                queries_left -= 1;
                match kitten.solve_under::<PROOF>(&[want_lit ^ 1], query_ticks, query_confls) {
                    LocalResult::Unsat => {
                        let glit = (gv << 1) | (want_lit & 1);
                        let steps = if PROOF { std::mem::take(&mut kitten.proof_steps) } else { Vec::new() };
                        discovered.push(SweptLemma { lits: vec![glit], proof_steps: steps });
                        total_units += 1;
                    }
                    LocalResult::Sat => {
                        // Refine signatures using counterexample assignment.
                        let bit = 1u64 << (refine_lane & 63);
                        refine_lane = refine_lane.wrapping_add(1);
                        for v2 in 0..kitten.n_vars {
                            if kitten.values[v2 << 1] == 1 {
                                sig[v2] |= bit;
                            } else {
                                sig[v2] &= !bit;
                            }
                        }
                    }
                    LocalResult::Unknown => {}
                }
            }

            // 2. Bucket by canonical signature `min(sig, !sig)` to find equivalence candidates.
            //    Also run up to 6 rounds of signature seeding with `solve_under(&[v])`? No,
            //    check exact pairs within each bucket plus any unsplit gate outputs.
            let mut buckets: HashMap<u64, Vec<(usize, bool)>> = HashMap::new();
            for lv in 0..kitten.n_vars {
                let s = sig[lv];
                if s == 0 || s == u64::MAX {
                    continue;
                }
                let (key, flip) = if (s & 1) == 0 { (s, false) } else { (!s, true) };
                buckets.entry(key).or_default().push((lv, flip));
            }

            for group in buckets.values() {
                if group.len() < 2 || queries_left == 0 || discovered.len() >= 128 {
                    continue;
                }
                let (a_lv, a_flip) = group[0];
                let a_lit = ((a_lv as u32) << 1) | (a_flip as u32);
                let a_gv = local_vars[a_lv];
                let a_glit = (a_gv << 1) | (a_flip as u32);

                for &(b_lv, b_flip) in &group[1..] {
                    if queries_left == 0 || discovered.len() >= 128 {
                        break;
                    }
                    // Live signature check (may have split via counterexample!).
                    let sa = if a_flip { !sig[a_lv] } else { sig[a_lv] };
                    let sb = if b_flip { !sig[b_lv] } else { sig[b_lv] };
                    if sa != sb {
                        continue;
                    }
                    let b_lit = ((b_lv as u32) << 1) | (b_flip as u32);
                    let b_gv = local_vars[b_lv];
                    let b_glit = (b_gv << 1) | (b_flip as u32);

                    if self.has_binary(a_glit ^ 1, b_glit) && self.has_binary(b_glit ^ 1, a_glit) {
                        continue;
                    }

                    // Check direction 1: `a_lit & !b_lit` UNSAT => `(~a_lit | b_lit)`.
                    let mut dir1_ok = self.has_binary(a_glit ^ 1, b_glit);
                    let mut dir1_lemma: Option<SweptLemma> = None;
                    if !dir1_ok {
                        queries_left -= 1;
                        match kitten.solve_under::<PROOF>(
                            &[a_lit, b_lit ^ 1],
                            query_ticks,
                            query_confls,
                        ) {
                            LocalResult::Unsat => {
                                dir1_ok = true;
                                let steps = if PROOF {
                                    std::mem::take(&mut kitten.proof_steps)
                                } else {
                                    Vec::new()
                                };
                                dir1_lemma = Some(SweptLemma {
                                    lits: vec![a_glit ^ 1, b_glit],
                                    proof_steps: steps,
                                });
                            }
                            LocalResult::Sat => {
                                let bit = 1u64 << (refine_lane & 63);
                                refine_lane = refine_lane.wrapping_add(1);
                                for v2 in 0..kitten.n_vars {
                                    if kitten.values[v2 << 1] == 1 {
                                        sig[v2] |= bit;
                                    } else {
                                        sig[v2] &= !bit;
                                    }
                                }
                            }
                            LocalResult::Unknown => {}
                        }
                    }

                    if !dir1_ok || queries_left == 0 {
                        continue;
                    }

                    // Check direction 2: `!a_lit & b_lit` UNSAT => `(a_lit | ~b_lit)`.
                    let mut dir2_ok = self.has_binary(b_glit ^ 1, a_glit);
                    let mut dir2_lemma: Option<SweptLemma> = None;
                    if !dir2_ok {
                        queries_left -= 1;
                        match kitten.solve_under::<PROOF>(
                            &[a_lit ^ 1, b_lit],
                            query_ticks,
                            query_confls,
                        ) {
                            LocalResult::Unsat => {
                                dir2_ok = true;
                                let steps = if PROOF {
                                    std::mem::take(&mut kitten.proof_steps)
                                } else {
                                    Vec::new()
                                };
                                dir2_lemma = Some(SweptLemma {
                                    lits: vec![b_glit ^ 1, a_glit],
                                    proof_steps: steps,
                                });
                            }
                            LocalResult::Sat => {
                                let bit = 1u64 << (refine_lane & 63);
                                refine_lane = refine_lane.wrapping_add(1);
                                for v2 in 0..kitten.n_vars {
                                    if kitten.values[v2 << 1] == 1 {
                                        sig[v2] |= bit;
                                    } else {
                                        sig[v2] &= !bit;
                                    }
                                }
                            }
                            LocalResult::Unknown => {}
                        }
                    }

                    if let Some(l1) = dir1_lemma {
                        discovered.push(l1);
                    }
                    if let Some(l2) = dir2_lemma {
                        discovered.push(l2);
                    }
                    if dir1_ok && dir2_ok {
                        total_equiv_pairs += 1;
                    }
                }
            }

            for &gv in &local_vars {
                global_to_local[gv as usize] = u32::MAX;
            }
        }

        if discovered.is_empty() {
            return 0;
        }

        // Apply discovered units and binary equivalences globally.
        let mut added_equiv_bin = false;
        for lem in discovered {
            if !self.ok {
                break;
            }
            match lem.lits.len() {
                1 => {
                    let u = lem.lits[0];
                    let uv = (u >> 1) as usize;
                    match self.eval(u) {
                        -1 => {
                            if PROOF {
                                let uid = self.emit_kitten_proof(&lem.proof_steps);
                                let old_uid = self.unit_id[uv];
                                let eid = self.alloc_clause_id();
                                if let Some(ref mut w) = self.lrat {
                                    w.add_clause(eid, &[], &[old_uid, uid]);
                                }
                                self.lrat_empty_emitted = true;
                            }
                            self.ok = false;
                            return total_units + total_equiv_pairs;
                        }
                        0 => {
                            let pre = self.trail.len();
                            if PROOF {
                                let uid = self.emit_kitten_proof(&lem.proof_steps);
                                self.unit_id[uv] = uid;
                            }
                            self.enqueue(u, Reason::DECISION);
                            if let Some(cfl0) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                                if PROOF {
                                    self.log_level0_props_and_conflict(pre, Some(&cfl0));
                                }
                                self.ok = false;
                                return total_units + total_equiv_pairs;
                            }
                            if PROOF && self.trail.len() > pre {
                                self.log_level0_props_and_conflict(pre, None);
                            }
                        }
                        _ => {}
                    }
                }
                2 => {
                    let (a, b) = (lem.lits[0], lem.lits[1]);
                    if self.eval(a) != 0 || self.eval(b) != 0 || self.has_binary(a, b) {
                        continue;
                    }
                    if PROOF {
                        let bid = self.emit_kitten_proof(&lem.proof_steps);
                        self.attach_binary_dedup_proof(a, b, bid);
                    } else {
                        self.attach_binary_dedup(a, b);
                    }
                    added_equiv_bin = true;
                }
                _ => {}
            }
        }

        self.swept_units += total_units as u64;
        self.swept_equivs += total_equiv_pairs as u64;

        if !PROOF && added_equiv_bin && self.ok {
            let m = self.inproc_tarjan_scc();
            if self.ok && m > 0 && self.propagate().is_some() {
                self.ok = false;
            }
        }

        total_units + total_equiv_pairs
    }
}
