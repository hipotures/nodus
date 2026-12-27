//! Deferred Gear-2 inprocessing engine (`sat_inproc`) with Zen 4 AVX-512 acceleration.
//!
//! All passes run strictly at decision level 0 after Gear-2 conflict thresholds:
//! 1. Binary Implication Graph (BIG): iterative Tarjan SCC (Equivalent Literal Substitution),
//!    transitive reduction on `bin_watches`, and budget-capped failed-literal probing / HBR.
//! 2. Tiered Vivification: Tier A (learnt `lbd <= 6` @ >= 2000 conflicts), Tier B (irredundant
//!    @ >= 8000 conflicts, strictly shorter replacement only).
//! 3. AVX-512 8-wide 64-bit signature subsumption & self-subsuming resolution (with portable
//!    scalar fallback).
//! 4. Bounded Variable Elimination (BVE) with AND/XOR/ITE gate detection and a reconstruction
//!    stack for full SAT model recovery.

use crate::sat_core::{
    CLAUSE_HDR_WORDS, Conflict, FLAG_DELETED, FLAG_LEARNT, FLAG_VIVIFIED, Reason, Solver,
    meta_flags, meta_is_deleted, meta_is_learnt, meta_is_vivified, meta_lbd, meta_set_lbd,
    meta_used, pack_meta,
};

/// Reconstruction stack entry for model recovery on SAT after ELS / BVE.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ReconEntry {
    /// `lit` was substituted by `rep` (`lit <=> rep`).
    Equiv { lit: u32, rep: u32 },
    /// Eliminated clause stored in `recon_lits[start..start+len]`, with witness literal `witness`.
    Clause { witness: u32, start: u32, len: u32 },
}

/// 64-byte-aligned block of 8 × 64-bit clause abstraction signatures for AVX-512 loads.
#[repr(align(64))]
#[derive(Clone, Copy, Default)]
pub struct AlignedSigBlock(pub [u64; 8]);

/// Compute 64-bit variable-abstraction signature for a clause slice of packed literals.
#[inline]
pub fn clause_signature(lits: &[u32]) -> u64 {
    let mut sig = 0u64;
    for &l in lits {
        sig |= 1u64 << ((l >> 1) & 63);
    }
    sig
}

/// Portable scalar signature screening: pushes every index `i` where `(sig_a & !sigs_b[i]) == 0`.
pub fn screen_subsumption_scalar(sig_a: u64, sigs_b: &[u64], out: &mut Vec<usize>) {
    for (i, &sb) in sigs_b.iter().enumerate() {
        if (sig_a & !sb) == 0 {
            out.push(i);
        }
    }
}

/// Zen 4 AVX-512 8-wide signature screening: screens 8 candidate 64-bit signatures per iteration
/// using `_mm512_andnot_si512` + `_mm512_test_epi64_mask`.
///
/// # Safety
/// Caller must ensure `avx512f` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn screen_subsumption_avx512(
    sig_a: u64,
    blocks: &[AlignedSigBlock],
    total_len: usize,
    out: &mut Vec<usize>,
) {
    use std::arch::x86_64::*;

    let va = _mm512_set1_epi64(sig_a as i64);
    let full_blocks = total_len / 8;

    for b_idx in 0..full_blocks {
        let ptr = unsafe { blocks.get_unchecked(b_idx).0.as_ptr() as *const __m512i };
        let vb = unsafe { _mm512_load_si512(ptr) };
        // `_mm512_andnot_si512(vb, va)` computes `(!vb) & va` == `sig_a & !sig_b`.
        let diff = _mm512_andnot_si512(vb, va);
        // Bit k is 1 iff lane k is non-zero; invert to get lanes where `(sig_a & !sig_b) == 0`.
        let nz_mask: u8 = _mm512_test_epi64_mask(diff, diff);
        let mut hit_mask: u8 = !nz_mask;
        let base = b_idx * 8;
        while hit_mask != 0 {
            let tz = hit_mask.trailing_zeros() as usize;
            out.push(base + tz);
            hit_mask &= hit_mask - 1;
        }
    }

    let rem_start = full_blocks * 8;
    if rem_start < total_len {
        let blk = &blocks[full_blocks].0;
        for lane in 0..(total_len - rem_start) {
            if (sig_a & !blk[lane]) == 0 {
                out.push(rem_start + lane);
            }
        }
    }
}

/// Dispatch signature screening to AVX-512 when available, falling back to scalar otherwise.
#[inline]
pub fn screen_subsumption_blocks(
    sig_a: u64,
    blocks: &[AlignedSigBlock],
    total_len: usize,
    out: &mut Vec<usize>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                screen_subsumption_avx512(sig_a, blocks, total_len, out);
            }
            return;
        }
    }
    let full_blocks = total_len / 8;
    for b_idx in 0..full_blocks {
        let base = b_idx * 8;
        let blk = &blocks[b_idx].0;
        for lane in 0..8 {
            if (sig_a & !blk[lane]) == 0 {
                out.push(base + lane);
            }
        }
    }
    let rem_start = full_blocks * 8;
    if rem_start < total_len {
        let blk = &blocks[full_blocks].0;
        for lane in 0..(total_len - rem_start) {
            if (sig_a & !blk[lane]) == 0 {
                out.push(rem_start + lane);
            }
        }
    }
}

impl Solver {
    /// Follow `rep_map` to the canonical representative of `lit`.
    #[inline]
    pub(crate) fn resolve_rep(&self, mut lit: u32) -> u32 {
        loop {
            let next = self.rep_map[lit as usize];
            if next == lit {
                return lit;
            }
            lit = next;
        }
    }

    /// Reconstruct full model in `self.model` from current `self.values` and `self.recon_stack`.
    pub(crate) fn reconstruct_model(&mut self) {
        self.model.resize(self.n_vars, -1);
        for v in 0..self.n_vars {
            let a = self.values[v << 1];
            self.model[v] = if a != 0 { a } else { -1 };
        }
        self.replay_recon_stack();
    }

    /// Reconstruct full model in `self.model` from an external worker's assignment over the
    /// shared pre-fork variable namespace (`0..self.n_vars`), replaying this master solver's
    /// ELS + BVE reconstruction stack.
    pub(crate) fn reconstruct_model_from_assignment(&mut self, worker_model: &[i8]) {
        self.model.resize(self.n_vars, -1);
        for v in 0..self.n_vars {
            let a = self.values[v << 1];
            if a != 0 {
                self.model[v] = a;
            } else if !self.eliminated[v] {
                let wv = worker_model.get(v).copied().unwrap_or(-1);
                self.model[v] = if wv != 0 { wv } else { -1 };
            } else {
                self.model[v] = -1;
            }
        }
        self.replay_recon_stack();
    }

    fn replay_recon_stack(&mut self) {
        for i in (0..self.recon_stack.len()).rev() {
            match self.recon_stack[i] {
                ReconEntry::Equiv { lit, rep } => {
                    let rep_v = (rep >> 1) as usize;
                    let rep_val = self.model[rep_v];
                    let rep_true = if (rep & 1) == 0 {
                        rep_val > 0
                    } else {
                        rep_val < 0
                    };
                    let lit_v = (lit >> 1) as usize;
                    self.model[lit_v] = if rep_true ^ ((lit & 1) != 0) { 1 } else { -1 };
                }
                ReconEntry::Clause {
                    witness,
                    start,
                    len,
                } => {
                    let s = start as usize;
                    let l = len as usize;
                    let mut sat = false;
                    for k in s..(s + l) {
                        let q = self.recon_lits[k];
                        let mv = self.model[(q >> 1) as usize];
                        let q_true = if (q & 1) == 0 { mv > 0 } else { mv < 0 };
                        if q_true {
                            sat = true;
                            break;
                        }
                    }
                    if !sat {
                        let wv = (witness >> 1) as usize;
                        self.model[wv] = if (witness & 1) == 0 { 1 } else { -1 };
                    }
                }
            }
        }
        self.has_model = true;
    }

    /// True if every internal variable is either eliminated or assigned at level 0.
    pub(crate) fn is_fully_assigned_or_eliminated(&self) -> bool {
        (0..self.n_vars).all(|v| self.eliminated[v] || self.values[v << 1] != 0)
    }

    /// Export the current simplified level-0 formula as a flat CSR snapshot for portfolio
    /// workers sharing the exact same variable namespace (incl. factored ext vars).
    /// Filters out satisfied clauses and level-0 falsified literals once on master.
    pub(crate) fn export_simplified_cnf_csr(&self) -> crate::sat_parallel::CsrCnf {
        debug_assert_eq!(self.decision_level(), 0);
        let est_clauses = self.trail.len() + self.bin_clause_count + self.clause_refs.len();
        let mut lits = Vec::with_capacity(self.trail.len() + self.bin_clause_count * 2 + self.arena.len());
        let mut offsets = Vec::with_capacity(est_clauses + 1);
        offsets.push(0);

        for &u in &self.trail {
            lits.push(u);
            offsets.push(lits.len());
        }
        for p in 0..(2 * self.n_vars) as u32 {
            let a = p ^ 1;
            if self.eliminated[(a >> 1) as usize] || self.values[a as usize] != 0 {
                continue;
            }
            for &b in &self.bin_watches[p as usize] {
                if a < b && !self.eliminated[(b >> 1) as usize] && self.values[b as usize] == 0 {
                    lits.push(a);
                    lits.push(b);
                    offsets.push(lits.len());
                }
            }
        }
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) {
                continue;
            }
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            let mark = lits.len();
            let mut sat = false;
            for k in 0..len {
                let l = self.arena[start + k];
                match self.eval(l) {
                    1 => {
                        sat = true;
                        break;
                    }
                    -1 => continue,
                    _ => lits.push(l),
                }
            }
            if sat {
                lits.truncate(mark);
            } else {
                offsets.push(lits.len());
            }
        }
        crate::sat_parallel::CsrCnf {
            n_vars: self.n_vars,
            lits,
            offsets,
        }
    }

    /// Compact `arena` and rebuild `watches` cleanly at decision level 0.
    /// Removes all `FLAG_DELETED` clauses and strengthens against level-0 units.
    pub(crate) fn compact_clauses_level0(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        let pre_trail_len = self.trail.len();
        for &lit in &self.trail {
            self.vardata[(lit >> 1) as usize].reason = Reason::DECISION;
        }
        let mut new_arena = std::mem::take(&mut self.compact_arena_scratch);
        new_arena.clear();
        let mut new_refs = std::mem::take(&mut self.compact_refs_scratch);
        new_refs.clear();
        let mut tmp = std::mem::take(&mut self.compact_tmp_scratch);
        tmp.clear();
        for ws in &mut self.watches {
            ws.clear();
        }
        let mut live_learnt = 0usize;

        for idx in 0..self.clause_refs.len() {
            let base = self.clause_refs[idx] as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) {
                continue;
            }
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            tmp.clear();
            let mut sat = false;
            for k in 0..len {
                let l = self.arena[start + k];
                match self.eval(l) {
                    1 => {
                        sat = true;
                        break;
                    }
                    -1 => continue,
                    _ => tmp.push(l),
                }
            }
            if sat {
                continue;
            }
            match tmp.len() {
                0 => {
                    self.ok = false;
                    return;
                }
                1 => {
                    if self.eval(tmp[0]) == 0 {
                        self.enqueue(tmp[0], Reason::DECISION);
                    }
                }
                2 => self.attach_binary_dedup(tmp[0], tmp[1]),
                _ => {
                    let new_cref = new_arena.len() as u32;
                    let new_lbd = meta_lbd(meta).min(tmp.len() as u16);
                    let new_meta = pack_meta(new_lbd, meta_used(meta), meta_flags(meta));
                    new_arena.push(tmp.len() as u32);
                    new_arena.push(new_meta);
                    new_arena.extend_from_slice(&tmp);
                    new_refs.push(new_cref);
                    if meta_is_learnt(meta) {
                        live_learnt += 1;
                    }
                    self.attach_clause(new_cref, tmp[0], tmp[1], tmp.len() as u32);
                }
            }
        }

        self.swap_compacted_arena(new_arena, new_refs, tmp, pre_trail_len);
        self.learnt_live = live_learnt;
    }

    /// Compute lightweight structural formula features once at Gear-2 entry to drive
    /// automatic probing/HBR and sweep gating without manual CLI flags.
    pub(crate) fn compute_formula_profile(&mut self) {
        let mut big_roots = 0usize;
        for v in 0..self.n_vars {
            if self.eliminated[v] || self.values[v << 1] != 0 {
                continue;
            }
            let out_p = self.bin_watches[v << 1].len();
            let out_n = self.bin_watches[(v << 1) | 1].len();
            if (out_p > 0 && out_n == 0) || (out_n > 0 && out_p == 0) {
                big_roots += 1;
            }
        }
        let mut irred_long = 0usize;
        let mut irred_tern = 0usize;
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if !meta_is_deleted(meta) && !meta_is_learnt(meta) {
                irred_long += 1;
                if self.arena[base] == 3 {
                    irred_tern += 1;
                }
            }
        }
        let total = self.bin_clause_count + irred_long;
        self.profile_bin_ratio = (self.bin_clause_count as f64) / (total.max(1) as f64);
        self.profile_ternary_ratio = (irred_tern as f64) / (total.max(1) as f64);
        self.profile_big_roots = big_roots;
        self.profile_computed = true;
    }

    /// Collect a bounded, round-robin-rotated slice of active variables with high
    /// irredundant ternary degree:
    /// - up to `sel_budget` polarized ternary selectors (e.g. `sel => (a != b)` where
    ///   one polarity dominates `mx >= 6 && mx >= 4 * mn`), and
    /// - up to `hub_budget` high-degree ternary hubs (`p + n >= 12`).
    fn selector_probe_candidates(&self, sel_budget: usize, hub_budget: usize) -> Vec<u32> {
        if sel_budget == 0 && hub_budget == 0 {
            return Vec::new();
        }
        let mut tpos = vec![0u32; self.n_vars];
        let mut tneg = vec![0u32; self.n_vars];
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) || meta_is_learnt(meta) || self.arena[base] != 3 {
                continue;
            }
            let start = base + CLAUSE_HDR_WORDS;
            let l0 = self.arena[start];
            let l1 = self.arena[start + 1];
            let l2 = self.arena[start + 2];
            if self.values[l0 as usize] == 1
                || self.values[l1 as usize] == 1
                || self.values[l2 as usize] == 1
            {
                continue;
            }
            for l in [l0, l1, l2] {
                let v = (l >> 1) as usize;
                if !self.eliminated[v] && self.values[l as usize] == 0 {
                    if (l & 1) == 0 {
                        tpos[v] += 1;
                    } else {
                        tneg[v] += 1;
                    }
                }
            }
        }

        let mut sel_pool: Vec<(u32, u32, u32)> = Vec::new();
        let mut hub_pool: Vec<(u32, u32, u32)> = Vec::new();
        for v in 0..self.n_vars as u32 {
            let vi = v as usize;
            if self.eliminated[vi] || self.values[vi << 1] != 0 {
                continue;
            }
            let p = tpos[vi];
            let n = tneg[vi];
            let tot = p + n;
            let mx = p.max(n);
            let mn = p.min(n);
            if sel_budget > 0 && mx >= 6 && mx >= mn.saturating_mul(4) {
                sel_pool.push((mx, tot, v));
            }
            if hub_budget > 0 && tot >= 12 {
                hub_pool.push((tot, mx, v));
            }
        }

        let sort_desc = |a: &(u32, u32, u32), b: &(u32, u32, u32)| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        };
        sel_pool.sort_unstable_by(sort_desc);
        hub_pool.sort_unstable_by(sort_desc);

        let mut out = Vec::with_capacity(sel_budget + hub_budget);
        let round = self.inproc_rounds as usize;
        if !sel_pool.is_empty() && sel_budget > 0 {
            let len = sel_pool.len();
            let start = (round.saturating_mul(sel_budget)) % len;
            let take = sel_budget.min(len);
            for i in 0..take {
                out.push(sel_pool[(start + i) % len].2);
            }
        }
        if !hub_pool.is_empty() && hub_budget > 0 {
            let len = hub_pool.len();
            let start = (round.saturating_mul(hub_budget)) % len;
            let mut added = 0usize;
            for i in 0..len {
                if added >= hub_budget {
                    break;
                }
                let v = hub_pool[(start + i) % len].2;
                if !out.contains(&v) {
                    out.push(v);
                    added += 1;
                }
            }
        }
        out
    }

    /// Run BIG (SCC + transitive reduction + probing) and AVX-512 subsumption/SSR.
    pub(crate) fn run_big_and_subsumption(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok || self.propagate().is_some() {
            self.ok = false;
            return;
        }
        let trace = std::env::var_os("NODUS_TRACE_INPROC").is_some();
        let t0 = std::time::Instant::now();

        let merged = self.inproc_tarjan_scc();
        if !self.ok {
            return;
        }
        if merged > 0 && self.propagate().is_some() {
            self.ok = false;
            return;
        }
        let t1 = std::time::Instant::now();

        if !self.profile_computed {
            self.compute_formula_profile();
        }

        let mut tr = 0usize;
        if self.inproc_rounds < 4 || self.inproc_rounds >= self.tr_next_round {
            tr = self.inproc_transitive_reduction();
            if self.inproc_rounds >= 4 {
                if tr > 0 {
                    self.tr_backoff = 1;
                } else {
                    self.tr_backoff = (self.tr_backoff * 2).min(8);
                }
                self.tr_next_round = self.inproc_rounds + self.tr_backoff;
            }
        }
        let t2 = std::time::Instant::now();

        let hbr_before = self.probe_hbr;
        let probe_units_before = self.probe_units;
        let mut need_compact = merged > 0;
        if self.inproc_rounds < 4 || self.inproc_rounds >= self.probe_next_round {
            self.inproc_probe_hbr();
            if !self.ok {
                return;
            }
            if self.propagate().is_some() {
                self.ok = false;
                return;
            }
            if self.inproc_rounds >= 4 {
                if self.probe_units > probe_units_before || self.probe_hbr > hbr_before {
                    self.probe_backoff = 1;
                } else {
                    self.probe_backoff = (self.probe_backoff * 2).min(8);
                }
                self.probe_next_round = self.inproc_rounds + self.probe_backoff;
            }
            // If the most recent probing round derived level-0 units AND added binary edges
            // early in search, run a fast follow-up SCC pass. Skip on unproductive rounds.
            if self.last_probe_units > 0 && self.probe_hbr > hbr_before && self.inproc_rounds < 8 {
                let m2 = self.inproc_tarjan_scc();
                if !self.ok {
                    return;
                }
                if m2 > 0 {
                    need_compact = true;
                    if self.propagate().is_some() {
                        self.ok = false;
                        return;
                    }
                }
            }
        }
        let t3 = std::time::Instant::now();

        if self.cfg.enable_congruence && self.inproc_rounds == 0 && !self.post_prefork {
            let cg = self.run_congruence();
            if !self.ok {
                return;
            }
            if cg > 0 {
                need_compact = true;
            }
        }
        // Auto-probe a single bounded sweep round on high-binary CNFs during search (`!PROOF`),
        // activating adaptive-backoff sweeping only if it yields equivalences/units.
        if !self.cfg.enable_sweep
            && !self.auto_sweep_probed
            && self.profile_bin_ratio >= 0.40
            && self.inproc_rounds == 2
        {
            self.auto_sweep_probed = true;
            let found = self.run_sweep_bounded(8);
            if !self.ok {
                return;
            }
            if found > 0 {
                need_compact = true;
                self.auto_sweep_active = true;
                self.sweep_backoff = 1;
                self.sweep_next_round = self.inproc_rounds + 1;
            }
        } else if (self.cfg.enable_sweep || self.auto_sweep_active)
            && self.inproc_rounds >= self.sweep_next_round
        {
            let found = self.run_sweep();
            if !self.ok {
                return;
            }
            if found > 0 {
                need_compact = true;
                self.sweep_backoff = 1;
            } else {
                self.sweep_backoff = (self.sweep_backoff * 2).min(16);
            }
            self.sweep_next_round = self.inproc_rounds + self.sweep_backoff;
        }

        if self.inproc_rounds < 4 || self.inproc_rounds >= self.sub_next_round {
            let sub_before = self.subsumed + self.ssr_strengthened;
            self.inproc_subsumption_avx512();
            if !self.ok {
                return;
            }
            if self.inproc_rounds >= 4 {
                if self.subsumed + self.ssr_strengthened > sub_before {
                    self.sub_backoff = 1;
                } else {
                    self.sub_backoff = (self.sub_backoff * 2).min(8);
                }
                self.sub_next_round = self.inproc_rounds + self.sub_backoff;
            }
        }
        let t4 = std::time::Instant::now();

        if need_compact || self.dirty_deleted_words > 0 || self.trail.len() != self.dirty_lvl0_trail {
            self.compact_clauses_level0();
            if !self.ok || self.propagate().is_some() {
                self.ok = false;
                return;
            }
        }
        let t5 = std::time::Instant::now();

        if trace {
            eprintln!(
                "  [big+sub @{}] scc={:.2}ms({}) trans={:.2}ms({}) probe={:.2}ms sub={:.2}ms compact={:.2}ms",
                self.conflicts,
                (t1 - t0).as_secs_f64() * 1e3,
                merged,
                (t2 - t1).as_secs_f64() * 1e3,
                tr,
                (t3 - t2).as_secs_f64() * 1e3,
                (t4 - t3).as_secs_f64() * 1e3,
                (t5 - t4).as_secs_f64() * 1e3,
            );
        }

        self.inproc_rounds += 1;
        let delta = ((2500 + (self.inproc_rounds * 750).min(6000)) as f64 * self.cfg.inproc_scale) as u64;
        self.inproc_limit = self.conflicts + delta.max(500);
    }

    // -------------------------------------------------------------------------
    // 1. Binary Implication Graph: Iterative Tarjan SCC (ELS)
    // -------------------------------------------------------------------------

    /// Collapse strongly connected components in `bin_watches` (Equivalent Literal Substitution).
    /// Returns number of eliminated (substituted) variables.
    pub(crate) fn inproc_tarjan_scc(&mut self) -> usize {
        self.inproc_tarjan_scc_impl::<false>()
    }

    /// Certified (when `PROOF == true`) or uncertified Tarjan SCC / ELS.
    ///
    /// When `PROOF == true`, for each nontrivial SCC with canonical representative `rep`:
    /// - Forward BFS from `rep` proves `(~rep | l)` via 2-hint RUP chains over `bin_ids`.
    /// - Forward BFS from `rep ^ 1` proves `(rep | ~l)` == `(~l | rep)` (contrapositive SCC).
    /// - Any contradictory SCC (`x` and `~x` mutually reachable) emits a certified empty clause.
    /// - Every modified binary/long clause emits its substituted clause (hints: level-0 units,
    ///   `equiv_hint` binaries, `old_cid`) before deleting all replaced and temporary BFS IDs.
    pub(crate) fn inproc_tarjan_scc_impl<const PROOF: bool>(&mut self) -> usize {
        let n_lits = 2 * self.n_vars;
        if n_lits == 0 {
            return 0;
        }

        let mut index = vec![0u32; n_lits];
        let mut lowlink = vec![0u32; n_lits];
        let mut on_stack = vec![false; n_lits];
        let mut tarjan_stack: Vec<u32> = Vec::with_capacity(256);
        let mut dfs_stack: Vec<(u32, usize)> = Vec::with_capacity(256);
        let mut cur_idx = 0u32;

        // Local substitution map for this round.
        let mut local_rep: Vec<u32> = (0..n_lits as u32).collect();
        let mut assigned_scc = vec![false; n_lits];
        let mut scc_buf: Vec<u32> = Vec::with_capacity(32);
        let mut merged_vars = 0usize;

        // LRAT BFS / proof scratch (empty & unused when PROOF == false).
        let mut equiv_hint: Vec<u64> = if PROOF { vec![0u64; n_lits] } else { Vec::new() };
        let mut in_scc_mark: Vec<u32> = if PROOF { vec![0u32; n_lits] } else { Vec::new() };
        let mut in_scc_stamp: u32 = 0;
        let mut bfs_vis: Vec<u32> = if PROOF { vec![0u32; n_lits] } else { Vec::new() };
        let mut bfs_stamp: u32 = 0;
        let mut reach_id: Vec<u64> = if PROOF { vec![0u64; n_lits] } else { Vec::new() };
        let mut bfs_q: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        let mut temp_ids: Vec<u64> = Vec::new();
        let mut sub_lits: Vec<u32> = Vec::new();

        for start in 0..n_lits as u32 {
            let sv = (start >> 1) as usize;
            if index[start as usize] != 0
                || self.eliminated[sv]
                || self.values[start as usize] != 0
                || self.bin_watches[start as usize].is_empty()
            {
                continue;
            }

            cur_idx += 1;
            index[start as usize] = cur_idx;
            lowlink[start as usize] = cur_idx;
            tarjan_stack.push(start);
            on_stack[start as usize] = true;
            dfs_stack.push((start, 0));

            while let Some((u, edge_i)) = dfs_stack.pop() {
                let ui = u as usize;
                let bw_len = self.bin_watches[ui].len();
                if edge_i < bw_len {
                    dfs_stack.push((u, edge_i + 1));
                    let w = self.bin_watches[ui][edge_i];
                    let wi = w as usize;
                    if self.eliminated[wi >> 1] || self.values[wi] != 0 {
                        continue;
                    }
                    if index[wi] == 0 {
                        cur_idx += 1;
                        index[wi] = cur_idx;
                        lowlink[wi] = cur_idx;
                        tarjan_stack.push(w);
                        on_stack[wi] = true;
                        dfs_stack.push((w, 0));
                    } else if on_stack[wi] {
                        if index[wi] < lowlink[ui] {
                            lowlink[ui] = index[wi];
                        }
                    }
                } else {
                    if let Some(&(parent, _)) = dfs_stack.last() {
                        let pi = parent as usize;
                        if lowlink[ui] < lowlink[pi] {
                            lowlink[pi] = lowlink[ui];
                        }
                    }
                    if lowlink[ui] == index[ui] {
                        scc_buf.clear();
                        loop {
                            let w = tarjan_stack.pop().unwrap();
                            on_stack[w as usize] = false;
                            scc_buf.push(w);
                            if w == u {
                                break;
                            }
                        }
                        if scc_buf.len() <= 1 {
                            continue;
                        }
                        // Check for contradiction: `l` and `l ^ 1` in same SCC.
                        scc_buf.sort_unstable();
                        if let Some(pair) = scc_buf.windows(2).find(|p| p[0] == (p[1] ^ 1)) {
                            if PROOF {
                                let x = pair[0];
                                let xn = x ^ 1;
                                in_scc_stamp = in_scc_stamp.wrapping_add(1);
                                if in_scc_stamp == 0 {
                                    in_scc_mark.fill(0);
                                    in_scc_stamp = 1;
                                }
                                for &l in &scc_buf {
                                    in_scc_mark[l as usize] = in_scc_stamp;
                                }
                                let mut prove_contra = |root: u32, target: u32| -> u64 {
                                    bfs_stamp = bfs_stamp.wrapping_add(1);
                                    if bfs_stamp == 0 {
                                        bfs_vis.fill(0);
                                        bfs_stamp = 1;
                                    }
                                    bfs_q.clear();
                                    bfs_vis[root as usize] = bfs_stamp;
                                    bfs_q.push_back(root);
                                    while let Some(cur) = bfs_q.pop_front() {
                                        let ci = cur as usize;
                                        let len = self.bin_watches[ci].len();
                                        for ei in 0..len {
                                            let w = self.bin_watches[ci][ei];
                                            let wi = w as usize;
                                            if in_scc_mark[wi] != in_scc_stamp
                                                || bfs_vis[wi] == bfs_stamp
                                            {
                                                continue;
                                            }
                                            let e_id = self.bin_ids[ci][ei];
                                            if w == target {
                                                let cid = self.alloc_clause_id();
                                                if let Some(ref mut wr) = self.lrat {
                                                    if cur == root {
                                                        wr.add_clause(cid, &[target], &[e_id]);
                                                    } else {
                                                        let p_id = reach_id[ci];
                                                        wr.add_clause(
                                                            cid,
                                                            &[target],
                                                            &[p_id, e_id],
                                                        );
                                                    }
                                                }
                                                temp_ids.push(cid);
                                                return cid;
                                            }
                                            bfs_vis[wi] = bfs_stamp;
                                            if cur == root {
                                                reach_id[wi] = e_id;
                                            } else {
                                                let cid = self.alloc_clause_id();
                                                let p_id = reach_id[ci];
                                                if let Some(ref mut wr) = self.lrat {
                                                    wr.add_clause(
                                                        cid,
                                                        &[root ^ 1, w],
                                                        &[p_id, e_id],
                                                    );
                                                }
                                                temp_ids.push(cid);
                                                reach_id[wi] = cid;
                                            }
                                            bfs_q.push_back(w);
                                        }
                                    }
                                    unreachable!("contradictory literals must be mutually reachable in SCC");
                                };
                                let u_neg = prove_contra(x, xn);
                                let u_pos = prove_contra(xn, x);
                                let empty_id = self.alloc_clause_id();
                                if let Some(ref mut wr) = self.lrat {
                                    wr.add_clause(empty_id, &[], &[u_neg, u_pos]);
                                    if !temp_ids.is_empty() {
                                        wr.delete_clauses(&temp_ids);
                                    }
                                }
                                self.lrat_empty_emitted = true;
                            }
                            self.ok = false;
                            return 0;
                        }
                        // Skip if complementary SCC was already assigned.
                        if assigned_scc[scc_buf[0] as usize] {
                            continue;
                        }
                        // Pick representative: prefer frozen literal, else smallest literal.
                        let rep = scc_buf
                            .iter()
                            .copied()
                            .find(|&l| self.frozen[(l >> 1) as usize] != 0)
                            .unwrap_or(scc_buf[0]);
                        sub_lits.clear();
                        for &l in &scc_buf {
                            assigned_scc[l as usize] = true;
                            assigned_scc[(l ^ 1) as usize] = true;
                            if l == rep {
                                continue;
                            }
                            let lv = (l >> 1) as usize;
                            // Do not substitute away another frozen or XOR-matrix variable.
                            if self.frozen[lv] != 0 || self.in_xor[lv] {
                                continue;
                            }
                            local_rep[l as usize] = rep;
                            local_rep[(l ^ 1) as usize] = rep ^ 1;
                            self.rep_map[l as usize] = rep;
                            self.rep_map[(l ^ 1) as usize] = rep ^ 1;
                            self.eliminated[lv] = true;
                            self.has_eliminated = true;
                            self.recon_stack.push(ReconEntry::Equiv { lit: l, rep });
                            sub_lits.push(l);
                            merged_vars += 1;
                        }
                        if PROOF && !sub_lits.is_empty() {
                            // 1) Forward BFS from `rep` inside `scc_buf`: proves `(~rep | l)`.
                            in_scc_stamp = in_scc_stamp.wrapping_add(1);
                            if in_scc_stamp == 0 {
                                in_scc_mark.fill(0);
                                in_scc_stamp = 1;
                            }
                            for &l in &scc_buf {
                                in_scc_mark[l as usize] = in_scc_stamp;
                            }
                            bfs_stamp = bfs_stamp.wrapping_add(1);
                            if bfs_stamp == 0 {
                                bfs_vis.fill(0);
                                bfs_stamp = 1;
                            }
                            bfs_q.clear();
                            bfs_vis[rep as usize] = bfs_stamp;
                            bfs_q.push_back(rep);
                            while let Some(cur) = bfs_q.pop_front() {
                                let ci = cur as usize;
                                let len = self.bin_watches[ci].len();
                                for ei in 0..len {
                                    let w = self.bin_watches[ci][ei];
                                    let wi = w as usize;
                                    if in_scc_mark[wi] != in_scc_stamp || bfs_vis[wi] == bfs_stamp {
                                        continue;
                                    }
                                    bfs_vis[wi] = bfs_stamp;
                                    let e_id = self.bin_ids[ci][ei];
                                    if cur == rep {
                                        reach_id[wi] = e_id;
                                    } else {
                                        let cid = self.alloc_clause_id();
                                        let p_id = reach_id[ci];
                                        if let Some(ref mut wr) = self.lrat {
                                            wr.add_clause(cid, &[rep ^ 1, w], &[p_id, e_id]);
                                        }
                                        temp_ids.push(cid);
                                        reach_id[wi] = cid;
                                    }
                                    bfs_q.push_back(w);
                                }
                            }
                            for &l in &sub_lits {
                                debug_assert_eq!(bfs_vis[l as usize], bfs_stamp);
                                // Replacing `l^1` -> `rep^1` needs `(~rep | l)` to falsify `l^1` when `rep^1` is false.
                                equiv_hint[(l ^ 1) as usize] = reach_id[l as usize];
                                debug_assert_ne!(equiv_hint[(l ^ 1) as usize], 0);
                            }

                            // 2) Forward BFS from `rep ^ 1` in complement SCC: proves `(rep | l^1)` == `(~l | rep)`.
                            let rep_n = rep ^ 1;
                            in_scc_stamp = in_scc_stamp.wrapping_add(1);
                            if in_scc_stamp == 0 {
                                in_scc_mark.fill(0);
                                in_scc_stamp = 1;
                            }
                            for &l in &scc_buf {
                                in_scc_mark[(l ^ 1) as usize] = in_scc_stamp;
                            }
                            bfs_stamp = bfs_stamp.wrapping_add(1);
                            if bfs_stamp == 0 {
                                bfs_vis.fill(0);
                                bfs_stamp = 1;
                            }
                            bfs_q.clear();
                            bfs_vis[rep_n as usize] = bfs_stamp;
                            bfs_q.push_back(rep_n);
                            while let Some(cur) = bfs_q.pop_front() {
                                let ci = cur as usize;
                                let len = self.bin_watches[ci].len();
                                for ei in 0..len {
                                    let w = self.bin_watches[ci][ei];
                                    let wi = w as usize;
                                    if in_scc_mark[wi] != in_scc_stamp || bfs_vis[wi] == bfs_stamp {
                                        continue;
                                    }
                                    bfs_vis[wi] = bfs_stamp;
                                    let e_id = self.bin_ids[ci][ei];
                                    if cur == rep_n {
                                        reach_id[wi] = e_id;
                                    } else {
                                        let cid = self.alloc_clause_id();
                                        let p_id = reach_id[ci];
                                        if let Some(ref mut wr) = self.lrat {
                                            wr.add_clause(cid, &[rep, w], &[p_id, e_id]);
                                        }
                                        temp_ids.push(cid);
                                        reach_id[wi] = cid;
                                    }
                                    bfs_q.push_back(w);
                                }
                            }
                            for &l in &sub_lits {
                                let ln = l ^ 1;
                                debug_assert_eq!(bfs_vis[ln as usize], bfs_stamp);
                                // Replacing `l` -> `rep` needs `(~l | rep)` to falsify `l` when `rep` is false.
                                equiv_hint[l as usize] = reach_id[ln as usize];
                                debug_assert_ne!(equiv_hint[l as usize], 0);
                            }
                        }
                    }
                }
            }
        }

        if merged_vars == 0 {
            return 0;
        }

        self.scc_merged += merged_vars as u64;

        // Clear level-0 reasons before rewriting clauses.
        for &lit in &self.trail {
            self.vardata[(lit >> 1) as usize].reason = Reason::DECISION;
        }

        let mut del_ids: Vec<u64> = Vec::new();
        let mut hints: Vec<u64> = Vec::new();

        // Rewrite binary watches under `local_rep`.
        let mut new_bin: Vec<Vec<u32>> = vec![Vec::new(); n_lits];
        let mut new_bin_ids: Vec<Vec<u64>> = if PROOF { vec![Vec::new(); n_lits] } else { Vec::new() };
        let mut new_bin_cnt = 0usize;

        if PROOF {
            let old_bin = std::mem::take(&mut self.bin_watches);
            let old_bin_ids = std::mem::take(&mut self.bin_ids);

            // Pass 1: preserve unchanged active binaries (and any XOR-backing binaries) with original IDs.
            for p in 0..n_lits as u32 {
                let orig_a = p ^ 1;
                let bw = &old_bin[p as usize];
                let bi = &old_bin_ids[p as usize];
                for i in 0..bw.len() {
                    let other = bw[i];
                    if orig_a >= other {
                        continue;
                    }
                    let id = bi[i];
                    let protected =
                        !self.xor_backing_ids.is_empty() && self.xor_backing_ids.contains(&id);
                    let a = local_rep[orig_a as usize];
                    let b = local_rep[other as usize];
                    if protected
                        || (a == orig_a
                            && b == other
                            && self.values[a as usize] == 0
                            && self.values[b as usize] == 0)
                    {
                        let wa = &mut new_bin[(orig_a ^ 1) as usize];
                        if !wa.contains(&other) {
                            wa.push(other);
                            new_bin_ids[(orig_a ^ 1) as usize].push(id);
                            new_bin[(other ^ 1) as usize].push(orig_a);
                            new_bin_ids[(other ^ 1) as usize].push(id);
                            new_bin_cnt += 1;
                        }
                    }
                }
            }

            // Pass 2: rewrite modified / level-0-touched binaries with RUP proofs.
            for p in 0..n_lits as u32 {
                let orig_a = p ^ 1;
                let bw = &old_bin[p as usize];
                let bi = &old_bin_ids[p as usize];
                for i in 0..bw.len() {
                    let other = bw[i];
                    if orig_a >= other {
                        continue;
                    }
                    let id = bi[i];
                    let protected =
                        !self.xor_backing_ids.is_empty() && self.xor_backing_ids.contains(&id);
                    let a = local_rep[orig_a as usize];
                    let b = local_rep[other as usize];
                    if protected
                        || (a == orig_a
                            && b == other
                            && self.values[a as usize] == 0
                            && self.values[b as usize] == 0)
                    {
                        continue;
                    }
                    if a == (b ^ 1) {
                        if id != 0 {
                            del_ids.push(id);
                        }
                        continue;
                    }
                    let va = self.eval(a);
                    let vb = self.eval(b);
                    if va == 1 || vb == 1 {
                        if id != 0 {
                            del_ids.push(id);
                        }
                        continue;
                    }
                    hints.clear();
                    self.lrat_hint_set.clear();
                    let push_hint = |h: u64, set: &mut crate::sat_proof::LratHintSet, out: &mut Vec<u64>| {
                        if h != 0 && set.insert(h) {
                            out.push(h);
                        }
                    };
                    if a == b {
                        if va == -1 {
                            push_hint(self.unit_id[(a >> 1) as usize], &mut self.lrat_hint_set, &mut hints);
                            push_hint(equiv_hint[orig_a as usize], &mut self.lrat_hint_set, &mut hints);
                            push_hint(equiv_hint[other as usize], &mut self.lrat_hint_set, &mut hints);
                            push_hint(id, &mut self.lrat_hint_set, &mut hints);
                            let cid = self.alloc_clause_id();
                            if let Some(ref mut wr) = self.lrat {
                                wr.add_clause(cid, &[], &hints);
                            }
                            self.lrat_empty_emitted = true;
                            self.bin_watches = new_bin;
                            self.bin_ids = new_bin_ids;
                            self.bin_clause_count = new_bin_cnt;
                            self.ok = false;
                            return merged_vars;
                        }
                        push_hint(equiv_hint[orig_a as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[other as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(id, &mut self.lrat_hint_set, &mut hints);
                        let cid = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(cid, &[a], &hints);
                        }
                        self.enqueue(a, Reason::DECISION);
                        self.unit_id[(a >> 1) as usize] = cid;
                        if id != 0 {
                            del_ids.push(id);
                        }
                        continue;
                    }
                    if va == -1 && vb == -1 {
                        push_hint(self.unit_id[(a >> 1) as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(self.unit_id[(b >> 1) as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[orig_a as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[other as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(id, &mut self.lrat_hint_set, &mut hints);
                        let cid = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(cid, &[], &hints);
                        }
                        self.lrat_empty_emitted = true;
                        self.bin_watches = new_bin;
                        self.bin_ids = new_bin_ids;
                        self.bin_clause_count = new_bin_cnt;
                        self.ok = false;
                        return merged_vars;
                    }
                    if va == -1 {
                        push_hint(self.unit_id[(a >> 1) as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[orig_a as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[other as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(id, &mut self.lrat_hint_set, &mut hints);
                        let cid = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(cid, &[b], &hints);
                        }
                        self.enqueue(b, Reason::DECISION);
                        self.unit_id[(b >> 1) as usize] = cid;
                        if id != 0 {
                            del_ids.push(id);
                        }
                        continue;
                    }
                    if vb == -1 {
                        push_hint(self.unit_id[(b >> 1) as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[orig_a as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[other as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(id, &mut self.lrat_hint_set, &mut hints);
                        let cid = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(cid, &[a], &hints);
                        }
                        self.enqueue(a, Reason::DECISION);
                        self.unit_id[(a >> 1) as usize] = cid;
                        if id != 0 {
                            del_ids.push(id);
                        }
                        continue;
                    }
                    if !new_bin[(a ^ 1) as usize].contains(&b) {
                        push_hint(equiv_hint[orig_a as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(equiv_hint[other as usize], &mut self.lrat_hint_set, &mut hints);
                        push_hint(id, &mut self.lrat_hint_set, &mut hints);
                        let new_id = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(new_id, &[a, b], &hints);
                        }
                        new_bin[(a ^ 1) as usize].push(b);
                        new_bin_ids[(a ^ 1) as usize].push(new_id);
                        new_bin[(b ^ 1) as usize].push(a);
                        new_bin_ids[(b ^ 1) as usize].push(new_id);
                        new_bin_cnt += 1;
                    }
                    if id != 0 {
                        del_ids.push(id);
                    }
                }
            }
            self.bin_watches = new_bin;
            self.bin_ids = new_bin_ids;
            self.bin_clause_count = new_bin_cnt;
        } else {
            for p in 0..n_lits as u32 {
                let bw = std::mem::take(&mut self.bin_watches[p as usize]);
                let a = local_rep[(p ^ 1) as usize];
                for other in bw {
                    let b = local_rep[other as usize];
                    if a == b {
                        match self.eval(a) {
                            -1 => {
                                self.ok = false;
                                return merged_vars;
                            }
                            0 => self.enqueue(a, Reason::DECISION),
                            _ => {}
                        }
                        continue;
                    }
                    if a == (b ^ 1) {
                        continue; // tautology
                    }
                    let va = self.eval(a);
                    let vb = self.eval(b);
                    if va == 1 || vb == 1 {
                        continue;
                    }
                    if va == -1 && vb == -1 {
                        self.ok = false;
                        return merged_vars;
                    }
                    if va == -1 {
                        self.enqueue(b, Reason::DECISION);
                        continue;
                    }
                    if vb == -1 {
                        self.enqueue(a, Reason::DECISION);
                        continue;
                    }
                    let wa = &mut new_bin[(a ^ 1) as usize];
                    if !wa.contains(&b) {
                        wa.push(b);
                        new_bin[(b ^ 1) as usize].push(a);
                        new_bin_cnt += 1;
                    }
                }
            }
            self.bin_watches = new_bin;
            self.bin_clause_count = new_bin_cnt;
        }

        // Rewrite all long clauses in-place into a compacted arena.
        let mut new_arena = Vec::with_capacity(self.arena.len());
        let mut new_refs = Vec::with_capacity(self.clause_refs.len());
        for ws in &mut self.watches {
            ws.clear();
        }
        let mut tmp = Vec::with_capacity(64);
        let mut live_learnt = 0usize;

        for idx in 0..self.clause_refs.len() {
            let cref = self.clause_refs[idx];
            let base = cref as usize;
            let meta = self.arena[base + 1];
            let old_id = if PROOF { self.clause_id(cref) } else { 0 };
            if meta_is_deleted(meta) {
                if PROOF && old_id != 0 {
                    del_ids.push(old_id);
                }
                continue;
            }
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            if PROOF
                && !meta_is_learnt(meta)
                && !self.xor_backing_ids.is_empty()
                && self.xor_backing_ids.contains(&old_id)
            {
                let new_cref = new_arena.len() as u32;
                let new_meta = pack_meta(meta_lbd(meta), meta_used(meta), meta_flags(meta));
                new_arena.push(len as u32);
                new_arena.push(new_meta);
                let l0 = self.arena[start];
                let l1 = self.arena[start + 1];
                new_arena.extend_from_slice(&self.arena[start..start + len]);
                Self::push_clause_id_words(&mut new_arena, old_id);
                new_refs.push(new_cref);
                self.attach_clause(new_cref, l0, l1, len as u32);
                continue;
            }
            tmp.clear();
            let mut changed = false;
            let mut sat_orig = false;
            for k in 0..len {
                let orig_l = self.arena[start + k];
                let mapped = local_rep[orig_l as usize];
                if mapped != orig_l {
                    changed = true;
                }
                if self.eval(mapped) == 1 {
                    sat_orig = true;
                    break;
                }
                tmp.push(mapped);
            }
            if sat_orig {
                if PROOF && old_id != 0 {
                    del_ids.push(old_id);
                }
                continue;
            }
            tmp.sort_unstable();
            tmp.dedup();
            if tmp.windows(2).any(|w| w[0] == (w[1] ^ 1)) {
                if PROOF && old_id != 0 {
                    del_ids.push(old_id);
                }
                continue; // tautology
            }
            let mut w = 0usize;
            let mut sat = false;
            for r in 0..tmp.len() {
                let l = tmp[r];
                match self.eval(l) {
                    1 => {
                        sat = true;
                        break;
                    }
                    -1 => continue,
                    _ => {
                        tmp[w] = l;
                        w += 1;
                    }
                }
            }
            if sat {
                if PROOF && old_id != 0 {
                    del_ids.push(old_id);
                }
                continue;
            }
            tmp.truncate(w);
            if tmp.len() != len {
                changed = true;
            }

            if PROOF && !changed {
                let new_cref = new_arena.len() as u32;
                let new_meta = pack_meta(meta_lbd(meta), meta_used(meta), meta_flags(meta));
                new_arena.push(len as u32);
                new_arena.push(new_meta);
                let l0 = self.arena[start];
                let l1 = self.arena[start + 1];
                new_arena.extend_from_slice(&self.arena[start..start + len]);
                Self::push_clause_id_words(&mut new_arena, old_id);
                new_refs.push(new_cref);
                if meta_is_learnt(meta) {
                    live_learnt += 1;
                }
                self.attach_clause(new_cref, l0, l1, len as u32);
                continue;
            }

            if PROOF {
                hints.clear();
                self.lrat_hint_set.clear();
                for k in 0..len {
                    let mapped = local_rep[self.arena[start + k] as usize];
                    if self.eval(mapped) == -1 {
                        let uid = self.unit_id[(mapped >> 1) as usize];
                        if uid != 0 && self.lrat_hint_set.insert(uid) {
                            hints.push(uid);
                        }
                    }
                }
                for k in 0..len {
                    let orig_l = self.arena[start + k];
                    if local_rep[orig_l as usize] != orig_l {
                        let eh = equiv_hint[orig_l as usize];
                        if eh != 0 && self.lrat_hint_set.insert(eh) {
                            hints.push(eh);
                        }
                    }
                }
                if old_id != 0 && self.lrat_hint_set.insert(old_id) {
                    hints.push(old_id);
                }
            }

            match tmp.len() {
                0 => {
                    if PROOF {
                        let cid = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(cid, &[], &hints);
                        }
                        self.lrat_empty_emitted = true;
                    }
                    self.ok = false;
                    return merged_vars;
                }
                1 => {
                    let u = tmp[0];
                    if self.eval(u) == 0 {
                        let cid = if PROOF {
                            let cid = self.alloc_clause_id();
                            if let Some(ref mut wr) = self.lrat {
                                wr.add_clause(cid, &[u], &hints);
                            }
                            cid
                        } else {
                            0
                        };
                        self.enqueue(u, Reason::DECISION);
                        if PROOF {
                            self.unit_id[(u >> 1) as usize] = cid;
                        }
                    }
                    if PROOF && old_id != 0 {
                        del_ids.push(old_id);
                    }
                }
                2 => {
                    if PROOF {
                        if !self.bin_watches[(tmp[0] ^ 1) as usize].contains(&tmp[1]) {
                            let cid = self.alloc_clause_id();
                            if let Some(ref mut wr) = self.lrat {
                                wr.add_clause(cid, &tmp, &hints);
                            }
                            let _ = self.attach_binary_dedup_proof(tmp[0], tmp[1], cid);
                        }
                        if old_id != 0 {
                            del_ids.push(old_id);
                        }
                    } else {
                        self.attach_binary_dedup(tmp[0], tmp[1]);
                    }
                }
                _ => {
                    let eff_id = if PROOF {
                        let cid = self.alloc_clause_id();
                        if let Some(ref mut wr) = self.lrat {
                            wr.add_clause(cid, &tmp, &hints);
                        }
                        if old_id != 0 {
                            del_ids.push(old_id);
                        }
                        cid
                    } else {
                        0
                    };
                    let new_cref = new_arena.len() as u32;
                    let new_lbd = meta_lbd(meta).min(tmp.len() as u16);
                    let new_meta = pack_meta(new_lbd, meta_used(meta), meta_flags(meta));
                    new_arena.push(tmp.len() as u32);
                    new_arena.push(new_meta);
                    new_arena.extend_from_slice(&tmp);
                    if PROOF {
                        Self::push_clause_id_words(&mut new_arena, eff_id);
                    }
                    new_refs.push(new_cref);
                    if meta_is_learnt(meta) {
                        live_learnt += 1;
                    }
                    self.attach_clause(new_cref, tmp[0], tmp[1], tmp.len() as u32);
                }
            }
        }

        if PROOF {
            del_ids.extend_from_slice(&temp_ids);
            del_ids.sort_unstable();
            del_ids.dedup();
            del_ids.retain(|&x| x != 0);
            if !del_ids.is_empty() {
                if let Some(ref mut wr) = self.lrat {
                    wr.delete_clauses(&del_ids);
                }
            }
        }

        self.arena = new_arena;
        self.clause_refs = new_refs;
        self.learnt_live = live_learnt;
        merged_vars
    }

    // -------------------------------------------------------------------------
    // 2. Transitive Reduction on Binary Implication Graph (DAG after SCC)
    // -------------------------------------------------------------------------

    /// Remove redundant binary edges `u -> w` whenever a 2-hop path `u -> v -> w` exists
    /// in the cycle-free BIG (must run after Tarjan SCC).
    pub(crate) fn inproc_transitive_reduction(&mut self) -> usize {
        let n_lits = 2 * self.n_vars;
        let mut mark = vec![0u32; n_lits];
        let mut stamp = 0u32;
        let mut removed = 0usize;
        let mut work = 0usize;
        let budget = 200_000usize;
        let mut to_remove: Vec<u32> = Vec::with_capacity(16);

        for u in 0..n_lits as u32 {
            if work >= budget {
                break;
            }
            let ui = u as usize;
            if self.eliminated[ui >> 1]
                || self.values[ui] != 0
                || self.bin_watches[ui].len() < 2
            {
                continue;
            }

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                mark.fill(0);
                stamp = 1;
            }
            for &v in &self.bin_watches[ui] {
                mark[v as usize] = stamp;
            }

            to_remove.clear();
            let deg = self.bin_watches[ui].len();
            for i in 0..deg {
                let v = self.bin_watches[ui][i];
                let vi = v as usize;
                if v == u
                    || v == (u ^ 1)
                    || self.eliminated[vi >> 1]
                    || self.values[vi] != 0
                    || mark[vi] != stamp
                {
                    continue;
                }
                let bw_v = &self.bin_watches[vi];
                work += bw_v.len() + 1;
                for &w in bw_v {
                    if w != v && w != u && w != (u ^ 1) && mark[w as usize] == stamp {
                        // Mark `w` as transitively implied; clear mark so `w` is neither
                        // duplicated nor subsequently used as a witness to remove `v`.
                        // Excluding `u`/`u^1` from both `v` and `w` guarantees no removed edge
                        // `(u, w)` or contrapositive `(w^1, u^1)` can equal a witness edge.
                        mark[w as usize] = 0;
                        to_remove.push(w);
                    }
                }
            }

            for &w in &to_remove {
                // Remove directed edge `u -> w` AND contrapositive `w^1 -> u^1`.
                let wu = &mut self.bin_watches[ui];
                if let Some(pos) = wu.iter().position(|&x| x == w) {
                    wu.swap_remove(pos);
                    let wneg = &mut self.bin_watches[(w ^ 1) as usize];
                    if let Some(p2) = wneg.iter().position(|&x| x == (u ^ 1)) {
                        wneg.swap_remove(p2);
                    }
                    removed += 1;
                    self.bin_clause_count = self.bin_clause_count.saturating_sub(1);
                }
            }
        }

        self.trans_red_removed += removed as u64;
        removed
    }

    // -------------------------------------------------------------------------
    // 3. Failed-Literal Probing & Dominator Hyper-Binary Resolution (HBR)
    // -------------------------------------------------------------------------

    pub(crate) fn inproc_probe_hbr(&mut self) {
        self.run_probe_hbr_impl::<false>();
    }

    /// Compute LCA of `a` and `b` in the level-1 dominator tree.
    #[inline]
    fn probe_dom_lca(dom_parent: &[u32], dom_depth: &[u32], mut a: u32, mut b: u32) -> u32 {
        while dom_depth[(a >> 1) as usize] > dom_depth[(b >> 1) as usize] {
            a = dom_parent[(a >> 1) as usize];
        }
        while dom_depth[(b >> 1) as usize] > dom_depth[(a >> 1) as usize] {
            b = dom_parent[(b >> 1) as usize];
        }
        while a != b {
            a = dom_parent[(a >> 1) as usize];
            b = dom_parent[(b >> 1) as usize];
        }
        a
    }

    /// Build a strictly ordered LRAT RUP hint chain proving `(stop_lit => goal)` at level 1.
    /// When `final_cid` is `Some(cid)`, `seed_false_lits` are the falsified literals of `cid`
    /// and `cid` is appended at the end of the chain.
    #[allow(clippy::too_many_arguments)]
    fn build_probe_rup_chain(
        &self,
        stop_lit: u32,
        seed_false_lits: &[u32],
        final_cid: u64,
        trail_pos: &[usize],
        cone_mark: &mut [u32],
        cone_stamp: &mut u32,
        lvl0_ids: &mut Vec<u64>,
        cone_pos: &mut Vec<usize>,
        out_hints: &mut Vec<u64>,
    ) {
        *cone_stamp = cone_stamp.wrapping_add(1);
        if *cone_stamp == 0 {
            cone_mark.fill(0);
            *cone_stamp = 1;
        }
        let st = *cone_stamp;
        lvl0_ids.clear();
        cone_pos.clear();
        out_hints.clear();

        for &fl in seed_false_lits {
            let fv = (fl >> 1) as usize;
            let lv = self.vardata[fv].level;
            if lv == 0 {
                let uid = self.unit_id[fv];
                if uid != 0 && !lvl0_ids.contains(&uid) {
                    lvl0_ids.push(uid);
                }
            } else {
                let t_lit = fl ^ 1;
                if t_lit != stop_lit && cone_mark[fv] != st {
                    cone_mark[fv] = st;
                    cone_pos.push(trail_pos[fv]);
                }
            }
        }

        let mut qi = 0usize;
        while qi < cone_pos.len() {
            let pos = cone_pos[qi];
            qi += 1;
            let lit = self.trail[pos];
            if lit == stop_lit {
                continue;
            }
            let v = (lit >> 1) as usize;
            let r = self.vardata[v].reason;
            if r.is_binary() {
                let other = r.payload();
                let ov = (other >> 1) as usize;
                if self.vardata[ov].level == 0 {
                    let uid = self.unit_id[ov];
                    if uid != 0 && !lvl0_ids.contains(&uid) {
                        lvl0_ids.push(uid);
                    }
                } else {
                    let t_other = other ^ 1;
                    if t_other != stop_lit && cone_mark[ov] != st {
                        cone_mark[ov] = st;
                        cone_pos.push(trail_pos[ov]);
                    }
                }
            } else if r.is_clause() {
                let cref = r.payload();
                let base = cref as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 1..len {
                    let fl = self.arena[start + k];
                    let fv = (fl >> 1) as usize;
                    if self.vardata[fv].level == 0 {
                        let uid = self.unit_id[fv];
                        if uid != 0 && !lvl0_ids.contains(&uid) {
                            lvl0_ids.push(uid);
                        }
                    } else {
                        let t_fl = fl ^ 1;
                        if t_fl != stop_lit && cone_mark[fv] != st {
                            cone_mark[fv] = st;
                            cone_pos.push(trail_pos[fv]);
                        }
                    }
                }
            }
        }

        out_hints.extend_from_slice(lvl0_ids);
        cone_pos.sort_unstable();
        for &pos in cone_pos.iter() {
            let lit = self.trail[pos];
            let v = (lit >> 1) as usize;
            let r = self.vardata[v].reason;
            let cid = if r.is_binary() {
                let bid = self.bin_reason_id[v];
                if bid != 0 {
                    bid
                } else {
                    self.find_binary_id(r.payload(), lit)
                }
            } else if r.is_clause() {
                self.clause_id(r.payload())
            } else {
                continue;
            };
            out_hints.push(cid);
        }
        out_hints.push(final_cid);
    }

    /// Failed-literal probing with dominator Hyper-Binary Resolution (HBR) and
    /// double-lookahead backbone unit discovery.
    ///
    /// When `PROOF == true`, every failed-literal unit, HBR binary clause, and
    /// double-lookahead unit emits a verified LRAT RUP hint chain.
    pub(crate) fn run_probe_hbr_impl<const PROOF: bool>(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok {
            return;
        }
        let pre_len0 = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_len0, Some(&cfl));
            }
            self.ok = false;
            return;
        }
        if PROOF && self.trail.len() > pre_len0 {
            self.log_level0_props_and_conflict(pre_len0, None);
        }

        if !self.profile_computed {
            self.compute_formula_profile();
        }
        // Adaptive probing mode:
        // - Always use full BIG-root + dominator HBR in PROOF and level-0 modes.
        // - During search (`!PROOF && conflicts > 0`), use BIG-root + dominator HBR while
        //   BIG roots exist and probing is early or yielding units; decay automatically to
        //   lightweight VSIDS-only root-anchored HBR once 2 rounds yield zero units.
        let use_dom_hbr = PROOF
            || self.conflicts == 0
            || (self.profile_big_roots > 0
                && (self.inproc_rounds < 2
                    || self.last_probe_units > 0
                    || (self.conflicts < 10_000 && self.zero_probe_rounds < 2)));
        // Self-adapting selector-biased probing: on ternary-rich CNFs (e.g. conditional
        // equivalence encodings `sel => (a != b)` alongside 3-XOR hubs), mix a bounded
        // slice of high-ternary-degree active variables into the probe candidate set.
        // Uses the exact same LRAT proof chain path when `PROOF == true`.
        let use_sel_probe = self.profile_ternary_ratio >= 0.15
            && (self.conflicts == 0
                || (self.conflicts >= 20_000
                    && (self.inproc_rounds < 8
                        || self.last_probe_units > 0
                        || self.zero_probe_rounds < 2)));
        let sel_cands = if use_sel_probe {
            self.selector_probe_candidates(16, 16)
        } else {
            Vec::new()
        };
        let units_before = self.probe_units;

        let mut cands: Vec<u32> = Vec::with_capacity(if use_dom_hbr { 160 } else { 128 });
        if use_dom_hbr {
            let mut root_cands: Vec<(usize, u32)> = Vec::new();
            let mut act_cands: Vec<u32> = Vec::new();
            for v in 0..self.n_vars as u32 {
                let vi = v as usize;
                if self.eliminated[vi] || self.values[vi << 1] != 0 {
                    continue;
                }
                let out_p = self.bin_watches[vi << 1].len();
                let out_n = self.bin_watches[(vi << 1) | 1].len();
                let tot = out_p + out_n;
                if tot == 0 {
                    continue;
                }
                let is_root = (out_p > 0 && out_n == 0) || (out_n > 0 && out_p == 0);
                let score = (if is_root { 1usize << 20 } else { 0 }) + out_p.max(out_n) * 2 + tot;
                root_cands.push((score, v));
                if self.conflicts > 0 {
                    act_cands.push(v);
                }
            }
            if root_cands.is_empty() && sel_cands.is_empty() {
                return;
            }
            root_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let max_cands = 160usize;
            let mut picked = vec![false; self.n_vars];
            for &v in &sel_cands {
                if cands.len() >= max_cands {
                    break;
                }
                if !picked[v as usize] {
                    picked[v as usize] = true;
                    cands.push(v);
                }
            }
            if self.conflicts > 0 {
                let act_cap = if sel_cands.is_empty() { 128usize } else { 96usize };
                act_cands.sort_unstable_by(|&a, &b| {
                    self.heap.activity[b as usize].total_cmp(&self.heap.activity[a as usize])
                });
                let mut added_act = 0usize;
                for &v in &act_cands {
                    if added_act >= act_cap || cands.len() >= max_cands {
                        break;
                    }
                    if !picked[v as usize] {
                        picked[v as usize] = true;
                        cands.push(v);
                        added_act += 1;
                    }
                }
            }
            for &(_, v) in &root_cands {
                if cands.len() >= max_cands {
                    break;
                }
                if !picked[v as usize] {
                    picked[v as usize] = true;
                    cands.push(v);
                }
            }
        } else {
            let max_cands = 128usize;
            if sel_cands.is_empty() {
                for v in 0..self.n_vars as u32 {
                    let vi = v as usize;
                    if !self.eliminated[vi]
                        && self.values[vi << 1] == 0
                        && (!self.bin_watches[vi << 1].is_empty()
                            || !self.bin_watches[(vi << 1) | 1].is_empty())
                    {
                        cands.push(v);
                    }
                }
                if cands.is_empty() {
                    return;
                }
                cands.sort_unstable_by(|&a, &b| {
                    self.heap.activity[b as usize].total_cmp(&self.heap.activity[a as usize])
                });
                cands.truncate(max_cands);
            } else {
                let mut picked = vec![false; self.n_vars];
                for &v in &sel_cands {
                    if cands.len() >= max_cands {
                        break;
                    }
                    if !picked[v as usize] {
                        picked[v as usize] = true;
                        cands.push(v);
                    }
                }
                let mut act_cands: Vec<u32> = Vec::new();
                for v in 0..self.n_vars as u32 {
                    let vi = v as usize;
                    if !self.eliminated[vi]
                        && !picked[vi]
                        && self.values[vi << 1] == 0
                        && (!self.bin_watches[vi << 1].is_empty()
                            || !self.bin_watches[(vi << 1) | 1].is_empty())
                    {
                        act_cands.push(v);
                    }
                }
                act_cands.sort_unstable_by(|&a, &b| {
                    self.heap.activity[b as usize].total_cmp(&self.heap.activity[a as usize])
                });
                for &v in &act_cands {
                    if cands.len() >= max_cands {
                        break;
                    }
                    cands.push(v);
                }
            }
        }

        let prop_budget = if self.conflicts == 0 {
            25_000
        } else {
            (self.propagations / 16).clamp(20_000, 80_000)
        };
        let start_props = self.propagations;
        let max_hbr = if self.conflicts == 0 { 64usize } else { 64usize };
        let mut hbr_added = 0usize;

        let mut probe_stamp = std::mem::take(&mut self.probe_stamp);
        probe_stamp.resize(2 * self.n_vars, 0);
        let mut cur_stamp = self.probe_stamp_cur;
        let mut dom_parent = std::mem::take(&mut self.probe_dom_parent);
        dom_parent.resize(self.n_vars, 0);
        let mut dom_depth = std::mem::take(&mut self.probe_dom_depth);
        dom_depth.resize(self.n_vars, 0);
        let mut trail_pos = std::mem::take(&mut self.probe_trail_pos);
        trail_pos.resize(self.n_vars, 0);
        let mut cone_mark = std::mem::take(&mut self.probe_cone_mark);
        cone_mark.resize(self.n_vars, 0);
        let mut cone_stamp = self.probe_cone_stamp;
        let mut lvl0_ids: Vec<u64> = Vec::with_capacity(16);
        let mut cone_pos: Vec<usize> = Vec::with_capacity(64);
        let mut hint_buf: Vec<u64> = Vec::with_capacity(64);
        let mut seed_buf: Vec<u32> = Vec::with_capacity(32);

        let mut common_units: Vec<u32> = Vec::with_capacity(16);
        // `(neg_dom, implied_lit, optional_lrat_hints)`
        let mut hbr_items: Vec<(u32, u32, Vec<u64>)> = Vec::with_capacity(64);
        // `(unit_lit, hints_from_neg_probe)` for double-lookahead under PROOF == true.
        let mut common_neg_hints: Vec<(u32, Vec<u64>)> = Vec::new();

        'probe: {
        for v in cands {
            if !self.ok || self.propagations - start_props >= prop_budget {
                break;
            }
            if self.values[(v as usize) << 1] != 0 || self.eliminated[v as usize] {
                continue;
            }

            let pos_lit = v << 1;
            let neg_lit = pos_lit | 1;

            // --- Probe 1: assume `pos_lit` at level 1 ---
            let t0 = self.trail.len();
            self.trail_lim.push(t0);
            self.enqueue(pos_lit, Reason::DECISION);
            let confl_pos = self.propagate_inner::<false, PROOF>(u32::MAX);

            let mut failed_hints: Vec<u64> = Vec::new();
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                probe_stamp.fill(0);
                cur_stamp = 1;
            }
            hbr_items.clear();

            if let Some(ref cfl) = confl_pos {
                if PROOF {
                    for idx in t0..self.trail.len() {
                        trail_pos[(self.trail[idx] >> 1) as usize] = idx;
                    }
                    seed_buf.clear();
                    let final_cid = match *cfl {
                        Conflict::Binary(a, b) => {
                            seed_buf.push(a);
                            seed_buf.push(b);
                            if self.bin_conflict_id != 0 {
                                self.bin_conflict_id
                            } else {
                                self.find_binary_id(a, b)
                            }
                        }
                        Conflict::Clause(cref) => {
                            let base = cref as usize;
                            let len = self.arena[base] as usize;
                            let start = base + CLAUSE_HDR_WORDS;
                            seed_buf.extend_from_slice(&self.arena[start..start + len]);
                            self.clause_id(cref)
                        }
                        Conflict::Xor(_, _) => unreachable!("XOR disabled when PROOF == true"),
                    };
                    self.build_probe_rup_chain(
                        pos_lit,
                        &seed_buf,
                        final_cid,
                        &trail_pos,
                        &mut cone_mark,
                        &mut cone_stamp,
                        &mut lvl0_ids,
                        &mut cone_pos,
                        &mut hint_buf,
                    );
                    failed_hints = hint_buf.clone();
                }
            } else {
                // Build dominator tree on the level-1 trail and discover hyper-binary resolvents.
                dom_parent[v as usize] = pos_lit;
                dom_depth[v as usize] = 0;
                trail_pos[v as usize] = t0;
                let t_end = self.trail.len();
                for idx in (t0 + 1)..t_end {
                    let q = self.trail[idx];
                    let qv = (q >> 1) as usize;
                    trail_pos[qv] = idx;
                    probe_stamp[q as usize] = cur_stamp;
                    let r = self.vardata[qv].reason;
                    if r.is_binary() {
                        let parent = r.payload() ^ 1;
                        let pv = (parent >> 1) as usize;
                        if self.vardata[pv].level == 1 {
                            dom_parent[qv] = parent;
                            dom_depth[qv] = dom_depth[pv] + 1;
                        } else {
                            dom_parent[qv] = pos_lit;
                            dom_depth[qv] = 1;
                        }
                    } else if r.is_clause() {
                        let cref = r.payload();
                        let base = cref as usize;
                        let len = self.arena[base] as usize;
                        if use_dom_hbr {
                            let start = base + CLAUSE_HDR_WORDS;
                            let mut dom = u32::MAX;
                            for k in 1..len {
                                let fl = self.arena[start + k];
                                let fv = (fl >> 1) as usize;
                                if self.vardata[fv].level == 1 {
                                    let ant = fl ^ 1;
                                    dom = if dom == u32::MAX {
                                        ant
                                    } else {
                                        Self::probe_dom_lca(&dom_parent, &dom_depth, dom, ant)
                                    };
                                }
                            }
                            if dom == u32::MAX {
                                dom = pos_lit;
                            }
                            dom_parent[qv] = dom;
                            dom_depth[qv] = dom_depth[(dom >> 1) as usize] + 1;

                            if hbr_added + hbr_items.len() < max_hbr
                                && len >= 3
                                && !self.has_binary(dom ^ 1, q)
                            {
                                let hints = if PROOF {
                                    seed_buf.clear();
                                    seed_buf.extend_from_slice(&self.arena[start + 1..start + len]);
                                    let cid = self.clause_id(cref);
                                    self.build_probe_rup_chain(
                                        dom,
                                        &seed_buf,
                                        cid,
                                        &trail_pos,
                                        &mut cone_mark,
                                        &mut cone_stamp,
                                        &mut lvl0_ids,
                                        &mut cone_pos,
                                        &mut hint_buf,
                                    );
                                    hint_buf.clone()
                                } else {
                                    Vec::new()
                                };
                                hbr_items.push((dom ^ 1, q, hints));
                            }
                        } else if hbr_added + hbr_items.len() < max_hbr && len >= 3 {
                            hbr_items.push((pos_lit ^ 1, q, Vec::new()));
                        }
                    } else {
                        // XOR or other non-clause reason: conservatively root at `pos_lit`.
                        dom_parent[qv] = pos_lit;
                        dom_depth[qv] = 1;
                    }
                }
            }
            self.backtrack_no_phase(0);

            if confl_pos.is_some() {
                self.probe_units += 1;
                if self.eval(neg_lit) == 0 {
                    let pre = self.trail.len();
                    self.enqueue(neg_lit, Reason::DECISION);
                    if PROOF {
                        let uid = self.alloc_clause_id();
                        if let Some(ref mut w) = self.lrat {
                            w.add_clause(uid, &[neg_lit], &failed_hints);
                        }
                        self.unit_id[v as usize] = uid;
                    }
                    if let Some(cfl0) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                        if PROOF {
                            self.log_level0_props_and_conflict(pre, Some(&cfl0));
                        }
                        self.ok = false;
                        break 'probe;
                    }
                    if PROOF && self.trail.len() > pre {
                        self.log_level0_props_and_conflict(pre, None);
                    }
                }
                continue;
            }

            for (a, b, hints) in hbr_items.drain(..) {
                if hbr_added >= max_hbr {
                    break;
                }
                if self.eval(a) != 0 || self.eval(b) != 0 || self.has_binary(a, b) {
                    continue;
                }
                if PROOF {
                    let bid = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause(bid, &[a, b], &hints);
                    }
                    self.attach_binary_dedup_proof(a, b, bid);
                } else {
                    self.attach_binary_dedup(a, b);
                }
                hbr_added += 1;
                self.probe_hbr += 1;
            }

            if self.values[(v as usize) << 1] != 0 {
                continue;
            }

            // --- Probe 2: assume `neg_lit` and intersect consequences for backbone units ---
            let t1 = self.trail.len();
            self.trail_lim.push(t1);
            self.enqueue(neg_lit, Reason::DECISION);
            let confl_neg = self.propagate_inner::<false, PROOF>(u32::MAX);

            common_units.clear();
            common_neg_hints.clear();
            hbr_items.clear();
            failed_hints.clear();

            if let Some(ref cfl) = confl_neg {
                if PROOF {
                    for idx in t1..self.trail.len() {
                        trail_pos[(self.trail[idx] >> 1) as usize] = idx;
                    }
                    seed_buf.clear();
                    let final_cid = match *cfl {
                        Conflict::Binary(a, b) => {
                            seed_buf.push(a);
                            seed_buf.push(b);
                            if self.bin_conflict_id != 0 {
                                self.bin_conflict_id
                            } else {
                                self.find_binary_id(a, b)
                            }
                        }
                        Conflict::Clause(cref) => {
                            let base = cref as usize;
                            let len = self.arena[base] as usize;
                            let start = base + CLAUSE_HDR_WORDS;
                            seed_buf.extend_from_slice(&self.arena[start..start + len]);
                            self.clause_id(cref)
                        }
                        Conflict::Xor(_, _) => unreachable!("XOR disabled when PROOF == true"),
                    };
                    self.build_probe_rup_chain(
                        neg_lit,
                        &seed_buf,
                        final_cid,
                        &trail_pos,
                        &mut cone_mark,
                        &mut cone_stamp,
                        &mut lvl0_ids,
                        &mut cone_pos,
                        &mut hint_buf,
                    );
                    failed_hints = hint_buf.clone();
                }
            } else {
                dom_parent[v as usize] = neg_lit;
                dom_depth[v as usize] = 0;
                trail_pos[v as usize] = t1;
                let t_end = self.trail.len();
                for idx in (t1 + 1)..t_end {
                    let q = self.trail[idx];
                    let qv = (q >> 1) as usize;
                    trail_pos[qv] = idx;
                    let r = self.vardata[qv].reason;
                    if r.is_binary() {
                        let parent = r.payload() ^ 1;
                        let pv = (parent >> 1) as usize;
                        if self.vardata[pv].level == 1 {
                            dom_parent[qv] = parent;
                            dom_depth[qv] = dom_depth[pv] + 1;
                        } else {
                            dom_parent[qv] = neg_lit;
                            dom_depth[qv] = 1;
                        }
                    } else if r.is_clause() {
                        let cref = r.payload();
                        let base = cref as usize;
                        let len = self.arena[base] as usize;
                        if use_dom_hbr {
                            let start = base + CLAUSE_HDR_WORDS;
                            let mut dom = u32::MAX;
                            for k in 1..len {
                                let fl = self.arena[start + k];
                                let fv = (fl >> 1) as usize;
                                if self.vardata[fv].level == 1 {
                                    let ant = fl ^ 1;
                                    dom = if dom == u32::MAX {
                                        ant
                                    } else {
                                        Self::probe_dom_lca(&dom_parent, &dom_depth, dom, ant)
                                    };
                                }
                            }
                            if dom == u32::MAX {
                                dom = neg_lit;
                            }
                            dom_parent[qv] = dom;
                            dom_depth[qv] = dom_depth[(dom >> 1) as usize] + 1;

                            if hbr_added + hbr_items.len() < max_hbr
                                && len >= 3
                                && !self.has_binary(dom ^ 1, q)
                            {
                                let hints = if PROOF {
                                    seed_buf.clear();
                                    seed_buf.extend_from_slice(&self.arena[start + 1..start + len]);
                                    let cid = self.clause_id(cref);
                                    self.build_probe_rup_chain(
                                        dom,
                                        &seed_buf,
                                        cid,
                                        &trail_pos,
                                        &mut cone_mark,
                                        &mut cone_stamp,
                                        &mut lvl0_ids,
                                        &mut cone_pos,
                                        &mut hint_buf,
                                    );
                                    hint_buf.clone()
                                } else {
                                    Vec::new()
                                };
                                hbr_items.push((dom ^ 1, q, hints));
                            }
                        } else if hbr_added + hbr_items.len() < max_hbr && len >= 3 {
                            hbr_items.push((neg_lit ^ 1, q, Vec::new()));
                        }
                    } else {
                        dom_parent[qv] = neg_lit;
                        dom_depth[qv] = 1;
                    }

                    if probe_stamp[q as usize] == cur_stamp {
                        common_units.push(q);
                        if PROOF {
                            let final_cid = if r.is_binary() {
                                seed_buf.clear();
                                seed_buf.push(r.payload());
                                let bid = self.bin_reason_id[qv];
                                if bid != 0 {
                                    bid
                                } else {
                                    self.find_binary_id(r.payload(), q)
                                }
                            } else {
                                let cref = r.payload();
                                let base = cref as usize;
                                let len = self.arena[base] as usize;
                                let start = base + CLAUSE_HDR_WORDS;
                                seed_buf.clear();
                                seed_buf.extend_from_slice(&self.arena[start + 1..start + len]);
                                self.clause_id(cref)
                            };
                            self.build_probe_rup_chain(
                                neg_lit,
                                &seed_buf,
                                final_cid,
                                &trail_pos,
                                &mut cone_mark,
                                &mut cone_stamp,
                                &mut lvl0_ids,
                                &mut cone_pos,
                                &mut hint_buf,
                            );
                            common_neg_hints.push((q, hint_buf.clone()));
                        }
                    }
                }
            }
            self.backtrack_no_phase(0);

            if confl_neg.is_some() {
                self.probe_units += 1;
                if self.eval(pos_lit) == 0 {
                    let pre = self.trail.len();
                    self.enqueue(pos_lit, Reason::DECISION);
                    if PROOF {
                        let uid = self.alloc_clause_id();
                        if let Some(ref mut w) = self.lrat {
                            w.add_clause(uid, &[pos_lit], &failed_hints);
                        }
                        self.unit_id[v as usize] = uid;
                    }
                    if let Some(cfl0) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                        if PROOF {
                            self.log_level0_props_and_conflict(pre, Some(&cfl0));
                        }
                        self.ok = false;
                        break 'probe;
                    }
                    if PROOF && self.trail.len() > pre {
                        self.log_level0_props_and_conflict(pre, None);
                    }
                }
                continue;
            }

            for (a, b, hints) in hbr_items.drain(..) {
                if hbr_added >= max_hbr {
                    break;
                }
                if self.eval(a) != 0 || self.eval(b) != 0 || self.has_binary(a, b) {
                    continue;
                }
                if PROOF {
                    let bid = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause(bid, &[a, b], &hints);
                    }
                    self.attach_binary_dedup_proof(a, b, bid);
                } else {
                    self.attach_binary_dedup(a, b);
                }
                hbr_added += 1;
                self.probe_hbr += 1;
            }

            if !common_units.is_empty() {
                if PROOF {
                    // Re-probe `pos_lit` once (only when a double-lookahead unit actually exists)
                    // to certify `(~pos_lit v u)` and combine with `hints_neg` to derive unit `u`.
                    let mut pos_proofs: Vec<(u32, Vec<u64>)> = Vec::with_capacity(common_units.len());
                    let tp = self.trail.len();
                    self.trail_lim.push(tp);
                    self.enqueue(pos_lit, Reason::DECISION);
                    let re_cfl = self.propagate_inner::<false, PROOF>(u32::MAX);
                    if let Some(ref cfl) = re_cfl {
                        for idx in tp..self.trail.len() {
                            trail_pos[(self.trail[idx] >> 1) as usize] = idx;
                        }
                        seed_buf.clear();
                        let final_cid = match *cfl {
                            Conflict::Binary(a, b) => {
                                seed_buf.push(a);
                                seed_buf.push(b);
                                self.find_binary_id(a, b)
                            }
                            Conflict::Clause(cref) => {
                                let base = cref as usize;
                                let len = self.arena[base] as usize;
                                let start = base + CLAUSE_HDR_WORDS;
                                seed_buf.extend_from_slice(&self.arena[start..start + len]);
                                self.clause_id(cref)
                            }
                            Conflict::Xor(_, _) => unreachable!("XOR disabled when PROOF == true"),
                        };
                        self.build_probe_rup_chain(
                            pos_lit,
                            &seed_buf,
                            final_cid,
                            &trail_pos,
                            &mut cone_mark,
                            &mut cone_stamp,
                            &mut lvl0_ids,
                            &mut cone_pos,
                            &mut hint_buf,
                        );
                        self.backtrack_no_phase(0);
                        self.probe_units += 1;
                        if self.eval(neg_lit) == 0 {
                            let pre = self.trail.len();
                            self.enqueue(neg_lit, Reason::DECISION);
                            let uid = self.alloc_clause_id();
                            if let Some(ref mut w) = self.lrat {
                                w.add_clause(uid, &[neg_lit], &hint_buf);
                            }
                            self.unit_id[v as usize] = uid;
                            if let Some(cfl0) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                                self.log_level0_props_and_conflict(pre, Some(&cfl0));
                                self.ok = false;
                                return;
                            }
                            if self.trail.len() > pre {
                                self.log_level0_props_and_conflict(pre, None);
                            }
                        }
                        continue;
                    }
                    for idx in tp..self.trail.len() {
                        trail_pos[(self.trail[idx] >> 1) as usize] = idx;
                    }
                    for &u in &common_units {
                        if self.eval(u) == 1 {
                            let uv = (u >> 1) as usize;
                            let r = self.vardata[uv].reason;
                            let final_cid = if r.is_binary() {
                                seed_buf.clear();
                                seed_buf.push(r.payload());
                                self.find_binary_id(r.payload(), u)
                            } else if r.is_clause() {
                                let cref = r.payload();
                                let base = cref as usize;
                                let len = self.arena[base] as usize;
                                let start = base + CLAUSE_HDR_WORDS;
                                seed_buf.clear();
                                seed_buf.extend_from_slice(&self.arena[start + 1..start + len]);
                                self.clause_id(cref)
                            } else {
                                continue;
                            };
                            self.build_probe_rup_chain(
                                pos_lit,
                                &seed_buf,
                                final_cid,
                                &trail_pos,
                                &mut cone_mark,
                                &mut cone_stamp,
                                &mut lvl0_ids,
                                &mut cone_pos,
                                &mut hint_buf,
                            );
                            pos_proofs.push((u, hint_buf.clone()));
                        }
                    }
                    self.backtrack_no_phase(0);

                    for (u, neg_hints) in common_neg_hints.drain(..) {
                        match self.eval(u) {
                            -1 => {
                                // Emit contradiction proof using pos_proofs; never set UNSAT without LRAT empty clause.
                                let Some((_, pos_h)) = pos_proofs.iter().find(|&&(q, _)| q == u)
                                else {
                                    continue;
                                };
                                let id_pu = if !self.has_binary(neg_lit, u) {
                                    let bid = self.alloc_clause_id();
                                    if let Some(ref mut w) = self.lrat {
                                        w.add_clause(bid, &[neg_lit, u], pos_h);
                                    }
                                    self.attach_binary_dedup_proof(neg_lit, u, bid);
                                    bid
                                } else {
                                    self.find_binary_id(neg_lit, u)
                                };
                                let u_id = self.unit_id[(u >> 1) as usize];
                                let mut uh = Vec::with_capacity(neg_hints.len() + 2);
                                uh.push(u_id);
                                uh.push(id_pu);
                                uh.extend_from_slice(&neg_hints);
                                let eid = self.alloc_clause_id();
                                if let Some(ref mut w) = self.lrat {
                                    w.add_clause(eid, &[], &uh);
                                }
                                self.lrat_empty_emitted = true;
                                self.ok = false;
                                break 'probe;
                            }
                            0 => {
                                let Some((_, pos_h)) = pos_proofs.iter().find(|&&(q, _)| q == u)
                                else {
                                    continue;
                                };
                                let id_pu = if !self.has_binary(neg_lit, u) {
                                    let bid = self.alloc_clause_id();
                                    if let Some(ref mut w) = self.lrat {
                                        w.add_clause(bid, &[neg_lit, u], pos_h);
                                    }
                                    self.attach_binary_dedup_proof(neg_lit, u, bid);
                                    bid
                                } else {
                                    self.find_binary_id(neg_lit, u)
                                };
                                let mut uh = Vec::with_capacity(neg_hints.len() + 1);
                                uh.push(id_pu);
                                uh.extend_from_slice(&neg_hints);
                                let uid = self.alloc_clause_id();
                                if let Some(ref mut w) = self.lrat {
                                    w.add_clause(uid, &[u], &uh);
                                }
                                let pre = self.trail.len();
                                self.probe_units += 1;
                                self.enqueue(u, Reason::DECISION);
                                self.unit_id[(u >> 1) as usize] = uid;
                                if let Some(cfl0) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                                    self.log_level0_props_and_conflict(pre, Some(&cfl0));
                                    self.ok = false;
                                    break 'probe;
                                }
                                if self.trail.len() > pre {
                                    self.log_level0_props_and_conflict(pre, None);
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    for &u in &common_units {
                        match self.eval(u) {
                            -1 => {
                                self.ok = false;
                                break 'probe;
                            }
                            0 => {
                                self.probe_units += 1;
                                self.enqueue(u, Reason::DECISION);
                                if self.propagate().is_some() {
                                    self.ok = false;
                                    break 'probe;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        } // 'probe
        self.probe_stamp = probe_stamp;
        self.probe_stamp_cur = cur_stamp;
        self.probe_dom_parent = dom_parent;
        self.probe_dom_depth = dom_depth;
        self.probe_trail_pos = trail_pos;
        self.probe_cone_mark = cone_mark;
        self.probe_cone_stamp = cone_stamp;
        if !self.ok {
            return;
        }
        if !PROOF {
            let gained = self.probe_units.saturating_sub(units_before);
            self.last_probe_units = gained;
            if gained > 0 {
                self.zero_probe_rounds = 0;
            } else {
                self.zero_probe_rounds = self.zero_probe_rounds.saturating_add(1);
            }
        }
    }

    /// Backtrack cleanly to `target_level` without perturbing `saved_phase`.
    pub(crate) fn backtrack_no_phase(&mut self, target_level: u32) {
        if self.decision_level() <= target_level {
            return;
        }
        let limit = self.trail_lim[target_level as usize];
        if self.has_xor_matrices && self.xor_sync_cursor > limit {
            self.xor_unassign_from(limit);
        }
        let stable = self.stable;
        for &lit in self.trail[limit..].iter().rev() {
            let v = (lit >> 1) as usize;
            self.values[v << 1] = 0;
            self.values[(v << 1) | 1] = 0;
            self.vmtf.on_unassign(v);
            if stable {
                self.heap.insert(v as u32);
            }
        }
        self.trail.truncate(limit);
        self.trail_lim.truncate(target_level as usize);
        debug_assert!(
            self.qhead >= limit
                && self.qhead_bin >= limit
                && (!self.has_xor_matrices || self.qhead_xor >= limit)
        );
        self.qhead = self.qhead.min(limit);
        self.qhead_bin = self.qhead_bin.min(limit);
        self.qhead_xor = self.qhead_xor.min(limit);
    }

    // -------------------------------------------------------------------------
    // 4. Tiered Vivification (Learnt @ >= 2000, Irredundant @ >= 8000)
    // -------------------------------------------------------------------------

    fn trace_decisions(
        &mut self,
        seeds: &[u32],
        extra_lit: Option<u32>,
        stack: &mut Vec<usize>,
        cols: &mut Vec<usize>,
        out: &mut Vec<u32>,
    ) {
        self.seen_list.clear();
        stack.clear();
        for &lit in seeds {
            let v = (lit >> 1) as usize;
            if self.vardata[v].level > 0 && self.seen[v] == 0 {
                self.seen[v] = 1;
                self.seen_list.push(v);
                stack.push(v);
            }
        }
        out.clear();
        if let Some(l) = extra_lit {
            out.push(l);
        }
        while let Some(v) = stack.pop() {
            let r = self.vardata[v].reason;
            if r.is_decision() {
                let dec_lit = if self.values[v << 1] > 0 {
                    (v as u32) << 1
                } else {
                    ((v as u32) << 1) | 1
                };
                out.push(dec_lit ^ 1);
            } else if r.is_binary() {
                let u = (r.payload() >> 1) as usize;
                if self.vardata[u].level > 0 && self.seen[u] == 0 {
                    self.seen[u] = 1;
                    self.seen_list.push(u);
                    stack.push(u);
                }
            } else if r.is_xor() {
                let (m_id, r_id) = r.xor_ids();
                let mat = &self.xor_matrices[m_id as usize];
                cols.clear();
                mat.for_each_row_col(r_id as usize, |c| cols.push(mat.col_to_var[c] as usize));
                for &u in cols.iter() {
                    if self.vardata[u].level > 0 && self.seen[u] == 0 {
                        self.seen[u] = 1;
                        self.seen_list.push(u);
                        stack.push(u);
                    }
                }
            } else {
                let base = r.payload() as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 0..len {
                    let u = (self.arena[start + k] >> 1) as usize;
                    if self.vardata[u].level > 0 && self.seen[u] == 0 {
                        self.seen[u] = 1;
                        self.seen_list.push(u);
                        stack.push(u);
                    }
                }
            }
        }
        for &v in &self.seen_list {
            self.seen[v] = 0;
        }
        self.seen_list.clear();
    }

    /// Read and zero the 2-word LRAT clause ID suffix of a clause marked `FLAG_DELETED`
    /// so subsequent `reduce_db_and_compact::<true>` passes never emit duplicate deletions.
    #[inline]
    fn take_clause_id_for_delete(&mut self, base: usize, len: usize) -> u64 {
        let pos = base + CLAUSE_HDR_WORDS + len;
        let id = (self.arena[pos] as u64) | ((self.arena[pos + 1] as u64) << 32);
        self.arena[pos] = 0;
        self.arena[pos + 1] = 0;
        id
    }

    /// Build a strictly ordered LRAT RUP hint chain across all active vivification decision
    /// levels `1..=cur_lvl`.
    ///
    /// Every decision variable has `reason.is_decision()` and its negation is already present
    /// in the derived clause, so expanding only non-decision propagated literals yields a
    /// self-contained chain ending at `final_cid`.
    #[allow(clippy::too_many_arguments)]
    fn build_vivify_rup_chain(
        &self,
        seed_false_lits: &[u32],
        final_cid: u64,
        trail_pos: &[u32],
        cone_mark: &mut [u32],
        cone_stamp: &mut u32,
        lvl0_ids: &mut Vec<u64>,
        cone_pos: &mut Vec<u32>,
        out_hints: &mut Vec<u64>,
    ) {
        *cone_stamp = cone_stamp.wrapping_add(1);
        if *cone_stamp == 0 {
            cone_mark.fill(0);
            *cone_stamp = 1;
        }
        let st = *cone_stamp;
        lvl0_ids.clear();
        cone_pos.clear();
        out_hints.clear();

        for &fl in seed_false_lits {
            let fv = (fl >> 1) as usize;
            let lv = self.vardata[fv].level;
            if lv == 0 {
                let uid = self.unit_id[fv];
                if uid != 0 && !lvl0_ids.contains(&uid) {
                    lvl0_ids.push(uid);
                }
            } else if !self.vardata[fv].reason.is_decision() && cone_mark[fv] != st {
                cone_mark[fv] = st;
                cone_pos.push(trail_pos[fv]);
            }
        }

        let mut qi = 0usize;
        while qi < cone_pos.len() {
            let pos = cone_pos[qi] as usize;
            qi += 1;
            let lit = self.trail[pos];
            let v = (lit >> 1) as usize;
            let r = self.vardata[v].reason;
            if r.is_binary() {
                let other = r.payload();
                let ov = (other >> 1) as usize;
                if self.vardata[ov].level == 0 {
                    let uid = self.unit_id[ov];
                    if uid != 0 && !lvl0_ids.contains(&uid) {
                        lvl0_ids.push(uid);
                    }
                } else if !self.vardata[ov].reason.is_decision() && cone_mark[ov] != st {
                    cone_mark[ov] = st;
                    cone_pos.push(trail_pos[ov]);
                }
            } else if r.is_clause() {
                let cref = r.payload();
                let base = cref as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 0..len {
                    let fl = self.arena[start + k];
                    if fl == lit {
                        continue;
                    }
                    let fv = (fl >> 1) as usize;
                    if self.vardata[fv].level == 0 {
                        let uid = self.unit_id[fv];
                        if uid != 0 && !lvl0_ids.contains(&uid) {
                            lvl0_ids.push(uid);
                        }
                    } else if !self.vardata[fv].reason.is_decision() && cone_mark[fv] != st {
                        cone_mark[fv] = st;
                        cone_pos.push(trail_pos[fv]);
                    }
                }
            }
        }

        out_hints.extend_from_slice(lvl0_ids);
        cone_pos.sort_unstable();
        for &pos in cone_pos.iter() {
            let lit = self.trail[pos as usize];
            let v = (lit >> 1) as usize;
            let r = self.vardata[v].reason;
            let cid = if r.is_binary() {
                let bid = self.bin_reason_id[v];
                if bid != 0 {
                    bid
                } else {
                    self.find_binary_id(r.payload(), lit)
                }
            } else if r.is_clause() {
                self.clause_id(r.payload())
            } else {
                continue;
            };
            out_hints.push(cid);
        }
        out_hints.push(final_cid);
    }

    /// Run tiered vivification:
    /// - Tier A (`learnt`, `lbd <= tier2`): active when `conflicts >= 2000`.
    /// - Tier B (`irredundant`, strictly shorter replacement only): active when `conflicts >= 2000`
    ///   (in `--unsat` / high-effort mode) or `8000` otherwise.
    ///
    /// Uses prefix-sharing candidate ordering (backtracking only to the common prefix level when
    /// no mutation occurred and the candidate clause is not a reason on the trail).
    ///
    /// When `PROOF == true`, emits exact LRAT RUP hints for every strengthened clause and derived
    /// unit, registers the new ID before deleting the old clause ID, and preserves 2-word arena
    /// clause IDs by detaching deleted watches lazily until `reduce_db_and_compact::<true>`.
    pub(crate) fn run_vivify_impl<const PROOF: bool>(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok {
            return;
        }
        let pre_entry = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_entry, Some(&cfl));
            }
            self.ok = false;
            return;
        }
        if PROOF && self.trail.len() > pre_entry {
            self.log_level0_props_and_conflict(pre_entry, None);
        }
        if PROOF {
            self.lrat_del_ids.clear();
        }

        let irred_thresh = if self.cfg.vivify_effort_pct >= 20 {
            2000
        } else {
            8000
        };
        let allow_irred = self.conflicts >= irred_thresh;
        let mode = self.stable as usize;
        let viv_tier1 = self.tier1[mode];
        let viv_tier2 = self.tier2[mode];
        // Sort key: (tier, lbd, top0, top1, top2, len, cref) for prefix-sharing locality.
        let mut cands: Vec<(u8, u16, u32, u32, u32, u32, u32)> = Vec::new();
        let activity = &self.heap.activity;
        let key_order = |a: u32, b: u32| -> std::cmp::Ordering {
            activity[(b >> 1) as usize]
                .total_cmp(&activity[(a >> 1) as usize])
                .then_with(|| a.cmp(&b))
        };
        let top3_key = |slice: &[u32], values: &[i8]| -> (u32, u32, u32) {
            let mut k = [u32::MAX; 3];
            let mut n = 0usize;
            for &l in slice {
                if values[l as usize] == -1 {
                    continue;
                }
                if values[l as usize] == 1 {
                    return (u32::MAX, u32::MAX, u32::MAX);
                }
                if n < 3 {
                    k[n] = l;
                    n += 1;
                    let mut m = n - 1;
                    while m > 0 && key_order(k[m], k[m - 1]) == std::cmp::Ordering::Less {
                        k.swap(m, m - 1);
                        m -= 1;
                    }
                } else if key_order(l, k[2]) == std::cmp::Ordering::Less {
                    k[2] = l;
                    if key_order(k[2], k[1]) == std::cmp::Ordering::Less {
                        k.swap(2, 1);
                        if key_order(k[1], k[0]) == std::cmp::Ordering::Less {
                            k.swap(1, 0);
                        }
                    }
                }
            }
            (k[0], k[1], k[2])
        };

        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            let len = self.arena[base];
            if meta_is_deleted(meta) || len < 3 || meta_is_vivified(meta) {
                continue;
            }
            let start = base + CLAUSE_HDR_WORDS;
            let learnt = meta_is_learnt(meta);
            if learnt {
                if meta_lbd(meta) > viv_tier2 {
                    continue;
                }
                let (k0, k1, k2) = top3_key(&self.arena[start..start + len as usize], &self.values);
                cands.push((0, meta_lbd(meta), k0, k1, k2, len, cref));
            } else if allow_irred {
                if PROOF
                    && !self.xor_backing_ids.is_empty()
                    && self.xor_backing_ids.contains(&self.clause_id(cref))
                {
                    continue;
                }
                let (k0, k1, k2) = top3_key(&self.arena[start..start + len as usize], &self.values);
                cands.push((1, 0, k0, k1, k2, len, cref));
            }
        }

        if cands.is_empty() {
            // Reset vivified bit only on irredundant and short core clauses for next cycle.
            for &cref in &self.clause_refs {
                let base = cref as usize;
                let meta = self.arena[base + 1];
                let len = self.arena[base];
                if !meta_is_deleted(meta)
                    && (!meta_is_learnt(meta) || (meta_lbd(meta) <= viv_tier1 && len <= 8))
                {
                    self.arena[base + 1] = meta & !FLAG_VIVIFIED;
                }
            }
            self.vivify_rounds += 1;
            self.last_viv_props = self.propagations;
            let base_delta = if self.vivify_rounds < 4 {
                2000 + (self.vivify_rounds * 500).min(4000)
            } else {
                4000 + (self.vivify_rounds * 1000).min(12_000)
            };
            let delta = (base_delta as f64 * self.cfg.inproc_scale) as u64;
            self.vivify_limit = self.conflicts + delta.max(500);
            return;
        }
        cands.sort_unstable();

        let pct = self.cfg.vivify_effort_pct.max(1);
        let max_cap = if pct >= 20 { 2_000_000 } else { 200_000 };
        let prop_budget = if self.vivify_rounds < 4 {
            (self.propagations.saturating_mul(pct) / 100).clamp(50_000, max_cap)
        } else {
            let delta_props = self.propagations.saturating_sub(self.last_viv_props);
            (delta_props.saturating_mul(pct) / 100).clamp(30_000, max_cap)
        };
        let start_props = self.propagations;
        let str_before = self.viv_strengthened;
        let del_before = self.viv_deleted;
        let units_before = self.viv_units;
        let mut lits = Vec::with_capacity(64);
        let mut kept = Vec::with_capacity(64);
        let mut prefix_lits = Vec::with_capacity(64);
        let mut implied_buf = Vec::with_capacity(64);
        let mut seeds_buf = Vec::with_capacity(64);
        let mut trace_stack = Vec::with_capacity(32);
        let mut trace_cols = Vec::with_capacity(32);
        let mut deleted_crefs: Vec<(u32, u32, u32)> = Vec::new();
        let mut any_deleted = false;

        // LRAT RUP chain scratch (reused across vivify rounds; empty when PROOF == false).
        let mut dropped_lits: Vec<u32> = if PROOF { Vec::with_capacity(32) } else { Vec::new() };
        let mut rup_seed_buf: Vec<u32> = if PROOF { Vec::with_capacity(32) } else { Vec::new() };
        let mut trail_pos = if PROOF {
            let mut v = std::mem::take(&mut self.viv_trail_pos);
            if v.len() < self.n_vars {
                v.resize(self.n_vars, 0);
            }
            v
        } else {
            Vec::new()
        };
        let mut cone_mark = if PROOF {
            let mut v = std::mem::take(&mut self.viv_cone_mark);
            if v.len() < self.n_vars {
                v.resize(self.n_vars, 0);
            }
            v
        } else {
            Vec::new()
        };
        let mut cone_stamp = if PROOF { self.viv_cone_stamp } else { 0 };
        let mut lvl0_ids: Vec<u64> = if PROOF { Vec::with_capacity(16) } else { Vec::new() };
        let mut cone_pos: Vec<u32> = if PROOF { Vec::with_capacity(64) } else { Vec::new() };
        let mut hint_buf: Vec<u64> = if PROOF { Vec::with_capacity(64) } else { Vec::new() };

        for &(_, _, _, _, _, _, cref) in &cands {
            if !self.ok || self.propagations - start_props >= prop_budget {
                break;
            }
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) {
                continue;
            }
            self.arena[base + 1] = meta | FLAG_VIVIFIED;
            let is_learnt = meta_is_learnt(meta);
            let old_lbd = meta_lbd(meta);
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;

            lits.clear();
            if PROOF {
                dropped_lits.clear();
            }
            let mut sat0 = false;
            for k in 0..len {
                let l = self.arena[start + k];
                let lv = self.vardata[(l >> 1) as usize].level;
                if lv == 0 {
                    match self.eval(l) {
                        1 => {
                            sat0 = true;
                            break;
                        }
                        -1 => {
                            if PROOF {
                                dropped_lits.push(l);
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                lits.push(l);
            }
            if sat0 {
                if self.decision_level() > 0 {
                    self.backtrack_no_phase(0);
                    prefix_lits.clear();
                }
                let d0 = self.arena[start];
                let d1 = self.arena[start + 1];
                self.arena[base + 1] |= FLAG_DELETED;
                self.dirty_deleted_words += CLAUSE_HDR_WORDS + len;
                if is_learnt {
                    self.learnt_live -= 1;
                }
                self.viv_deleted += 1;
                deleted_crefs.push((cref, d0, d1));
                any_deleted = true;
                if PROOF {
                    let old_id = self.take_clause_id_for_delete(base, len);
                    if old_id != 0 {
                        self.lrat_del_ids.push(old_id);
                    }
                }
                continue;
            }

            lits.sort_unstable_by(|&a, &b| {
                self.heap.activity[(b >> 1) as usize]
                    .total_cmp(&self.heap.activity[(a >> 1) as usize])
                    .then_with(|| a.cmp(&b))
            });

            // Prefix-sharing: reuse leading decision prefix from the previous un-mutated
            // candidate when `cref` is not the reason for any of its own literals on the trail.
            let cur_lvl = self.decision_level() as usize;
            let mut common = 0usize;
            if cur_lvl > 0 {
                let self_used = lits.iter().any(|&l| {
                    self.eval(l) == 1
                        && self.vardata[(l >> 1) as usize].reason == Reason::clause(cref)
                });
                if !self_used {
                    let max_k = prefix_lits.len().min(lits.len()).min(cur_lvl);
                    while common < max_k && prefix_lits[common] == lits[common] {
                        common += 1;
                    }
                }
                if common < cur_lvl {
                    self.backtrack_no_phase(common as u32);
                }
            }

            kept.clear();
            kept.extend_from_slice(&lits[..common]);
            let mut has_implied = false;
            let mut dropped_any = lits.len() < len;
            let mut case_a_lit: Option<u32> = None;
            let mut case_b_confl: Option<(u32, u32, bool)> = None;
            let mut lvl0_sat_during_loop = false;

            for &lit in &lits[common..] {
                match self.eval(lit) {
                    -1 => {
                        dropped_any = true;
                        if PROOF {
                            dropped_lits.push(lit);
                        }
                        continue;
                    }
                    1 => {
                        if self.vardata[(lit >> 1) as usize].level == 0 {
                            if PROOF {
                                lvl0_sat_during_loop = true;
                                break;
                            }
                            implied_buf.clear();
                            implied_buf.push(lit);
                        } else {
                            self.trace_decisions(
                                &[lit],
                                Some(lit),
                                &mut trace_stack,
                                &mut trace_cols,
                                &mut implied_buf,
                            );
                            if PROOF {
                                case_a_lit = Some(lit);
                            }
                        }
                        has_implied = true;
                        break;
                    }
                    _ => {
                        kept.push(lit);
                        self.trail_lim.push(self.trail.len());
                        self.enqueue(lit ^ 1, Reason::DECISION);
                        if let Some(confl) = self.propagate_inner::<true, PROOF>(cref) {
                            match confl {
                                Conflict::Binary(a, b) => {
                                    self.trace_decisions(
                                        &[a, b],
                                        None,
                                        &mut trace_stack,
                                        &mut trace_cols,
                                        &mut implied_buf,
                                    );
                                    if PROOF {
                                        case_b_confl = Some((a, b, false));
                                    }
                                }
                                Conflict::Clause(cc) => {
                                    let cb = cc as usize;
                                    let cl = self.arena[cb] as usize;
                                    let cs = cb + CLAUSE_HDR_WORDS;
                                    seeds_buf.clear();
                                    seeds_buf.extend_from_slice(&self.arena[cs..cs + cl]);
                                    self.trace_decisions(
                                        &seeds_buf,
                                        None,
                                        &mut trace_stack,
                                        &mut trace_cols,
                                        &mut implied_buf,
                                    );
                                    if PROOF {
                                        case_b_confl = Some((cc, 0, true));
                                    }
                                }
                                Conflict::Xor(m_id, r_id) => {
                                    if PROOF {
                                        unreachable!("XOR disabled when PROOF == true");
                                    } else {
                                        seeds_buf.clear();
                                        self.materialize_xor_reason(m_id, r_id, None, &mut seeds_buf);
                                        self.trace_decisions(
                                            &seeds_buf,
                                            None,
                                            &mut trace_stack,
                                            &mut trace_cols,
                                            &mut implied_buf,
                                        );
                                    }
                                }
                            }
                            has_implied = true;
                            break;
                        }
                    }
                }
            }

            if PROOF && lvl0_sat_during_loop {
                self.backtrack_no_phase(0);
                prefix_lits.clear();
                let d0 = self.arena[start];
                let d1 = self.arena[start + 1];
                self.arena[base + 1] |= FLAG_DELETED;
                self.dirty_deleted_words += CLAUSE_HDR_WORDS + len;
                if is_learnt {
                    self.learnt_live -= 1;
                }
                self.viv_deleted += 1;
                deleted_crefs.push((cref, d0, d1));
                any_deleted = true;
                let old_id = self.take_clause_id_for_delete(base, len);
                if old_id != 0 {
                    self.lrat_del_ids.push(old_id);
                }
                continue;
            }

            let will_replace = if has_implied {
                implied_buf.len() < len
            } else {
                dropped_any
            };

            if PROOF && will_replace {
                let lvl0_len = self.trail_lim.first().copied().unwrap_or(self.trail.len());
                for (idx, &tl) in self.trail[lvl0_len..].iter().enumerate() {
                    trail_pos[(tl >> 1) as usize] = (lvl0_len + idx) as u32;
                }
                if let Some(imp_lit) = case_a_lit {
                    let r = self.vardata[(imp_lit >> 1) as usize].reason;
                    let final_cid = if r.is_binary() {
                        rup_seed_buf.clear();
                        rup_seed_buf.push(r.payload());
                        let bid = self.bin_reason_id[(imp_lit >> 1) as usize];
                        if bid != 0 {
                            bid
                        } else {
                            self.find_binary_id(r.payload(), imp_lit)
                        }
                    } else if r.is_clause() {
                        let cr = r.payload();
                        let cb = cr as usize;
                        let cl = self.arena[cb] as usize;
                        let cs = cb + CLAUSE_HDR_WORDS;
                        rup_seed_buf.clear();
                        for k in 0..cl {
                            let q = self.arena[cs + k];
                            if q != imp_lit {
                                rup_seed_buf.push(q);
                            }
                        }
                        self.clause_id(cr)
                    } else {
                        unreachable!("vivify implied literal must have binary/clause reason");
                    };
                    self.build_vivify_rup_chain(
                        &rup_seed_buf,
                        final_cid,
                        &trail_pos,
                        &mut cone_mark,
                        &mut cone_stamp,
                        &mut lvl0_ids,
                        &mut cone_pos,
                        &mut hint_buf,
                    );
                } else if let Some((a, b, is_clause)) = case_b_confl {
                    let final_cid = if is_clause {
                        self.clause_id(a)
                    } else {
                        seeds_buf.clear();
                        seeds_buf.push(a);
                        seeds_buf.push(b);
                        let bid = self.bin_conflict_id;
                        if bid != 0 {
                            bid
                        } else {
                            self.find_binary_id(a, b)
                        }
                    };
                    self.build_vivify_rup_chain(
                        &seeds_buf,
                        final_cid,
                        &trail_pos,
                        &mut cone_mark,
                        &mut cone_stamp,
                        &mut lvl0_ids,
                        &mut cone_pos,
                        &mut hint_buf,
                    );
                } else {
                    let orig_cid = self.clause_id(cref);
                    self.build_vivify_rup_chain(
                        &dropped_lits,
                        orig_cid,
                        &trail_pos,
                        &mut cone_mark,
                        &mut cone_stamp,
                        &mut lvl0_ids,
                        &mut cone_pos,
                        &mut hint_buf,
                    );
                }
            }

            if !will_replace && !has_implied {
                // No mutation and no conflict: keep active prefix on the trail for the next candidate!
                prefix_lits.clear();
                prefix_lits.extend_from_slice(&kept);
                continue;
            }

            self.backtrack_no_phase(0);
            prefix_lits.clear();

            let new_lits: &[u32] = if has_implied {
                if implied_buf.len() >= len {
                    // Clause is redundant w.r.t. F \ {C}: delete ONLY if learnt.
                    if is_learnt {
                        let d0 = self.arena[start];
                        let d1 = self.arena[start + 1];
                        self.arena[base + 1] |= FLAG_DELETED;
                        self.dirty_deleted_words += CLAUSE_HDR_WORDS + len;
                        self.learnt_live -= 1;
                        self.viv_deleted += 1;
                        deleted_crefs.push((cref, d0, d1));
                        any_deleted = true;
                        if PROOF {
                            let old_id = self.take_clause_id_for_delete(base, len);
                            if old_id != 0 {
                                self.lrat_del_ids.push(old_id);
                            }
                        }
                    }
                    continue;
                }
                &implied_buf
            } else if dropped_any {
                &kept
            } else {
                continue;
            };

            // Strictly shorter clause: safely replace C (emit add BEFORE delete in PROOF mode).
            let d0 = self.arena[start];
            let d1 = self.arena[start + 1];
            self.arena[base + 1] |= FLAG_DELETED;
            self.dirty_deleted_words += CLAUSE_HDR_WORDS + len;
            if is_learnt {
                self.learnt_live -= 1;
            }
            self.viv_strengthened += 1;
            deleted_crefs.push((cref, d0, d1));
            any_deleted = true;
            let old_id = if PROOF {
                self.take_clause_id_for_delete(base, len)
            } else {
                0
            };

            match new_lits.len() {
                0 => {
                    if PROOF {
                        let eid = self.alloc_clause_id();
                        if let Some(ref mut w) = self.lrat {
                            w.add_clause(eid, &[], &hint_buf);
                        }
                        self.lrat_empty_emitted = true;
                        self.lrat_del_ids.clear();
                    }
                    self.ok = false;
                    return;
                }
                1 => {
                    self.viv_units += 1;
                    let u = new_lits[0];
                    match self.eval(u) {
                        -1 => {
                            if PROOF {
                                let uid = self.alloc_clause_id();
                                if let Some(ref mut w) = self.lrat {
                                    w.add_clause(uid, &[u], &hint_buf);
                                }
                                let u_existing = self.unit_id[(u >> 1) as usize];
                                debug_assert!(u_existing != 0);
                                let eid = self.alloc_clause_id();
                                if let Some(ref mut w) = self.lrat {
                                    w.add_clause(eid, &[], &[u_existing, uid]);
                                }
                                self.lrat_empty_emitted = true;
                                self.lrat_del_ids.clear();
                            }
                            self.ok = false;
                            return;
                        }
                        0 => {
                            if PROOF {
                                let uid = self.alloc_clause_id();
                                if let Some(ref mut w) = self.lrat {
                                    w.add_clause(uid, &[u], &hint_buf);
                                }
                                self.unit_id[(u >> 1) as usize] = uid;
                                if old_id != 0 {
                                    self.lrat_del_ids.push(old_id);
                                }
                            }
                            let pre = self.trail.len();
                            self.enqueue(u, Reason::DECISION);
                            if let Some(cfl0) = self.propagate_inner::<true, PROOF>(u32::MAX) {
                                if PROOF {
                                    self.log_level0_props_and_conflict(pre, Some(&cfl0));
                                    self.lrat_del_ids.clear();
                                }
                                self.ok = false;
                                return;
                            }
                            if PROOF && self.trail.len() > pre {
                                self.log_level0_props_and_conflict(pre, None);
                            }
                        }
                        _ => {
                            if PROOF && old_id != 0 {
                                self.lrat_del_ids.push(old_id);
                            }
                        }
                    }
                }
                2 => {
                    if PROOF {
                        let (a, b) = (new_lits[0], new_lits[1]);
                        if !self.has_binary(a, b) {
                            let new_id = self.alloc_clause_id();
                            if let Some(ref mut w) = self.lrat {
                                w.add_clause(new_id, &[a, b], &hint_buf);
                            }
                            let inserted = self.attach_binary_dedup_proof(a, b, new_id);
                            debug_assert!(inserted);
                        }
                        if old_id != 0 {
                            self.lrat_del_ids.push(old_id);
                        }
                    } else {
                        self.attach_binary_dedup(new_lits[0], new_lits[1]);
                    }
                }
                _ => {
                    let new_lbd = old_lbd.min(new_lits.len() as u16);
                    let flags = (if is_learnt { 1 } else { 0 }) | 4;
                    let nc = self.arena.len() as u32;
                    self.arena.push(new_lits.len() as u32);
                    self.arena
                        .push(pack_meta(new_lbd, if is_learnt { 1 } else { 0 }, flags));
                    self.arena.extend_from_slice(&new_lits);
                    if PROOF {
                        let new_id = self.alloc_clause_id();
                        if let Some(ref mut w) = self.lrat {
                            w.add_clause(new_id, new_lits, &hint_buf);
                        }
                        Self::push_clause_id_words(&mut self.arena, new_id);
                        if old_id != 0 {
                            self.lrat_del_ids.push(old_id);
                        }
                    }
                    self.clause_refs.push(nc);
                    if is_learnt {
                        self.learnt_live += 1;
                    }
                    self.attach_clause(nc, new_lits[0], new_lits[1], new_lits.len() as u32);
                }
            }
        }

        if self.decision_level() > 0 {
            self.backtrack_no_phase(0);
        }
        if PROOF {
            self.viv_trail_pos = trail_pos;
            self.viv_cone_mark = cone_mark;
            self.viv_cone_stamp = cone_stamp;
        }

        if any_deleted {
            if PROOF {
                // Keep 2-word LRAT clause IDs in `arena` intact until `reduce_db_and_compact::<true>`.
                for &lit in &self.trail {
                    self.vardata[(lit >> 1) as usize].reason = Reason::DECISION;
                }
                for (dc, l0, l1) in deleted_crefs {
                    self.detach_watch(l0, dc);
                    self.detach_watch(l1, dc);
                }
                if !self.lrat_del_ids.is_empty() {
                    if let Some(ref mut w) = self.lrat {
                        w.delete_clauses(&self.lrat_del_ids);
                    }
                    self.lrat_del_ids.clear();
                }
            } else {
                let need_full_compact = self.dirty_deleted_words.saturating_mul(5) >= self.arena.len()
                    || self.trail.len() != self.dirty_lvl0_trail
                    || deleted_crefs.len() >= 64;
                if need_full_compact {
                    self.compact_clauses_level0();
                    if !self.ok || self.propagate().is_some() {
                        self.ok = false;
                        return;
                    }
                } else {
                    // Lazy targeted watch detach: safe at level 0 after clearing level-0 reasons.
                    for &lit in &self.trail {
                        self.vardata[(lit >> 1) as usize].reason = Reason::DECISION;
                    }
                    for (dc, l0, l1) in deleted_crefs {
                        self.detach_watch(l0, dc);
                        self.detach_watch(l1, dc);
                    }
                }
            }
        }

        let viv_yield = self.viv_strengthened > str_before
            || self.viv_deleted > del_before
            || self.viv_units > units_before;
        if viv_yield {
            self.viv_backoff = 1;
        } else {
            self.viv_backoff = (self.viv_backoff * 2).min(8);
        }
        self.vivify_rounds += 1;
        self.last_viv_props = self.propagations;
        let base_delta = if self.vivify_rounds < 4 {
            2000 + (self.vivify_rounds * 500).min(4000)
        } else {
            4000 + (self.vivify_rounds * 1000).min(12_000)
        };
        let delta = ((base_delta.saturating_mul(self.viv_backoff)).min(96_000) as f64
            * self.cfg.inproc_scale) as u64;
        self.vivify_limit = self.conflicts + delta.max(500);
    }

    // -------------------------------------------------------------------------
    // 5. AVX-512 8-Wide Subsumption & Self-Subsuming Resolution (SSR)
    // -------------------------------------------------------------------------

    pub(crate) fn inproc_subsumption_avx512(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok {
            return;
        }

        // Gather active long clauses and compute 64-bit abstraction signatures.
        let mut active: Vec<u32> = Vec::with_capacity(self.clause_refs.len());
        let mut active_sigs: Vec<u64> = Vec::with_capacity(self.clause_refs.len());
        let mut occ_counts = vec![0u32; self.n_vars];

        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            let len = self.arena[base] as usize;
            if meta_is_deleted(meta) || len < 3 {
                continue;
            }
            let start = base + CLAUSE_HDR_WORDS;
            let lits = &self.arena[start..start + len];
            let sig = clause_signature(lits);
            active.push(cref);
            active_sigs.push(sig);
            for &l in lits {
                occ_counts[(l >> 1) as usize] += 1;
            }
        }
        let n_active = active.len();
        if n_active < 2 {
            return;
        }

        // Build per-variable occurrence lists (clause indices into `active`) and
        // 64-byte-aligned signature blocks per variable for 8-wide AVX-512 screening.
        let mut occ_list: Vec<Vec<u32>> = vec![Vec::new(); self.n_vars];
        for (v, &cnt) in occ_counts.iter().enumerate() {
            if cnt > 0 && cnt <= 256 {
                occ_list[v].reserve(cnt as usize);
            }
        }
        for (idx, &cref) in active.iter().enumerate() {
            let base = cref as usize;
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            for k in 0..len {
                let v = (self.arena[start + k] >> 1) as usize;
                if occ_counts[v] <= 256 {
                    occ_list[v].push(idx as u32);
                }
            }
        }

        // Pre-build 64-byte-aligned signature blocks in a single flat CSR slab (zero per-var allocs).
        let mut occ_block_off: Vec<usize> = Vec::with_capacity(self.n_vars + 1);
        let mut total_blocks = 0usize;
        occ_block_off.push(0);
        for v in 0..self.n_vars {
            let len = occ_list[v].len();
            if len > 0 {
                total_blocks += (len + 7) / 8;
            }
            occ_block_off.push(total_blocks);
        }
        let mut occ_blocks_slab: Vec<AlignedSigBlock> =
            vec![AlignedSigBlock::default(); total_blocks];
        for v in 0..self.n_vars {
            let occ = &occ_list[v];
            if occ.is_empty() {
                continue;
            }
            let base = occ_block_off[v];
            for (i, &cidx) in occ.iter().enumerate() {
                occ_blocks_slab[base + (i / 8)].0[i & 7] = active_sigs[cidx as usize];
            }
        }

        let mut lit_mark = vec![0u8; 2 * self.n_vars];
        let mut matches = Vec::with_capacity(64);
        let mut a_lits = Vec::with_capacity(32);

        // Pass A: binary clauses subsuming / self-subsuming long clauses via rarest variable's occ list.
        // Uses a persistent round-robin literal cursor so large CNFs cover all variables over rounds.
        let mut bin_checked = 0usize;
        let max_bin_checks = 4096usize;
        let n_lits = 2 * self.n_vars;
        if self.sub_bin_cursor_nvars != self.n_vars || self.sub_bin_cursor >= n_lits {
            self.sub_bin_cursor = 0;
            self.sub_bin_cursor_nvars = self.n_vars;
        }
        let mut p_idx = self.sub_bin_cursor;
        let mut visited = 0usize;
        while visited < n_lits && bin_checked < max_bin_checks && self.ok {
            let p = p_idx as u32;
            p_idx += 1;
            if p_idx == n_lits {
                p_idx = 0;
            }
            visited += 1;
            let a = p ^ 1;
            let va = (a >> 1) as usize;
            if self.eliminated[va] || self.values[a as usize] != 0 {
                continue;
            }
            let bw_len = self.bin_watches[p as usize].len();
            for bi in 0..bw_len {
                if bin_checked >= max_bin_checks || !self.ok {
                    break;
                }
                let b = self.bin_watches[p as usize][bi];
                let vb = (b >> 1) as usize;
                if a >= b || self.eliminated[vb] || self.values[b as usize] != 0 {
                    continue;
                }
                // Pick the variable with fewer long-clause occurrences.
                let pick_v = if occ_counts[va] <= occ_counts[vb] { va } else { vb };
                let occ = &occ_list[pick_v];
                if occ.is_empty() {
                    continue;
                }
                bin_checked += 1;
                let sig_a = (1u64 << (va & 63)) | (1u64 << (vb & 63));
                matches.clear();
                screen_subsumption_blocks(
                    sig_a,
                    &occ_blocks_slab[occ_block_off[pick_v]..occ_block_off[pick_v + 1]],
                    occ.len(),
                    &mut matches,
                );
                if matches.is_empty() {
                    continue;
                }
                lit_mark[a as usize] = 1;
                lit_mark[(a ^ 1) as usize] = 2;
                lit_mark[b as usize] = 1;
                lit_mark[(b ^ 1) as usize] = 2;

                for &m in &matches {
                    let cidx = occ[m] as usize;
                    let b_cref = active[cidx];
                    self.try_subsume_or_ssr(b_cref, false, 2, &lit_mark, &mut active_sigs[cidx]);
                    if !self.ok {
                        break;
                    }
                }

                lit_mark[a as usize] = 0;
                lit_mark[(a ^ 1) as usize] = 0;
                lit_mark[b as usize] = 0;
                lit_mark[(b ^ 1) as usize] = 0;
            }
        }
        self.sub_bin_cursor = p_idx;

        // Pass B: short long-clauses (len <= 8) subsuming / self-subsuming longer clauses.
        let mut order: Vec<usize> = (0..n_active)
            .filter(|&i| self.arena[active[i] as usize] <= 8)
            .collect();
        order.sort_unstable_by_key(|&i| self.arena[active[i] as usize]);
        order.truncate(2048);

        for a_idx in order {
            if !self.ok {
                break;
            }
            let a_cref = active[a_idx];
            let a_base = a_cref as usize;
            let a_meta = self.arena[a_base + 1];
            if meta_is_deleted(a_meta) {
                continue;
            }
            let a_len = self.arena[a_base] as usize;
            let a_start = a_base + CLAUSE_HDR_WORDS;
            a_lits.clear();
            a_lits.extend_from_slice(&self.arena[a_start..a_start + a_len]);

            // Choose variable in `A` with smallest occurrence list.
            let mut best_v = (a_lits[0] >> 1) as usize;
            let mut best_cnt = occ_counts[best_v];
            for &l in &a_lits[1..] {
                let v = (l >> 1) as usize;
                if occ_counts[v] < best_cnt {
                    best_cnt = occ_counts[v];
                    best_v = v;
                }
            }
            let occ = &occ_list[best_v];
            if occ.len() <= 1 {
                continue;
            }

            let sig_a = active_sigs[a_idx];
            matches.clear();
            screen_subsumption_blocks(
                sig_a,
                &occ_blocks_slab[occ_block_off[best_v]..occ_block_off[best_v + 1]],
                occ.len(),
                &mut matches,
            );
            if matches.len() <= 1 {
                continue;
            }

            for &l in &a_lits {
                lit_mark[l as usize] = 1;
                lit_mark[(l ^ 1) as usize] = 2;
            }

            let a_learnt = meta_is_learnt(a_meta);
            let mut promote_a = false;

            for &m in &matches {
                let cidx = occ[m] as usize;
                if cidx == a_idx {
                    continue;
                }
                let b_cref = active[cidx];
                if self.arena[b_cref as usize] < a_len as u32 {
                    continue;
                }
                let b_irred = !meta_is_learnt(self.arena[b_cref as usize + 1]);
                let subsumed_b = self.try_subsume_or_ssr(
                    b_cref,
                    a_learnt,
                    a_len,
                    &lit_mark,
                    &mut active_sigs[cidx],
                );
                if subsumed_b && a_learnt && b_irred {
                    promote_a = true;
                }
                if !self.ok {
                    break;
                }
            }

            if promote_a && !meta_is_deleted(self.arena[a_base + 1]) {
                self.arena[a_base + 1] &= !FLAG_LEARNT;
                self.learnt_live = self.learnt_live.saturating_sub(1);
            }

            for &l in &a_lits {
                lit_mark[l as usize] = 0;
                lit_mark[(l ^ 1) as usize] = 0;
            }
        }
    }

    /// Check if marked clause `A` (length `a_len`) subsumes or self-subsumes `b_cref`.
    /// Returns `true` if `b_cref` was subsumed and deleted.
    fn try_subsume_or_ssr(
        &mut self,
        b_cref: u32,
        _a_learnt: bool,
        a_len: usize,
        lit_mark: &[u8],
        b_sig_slot: &mut u64,
    ) -> bool {
        let b_base = b_cref as usize;
        let b_meta = self.arena[b_base + 1];
        if meta_is_deleted(b_meta) {
            return false;
        }
        let b_len = self.arena[b_base] as usize;
        if b_len < a_len {
            return false;
        }
        let b_start = b_base + CLAUSE_HDR_WORDS;
        let mut same_cnt = 0usize;
        let mut flip_cnt = 0usize;
        let mut flip_pos = 0usize;

        for k in 0..b_len {
            let q = self.arena[b_start + k];
            match lit_mark[q as usize] {
                1 => same_cnt += 1,
                2 => {
                    flip_cnt += 1;
                    flip_pos = k;
                    if flip_cnt > 1 {
                        return false;
                    }
                }
                _ => {}
            }
        }

        if same_cnt + flip_cnt != a_len {
            return false;
        }

        if flip_cnt == 0 {
            // Exact subsumption: A ⊆ B -> delete B.
            self.arena[b_base + 1] |= FLAG_DELETED;
            self.dirty_deleted_words += CLAUSE_HDR_WORDS + b_len;
            if meta_is_learnt(b_meta) {
                self.learnt_live = self.learnt_live.saturating_sub(1);
            }
            *b_sig_slot = 0;
            self.subsumed += 1;
            return true;
        }

        // Self-subsuming resolution (SSR): remove `B[flip_pos]` from B.
        self.ssr_strengthened += 1;
        let new_len = b_len - 1;
        self.arena[b_start + flip_pos] = self.arena[b_start + new_len];
        self.arena[b_base] = new_len as u32;

        if new_len == 2 {
            let l0 = self.arena[b_start];
            let l1 = self.arena[b_start + 1];
            self.arena[b_base + 1] |= FLAG_DELETED;
            self.dirty_deleted_words += CLAUSE_HDR_WORDS + b_len;
            if meta_is_learnt(b_meta) {
                self.learnt_live = self.learnt_live.saturating_sub(1);
            }
            *b_sig_slot = 0;
            self.attach_binary_dedup(l0, l1);
        } else {
            // Force compaction so watches stay consistent if `flip_pos` was 0 or 1.
            self.dirty_deleted_words += 1;
            if meta_is_learnt(b_meta) && meta_lbd(b_meta) > new_len as u16 {
                self.arena[b_base + 1] = meta_set_lbd(b_meta, new_len as u16);
            }
            *b_sig_slot = clause_signature(&self.arena[b_start..b_start + new_len]);
        }
        false
    }

    // -------------------------------------------------------------------------
    // 6. Bounded Variable Elimination (BVE) with AND/XOR/ITE Gate Detection
    // -------------------------------------------------------------------------

    /// Run Bounded Variable Elimination at decision level 0.
    /// Round 0 (`bve_rounds == 0` or `conflicts < 4500`) uses conservative Phase-5A bounds
    /// to preserve fast 24-CNF SAT times; deeper rounds use gate-prioritized ordering,
    /// wider gate-only occurrence/resolvent bounds, resolvent deduplication, and multi-pass
    /// elimination with backoff on unproductive rounds.
    pub(crate) fn run_bve(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok || self.propagate().is_some() {
            self.ok = false;
            return;
        }

        let deep_bve = self.bve_rounds >= 1 && self.conflicts >= 4500;
        let trace_bve = std::env::var_os("NODUS_TRACE_BVE").is_some();

        // Snapshot all irredundant clauses (both binary and long) into a single flat slab.
        // Learnt clauses containing an eliminated variable are simply discarded on compaction.
        #[derive(Clone, Copy)]
        struct BveClause {
            off: u32,
            len: u32,
            deleted: bool,
            /// `true` if newly generated resolvent (must be re-inserted on commit).
            is_resolvent: bool,
        }

        let mut bve_clauses: Vec<BveClause> =
            Vec::with_capacity(self.clause_refs.len() + self.bin_clause_count);
        let mut bve_lits: Vec<u32> =
            Vec::with_capacity(self.arena.len() + self.bin_clause_count.saturating_mul(2));
        let mut pos_occ: Vec<Vec<usize>> = vec![Vec::new(); self.n_vars];
        let mut neg_occ: Vec<Vec<usize>> = vec![Vec::new(); self.n_vars];

        // Collect binary clauses once (`a < b`).
        for p in 0..(2 * self.n_vars) as u32 {
            let a = p ^ 1;
            if self.eliminated[(a >> 1) as usize] || self.values[a as usize] != 0 {
                continue;
            }
            for &b in &self.bin_watches[p as usize] {
                if a >= b || self.eliminated[(b >> 1) as usize] || self.values[b as usize] != 0 {
                    continue;
                }
                let cid = bve_clauses.len();
                let off = u32::try_from(bve_lits.len()).expect("BVE clause slab overflow");
                bve_lits.push(a);
                bve_lits.push(b);
                bve_clauses.push(BveClause {
                    off,
                    len: 2,
                    deleted: false,
                    is_resolvent: false,
                });
                if (a & 1) == 0 {
                    pos_occ[(a >> 1) as usize].push(cid);
                } else {
                    neg_occ[(a >> 1) as usize].push(cid);
                }
                if (b & 1) == 0 {
                    pos_occ[(b >> 1) as usize].push(cid);
                } else {
                    neg_occ[(b >> 1) as usize].push(cid);
                }
            }
        }

        // Collect irredundant long clauses.
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) || meta_is_learnt(meta) {
                continue;
            }
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            let off = u32::try_from(bve_lits.len()).expect("BVE clause slab overflow");
            let cl_len = u32::try_from(len).expect("BVE clause len overflow");
            let slice = &self.arena[start..start + len];
            let cid = bve_clauses.len();
            for &l in slice {
                let v = (l >> 1) as usize;
                if (l & 1) == 0 {
                    pos_occ[v].push(cid);
                } else {
                    neg_occ[v].push(cid);
                }
            }
            bve_lits.extend_from_slice(slice);
            bve_clauses.push(BveClause {
                off,
                len: cl_len,
                deleted: false,
                is_resolvent: false,
            });
        }

        let (occ_mn_cap, occ_mx_cap, occ_sum_cap, max_elim) = if deep_bve {
            let cap = if self.bve_rounds == 1 { 256usize } else { 512usize };
            (12usize, 24usize, 32usize, cap)
        } else {
            // Conservative Phase-5A round-0 limits so short 24-CNF SAT stays <= 0.35x Kissat.
            (10usize, 10usize, 20usize, 128usize)
        };
        let max_passes = if deep_bve { 2usize } else { 1usize };

        let mut eliminated_now = 0usize;
        let mut elim_set = vec![false; self.n_vars];
        let mut resolvent_buf: Vec<u32> = Vec::with_capacity(64);
        let mut res_slab: Vec<u32> = Vec::with_capacity(256);
        let mut res_spans: Vec<(usize, usize)> = Vec::with_capacity(32);
        let mut derived_empty = false;

        let mut t_rej_occ = 0usize;
        let mut t_rej_len = 0usize;
        let mut t_rej_cnt = 0usize;
        let mut t_rej_lits = 0usize;
        let mut t_gates = 0usize;
        let mut t_pure = 0usize;
        let mut t_elim_gate = 0usize;
        let mut t_elim_nongate = 0usize;

        for _pass in 0..max_passes {
            if eliminated_now >= max_elim || derived_empty {
                break;
            }
            let pass_start_elim = eliminated_now;
            let mut cands: Vec<(usize, usize)> = Vec::new();
            for v in 0..self.n_vars {
                if self.eliminated[v]
                    || self.frozen[v] != 0
                    || self.in_xor[v]
                    || self.values[v << 1] != 0
                {
                    continue;
                }
                pos_occ[v].retain(|&cid| !bve_clauses[cid].deleted);
                neg_occ[v].retain(|&cid| !bve_clauses[cid].deleted);
                let p = pos_occ[v].len();
                let n = neg_occ[v].len();
                if p == 0 && n == 0 {
                    continue;
                }
                let mn = p.min(n);
                let mx = p.max(n);
                if mn <= occ_mn_cap && mx <= occ_mx_cap && (p + n) <= occ_sum_cap {
                    cands.push((p * n, v));
                } else if trace_bve {
                    t_rej_occ += 1;
                }
            }
            // Prioritize pure literals and detected functional gates before non-gate variables
            // so non-gate BVE doesn't destroy gate structures before they can collapse cheaply.
            if deep_bve && _pass == 0 {
                let mut prioritized: Vec<(u8, usize, usize)> = Vec::with_capacity(cands.len());
                for &(score, v) in &cands {
                    let pos_lit = (v as u32) << 1;
                    let neg_lit = pos_lit | 1;
                    let pos = &pos_occ[v];
                    let neg = &neg_occ[v];
                    let prio = if pos.is_empty() || neg.is_empty() {
                        0
                    } else if detect_gate(pos_lit, neg_lit, pos, neg, |cid| {
                        let bc = bve_clauses[cid];
                        let s = bc.off as usize;
                        &bve_lits[s..s + bc.len as usize]
                    })
                    .is_some()
                    {
                        1
                    } else {
                        2
                    };
                    prioritized.push((prio, score, v));
                }
                prioritized.sort_unstable();
                cands.clear();
                for (_, score, v) in prioritized {
                    cands.push((score, v));
                }
            } else {
                cands.sort_unstable();
            }

            for &(_, v) in &cands {
                if eliminated_now >= max_elim || derived_empty {
                    break;
                }
                if self.eliminated[v]
                    || self.frozen[v] != 0
                    || self.in_xor[v]
                    || self.values[v << 1] != 0
                {
                    continue;
                }

                pos_occ[v].retain(|&cid| !bve_clauses[cid].deleted);
                neg_occ[v].retain(|&cid| !bve_clauses[cid].deleted);
                let pos = &pos_occ[v];
                let neg = &neg_occ[v];
                let n_orig = pos.len() + neg.len();
                if n_orig == 0 {
                    continue;
                }
                let mn = pos.len().min(neg.len());
                let mx = pos.len().max(neg.len());
                if mn > occ_mn_cap || mx > occ_mx_cap || n_orig > occ_sum_cap {
                    if trace_bve {
                        t_rej_occ += 1;
                    }
                    continue;
                }
                let orig_lits: usize = pos
                    .iter()
                    .map(|&c| bve_clauses[c].len as usize)
                    .sum::<usize>()
                    + neg
                        .iter()
                        .map(|&c| bve_clauses[c].len as usize)
                        .sum::<usize>();

                let pos_lit = (v as u32) << 1;
                let neg_lit = pos_lit | 1;

                // Pure literal elimination!
                if pos.is_empty() || neg.is_empty() {
                    t_pure += 1;
                    let witness = if pos.is_empty() { neg_lit } else { pos_lit };
                    let list = if pos.is_empty() {
                        neg.clone()
                    } else {
                        pos.clone()
                    };
                    for cid in list {
                        let bc = bve_clauses[cid];
                        let s = bc.off as usize;
                        let cl = &bve_lits[s..s + bc.len as usize];
                        let start = self.recon_lits.len() as u32;
                        self.recon_lits.extend_from_slice(cl);
                        self.recon_stack.push(ReconEntry::Clause {
                            witness,
                            start,
                            len: bc.len,
                        });
                        bve_clauses[cid].deleted = true;
                    }
                    self.eliminated[v] = true;
                    self.has_eliminated = true;
                    elim_set[v] = true;
                    eliminated_now += 1;
                    continue;
                }

                // Detect functional gate (Equiv / AND / OR / 3-var XOR / 4-var XOR / ITE)
                // to restrict resolution to (G+ x O-) U (G- x O+).
                let gate = detect_gate(pos_lit, neg_lit, pos, neg, |cid| {
                    let bc = bve_clauses[cid];
                    let s = bc.off as usize;
                    &bve_lits[s..s + bc.len as usize]
                });
                let is_gate = gate.is_some();
                if is_gate {
                    t_gates += 1;
                }

                // Non-gate BVE keeps conservative occurrence cap even in deep rounds to avoid
                // dense clause blowup; wide caps are reserved for functional gates.
                if !is_gate && deep_bve && (mn > 10 || mx > 20 || n_orig > 28) {
                    if trace_bve {
                        t_rej_occ += 1;
                    }
                    continue;
                }

                let (max_res_len, max_res_cnt, max_res_lits) = if !deep_bve {
                    // Exact Phase-5A conservative round-0 bounds.
                    (12usize, n_orig.saturating_sub(1), orig_lits + 4)
                } else if is_gate {
                    // Tight gate elimination: keep clauses short (<= 14) with at most +1 clause
                    // growth (matching Phase 5B's `<= n_orig + 1` rule) so gates collapse cleanly.
                    (14usize, n_orig + 1, orig_lits + 16)
                } else {
                    (14usize, n_orig + 1, orig_lits + 10)
                };

                res_slab.clear();
                res_spans.clear();
                let mut res_lits = 0usize;
                let mut too_big = false;

                if let Some((ref g_pos, ref g_neg)) = gate {
                    // Resolve ONLY (G+ x O-) U (G- x O+); skip both G+ x G- and O+ x O-.
                    for &pcid in pos {
                        let p_in_g = g_pos.contains(&pcid);
                        let pbc = bve_clauses[pcid];
                        let ps = pbc.off as usize;
                        let pcl = &bve_lits[ps..ps + pbc.len as usize];
                        for &ncid in neg {
                            let n_in_g = g_neg.contains(&ncid);
                            if p_in_g == n_in_g {
                                continue;
                            }
                            let nbc = bve_clauses[ncid];
                            let ns = nbc.off as usize;
                            let ncl = &bve_lits[ns..ns + nbc.len as usize];
                            if resolve_pair(pcl, ncl, pos_lit, neg_lit, &mut resolvent_buf) {
                                if resolvent_buf.is_empty() {
                                    derived_empty = true;
                                    break;
                                }
                                if res_spans
                                    .iter()
                                    .any(|&(ro, rl)| &res_slab[ro..ro + rl] == resolvent_buf.as_slice())
                                {
                                    continue;
                                }
                                res_lits += resolvent_buf.len();
                                if resolvent_buf.len() > max_res_len {
                                    if trace_bve {
                                        t_rej_len += 1;
                                    }
                                    too_big = true;
                                    break;
                                }
                                if res_spans.len() >= max_res_cnt {
                                    if trace_bve {
                                        t_rej_cnt += 1;
                                    }
                                    too_big = true;
                                    break;
                                }
                                if res_lits > max_res_lits {
                                    if trace_bve {
                                        t_rej_lits += 1;
                                    }
                                    too_big = true;
                                    break;
                                }
                                let ro = res_slab.len();
                                let rl = resolvent_buf.len();
                                res_slab.extend_from_slice(&resolvent_buf);
                                res_spans.push((ro, rl));
                            }
                        }
                        if too_big || derived_empty {
                            break;
                        }
                    }
                } else {
                    for &pcid in pos {
                        let pbc = bve_clauses[pcid];
                        let ps = pbc.off as usize;
                        let pcl = &bve_lits[ps..ps + pbc.len as usize];
                        for &ncid in neg {
                            let nbc = bve_clauses[ncid];
                            let ns = nbc.off as usize;
                            let ncl = &bve_lits[ns..ns + nbc.len as usize];
                            if resolve_pair(pcl, ncl, pos_lit, neg_lit, &mut resolvent_buf) {
                                if resolvent_buf.is_empty() {
                                    derived_empty = true;
                                    break;
                                }
                                if res_spans
                                    .iter()
                                    .any(|&(ro, rl)| &res_slab[ro..ro + rl] == resolvent_buf.as_slice())
                                {
                                    continue;
                                }
                                res_lits += resolvent_buf.len();
                                if resolvent_buf.len() > max_res_len {
                                    if trace_bve {
                                        t_rej_len += 1;
                                    }
                                    too_big = true;
                                    break;
                                }
                                if res_spans.len() >= max_res_cnt {
                                    if trace_bve {
                                        t_rej_cnt += 1;
                                    }
                                    too_big = true;
                                    break;
                                }
                                if res_lits > max_res_lits {
                                    if trace_bve {
                                        t_rej_lits += 1;
                                    }
                                    too_big = true;
                                    break;
                                }
                                let ro = res_slab.len();
                                let rl = resolvent_buf.len();
                                res_slab.extend_from_slice(&resolvent_buf);
                                res_spans.push((ro, rl));
                            }
                        }
                        if too_big || derived_empty {
                            break;
                        }
                    }
                }

                if derived_empty {
                    self.ok = false;
                    return;
                }
                if too_big {
                    continue;
                }
                if is_gate {
                    t_elim_gate += 1;
                } else {
                    t_elim_nongate += 1;
                }

                // Commit elimination of `v`: push G+ (witness +v) and G- (witness -v) onto
                // the reconstruction stack (or full pos/neg when non-gate).
                if let Some((g_pos, g_neg)) = gate {
                    for cid in g_pos {
                        let bc = bve_clauses[cid];
                        let s = bc.off as usize;
                        let cl = &bve_lits[s..s + bc.len as usize];
                        let start = self.recon_lits.len() as u32;
                        self.recon_lits.extend_from_slice(cl);
                        self.recon_stack.push(ReconEntry::Clause {
                            witness: pos_lit,
                            start,
                            len: bc.len,
                        });
                    }
                    for cid in g_neg {
                        let bc = bve_clauses[cid];
                        let s = bc.off as usize;
                        let cl = &bve_lits[s..s + bc.len as usize];
                        let start = self.recon_lits.len() as u32;
                        self.recon_lits.extend_from_slice(cl);
                        self.recon_stack.push(ReconEntry::Clause {
                            witness: neg_lit,
                            start,
                            len: bc.len,
                        });
                    }
                } else {
                    for &cid in pos {
                        let bc = bve_clauses[cid];
                        let s = bc.off as usize;
                        let cl = &bve_lits[s..s + bc.len as usize];
                        let start = self.recon_lits.len() as u32;
                        self.recon_lits.extend_from_slice(cl);
                        self.recon_stack.push(ReconEntry::Clause {
                            witness: pos_lit,
                            start,
                            len: bc.len,
                        });
                    }
                    for &cid in neg {
                        let bc = bve_clauses[cid];
                        let s = bc.off as usize;
                        let cl = &bve_lits[s..s + bc.len as usize];
                        let start = self.recon_lits.len() as u32;
                        self.recon_lits.extend_from_slice(cl);
                        self.recon_stack.push(ReconEntry::Clause {
                            witness: neg_lit,
                            start,
                            len: bc.len,
                        });
                    }
                }

                for &cid in pos {
                    bve_clauses[cid].deleted = true;
                }
                for &cid in neg {
                    bve_clauses[cid].deleted = true;
                }

                // Add surviving resolvents into `bve_lits`/`bve_clauses` so subsequent eliminations see them.
                for &(ro, rl) in &res_spans {
                    let res = &res_slab[ro..ro + rl];
                    let cid = bve_clauses.len();
                    for &l in res {
                        let u = (l >> 1) as usize;
                        if (l & 1) == 0 {
                            pos_occ[u].push(cid);
                        } else {
                            neg_occ[u].push(cid);
                        }
                    }
                    let off = u32::try_from(bve_lits.len()).expect("BVE clause slab overflow");
                    let len = u32::try_from(rl).expect("BVE clause len overflow");
                    bve_lits.extend_from_slice(res);
                    bve_clauses.push(BveClause {
                        off,
                        len,
                        deleted: false,
                        is_resolvent: true,
                    });
                }

                self.eliminated[v] = true;
                self.has_eliminated = true;
                elim_set[v] = true;
                eliminated_now += 1;
            }

            if eliminated_now - pass_start_elim < 8 {
                break;
            }
        }

        if trace_bve {
            eprintln!(
                "  [bve r{} @{} deep={}] elim={}(pure={},gate={},ng={}) gates_found={} rej(occ={},len={},cnt={},lits={})",
                self.bve_rounds,
                self.conflicts,
                deep_bve,
                eliminated_now,
                t_pure,
                t_elim_gate,
                t_elim_nongate,
                t_gates,
                t_rej_occ,
                t_rej_len,
                t_rej_cnt,
                t_rej_lits,
            );
        }

        if eliminated_now == 0 {
            self.bve_rounds += 1;
            // Geometric backoff on unproductive BVE rounds (Kissat-style ~4-6 rounds).
            let base_delta = (25_000u64 << (self.bve_rounds.min(4) as u32)).min(150_000);
            let delta = (base_delta as f64 * self.cfg.inproc_scale) as u64;
            self.bve_limit = self.conflicts + delta.max(1000);
            return;
        }

        self.bve_eliminated += eliminated_now as u64;

        // Remove all binary watches touching any newly eliminated variable.
        let mut total_entries = 0usize;
        for p in 0..(2 * self.n_vars) as u32 {
            let v = (p >> 1) as usize;
            if elim_set[v] {
                self.bin_watches[p as usize].clear();
            } else {
                self.bin_watches[p as usize].retain(|&other| !elim_set[(other >> 1) as usize]);
            }
            total_entries += self.bin_watches[p as usize].len();
        }
        self.bin_clause_count = total_entries / 2;

        // Mark all arena clauses (original AND learnt) touching any newly eliminated variable deleted.
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) {
                continue;
            }
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            let touches = (0..len).any(|k| elim_set[(self.arena[start + k] >> 1) as usize]);
            if touches {
                self.arena[base + 1] |= FLAG_DELETED;
                self.dirty_deleted_words += CLAUSE_HDR_WORDS + len;
                if meta_is_learnt(meta) {
                    self.learnt_live = self.learnt_live.saturating_sub(1);
                }
            }
        }

        // Add all surviving new resolvents (those not themselves eliminated by a later var in this round).
        let mut filtered: Vec<u32> = Vec::with_capacity(16);
        for bc in &bve_clauses {
            if bc.deleted || !bc.is_resolvent {
                continue;
            }
            let s = bc.off as usize;
            let cl = &bve_lits[s..s + bc.len as usize];
            filtered.clear();
            let mut sat = false;
            for &l in cl {
                match self.eval(l) {
                    1 => {
                        sat = true;
                        break;
                    }
                    -1 => continue,
                    _ => filtered.push(l),
                }
            }
            if sat {
                continue;
            }
            match filtered.len() {
                0 => {
                    self.ok = false;
                    return;
                }
                1 => {
                    if self.eval(filtered[0]) == 0 {
                        self.enqueue(filtered[0], Reason::DECISION);
                    }
                }
                2 => self.attach_binary_dedup(filtered[0], filtered[1]),
                _ => {
                    let cref = self.arena.len() as u32;
                    self.arena.push(filtered.len() as u32);
                    self.arena.push(pack_meta(0, 0, 0));
                    self.arena.extend_from_slice(&filtered);
                    self.clause_refs.push(cref);
                }
            }
        }

        self.compact_clauses_level0();
        if !self.ok || self.propagate().is_some() {
            self.ok = false;
            return;
        }

        self.bve_rounds += 1;
        let base_delta = if eliminated_now < 8 {
            (20_000u64 << (self.bve_rounds.min(4) as u32)).min(120_000)
        } else {
            (10_000u64 << (self.bve_rounds.min(4) as u32)).min(80_000)
        };
        let delta = (base_delta as f64 * self.cfg.inproc_scale) as u64;
        self.bve_limit = self.conflicts + delta.max(1000);
    }

    // -------------------------------------------------------------------------
    // 7. Bounded Clause Factoring (Kissat 4.0 / BVA Quotient-Matrix Compression)
    // -------------------------------------------------------------------------

    /// Run Bounded Clause Factoring at decision level 0.
    ///
    /// Finds bicliques of irredundant clauses `{(l | Q) : l in L, Q in Q}` (`|L| >= 2, |Q| >= 2`,
    /// net reduction `|L| * |Q| - (|L| + |Q|) >= 1`) and replaces them with `|L|` binary clauses
    /// `(x | l)` and `|Q|` clauses `(~x | Q)` for a fresh internal extension variable `x`.
    ///
    /// Equisatisfiable without any reconstruction-stack entries: every satisfying assignment
    /// restricted to original variables satisfies all original clauses.
    /// Returns the number of fresh extension variables introduced in this round.
    pub(crate) fn run_factor(&mut self) -> usize {
        self.run_factor_impl::<false>()
    }

    pub(crate) fn run_factor_impl<const PROOF: bool>(&mut self) -> usize {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.ok {
            return 0;
        }
        let pre_len = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_len, Some(&cfl));
            }
            self.ok = false;
            return 0;
        }
        if PROOF && self.trail.len() > pre_len {
            self.log_level0_props_and_conflict(pre_len, None);
        }

        let max_total_ext = self.orig_n_vars;
        let already_ext = self.factored_vars as usize;
        if already_ext >= max_total_ext || max_total_ext == 0 {
            self.factor_rounds += 1;
            let base_delta = (40_000u64 << (self.factor_rounds.min(4) as u32)).min(250_000);
            let delta = (base_delta as f64 * self.cfg.inproc_scale) as u64;
            self.factor_limit = self.conflicts + delta.max(2000);
            return 0;
        }
        let round_var_cap = 2000usize.min(max_total_ext - already_ext);
        let tick_limit: u64 = 1_500_000;
        let trace_factor = std::env::var_os("NODUS_TRACE_FACTOR").is_some();

        struct FactorClause {
            lits: Vec<u32>,
            sig: u64,
            deleted: bool,
            /// Original arena cref, `u32::MAX` if binary, `u32::MAX - 1` if newly created.
            orig_cref: u32,
            lrat_id: u64,
        }

        let mut f_clauses: Vec<FactorClause> =
            Vec::with_capacity(self.clause_refs.len() + self.bin_clause_count);
        let mut occ: Vec<Vec<usize>> = vec![Vec::new(); 2 * self.n_vars];
        let mut proof_del_ids: Vec<u64> = Vec::new();
        let mut pos_ids_buf: Vec<u64> = Vec::new();
        let mut rat_lits_buf: Vec<u32> = Vec::new();
        let mut rat_hints_buf: Vec<i64> = Vec::new();

        // Snapshot live binary clauses (`a < b`) touching only unassigned, non-eliminated vars.
        for p in 0..(2 * self.n_vars) as u32 {
            let a = p ^ 1;
            if self.eliminated[(a >> 1) as usize] || self.values[a as usize] != 0 {
                continue;
            }
            for (bi, &b) in self.bin_watches[p as usize].iter().enumerate() {
                if a >= b || self.eliminated[(b >> 1) as usize] || self.values[b as usize] != 0 {
                    continue;
                }
                let lits = vec![a, b];
                let sig = clause_signature(&lits);
                let cid = f_clauses.len();
                let lrat_id = if PROOF { self.bin_ids[p as usize][bi] } else { 0 };
                occ[a as usize].push(cid);
                occ[b as usize].push(cid);
                f_clauses.push(FactorClause {
                    lits,
                    sig,
                    deleted: false,
                    orig_cref: u32::MAX,
                    lrat_id,
                });
            }
        }

        // Snapshot live irredundant long clauses (skipping any touching assigned/eliminated vars).
        for &cref in &self.clause_refs {
            let base = cref as usize;
            let meta = self.arena[base + 1];
            if meta_is_deleted(meta) || meta_is_learnt(meta) {
                continue;
            }
            let len = self.arena[base] as usize;
            if len < 2 {
                continue;
            }
            let start = base + CLAUSE_HDR_WORDS;
            let mut skip = false;
            for k in 0..len {
                let l = self.arena[start + k];
                if self.eliminated[(l >> 1) as usize] || self.values[l as usize] != 0 {
                    skip = true;
                    break;
                }
            }
            if skip {
                continue;
            }
            let mut lits = self.arena[start..start + len].to_vec();
            lits.sort_unstable();
            let sig = clause_signature(&lits);
            let cid = f_clauses.len();
            let lrat_id = if PROOF { self.clause_id(cref) } else { 0 };
            for &l in &lits {
                occ[l as usize].push(cid);
            }
            f_clauses.push(FactorClause {
                lits,
                sig,
                deleted: false,
                orig_cref: cref,
                lrat_id,
            });
        }

        // Build seed queue ordered by occurrence count descending.
        let mut seeds: Vec<(usize, u32)> = Vec::new();
        for l in 0..(2 * self.n_vars) as u32 {
            if self.eliminated[(l >> 1) as usize] || self.values[l as usize] != 0 {
                continue;
            }
            let cnt = occ[l as usize].len();
            if cnt >= 3 {
                seeds.push((cnt, l));
            }
        }
        seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut seed_queue: std::collections::VecDeque<u32> =
            seeds.into_iter().map(|(_, l)| l).collect();

        // Reusable scratch buffers for zero-alloc inner matching.
        let mut partner_stamp: Vec<u32> = vec![0; 2 * self.n_vars];
        let mut partner_bucket: Vec<usize> = vec![usize::MAX; 2 * self.n_vars];
        let mut cur_stamp: u32 = 0;
        let mut seen_partners: Vec<u32> = Vec::with_capacity(64);
        let mut buckets: Vec<Vec<(usize, usize)>> = Vec::with_capacity(64);
        let mut base_rows: Vec<usize> = Vec::with_capacity(256);
        let mut active_rows: Vec<bool> = Vec::with_capacity(256);
        let mut row_cids: Vec<(usize, Vec<usize>)> = Vec::with_capacity(64);
        let mut cid_stamp: Vec<u32> = vec![0; f_clauses.len()];
        let mut cur_cid_stamp: u32 = 0;

        let mut factored_now = 0usize;
        let mut clauses_saved: usize = 0;
        let mut ticks: u64 = 0;

        while let Some(l0) = seed_queue.pop_front() {
            if factored_now >= round_var_cap || ticks >= tick_limit {
                break;
            }
            let l0_idx = l0 as usize;
            if l0_idx >= occ.len()
                || self.eliminated[(l0 >> 1) as usize]
                || self.values[l0_idx] != 0
            {
                continue;
            }
            occ[l0_idx].retain(|&cid| !f_clauses[cid].deleted);
            if occ[l0_idx].len() < 3 {
                continue;
            }

            // Limit rows scanned per seed to stay fast on high-degree literals.
            base_rows.clear();
            base_rows.extend_from_slice(&occ[l0_idx]);
            if base_rows.len() > 256 {
                base_rows.sort_unstable_by_key(|&cid| f_clauses[cid].lits.len());
                base_rows.truncate(256);
            }

            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                partner_stamp.fill(0);
                cur_stamp = 1;
            }
            seen_partners.clear();
            buckets.clear();

            for (row_idx, &c_idx) in base_rows.iter().enumerate() {
                if ticks >= tick_limit {
                    break;
                }
                let d_len = f_clauses[c_idx].lits.len();
                if !(2..=16).contains(&d_len) {
                    continue;
                }
                // Pick the least-occurring literal != l0 in D.
                let mut l_min = u32::MAX;
                let mut min_occ = usize::MAX;
                for &l in &f_clauses[c_idx].lits {
                    if l == l0 {
                        continue;
                    }
                    let o = occ[l as usize].len();
                    if o < min_occ {
                        min_occ = o;
                        l_min = l;
                    }
                }
                if l_min == u32::MAX || min_occ > 256 {
                    continue;
                }
                let d_sig = f_clauses[c_idx].sig;
                ticks += 1;
                for &c2_idx in &occ[l_min as usize] {
                    ticks += 1;
                    if c2_idx == c_idx {
                        continue;
                    }
                    let c2 = &f_clauses[c2_idx];
                    if c2.deleted || c2.lits.len() != d_len {
                        continue;
                    }
                    if (d_sig ^ c2.sig).count_ones() > 2 {
                        continue;
                    }
                    let Some(lp) = single_diff_lit(&f_clauses[c_idx].lits, l0, &c2.lits) else {
                        continue;
                    };
                    if lp == l0 || lp == (l0 ^ 1) {
                        continue;
                    }
                    let lp_idx = lp as usize;
                    if self.values[lp_idx] != 0 || self.eliminated[(lp >> 1) as usize] {
                        continue;
                    }
                    if partner_stamp[lp_idx] != cur_stamp {
                        partner_stamp[lp_idx] = cur_stamp;
                        let b_idx = buckets.len();
                        partner_bucket[lp_idx] = b_idx;
                        seen_partners.push(lp);
                        buckets.push(vec![(row_idx, c2_idx)]);
                    } else {
                        let b = &mut buckets[partner_bucket[lp_idx]];
                        if b.last().is_none_or(|&(r, _)| r != row_idx) {
                            b.push((row_idx, c2_idx));
                        }
                    }
                }
            }

            if seen_partners.is_empty() {
                continue;
            }

            // Step 1 (m = 1 -> 2): pick partner maximizing matched row count (require >= 4 => delta >= 2).
            let mut best_idx = usize::MAX;
            let mut best_cnt = 3usize; // strictly > 3 => n >= 4 => delta >= 2
            for (bi, b) in buckets.iter().enumerate() {
                if b.len() > best_cnt {
                    best_cnt = b.len();
                    best_idx = bi;
                }
            }
            if best_idx == usize::MAX {
                continue;
            }

            let mut used_partner = vec![false; seen_partners.len()];
            used_partner[best_idx] = true;
            let mut l_set: Vec<u32> = vec![l0, seen_partners[best_idx]];
            active_rows.clear();
            active_rows.resize(base_rows.len(), false);
            row_cids.clear();
            for &(r, c2) in &buckets[best_idx] {
                active_rows[r] = true;
                row_cids.push((r, vec![base_rows[r], c2]));
            }

            // Step 2 (m >= 2 -> m + 1): greedily grow L while net clause reduction strictly rises.
            loop {
                let m = l_set.len();
                let n_cur = row_cids.len();
                let delta_cur = (m * n_cur) as isize - (m + n_cur) as isize;
                let mut next_bi = usize::MAX;
                let mut next_cnt = 1usize; // need >= 2
                let mut next_delta = delta_cur;
                for (bi, b) in buckets.iter().enumerate() {
                    if used_partner[bi] || b.len() < 2 {
                        continue;
                    }
                    let mut cnt = 0usize;
                    for &(r, _) in b {
                        if active_rows[r] {
                            cnt += 1;
                        }
                    }
                    if cnt >= 2 {
                        let d = ((m + 1) * cnt) as isize - (m + 1 + cnt) as isize;
                        if d > next_delta || (d == next_delta && next_bi != usize::MAX && cnt > next_cnt) {
                            next_delta = d;
                            next_cnt = cnt;
                            next_bi = bi;
                        }
                    }
                }
                if next_bi == usize::MAX {
                    break;
                }
                used_partner[next_bi] = true;
                l_set.push(seen_partners[next_bi]);
                // Intersect surviving rows with `buckets[next_bi]`.
                let b = &buckets[next_bi];
                let mut b_pos = 0usize;
                let mut keep_w = 0usize;
                for r_i in 0..row_cids.len() {
                    let target_r = row_cids[r_i].0;
                    while b_pos < b.len() && b[b_pos].0 < target_r {
                        b_pos += 1;
                    }
                    if b_pos < b.len() && b[b_pos].0 == target_r {
                        let c2 = b[b_pos].1;
                        row_cids[r_i].1.push(c2);
                        if keep_w != r_i {
                            row_cids.swap(keep_w, r_i);
                        }
                        keep_w += 1;
                    } else {
                        active_rows[target_r] = false;
                    }
                }
                row_cids.truncate(keep_w);
            }

            let m = l_set.len();
            let n_rows = row_cids.len();
            if m < 2 || n_rows < 2 || m * n_rows < m + n_rows + 2 {
                continue;
            }

            // Safety check: verify all m*n matched clauses are distinct and still live.
            cur_cid_stamp = cur_cid_stamp.wrapping_add(1);
            if cur_cid_stamp == 0 {
                cid_stamp.fill(0);
                cur_cid_stamp = 1;
            }
            let mut valid = true;
            'check: for &(_, ref cids) in &row_cids {
                for &cid in cids {
                    if f_clauses[cid].deleted || cid_stamp[cid] == cur_cid_stamp {
                        valid = false;
                        break 'check;
                    }
                    cid_stamp[cid] = cur_cid_stamp;
                }
            }
            if !valid {
                continue;
            }

            // Commit factor: allocate fresh internal extension variable `x`.
            let x = self.alloc_fresh_ext_var();
            let pos_x = x << 1;
            let neg_x = pos_x | 1;
            occ.push(Vec::new());
            occ.push(Vec::new());
            partner_stamp.push(0);
            partner_stamp.push(0);
            partner_bucket.push(usize::MAX);
            partner_bucket.push(usize::MAX);

            // Mark all m*n matched clauses deleted.
            // In PROOF mode, defer arena long-clause deletions to `reduce_db_and_compact::<true>`
            // so each deleted clause ID is emitted exactly once.
            for &(_, ref cids) in &row_cids {
                for &cid in cids {
                    f_clauses[cid].deleted = true;
                    if PROOF && f_clauses[cid].orig_cref >= u32::MAX - 1 {
                        proof_del_ids.push(f_clauses[cid].lrat_id);
                    }
                }
            }

            // Add m binary clauses: (x | l) for each l in L (vacuously RAT on fresh pivot `x`).
            pos_ids_buf.clear();
            for &l in &l_set {
                let pos_id = if PROOF {
                    let id = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause_rat(id, &[pos_x, l], &[]);
                    }
                    pos_ids_buf.push(id);
                    id
                } else {
                    0
                };
                let (a, b) = if pos_x < l { (pos_x, l) } else { (l, pos_x) };
                let lits = vec![a, b];
                let sig = clause_signature(&lits);
                let new_cid = f_clauses.len();
                occ[a as usize].push(new_cid);
                occ[b as usize].push(new_cid);
                f_clauses.push(FactorClause {
                    lits,
                    sig,
                    deleted: false,
                    orig_cref: u32::MAX - 1,
                    lrat_id: pos_id,
                });
                cid_stamp.push(0);
            }

            // Add n quotient clauses: (~x | Q_j) for each Q_j in Q.
            // In LRAT mode, emit RAT step on pivot `neg_x` with witness `-pos_id[i]` paired
            // with original clause ID `orig_id[j][i]` (1-to-1 with `l_set` order).
            for &(r, ref cids) in &row_cids {
                let base_cid = base_rows[r];
                let q_id = if PROOF {
                    rat_lits_buf.clear();
                    rat_lits_buf.push(neg_x);
                    for &l in &f_clauses[base_cid].lits {
                        if l != l0 {
                            rat_lits_buf.push(l);
                        }
                    }
                    rat_hints_buf.clear();
                    debug_assert_eq!(cids.len(), pos_ids_buf.len());
                    for (&pid, &orig_cid) in pos_ids_buf.iter().zip(cids.iter()) {
                        rat_hints_buf.push(-(pid as i64));
                        rat_hints_buf.push(f_clauses[orig_cid].lrat_id as i64);
                    }
                    let id = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause_rat(id, &rat_lits_buf, &rat_hints_buf);
                    }
                    id
                } else {
                    0
                };
                let mut q_lits = Vec::with_capacity(f_clauses[base_cid].lits.len());
                q_lits.push(neg_x);
                for &l in &f_clauses[base_cid].lits {
                    if l != l0 {
                        q_lits.push(l);
                    }
                }
                q_lits.sort_unstable();
                let sig = clause_signature(&q_lits);
                let new_cid = f_clauses.len();
                for &l in &q_lits {
                    occ[l as usize].push(new_cid);
                }
                f_clauses.push(FactorClause {
                    lits: q_lits,
                    sig,
                    deleted: false,
                    orig_cref: u32::MAX - 1,
                    lrat_id: q_id,
                });
                cid_stamp.push(0);
            }

            clauses_saved += m * n_rows - (m + n_rows);
            factored_now += 1;

            // Queue fresh literals and remaining l0 for cascading factoring.
            if occ[neg_x as usize].len() >= 3 {
                seed_queue.push_back(neg_x);
            }
            if occ[l0_idx].iter().filter(|&&cid| !f_clauses[cid].deleted).count() >= 3 {
                seed_queue.push_back(l0);
            }
        }

        if trace_factor {
            eprintln!(
                "  [factor r{} @{}] new_ext={} saved_clauses={} ticks={}",
                self.factor_rounds, self.conflicts, factored_now, clauses_saved, ticks
            );
        }

        if factored_now == 0 {
            self.factor_rounds += 1;
            let base_delta = (25_000u64 << (self.factor_rounds.min(4) as u32)).min(250_000);
            let delta = (base_delta as f64 * self.cfg.inproc_scale) as u64;
            self.factor_limit = self.conflicts + delta.max(2000);
            return 0;
        }

        // Flush deletions back to arena and binary watches.
        let mut del_bins: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        for fc in &f_clauses {
            if !fc.deleted {
                continue;
            }
            if fc.orig_cref == u32::MAX {
                debug_assert_eq!(fc.lits.len(), 2);
                del_bins.insert((fc.lits[0], fc.lits[1]));
            } else if fc.orig_cref < u32::MAX - 1 {
                let cbase = fc.orig_cref as usize;
                self.arena[cbase + 1] |= FLAG_DELETED;
                self.dirty_deleted_words += CLAUSE_HDR_WORDS + self.arena[cbase] as usize;
            }
        }
        if !del_bins.is_empty() {
            let mut total_entries = 0usize;
            for p in 0..(2 * self.n_vars) as u32 {
                let a = p ^ 1;
                let bw = &mut self.bin_watches[p as usize];
                if PROOF {
                    let bi = &mut self.bin_ids[p as usize];
                    let mut w = 0usize;
                    for r in 0..bw.len() {
                        let b = bw[r];
                        let key = if a < b { (a, b) } else { (b, a) };
                        if !del_bins.contains(&key) {
                            bw[w] = b;
                            bi[w] = bi[r];
                            w += 1;
                        }
                    }
                    bw.truncate(w);
                    bi.truncate(w);
                } else {
                    bw.retain(|&b| {
                        let key = if a < b { (a, b) } else { (b, a) };
                        !del_bins.contains(&key)
                    });
                }
                total_entries += bw.len();
            }
            self.bin_clause_count = total_entries / 2;
        }

        // Insert surviving newly created factor clauses.
        for fc in &f_clauses {
            if fc.deleted || fc.orig_cref != (u32::MAX - 1) {
                continue;
            }
            match fc.lits.len() {
                0 => {
                    self.ok = false;
                    return factored_now;
                }
                1 => {
                    if self.eval(fc.lits[0]) == 0 {
                        self.enqueue(fc.lits[0], Reason::DECISION);
                        if PROOF {
                            self.unit_id[(fc.lits[0] >> 1) as usize] = fc.lrat_id;
                        }
                    } else if PROOF {
                        proof_del_ids.push(fc.lrat_id);
                    }
                }
                2 => {
                    if PROOF {
                        if !self.attach_binary_dedup_proof(fc.lits[0], fc.lits[1], fc.lrat_id) {
                            proof_del_ids.push(fc.lrat_id);
                        }
                    } else {
                        self.attach_binary_dedup(fc.lits[0], fc.lits[1]);
                    }
                }
                _ => {
                    let cref = self.arena.len() as u32;
                    self.arena.push(fc.lits.len() as u32);
                    self.arena.push(pack_meta(0, 0, 0));
                    self.arena.extend_from_slice(&fc.lits);
                    if PROOF {
                        Self::push_clause_id_words(&mut self.arena, fc.lrat_id);
                    }
                    self.clause_refs.push(cref);
                }
            }
        }

        if PROOF && !proof_del_ids.is_empty() {
            if let Some(ref mut w) = self.lrat {
                w.delete_clauses(&proof_del_ids);
            }
        }

        self.factored_vars += factored_now as u64;
        if PROOF {
            self.reduce_db_and_compact_inner::<true>(false);
        } else {
            self.compact_clauses_level0();
        }
        if !self.ok {
            return factored_now;
        }
        let pre_len2 = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_len2, Some(&cfl));
            }
            self.ok = false;
            return factored_now;
        }
        if PROOF && self.trail.len() > pre_len2 {
            self.log_level0_props_and_conflict(pre_len2, None);
        }

        self.factor_rounds += 1;
        let base_delta = (12_000u64 << (self.factor_rounds.min(4) as u32)).min(200_000);
        let delta = (base_delta as f64 * self.cfg.inproc_scale) as u64;
        self.factor_limit = self.conflicts + delta.max(2000);
        factored_now
    }

    // -------------------------------------------------------------------------
    // 8. Gate-Based Congruence Closure (AND/OR, XOR, ITE -> SCC/ELS Fixpoint)
    // -------------------------------------------------------------------------

    /// Extract canonical functional gates (`AND`/`OR` arity `2..=6`, `XOR` arity `2..=3`,
    /// `ITE(cond, t, e)`) from irredundant clauses, merge outputs sharing an identical
    /// canonical definition via binary equivalences + Tarjan SCC/ELS, and iterate to fixpoint
    /// (up to 3 passes, bounded by a tick cap).
    ///
    /// Returns the number of variables merged by congruence closure.
    pub(crate) fn run_congruence(&mut self) -> usize {
        self.run_congruence_impl::<false>()
    }

    pub(crate) fn run_congruence_impl<const PROOF: bool>(&mut self) -> usize {
        use std::collections::HashMap;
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

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum GateKey {
            /// `out <=> AND(inputs)` with sorted `inputs` (len `2..=6`).
            /// Handles OR gates via De Morgan (`~out <=> AND(~b_1, ..., ~b_k)`).
            And(Vec<u32>),
            /// `out <=> XOR(vars)` with sorted variable IDs (len `2..=3`) and parity folded
            /// into `out` (`parity == 0`).
            Xor(Vec<u32>),
            /// `out <=> ITE(cond, t, e)` with positive `cond` and positive `t`.
            Ite { cond: u32, t: u32, e: u32 },
        }

        #[derive(Clone)]
        enum GateProof {
            None,
            And {
                imp_ids: Vec<u64>,
                def_id: u64,
            },
            CaseSplit {
                /// Clauses defining this gate as `(lits, lrat_id)`.
                clauses: Vec<(Vec<u32>, u64)>,
                /// Branch literals to split on (len 1 for XOR2/ITE, len 2 for XOR3).
                split_vars: Vec<u32>,
            },
        }

        #[derive(Clone)]
        struct GateEntry {
            out_lit: u32,
            proof: GateProof,
        }

        /// Find the unique clause in `clauses` containing every literal in `must_have`.
        fn find_cl_id(clauses: &[(Vec<u32>, u64)], must_have: &[u32]) -> u64 {
            for (lits, cid) in clauses {
                if must_have.iter().all(|m| lits.contains(m)) {
                    return *cid;
                }
            }
            panic!("congruence LRAT proof clause missing for {:?}", must_have);
        }

        /// Emit RUP proof of `src_out => dst_out` (clause `[~src_out, dst_out]`, or unit `[~src_out]`
        /// when `dst_out == src_out ^ 1`). Returns `(derived_id, temp_ids_to_delete)`.
        fn emit_impl_lrat(
            w: &mut crate::sat_proof::LratWriter,
            next_id: &mut u64,
            src_out: u32,
            src_proof: &GateProof,
            dst_out: u32,
            dst_proof: &GateProof,
        ) -> (u64, Vec<u64>) {
            let mut alloc = || {
                *next_id += 1;
                *next_id
            };
            let target: Vec<u32> = if dst_out == (src_out ^ 1) {
                vec![src_out ^ 1]
            } else {
                vec![src_out ^ 1, dst_out]
            };
            let mut dels = Vec::new();
            match (src_proof, dst_proof) {
                (
                    GateProof::And { imp_ids, .. },
                    GateProof::And { def_id, .. },
                ) => {
                    let mut hints = Vec::with_capacity(imp_ids.len() + 1);
                    hints.extend_from_slice(imp_ids);
                    hints.push(*def_id);
                    let id = alloc();
                    w.add_clause(id, &target, &hints);
                    (id, dels)
                }
                (
                    GateProof::CaseSplit { clauses: sc, split_vars },
                    GateProof::CaseSplit { clauses: dc, .. },
                ) => {
                    let mut cl = target.clone();
                    if split_vars.len() == 1 {
                        let v0 = split_vars[0];
                        let p0 = v0 << 1;
                        let n0 = p0 | 1;
                        // Case 0: assume p0 false (clause contains p0).
                        cl.push(p0);
                        let hs0 = [
                            find_cl_id(sc, &[src_out ^ 1, p0]),
                            find_cl_id(dc, &[dst_out, p0]),
                        ];
                        let t0 = alloc();
                        w.add_clause(t0, &cl, &hs0);
                        dels.push(t0);
                        cl.pop();
                        // Case 1: assume p0 true (clause contains n0).
                        cl.push(n0);
                        let hs1 = [
                            find_cl_id(sc, &[src_out ^ 1, n0]),
                            find_cl_id(dc, &[dst_out, n0]),
                        ];
                        let t1 = alloc();
                        w.add_clause(t1, &cl, &hs1);
                        dels.push(t1);
                        cl.pop();
                        let id = alloc();
                        w.add_clause(id, &target, &[t0, t1]);
                        (id, dels)
                    } else {
                        debug_assert_eq!(split_vars.len(), 2);
                        let p0 = split_vars[0] << 1;
                        let n0 = p0 | 1;
                        let p1 = split_vars[1] << 1;
                        let n1 = p1 | 1;
                        let mut mids = [0u64; 2];
                        for (bi, &l0) in [p0, n0].iter().enumerate() {
                            let mut sub = [0u64; 2];
                            for (bj, &l1) in [p1, n1].iter().enumerate() {
                                let mut c = target.clone();
                                c.push(l0);
                                c.push(l1);
                                let hs = [
                                    find_cl_id(sc, &[src_out ^ 1, l0, l1]),
                                    find_cl_id(dc, &[dst_out, l0, l1]),
                                ];
                                let tid = alloc();
                                w.add_clause(tid, &c, &hs);
                                dels.push(tid);
                                sub[bj] = tid;
                            }
                            let mut c = target.clone();
                            c.push(l0);
                            let mid = alloc();
                            w.add_clause(mid, &c, &sub);
                            dels.push(mid);
                            mids[bi] = mid;
                        }
                        let id = alloc();
                        w.add_clause(id, &target, &mids);
                        (id, dels)
                    }
                }
                _ => unreachable!("mismatched congruence gate proof kinds"),
            }
        }

        let max_passes = 3usize;
        let tick_limit: u64 = 500_000;
        let mut ticks: u64 = 0;
        let mut total_merged = 0usize;

        for _pass in 0..max_passes {
            if !self.ok || ticks >= tick_limit {
                break;
            }
            let n_lits = 2 * self.n_vars;
            let mut clauses: Vec<Vec<u32>> = Vec::new();
            let mut clause_ids: Vec<u64> = Vec::new();
            let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n_lits];

            for &cref in &self.clause_refs {
                let base = cref as usize;
                let meta = self.arena[base + 1];
                if meta_is_deleted(meta) || meta_is_learnt(meta) {
                    continue;
                }
                let len = self.arena[base] as usize;
                if !(3..=7).contains(&len) {
                    continue;
                }
                let start = base + CLAUSE_HDR_WORDS;
                let mut skip = false;
                for k in 0..len {
                    let l = self.arena[start + k];
                    if self.eliminated[(l >> 1) as usize] || self.values[l as usize] != 0 {
                        skip = true;
                        break;
                    }
                }
                if skip {
                    continue;
                }
                let cid = clauses.len();
                let lits = self.arena[start..start + len].to_vec();
                for &l in &lits {
                    occ[l as usize].push(cid);
                }
                clauses.push(lits);
                if PROOF {
                    clause_ids.push(self.clause_id(cref));
                }
            }

            let mut table: HashMap<GateKey, GateEntry> = HashMap::with_capacity(self.n_vars);
            let mut equivs: Vec<(u32, u32)> = Vec::new();
            let mut proof_equivs: Vec<(GateEntry, GateEntry)> = Vec::new();
            let mut proof_contra: Option<(GateEntry, GateEntry)> = None;
            let mut found_contra = false;

            let mut record_gate = |key: GateKey, entry: GateEntry| -> bool {
                if let Some(prev) = table.get(&key) {
                    if prev.out_lit == entry.out_lit {
                        return true;
                    }
                    if prev.out_lit == (entry.out_lit ^ 1) {
                        if PROOF {
                            proof_contra = Some((prev.clone(), entry));
                        }
                        return false; // immediate contradiction: x <=> ~x
                    }
                    equivs.push((prev.out_lit, entry.out_lit));
                    if PROOF {
                        proof_equivs.push((prev.clone(), entry));
                    }
                } else {
                    table.insert(key, entry);
                }
                true
            };

            // 1. AND / OR gates (arity 2..=6) across both output polarities.
            let mut inputs_buf: Vec<u32> = Vec::with_capacity(6);
            for out_lit in 0..n_lits as u32 {
                if ticks >= tick_limit {
                    break;
                }
                let ov = (out_lit >> 1) as usize;
                if self.eliminated[ov] || self.values[out_lit as usize] != 0 {
                    continue;
                }
                let bw = &self.bin_watches[out_lit as usize];
                if bw.len() < 2 {
                    continue;
                }
                for &cid in &occ[out_lit as usize] {
                    ticks += 1;
                    let cl = &clauses[cid];
                    let k = cl.len() - 1;
                    if k > bw.len() {
                        continue;
                    }
                    inputs_buf.clear();
                    let mut ok = true;
                    for &l in cl {
                        if l == out_lit {
                            continue;
                        }
                        let inp = l ^ 1;
                        if !bw.contains(&inp) {
                            ok = false;
                            break;
                        }
                        inputs_buf.push(inp);
                    }
                    if !ok || inputs_buf.len() < 2 {
                        continue;
                    }
                    inputs_buf.sort_unstable();
                    inputs_buf.dedup();
                    if inputs_buf.len() != k
                        || inputs_buf.windows(2).any(|w| w[0] == (w[1] ^ 1))
                    {
                        continue;
                    }
                    let proof = if PROOF {
                        let imp_ids: Vec<u64> = inputs_buf
                            .iter()
                            .map(|&inp| self.find_binary_id(out_lit ^ 1, inp))
                            .collect();
                        GateProof::And {
                            imp_ids,
                            def_id: clause_ids[cid],
                        }
                    } else {
                        GateProof::None
                    };
                    if !record_gate(
                        GateKey::And(inputs_buf.clone()),
                        GateEntry { out_lit, proof },
                    ) {
                        if PROOF {
                            found_contra = true;
                            break;
                        }
                        self.ok = false;
                        return total_merged;
                    }
                }
                if PROOF && found_contra {
                    break;
                }
            }

            // 2. XOR (arity 2..=3) and ITE gates on positive variable representatives.
            for v in 0..self.n_vars {
                if ticks >= tick_limit || (PROOF && found_contra) {
                    break;
                }
                if self.eliminated[v] || self.values[v << 1] != 0 {
                    continue;
                }
                let pos_lit = (v as u32) << 1;
                let neg_lit = pos_lit | 1;
                let pos = &occ[pos_lit as usize];
                let neg = &occ[neg_lit as usize];
                if pos.len() < 2 || neg.len() < 2 {
                    continue;
                }
                if pos.len() > 64 || neg.len() > 64 {
                    continue;
                }
                ticks += (pos.len() + neg.len()) as u64;

                // 2a. 2-input XOR: (v, a, b), (v, ~a, ~b) and (~v, a, ~b), (~v, ~a, b)
                'xor2: for i in 0..pos.len() {
                    if ticks >= tick_limit {
                        break 'xor2;
                    }
                    let p1_id = pos[i];
                    let c1 = &clauses[p1_id];
                    if c1.len() != 3 {
                        continue;
                    }
                    let mut o1 = [0u32; 2];
                    let mut oi = 0;
                    for &l in c1 {
                        if l != pos_lit {
                            o1[oi] = l;
                            oi += 1;
                        }
                    }
                    let (a, b) = (o1[0], o1[1]);
                    if (a >> 1) == (b >> 1) {
                        continue;
                    }
                    ticks += (pos.len() - i) as u64;
                    let Some(p2_id) = pos[(i + 1)..].iter().copied().find(|&pid| {
                        let c = &clauses[pid];
                        c.len() == 3 && c.contains(&(a ^ 1)) && c.contains(&(b ^ 1))
                    }) else {
                        continue;
                    };
                    ticks += neg.len() as u64;
                    let Some(n1_id) = neg.iter().copied().find(|&nid| {
                        let c = &clauses[nid];
                        c.len() == 3 && c.contains(&a) && c.contains(&(b ^ 1))
                    }) else {
                        continue;
                    };
                    ticks += neg.len() as u64;
                    let Some(n2_id) = neg.iter().copied().find(|&nid| {
                        let c = &clauses[nid];
                        c.len() == 3 && c.contains(&(a ^ 1)) && c.contains(&b)
                    }) else {
                        continue;
                    };
                    let parity = ((a & 1) ^ (b & 1) ^ 1) as u8;
                    let out = if parity == 1 { neg_lit } else { pos_lit };
                    let mut vs = vec![a >> 1, b >> 1];
                    vs.sort_unstable();
                    let proof = if PROOF {
                        GateProof::CaseSplit {
                            clauses: vec![
                                (clauses[p1_id].clone(), clause_ids[p1_id]),
                                (clauses[p2_id].clone(), clause_ids[p2_id]),
                                (clauses[n1_id].clone(), clause_ids[n1_id]),
                                (clauses[n2_id].clone(), clause_ids[n2_id]),
                            ],
                            split_vars: vec![vs[0]],
                        }
                    } else {
                        GateProof::None
                    };
                    if !record_gate(GateKey::Xor(vs), GateEntry { out_lit: out, proof }) {
                        if PROOF {
                            found_contra = true;
                            break 'xor2;
                        }
                        self.ok = false;
                        return total_merged;
                    }
                    break 'xor2;
                }
                if PROOF && found_contra {
                    break;
                }

                // 2b. ITE: (~s, ~t, v), (s, ~e, v), (~s, t, ~v), (s, e, ~v)
                // Guard against worst-case O(pos^2 * neg^2) blowup (Kissat 4.0.4 lesson).
                if ticks < tick_limit && pos.len() * neg.len() <= 256 {
                'ite: for &p1 in pos {
                    if ticks >= tick_limit {
                        break 'ite;
                    }
                    let c1 = &clauses[p1];
                    if c1.len() != 3 {
                        continue;
                    }
                    let mut pair = [0u32; 2];
                    let mut pi = 0;
                    for &l in c1 {
                        if l != pos_lit {
                            pair[pi] = l;
                            pi += 1;
                        }
                    }
                    for &(ns, nt) in &[(pair[0], pair[1]), (pair[1], pair[0])] {
                        let s = ns ^ 1;
                        let t = nt ^ 1;
                        ticks += neg.len() as u64;
                        let Some(n1_id) = neg.iter().copied().find(|&nid| {
                            let c = &clauses[nid];
                            c.len() == 3 && c.contains(&ns) && c.contains(&t)
                        }) else {
                            continue;
                        };
                        for &p2 in pos {
                            if ticks >= tick_limit {
                                break 'ite;
                            }
                            ticks += 1;
                            if p2 == p1 {
                                continue;
                            }
                            let c2 = &clauses[p2];
                            if c2.len() != 3 || !c2.contains(&s) {
                                continue;
                            }
                            let Some(ne) = c2.iter().copied().find(|&l| l != pos_lit && l != s)
                            else {
                                continue;
                            };
                            let e = ne ^ 1;
                            if (s >> 1) == (t >> 1)
                                || (s >> 1) == (e >> 1)
                                || (t >> 1) == (e >> 1)
                            {
                                continue;
                            }
                            ticks += neg.len() as u64;
                            let Some(n2_id) = neg.iter().copied().find(|&nid| {
                                let c = &clauses[nid];
                                c.len() == 3 && c.contains(&s) && c.contains(&e)
                            }) else {
                                continue;
                            };
                            let mut cond = s;
                            let mut tv = t;
                            let mut ev = e;
                            let mut out = pos_lit;
                            if (cond & 1) != 0 {
                                cond ^= 1;
                                std::mem::swap(&mut tv, &mut ev);
                            }
                            if (tv & 1) != 0 {
                                out ^= 1;
                                tv ^= 1;
                                ev ^= 1;
                            }
                            let proof = if PROOF {
                                GateProof::CaseSplit {
                                    clauses: vec![
                                        (clauses[p1].clone(), clause_ids[p1]),
                                        (clauses[n1_id].clone(), clause_ids[n1_id]),
                                        (clauses[p2].clone(), clause_ids[p2]),
                                        (clauses[n2_id].clone(), clause_ids[n2_id]),
                                    ],
                                    split_vars: vec![cond >> 1],
                                }
                            } else {
                                GateProof::None
                            };
                            if !record_gate(
                                GateKey::Ite { cond, t: tv, e: ev },
                                GateEntry { out_lit: out, proof },
                            ) {
                                if PROOF {
                                    found_contra = true;
                                    break 'ite;
                                }
                                self.ok = false;
                                return total_merged;
                            }
                            break 'ite;
                        }
                    }
                }
                }
                if PROOF && found_contra {
                    break;
                }

                // 2c. 3-input XOR: 4 len-4 clauses in pos and 4 in neg (8-bit truth table)
                if ticks < tick_limit && pos.len() >= 4 && neg.len() >= 4 {
                    'xor3: for &p0 in pos {
                        if ticks >= tick_limit {
                            break 'xor3;
                        }
                        let c0 = &clauses[p0];
                        if c0.len() != 4 {
                            continue;
                        }
                        ticks += (pos.len() + neg.len()) as u64;
                        let mut vars = [0u32; 3];
                        let mut vi = 0;
                        let mut base_pol = 0u32;
                        for &l in c0 {
                            if l != pos_lit {
                                vars[vi] = l >> 1;
                                base_pol ^= l & 1;
                                vi += 1;
                            }
                        }
                        if vars[0] == vars[1] || vars[0] == vars[2] || vars[1] == vars[2] {
                            continue;
                        }
                        let mut pos_mask = 0u8;
                        let mut neg_mask = 0u8;
                        let mut g_cids: Vec<(Vec<u32>, u64)> = if PROOF {
                            Vec::with_capacity(8)
                        } else {
                            Vec::new()
                        };
                        for &pid in pos {
                            let c = &clauses[pid];
                            if c.len() != 4 {
                                continue;
                            }
                            let mut cnt = 0;
                            let mut pol = 0u32;
                            let mut bits = 0u8;
                            for &l in c {
                                if l != pos_lit {
                                    if let Some(idx) = vars.iter().position(|&vv| vv == (l >> 1)) {
                                        cnt += 1;
                                        pol ^= l & 1;
                                        bits |= ((l & 1) as u8) << idx;
                                    }
                                }
                            }
                            if cnt == 3 && pol == base_pol {
                                if PROOF && (pos_mask & (1u8 << bits)) == 0 {
                                    g_cids.push((c.clone(), clause_ids[pid]));
                                }
                                pos_mask |= 1u8 << bits;
                            }
                        }
                        if pos_mask.count_ones() != 4 {
                            continue;
                        }
                        for &nid in neg {
                            let c = &clauses[nid];
                            if c.len() != 4 {
                                continue;
                            }
                            let mut cnt = 0;
                            let mut pol = 0u32;
                            let mut bits = 0u8;
                            for &l in c {
                                if l != neg_lit {
                                    if let Some(idx) = vars.iter().position(|&vv| vv == (l >> 1)) {
                                        cnt += 1;
                                        pol ^= l & 1;
                                        bits |= ((l & 1) as u8) << idx;
                                    }
                                }
                            }
                            if cnt == 3 && pol == (base_pol ^ 1) {
                                if PROOF && (neg_mask & (1u8 << bits)) == 0 {
                                    g_cids.push((c.clone(), clause_ids[nid]));
                                }
                                neg_mask |= 1u8 << bits;
                            }
                        }
                        if (pos_mask | neg_mask) == 0xFF {
                            let parity = (base_pol ^ 1) as u8;
                            let out = if parity == 1 { neg_lit } else { pos_lit };
                            vars.sort_unstable();
                            let proof = if PROOF {
                                GateProof::CaseSplit {
                                    clauses: g_cids,
                                    split_vars: vec![vars[0], vars[1]],
                                }
                            } else {
                                GateProof::None
                            };
                            if !record_gate(
                                GateKey::Xor(vars.to_vec()),
                                GateEntry { out_lit: out, proof },
                            ) {
                                if PROOF {
                                    found_contra = true;
                                    break 'xor3;
                                }
                                self.ok = false;
                                return total_merged;
                            }
                            break 'xor3;
                        }
                    }
                }
            }

            if PROOF {
                if let Some((e1, e2)) = proof_contra {
                    let mut next_id = self.lrat.as_ref().map_or(0, |w| w.last_id());
                    if let Some(ref mut w) = self.lrat {
                        let (u_neg, d1) = emit_impl_lrat(w, &mut next_id, e1.out_lit, &e1.proof, e2.out_lit, &e2.proof);
                        let (u_pos, d2) = emit_impl_lrat(w, &mut next_id, e2.out_lit, &e2.proof, e1.out_lit, &e1.proof);
                        next_id += 1;
                        w.add_clause(next_id, &[], &[u_neg, u_pos]);
                        if !d1.is_empty() { w.delete_clauses(&d1); }
                        if !d2.is_empty() { w.delete_clauses(&d2); }
                    }
                    // Keep solver's monotonic clause ID allocator synchronized.
                    self.sync_clause_id(next_id);
                    self.lrat_empty_emitted = true;
                    self.ok = false;
                    self.congruent_merged += total_merged.max(1) as u64;
                    return total_merged;
                }
                if proof_equivs.is_empty() {
                    break;
                }
                let mut next_id = self.lrat.as_ref().map_or(0, |w| w.last_id());
                let mut emitted_pairs: Vec<(u32, u32, u64, u64)> = Vec::with_capacity(proof_equivs.len());
                let mut all_dels: Vec<u64> = Vec::new();
                if let Some(ref mut w) = self.lrat {
                    for (e1, e2) in &proof_equivs {
                        let (id_ab, d1) = emit_impl_lrat(w, &mut next_id, e1.out_lit, &e1.proof, e2.out_lit, &e2.proof);
                        let (id_ba, d2) = emit_impl_lrat(w, &mut next_id, e2.out_lit, &e2.proof, e1.out_lit, &e1.proof);
                        all_dels.extend_from_slice(&d1);
                        all_dels.extend_from_slice(&d2);
                        emitted_pairs.push((e1.out_lit, e2.out_lit, id_ab, id_ba));
                    }
                    if !all_dels.is_empty() {
                        w.delete_clauses(&all_dels);
                    }
                }
                // Sync solver's clause ID counter with `next_id`.
                self.sync_clause_id(next_id);
                let mut unused_ids = Vec::new();
                for (a, b, id_ab, id_ba) in emitted_pairs {
                    let added_ab = self.attach_binary_dedup_proof(a ^ 1, b, id_ab);
                    let added_ba = self.attach_binary_dedup_proof(b ^ 1, a, id_ba);
                    if !added_ab {
                        unused_ids.push(id_ab);
                    }
                    if !added_ba {
                        unused_ids.push(id_ba);
                    }
                    if added_ab || added_ba {
                        total_merged += 1;
                    }
                }
                if !unused_ids.is_empty() {
                    if let Some(ref mut w) = self.lrat {
                        w.delete_clauses(&unused_ids);
                    }
                }
                let pre_len = self.trail.len();
                if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                    self.log_level0_props_and_conflict(pre_len, Some(&cfl));
                    self.ok = false;
                    self.congruent_merged += total_merged as u64;
                    return total_merged;
                }
                if self.trail.len() > pre_len {
                    self.log_level0_props_and_conflict(pre_len, None);
                }
                let merged = self.inproc_tarjan_scc_impl::<true>();
                if !self.ok {
                    self.congruent_merged += total_merged as u64;
                    return total_merged;
                }
                total_merged += merged;
                if merged > 0 {
                    let pre_p = self.trail.len();
                    if let Some(cfl) = self.propagate_inner::<false, true>(u32::MAX) {
                        self.log_level0_props_and_conflict(pre_p, Some(&cfl));
                        self.ok = false;
                        self.congruent_merged += total_merged as u64;
                        return total_merged;
                    }
                    if self.trail.len() > pre_p {
                        self.log_level0_props_and_conflict(pre_p, None);
                    }
                }
                self.reduce_db_and_compact_inner::<true>(false);
                if !self.ok {
                    self.congruent_merged += total_merged as u64;
                    return total_merged;
                }
                let pre_p2 = self.trail.len();
                if let Some(cfl) = self.propagate_inner::<false, true>(u32::MAX) {
                    self.log_level0_props_and_conflict(pre_p2, Some(&cfl));
                    self.ok = false;
                    self.congruent_merged += total_merged as u64;
                    return total_merged;
                }
                if self.trail.len() > pre_p2 {
                    self.log_level0_props_and_conflict(pre_p2, None);
                }
                if merged == 0 {
                    break;
                }
                continue;
            }

            if equivs.is_empty() {
                break;
            }

            // Inject discovered equivalence binary clauses `(~a | b)` and `(a | ~b)` and run SCC.
            for (a, b) in equivs {
                self.attach_binary_dedup(a ^ 1, b);
                self.attach_binary_dedup(b ^ 1, a);
            }
            if self.propagate().is_some() {
                self.ok = false;
                self.congruent_merged += total_merged as u64;
                return total_merged;
            }
            let merged = self.inproc_tarjan_scc();
            if !self.ok {
                self.congruent_merged += total_merged as u64;
                return total_merged;
            }
            total_merged += merged;
            if merged > 0 && self.propagate().is_some() {
                self.ok = false;
                self.congruent_merged += total_merged as u64;
                return total_merged;
            }
            self.compact_clauses_level0();
            if !self.ok || self.propagate().is_some() {
                self.ok = false;
                self.congruent_merged += total_merged as u64;
                return total_merged;
            }
            if merged == 0 {
                break;
            }
        }

        self.congruent_merged += total_merged as u64;
        total_merged
    }
}

/// Given two sorted slices `d1` and `d2` of equal length where `l0` appears in `d1`,
/// returns `Some(l')` iff `d1 \ {l0} == d2 \ {l'}` (exact single-literal difference).
#[inline]
fn single_diff_lit(d1: &[u32], l0: u32, d2: &[u32]) -> Option<u32> {
    let n = d1.len();
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped_l0 = false;
    let mut found: Option<u32> = None;
    while i < n && j < n {
        let a = d1[i];
        if a == l0 {
            skipped_l0 = true;
            i += 1;
            continue;
        }
        let b = d2[j];
        if a == b {
            i += 1;
            j += 1;
        } else if a > b {
            if found.is_some() {
                return None;
            }
            found = Some(b);
            j += 1;
        } else {
            return None;
        }
    }
    if !skipped_l0 {
        if i < n && d1[i] == l0 {
            i += 1;
        } else {
            return None;
        }
    }
    if i != n {
        return None;
    }
    while j < n {
        if found.is_some() {
            return None;
        }
        found = Some(d2[j]);
        j += 1;
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sat_core::{Lit, SolveBudget, SolveStatus, SolverConfig};

    #[test]
    fn test_run_factor_explicit_4x5_biclique() {
        let mut cfg = SolverConfig::default();
        cfg.enable_factor = true;
        let mut s = Solver::new(14, cfg);
        let mut orig_clauses: Vec<Vec<Lit>> = Vec::new();
        // L = {0, 1, 2, 3}, Q = {(4, ~5), (6, ~7), (8, ~9), (10, ~11), (12, ~13)}
        for i in 0..4u32 {
            for j in 0..5u32 {
                let cl = vec![
                    Lit::from_var(i, false),
                    Lit::from_var(4 + 2 * j, false),
                    Lit::from_var(5 + 2 * j, true),
                ];
                s.add_clause(&cl);
                orig_clauses.push(cl);
            }
        }
        assert_eq!(s.clause_refs.len(), 20);
        let factored = s.run_factor();
        assert_eq!(factored, 1, "expected exactly 1 factored extension variable");
        assert_eq!(s.stats().factored_vars, 1);
        assert_eq!(s.num_vars(), 14, "external num_vars() must remain 14");
        assert_eq!(s.n_vars, 15, "internal n_vars must include the 1 fresh ext var");
        assert_eq!(s.bin_clause_count, 4, "expected 4 binary clauses (x | l)");
        assert_eq!(s.clause_refs.len(), 5, "expected 5 quotient clauses (~x | Q_j)");

        // Adding a new external variable ID 14 must NOT collide with internal ext var 14!
        let new_ext_cl = vec![Lit::from_var(14, false)];
        s.add_clause(&new_ext_cl);
        orig_clauses.push(new_ext_cl);
        assert_eq!(s.num_vars(), 15);
        assert_eq!(s.n_vars, 16);

        let st = s.solve(SolveBudget::default());
        assert_eq!(st, SolveStatus::Sat);
        for cl in &orig_clauses {
            assert!(cl.iter().any(|&l| s.value(l) == Some(true)), "clause violated");
        }
    }

    #[test]
    fn test_run_factor_unsat_biclique() {
        let mut s = Solver::new(10, SolverConfig::default());
        // L = {0, 1, 2}, Q = {3, 4, 5, 6}: 3x4 = 12 binary clauses -> 3 + 4 = 7
        for i in 0..3u32 {
            for j in 3..7u32 {
                s.add_clause(&[Lit::from_var(i, false), Lit::from_var(j, false)]);
            }
        }
        assert_eq!(s.bin_clause_count, 12);
        let factored = s.run_factor();
        assert_eq!(factored, 1);
        assert_eq!(s.bin_clause_count, 7);

        // Negate all L and one Q -> UNSAT!
        for i in 0..3u32 {
            s.add_clause(&[Lit::from_var(i, true)]);
        }
        s.add_clause(&[Lit::from_var(3, true)]);
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    }

    #[test]
    fn test_bug1_restore_eliminated_var_preserves_factored_ext_var() {
        let mut cfg = SolverConfig::default();
        cfg.enable_factor = true;
        cfg.enable_bve = true;
        let mut s = Solver::new(14, cfg);
        // 4x5 biclique: L = {0..4}, Q = {(4, ~5), (6, ~7), (8, ~9), (10, ~11), (12, ~13)}.
        for i in 0..4u32 {
            for j in 0..5u32 {
                s.add_clause(&[
                    Lit::pos(i),
                    Lit::pos(4 + 2 * j),
                    Lit::neg(5 + 2 * j),
                ]);
            }
        }
        assert_eq!(s.run_factor(), 1);
        assert_eq!(s.num_vars(), 14);
        assert_eq!(s.n_vars, 15);
        assert_eq!(s.ext_to_int.len(), 14);

        // Freeze every original var except 0 so BVE eliminates ONLY var 0 (whose recon
        // clause `(0 | x)` references internal extension var `x = 14`).
        for v in 1..14u32 {
            s.freeze_var(v);
        }
        s.run_bve();
        assert!(s.eliminated[0], "expected var 0 to be eliminated by BVE");

        // Restoring var 0 must use internal literals and NOT remap `x = 14` or grow `orig_n_vars`.
        s.freeze_var(0);
        assert_eq!(s.num_vars(), 14);
        assert_eq!(s.n_vars, 15);
        assert_eq!(s.ext_to_int.len(), 14);

        // Force all L false and Q_0 false -> strictly UNSAT only if `x = 14` stayed connected.
        for i in 0..4u32 {
            s.add_clause(&[Lit::neg(i)]);
        }
        s.add_clause(&[Lit::neg(4)]);
        s.add_clause(&[Lit::pos(5)]);
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    }

    #[test]
    fn test_run_congruence_and_xor_ite_duplicates() {
        let mut cfg = SolverConfig::default();
        cfg.enable_congruence = true;
        let mut s = Solver::new(10, cfg);
        let mut orig: Vec<Vec<Lit>> = Vec::new();
        let mut push = |cl: Vec<Lit>| {
            s.add_clause(&cl);
            orig.push(cl);
        };

        let a = Lit::pos(0);
        let b = Lit::pos(1);
        let c = Lit::pos(2);
        // Duplicate AND: g1 = a & b, g2 = a & b
        let g1 = Lit::pos(3);
        let g2 = Lit::pos(4);
        for g in [g1, g2] {
            push(vec![g, !a, !b]);
            push(vec![!g, a]);
            push(vec![!g, b]);
        }
        // Duplicate XOR (with opposite output polarity!): x1 = a ^ b, x2 = ~(a ^ b)
        let x1 = Lit::pos(5);
        let x2 = Lit::pos(6);
        // x1 <=> a ^ b
        push(vec![x1, a, !b]);
        push(vec![x1, !a, b]);
        push(vec![!x1, a, b]);
        push(vec![!x1, !a, !b]);
        // x2 <=> ~(a ^ b)
        push(vec![x2, a, b]);
        push(vec![x2, !a, !b]);
        push(vec![!x2, a, !b]);
        push(vec![!x2, !a, b]);
        // Duplicate ITE (with negated condition!): m1 = ITE(c, a, b), m2 = ITE(~c, b, a)
        let m1 = Lit::pos(7);
        let m2 = Lit::pos(8);
        // m1 <=> ITE(c, a, b)
        push(vec![!c, !a, m1]);
        push(vec![c, !b, m1]);
        push(vec![!c, a, !m1]);
        push(vec![c, b, !m1]);
        // m2 <=> ITE(~c, b, a)
        push(vec![c, !b, m2]);
        push(vec![!c, !a, m2]);
        push(vec![c, b, !m2]);
        push(vec![!c, a, !m2]);

        let merged = s.run_congruence();
        assert!(merged >= 3, "expected >= 3 congruence merges (AND, XOR, ITE), got {}", merged);
        assert_eq!(s.stats().congruent_merged, merged as u64);

        let st = s.solve(SolveBudget::default());
        assert_eq!(st, SolveStatus::Sat);
        for cl in &orig {
            assert!(cl.iter().any(|&l| s.value(l) == Some(true)), "original clause violated");
        }

        // Assert g1 != g2 -> must be UNSAT!
        s.add_clause(&[g1, g2]);
        s.add_clause(&[!g1, !g2]);
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    }

    #[test]
    fn test_run_congruence_contradiction_unsat() {
        let mut s = Solver::new(5, SolverConfig::default());
        let a = Lit::pos(0);
        let b = Lit::pos(1);
        let g1 = Lit::pos(2);
        let g2 = Lit::pos(3);
        // g1 = a & b, g2 = a & b, then force g1 != g2 via binary clauses
        for g in [g1, g2] {
            s.add_clause(&[g, !a, !b]);
            s.add_clause(&[!g, a]);
            s.add_clause(&[!g, b]);
        }
        s.add_clause(&[g1, g2]);
        s.add_clause(&[!g1, !g2]);
        let _ = s.run_congruence();
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    }

    #[test]
    fn test_selector_probe_derives_unit() {
        let mut s = Solver::new(16, SolverConfig::default());
        let sel = Lit::pos(0);
        let a = Lit::pos(1);
        let b = Lit::pos(2);
        // Under sel = true: (~sel | a) sets a=true, then (~sel | ~a | b) & (~sel | ~a | ~b) conflict.
        s.add_clause(&[!sel, a]);
        s.add_clause(&[!sel, !a, b]);
        s.add_clause(&[!sel, !a, !b]);
        // Conditional equivalence pairs (~sel | x | y), (~sel | ~x | ~y) so sel is a strong
        // polarized ternary selector (tneg = 14, tpos = 0).
        for i in 0..6u32 {
            let x = Lit::pos(3 + 2 * i);
            let y = Lit::pos(4 + 2 * i);
            s.add_clause(&[!sel, x, y]);
            s.add_clause(&[!sel, !x, !y]);
        }
        s.compute_formula_profile();
        assert!(s.profile_ternary_ratio >= 0.8);
        let cands = s.selector_probe_candidates(16, 16);
        assert_eq!(cands.first().copied(), Some(0));

        s.inproc_probe_hbr();
        assert!(s.probe_units >= 1);
        assert_eq!(s.eval(0), -1, "selector var 0 must be forced false by probing");
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
    }
}

/// Resolve `c_pos` (containing `pos_lit`) and `c_neg` (containing `neg_lit`).
/// Returns `true` if the resolvent is non-tautological (written into `out`), `false` if tautology.
fn resolve_pair(
    c_pos: &[u32],
    c_neg: &[u32],
    pos_lit: u32,
    neg_lit: u32,
    out: &mut Vec<u32>,
) -> bool {
    out.clear();
    for &l in c_pos {
        if l != pos_lit {
            out.push(l);
        }
    }
    for &l in c_neg {
        if l != neg_lit {
            if out.contains(&(l ^ 1)) {
                return false; // tautology
            }
            if !out.contains(&l) {
                out.push(l);
            }
        }
    }
    out.sort_unstable();
    true
}

/// Detect functional gate definitions for variable `v` (`pos_lit = +v`, `neg_lit = -v`):
/// - AND gate: `(v, ~a_1, ..., ~a_k)` + binary clauses `(~v, a_i)` (and dual)
/// - XOR gate: 4 ternary clauses encoding `v <=> a ^ b`
/// - ITE gate: 4 ternary clauses encoding `v <=> (s ? t : e)`
///
/// Returns `Some((gate_pos_cids, gate_neg_cids))` if a gate is found.
fn detect_gate<'a, F>(
    pos_lit: u32,
    neg_lit: u32,
    pos: &[usize],
    neg: &[usize],
    get_lits: F,
) -> Option<(Vec<usize>, Vec<usize>)>
where
    F: Fn(usize) -> &'a [u32],
{
    // 0. Equivalence gate: `v <=> a`
    //    pos: (v, ~a), neg: (~v, a)
    for &pcid in pos {
        let pl = get_lits(pcid);
        if pl.len() != 2 {
            continue;
        }
        let other = if pl[0] == pos_lit { pl[1] } else { pl[0] };
        let target = other ^ 1;
        if let Some(&ncid) = neg.iter().find(|&&nid| {
            let nl = get_lits(nid);
            nl.len() == 2 && (nl[0] == target || nl[1] == target)
        }) {
            return Some((vec![pcid], vec![ncid]));
        }
    }

    // 1. AND gate: `v <=> a_1 & ... & a_k`
    //    One clause in `pos`: (v, ~a_1, ..., ~a_k)
    //    k binary clauses in `neg`: (~v, a_i)
    for &pcid in pos {
        let cl = get_lits(pcid);
        if cl.len() < 3 {
            continue;
        }
        let mut g_neg = Vec::with_capacity(cl.len() - 1);
        let mut all_found = true;
        for &l in cl {
            if l == pos_lit {
                continue;
            }
            let target = l ^ 1;
            if let Some(&ncid) = neg.iter().find(|&&nid| {
                let nl = get_lits(nid);
                nl.len() == 2 && (nl[0] == target || nl[1] == target)
            }) {
                g_neg.push(ncid);
            } else {
                all_found = false;
                break;
            }
        }
        if all_found {
            return Some((vec![pcid], g_neg));
        }
    }

    // 2. Dual AND gate (OR gate): `~v <=> a_1 & ... & a_k`
    for &ncid in neg {
        let cl = get_lits(ncid);
        if cl.len() < 3 {
            continue;
        }
        let mut g_pos = Vec::with_capacity(cl.len() - 1);
        let mut all_found = true;
        for &l in cl {
            if l == neg_lit {
                continue;
            }
            let target = l ^ 1;
            if let Some(&pcid) = pos.iter().find(|&&pid| {
                let pl = get_lits(pid);
                pl.len() == 2 && (pl[0] == target || pl[1] == target)
            }) {
                g_pos.push(pcid);
            } else {
                all_found = false;
                break;
            }
        }
        if all_found {
            return Some((g_pos, vec![ncid]));
        }
    }

    // 3. 2-input XOR gate: 2 ternary clauses in `pos` and 2 ternary clauses in `neg`
    //    over the same pair of variables {a, b}:
    //    pos: (v, a, ~b) and (v, ~a, b)
    //    neg: (~v, a, b) and (~v, ~a, ~b)
    if pos.len() >= 2 && neg.len() >= 2 {
        for i in 0..pos.len() {
            let c1 = get_lits(pos[i]);
            if c1.len() != 3 {
                continue;
            }
            let mut others1 = [0u32; 2];
            let mut oi = 0;
            for &l in c1 {
                if l != pos_lit {
                    others1[oi] = l;
                    oi += 1;
                }
            }
            let (a, b) = (others1[0], others1[1]);
            // Look for partner in `pos`: (v, ~a, ~b)
            let p2 = pos[(i + 1)..].iter().copied().find(|&pid| {
                let c = get_lits(pid);
                c.len() == 3 && c.contains(&(a ^ 1)) && c.contains(&(b ^ 1))
            });
            if let Some(p2_cid) = p2 {
                // Look for (~v, a, ~b) and (~v, ~a, b) in `neg`
                let n1 = neg.iter().copied().find(|&nid| {
                    let c = get_lits(nid);
                    c.len() == 3 && c.contains(&a) && c.contains(&(b ^ 1))
                });
                let n2 = neg.iter().copied().find(|&nid| {
                    let c = get_lits(nid);
                    c.len() == 3 && c.contains(&(a ^ 1)) && c.contains(&b)
                });
                if let (Some(n1_cid), Some(n2_cid)) = (n1, n2) {
                    return Some((vec![pos[i], p2_cid], vec![n1_cid, n2_cid]));
                }
            }
        }
    }

    // 4. ITE gate: `v <=> if s then t else e`
    //    pos: (~s, ~t, v) and (s, ~e, v)
    //    neg: (~s, t, ~v) and (s, e, ~v)
    if pos.len() >= 2 && neg.len() >= 2 {
        for &p1 in pos {
            let c1 = get_lits(p1);
            if c1.len() != 3 {
                continue;
            }
            let mut pair = [0u32; 2];
            let mut pi = 0;
            for &l in c1 {
                if l != pos_lit {
                    pair[pi] = l;
                    pi += 1;
                }
            }
            // Try each of the 2 literals as `~s` and the other as `~t`.
            for &(ns, nt) in &[(pair[0], pair[1]), (pair[1], pair[0])] {
                let s = ns ^ 1;
                let t = nt ^ 1;
                let n1 = neg.iter().copied().find(|&nid| {
                    let c = get_lits(nid);
                    c.len() == 3 && c.contains(&ns) && c.contains(&t)
                });
                let Some(n1_cid) = n1 else {
                    continue;
                };
                // Find p2 = (s, ~e, v) and n2 = (s, e, ~v).
                for &p2 in pos {
                    if p2 == p1 {
                        continue;
                    }
                    let c2 = get_lits(p2);
                    if c2.len() != 3 || !c2.contains(&s) {
                        continue;
                    }
                    let ne = c2.iter().copied().find(|&l| l != pos_lit && l != s);
                    let Some(ne_lit) = ne else {
                        continue;
                    };
                    let e = ne_lit ^ 1;
                    let n2 = neg.iter().copied().find(|&nid| {
                        nid != n1_cid && {
                            let c = get_lits(nid);
                            c.len() == 3 && c.contains(&s) && c.contains(&e)
                        }
                    });
                    if let Some(n2_cid) = n2 {
                        return Some((vec![p1, p2], vec![n1_cid, n2_cid]));
                    }
                }
            }
        }
    }

    // 5. 3-input XOR gate: `v <=> a ^ b ^ c` (4 clauses of len 4 in `pos` and 4 in `neg`)
    if pos.len() >= 4 && neg.len() >= 4 {
        for &p0 in pos {
            let c0 = get_lits(p0);
            if c0.len() != 4 {
                continue;
            }
            let mut vars = [0u32; 3];
            let mut vi = 0;
            let mut base_pol = 0u32;
            for &l in c0 {
                if l != pos_lit {
                    vars[vi] = l >> 1;
                    base_pol ^= l & 1;
                    vi += 1;
                }
            }
            if vars[0] == vars[1] || vars[0] == vars[2] || vars[1] == vars[2] {
                continue;
            }
            let mut g_pos = Vec::with_capacity(4);
            let mut g_neg = Vec::with_capacity(4);
            let mut pos_mask = 0u8;
            let mut neg_mask = 0u8;
            for &pid in pos {
                let c = get_lits(pid);
                if c.len() != 4 {
                    continue;
                }
                let mut cnt = 0;
                let mut pol = 0u32;
                let mut bits = 0u8;
                for &l in c {
                    if l != pos_lit {
                        if let Some(pos_idx) = vars.iter().position(|&vv| vv == (l >> 1)) {
                            cnt += 1;
                            pol ^= l & 1;
                            bits |= ((l & 1) as u8) << pos_idx;
                        }
                    }
                }
                if cnt == 3 && pol == base_pol && (pos_mask & (1u8 << bits)) == 0 {
                    pos_mask |= 1u8 << bits;
                    g_pos.push(pid);
                    if g_pos.len() == 4 {
                        break;
                    }
                }
            }
            if g_pos.len() != 4 {
                continue;
            }
            for &nid in neg {
                let c = get_lits(nid);
                if c.len() != 4 {
                    continue;
                }
                let mut cnt = 0;
                let mut pol = 0u32;
                let mut bits = 0u8;
                for &l in c {
                    if l != neg_lit {
                        if let Some(pos_idx) = vars.iter().position(|&vv| vv == (l >> 1)) {
                            cnt += 1;
                            pol ^= l & 1;
                            bits |= ((l & 1) as u8) << pos_idx;
                        }
                    }
                }
                if cnt == 3 && pol == (base_pol ^ 1) && (neg_mask & (1u8 << bits)) == 0 {
                    neg_mask |= 1u8 << bits;
                    g_neg.push(nid);
                    if g_neg.len() == 4 {
                        break;
                    }
                }
            }
            if g_neg.len() == 4 && (pos_mask | neg_mask) == 0xFF {
                return Some((g_pos, g_neg));
            }
        }
    }

    None
}

#[cfg(test)]
mod vivify_lrat_tests {
    use super::*;
    use crate::sat_core::{Lit, SolverConfig};
    use crate::sat_proof::LratWriter;
    use std::env;
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct MemBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for MemBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn verify_with_ext_lrat_check(n_vars: usize, clauses: &[Vec<Lit>], proof: &str, tag: &str) {
        let last_line = proof
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .expect("expected non-empty LRAT proof");
        let toks: Vec<&str> = last_line.split_whitespace().collect();
        assert_eq!(toks.get(1), Some(&"0"), "last LRAT line must be empty clause, got '{last_line}'");

        let home = match env::var_os("HOME") {
            Some(h) => PathBuf::from(h),
            None => return,
        };
        let bin = home.join("bin").join("lrat-check");
        if !bin.is_file() {
            return;
        }
        let pid = std::process::id();
        let cnf_path = env::temp_dir().join(format!("nodus_viv_test_{tag}_{pid}.cnf"));
        let proof_path = env::temp_dir().join(format!("nodus_viv_test_{tag}_{pid}.lrat"));
        let mut dimacs = format!("p cnf {n_vars} {}\n", clauses.len());
        for cl in clauses {
            for &l in cl {
                dimacs.push_str(&format!("{} ", l.to_dimacs()));
            }
            dimacs.push_str("0\n");
        }
        fs::write(&cnf_path, dimacs).unwrap();
        fs::write(&proof_path, proof).unwrap();
        let out = Command::new(&bin)
            .arg(&cnf_path)
            .arg(&proof_path)
            .output()
            .expect("failed to invoke lrat-check");
        let _ = fs::remove_file(&cnf_path);
        let _ = fs::remove_file(&proof_path);
        assert!(
            out.status.success(),
            "lrat-check failed on {tag}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn test_vivify_lrat_all_cases() {
        // Deterministically exercises in one pass (sorted by (tier, lbd, len, cref)):
        // 1. learnt (len 3): redundant copy of clause 9 -> direct delete (no add emitted)
        // 2. clause 7 (len 3, Case B): ~v0,~v5 conflict via clauses 4,5 -> binary (v5 v v0)
        // 3. clause 9 (len 3): kept intact (no other copy remains after learnt is deleted)
        // 4. clause 6 (len 4, Case A): ~v0 implies v2 -> binary (v2 v v0)
        // 5. clause 8 (len 4, Case C): ~v0 drops v3 at level 1 -> ternary (v0 v v4 v v6)
        // 6. clause 12 (len 5, unit + level-0 UNSAT): ~v8 conflicts via 10,11 -> unit v8
        //    which propagates 13 -> v6 and conflicts with 14 -> empty clause.
        let n_vars = 14usize;
        let orig = vec![
            // 1: (v0 v v1)
            vec![Lit::pos(0), Lit::pos(1)],
            // 2: (~v1 v v2)
            vec![Lit::neg(1), Lit::pos(2)],
            // 3: (~v2 v ~v3)
            vec![Lit::neg(2), Lit::neg(3)],
            // 4: (v5 v ~v2 v v10)
            vec![Lit::pos(5), Lit::neg(2), Lit::pos(10)],
            // 5: (~v10 v ~v2)
            vec![Lit::neg(10), Lit::neg(2)],
            // 6 (Case A, len 4): (v0 v v2 v v6 v v7)
            vec![Lit::pos(0), Lit::pos(2), Lit::pos(6), Lit::pos(7)],
            // 7 (Case B, len 3): (v0 v v5 v v6)
            vec![Lit::pos(0), Lit::pos(5), Lit::pos(6)],
            // 8 (Case C, len 4): (v0 v v4 v v3 v v6)
            vec![Lit::pos(0), Lit::pos(4), Lit::pos(3), Lit::pos(6)],
            // 9 (isolated redundant learnt copy target, len 3): (v11 v v12 v v13)
            vec![Lit::pos(11), Lit::pos(12), Lit::pos(13)],
            // 10, 11 (unit trigger on v8): (v8 v v9) and (v8 v ~v9)
            vec![Lit::pos(8), Lit::pos(9)],
            vec![Lit::pos(8), Lit::neg(9)],
            // 12 (unit derivation clause, len 5): (v8 v v6 v v7 v v3 v v4)
            vec![Lit::pos(8), Lit::pos(6), Lit::pos(7), Lit::pos(3), Lit::pos(4)],
            // 13, 14 (level-0 UNSAT once v8 is derived): (~v8 v v6) and (~v8 v ~v6)
            vec![Lit::neg(8), Lit::pos(6)],
            vec![Lit::neg(8), Lit::neg(6)],
        ];

        let buf = MemBuf::default();
        let cfg = SolverConfig {
            enable_congruence: false,
            enable_factor: false,
            enable_sweep: false,
            enable_inproc: true,
            ..Default::default()
        };
        let mut s = Solver::new(n_vars, cfg);
        s.attach_lrat(LratWriter::new(Box::new(buf.clone())));
        for cl in &orig {
            s.add_clause(cl);
        }
        // Register a redundant 3-literal learnt clause identical to isolated clause 9 via RUP hint [9].
        let learnt_lits = [Lit::pos(11).0, Lit::pos(12).0, Lit::pos(13).0];
        let learnt_id = s.alloc_clause_id();
        if let Some(ref mut w) = s.lrat {
            w.add_clause(learnt_id, &learnt_lits, &[9]);
        }
        let lc = s.arena.len() as u32;
        s.arena.push(3);
        s.arena.push(pack_meta(2, 1, (FLAG_LEARNT >> 24) as u8));
        s.arena.extend_from_slice(&learnt_lits);
        Solver::push_clause_id_words(&mut s.arena, learnt_id);
        s.clause_refs.push(lc);
        s.learnt_live += 1;
        s.attach_clause(lc, learnt_lits[0], learnt_lits[1], learnt_lits.len() as u32);

        s.heap.activity[0] = 100.0;
        s.heap.activity[8] = 90.0;
        s.heap.activity[11] = 85.0;
        s.heap.activity[4] = 80.0;
        s.heap.activity[5] = 75.0;
        s.heap.activity[2] = 70.0;
        s.heap.activity[12] = 60.0;
        s.heap.activity[3] = 50.0;
        s.heap.activity[6] = 20.0;
        s.heap.activity[7] = 10.0;
        s.heap.activity[10] = 5.0;
        s.heap.activity[13] = 1.0;

        s.conflicts = 8000;
        s.run_vivify_impl::<true>();
        assert!(!s.ok, "expected level-0 UNSAT after deriving unit v6");
        assert!(s.lrat_empty_emitted, "expected empty clause emitted on level-0 UNSAT");
        assert!(s.viv_deleted >= 1, "expected redundant learnt deletion, got {}", s.viv_deleted);
        assert!(s.viv_strengthened >= 2, "expected Case A + unit strengthenings, got {}", s.viv_strengthened);
        assert!(s.viv_units >= 1, "expected unit derivation, got {}", s.viv_units);
        s.flush_lrat().unwrap();
        let proof = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        verify_with_ext_lrat_check(n_vars, &orig, &proof, "viv_all_cases");
    }
}
