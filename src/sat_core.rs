//! Core CDCL SAT engine (`sat_core`).
//!
//! Features:
//! - Compact 3D V-Cache friendly memory layout (flat clause arena, 12-byte ClauseHdr,
//!   4-byte packed Reason, dedicated 4-byte binary watch lists).
//! - Two-head binary-first BCP with const-generic `IGNORE` / `PROOF` hooks.
//! - Focused mode (VMTF O(1) queue + Glucose EMA restarts + saved phase) and
//!   Stable mode (VSIDS binary heap + Luby restarts + target phase).
//! - 1-UIP conflict analysis with recursive minimization and on-the-fly
//!   self-subsuming resolution (OTFS).
//! - 3-tier LBD clause DB management + level-0 arena compaction with binary promotion.
//! - Periodic rephasing (`best`, `target`, `invert`, `all-false`).
//! - Incremental `solve_with_assumptions` and `failed_assumptions` core extraction.
//! - Strictly zero startup tax in Gear 1 (`conflicts < gear2_conflict_threshold`).

use crate::sat_inproc::ReconEntry;
use crate::sat_parallel::{
    ClauseHub, EPOCH_IMPORT_LIMIT, ExportBuffer, SharedClause, TwoGenSeen,
};
use crate::sat_proof::{ClauseId, LratHintSet, LratWriter};
use crate::sat_telemetry::VisualisPublisher;
use crate::sat_xor::{XorEq, XorMatrix, XorWatch};
use std::collections::HashSet;
use std::io;
use std::ops::Not;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// Compact literal representation: `(var << 1) | sign`, where `sign = 0` is positive
/// and `sign = 1` is negative.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Lit(pub(crate) u32);

impl Lit {
    /// Construct a literal from a 0-indexed variable and polarity (`neg == true` means negated).
    #[inline]
    pub const fn from_var(var: u32, neg: bool) -> Self {
        Self((var << 1) | (neg as u32))
    }

    /// Construct a positive literal for 0-indexed `var`.
    #[inline]
    pub const fn pos(var: u32) -> Self {
        Self(var << 1)
    }

    /// Construct a negative literal for 0-indexed `var`.
    #[inline]
    pub const fn neg(var: u32) -> Self {
        Self((var << 1) | 1)
    }

    /// Construct a literal from a 1-indexed signed DIMACS literal (must be non-zero).
    #[inline]
    pub fn from_dimacs(lit: i32) -> Self {
        debug_assert!(lit != 0);
        let var = lit.unsigned_abs() - 1;
        Self::from_var(var, lit < 0)
    }

    /// Convert to a 1-indexed signed DIMACS literal.
    #[inline]
    pub const fn to_dimacs(self) -> i32 {
        let v = (self.0 >> 1) as i32 + 1;
        if (self.0 & 1) == 0 { v } else { -v }
    }

    /// Raw packed code (`var << 1 | sign`).
    #[inline]
    pub const fn code(self) -> u32 {
        self.0
    }

    /// Construct from raw packed code.
    #[inline]
    pub const fn from_code(code: u32) -> Self {
        Self(code)
    }

    /// 0-indexed variable ID.
    #[inline]
    pub const fn var(self) -> u32 {
        self.0 >> 1
    }

    /// 0-indexed variable ID as `usize`.
    #[inline]
    pub const fn var_idx(self) -> usize {
        (self.0 >> 1) as usize
    }

    /// Returns `true` if the literal is negated.
    #[inline]
    pub const fn is_neg(self) -> bool {
        (self.0 & 1) != 0
    }

    /// Logical negation of this literal.
    #[inline]
    pub const fn negated(self) -> Self {
        Self(self.0 ^ 1)
    }
}

impl Not for Lit {
    type Output = Self;

    #[inline]
    fn not(self) -> Self::Output {
        Self(self.0 ^ 1)
    }
}

/// Result status returned by [`Solver::solve`] and [`Solver::solve_with_assumptions`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SolveStatus {
    Sat,
    Unsat,
    Interrupted,
}

/// Optional resource limits for a single solve call.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveBudget {
    pub max_conflicts: Option<u64>,
    pub max_propagations: Option<u64>,
    pub timeout_ms: Option<u64>,
}

/// Configuration for [`Solver`].
#[derive(Clone, Copy, Debug)]
pub struct SolverConfig {
    pub enable_inproc: bool,
    pub enable_bve: bool,
    pub enable_factor: bool,
    pub enable_congruence: bool,
    pub enable_sweep: bool,
    pub enable_xor: bool,
    pub gear2_conflict_threshold: u64,
    pub seed: u64,
    pub initial_stable: bool,
    pub stable_only: bool,
    pub focused_only: bool,
    /// Initial variable phase: `-1` (all-false), `1` (all-true), `0` (seeded alternating).
    pub initial_phase: i8,
    pub restart_min_confs: u64,
    pub restart_lbd_factor: f64,
    pub luby_base: u64,
    pub rephase_offset: u64,
    pub vsids_decay_stable: f64,
    pub vsids_decay_focused: f64,
    pub activity_jitter: f64,
    pub inproc_scale: f64,
    pub mode_span_init: u64,
    pub enable_shrink: bool,
    pub enable_reason_bump: bool,
    /// Chronological backtracking threshold (`conflict_lvl - jump_lvl > chrono_threshold`).
    /// Set to `u32::MAX` to disable chronological backtracking.
    pub chrono_threshold: u32,
    /// Tier-2 LBD retention bound in Stable mode (default: `12`; initial seed/fallback when `auto_tiers` is enabled).
    pub tier2_lbd_stable: u16,
    /// Tier-2 LBD retention bound in Focused mode (default: `8`; initial seed/fallback when `auto_tiers` is enabled).
    pub tier2_lbd_focused: u16,
    /// Enable static lex-leader symmetry breaking on standalone one-shot pure-CNF solves.
    /// Default `false` so incremental `Solver`, assumptions, and LRAT proofs are untouched.
    pub enable_sym_break: bool,
    /// Enable Kissat-style dynamic Tier-1 / Tier-2 glue quantile adaptation (50% / 90% of conflict-used learnt clauses).
    pub auto_tiers: bool,
    /// Enable Kissat-style focused-mode random decisions (`randec`).
    pub enable_randec: bool,
    /// Initial conflict interval for focused-mode random decision bursts.
    pub randec_init: u64,
    /// Base burst length (scaled by `round(log10(n_vars))`) for focused-mode random decisions.
    pub randec_length: u32,
    /// Vivification propagation effort percentage relative to search propagations (default: `10`, `--unsat`: `25`).
    pub vivify_effort_pct: u64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            enable_inproc: true,
            enable_bve: true,
            enable_factor: true,
            enable_congruence: true,
            enable_sweep: false,
            enable_xor: true,
            gear2_conflict_threshold: 1500,
            seed: 0x9E37_79B9_7F4A_7C15,
            initial_stable: false,
            stable_only: false,
            focused_only: false,
            initial_phase: -1,
            restart_min_confs: 10,
            restart_lbd_factor: 0.90,
            luby_base: 100,
            rephase_offset: 0,
            vsids_decay_stable: 0.95,
            vsids_decay_focused: 0.95,
            activity_jitter: 0.0,
            inproc_scale: 1.0,
            mode_span_init: 2000,
            enable_shrink: true,
            enable_reason_bump: false,
            chrono_threshold: 100,
            tier2_lbd_stable: 12,
            tier2_lbd_focused: 8,
            enable_sym_break: false,
            auto_tiers: true,
            enable_randec: true,
            randec_init: 500,
            randec_length: 10,
            vivify_effort_pct: 10,
        }
    }
}

impl SolverConfig {
    /// Preset tuned for UNSAT proving (matching Kissat / CaDiCaL `--unsat`):
    /// focused-only VMTF search, random decisions, reason-side bumping, rapid
    /// Glucose restarts with slower `slow_lbd` EMA, tighter local clause eviction,
    /// stronger certified vivification effort, and skipped target/best phase trail snapshots.
    pub fn unsat() -> Self {
        Self {
            focused_only: true,
            enable_randec: true,
            enable_reason_bump: true,
            restart_min_confs: 2,
            tier2_lbd_focused: 6,
            vivify_effort_pct: 10,
            ..Self::default()
        }
    }
}

/// Runtime statistics snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolverStats {
    pub conflicts: u64,
    pub propagations: u64,
    pub decisions: u64,
    pub restarts: u64,
    pub learnt_clauses: usize,
    pub bin_clauses: usize,
    pub otfs_strengthened: u64,
    pub mode_switches: u64,
    pub rephases: u64,
    pub stable_mode: bool,
    pub lbd_fast: f64,
    pub lbd_slow: f64,
    pub clauses_core: usize,
    pub clauses_tier2: usize,
    pub clauses_local: usize,
    pub scc_merged: u64,
    pub trans_red_removed: u64,
    pub probe_units: u64,
    pub probe_hbr: u64,
    pub viv_strengthened: u64,
    pub viv_deleted: u64,
    pub viv_units: u64,
    pub subsumed: u64,
    pub ssr_strengthened: u64,
    pub bve_eliminated: u64,
    pub factored_vars: u64,
    pub congruent_merged: u64,
    pub swept_units: u64,
    pub swept_equivs: u64,
    pub prefork_ms: f64,
    pub xor_extracted_eqs: u64,
    pub xor_components: u64,
    pub xor_props: u64,
    pub xor_conflicts: u64,
    pub shared_imported: u64,
    pub shared_dropped: u64,
    pub shared_exported: u64,
    pub agg_propagations: u64,
    pub agg_conflicts: u64,
    pub agg_decisions: u64,
    pub agg_restarts: u64,
    pub agg_viv_strengthened: u64,
    pub agg_xor_props: u64,
    pub active_threads: usize,
    pub shrink_removed: u64,
    pub chrono_backtracks: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Watch {
    pub(crate) blocker: u32,
    /// Low 30 bits: clause offset in `arena`; top 2 bits: length tag (`0 = len>=5, 1 = len==3, 2 = len==4`).
    cref_tagged: u32,
}

impl Watch {
    pub(crate) const CREF_MASK: u32 = 0x3FFF_FFFF;
    pub(crate) const TAG_SHIFT: u32 = 30;
    pub(crate) const TAG_LONG: u32 = 0;
    pub(crate) const TAG_LEN3: u32 = 1;
    pub(crate) const TAG_LEN4: u32 = 2;

    #[inline(always)]
    pub(crate) const fn new(blocker: u32, cref: u32, len: u32) -> Self {
        let tag = if len == 3 {
            Self::TAG_LEN3
        } else if len == 4 {
            Self::TAG_LEN4
        } else {
            Self::TAG_LONG
        };
        Self {
            blocker,
            cref_tagged: (cref & Self::CREF_MASK) | (tag << Self::TAG_SHIFT),
        }
    }

    #[inline(always)]
    pub(crate) const fn with_tag(blocker: u32, cref: u32, tag: u32) -> Self {
        Self {
            blocker,
            cref_tagged: (cref & Self::CREF_MASK) | (tag << Self::TAG_SHIFT),
        }
    }

    #[inline(always)]
    pub(crate) const fn cref(self) -> u32 {
        self.cref_tagged & Self::CREF_MASK
    }

    #[inline(always)]
    pub(crate) const fn len_tag(self) -> u32 {
        self.cref_tagged >> Self::TAG_SHIFT
    }
}

/// Inline clause header helpers in `arena: Vec<u32>`.
/// Layout at offset `cref`:
/// - `arena[cref + 0]`: `len: u32`
/// - `arena[cref + 1]`: `meta: u32` = `(lbd as u32) | ((used as u32) << 16) | ((flags as u32) << 24)`
/// - `arena[cref + 2 .. cref + 2 + len]`: literals
pub(crate) const CLAUSE_HDR_WORDS: usize = 2;
pub(crate) const FLAG_LEARNT: u32 = 1 << 24;
pub(crate) const FLAG_DELETED: u32 = 2 << 24;
pub(crate) const FLAG_VIVIFIED: u32 = 4 << 24;

#[inline]
pub(crate) const fn pack_meta(lbd: u16, used: u8, flags: u8) -> u32 {
    (lbd as u32) | ((used as u32) << 16) | ((flags as u32) << 24)
}

#[inline]
pub(crate) const fn meta_lbd(meta: u32) -> u16 {
    (meta & 0xFFFF) as u16
}

#[inline]
pub(crate) const fn meta_used(meta: u32) -> u8 {
    ((meta >> 16) & 0xFF) as u8
}

#[inline]
pub(crate) const fn meta_flags(meta: u32) -> u8 {
    (meta >> 24) as u8
}

#[inline]
pub(crate) const fn meta_is_learnt(meta: u32) -> bool {
    (meta & FLAG_LEARNT) != 0
}

#[inline]
pub(crate) const fn meta_is_deleted(meta: u32) -> bool {
    (meta & FLAG_DELETED) != 0
}

#[inline]
pub(crate) const fn meta_is_vivified(meta: u32) -> bool {
    (meta & FLAG_VIVIFIED) != 0
}

#[inline]
pub(crate) const fn meta_set_lbd(meta: u32, lbd: u16) -> u32 {
    (meta & 0xFFFF_0000) | (lbd as u32)
}

#[inline]
pub(crate) const fn meta_set_used(meta: u32, used: u8) -> u32 {
    (meta & 0xFF00_FFFF) | ((used as u32) << 16)
}

/// Compact 4-byte propagation reason.
/// Top 2 bits: 00 = Decision, 01 = Binary(other_lit), 10 = Clause(cref), 11 = Xor(mat_id, row_id).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reason(u32);

impl Reason {
    pub(crate) const DECISION: Self = Self(0);
    const TAG_MASK: u32 = 0xC000_0000;
    const VAL_MASK: u32 = 0x3FFF_FFFF;
    const TAG_BIN: u32 = 0x4000_0000;
    const TAG_CLAUSE: u32 = 0x8000_0000;
    const TAG_XOR: u32 = 0xC000_0000;

    #[inline]
    pub(crate) fn binary(other_lit: u32) -> Self {
        debug_assert!(other_lit <= Self::VAL_MASK);
        Self(Self::TAG_BIN | other_lit)
    }

    #[inline]
    pub(crate) fn clause(cref: u32) -> Self {
        debug_assert!(cref <= Self::VAL_MASK);
        Self(Self::TAG_CLAUSE | cref)
    }

    #[inline]
    pub(crate) fn xor(mat_id: u16, row_id: u16) -> Self {
        debug_assert!((mat_id as u32) <= 0x3FFF);
        Self(Self::TAG_XOR | ((mat_id as u32) << 16) | (row_id as u32))
    }

    #[inline]
    pub(crate) fn is_decision(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub(crate) fn is_binary(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_BIN
    }

    #[inline]
    pub(crate) fn is_clause(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_CLAUSE
    }

    #[inline]
    pub(crate) fn is_xor(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_XOR
    }

    #[inline]
    pub(crate) fn payload(self) -> u32 {
        self.0 & Self::VAL_MASK
    }

    #[inline]
    pub(crate) fn xor_ids(self) -> (u16, u16) {
        (((self.0 >> 16) & 0x3FFF) as u16, (self.0 & 0xFFFF) as u16)
    }
}

pub(crate) enum Conflict {
    Binary(u32, u32),
    Clause(u32),
    Xor(u16, u16),
}

#[inline]
fn luby(mut i: u64) -> u64 {
    let mut size = 1u64;
    let mut seq = 0u32;
    while size < i + 1 {
        seq += 1;
        size = 2 * size + 1;
    }
    while size - 1 != i {
        size = (size - 1) >> 1;
        seq -= 1;
        i %= size;
    }
    1u64 << seq
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct VarData {
    pub(crate) level: u32,
    pub(crate) reason: Reason,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct VmtfLink {
    prev: u32,
    next: u32,
    stamp: u64,
}

/// Variable Move-To-Front (VMTF) decision queue for Focused mode.
/// O(1) bump and O(1) unassign cursor update, single-array cache-friendly layout.
pub(crate) struct VmtfQueue {
    links: Vec<VmtfLink>,
    head: u32,             // oldest
    tail: u32,             // newest (front of decision order)
    unassigned: u32,       // search cursor
    unassigned_stamp: u64, // stamp of `unassigned`
    bump_counter: u64,
}

const VMTF_NONE: u32 = u32::MAX;

impl VmtfQueue {
    fn new(n_vars: usize) -> Self {
        let mut q = Self {
            links: Vec::with_capacity(n_vars),
            head: VMTF_NONE,
            tail: VMTF_NONE,
            unassigned: VMTF_NONE,
            unassigned_stamp: 0,
            bump_counter: 0,
        };
        q.resize(n_vars);
        q
    }

    fn resize(&mut self, n_vars: usize) {
        let old = self.links.len();
        if n_vars <= old {
            return;
        }
        self.links.reserve(n_vars - old);
        if old == 0 {
            // Initialize so var 0 is at `tail` (highest initial priority) and var n-1 is at `head`.
            for v in 0..n_vars {
                let prev = if v + 1 < n_vars { (v + 1) as u32 } else { VMTF_NONE };
                let next = if v > 0 { (v - 1) as u32 } else { VMTF_NONE };
                let stamp = (n_vars - v) as u64;
                self.links.push(VmtfLink { prev, next, stamp });
            }
            self.bump_counter = n_vars as u64;
            self.head = (n_vars - 1) as u32;
            self.tail = 0;
            self.unassigned = 0;
            self.unassigned_stamp = n_vars as u64;
            return;
        }
        for v in old..n_vars {
            let vu = v as u32;
            self.bump_counter += 1;
            let stamp = self.bump_counter;
            self.links.push(VmtfLink {
                prev: self.tail,
                next: VMTF_NONE,
                stamp,
            });
            if self.tail != VMTF_NONE {
                self.links[self.tail as usize].next = vu;
            } else {
                self.head = vu;
            }
            self.tail = vu;
            self.unassigned = vu;
            self.unassigned_stamp = stamp;
        }
    }

    #[inline]
    fn stamp(&self, v: usize) -> u64 {
        unsafe { self.links.get_unchecked(v).stamp }
    }

    #[inline]
    fn bump(&mut self, v: usize, is_unassigned: bool) {
        let vu = v as u32;
        self.bump_counter += 1;
        let st = self.bump_counter;
        let link = unsafe { self.links.get_unchecked_mut(v) };
        link.stamp = st;

        if self.tail != vu {
            let p = link.prev;
            let n = link.next;
            if p != VMTF_NONE {
                unsafe { self.links.get_unchecked_mut(p as usize).next = n };
            } else {
                self.head = n;
            }
            if n != VMTF_NONE {
                unsafe { self.links.get_unchecked_mut(n as usize).prev = p };
            }
            let tail = self.tail;
            let lv = unsafe { self.links.get_unchecked_mut(v) };
            lv.prev = tail;
            lv.next = VMTF_NONE;
            if tail != VMTF_NONE {
                unsafe { self.links.get_unchecked_mut(tail as usize).next = vu };
            } else {
                self.head = vu;
            }
            self.tail = vu;
        }

        if is_unassigned {
            self.unassigned = vu;
            self.unassigned_stamp = st;
        } else if self.unassigned == vu {
            // Keep `unassigned_stamp` synchronized with `links[unassigned].stamp`.
            self.unassigned_stamp = st;
        }
    }

    #[inline]
    pub(crate) fn on_unassign(&mut self, v: usize) {
        let st = unsafe { self.links.get_unchecked(v).stamp };
        if st > self.unassigned_stamp {
            self.unassigned = v as u32;
            self.unassigned_stamp = st;
        }
    }

    #[inline]
    fn pick(&mut self, values: &[i8], eliminated: &[bool]) -> Option<u32> {
        let mut cur = self.unassigned;
        while cur != VMTF_NONE {
            let ci = cur as usize;
            if unsafe { *values.get_unchecked(ci << 1) == 0 && !*eliminated.get_unchecked(ci) } {
                self.unassigned = cur;
                self.unassigned_stamp = unsafe { self.links.get_unchecked(ci).stamp };
                return Some(cur);
            }
            cur = unsafe { self.links.get_unchecked(ci).prev };
        }
        self.unassigned = VMTF_NONE;
        self.unassigned_stamp = 0;
        None
    }

    #[inline]
    fn peek_stamp(&mut self, values: &[i8], eliminated: &[bool]) -> u64 {
        if let Some(v) = self.pick(values, eliminated) {
            self.links[v as usize].stamp
        } else {
            0
        }
    }
}

/// VSIDS binary max-heap for Stable mode.
pub(crate) struct VarHeap {
    heap: Vec<u32>,
    pos: Vec<i32>,
    pub(crate) activity: Vec<f64>,
    var_inc: f64,
}

impl VarHeap {
    fn new(n_vars: usize) -> Self {
        let mut h = Self {
            heap: Vec::with_capacity(n_vars),
            pos: vec![-1; n_vars],
            activity: vec![0.0; n_vars],
            var_inc: 1.0,
        };
        for v in 0..n_vars {
            h.insert(v as u32);
        }
        h
    }

    fn resize(&mut self, n_vars: usize) {
        let old = self.pos.len();
        if n_vars <= old {
            return;
        }
        self.pos.resize(n_vars, -1);
        self.activity.resize(n_vars, 0.0);
        for v in old..n_vars {
            self.insert(v as u32);
        }
    }

    #[inline]
    fn gt(&self, a: u32, b: u32) -> bool {
        self.activity[a as usize] > self.activity[b as usize]
    }

    fn sift_up(&mut self, mut i: usize) {
        let v = self.heap[i];
        while i > 0 {
            let p = (i - 1) >> 1;
            let pv = self.heap[p];
            if !self.gt(v, pv) {
                break;
            }
            self.heap[i] = pv;
            self.pos[pv as usize] = i as i32;
            i = p;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as i32;
    }

    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        let v = self.heap[i];
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let c = if r < n && self.gt(self.heap[r], self.heap[l]) {
                r
            } else {
                l
            };
            let cv = self.heap[c];
            if !self.gt(cv, v) {
                break;
            }
            self.heap[i] = cv;
            self.pos[cv as usize] = i as i32;
            i = c;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as i32;
    }

    #[inline]
    pub(crate) fn insert(&mut self, v: u32) {
        if self.pos[v as usize] < 0 {
            let i = self.heap.len();
            self.heap.push(v);
            self.pos[v as usize] = i as i32;
            self.sift_up(i);
        }
    }

    #[inline]
    fn pop_max(&mut self) -> Option<u32> {
        let v = *self.heap.first()?;
        let last = self.heap.pop().unwrap();
        self.pos[v as usize] = -1;
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.pos[last as usize] = 0;
            self.sift_down(0);
        }
        Some(v)
    }

    #[inline]
    fn bump(&mut self, v: usize, sift: bool) {
        self.bump_scaled(v, 1.0, sift);
    }

    #[inline]
    fn bump_scaled(&mut self, v: usize, scale: f64, sift: bool) {
        self.activity[v] += self.var_inc * scale;
        if self.activity[v] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
        if sift {
            let p = self.pos[v];
            if p >= 0 {
                self.sift_up(p as usize);
            }
        }
    }

    /// Rebuild heap from all unassigned, non-eliminated variables in O(n) (Floyd's heapify).
    fn rebuild(&mut self, values: &[i8], eliminated: &[bool]) {
        self.heap.clear();
        self.pos.fill(-1);
        let n_vars = values.len() >> 1;
        for v in 0..n_vars {
            if values[v << 1] == 0 && !eliminated[v] {
                let idx = self.heap.len() as i32;
                self.heap.push(v as u32);
                self.pos[v] = idx;
            }
        }
        let n = self.heap.len();
        if n > 1 {
            for i in (0..n / 2).rev() {
                self.sift_down(i);
            }
        }
    }

    #[inline]
    fn peek_activity(&mut self, values: &[i8], eliminated: &[bool]) -> f64 {
        while let Some(&v) = self.heap.first() {
            let vi = v as usize;
            if values[vi << 1] == 0 && !eliminated[vi] {
                return self.activity[vi];
            }
            self.pop_max();
        }
        -1.0
    }

    #[inline]
    fn decay(&mut self, factor: f64) {
        self.var_inc *= factor;
    }
}

/// High-throughput in-process CDCL SAT solver.
pub struct Solver {
    pub(crate) cfg: SolverConfig,
    pub(crate) n_vars: usize,
    pub(crate) orig_n_vars: usize,
    /// External -> internal variable map. Empty until factoring allocates its first fresh
    /// internal extension variable (identity fast-path, zero boundary overhead otherwise).
    pub(crate) ext_to_int: Vec<u32>,
    pub(crate) is_ext_var: Vec<bool>,
    pub(crate) has_ext_vars: bool,
    pub(crate) ok: bool,

    // Clause storage (inline headers in flat arena for single-cache-line BCP)
    pub(crate) arena: Vec<u32>,
    pub(crate) clause_refs: Vec<u32>,
    pub(crate) bin_watches: Vec<Vec<u32>>,
    pub(crate) watches: Vec<Vec<Watch>>,
    pub(crate) bin_clause_count: usize,

    // Assignment & trail (values indexed by literal code: 1 = true, -1 = false, 0 = unassigned)
    pub(crate) values: Vec<i8>,
    saved_phase: Vec<i8>,
    target_phase: Vec<i8>,
    best_phase: Vec<i8>,
    target_trail_len: usize,
    best_trail_len: usize,
    pub(crate) vardata: Vec<VarData>,
    pub(crate) trail: Vec<u32>,
    pub(crate) trail_lim: Vec<usize>,
    pub(crate) qhead: usize,
    pub(crate) qhead_bin: usize,
    pub(crate) qhead_xor: usize,

    // Decision heuristics
    pub(crate) vmtf: VmtfQueue,
    pub(crate) heap: VarHeap,

    // Conflict analysis scratch
    pub(crate) seen: Vec<u8>,
    pub(crate) seen_list: Vec<usize>,
    learnt: Vec<u32>,
    to_bump: Vec<usize>,
    add_buf: Vec<u32>,
    lbd_stamp: Vec<u32>,
    stamp_id: u32,
    shrink_mark: Vec<u32>,
    shrink_stamp: u32,
    shrink_buf: Vec<u32>,
    shrink_sorted: Vec<u32>,
    has_out_of_order_levels: bool,
    shrink_removed: u64,
    chrono_backtracks: u64,
    failed_assumps: Vec<Lit>,

    // Inprocessing state & model reconstruction
    pub(crate) frozen: Vec<u8>,
    pub(crate) eliminated: Vec<bool>,
    pub(crate) has_eliminated: bool,
    pub(crate) rep_map: Vec<u32>,
    pub(crate) recon_stack: Vec<ReconEntry>,
    pub(crate) recon_lits: Vec<u32>,
    pub(crate) model: Vec<i8>,
    pub(crate) has_model: bool,

    // Search stats & schedules
    pub(crate) conflicts: u64,
    pub(crate) propagations: u64,
    decisions: u64,
    restarts: u64,
    otfs_strengthened: u64,
    mode_switches: u64,
    pub(crate) learnt_live: usize,
    reduce_limit: u64,
    reduce_count: u64,
    fast_lbd: f64,
    slow_lbd: f64,
    focused_confs: u64,
    ema_size: f64,
    confs_since_restart: u64,
    pub(crate) stable: bool,
    mode_limit: u64,
    mode_span: u64,
    rephase_limit: u64,
    rephase_count: u64,
    luby_idx: u64,

    // Focused-mode random decisions (Kissat `randec`)
    randec_remaining: u32,
    randec_next: u64,
    randec_count: u64,
    rng_state: u64,

    // Dynamic Kissat-style Tier-1 / Tier-2 glue adaptation (index 0 = Focused, 1 = Stable)
    pub(crate) used_glue: [[u64; 128]; 2],
    pub(crate) tier1: [u16; 2],
    pub(crate) tier2: [u16; 2],
    glue_interval: u64,
    next_retier_conflicts: u64,

    // Self-adapting formula profile & inprocessing ROI telemetry
    pub(crate) post_prefork: bool,
    pub(crate) profile_computed: bool,
    pub(crate) profile_bin_ratio: f64,
    pub(crate) profile_ternary_ratio: f64,
    pub(crate) profile_big_roots: usize,
    pub(crate) last_probe_units: u64,
    pub(crate) zero_probe_rounds: u32,
    pub(crate) auto_sweep_probed: bool,
    pub(crate) auto_sweep_active: bool,

    // Arena compaction & inprocessing backoff economics
    pub(crate) dirty_deleted_words: usize,
    pub(crate) dirty_lvl0_trail: usize,
    bin_purge_trail_len: usize,
    pub(crate) sub_backoff: u64,
    pub(crate) sub_next_round: u64,
    pub(crate) tr_backoff: u64,
    pub(crate) tr_next_round: u64,
    pub(crate) probe_backoff: u64,
    pub(crate) probe_next_round: u64,
    pub(crate) viv_backoff: u64,
    pub(crate) sub_bin_cursor: usize,
    pub(crate) sub_bin_cursor_nvars: usize,
    pub(crate) probe_stamp: Vec<u32>,
    pub(crate) probe_stamp_cur: u32,
    pub(crate) probe_dom_parent: Vec<u32>,
    pub(crate) probe_dom_depth: Vec<u32>,
    pub(crate) probe_trail_pos: Vec<usize>,
    pub(crate) probe_cone_mark: Vec<u32>,
    pub(crate) probe_cone_stamp: u32,
    pub(crate) viv_trail_pos: Vec<u32>,
    pub(crate) viv_cone_mark: Vec<u32>,
    pub(crate) viv_cone_stamp: u32,
    pub(crate) compact_arena_scratch: Vec<u32>,
    pub(crate) compact_refs_scratch: Vec<u32>,
    pub(crate) compact_tmp_scratch: Vec<u32>,
    xor_cols_scratch: Vec<usize>,

    // Phase 2 inprocessing schedules & stats
    pub(crate) inproc_limit: u64,
    pub(crate) inproc_rounds: u64,
    pub(crate) sweep_next_round: u64,
    pub(crate) sweep_backoff: u64,
    pub(crate) vivify_limit: u64,
    pub(crate) vivify_rounds: u64,
    pub(crate) last_viv_props: u64,
    pub(crate) bve_limit: u64,
    pub(crate) bve_rounds: u64,
    pub(crate) factor_limit: u64,
    pub(crate) factor_rounds: u64,
    pub(crate) scc_merged: u64,
    pub(crate) trans_red_removed: u64,
    pub(crate) probe_units: u64,
    pub(crate) probe_hbr: u64,
    pub(crate) viv_strengthened: u64,
    pub(crate) viv_deleted: u64,
    pub(crate) viv_units: u64,
    pub(crate) subsumed: u64,
    pub(crate) ssr_strengthened: u64,
    pub(crate) bve_eliminated: u64,
    pub(crate) factored_vars: u64,
    pub(crate) congruent_merged: u64,
    pub(crate) swept_units: u64,
    pub(crate) swept_equivs: u64,
    pub(crate) prefork_ms: f64,

    // Phase 3 XOR Gauss-Jordan state & stats
    pub(crate) explicit_xors: Vec<XorEq>,
    pub(crate) tensor_xor_only: bool,
    pub(crate) xor_matrices: Vec<XorMatrix>,
    pub(crate) wide_xor_mats: Vec<u16>,
    pub(crate) xor_watches: Vec<Vec<XorWatch>>,
    pub(crate) xor_var_locs: Vec<Vec<(u16, u8)>>,
    pub(crate) xor_sync_cursor: usize,
    pub(crate) xor_init_conflicts: u64,
    pub(crate) in_xor: Vec<bool>,
    pub(crate) has_xor_matrices: bool,
    pub(crate) xor_initialized: bool,
    xor_reason_buf: Vec<u32>,
    pub(crate) xor_extra_watches: Vec<(usize, XorWatch)>,
    pub(crate) xor_check_rows: Vec<usize>,
    pub(crate) xor_extracted_eqs: u64,
    pub(crate) xor_components: u64,
    pub(crate) xor_props: u64,
    pub(crate) xor_conflicts: u64,

    // Phase 4 LRAT proof streaming state (unused & empty when PROOF == false)
    pub(crate) lrat: Option<LratWriter>,
    pub(crate) next_clause_id: ClauseId,
    pub(crate) unit_id: Vec<ClauseId>,
    pub(crate) bin_ids: Vec<Vec<ClauseId>>,
    pub(crate) bin_reason_id: Vec<ClauseId>,
    pub(crate) bin_conflict_id: ClauseId,
    lrat_init_empty: Option<ClauseId>,
    lrat_init_conflict: Option<(ClauseId, ClauseId)>,
    pub(crate) lrat_empty_emitted: bool,
    proof_inproc_done: bool,
    lrat_lvl0_hints: Vec<ClauseId>,
    lrat_min_hints: Vec<ClauseId>,
    lrat_shrink_hints: Vec<ClauseId>,
    lrat_res_hints: Vec<ClauseId>,
    lrat_dropped: Vec<u32>,
    lrat_hints: Vec<ClauseId>,
    pub(crate) lrat_hint_set: LratHintSet,
    pub(crate) lrat_del_ids: Vec<ClauseId>,
    // Phase 2 lazy XOR-LRAT state (empty & zero-alloc when PROOF == false)
    pub(crate) xor_backing_ids: HashSet<ClauseId>,
    pub(crate) xor_temp_del_ids: Vec<ClauseId>,
    pub(crate) xor_cert_val: Vec<i8>,
    pub(crate) xor_cert_hints: Vec<ClauseId>,
    pub(crate) xor_cert_c_buf: Vec<u32>,
    pub(crate) xor_cert_init: Vec<u32>,

    // Phase 4 multi-threaded portfolio clause sharing state (None when 1 thread)
    clause_hub: Option<Arc<ClauseHub>>,
    worker_id: usize,
    hub_cursor: u64,
    non_unit_cursor: u64,
    last_unit_seq: u64,
    last_export_confs: u64,
    last_import_confs: u64,
    last_export_time: Instant,
    last_import_time: Instant,
    export_buf: ExportBuffer,
    export_batch_scratch: Vec<SharedClause>,
    local_export_seen: TwoGenSeen,
    local_import_seen: TwoGenSeen,
    import_buf: Vec<SharedClause>,
    last_import_accepted: usize,
    last_import_total: usize,
    shared_imported: u64,
    shared_dropped: u64,
    shared_exported: u64,
    hub_reported_confs: u64,
    hub_reported_props: u64,
    hub_reported_decisions: u64,
    hub_reported_restarts: u64,
    hub_reported_viv: u64,
    hub_reported_xor: u64,
    hub_reported_shared: u64,

    // Phase 4 Visualis v1 telemetry publisher (None when disabled)
    telemetry: Option<VisualisPublisher>,
}

impl Solver {
    /// Create a new solver with `n_vars` variables and the given configuration.
    pub fn new(n_vars: usize, cfg: SolverConfig) -> Self {
        let g2 = cfg.gear2_conflict_threshold;
        let saved_phase = match cfg.initial_phase {
            1 => vec![1i8; n_vars],
            0 => (0..n_vars)
                .map(|v| {
                    let h = cfg.seed.wrapping_add((v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    if ((h ^ (h >> 27)) & 1) == 0 { 1 } else { -1 }
                })
                .collect(),
            _ => vec![-1i8; n_vars],
        };
        let now = Instant::now();
        let mode_span = cfg.mode_span_init.max(200);
        let mode_limit = if cfg.stable_only || cfg.focused_only {
            u64::MAX
        } else {
            mode_span
        };
        let mut s = Self {
            cfg,
            n_vars,
            orig_n_vars: n_vars,
            ext_to_int: Vec::new(),
            is_ext_var: vec![false; n_vars],
            has_ext_vars: false,
            ok: true,
            arena: Vec::with_capacity(65536),
            clause_refs: Vec::with_capacity(8192),
            bin_watches: vec![Vec::new(); 2 * n_vars],
            watches: vec![Vec::new(); 2 * n_vars],
            bin_clause_count: 0,
            values: vec![0; 2 * n_vars],
            saved_phase,
            target_phase: vec![0; n_vars],
            best_phase: vec![0; n_vars],
            target_trail_len: 0,
            best_trail_len: 0,
            vardata: vec![
                VarData {
                    level: 0,
                    reason: Reason::DECISION,
                };
                n_vars
            ],
            trail: Vec::with_capacity(n_vars),
            trail_lim: Vec::with_capacity(256),
            qhead: 0,
            qhead_bin: 0,
            qhead_xor: 0,
            vmtf: VmtfQueue::new(n_vars),
            heap: VarHeap::new(n_vars),
            seen: vec![0; n_vars],
            seen_list: Vec::with_capacity(256),
            learnt: Vec::with_capacity(256),
            to_bump: Vec::with_capacity(256),
            add_buf: Vec::with_capacity(64),
            lbd_stamp: vec![0; n_vars + 1],
            stamp_id: 0,
            shrink_mark: vec![0; n_vars],
            shrink_stamp: 0,
            shrink_buf: Vec::with_capacity(64),
            shrink_sorted: Vec::with_capacity(64),
            has_out_of_order_levels: false,
            shrink_removed: 0,
            chrono_backtracks: 0,
            failed_assumps: Vec::new(),
            frozen: vec![0; n_vars],
            eliminated: vec![false; n_vars],
            has_eliminated: false,
            rep_map: (0..(2 * n_vars) as u32).collect(),
            recon_stack: Vec::new(),
            recon_lits: Vec::new(),
            model: Vec::new(),
            has_model: false,
            conflicts: 0,
            propagations: 0,
            decisions: 0,
            restarts: 0,
            otfs_strengthened: 0,
            mode_switches: 0,
            learnt_live: 0,
            reduce_limit: 2000,
            reduce_count: 0,
            fast_lbd: 0.0,
            slow_lbd: 0.0,
            focused_confs: 0,
            ema_size: 0.0,
            confs_since_restart: 0,
            stable: cfg.initial_stable || cfg.stable_only,
            mode_limit,
            mode_span,
            rephase_limit: 1000,
            rephase_count: cfg.rephase_offset,
            luby_idx: 0,
            randec_remaining: 0,
            randec_next: cfg.randec_init,
            randec_count: 0,
            rng_state: if cfg.seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                cfg.seed
            },
            used_glue: [[0; 128]; 2],
            tier1: [2, 2],
            tier2: [cfg.tier2_lbd_focused.max(2), cfg.tier2_lbd_stable.max(2)],
            glue_interval: 2,
            next_retier_conflicts: 2,
            post_prefork: false,
            profile_computed: false,
            profile_bin_ratio: 0.0,
            profile_ternary_ratio: 0.0,
            profile_big_roots: 0,
            last_probe_units: 0,
            zero_probe_rounds: 0,
            auto_sweep_probed: false,
            auto_sweep_active: false,
            dirty_deleted_words: 0,
            dirty_lvl0_trail: 0,
            bin_purge_trail_len: 0,
            sub_backoff: 1,
            sub_next_round: 0,
            tr_backoff: 1,
            tr_next_round: 0,
            probe_backoff: 1,
            probe_next_round: 0,
            viv_backoff: 1,
            sub_bin_cursor: 0,
            sub_bin_cursor_nvars: 0,
            probe_stamp: Vec::new(),
            probe_stamp_cur: 0,
            probe_dom_parent: Vec::new(),
            probe_dom_depth: Vec::new(),
            probe_trail_pos: Vec::new(),
            probe_cone_mark: Vec::new(),
            probe_cone_stamp: 0,
            viv_trail_pos: Vec::new(),
            viv_cone_mark: Vec::new(),
            viv_cone_stamp: 0,
            compact_arena_scratch: Vec::new(),
            compact_refs_scratch: Vec::new(),
            compact_tmp_scratch: Vec::with_capacity(64),
            xor_cols_scratch: Vec::with_capacity(64),
            inproc_limit: g2,
            inproc_rounds: 0,
            sweep_next_round: 4,
            sweep_backoff: 2,
            vivify_limit: g2.max(2000),
            vivify_rounds: 0,
            last_viv_props: 0,
            bve_limit: g2.max(3500),
            bve_rounds: 0,
            factor_limit: g2.max(5000),
            factor_rounds: 0,
            scc_merged: 0,
            trans_red_removed: 0,
            probe_units: 0,
            probe_hbr: 0,
            viv_strengthened: 0,
            viv_deleted: 0,
            viv_units: 0,
            subsumed: 0,
            ssr_strengthened: 0,
            bve_eliminated: 0,
            factored_vars: 0,
            congruent_merged: 0,
            swept_units: 0,
            swept_equivs: 0,
            prefork_ms: 0.0,
            explicit_xors: Vec::new(),
            tensor_xor_only: false,
            xor_matrices: Vec::new(),
            wide_xor_mats: Vec::new(),
            xor_watches: vec![Vec::new(); n_vars],
            xor_var_locs: vec![Vec::new(); n_vars],
            xor_sync_cursor: 0,
            xor_init_conflicts: 0,
            in_xor: vec![false; n_vars],
            has_xor_matrices: false,
            xor_initialized: false,
            xor_reason_buf: Vec::with_capacity(64),
            xor_extra_watches: Vec::with_capacity(32),
            xor_check_rows: Vec::with_capacity(16),
            xor_extracted_eqs: 0,
            xor_components: 0,
            xor_props: 0,
            xor_conflicts: 0,
            lrat: None,
            next_clause_id: 0,
            unit_id: Vec::new(),
            bin_ids: Vec::new(),
            bin_reason_id: Vec::new(),
            bin_conflict_id: 0,
            lrat_init_empty: None,
            lrat_init_conflict: None,
            lrat_empty_emitted: false,
            proof_inproc_done: false,
            lrat_lvl0_hints: Vec::new(),
            lrat_min_hints: Vec::new(),
            lrat_shrink_hints: Vec::new(),
            lrat_res_hints: Vec::new(),
            lrat_dropped: Vec::new(),
            lrat_hints: Vec::new(),
            lrat_hint_set: LratHintSet::empty(),
            lrat_del_ids: Vec::new(),
            xor_backing_ids: HashSet::new(),
            xor_temp_del_ids: Vec::new(),
            xor_cert_val: Vec::new(),
            xor_cert_hints: Vec::new(),
            xor_cert_c_buf: Vec::new(),
            xor_cert_init: Vec::new(),
            clause_hub: None,
            worker_id: 0,
            hub_cursor: 0,
            non_unit_cursor: 0,
            last_unit_seq: 0,
            last_export_confs: 0,
            last_import_confs: 0,
            last_export_time: now,
            last_import_time: now,
            export_buf: ExportBuffer::default(),
            export_batch_scratch: Vec::new(),
            local_export_seen: TwoGenSeen::empty(),
            local_import_seen: TwoGenSeen::empty(),
            import_buf: Vec::new(),
            last_import_accepted: 0,
            last_import_total: 0,
            shared_imported: 0,
            shared_dropped: 0,
            shared_exported: 0,
            hub_reported_confs: 0,
            hub_reported_props: 0,
            hub_reported_decisions: 0,
            hub_reported_restarts: 0,
            hub_reported_viv: 0,
            hub_reported_xor: 0,
            hub_reported_shared: 0,
            telemetry: None,
        };
        if cfg.activity_jitter > 0.0 && n_vars > 0 {
            let mut x = cfg.seed ^ 0xD1B5_4A32_D192_ED03;
            for v in 0..n_vars {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                s.heap.activity[v] = u * cfg.activity_jitter;
            }
            if s.stable {
                s.heap.rebuild(&s.values, &s.eliminated);
            }
            // Deterministically bump a small seeded sample in VMTF for immediate initial divergence.
            let n_bump = n_vars.min(64);
            for _ in 0..n_bump {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = (x as usize) % n_vars;
                s.vmtf.bump(v, true);
            }
        }
        s
    }

    /// Attach an ASCII LRAT proof writer before loading clauses (`add_clause`).
    /// Keeps non-LRAT-logged `bve` off while enabling LRAT-certified congruence closure (RUP),
    /// clause factoring (RAT), and lazy on-demand XOR-LRAT (when `cfg.enable_xor` is true).
    pub fn attach_lrat(&mut self, writer: LratWriter) {
        assert_eq!(
            self.next_clause_id, 0,
            "attach_lrat must be called before add_clause"
        );
        self.lrat = Some(writer);
        self.cfg.enable_bve = false;
        self.unit_id.resize(self.n_vars, 0);
        self.bin_ids.resize_with(2 * self.n_vars, Vec::new);
        self.bin_reason_id.resize(self.n_vars, 0);
        self.lrat_hint_set.ensure_init();
    }

    /// Flush the attached LRAT proof writer (no-op if none is attached).
    pub fn flush_lrat(&mut self) -> io::Result<()> {
        if let Some(ref mut w) = self.lrat {
            w.flush()?;
        }
        Ok(())
    }

    /// Attach a Visualis v1 atomic spool telemetry publisher (checked at restarts, off hot path).
    pub fn attach_telemetry(&mut self, publisher: VisualisPublisher) {
        self.telemetry = Some(publisher);
    }

    /// Mutable access to the attached telemetry publisher (e.g. for terminal emission).
    pub fn telemetry_mut(&mut self) -> Option<&mut VisualisPublisher> {
        self.telemetry.as_mut()
    }

    /// Take ownership of the attached telemetry publisher (used by portfolio worker 0).
    pub(crate) fn take_telemetry(&mut self) -> Option<VisualisPublisher> {
        self.telemetry.take()
    }

    /// Mark this worker as initialized from a pre-fork simplified CSR snapshot
    /// (which already ran SCC, congruence, factoring, and round-1 BVE at level 0).
    pub(crate) fn mark_post_prefork(&mut self) {
        self.post_prefork = true;
        let g2 = self.cfg.gear2_conflict_threshold;
        self.factor_limit = self.factor_limit.max(g2.max(15_000));
        self.bve_limit = self.bve_limit.max(g2.max(10_000));
    }

    /// Attach a shared portfolio [`ClauseHub`] to this worker.
    pub(crate) fn attach_clause_hub(&mut self, hub: Arc<ClauseHub>, worker_id: usize) {
        self.clause_hub = Some(hub);
        self.worker_id = worker_id;
        self.local_export_seen = TwoGenSeen::new(32_768);
        self.local_import_seen = TwoGenSeen::new(32_768);
    }

    /// Number of allocated external (user) variables.
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.orig_n_vars
    }

    #[inline]
    fn map_ext_var_unchecked(&self, ext_v: usize) -> usize {
        if self.ext_to_int.is_empty() {
            ext_v
        } else {
            self.ext_to_int[ext_v] as usize
        }
    }

    #[inline]
    fn map_ext_lit_unchecked(&self, lit: Lit) -> Lit {
        if self.ext_to_int.is_empty() {
            lit
        } else {
            Lit((self.ext_to_int[lit.var_idx()] << 1) | (lit.0 & 1))
        }
    }

    #[inline]
    fn map_ext_lit_read(&self, lit: Lit) -> Option<Lit> {
        let ev = lit.var_idx();
        if self.ext_to_int.is_empty() {
            if ev < self.n_vars { Some(lit) } else { None }
        } else {
            self.ext_to_int
                .get(ev)
                .map(|&iv| Lit((iv << 1) | (lit.0 & 1)))
        }
    }

    /// Allocate a fresh internal extension variable (used exclusively by bounded clause factoring).
    /// Materializes `ext_to_int` lazily on the first allocation so user variables added later
    /// can never collide with internal extension variables.
    pub(crate) fn alloc_fresh_ext_var(&mut self) -> u32 {
        if self.ext_to_int.is_empty() {
            self.ext_to_int = (0..self.n_vars as u32).collect();
            self.orig_n_vars = self.n_vars;
        }
        self.has_ext_vars = true;
        let int_v = self.n_vars as u32;
        self.reserve_internal_vars(self.n_vars + 1);
        self.is_ext_var[int_v as usize] = true;
        int_v
    }

    /// Mark variable `var` (0-indexed external ID) as frozen so inprocessing (BVE / ELS) will not eliminate it.
    pub fn freeze_var(&mut self, var: u32) {
        let ev = var as usize;
        if ev >= self.orig_n_vars {
            self.reserve_vars(ev + 1);
        }
        let idx = self.map_ext_var_unchecked(ev);
        self.frozen[idx] = 1;
        if self.eliminated[idx] {
            self.restore_eliminated_var(idx);
        }
    }

    /// Restore a variable previously eliminated by BVE (e.g. if later referenced incrementally).
    fn restore_eliminated_var(&mut self, v: usize) {
        if !self.eliminated[v] {
            return;
        }
        // Only BVE-eliminated vars (rep_map[v<<1] == v<<1) need clause restoration;
        // ELS-substituted vars are mapped via `resolve_rep`.
        if self.rep_map[v << 1] != ((v as u32) << 1) {
            return;
        }
        self.eliminated[v] = false;
        self.vmtf.on_unassign(v);
        if self.stable {
            self.heap.insert(v as u32);
        }
        let mut to_readd: Vec<Vec<Lit>> = Vec::new();
        let mut keep = Vec::with_capacity(self.recon_stack.len());
        for entry in std::mem::take(&mut self.recon_stack) {
            match entry {
                ReconEntry::Clause {
                    witness,
                    start,
                    len,
                } if (witness >> 1) as usize == v => {
                    let s = start as usize;
                    let l = len as usize;
                    let cl: Vec<Lit> = self.recon_lits[s..s + l].iter().map(|&c| Lit(c)).collect();
                    to_readd.push(cl);
                }
                other => keep.push(other),
            }
        }
        self.recon_stack = keep;
        for cl in to_readd {
            self.add_clause_internal(&cl);
        }
    }

    /// Ensure at least `n_vars` external (user) variables are allocated.
    pub fn reserve_vars(&mut self, n_vars: usize) {
        if self.ext_to_int.is_empty() {
            if n_vars <= self.n_vars {
                return;
            }
            self.reserve_internal_vars(n_vars);
            self.orig_n_vars = self.n_vars;
            return;
        }
        while self.ext_to_int.len() < n_vars {
            let iv = self.n_vars as u32;
            self.reserve_internal_vars(self.n_vars + 1);
            self.ext_to_int.push(iv);
        }
        self.orig_n_vars = self.ext_to_int.len();
    }

    /// Grow internal variable storage to `n_vars`.
    pub(crate) fn reserve_internal_vars(&mut self, n_vars: usize) {
        if n_vars <= self.n_vars {
            return;
        }
        let old_lits = 2 * self.n_vars;
        self.bin_watches.resize_with(2 * n_vars, Vec::new);
        self.watches.resize_with(2 * n_vars, Vec::new);
        self.values.resize(2 * n_vars, 0);
        self.saved_phase.resize(n_vars, -1);
        self.target_phase.resize(n_vars, 0);
        self.best_phase.resize(n_vars, 0);
        self.vardata.resize(
            n_vars,
            VarData {
                level: 0,
                reason: Reason::DECISION,
            },
        );
        if self.trail.capacity() < n_vars {
            self.trail.reserve(n_vars - self.trail.len());
        }
        self.seen.resize(n_vars, 0);
        self.lbd_stamp.resize(n_vars + 1, 0);
        self.shrink_mark.resize(n_vars, 0);
        self.frozen.resize(n_vars, 0);
        self.eliminated.resize(n_vars, false);
        self.is_ext_var.resize(n_vars, false);
        self.xor_watches.resize_with(n_vars, Vec::new);
        self.xor_var_locs.resize_with(n_vars, Vec::new);
        self.in_xor.resize(n_vars, false);
        if self.lrat.is_some() {
            self.unit_id.resize(n_vars, 0);
            self.bin_ids.resize_with(2 * n_vars, Vec::new);
            self.bin_reason_id.resize(n_vars, 0);
        }
        self.rep_map.reserve(2 * n_vars - old_lits);
        for l in old_lits..(2 * n_vars) {
            self.rep_map.push(l as u32);
        }
        self.vmtf.resize(n_vars);
        self.heap.resize(n_vars);
        self.n_vars = n_vars;
    }

    /// Add a clause to the solver. Safe to call incrementally between `solve` calls.
    pub fn add_clause(&mut self, lits: &[Lit]) {
        self.has_model = false;
        if self.lrat.is_some() {
            self.add_clause_proof(lits);
            return;
        }
        if !self.ok {
            return;
        }
        if self.decision_level() > 0 {
            self.backtrack(0);
        }
        let mapped_storage: Vec<Lit>;
        let lits: &[Lit] = if self.ext_to_int.is_empty() {
            let mut max_var = self.n_vars;
            for &l in lits {
                let need = l.var_idx() + 1;
                if need > max_var {
                    max_var = need;
                }
            }
            if max_var > self.n_vars {
                self.reserve_internal_vars(max_var);
                self.orig_n_vars = self.n_vars;
            }
            lits
        } else {
            let mut max_ext = self.orig_n_vars;
            for &l in lits {
                let need = l.var_idx() + 1;
                if need > max_ext {
                    max_ext = need;
                }
            }
            if max_ext > self.orig_n_vars {
                self.reserve_vars(max_ext);
            }
            mapped_storage = lits.iter().map(|&l| self.map_ext_lit_unchecked(l)).collect();
            &mapped_storage
        };
        self.add_clause_internal(lits);
    }

    /// Fast loader for already-normalized (sorted, deduped, non-tautological, non-satisfied)
    /// clauses emitted by `export_simplified_cnf_csr` during prefork transfer.
    #[inline]
    pub(crate) fn add_simplified_clause(&mut self, lits: &[u32]) {
        if !self.ok {
            return;
        }
        debug_assert_eq!(self.decision_level(), 0);
        match lits.len() {
            0 => self.ok = false,
            1 => {
                let u = lits[0];
                match self.eval(u) {
                    -1 => self.ok = false,
                    0 => self.enqueue(u, Reason::DECISION),
                    _ => {}
                }
            }
            2 => {
                let (a, b) = (lits[0], lits[1]);
                let va = self.eval(a);
                let vb = self.eval(b);
                if va == 1 || vb == 1 {
                    return;
                }
                if va == -1 && vb == -1 {
                    self.ok = false;
                } else if va == -1 {
                    self.enqueue(b, Reason::DECISION);
                } else if vb == -1 {
                    self.enqueue(a, Reason::DECISION);
                } else {
                    self.attach_binary_unchecked(a, b);
                }
            }
            _ => {
                let l0 = lits[0];
                let l1 = lits[1];
                let cref = self.arena.len() as u32;
                let clen = lits.len() as u32;
                self.arena.push(clen);
                self.arena.push(pack_meta(0, 0, 0));
                self.arena.extend_from_slice(lits);
                self.clause_refs.push(cref);
                self.attach_clause(cref, l0, l1, clen);
            }
        }
    }

    /// Add a clause whose literals are already in the internal variable namespace
    /// (never remaps via `ext_to_int` and never grows `orig_n_vars`).
    fn add_clause_internal(&mut self, lits: &[Lit]) {
        if !self.ok {
            return;
        }
        if self.decision_level() > 0 {
            self.backtrack(0);
        }
        if self.has_eliminated {
            for &l in lits {
                let r = self.resolve_rep(l.0);
                let rv = (r >> 1) as usize;
                if self.eliminated[rv] {
                    self.restore_eliminated_var(rv);
                }
            }
        }

        // Fast path for binary clauses (82-88% of target CNFs): zero allocations.
        if lits.len() == 2 && !self.has_eliminated {
            let (a, b) = if lits[0].0 <= lits[1].0 {
                (lits[0].0, lits[1].0)
            } else {
                (lits[1].0, lits[0].0)
            };
            if a == (b ^ 1) {
                return; // tautology
            }
            if a == b {
                match self.eval(a) {
                    1 => return,
                    -1 => self.ok = false,
                    _ => self.enqueue(a, Reason::DECISION),
                }
                return;
            }
            let va = self.eval(a);
            let vb = self.eval(b);
            if va == 1 || vb == 1 {
                return;
            }
            if va == -1 && vb == -1 {
                self.ok = false;
                return;
            }
            if va == -1 {
                self.enqueue(b, Reason::DECISION);
                return;
            }
            if vb == -1 {
                self.enqueue(a, Reason::DECISION);
                return;
            }
            self.attach_binary_dedup(a, b);
            return;
        }

        self.add_buf.clear();
        if self.has_eliminated {
            for &l in lits {
                self.add_buf.push(self.resolve_rep(l.0));
            }
        } else {
            for &l in lits {
                self.add_buf.push(l.0);
            }
        }
        self.add_buf.sort_unstable();
        self.add_buf.dedup();
        if self.add_buf.windows(2).any(|w| w[0] == (w[1] ^ 1)) {
            return; // tautology
        }
        let mut w = 0usize;
        for r in 0..self.add_buf.len() {
            let l = self.add_buf[r];
            match self.values[l as usize] {
                1 => return,
                -1 => continue,
                _ => {
                    self.add_buf[w] = l;
                    w += 1;
                }
            }
        }
        self.add_buf.truncate(w);
        match self.add_buf.len() {
            0 => self.ok = false,
            1 => {
                let u = self.add_buf[0];
                if self.eval(u) == 0 {
                    self.enqueue(u, Reason::DECISION);
                }
            }
            2 => {
                let (a, b) = (self.add_buf[0], self.add_buf[1]);
                self.attach_binary_dedup(a, b);
            }
            _ => {
                let l0 = self.add_buf[0];
                let l1 = self.add_buf[1];
                let cref = self.arena.len() as u32;
                let clen = self.add_buf.len() as u32;
                self.arena.push(clen);
                self.arena.push(pack_meta(0, 0, 0));
                self.arena.extend_from_slice(&self.add_buf);
                self.clause_refs.push(cref);
                self.attach_clause(cref, l0, l1, clen);
            }
        }
    }

    /// Add a parity constraint `vars[0] ^ vars[1] ^ ... = rhs`.
    ///
    /// In Phase 1, this encodes the XOR constraint into CNF clauses using Tseitin
    /// splitting for lengths > 4. Native AVX-512 Gaussian elimination replaces this in Phase 3.
    pub fn add_xor(&mut self, vars: &[u32], rhs: bool) {
        if !self.ok {
            return;
        }
        if let Some(&max_v) = vars.iter().max() {
            let need = max_v as usize + 1;
            if need > self.orig_n_vars {
                self.reserve_vars(need);
            }
        }
        // Cancel duplicate variables modulo 2.
        let mut sorted: Vec<u32> = vars.to_vec();
        sorted.sort_unstable();
        let mut reduced = Vec::with_capacity(sorted.len());
        let mut i = 0;
        while i < sorted.len() {
            if i + 1 < sorted.len() && sorted[i] == sorted[i + 1] {
                i += 2;
            } else {
                reduced.push(sorted[i]);
                i += 1;
            }
        }
        if self.cfg.enable_xor && reduced.len() >= 2 {
            let int_vars: Vec<u32> = reduced
                .iter()
                .map(|&ev| self.map_ext_var_unchecked(ev as usize) as u32)
                .collect();
            self.explicit_xors.push(XorEq {
                vars: int_vars,
                rhs,
            });
            // Allow re-initialization if new explicit XORs were added incrementally.
            self.xor_initialized = false;
        }
        if self.tensor_xor_only {
            assert!(self.lrat.is_none() && self.cfg.enable_xor && !self.cfg.enable_inproc);
            assert!((5..=64).contains(&reduced.len()) && reduced.len() == vars.len());
            for v in reduced {
                self.freeze_var(v);
            }
        } else {
            self.encode_xor_cnf(&reduced, rhs);
        }
    }

    fn encode_xor_cnf(&mut self, vars: &[u32], rhs: bool) {
        match vars.len() {
            0 => {
                if rhs {
                    self.ok = false;
                }
            }
            1 => {
                self.add_clause(&[Lit::from_var(vars[0], !rhs)]);
            }
            2..=4 => {
                let k = vars.len();
                let mut cl = Vec::with_capacity(k);
                for mask in 0u32..(1u32 << k) {
                    // Clause forbids assignment where var[j] = ((mask >> j) & 1 == 1).
                    // We forbid assignments whose parity != rhs.
                    let parity = (mask.count_ones() & 1) == 1;
                    if parity != rhs {
                        cl.clear();
                        for (j, &v) in vars.iter().enumerate() {
                            let assigned_true = ((mask >> j) & 1) == 1;
                            // Literal is negated when assigned_true, so clause is falsified by `mask`.
                            cl.push(Lit::from_var(v, assigned_true));
                        }
                        self.add_clause(&cl);
                    }
                }
            }
            _ => {
                // Split: vars[0] ^ vars[1] ^ vars[2] ^ aux = 0, aux ^ vars[3..] = rhs
                let aux = self.orig_n_vars as u32;
                self.reserve_vars(self.orig_n_vars + 1);
                self.encode_xor_cnf(&[vars[0], vars[1], vars[2], aux], false);
                let mut rest = Vec::with_capacity(vars.len() - 2);
                rest.push(aux);
                rest.extend_from_slice(&vars[3..]);
                self.encode_xor_cnf(&rest, rhs);
            }
        }
    }

    #[inline]
    pub(crate) fn alloc_clause_id(&mut self) -> ClauseId {
        self.next_clause_id += 1;
        self.next_clause_id
    }

    #[inline]
    pub(crate) fn sync_clause_id(&mut self, id: ClauseId) {
        if id > self.next_clause_id {
            self.next_clause_id = id;
        }
    }

    #[inline]
    pub(crate) fn clause_id(&self, cref: u32) -> ClauseId {
        let base = cref as usize;
        let len = self.arena[base] as usize;
        let pos = base + CLAUSE_HDR_WORDS + len;
        (self.arena[pos] as u64) | ((self.arena[pos + 1] as u64) << 32)
    }

    #[inline]
    pub(crate) fn push_clause_id_words(arena: &mut Vec<u32>, id: ClauseId) {
        arena.push(id as u32);
        arena.push((id >> 32) as u32);
    }

    #[inline]
    pub(crate) fn attach_binary_dedup_proof(&mut self, a: u32, b: u32, id: ClauseId) -> bool {
        let wa = &mut self.bin_watches[(a ^ 1) as usize];
        if !wa.contains(&b) {
            wa.push(b);
            self.bin_ids[(a ^ 1) as usize].push(id);
            self.bin_watches[(b ^ 1) as usize].push(a);
            self.bin_ids[(b ^ 1) as usize].push(id);
            self.bin_clause_count += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn has_binary(&self, a: u32, b: u32) -> bool {
        self.bin_watches[(a ^ 1) as usize].contains(&b)
    }

    #[inline]
    pub(crate) fn find_binary_id_opt(&self, a: u32, b: u32) -> Option<ClauseId> {
        let wa = &self.bin_watches[(a ^ 1) as usize];
        if let Some(pos) = wa.iter().position(|&x| x == b) {
            Some(self.bin_ids[(a ^ 1) as usize][pos])
        } else {
            let wb = &self.bin_watches[(b ^ 1) as usize];
            wb.iter()
                .position(|&x| x == a)
                .map(|pos| self.bin_ids[(b ^ 1) as usize][pos])
        }
    }

    #[inline]
    pub(crate) fn find_binary_id(&self, a: u32, b: u32) -> ClauseId {
        self.find_binary_id_opt(a, b)
            .expect("binary clause missing from bin_watches in LRAT mode")
    }

    /// Proof-logging `add_clause`: assigns exact 1-based original clause IDs matching
    /// DIMACS order without prematurely simplifying against level-0 units.
    fn add_clause_proof(&mut self, lits: &[Lit]) {
        let orig_id = self.alloc_clause_id();
        if let Some(ref mut w) = self.lrat {
            w.set_last_id(orig_id);
        }
        if !self.ok {
            return;
        }
        if self.decision_level() > 0 {
            self.backtrack(0);
        }
        let mapped_storage: Vec<Lit>;
        let lits: &[Lit] = if self.ext_to_int.is_empty() {
            let mut max_var = self.n_vars;
            for &l in lits {
                let need = l.var_idx() + 1;
                if need > max_var {
                    max_var = need;
                }
            }
            if max_var > self.n_vars {
                self.reserve_internal_vars(max_var);
                self.orig_n_vars = self.n_vars;
            }
            lits
        } else {
            let mut max_ext = self.orig_n_vars;
            for &l in lits {
                let need = l.var_idx() + 1;
                if need > max_ext {
                    max_ext = need;
                }
            }
            if max_ext > self.orig_n_vars {
                self.reserve_vars(max_ext);
            }
            mapped_storage = lits.iter().map(|&l| self.map_ext_lit_unchecked(l)).collect();
            &mapped_storage
        };

        self.add_buf.clear();
        for &l in lits {
            self.add_buf.push(l.0);
        }
        self.add_buf.sort_unstable();
        self.add_buf.dedup();
        if self.add_buf.windows(2).any(|w| w[0] == (w[1] ^ 1)) {
            return; // tautology still consumed orig_id
        }

        match self.add_buf.len() {
            0 => {
                self.ok = false;
                if self.lrat_init_empty.is_none() {
                    self.lrat_init_empty = Some(orig_id);
                }
            }
            1 => {
                let u = self.add_buf[0];
                let v = (u >> 1) as usize;
                match self.eval(u) {
                    1 => {}
                    -1 => {
                        self.ok = false;
                        self.lrat_init_conflict = Some((self.unit_id[v], orig_id));
                    }
                    _ => {
                        self.enqueue(u, Reason::DECISION);
                        self.unit_id[v] = orig_id;
                    }
                }
            }
            2 => {
                let (a, b) = (self.add_buf[0], self.add_buf[1]);
                self.attach_binary_dedup_proof(a, b, orig_id);
            }
            _ => {
                let l0 = self.add_buf[0];
                let l1 = self.add_buf[1];
                let cref = self.arena.len() as u32;
                let clen = self.add_buf.len() as u32;
                self.arena.push(clen);
                self.arena.push(pack_meta(0, 0, 0));
                self.arena.extend_from_slice(&self.add_buf);
                Self::push_clause_id_words(&mut self.arena, orig_id);
                self.clause_refs.push(cref);
                self.attach_clause(cref, l0, l1, clen);
            }
        }
    }

    /// Emit LRAT unit clauses for all literals newly propagated at decision level 0,
    /// and if `confl` is `Some`, emit the final empty clause.
    pub(crate) fn log_level0_props_and_conflict(&mut self, old_trail_len: usize, confl: Option<&Conflict>) {
        debug_assert_eq!(self.decision_level(), 0);
        let new_len = self.trail.len();
        for idx in old_trail_len..new_len {
            let lit = self.trail[idx];
            let v = (lit >> 1) as usize;
            if self.unit_id[v] != 0 {
                continue;
            }
            let r = self.vardata[v].reason;
            self.lrat_hints.clear();
            self.lrat_hint_set.clear();
            if r.is_binary() {
                let other = r.payload();
                let u_id = self.unit_id[(other >> 1) as usize];
                let b_id = self.bin_reason_id[v];
                let b_id = if b_id != 0 {
                    b_id
                } else {
                    self.find_binary_id(other, lit)
                };
                debug_assert!(u_id != 0 && b_id != 0);
                if self.lrat_hint_set.insert(u_id) {
                    self.lrat_hints.push(u_id);
                }
                if self.lrat_hint_set.insert(b_id) {
                    self.lrat_hints.push(b_id);
                }
            } else if r.is_clause() {
                let cref = r.payload();
                let base = cref as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 0..len {
                    let q = self.arena[start + k];
                    if q != lit {
                        let u_id = self.unit_id[(q >> 1) as usize];
                        debug_assert!(u_id != 0);
                        if self.lrat_hint_set.insert(u_id) {
                            self.lrat_hints.push(u_id);
                        }
                    }
                }
                let cid = self.clause_id(cref);
                if self.lrat_hint_set.insert(cid) {
                    self.lrat_hints.push(cid);
                }
            } else if r.is_xor() {
                let (m_id, r_id) = r.xor_ids();
                let new_id = self.certify_xor_row(m_id, r_id, Some(lit));
                if !self.xor_temp_del_ids.is_empty() {
                    if let Some(ref mut w) = self.lrat {
                        w.delete_clauses(&self.xor_temp_del_ids);
                    }
                    self.xor_temp_del_ids.clear();
                }
                self.unit_id[v] = new_id;
                continue;
            } else {
                continue;
            }
            let new_id = self.alloc_clause_id();
            if let Some(ref mut w) = self.lrat {
                w.add_clause(new_id, &[lit], &self.lrat_hints);
            }
            self.unit_id[v] = new_id;
        }

        if let Some(c) = confl {
            if !self.lrat_empty_emitted {
                self.lrat_hints.clear();
                self.lrat_hint_set.clear();
                match *c {
                    Conflict::Binary(a, b) => {
                        let ua = self.unit_id[(a >> 1) as usize];
                        let ub = self.unit_id[(b >> 1) as usize];
                        let bid = if self.bin_conflict_id != 0 {
                            self.bin_conflict_id
                        } else {
                            self.find_binary_id(a, b)
                        };
                        if self.lrat_hint_set.insert(ua) {
                            self.lrat_hints.push(ua);
                        }
                        if self.lrat_hint_set.insert(ub) {
                            self.lrat_hints.push(ub);
                        }
                        if self.lrat_hint_set.insert(bid) {
                            self.lrat_hints.push(bid);
                        }
                    }
                    Conflict::Clause(cref) => {
                        let base = cref as usize;
                        let len = self.arena[base] as usize;
                        let start = base + CLAUSE_HDR_WORDS;
                        for k in 0..len {
                            let u_id = self.unit_id[(self.arena[start + k] >> 1) as usize];
                            if self.lrat_hint_set.insert(u_id) {
                                self.lrat_hints.push(u_id);
                            }
                        }
                        let cid = self.clause_id(cref);
                        if self.lrat_hint_set.insert(cid) {
                            self.lrat_hints.push(cid);
                        }
                    }
                    Conflict::Xor(m_id, r_id) => {
                        let _ = self.certify_xor_row(m_id, r_id, None);
                        if !self.xor_temp_del_ids.is_empty() {
                            if let Some(ref mut w) = self.lrat {
                                w.delete_clauses(&self.xor_temp_del_ids);
                            }
                            self.xor_temp_del_ids.clear();
                        }
                        self.lrat_empty_emitted = true;
                        return;
                    }
                }
                let empty_id = self.alloc_clause_id();
                if let Some(ref mut w) = self.lrat {
                    w.add_clause(empty_id, &[], &self.lrat_hints);
                }
                self.lrat_empty_emitted = true;
            }
        }
    }

    /// Solve without assumptions.
    pub fn solve(&mut self, budget: SolveBudget) -> SolveStatus {
        self.solve_with_assumptions(&[], budget)
    }

    /// Solve under temporary assumptions `assumps`.
    /// On [`SolveStatus::Unsat`], [`Solver::failed_assumptions`] contains the subset of
    /// `assumps` responsible for unsatisfiability (empty if the base formula is UNSAT).
    pub fn solve_with_assumptions(
        &mut self,
        assumps: &[Lit],
        budget: SolveBudget,
    ) -> SolveStatus {
        if self.lrat.is_some() {
            self.solve_loop::<true>(assumps, budget)
        } else {
            self.solve_loop::<false>(assumps, budget)
        }
    }

    fn solve_loop<const PROOF: bool>(
        &mut self,
        assumps: &[Lit],
        budget: SolveBudget,
    ) -> SolveStatus {
        self.has_model = false;
        self.failed_assumps.clear();
        if self.decision_level() > 0 {
            self.backtrack(0);
        }
        if !self.ok {
            if PROOF && !self.lrat_empty_emitted {
                if let Some(orig_id) = self.lrat_init_empty.take() {
                    let empty_id = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause(empty_id, &[], &[orig_id]);
                    }
                    self.lrat_empty_emitted = true;
                } else if let Some((u1, u2)) = self.lrat_init_conflict.take() {
                    let empty_id = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause(empty_id, &[], &[u1, u2]);
                    }
                    self.lrat_empty_emitted = true;
                }
            }
            return SolveStatus::Unsat;
        }
        let pre_len = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_len, Some(&cfl));
            }
            self.ok = false;
            return SolveStatus::Unsat;
        }
        if PROOF && self.trail.len() > pre_len {
            self.log_level0_props_and_conflict(pre_len, None);
        }
        // In LRAT proof mode, compact away initial level-0 falsified literals first so
        // certified congruence closure (multi-pass RUP + certified Tarjan SCC),
        // biclique factoring (RAT), and failed-literal probing + dominator HBR (RUP)
        // see all simplified gates before search.
        if PROOF && !self.proof_inproc_done && self.conflicts == 0 {
            self.proof_inproc_done = true;
            // Level-0 compaction loop (strips cube / fixed literals with 1-step RUP proofs).
            for _ in 0..4 {
                let pre_c = self.trail.len();
                self.reduce_db_and_compact_inner::<true>(false);
                if !self.ok {
                    return SolveStatus::Unsat;
                }
                let pre_p = self.trail.len();
                if let Some(cfl) = self.propagate_inner::<false, true>(u32::MAX) {
                    self.log_level0_props_and_conflict(pre_p, Some(&cfl));
                    self.ok = false;
                    return SolveStatus::Unsat;
                }
                if self.trail.len() > pre_p {
                    self.log_level0_props_and_conflict(pre_p, None);
                }
                if self.trail.len() == pre_c {
                    break;
                }
            }
            if self.cfg.enable_congruence {
                let m0 = self.inproc_tarjan_scc_impl::<true>();
                if !self.ok {
                    return SolveStatus::Unsat;
                }
                if m0 > 0 {
                    let pre_p = self.trail.len();
                    if let Some(cfl) = self.propagate_inner::<false, true>(u32::MAX) {
                        self.log_level0_props_and_conflict(pre_p, Some(&cfl));
                        self.ok = false;
                        return SolveStatus::Unsat;
                    }
                    if self.trail.len() > pre_p {
                        self.log_level0_props_and_conflict(pre_p, None);
                    }
                    self.reduce_db_and_compact_inner::<true>(false);
                    if !self.ok {
                        return SolveStatus::Unsat;
                    }
                }
                self.run_congruence_impl::<true>();
                if !self.ok {
                    return SolveStatus::Unsat;
                }
            }
            if self.cfg.enable_factor {
                self.run_factor_impl::<true>();
                if !self.ok {
                    return SolveStatus::Unsat;
                }
            }
            if self.cfg.enable_inproc {
                self.run_probe_hbr_impl::<true>();
                if !self.ok {
                    return SolveStatus::Unsat;
                }
                let m_scc = self.inproc_tarjan_scc_impl::<true>();
                if !self.ok {
                    return SolveStatus::Unsat;
                }
                if m_scc > 0 {
                    let pre_p = self.trail.len();
                    if let Some(cfl) = self.propagate_inner::<false, true>(u32::MAX) {
                        self.log_level0_props_and_conflict(pre_p, Some(&cfl));
                        self.ok = false;
                        return SolveStatus::Unsat;
                    }
                    if self.trail.len() > pre_p {
                        self.log_level0_props_and_conflict(pre_p, None);
                    }
                    self.reduce_db_and_compact_inner::<true>(false);
                    if !self.ok {
                        return SolveStatus::Unsat;
                    }
                }
            }
            if self.cfg.enable_sweep {
                self.run_sweep_impl::<true>();
                if !self.ok {
                    return SolveStatus::Unsat;
                }
            }
        }
        // If explicit `add_xor` constraints were supplied, initialize AVX-512 Gauss-Jordan
        // immediately before search (zero overhead for pure DIMACS Gear-1 CNFs).
        if self.cfg.enable_xor && !self.xor_initialized && !self.explicit_xors.is_empty() {
            self.init_xor_engine_impl::<PROOF>();
            if !self.ok {
                return SolveStatus::Unsat;
            }
        }

        // Ensure all assumption variables exist (in external space) and are frozen.
        let mut max_ext = self.orig_n_vars;
        for &a in assumps {
            let need = a.var_idx() + 1;
            if need > max_ext {
                max_ext = need;
            }
        }
        if max_ext > self.orig_n_vars {
            self.reserve_vars(max_ext);
        }

        let mut mapped_assumps: Vec<Lit> = Vec::with_capacity(assumps.len());
        for &a in assumps {
            let ma = self.map_ext_lit_unchecked(a);
            let v = ma.var_idx();
            self.frozen[v] = 1;
            if self.has_eliminated {
                let r = self.resolve_rep(ma.0);
                let rv = (r >> 1) as usize;
                self.frozen[rv] = 1;
                if self.eliminated[rv] {
                    self.restore_eliminated_var(rv);
                }
                mapped_assumps.push(Lit(r));
            } else {
                mapped_assumps.push(ma);
            }
        }
        let eff_assumps: &[Lit] = &mapped_assumps;

        let start_conflicts = self.conflicts;
        let start_props = self.propagations;
        let deadline = budget
            .timeout_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));

        loop {
            let pre_prop_len = if PROOF && self.decision_level() == 0 {
                self.trail.len()
            } else {
                0
            };
            if let Some(confl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                self.conflicts += 1;
                self.confs_since_restart += 1;

                // Under chronological backtracking, a conflict clause may be falsified
                // entirely at a level strictly below `decision_level()`.
                let confl_lvl = if self.has_out_of_order_levels {
                    self.conflict_level(&confl)
                } else {
                    self.decision_level()
                };
                if confl_lvl == 0 {
                    if self.decision_level() > 0 {
                        self.backtrack(0);
                    }
                    if PROOF {
                        self.log_level0_props_and_conflict(pre_prop_len, Some(&confl));
                    }
                    self.ok = false;
                    return SolveStatus::Unsat;
                }
                if confl_lvl < self.decision_level() {
                    self.backtrack(confl_lvl);
                }

                // Check resource budgets and portfolio cancellation.
                if let Some(max_c) = budget.max_conflicts {
                    if self.conflicts - start_conflicts >= max_c {
                        self.backtrack(0);
                        return SolveStatus::Interrupted;
                    }
                }
                if let Some(max_p) = budget.max_propagations {
                    if self.propagations - start_props >= max_p {
                        self.backtrack(0);
                        return SolveStatus::Interrupted;
                    }
                }
                if (self.conflicts & 1023) == 0 {
                    if let Some(ref hub) = self.clause_hub {
                        if hub.cancel.load(Ordering::Relaxed) {
                            self.backtrack(0);
                            return SolveStatus::Interrupted;
                        }
                    }
                    if let Some(dl) = deadline {
                        if Instant::now() >= dl {
                            self.backtrack(0);
                            return SolveStatus::Interrupted;
                        }
                    }
                }

                if !self.cfg.focused_only {
                    self.snapshot_phases();
                }
                let (jump_level, lbd) = self.analyze::<PROOF>(confl);

                if self.cfg.auto_tiers && self.conflicts > self.next_retier_conflicts {
                    self.update_tier_limits();
                    self.glue_interval = (self.glue_interval * 2).min(65_536);
                    self.next_retier_conflicts = self.conflicts + self.glue_interval;
                }

                // Chronological backtracking (Nadel & Ryvchin / Kissat):
                // when `confl_lvl - jump_level > chrono_threshold`, backtrack to `confl_lvl - 1`
                // while assigning the asserting literal at its true logical level `jump_level`.
                let use_chrono = !PROOF
                    && eff_assumps.is_empty()
                    && !self.has_xor_matrices
                    && self.cfg.chrono_threshold < u32::MAX
                    && confl_lvl > jump_level
                    && (confl_lvl - jump_level) > self.cfg.chrono_threshold;
                let bt_level = if use_chrono {
                    self.chrono_backtracks += 1;
                    confl_lvl - 1
                } else {
                    jump_level
                };
                self.backtrack(bt_level);
                if use_chrono {
                    self.has_out_of_order_levels = true;
                }

                // Mode-clean Focused LBD EMAs (Kissat `averages.c`): pause updates during Stable
                // mode so long Stable phases cannot lift `slow_lbd` and suppress Focused restarts.
                if !self.stable {
                    self.focused_confs += 1;
                    let slow_win = if self.cfg.focused_only {
                        100_000
                    } else {
                        10_000
                    };
                    let a_fast = 1.0 / (self.focused_confs.min(33) as f64);
                    let a_slow = 1.0 / (self.focused_confs.min(slow_win) as f64);
                    self.fast_lbd += a_fast * (lbd as f64 - self.fast_lbd);
                    self.slow_lbd += a_slow * (lbd as f64 - self.slow_lbd);
                }

                // Stage short learnt clauses locally (zero mutex during conflict analysis).
                // Gimsatul adaptive filter: always export units/binaries/tier1; larger clauses
                // must beat `0.5 * slow_lbd` and `ema_size`. Never export factoring ext vars.
                if !PROOF && self.clause_hub.is_some() {
                    let a_size = 1.0 / (self.conflicts.min(10_000) as f64);
                    self.ema_size += a_size * (self.learnt.len() as f64 - self.ema_size);
                    if let Some(ref hub) = self.clause_hub {
                        let max_lbd = hub.max_export_lbd;
                        let t1 = self.tier1[self.stable as usize];
                        let len = self.learnt.len();
                        let export_ok = len <= 2
                            || (lbd <= max_lbd
                                && len <= 6
                                && (lbd <= t1
                                    || self.conflicts < 100
                                    || ((lbd as f64) <= (0.5 * self.slow_lbd).max(2.0)
                                        && (len as f64) <= self.ema_size.max(3.0))));
                        if export_ok
                            && (!self.has_ext_vars
                                || self
                                    .learnt
                                    .iter()
                                    .all(|&l| !self.is_ext_var[(l >> 1) as usize]))
                        {
                            self.export_buf.stage(
                                &self.learnt,
                                lbd,
                                max_lbd,
                                &mut self.local_export_seen,
                            );
                        }
                    }
                }

                let learnt_id = if PROOF {
                    let cid = self.alloc_clause_id();
                    if let Some(ref mut w) = self.lrat {
                        w.add_clause(cid, &self.learnt, &self.lrat_hints);
                        if !self.xor_temp_del_ids.is_empty() {
                            w.delete_clauses(&self.xor_temp_del_ids);
                            self.xor_temp_del_ids.clear();
                        }
                    }
                    cid
                } else {
                    0
                };

                let is_unit = self.learnt.len() == 1;
                match self.learnt.len() {
                    1 => {
                        let u = self.learnt[0];
                        self.enqueue_at_level(u, Reason::DECISION, 0);
                        if PROOF {
                            self.unit_id[(u >> 1) as usize] = learnt_id;
                        }
                    }
                    2 => {
                        let (l0, l1) = (self.learnt[0], self.learnt[1]);
                        if PROOF {
                            let attached = if self.attach_binary_dedup_proof(l0, l1, learnt_id) {
                                learnt_id
                            } else {
                                self.find_binary_id(l0, l1)
                            };
                            self.bin_reason_id[(l0 >> 1) as usize] = attached;
                        } else {
                            self.attach_binary_dedup(l0, l1);
                        }
                        self.enqueue_at_level(l0, Reason::binary(l1), jump_level);
                    }
                    _ => {
                        let l0 = self.learnt[0];
                        let l1 = self.learnt[1];
                        let clen = self.learnt.len() as u32;
                        let cref = self.add_clause_arena_from_learnt::<PROOF>(lbd, learnt_id);
                        self.attach_clause(cref, l0, l1, clen);
                        self.enqueue_at_level(l0, Reason::clause(cref), jump_level);
                    }
                }

                if self.stable {
                    self.heap.decay(1.0 / self.cfg.vsids_decay_stable);
                } else {
                    self.heap.decay(1.0 / self.cfg.vsids_decay_focused);
                }

                if is_unit {
                    continue;
                }

                let xor_due = self.cfg.enable_xor
                    && !self.xor_initialized
                    && self.conflicts >= self.cfg.gear2_conflict_threshold;
                let inproc_due = xor_due
                    || (self.cfg.enable_inproc
                        && self.conflicts >= self.cfg.gear2_conflict_threshold
                        && (self.conflicts >= self.vivify_limit
                            || self.conflicts >= self.inproc_limit
                            || (!PROOF
                                && ((self.cfg.enable_factor
                                    && self.conflicts >= self.factor_limit)
                                    || (self.cfg.enable_bve
                                        && self.conflicts >= self.bve_limit)))));

                let should_restart = if self.conflicts >= self.reduce_limit || inproc_due {
                    true
                } else if self.stable {
                    let lim = luby(self.luby_idx) * self.cfg.luby_base;
                    if self.confs_since_restart >= lim {
                        self.luby_idx += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    self.confs_since_restart >= self.cfg.restart_min_confs
                        && self.fast_lbd * self.cfg.restart_lbd_factor > self.slow_lbd
                };

                if should_restart {
                    self.restarts += 1;
                    self.confs_since_restart = 0;

                    if let Some(ref hub) = self.clause_hub {
                        if hub.cancel.load(Ordering::Relaxed) {
                            self.backtrack(0);
                            return SolveStatus::Interrupted;
                        }
                    }

                    // Periodic Visualis telemetry (off hot path, checked only at restarts).
                    if self.telemetry.is_some() {
                        let mut st = self.stats();
                        if let Some(ref hub) = self.clause_hub {
                            st.conflicts = st.conflicts.max(hub.live_conflicts.load(Ordering::Relaxed));
                            st.propagations = st.propagations.max(hub.live_props.load(Ordering::Relaxed));
                            st.decisions = st.decisions.max(hub.live_decisions.load(Ordering::Relaxed));
                            st.restarts = st.restarts.max(hub.live_restarts.load(Ordering::Relaxed));
                            st.viv_strengthened = st.viv_strengthened.max(hub.live_viv_strengthened.load(Ordering::Relaxed));
                            st.xor_props = st.xor_props.max(hub.live_xor_props.load(Ordering::Relaxed));
                            st.shared_imported = st.shared_imported.max(hub.live_shared_imported.load(Ordering::Relaxed));
                        }
                        if let Some(ref mut pub_) = self.telemetry {
                            let _ = pub_.maybe_emit_running(&st);
                        }
                    }

                    // Mallob-style epoch export (single lock per epoch or immediately on new unit).
                    if !PROOF && self.clause_hub.is_some() {
                        if let Some(ref hub) = self.clause_hub {
                            let dc = self.conflicts.saturating_sub(self.hub_reported_confs);
                            let dp = self.propagations.saturating_sub(self.hub_reported_props);
                            if dc >= 1000 || dp >= 100_000 {
                                let dd = self.decisions.saturating_sub(self.hub_reported_decisions);
                                let dr = self.restarts.saturating_sub(self.hub_reported_restarts);
                                let dv = self.viv_strengthened.saturating_sub(self.hub_reported_viv);
                                let dx = self.xor_props.saturating_sub(self.hub_reported_xor);
                                let ds = self.shared_imported.saturating_sub(self.hub_reported_shared);
                                hub.live_conflicts.fetch_add(dc, Ordering::Relaxed);
                                hub.live_props.fetch_add(dp, Ordering::Relaxed);
                                hub.live_decisions.fetch_add(dd, Ordering::Relaxed);
                                hub.live_restarts.fetch_add(dr, Ordering::Relaxed);
                                hub.live_viv_strengthened.fetch_add(dv, Ordering::Relaxed);
                                hub.live_xor_props.fetch_add(dx, Ordering::Relaxed);
                                hub.live_shared_imported.fetch_add(ds, Ordering::Relaxed);
                                self.hub_reported_confs = self.conflicts;
                                self.hub_reported_props = self.propagations;
                                self.hub_reported_decisions = self.decisions;
                                self.hub_reported_restarts = self.restarts;
                                self.hub_reported_viv = self.viv_strengthened;
                                self.hub_reported_xor = self.xor_props;
                                self.hub_reported_shared = self.shared_imported;
                            }
                        }
                        let conf_delta_exp =
                            self.conflicts.saturating_sub(self.last_export_confs);
                        let export_due = self.export_buf.has_units()
                            || (!self.export_buf.is_empty()
                                && (conf_delta_exp >= 2000
                                    || (conf_delta_exp >= 256
                                        && self.last_export_time.elapsed().as_millis() >= 100)));
                        if export_due {
                            let budget_lits = self
                                .clause_hub
                                .as_ref()
                                .map_or(600, |h| h.epoch_literal_budget);
                            let has_unit = self.export_buf.drain_budgeted(
                                self.worker_id,
                                budget_lits,
                                &mut self.export_batch_scratch,
                            );
                            if let Some(ref hub) = self.clause_hub {
                                self.shared_exported += hub.export_batch(
                                    self.worker_id,
                                    &self.export_batch_scratch,
                                    has_unit,
                                );
                            }
                            self.export_batch_scratch.clear();
                            self.last_export_confs = self.conflicts;
                            self.last_export_time = Instant::now();
                        }
                    }

                    let (has_unit_msg, has_non_unit_msg) = if !PROOF {
                        if let Some(ref h) = self.clause_hub {
                            let u_due = h.unit_seq.load(Ordering::Relaxed) > self.last_unit_seq;
                            let conf_delta_imp =
                                self.conflicts.saturating_sub(self.last_import_confs);
                            let nu_due = conf_delta_imp >= 256
                                && h.has_non_units(self.worker_id, self.non_unit_cursor)
                                && (conf_delta_imp >= 1000
                                    || self.last_import_time.elapsed().as_millis() >= 50);
                            (u_due, nu_due)
                        } else {
                            (false, false)
                        }
                    } else {
                        (false, false)
                    };
                    let has_shared = has_unit_msg || has_non_unit_msg;

                    let need_level0 = !eff_assumps.is_empty()
                        || inproc_due
                        || has_shared
                        || self.conflicts >= self.mode_limit
                        || self.conflicts >= self.rephase_limit
                        || self.conflicts >= self.reduce_limit;

                    if need_level0 {
                        self.backtrack(0);
                        if has_shared {
                            self.import_shared_clauses(has_non_unit_msg);
                            if !self.ok {
                                return SolveStatus::Unsat;
                            }
                        }
                        if self.conflicts >= self.mode_limit {
                            self.switch_mode();
                        }
                        if self.conflicts >= self.rephase_limit {
                            self.rephase();
                        }
                        if self.conflicts >= self.reduce_limit {
                            self.reduce_db_and_compact::<PROOF>();
                            if !self.ok {
                                return SolveStatus::Unsat;
                            }
                        }
                        // Strictly Gear 2 deferred XOR extraction + inprocessing (zero overhead below threshold).
                        if self.cfg.enable_xor
                            && !self.xor_initialized
                            && self.conflicts >= self.cfg.gear2_conflict_threshold
                        {
                            self.init_xor_engine_impl::<PROOF>();
                            if !self.ok {
                                return SolveStatus::Unsat;
                            }
                        }
                        if self.has_xor_matrices {
                            self.maybe_retire_unproductive_xors();
                        }
                        if self.cfg.enable_inproc
                            && self.conflicts >= self.cfg.gear2_conflict_threshold
                        {
                            if self.conflicts >= self.inproc_limit {
                                if PROOF {
                                    if self.conflicts >= 25_000 {
                                        let prev_u = self.probe_units;
                                        let prev_h = self.probe_hbr;
                                        let saved_xor = self.has_xor_matrices;
                                        self.has_xor_matrices = false;
                                        self.run_probe_hbr_impl::<true>();
                                        self.has_xor_matrices = saved_xor;
                                        if !self.ok {
                                            return SolveStatus::Unsat;
                                        }
                                        self.inproc_rounds += 1;
                                        if self.probe_units > prev_u || self.probe_hbr > prev_h {
                                            self.probe_backoff = 1;
                                        } else {
                                            self.probe_backoff = (self.probe_backoff * 2).min(8);
                                        }
                                        let delta = ((20_000
                                            + (self.inproc_rounds * 5_000).min(30_000))
                                            * self.probe_backoff)
                                            as f64
                                            * self.cfg.inproc_scale;
                                        self.inproc_limit =
                                            self.conflicts + (delta as u64).max(20_000);
                                    } else {
                                        self.inproc_limit = 25_000;
                                    }
                                } else {
                                    self.run_big_and_subsumption();
                                    if !self.ok {
                                        return SolveStatus::Unsat;
                                    }
                                }
                            }
                            if self.conflicts >= self.vivify_limit {
                                let saved_xor = if PROOF {
                                    let s = self.has_xor_matrices;
                                    self.has_xor_matrices = false;
                                    s
                                } else {
                                    false
                                };
                                self.run_vivify_impl::<PROOF>();
                                if PROOF {
                                    self.has_xor_matrices = saved_xor;
                                }
                                if !self.ok {
                                    return SolveStatus::Unsat;
                                }
                            }
                            if !PROOF
                                && self.cfg.enable_factor
                                && self.conflicts >= self.factor_limit
                            {
                                if self.cfg.enable_congruence {
                                    self.run_congruence();
                                    if !self.ok {
                                        return SolveStatus::Unsat;
                                    }
                                }
                                let newly_factored = self.run_factor();
                                if !self.ok {
                                    return SolveStatus::Unsat;
                                }
                                // Immediately follow productive factoring with BVE (Kissat pipeline).
                                if newly_factored > 0 && self.cfg.enable_bve {
                                    self.run_bve();
                                    if !self.ok {
                                        return SolveStatus::Unsat;
                                    }
                                }
                            }
                            if !PROOF && self.cfg.enable_bve && self.conflicts >= self.bve_limit {
                                self.run_bve();
                                if !self.ok {
                                    return SolveStatus::Unsat;
                                }
                            }
                        }
                    } else {
                        let reuse_lvl = self.compute_reuse_level();
                        self.backtrack(reuse_lvl);
                    }
                }
            } else {
                if PROOF && self.decision_level() == 0 && self.trail.len() > pre_prop_len {
                    self.log_level0_props_and_conflict(pre_prop_len, None);
                }
                // Check propagation budget if we didn't conflict.
                if let Some(max_p) = budget.max_propagations {
                    if self.propagations - start_props >= max_p {
                        self.backtrack(0);
                        return SolveStatus::Interrupted;
                    }
                }

                // First enforce assumptions.
                let mut assump_decided = false;
                while (self.decision_level() as usize) < eff_assumps.len() {
                    let a = eff_assumps[self.decision_level() as usize];
                    match self.eval(a.0) {
                        1 => {
                            // Already satisfied; push empty decision level to align levels with assumptions.
                            self.trail_lim.push(self.trail.len());
                        }
                        -1 => {
                            // Conflict with assumption `a`: extract failed assumptions core.
                            self.analyze_final(a);
                            // Map internal representatives back to original assumption literals if needed.
                            if self.has_eliminated {
                                let mut orig_failed = Vec::with_capacity(self.failed_assumps.len());
                                for &orig_a in assumps {
                                    let mapped_ext = self.map_ext_lit_unchecked(orig_a);
                                    let mapped = Lit(self.resolve_rep(mapped_ext.0));
                                    if self.failed_assumps.contains(&mapped)
                                        && !orig_failed.contains(&orig_a)
                                    {
                                        orig_failed.push(orig_a);
                                    }
                                }
                                self.failed_assumps = orig_failed;
                            }
                            self.backtrack(0);
                            return SolveStatus::Unsat;
                        }
                        _ => {
                            self.decisions += 1;
                            self.trail_lim.push(self.trail.len());
                            self.enqueue(a.0, Reason::DECISION);
                            assump_decided = true;
                            break;
                        }
                    }
                }
                if assump_decided {
                    continue;
                }

                // Normal decision.
                let Some(lit) = self.pick_branch_lit() else {
                    if self.has_eliminated {
                        self.reconstruct_model();
                    }
                    return SolveStatus::Sat;
                };
                self.decisions += 1;
                self.trail_lim.push(self.trail.len());
                self.enqueue(lit, Reason::DECISION);
            }
        }
    }

    /// Import a budgeted batch of shared clauses strictly at decision level 0.
    /// Rejects duplicates / satisfied / eliminated-var clauses, and marks imported
    /// long clauses as non-core (`lbd >= 3`, `used = 1`) so `reduce_db` quickly evicts
    /// unused foreign clauses instead of bloating watches.
    fn import_shared_clauses(&mut self, want_non_units: bool) {
        debug_assert_eq!(self.decision_level(), 0);
        let Some(hub) = self.clause_hub.as_ref().map(Arc::clone) else {
            return;
        };
        self.last_unit_seq = hub.unit_seq.load(Ordering::Acquire);
        if want_non_units {
            self.last_import_confs = self.conflicts;
            self.last_import_time = Instant::now();
        }

        let eff_limit = if !want_non_units {
            0
        } else if self.last_import_total >= 32
            && self.last_import_accepted.saturating_mul(4) < self.last_import_total
        {
            (EPOCH_IMPORT_LIMIT / 2).max(32)
        } else {
            EPOCH_IMPORT_LIMIT
        };

        let mut buf = std::mem::take(&mut self.import_buf);
        hub.import_batch(
            self.worker_id,
            &mut self.hub_cursor,
            &mut self.non_unit_cursor,
            want_non_units,
            eff_limit,
            &mut buf,
        );

        let mut accepted_now = 0usize;
        let total_now = buf.len();
        for sc in &buf {
            if !self.ok {
                break;
            }
            let raw_lits = sc.as_slice();
            let lbd = sc.lbd;
            let hash = sc.hash;
            if !self.local_import_seen.insert(hash) {
                self.shared_dropped += 1;
                continue;
            }
            self.add_buf.clear();
            let mut skip = false;
            for &raw in raw_lits {
                let Some(mapped_ext) = self.map_ext_lit_read(Lit(raw)) else {
                    skip = true;
                    break;
                };
                let l = if self.has_eliminated {
                    self.resolve_rep(mapped_ext.0)
                } else {
                    mapped_ext.0
                };
                let v = (l >> 1) as usize;
                if v >= self.n_vars || self.eliminated[v] {
                    skip = true;
                    break;
                }
                match self.eval(l) {
                    1 => {
                        skip = true;
                        break;
                    }
                    -1 => continue,
                    _ => {
                        if !self.add_buf.contains(&l) {
                            if self.add_buf.contains(&(l ^ 1)) {
                                skip = true;
                                break;
                            }
                            self.add_buf.push(l);
                        }
                    }
                }
            }
            if skip {
                self.shared_dropped += 1;
                continue;
            }
            match self.add_buf.len() {
                0 => {
                    self.shared_imported += 1;
                    accepted_now += 1;
                    self.ok = false;
                    break;
                }
                1 => {
                    let u = self.add_buf[0];
                    if self.eval(u) == 0 {
                        self.shared_imported += 1;
                        accepted_now += 1;
                        self.enqueue(u, Reason::DECISION);
                    } else {
                        self.shared_dropped += 1;
                    }
                }
                2 => {
                    let (a, b) = (self.add_buf[0], self.add_buf[1]);
                    let prev_cnt = self.bin_clause_count;
                    self.attach_binary_dedup(a, b);
                    if self.bin_clause_count > prev_cnt {
                        self.shared_imported += 1;
                        accepted_now += 1;
                    } else {
                        self.shared_dropped += 1;
                    }
                }
                _ => {
                    self.shared_imported += 1;
                    accepted_now += 1;
                    let l0 = self.add_buf[0];
                    let l1 = self.add_buf[1];
                    let cref = self.arena.len() as u32;
                    // Never lock foreign clauses into permanent Core tier (LBD <= 2);
                    // if locally useful, `bump_clause` will naturally promote them.
                    let eff_lbd = lbd.max(3).min(self.add_buf.len() as u16);
                    let clen = self.add_buf.len() as u32;
                    self.arena.push(clen);
                    self.arena.push(pack_meta(eff_lbd, 1, 1));
                    self.arena.extend_from_slice(&self.add_buf);
                    self.clause_refs.push(cref);
                    self.learnt_live += 1;
                    self.attach_clause(cref, l0, l1, clen);
                }
            }
        }
        if want_non_units {
            self.last_import_accepted = accepted_now;
            self.last_import_total = total_now;
        }
        buf.clear();
        self.import_buf = buf;
    }

    /// Value of `lit` (external literal) in the current assignment (valid after [`SolveStatus::Sat`]).
    #[inline]
    pub fn value(&self, lit: Lit) -> Option<bool> {
        let int_lit = self.map_ext_lit_read(lit)?;
        let v = int_lit.var_idx();
        if v >= self.n_vars {
            return None;
        }
        if self.has_model {
            let mv = self.model[v];
            if mv == 0 {
                return None;
            }
            return Some(if int_lit.is_neg() { mv < 0 } else { mv > 0 });
        }
        match self.eval(int_lit.0) {
            1 => Some(true),
            -1 => Some(false),
            _ => None,
        }
    }

    /// Subset of assumptions responsible for UNSAT on the most recent `solve_with_assumptions`.
    #[inline]
    pub fn failed_assumptions(&self) -> &[Lit] {
        &self.failed_assumps
    }

    /// Current solver statistics.
    pub fn stats(&self) -> SolverStats {
        let mut clauses_core = 0usize;
        let mut clauses_tier2 = 0usize;
        let mut clauses_local = 0usize;
        for &cref in &self.clause_refs {
            let meta = self.arena[cref as usize + 1];
            if meta_is_learnt(meta) && !meta_is_deleted(meta) {
                let lbd = meta_lbd(meta);
                if lbd <= 2 {
                    clauses_core += 1;
                } else if lbd <= 6 {
                    clauses_tier2 += 1;
                } else {
                    clauses_local += 1;
                }
            }
        }
        SolverStats {
            conflicts: self.conflicts,
            propagations: self.propagations,
            decisions: self.decisions,
            restarts: self.restarts,
            learnt_clauses: self.learnt_live,
            bin_clauses: self.bin_clause_count,
            otfs_strengthened: self.otfs_strengthened,
            mode_switches: self.mode_switches,
            rephases: self.rephase_count,
            stable_mode: self.stable,
            lbd_fast: self.fast_lbd,
            lbd_slow: self.slow_lbd,
            clauses_core,
            clauses_tier2,
            clauses_local,
            scc_merged: self.scc_merged,
            trans_red_removed: self.trans_red_removed,
            probe_units: self.probe_units,
            probe_hbr: self.probe_hbr,
            viv_strengthened: self.viv_strengthened,
            viv_deleted: self.viv_deleted,
            viv_units: self.viv_units,
            subsumed: self.subsumed,
            ssr_strengthened: self.ssr_strengthened,
            bve_eliminated: self.bve_eliminated,
            factored_vars: self.factored_vars,
            congruent_merged: self.congruent_merged,
            swept_units: self.swept_units,
            swept_equivs: self.swept_equivs,
            prefork_ms: self.prefork_ms,
            xor_extracted_eqs: self.xor_extracted_eqs,
            xor_components: self.xor_components,
            xor_props: self.xor_props,
            xor_conflicts: self.xor_conflicts,
            shared_imported: self.shared_imported,
            shared_dropped: self.shared_dropped,
            shared_exported: self.shared_exported,
            agg_propagations: self.propagations,
            agg_conflicts: self.conflicts,
            agg_decisions: self.decisions,
            agg_restarts: self.restarts,
            agg_viv_strengthened: self.viv_strengthened,
            agg_xor_props: self.xor_props,
            active_threads: 1,
            shrink_removed: self.shrink_removed,
            chrono_backtracks: self.chrono_backtracks,
        }
    }

    /// Access current configuration (for future modules).
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &SolverConfig {
        &self.cfg
    }

    // ---- Internal core primitives ----

    #[inline]
    pub(crate) fn decision_level(&self) -> u32 {
        self.trail_lim.len() as u32
    }

    #[inline]
    pub(crate) fn eval(&self, lit: u32) -> i8 {
        self.values[lit as usize]
    }

    #[inline]
    pub(crate) fn enqueue(&mut self, lit: u32, reason: Reason) {
        let lvl = self.decision_level();
        self.enqueue_at_level(lit, reason, lvl);
    }

    #[inline]
    fn enqueue_at_level(&mut self, lit: u32, reason: Reason, level: u32) {
        let v = (lit >> 1) as usize;
        self.values[lit as usize] = 1;
        self.values[(lit ^ 1) as usize] = -1;
        self.vardata[v] = VarData { level, reason };
        self.trail.push(lit);
    }

    fn conflict_level(&self, confl: &Conflict) -> u32 {
        match *confl {
            Conflict::Binary(a, b) => self.vardata[(a >> 1) as usize]
                .level
                .max(self.vardata[(b >> 1) as usize].level),
            Conflict::Clause(cref) => {
                let base = cref as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                let mut mx = 0u32;
                for k in 0..len {
                    let lv = self.vardata[(self.arena[start + k] >> 1) as usize].level;
                    if lv > mx {
                        mx = lv;
                    }
                }
                mx
            }
            Conflict::Xor(_, _) => self.decision_level(),
        }
    }

    #[allow(dead_code)]
    fn add_clause_arena(&mut self, lits: &[u32], learnt: bool, lbd: u16) -> u32 {
        let cref = self.arena.len() as u32;
        let used = if learnt { 1 } else { 0 };
        let flags = if learnt { 1 } else { 0 };
        self.arena.push(lits.len() as u32);
        self.arena.push(pack_meta(lbd, used, flags));
        self.arena.extend_from_slice(lits);
        self.clause_refs.push(cref);
        if learnt {
            self.learnt_live += 1;
        }
        cref
    }

    fn add_clause_arena_from_learnt<const PROOF: bool>(&mut self, lbd: u16, id: ClauseId) -> u32 {
        let cref = self.arena.len() as u32;
        self.arena.push(self.learnt.len() as u32);
        self.arena.push(pack_meta(lbd, 1, 1));
        self.arena.extend_from_slice(&self.learnt);
        if PROOF {
            Self::push_clause_id_words(&mut self.arena, id);
        }
        self.clause_refs.push(cref);
        self.learnt_live += 1;
        cref
    }

    #[inline]
    pub(crate) fn attach_binary_dedup(&mut self, a: u32, b: u32) {
        let ia = (a ^ 1) as usize;
        let ib = (b ^ 1) as usize;
        let exists = if self.bin_watches[ia].len() <= self.bin_watches[ib].len() {
            self.bin_watches[ia].contains(&b)
        } else {
            self.bin_watches[ib].contains(&a)
        };
        if !exists {
            self.bin_watches[ia].push(b);
            self.bin_watches[ib].push(a);
            self.bin_clause_count += 1;
        }
    }

    /// Fast unchecked binary insertion strictly for already-deduplicated CSR prefork loads.
    #[inline]
    pub(crate) fn attach_binary_unchecked(&mut self, a: u32, b: u32) {
        debug_assert!(a != b && a != (b ^ 1) && !self.has_binary(a, b));
        self.bin_watches[(a ^ 1) as usize].push(b);
        self.bin_watches[(b ^ 1) as usize].push(a);
        self.bin_clause_count += 1;
    }

    #[inline]
    pub(crate) fn attach_clause(&mut self, cref: u32, l0: u32, l1: u32, len: u32) {
        debug_assert!(cref <= Watch::CREF_MASK);
        self.watches[(l0 ^ 1) as usize].push(Watch::new(l1, cref, len));
        self.watches[(l1 ^ 1) as usize].push(Watch::new(l0, cref, len));
    }

    #[inline]
    pub(crate) fn detach_watch(&mut self, lit: u32, cref: u32) {
        let ws = &mut self.watches[(lit ^ 1) as usize];
        if let Some(pos) = ws.iter().position(|w| w.cref() == cref) {
            ws.swap_remove(pos);
        }
    }

    #[inline]
    pub(crate) fn propagate(&mut self) -> Option<Conflict> {
        self.propagate_inner::<false, false>(u32::MAX)
    }

    pub(crate) fn propagate_inner<const IGNORE: bool, const PROOF: bool>(
        &mut self,
        ignore_cref: u32,
    ) -> Option<Conflict> {
        loop {
            if let Some(cfl) = self.propagate_clauses::<IGNORE, PROOF>(ignore_cref) {
                return Some(cfl);
            }
            if !self.has_xor_matrices || self.qhead_xor >= self.trail.len() {
                return None;
            }
            let p = unsafe { *self.trail.get_unchecked(self.qhead_xor) };
            self.qhead_xor += 1;
            let pv = (p >> 1) as usize;
            if unsafe { *self.in_xor.get_unchecked(pv) } {
                if let Some(cfl) = self.propagate_xor_var(p >> 1) {
                    return Some(cfl);
                }
            }
        }
    }

    #[inline(always)]
    fn propagate_clauses<const IGNORE: bool, const PROOF: bool>(
        &mut self,
        ignore_cref: u32,
    ) -> Option<Conflict> {
        let cur_lvl = self.trail_lim.len() as u32;
        let values = &mut self.values;
        let vardata = &mut self.vardata;
        let trail = &mut self.trail;
        let bin_watches = &self.bin_watches;
        let bin_ids = &self.bin_ids;
        let bin_reason_id = &mut self.bin_reason_id;
        let watches = &mut self.watches;
        let arena = &mut self.arena;
        let mut props = 0u64;
        debug_assert!(trail.capacity() >= vardata.len());

        loop {
            // Drain binary implication queue first (contiguous u32 slice, unchecked hot path).
            while self.qhead_bin < trail.len() {
                let p = unsafe { *trail.get_unchecked(self.qhead_bin) };
                self.qhead_bin += 1;
                props += 1;
                let false_lit = p ^ 1;
                let bw = unsafe { bin_watches.get_unchecked(p as usize) };
                for (bi, &other) in bw.iter().enumerate() {
                    let val = unsafe { *values.get_unchecked(other as usize) };
                    if val == 1 {
                        continue;
                    }
                    if val == -1 {
                        if PROOF {
                            self.bin_conflict_id = unsafe {
                                *bin_ids.get_unchecked(p as usize).get_unchecked(bi)
                            };
                        }
                        self.propagations += props;
                        return Some(Conflict::Binary(false_lit, other));
                    }
                    let v = (other >> 1) as usize;
                    unsafe {
                        *values.get_unchecked_mut(other as usize) = 1;
                        *values.get_unchecked_mut((other ^ 1) as usize) = -1;
                        *vardata.get_unchecked_mut(v) = VarData {
                            level: cur_lvl,
                            reason: Reason::binary(false_lit),
                        };
                        if PROOF {
                            *bin_reason_id.get_unchecked_mut(v) =
                                *bin_ids.get_unchecked(p as usize).get_unchecked(bi);
                        }
                        let tlen = trail.len();
                        *trail.as_mut_ptr().add(tlen) = other;
                        trail.set_len(tlen + 1);
                    }
                }
            }

            if self.qhead >= trail.len() {
                self.propagations += props;
                return None;
            }

            let p = unsafe { *trail.get_unchecked(self.qhead) };
            self.qhead += 1;
            if unsafe { watches.get_unchecked(p as usize) }.is_empty() {
                continue;
            }
            let false_lit = p ^ 1;

            let mut ws = std::mem::take(unsafe { watches.get_unchecked_mut(p as usize) });
            let mut i = 0usize;
            let mut j = 0usize;
            let ws_len = ws.len();
            let mut confl: Option<Conflict> = None;

            while i < ws_len {
                let mut w = unsafe { *ws.get_unchecked(i) };
                i += 1;

                let cref = w.cref();
                if IGNORE && cref == ignore_cref {
                    if j + 1 != i {
                        unsafe { *ws.get_unchecked_mut(j) = w };
                    }
                    j += 1;
                    continue;
                }

                // Single-byte blocker check.
                if unsafe { *values.get_unchecked(w.blocker as usize) } == 1 {
                    if j + 1 != i {
                        unsafe { *ws.get_unchecked_mut(j) = w };
                    }
                    j += 1;
                    continue;
                }

                // Branchless lookahead-2 prefetch to hide L3/DRAM latency on the clause arena line.
                #[cfg(target_arch = "x86_64")]
                if i + 1 < ws_len {
                    let nw = unsafe { *ws.get_unchecked(i + 1) };
                    unsafe {
                        core::arch::x86_64::_mm_prefetch(
                            arena.as_ptr().add(nw.cref() as usize) as *const i8,
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }

                // Single cache-line fetch: inline header + literals at arena[base..].
                let base = cref as usize;
                if IGNORE {
                    let meta = unsafe { *arena.get_unchecked(base + 1) };
                    if meta_is_deleted(meta) {
                        continue;
                    }
                }
                let start = base + CLAUSE_HDR_WORDS;
                let l0 = unsafe { *arena.get_unchecked(start) };
                let l1 = unsafe { *arena.get_unchecked(start + 1) };
                // Branchless other watched literal: avoids writing to `arena` when satisfied!
                let first = l0 ^ l1 ^ false_lit;

                let fv = unsafe { *values.get_unchecked(first as usize) };
                if fv == 1 {
                    w.blocker = first;
                    unsafe { *ws.get_unchecked_mut(j) = w };
                    j += 1;
                    continue;
                }

                let tag = w.len_tag();
                if tag == Watch::TAG_LEN3 {
                    let cand = unsafe { *arena.get_unchecked(start + 2) };
                    if unsafe { *values.get_unchecked(cand as usize) } != -1 {
                        unsafe {
                            *arena.get_unchecked_mut(start) = first;
                            *arena.get_unchecked_mut(start + 1) = cand;
                            *arena.get_unchecked_mut(start + 2) = false_lit;
                            watches.get_unchecked_mut((cand ^ 1) as usize).push(
                                Watch::with_tag(first, cref, Watch::TAG_LEN3),
                            );
                        }
                        continue;
                    }
                } else if tag == Watch::TAG_LEN4 {
                    let c2 = unsafe { *arena.get_unchecked(start + 2) };
                    if unsafe { *values.get_unchecked(c2 as usize) } != -1 {
                        unsafe {
                            *arena.get_unchecked_mut(start) = first;
                            *arena.get_unchecked_mut(start + 1) = c2;
                            *arena.get_unchecked_mut(start + 2) = false_lit;
                            watches.get_unchecked_mut((c2 ^ 1) as usize).push(
                                Watch::with_tag(first, cref, Watch::TAG_LEN4),
                            );
                        }
                        continue;
                    }
                    let c3 = unsafe { *arena.get_unchecked(start + 3) };
                    if unsafe { *values.get_unchecked(c3 as usize) } != -1 {
                        unsafe {
                            *arena.get_unchecked_mut(start) = first;
                            *arena.get_unchecked_mut(start + 1) = c3;
                            *arena.get_unchecked_mut(start + 3) = false_lit;
                            watches.get_unchecked_mut((c3 ^ 1) as usize).push(
                                Watch::with_tag(first, cref, Watch::TAG_LEN4),
                            );
                        }
                        continue;
                    }
                } else {
                    let len = unsafe { *arena.get_unchecked(base) } as usize;
                    let mut found_alt = false;
                    let end = start + len;
                    for k in (start + 2)..end {
                        let cand = unsafe { *arena.get_unchecked(k) };
                        if unsafe { *values.get_unchecked(cand as usize) } != -1 {
                            unsafe {
                                *arena.get_unchecked_mut(start) = first;
                                *arena.get_unchecked_mut(start + 1) = cand;
                                *arena.get_unchecked_mut(k) = false_lit;
                                watches.get_unchecked_mut((cand ^ 1) as usize).push(
                                    Watch::with_tag(first, cref, Watch::TAG_LONG),
                                );
                            }
                            found_alt = true;
                            break;
                        }
                    }
                    if found_alt {
                        continue;
                    }
                }

                if l0 == false_lit {
                    unsafe {
                        *arena.get_unchecked_mut(start) = first;
                        *arena.get_unchecked_mut(start + 1) = false_lit;
                    }
                }
                w.blocker = first;
                unsafe { *ws.get_unchecked_mut(j) = w };
                j += 1;
                if fv == -1 {
                    confl = Some(Conflict::Clause(cref));
                    break;
                } else {
                    let fv_idx = (first >> 1) as usize;
                    unsafe {
                        *values.get_unchecked_mut(first as usize) = 1;
                        *values.get_unchecked_mut((first ^ 1) as usize) = -1;
                        *vardata.get_unchecked_mut(fv_idx) = VarData {
                            level: cur_lvl,
                            reason: Reason::clause(cref),
                        };
                        let tlen = trail.len();
                        *trail.as_mut_ptr().add(tlen) = first;
                        trail.set_len(tlen + 1);
                    }
                }
            }

            while i < ws_len {
                unsafe { *ws.get_unchecked_mut(j) = *ws.get_unchecked(i) };
                j += 1;
                i += 1;
            }
            ws.truncate(j);
            unsafe { *watches.get_unchecked_mut(p as usize) = ws };

            if confl.is_some() {
                self.propagations += props;
                return confl;
            }
        }
    }

    fn compute_reuse_level(&mut self) -> u32 {
        let cur_lvl = self.decision_level();
        if cur_lvl == 0 || self.has_out_of_order_levels {
            return 0;
        }
        if self.stable {
            let top_act = self.heap.peek_activity(&self.values, &self.eliminated);
            for lvl in 0..cur_lvl {
                let dec_lit = self.trail[self.trail_lim[lvl as usize]];
                let v = (dec_lit >> 1) as usize;
                if self.heap.activity[v] < top_act {
                    return lvl;
                }
            }
            cur_lvl
        } else {
            let top_stamp = self.vmtf.peek_stamp(&self.values, &self.eliminated);
            for lvl in 0..cur_lvl {
                let dec_lit = self.trail[self.trail_lim[lvl as usize]];
                let v = (dec_lit >> 1) as usize;
                if self.vmtf.links[v].stamp < top_stamp {
                    return lvl;
                }
            }
            cur_lvl
        }
    }

    fn backtrack(&mut self, target_level: u32) {
        if self.decision_level() <= target_level {
            return;
        }
        let limit = self.trail_lim[target_level as usize];
        if self.has_xor_matrices && self.xor_sync_cursor > limit {
            self.xor_unassign_from(limit);
        }
        if self.has_out_of_order_levels {
            let mut keep_w = limit;
            for i in limit..self.trail.len() {
                let lit = self.trail[i];
                let v = (lit >> 1) as usize;
                if self.vardata[v].level <= target_level {
                    self.trail[keep_w] = lit;
                    keep_w += 1;
                } else {
                    self.saved_phase[v] = if (lit & 1) == 0 { 1 } else { -1 };
                    self.values[v << 1] = 0;
                    self.values[(v << 1) | 1] = 0;
                    self.vmtf.on_unassign(v);
                    if self.stable {
                        self.heap.insert(v as u32);
                    }
                }
            }
            self.trail.truncate(keep_w);
            self.trail_lim.truncate(target_level as usize);
            // Re-propagate any kept literals that moved into `limit..keep_w`.
            debug_assert!(
            self.qhead >= limit
                && self.qhead_bin >= limit
                && (!self.has_xor_matrices || self.qhead_xor >= limit)
        );
            self.qhead = self.qhead.min(limit);
            self.qhead_bin = self.qhead_bin.min(limit);
            self.qhead_xor = self.qhead_xor.min(limit);
            if target_level == 0 {
                self.has_out_of_order_levels = false;
            }
            return;
        }
        let trail = &self.trail[limit..];
        if self.stable {
            for &lit in trail.iter().rev() {
                let v = (lit >> 1) as usize;
                unsafe {
                    *self.saved_phase.get_unchecked_mut(v) = if (lit & 1) == 0 { 1 } else { -1 };
                    *self.values.get_unchecked_mut(v << 1) = 0;
                    *self.values.get_unchecked_mut((v << 1) | 1) = 0;
                }
                self.vmtf.on_unassign(v);
                self.heap.insert(v as u32);
            }
        } else {
            for &lit in trail.iter().rev() {
                let v = (lit >> 1) as usize;
                unsafe {
                    *self.saved_phase.get_unchecked_mut(v) = if (lit & 1) == 0 { 1 } else { -1 };
                    *self.values.get_unchecked_mut(v << 1) = 0;
                    *self.values.get_unchecked_mut((v << 1) | 1) = 0;
                }
                self.vmtf.on_unassign(v);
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

    fn switch_mode(&mut self) {
        if self.cfg.stable_only || self.cfg.focused_only {
            self.mode_limit = u64::MAX;
            return;
        }
        self.stable = !self.stable;
        self.mode_switches += 1;
        // Bound mode phase length so late search alternates Focused/Stable like Kissat
        // instead of locking into 150k-250k conflict Stable runs.
        let max_span = 20_000u64.max(self.cfg.mode_span_init);
        self.mode_span = (((self.mode_span as f64) * 1.4) as u64 + 500).min(max_span);
        self.mode_limit = self.conflicts + self.mode_span;
        if self.stable {
            self.luby_idx = 0;
            self.heap.rebuild(&self.values, &self.eliminated);
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp_id = self.stamp_id.wrapping_add(1);
        if self.stamp_id == 0 {
            self.lbd_stamp.fill(0);
            self.stamp_id = 1;
        }
        self.stamp_id
    }

    /// Recompute dynamic Tier-1 (50%) and Tier-2 (90%) glue limits for both modes
    /// from conflict-used learnt clause LBD histograms (Kissat `tiers.c` algorithm).
    fn update_tier_limits(&mut self) {
        if !self.cfg.auto_tiers {
            return;
        }
        for mode in 0..2 {
            let used = &self.used_glue[mode];
            let total: u64 = used.iter().sum();
            if total < 64 {
                continue;
            }
            let def_t2 = if mode == 1 {
                self.cfg.tier2_lbd_stable
            } else {
                self.cfg.tier2_lbd_focused
            };
            let t1_lim = (total as f64) * 0.50;
            let t2_lim = (total as f64) * 0.90;
            let mut acc: u64 = 0;
            let mut new_t1: Option<u16> = None;
            let mut new_t2: Option<u16> = None;
            for g in 0u16..=127 {
                acc += used[g as usize];
                if new_t1.is_none() {
                    if (acc as f64) >= t1_lim {
                        new_t1 = Some(g);
                        if (acc as f64) >= t2_lim {
                            new_t2 = Some(g);
                            break;
                        }
                    }
                } else if (acc as f64) >= t2_lim {
                    new_t2 = Some(g);
                    break;
                }
            }
            let t1 = new_t1.unwrap_or(2).clamp(2, 6);
            let t2 = new_t2.unwrap_or(def_t2).clamp(t1.max(6), 16);
            self.tier1[mode] = t1;
            self.tier2[mode] = t2;
        }
    }

    fn bump_clause(&mut self, cref: u32) {
        let base = cref as usize;
        let meta = self.arena[base + 1];
        if !meta_is_learnt(meta) {
            return;
        }
        let mode = self.stable as usize;
        let t1 = self.tier1[mode];
        let old_lbd = meta_lbd(meta);
        let used_bump = if old_lbd <= t1 { 2 } else { 1 };
        let mut new_meta = meta_set_used(meta, used_bump);
        if old_lbd <= t1 {
            // Count Core usage before early return so glue-1/2 frequency is never undercounted.
            self.used_glue[mode][old_lbd.min(127) as usize] += 1;
            self.arena[base + 1] = new_meta;
            return;
        }
        let stamp = self.next_stamp();
        let len = self.arena[base] as usize;
        let start = base + CLAUSE_HDR_WORDS;
        let mut lbd = 0u16;
        for k in 0..len {
            let lv = self.vardata[(self.arena[start + k] >> 1) as usize].level as usize;
            if lv > 0 && self.lbd_stamp[lv] != stamp {
                self.lbd_stamp[lv] = stamp;
                lbd = lbd.saturating_add(1);
            }
        }
        let eff_lbd = if lbd < old_lbd {
            new_meta = meta_set_lbd(new_meta, lbd);
            if lbd <= t1 {
                new_meta = meta_set_used(new_meta, 2);
            }
            lbd
        } else {
            old_lbd
        };
        self.used_glue[mode][eff_lbd.min(127) as usize] += 1;
        self.arena[base + 1] = new_meta;
    }

    #[inline]
    fn see_lit<const PROOF: bool>(&mut self, q: u32, cur_lvl: u32, counter: &mut usize) {
        let v = (q >> 1) as usize;
        let lv = self.vardata[v].level;
        if lv == 0 {
            if PROOF {
                let uid = self.unit_id[v];
                if uid != 0 {
                    self.lrat_lvl0_hints.push(uid);
                }
            }
            return;
        }
        if self.seen[v] == 0 {
            self.seen[v] = 1;
            self.seen_list.push(v);
            self.to_bump.push(v);
            if lv == cur_lvl {
                *counter += 1;
            } else {
                self.learnt.push(q);
            }
        }
    }

    /// Apply OTFS mutation to `cref` after the fused resolution pass confirmed
    /// `R \ {~pivot} ⊆ C \ {pivot}`. When `PROOF == true`, `eff_id` is the LRAT ID
    /// of the shortened clause `C' = C \ {pivot}` and `emit_new` indicates whether a
    /// new binary clause must be inserted into `bin_watches`/`bin_ids`.
    fn apply_otfs<const PROOF: bool>(
        &mut self,
        cref: u32,
        pivot: u32,
        eff_id: ClauseId,
        emit_new: bool,
    ) {
        let base = cref as usize;
        let meta = self.arena[base + 1];
        let len = self.arena[base] as usize;
        let start = base + CLAUSE_HDR_WORDS;
        debug_assert_eq!(self.arena[start], pivot);

        self.otfs_strengthened += 1;
        let old_l0 = self.arena[start];
        let old_l1 = self.arena[start + 1];

        if len == 3 {
            let a = self.arena[start + 1];
            let b = self.arena[start + 2];
            self.arena[base + 1] = meta | FLAG_DELETED;
            if PROOF {
                // Zero stored ClauseId words so compaction never double-deletes `cid`.
                self.arena[start + len] = 0;
                self.arena[start + len + 1] = 0;
            }
            self.dirty_deleted_words += CLAUSE_HDR_WORDS + len;
            if meta_is_learnt(meta) {
                self.learnt_live -= 1;
            }
            self.detach_watch(old_l0, cref);
            self.detach_watch(old_l1, cref);
            if PROOF {
                if emit_new {
                    let inserted = self.attach_binary_dedup_proof(a, b, eff_id);
                    debug_assert!(inserted);
                }
            } else {
                self.attach_binary_dedup(a, b);
            }
            self.vardata[(pivot >> 1) as usize].reason = Reason::DECISION;
            return;
        }

        self.detach_watch(old_l0, cref);
        self.detach_watch(old_l1, cref);

        let new_len = len - 1;
        self.arena[start] = self.arena[start + new_len];
        self.arena[base] = new_len as u32;
        if PROOF {
            let id_pos = start + new_len;
            self.arena[id_pos] = eff_id as u32;
            self.arena[id_pos + 1] = (eff_id >> 32) as u32;
            self.dirty_deleted_words += 1;
        }
        if meta_is_learnt(meta) && meta_lbd(meta) > new_len as u16 {
            self.arena[base + 1] = meta_set_lbd(meta, new_len as u16);
        }

        let mut best0 = 0usize;
        let mut lvl0 = self.vardata[(self.arena[start] >> 1) as usize].level;
        for k in 1..new_len {
            let lv = self.vardata[(self.arena[start + k] >> 1) as usize].level;
            if lv > lvl0 {
                lvl0 = lv;
                best0 = k;
            }
        }
        self.arena.swap(start, start + best0);

        let mut best1 = 1usize;
        let mut lvl1 = self.vardata[(self.arena[start + 1] >> 1) as usize].level;
        for k in 2..new_len {
            let lv = self.vardata[(self.arena[start + k] >> 1) as usize].level;
            if lv > lvl1 {
                lvl1 = lv;
                best1 = k;
            }
        }
        self.arena.swap(start + 1, start + best1);

        let new_l0 = self.arena[start];
        let new_l1 = self.arena[start + 1];
        self.attach_clause(cref, new_l0, new_l1, new_len as u32);
        self.vardata[(pivot >> 1) as usize].reason = Reason::DECISION;
    }

    fn is_redundant_var(&mut self, v: usize, abs_levels: u64) -> bool {
        let vd = self.vardata[v];
        if vd.level == 0 {
            return true;
        }
        match self.seen[v] {
            1 | 2 => return true,
            3 => return false,
            _ => {}
        }
        if (abs_levels & (1u64 << (vd.level & 63))) == 0 {
            self.seen[v] = 3;
            self.seen_list.push(v);
            return false;
        }
        let r = vd.reason;
        let ok = if r.is_decision() {
            false
        } else if r.is_binary() {
            self.is_redundant_var((r.payload() >> 1) as usize, abs_levels)
        } else if r.is_xor() {
            let (m_id, r_id) = r.xor_ids();
            let base_len = self.xor_cols_scratch.len();
            {
                let mat = &self.xor_matrices[m_id as usize];
                let cols = &mut self.xor_cols_scratch;
                mat.for_each_row_col(r_id as usize, |c| {
                    let u = mat.col_to_var[c] as usize;
                    if u != v {
                        cols.push(u);
                    }
                });
            }
            let end_len = self.xor_cols_scratch.len();
            let mut all_ok = true;
            for idx in base_len..end_len {
                let u = self.xor_cols_scratch[idx];
                if !self.is_redundant_var(u, abs_levels) {
                    all_ok = false;
                    break;
                }
            }
            self.xor_cols_scratch.truncate(base_len);
            all_ok
        } else {
            let base = r.payload() as usize;
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            let mut all_ok = true;
            for k in 1..len {
                let q = self.arena[start + k];
                if !self.is_redundant_var((q >> 1) as usize, abs_levels) {
                    all_ok = false;
                    break;
                }
            }
            all_ok
        };
        self.seen[v] = if ok { 2 } else { 3 };
        self.seen_list.push(v);
        ok
    }

    fn lit_can_drop(&mut self, lit: u32, abs_levels: u64) -> bool {
        let v = (lit >> 1) as usize;
        let r = self.vardata[v].reason;
        if r.is_decision() {
            false
        } else if r.is_binary() {
            self.is_redundant_var((r.payload() >> 1) as usize, abs_levels)
        } else if r.is_xor() {
            let (m_id, r_id) = r.xor_ids();
            let base_len = self.xor_cols_scratch.len();
            {
                let mat = &self.xor_matrices[m_id as usize];
                let cols = &mut self.xor_cols_scratch;
                mat.for_each_row_col(r_id as usize, |c| {
                    let u = mat.col_to_var[c] as usize;
                    if u != v {
                        cols.push(u);
                    }
                });
            }
            let end_len = self.xor_cols_scratch.len();
            let mut all_ok = true;
            for idx in base_len..end_len {
                let u = self.xor_cols_scratch[idx];
                if !self.is_redundant_var(u, abs_levels) {
                    all_ok = false;
                    break;
                }
            }
            self.xor_cols_scratch.truncate(base_len);
            all_ok
        } else {
            let base = r.payload() as usize;
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            for k in 1..len {
                let q = self.arena[start + k];
                if !self.is_redundant_var((q >> 1) as usize, abs_levels) {
                    return false;
                }
            }
            true
        }
    }

    /// Post-order DFS over the reason DAG of dropped minimization literals to emit
    /// LRAT hints in guaranteed topological (forward propagation) order.
    fn collect_min_hints_dfs(&mut self, v: usize) {
        let vd = self.vardata[v];
        if vd.level == 0 {
            let uid = self.unit_id[v];
            if uid != 0 {
                self.lrat_lvl0_hints.push(uid);
            }
            return;
        }
        if self.seen[v] == 5 || self.seen[v] == 6 {
            return;
        }
        if self.seen[v] == 0 {
            self.seen_list.push(v);
        }
        self.seen[v] = 6;
        let r = vd.reason;
        if r.is_binary() {
            let other = r.payload();
            self.collect_min_hints_dfs((other >> 1) as usize);
            let bid = self.bin_reason_id[v];
            let bid = if bid != 0 {
                bid
            } else {
                let true_lit = if self.values[v << 1] == 1 {
                    (v as u32) << 1
                } else {
                    ((v as u32) << 1) | 1
                };
                self.find_binary_id(other, true_lit)
            };
            self.lrat_min_hints.push(bid);
        } else if r.is_xor() {
            let (m_id, r_id) = r.xor_ids();
            let base_len = self.xor_cols_scratch.len();
            {
                let mat = &self.xor_matrices[m_id as usize];
                let cols = &mut self.xor_cols_scratch;
                mat.for_each_row_col(r_id as usize, |c| {
                    let u = mat.col_to_var[c] as usize;
                    if u != v {
                        cols.push(u);
                    }
                });
            }
            let end_len = self.xor_cols_scratch.len();
            for idx in base_len..end_len {
                let u = self.xor_cols_scratch[idx];
                self.collect_min_hints_dfs(u);
            }
            self.xor_cols_scratch.truncate(base_len);
            let true_lit = if self.values[v << 1] == 1 {
                (v as u32) << 1
            } else {
                ((v as u32) << 1) | 1
            };
            let xid = self.certify_xor_row(m_id, r_id, Some(true_lit));
            self.xor_temp_del_ids.push(xid);
            self.lrat_min_hints.push(xid);
        } else if r.is_clause() {
            let cref = r.payload();
            let base = cref as usize;
            let len = self.arena[base] as usize;
            let start = base + CLAUSE_HDR_WORDS;
            for k in 1..len {
                let q = self.arena[start + k];
                self.collect_min_hints_dfs((q >> 1) as usize);
            }
            let cid = self.clause_id(cref);
            self.lrat_min_hints.push(cid);
        }
    }

    #[inline]
    fn next_shrink_stamp(&mut self) -> u32 {
        self.shrink_stamp = self.shrink_stamp.wrapping_add(1);
        if self.shrink_stamp == 0 {
            self.shrink_mark.fill(0);
            self.shrink_stamp = 1;
        }
        self.shrink_stamp
    }

    /// CaDiCaL/Kissat block-wise clause shrinking: for each decision level `lvl`
    /// containing `>= 2` literals in `self.learnt[1..]`, resolve them backward along
    /// `self.trail` within level `lvl` down to a single level-local UIP whenever all
    /// off-level dependencies are already covered by `self.learnt` or level 0.
    fn shrink_learnt_clause<const PROOF: bool>(&mut self) {
        if self.learnt.len() <= 2 {
            return;
        }
        // Sort a scratch copy of `learnt[1..]` by level descending so we NEVER disturb
        // `self.learnt` order (and VMTF bump order) unless at least one block shrinks.
        self.shrink_sorted.clear();
        self.shrink_sorted.extend_from_slice(&self.learnt[1..]);
        let vardata = &self.vardata;
        self.shrink_sorted.sort_unstable_by(|&a, &b| {
            vardata[(b >> 1) as usize]
                .level
                .cmp(&vardata[(a >> 1) as usize].level)
        });
        let sorted = std::mem::take(&mut self.shrink_sorted);

        let keep_stamp = self.next_shrink_stamp();
        for &l in &self.learnt {
            self.shrink_mark[(l >> 1) as usize] = keep_stamp;
        }

        self.shrink_buf.clear();
        self.shrink_buf.push(self.learnt[0]);

        let mut i = 0usize;
        let n = sorted.len();
        let mut any_shrunk = false;
        while i < n {
            let lvl = self.vardata[(sorted[i] >> 1) as usize].level;
            let mut j = i + 1;
            while j < n && self.vardata[(sorted[j] >> 1) as usize].level == lvl {
                j += 1;
            }
            let block_len = j - i;
            if block_len < 2 || lvl == 0 || (lvl as usize) > self.trail_lim.len() {
                self.shrink_buf.extend_from_slice(&sorted[i..j]);
                i = j;
                continue;
            }

            // Try to shrink block `sorted[i..j]` at level `lvl` to a single level-local UIP.
            let blk_stamp = self.next_shrink_stamp();
            for &l in &sorted[i..j] {
                self.shrink_mark[(l >> 1) as usize] = blk_stamp;
            }
            let lvl_start = self.trail_lim[(lvl - 1) as usize];
            let lvl_end = if (lvl as usize) < self.trail_lim.len() {
                self.trail_lim[lvl as usize]
            } else {
                self.trail.len()
            };

            let mut open = block_len;
            let mut shrunk_uip: Option<u32> = None;
            let mut aborted = false;
            let saved_sh_len = if PROOF { self.lrat_shrink_hints.len() } else { 0 };
            let saved_l0_len = if PROOF { self.lrat_lvl0_hints.len() } else { 0 };

            for idx in (lvl_start..lvl_end).rev() {
                let p = unsafe { *self.trail.get_unchecked(idx) };
                let v = (p >> 1) as usize;
                if unsafe { *self.shrink_mark.get_unchecked(v) } != blk_stamp {
                    continue;
                }
                open -= 1;
                if open == 0 {
                    shrunk_uip = Some(p ^ 1);
                    break;
                }
                let r = self.vardata[v].reason;
                if r.is_decision() || r.is_xor() {
                    aborted = true;
                    break;
                }
                if r.is_binary() {
                    let q = r.payload();
                    let u = (q >> 1) as usize;
                    let ulv = self.vardata[u].level;
                    if ulv == 0 {
                        if PROOF {
                            let uid = self.unit_id[u];
                            if uid != 0 {
                                self.lrat_lvl0_hints.push(uid);
                            }
                        }
                    } else if ulv == lvl {
                        if self.shrink_mark[u] != blk_stamp {
                            self.shrink_mark[u] = blk_stamp;
                            open += 1;
                        }
                    } else if ulv > lvl || self.shrink_mark[u] != keep_stamp {
                        aborted = true;
                        break;
                    }
                    if PROOF {
                        let bid = self.bin_reason_id[v];
                        let bid = if bid != 0 {
                            bid
                        } else {
                            self.find_binary_id(q, p)
                        };
                        self.lrat_shrink_hints.push(bid);
                    }
                } else {
                    let cref = r.payload();
                    let base = cref as usize;
                    let len = self.arena[base] as usize;
                    let start = base + CLAUSE_HDR_WORDS;
                    for k in 1..len {
                        let q = unsafe { *self.arena.get_unchecked(start + k) };
                        let u = (q >> 1) as usize;
                        let ulv = self.vardata[u].level;
                        if ulv == 0 {
                            if PROOF {
                                let uid = self.unit_id[u];
                                if uid != 0 {
                                    self.lrat_lvl0_hints.push(uid);
                                }
                            }
                            continue;
                        }
                        if ulv == lvl {
                            if self.shrink_mark[u] != blk_stamp {
                                self.shrink_mark[u] = blk_stamp;
                                open += 1;
                            }
                        } else if ulv > lvl || self.shrink_mark[u] != keep_stamp {
                            aborted = true;
                            break;
                        }
                    }
                    if aborted {
                        break;
                    }
                    if PROOF {
                        self.lrat_shrink_hints.push(self.clause_id(cref));
                    }
                }
            }

            if !aborted {
                if let Some(uip) = shrunk_uip {
                    self.shrink_buf.push(uip);
                    let uv = (uip >> 1) as usize;
                    self.shrink_mark[uv] = keep_stamp;
                    if self.seen[uv] == 0 {
                        self.seen[uv] = 1;
                        self.seen_list.push(uv);
                    }
                    self.shrink_removed += (block_len - 1) as u64;
                    any_shrunk = true;
                    i = j;
                    continue;
                }
            }
            // Aborted: restore original block literals, their keep_stamp, and truncate proof hints.
            if PROOF {
                self.lrat_shrink_hints.truncate(saved_sh_len);
                self.lrat_lvl0_hints.truncate(saved_l0_len);
            }
            for &l in &sorted[i..j] {
                self.shrink_mark[(l >> 1) as usize] = keep_stamp;
            }
            self.shrink_buf.extend_from_slice(&sorted[i..j]);
            i = j;
        }

        if any_shrunk && self.shrink_buf.len() < self.learnt.len() {
            self.learnt.clear();
            self.learnt.extend_from_slice(&self.shrink_buf);
        } else if PROOF {
            self.lrat_shrink_hints.clear();
        }
        self.shrink_sorted = sorted;
    }

    /// Kissat-style reason-side VSIDS bumping: bump non-level-0 literals appearing in the
    /// reason clauses of the remaining literals in `self.learnt[1..]` at 0.5x weight.
    fn bump_reason_literals(&mut self) {
        let stable = self.stable;
        let n = self.learnt.len();
        for idx in 1..n {
            let q = self.learnt[idx];
            let v = (q >> 1) as usize;
            let r = self.vardata[v].reason;
            if r.is_decision() || r.is_xor() {
                continue;
            }
            if r.is_binary() {
                let u = (r.payload() >> 1) as usize;
                if self.vardata[u].level > 0 && self.seen[u] == 0 {
                    self.seen[u] = 7;
                    self.seen_list.push(u);
                    self.heap.bump_scaled(u, 0.5, stable);
                }
            } else {
                let base = r.payload() as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 1..len {
                    let u = (self.arena[start + k] >> 1) as usize;
                    if self.vardata[u].level > 0 && self.seen[u] == 0 {
                        self.seen[u] = 7;
                        self.seen_list.push(u);
                        self.heap.bump_scaled(u, 0.5, stable);
                    }
                }
            }
        }
    }

    fn analyze<const PROOF: bool>(&mut self, confl: Conflict) -> (u32, u16) {
        let cur_lvl = self.decision_level();
        self.learnt.clear();
        self.learnt.push(0);
        self.seen_list.clear();
        self.to_bump.clear();
        if PROOF {
            self.lrat_lvl0_hints.clear();
            self.lrat_min_hints.clear();
            self.lrat_shrink_hints.clear();
            self.lrat_res_hints.clear();
            self.lrat_dropped.clear();
            self.lrat_hints.clear();
            self.lrat_hint_set.clear();
        }
        let mut counter = 0usize;
        let mut confl_id: ClauseId;

        match confl {
            Conflict::Binary(a, b) => {
                confl_id = if PROOF {
                    let cid = self.bin_conflict_id;
                    if cid != 0 {
                        cid
                    } else {
                        self.find_binary_id(a, b)
                    }
                } else {
                    0
                };
                self.see_lit::<PROOF>(a, cur_lvl, &mut counter);
                self.see_lit::<PROOF>(b, cur_lvl, &mut counter);
            }
            Conflict::Clause(cref) => {
                confl_id = if PROOF { self.clause_id(cref) } else { 0 };
                self.bump_clause(cref);
                let base = cref as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 0..len {
                    let q = self.arena[start + k];
                    self.see_lit::<PROOF>(q, cur_lvl, &mut counter);
                }
            }
            Conflict::Xor(m_id, r_id) => {
                confl_id = if PROOF {
                    let xid = self.certify_xor_row(m_id, r_id, None);
                    self.xor_temp_del_ids.push(xid);
                    xid
                } else {
                    0
                };
                let mut buf = std::mem::take(&mut self.xor_reason_buf);
                self.materialize_xor_reason(m_id, r_id, None, &mut buf);
                for &q in &buf {
                    self.see_lit::<PROOF>(q, cur_lvl, &mut counter);
                }
                self.xor_reason_buf = buf;
            }
        }

        let mut idx = self.trail.len();
        let ooo = self.has_out_of_order_levels;
        loop {
            let p = loop {
                idx -= 1;
                let cand = unsafe { *self.trail.get_unchecked(idx) };
                let cv = (cand >> 1) as usize;
                if unsafe { *self.seen.get_unchecked(cv) } != 0
                    && (!ooo || unsafe { self.vardata.get_unchecked(cv).level } == cur_lvl)
                {
                    break cand;
                }
            };
            counter -= 1;
            if counter == 0 {
                self.learnt[0] = p ^ 1;
                break;
            }
            let v = (p >> 1) as usize;
            // Mark `v` as resolved-out (4) so only active resolvent literals have `seen == 1`.
            self.seen[v] = 4;
            let r = self.vardata[v].reason;
            if r.is_binary() {
                if PROOF {
                    let bid = self.bin_reason_id[v];
                    let bid = if bid != 0 {
                        bid
                    } else {
                        self.find_binary_id(r.payload(), p)
                    };
                    self.lrat_res_hints.push(bid);
                }
                self.see_lit::<PROOF>(r.payload(), cur_lvl, &mut counter);
            } else if r.is_xor() {
                let (m_id, r_id) = r.xor_ids();
                if PROOF {
                    let xid = self.certify_xor_row(m_id, r_id, Some(p));
                    self.xor_temp_del_ids.push(xid);
                    self.lrat_res_hints.push(xid);
                }
                let mut buf = std::mem::take(&mut self.xor_reason_buf);
                self.materialize_xor_reason(m_id, r_id, Some(v as u32), &mut buf);
                for &q in &buf {
                    debug_assert!(
                        self.vardata[(q >> 1) as usize].level <= self.vardata[v].level,
                        "XOR reason literal level exceeds propagated literal level"
                    );
                    self.see_lit::<PROOF>(q, cur_lvl, &mut counter);
                }
                self.xor_reason_buf = buf;
            } else if r.is_clause() {
                let cref = r.payload();
                let base = cref as usize;
                let meta = self.arena[base + 1];
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                let is_learnt = meta_is_learnt(meta);
                let cid = if PROOF { self.clause_id(cref) } else { 0 };
                let prev_res_len = if PROOF {
                    let prev = self.lrat_res_hints.len();
                    self.lrat_res_hints.push(cid);
                    prev
                } else {
                    0
                };

                // Fused single pass: OTFS match count + LBD promotion + see_lit.
                let resolvent_other = counter + (self.learnt.len() - 1);
                let check_otfs = !ooo
                    && !meta_is_deleted(meta)
                    && len >= 3
                    && (len - 1) >= resolvent_other
                    && (!PROOF
                        || is_learnt
                        || self.xor_backing_ids.is_empty()
                        || !self.xor_backing_ids.contains(&cid));
                let old_lbd = meta_lbd(meta);
                let mode = self.stable as usize;
                let t1 = self.tier1[mode];
                let update_lbd = is_learnt && old_lbd > t1;
                let stamp = if update_lbd {
                    let st = self.next_stamp();
                    self.lbd_stamp[cur_lvl as usize] = st;
                    st
                } else {
                    0
                };
                let mut lbd = 1u16;
                let mut matched = 0usize;
                let mut has_lvl0 = false;

                for k in 1..len {
                    let q = unsafe { *self.arena.get_unchecked(start + k) };
                    let u = (q >> 1) as usize;
                    let lv = unsafe { self.vardata.get_unchecked(u).level };
                    if lv == 0 {
                        has_lvl0 = true;
                        if PROOF {
                            let uid = self.unit_id[u];
                            if uid != 0 {
                                self.lrat_lvl0_hints.push(uid);
                            }
                        }
                        continue;
                    }
                    if update_lbd && self.lbd_stamp[lv as usize] != stamp {
                        self.lbd_stamp[lv as usize] = stamp;
                        lbd = lbd.saturating_add(1);
                    }
                    let s = unsafe { *self.seen.get_unchecked(u) };
                    if s == 1 {
                        matched += 1;
                    } else if s == 0 {
                        unsafe { *self.seen.get_unchecked_mut(u) = 1 };
                        self.seen_list.push(u);
                        self.to_bump.push(u);
                        if lv == cur_lvl {
                            counter += 1;
                        } else {
                            self.learnt.push(q);
                        }
                    }
                }

                if is_learnt {
                    let used_bump = if old_lbd <= t1 { 2 } else { 1 };
                    let mut new_meta = meta_set_used(meta, used_bump);
                    let eff_lbd = if update_lbd && lbd < old_lbd {
                        new_meta = meta_set_lbd(new_meta, lbd);
                        if lbd <= t1 {
                            new_meta = meta_set_used(new_meta, 2);
                        }
                        lbd
                    } else {
                        old_lbd
                    };
                    self.used_glue[mode][eff_lbd.min(127) as usize] += 1;
                    self.arena[base + 1] = new_meta;
                }

                if check_otfs && !has_lvl0 && matched == resolvent_other {
                    if PROOF {
                        let (eff_id, emit_new) = if len == 3 {
                            let a = self.arena[start + 1];
                            let b = self.arena[start + 2];
                            if let Some(existing_id) = self.find_binary_id_opt(a, b) {
                                (existing_id, false)
                            } else {
                                (self.alloc_clause_id(), true)
                            }
                        } else {
                            (self.alloc_clause_id(), true)
                        };
                        if emit_new {
                            self.lrat_hints.clear();
                            self.lrat_hint_set.clear();
                            for &uid in &self.lrat_lvl0_hints {
                                if self.lrat_hint_set.insert(uid) {
                                    self.lrat_hints.push(uid);
                                }
                            }
                            if cid != 0 && self.lrat_hint_set.insert(cid) {
                                self.lrat_hints.push(cid);
                            }
                            for &rid in self.lrat_res_hints[..prev_res_len].iter().rev() {
                                if rid != 0 && self.lrat_hint_set.insert(rid) {
                                    self.lrat_hints.push(rid);
                                }
                            }
                            if confl_id != 0 && self.lrat_hint_set.insert(confl_id) {
                                self.lrat_hints.push(confl_id);
                            }
                            let c_prime = &self.arena[start + 1..start + len];
                            if let Some(ref mut w) = self.lrat {
                                w.add_clause(eff_id, c_prime, &self.lrat_hints);
                            }
                            self.lrat_hints.clear();
                            self.lrat_hint_set.clear();
                        }
                        if cid != 0 {
                            self.xor_temp_del_ids.push(cid);
                        }
                        self.apply_otfs::<true>(cref, p, eff_id, emit_new);
                        // Reset resolution chain cleanly to `eff_id` (since Res(R, C, p) == C').
                        confl_id = eff_id;
                        self.lrat_res_hints.clear();
                        self.lrat_lvl0_hints.clear();
                    } else {
                        self.apply_otfs::<false>(cref, p, 0, false);
                    }
                }
            } else {
                unreachable!("counter > 0 reached decision");
            }
        }

        // Block-wise clause shrinking (CaDiCaL/Kissat) in Gear 2 (including LRAT-certified
        // shrink hints when `PROOF == true`) when trail levels are monotonic; followed by
        // recursive minimization.
        if self.cfg.enable_shrink
            && !self.has_out_of_order_levels
            && self.conflicts >= self.cfg.gear2_conflict_threshold
        {
            self.shrink_learnt_clause::<PROOF>();
        }

        // Recursive learnt-clause minimization with abstract level bitmask.
        let mut abs_levels = 0u64;
        for &q in &self.learnt[1..] {
            abs_levels |= 1u64 << (self.vardata[(q >> 1) as usize].level & 63);
        }
        let mut w = 1usize;
        for r in 1..self.learnt.len() {
            let q = self.learnt[r];
            if !self.lit_can_drop(q, abs_levels) {
                self.learnt[w] = q;
                w += 1;
            } else if PROOF {
                self.lrat_dropped.push(q);
            }
        }
        self.learnt.truncate(w);

        if PROOF {
            for &q in &self.learnt {
                let v = (q >> 1) as usize;
                if self.seen[v] == 0 {
                    self.seen_list.push(v);
                }
                self.seen[v] = 5;
            }
            let n_dropped = self.lrat_dropped.len();
            for di in 0..n_dropped {
                let q = self.lrat_dropped[di];
                self.collect_min_hints_dfs((q >> 1) as usize);
            }
            // Assemble ordered LRAT RUP hint chain in O(H) using L1-resident stamp hash set:
            // 1) level-0 unit IDs (deduped),
            // 2) minimization hints (topologically ordered via post-order DFS),
            // 3) shrink hints (ascending decision level, forward trail order),
            // 4) resolution hints in forward trail order (reverse of backward walk),
            // 5) conflict clause ID last.
            for &uid in &self.lrat_lvl0_hints {
                if self.lrat_hint_set.insert(uid) {
                    self.lrat_hints.push(uid);
                }
            }
            for &mid in &self.lrat_min_hints {
                if self.lrat_hint_set.insert(mid) {
                    self.lrat_hints.push(mid);
                }
            }
            for &sid in self.lrat_shrink_hints.iter().rev() {
                if self.lrat_hint_set.insert(sid) {
                    self.lrat_hints.push(sid);
                }
            }
            for &rid in self.lrat_res_hints.iter().rev() {
                if self.lrat_hint_set.insert(rid) {
                    self.lrat_hints.push(rid);
                }
            }
            if confl_id != 0 && self.lrat_hint_set.insert(confl_id) {
                self.lrat_hints.push(confl_id);
            }
        }

        // Compute LBD and backtracking level.
        let stamp = self.next_stamp();
        let mut lbd = 1u16;
        self.lbd_stamp[cur_lvl as usize] = stamp;

        let bt_level = if self.learnt.len() == 1 {
            0
        } else {
            let mut max_i = 1usize;
            let mut max_lvl = self.vardata[(self.learnt[1] >> 1) as usize].level;
            for k in 1..self.learnt.len() {
                let lv = self.vardata[(self.learnt[k] >> 1) as usize].level;
                if self.lbd_stamp[lv as usize] != stamp {
                    self.lbd_stamp[lv as usize] = stamp;
                    lbd = lbd.saturating_add(1);
                }
                if lv > max_lvl {
                    max_lvl = lv;
                    max_i = k;
                }
            }
            self.learnt.swap(1, max_i);
            max_lvl
        };

        // Bump variable heuristics: always warm VSIDS; sift only in Stable mode.
        // In Focused mode, bump analyzed variables (incl. 1-UIP `learnt[0]`, already in
        // `to_bump` with no duplicates) in ascending VMTF `stamp` order (Kissat `bump.c`)
        // to preserve queue locality instead of scrambling with reverse-trail/clause order.
        let stable = self.stable;
        if stable {
            for &v in &self.to_bump {
                self.heap.bump(v, true);
            }
        } else {
            for &v in &self.to_bump {
                self.heap.bump(v, false);
            }
            let vmtf = &self.vmtf;
            self.to_bump.sort_unstable_by_key(|&v| vmtf.stamp(v));
            for &v in &self.to_bump {
                self.vmtf.bump(v, false);
            }
        }
        if self.cfg.enable_reason_bump {
            self.bump_reason_literals();
        }

        for &v in &self.seen_list {
            self.seen[v] = 0;
        }
        self.seen_list.clear();
        self.to_bump.clear();
        (bt_level, lbd)
    }

    /// Extract the subset of assumptions that falsify `failed_lit`.
    fn analyze_final(&mut self, failed_lit: Lit) {
        self.failed_assumps.clear();
        self.failed_assumps.push(failed_lit);
        if self.decision_level() == 0 {
            return;
        }
        let v0 = failed_lit.var_idx();
        if self.vardata[v0].level == 0 {
            return;
        }

        self.seen_list.clear();
        self.seen[v0] = 1;
        self.seen_list.push(v0);

        let start_idx = self.trail_lim[0];
        for i in (start_idx..self.trail.len()).rev() {
            let lit = self.trail[i];
            let v = (lit >> 1) as usize;
            if self.seen[v] == 0 {
                continue;
            }
            let r = self.vardata[v].reason;
            if r.is_decision() {
                self.failed_assumps.push(Lit(lit));
            } else if r.is_binary() {
                let u = (r.payload() >> 1) as usize;
                if self.vardata[u].level > 0 && self.seen[u] == 0 {
                    self.seen[u] = 1;
                    self.seen_list.push(u);
                }
            } else if r.is_xor() {
                let (m_id, r_id) = r.xor_ids();
                let base_len = self.xor_cols_scratch.len();
                {
                    let mat = &self.xor_matrices[m_id as usize];
                    let cols = &mut self.xor_cols_scratch;
                    mat.for_each_row_col(r_id as usize, |c| {
                        let u = mat.col_to_var[c] as usize;
                        if u != v {
                            cols.push(u);
                        }
                    });
                }
                let end_len = self.xor_cols_scratch.len();
                for idx in base_len..end_len {
                    let u = self.xor_cols_scratch[idx];
                    if self.vardata[u].level > 0 && self.seen[u] == 0 {
                        self.seen[u] = 1;
                        self.seen_list.push(u);
                    }
                }
                self.xor_cols_scratch.truncate(base_len);
            } else {
                let base = r.payload() as usize;
                let len = self.arena[base] as usize;
                let start = base + CLAUSE_HDR_WORDS;
                for k in 1..len {
                    let u = (self.arena[start + k] >> 1) as usize;
                    if self.vardata[u].level > 0 && self.seen[u] == 0 {
                        self.seen[u] = 1;
                        self.seen_list.push(u);
                    }
                }
            }
        }

        for &v in &self.seen_list {
            self.seen[v] = 0;
        }
        self.seen_list.clear();
    }

    /// Finalize an arena compaction pass, reusing scratch allocations and shrinking only
    /// when peak dead capacity exceeds 2x the live footprint above 256K words.
    pub(crate) fn swap_compacted_arena(
        &mut self,
        mut new_arena: Vec<u32>,
        mut new_refs: Vec<u32>,
        tmp: Vec<u32>,
        pre_trail_len: usize,
    ) {
        std::mem::swap(&mut self.arena, &mut new_arena);
        std::mem::swap(&mut self.clause_refs, &mut new_refs);
        let live_words = self.arena.len();
        if self.arena.capacity() > live_words.saturating_mul(2) && self.arena.capacity() > 262_144 {
            self.arena.shrink_to(live_words + live_words / 4);
        }
        if new_arena.capacity() > live_words.saturating_mul(2) && new_arena.capacity() > 262_144 {
            new_arena = Vec::with_capacity(live_words + live_words / 4);
        }
        self.compact_arena_scratch = new_arena;
        self.compact_refs_scratch = new_refs;
        self.compact_tmp_scratch = tmp;
        self.dirty_deleted_words = 0;
        self.dirty_lvl0_trail = pre_trail_len;
    }

    pub(crate) fn reduce_db_and_compact<const PROOF: bool>(&mut self) {
        self.reduce_db_and_compact_inner::<PROOF>(true);
    }

    pub(crate) fn reduce_db_and_compact_inner<const PROOF: bool>(&mut self, drop_learnt: bool) {
        // Must only be called at decision level 0.
        if PROOF {
            self.lrat_del_ids.clear();
        }
        if drop_learnt {
            self.update_tier_limits();
            let mode = self.stable as usize;
            let tier1_lbd: u16 = self.tier1[mode];
            let tier2_lbd: u16 = self.tier2[mode];
            let mut irred_long = 0usize;
            let mut core_cands: Vec<(u8, u32, usize)> = Vec::new();
            let mut cands: Vec<(u16, u32, usize)> = Vec::new();
            for &cref in &self.clause_refs {
                let base = cref as usize;
                let meta = self.arena[base + 1];
                if meta_is_deleted(meta) {
                    continue;
                }
                if !meta_is_learnt(meta) {
                    irred_long += 1;
                    continue;
                }
                let lbd = meta_lbd(meta);
                let len = self.arena[base];
                let used = meta_used(meta);
                if lbd <= tier1_lbd {
                    if len <= 3 {
                        continue; // Truly short core ternary clauses remain permanent
                    }
                    // Decay Core usage counter so stale core clauses are demoted first once
                    // Core exceeds `core_budget` (preserving zero regression on short runs).
                    self.arena[base + 1] = meta_set_used(meta, used.saturating_sub(1));
                    core_cands.push((used, len, base));
                    continue;
                }
                if lbd <= tier2_lbd && used > 0 {
                    self.arena[base + 1] = meta_set_used(meta, used - 1); // Tier-2 survival
                    continue;
                }
                cands.push((lbd, len, base));
            }
            let core_budget = (irred_long / 4).clamp(4000, 12_000);
            // Bound Core tier size (Kissat/CaDiCaL-style): demote oldest/longest Core clauses
            // beyond `core_budget` to Tier-2 with one grace cycle before eviction.
            if core_cands.len() > core_budget {
                core_cands.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
                let excess = core_cands.len() - core_budget;
                let demote_lbd = (tier1_lbd + 1).min(tier2_lbd);
                for &(_, _, base) in &core_cands[..excess] {
                    let meta = self.arena[base + 1];
                    self.arena[base + 1] = meta_set_lbd(meta_set_used(meta, 1), demote_lbd);
                }
            }
            cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            let drop_cnt = if self.cfg.focused_only {
                (cands.len() * 3) / 4
            } else {
                (cands.len() * 2) / 3
            };
            for &(_, _, base) in &cands[..drop_cnt] {
                self.arena[base + 1] |= FLAG_DELETED;
                self.dirty_deleted_words += CLAUSE_HDR_WORDS + self.arena[base] as usize;
            }
        }

        // Clear level-0 reasons so arena compaction can never leave dangling crefs.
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
            let cref = self.clause_refs[idx];
            let base = cref as usize;
            let meta = self.arena[base + 1];
            let old_id = if PROOF { self.clause_id(cref) } else { 0 };
            if meta_is_deleted(meta) {
                if PROOF && old_id != 0 {
                    self.lrat_del_ids.push(old_id);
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
            let mut sat = false;
            if PROOF {
                self.lrat_hints.clear();
                self.lrat_hint_set.clear();
            }
            for k in 0..len {
                let l = self.arena[start + k];
                match self.eval(l) {
                    1 => {
                        sat = true;
                        break;
                    }
                    -1 => {
                        if PROOF {
                            let uid = self.unit_id[(l >> 1) as usize];
                            if uid != 0 && self.lrat_hint_set.insert(uid) {
                                self.lrat_hints.push(uid);
                            }
                        }
                        continue;
                    }
                    _ => tmp.push(l),
                }
            }
            if sat {
                if PROOF && old_id != 0 {
                    self.lrat_del_ids.push(old_id);
                }
                continue;
            }
            let strengthened = tmp.len() < len;
            let eff_id = if PROOF && strengthened {
                if self.lrat_hint_set.insert(old_id) {
                    self.lrat_hints.push(old_id);
                }
                let new_id = self.alloc_clause_id();
                if let Some(ref mut w) = self.lrat {
                    w.add_clause(new_id, &tmp, &self.lrat_hints);
                }
                if old_id != 0 {
                    self.lrat_del_ids.push(old_id);
                }
                new_id
            } else {
                old_id
            };

            match tmp.len() {
                0 => {
                    if PROOF {
                        self.lrat_empty_emitted = true;
                    }
                    self.ok = false;
                    return;
                }
                1 => {
                    let u = tmp[0];
                    if self.eval(u) == 0 {
                        self.enqueue(u, Reason::DECISION);
                        if PROOF {
                            self.unit_id[(u >> 1) as usize] = eff_id;
                        }
                    } else if PROOF && strengthened {
                        self.lrat_del_ids.push(eff_id);
                    }
                }
                2 => {
                    if PROOF {
                        if !self.attach_binary_dedup_proof(tmp[0], tmp[1], eff_id) && strengthened {
                            self.lrat_del_ids.push(eff_id);
                        }
                    } else {
                        self.attach_binary_dedup(tmp[0], tmp[1]);
                    }
                }
                _ => {
                    let new_cref = new_arena.len() as u32;
                    let new_meta = pack_meta(meta_lbd(meta), meta_used(meta), meta_flags(meta));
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

        // Purge level-0 satisfied binary watches (and matching LRAT IDs in lockstep)
        // so dead binary clauses do not bloat BCP watches monotonically.
        if self.ok
            && !self.trail.is_empty()
            && (self.trail.len() != self.bin_purge_trail_len || self.reduce_count == 0)
        {
            let mut total_entries = 0usize;
            for p in 0..(2 * self.n_vars) as u32 {
                let a = p ^ 1;
                let a_sat = self.values[a as usize] == 1;
                let bw = &mut self.bin_watches[p as usize];
                if bw.is_empty() {
                    continue;
                }
                if PROOF {
                    let bi = &mut self.bin_ids[p as usize];
                    let xor_backing = &self.xor_backing_ids;
                    if a_sat && xor_backing.is_empty() {
                        for r in 0..bw.len() {
                            let b = bw[r];
                            let id = bi[r];
                            if a < b && id != 0 {
                                self.lrat_del_ids.push(id);
                            }
                        }
                        bw.clear();
                        bi.clear();
                    } else {
                        let mut w = 0usize;
                        for r in 0..bw.len() {
                            let b = bw[r];
                            let id = bi[r];
                            let protected = !xor_backing.is_empty() && xor_backing.contains(&id);
                            if !protected && (a_sat || self.values[b as usize] == 1) {
                                if a < b && id != 0 {
                                    self.lrat_del_ids.push(id);
                                }
                            } else {
                                bw[w] = b;
                                bi[w] = id;
                                w += 1;
                            }
                        }
                        bw.truncate(w);
                        bi.truncate(w);
                    }
                } else if a_sat {
                    bw.clear();
                } else {
                    bw.retain(|&b| self.values[b as usize] != 1);
                }
                total_entries += bw.len();
            }
            self.bin_clause_count = total_entries / 2;
            self.bin_purge_trail_len = self.trail.len();
        }

        if PROOF && !self.lrat_del_ids.is_empty() {
            if let Some(ref mut w) = self.lrat {
                w.delete_clauses(&self.lrat_del_ids);
            }
            self.lrat_del_ids.clear();
        }

        self.swap_compacted_arena(new_arena, new_refs, tmp, pre_trail_len);
        self.learnt_live = live_learnt;
        if drop_learnt {
            self.reduce_count += 1;
            let base_int = 900 + 200 * self.reduce_count;
            let deep_cap = ((self.conflicts as f64).sqrt() as u64 * 10).clamp(4000, 8000);
            self.reduce_limit = self.conflicts + base_int.min(deep_cap);
        }
    }

    fn rephase(&mut self) {
        match self.rephase_count & 3 {
            0 => {
                for v in 0..self.n_vars {
                    if self.best_phase[v] != 0 {
                        self.saved_phase[v] = self.best_phase[v];
                    }
                }
            }
            1 => {
                for v in 0..self.n_vars {
                    if self.target_phase[v] != 0 {
                        self.saved_phase[v] = self.target_phase[v];
                    }
                }
                self.target_trail_len = 0;
            }
            2 => {
                for p in &mut self.saved_phase {
                    *p = -*p;
                }
            }
            _ => {
                self.saved_phase.fill(-1);
                self.target_trail_len = 0;
            }
        }
        self.rephase_count += 1;
        self.rephase_limit = self.conflicts + 1000 + 250 * self.rephase_count;
    }

    fn snapshot_phases(&mut self) {
        let tlen = self.trail.len();
        if tlen > self.target_trail_len {
            self.target_trail_len = tlen;
            for &lit in &self.trail {
                let v = (lit >> 1) as usize;
                self.target_phase[v] = if (lit & 1) == 0 { 1 } else { -1 };
            }
        }
        if tlen > self.best_trail_len {
            self.best_trail_len = tlen;
            for &lit in &self.trail {
                let v = (lit >> 1) as usize;
                self.best_phase[v] = if (lit & 1) == 0 { 1 } else { -1 };
            }
        }
    }

    #[inline]
    fn next_rand_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    #[inline]
    fn pick_branch_lit(&mut self) -> Option<u32> {
        if self.stable {
            while let Some(v) = self.heap.pop_max() {
                let vi = v as usize;
                if self.values[vi << 1] == 0 && !self.eliminated[vi] {
                    let ph = if self.target_phase[vi] != 0 {
                        self.target_phase[vi]
                    } else {
                        self.saved_phase[vi]
                    };
                    return Some(if ph > 0 { v << 1 } else { (v << 1) | 1 });
                }
            }
            None
        } else {
            if self.cfg.enable_randec && self.n_vars > 0 {
                if self.randec_remaining == 0
                    && self.decision_level() <= 1
                    && self.conflicts >= self.randec_next
                {
                    let log_vars =
                        ((self.n_vars.max(10) as f64).log10().round().max(1.0)) as u64;
                    self.randec_remaining =
                        (self.cfg.randec_length as u64 * log_vars).clamp(10, 100) as u32;
                    self.randec_count += 1;
                    let interval = self
                        .cfg
                        .randec_init
                        .saturating_mul(log_vars)
                        .saturating_mul(self.randec_count.min(16));
                    self.randec_next = self.conflicts + interval;
                }
                if self.randec_remaining > 0 {
                    self.randec_remaining -= 1;
                    for _ in 0..16 {
                        let v = (self.next_rand_u64() as usize) % self.n_vars;
                        if self.values[v << 1] == 0 && !self.eliminated[v] {
                            let ph = self.saved_phase[v];
                            let vu = v as u32;
                            return Some(if ph > 0 { vu << 1 } else { (vu << 1) | 1 });
                        }
                    }
                }
            }
            let v = self.vmtf.pick(&self.values, &self.eliminated)?;
            let ph = self.saved_phase[v as usize];
            Some(if ph > 0 { v << 1 } else { (v << 1) | 1 })
        }
    }
}
