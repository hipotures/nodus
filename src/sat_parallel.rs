//! Multi-threaded portfolio SAT solver with Mallob-style budgeted clause sharing
//! and Linux CPU affinity pinning (`sat_parallel`).
//!
//! Zero external crate dependencies: uses `std::thread`, `std::sync`, sysfs
//! topology discovery, and `sched_setaffinity` on Linux.

use crate::sat_core::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig, SolverStats};
use crate::sat_telemetry::VisualisPublisher;
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
use std::thread;

/// CPU affinity pinning policy for portfolio workers.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PinMode {
    /// Do not set thread CPU affinity.
    #[default]
    Off,
    /// Pin to physical cores on the largest L3-cache CCD (3D V-Cache CCD0 on 7950X3D).
    Ccd0,
    /// Pin across all physical cores (one thread per core before using SMT siblings).
    Physical,
}

impl PinMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "ccd0" | "vcache" => Some(Self::Ccd0),
            "physical" | "phys" => Some(Self::Physical),
            _ => None,
        }
    }
}

/// Configuration for [`PortfolioSolver`].
#[derive(Clone, Copy, Debug)]
pub struct PortfolioConfig {
    pub threads: usize,
    pub pin: PinMode,
    pub base_config: SolverConfig,
}

impl Default for PortfolioConfig {
    fn default() -> Self {
        Self {
            threads: 1,
            pin: PinMode::Off,
            base_config: SolverConfig::default(),
        }
    }
}

/// Flat CSR snapshot of a simplified level-0 formula (zero per-clause heap allocations).
pub(crate) struct CsrCnf {
    pub(crate) n_vars: usize,
    pub(crate) lits: Vec<u32>,
    pub(crate) offsets: Vec<usize>,
}

enum WorkerInput {
    Csr(Arc<CsrCnf>),
    Raw(Arc<Vec<Vec<Lit>>>),
}

/// Fixed-capacity two-generation hash deduplication cache: when `curr` reaches `cap`,
/// it rotates into `prev` and `curr` starts fresh — preventing wipe-all duplicate bursts.
pub(crate) struct TwoGenSeen {
    curr: HashSet<u64>,
    prev: HashSet<u64>,
    cap: usize,
}

impl TwoGenSeen {
    /// Zero-allocation placeholder for single-thread solvers that never share clauses.
    pub(crate) fn empty() -> Self {
        Self {
            curr: HashSet::new(),
            prev: HashSet::new(),
            cap: 0,
        }
    }

    pub(crate) fn new(half_cap: usize) -> Self {
        Self {
            curr: HashSet::with_capacity(half_cap.min(4096)),
            prev: HashSet::new(),
            cap: half_cap.max(64),
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, h: u64) -> bool {
        if self.cap == 0 {
            return true;
        }
        if self.curr.contains(&h) || self.prev.contains(&h) {
            return false;
        }
        if self.curr.len() >= self.cap {
            std::mem::swap(&mut self.curr, &mut self.prev);
            self.curr.clear();
        }
        self.curr.insert(h)
    }
}

/// Inline shared clause record exchanged between portfolio workers (zero heap allocs).
#[derive(Clone, Copy)]
pub(crate) struct SharedClause {
    pub(crate) lits: [u32; 6],
    pub(crate) len: u8,
    pub(crate) lbd: u16,
    pub(crate) origin: usize,
    pub(crate) hash: u64,
}

impl SharedClause {
    const EMPTY: Self = Self {
        lits: [0; 6],
        len: 0,
        lbd: 0,
        origin: 0,
        hash: 0,
    };

    #[inline]
    pub(crate) fn from_slice(src: &[u32], lbd: u16, origin: usize, hash: u64) -> Self {
        debug_assert!(!src.is_empty() && src.len() <= 6);
        let mut lits = [0u32; 6];
        lits[..src.len()].copy_from_slice(src);
        Self {
            lits,
            len: src.len() as u8,
            lbd,
            origin,
            hash,
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.lits[..self.len as usize]
    }
}

const BUCKET_SLOTS: usize = 16;
const EMPTY_RED: u64 = u64::MAX;
const MAX_SHARED_UNITS: usize = 32_768;
const MAX_SHARED_UNIT_SEEN: usize = 65_536;

/// Tight Mallob-style per-worker literal export budget per sharing epoch.
pub(crate) const EPOCH_LITERAL_BUDGET: usize = 600;
/// Maximum non-unit clauses imported per worker in a single epoch.
pub(crate) const EPOCH_IMPORT_LIMIT: usize = 128;

#[derive(Clone, Copy)]
struct BucketSlot {
    /// Priority key: `(lbd << 32) | len` (lower is better; `u64::MAX` = empty).
    redundancy: u64,
    clause: SharedClause,
}

impl BucketSlot {
    const EMPTY: Self = Self {
        redundancy: EMPTY_RED,
        clause: SharedClause::EMPTY,
    };
}

/// Private per-destination Gimsatul priority inbox (`n_threads * BUCKET_SLOTS` inline slots).
struct PeerInbox {
    slots: Vec<BucketSlot>,
    non_empty: usize,
}

struct UnitPool {
    items: Vec<SharedClause>,
    seen: TwoGenSeen,
}

/// Per-worker priority-tiered local export buffer (zero locks, zero heap allocs on stage/drain).
///
/// Priority order when flushing at an epoch boundary:
/// 1. Level-0 units (`len == 1`) — always exported, outside literal budget.
/// 2. Binary clauses (`len == 2`).
/// 3. Glue-2 clauses (`LBD == 2`, `len <= 6`).
/// 4. Glue-3 clauses (`LBD == 3`, `len <= 6`).
#[derive(Default)]
pub(crate) struct ExportBuffer {
    units: Vec<(u32, u64)>,
    binaries: Vec<([u32; 2], u64)>,
    lbd2: Vec<([u32; 6], u8, u64)>,
    lbd3: Vec<([u32; 6], u8, u64)>,
}

impl ExportBuffer {
    #[inline]
    pub(crate) fn has_units(&self) -> bool {
        !self.units.is_empty()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.units.is_empty()
            && self.binaries.is_empty()
            && self.lbd2.is_empty()
            && self.lbd3.is_empty()
    }

    /// Stage a candidate clause locally (never takes any mutex, zero heap allocation).
    #[inline]
    pub(crate) fn stage(
        &mut self,
        lits: &[u32],
        lbd: u16,
        max_lbd: u16,
        local_seen: &mut TwoGenSeen,
    ) {
        let len = lits.len();
        if len == 0 || len > 6 {
            return;
        }
        if len > 2 && lbd > max_lbd {
            return;
        }
        let h = ClauseHub::hash_lits(lits);
        if !local_seen.insert(h) {
            return;
        }
        match len {
            1 => self.units.push((lits[0], h)),
            2 => {
                if self.binaries.len() < 1024 {
                    self.binaries.push(([lits[0], lits[1]], h));
                }
            }
            _ if lbd <= 2 => {
                if self.lbd2.len() < 512 {
                    let mut buf = [0u32; 6];
                    buf[..len].copy_from_slice(lits);
                    self.lbd2.push((buf, len as u8, h));
                }
            }
            _ => {
                if self.lbd3.len() < 256 {
                    let mut buf = [0u32; 6];
                    buf[..len].copy_from_slice(lits);
                    self.lbd3.push((buf, len as u8, h));
                }
            }
        }
    }

    /// Drain staged clauses into `out` respecting `literal_budget` (units are always
    /// included outside the budget), then discard any leftover lower-priority clauses.
    pub(crate) fn drain_budgeted(
        &mut self,
        origin: usize,
        literal_budget: usize,
        out: &mut Vec<SharedClause>,
    ) -> bool {
        out.clear();
        let mut exported_unit = false;
        for (u, h) in self.units.drain(..) {
            exported_unit = true;
            out.push(SharedClause::from_slice(&[u], 1, origin, h));
        }

        let mut used_lits = 0usize;
        for ([a, b], h) in self.binaries.drain(..) {
            if used_lits + 2 > literal_budget {
                break;
            }
            used_lits += 2;
            out.push(SharedClause::from_slice(&[a, b], 2, origin, h));
        }
        for (lits, len, h) in self.lbd2.drain(..) {
            let n = len as usize;
            if used_lits + n > literal_budget {
                break;
            }
            used_lits += n;
            out.push(SharedClause {
                lits,
                len,
                lbd: 2,
                origin,
                hash: h,
            });
        }
        for (lits, len, h) in self.lbd3.drain(..) {
            let n = len as usize;
            if used_lits + n > literal_budget {
                break;
            }
            used_lits += n;
            out.push(SharedClause {
                lits,
                len,
                lbd: 3,
                origin,
                hash: h,
            });
        }
        // Discard any unexported overflow so next epoch starts fresh.
        self.binaries.clear();
        self.lbd2.clear();
        self.lbd3.clear();
        exported_unit
    }
}

/// Low-contention Gimsatul priority-bucket clause sharing hub and cancellation coordinator.
///
/// - Level-0 units are broadcast immediately to all workers via `units` + `unit_seq`.
/// - Non-units are broadcast to all `N - 1` peers into lock-striped per-destination
///   priority-evicting buckets (`(lbd << 32) | len`) so workers keep throughput high
///   with zero global-mutex contention and never starve on `LBD <= 2` lemmas.
pub(crate) struct ClauseHub {
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) epoch_literal_budget: usize,
    pub(crate) max_export_lbd: u16,
    pub(crate) unit_seq: AtomicU64,
    pub(crate) live_conflicts: AtomicU64,
    pub(crate) live_props: AtomicU64,
    pub(crate) live_decisions: AtomicU64,
    pub(crate) live_restarts: AtomicU64,
    pub(crate) live_viv_strengthened: AtomicU64,
    pub(crate) live_xor_props: AtomicU64,
    pub(crate) live_shared_imported: AtomicU64,
    units: Mutex<UnitPool>,
    non_unit_seq: Vec<AtomicU64>,
    peer_inboxes: Vec<Mutex<PeerInbox>>,
}

impl ClauseHub {
    pub(crate) fn new(n_threads: usize) -> Self {
        let nt = n_threads.max(1);
        // Scale per-worker export budget inversely with thread count above 8T and keep
        // sharing to units, binaries, and LBD <= 2 clauses so 16T workers stay cache-hot.
        let (epoch_literal_budget, max_export_lbd) = if nt <= 8 {
            (EPOCH_LITERAL_BUDGET, 3u16)
        } else {
            ((4800 / nt).clamp(200, 350), 2u16)
        };
        let non_unit_seq: Vec<AtomicU64> = (0..nt).map(|_| AtomicU64::new(0)).collect();
        let peer_inboxes: Vec<Mutex<PeerInbox>> = (0..nt)
            .map(|_| {
                Mutex::new(PeerInbox {
                    slots: vec![BucketSlot::EMPTY; nt * BUCKET_SLOTS],
                    non_empty: 0,
                })
            })
            .collect();
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            epoch_literal_budget,
            max_export_lbd,
            unit_seq: AtomicU64::new(0),
            live_conflicts: AtomicU64::new(0),
            live_props: AtomicU64::new(0),
            live_decisions: AtomicU64::new(0),
            live_restarts: AtomicU64::new(0),
            live_viv_strengthened: AtomicU64::new(0),
            live_xor_props: AtomicU64::new(0),
            live_shared_imported: AtomicU64::new(0),
            units: Mutex::new(UnitPool {
                items: Vec::with_capacity(256),
                seen: TwoGenSeen::new(MAX_SHARED_UNIT_SEEN / 2),
            }),
            non_unit_seq,
            peer_inboxes,
        }
    }

    #[inline]
    pub(crate) fn has_non_units(&self, worker_id: usize, cursor: u64) -> bool {
        self.non_unit_seq[worker_id].load(Ordering::Relaxed) > cursor
    }

    #[inline]
    pub(crate) fn hash_lits(lits: &[u32]) -> u64 {
        // Order-independent 64-bit hash over literal codes (XOR + sum mixing).
        let mut h1 = 0x9E37_79B9_7F4A_7C15u64 ^ (lits.len() as u64);
        let mut h2 = 0xBF58_476D_1CE4_E5B9u64;
        for &l in lits {
            let mut z = (l as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 29;
            h1 ^= z;
            h2 = h2.wrapping_add(z.rotate_left(17));
        }
        h1 ^ h2.rotate_left(31)
    }

    /// Push a pre-budgeted batch: broadcast level-0 units via `units` + `unit_seq`,
    /// and broadcast non-units into every peer's lock-striped priority bucket.
    pub(crate) fn export_batch(
        &self,
        origin: usize,
        batch: &[SharedClause],
        has_unit: bool,
    ) -> u64 {
        if batch.is_empty() {
            return 0;
        }
        let mut pushed = 0u64;

        // 1. Broadcast all newly discovered level-0 units immediately.
        if has_unit {
            if let Ok(mut pool) = self.units.lock() {
                let mut u_pushed = 0u64;
                for &sc in batch {
                    if sc.len != 1 {
                        continue;
                    }
                    if !pool.seen.insert(sc.hash) {
                        continue;
                    }
                    if pool.items.len() < MAX_SHARED_UNITS {
                        pool.items.push(sc);
                        u_pushed += 1;
                    }
                }
                if u_pushed > 0 {
                    pushed += u_pushed;
                    self.unit_seq.fetch_add(1, Ordering::Release);
                }
            }
        }

        // 2. Full broadcast for non-units into per-destination lock-striped priority buckets.
        let nt = self.peer_inboxes.len();
        if nt <= 1 || !batch.iter().any(|sc| sc.len > 1) {
            return pushed;
        }

        for dst in 0..nt {
            if dst == origin {
                continue;
            }
            let mut dst_pushed = 0u64;
            if let Ok(mut inbox) = self.peer_inboxes[dst].lock() {
                let mut added_new = 0usize;
                let base = origin * BUCKET_SLOTS;
                {
                    let slots = &mut inbox.slots[base..base + BUCKET_SLOTS];
                    for &sc in batch {
                        if sc.len <= 1 {
                            continue;
                        }
                        let new_red = ((sc.lbd as u64) << 32) | (sc.len as u64);
                        let mut dup = false;
                        let mut worst_idx = 0usize;
                        let mut worst_red = 0u64;
                        for (si, slot) in slots.iter().enumerate() {
                            if slot.redundancy != EMPTY_RED && slot.clause.hash == sc.hash {
                                dup = true;
                                break;
                            }
                            if si == 0 || slot.redundancy > worst_red {
                                worst_red = slot.redundancy;
                                worst_idx = si;
                            }
                        }
                        if dup || new_red >= worst_red {
                            continue;
                        }
                        if worst_red == EMPTY_RED {
                            added_new += 1;
                        }
                        slots[worst_idx] = BucketSlot {
                            redundancy: new_red,
                            clause: sc,
                        };
                        dst_pushed += 1;
                    }
                }
                inbox.non_empty += added_new;
            }
            if dst_pushed > 0 {
                self.non_unit_seq[dst].fetch_add(1, Ordering::Release);
                pushed += dst_pushed;
            }
        }
        pushed
    }

    /// Import all newly broadcast units plus up to `max_non_units` lowest-redundancy
    /// clauses from `worker_id`'s private priority inbox.
    pub(crate) fn import_batch(
        &self,
        worker_id: usize,
        unit_cursor: &mut u64,
        non_unit_cursor: &mut u64,
        want_non_units: bool,
        max_non_units: usize,
        out: &mut Vec<SharedClause>,
    ) {
        out.clear();

        // 1. Always drain newly broadcast level-0 units (outside non-unit budget).
        if let Ok(pool) = self.units.lock() {
            let start = (*unit_cursor as usize).min(pool.items.len());
            for &sc in &pool.items[start..] {
                if sc.origin != worker_id {
                    out.push(sc);
                }
            }
            *unit_cursor = pool.items.len() as u64;
        }

        // 2. Pull the best `(lbd, len)` non-units from this worker's private priority inbox.
        if !want_non_units || max_non_units == 0 {
            return;
        }
        let nu_seq = self.non_unit_seq[worker_id].load(Ordering::Acquire);
        if nu_seq <= *non_unit_cursor {
            return;
        }

        if let Ok(mut inbox) = self.peer_inboxes[worker_id].lock() {
            if inbox.non_empty == 0 {
                *non_unit_cursor = nu_seq;
                return;
            }
            let mut ranked: Vec<(u64, usize)> = Vec::with_capacity(inbox.non_empty);
            for (idx, slot) in inbox.slots.iter().enumerate() {
                if slot.redundancy != EMPTY_RED {
                    ranked.push((slot.redundancy, idx));
                }
            }
            ranked.sort_unstable_by_key(|&(red, _)| red);
            let drained_all = ranked.len() <= max_non_units;
            let take = ranked.len().min(max_non_units);
            for &(_, idx) in &ranked[..take] {
                out.push(inbox.slots[idx].clause);
                inbox.slots[idx].redundancy = EMPTY_RED;
                inbox.non_empty = inbox.non_empty.saturating_sub(1);
            }
            if drained_all {
                *non_unit_cursor = nu_seq;
            }
        }
    }
}

/// Build a strongly diversified `SolverConfig` for portfolio worker `tid` (16 distinct profiles).
pub fn diversify_config(base: SolverConfig, tid: usize) -> SolverConfig {
    let mut cfg = base;
    cfg.seed = base
        .seed
        .wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // Worker 0 keeps the exact Phase-3/4 single-thread default (zero jitter).
    if tid == 0 {
        return cfg;
    }
    // Give all other workers small deterministic initial VSIDS/VMTF jitter so they
    // diverge immediately instead of traversing identical UNSAT subtrees.
    cfg.activity_jitter = 1e-4;

    match tid % 16 {
        // ---- Workers 0..7 (CCD0): orthogonal CDCL regimes tuned from Phase 1 ablations ----
        1 => {
            // Stable-first, positive phase, Luby 64, decay 0.955, deep mode span, tier2 12/8, sweep.
            cfg.initial_stable = true;
            cfg.initial_phase = 1;
            cfg.luby_base = 64;
            cfg.restart_min_confs = 10;
            cfg.restart_lbd_factor = 0.90;
            cfg.vsids_decay_stable = 0.955;
            cfg.vsids_decay_focused = 0.95;
            cfg.mode_span_init = 2500;
            cfg.gear2_conflict_threshold = 1800;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.enable_sweep = true;
        }
        2 => {
            // Focused-first, fast Glucose restarts (10/0.92), decay 0.95, rephase 1, tier2 10/6.
            cfg.initial_stable = false;
            cfg.initial_phase = -1;
            cfg.restart_min_confs = 10;
            cfg.restart_lbd_factor = 0.92;
            cfg.vsids_decay_stable = 0.95;
            cfg.vsids_decay_focused = 0.94;
            cfg.rephase_offset = 1;
            cfg.mode_span_init = 1500;
            cfg.tier2_lbd_stable = 10;
            cfg.tier2_lbd_focused = 6;
        }
        3 => {
            // Focused-first, deep mode span (3500), positive phase, restarts 15/0.86, tier2 10/6, sweep.
            cfg.initial_stable = false;
            cfg.initial_phase = 1;
            cfg.restart_min_confs = 15;
            cfg.restart_lbd_factor = 0.86;
            cfg.vsids_decay_stable = 0.96;
            cfg.gear2_conflict_threshold = 1200;
            cfg.mode_span_init = 3500;
            cfg.rephase_offset = 2;
            cfg.tier2_lbd_stable = 10;
            cfg.tier2_lbd_focused = 6;
            cfg.enable_sweep = true;
        }
        4 => {
            // Pure-Stable anchor, seeded alternating phase, decay 0.97, rephase 3, fixed tier2 12/8.
            cfg.initial_stable = true;
            cfg.stable_only = true;
            cfg.initial_phase = 0;
            cfg.luby_base = 96;
            cfg.restart_min_confs = 20;
            cfg.restart_lbd_factor = 0.88;
            cfg.vsids_decay_stable = 0.97;
            cfg.rephase_offset = 3;
            cfg.mode_span_init = 2200;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.auto_tiers = false;
        }
        5 => {
            // Orthogonal reason-side VSIDS/VMTF bumping with tight Glucose restarts, tier2 10/6, sweep.
            cfg.initial_stable = false;
            cfg.initial_phase = 0;
            cfg.enable_reason_bump = true;
            cfg.mode_span_init = 2000;
            cfg.restart_min_confs = 15;
            cfg.restart_lbd_factor = 0.88;
            cfg.vsids_decay_stable = 0.955;
            cfg.vsids_decay_focused = 0.94;
            cfg.rephase_offset = 1;
            cfg.gear2_conflict_threshold = 1600;
            cfg.tier2_lbd_stable = 10;
            cfg.tier2_lbd_focused = 6;
            cfg.enable_sweep = true;
        }
        6 => {
            // Pure fast-CDCL specialist (zero inproc/factor/BVE overhead), negative phase, tier2 12/8.
            cfg.initial_stable = true;
            cfg.initial_phase = -1;
            cfg.luby_base = 128;
            cfg.restart_min_confs = 35;
            cfg.restart_lbd_factor = 0.84;
            cfg.vsids_decay_stable = 0.985;
            cfg.mode_span_init = 2800;
            cfg.enable_inproc = false;
            cfg.enable_factor = false;
            cfg.enable_bve = false;
            cfg.gear2_conflict_threshold = 1500;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
        }
        7 => {
            // Focused-first, positive phase, aggressive inproc (0.65x), Luby 48, tier2 12/8, sweep.
            cfg.initial_stable = false;
            cfg.initial_phase = 1;
            cfg.restart_min_confs = 10;
            cfg.restart_lbd_factor = 0.88;
            cfg.luby_base = 48;
            cfg.vsids_decay_stable = 0.95;
            cfg.rephase_offset = 3;
            cfg.mode_span_init = 1800;
            cfg.gear2_conflict_threshold = 1000;
            cfg.inproc_scale = 0.65;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.enable_sweep = true;
        }
        // ---- Workers 8..15 (CCD1): complementary fast/deep/non-chrono/stable regimes ----
        8 => {
            // Pure-Focused anchor, very fast restarts (8/0.92), decay 0.935, fixed tier2 10/6.
            cfg.initial_stable = false;
            cfg.focused_only = true;
            cfg.initial_phase = 0;
            cfg.restart_min_confs = 8;
            cfg.restart_lbd_factor = 0.92;
            cfg.luby_base = 32;
            cfg.vsids_decay_stable = 0.945;
            cfg.vsids_decay_focused = 0.935;
            cfg.rephase_offset = 2;
            cfg.mode_span_init = 1200;
            cfg.inproc_scale = 0.8;
            cfg.tier2_lbd_stable = 10;
            cfg.tier2_lbd_focused = 6;
            cfg.auto_tiers = false;
        }
        9 => {
            // Stable-first, positive phase, Luby 80, decay 0.965, patient Glucose, tier2 12/8, sweep.
            cfg.initial_stable = true;
            cfg.initial_phase = 1;
            cfg.restart_min_confs = 45;
            cfg.restart_lbd_factor = 0.82;
            cfg.luby_base = 80;
            cfg.vsids_decay_stable = 0.965;
            cfg.rephase_offset = 1;
            cfg.mode_span_init = 3000;
            cfg.gear2_conflict_threshold = 1400;
            cfg.inproc_scale = 1.05;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.enable_sweep = true;
        }
        10 => {
            // No-shrink deep-horizon specialist (4000), negative phase, decay 0.975, tier2 12/8.
            cfg.initial_stable = false;
            cfg.initial_phase = -1;
            cfg.enable_shrink = false;
            cfg.mode_span_init = 4000;
            cfg.restart_min_confs = 30;
            cfg.restart_lbd_factor = 0.84;
            cfg.luby_base = 110;
            cfg.vsids_decay_stable = 0.975;
            cfg.gear2_conflict_threshold = 1700;
            cfg.inproc_scale = 1.0;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
        }
        11 => {
            // Stable-first, negative phase, Luby 56, decay 0.955, aggressive inproc, tier2 12/8, sweep.
            cfg.initial_stable = true;
            cfg.initial_phase = -1;
            cfg.luby_base = 56;
            cfg.restart_min_confs = 12;
            cfg.restart_lbd_factor = 0.89;
            cfg.vsids_decay_stable = 0.955;
            cfg.vsids_decay_focused = 0.945;
            cfg.rephase_offset = 2;
            cfg.mode_span_init = 2000;
            cfg.inproc_scale = 0.70;
            cfg.gear2_conflict_threshold = 1100;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.enable_sweep = true;
        }
        12 => {
            // Light-inproc non-factoring anchor, seeded phase, decay 0.96, fixed tier2 10/6.
            cfg.initial_stable = false;
            cfg.initial_phase = 0;
            cfg.restart_min_confs = 20;
            cfg.restart_lbd_factor = 0.87;
            cfg.luby_base = 100;
            cfg.vsids_decay_stable = 0.96;
            cfg.mode_span_init = 2600;
            cfg.rephase_offset = 3;
            cfg.inproc_scale = 1.6;
            cfg.enable_factor = false;
            cfg.gear2_conflict_threshold = 1900;
            cfg.tier2_lbd_stable = 10;
            cfg.tier2_lbd_focused = 6;
            cfg.auto_tiers = false;
        }
        13 => {
            // Stable-first, positive phase, Luby 140, decay 0.99, patient Glucose, tier2 12/8, sweep.
            cfg.initial_stable = true;
            cfg.initial_phase = 1;
            cfg.restart_min_confs = 60;
            cfg.restart_lbd_factor = 0.78;
            cfg.luby_base = 140;
            cfg.vsids_decay_stable = 0.99;
            cfg.mode_span_init = 3200;
            cfg.inproc_scale = 1.15;
            cfg.gear2_conflict_threshold = 1600;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.enable_sweep = true;
        }
        14 => {
            // Fast mode switching (900), non-XOR reason-bump specialist, negative phase, tier2 10/6.
            cfg.initial_stable = false;
            cfg.initial_phase = -1;
            cfg.enable_reason_bump = true;
            cfg.mode_span_init = 900;
            cfg.restart_min_confs = 12;
            cfg.restart_lbd_factor = 0.91;
            cfg.luby_base = 40;
            cfg.vsids_decay_stable = 0.94;
            cfg.vsids_decay_focused = 0.93;
            cfg.rephase_offset = 3;
            cfg.inproc_scale = 0.9;
            cfg.gear2_conflict_threshold = 1300;
            cfg.tier2_lbd_stable = 10;
            cfg.tier2_lbd_focused = 6;
        }
        _ => {
            // Pure non-chronological backjumping with deep mode span & moderate inproc, tier2 12/8, sweep.
            cfg.initial_stable = true;
            cfg.initial_phase = 0;
            cfg.chrono_threshold = u32::MAX;
            cfg.luby_base = 88;
            cfg.restart_min_confs = 15;
            cfg.restart_lbd_factor = 0.88;
            cfg.vsids_decay_stable = 0.962;
            cfg.mode_span_init = 2400;
            cfg.gear2_conflict_threshold = 1500;
            cfg.inproc_scale = 1.1;
            cfg.rephase_offset = 1;
            cfg.tier2_lbd_stable = 12;
            cfg.tier2_lbd_focused = 8;
            cfg.enable_sweep = true;
        }
    }
    if tid >= 16 {
        cfg.rephase_offset = cfg.rephase_offset.wrapping_add((tid / 16) as u64);
        cfg.gear2_conflict_threshold = cfg
            .gear2_conflict_threshold
            .saturating_add(((tid / 16) as u64) * 400);
    }
    cfg
}

fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for c in lo..=hi {
                    out.push(c);
                }
            }
        } else if let Ok(c) = p.parse::<usize>() {
            out.push(c);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn parse_cache_size_kb(s: &str) -> u64 {
    let t = s.trim();
    if let Some(n) = t.strip_suffix('K').or_else(|| t.strip_suffix('k')) {
        n.parse::<u64>().unwrap_or(0)
    } else if let Some(n) = t.strip_suffix('M').or_else(|| t.strip_suffix('m')) {
        n.parse::<u64>().unwrap_or(0) * 1024
    } else {
        t.parse::<u64>().unwrap_or(0) / 1024
    }
}

/// Discover preferred Linux CPU IDs in priority order for `pin`.
pub fn discover_cpus(pin: PinMode) -> Vec<usize> {
    if pin == PinMode::Off {
        return Vec::new();
    }
    let online = fs::read_to_string("/sys/devices/system/cpu/online")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();
    if online.is_empty() {
        return Vec::new();
    }

    // Group logical CPUs into physical cores using `thread_siblings_list`.
    let mut primary_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut phys_primaries: BTreeSet<usize> = BTreeSet::new();
    for &c in &online {
        let sib_path = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        let sibs = fs::read_to_string(&sib_path)
            .map(|s| parse_cpu_list(&s))
            .unwrap_or_else(|_| vec![c]);
        let primary = sibs.first().copied().unwrap_or(c);
        primary_of.insert(c, primary);
        phys_primaries.insert(primary);
    }

    let mut all_phys: Vec<usize> = phys_primaries.iter().copied().collect();
    let all_smt: Vec<usize> = online
        .iter()
        .copied()
        .filter(|c| !phys_primaries.contains(c))
        .collect();

    if pin == PinMode::Physical {
        all_phys.extend(all_smt);
        return all_phys;
    }

    // PinMode::Ccd0: find the L3 cache domain with the largest size (3D V-Cache CCD0).
    let mut best_l3_kb = 0u64;
    let mut best_group: Vec<usize> = Vec::new();
    for &c in &all_phys {
        let size_path = format!("/sys/devices/system/cpu/cpu{c}/cache/index3/size");
        let list_path = format!("/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list");
        let kb = fs::read_to_string(&size_path)
            .map(|s| parse_cache_size_kb(&s))
            .unwrap_or(0);
        if kb > best_l3_kb {
            if let Ok(list_s) = fs::read_to_string(&list_path) {
                let grp = parse_cpu_list(&list_s);
                if !grp.is_empty() {
                    best_l3_kb = kb;
                    best_group = grp;
                }
            }
        }
    }

    if best_group.is_empty() {
        all_phys.extend(all_smt);
        return all_phys;
    }

    let grp_set: BTreeSet<usize> = best_group.into_iter().collect();
    let mut ordered = Vec::with_capacity(online.len());
    for &c in &all_phys {
        if grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    for &c in &all_smt {
        if grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    for &c in &all_phys {
        if !grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    for &c in &all_smt {
        if !grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    ordered
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}

/// Pin the current OS thread to a single logical CPU core (best-effort; ignores failures).
pub fn pin_current_thread(cpu: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        if cpu >= 1024 {
            return false;
        }
        let mut mask = [0u64; 16];
        mask[cpu / 64] |= 1u64 << (cpu % 64);
        let rc = unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        false
    }
}

#[derive(Default)]
struct AggStats {
    propagations: u64,
    conflicts: u64,
    decisions: u64,
    restarts: u64,
    viv_strengthened: u64,
    xor_props: u64,
    shared_imported: u64,
    shared_dropped: u64,
    shared_exported: u64,
}

type WorkerTask = Box<dyn FnOnce() + Send + 'static>;

struct PoolShared {
    epoch: u64,
    shutdown: bool,
    pending: usize,
    slots: Vec<Option<WorkerTask>>,
    first_panic: Option<Box<dyn Any + Send + 'static>>,
}

/// Reusable persistent worker pool with one-time OS thread creation and CPU affinity pinning.
struct WorkerPool {
    pin: PinMode,
    shared: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    handles: Vec<Option<thread::JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(n_threads: usize, pin: PinMode) -> Self {
        let nt = n_threads.max(1);
        let cpus = discover_cpus(pin);
        let slots = (0..nt).map(|_| None).collect();
        let shared = Arc::new((
            Mutex::new(PoolShared {
                epoch: 0,
                shutdown: false,
                pending: 0,
                slots,
                first_panic: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(nt);
        for tid in 0..nt {
            let shared_c = Arc::clone(&shared);
            let pin_cpu = if !cpus.is_empty() {
                Some(cpus[tid % cpus.len()])
            } else {
                None
            };
            handles.push(Some(thread::spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut last_epoch = 0u64;
                loop {
                    let task = {
                        let (lock, cv_work, _) = &*shared_c;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if st.shutdown {
                                return;
                            }
                            if st.epoch != last_epoch {
                                last_epoch = st.epoch;
                                if let Some(t) = st.slots[tid].take() {
                                    break t;
                                }
                            }
                            st = cv_work.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    };

                    // Catch panics so worker threads stay healthy and `pending` always reaches 0.
                    let res = catch_unwind(AssertUnwindSafe(task));

                    let (lock, _, cv_done) = &*shared_c;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(payload) = res {
                        if st.first_panic.is_none() {
                            st.first_panic = Some(payload);
                        }
                    }
                    st.pending -= 1;
                    if st.pending == 0 {
                        cv_done.notify_one();
                    }
                }
            })));
        }
        Self {
            pin,
            shared,
            handles,
        }
    }

    /// Execute `tasks` on workers `0..tasks.len()` and wait until all complete.
    /// Returns the first caught panic payload (if any) without unwinding while the
    /// caller holds the shared pool mutex.
    fn execute(&mut self, tasks: Vec<WorkerTask>) -> Option<Box<dyn Any + Send + 'static>> {
        let count = tasks.len();
        debug_assert!(count <= self.handles.len());
        if count == 0 {
            return None;
        }
        {
            let (lock, cv_work, _) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert_eq!(st.pending, 0);
            st.first_panic = None;
            st.pending = count;
            for (tid, task) in tasks.into_iter().enumerate() {
                st.slots[tid] = Some(task);
            }
            st.epoch = st.epoch.wrapping_add(1);
            cv_work.notify_all();
        }
        let (lock, _, cv_done) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while st.pending > 0 {
            st = cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.first_panic.take()
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let (lock, cv_work, _) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            cv_work.notify_all();
        }
        for h in &mut self.handles {
            if let Some(jh) = h.take() {
                let _ = jh.join();
            }
        }
    }
}

struct CancelOnDrop {
    flag: Arc<AtomicBool>,
    armed: bool,
}
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

static SHARED_POOL: OnceLock<Mutex<Option<WorkerPool>>> = OnceLock::new();

/// Execute `tasks` on the process-wide persistent pinned worker pool when available.
/// Falls back to temporary spawned threads if another portfolio solve in the same process
/// currently holds the pool, preventing deadlock on concurrent `PortfolioSolver` calls.
fn execute_with_pool(n_threads: usize, pin: PinMode, tasks: Vec<WorkerTask>) {
    let pool_mutex = SHARED_POOL.get_or_init(|| Mutex::new(None));
    let mut fallback_tasks = Some(tasks);
    let panic_payload = match pool_mutex.try_lock() {
        Ok(mut guard) => {
            let needs_new = match guard.as_ref() {
                Some(p) => p.pin != pin || p.handles.len() < n_threads,
                None => true,
            };
            if needs_new {
                // Drop old pool (joins threads cleanly) before creating the replacement.
                *guard = None;
                *guard = Some(WorkerPool::new(n_threads, pin));
            }
            let batch = fallback_tasks.take().unwrap();
            guard.as_mut().unwrap().execute(batch)
        }
        Err(TryLockError::WouldBlock) => None,
        Err(TryLockError::Poisoned(poisoned)) => {
            let mut guard = poisoned.into_inner();
            let needs_new = match guard.as_ref() {
                Some(p) => p.pin != pin || p.handles.len() < n_threads,
                None => true,
            };
            if needs_new {
                *guard = None;
                *guard = Some(WorkerPool::new(n_threads, pin));
            }
            let batch = fallback_tasks.take().unwrap();
            guard.as_mut().unwrap().execute(batch)
        }
    };

    if let Some(tasks) = fallback_tasks {
        let cpus = discover_cpus(pin);
        let mut handles = Vec::with_capacity(tasks.len());
        for (tid, task) in tasks.into_iter().enumerate() {
            let pin_cpu = if !cpus.is_empty() {
                Some(cpus[tid % cpus.len()])
            } else {
                None
            };
            handles.push(thread::spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                task();
            }));
        }
        let mut first_panic: Option<Box<dyn Any + Send + 'static>> = None;
        for h in handles {
            if let Err(payload) = h.join() {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
            }
        }
        if let Some(payload) = first_panic {
            resume_unwind(payload);
        }
        return;
    }

    if let Some(payload) = panic_payload {
        resume_unwind(payload);
    }
}

/// Multi-threaded portfolio SAT solver with Mallob-style clause sharing and CPU pinning.
pub struct PortfolioSolver {
    n_vars: usize,
    cfg: PortfolioConfig,
    clauses: Vec<Vec<Lit>>,
    xors: Vec<(Vec<u32>, bool)>,
    model: Vec<i8>,
    has_model: bool,
    last_stats: SolverStats,
    telemetry: Option<VisualisPublisher>,
}

impl PortfolioSolver {
    pub fn new(n_vars: usize, cfg: PortfolioConfig) -> Self {
        Self {
            n_vars,
            cfg,
            clauses: Vec::new(),
            xors: Vec::new(),
            model: Vec::new(),
            has_model: false,
            last_stats: SolverStats::default(),
            telemetry: None,
        }
    }

    pub fn attach_telemetry(&mut self, publisher: VisualisPublisher) {
        self.telemetry = Some(publisher);
    }

    pub fn telemetry_mut(&mut self) -> Option<&mut VisualisPublisher> {
        self.telemetry.as_mut()
    }

    pub fn num_vars(&self) -> usize {
        self.n_vars
    }

    pub fn add_clause(&mut self, lits: &[Lit]) {
        for &l in lits {
            let need = l.var_idx() + 1;
            if need > self.n_vars {
                self.n_vars = need;
            }
        }
        self.clauses.push(lits.to_vec());
    }

    pub fn add_xor(&mut self, vars: &[u32], rhs: bool) {
        if let Some(&max_v) = vars.iter().max() {
            let need = max_v as usize + 1;
            if need > self.n_vars {
                self.n_vars = need;
            }
        }
        self.xors.push((vars.to_vec(), rhs));
    }

    pub fn solve(&mut self, budget: SolveBudget) -> SolveStatus {
        self.solve_impl(budget, false)
    }

    // Only the one-shot tensor encoder supplies pairwise disjoint long rows.
    // Keep a single variable namespace for the entire sharing portfolio.
    fn tensor_eligible(&self) -> bool {
        let c = self.cfg.base_config;
        if !c.enable_xor
            || c.enable_inproc
            || c.enable_bve
            || c.enable_sym_break
            || self.xors.is_empty()
            || self.xors.len() >= 16383
        {
            return false;
        }
        let mut used = vec![false; self.n_vars];
        self.xors.iter().all(|(xs, _)| {
            (5..=64).contains(&xs.len())
                && xs
                    .iter()
                    .all(|&v| !std::mem::replace(&mut used[v as usize], true))
        })
    }

    pub(crate) fn solve_tensor(&mut self, budget: SolveBudget) -> SolveStatus {
        let status = self.solve_impl(budget, self.tensor_eligible());
        if status == SolveStatus::Sat
            && self.xors.iter().any(|(xs, rhs)| {
                xs.iter()
                    .fold(false, |acc, &v| acc ^ (self.model[v as usize] > 0))
                    != *rhs
            })
        {
            self.model.clear();
            self.has_model = false;
            return SolveStatus::Interrupted;
        }
        status
    }

    fn solve_impl(&mut self, budget: SolveBudget, tensor_only: bool) -> SolveStatus {
        self.has_model = false;
        self.model.clear();
        let solve_start = std::time::Instant::now();

        // Optional per-solve static symmetry breaking (strictly pure-CNF, non-mutating:
        // never modifies `self.clauses` or `self.n_vars`, so repeated solves remain sound).
        let sym_owned = if self.cfg.base_config.enable_sym_break && self.xors.is_empty() {
            let sym = crate::sat_sym::break_symmetries(self.n_vars, &self.clauses);
            if sym.clauses.is_empty() {
                None
            } else {
                let mut combined = self.clauses.clone();
                combined.extend(sym.clauses);
                Some((sym.n_vars, combined))
            }
        } else {
            None
        };
        let (work_n_vars, work_clauses): (usize, &[Vec<Lit>]) = match sym_owned {
            Some((nv, ref wc)) => (nv, wc.as_slice()),
            None => (self.n_vars, self.clauses.as_slice()),
        };

        let n_threads = self.cfg.threads.max(1);
        if n_threads == 1 {
            if self.cfg.pin != PinMode::Off {
                let cpus = discover_cpus(self.cfg.pin);
                if let Some(&cpu) = cpus.first() {
                    pin_current_thread(cpu);
                }
            }
            let mut cfg = self.cfg.base_config;
            if tensor_only {
                cfg.enable_sweep = false;
                cfg.enable_factor = false;
                cfg.enable_congruence = false;
            }
            let mut solver = Solver::new(work_n_vars, cfg);
            for cl in work_clauses {
                solver.add_clause(cl);
            }
            solver.tensor_xor_only = tensor_only;
            for (vars, rhs) in &self.xors {
                solver.add_xor(vars, *rhs);
            }
            let status = solver.solve(budget);
            self.last_stats = solver.stats();
            if status == SolveStatus::Sat {
                self.model = vec![0; self.n_vars];
                for v in 0..self.n_vars {
                    self.model[v] = match solver.value(Lit::pos(v as u32)) {
                        Some(true) => 1,
                        Some(false) => -1,
                        None => -1,
                    };
                }
                self.has_model = true;
            }
            return status;
        }

        // Shared pre-fork simplification pass for non-trivial multi-threaded pure-CNF runs.
        // Runs SCC/ELS -> Congruence -> Bounded Factoring (delta >= 2) -> round-1 BVE once
        // on a master solver so all workers share the exact same factoring extension namespace
        // and can freely exchange learnt clauses over those factored variables.
        let (prefork_master, shared_n_vars, clauses) = if self.cfg.base_config.enable_inproc
            && self.xors.is_empty()
            && work_clauses.len() >= 2000
        {
            let t_pf = std::time::Instant::now();
            let mut mcfg = self.cfg.base_config;
            mcfg.enable_xor = false;
            let mut master = Solver::new(work_n_vars, mcfg);
            for cl in work_clauses {
                master.add_clause(cl);
            }
            if master.propagate().is_some() {
                master.ok = false;
            }
            if master.ok {
                let m = master.inproc_tarjan_scc();
                if master.ok && m > 0 && master.propagate().is_some() {
                    master.ok = false;
                }
            }
            if master.ok && master.cfg.enable_congruence {
                master.run_congruence();
                if master.ok && master.propagate().is_some() {
                    master.ok = false;
                }
            }
            if master.ok && master.cfg.enable_factor {
                master.run_factor();
                if master.ok && master.propagate().is_some() {
                    master.ok = false;
                }
            }
            if master.ok && master.cfg.enable_bve {
                master.run_bve();
                if master.ok && master.propagate().is_some() {
                    master.ok = false;
                }
            }
            if master.ok {
                // Iterate to level-0 compaction fixpoint so `export_simplified_cnf_csr`
                // cannot shrink a long clause into a duplicate binary on worker load.
                loop {
                    master.compact_clauses_level0();
                    if !master.ok || master.propagate().is_some() {
                        master.ok = false;
                        break;
                    }
                    if master.trail.len() == master.dirty_lvl0_trail {
                        break;
                    }
                }
            }
            let prefork_ms = t_pf.elapsed().as_secs_f64() * 1e3;
            master.prefork_ms = prefork_ms;

            if !master.ok {
                let mut st = master.stats();
                st.active_threads = n_threads;
                self.last_stats = st;
                return SolveStatus::Unsat;
            }
            if master.is_fully_assigned_or_eliminated() {
                master.reconstruct_model();
                let mut orig_m = vec![-1i8; self.n_vars];
                for v in 0..self.n_vars {
                    orig_m[v] = match master.value(Lit::pos(v as u32)) {
                        Some(true) => 1,
                        Some(false) => -1,
                        None => -1,
                    };
                }
                self.model = orig_m;
                self.has_model = true;
                let mut st = master.stats();
                st.active_threads = n_threads;
                self.last_stats = st;
                return SolveStatus::Sat;
            }

            let csr = master.export_simplified_cnf_csr();
            let snv = csr.n_vars;
            (Some(master), snv, WorkerInput::Csr(Arc::new(csr)))
        } else {
            (None, work_n_vars, WorkerInput::Raw(Arc::new(work_clauses.to_vec())))
        };

        let worker_budget = match budget.timeout_ms {
            Some(ms) => {
                let elapsed_ms = solve_start.elapsed().as_millis() as u64;
                if elapsed_ms >= ms {
                    self.last_stats = SolverStats::default();
                    return SolveStatus::Interrupted;
                }
                SolveBudget {
                    timeout_ms: Some(ms - elapsed_ms),
                    ..budget
                }
            }
            None => budget,
        };

        let hub = Arc::new(ClauseHub::new(n_threads));
        let xors = Arc::new(self.xors.clone());
        let n_vars = shared_n_vars;
        let orig_n_vars = self.n_vars;
        let base_cfg = self.cfg.base_config;

        let winner: Arc<Mutex<Option<(SolveStatus, Vec<i8>, SolverStats)>>> =
            Arc::new(Mutex::new(None));
        let agg: Arc<Mutex<AggStats>> = Arc::new(Mutex::new(AggStats::default()));
        let tel_slot: Arc<Mutex<Option<VisualisPublisher>>> =
            Arc::new(Mutex::new(self.telemetry.take()));

        let mut tasks: Vec<WorkerTask> = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let hub_c = Arc::clone(&hub);
            let input_c = match &clauses {
                WorkerInput::Csr(c) => WorkerInput::Csr(Arc::clone(c)),
                WorkerInput::Raw(r) => WorkerInput::Raw(Arc::clone(r)),
            };
            let xors_c = Arc::clone(&xors);
            let winner_c = Arc::clone(&winner);
            let agg_c = Arc::clone(&agg);
            let tel_c = if tid == 0 {
                Some(Arc::clone(&tel_slot))
            } else {
                None
            };
            let mut wcfg = diversify_config(base_cfg, tid);
            if tensor_only {
                wcfg.enable_sweep = false;
                wcfg.enable_bve = false;
                wcfg.enable_inproc = false;
                wcfg.enable_factor = false;
                wcfg.enable_congruence = false;
            }
            // Per-worker `enable_xor` decoupling for pure-DIMACS portfolios:
            // keep 75% of workers (incl. worker 0) on full-speed CDCL with chronological
            // backtracking and zero Gauss-Jordan tax, while a diversified 25% subset
            // (workers 1, 5, 9, 13, ...; worker 1 on 2T-3T) runs AVX-512 XOR extraction
            // on the exact same post-prefork variable space and shares implied clauses.
            if base_cfg.enable_xor && xors_c.is_empty() && n_threads >= 2 {
                let is_xor_worker = if n_threads < 4 {
                    tid == 1
                } else {
                    (tid % 4) == 1
                };
                wcfg.enable_xor = is_xor_worker;
            }

            tasks.push(Box::new(move || {
                let mut cancel_on_unwind = CancelOnDrop {
                    flag: Arc::clone(&hub_c.cancel),
                    armed: true,
                };
                let mut solver = Solver::new(n_vars, wcfg);
                solver.attach_clause_hub(Arc::clone(&hub_c), tid);
                if let Some(ref ts) = tel_c {
                    if let Some(pub_) = ts.lock().unwrap().take() {
                        solver.attach_telemetry(pub_);
                    }
                }
                match &input_c {
                    WorkerInput::Csr(csr) => {
                        let n_cl = csr.offsets.len().saturating_sub(1);
                        for i in 0..n_cl {
                            if (i & 1023) == 0 && hub_c.cancel.load(Ordering::Relaxed) {
                                if let Some(ref ts) = tel_c {
                                    *ts.lock().unwrap() = solver.take_telemetry();
                                }
                                cancel_on_unwind.armed = false;
                                return;
                            }
                            let s = csr.offsets[i];
                            let e = csr.offsets[i + 1];
                            solver.add_simplified_clause(&csr.lits[s..e]);
                        }
                        solver.mark_post_prefork();
                    }
                    WorkerInput::Raw(raw) => {
                        for cl in raw.iter() {
                            if hub_c.cancel.load(Ordering::Relaxed) {
                                if let Some(ref ts) = tel_c {
                                    *ts.lock().unwrap() = solver.take_telemetry();
                                }
                                cancel_on_unwind.armed = false;
                                return;
                            }
                            solver.add_clause(cl);
                        }
                    }
                }
                solver.tensor_xor_only = tensor_only;
                for (vars, rhs) in xors_c.iter() {
                    if hub_c.cancel.load(Ordering::Relaxed) {
                        if let Some(ref ts) = tel_c {
                            *ts.lock().unwrap() = solver.take_telemetry();
                        }
                        cancel_on_unwind.armed = false;
                        return;
                    }
                    solver.add_xor(vars, *rhs);
                }
                let status = solver.solve(worker_budget);
                let st = solver.stats();
                if let Some(ref ts) = tel_c {
                    *ts.lock().unwrap() = solver.take_telemetry();
                }

                if let Ok(mut a) = agg_c.lock() {
                    a.propagations += st.propagations;
                    a.conflicts += st.conflicts;
                    a.decisions += st.decisions;
                    a.restarts += st.restarts;
                    a.viv_strengthened += st.viv_strengthened;
                    a.xor_props += st.xor_props;
                    a.shared_imported += st.shared_imported;
                    a.shared_dropped += st.shared_dropped;
                    a.shared_exported += st.shared_exported;
                }

                if status != SolveStatus::Interrupted {
                    let model = if status == SolveStatus::Sat {
                        let mut m = vec![0i8; n_vars];
                        for v in 0..n_vars {
                            m[v] = match solver.value(Lit::pos(v as u32)) {
                                Some(true) => 1,
                                Some(false) => -1,
                                None => -1,
                            };
                        }
                        m
                    } else {
                        Vec::new()
                    };
                    {
                        let mut guard = winner_c.lock().unwrap();
                        if guard.as_ref().is_none_or(|g| g.0 == SolveStatus::Interrupted) {
                            *guard = Some((status, model, st));
                        }
                    }
                    hub_c.cancel.store(true, Ordering::Release);
                } else if tid == 0 {
                    let mut guard = winner_c.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some((SolveStatus::Interrupted, Vec::new(), st));
                    }
                }
                cancel_on_unwind.armed = false;
            }));
        }

        execute_with_pool(n_threads, self.cfg.pin, tasks);
        self.telemetry = tel_slot.lock().unwrap().take();

        let agg_snap = agg.lock().unwrap();
        let res = winner.lock().unwrap().take();
        match res {
            Some((status, model, mut st)) => {
                st.agg_propagations = agg_snap.propagations;
                st.agg_conflicts = agg_snap.conflicts;
                st.agg_decisions = agg_snap.decisions;
                st.agg_restarts = agg_snap.restarts;
                st.agg_viv_strengthened = agg_snap.viv_strengthened;
                st.agg_xor_props = agg_snap.xor_props;
                st.shared_imported = agg_snap.shared_imported;
                st.shared_dropped = agg_snap.shared_dropped;
                st.shared_exported = agg_snap.shared_exported;
                st.active_threads = n_threads;
                if let Some(mut master) = prefork_master {
                    let mst = master.stats();
                    st.prefork_ms = mst.prefork_ms;
                    st.scc_merged += mst.scc_merged;
                    st.congruent_merged += mst.congruent_merged;
                    st.factored_vars += mst.factored_vars;
                    st.bve_eliminated += mst.bve_eliminated;
                    if status == SolveStatus::Sat {
                        master.reconstruct_model_from_assignment(&model);
                        let mut orig_m = vec![-1i8; orig_n_vars];
                        for v in 0..orig_n_vars {
                            orig_m[v] = match master.value(Lit::pos(v as u32)) {
                                Some(true) => 1,
                                Some(false) => -1,
                                None => -1,
                            };
                        }
                        self.model = orig_m;
                        self.has_model = true;
                    }
                } else if status == SolveStatus::Sat {
                    let take = orig_n_vars.min(model.len());
                    self.model = model[..take].to_vec();
                    self.has_model = true;
                }
                self.last_stats = st;
                status
            }
            None => SolveStatus::Interrupted,
        }
    }

    #[inline]
    pub fn value(&self, lit: Lit) -> Option<bool> {
        if !self.has_model {
            return None;
        }
        let v = lit.var_idx();
        if v >= self.model.len() {
            return None;
        }
        let mv = self.model[v];
        if mv == 0 {
            return None;
        }
        Some(if lit.is_neg() { mv < 0 } else { mv > 0 })
    }

    /// Return the verified satisfying assignment over original variables (`0..num_vars()`)
    /// after [`SolveStatus::Sat`], or `None` otherwise.
    pub fn model(&self) -> Option<Vec<bool>> {
        if !self.has_model {
            return None;
        }
        Some(self.model.iter().map(|&mv| mv > 0).collect())
    }

    pub fn stats(&self) -> SolverStats {
        self.last_stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_worker_pool_reuse_partial_batch_and_panic_recovery() {
        let mut pool = WorkerPool::new(4, PinMode::Off);
        let sum = Arc::new(AtomicUsize::new(0));

        // Epoch 1: full batch of 4 tasks.
        let tasks: Vec<WorkerTask> = (1..=4usize)
            .map(|k| {
                let s = Arc::clone(&sum);
                Box::new(move || {
                    s.fetch_add(k, Ordering::Relaxed);
                }) as WorkerTask
            })
            .collect();
        assert!(pool.execute(tasks).is_none());
        assert_eq!(sum.load(Ordering::Relaxed), 10);

        // Epoch 2: partial batch of 2 tasks (workers 2..4 stay idle safely).
        let tasks: Vec<WorkerTask> = (10..=11usize)
            .map(|k| {
                let s = Arc::clone(&sum);
                Box::new(move || {
                    s.fetch_add(k, Ordering::Relaxed);
                }) as WorkerTask
            })
            .collect();
        assert!(pool.execute(tasks).is_none());
        assert_eq!(sum.load(Ordering::Relaxed), 31);

        // Epoch 3: panic inside one worker is returned cleanly and pool stays healthy.
        let tasks: Vec<WorkerTask> = (0..4usize)
            .map(|k| {
                let s = Arc::clone(&sum);
                Box::new(move || {
                    if k == 1 {
                        panic!("expected worker panic");
                    }
                    s.fetch_add(1, Ordering::Relaxed);
                }) as WorkerTask
            })
            .collect();
        assert!(pool.execute(tasks).is_some());
        assert_eq!(sum.load(Ordering::Relaxed), 34);

        // Epoch 4: verify all 4 workers remain alive and reusable after the panic.
        let tasks: Vec<WorkerTask> = (0..4usize)
            .map(|_| {
                let s = Arc::clone(&sum);
                Box::new(move || {
                    s.fetch_add(100, Ordering::Relaxed);
                }) as WorkerTask
            })
            .collect();
        assert!(pool.execute(tasks).is_none());
        assert_eq!(sum.load(Ordering::Relaxed), 434);

        // Explicit drop joins all worker threads cleanly.
        drop(pool);
    }
}

#[test]
fn tensor_parity_uses_disjoint_long_rows_only() {
    for threads in [1, 2] {
        let cfg = PortfolioConfig {
            threads,
            pin: PinMode::Off,
            base_config: SolverConfig {
                enable_inproc: false,
                enable_bve: false,
                enable_xor: true,
                ..Default::default()
            },
        };
        for width in [4, 5, 17, 64, 65] {
            for rhs in [false, true] {
                let mut solver = PortfolioSolver::new(width, cfg.clone());
                let xs = (0..width as u32).collect::<Vec<_>>();
                for &x in &xs {
                    solver.add_clause(&[Lit::pos(x)]);
                }
                solver.add_xor(&xs, rhs);
                assert_eq!(solver.tensor_eligible(), (5..=64).contains(&width));
                let expected = if rhs == (width % 2 == 1) {
                    SolveStatus::Sat
                } else {
                    SolveStatus::Unsat
                };
                assert_eq!(solver.solve_tensor(SolveBudget::default()), expected);
                solver.add_xor(&xs, !rhs);
                assert!(!solver.tensor_eligible());
            }
        }
    }
}
