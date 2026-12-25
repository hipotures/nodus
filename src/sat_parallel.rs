//! Multi-threaded portfolio SAT solver with low-contention clause sharing
//! and Linux CPU affinity pinning (`sat_parallel`).
//!
//! Zero external crate dependencies: uses `std::thread`, `std::sync`, sysfs
//! topology discovery, and `sched_setaffinity` on Linux.

use crate::sat_core::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig, SolverStats};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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

/// Shared clause record exchanged between portfolio workers.
pub(crate) struct SharedClause {
    pub(crate) lits: Vec<u32>,
    pub(crate) lbd: u16,
    pub(crate) origin: usize,
}

struct ClausePool {
    items: Vec<SharedClause>,
    base_seq: u64,
    seen: HashSet<u64>,
}

const MAX_SHARED_POOL: usize = 65_536;
const MAX_SHARED_SEEN: usize = 131_072;

/// Low-contention clause sharing hub and cancellation coordinator.
pub(crate) struct ClauseHub {
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) total_seq: AtomicU64,
    pool: Mutex<ClausePool>,
}

impl ClauseHub {
    pub(crate) fn new() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            total_seq: AtomicU64::new(0),
            pool: Mutex::new(ClausePool {
                items: Vec::with_capacity(4096),
                base_seq: 0,
                seen: HashSet::with_capacity(8192),
            }),
        }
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

    /// Export a unit, binary, or short learnt clause (`lbd <= 3 && len <= 8`).
    /// Uses a thread-local `local_seen` filter first so duplicates never take the mutex.
    pub(crate) fn export_clause(
        &self,
        origin: usize,
        lits: &[u32],
        lbd: u16,
        local_seen: &mut HashSet<u64>,
    ) {
        if lits.is_empty() || lits.len() > 8 {
            return;
        }
        if lits.len() > 2 && lbd > 3 {
            return;
        }
        let h = Self::hash_lits(lits);
        if !local_seen.insert(h) {
            return;
        }
        if local_seen.len() > 32_768 {
            local_seen.clear();
            local_seen.insert(h);
        }
        if let Ok(mut pool) = self.pool.lock() {
            if !pool.seen.insert(h) {
                return;
            }
            if pool.seen.len() > MAX_SHARED_SEEN {
                pool.seen.clear();
                pool.seen.insert(h);
            }
            if pool.items.len() >= MAX_SHARED_POOL {
                let drop_n = MAX_SHARED_POOL / 4;
                pool.items.drain(0..drop_n);
                pool.base_seq += drop_n as u64;
            }
            pool.items.push(SharedClause {
                lits: lits.to_vec(),
                lbd,
                origin,
            });
            let next_seq = pool.base_seq + pool.items.len() as u64;
            self.total_seq.store(next_seq, Ordering::Release);
        }
    }

    /// Import up to `max_batch` new clauses from other workers.
    /// Fast-path atomic check avoids locking when nothing new has arrived.
    pub(crate) fn import_clauses(
        &self,
        worker_id: usize,
        cursor: &mut u64,
        max_batch: usize,
        out: &mut Vec<(Vec<u32>, u16)>,
    ) {
        out.clear();
        if self.total_seq.load(Ordering::Acquire) <= *cursor {
            return;
        }
        if let Ok(pool) = self.pool.lock() {
            if *cursor < pool.base_seq {
                *cursor = pool.base_seq;
            }
            let start = (*cursor - pool.base_seq) as usize;
            let end = pool.items.len().min(start + max_batch);
            for sc in &pool.items[start..end] {
                if sc.origin != worker_id {
                    out.push((sc.lits.clone(), sc.lbd));
                }
            }
            *cursor = pool.base_seq + end as u64;
        }
    }
}

/// Build a diversified `SolverConfig` for portfolio worker `tid`.
pub fn diversify_config(base: SolverConfig, tid: usize) -> SolverConfig {
    let mut cfg = base;
    cfg.seed = base
        .seed
        .wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    match tid % 8 {
        0 => {
            // Exact Phase-3 default configuration.
        }
        1 => {
            // Stable-first, positive phase, faster Luby, later Gear 2.
            cfg.initial_stable = true;
            cfg.initial_phase = 1;
            cfg.luby_base = 64;
            cfg.gear2_conflict_threshold = 2500;
        }
        2 => {
            // Focused, aggressive restarts, BVE off.
            cfg.initial_stable = false;
            cfg.initial_phase = -1;
            cfg.restart_min_confs = 25;
            cfg.restart_lbd_factor = 0.85;
            cfg.enable_bve = false;
        }
        3 => {
            // Focused, patient restarts, positive phase, early Gear 2.
            cfg.initial_stable = false;
            cfg.initial_phase = 1;
            cfg.restart_min_confs = 80;
            cfg.restart_lbd_factor = 0.75;
            cfg.gear2_conflict_threshold = 1000;
        }
        4 => {
            // Stable-first, seeded alternating phase, patient Luby, XOR off.
            cfg.initial_stable = true;
            cfg.initial_phase = 0;
            cfg.luby_base = 150;
            cfg.rephase_offset = 2;
            cfg.enable_xor = false;
        }
        5 => {
            // Focused, seeded alternating phase, moderate restarts, later Gear 2.
            cfg.initial_stable = false;
            cfg.initial_phase = 0;
            cfg.restart_min_confs = 40;
            cfg.restart_lbd_factor = 0.82;
            cfg.rephase_offset = 1;
            cfg.gear2_conflict_threshold = 3000;
        }
        6 => {
            // Stable-first, negative phase, BVE off.
            cfg.initial_stable = true;
            cfg.initial_phase = -1;
            cfg.luby_base = 100;
            cfg.enable_bve = false;
            cfg.gear2_conflict_threshold = 2000;
        }
        _ => {
            // Focused, positive phase, rephase offset 3, moderate restarts.
            cfg.initial_stable = false;
            cfg.initial_phase = 1;
            cfg.restart_min_confs = 60;
            cfg.restart_lbd_factor = 0.78;
            cfg.rephase_offset = 3;
            cfg.gear2_conflict_threshold = 1500;
        }
    }
    if tid >= 8 {
        // Extra variation for 9..N threads.
        cfg.rephase_offset = cfg.rephase_offset.wrapping_add((tid / 8) as u64);
        cfg.gear2_conflict_threshold = cfg
            .gear2_conflict_threshold
            .saturating_add(((tid / 8) as u64) * 500);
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
    // 1) Physical cores on largest-L3 CCD
    for &c in &all_phys {
        if grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    // 2) SMT siblings on largest-L3 CCD
    for &c in &all_smt {
        if grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    // 3) Remaining physical cores
    for &c in &all_phys {
        if !grp_set.contains(&c) {
            ordered.push(c);
        }
    }
    // 4) Remaining SMT siblings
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

/// Multi-threaded portfolio SAT solver with clause sharing and optional CPU pinning.
pub struct PortfolioSolver {
    n_vars: usize,
    cfg: PortfolioConfig,
    clauses: Vec<Vec<Lit>>,
    xors: Vec<(Vec<u32>, bool)>,
    model: Vec<i8>,
    has_model: bool,
    last_stats: SolverStats,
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
        }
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
        self.has_model = false;
        self.model.clear();

        let n_threads = self.cfg.threads.max(1);
        if n_threads == 1 {
            if self.cfg.pin != PinMode::Off {
                let cpus = discover_cpus(self.cfg.pin);
                if let Some(&cpu) = cpus.first() {
                    pin_current_thread(cpu);
                }
            }
            let mut solver = Solver::new(self.n_vars, self.cfg.base_config);
            for cl in &self.clauses {
                solver.add_clause(cl);
            }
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

        let cpus = discover_cpus(self.cfg.pin);
        let hub = Arc::new(ClauseHub::new());
        let clauses = Arc::new(self.clauses.clone());
        let xors = Arc::new(self.xors.clone());
        let n_vars = self.n_vars;
        let base_cfg = self.cfg.base_config;

        let winner: Arc<Mutex<Option<(SolveStatus, Vec<i8>, SolverStats)>>> =
            Arc::new(Mutex::new(None));

        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let hub_c = Arc::clone(&hub);
            let clauses_c = Arc::clone(&clauses);
            let xors_c = Arc::clone(&xors);
            let winner_c = Arc::clone(&winner);
            let pin_cpu = if !cpus.is_empty() {
                Some(cpus[tid % cpus.len()])
            } else {
                None
            };
            let wcfg = diversify_config(base_cfg, tid);

            handles.push(thread::spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut solver = Solver::new(n_vars, wcfg);
                solver.attach_clause_hub(Arc::clone(&hub_c), tid);
                for cl in clauses_c.iter() {
                    if hub_c.cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    solver.add_clause(cl);
                }
                for (vars, rhs) in xors_c.iter() {
                    if hub_c.cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    solver.add_xor(vars, *rhs);
                }
                let status = solver.solve(budget);
                let st = solver.stats();
                if status != SolveStatus::Interrupted {
                    hub_c.cancel.store(true, Ordering::Release);
                    let mut guard = winner_c.lock().unwrap();
                    if guard.is_none() {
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
                        *guard = Some((status, model, st));
                    }
                } else {
                    let mut guard = winner_c.lock().unwrap();
                    if guard.is_none() {
                        // Keep worker 0's stats as fallback if all workers time out.
                        if tid == 0 {
                            *guard = Some((SolveStatus::Interrupted, Vec::new(), st));
                        }
                    }
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }

        let res = winner.lock().unwrap().take();
        match res {
            Some((status, model, st)) => {
                self.last_stats = st;
                if status == SolveStatus::Sat {
                    self.model = model;
                    self.has_model = true;
                }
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

    pub fn stats(&self) -> SolverStats {
        self.last_stats
    }
}
