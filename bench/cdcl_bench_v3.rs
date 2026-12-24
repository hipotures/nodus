//! In-process CDCL SAT solver prototype v3 (v2 + clause vivification) + A/B benchmark vs Kissat.
//!
//! Vivification triggers only after 1500 conflicts (preserving zero startup overhead on short
//! LNS windows), uses const-generic propagation ignoring the target clause, traces minimal
//! decision subsets to strengthen both tier-1/2 learnt and irredundant clauses, and promotes
//! shortened 2-clauses directly into deduplicated binary watch lists.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
struct Watch { blocker: u32, cref: u32 }

#[derive(Clone, Copy)]
struct ClauseHdr {
    start: u32,
    len: u32,
    lbd: u16,
    used: u8,
    flags: u8, // bit 0: learnt, bit 1: deleted, bit 2: vivified
}

impl ClauseHdr {
    #[inline] fn is_learnt(self) -> bool { (self.flags & 1) != 0 }
    #[inline] fn is_deleted(self) -> bool { (self.flags & 2) != 0 }
    #[inline] fn is_vivified(self) -> bool { (self.flags & 4) != 0 }
    #[inline] fn set_deleted(&mut self) { self.flags |= 2; }
    #[inline] fn set_vivified(&mut self) { self.flags |= 4; }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reason { Decision, Binary(u32), Clause(u32) }

enum Conflict { Binary(u32, u32), Clause(u32) }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Status { Sat, Unsat, Timeout }

fn luby(mut i: u64) -> u64 {
    let (mut size, mut seq) = (1u64, 0u32);
    while size < i + 1 { seq += 1; size = 2 * size + 1; }
    while size - 1 != i { size = (size - 1) >> 1; seq -= 1; i %= size; }
    1u64 << seq
}

struct VarHeap { heap: Vec<u32>, pos: Vec<i32>, activity: Vec<f64>, var_inc: f64 }

impl VarHeap {
    fn new(n_vars: usize) -> Self {
        let mut h = Self {
            heap: Vec::with_capacity(n_vars),
            pos: vec![-1; n_vars],
            activity: vec![0.0; n_vars],
            var_inc: 1.0,
        };
        for v in 0..n_vars { h.insert(v as u32); }
        h
    }
    #[inline] fn gt(&self, a: u32, b: u32) -> bool { self.activity[a as usize] > self.activity[b as usize] }
    fn sift_up(&mut self, mut i: usize) {
        let v = self.heap[i];
        while i > 0 {
            let p = (i - 1) >> 1;
            let pv = self.heap[p];
            if !self.gt(v, pv) { break; }
            self.heap[i] = pv;
            self.pos[pv as usize] = i as i32;
            i = p;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as i32;
    }
    fn sift_down(&mut self, mut i: usize) {
        let (n, v) = (self.heap.len(), self.heap[i]);
        loop {
            let l = (i << 1) + 1;
            if l >= n { break; }
            let r = l + 1;
            let c = if r < n && self.gt(self.heap[r], self.heap[l]) { r } else { l };
            let cv = self.heap[c];
            if !self.gt(cv, v) { break; }
            self.heap[i] = cv;
            self.pos[cv as usize] = i as i32;
            i = c;
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as i32;
    }
    #[inline] fn insert(&mut self, v: u32) {
        if self.pos[v as usize] < 0 {
            let i = self.heap.len();
            self.heap.push(v);
            self.pos[v as usize] = i as i32;
            self.sift_up(i);
        }
    }
    #[inline] fn pop_max(&mut self) -> Option<u32> {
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
    #[inline] fn bump(&mut self, v: usize) {
        self.activity[v] += self.var_inc;
        if self.activity[v] > 1e100 {
            for a in &mut self.activity { *a *= 1e-100; }
            self.var_inc *= 1e-100;
        }
        let p = self.pos[v];
        if p >= 0 { self.sift_up(p as usize); }
    }
    #[inline] fn decay(&mut self, factor: f64) { self.var_inc *= factor; }
}

struct Solver {
    n_vars: usize,
    ok: bool,
    arena: Vec<u32>,
    clauses: Vec<ClauseHdr>,
    bin_watches: Vec<Vec<u32>>,
    watches: Vec<Vec<Watch>>,
    assign: Vec<i8>,
    saved_phase: Vec<i8>,
    target_phase: Vec<i8>,
    best_phase: Vec<i8>,
    target_trail_len: usize,
    best_trail_len: usize,
    level: Vec<u32>,
    reason: Vec<Reason>,
    trail: Vec<u32>,
    trail_lim: Vec<usize>,
    qhead: usize,
    qhead_bin: usize,
    heap: VarHeap,
    seen: Vec<u8>,
    seen_list: Vec<usize>,
    learnt: Vec<u32>,
    lbd_stamp: Vec<u32>,
    stamp_id: u32,
    conflicts: u64,
    propagations: u64,
    learnt_live: usize,
    reduce_limit: usize,
    fast_lbd: f64,
    slow_lbd: f64,
    confs_since_restart: u64,
    stable: bool,
    mode_limit: u64,
    mode_span: u64,
    rephase_limit: u64,
    rephase_count: u64,
    luby_idx: u64,
    vivify_limit: u64,
    vivify_rounds: u64,
    viv_strengthened: u64,
    viv_deleted: u64,
    viv_units: u64,
}

impl Solver {
    fn new(n_vars: usize) -> Self {
        Self {
            n_vars, ok: true,
            arena: Vec::with_capacity(65536),
            clauses: Vec::with_capacity(8192),
            bin_watches: vec![Vec::new(); 2 * n_vars],
            watches: vec![Vec::new(); 2 * n_vars],
            assign: vec![0; n_vars],
            saved_phase: vec![-1; n_vars],
            target_phase: vec![0; n_vars],
            best_phase: vec![0; n_vars],
            target_trail_len: 0, best_trail_len: 0,
            level: vec![0; n_vars],
            reason: vec![Reason::Decision; n_vars],
            trail: Vec::with_capacity(n_vars),
            trail_lim: Vec::with_capacity(256),
            qhead: 0, qhead_bin: 0,
            heap: VarHeap::new(n_vars),
            seen: vec![0; n_vars],
            seen_list: Vec::with_capacity(256),
            learnt: Vec::with_capacity(256),
            lbd_stamp: vec![0; n_vars + 1],
            stamp_id: 0,
            conflicts: 0, propagations: 0,
            learnt_live: 0, reduce_limit: 2000,
            fast_lbd: 0.0, slow_lbd: 0.0,
            confs_since_restart: 0,
            stable: false, mode_limit: 1000, mode_span: 1000,
            rephase_limit: 1000, rephase_count: 0, luby_idx: 0,
            vivify_limit: 1500, vivify_rounds: 0,
            viv_strengthened: 0, viv_deleted: 0, viv_units: 0,
        }
    }

    #[inline] fn decision_level(&self) -> u32 { self.trail_lim.len() as u32 }
    #[inline] fn eval(&self, lit: u32) -> i8 {
        let a = self.assign[(lit >> 1) as usize];
        if (lit & 1) == 0 { a } else { -a }
    }
    #[inline] fn enqueue(&mut self, lit: u32, reason: Reason) {
        let v = (lit >> 1) as usize;
        self.assign[v] = if (lit & 1) == 0 { 1 } else { -1 };
        self.level[v] = self.decision_level();
        self.reason[v] = reason;
        self.trail.push(lit);
    }
    fn add_clause_arena(&mut self, lits: &[u32], learnt: bool, lbd: u16, vivified: bool) -> u32 {
        let cref = self.clauses.len() as u32;
        let start = self.arena.len() as u32;
        self.arena.extend_from_slice(lits);
        let flags = (if learnt { 1 } else { 0 }) | (if vivified { 4 } else { 0 });
        self.clauses.push(ClauseHdr {
            start, len: lits.len() as u32, lbd,
            used: if learnt { 1 } else { 0 }, flags,
        });
        if learnt { self.learnt_live += 1; }
        cref
    }
    #[inline] fn attach_binary(&mut self, a: u32, b: u32) {
        self.bin_watches[(a ^ 1) as usize].push(b);
        self.bin_watches[(b ^ 1) as usize].push(a);
    }
    #[inline] fn attach_binary_dedup(&mut self, a: u32, b: u32) {
        let wa = &mut self.bin_watches[(a ^ 1) as usize];
        if !wa.contains(&b) {
            wa.push(b);
            self.bin_watches[(b ^ 1) as usize].push(a);
        }
    }
    #[inline] fn attach_clause(&mut self, cref: u32, l0: u32, l1: u32) {
        self.watches[(l0 ^ 1) as usize].push(Watch { blocker: l1, cref });
        self.watches[(l1 ^ 1) as usize].push(Watch { blocker: l0, cref });
    }

    fn add_orig_clause(&mut self, raw: &[i32]) {
        if !self.ok { return; }
        let mut lits: Vec<u32> = raw.iter().map(|&x| {
            let v = (x.abs() - 1) as u32;
            if x > 0 { v << 1 } else { (v << 1) | 1 }
        }).collect();
        lits.sort_unstable();
        lits.dedup();
        if lits.windows(2).any(|w| w[0] == (w[1] ^ 1)) { return; }
        let mut filtered = Vec::with_capacity(lits.len());
        for &l in &lits {
            match self.eval(l) {
                1 => return,
                -1 => continue,
                _ => filtered.push(l),
            }
        }
        match filtered.len() {
            0 => self.ok = false,
            1 => self.enqueue(filtered[0], Reason::Decision),
            2 => self.attach_binary_dedup(filtered[0], filtered[1]),
            _ => {
                let cref = self.add_clause_arena(&filtered, false, 0, false);
                self.attach_clause(cref, filtered[0], filtered[1]);
            }
        }
    }

    #[inline] fn propagate(&mut self) -> Option<Conflict> {
        self.propagate_inner::<false>(u32::MAX)
    }

    fn propagate_inner<const IGNORE: bool>(&mut self, ignore_cref: u32) -> Option<Conflict> {
        loop {
            while self.qhead_bin < self.trail.len() {
                let p = self.trail[self.qhead_bin];
                self.qhead_bin += 1;
                self.propagations += 1;
                let false_lit = p ^ 1;
                let bw_len = self.bin_watches[p as usize].len();
                for idx in 0..bw_len {
                    let other = self.bin_watches[p as usize][idx];
                    let v = self.eval(other);
                    if v == 1 { continue; }
                    if v == -1 { return Some(Conflict::Binary(false_lit, other)); }
                    self.enqueue(other, Reason::Binary(false_lit));
                }
            }
            if self.qhead >= self.trail.len() { return None; }

            let p = self.trail[self.qhead];
            self.qhead += 1;
            let false_lit = p ^ 1;
            let mut ws = std::mem::take(&mut self.watches[p as usize]);
            let (mut i, mut j) = (0usize, 0usize);
            let mut confl: Option<Conflict> = None;

            while i < ws.len() {
                let mut w = ws[i];
                i += 1;
                if IGNORE && w.cref == ignore_cref {
                    ws[j] = w; j += 1; continue;
                }
                if self.eval(w.blocker) == 1 {
                    ws[j] = w; j += 1; continue;
                }
                let hdr = self.clauses[w.cref as usize];
                if hdr.is_deleted() { continue; }

                let (start, len) = (hdr.start as usize, hdr.len as usize);
                if self.arena[start] == false_lit { self.arena.swap(start, start + 1); }
                let first = self.arena[start];
                let fv = self.eval(first);
                if fv == 1 {
                    w.blocker = first; ws[j] = w; j += 1; continue;
                }
                let mut found_alt = false;
                for k in 2..len {
                    let cand = self.arena[start + k];
                    if self.eval(cand) != -1 {
                        self.arena.swap(start + 1, start + k);
                        self.watches[(cand ^ 1) as usize].push(Watch { blocker: first, cref: w.cref });
                        found_alt = true;
                        break;
                    }
                }
                if found_alt { continue; }
                w.blocker = first; ws[j] = w; j += 1;
                if fv == -1 { confl = Some(Conflict::Clause(w.cref)); break; }
                self.enqueue(first, Reason::Clause(w.cref));
            }
            while i < ws.len() { ws[j] = ws[i]; j += 1; i += 1; }
            ws.truncate(j);
            self.watches[p as usize] = ws;
            if confl.is_some() { return confl; }
        }
    }

    fn backtrack(&mut self, target_level: u32) {
        if self.decision_level() <= target_level { return; }
        let limit = self.trail_lim[target_level as usize];
        while self.trail.len() > limit {
            let lit = self.trail.pop().unwrap();
            let v = (lit >> 1) as usize;
            self.saved_phase[v] = self.assign[v];
            self.assign[v] = 0;
            self.heap.insert(v as u32);
        }
        self.trail_lim.truncate(target_level as usize);
        self.qhead = self.trail.len();
        self.qhead_bin = self.trail.len();
    }

    #[inline] fn next_stamp(&mut self) -> u32 {
        self.stamp_id = self.stamp_id.wrapping_add(1);
        if self.stamp_id == 0 { self.lbd_stamp.fill(0); self.stamp_id = 1; }
        self.stamp_id
    }

    fn bump_clause(&mut self, cref: u32) {
        let hdr = self.clauses[cref as usize];
        if !hdr.is_learnt() { return; }
        self.clauses[cref as usize].used = 2;
        if hdr.lbd <= 2 { return; }
        let stamp = self.next_stamp();
        let (start, len) = (hdr.start as usize, hdr.len as usize);
        let mut lbd = 0u16;
        for k in 0..len {
            let lv = self.level[(self.arena[start + k] >> 1) as usize] as usize;
            if lv > 0 && self.lbd_stamp[lv] != stamp {
                self.lbd_stamp[lv] = stamp;
                lbd = lbd.saturating_add(1);
            }
        }
        if lbd < hdr.lbd { self.clauses[cref as usize].lbd = lbd; }
    }

    #[inline] fn see_lit(&mut self, q: u32, cur_lvl: u32, counter: &mut usize) {
        let v = (q >> 1) as usize;
        if self.seen[v] == 0 && self.level[v] > 0 {
            self.seen[v] = 1;
            self.seen_list.push(v);
            self.heap.bump(v);
            if self.level[v] == cur_lvl { *counter += 1; } else { self.learnt.push(q); }
        }
    }

    fn is_redundant_var(&mut self, v: usize) -> bool {
        if self.level[v] == 0 { return true; }
        match self.seen[v] { 1 | 2 => return true, 3 => return false, _ => {} }
        let ok = match self.reason[v] {
            Reason::Decision => false,
            Reason::Binary(other) => self.is_redundant_var((other >> 1) as usize),
            Reason::Clause(cref) => {
                let (start, len) = (self.clauses[cref as usize].start as usize, self.clauses[cref as usize].len as usize);
                (1..len).all(|k| self.is_redundant_var((self.arena[start + k] >> 1) as usize))
            }
        };
        self.seen[v] = if ok { 2 } else { 3 };
        self.seen_list.push(v);
        ok
    }

    fn lit_can_drop(&mut self, lit: u32) -> bool {
        let v = (lit >> 1) as usize;
        match self.reason[v] {
            Reason::Decision => false,
            Reason::Binary(other) => self.is_redundant_var((other >> 1) as usize),
            Reason::Clause(cref) => {
                let (start, len) = (self.clauses[cref as usize].start as usize, self.clauses[cref as usize].len as usize);
                (1..len).all(|k| self.is_redundant_var((self.arena[start + k] >> 1) as usize))
            }
        }
    }

    fn analyze(&mut self, confl: Conflict) -> (u32, u16) {
        let cur_lvl = self.decision_level();
        self.learnt.clear();
        self.learnt.push(0);
        self.seen_list.clear();
        let mut counter = 0usize;

        match confl {
            Conflict::Binary(a, b) => {
                self.see_lit(a, cur_lvl, &mut counter);
                self.see_lit(b, cur_lvl, &mut counter);
            }
            Conflict::Clause(cref) => {
                self.bump_clause(cref);
                let (start, len) = (self.clauses[cref as usize].start as usize, self.clauses[cref as usize].len as usize);
                for k in 0..len { let q = self.arena[start + k]; self.see_lit(q, cur_lvl, &mut counter); }
            }
        }
        let mut idx = self.trail.len();
        loop {
            let p = loop {
                idx -= 1;
                let cand = self.trail[idx];
                if self.seen[(cand >> 1) as usize] != 0 { break cand; }
            };
            counter -= 1;
            if counter == 0 { self.learnt[0] = p ^ 1; break; }
            match self.reason[(p >> 1) as usize] {
                Reason::Binary(other) => self.see_lit(other, cur_lvl, &mut counter),
                Reason::Clause(cref) => {
                    self.bump_clause(cref);
                    let (start, len) = (self.clauses[cref as usize].start as usize, self.clauses[cref as usize].len as usize);
                    for k in 1..len { let q = self.arena[start + k]; self.see_lit(q, cur_lvl, &mut counter); }
                }
                Reason::Decision => unreachable!(),
            }
        }

        let mut w = 1usize;
        for r in 1..self.learnt.len() {
            let q = self.learnt[r];
            if !self.lit_can_drop(q) { self.learnt[w] = q; w += 1; }
        }
        self.learnt.truncate(w);

        let stamp = self.next_stamp();
        let mut lbd = 1u16;
        self.lbd_stamp[cur_lvl as usize] = stamp;
        let bt_level = if self.learnt.len() == 1 { 0 } else {
            let mut max_i = 1usize;
            let mut max_lvl = self.level[(self.learnt[1] >> 1) as usize];
            for k in 1..self.learnt.len() {
                let lv = self.level[(self.learnt[k] >> 1) as usize];
                if self.lbd_stamp[lv as usize] != stamp {
                    self.lbd_stamp[lv as usize] = stamp;
                    lbd = lbd.saturating_add(1);
                }
                if lv > max_lvl { max_lvl = lv; max_i = k; }
            }
            self.learnt.swap(1, max_i);
            max_lvl
        };
        for &v in &self.seen_list { self.seen[v] = 0; }
        self.seen_list.clear();
        (bt_level, lbd)
    }

    fn trace_decisions(&mut self, seeds: &[u32], extra_lit: Option<u32>) -> Vec<u32> {
        self.seen_list.clear();
        let mut stack: Vec<usize> = Vec::with_capacity(32);
        for &lit in seeds {
            let v = (lit >> 1) as usize;
            if self.level[v] > 0 && self.seen[v] == 0 {
                self.seen[v] = 1;
                self.seen_list.push(v);
                stack.push(v);
            }
        }
        let mut out = Vec::with_capacity(16);
        if let Some(l) = extra_lit { out.push(l); }
        while let Some(v) = stack.pop() {
            match self.reason[v] {
                Reason::Decision => {
                    let dec_lit = if self.assign[v] > 0 { (v as u32) << 1 } else { ((v as u32) << 1) | 1 };
                    out.push(dec_lit ^ 1);
                }
                Reason::Binary(other) => {
                    let u = (other >> 1) as usize;
                    if self.level[u] > 0 && self.seen[u] == 0 {
                        self.seen[u] = 1; self.seen_list.push(u); stack.push(u);
                    }
                }
                Reason::Clause(cref) => {
                    let (start, len) = (self.clauses[cref as usize].start as usize, self.clauses[cref as usize].len as usize);
                    for k in 0..len {
                        let u = (self.arena[start + k] >> 1) as usize;
                        if self.level[u] > 0 && self.seen[u] == 0 {
                            self.seen[u] = 1; self.seen_list.push(u); stack.push(u);
                        }
                    }
                }
            }
        }
        for &v in &self.seen_list { self.seen[v] = 0; }
        self.seen_list.clear();
        out
    }

    fn vivify(&mut self) {
        // Must be called at decision level 0 with fully propagated trail.
        if self.propagate().is_some() { self.ok = false; return; }

        let mut cands: Vec<(u8, u16, u32, usize)> = Vec::new();
        for (idx, hdr) in self.clauses.iter().enumerate() {
            if hdr.is_deleted() || hdr.len < 3 || hdr.is_vivified() { continue; }
            if hdr.is_learnt() && hdr.lbd > 6 { continue; }
            let prio = if hdr.is_learnt() { 0u8 } else { 1u8 };
            cands.push((prio, hdr.lbd, hdr.len, idx));
        }
        if cands.is_empty() {
            // Reset vivified bit for next cycle on core/irredundant clauses.
            for hdr in &mut self.clauses {
                if !hdr.is_deleted() && (!hdr.is_learnt() || hdr.lbd <= 4) {
                    hdr.flags &= !4;
                }
            }
            self.vivify_rounds += 1;
            self.vivify_limit = self.conflicts + 2000 + (self.vivify_rounds * 500).min(4000);
            return;
        }
        cands.sort_unstable();

        let prop_budget = (self.propagations / 6).clamp(60_000, 300_000);
        let start_props = self.propagations;
        let mut lits = Vec::with_capacity(64);
        let mut kept = Vec::with_capacity(64);

        for &(_, _, _, cidx) in &cands {
            if !self.ok || self.propagations - start_props >= prop_budget { break; }
            let hdr = self.clauses[cidx];
            if hdr.is_deleted() { continue; }
            self.clauses[cidx].set_vivified();

            // Copy and filter against level-0 assignments.
            lits.clear();
            let (start, len) = (hdr.start as usize, hdr.len as usize);
            let mut sat0 = false;
            for k in 0..len {
                let l = self.arena[start + k];
                match self.eval(l) {
                    1 => { sat0 = true; break; }
                    -1 => continue,
                    _ => lits.push(l),
                }
            }
            if sat0 {
                self.clauses[cidx].set_deleted();
                if hdr.is_learnt() { self.learnt_live -= 1; }
                self.viv_deleted += 1;
                continue;
            }
            // Order literals by descending VSIDS activity for faster conflict discovery.
            lits.sort_unstable_by(|&a, &b| {
                self.heap.activity[(b >> 1) as usize]
                    .total_cmp(&self.heap.activity[(a >> 1) as usize])
            });

            kept.clear();
            let mut implied_clause: Option<Vec<u32>> = None;
            let mut dropped_any = lits.len() < len;

            for &lit in &lits {
                match self.eval(lit) {
                    -1 => {
                        // Already falsified by previous assumptions -> self-subsuming drop.
                        dropped_any = true;
                        continue;
                    }
                    1 => {
                        // Implied true by F \ {C} and previous assumptions.
                        let res = if self.level[(lit >> 1) as usize] == 0 {
                            vec![lit]
                        } else {
                            self.trace_decisions(&[lit], Some(lit))
                        };
                        implied_clause = Some(res);
                        break;
                    }
                    _ => {
                        kept.push(lit);
                        self.trail_lim.push(self.trail.len());
                        self.enqueue(lit ^ 1, Reason::Decision);
                        if let Some(confl) = self.propagate_inner::<true>(cidx as u32) {
                            let res = match confl {
                                Conflict::Binary(a, b) => self.trace_decisions(&[a, b], None),
                                Conflict::Clause(cc) => {
                                    let (cs, cl) = (self.clauses[cc as usize].start as usize, self.clauses[cc as usize].len as usize);
                                    let seeds: Vec<u32> = self.arena[cs..cs + cl].to_vec();
                                    self.trace_decisions(&seeds, None)
                                }
                            };
                            implied_clause = Some(res);
                            break;
                        }
                    }
                }
            }

            // Backtrack cleanly to level 0 without disturbing saved_phase.
            if self.decision_level() > 0 {
                let lim = self.trail_lim[0];
                while self.trail.len() > lim {
                    let lit = self.trail.pop().unwrap();
                    let v = (lit >> 1) as usize;
                    self.assign[v] = 0;
                    self.heap.insert(v as u32);
                }
                self.trail_lim.clear();
                self.qhead = self.trail.len();
                self.qhead_bin = self.trail.len();
            }

            let new_lits = if let Some(imp) = implied_clause {
                if imp.len() >= len {
                    // Clause is redundant w.r.t. F \ {C}: delete ONLY if learnt (preserves irredundant soundness).
                    if hdr.is_learnt() {
                        self.clauses[cidx].set_deleted();
                        self.learnt_live -= 1;
                        self.viv_deleted += 1;
                    }
                    continue;
                }
                imp
            } else if dropped_any {
                kept.clone()
            } else {
                continue;
            };

            // Strictly shorter clause: replace C safely.
            self.clauses[cidx].set_deleted();
            if hdr.is_learnt() { self.learnt_live -= 1; }
            self.viv_strengthened += 1;

            match new_lits.len() {
                0 => { self.ok = false; return; }
                1 => {
                    self.viv_units += 1;
                    let u = new_lits[0];
                    match self.eval(u) {
                        -1 => { self.ok = false; return; }
                        0 => {
                            self.enqueue(u, Reason::Decision);
                            if self.propagate().is_some() { self.ok = false; return; }
                        }
                        _ => {}
                    }
                }
                2 => self.attach_binary_dedup(new_lits[0], new_lits[1]),
                _ => {
                    let new_lbd = hdr.lbd.min(new_lits.len() as u16);
                    let nc = self.add_clause_arena(&new_lits, hdr.is_learnt(), new_lbd, true);
                    self.attach_clause(nc, new_lits[0], new_lits[1]);
                }
            }
        }

        self.vivify_rounds += 1;
        self.vivify_limit = self.conflicts + 1500 + (self.vivify_rounds * 500).min(4000);
    }

    fn reduce_db_and_compact(&mut self) {
        let mut cands: Vec<(u16, u32, usize)> = Vec::new();
        for (idx, hdr) in self.clauses.iter_mut().enumerate() {
            if !hdr.is_learnt() || hdr.is_deleted() || hdr.lbd <= 2 { continue; }
            if hdr.lbd <= 6 && hdr.used > 0 { hdr.used -= 1; continue; }
            cands.push((hdr.lbd, hdr.len, idx));
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for &(_, _, idx) in &cands[..cands.len() / 2] { self.clauses[idx].set_deleted(); }
        for &lit in &self.trail { self.reason[(lit >> 1) as usize] = Reason::Decision; }

        let mut new_arena = Vec::with_capacity(self.arena.len());
        let mut new_clauses = Vec::with_capacity(self.clauses.len());
        for ws in &mut self.watches { ws.clear(); }
        let mut tmp = Vec::with_capacity(64);
        let mut live_learnt = 0usize;

        for idx in 0..self.clauses.len() {
            let hdr = self.clauses[idx];
            if hdr.is_deleted() { continue; }
            tmp.clear();
            let (start, len) = (hdr.start as usize, hdr.len as usize);
            let mut sat = false;
            for k in 0..len {
                let l = self.arena[start + k];
                match self.eval(l) {
                    1 => { sat = true; break; }
                    -1 => continue,
                    _ => tmp.push(l),
                }
            }
            if sat { continue; }
            match tmp.len() {
                0 => { self.ok = false; return; }
                1 => { if self.eval(tmp[0]) == 0 { self.enqueue(tmp[0], Reason::Decision); } }
                2 => self.attach_binary_dedup(tmp[0], tmp[1]),
                _ => {
                    let nc = new_clauses.len() as u32;
                    let ns = new_arena.len() as u32;
                    new_arena.extend_from_slice(&tmp);
                    new_clauses.push(ClauseHdr {
                        start: ns, len: tmp.len() as u32, lbd: hdr.lbd, used: hdr.used, flags: hdr.flags,
                    });
                    if hdr.is_learnt() { live_learnt += 1; }
                    self.attach_clause(nc, tmp[0], tmp[1]);
                }
            }
        }
        self.arena = new_arena;
        self.clauses = new_clauses;
        self.learnt_live = live_learnt;
        self.reduce_limit = live_learnt + 300 + (self.conflicts as usize / 20).min(2000);
    }

    fn rephase(&mut self) {
        match self.rephase_count & 3 {
            0 => for v in 0..self.n_vars { if self.best_phase[v] != 0 { self.saved_phase[v] = self.best_phase[v]; } },
            1 => {
                for v in 0..self.n_vars { if self.target_phase[v] != 0 { self.saved_phase[v] = self.target_phase[v]; } }
                self.target_trail_len = 0;
            }
            2 => for p in &mut self.saved_phase { *p = -*p; },
            _ => { self.saved_phase.fill(-1); self.target_trail_len = 0; }
        }
        self.rephase_count += 1;
        self.rephase_limit = self.conflicts + 1000 + 250 * self.rephase_count;
    }

    fn snapshot_phases(&mut self) {
        let tlen = self.trail.len();
        if tlen > self.target_trail_len {
            self.target_trail_len = tlen;
            for v in 0..self.n_vars { if self.assign[v] != 0 { self.target_phase[v] = self.assign[v]; } }
        }
        if tlen > self.best_trail_len {
            self.best_trail_len = tlen;
            for v in 0..self.n_vars { if self.assign[v] != 0 { self.best_phase[v] = self.assign[v]; } }
        }
    }

    fn pick_branch_lit(&mut self) -> Option<u32> {
        while let Some(v) = self.heap.pop_max() {
            let vi = v as usize;
            if self.assign[vi] == 0 {
                let ph = if self.stable && self.target_phase[vi] != 0 { self.target_phase[vi] } else { self.saved_phase[vi] };
                return Some(if ph > 0 { v << 1 } else { (v << 1) | 1 });
            }
        }
        None
    }

    fn solve(&mut self, timeout: Duration) -> Status {
        if !self.ok || self.propagate().is_some() { return Status::Unsat; }
        let t0 = Instant::now();
        loop {
            if let Some(confl) = self.propagate() {
                self.conflicts += 1;
                self.confs_since_restart += 1;
                if self.decision_level() == 0 { return Status::Unsat; }
                if (self.conflicts & 1023) == 0 && t0.elapsed() >= timeout { return Status::Timeout; }

                self.snapshot_phases();
                let (bt_level, lbd) = self.analyze(confl);
                self.backtrack(bt_level);

                let a_fast = 1.0 / (self.conflicts.min(33) as f64);
                let a_slow = 1.0 / (self.conflicts.min(10_000) as f64);
                self.fast_lbd += a_fast * (lbd as f64 - self.fast_lbd);
                self.slow_lbd += a_slow * (lbd as f64 - self.slow_lbd);

                let is_unit = self.learnt.len() == 1;
                match self.learnt.len() {
                    1 => self.enqueue(self.learnt[0], Reason::Decision),
                    2 => {
                        let (l0, l1) = (self.learnt[0], self.learnt[1]);
                        self.attach_binary(l0, l1);
                        self.enqueue(l0, Reason::Binary(l1));
                    }
                    _ => {
                        let (l0, l1) = (self.learnt[0], self.learnt[1]);
                        let lits = self.learnt.clone();
                        let cref = self.add_clause_arena(&lits, true, lbd, false);
                        self.attach_clause(cref, l0, l1);
                        self.enqueue(l0, Reason::Clause(cref));
                    }
                }
                self.heap.decay(if self.stable { 1.0 / 0.99 } else { 1.0 / 0.95 });
                if is_unit { continue; }

                let should_restart = if self.stable {
                    if self.confs_since_restart >= luby(self.luby_idx) * 100 { self.luby_idx += 1; true } else { false }
                } else {
                    self.confs_since_restart >= 50 && self.fast_lbd * 0.8 > self.slow_lbd
                };

                if should_restart {
                    self.backtrack(0);
                    self.confs_since_restart = 0;

                    if self.conflicts >= self.mode_limit {
                        self.stable = !self.stable;
                        self.mode_span = ((self.mode_span as f64) * 1.4) as u64 + 500;
                        self.mode_limit = self.conflicts + self.mode_span;
                        if self.stable { self.luby_idx = 0; }
                    }
                    if self.conflicts >= self.rephase_limit { self.rephase(); }
                    if self.conflicts >= self.vivify_limit {
                        self.vivify();
                        if !self.ok { return Status::Unsat; }
                    }
                    if self.learnt_live > self.reduce_limit {
                        self.reduce_db_and_compact();
                        if !self.ok { return Status::Unsat; }
                    }
                }
            } else {
                let Some(lit) = self.pick_branch_lit() else { return Status::Sat; };
                self.trail_lim.push(self.trail.len());
                self.enqueue(lit, Reason::Decision);
            }
        }
    }
}

fn parse_dimacs(path: &Path) -> (usize, Vec<Vec<i32>>) {
    let text = fs::read_to_string(path).expect("failed to read CNF");
    let (mut n_vars, mut clauses, mut cur) = (0usize, Vec::new(), Vec::new());
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('c') { continue; }
        if s.starts_with("p ") {
            n_vars = s.split_whitespace().nth(2).unwrap().parse().unwrap();
            continue;
        }
        for tok in s.split_whitespace() {
            let v: i32 = tok.parse().unwrap();
            if v == 0 { clauses.push(std::mem::take(&mut cur)); }
            else { n_vars = n_vars.max(v.unsigned_abs() as usize); cur.push(v); }
        }
    }
    if !cur.is_empty() { clauses.push(cur); }
    (n_vars, clauses)
}

fn verify_model(clauses: &[Vec<i32>], assign: &[i8]) -> bool {
    clauses.iter().all(|cl| cl.iter().any(|&lit| {
        let v = (lit.abs() - 1) as usize;
        if lit > 0 { assign[v] == 1 } else { assign[v] == -1 }
    }))
}

fn run_kissat(kissat_bin: &str, path: &Path, timeout_s: u64) -> (Status, f64, f64, u64) {
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .arg(format!("{}s", timeout_s)).arg(kissat_bin).arg(path)
        .output().expect("failed to run kissat");
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let status = match out.status.code().unwrap_or(124) {
        10 => Status::Sat, 20 => Status::Unsat, _ => Status::Timeout,
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let (mut proc_ms, mut confs) = (wall_ms, 0u64);
    for line in stdout.lines() {
        if line.starts_with("c process-time:") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if let Some(pos) = toks.iter().position(|&t| t == "seconds") {
                if pos > 0 { if let Ok(sec) = toks[pos - 1].parse::<f64>() { proc_ms = sec * 1e3; } }
            }
        } else if line.starts_with("c conflicts:") {
            if let Some(Ok(c)) = line.split_whitespace().nth(2).map(|t| t.parse::<u64>()) { confs = c; }
        }
    }
    (status, wall_ms, proc_ms, confs)
}

fn collect_cnfs(dirs: &[String]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for d in dirs {
        for entry in fs::read_dir(d).expect("failed to read dir") {
            let p = entry.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) == Some("cnf") { files.push(p); }
        }
    }
    files.sort();
    files
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 { eprintln!("Usage: cdcl_bench_v3 <kissat_bin> <cnf_dir1> ..."); std::process::exit(1); }
    let kissat_bin = &args[1];
    let files = collect_cnfs(&args[2..]);

    println!(
        "{:<16} {:>4} | {:>8} {:>7} {:>6} {:>9} | {:>8} {:>8} {:>7} | {:>6}",
        "instance", "res", "v3_ms", "v3_conf", "Mp/s", "viv(s/d/u)", "k_wall", "k_proc", "k_conf", "ratio"
    );
    println!("{}", "-".repeat(102));

    let (mut tot_v3, mut tot_kw, mut tot_kp) = (0.0, 0.0, 0.0);
    let (mut tot_vc, mut tot_kc, mut tot_p) = (0u64, 0u64, 0u64);
    let (mut tot_vs, mut tot_vd, mut tot_vu, mut mismatches) = (0u64, 0u64, 0u64, 0usize);

    for p in &files {
        let (n_vars, orig_clauses) = parse_dimacs(p);
        let t0 = Instant::now();
        let mut solver = Solver::new(n_vars);
        for cl in &orig_clauses { solver.add_orig_clause(cl); }
        let r_stat = solver.solve(Duration::from_secs(5));
        let v3_ms = t0.elapsed().as_secs_f64() * 1e3;
        if r_stat == Status::Sat { assert!(verify_model(&orig_clauses, &solver.assign), "INVALID MODEL on {:?}", p); }

        let (k_stat, k_wall, k_proc, k_conf) = run_kissat(kissat_bin, p, 5);
        if r_stat != Status::Timeout && k_stat != Status::Timeout && r_stat != k_stat {
            mismatches += 1;
            eprintln!("MISMATCH on {:?}: v3={:?} kissat={:?}", p, r_stat, k_stat);
        }
        tot_v3 += v3_ms; tot_kw += k_wall; tot_kp += k_proc;
        tot_vc += solver.conflicts; tot_kc += k_conf; tot_p += solver.propagations;
        tot_vs += solver.viv_strengthened; tot_vd += solver.viv_deleted; tot_vu += solver.viv_units;

        let mps = (solver.propagations as f64 / 1e6) / (v3_ms / 1e3).max(1e-6);
        let tag = match r_stat { Status::Sat => "SAT", Status::Unsat => "UNS", Status::Timeout => "TO!" };
        let label = format!(
            "{}/{}",
            p.parent().unwrap().file_name().unwrap().to_str().unwrap().trim_start_matches("cnfs_"),
            p.file_stem().unwrap().to_str().unwrap().rsplit('_').next().unwrap()
        );
        let viv_str = format!("{}/{}/{}", solver.viv_strengthened, solver.viv_deleted, solver.viv_units);
        println!(
            "{:<16} {:>4} | {:>7.2}ms {:>7} {:>5.1} {:>9} | {:>7.2}ms {:>7.2}ms {:>7} | {:>5.2}x",
            label, tag, v3_ms, solver.conflicts, mps, viv_str, k_wall, k_proc, k_conf, v3_ms / k_wall.max(0.01)
        );
    }
    println!("{}", "-".repeat(102));
    println!(
        "TOTAL v3 ({} CNFs, mismatches={}): v3={:.1}ms ({} conf, {:.1} Mprops/s, viv={}/{}/{}) | kissat wall={:.1}ms, proc={:.1}ms ({} conf) | wall ratio={:.2}x",
        files.len(), mismatches, tot_v3, tot_vc, (tot_p as f64 / 1e6) / (tot_v3 / 1e3).max(1e-6),
        tot_vs, tot_vd, tot_vu, tot_kw, tot_kp, tot_kc, tot_v3 / tot_kw.max(0.01)
    );
}
