//! Pure-Rust static symmetry breaking (`sat_sym`).
//!
//! Pipeline (strictly opt-in via `SolverConfig::enable_sym_break`, default `false`):
//! 1. Signed 1-WL color refinement (polarity-preserving): exits immediately with zero
//!    clauses on asymmetric formulas (where every active variable reaches a singleton orbit).
//! 2. Bounded automorphism generator search (direct transpositions + coupled
//!    individualization-refinement DFS) with **exact syntactic clause-multiset verification**.
//!    No symmetry-breaking clause is ever emitted unless the candidate variable permutation
//!    is verified to be a bijection preserving the exact CNF clause multiset.
//! 3. Sound Crawford-Ginsberg-Luks-Roy lex-leader clauses under a single fixed global
//!    variable ordering (`0 < 1 < ... < n_vars - 1`), guaranteeing equisatisfiability
//!    when all generators are combined simultaneously.

use crate::sat_core::Lit;
use std::collections::HashMap;

const MAX_SYM_VARS: usize = 50_000;
const MAX_SYM_CLAUSES: usize = 250_000;
const MAX_WL_ROUNDS: usize = 12;
const MAX_GENERATORS: usize = 64;
const MAX_LEX_PREFIX: usize = 8;
const MAX_PAIR_ATTEMPTS: usize = 192;
const MAX_DFS_NODES_PER_PAIR: usize = 48;
const MAX_TOTAL_DFS_NODES: usize = 256;
const MAX_CLASS_CONSECUTIVE_MISSES: usize = 4;

/// Output of static symmetry breaking over an original variable namespace `0..orig_n_vars`.
#[derive(Clone, Debug, Default)]
pub struct SymBreakResult {
    /// Total variable count including any fresh lex-leader auxiliary variables (`>= orig_n_vars`).
    pub n_vars: usize,
    /// Verified symmetry-breaking clauses to append to a temporary one-shot solver instance.
    pub clauses: Vec<Vec<Lit>>,
    /// Number of distinct verified non-trivial automorphism generators found.
    pub generators_found: usize,
    /// Number of active variables participating in non-singleton signed 1-WL orbits.
    pub non_singleton_vars: usize,
    pub attempts: usize,
    pub dfs_nodes: usize,
    pub stop: SymStop,
    #[cfg(test)]
    generators: Vec<Vec<u32>>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum SymStop {
    #[default]
    Skipped,
    Generators,
    Attempts,
    Nodes,
    ClassesFinished,
}
impl SymBreakResult {
    #[inline]
    fn empty(n_vars: usize) -> Self {
        Self {
            n_vars,
            clauses: Vec::new(),
            generators_found: 0,
            non_singleton_vars: 0,
            ..Default::default()
        }
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Normalized, non-tautological CNF snapshot with variable-to-clause occurrence lists.
struct ClauseSet {
    n_vars: usize,
    lits_slab: Vec<u32>,
    offsets: Vec<usize>,
    occ: Vec<Vec<usize>>,
    pos_deg: Vec<u32>,
    neg_deg: Vec<u32>,
    active_count: usize,
}

impl ClauseSet {
    fn from_clauses(n_vars: usize, clauses: &[Vec<Lit>]) -> Self {
        let mut lits_slab = Vec::with_capacity(clauses.len().saturating_mul(3));
        let mut offsets = Vec::with_capacity(clauses.len() + 1);
        offsets.push(0);
        let mut pos_deg = vec![0u32; n_vars];
        let mut neg_deg = vec![0u32; n_vars];
        let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
        let mut buf: Vec<u32> = Vec::with_capacity(64);

        for cl in clauses {
            buf.clear();
            for &l in cl {
                buf.push(l.code());
            }
            buf.sort_unstable();
            buf.dedup();
            // Skip tautologies `(l v ~l v ...)` — they are always invariant under every
            // polarity-preserving variable permutation.
            if buf.windows(2).any(|w| w[0] == (w[1] ^ 1)) {
                continue;
            }
            let cid = offsets.len() - 1;
            for &code in &buf {
                let v = (code >> 1) as usize;
                if v < n_vars {
                    if (code & 1) == 0 {
                        pos_deg[v] += 1;
                    } else {
                        neg_deg[v] += 1;
                    }
                    occ[v].push(cid);
                }
            }
            lits_slab.extend_from_slice(&buf);
            offsets.push(lits_slab.len());
        }

        let active_count = (0..n_vars).filter(|&v| pos_deg[v] + neg_deg[v] > 0).count();

        Self {
            n_vars,
            lits_slab,
            offsets,
            occ,
            pos_deg,
            neg_deg,
            active_count,
        }
    }

    #[inline]
    fn num_clauses(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    fn clause(&self, cid: usize) -> &[u32] {
        &self.lits_slab[self.offsets[cid]..self.offsets[cid + 1]]
    }

    #[inline]
    fn is_active(&self, v: usize) -> bool {
        self.pos_deg[v] + self.neg_deg[v] > 0
    }

    /// Initial signed 1-WL color vector over `0..n_vars` (inactive vars get `u32::MAX`).
    /// Returns `(colors, num_active_colors)`.
    fn signed_wl_refine(&self) -> (Vec<u32>, usize) {
        let mut colors = vec![u32::MAX; self.n_vars];
        let mut init_map: HashMap<(u32, u32), u32> = HashMap::new();
        for v in 0..self.n_vars {
            if !self.is_active(v) {
                continue;
            }
            let key = (self.pos_deg[v], self.neg_deg[v]);
            let next_id = init_map.len() as u32;
            let cid = *init_map.entry(key).or_insert(next_id);
            colors[v] = cid;
        }
        let mut prev_n = init_map.len();
        if prev_n == self.active_count || prev_n == 0 {
            return (colors, prev_n);
        }

        let mut acc_pos_s = vec![0u64; self.n_vars];
        let mut acc_pos_x = vec![0u64; self.n_vars];
        let mut acc_neg_s = vec![0u64; self.n_vars];
        let mut acc_neg_x = vec![0u64; self.n_vars];
        let mut sig_map: HashMap<(u32, u64, u64), u32> = HashMap::with_capacity(self.n_vars);
        let mut next_colors = vec![u32::MAX; self.n_vars];

        for _ in 0..MAX_WL_ROUNDS {
            acc_pos_s.fill(0);
            acc_pos_x.fill(0);
            acc_neg_s.fill(0);
            acc_neg_x.fill(0);

            for cid in 0..self.num_clauses() {
                let cl = self.clause(cid);
                let mut s1 = mix64(cl.len() as u64);
                let mut s2 = 0u64;
                for &code in cl {
                    let v = (code >> 1) as usize;
                    let pol = (code & 1) as u64;
                    let lc = mix64(((colors[v] as u64) << 1) | pol);
                    s1 = s1.wrapping_add(lc);
                    s2 ^= mix64(lc ^ 0xA5A5_5A5A_F0F0_0F0F);
                }
                let csig = mix64(s1 ^ s2.rotate_left(17));
                let cx = mix64(csig ^ 0x517C_C1B7_2722_0A95);
                for &code in cl {
                    let v = (code >> 1) as usize;
                    if (code & 1) == 0 {
                        acc_pos_s[v] = acc_pos_s[v].wrapping_add(csig);
                        acc_pos_x[v] ^= cx;
                    } else {
                        acc_neg_s[v] = acc_neg_s[v].wrapping_add(csig);
                        acc_neg_x[v] ^= cx;
                    }
                }
            }

            sig_map.clear();
            for v in 0..self.n_vars {
                if !self.is_active(v) {
                    continue;
                }
                let p_mix = mix64(acc_pos_s[v] ^ acc_pos_x[v].rotate_left(23));
                let n_mix = mix64(acc_neg_s[v] ^ acc_neg_x[v].rotate_left(29));
                let key = (colors[v], p_mix, n_mix);
                let next_id = sig_map.len() as u32;
                next_colors[v] = *sig_map.entry(key).or_insert(next_id);
            }
            std::mem::swap(&mut colors, &mut next_colors);
            let new_n = sig_map.len();
            if new_n == prev_n || new_n == self.active_count {
                return (colors, new_n);
            }
            prev_n = new_n;
        }
        (colors, prev_n)
    }

    /// Coupled refinement step on two parallel colorings `(c_a, c_b)` sharing the exact same
    /// canonical signature-to-color map. Returns `None` if color histograms diverge.
    fn coupled_refine(&self, c_a: &mut [u32], c_b: &mut [u32]) -> Option<usize> {
        let mut prev_n = {
            let mut max_c = 0usize;
            for v in 0..self.n_vars {
                if self.is_active(v) {
                    max_c = max_c.max(c_a[v] as usize + 1);
                }
            }
            max_c
        };

        let mut acc_pos_s = vec![0u64; self.n_vars];
        let mut acc_pos_x = vec![0u64; self.n_vars];
        let mut acc_neg_s = vec![0u64; self.n_vars];
        let mut acc_neg_x = vec![0u64; self.n_vars];
        let mut next_a = vec![u32::MAX; self.n_vars];
        let mut next_b = vec![u32::MAX; self.n_vars];
        let mut sig_map: HashMap<(u32, u64, u64), u32> = HashMap::with_capacity(self.n_vars);

        for _ in 0..MAX_WL_ROUNDS {
            self.compute_wl_round(
                c_a,
                &mut acc_pos_s,
                &mut acc_pos_x,
                &mut acc_neg_s,
                &mut acc_neg_x,
            );
            sig_map.clear();
            let mut cnt_a: Vec<usize> = Vec::with_capacity(prev_n + 8);
            for v in 0..self.n_vars {
                if !self.is_active(v) {
                    continue;
                }
                let p_mix = mix64(acc_pos_s[v] ^ acc_pos_x[v].rotate_left(23));
                let n_mix = mix64(acc_neg_s[v] ^ acc_neg_x[v].rotate_left(29));
                let key = (c_a[v], p_mix, n_mix);
                let id = if let Some(&existing) = sig_map.get(&key) {
                    existing
                } else {
                    let nid = sig_map.len() as u32;
                    sig_map.insert(key, nid);
                    cnt_a.push(0);
                    nid
                };
                next_a[v] = id;
                cnt_a[id as usize] += 1;
            }
            let new_n = sig_map.len();

            self.compute_wl_round(
                c_b,
                &mut acc_pos_s,
                &mut acc_pos_x,
                &mut acc_neg_s,
                &mut acc_neg_x,
            );
            let mut cnt_b = vec![0usize; new_n];
            for v in 0..self.n_vars {
                if !self.is_active(v) {
                    continue;
                }
                let p_mix = mix64(acc_pos_s[v] ^ acc_pos_x[v].rotate_left(23));
                let n_mix = mix64(acc_neg_s[v] ^ acc_neg_x[v].rotate_left(29));
                let key = (c_b[v], p_mix, n_mix);
                let Some(&id) = sig_map.get(&key) else {
                    return None;
                };
                next_b[v] = id;
                cnt_b[id as usize] += 1;
            }
            if cnt_a != cnt_b {
                return None;
            }
            c_a.copy_from_slice(&next_a);
            c_b.copy_from_slice(&next_b);
            if new_n == prev_n || new_n == self.active_count {
                return Some(new_n);
            }
            prev_n = new_n;
        }
        Some(prev_n)
    }

    fn compute_wl_round(
        &self,
        colors: &[u32],
        acc_pos_s: &mut [u64],
        acc_pos_x: &mut [u64],
        acc_neg_s: &mut [u64],
        acc_neg_x: &mut [u64],
    ) {
        acc_pos_s.fill(0);
        acc_pos_x.fill(0);
        acc_neg_s.fill(0);
        acc_neg_x.fill(0);
        for cid in 0..self.num_clauses() {
            let cl = self.clause(cid);
            let mut s1 = mix64(cl.len() as u64);
            let mut s2 = 0u64;
            for &code in cl {
                let v = (code >> 1) as usize;
                let pol = (code & 1) as u64;
                let lc = mix64(((colors[v] as u64) << 1) | pol);
                s1 = s1.wrapping_add(lc);
                s2 ^= mix64(lc ^ 0xA5A5_5A5A_F0F0_0F0F);
            }
            let csig = mix64(s1 ^ s2.rotate_left(17));
            let cx = mix64(csig ^ 0x517C_C1B7_2722_0A95);
            for &code in cl {
                let v = (code >> 1) as usize;
                if (code & 1) == 0 {
                    acc_pos_s[v] = acc_pos_s[v].wrapping_add(csig);
                    acc_pos_x[v] ^= cx;
                } else {
                    acc_neg_s[v] = acc_neg_s[v].wrapping_add(csig);
                    acc_neg_x[v] ^= cx;
                }
            }
        }
    }

    /// Exact syntactic verification: returns `true` iff `perm` is a non-trivial bijection
    /// over `0..n_vars` that maps the exact normalized CNF clause multiset onto itself.
    fn verify_automorphism(&self, perm: &[u32]) -> bool {
        if perm.len() != self.n_vars {
            return false;
        }
        let mut seen = vec![false; self.n_vars];
        let mut moved = false;
        for (v, &pv) in perm.iter().enumerate() {
            let u = pv as usize;
            if u >= self.n_vars || seen[u] {
                return false;
            }
            seen[u] = true;
            if u != v {
                moved = true;
            }
        }
        if !moved {
            return false;
        }

        // Only clauses touching variables in `support(perm)` can change.
        let mut touched_flag = vec![false; self.num_clauses()];
        let mut touched: Vec<usize> = Vec::new();
        for (v, &pv) in perm.iter().enumerate() {
            if pv as usize == v {
                continue;
            }
            for &cid in &self.occ[v] {
                if !touched_flag[cid] {
                    touched_flag[cid] = true;
                    touched.push(cid);
                }
            }
        }
        if touched.is_empty() {
            return false;
        }

        let mut counts: HashMap<Vec<u32>, isize> = HashMap::with_capacity(touched.len() * 2);
        for &cid in &touched {
            let orig = self.clause(cid);
            *counts.entry(orig.to_vec()).or_insert(0) += 1;
            let mut img: Vec<u32> = Vec::with_capacity(orig.len());
            for &code in orig {
                let v = (code >> 1) as usize;
                let nv = perm[v];
                img.push((nv << 1) | (code & 1));
            }
            img.sort_unstable();
            *counts.entry(img).or_insert(0) -= 1;
        }
        counts.values().all(|&c| c == 0)
    }

    /// Bounded individualization-refinement search for a verified automorphism mapping `u -> v`.
    fn find_perm_from_pair(
        &self,
        base_colors: &[u32],
        base_n_colors: usize,
        u: usize,
        v: usize,
        total_nodes: &mut usize,
    ) -> Option<Vec<u32>> {
        if *total_nodes >= MAX_TOTAL_DFS_NODES {
            return None;
        }
        let mut c_a = base_colors.to_vec();
        let mut c_b = base_colors.to_vec();
        let uid = base_n_colors as u32;
        c_a[u] = uid;
        c_b[v] = uid;
        let mut pair_nodes = 0usize;
        self.dfs_match(&mut c_a, &mut c_b, &mut pair_nodes, total_nodes)
    }

    fn dfs_match(
        &self,
        c_a: &mut [u32],
        c_b: &mut [u32],
        pair_nodes: &mut usize,
        total_nodes: &mut usize,
    ) -> Option<Vec<u32>> {
        *pair_nodes += 1;
        *total_nodes += 1;
        if *pair_nodes > MAX_DFS_NODES_PER_PAIR || *total_nodes > MAX_TOTAL_DFS_NODES {
            return None;
        }
        let n_colors = self.coupled_refine(c_a, c_b)?;
        if n_colors == self.active_count {
            let mut a_of_col = vec![usize::MAX; n_colors];
            let mut perm: Vec<u32> = (0..self.n_vars as u32).collect();
            for v in 0..self.n_vars {
                if self.is_active(v) {
                    a_of_col[c_a[v] as usize] = v;
                }
            }
            for v in 0..self.n_vars {
                if self.is_active(v) {
                    let a = a_of_col[c_b[v] as usize];
                    if a == usize::MAX {
                        return None;
                    }
                    perm[a] = v as u32;
                }
            }
            return if self.verify_automorphism(&perm) {
                Some(perm)
            } else {
                None
            };
        }

        // Choose smallest non-singleton color class in `c_a`.
        let mut counts = vec![0usize; n_colors];
        for v in 0..self.n_vars {
            if self.is_active(v) {
                counts[c_a[v] as usize] += 1;
            }
        }
        let mut best_col = usize::MAX;
        let mut best_sz = usize::MAX;
        for (col, &sz) in counts.iter().enumerate() {
            if sz > 1 && sz < best_sz {
                best_sz = sz;
                best_col = col;
            }
        }
        if best_col == usize::MAX {
            return None;
        }
        let a0 = (0..self.n_vars).find(|&v| self.is_active(v) && c_a[v] as usize == best_col)?;
        let mut targets: Vec<usize> = (0..self.n_vars)
            .filter(|&v| self.is_active(v) && c_b[v] as usize == best_col)
            .collect();
        // Prefer fixing `a0 -> a0` first to uncover sparse generators (e.g. single row/col swaps).
        if let Some(pos) = targets.iter().position(|&t| t == a0) {
            targets.swap(0, pos);
        }

        let uid = n_colors as u32;
        for t in targets {
            if *pair_nodes >= MAX_DFS_NODES_PER_PAIR || *total_nodes >= MAX_TOTAL_DFS_NODES {
                break;
            }
            let mut na = c_a.to_vec();
            let mut nb = c_b.to_vec();
            na[a0] = uid;
            nb[t] = uid;
            if let Some(perm) = self.dfs_match(&mut na, &mut nb, pair_nodes, total_nodes) {
                return Some(perm);
            }
        }
        None
    }
}

/// Emit sound Crawford-Ginsberg-Luks-Roy lex-leader clauses for `perm` under the fixed
/// global variable ordering `0 < 1 < ... < orig_n_vars - 1`, asserting `M <=_lex M o perm`
/// on the first `MAX_LEX_PREFIX` non-trivial support positions.
fn emit_lex_leader(perm: &[u32], next_var: &mut usize, out: &mut Vec<Vec<Lit>>) {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut seen_swap_pairs: Vec<(u32, u32)> = Vec::new();
    for (v, &pv) in perm.iter().enumerate() {
        let s = v as u32;
        let t = pv;
        if s == t {
            continue;
        }
        // If `{s, t}` is a 2-cycle already compared in earlier prefix position `s' < s`,
        // equality there already forces `x_s == x_t`.
        if perm[t as usize] == s {
            let key = if s < t { (s, t) } else { (t, s) };
            if seen_swap_pairs.contains(&key) {
                continue;
            }
            seen_swap_pairs.push(key);
        }
        pairs.push((s, t));
        if pairs.len() >= MAX_LEX_PREFIX {
            break;
        }
    }
    if pairs.is_empty() {
        return;
    }

    let (s0, t0) = pairs[0];
    // Position 0: `x_{s0} <= x_{t0}` => `(~s0 v t0)`.
    out.push(vec![Lit::neg(s0), Lit::pos(t0)]);
    if pairs.len() == 1 {
        return;
    }

    // Prefix equality chain under fixed global order `0 < 1 < ... < orig_n_vars - 1`:
    //   `eq_0` is forced true whenever `x_{s0} == x_{t0}`:
    //     (s0 v t0 v eq_0), (~s0 v ~t0 v eq_0)
    //   `eq_i` (i >= 1) is forced true whenever `eq_{i-1} && (x_{si} == x_{ti})`:
    //     (~eq_{i-1} v s_i v t_i v eq_i), (~eq_{i-1} v ~s_i v ~t_i v eq_i)
    //   For each `i >= 1`:
    //     (~eq_{i-1} v ~s_i v t_i)
    let mut prev_eq = *next_var as u32;
    *next_var += 1;
    out.push(vec![Lit::pos(s0), Lit::pos(t0), Lit::pos(prev_eq)]);
    out.push(vec![Lit::neg(s0), Lit::neg(t0), Lit::pos(prev_eq)]);

    for i in 1..pairs.len() {
        let (si, ti) = pairs[i];
        out.push(vec![Lit::neg(prev_eq), Lit::neg(si), Lit::pos(ti)]);
        if i + 1 < pairs.len() {
            let eq = *next_var as u32;
            *next_var += 1;
            out.push(vec![
                Lit::neg(prev_eq),
                Lit::pos(si),
                Lit::pos(ti),
                Lit::pos(eq),
            ]);
            out.push(vec![
                Lit::neg(prev_eq),
                Lit::neg(si),
                Lit::neg(ti),
                Lit::pos(eq),
            ]);
            prev_eq = eq;
        }
    }
}

fn push_unique_generator(generators: &mut Vec<Vec<u32>>, n_vars: usize, perm: Vec<u32>) {
    if generators.len() >= MAX_GENERATORS {
        return;
    }
    if generators.iter().any(|g| g == &perm) {
        return;
    }
    // Skip exact inverse duplicates of already stored generators.
    if generators
        .iter()
        .any(|g| (0..n_vars).all(|i| g[perm[i] as usize] as usize == i))
    {
        return;
    }
    generators.push(perm);
}

/// Detect verified syntactic variable symmetries via signed 1-WL color refinement and
/// bounded automorphism search, returning lex-leader symmetry-breaking clauses.
///
/// Soundness guarantee:
/// - Every generator is verified exactly against the CNF clause multiset.
/// - All lex-leader predicates share the single fixed global order `0 < 1 < ... < n_vars - 1`.
/// - Only valid for standalone one-shot pure-CNF solving (never incremental `add_clause`,
///   `assumptions`, or `PROOF == true`).
pub fn break_symmetries(n_vars: usize, clauses: &[Vec<Lit>]) -> SymBreakResult {
    if n_vars < 2 || n_vars > MAX_SYM_VARS || clauses.is_empty() || clauses.len() > MAX_SYM_CLAUSES
    {
        return SymBreakResult::empty(n_vars);
    }

    let cset = ClauseSet::from_clauses(n_vars, clauses);
    if cset.active_count < 2 || cset.num_clauses() == 0 {
        return SymBreakResult::empty(n_vars);
    }

    let (colors, n_colors) = cset.signed_wl_refine();
    if n_colors >= cset.active_count {
        // Fast exit: every active variable has a unique signed 1-WL orbit (e.g. w009/w011).
        return SymBreakResult::empty(n_vars);
    }

    let mut classes: Vec<Vec<usize>> = vec![Vec::new(); n_colors];
    for v in 0..n_vars {
        if cset.is_active(v) {
            classes[colors[v] as usize].push(v);
        }
    }
    let non_singleton_vars: usize = classes
        .iter()
        .filter(|c| c.len() > 1)
        .map(|c| c.len())
        .sum();
    if non_singleton_vars == 0 {
        return SymBreakResult::empty(n_vars);
    }

    // Order non-singleton classes smallest-first so local symmetries surface first.
    let mut non_sing: Vec<&Vec<usize>> = classes.iter().filter(|c| c.len() > 1).collect();
    non_sing.sort_unstable_by_key(|c| (c.len(), c[0]));

    let mut generators: Vec<Vec<u32>> = Vec::new();
    let mut attempts = 0usize;
    let mut base_perm: Vec<u32> = (0..n_vars as u32).collect();

    // Phase 1: fast direct variable transpositions within each non-singleton color class.
    for cls in &non_sing {
        if generators.len() >= MAX_GENERATORS || attempts >= MAX_PAIR_ATTEMPTS {
            break;
        }
        let u = cls[0];
        let limit = cls.len().min(32);
        for &v in &cls[1..limit] {
            if generators.len() >= MAX_GENERATORS || attempts >= MAX_PAIR_ATTEMPTS {
                break;
            }
            attempts += 1;
            base_perm[u] = v as u32;
            base_perm[v] = u as u32;
            if cset.verify_automorphism(&base_perm) {
                push_unique_generator(&mut generators, n_vars, base_perm.clone());
            }
            base_perm[u] = u as u32;
            base_perm[v] = v as u32;
        }
    }

    // Phase 2: bounded coupled individualization-refinement DFS (finds row/column/color swaps).
    // Fixed work limits keep the chosen generators independent of host scheduling.
    let mut total_dfs_nodes = 0usize;
    for cls in &non_sing {
        if generators.len() >= MAX_GENERATORS
            || attempts >= MAX_PAIR_ATTEMPTS
            || total_dfs_nodes >= MAX_TOTAL_DFS_NODES
        {
            break;
        }
        // Try adjacent pairs `(cls[i], cls[i+1])` to expose sparse generators like
        // adjacent pigeon/hole swaps in PHP and color swaps in graph coloring.
        let adj_limit = cls.len().saturating_sub(1).min(48);
        let mut consecutive_misses = 0usize;
        for i in 0..adj_limit {
            if generators.len() >= MAX_GENERATORS
                || attempts >= MAX_PAIR_ATTEMPTS
                || total_dfs_nodes >= MAX_TOTAL_DFS_NODES
                || consecutive_misses >= MAX_CLASS_CONSECUTIVE_MISSES
            {
                break;
            }
            let u = cls[i];
            let v = cls[i + 1];
            attempts += 1;
            if let Some(perm) =
                cset.find_perm_from_pair(&colors, n_colors, u, v, &mut total_dfs_nodes)
            {
                push_unique_generator(&mut generators, n_vars, perm);
                consecutive_misses = 0;
            } else {
                consecutive_misses += 1;
            }
        }
    }

    let stop = if generators.len() >= MAX_GENERATORS {
        SymStop::Generators
    } else if attempts >= MAX_PAIR_ATTEMPTS {
        SymStop::Attempts
    } else if total_dfs_nodes >= MAX_TOTAL_DFS_NODES {
        SymStop::Nodes
    } else {
        SymStop::ClassesFinished
    };
    let mut next_var = n_vars;
    let mut sb_clauses: Vec<Vec<Lit>> = Vec::new();
    for perm in &generators {
        emit_lex_leader(perm, &mut next_var, &mut sb_clauses);
    }

    SymBreakResult {
        n_vars: next_var,
        clauses: sb_clauses,
        generators_found: generators.len(),
        attempts,
        dfs_nodes: total_dfs_nodes,
        stop,
        #[cfg(test)]
        generators,
        non_singleton_vars,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sat_core::{SolveBudget, SolveStatus, Solver, SolverConfig};
    use crate::sat_parallel::{PortfolioConfig, PortfolioSolver};

    pub(super) fn make_php(pigeons: usize, holes: usize) -> (usize, Vec<Vec<Lit>>) {
        let n_vars = pigeons * holes;
        let mut clauses = Vec::new();
        for p in 0..pigeons {
            let alo: Vec<Lit> = (0..holes)
                .map(|h| Lit::pos((p * holes + h) as u32))
                .collect();
            clauses.push(alo);
        }
        for h in 0..holes {
            for p1 in 0..pigeons {
                for p2 in (p1 + 1)..pigeons {
                    clauses.push(vec![
                        Lit::neg((p1 * holes + h) as u32),
                        Lit::neg((p2 * holes + h) as u32),
                    ]);
                }
            }
        }
        (n_vars, clauses)
    }

    #[test]
    fn test_asymmetric_formula_exits_zero_clauses() {
        let clauses = vec![
            vec![Lit::neg(0), Lit::pos(1)],
            vec![Lit::neg(1), Lit::pos(2)],
            vec![Lit::neg(2), Lit::pos(3)],
            vec![Lit::neg(3), Lit::pos(4)],
            vec![Lit::pos(0), Lit::pos(1), Lit::pos(2)],
        ];
        let res = break_symmetries(5, &clauses);
        assert_eq!(res.non_singleton_vars, 0);
        assert_eq!(res.generators_found, 0);
        assert!(res.clauses.is_empty());
        assert_eq!(res.n_vars, 5);
    }

    #[test]
    fn test_verify_automorphism_rejects_multiset_mismatch() {
        // Clauses: (0 v 1) twice, (1 v 2) once -> swapping 0 <-> 2 breaks multiset counts!
        let clauses = vec![
            vec![Lit::pos(0), Lit::pos(1)],
            vec![Lit::pos(0), Lit::pos(1)],
            vec![Lit::pos(1), Lit::pos(2)],
        ];
        let cset = ClauseSet::from_clauses(3, &clauses);
        assert!(!cset.verify_automorphism(&[2, 1, 0]));
        assert!(!cset.verify_automorphism(&[0, 1, 2])); // identity rejected
        assert!(!cset.verify_automorphism(&[0, 0, 2])); // non-bijection rejected

        // Add another (1 v 2) -> now swapping 0 <-> 2 IS an exact multiset automorphism.
        let mut sym_clauses = clauses;
        sym_clauses.push(vec![Lit::pos(1), Lit::pos(2)]);
        let cset_sym = ClauseSet::from_clauses(3, &sym_clauses);
        assert!(cset_sym.verify_automorphism(&[2, 1, 0]));
    }

    #[test]
    fn test_php_7_6_finds_symmetries_and_stays_unsat() {
        let (n_vars, clauses) = make_php(7, 6);
        let res = break_symmetries(n_vars, &clauses);
        assert!(res.non_singleton_vars == n_vars);
        assert!(
            res.generators_found >= 5,
            "expected >= 5 verified PHP(7,6) symmetry generators, got {}",
            res.generators_found
        );
        assert!(!res.clauses.is_empty());

        let mut s = Solver::new(res.n_vars, SolverConfig::default());
        for cl in &clauses {
            s.add_clause(cl);
        }
        for cl in &res.clauses {
            s.add_clause(cl);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
    }

    #[test]
    fn test_symmetric_sat_php_4_4_preserves_valid_model() {
        let (n_vars, clauses) = make_php(4, 4);
        let res = break_symmetries(n_vars, &clauses);
        assert!(res.generators_found >= 2);
        assert!(!res.clauses.is_empty());

        let mut s = Solver::new(res.n_vars, SolverConfig::default());
        for cl in &clauses {
            s.add_clause(cl);
        }
        for cl in &res.clauses {
            s.add_clause(cl);
        }
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
        for cl in &clauses {
            assert!(
                cl.iter().any(|&l| s.value(l) == Some(true)),
                "original PHP(4,4) clause violated after symmetry breaking"
            );
        }
    }

    #[test]
    fn test_portfolio_sym_break_preserves_sat_across_repeated_solves() {
        let (n_vars, clauses) = make_php(4, 4);
        let mut cfg = SolverConfig::default();
        cfg.enable_sym_break = true;
        let pcfg = PortfolioConfig {
            threads: 2,
            base_config: cfg,
            ..Default::default()
        };
        let mut ps = PortfolioSolver::new(n_vars, pcfg);
        for cl in &clauses {
            ps.add_clause(cl);
        }
        assert_eq!(ps.solve(SolveBudget::default()), SolveStatus::Sat);
        let m1 = ps.model().expect("SAT model must be present");
        assert_eq!(
            m1.len(),
            n_vars,
            "aux sym-break vars must not leak into model()"
        );
        for cl in &clauses {
            assert!(cl.iter().any(|&l| ps.value(l) == Some(true)));
        }

        // Incremental follow-up clause forcing pigeon 0 into hole 3 (which may contradict the
        // earlier solve's sym-break constraint on (0, 1) — proves sym-break did NOT mutate
        // PortfolioSolver's stored clauses!).
        ps.add_clause(&[Lit::pos(3)]);
        assert_eq!(ps.solve(SolveBudget::default()), SolveStatus::Sat);
        assert_eq!(ps.value(Lit::pos(3)), Some(true));
        for cl in &clauses {
            assert!(cl.iter().any(|&l| ps.value(l) == Some(true)));
        }
    }
}

#[cfg(test)]
mod reproducible {
    use super::*;
    #[test]
    fn generator_sequence_is_reproducible() {
        let (n, c) = super::tests::make_php(7, 6);
        let sample = || {
            let r = break_symmetries(n, &c);
            assert!(r.generators_found >= 5);
            assert!(r.dfs_nodes <= MAX_TOTAL_DFS_NODES && r.attempts <= MAX_PAIR_ATTEMPTS);
            (r.generators, r.attempts, r.dfs_nodes, r.stop)
        };
        let expected = sample();
        for _ in 0..100 {
            assert_eq!(sample(), expected);
        }
        std::thread::scope(|scope| {
            for _ in 0..10 {
                scope.spawn(|| {
                    for _ in 0..10 {
                        assert_eq!(sample(), expected);
                    }
                });
            }
        });
        println!("PHP_SEQUENCE={expected:?}");
    }
}
