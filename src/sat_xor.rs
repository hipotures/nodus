//! Automatic DIMACS XOR extraction + AVX-512 bit-packed BIRD-style Gauss-Jordan engine (`sat_xor`).
//!
//! - Zero Gear-1 overhead: automatic extraction from DIMACS clauses triggers only in Gear 2
//!   (or immediately if explicit `add_xor` equations were supplied).
//! - Extracts complete `k = 3` (4-clause) and `k = 4` (8-clause) parity encodings from
//!   irredundant clauses, partitions equations into connected components, and builds
//!   64-byte-aligned 512-bit-packed GF(2) matrices for non-trivial components (`>= 2` rows).
//! - Performs AVX-512 `_mm512_xor_si512` (`VPXORQ`) Gauss-Jordan elimination in-place with
//!   two watched variables `(watch0 = unique RREF pivot, watch1 = non-pivot)` per row
//!   (zero matrix undo required on backtrack) and lazy on-demand reason materialization
//!   for 1-UIP conflict analysis.

use crate::sat_core::{
    CLAUSE_HDR_WORDS, Conflict, Reason, Solver, meta_is_deleted, meta_is_learnt,
};

/// 64-byte-aligned 512-bit (8 × `u64`) bit-vector block for AVX-512 `VPXORQ`.
#[repr(align(64))]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct AlignedBlock512(pub [u64; 8]);

/// Portable scalar XOR of two 512-bit-aligned row buffers: `dst[i] ^= src[i]`.
pub fn xor_rows_scalar(dst: &mut [AlignedBlock512], src: &[AlignedBlock512]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        for k in 0..8 {
            d.0[k] ^= s.0[k];
        }
    }
}

/// Zen 4 AVX-512 XOR of two 64-byte-aligned row buffers using `_mm512_xor_si512` (`VPXORQ`).
///
/// # Safety
/// Caller must ensure `avx512f` is supported on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn xor_rows_avx512(dst: &mut [AlignedBlock512], src: &[AlignedBlock512]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(dst.len(), src.len());
    let n = dst.len();
    for i in 0..n {
        let d_ptr = unsafe { dst.get_unchecked_mut(i).0.as_mut_ptr() as *mut __m512i };
        let s_ptr = unsafe { src.get_unchecked(i).0.as_ptr() as *const __m512i };
        let vd = unsafe { _mm512_load_si512(d_ptr) };
        let vs = unsafe { _mm512_load_si512(s_ptr) };
        let res = _mm512_xor_si512(vd, vs);
        unsafe { _mm512_store_si512(d_ptr, res) };
    }
}

/// Dispatch row XOR to AVX-512 `VPXORQ` when available, else portable scalar.
#[inline]
pub fn xor_rows(dst: &mut [AlignedBlock512], src: &[AlignedBlock512]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe {
                xor_rows_avx512(dst, src);
            }
            return;
        }
    }
    xor_rows_scalar(dst, src);
}

/// Extracted or explicit parity constraint: `vars[0] ^ vars[1] ^ ... = rhs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XorEq {
    pub vars: Vec<u32>,
    pub rhs: bool,
}

/// Watch entry attached to a global variable `v` in `Solver::xor_watches[v]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct XorWatch {
    pub(crate) mat_id: u16,
    pub(crate) row_id: u16,
}

/// Single row of a bit-packed GF(2) matrix.
#[derive(Clone)]
pub(crate) struct XorRow {
    pub(crate) blocks: Vec<AlignedBlock512>,
    pub(crate) rhs: bool,
    /// Local column index of the unique RREF pivot.
    pub(crate) watch0: u32,
    /// Local column index of the second watched variable (`u32::MAX` if none).
    pub(crate) watch1: u32,
    pub(crate) active: bool,
}

impl XorRow {
    #[inline]
    pub(crate) fn get_bit(&self, col: usize) -> bool {
        let blk = col >> 9;
        let word = (col >> 6) & 7;
        let bit = col & 63;
        ((self.blocks[blk].0[word] >> bit) & 1) != 0
    }

    #[inline]
    pub(crate) fn toggle_bit(&mut self, col: usize) {
        let blk = col >> 9;
        let word = (col >> 6) & 7;
        let bit = col & 63;
        self.blocks[blk].0[word] ^= 1u64 << bit;
    }

    /// Iterate over all set local column indices in this row.
    #[inline]
    pub(crate) fn for_each_col<F: FnMut(usize)>(&self, mut f: F) {
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let b_base = b_idx << 9;
            for (w_idx, &word) in blk.0.iter().enumerate() {
                let mut w = word;
                if w == 0 {
                    continue;
                }
                let w_base = b_base | (w_idx << 6);
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    f(w_base | tz);
                    w &= w - 1;
                }
            }
        }
    }

    /// Find first set column index, if any.
    fn first_set_col(&self) -> Option<usize> {
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let b_base = b_idx << 9;
            for (w_idx, &word) in blk.0.iter().enumerate() {
                if word != 0 {
                    return Some(b_base | (w_idx << 6) | (word.trailing_zeros() as usize));
                }
            }
        }
        None
    }

    /// Count number of set bits in this row.
    fn popcount(&self) -> usize {
        let mut c = 0usize;
        for blk in &self.blocks {
            for &w in &blk.0 {
                c += w.count_ones() as usize;
            }
        }
        c
    }
}

/// Bit-packed GF(2) matrix for one connected component of XOR equations.
pub(crate) struct XorMatrix {
    pub(crate) col_to_var: Vec<u32>,
    pub(crate) rows: Vec<XorRow>,
}

impl XorMatrix {
    /// Build a matrix from a component's equations, run initial RREF using AVX-512 `VPXORQ`,
    /// and return `(matrix, level0_units, ok)`.
    /// If `ok == false`, the component is immediately UNSAT (`0 = 1`) at level 0.
    fn build_and_rref(eqs: &[XorEq], values: &[i8]) -> (Self, Vec<u32>, bool) {
        // Collect unique unassigned variables in this component.
        let mut vars: Vec<u32> = Vec::new();
        for eq in eqs {
            for &v in &eq.vars {
                if values[(v as usize) << 1] == 0 {
                    vars.push(v);
                }
            }
        }
        vars.sort_unstable();
        vars.dedup();

        let n_cols = vars.len();
        let n_blocks = (n_cols + 511) / 512;
        let mut rows: Vec<XorRow> = Vec::with_capacity(eqs.len());

        for eq in eqs {
            let mut row = XorRow {
                blocks: vec![AlignedBlock512::default(); n_blocks.max(1)],
                rhs: eq.rhs,
                watch0: u32::MAX,
                watch1: u32::MAX,
                active: true,
            };
            for &v in &eq.vars {
                let val = values[(v as usize) << 1];
                if val > 0 {
                    row.rhs = !row.rhs;
                } else if val == 0 {
                    let col = vars.binary_search(&v).unwrap();
                    row.toggle_bit(col);
                }
            }
            rows.push(row);
        }

        // Full Gauss-Jordan RREF over GF(2).
        let n_rows = rows.len();
        let mut piv_row = 0usize;
        let mut piv_cols: Vec<usize> = Vec::with_capacity(n_rows);

        for col in 0..n_cols {
            if piv_row >= n_rows {
                break;
            }
            // Find a row >= piv_row with bit `col` set.
            let mut found = None;
            for r in piv_row..n_rows {
                if rows[r].get_bit(col) {
                    found = Some(r);
                    break;
                }
            }
            let Some(fr) = found else {
                continue;
            };
            if fr != piv_row {
                rows.swap(fr, piv_row);
            }

            // Eliminate `col` from ALL other rows (both above and below) using AVX-512 VPXORQ.
            let (before, rest) = rows.split_at_mut(piv_row);
            let (pivot_slice, after) = rest.split_at_mut(1);
            let piv = &pivot_slice[0];

            for r in before.iter_mut() {
                if r.get_bit(col) {
                    xor_rows(&mut r.blocks, &piv.blocks);
                    r.rhs ^= piv.rhs;
                }
            }
            for r in after.iter_mut() {
                if r.get_bit(col) {
                    xor_rows(&mut r.blocks, &piv.blocks);
                    r.rhs ^= piv.rhs;
                }
            }

            piv_cols.push(col);
            piv_row += 1;
        }

        // Inspect resulting rows for 0=1 contradictions, 1-var units, and active watched rows.
        let mut units: Vec<u32> = Vec::new();
        let mut active_rows: Vec<XorRow> = Vec::with_capacity(piv_row);

        for (r_idx, mut row) in rows.into_iter().enumerate() {
            let pop = row.popcount();
            if pop == 0 {
                if row.rhs {
                    return (
                        Self {
                            col_to_var: vars,
                            rows: Vec::new(),
                        },
                        Vec::new(),
                        false,
                    );
                }
                continue; // 0 = 0 redundant row
            }
            if pop == 1 {
                let col = row.first_set_col().unwrap();
                let v = vars[col];
                let lit = if row.rhs { v << 1 } else { (v << 1) | 1 };
                units.push(lit);
                continue;
            }
            // Active row with >= 2 variables: `watch0` is the unique RREF pivot.
            let pcol = piv_cols[r_idx];
            debug_assert!(row.get_bit(pcol));
            let mut w1 = u32::MAX;
            row.for_each_col(|c| {
                if c != pcol && w1 == u32::MAX {
                    w1 = c as u32;
                }
            });
            debug_assert_ne!(w1, u32::MAX);
            row.watch0 = pcol as u32;
            row.watch1 = w1;
            row.active = true;
            active_rows.push(row);
        }

        (
            Self {
                col_to_var: vars,
                rows: active_rows,
            },
            units,
            true,
        )
    }

    /// Find local column index for global variable `var`.
    #[inline]
    pub(crate) fn var_to_col(&self, var: u32) -> Option<usize> {
        self.col_to_var.binary_search(&var).ok()
    }
}

/// Standalone general-purpose DIMACS XOR extractor (works on any slice of clauses of packed `Lit` codes).
/// Detects complete `k = 3` (4 clauses) and `k = 4` (8 clauses) parity encodings with arbitrary
/// literal polarities and clause ordering.
/// Returns `(extracted_xors, contradiction_detected)`.
pub fn extract_xors_from_clauses<'a, I>(clauses: I) -> (Vec<XorEq>, bool)
where
    I: IntoIterator<Item = &'a [u32]>,
{
    let mut c3: Vec<([u32; 3], u8)> = Vec::new();
    let mut c4: Vec<([u32; 4], u8)> = Vec::new();

    for cl in clauses {
        match cl.len() {
            3 => {
                let mut pairs = [
                    (cl[0] >> 1, (cl[0] & 1) as u8),
                    (cl[1] >> 1, (cl[1] & 1) as u8),
                    (cl[2] >> 1, (cl[2] & 1) as u8),
                ];
                // 3-element sorting network.
                if pairs[0].0 > pairs[1].0 {
                    pairs.swap(0, 1);
                }
                if pairs[1].0 > pairs[2].0 {
                    pairs.swap(1, 2);
                }
                if pairs[0].0 > pairs[1].0 {
                    pairs.swap(0, 1);
                }
                if pairs[0].0 == pairs[1].0 || pairs[1].0 == pairs[2].0 {
                    continue;
                }
                let mask = pairs[0].1 | (pairs[1].1 << 1) | (pairs[2].1 << 2);
                c3.push(([pairs[0].0, pairs[1].0, pairs[2].0], mask));
            }
            4 => {
                let mut pairs = [
                    (cl[0] >> 1, (cl[0] & 1) as u8),
                    (cl[1] >> 1, (cl[1] & 1) as u8),
                    (cl[2] >> 1, (cl[2] & 1) as u8),
                    (cl[3] >> 1, (cl[3] & 1) as u8),
                ];
                pairs.sort_unstable_by_key(|p| p.0);
                if pairs[0].0 == pairs[1].0
                    || pairs[1].0 == pairs[2].0
                    || pairs[2].0 == pairs[3].0
                {
                    continue;
                }
                let mask =
                    pairs[0].1 | (pairs[1].1 << 1) | (pairs[2].1 << 2) | (pairs[3].1 << 3);
                c4.push(([pairs[0].0, pairs[1].0, pairs[2].0, pairs[3].0], mask));
            }
            _ => {}
        }
    }

    let mut out = Vec::new();

    // Group 3-clauses.
    c3.sort_unstable_by_key(|&(k, _)| k);
    let mut i = 0;
    while i < c3.len() {
        let key = c3[i].0;
        let mut even_bits = 0u8;
        let mut odd_bits = 0u8;
        while i < c3.len() && c3[i].0 == key {
            let m = c3[i].1;
            if (m.count_ones() & 1) == 0 {
                even_bits |= 1u8 << m;
            } else {
                odd_bits |= 1u8 << m;
            }
            i += 1;
        }
        let has_even = even_bits.count_ones() == 4;
        let has_odd = odd_bits.count_ones() == 4;
        if has_even && has_odd {
            return (out, true);
        }
        if has_even {
            out.push(XorEq {
                vars: key.to_vec(),
                rhs: true,
            });
        } else if has_odd {
            out.push(XorEq {
                vars: key.to_vec(),
                rhs: false,
            });
        }
    }

    // Group 4-clauses.
    c4.sort_unstable_by_key(|&(k, _)| k);
    let mut i = 0;
    while i < c4.len() {
        let key = c4[i].0;
        let mut even_bits = 0u16;
        let mut odd_bits = 0u16;
        while i < c4.len() && c4[i].0 == key {
            let m = c4[i].1;
            if (m.count_ones() & 1) == 0 {
                even_bits |= 1u16 << m;
            } else {
                odd_bits |= 1u16 << m;
            }
            i += 1;
        }
        let has_even = even_bits.count_ones() == 8;
        let has_odd = odd_bits.count_ones() == 8;
        if has_even && has_odd {
            return (out, true);
        }
        if has_even {
            out.push(XorEq {
                vars: key.to_vec(),
                rhs: true,
            });
        } else if has_odd {
            out.push(XorEq {
                vars: key.to_vec(),
                rhs: false,
            });
        }
    }

    (out, false)
}

/// Partition XOR equations into connected components via union-find on shared variables.
fn partition_components(eqs: &[XorEq], n_vars: usize) -> Vec<Vec<XorEq>> {
    if eqs.is_empty() {
        return Vec::new();
    }
    let mut parent: Vec<u32> = (0..n_vars as u32).collect();

    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }

    for eq in eqs {
        if eq.vars.len() < 2 {
            continue;
        }
        let r0 = find(&mut parent, eq.vars[0]);
        for &v in &eq.vars[1..] {
            let rv = find(&mut parent, v);
            if rv != r0 {
                parent[rv as usize] = r0;
            }
        }
    }

    let mut comp_id: Vec<i32> = vec![-1; n_vars];
    let mut comps: Vec<Vec<XorEq>> = Vec::new();

    for eq in eqs {
        if eq.vars.is_empty() {
            continue;
        }
        let r = find(&mut parent, eq.vars[0]) as usize;
        if comp_id[r] < 0 {
            comp_id[r] = comps.len() as i32;
            comps.push(Vec::new());
        }
        comps[comp_id[r] as usize].push(eq.clone());
    }

    comps
}

impl Solver {
    /// Extract XOR gates from irredundant clauses (plus explicit `add_xor` equations),
    /// partition into connected components, run initial AVX-512 RREF, and attach watches.
    pub(crate) fn init_xor_engine(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if self.xor_initialized || !self.cfg.enable_xor || !self.ok {
            return;
        }
        self.xor_initialized = true;

        if self.propagate().is_some() {
            self.ok = false;
            return;
        }

        // 1. Extract 3-var and 4-var XOR gates from active irredundant clauses.
        let (mut eqs, contra) = {
            let arena = &self.arena;
            let iter = self.clause_refs.iter().filter_map(|&cref| {
                let base = cref as usize;
                let meta = arena[base + 1];
                let len = arena[base] as usize;
                if meta_is_deleted(meta) || meta_is_learnt(meta) || (len != 3 && len != 4) {
                    return None;
                }
                let start = base + CLAUSE_HDR_WORDS;
                Some(&arena[start..start + len])
            });
            extract_xors_from_clauses(iter)
        };
        if contra {
            self.ok = false;
            return;
        }

        // 2. Append explicit `add_xor` equations.
        for eq in &self.explicit_xors {
            let mut vars = Vec::with_capacity(eq.vars.len());
            let mut rhs = eq.rhs;
            for &v in &eq.vars {
                let r = self.resolve_rep(v << 1);
                if (r & 1) != 0 {
                    rhs = !rhs;
                }
                vars.push(r >> 1);
            }
            // Cancel duplicates mod 2.
            vars.sort_unstable();
            let mut reduced = Vec::with_capacity(vars.len());
            let mut i = 0;
            while i < vars.len() {
                if i + 1 < vars.len() && vars[i] == vars[i + 1] {
                    i += 2;
                } else {
                    reduced.push(vars[i]);
                    i += 1;
                }
            }
            if reduced.is_empty() {
                if rhs {
                    self.ok = false;
                    return;
                }
                continue;
            }
            eqs.push(XorEq { vars: reduced, rhs });
        }

        if eqs.is_empty() {
            return;
        }

        self.xor_extracted_eqs += eqs.len() as u64;

        // 3. Partition into connected components.
        let comps = partition_components(&eqs, self.n_vars);

        // 4. Build RREF matrices for non-trivial components (`>= 2` equations, or single eq len >= 5).
        let mut all_units: Vec<u32> = Vec::new();
        for comp in comps {
            if comp.len() < 2 && comp[0].vars.len() < 5 {
                continue;
            }
            if self.xor_matrices.len() >= 16383 {
                break;
            }
            self.xor_components += 1;
            let (mat, units, ok) = XorMatrix::build_and_rref(&comp, &self.values);
            if !ok {
                self.ok = false;
                return;
            }
            all_units.extend_from_slice(&units);
            if mat.rows.is_empty() || mat.rows.len() > 65535 {
                continue;
            }

            let mat_id = self.xor_matrices.len() as u16;
            for (r_idx, row) in mat.rows.iter().enumerate() {
                if !row.active {
                    continue;
                }
                let row_id = r_idx as u16;
                let v0 = mat.col_to_var[row.watch0 as usize] as usize;
                let v1 = mat.col_to_var[row.watch1 as usize] as usize;
                self.xor_watches[v0].push(XorWatch { mat_id, row_id });
                self.xor_watches[v1].push(XorWatch { mat_id, row_id });
            }
            for &v in &mat.col_to_var {
                self.in_xor[v as usize] = true;
            }
            self.xor_matrices.push(mat);
        }

        if !self.xor_matrices.is_empty() {
            self.has_xor_matrices = true;
            self.qhead_xor = self.trail.len();
        }

        // Enqueue any level-0 units discovered by RREF.
        for u in all_units {
            match self.eval(u) {
                -1 => {
                    self.ok = false;
                    return;
                }
                0 => {
                    self.xor_props += 1;
                    self.enqueue(u, Reason::DECISION);
                    if self.propagate().is_some() {
                        self.ok = false;
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    /// Propagate a single newly-assigned literal `p` through `xor_watches[p >> 1]`.
    /// Called from `propagate_inner` when `self.has_xor_matrices` is true.
    pub(crate) fn propagate_xor_var(&mut self, var: u32) -> Option<Conflict> {
        let vi = var as usize;
        if self.xor_watches[vi].is_empty() {
            return None;
        }

        let mut ws = std::mem::take(&mut self.xor_watches[vi]);
        let mut i = 0usize;
        let mut j = 0usize;
        let mut confl: Option<Conflict> = None;

        while i < ws.len() {
            let w = ws[i];
            i += 1;

            let mat_id = w.mat_id as usize;
            let row_id = w.row_id as usize;

            let (col, is_w0, is_w1) = {
                let mat = &self.xor_matrices[mat_id];
                let row = &mat.rows[row_id];
                if !row.active {
                    continue;
                }
                let Some(c) = mat.var_to_col(var) else {
                    continue;
                };
                let cu = c as u32;
                (c, row.watch0 == cu, row.watch1 == cu)
            };

            if !is_w0 && !is_w1 {
                // Stale watch (watch moved during an earlier pivot) -> drop it.
                continue;
            }

            if is_w1 {
                // Non-pivot watched variable became assigned.
                let mut new_w1: Option<usize> = None;
                {
                    let mat = &self.xor_matrices[mat_id];
                    let row = &mat.rows[row_id];
                    let w0 = row.watch0 as usize;
                    let col_to_var = &mat.col_to_var;
                    let values = &self.values;
                    row.for_each_col(|c| {
                        if new_w1.is_none() && c != w0 {
                            let gv = col_to_var[c] as usize;
                            if values[gv << 1] == 0 {
                                new_w1 = Some(c);
                            }
                        }
                    });
                }

                if let Some(nw1) = new_w1 {
                    let nw1_var = {
                        let mat = &mut self.xor_matrices[mat_id];
                        mat.rows[row_id].watch1 = nw1 as u32;
                        mat.col_to_var[nw1] as usize
                    };
                    self.xor_watches[nw1_var].push(w);
                    continue; // watch moved off `var`
                }

                // Keep watch on `var`; check propagation / conflict on `watch0`.
                ws[j] = w;
                j += 1;

                if let Some(cfl) = self.eval_xor_row_unit_or_confl(mat_id, row_id, None) {
                    confl = Some(cfl);
                    break;
                }
            } else {
                // `is_w0`: Pivot variable became assigned!
                let mut unass_first: Option<usize> = None;
                let mut unass_second: Option<usize> = None;
                {
                    let mat = &self.xor_matrices[mat_id];
                    let row = &mat.rows[row_id];
                    let col_to_var = &mat.col_to_var;
                    let values = &self.values;
                    row.for_each_col(|c| {
                        if unass_second.is_none() {
                            let gv = col_to_var[c] as usize;
                            if values[gv << 1] == 0 {
                                if unass_first.is_none() {
                                    unass_first = Some(c);
                                } else {
                                    unass_second = Some(c);
                                }
                            }
                        }
                    });
                }

                match (unass_first, unass_second) {
                    (None, _) => {
                        // All variables assigned: check parity for conflict.
                        ws[j] = w;
                        j += 1;
                        if let Some(cfl) = self.eval_xor_row_all_assigned(mat_id, row_id) {
                            confl = Some(cfl);
                            break;
                        }
                    }
                    (Some(only_col), None) => {
                        // Exactly 1 unassigned variable (`only_col`): propagate without pivoting!
                        ws[j] = w;
                        j += 1;
                        if let Some(cfl) =
                            self.eval_xor_row_unit_or_confl(mat_id, row_id, Some(only_col))
                        {
                            confl = Some(cfl);
                            break;
                        }
                    }
                    (Some(new_piv), Some(new_w1)) => {
                        // Pivot in-place on `new_piv` using AVX-512 VPXORQ!
                        let _ = col;
                        let mut extra_watches: Vec<(usize, XorWatch)> = Vec::new();
                        let mut check_rows: Vec<usize> = Vec::new();

                        {
                            let mat = &mut self.xor_matrices[mat_id];
                            let n_rows = mat.rows.len();
                            let col_to_var = &mat.col_to_var;
                            let values = &self.values;

                            // Update pivot row's watches.
                            mat.rows[row_id].watch0 = new_piv as u32;
                            let piv_var = col_to_var[new_piv] as usize;
                            extra_watches.push((piv_var, w));

                            let old_w1 = mat.rows[row_id].watch1;
                            if old_w1 == u32::MAX
                                || old_w1 == new_piv as u32
                                || values[(col_to_var[old_w1 as usize] as usize) << 1] != 0
                            {
                                mat.rows[row_id].watch1 = new_w1 as u32;
                                let w1_var = col_to_var[new_w1] as usize;
                                extra_watches.push((w1_var, w));
                            }

                            // Eliminate `new_piv` from all other active rows.
                            let (before, rest) = mat.rows.split_at_mut(row_id);
                            let (piv_slice, after) = rest.split_at_mut(1);
                            let piv_row = &piv_slice[0];

                            for (r_idx, r) in before.iter_mut().enumerate() {
                                if r.active && r.get_bit(new_piv) {
                                    xor_rows(&mut r.blocks, &piv_row.blocks);
                                    r.rhs ^= piv_row.rhs;
                                    if r.watch1 == u32::MAX || !r.get_bit(r.watch1 as usize) {
                                        let rw0 = r.watch0 as usize;
                                        let mut rep = None;
                                        r.for_each_col(|c| {
                                            if rep.is_none() && c != rw0 {
                                                let gv = col_to_var[c] as usize;
                                                if values[gv << 1] == 0 {
                                                    rep = Some(c);
                                                }
                                            }
                                        });
                                        if let Some(rc) = rep {
                                            r.watch1 = rc as u32;
                                            extra_watches.push((
                                                col_to_var[rc] as usize,
                                                XorWatch {
                                                    mat_id: mat_id as u16,
                                                    row_id: r_idx as u16,
                                                },
                                            ));
                                        } else {
                                            // No unassigned non-pivot left in `r`: check for propagation/conflict!
                                            // Pick any other set col as watch1 so watch1 stays valid if backtracked.
                                            let mut any_other = None;
                                            r.for_each_col(|c| {
                                                if any_other.is_none() && c != rw0 {
                                                    any_other = Some(c);
                                                }
                                            });
                                            if let Some(ac) = any_other {
                                                r.watch1 = ac as u32;
                                                extra_watches.push((
                                                    col_to_var[ac] as usize,
                                                    XorWatch {
                                                        mat_id: mat_id as u16,
                                                        row_id: r_idx as u16,
                                                    },
                                                ));
                                            } else {
                                                r.watch1 = u32::MAX;
                                            }
                                            check_rows.push(r_idx);
                                        }
                                    }
                                }
                            }

                            for (off, r) in after.iter_mut().enumerate() {
                                let r_idx = row_id + 1 + off;
                                debug_assert!(r_idx < n_rows);
                                if r.active && r.get_bit(new_piv) {
                                    xor_rows(&mut r.blocks, &piv_row.blocks);
                                    r.rhs ^= piv_row.rhs;
                                    if r.watch1 == u32::MAX || !r.get_bit(r.watch1 as usize) {
                                        let rw0 = r.watch0 as usize;
                                        let mut rep = None;
                                        r.for_each_col(|c| {
                                            if rep.is_none() && c != rw0 {
                                                let gv = col_to_var[c] as usize;
                                                if values[gv << 1] == 0 {
                                                    rep = Some(c);
                                                }
                                            }
                                        });
                                        if let Some(rc) = rep {
                                            r.watch1 = rc as u32;
                                            extra_watches.push((
                                                col_to_var[rc] as usize,
                                                XorWatch {
                                                    mat_id: mat_id as u16,
                                                    row_id: r_idx as u16,
                                                },
                                            ));
                                        } else {
                                            let mut any_other = None;
                                            r.for_each_col(|c| {
                                                if any_other.is_none() && c != rw0 {
                                                    any_other = Some(c);
                                                }
                                            });
                                            if let Some(ac) = any_other {
                                                r.watch1 = ac as u32;
                                                extra_watches.push((
                                                    col_to_var[ac] as usize,
                                                    XorWatch {
                                                        mat_id: mat_id as u16,
                                                        row_id: r_idx as u16,
                                                    },
                                                ));
                                            } else {
                                                r.watch1 = u32::MAX;
                                            }
                                            check_rows.push(r_idx);
                                        }
                                    }
                                }
                            }
                        }

                        for (gv, xw) in extra_watches {
                            if gv == vi {
                                ws.push(xw);
                            } else {
                                self.xor_watches[gv].push(xw);
                            }
                        }

                        for r_idx in check_rows {
                            if let Some(cfl) = self.eval_xor_row_unit_or_confl(mat_id, r_idx, None)
                            {
                                confl = Some(cfl);
                                break;
                            }
                        }
                        if confl.is_some() {
                            break;
                        }
                    }
                }
            }
        }

        while i < ws.len() {
            ws[j] = ws[i];
            j += 1;
            i += 1;
        }
        ws.truncate(j);
        self.xor_watches[vi] = ws;
        confl
    }

    /// Evaluate a row where all columns except `target_col` (default `row.watch0`) are assigned.
    /// Propagates `target_col` if unassigned, or returns `Some(Conflict::Xor)` if falsified.
    fn eval_xor_row_unit_or_confl(
        &mut self,
        mat_id: usize,
        row_id: usize,
        override_target: Option<usize>,
    ) -> Option<Conflict> {
        let (target_var, rhs, par) = {
            let mat = &self.xor_matrices[mat_id];
            let row = &mat.rows[row_id];
            let target_col = override_target.unwrap_or(row.watch0 as usize);
            let mut par = false;
            row.for_each_col(|c| {
                if c != target_col {
                    let gv = mat.col_to_var[c] as usize;
                    if self.values[gv << 1] > 0 {
                        par = !par;
                    }
                }
            });
            (mat.col_to_var[target_col], row.rhs, par)
        };

        let needed_true = par ^ rhs;
        let tv = target_var as usize;
        let cur_val = self.values[tv << 1];
        if cur_val == 0 {
            let lit = if needed_true {
                target_var << 1
            } else {
                (target_var << 1) | 1
            };
            self.xor_props += 1;
            self.enqueue(lit, Reason::xor(mat_id as u16, row_id as u16));
            None
        } else {
            let is_true = cur_val > 0;
            if is_true != needed_true {
                self.xor_conflicts += 1;
                Some(Conflict::Xor(mat_id as u16, row_id as u16))
            } else {
                None
            }
        }
    }

    /// Evaluate a row where ALL columns are assigned; returns `Some(Conflict::Xor)` on parity mismatch.
    fn eval_xor_row_all_assigned(&mut self, mat_id: usize, row_id: usize) -> Option<Conflict> {
        let (rhs, par) = {
            let mat = &self.xor_matrices[mat_id];
            let row = &mat.rows[row_id];
            let mut par = false;
            row.for_each_col(|c| {
                let gv = mat.col_to_var[c] as usize;
                if self.values[gv << 1] > 0 {
                    par = !par;
                }
            });
            (row.rhs, par)
        };
        if par != rhs {
            self.xor_conflicts += 1;
            Some(Conflict::Xor(mat_id as u16, row_id as u16))
        } else {
            None
        }
    }

    /// Materialize the falsified literals of an XOR reason/conflict row into `out`.
    /// If `skip_var` is `Some(v)`, omits variable `v` (used for `Reason::Xor` propagation).
    pub(crate) fn materialize_xor_reason(
        &self,
        mat_id: u16,
        row_id: u16,
        skip_var: Option<u32>,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let mat = &self.xor_matrices[mat_id as usize];
        let row = &mat.rows[row_id as usize];
        row.for_each_col(|c| {
            let v = mat.col_to_var[c];
            if skip_var == Some(v) {
                return;
            }
            let val = self.values[(v as usize) << 1];
            debug_assert!(val != 0, "XOR reason variable {v} is unassigned!");
            // Falsified literal: `~v` if `v` is currently true, `+v` if `v` is currently false.
            let lit = if val > 0 { (v << 1) | 1 } else { v << 1 };
            out.push(lit);
        });
    }
}
