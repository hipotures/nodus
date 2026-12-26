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
    /// Precomputed local column index of the watched variable inside `mat`.
    pub(crate) col: u32,
}

/// Compact per-row metadata stored separately from bit-vector storage for cache locality.
#[derive(Clone, Copy, Debug)]
pub(crate) struct XorRowMeta {
    pub(crate) rhs: bool,
    /// Local column index of the unique RREF pivot.
    pub(crate) watch0: u32,
    /// Local column index of the second watched variable (`u32::MAX` if none).
    pub(crate) watch1: u32,
    pub(crate) active: bool,
}

/// Flat contiguous bit-packed GF(2) matrix for one connected component of XOR equations.
///
/// Uses an inline single-`u64` row representation whenever `col_to_var.len() <= 64`
/// (zero per-row heap indirection, single-cycle `^=` and `trailing_zeros`), and a flat
/// contiguous `AlignedBlock512` slab with AVX-512 `VPXORQ` for wider components.
pub(crate) struct XorMatrix {
    pub(crate) col_to_var: Vec<u32>,
    pub(crate) meta: Vec<XorRowMeta>,
    /// Row-major `u64` words used when `stride == 0` (`col_to_var.len() <= 64`).
    pub(crate) rows_u64: Vec<u64>,
    /// Bitmask of currently unassigned columns (`stride == 0`), synced via `xor_sync_trail`.
    pub(crate) unass_u64: u64,
    /// Bitmask of currently true-assigned columns (`stride == 0`), synced via `xor_sync_trail`.
    pub(crate) true_u64: u64,
    /// Flat row-major 512-bit blocks used when `stride > 0` (`col_to_var.len() > 64`).
    pub(crate) blocks: Vec<AlignedBlock512>,
    /// Blocks per row (`0` means fast inline `u64` storage in `rows_u64`).
    pub(crate) stride: usize,
    /// Inline satisfied-row bitmask used when `meta.len() <= 64` (CMS `satisfied_xors` cache).
    pub(crate) sat_rows_u64: u64,
    /// Byte-per-row satisfied cache used only when `meta.len() > 64`.
    pub(crate) sat_rows: Vec<u8>,
    /// Fast guard: `true` if any row is currently marked satisfied.
    pub(crate) any_sat: bool,
}

impl XorMatrix {
    #[inline]
    pub(crate) fn is_row_satisfied(&self, r: usize) -> bool {
        if !self.any_sat {
            return false;
        }
        if self.sat_rows.is_empty() {
            (self.sat_rows_u64 & (1u64 << r)) != 0
        } else {
            unsafe { *self.sat_rows.get_unchecked(r) != 0 }
        }
    }

    #[inline]
    pub(crate) fn set_row_satisfied(&mut self, r: usize) {
        self.any_sat = true;
        if self.sat_rows.is_empty() {
            self.sat_rows_u64 |= 1u64 << r;
        } else {
            unsafe { *self.sat_rows.get_unchecked_mut(r) = 1 };
        }
    }

    #[inline]
    pub(crate) fn clear_all_satisfied(&mut self) {
        if !self.any_sat {
            return;
        }
        if self.sat_rows.is_empty() {
            self.sat_rows_u64 = 0;
        } else {
            self.sat_rows.fill(0);
        }
        self.any_sat = false;
    }

    /// Iterate over all set local column indices in row `r`.
    #[inline]
    pub(crate) fn for_each_row_col<F: FnMut(usize)>(&self, r: usize, mut f: F) {
        if self.stride == 0 {
            let mut w = unsafe { *self.rows_u64.get_unchecked(r) };
            while w != 0 {
                f(w.trailing_zeros() as usize);
                w &= w - 1;
            }
        } else {
            let base = r * self.stride;
            for b_idx in 0..self.stride {
                let b_base = b_idx << 9;
                let blk = unsafe { self.blocks.get_unchecked(base + b_idx) };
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
    }

    /// Build a matrix from a component's equations, run initial RREF (single-`u64` fast path
    /// or AVX-512 `VPXORQ`), and return `(matrix, level0_units, ok)`.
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
        let n_rows = eqs.len();
        let compact = n_cols <= 64;
        let stride = if compact { 0 } else { (n_cols + 511) / 512 };

        let mut rows_u64 = if compact { vec![0u64; n_rows] } else { Vec::new() };
        let mut blocks = if compact {
            Vec::new()
        } else {
            vec![AlignedBlock512::default(); n_rows * stride]
        };
        let mut rhs_vec = vec![false; n_rows];

        for (r, eq) in eqs.iter().enumerate() {
            let mut rhs = eq.rhs;
            for &v in &eq.vars {
                let val = values[(v as usize) << 1];
                if val > 0 {
                    rhs = !rhs;
                } else if val == 0 {
                    let col = vars.binary_search(&v).unwrap();
                    if compact {
                        rows_u64[r] ^= 1u64 << col;
                    } else {
                        let blk = col >> 9;
                        let word = (col >> 6) & 7;
                        let bit = col & 63;
                        blocks[r * stride + blk].0[word] ^= 1u64 << bit;
                    }
                }
            }
            rhs_vec[r] = rhs;
        }

        // Full Gauss-Jordan RREF over GF(2).
        let mut piv_row = 0usize;
        let mut piv_cols: Vec<usize> = Vec::with_capacity(n_rows);

        if compact {
            for col in 0..n_cols {
                if piv_row >= n_rows {
                    break;
                }
                let mask = 1u64 << col;
                let mut found = None;
                for r in piv_row..n_rows {
                    if (rows_u64[r] & mask) != 0 {
                        found = Some(r);
                        break;
                    }
                }
                let Some(fr) = found else { continue };
                if fr != piv_row {
                    rows_u64.swap(fr, piv_row);
                    rhs_vec.swap(fr, piv_row);
                }
                let pw = rows_u64[piv_row];
                let pr = rhs_vec[piv_row];
                for r in 0..n_rows {
                    if r != piv_row && (rows_u64[r] & mask) != 0 {
                        rows_u64[r] ^= pw;
                        rhs_vec[r] ^= pr;
                    }
                }
                piv_cols.push(col);
                piv_row += 1;
            }
        } else {
            for col in 0..n_cols {
                if piv_row >= n_rows {
                    break;
                }
                let blk = col >> 9;
                let word = (col >> 6) & 7;
                let bit = col & 63;
                let mask = 1u64 << bit;
                let mut found = None;
                for r in piv_row..n_rows {
                    if (blocks[r * stride + blk].0[word] & mask) != 0 {
                        found = Some(r);
                        break;
                    }
                }
                let Some(fr) = found else { continue };
                if fr != piv_row {
                    for s in 0..stride {
                        blocks.swap(fr * stride + s, piv_row * stride + s);
                    }
                    rhs_vec.swap(fr, piv_row);
                }
                let pr = rhs_vec[piv_row];
                let p_off = piv_row * stride;
                let (before, rest) = blocks.split_at_mut(p_off);
                let (piv_slice, after) = rest.split_at_mut(stride);
                for r in 0..piv_row {
                    let r_off = r * stride;
                    if (before[r_off + blk].0[word] & mask) != 0 {
                        xor_rows(&mut before[r_off..r_off + stride], piv_slice);
                        rhs_vec[r] ^= pr;
                    }
                }
                for off in 0..(n_rows - piv_row - 1) {
                    let r = piv_row + 1 + off;
                    let r_off = off * stride;
                    if (after[r_off + blk].0[word] & mask) != 0 {
                        xor_rows(&mut after[r_off..r_off + stride], piv_slice);
                        rhs_vec[r] ^= pr;
                    }
                }
                piv_cols.push(col);
                piv_row += 1;
            }
        }

        // Pack surviving active rows into compact contiguous slab.
        let mut units: Vec<u32> = Vec::new();
        let mut active_meta: Vec<XorRowMeta> = Vec::with_capacity(piv_row);
        let mut active_u64: Vec<u64> = if compact { Vec::with_capacity(piv_row) } else { Vec::new() };
        let mut active_blocks: Vec<AlignedBlock512> = if compact {
            Vec::new()
        } else {
            Vec::with_capacity(piv_row * stride)
        };

        for r_idx in 0..n_rows {
            let rhs = rhs_vec[r_idx];
            if compact {
                let w = rows_u64[r_idx];
                let pop = w.count_ones() as usize;
                if pop == 0 {
                    if rhs {
                        return (
                            Self { col_to_var: vars, meta: Vec::new(), rows_u64: Vec::new(), unass_u64: 0, true_u64: 0, blocks: Vec::new(), stride, sat_rows_u64: 0, sat_rows: Vec::new(), any_sat: false },
                            Vec::new(),
                            false,
                        );
                    }
                    continue;
                }
                if pop == 1 {
                    let col = w.trailing_zeros() as usize;
                    let v = vars[col];
                    units.push(if rhs { v << 1 } else { (v << 1) | 1 });
                    continue;
                }
                let pcol = piv_cols[r_idx];
                let rest = w & !(1u64 << pcol);
                let w1 = rest.trailing_zeros();
                debug_assert!(w1 < 64);
                active_u64.push(w);
                active_meta.push(XorRowMeta {
                    rhs,
                    watch0: pcol as u32,
                    watch1: w1,
                    active: true,
                });
            } else {
                let row_slice = &blocks[r_idx * stride..(r_idx + 1) * stride];
                let mut pop = 0usize;
                let mut first = usize::MAX;
                for (b_idx, blk) in row_slice.iter().enumerate() {
                    let b_base = b_idx << 9;
                    for (w_idx, &word) in blk.0.iter().enumerate() {
                        if word != 0 {
                            pop += word.count_ones() as usize;
                            if first == usize::MAX {
                                first = b_base | (w_idx << 6) | (word.trailing_zeros() as usize);
                            }
                        }
                    }
                }
                if pop == 0 {
                    if rhs {
                        return (
                            Self { col_to_var: vars, meta: Vec::new(), rows_u64: Vec::new(), unass_u64: 0, true_u64: 0, blocks: Vec::new(), stride, sat_rows_u64: 0, sat_rows: Vec::new(), any_sat: false },
                            Vec::new(),
                            false,
                        );
                    }
                    continue;
                }
                if pop == 1 {
                    let v = vars[first];
                    units.push(if rhs { v << 1 } else { (v << 1) | 1 });
                    continue;
                }
                let pcol = piv_cols[r_idx];
                let mut w1 = u32::MAX;
                'find_w1: for (b_idx, blk) in row_slice.iter().enumerate() {
                    let b_base = b_idx << 9;
                    for (w_idx, &word) in blk.0.iter().enumerate() {
                        let mut w = word;
                        let w_base = b_base | (w_idx << 6);
                        while w != 0 {
                            let c = w_base | (w.trailing_zeros() as usize);
                            if c != pcol {
                                w1 = c as u32;
                                break 'find_w1;
                            }
                            w &= w - 1;
                        }
                    }
                }
                debug_assert_ne!(w1, u32::MAX);
                active_blocks.extend_from_slice(row_slice);
                active_meta.push(XorRowMeta {
                    rhs,
                    watch0: pcol as u32,
                    watch1: w1,
                    active: true,
                });
            }
        }

        let mut unass_u64 = 0u64;
        let mut true_u64 = 0u64;
        if compact {
            for (c, &v) in vars.iter().enumerate() {
                let val = values[(v as usize) << 1];
                if val == 0 {
                    unass_u64 |= 1u64 << c;
                } else if val > 0 {
                    true_u64 |= 1u64 << c;
                }
            }
        }

        let sat_rows = if active_meta.len() > 64 {
            vec![0u8; active_meta.len()]
        } else {
            Vec::new()
        };

        (
            Self {
                col_to_var: vars,
                meta: active_meta,
                rows_u64: active_u64,
                unass_u64,
                true_u64,
                blocks: active_blocks,
                stride,
                sat_rows_u64: 0,
                sat_rows,
                any_sat: false,
            },
            units,
            true,
        )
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
        // Clear any prior matrices/watches/locations when rebuilding after incremental `add_xor`.
        if self.has_xor_matrices || !self.xor_matrices.is_empty() {
            self.clear_xor_engine();
        }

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

        // 2. Append explicit `add_xor` equations (skipping any referencing a BVE-eliminated var;
        //    `encode_xor_cnf` always emits backing CNF clauses so soundness is preserved).
        for eq in &self.explicit_xors {
            let mut vars = Vec::with_capacity(eq.vars.len());
            let mut rhs = eq.rhs;
            let mut has_elim = false;
            for &v in &eq.vars {
                let r = self.resolve_rep(v << 1);
                let rv = (r >> 1) as usize;
                if self.eliminated[rv] {
                    has_elim = true;
                    break;
                }
                if (r & 1) != 0 {
                    rhs = !rhs;
                }
                vars.push(r >> 1);
            }
            if has_elim {
                continue;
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
            if mat.meta.is_empty() || mat.meta.len() > 65535 {
                continue;
            }

            let mat_id = self.xor_matrices.len() as u16;
            for (r_idx, row) in mat.meta.iter().enumerate() {
                if !row.active {
                    continue;
                }
                let row_id = r_idx as u16;
                let v0 = mat.col_to_var[row.watch0 as usize] as usize;
                let v1 = mat.col_to_var[row.watch1 as usize] as usize;
                self.xor_watches[v0].push(XorWatch {
                    mat_id,
                    row_id,
                    col: row.watch0,
                });
                self.xor_watches[v1].push(XorWatch {
                    mat_id,
                    row_id,
                    col: row.watch1,
                });
            }
            if mat.stride == 0 {
                for (c, &v) in mat.col_to_var.iter().enumerate() {
                    self.xor_var_locs[v as usize].push((mat_id, c as u8));
                }
            } else {
                self.wide_xor_mats.push(mat_id);
            }
            for &v in &mat.col_to_var {
                self.in_xor[v as usize] = true;
            }
            self.xor_matrices.push(mat);
        }

        if !self.xor_matrices.is_empty() {
            self.has_xor_matrices = true;
            self.qhead_xor = self.trail.len();
            self.xor_sync_cursor = self.trail.len();
            self.xor_init_conflicts = self.conflicts;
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

    /// Clear all active XOR matrices, watches, compact bitmask indices, and level-0
    /// `Reason::Xor` trail pointers while preserving `explicit_xors`.
    pub(crate) fn clear_xor_engine(&mut self) {
        // Clear level-0 reasons so no trail entry retains a dangling `Reason::Xor`.
        for &lit in &self.trail {
            if self.vardata[(lit >> 1) as usize].reason.is_xor() {
                self.vardata[(lit >> 1) as usize].reason = Reason::DECISION;
            }
        }
        self.xor_matrices.clear();
        self.wide_xor_mats.clear();
        for ws in &mut self.xor_watches {
            ws.clear();
        }
        for locs in &mut self.xor_var_locs {
            locs.clear();
        }
        self.in_xor.fill(false);
        self.has_xor_matrices = false;
        self.xor_sync_cursor = 0;
    }

    /// Retire redundant extracted-clause XOR matrices at decision level 0 when dynamic
    /// Gauss-Jordan propagation yields low conflict return (`< 10%`), unlocking BVE/SCC/chrono.
    ///
    /// High-fanout multi-component systems (`>= 16` matrices) retire after `2,000` conflicts;
    /// smaller spurious extracted XOR sets retire after `4,000` conflicts.
    /// Never retires when explicit `add_xor` constraints are present (preserve caller XOR engine).
    pub(crate) fn maybe_retire_unproductive_xors(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if !self.has_xor_matrices || !self.explicit_xors.is_empty() {
            return;
        }
        let elapsed = self.conflicts.saturating_sub(self.xor_init_conflicts);
        let min_elapsed = if self.xor_matrices.len() >= 16 {
            2_000
        } else {
            4_000
        };
        if elapsed < min_elapsed {
            return;
        }
        // Keep dynamic Gauss-Jordan active if it contributes >= 10% of conflicts.
        if self.xor_conflicts.saturating_mul(10) >= elapsed {
            return;
        }
        self.clear_xor_engine();
    }

    /// Sync newly enqueued trail literals (`xor_sync_cursor..trail.len()`) into compact
    /// `XorMatrix::{unass_u64, true_u64}` masks so watch/parity checks run in 1-2 CPU cycles.
    #[inline]
    pub(crate) fn xor_sync_trail(&mut self) {
        let tlen = self.trail.len();
        let mut idx = self.xor_sync_cursor;
        while idx < tlen {
            let p = unsafe { *self.trail.get_unchecked(idx) };
            idx += 1;
            let v = (p >> 1) as usize;
            if !unsafe { *self.in_xor.get_unchecked(v) } {
                continue;
            }
            let is_true = (p & 1) == 0;
            for &(mat_id, col) in unsafe { self.xor_var_locs.get_unchecked(v) } {
                let mat = unsafe { self.xor_matrices.get_unchecked_mut(mat_id as usize) };
                let bit = 1u64 << col;
                mat.unass_u64 &= !bit;
                if is_true {
                    mat.true_u64 |= bit;
                } else {
                    mat.true_u64 &= !bit;
                }
            }
        }
        self.xor_sync_cursor = tlen;
    }

    /// Restore compact `XorMatrix::{unass_u64, true_u64}` masks for trail entries removed at `limit`.
    #[inline]
    pub(crate) fn xor_unassign_from(&mut self, limit: usize) {
        if self.xor_sync_cursor <= limit {
            return;
        }
        for i in limit..self.xor_sync_cursor {
            let p = unsafe { *self.trail.get_unchecked(i) };
            let v = (p >> 1) as usize;
            if !unsafe { *self.in_xor.get_unchecked(v) } {
                continue;
            }
            for &(mat_id, col) in unsafe { self.xor_var_locs.get_unchecked(v) } {
                let mat = unsafe { self.xor_matrices.get_unchecked_mut(mat_id as usize) };
                let bit = 1u64 << col;
                mat.unass_u64 |= bit;
                mat.true_u64 &= !bit;
                mat.clear_all_satisfied();
            }
        }
        // Wide matrices (`stride > 0`) are not indexed in `xor_var_locs`; clear their row cache directly.
        if !self.wide_xor_mats.is_empty() {
            for &mid in &self.wide_xor_mats {
                unsafe {
                    self.xor_matrices
                        .get_unchecked_mut(mid as usize)
                        .clear_all_satisfied();
                }
            }
        }
        self.xor_sync_cursor = limit;
    }

    /// Propagate a single newly-assigned literal's variable through `xor_watches[var]`.
    /// Uses precomputed `XorWatch::col` (zero `binary_search`), 2-cycle `unass_u64`/`true_u64`
    /// bitmask checks for `<= 64`-col components, and reusable scratch buffers.
    pub(crate) fn propagate_xor_var(&mut self, var: u32) -> Option<Conflict> {
        let vi = var as usize;
        if self.xor_watches[vi].is_empty() {
            return None;
        }
        if self.xor_sync_cursor < self.trail.len() {
            self.xor_sync_trail();
        }

        let mut ws = std::mem::take(&mut self.xor_watches[vi]);
        let mut extra_watches = std::mem::take(&mut self.xor_extra_watches);
        let mut check_rows = std::mem::take(&mut self.xor_check_rows);
        let mut i = 0usize;
        let mut j = 0usize;
        let mut confl: Option<Conflict> = None;

        while i < ws.len() {
            let w = ws[i];
            i += 1;

            let mat_id = w.mat_id as usize;
            let row_id = w.row_id as usize;
            let cu = w.col;

            let (is_w0, is_w1) = {
                let mat = unsafe { self.xor_matrices.get_unchecked(mat_id) };
                let row = unsafe { mat.meta.get_unchecked(row_id) };
                if !row.active {
                    continue;
                }
                if mat.is_row_satisfied(row_id) {
                    ws[j] = w;
                    j += 1;
                    continue;
                }
                (row.watch0 == cu, row.watch1 == cu)
            };

            if !is_w0 && !is_w1 {
                continue;
            }

            if is_w1 {
                let mut new_w1: Option<usize> = None;
                {
                    let mat = unsafe { self.xor_matrices.get_unchecked(mat_id) };
                    let w0 = unsafe { mat.meta.get_unchecked(row_id) }.watch0 as usize;
                    if mat.stride == 0 {
                        let rw = unsafe { *mat.rows_u64.get_unchecked(row_id) };
                        let cand = rw & mat.unass_u64 & !(1u64 << w0);
                        if cand != 0 {
                            new_w1 = Some(cand.trailing_zeros() as usize);
                        }
                    } else {
                        let col_to_var = &mat.col_to_var;
                        let values = &self.values;
                        mat.for_each_row_col(row_id, |c| {
                            if new_w1.is_none() && c != w0 {
                                let gv = unsafe { *col_to_var.get_unchecked(c) } as usize;
                                if unsafe { *values.get_unchecked(gv << 1) } == 0 {
                                    new_w1 = Some(c);
                                }
                            }
                        });
                    }
                }

                if let Some(nw1) = new_w1 {
                    let nw1_var = {
                        let mat = unsafe { self.xor_matrices.get_unchecked_mut(mat_id) };
                        unsafe { mat.meta.get_unchecked_mut(row_id) }.watch1 = nw1 as u32;
                        (unsafe { *mat.col_to_var.get_unchecked(nw1) }) as usize
                    };
                    self.xor_watches[nw1_var].push(XorWatch {
                        mat_id: w.mat_id,
                        row_id: w.row_id,
                        col: nw1 as u32,
                    });
                    continue;
                }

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
                    let mat = unsafe { self.xor_matrices.get_unchecked(mat_id) };
                    if mat.stride == 0 {
                        let rw = unsafe { *mat.rows_u64.get_unchecked(row_id) };
                        let cand = rw & mat.unass_u64;
                        if cand != 0 {
                            let c0 = cand.trailing_zeros() as usize;
                            unass_first = Some(c0);
                            let rest = cand & (cand - 1);
                            if rest != 0 {
                                unass_second = Some(rest.trailing_zeros() as usize);
                            }
                        }
                    } else {
                        let col_to_var = &mat.col_to_var;
                        let values = &self.values;
                        mat.for_each_row_col(row_id, |c| {
                            if unass_second.is_none() {
                                let gv = unsafe { *col_to_var.get_unchecked(c) } as usize;
                                if unsafe { *values.get_unchecked(gv << 1) } == 0 {
                                    if unass_first.is_none() {
                                        unass_first = Some(c);
                                    } else {
                                        unass_second = Some(c);
                                    }
                                }
                            }
                        });
                    }
                }

                match (unass_first, unass_second) {
                    (None, _) => {
                        ws[j] = w;
                        j += 1;
                        if let Some(cfl) = self.eval_xor_row_all_assigned(mat_id, row_id) {
                            confl = Some(cfl);
                            break;
                        }
                    }
                    (Some(only_col), None) => {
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
                        extra_watches.clear();
                        check_rows.clear();

                        {
                            let mat = unsafe { self.xor_matrices.get_unchecked_mut(mat_id) };
                            let n_rows = mat.meta.len();
                            let col_to_var = &mat.col_to_var;
                            let values = &self.values;

                            mat.meta[row_id].watch0 = new_piv as u32;
                            let piv_var = col_to_var[new_piv] as usize;
                            extra_watches.push((
                                piv_var,
                                XorWatch {
                                    mat_id: w.mat_id,
                                    row_id: w.row_id,
                                    col: new_piv as u32,
                                },
                            ));

                            let old_w1 = mat.meta[row_id].watch1;
                            if old_w1 == u32::MAX
                                || old_w1 == new_piv as u32
                                || values[(col_to_var[old_w1 as usize] as usize) << 1] != 0
                            {
                                mat.meta[row_id].watch1 = new_w1 as u32;
                                let w1_var = col_to_var[new_w1] as usize;
                                extra_watches.push((
                                    w1_var,
                                    XorWatch {
                                        mat_id: w.mat_id,
                                        row_id: w.row_id,
                                        col: new_w1 as u32,
                                    },
                                ));
                            }

                            let piv_rhs = mat.meta[row_id].rhs;

                            if mat.stride == 0 {
                                let piv_word = mat.rows_u64[row_id];
                                let piv_mask = 1u64 << new_piv;
                                let unass = mat.unass_u64;
                                for r_idx in 0..n_rows {
                                    if r_idx == row_id || !mat.meta[r_idx].active {
                                        continue;
                                    }
                                    let mut rw = mat.rows_u64[r_idx];
                                    if (rw & piv_mask) == 0 {
                                        continue;
                                    }
                                    rw ^= piv_word;
                                    mat.rows_u64[r_idx] = rw;
                                    mat.meta[r_idx].rhs ^= piv_rhs;
                                    if mat.any_sat {
                                        if mat.sat_rows.is_empty() {
                                            mat.sat_rows_u64 &= !(1u64 << r_idx);
                                            mat.any_sat = mat.sat_rows_u64 != 0;
                                        } else {
                                            unsafe { *mat.sat_rows.get_unchecked_mut(r_idx) = 0 };
                                        }
                                    }

                                    let rw1 = mat.meta[r_idx].watch1;
                                    if rw1 == u32::MAX || (rw & (1u64 << rw1)) == 0 {
                                        let rw0 = mat.meta[r_idx].watch0 as usize;
                                        let other = rw & !(1u64 << rw0);
                                        let cand = other & unass;
                                        if cand != 0 {
                                            let rc = cand.trailing_zeros() as usize;
                                            mat.meta[r_idx].watch1 = rc as u32;
                                            extra_watches.push((
                                                col_to_var[rc] as usize,
                                                XorWatch {
                                                    mat_id: w.mat_id,
                                                    row_id: r_idx as u16,
                                                    col: rc as u32,
                                                },
                                            ));
                                        } else {
                                            if other != 0 {
                                                let ac = other.trailing_zeros() as usize;
                                                mat.meta[r_idx].watch1 = ac as u32;
                                                extra_watches.push((
                                                    col_to_var[ac] as usize,
                                                    XorWatch {
                                                        mat_id: w.mat_id,
                                                        row_id: r_idx as u16,
                                                        col: ac as u32,
                                                    },
                                                ));
                                            } else {
                                                mat.meta[r_idx].watch1 = u32::MAX;
                                            }
                                            check_rows.push(r_idx);
                                        }
                                    }
                                }
                            } else {
                                let stride = mat.stride;
                                let blk = new_piv >> 9;
                                let word = (new_piv >> 6) & 7;
                                let bit = new_piv & 63;
                                let piv_mask = 1u64 << bit;
                                let p_off = row_id * stride;
                                let (before, rest) = mat.blocks.split_at_mut(p_off);
                                let (piv_slice, after) = rest.split_at_mut(stride);

                                let mut update_wide_row = |r_idx: usize, row_blocks: &mut [AlignedBlock512]| {
                                    if !mat.meta[r_idx].active
                                        || (row_blocks[blk].0[word] & piv_mask) == 0
                                    {
                                        return;
                                    }
                                    xor_rows(row_blocks, piv_slice);
                                    mat.meta[r_idx].rhs ^= piv_rhs;
                                    if mat.any_sat {
                                        if mat.sat_rows.is_empty() {
                                            mat.sat_rows_u64 &= !(1u64 << r_idx);
                                            mat.any_sat = mat.sat_rows_u64 != 0;
                                        } else {
                                            unsafe { *mat.sat_rows.get_unchecked_mut(r_idx) = 0 };
                                        }
                                    }
                                    let rw1 = mat.meta[r_idx].watch1;
                                    let rw1_valid = rw1 != u32::MAX && {
                                        let c = rw1 as usize;
                                        ((row_blocks[c >> 9].0[(c >> 6) & 7] >> (c & 63)) & 1) != 0
                                    };
                                    if !rw1_valid {
                                        let rw0 = mat.meta[r_idx].watch0 as usize;
                                        let mut rep = None;
                                        let mut any_other = None;
                                        for (bi, b) in row_blocks.iter().enumerate() {
                                            let b_base = bi << 9;
                                            for (wi, &wd) in b.0.iter().enumerate() {
                                                let mut ww = wd;
                                                let w_base = b_base | (wi << 6);
                                                while ww != 0 {
                                                    let c = w_base | (ww.trailing_zeros() as usize);
                                                    if c != rw0 {
                                                        if any_other.is_none() {
                                                            any_other = Some(c);
                                                        }
                                                        if values[(col_to_var[c] as usize) << 1] == 0 {
                                                            rep = Some(c);
                                                            break;
                                                        }
                                                    }
                                                    ww &= ww - 1;
                                                }
                                                if rep.is_some() {
                                                    break;
                                                }
                                            }
                                            if rep.is_some() {
                                                break;
                                            }
                                        }
                                        if let Some(rc) = rep {
                                            mat.meta[r_idx].watch1 = rc as u32;
                                            extra_watches.push((
                                                col_to_var[rc] as usize,
                                                XorWatch {
                                                    mat_id: w.mat_id,
                                                    row_id: r_idx as u16,
                                                    col: rc as u32,
                                                },
                                            ));
                                        } else {
                                            if let Some(ac) = any_other {
                                                mat.meta[r_idx].watch1 = ac as u32;
                                                extra_watches.push((
                                                    col_to_var[ac] as usize,
                                                    XorWatch {
                                                        mat_id: w.mat_id,
                                                        row_id: r_idx as u16,
                                                        col: ac as u32,
                                                    },
                                                ));
                                            } else {
                                                mat.meta[r_idx].watch1 = u32::MAX;
                                            }
                                            check_rows.push(r_idx);
                                        }
                                    }
                                };

                                for r_idx in 0..row_id {
                                    let r_off = r_idx * stride;
                                    update_wide_row(r_idx, &mut before[r_off..r_off + stride]);
                                }
                                for off in 0..(n_rows - row_id - 1) {
                                    let r_idx = row_id + 1 + off;
                                    let r_off = off * stride;
                                    update_wide_row(r_idx, &mut after[r_off..r_off + stride]);
                                }
                            }
                        }

                        for &(gv, xw) in &extra_watches {
                            if gv == vi {
                                let dup = ws[..j].iter().chain(ws[i..].iter()).any(|e| {
                                    e.mat_id == xw.mat_id && e.row_id == xw.row_id && e.col == xw.col
                                });
                                if !dup {
                                    ws.push(xw);
                                }
                            } else {
                                let target = &mut self.xor_watches[gv];
                                let dup = target.iter().any(|e| {
                                    e.mat_id == xw.mat_id && e.row_id == xw.row_id && e.col == xw.col
                                });
                                if !dup {
                                    target.push(xw);
                                }
                            }
                        }

                        for &r_idx in &check_rows {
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
        self.xor_extra_watches = extra_watches;
        self.xor_check_rows = check_rows;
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
        if self.xor_sync_cursor < self.trail.len() {
            self.xor_sync_trail();
        }
        let (target_var, rhs, par) = {
            let mat = unsafe { self.xor_matrices.get_unchecked(mat_id) };
            let meta = unsafe { mat.meta.get_unchecked(row_id) };
            let target_col = override_target.unwrap_or(meta.watch0 as usize);
            let par = if mat.stride == 0 {
                let rw = unsafe { *mat.rows_u64.get_unchecked(row_id) } & !(1u64 << target_col);
                ((rw & mat.true_u64).count_ones() & 1) != 0
            } else {
                let mut p = false;
                mat.for_each_row_col(row_id, |c| {
                    if c != target_col {
                        let gv = unsafe { *mat.col_to_var.get_unchecked(c) } as usize;
                        if unsafe { *self.values.get_unchecked(gv << 1) } > 0 {
                            p = !p;
                        }
                    }
                });
                p
            };
            (mat.col_to_var[target_col], meta.rhs, par)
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
            // Sync immediately so any backtrack past this unit observes `xor_sync_cursor > limit`
            // and invalidates `sat_row[row_id]` cleanly.
            self.xor_sync_trail();
            unsafe {
                self.xor_matrices
                    .get_unchecked_mut(mat_id)
                    .set_row_satisfied(row_id);
            }
            None
        } else if (cur_val > 0) != needed_true {
            self.xor_conflicts += 1;
            Some(Conflict::Xor(mat_id as u16, row_id as u16))
        } else {
            unsafe {
                self.xor_matrices
                    .get_unchecked_mut(mat_id)
                    .set_row_satisfied(row_id);
            }
            None
        }
    }

    /// Evaluate a row where ALL columns are assigned; returns `Some(Conflict::Xor)` on parity mismatch.
    fn eval_xor_row_all_assigned(&mut self, mat_id: usize, row_id: usize) -> Option<Conflict> {
        if self.xor_sync_cursor < self.trail.len() {
            self.xor_sync_trail();
        }
        let (rhs, par) = {
            let mat = unsafe { self.xor_matrices.get_unchecked(mat_id) };
            let meta = unsafe { mat.meta.get_unchecked(row_id) };
            let par = if mat.stride == 0 {
                let rw = unsafe { *mat.rows_u64.get_unchecked(row_id) };
                ((rw & mat.true_u64).count_ones() & 1) != 0
            } else {
                let mut p = false;
                mat.for_each_row_col(row_id, |c| {
                    let gv = unsafe { *mat.col_to_var.get_unchecked(c) } as usize;
                    if unsafe { *self.values.get_unchecked(gv << 1) } > 0 {
                        p = !p;
                    }
                });
                p
            };
            (meta.rhs, par)
        };
        if par != rhs {
            self.xor_conflicts += 1;
            Some(Conflict::Xor(mat_id as u16, row_id as u16))
        } else {
            unsafe {
                self.xor_matrices
                    .get_unchecked_mut(mat_id)
                    .set_row_satisfied(row_id);
            }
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
        mat.for_each_row_col(row_id as usize, |c| {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sat_core::{Lit, SolveBudget, SolveStatus, SolverConfig};

    #[test]
    fn test_bug4_incremental_add_xor_no_duplication() {
        let mut cfg = SolverConfig::default();
        cfg.enable_xor = true;
        let mut s = Solver::new(6, cfg);
        s.add_xor(&[0, 1, 2], false);
        s.add_xor(&[1, 2, 3], true);
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Sat);
        let comps_first = s.xor_matrices.len();
        assert_eq!(comps_first, 1);

        // Adding another XOR and re-solving must clear and rebuild without duplicating matrices/locs.
        s.add_xor(&[0, 3], false);
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        assert_eq!(s.xor_matrices.len(), 0); // contradiction detected in RREF or clean single rebuild

        // Verify SAT -> add_xor -> SAT case has exact single component and no duplicate var_locs.
        let mut s2 = Solver::new(8, SolverConfig::default());
        s2.add_xor(&[0, 1, 2], false);
        s2.add_xor(&[2, 3, 4], true);
        assert_eq!(s2.solve(SolveBudget::default()), SolveStatus::Sat);
        s2.add_xor(&[4, 5, 6], false);
        assert_eq!(s2.solve(SolveBudget::default()), SolveStatus::Sat);
        assert_eq!(s2.xor_matrices.len(), 1);
        for locs in &s2.xor_var_locs {
            let mut sorted = locs.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), locs.len(), "duplicate entry in xor_var_locs");
        }
        assert!(s2.value(Lit::pos(0)).is_some());
    }

    #[test]
    fn test_bug5_no_duplicate_xor_watches_after_pivoting() {
        // Dense overlapping GF(2) system forcing frequent pivot elimination and backtracking.
        let n = 12usize;
        let mut s = Solver::new(n, SolverConfig { enable_xor: true, ..Default::default() });
        for i in 0..n as u32 {
            s.add_xor(&[i, (i + 1) % (n as u32), (i + 3) % (n as u32)], (i & 1) == 0);
        }
        // Force a conflicting assignment to trigger backtracking & watch updates.
        s.add_xor(&[0, 2, 4, 6, 8, 10], true);
        let _ = s.solve(SolveBudget::default());
        for (v, ws) in s.xor_watches.iter().enumerate() {
            for i in 0..ws.len() {
                for j in (i + 1)..ws.len() {
                    assert!(
                        !(ws[i].mat_id == ws[j].mat_id
                            && ws[i].row_id == ws[j].row_id
                            && ws[i].col == ws[j].col),
                        "duplicate XorWatch on var {v}: mat={} row={} col={}",
                        ws[i].mat_id,
                        ws[i].row_id,
                        ws[i].col
                    );
                }
            }
        }
    }

    #[test]
    fn test_incremental_xor_after_direct_bve_elimination() {
        let cfg = SolverConfig {
            enable_xor: true,
            enable_bve: true,
            enable_inproc: true,
            ..Default::default()
        };

        // 1. UNSAT variant: force direct run_bve() elimination of var 0 before init_xor_engine
        //    marks `in_xor[0]`, then add a second explicit XOR referencing var 2.
        let mut s = Solver::new(8, cfg);
        s.add_xor(&[0, 1, 2], true);
        for v in 1..8u32 {
            s.freeze_var(v);
        }
        s.add_clause(&[Lit::pos(0), Lit::pos(5)]);
        s.add_clause(&[Lit::neg(0), Lit::pos(6)]);
        s.run_bve();
        assert!(s.eliminated[0], "expected direct run_bve() to eliminate var 0");
        s.add_xor(&[2, 3, 4], false);
        s.add_clause(&[Lit::neg(5)]);
        s.add_clause(&[Lit::neg(6)]);
        assert_eq!(s.solve(SolveBudget::default()), SolveStatus::Unsat);
        for mat in &s.xor_matrices {
            for &v in &mat.col_to_var {
                assert!(
                    !s.eliminated[v as usize],
                    "XorMatrix must not reference eliminated var {v}"
                );
            }
        }

        // 2. SAT variant: verify reconstructed model satisfies ALL explicit XORs and clauses.
        let mut s2 = Solver::new(8, cfg);
        s2.add_xor(&[0, 1, 2], true);
        for v in 1..8u32 {
            s2.freeze_var(v);
        }
        let extra_clauses = vec![
            vec![Lit::pos(0), Lit::pos(5)],
            vec![Lit::neg(0), Lit::pos(6)],
        ];
        for cl in &extra_clauses {
            s2.add_clause(cl);
        }
        s2.run_bve();
        assert!(s2.eliminated[0], "expected direct run_bve() to eliminate var 0");
        s2.add_xor(&[2, 3, 4], false);
        assert_eq!(s2.solve(SolveBudget::default()), SolveStatus::Sat);
        for mat in &s2.xor_matrices {
            for &v in &mat.col_to_var {
                assert!(
                    !s2.eliminated[v as usize],
                    "XorMatrix must not reference eliminated var {v}"
                );
            }
        }
        let m: Vec<bool> = (0..8u32)
            .map(|v| s2.value(Lit::pos(v)).unwrap_or(false))
            .collect();
        assert!(m[0] ^ m[1] ^ m[2], "first XOR violated in SAT model: {m:?}");
        assert!(
            !(m[2] ^ m[3] ^ m[4]),
            "second XOR violated in SAT model: {m:?}"
        );
        for cl in &extra_clauses {
            assert!(
                cl.iter().any(|l| {
                    let v = m[l.var_idx()];
                    if l.is_neg() { !v } else { v }
                }),
                "extra clause {cl:?} violated in SAT model: {m:?}"
            );
        }
    }
}
