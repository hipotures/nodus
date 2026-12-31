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
use crate::sat_proof::ClauseId;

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

/// Original `k in {2, 3, 4}` parity equation with exact live backing `ClauseId`s
/// for lazy on-demand LRAT certification.
/// `cids` is indexed by `polarity_mask >> 1` (exact bijection for `k = 2, 3, 4`).
#[derive(Clone, Copy, Debug)]
pub struct OrigXorEq {
    pub vars: [u32; 4],
    pub len: u8,
    pub rhs: bool,
    pub cids: [ClauseId; 8],
}

/// Internal parity equation carrying optional backing clause IDs (`PROOF == true`).
#[derive(Clone, Debug)]
pub(crate) struct BackedXorEq {
    pub(crate) vars: Vec<u32>,
    pub(crate) rhs: bool,
    pub(crate) cids: [ClauseId; 8],
}

impl BackedXorEq {
    #[inline]
    fn to_orig(&self) -> Option<OrigXorEq> {
        let len = self.vars.len();
        if !(2..=4).contains(&len) {
            return None;
        }
        let n_slots = 1usize << (len - 1);
        for s in 0..n_slots {
            if self.cids[s] == 0 {
                return None;
            }
        }
        let mut vars = [0u32; 4];
        for i in 0..len {
            vars[i] = self.vars[i];
        }
        Some(OrigXorEq {
            vars,
            len: len as u8,
            rhs: self.rhs,
            cids: self.cids,
        })
    }
}

/// Pair of contradictory parity equations over the same sorted variables (`even` and `odd`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BackedXorContra {
    pub(crate) eq_even: OrigXorEq,
    pub(crate) eq_odd: OrigXorEq,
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
    /// Original backed equations for this component (populated only when `PROOF == true`).
    pub(crate) orig_eqs: Vec<OrigXorEq>,
    /// Companion provenance bitmask (`prov_u64[r]` = subset of `orig_eqs` XOR-summing to row `r`).
    /// Empty when `PROOF == false`; maintained identically on every swap and row elimination.
    pub(crate) prov_u64: Vec<u64>,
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
    /// or AVX-512 `VPXORQ`), and return `(matrix, level0_units, ok, contra_prov)`.
    /// Each unit entry is `(lit, prov_mask)` (`prov_mask == 0` when `!track_prov`).
    /// If `ok == false`, the component is immediately UNSAT (`0 = 1`) at level 0 with `contra_prov`.
    fn build_and_rref(
        eqs: &[BackedXorEq],
        values: &[i8],
        track_prov: bool,
    ) -> (Self, Vec<(u32, u64)>, bool, u64) {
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
        let use_prov = track_prov && n_rows <= 64;

        let orig_eqs: Vec<OrigXorEq> = if use_prov {
            eqs.iter().filter_map(|e| e.to_orig()).collect()
        } else {
            Vec::new()
        };
        let use_prov = use_prov && orig_eqs.len() == n_rows;

        let mut rows_u64 = if compact { vec![0u64; n_rows] } else { Vec::new() };
        let mut blocks = if compact {
            Vec::new()
        } else {
            vec![AlignedBlock512::default(); n_rows * stride]
        };
        let mut rhs_vec = vec![false; n_rows];
        let mut prov_vec: Vec<u64> = if use_prov {
            (0..n_rows).map(|e| 1u64 << e).collect()
        } else {
            Vec::new()
        };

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
                    if use_prov {
                        prov_vec.swap(fr, piv_row);
                    }
                }
                let pw = rows_u64[piv_row];
                let pr = rhs_vec[piv_row];
                let pp = if use_prov { prov_vec[piv_row] } else { 0 };
                for r in 0..n_rows {
                    if r != piv_row && (rows_u64[r] & mask) != 0 {
                        rows_u64[r] ^= pw;
                        rhs_vec[r] ^= pr;
                        if use_prov {
                            prov_vec[r] ^= pp;
                        }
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
                    if use_prov {
                        prov_vec.swap(fr, piv_row);
                    }
                }
                let pr = rhs_vec[piv_row];
                let pp = if use_prov { prov_vec[piv_row] } else { 0 };
                let p_off = piv_row * stride;
                let (before, rest) = blocks.split_at_mut(p_off);
                let (piv_slice, after) = rest.split_at_mut(stride);
                for r in 0..piv_row {
                    let r_off = r * stride;
                    if (before[r_off + blk].0[word] & mask) != 0 {
                        xor_rows(&mut before[r_off..r_off + stride], piv_slice);
                        rhs_vec[r] ^= pr;
                        if use_prov {
                            prov_vec[r] ^= pp;
                        }
                    }
                }
                for off in 0..(n_rows - piv_row - 1) {
                    let r = piv_row + 1 + off;
                    let r_off = off * stride;
                    if (after[r_off + blk].0[word] & mask) != 0 {
                        xor_rows(&mut after[r_off..r_off + stride], piv_slice);
                        rhs_vec[r] ^= pr;
                        if use_prov {
                            prov_vec[r] ^= pp;
                        }
                    }
                }
                piv_cols.push(col);
                piv_row += 1;
            }
        }

        // Pack surviving active rows into compact contiguous slab.
        let mut units: Vec<(u32, u64)> = Vec::new();
        let mut active_meta: Vec<XorRowMeta> = Vec::with_capacity(piv_row);
        let mut active_u64: Vec<u64> = if compact { Vec::with_capacity(piv_row) } else { Vec::new() };
        let mut active_blocks: Vec<AlignedBlock512> = if compact {
            Vec::new()
        } else {
            Vec::with_capacity(piv_row * stride)
        };
        let mut active_prov: Vec<u64> = if use_prov {
            Vec::with_capacity(piv_row)
        } else {
            Vec::new()
        };

        for r_idx in 0..n_rows {
            let rhs = rhs_vec[r_idx];
            let rp = if use_prov { prov_vec[r_idx] } else { 0 };
            if compact {
                let w = rows_u64[r_idx];
                let pop = w.count_ones() as usize;
                if pop == 0 {
                    if rhs {
                        return (
                            Self {
                                col_to_var: vars,
                                meta: Vec::new(),
                                rows_u64: Vec::new(),
                                unass_u64: 0,
                                true_u64: 0,
                                blocks: Vec::new(),
                                stride,
                                sat_rows_u64: 0,
                                sat_rows: Vec::new(),
                                any_sat: false,
                                orig_eqs,
                                prov_u64: Vec::new(),
                            },
                            units,
                            false,
                            rp,
                        );
                    }
                    continue;
                }
                if pop == 1 {
                    let col = w.trailing_zeros() as usize;
                    let v = vars[col];
                    units.push((if rhs { v << 1 } else { (v << 1) | 1 }, rp));
                    continue;
                }
                let pcol = piv_cols[r_idx];
                let rest = w & !(1u64 << pcol);
                let w1 = rest.trailing_zeros();
                debug_assert!(w1 < 64);
                active_u64.push(w);
                if use_prov {
                    active_prov.push(rp);
                }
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
                            Self {
                                col_to_var: vars,
                                meta: Vec::new(),
                                rows_u64: Vec::new(),
                                unass_u64: 0,
                                true_u64: 0,
                                blocks: Vec::new(),
                                stride,
                                sat_rows_u64: 0,
                                sat_rows: Vec::new(),
                                any_sat: false,
                                orig_eqs,
                                prov_u64: Vec::new(),
                            },
                            units,
                            false,
                            rp,
                        );
                    }
                    continue;
                }
                if pop == 1 {
                    let v = vars[first];
                    units.push((if rhs { v << 1 } else { (v << 1) | 1 }, rp));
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
                if use_prov {
                    active_prov.push(rp);
                }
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
                orig_eqs,
                prov_u64: active_prov,
            },
            units,
            true,
            0,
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
    let (backed, contra) = extract_xors_from_clauses_with_ids(clauses.into_iter().map(|cl| (cl, 0)));
    let eqs = backed
        .into_iter()
        .map(|b| XorEq {
            vars: b.vars,
            rhs: b.rhs,
        })
        .collect();
    (eqs, contra.is_some())
}

/// Extract complete `k = 3` (4-clause) and `k = 4` (8-clause) parity encodings while tracking
/// each backing clause's LRAT `ClauseId` indexed by `polarity_mask >> 1`.
pub(crate) fn extract_xors_from_clauses_with_ids<'a, I>(
    clauses: I,
) -> (Vec<BackedXorEq>, Option<BackedXorContra>)
where
    I: IntoIterator<Item = (&'a [u32], ClauseId)>,
{
    let mut c3: Vec<([u32; 3], u8, ClauseId)> = Vec::new();
    let mut c4: Vec<([u32; 4], u8, ClauseId)> = Vec::new();

    for (cl, cid) in clauses {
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
                c3.push(([pairs[0].0, pairs[1].0, pairs[2].0], mask, cid));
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
                c4.push(([pairs[0].0, pairs[1].0, pairs[2].0, pairs[3].0], mask, cid));
            }
            _ => {}
        }
    }

    let mut out = Vec::new();

    // Group 3-clauses.
    c3.sort_unstable_by_key(|&(k, _, _)| k);
    let mut i = 0;
    while i < c3.len() {
        let key = c3[i].0;
        let mut even_bits = 0u8;
        let mut odd_bits = 0u8;
        let mut even_cids = [0u64; 8];
        let mut odd_cids = [0u64; 8];
        while i < c3.len() && c3[i].0 == key {
            let m = c3[i].1;
            let cid = c3[i].2;
            let slot = (m >> 1) as usize;
            if (m.count_ones() & 1) == 0 {
                even_bits |= 1u8 << m;
                if even_cids[slot] == 0 {
                    even_cids[slot] = cid;
                }
            } else {
                odd_bits |= 1u8 << m;
                if odd_cids[slot] == 0 {
                    odd_cids[slot] = cid;
                }
            }
            i += 1;
        }
        let has_even = even_bits.count_ones() == 4;
        let has_odd = odd_bits.count_ones() == 4;
        if has_even && has_odd {
            let vars = [key[0], key[1], key[2], 0];
            return (
                out,
                Some(BackedXorContra {
                    eq_even: OrigXorEq {
                        vars,
                        len: 3,
                        rhs: true,
                        cids: even_cids,
                    },
                    eq_odd: OrigXorEq {
                        vars,
                        len: 3,
                        rhs: false,
                        cids: odd_cids,
                    },
                }),
            );
        }
        if has_even {
            out.push(BackedXorEq {
                vars: key.to_vec(),
                rhs: true,
                cids: even_cids,
            });
        } else if has_odd {
            out.push(BackedXorEq {
                vars: key.to_vec(),
                rhs: false,
                cids: odd_cids,
            });
        }
    }

    // Group 4-clauses.
    c4.sort_unstable_by_key(|&(k, _, _)| k);
    let mut i = 0;
    while i < c4.len() {
        let key = c4[i].0;
        let mut even_bits = 0u16;
        let mut odd_bits = 0u16;
        let mut even_cids = [0u64; 8];
        let mut odd_cids = [0u64; 8];
        while i < c4.len() && c4[i].0 == key {
            let m = c4[i].1;
            let cid = c4[i].2;
            let slot = (m >> 1) as usize;
            if (m.count_ones() & 1) == 0 {
                even_bits |= 1u16 << m;
                if even_cids[slot] == 0 {
                    even_cids[slot] = cid;
                }
            } else {
                odd_bits |= 1u16 << m;
                if odd_cids[slot] == 0 {
                    odd_cids[slot] = cid;
                }
            }
            i += 1;
        }
        let has_even = even_bits.count_ones() == 8;
        let has_odd = odd_bits.count_ones() == 8;
        if has_even && has_odd {
            return (
                out,
                Some(BackedXorContra {
                    eq_even: OrigXorEq {
                        vars: key,
                        len: 4,
                        rhs: true,
                        cids: even_cids,
                    },
                    eq_odd: OrigXorEq {
                        vars: key,
                        len: 4,
                        rhs: false,
                        cids: odd_cids,
                    },
                }),
            );
        }
        if has_even {
            out.push(BackedXorEq {
                vars: key.to_vec(),
                rhs: true,
                cids: even_cids,
            });
        } else if has_odd {
            out.push(BackedXorEq {
                vars: key.to_vec(),
                rhs: false,
                cids: odd_cids,
            });
        }
    }

    (out, None)
}

/// Partition XOR equations into connected components via union-find on shared variables.
fn partition_components(eqs: &[BackedXorEq], n_vars: usize) -> Vec<Vec<BackedXorEq>> {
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
    let mut comps: Vec<Vec<BackedXorEq>> = Vec::new();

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

/// Compute bipartite cycle rank (first Betti number) of a single connected XOR component.
fn comp_cycle_rank(comp: &[BackedXorEq]) -> usize {
    let mut vars: Vec<u32> = Vec::new();
    let mut edges = 0usize;
    for eq in comp {
        edges += eq.vars.len();
        vars.extend_from_slice(&eq.vars);
    }
    vars.sort_unstable();
    vars.dedup();
    let n_eqs = comp.len();
    let n_vars = vars.len();
    edges.saturating_sub(n_eqs + n_vars - 1)
}

/// Maximum recursion depth for Tier 2a bounded cyclic splitting.
const MAX_XOR_SPLIT_DEPTH: u32 = 6;

/// Lookup the exact backing LRAT clause ID for `eq` under scratch assignment `val`
/// (`0` = unassigned, `1` = true, `-1` = false).
/// When `unass_idx` is `None`, all vars in `eq` are assigned and parity must violate `eq.rhs`.
/// When `unass_idx` is `Some(pos)`, only `eq.vars[pos]` is unassigned; returns its forced `(var, val)`.
#[inline]
fn eq_backing_cid(
    eq: &OrigXorEq,
    val: &[i8],
    unass_idx: Option<usize>,
) -> (ClauseId, Option<(u32, i8)>) {
    let k = eq.len as usize;
    let mut mask = 0u8;
    let mut known_par = false;
    for j in 0..k {
        if Some(j) == unass_idx {
            continue;
        }
        let v = eq.vars[j] as usize;
        let s = if val[v] > 0 { 1u8 } else { 0u8 };
        mask |= s << j;
        known_par ^= s != 0;
    }
    match unass_idx {
        None => {
            debug_assert_ne!(known_par, eq.rhs, "eq_backing_cid called on satisfied eq");
            (eq.cids[(mask >> 1) as usize], None)
        }
        Some(pos) => {
            let need_true = known_par ^ eq.rhs;
            let forb = (!need_true) as u8;
            mask |= forb << pos;
            let cid = eq.cids[(mask >> 1) as usize];
            let u = eq.vars[pos];
            let u_val = if need_true { 1i8 } else { -1i8 };
            (cid, Some((u, u_val)))
        }
    }
}

/// Recursive Tier 1 (Tree-RUP unit peeling) + Tier 2a (bounded cyclic split, `depth <= 6`)
/// certifier for a target clause `c_xor` implied by the XOR subset `prov_mask` of `orig_eqs`.
#[allow(clippy::too_many_arguments)]
fn certify_xor_rec(
    orig_eqs: &[OrigXorEq],
    prov_mask: u64,
    c_xor: &mut Vec<u32>,
    val: &mut [i8],
    hints: &mut Vec<ClauseId>,
    depth: u32,
    max_depth: u32,
    alloc_id: &mut impl FnMut() -> ClauseId,
    emit_add: &mut impl FnMut(ClauseId, &[u32], &[ClauseId]),
    temp_del_ids: &mut Vec<ClauseId>,
) -> Option<ClauseId> {
    let mut undo_trail: Vec<u32> = Vec::new();
    let mut local_splits = 0u32;

    let res = 'outer: loop {
        // Tier 1: unit peeling until conflict or fixpoint.
        loop {
            let mut progressed = false;
            let mut m = prov_mask;
            while m != 0 {
                let e = m.trailing_zeros() as usize;
                m &= m - 1;
                let eq = &orig_eqs[e];
                let k = eq.len as usize;
                let mut unass_cnt = 0usize;
                let mut unass_pos = 0usize;
                let mut par = false;
                for j in 0..k {
                    let vj = eq.vars[j] as usize;
                    let vj_val = val[vj];
                    if vj_val == 0 {
                        unass_cnt += 1;
                        unass_pos = j;
                    } else if vj_val > 0 {
                        par = !par;
                    }
                }
                if unass_cnt == 0 {
                    if par != eq.rhs {
                        let (cid, _) = eq_backing_cid(eq, val, None);
                        if cid == 0 {
                            break 'outer None;
                        }
                        hints.push(cid);
                        let new_id = alloc_id();
                        emit_add(new_id, c_xor, hints);
                        break 'outer Some(new_id);
                    }
                } else if unass_cnt == 1 {
                    let (cid, forced) = eq_backing_cid(eq, val, Some(unass_pos));
                    if cid == 0 {
                        break 'outer None;
                    }
                    let (u, u_val) = forced.unwrap();
                    hints.push(cid);
                    val[u as usize] = u_val;
                    undo_trail.push(u);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }

        // Tier 2a: bounded cyclic split on a max-degree variable in a shortest remaining eq.
        if depth + local_splits >= max_depth {
            break 'outer None;
        }
        let mut min_len = usize::MAX;
        let mut m = prov_mask;
        while m != 0 {
            let e = m.trailing_zeros() as usize;
            m &= m - 1;
            let eq = &orig_eqs[e];
            let k = eq.len as usize;
            let mut ucnt = 0usize;
            for j in 0..k {
                if val[eq.vars[j] as usize] == 0 {
                    ucnt += 1;
                }
            }
            if ucnt >= 2 && ucnt < min_len {
                min_len = ucnt;
            }
        }
        if min_len == usize::MAX {
            // No remaining unassigned variables and no conflict found.
            break 'outer None;
        }

        let mut best_var: Option<u32> = None;
        let mut best_deg = 0usize;
        let mut m = prov_mask;
        while m != 0 {
            let e = m.trailing_zeros() as usize;
            m &= m - 1;
            let eq = &orig_eqs[e];
            let k = eq.len as usize;
            let mut ucnt = 0usize;
            for j in 0..k {
                if val[eq.vars[j] as usize] == 0 {
                    ucnt += 1;
                }
            }
            if ucnt != min_len {
                continue;
            }
            for j in 0..k {
                let cand = eq.vars[j];
                if val[cand as usize] != 0 {
                    continue;
                }
                let mut deg = 0usize;
                let mut m2 = prov_mask;
                while m2 != 0 {
                    let e2 = m2.trailing_zeros() as usize;
                    m2 &= m2 - 1;
                    let eq2 = &orig_eqs[e2];
                    let k2 = eq2.len as usize;
                    for j2 in 0..k2 {
                        if eq2.vars[j2] == cand {
                            deg += 1;
                            break;
                        }
                    }
                }
                if deg > best_deg {
                    best_deg = deg;
                    best_var = Some(cand);
                }
            }
        }

        let Some(y) = best_var else {
            break 'outer None;
        };

        // Branch 1: certify `c_xor U {+y}` (under `~c_xor`, forces `y = 0`).
        let saved_c_len = c_xor.len();
        c_xor.push(y << 1);
        let mut b_hints = hints.clone();
        val[y as usize] = -1;
        let branch_id = certify_xor_rec(
            orig_eqs,
            prov_mask,
            c_xor,
            val,
            &mut b_hints,
            depth + local_splits + 1,
            max_depth,
            alloc_id,
            emit_add,
            temp_del_ids,
        );
        val[y as usize] = 0;
        c_xor.truncate(saved_c_len);

        let Some(bid) = branch_id else {
            break 'outer None;
        };
        temp_del_ids.push(bid);
        // Back in parent: `bid` is strictly unit forcing `y = 1` under `~c_xor` + `hints`.
        hints.push(bid);
        val[y as usize] = 1;
        undo_trail.push(y);
        local_splits += 1;
    };

    for &u in undo_trail.iter().rev() {
        val[u as usize] = 0;
    }
    res
}

impl Solver {
    /// Certify an arbitrary target clause `c_xor` implied by `prov_mask` in `orig_eqs`.
    /// Uses `self.values`/`self.vardata`/`self.unit_id` ONLY for level-0 fixed variables.
    /// Any temporary Tier-2a branch clause IDs are pushed to `self.xor_temp_del_ids`.
    /// Does NOT push the returned `cid` itself to `self.xor_temp_del_ids`.
    fn certify_xor_subset(
        &mut self,
        orig_eqs: &[OrigXorEq],
        prov_mask: u64,
        c_xor: &[u32],
    ) -> Option<ClauseId> {
        debug_assert!(prov_mask != 0);
        if self.xor_cert_val.len() < self.n_vars {
            self.xor_cert_val.resize(self.n_vars, 0);
        }
        let mut val = std::mem::take(&mut self.xor_cert_val);
        let mut hints = std::mem::take(&mut self.xor_cert_hints);
        let mut c_buf = std::mem::take(&mut self.xor_cert_c_buf);
        let mut init_trail = std::mem::take(&mut self.xor_cert_init);
        hints.clear();
        c_buf.clear();
        c_buf.extend_from_slice(c_xor);
        init_trail.clear();

        // 1. Seed scratch assignment from `~c_xor`.
        for &lit in c_xor {
            let v = (lit >> 1) as usize;
            if val[v] == 0 {
                val[v] = if (lit & 1) == 0 { -1 } else { 1 };
                init_trail.push(v as u32);
            }
        }

        // 2. Seed level-0 fixed variables occurring in `S_r` and record their `unit_id[v]`.
        let mut m = prov_mask;
        while m != 0 {
            let e = m.trailing_zeros() as usize;
            m &= m - 1;
            let eq = &orig_eqs[e];
            let k = eq.len as usize;
            for j in 0..k {
                let v = eq.vars[j] as usize;
                if val[v] != 0 {
                    continue;
                }
                let lv0_val = self.values[v << 1];
                let uid = self.unit_id[v];
                if lv0_val != 0 && self.vardata[v].level == 0 && uid != 0 {
                    hints.push(uid);
                    val[v] = lv0_val;
                    init_trail.push(v as u32);
                }
            }
        }

        let mut next_id = self.next_clause_id;
        let mut temp_del = std::mem::take(&mut self.xor_temp_del_ids);
        let mut lrat = self.lrat.take();
        let mut alloc_id = || {
            next_id += 1;
            next_id
        };
        let mut emit_add = |id: ClauseId, lits: &[u32], hs: &[ClauseId]| {
            if let Some(ref mut w) = lrat {
                w.add_clause(id, lits, hs);
            }
        };

        let out = certify_xor_rec(
            orig_eqs,
            prov_mask,
            &mut c_buf,
            &mut val,
            &mut hints,
            0,
            MAX_XOR_SPLIT_DEPTH,
            &mut alloc_id,
            &mut emit_add,
            &mut temp_del,
        );

        self.lrat = lrat;
        self.next_clause_id = next_id;
        self.xor_temp_del_ids = temp_del;

        for &v in &init_trail {
            val[v as usize] = 0;
        }
        init_trail.clear();
        self.xor_cert_val = val;
        self.xor_cert_hints = hints;
        self.xor_cert_c_buf = c_buf;
        self.xor_cert_init = init_trail;
        out
    }

    /// Lazily certify a live XOR matrix row on demand (for `Conflict::Xor` when `prop_lit == None`,
    /// or `Reason::Xor` when `prop_lit == Some(lit)`).
    /// Returns the newly emitted LRAT `ClauseId` of `c_xor`.
    /// Any temporary Tier-2a branch clause IDs are pushed to `self.xor_temp_del_ids`.
    pub(crate) fn certify_xor_row(
        &mut self,
        mat_id: u16,
        row_id: u16,
        prop_lit: Option<u32>,
    ) -> ClauseId {
        let skip_var = prop_lit.map(|l| l >> 1);
        let mut c_xor: Vec<u32> = Vec::with_capacity(16);
        let prov_mask: u64;
        let orig_eqs: Vec<OrigXorEq>;
        {
            let mat = &self.xor_matrices[mat_id as usize];
            debug_assert!(
                !mat.prov_u64.is_empty(),
                "certify_xor_row called on matrix without provenance"
            );
            prov_mask = mat.prov_u64[row_id as usize];
            orig_eqs = mat.orig_eqs.clone();
            mat.for_each_row_col(row_id as usize, |c| {
                let v = mat.col_to_var[c];
                if skip_var == Some(v) {
                    return;
                }
                let vi = v as usize;
                if self.vardata[vi].level == 0 {
                    return;
                }
                let val = self.values[vi << 1];
                debug_assert!(val != 0, "certify_xor_row: var {v} is unassigned!");
                c_xor.push(if val > 0 { (v << 1) | 1 } else { v << 1 });
            });
            if let Some(pl) = prop_lit {
                c_xor.push(pl);
            }
        }
        self.certify_xor_subset(&orig_eqs, prov_mask, &c_xor)
            .expect("lazy XOR-LRAT certification failed on tracked component")
    }

    /// Extract XOR gates from irredundant clauses (plus explicit `add_xor` equations),
    /// partition into connected components, run initial AVX-512 RREF, and attach watches.
    pub(crate) fn init_xor_engine_impl<const PROOF: bool>(&mut self) {
        debug_assert_eq!(self.decision_level(), 0);
        if self.xor_initialized || !self.cfg.enable_xor || !self.ok {
            return;
        }
        self.xor_initialized = true;
        // Clear any prior matrices/watches/locations when rebuilding after incremental `add_xor`.
        if self.has_xor_matrices || !self.xor_matrices.is_empty() {
            self.clear_xor_engine();
        }

        let pre_prop = self.trail.len();
        if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
            if PROOF {
                self.log_level0_props_and_conflict(pre_prop, Some(&cfl));
            }
            self.ok = false;
            return;
        }
        if PROOF && self.trail.len() > pre_prop {
            self.log_level0_props_and_conflict(pre_prop, None);
        }

        // 1. Extract 3-var and 4-var XOR gates from active irredundant clauses.
        let (mut eqs, contra) = if self.tensor_xor_only {
            assert!(!PROOF);
            (Vec::new(), None)
        } else {
            let arena = &self.arena;
            let iter = self.clause_refs.iter().filter_map(|&cref| {
                let base = cref as usize;
                let meta = arena[base + 1];
                let len = arena[base] as usize;
                if meta_is_deleted(meta) || meta_is_learnt(meta) || (len != 3 && len != 4) {
                    return None;
                }
                let start = base + CLAUSE_HDR_WORDS;
                let cid = if PROOF {
                    let pos = start + len;
                    (arena[pos] as u64) | ((arena[pos + 1] as u64) << 32)
                } else {
                    0
                };
                Some((&arena[start..start + len], cid))
            });
            extract_xors_from_clauses_with_ids(iter)
        };
        if let Some(pair) = contra {
            if PROOF && !self.lrat_empty_emitted {
                let _ = self.certify_xor_subset(&[pair.eq_even, pair.eq_odd], 0b11, &[]);
                if !self.xor_temp_del_ids.is_empty() {
                    if let Some(ref mut w) = self.lrat {
                        w.delete_clauses(&self.xor_temp_del_ids);
                    }
                    self.xor_temp_del_ids.clear();
                }
                self.lrat_empty_emitted = true;
            }
            self.ok = false;
            return;
        }

        // 2. Append explicit `add_xor` equations (skipping any referencing a BVE-eliminated var;
        //    the tensor-only path disables elimination and freezes every XOR variable).
        //    In `PROOF == true`, `encode_xor_cnf` already inserted all `k = 3, 4` clauses (including
        //    split `k >= 5` equations) extracted above with exact live `ClauseId`s, so only add
        //    backed `k = 2` explicit equations here to avoid duplicates.
        let mut explicit_vars: Vec<u32> = Vec::new();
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
                assert!(!self.tensor_xor_only);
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
            explicit_vars.extend_from_slice(&reduced);
            if PROOF {
                if reduced.len() == 2 {
                    let (v0, v1) = (reduced[0], reduced[1]);
                    // Forbidden assignments have s0 ^ s1 != rhs:
                    // s1 = 0 => s0 = !rhs (slot 0); s1 = 1 => s0 = rhs (slot 1).
                    let c0 = self.find_binary_id_opt((v0 << 1) | ((!rhs) as u32), v1 << 1);
                    let c1 = self.find_binary_id_opt((v0 << 1) | (rhs as u32), (v1 << 1) | 1);
                    if let (Some(id0), Some(id1)) = (c0, c1) {
                        let mut cids = [0u64; 8];
                        cids[0] = id0;
                        cids[1] = id1;
                        eqs.push(BackedXorEq {
                            vars: reduced,
                            rhs,
                            cids,
                        });
                    }
                }
                continue;
            }
            eqs.push(BackedXorEq {
                vars: reduced,
                rhs,
                cids: [0u64; 8],
            });
        }

        if eqs.is_empty() {
            return;
        }
        if !explicit_vars.is_empty() {
            explicit_vars.sort_unstable();
            explicit_vars.dedup();
        }

        self.xor_extracted_eqs += eqs.len() as u64;

        // 3. Partition into connected components.
        let comps = partition_components(&eqs, self.n_vars);
        if self.tensor_xor_only {
            assert_eq!(comps.len(), self.explicit_xors.len());
            assert!(
                comps.len() < 16383 && comps.iter().all(|c| c.len() == 1 && c[0].vars.len() >= 5)
            );
        }

        // 4. Build RREF matrices for non-trivial components (`>= 2` equations, or single eq len >= 5).
        let mut all_units: Vec<(u32, u64, usize)> = Vec::new();
        let mut unit_orig_sets: Vec<Vec<OrigXorEq>> = Vec::new();
        for comp in comps {
            if comp.len() < 2 && comp[0].vars.len() < 5 {
                continue;
            }
            if self.xor_matrices.len() >= 16383 {
                break;
            }
            // Pure-tree clause-extracted XOR components (`cycle_rank == 0`, no explicit `add_xor`)
            // are deductively complete under clause BCP alone; keeping them in `xor_matrices` blocks
            // vivification of their backing clauses and adds matrix watch overhead.
            let cycle_rank = comp_cycle_rank(&comp);
            if cycle_rank == 0 {
                let has_explicit = !explicit_vars.is_empty()
                    && comp
                        .iter()
                        .any(|e| e.vars.iter().any(|v| explicit_vars.binary_search(v).is_ok()));
                if !has_explicit {
                    continue;
                }
            }
            if PROOF {
                if comp.len() > 64 || cycle_rank > MAX_XOR_SPLIT_DEPTH as usize {
                    continue;
                }
                if comp.iter().any(|e| e.to_orig().is_none()) {
                    continue;
                }
            }
            self.xor_components += 1;
            let (mat, units, ok, contra_prov) = XorMatrix::build_and_rref(&comp, &self.values, PROOF);
            if !ok {
                if PROOF && !self.lrat_empty_emitted {
                    let _ = self.certify_xor_subset(&mat.orig_eqs, contra_prov, &[]);
                    if !self.xor_temp_del_ids.is_empty() {
                        if let Some(ref mut w) = self.lrat {
                            w.delete_clauses(&self.xor_temp_del_ids);
                        }
                        self.xor_temp_del_ids.clear();
                    }
                    self.lrat_empty_emitted = true;
                }
                self.ok = false;
                return;
            }
            if !units.is_empty() {
                if PROOF {
                    let set_idx = unit_orig_sets.len();
                    unit_orig_sets.push(mat.orig_eqs.clone());
                    for (u, up) in units {
                        all_units.push((u, up, set_idx));
                    }
                } else {
                    for (u, _) in units {
                        all_units.push((u, 0, 0));
                    }
                }
            }
            if PROOF {
                // Protect all backing clauses in `mat.orig_eqs` from level-0 compaction/vivify deletion.
                for eq in &mat.orig_eqs {
                    let n_slots = 1usize << (eq.len as usize - 1);
                    for s in 0..n_slots {
                        let cid = eq.cids[s];
                        if cid != 0 {
                            self.xor_backing_ids.insert(cid);
                        }
                    }
                }
            }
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
        for (u, up, set_idx) in all_units {
            match self.eval(u) {
                -1 => {
                    if PROOF && !self.lrat_empty_emitted {
                        let uid = self
                            .certify_xor_subset(&unit_orig_sets[set_idx], up, &[u])
                            .expect("level-0 RREF unit certification failed");
                        let existing = self.unit_id[(u >> 1) as usize];
                        let eid = self.alloc_clause_id();
                        if let Some(ref mut w) = self.lrat {
                            w.add_clause(eid, &[], &[existing, uid]);
                        }
                        self.xor_temp_del_ids.push(uid);
                        if let Some(ref mut w) = self.lrat {
                            w.delete_clauses(&self.xor_temp_del_ids);
                        }
                        self.xor_temp_del_ids.clear();
                        self.lrat_empty_emitted = true;
                    }
                    self.ok = false;
                    return;
                }
                0 => {
                    if PROOF {
                        let uid = self
                            .certify_xor_subset(&unit_orig_sets[set_idx], up, &[u])
                            .expect("level-0 RREF unit certification failed");
                        if !self.xor_temp_del_ids.is_empty() {
                            if let Some(ref mut w) = self.lrat {
                                w.delete_clauses(&self.xor_temp_del_ids);
                            }
                            self.xor_temp_del_ids.clear();
                        }
                        self.unit_id[(u >> 1) as usize] = uid;
                    }
                    self.xor_props += 1;
                    let pre = self.trail.len();
                    self.enqueue(u, Reason::DECISION);
                    if let Some(cfl) = self.propagate_inner::<false, PROOF>(u32::MAX) {
                        if PROOF {
                            self.log_level0_props_and_conflict(pre, Some(&cfl));
                        }
                        self.ok = false;
                        return;
                    }
                    if PROOF && self.trail.len() > pre {
                        self.log_level0_props_and_conflict(pre, None);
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
        self.xor_backing_ids.clear();
    }

    /// Retire redundant extracted-clause XOR matrices at decision level 0 when dynamic
    /// Gauss-Jordan propagation yields low conflict AND low propagation return, unlocking BVE/SCC/chrono.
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
        // Keep dynamic Gauss-Jordan active if it contributes >= 10% conflicts OR >= 50% propagations.
        if self.xor_conflicts.saturating_mul(10) >= elapsed
            || self.xor_props.saturating_mul(2) >= elapsed
        {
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
                                    if !mat.prov_u64.is_empty() {
                                        let pp = mat.prov_u64[row_id];
                                        mat.prov_u64[r_idx] ^= pp;
                                    }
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
                                let piv_prov = if !mat.prov_u64.is_empty() {
                                    mat.prov_u64[row_id]
                                } else {
                                    0
                                };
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
                                    if !mat.prov_u64.is_empty() {
                                        mat.prov_u64[r_idx] ^= piv_prov;
                                    }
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

    #[test]
    fn test_xor_retire_keeps_productive_propagator() {
        let mut s = Solver::new(8, SolverConfig::default());
        s.add_xor(&[0, 1, 2], false);
        s.add_xor(&[1, 2, 3], true);
        s.init_xor_engine_impl::<false>();
        // Clear explicit_xors to simulate extracted-clause XOR matrices.
        s.explicit_xors.clear();
        assert!(s.has_xor_matrices);

        // Simulate 4,000 elapsed conflicts with 0 XOR conflicts but 2,500 XOR props (>= 50%).
        s.xor_init_conflicts = 0;
        s.conflicts = 4_000;
        s.xor_conflicts = 0;
        s.xor_props = 2_500;
        s.maybe_retire_unproductive_xors();
        assert!(
            s.has_xor_matrices,
            "productive XOR propagator (xor_props * 2 >= elapsed) must NOT be retired"
        );

        // Now drop xor_props below 50% (and xor_conflicts remains 0) -> must retire.
        s.xor_props = 1_000;
        s.maybe_retire_unproductive_xors();
        assert!(
            !s.has_xor_matrices,
            "unproductive XOR propagator must be retired when both conflicts and props are low"
        );
    }
}
