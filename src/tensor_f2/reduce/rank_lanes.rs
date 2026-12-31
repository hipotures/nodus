//! Enumerate combinations of independent binary matrices, 32 per batch.
//! The low five coefficient bits select SIMD lanes. A Gray walk updates
//! the remaining coefficients with one slice XOR per batch.

use super::TensorF2;
use std::arch::x86_64::*;

/// The callback receives the high coefficient bits and a mask of lanes of
/// rank at most two. It returns true to stop. None requests scalar fallback.
pub(super) fn visit(
    t: &TensorF2,
    ids: &[usize],
    mut emit: impl FnMut(u32, u32) -> bool,
) -> Option<()> {
    let [a, b, _] = t.dims;
    if !(5..=18).contains(&ids.len())
        || a > 16
        || b > 16
        || !is_x86_feature_detected!("avx512f")
        || !is_x86_feature_detected!("avx512bw")
    {
        return None;
    }
    let mut slices = [[0u16; 16]; 18];
    for (&k, slice) in ids.iter().zip(&mut slices) {
        for (row, dst) in t.bits.chunks_exact(b).zip(slice) {
            for (j, &word) in row.iter().enumerate() {
                *dst |= (((word >> k) & 1) as u16) << j;
            }
        }
    }
    let slices = &slices[..ids.len()];
    // SAFETY: both target features were checked. Extra rows are zero,
    // so padding to the next specialization preserves the matrix rank.
    unsafe {
        match a {
            1..=4 => batches::<4>(slices, &mut emit),
            5 => batches::<5>(slices, &mut emit),
            6 => batches::<6>(slices, &mut emit),
            7..=8 => batches::<8>(slices, &mut emit),
            _ => batches::<16>(slices, &mut emit),
        }
    }
    Some(())
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn batches<const A: usize>(slices: &[[u16; 16]], emit: &mut impl FnMut(u32, u32) -> bool) {
    let zero = _mm512_setzero_si512();
    let mut rows = [zero; A];
    for (i, row) in rows.iter_mut().enumerate() {
        let mut lanes = [0u16; 32];
        for lane in 1usize..32 {
            lanes[lane] = lanes[lane & (lane - 1)] ^ slices[lane.trailing_zeros() as usize][i];
        }
        // SAFETY: the source is exactly 64 bytes, with no alignment requirement.
        *row = unsafe { _mm512_loadu_si512(lanes.as_ptr().cast()) };
    }
    for step in 0usize..(1 << (slices.len() - 5)) {
        if step != 0 {
            let slice = &slices[5 + step.trailing_zeros() as usize];
            for (row, &delta) in rows.iter_mut().zip(slice) {
                *row = _mm512_xor_si512(*row, _mm512_set1_epi16(delta as i16));
            }
        }
        let mut ok = if step == 0 { !1u32 } else { u32::MAX };
        let mut x = rows[0];
        let mut y = zero;
        // x and y store the first two independent rows in each lane.
        // A third row outside {0,x,y,x+y} permanently clears that lane.
        for &r in &rows[1..] {
            x = _mm512_mask_mov_epi16(x, _mm512_cmpeq_epi16_mask(x, zero), r);
            let outside = _mm512_cmpneq_epi16_mask(r, zero) & _mm512_cmpneq_epi16_mask(r, x);
            y = _mm512_mask_mov_epi16(y, outside & _mm512_cmpeq_epi16_mask(y, zero), r);
            ok &= !(outside
                & _mm512_cmpneq_epi16_mask(r, y)
                & _mm512_cmpneq_epi16_mask(r, _mm512_xor_si512(x, y)));
        }
        if ok != 0 && emit(((step ^ (step >> 1)) << 5) as u32, ok) {
            return;
        }
    }
}

#[test]
fn lanes_preserve_coefficients_and_ignore_zero() {
    for a in [1, 3, 4, 5, 6, 8, 9, 16] {
        let mut t = TensorF2::zero([a, 16, 14]);
        let mut seed = 17u32;
        for v in &mut t.bits {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = seed >> 18;
        }
        for width in [16, 2] {
            for row in t.bits.chunks_mut(16) {
                for j in width..16 {
                    row[j] = row[j % width];
                }
            }
            let ids = [0, 2, 3, 5, 6, 8, 9, 13];
            let mut seen = [false; 256];
            if visit(&t, &ids, |prefix, mask| {
                for lane in super::ones(mask) {
                    let i = prefix as usize + lane;
                    assert!(!seen[i]);
                    seen[i] = true;
                }
                false
            })
            .is_none()
            {
                return;
            }
            for (i, found) in seen.into_iter().enumerate() {
                let v = super::ones(i as u32).fold(0u32, |z, j| z ^ (1 << ids[j]));
                let rank = super::rank(t.bits.chunks_exact(16).map(|row| {
                    row.iter()
                        .enumerate()
                        .fold(0, |m, (j, &w)| m | (((w & v).count_ones() & 1) << j))
                }));
                assert_eq!(found, i != 0 && rank <= 2);
            }
        }
    }
}
