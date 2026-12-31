//! Under n[a] >= m, quotient by a and count terms in each remaining
//! coset. After killing a, every surviving B-active term must be adjacent
//! to a, hence annihilating the neighbor span removes at least their
//! projected contraction rank in addition to the A-side terms.
use super::*;
impl State {
    pub(super) fn refine(
        &mut self,
        t: &TensorF2,
        cap: usize,
        tr: &ReductionTree,
        stop: &mut impl FnMut() -> bool,
    ) -> Option<String> {
        let mut targets: Vec<_> = (0..self.a.keys.len())
            .filter(|&i| self.a.upper[i] > 0)
            .collect();
        if targets.len() > 10 {
            return None;
        }
        targets.sort_by_key(|&i| {
            (
                self.a.upper[i],
                self.open_ab[i]
                    .iter()
                    .zip(&self.b.upper)
                    .filter(|(o, u)| **o && **u > 0)
                    .count(),
                i,
            )
        });
        for i in targets {
            if stop() {
                return None;
            }
            let m = self.lower_a[i].max(1);
            if self.a.upper[i] < m {
                continue;
            }
            for test in m..=m.max(2).min(self.a.upper[i]) {
                if self.prove_lt_m_t12(t, cap, i, test, tr, stop) {
                    self.a.upper[i] = test - 1;
                    if let Some(reason) = self.bounds(t, cap, tr, stop) {
                        return Some(format!("coset-{i}-{test}-{reason}"));
                    }
                    break;
                }
            }
        }
        None
    }
    fn prove_lt_m_t12(
        &self,
        t: &TensorF2,
        cap: usize,
        ia: usize,
        m: usize,
        tr: &ReductionTree,
        stop: &mut impl FnMut() -> bool,
    ) -> bool {
        if m > cap {
            return true;
        }
        let a_vec = self.a.keys[ia];
        let n_a = t.dims[0];
        let nb_vecs: Vec<u32> = (0..self.b.keys.len())
            .filter(|&jb| self.b.upper[jb] > 0 && self.open_ab[ia][jb])
            .map(|jb| self.b.keys[jb])
            .collect();
        let fb_a = annihilator(t.dims[1], &nb_vecs);
        let id_b: Vec<u32> = (0..t.dims[1]).map(|i| 1u32 << i).collect();
        let mut cosets = Vec::new();
        for x in 1u32..(1 << n_a) {
            if x != a_vec && x == x.min(x ^ a_vec) {
                cosets.push(x);
            }
        }
        let n_cos = cosets.len();
        let mut masks: Vec<(usize, u32)> = (1u32..(1 << n_a))
            .filter(|&h| !hits(h, a_vec))
            .map(|h| (contraction_rank(t, 0, h), h))
            .collect();
        masks.sort_by_key(|&(k, h)| (std::cmp::Reverse(k), h));
        let mut mu_cos = vec![cap - m; n_cos];
        let mut tested_j = vec![0usize; n_cos];
        let test_coset_ge = |ci: usize, j: usize| -> bool {
            if m + j > cap {
                return true;
            }
            let x = cosets[ci];
            let fa2 = annihilator(n_a, &[a_vec, x]);
            if fa2.is_empty() {
                return false;
            }
            if !fb_a.is_empty() {
                let r_b_y = contraction_rank(&project_axis_forms(t, 0, &fa2), 1, self.b.mask);
                if m + j + r_b_y > cap {
                    return true;
                }
                if let Some(q) = project_two_axes(t, &fa2, &fb_a) {
                    if tr.inspect(&q, cap - m - j - r_b_y).decision == Decision::Excluded {
                        return true;
                    }
                }
            }
            if let Some(q) = project_two_axes(t, &fa2, &id_b) {
                if tr.inspect(&q, cap - m - j).decision == Decision::Excluded {
                    return true;
                }
            }
            false
        };
        for ci in 0..n_cos {
            if stop() {
                return false;
            }
            tested_j[ci] = 1;
            if test_coset_ge(ci, 1) {
                mu_cos[ci] = 0;
            }
        }
        let check_all = |mu_cos: &[usize]| -> bool {
            masks.iter().any(|&(kh, h)| {
                let s: usize = (0..n_cos)
                    .filter(|&ci| hits(h, cosets[ci]))
                    .map(|ci| mu_cos[ci])
                    .sum();
                s < kh
            })
        };
        if check_all(&mu_cos) {
            return true;
        }
        let mut order: Vec<(usize, usize, u32)> = masks
            .iter()
            .map(|&(kh, h)| {
                let p = (0..n_cos)
                    .filter(|&ci| hits(h, cosets[ci]) && mu_cos[ci] > 0)
                    .count();
                (p, kh, h)
            })
            .collect();
        order.sort_by_key(|&(p, kh, h)| (p, std::cmp::Reverse(kh), h));
        for &(_, kh, h) in order.iter().take(6) {
            let active_c: Vec<usize> = (0..n_cos).filter(|&ci| hits(h, cosets[ci])).collect();
            loop {
                let forced = (1..=kh)
                    .find(|&fm| active_c.iter().map(|&ci| mu_cos[ci].min(fm)).sum::<usize>() >= kh);
                let Some(fm) = forced else { return true };
                if fm == 1 {
                    let live_vecs: Vec<u32> = std::iter::once(a_vec)
                        .chain(
                            active_c
                                .iter()
                                .filter(|&&ci| mu_cos[ci] > 0)
                                .map(|&ci| cosets[ci]),
                        )
                        .collect();
                    let fa_span = annihilator(n_a, &live_vecs);
                    if !fa_span.is_empty() && cap >= m + kh {
                        let q_raw = project_axis_forms(t, 0, &fa_span);
                        if strictly_exceeds_cap(&q_raw, cap - m - kh, tr) {
                            return true;
                        }
                        if !fb_a.is_empty() {
                            let r_b_span = contraction_rank(&q_raw, 1, self.b.mask);
                            if m + kh + r_b_span > cap {
                                return true;
                            }
                            if let Some(q2) = project_two_axes(t, &fa_span, &fb_a) {
                                if tr.inspect(&q2, cap - m - kh - r_b_span).decision
                                    == Decision::Excluded
                                {
                                    return true;
                                }
                            }
                        }
                    }
                    break;
                }
                let Some(&ci) = active_c
                    .iter()
                    .find(|&&ci| tested_j[ci] < fm && mu_cos[ci] >= fm)
                else {
                    break;
                };
                tested_j[ci] = fm;
                if test_coset_ge(ci, fm) {
                    mu_cos[ci] = fm - 1;
                    if check_all(&mu_cos) {
                        return true;
                    }
                }
            }
        }
        false
    }
}
