//! Bounds conditioned on two active masks. Only the final contradiction
//! applies to the parent. Intermediate bounds never certify individual cells.
use super::{Grid, Mixed, Side, hits, ones, permute, rank};
use crate::tensor_f2::{
    TensorF2,
    centroid::{concise, transform},
    reduce::{
        adaptive::{Decision, ReductionConfig, ReductionTree},
        subspace::annihilator,
    },
};
use std::collections::BTreeSet;
mod cosets;
mod tight;
mod triples;
pub use triples::TripleReport;

struct State {
    a: Side,
    b: Side,
    lower_a: Vec<usize>,
    lower_b: Vec<usize>,
    open_ab: Vec<Vec<bool>>,
}

fn flattening_lb(q: &TensorF2) -> usize {
    concise(q).map_or(0, |b| *b.tensor.dims.iter().max().unwrap())
}
fn contraction_matrix(t: &TensorF2, axis: usize, h: u32) -> Vec<u32> {
    let v = permute(t, [axis, (axis + 1) % 3, (axis + 2) % 3]);
    let b = v.dims[1];
    (0..b)
        .map(|j| ones(h).fold(0u32, |row, i| row ^ v.bits[i * b + j]))
        .collect()
}
fn contraction_rank(t: &TensorF2, axis: usize, h: u32) -> usize {
    rank(contraction_matrix(t, axis, h).into_iter())
}
fn project_axis_forms(t: &TensorF2, axis: usize, forms: &[u32]) -> TensorF2 {
    let mut maps = t
        .dims
        .map(|m| (0..m).map(|i| 1u32 << i).collect::<Vec<_>>());
    maps[axis] = forms.to_vec();
    transform(t, &maps)
}
fn project_two_axes(t: &TensorF2, forms_a: &[u32], forms_b: &[u32]) -> Option<TensorF2> {
    if forms_a.is_empty() || forms_b.is_empty() {
        return None;
    }
    let maps = [
        forms_a.to_vec(),
        forms_b.to_vec(),
        (0..t.dims[2]).map(|i| 1u32 << i).collect(),
    ];
    let b = concise(&transform(t, &maps))?;
    let mut order = [0, 1, 2];
    order.sort_by_key(|&a| b.tensor.dims[a]);
    Some(permute(&b.tensor, order))
}
fn strictly_exceeds_cap(q_raw: &TensorF2, goal: usize, tr: &ReductionTree) -> bool {
    let Some(bc) = concise(q_raw) else {
        return false;
    };
    let mut order = [0, 1, 2];
    order.sort_by_key(|&a| bc.tensor.dims[a]);
    let q = permute(&bc.tensor, order);
    if *q.dims.iter().max().unwrap() > goal {
        return true;
    }
    tr.inspect(&q, goal).decision == Decision::Excluded
}

impl State {
    fn new(g: Grid) -> Self {
        let ab = g.outer.axis == 0;
        let (a, b) = if ab {
            (g.outer, g.inner)
        } else {
            (g.inner, g.outer)
        };
        let na = a.keys.len();
        let nb = b.keys.len();
        let mut open_ab = vec![vec![true; nb]; na];
        for (i, row) in open_ab.iter_mut().enumerate() {
            for (j, open) in row.iter_mut().enumerate() {
                let (x, y) = if ab { (i, j) } else { (j, i) };
                *open = !g.closed[x + y * g.stride];
            }
        }
        Self {
            a,
            b,
            lower_a: vec![0; na],
            lower_b: vec![0; nb],
            open_ab,
        }
    }

    fn propagate(&mut self, cap: usize) -> Option<String> {
        loop {
            let edges = &self.open_ab;
            let ca = self.a.propagate(&self.b, |i, j| !edges[i][j]);
            let Ok(a) = ca else {
                return Some(format!("A:{}", ca.unwrap_err().rule));
            };
            let cb = self.b.propagate(&self.a, |j, i| !edges[i][j]);
            let Ok(b) = cb else {
                return Some(format!("B:{}", cb.unwrap_err().rule));
            };
            if !a && !b {
                break;
            }
        }
        for (upper, lower, k) in [
            (&self.a.upper, &mut self.lower_a, self.b.k),
            (&self.b.upper, &mut self.lower_b, self.a.k),
        ] {
            let total = upper.iter().sum::<usize>();
            for (&u, l) in upper.iter().zip(lower.iter_mut()) {
                *l = (*l).max(k.saturating_sub(total - u));
                if *l > u {
                    return Some("multiplicity".into());
                }
            }
            if lower.iter().sum::<usize>() > cap {
                return Some("total".into());
            }
        }
        None
    }

    // Killing all live directions except x kills at least k - n[x] terms.
    fn update_lower_axis(
        &mut self,
        t: &TensorF2,
        cap: usize,
        axis: usize,
        tr: &ReductionTree,
    ) -> Option<String> {
        let (vecs, upper, lower, k_self) = if axis == 0 {
            (&self.a.keys, &self.a.upper, &mut self.lower_a, self.b.k)
        } else {
            (&self.b.keys, &self.b.upper, &mut self.lower_b, self.a.k)
        };
        let live: Vec<usize> = (0..vecs.len()).filter(|&i| upper[i] > 0).collect();
        if live.len() > 24 {
            return None;
        }
        let n = t.dims[axis];
        let sum_u: usize = live.iter().map(|&i| upper[i]).sum();
        for &idx in &live {
            let others: Vec<u32> = live
                .iter()
                .filter(|&&k| k != idx)
                .map(|&k| vecs[k])
                .collect();
            let forms = annihilator(n, &others);
            if forms.is_empty() {
                continue;
            }
            let q_raw = project_axis_forms(t, axis, &forms);
            let lb0 = flattening_lb(&q_raw);
            let mut best_lo = lb0.saturating_add(k_self).saturating_sub(cap);
            if let Some(goal_0) = cap.checked_sub(k_self) {
                if best_lo == 0 && strictly_exceeds_cap(&q_raw, goal_0, tr) {
                    best_lo = 1;
                }
            } else {
                return Some(format!("L3{axis}:k>cap"));
            }
            best_lo = best_lo.max(k_self.saturating_sub(sum_u - upper[idx]));
            if best_lo > lower[idx] {
                lower[idx] = best_lo;
            }
            if lower[idx] > upper[idx] {
                return Some(format!("L3{axis}:lo>hi"));
            }
        }
        if lower.iter().sum::<usize>() > cap {
            return Some(format!("L3{axis}:sum_lo>cap"));
        }
        None
    }

    // The second mask only counts additional terms surviving the first quotient.
    fn span_cut_ab(&self, t: &TensorF2, cap: usize, tr: &ReductionTree) -> Option<String> {
        let sa: Vec<u32> = (0..self.a.keys.len())
            .filter(|&i| self.a.upper[i] > 0)
            .map(|i| self.a.keys[i])
            .collect();
        if !sa.is_empty() && sa.len() < self.a.keys.len() {
            let fa = annihilator(t.dims[0], &sa);
            if !fa.is_empty() {
                if let Some(goal) = cap.checked_sub(self.b.k) {
                    if strictly_exceeds_cap(&project_axis_forms(t, 0, &fa), goal, tr) {
                        return Some(format!("SpanA(|S|={},kA={})", sa.len(), self.b.k));
                    }
                } else {
                    return Some("SpanA:kA>cap".into());
                }
            }
        }
        let sb: Vec<u32> = (0..self.b.keys.len())
            .filter(|&j| self.b.upper[j] > 0)
            .map(|j| self.b.keys[j])
            .collect();
        if !sb.is_empty() && sb.len() < self.b.keys.len() {
            let fb = annihilator(t.dims[1], &sb);
            if !fb.is_empty() {
                if let Some(goal) = cap.checked_sub(self.a.k) {
                    if strictly_exceeds_cap(&project_axis_forms(t, 1, &fb), goal, tr) {
                        return Some(format!("SpanB(|S|={},kB={})", sb.len(), self.a.k));
                    }
                } else {
                    return Some("SpanB:kB>cap".into());
                }
            }
        }
        if !sa.is_empty() && !sb.is_empty() {
            let fa = annihilator(t.dims[0], &sa);
            let fb = annihilator(t.dims[1], &sb);
            if !fa.is_empty() && !fb.is_empty() {
                let extra_b = contraction_rank(&project_axis_forms(t, 0, &fa), 1, self.b.mask);
                let extra_a = contraction_rank(&project_axis_forms(t, 1, &fb), 0, self.a.mask);
                let lb_ab = (self.b.k + extra_b).max(self.a.k + extra_a);
                if lb_ab > cap {
                    return Some(format!("JointAB({lb_ab}>{cap})"));
                }
                if let Some(q) = project_two_axes(t, &fa, &fb) {
                    if tr.inspect(&q, cap - lb_ab).decision == Decision::Excluded {
                        return Some(format!("JointAB-res(lb={lb_ab})"));
                    }
                }
            }
        }
        None
    }

    // At most u active terms survive the tested subspace projection.
    fn hybrid_t8_axis(
        &self,
        t: &TensorF2,
        cap: usize,
        axis: usize,
        max_subs: usize,
        tr: &ReductionTree,
    ) -> Option<String> {
        let n = t.dims[axis];
        let (vecs, upper, k_self) = if axis == 0 {
            (&self.a.keys, &self.a.upper, self.b.k)
        } else {
            (&self.b.keys, &self.b.upper, self.a.k)
        };
        let live: Vec<(usize, u32, usize)> = (0..vecs.len())
            .filter(|&i| upper[i] > 0)
            .map(|i| (i, vecs[i], upper[i]))
            .collect();
        let tr0 = ReductionTree {
            config: ReductionConfig {
                nodes: 256,
                fail_fast: true,
            },
        };
        if n <= 6 {
            let max_f = 1u32 << n;
            for f1 in 1..max_f {
                for f2 in (f1 + 1)..max_f {
                    if f2 >= (f1 ^ f2) {
                        continue;
                    }
                    let u_out: usize = live
                        .iter()
                        .filter(|&&(_, v, _)| hits(f1, v) || hits(f2, v))
                        .map(|x| x.2)
                        .sum();
                    if k_self <= u_out {
                        continue;
                    }
                    let Some(goal) = cap.checked_sub(k_self - u_out) else {
                        return Some(format!("T8({axis}):pencil-cap"));
                    };
                    if strictly_exceeds_cap(&project_axis_forms(t, axis, &[f1, f2]), goal, &tr0) {
                        return Some(format!("T8({axis}):pencil(k={k_self},U={u_out},g={goal})"));
                    }
                }
            }
        }
        if live.len() > 26 {
            return None;
        }
        let mut tested = BTreeSet::<Vec<u32>>::new();
        let mut cands = Vec::new();
        // Test small subsets and a fourth direction on narrow B supports.
        for i in 0..live.len() {
            for j in (i + 1)..live.len() {
                let f = annihilator(n, &[live[i].1, live[j].1]);
                if !f.is_empty() {
                    let u: usize = live
                        .iter()
                        .filter(|&&(_, v, _)| f.iter().any(|&h| hits(h, v)))
                        .map(|x| x.2)
                        .sum();
                    if u < k_self && tested.insert(f.clone()) {
                        cands.push((u, f));
                    }
                }
                if live.len() <= 16 {
                    for l in (j + 1)..live.len() {
                        let f = annihilator(n, &[live[i].1, live[j].1, live[l].1]);
                        if !f.is_empty() {
                            let u: usize = live
                                .iter()
                                .filter(|&&(_, v, _)| f.iter().any(|&h| hits(h, v)))
                                .map(|x| x.2)
                                .sum();
                            if u < k_self && tested.insert(f.clone()) {
                                cands.push((u, f));
                            }
                        }
                        if live.len() <= 10 && axis == 1 {
                            for p in (l + 1)..live.len() {
                                let f =
                                    annihilator(n, &[live[i].1, live[j].1, live[l].1, live[p].1]);
                                if !f.is_empty() {
                                    let u: usize = live
                                        .iter()
                                        .filter(|&&(_, v, _)| f.iter().any(|&h| hits(h, v)))
                                        .map(|x| x.2)
                                        .sum();
                                    if u < k_self && tested.insert(f.clone()) {
                                        cands.push((u, f));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cands.sort_by_key(|x| (x.0, std::cmp::Reverse(x.1.len())));
        for (u, f) in cands.into_iter().take(max_subs) {
            let Some(goal) = cap.checked_sub(k_self - u) else {
                return Some(format!("T8({axis}):sub-cap"));
            };
            if strictly_exceeds_cap(&project_axis_forms(t, axis, &f), goal, tr) {
                return Some(format!(
                    "T8({axis}):sub(dimF={},k={k_self},U={u},g={goal})",
                    f.len()
                ));
            }
        }
        None
    }

    fn bounds(
        &mut self,
        t: &TensorF2,
        cap: usize,
        tr: &ReductionTree,
        stop: &mut impl FnMut() -> bool,
    ) -> Option<String> {
        self.propagate(cap)
            .or_else(|| self.update_lower_axis(t, cap, 0, tr))
            .or_else(|| self.update_lower_axis(t, cap, 1, tr))
            .or_else(|| self.span_cut_ab(t, cap, tr))
            .or_else(|| self.hybrid_t8_axis(t, cap, 0, 48, tr))
            .or_else(|| self.hybrid_t8_axis(t, cap, 1, 48, tr))
            .or_else(|| self.tight(t, cap, 0, tr, stop))
            .or_else(|| self.tight(t, cap, 1, tr, stop))
    }
}
impl Mixed {
    /// Each supplied cell must prove unrestricted rank greater than cap-2
    /// in the plan's actual coordinates. Replay with the same cells and cap.
    pub fn profile_cut(
        &self,
        cap: usize,
        mut excluded: impl FnMut(usize, usize) -> bool,
        mut stop: impl FnMut() -> bool,
    ) -> Option<String> {
        let t = &self.root;
        if !(2..=64).contains(&cap)
            || t.dims[0] > 6
            || t.dims[1] > 10
            || t.dims[2] > 20
            || !matches!(
                self.stages(),
                [(0, _, _), (1, _, _)] | [(1, _, _), (0, _, _)]
            )
        {
            return None;
        }
        let tr = ReductionTree {
            config: ReductionConfig {
                nodes: 4096,
                fail_fast: true,
            },
        };
        let grid = Grid::build_with(self, cap, &mut excluded, &mut stop, Some(&tr))?;
        let mut state = State::new(grid);
        let result = state
            .bounds(t, cap, &tr, &mut stop)
            .or_else(|| state.refine(t, cap, &tr, &mut stop));
        if stop() { None } else { result }
    }
}

// On the compressed support, quotienting by an outside vector is
// injective. For a vector inside it, use the actual compressed mask
// and its image index. Inside vectors missing this mask prove nothing.
type Pullback = (Vec<Option<Option<usize>>>, bool);
pub(super) fn pullback(
    block: &crate::tensor_f2::centroid::Block,
    b: usize,
    h: u32,
    cap: usize,
    tr: &ReductionTree,
) -> Option<Pullback> {
    let n = block.lift[b].len();
    let d = block.tensor.dims[b];
    if n > 10 || d >= n {
        return None;
    }
    let mut ids = vec![None; 1 << n];
    let h = if h >= 1 << d { 1 } else { h };
    let low = (1 << h.trailing_zeros()) - 1;
    for y in 0u32..1 << d {
        let v = block.lift[b]
            .iter()
            .enumerate()
            .fold(0usize, |x, (i, &r)| x | ((hits(y, r) as usize) << i));
        assert!(ids[v].is_none());
        let index = ((y & low) | ((y >> 1) & !low)) as usize;
        ids[v] = Some((d >= 2 && hits(h, y)).then_some(index));
    }
    Some((
        ids,
        strictly_exceeds_cap(&block.tensor, cap.checked_sub(2)?, tr),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planted_and_compressed_both_orders() {
        let examples: &[&[[u32; 3]]] = &[
            &[[1, 1, 1], [2, 2, 2], [4, 4, 4]],
            &[[1, 1, 1], [1, 2, 2], [2, 4, 4], [4, 8, 8]],
            &[
                [1, 1, 1],
                [1, 2, 2],
                [1, 4, 4],
                [2, 8, 8],
                [4, 16, 16],
                [8, 3, 7],
            ],
            &[[1, 1, 1], [2, 2, 2], [4, 4, 4], [8, 8, 8], [3, 5, 6]],
        ];
        for terms in examples {
            let mut t = TensorF2::zero([5; 3]);
            for &x in *terms {
                t.toggle(x);
            }
            for a in 0..2 {
                for h in [1, 3, 7] {
                    for g in [1, 3, 7] {
                        let p = Mixed::fixed(&t, &[(a, h), (1 - a, g)]).unwrap();
                        let stride = p.first().unwrap().branches();
                        for cap in [terms.len(), terms.len() + 1] {
                            // Only plain flattening premises from the actual child.
                            let cut = |i, j| {
                                p.child(i + stride * j)
                                    .is_some_and(|x| flattening_lb(&x) > cap - 2)
                            };
                            assert_eq!(p.profile_cut(cap, cut, || false), None);
                        }
                        assert_eq!(p.profile_cut(2, |_, _| true, || true), None);
                    }
                }
            }
        }
    }
}
