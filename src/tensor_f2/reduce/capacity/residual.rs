//! Deductions from a single contraction and established one-step exclusions.
//! The caller supplies only unrestricted premises via Capacity::record.
//! Rebuild the table from those premises before replaying either rule.
use super::{Capacity, contraction, hits};
#[cfg(test)]
use crate::tensor_f2::TensorF2;
use crate::tensor_f2::{
    centroid::{concise, transform},
    reduce::{
        adaptive::{Decision, ReductionTree},
        mixed::Mixed,
        permute, rank,
        subspace::annihilator,
    },
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanCut {
    pub mask: u32,
    pub rank: usize,
    pub live: Vec<u32>,
    pub forms: Vec<u32>,
    /// Coordinates in the sorted concise quotient.
    pub cover: Option<(usize, u32)>,
}
impl Capacity {
    fn active(&self) -> (u32, usize, Vec<u32>) {
        let h = self.forms[1];
        let k = contraction(&self.root, self.axis, h);
        let live = (1..self.bounds.len() as u32)
            .filter(|&x| hits(h, x) && self.upper(x) > 0)
            .collect();
        (h, k, live)
    }

    /// The active terms number at least rank(T(h)). Their factors all
    /// lie in span(live), even if some occur repeatedly. Killing the whole
    /// span therefore leaves at most cap - rank(T(h)) terms.
    pub fn span_cut(&self, tree: &ReductionTree, cover: bool) -> Option<SpanCut> {
        self.span_cut_until(tree, cover, || false)
    }

    /// Check cancellation before starting another quotient search.
    pub fn span_cut_until(
        &self,
        tree: &ReductionTree,
        cover: bool,
        stop: impl FnMut() -> bool,
    ) -> Option<SpanCut> {
        self.span_bound(tree, cover, false, stop)
    }

    /// Check just the projected tensor with the affine coset bound.
    /// Keep the original search mode unchanged for archived certificates.
    pub fn span_cosets(&self, tree: &ReductionTree) -> Option<SpanCut> {
        self.span_bound(tree, false, true, || false)
    }

    fn span_bound(
        &self,
        tree: &ReductionTree,
        cover: bool,
        cosets: bool,
        mut stop: impl FnMut() -> bool,
    ) -> Option<SpanCut> {
        if stop() {
            return None;
        }
        let (mask, k, live) = self.active();
        let goal = self.cap.checked_sub(k)?;
        let n = self.root.dims[self.axis];
        if k == 0 || live.is_empty() || live.len() >= 1 << (n - 1) {
            return None;
        }
        let forms = annihilator(n, &live);
        if forms.is_empty() {
            return None;
        }
        debug_assert_eq!(rank(forms.iter().copied()) + rank(live.iter().copied()), n);
        debug_assert!(forms.iter().all(|&h| live.iter().all(|&v| !hits(h, v))));
        let mut maps = self.root.dims.map(|m| (0..m).map(|i| 1 << i).collect());
        maps[self.axis] = forms.clone();
        let block = concise(&transform(&self.root, &maps))?;
        let mut order = [0, 1, 2];
        order.sort_by_key(|&a| block.tensor.dims[a]);
        let q = permute(&block.tensor, order);
        let mut cut = SpanCut {
            mask,
            rank: k,
            live,
            forms,
            cover: None,
        };
        if cosets {
            return (tree.inspect_cosets(&q, goal).decision == Decision::Excluded).then_some(cut);
        }
        match tree.inspect(&q, goal).decision {
            Decision::Excluded => return Some(cut),
            Decision::VerifiedModel(_) => return None,
            Decision::Unresolved => {}
        }
        if !cover || goal == 0 {
            return None;
        }
        // Each nonzero mask on a concise mode gives a complete cover.
        // Prefer the projected axis, then the other small modes.
        let mut axes = [0, 1, 2];
        axes.sort_by_key(|&a| order[a] != self.axis);
        for axis in axes {
            let m = q.dims[axis];
            if !(2..=7).contains(&m) {
                continue;
            }
            let mut masks = (1..1 << m)
                .map(|h| (contraction(&q, axis, h), h))
                .collect::<Vec<_>>();
            masks.sort_unstable();
            for (_, h) in masks.into_iter().take(3) {
                if stop() {
                    return None;
                }
                let plan = Mixed::fixed(&q, &[(axis, h)])?;
                let mut complete = true;
                for i in 0..plan.branches() {
                    if stop() {
                        return None;
                    }
                    if !plan
                        .child(i)
                        .is_some_and(|t| tree.inspect(&t, goal - 1).decision == Decision::Excluded)
                    {
                        complete = false;
                        break;
                    }
                }
                if complete {
                    cut.cover = Some((axis, h));
                    return Some(cut);
                }
            }
        }
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_factors_and_unproved_directions() {
        let mut t = TensorF2::zero([3, 4, 4]);
        for i in 0..4 {
            t.toggle([[1, 1, 2, 4][i], 1 << i, 1 << i]);
        }
        let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let tree = ReductionTree {
            config: Default::default(),
        };
        for cap in [3, 4] {
            let mut table = Capacity::new(&p, cap).unwrap();
            assert!(table.span_cut(&tree, true).is_none());
            for i in 0..p.branches() {
                if p.kernel(i) != Some(1)
                    && tree.inspect(&p.child(i).unwrap(), cap - 1).decision == Decision::Excluded
                {
                    assert!(table.record(&p, i, cap - 1));
                }
            }
            let proof = table.span_cut(&tree, true);
            assert_eq!(proof.is_some(), cap == 3);
            if let Some(c) = proof {
                assert_eq!(c.rank, 2);
                assert_eq!(c.live, [1]);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TightCut {
    pub mask: u32,
    pub live: Vec<u32>,
    pub bases: usize,
    pub residuals: usize,
}
impl Capacity {
    /// At equality, each surviving direction occurs exactly once. Enumerate
    /// every ordered basis of the column space. Its coordinates uniquely
    /// determine the other factors. Any inconclusive residual blocks the cut.
    ///
    /// Optional pairs (branch index, child table) supply exclusions in a
    /// different mode. As with record(), each exclusion must be established.
    pub fn tight_cut(&self, tree: &ReductionTree, rows: &[(usize, Capacity)]) -> Option<TightCut> {
        self.tight_cut_until(tree, rows, || false)
    }

    /// Same rank limit as tight_cut, with cooperative cancellation.
    pub fn tight_cut_until(
        &self,
        tree: &ReductionTree,
        rows: &[(usize, Capacity)],
        stop: impl FnMut() -> bool,
    ) -> Option<TightCut> {
        self.enumerate_tight(tree, rows, 3, stop)
    }

    /// Opt in to the 20,160 ordered bases of a rank-four contraction.
    /// Cancellation discards the whole partial proof.
    pub fn tight_cut_extended(
        &self,
        tree: &ReductionTree,
        rows: &[(usize, Capacity)],
        stop: impl FnMut() -> bool,
    ) -> Option<TightCut> {
        self.enumerate_tight(tree, rows, 4, stop)
    }

    fn enumerate_tight(
        &self,
        tree: &ReductionTree,
        rows: &[(usize, Capacity)],
        max_rank: usize,
        mut stop: impl FnMut() -> bool,
    ) -> Option<TightCut> {
        use crate::tensor_f2::reduce::{mixed::project, ones, pencil::transpose, subspace::matrix};
        let (mask, k, live) = self.active();
        if !(1..=max_rank).contains(&k)
            || live.len() != k
            || live.iter().any(|&v| self.upper(v) != 1)
        {
            return None;
        }
        let goal = self.cap.checked_sub(k)?;
        let axis = self.axis;
        let order = [axis, (axis + 1) % 3, (axis + 2) % 3];
        let t = permute(&self.root, order);
        let cols = transpose(&matrix(&t, mask), t.dims[2]);
        let mut span = vec![0];
        for &v in &cols {
            if !span.contains(&v) {
                for j in 0..span.len() {
                    span.push(v ^ span[j]);
                }
            }
        }
        assert_eq!(span.len(), 1 << k);
        let mut filters = vec![];
        let p = Mixed::fixed(&self.root, &[(axis, mask)])?;
        for (i, row) in rows {
            let x = p.kernel(*i)?;
            if row.axis == axis || row.cap < self.cap - 1 || !live.contains(&x) {
                continue;
            }
            let mut dims = self.root.dims;
            dims[axis] -= 1;
            // Full support keeps the coordinate selection on both other
            // axes equal to the identity. Never compare sorted images here.
            if row.root.dims == dims && project(&self.root, axis, mask, *i)?.tensor == row.root {
                filters.push((x, row));
            }
        }
        let mut cut = TightCut {
            mask,
            live,
            bases: 0,
            residuals: 0,
        };
        let n = span.len() - 1;
        'basis: for mut code in 0..n.pow(k as u32) {
            if (k < 4 || code % 64 == 0) && stop() {
                return None;
            }
            let mut vs = [0u32; 4];
            for v in &mut vs[..k] {
                *v = span[1 + code % n];
                code /= n;
            }
            if rank(vs[..k].iter().copied()) != k {
                continue;
            }
            cut.bases += 1;
            let mut ws = [0u32; 4];
            for (j, &col) in cols.iter().enumerate() {
                let bits = (0..1u32 << k).find(|&m| ones(m).fold(0, |s, i| s ^ vs[i]) == col)?;
                for i in ones(bits) {
                    ws[i] |= 1 << j;
                }
            }
            let mut residual = self.root.clone();
            for (j, &x) in cut.live.iter().enumerate() {
                let mut term = [x, vs[j], ws[j]];
                term.rotate_right(axis);
                // After killing y, each x != y is still nonzero over F2.
                if filters
                    .iter()
                    .any(|&(y, row)| x != y && row.upper(term[row.axis]) == 0)
                {
                    continue 'basis;
                }
                residual.toggle(term);
            }
            debug_assert_eq!(contraction(&residual, axis, mask), 0);
            cut.residuals += 1;
            if k == 4
                && crate::tensor_f2::koszul::residual_k1(
                    &permute(&residual, order),
                    mask.trailing_zeros() as usize,
                    goal,
                )
            {
                continue;
            }
            let q = concise(&residual)?;
            if tree.inspect(&q.tensor, goal).decision != Decision::Excluded {
                return None;
            }
        }
        (!stop() && cut.bases == [0, 1, 6, 168, 20160][k]).then_some(cut)
    }
}
#[cfg(test)]
mod tight_tests {
    use super::*;
    #[test]
    fn rank_four_checks_every_basis_and_rejects_partial_proofs() {
        let tree = ReductionTree {
            config: Default::default(),
        };
        let mut t = TensorF2::zero([5; 3]);
        for i in 0..5 {
            t.toggle([1 << i; 3]);
        }
        for axis in 0..3 {
            let plan = Mixed::fixed(&t, &[(axis, 30)]).unwrap();
            for cap in [4, 5] {
                let mut table = Capacity::new(&plan, cap).unwrap();
                for i in 0..plan.branches() {
                    let g = if plan.kernel(i).unwrap().is_power_of_two() {
                        cap - 2
                    } else {
                        cap - 1
                    };
                    assert_eq!(
                        tree.inspect(&plan.child(i).unwrap(), g).decision,
                        Decision::Excluded
                    );
                    assert!(table.record(&plan, i, g));
                }
                assert!(table.tight_cut(&tree, &[]).is_none());
                assert!(table.tight_cut_extended(&tree, &[], || true).is_none());
                let proof = table.tight_cut_extended(&tree, &[], || false);
                if cap == 4 {
                    assert_eq!(proof.unwrap().bases, 20160);
                } else {
                    assert!(proof.is_none());
                }
            }
        }
    }
    #[test]
    fn exact_bases_and_missing_premises() {
        let tree = ReductionTree {
            config: Default::default(),
        };
        for axis in 0..3 {
            let mut t = TensorF2::zero([4, 4, 4]);
            for i in 0..4 {
                t.toggle([1 << i; 3]);
            }
            let p = Mixed::fixed(&t, &[(axis, 7)]).unwrap();
            for cap in [3, 4] {
                let mut c = Capacity::new(&p, cap).unwrap();
                for i in 0..p.branches() {
                    let g = if p.kernel(i).unwrap().is_power_of_two() {
                        cap - 2
                    } else {
                        cap - 1
                    };
                    assert_eq!(
                        tree.inspect(&p.child(i).unwrap(), g).decision,
                        Decision::Excluded
                    );
                    assert!(c.record(&p, i, g));
                }
                let mut calls = 0;
                assert!(
                    c.tight_cut_until(&tree, &[], || {
                        calls += 1;
                        calls > 30
                    })
                    .is_none()
                );
                assert!(c.span_cut_until(&tree, true, || true).is_none());
                let proof = c.tight_cut(&tree, &[]);
                if cap == 4 {
                    assert!(proof.is_none());
                } else {
                    let cut = proof.unwrap();
                    assert_eq!((cut.bases, cut.residuals), (168, 168));
                    c.bounds[1] = None;
                    assert!(c.tight_cut(&tree, &[]).is_none());
                }
            }
        }
    }
}
