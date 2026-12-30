//! Deductions from a single contraction and established one-step exclusions.
//! The caller supplies only unrestricted premises via Capacity::record.
//! Rebuild the table from those premises before replaying either rule.
use super::{Capacity, contraction, hits};
use crate::tensor_f2::{
    TensorF2,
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
                let plan = Mixed::fixed(&q, &[(axis, h)])?;
                if (0..plan.branches()).all(|i| {
                    plan.child(i)
                        .is_some_and(|t| tree.inspect(&t, goal - 1).decision == Decision::Excluded)
                }) {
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
