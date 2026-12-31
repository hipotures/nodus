//! Multiplicity constraints for unrestricted binary tensor rank.
//!
//! If T has at most r terms, the number n[x] using a nonzero factor x
//! satisfies `n[x] <= r - rank(T/<x>)`. For every dual form h the sum of
//! n[x] over h(x)=1 is at least the matrix rank of T(h). Both inequalities
//! apply simultaneously, even to quotient bounds from different covers.
mod cross;
mod residual;
mod sweep;
use super::{
    TensorF2,
    adaptive::{Decision, ReductionTree},
    mixed::Mixed,
    ones, permute, rank,
};
pub use cross::{CrossCut, TripleReport};
pub use residual::{SpanCut, TightCut};

/// Reference to an exclusion of a one-step quotient at the indicated cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exclusion {
    pub mask: u32,
    pub index: usize,
    pub kernel: u32,
    pub cap: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub mask: u32,
    pub rank: usize,
    pub premises: Vec<Exclusion>,
}

pub(super) fn contraction(t: &TensorF2, axis: usize, h: u32) -> usize {
    let v = permute(t, [axis, (axis + 1) % 3, (axis + 2) % 3]);
    let b = v.dims[1];
    rank((0..b).map(|j| ones(h).fold(0, |row, i| row ^ v.bits[i * b + j])))
}

impl Cut {
    /// Check the inference against a particular one-step plan. The caller
    /// must establish every referenced unrestricted child exclusion. Missing
    /// directions retain the full cap, and duplicate kernels are invalid.
    pub fn check(
        &self,
        plan: &Mixed,
        cap: usize,
        mut excluded: impl FnMut(&Mixed, &Exclusion) -> bool,
    ) -> bool {
        let &[(axis, _, bits)] = plan.stages() else {
            return false;
        };
        if bits >= 16 || self.mask == 0 || self.mask as usize >= 2 * plan.branches() {
            return false;
        }
        if self.rank != contraction(&plan.root, axis, self.mask) {
            return false;
        }
        let mut seen = vec![false; 2 * plan.branches()];
        let mut sum = 0usize;
        let mut sources = std::collections::BTreeMap::new();
        for e in &self.premises {
            let Some(source) = sources
                .entry(e.mask)
                .or_insert_with(|| Mixed::fixed(&plan.root, &[(axis, e.mask)]))
                .as_ref()
            else {
                return false;
            };
            // Verify by deleting the pivot, independently of kernel reconstruction.
            let low = (1u32 << e.mask.trailing_zeros()) - 1;
            let index = (e.kernel & low) | ((e.kernel >> 1) & !low);
            if e.kernel as usize >= seen.len()
                || index as usize != e.index
                || !hits(e.mask, e.kernel)
                || !hits(self.mask, e.kernel)
                || std::mem::replace(&mut seen[e.kernel as usize], true)
                || !excluded(source, e)
            {
                return false;
            }
            if e.cap < cap {
                sum = sum.saturating_add(cap - e.cap - 1);
            }
        }
        let unknown = plan.branches() - self.premises.len();
        self.rank > cap || sum.saturating_add(unknown.saturating_mul(cap)) < self.rank
    }
}

fn hits(mask: u32, x: u32) -> bool {
    (mask & x).count_ones() % 2 == 1
}

/// Local to one concise tensor, axis and cap. At most 16 coordinates and
/// 256 candidate forms. The latter limit only affects pivot selection.
#[derive(Clone)]
pub struct Capacity {
    root: TensorF2,
    axis: usize,
    cap: usize,
    bounds: Vec<Option<Exclusion>>,
    forms: Vec<u32>,
}
impl Capacity {
    pub fn new(plan: &Mixed, cap: usize) -> Option<Self> {
        let &[(axis, h, bits)] = plan.stages() else {
            return None;
        };
        if bits >= 16 {
            return None;
        }
        Some(Self {
            root: plan.root.clone(),
            axis,
            cap,
            bounds: vec![None; 2 * plan.branches()],
            forms: vec![0, h],
        })
    }

    /// Register only an established unrestricted exclusion. A search limit,
    /// prefix-specific failure or missing result supplies no such premise.
    /// Returns false for a foreign scope or malformed branch. Repetitions
    /// of the same kernel only strengthen its existing bound.
    pub fn record(&mut self, plan: &Mixed, index: usize, cap: usize) -> bool {
        let Some(kernel) = plan.kernel(index) else {
            return false;
        };
        let (axis, mask, _) = plan.stages()[0];
        if axis != self.axis || plan.root != self.root {
            return false;
        }
        if self.forms.len() < 256 && !self.forms.contains(&mask) {
            for j in 0..self.forms.len() {
                self.forms.push(self.forms[j] ^ mask)
            }
        }
        let slot = &mut self.bounds[kernel as usize];
        if slot.is_none_or(|old| old.cap < cap) {
            *slot = Some(Exclusion {
                mask,
                index,
                kernel,
                cap,
            });
        }
        true
    }

    fn upper(&self, x: u32) -> usize {
        self.bounds[x as usize].map_or(self.cap, |e| {
            self.cap.saturating_sub(e.cap).saturating_sub(1)
        })
    }

    /// Try the most constrained contraction in the sampled dual span.
    /// Recheck a quotient only if its direction can still carry the forced
    /// multiplicity. After partial success, recompute that multiplicity.
    pub fn refine(
        &mut self,
        budget: usize,
        excluded: impl FnMut(&Mixed, usize, usize) -> bool,
    ) -> Option<Cut> {
        self.search(budget, false, excluded)
    }

    /// Also visit sparse ordinary branches at cap r-1. A nested cover
    /// can tighten its own multiplicities even when the outer contraction
    /// forces just one term. Each success must exclude the whole quotient.
    pub fn refine_nested(
        &mut self,
        budget: usize,
        excluded: impl FnMut(&Mixed, usize, usize) -> bool,
    ) -> Option<Cut> {
        self.search(budget, true, excluded)
    }

    fn search(
        &mut self,
        mut budget: usize,
        nested: bool,
        mut excluded: impl FnMut(&Mixed, usize, usize) -> bool,
    ) -> Option<Cut> {
        let (k, h) = self
            .forms
            .iter()
            .skip(1)
            .map(|&h| {
                let p = (1..self.bounds.len() as u32)
                    .filter(|&x| hits(h, x) && self.upper(x) > 0)
                    .count();
                let k = contraction(&self.root, self.axis, h);
                (p, std::cmp::Reverse(k), h)
            })
            .min()
            .map(|(_, std::cmp::Reverse(k), h)| (k, h))?;
        let plan = Mixed::fixed(&self.root, &[(self.axis, h)])?;
        let xs: Vec<_> = (0..plan.branches())
            .map(|i| plan.kernel(i).unwrap())
            .collect();
        let mut tried = vec![0; xs.len()];
        loop {
            // If all counts were at most m-1, their sum would be too small.
            let forced = (1..=k).find(|&m| {
                k <= self.cap && xs.iter().map(|&x| self.upper(x).min(m)).sum::<usize>() >= k
            });
            let Some(m) = forced else {
                return Some(Cut {
                    mask: h,
                    rank: k,
                    premises: xs.iter().filter_map(|&x| self.bounds[x as usize]).collect(),
                });
            };
            // Ordinary width-one covers can also benefit from an inner cut.
            if m == 1 && !nested && xs.iter().filter(|&&x| self.upper(x) > 0).count() != 1 {
                return None;
            }
            let i = xs
                .iter()
                .enumerate()
                .position(|(i, &x)| tried[i] < m && self.upper(x) >= m)?;
            budget = budget.checked_sub(1)?;
            tried[i] = m;
            let cap = self.cap.checked_sub(m)?;
            if excluded(&plan, i, cap) {
                assert!(self.record(&plan, i, cap));
            }
        }
    }

    /// Use the normal algebraic reducer for fresh quotient checks.
    pub fn inspect(&mut self, tree: &ReductionTree, budget: usize) -> Option<Cut> {
        self.refine(budget, |plan, i, cap| {
            plan.child(i)
                .is_some_and(|t| tree.inspect(&t, cap).decision == Decision::Excluded)
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::tensor_f2::reduce::flattenings;
    fn repeated() -> TensorF2 {
        let mut t = TensorF2::zero([4, 5, 4]);
        for i in 0..3 {
            t.toggle([if i < 2 { 5 } else { 6 }, (1 << i) | 16, (1 << i) | 8]);
        }
        t
    }

    #[test]
    fn nested_unit_multiplicity_requires_every_branch() {
        let t = TensorF2 {
            dims: [2, 2, 2],
            bits: vec![1, 0, 0, 2],
        };
        let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let mut c = Capacity::new(&p, 1).unwrap();
        assert!(c.refine(2, |_, _, _| unreachable!()).is_none());
        let prove = |plan: &Mixed, i: usize, g: usize| flattenings(&plan.child(i).unwrap())[2] > g;
        assert!(c.refine_nested(1, prove).is_none());
        assert!(c.refine_nested(1, |_, _, _| false).is_none());
        let cut = c.refine_nested(1, prove).unwrap();
        assert!(cut.check(&p, 1, |q, e| prove(q, e.index, e.cap)));
        let mut sat = Capacity::new(&p, 2).unwrap();
        assert!(sat.refine_nested(4, prove).is_none());
    }

    #[test]
    fn repeated_factor_and_corrupted_cuts() {
        let t = repeated();
        let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let tree = ReductionTree {
            config: Default::default(),
        };
        let mut c = Capacity::new(&p, 2).unwrap();
        assert!(!c.record(&p, 2, 1));
        assert!(!c.record(&Mixed::fixed(&t, &[(1, 1)]).unwrap(), 1, 1));
        let other = Mixed::fixed(&TensorF2::symmetric(2), &[(0, 1)]).unwrap();
        assert!(!c.record(&other, 1, 1));
        for _ in 0..3 {
            assert!(c.record(&p, 1, 1));
        }
        assert!(c.inspect(&tree, 0).is_none());
        assert!(c.refine(1, |_, _, _| false).is_none());
        let cut = c.inspect(&tree, 1).unwrap();
        let verify = |x: &Cut| {
            x.check(&p, 2, |plan, e| {
                tree.inspect(&plan.child(e.index).unwrap(), e.cap).decision == Decision::Excluded
            })
        };
        assert!(verify(&cut));
        assert_eq!(cut.rank, 2);
        assert_eq!(cut.premises[0].cap, 0);
        assert!(!cut.check(&p, 2, |_, _| false));
        for i in 0..6 {
            let mut bad = cut.clone();
            match i {
                0 => bad.rank += 1,
                1 => {
                    bad.premises.pop();
                }
                2 => bad.premises.push(bad.premises[0]),
                3 => bad.premises[0].kernel ^= 1,
                4 => bad.premises[0].cap += 1,
                _ => bad.premises[0].index = usize::MAX,
            }
            assert!(!verify(&bad));
        }
        let mut c = Capacity::new(&p, 3).unwrap();
        assert!(c.record(&p, 1, 2));
        assert!(c.inspect(&tree, 4).is_none());
    }

    #[test]
    fn two_partial_covers_force_an_empty_contraction() {
        // All three matrix slices have rank two.
        let t = TensorF2 {
            dims: [2; 3],
            bits: vec![1, 2, 2, 3],
        };
        let a = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let b = Mixed::fixed(&t, &[(0, 2)]).unwrap();
        let mut table = Capacity::new(&a, 2).unwrap();
        assert!(table.record(&a, 0, 1));
        assert!(table.refine(0, |_, _, _| unreachable!()).is_none());
        assert!(table.record(&b, 0, 1));
        let cut = table.refine(0, |_, _, _| unreachable!()).unwrap();
        assert_eq!((cut.mask, cut.rank), (3, 2));
        assert!(
            cut.check(&a, 2, |p, e| flattenings(&p.child(e.index).unwrap())[2]
                > e.cap)
        );
        assert!(!cut.check(&a, usize::MAX, |_, _| true));
    }

    #[test]
    fn wide_modes_and_permuted_planted_factors() {
        let mut wide = TensorF2::zero([32; 3]);
        for i in 0..32 {
            wide.toggle([1 << i; 3])
        }
        let p = Mixed::fixed(&wide, &[(2, 1 << 31)]).unwrap();
        assert_eq!(p.kernel(0), Some(1 << 31));
        assert_eq!(p.kernel(p.branches() - 1), Some(u32::MAX));
        assert!(Capacity::new(&p, 32).is_none());
        for axis in 0..3 {
            let t = permute(
                &repeated(),
                [(3 - axis) % 3, (4 - axis) % 3, (5 - axis) % 3],
            );
            let p = Mixed::fixed(&t, &[(axis, 1)]).unwrap();
            let mut table = Capacity::new(&p, 3).unwrap();
            assert!(table.record(&p, 1, 2));
            assert!(
                table
                    .inspect(
                        &ReductionTree {
                            config: Default::default()
                        },
                        4
                    )
                    .is_none()
            );
        }
    }

    #[test]
    fn compact_kernel_and_two_stage_indexing() {
        let t = repeated();
        for axis in 0..3 {
            for mask in 1..8 {
                let Some(p) = Mixed::fixed(&t, &[(axis, mask)]) else {
                    continue;
                };
                for i in 0..p.branches() {
                    let x = p.kernel(i).unwrap();
                    assert!(hits(mask, x));
                    let bit = mask.trailing_zeros();
                    let low = (1 << bit) - 1;
                    assert_eq!((x & low) | ((x >> 1) & !low), i as u32);
                }
                for b in 0..3 {
                    let Some(pair) = Mixed::fixed(&t, &[(axis, mask), (b, 4)]) else {
                        continue;
                    };
                    assert!(pair.kernel(0).is_none());
                    for i in 0..p.branches() {
                        let Some(next) = pair.second(i) else {
                            assert!(pair.child(i).is_none());
                            continue;
                        };
                        for j in 0..next.branches() {
                            assert_eq!(pair.image(i + p.branches() * j), next.image(j));
                        }
                    }
                }
            }
        }
    }

    // Exercise partial covers against independent exact ranks. The tested
    // mode has dimension two, so each quotient is an ordinary matrix.
    pub(in crate::tensor_f2::reduce) fn oracle(t: &TensorF2, d: usize) {
        let Some(p) = Mixed::fixed(t, &[(0, 1)]) else {
            return;
        };
        let q = Mixed::fixed(t, &[(0, 2)]).unwrap();
        let exact = |plan: &Mixed, i: usize| {
            flattenings(&plan.child(i).unwrap())
                .into_iter()
                .max()
                .unwrap()
        };
        let rows = [(&p, 0), (&q, 0), (&q, 1)].map(|(plan, i)| (plan, i, exact(plan, i)));
        for cap in d - 1..=d {
            for subset in 0..8 {
                let mut c = Capacity::new(&p, cap).unwrap();
                for (j, &(plan, i, r)) in rows.iter().enumerate() {
                    if subset >> j & 1 == 1 && r >= cap {
                        assert!(c.record(plan, i, cap - 1));
                    }
                }
                if let Some(cut) = c.refine(4, |plan, i, g| exact(plan, i) > g) {
                    assert!(d > cap);
                    assert!(cut.check(&p, cap, |plan, e| exact(plan, e.index) > e.cap));
                }
            }
        }
    }
}
