//! Propagate unrestricted two-step exclusions in the original coordinates.
//! No inference here is exported as an unconditional child exclusion.
mod profile;
pub use profile::TripleReport;
use super::{Mixed, hits, ones, permute, rank};
use crate::tensor_f2::reduce::mixed::project;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CrossCut {
    pub axis: usize,
    pub required: usize,
    pub available: usize,
    pub rule: &'static str,
}

struct Side {
    axis: usize,
    mask: u32,
    keys: Vec<u32>,
    upper: Vec<usize>,
    // Columns of the opposite contraction in this side's coordinates.
    cols: Vec<u32>,
    k: usize,
}

impl Side {
    fn new(plan: &Mixed, other: &Mixed, cap: usize) -> Option<Self> {
        let (axis, mask, _) = plan.stages()[0];
        let (b, h, _) = other.stages()[0];
        let t = permute(&plan.root, [b, 3 - axis - b, axis]);
        let cols: Vec<u32> = (0..t.dims[1])
            .map(|j| ones(h).fold(0, |row, i| row ^ t.bits[i * t.dims[1] + j]))
            .collect();
        let k = rank(cols.iter().copied());
        let keys = (0..plan.branches())
            .map(|i| plan.kernel(i))
            .collect::<Option<_>>()?;
        Some(Self {
            axis,
            mask,
            keys,
            upper: vec![cap; plan.branches()],
            cols,
            k,
        })
    }

    fn projected(&self, x: u32) -> usize {
        rank(self.cols.iter().copied().chain([x])) - 1
    }

    fn conflict(&self, rule: &'static str, required: usize, available: usize) -> Option<CrossCut> {
        (available < required).then_some(CrossCut {
            axis: self.axis,
            rule,
            required,
            available,
        })
    }

    // Rank one alone does not force a unique term. The opposite mask must
    // also have total multiplicity at most one. Over F2 each nonzero
    // column is then the same factor u, and its positions determine w.
    fn forced_one(&self, other: &Self, closed: impl Fn(usize, usize) -> bool) -> Option<CrossCut> {
        if self.k != 1 || other.upper.iter().sum::<usize>() != 1 {
            return None;
        }
        let j = other.upper.iter().position(|&n| n == 1)?;
        let u = self.cols.iter().copied().find(|&v| v != 0)?;
        let active = hits(self.mask, u);
        let mut available = 0;
        for (i, &x) in self.keys.iter().enumerate() {
            let count = if active && x == u {
                let Some(rest) = self.upper[i].checked_sub(1) else {
                    return self.conflict("forbidden_factor", 1, 0);
                };
                rest
            } else {
                self.upper[i]
            };
            // Only distinct terms need an open edge. Test this after
            // removing the unique summand from the count.
            if !closed(i, j) {
                available += count;
            }
        }
        let required = rank(other.cols.iter().zip(&self.cols).map(|(&v, &w)| {
            if active && w != 0 {
                v ^ other.keys[j]
            } else {
                v
            }
        }));
        self.conflict("forced_residual", required, available)
    }

    fn propagate(
        &mut self,
        other: &Self,
        closed: impl Fn(usize, usize) -> bool,
    ) -> Result<bool, CrossCut> {
        if let Some(c) = self.forced_one(other, &closed) {
            return Err(c);
        }
        let mut changed = false;
        let mut unforced = 0;
        for i in 0..self.keys.len() {
            if self.upper[i] == 0 {
                continue;
            }
            let mut available = 0;
            for (j, &m) in other.upper.iter().enumerate() {
                if !closed(i, j) {
                    available += m;
                }
                if available >= self.k {
                    break;
                }
            }
            if available >= self.k {
                unforced += self.upper[i];
                continue;
            }
            // All opposite-active terms except possibly the very same
            // summand require an open edge. A repeated factor has no exception.
            let upper = usize::from(available >= self.projected(self.keys[i]));
            changed |= self.upper[i] > upper;
            self.upper[i] = self.upper[i].min(upper);
        }
        let total = self.upper.iter().sum();
        if let Some(c) = self.conflict("contraction", other.k, total) {
            return Err(c);
        }
        // Every forced term is opposite-active. Quotient out the span of
        // all live opposite directions and count only unforced terms.
        let live = other
            .keys
            .iter()
            .zip(&other.upper)
            .filter_map(|(&x, &m)| (m > 0).then_some(x));
        let needed = rank(live.clone().chain(other.cols.iter().copied())) - rank(live);
        if let Some(c) = self.conflict("forced", needed, unforced) {
            return Err(c);
        }
        Ok(changed)
    }
}

// T5: if m copies of a factor existed, any further projection would
// have rank at most cap-m. A negative remainder refutes the assumption.
fn residual_room(cap: usize, m: usize, lower: usize) -> Option<usize> {
    cap.checked_sub(m)?.checked_sub(lower)
}

struct Grid {
    outer: Side,
    inner: Side,
    closed: Vec<bool>,
    stride: usize,
}
impl Grid {
    fn build(
        plan: &Mixed,
        cap: usize,
        excluded: impl FnMut(usize, usize) -> bool,
        stop: &mut impl FnMut() -> bool,
    ) -> Option<Self> {
        Self::build_with(plan, cap, excluded, stop, None)
    }
    fn build_with(
        plan: &Mixed,
        cap: usize,
        mut excluded: impl FnMut(usize, usize) -> bool,
        stop: &mut impl FnMut() -> bool,
        pullback: Option<&super::ReductionTree>,
    ) -> Option<Self> {
        let &[(a, h, _), (b, g, _)] = plan.stages() else {
            return None;
        };
        if a == b || cap < 2 || cap > 1024 || plan.branches() > 1 << 18 {
            return None;
        }
        let first = plan.first()?;
        let second = Mixed::fixed(&plan.root, &[(b, g)])?;
        let mut outer = Side::new(&first, &second, cap)?;
        let mut inner = Side::new(&second, &first, cap)?;
        let stride = first.branches();
        let mut closed = vec![false; plan.branches()];
        for i in 0..stride {
            if stop() {
                return None;
            }
            let block = project(&plan.root, a, h, i)?;
            let reduced = block.tensor.dims[b] != plan.root.dims[b];
            let translated = if reduced {
                let Some(tree) = pullback else { continue };
                Some(profile::pullback(&block, b, g, cap, tree)?)
            } else {
                assert!(
                    block.lift[b]
                        .iter()
                        .copied()
                        .eq((0..plan.root.dims[b]).map(|j| 1u32 << j))
                );
                None
            };
            for j in 0..second.branches() {
                let cut = if let Some((ids, outside)) = &translated {
                    match ids[inner.keys[j] as usize] {
                        Some(Some(k)) => excluded(i, k),
                        Some(None) => false,
                        None => *outside,
                    }
                } else {
                    excluded(i, j)
                };
                if !cut {
                    continue;
                }
                closed[i + stride * j] = true;
                let lb = cap - 1;
                if residual_room(cap, 2, lb).is_none() {
                    outer.upper[i] = outer.upper[i].min(1);
                    inner.upper[j] = inner.upper[j].min(1);
                }
            }
        }
        Some(Self {
            outer,
            inner,
            closed,
            stride,
        })
    }
    fn propagate(&mut self, stop: &mut impl FnMut() -> bool) -> Option<CrossCut> {
        loop {
            if stop() {
                return None;
            }
            let mut changed = match self
                .outer
                .propagate(&self.inner, |i, j| self.closed[i + self.stride * j])
            {
                Err(c) => return Some(c),
                Ok(v) => v,
            };
            changed |= match self
                .inner
                .propagate(&self.outer, |j, i| self.closed[i + self.stride * j])
            {
                Err(c) => return Some(c),
                Ok(v) => v,
            };
            if !changed {
                return None;
            }
        }
    }
}

impl Mixed {
    /// Each true entry must certify that the unrestricted double quotient
    /// at (outer, inner) has rank greater than cap-2. Missing entries are
    /// unknown. Replay this inference from the same plan and proved cells.
    pub fn cross_cut(
        &self,
        cap: usize,
        excluded: impl FnMut(usize, usize) -> bool,
        mut stop: impl FnMut() -> bool,
    ) -> Option<CrossCut> {
        Grid::build(self, cap, excluded, &mut stop)?.propagate(&mut stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_f2::TensorF2;
    #[test]
    fn unique_term_respects_zero_capacity_and_inactive_factors() {
        let mut a = Side {
            axis: 0,
            mask: 1,
            keys: vec![1, 3],
            upper: vec![0, 1],
            cols: vec![1, 0],
            k: 1,
        };
        let mut b = Side {
            axis: 1,
            mask: 1,
            keys: vec![1, 3],
            upper: vec![1, 0],
            cols: vec![1, 0],
            k: 1,
        };
        assert_eq!(
            a.forced_one(&b, |_, _| false).unwrap().rule,
            "forbidden_factor"
        );
        b.upper[1] = 1;
        assert_eq!(a.forced_one(&b, |_, _| false), None);
        b.upper[1] = 0;
        a.cols[0] = 2;
        assert_eq!(a.forced_one(&b, |_, _| false), None);
        a.cols[0] = 1;
        a.upper[0] = 1;
        assert_eq!(a.forced_one(&b, |_, _| true), None);
    }

    #[test]
    fn negative_room_is_not_a_zero_capacity() {
        assert_eq!(residual_room(20, 2, 19), None);
        assert_eq!(residual_room(20, 2, 18), Some(0));
    }
    #[test]
    fn dimension_loss_keeps_the_whole_row_unknown() {
        let mut t = TensorF2::zero([3; 3]);
        for i in 0..3 {
            t.toggle([1 << i; 3]);
        }
        let p = Mixed::fixed(&t, &[(0, 1), (1, 1)]).unwrap();
        let grid = Grid::build(
            &p,
            3,
            |i, _| {
                assert_ne!(i, 0);
                true
            },
            &mut || false,
        )
        .unwrap();
        assert!((0..4).all(|j| !grid.closed[grid.stride * j]));
        assert!(p.cross_cut(3, |_, _| panic!(), || true).is_none());
    }
    #[test]
    fn known_covers_survive_either_order_and_nonstandard_stride() {
        let mut t = TensorF2::zero([3, 4, 4]);
        for term in [[1, 1, 1], [1, 2, 2], [2, 4, 4], [4, 8, 8]] {
            t.toggle(term);
        }
        for (a, b) in [(0, 1), (1, 0)] {
            for h in 1..1 << t.dims[a] {
                for g in 1..1 << t.dims[b] {
                    let p = Mixed::fixed(&t, &[(a, h), (b, g)]).unwrap();
                    let stride = p.first().unwrap().branches();
                    // Flattening ranks alone give independent premises.
                    let cut = p.cross_cut(
                        4,
                        |i, j| {
                            p.child(i + stride * j)
                                .is_some_and(|q| q.dims.iter().any(|&n| n > 2))
                        },
                        || false,
                    );
                    assert_eq!(cut, None);
                }
            }
        }
    }
}
