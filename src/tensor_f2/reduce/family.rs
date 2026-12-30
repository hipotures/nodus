//! Shared low-rank slice scan for the siblings of one substitution.
//! A child owns the exact image to which its filter applies. No caller
//! supplies an inferred bound for an unrelated tensor.
mod weights;
use super::{
    TensorF2,
    adaptive::{ReductionTree, Report, Span, insert, span_filter, threshold},
    mixed::Mixed,
};

pub struct Family<'a> {
    plan: &'a Mixed,
    goal: usize,
    scan: Option<Scan>,
}

pub struct Child<'a> {
    tensor: TensorF2,
    goal: usize,
    shared: Option<(&'a Scan, usize)>,
}

impl<'a> Family<'a> {
    /// Use for a dense traversal. For sparse probes, inspect individual images.
    pub fn new(plan: &'a Mixed, goal: usize) -> Self {
        Self {
            plan,
            goal,
            scan: Scan::new(plan),
        }
    }

    pub fn child(&self, index: usize) -> Option<Child<'_>> {
        if index >= self.plan.branches() {
            return None;
        }
        let (tensor, order) = self.plan.image(index)?;
        let shared = self.scan.as_ref().and_then(|scan| {
            let x = self.plan.kernel(index)? as usize;
            // Mixed::image sorts compact axes. The last slice space must
            // still be the image of the one traversed in the parent.
            (order[2] == 2 && tensor.dims[2] == scan.entries[x].dim).then_some((scan, x))
        });
        Some(Child {
            tensor,
            goal: self.goal,
            shared,
        })
    }
}
impl Child<'_> {
    pub fn tensor(&self) -> &TensorF2 {
        &self.tensor
    }
    pub fn into_tensor(self) -> TensorF2 {
        self.tensor
    }
    pub fn inspect(&self, tree: &ReductionTree) -> Report {
        tree.inspect_with(
            &self.tensor,
            self.goal,
            || {
                self.shared.map_or_else(
                    || span_filter(&self.tensor, self.goal),
                    |(scan, x)| scan.entries[x].span(self.goal),
                )
            },
            || {
                self.shared
                    .is_some_and(|(scan, x)| weights::excludes(scan, x, self.goal))
            },
        )
    }
}

#[derive(Clone, Default)]
struct Basis {
    rows: [u32; 32],
    rank: usize,
}
impl Basis {
    fn add(&mut self, z: u32) {
        self.rank += usize::from(insert(&mut self.rows, z));
    }
}

#[derive(Clone, Default)]
struct Entry {
    dim: usize,
    h: usize,
    extra: Vec<u32>,
}
impl Entry {
    fn span(&self, goal: usize) -> Span {
        match threshold(self.dim, goal) {
            Err(s) => s,
            Ok(need) if self.h >= need => Span::Reached(need),
            Ok(_) => Span::Excluded(self.h),
        }
    }
}

struct Scan {
    entries: Vec<Entry>,
    rows: usize,
    width: usize,
    slices: Vec<[u32; 32]>,
    low: Vec<u32>,
}
impl Scan {
    fn new(plan: &Mixed) -> Option<Self> {
        let &[(axis, mask, _)] = plan.stages() else {
            return None;
        };
        let t = &plan.root;
        let c = t.dims[2];
        if axis > 1 || c > 18 || super::LEGACY.get() {
            return None;
        }
        let (a, b) = (t.dims[1 - axis], t.dims[axis]);
        // Bound both the family table and Gray scan independently.
        if !(4..=11).contains(&b) || c < a.max(b - 1) {
            return None;
        }
        let mut slices = vec![[0u32; 32]; c];
        let mut entries = vec![Entry::default(); 1 << b];
        let mut low = vec![];
        for (index, &v) in t.bits.iter().enumerate() {
            let (i, j) = if axis == 1 {
                (index / b, index % b)
            } else {
                (index % a, index / a)
            };
            for k in super::ones(v) {
                slices[k][i] |= 1 << j;
            }
        }
        let mut common = Basis::default();
        let mut extras = vec![Basis::default(); 1 << b];
        let mut lost = vec![0u32; 1 << b];
        let mut rows = [0u32; 32];
        'matrix: for j in 1usize..1 << c {
            let delta = &slices[j.trailing_zeros() as usize];
            for i in 0..a {
                rows[i] ^= delta[i];
            }
            // Projecting along x drops the rank by one iff x belongs to
            // the row space. Only rank three needs routing to siblings.
            let mut space = [0u32; 8];
            let mut size = 1;
            for &r in &rows[..a] {
                if space[..size].contains(&r) {
                    continue;
                }
                if size == 8 {
                    continue 'matrix;
                }
                for k in 0..size {
                    space[k + size] = space[k] ^ r;
                }
                size *= 2;
            }
            let z = (j ^ (j >> 1)) as u32;
            match size {
                1 => return None, // A nonconcise root needs a separate coordinate map.
                2 | 4 => {
                    common.add(z);
                    weights::record(&mut low, z);
                    if size == 2 {
                        lost[space[1] as usize] += 1;
                    }
                }
                _ => {
                    for &x in &space[1..] {
                        if (x & mask).count_ones() & 1 == 1 {
                            extras[x as usize].add(z);
                            weights::record(&mut entries[x as usize].extra, z);
                        }
                    }
                }
            }
        }
        for index in 0..plan.branches() {
            let x = plan.kernel(index)? as usize;
            let mut all = common.clone();
            for z in extras[x].rows.into_iter().filter(|&z| z != 0) {
                all.add(z);
            }
            // The kernel consists of zero and exactly the rank-one slices
            // with row space <x>. It is contained in the common span.
            let count = lost[x] + 1;
            if !count.is_power_of_two() {
                return None;
            }
            let drop = count.ilog2() as usize;
            entries[x].dim = c.checked_sub(drop)?;
            entries[x].h = all.rank.checked_sub(drop)?;
        }
        Some(Self {
            entries,
            rows: a,
            width: b,
            slices,
            low,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(plan: &Mixed) -> (usize, usize) {
        let family = Family::new(plan, 12);
        let mut used = 0;
        let mut lost = 0;
        for i in 0..plan.branches() {
            let child = family.child(i).unwrap();
            assert_eq!(child.tensor(), &plan.child(i).unwrap());
            if let Some((scan, x)) = child.shared {
                used += 1;
                lost += usize::from(child.tensor.dims[2] < plan.root.dims[2]);
                for goal in [0, 4, 6, 7, 8, 9, 10, 12, usize::MAX] {
                    assert_eq!(
                        scan.entries[x].span(goal),
                        span_filter(child.tensor(), goal)
                    );
                }
            }
        }
        assert!(family.child(plan.branches()).is_none());
        (used, lost)
    }

    #[test]
    fn exact_spans_with_rank_loss_and_swapped_axes() {
        let mut t = TensorF2::zero([4, 5, 9]);
        for i in 0..9 {
            t.toggle([1 << (i % 4), 1 << (i % 5), 1 << i]);
        }
        for (u, axis) in [(t.clone(), 1), (super::super::permute(&t, [1, 0, 2]), 0)] {
            let p = Mixed::fixed(&u, &[(axis, 31)]).unwrap();
            let (n, drops) = check(&p);
            assert_eq!(n, 16);
            assert!(drops >= 5);
        }
    }

    #[test]
    fn compare_all_masks_and_fallbacks() {
        let mut seed = 98765u32;
        for dims in [[4, 4, 6], [4, 5, 8], [4, 5, 4], [5, 4, 6]] {
            let mut t = TensorF2::zero(dims);
            for v in &mut t.bits {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 16) & ((1 << dims[2]) - 1);
            }
            for axis in 0..2 {
                for h in 1..1 << dims[axis] {
                    if let Some(p) = Mixed::fixed(&t, &[(axis, h)]) {
                        check(&p);
                    }
                }
            }
            for stages in [&[(2, 1)][..], &[(0, 1), (1, 1)][..]] {
                let p = Mixed::fixed(&t, stages).unwrap();
                assert!(Family::new(&p, 9).scan.is_none());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn planted_covers_never_excluded() {
    let mut seed = 0x8acde729u32;
    let mut next = |d: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % ((1u32 << d) - 1) + 1
    };
    let mut checked = 0;
    for _ in 0..8 {
        let mut t = TensorF2::zero([5, 9, 14]);
        for j in 0..17 {
            let z = if j < 14 {
                1u32 << j
            } else if j == 14 {
                16383
            } else {
                next(14)
            };
            t.toggle([next(5), next(9), z]);
        }
        let p = Mixed::fixed(&t, &[(1, next(9))]).unwrap();
        let family = Family::new(&p, 17);
        for i in 0..p.branches() {
            let child = family.child(i).unwrap();
            if let Some((scan, x)) = child.shared {
                assert!(!matches!(
                    scan.entries[x].span(17),
                    Span::Excluded(_) | Span::Flattening
                ));
                assert!(!weights::excludes(scan, x, 17));
                checked += 1;
            }
        }
    }
    assert!(checked >= 1000);
}
