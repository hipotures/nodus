//! Sequential graph projections. A search over a sampled subset is only a
//! diagnostic. Exclusion by ordinary coverage requires the full product.
use super::{TensorF2, directions, independent, permute};
use crate::tensor_f2::centroid::{Block, concise, transform};

#[derive(Debug, Clone)]
pub struct Mixed {
    pub(super) root: TensorF2,
    // (original mode, preferred dual coordinate, nominal image width)
    stages: Vec<(usize, u32, usize)>,
    size: usize,
}

impl Mixed {
    /// Branches with equal kernels in such covers are isomorphic. Only
    /// unrestricted rank bounds transfer without mapping coordinates.
    pub fn same_quotients(&self, other: &Self) -> bool {
        self.stages.len() == 1
            && other.stages.len() == 1
            && self.stages[0].0 == other.stages[0].0
            && self.root == other.root
    }

    /// Find a full cover avoiding every surviving direction of this
    /// one-step plan. The caller must establish each unrestricted exclusion
    /// at the same cap. Only equal kernels in the same compact space share
    /// a result. A failed check rejects candidate masks, never a branch.
    pub fn alternate_cover(&self, mut excluded: impl FnMut(&Self, usize) -> bool) -> Option<u32> {
        let &[(_, primary, bits)] = self.stages() else {
            return None;
        };
        if bits >= 8 {
            return None;
        }
        let mut known = vec![false; self.size * 2];
        let mut masks = (1..known.len() as u32)
            .filter(|&m| m != primary)
            .collect::<Vec<_>>();
        let mut check = |plan: &Self, index, masks: &mut Vec<u32>| {
            let x = plan.kernel(index).unwrap();
            if known[x as usize] || excluded(plan, index) {
                known[x as usize] = true;
                true
            } else {
                masks.retain(|&m| (m & x).count_ones() % 2 == 0);
                false
            }
        };
        for i in 0..self.size {
            check(self, i, &mut masks);
        }
        let mut other = self.clone();
        while let Some(&mask) = masks.first() {
            other.stages[0].1 = mask;
            if (0..self.size).all(|i| check(&other, i, &mut masks)) {
                return Some(mask);
            }
        }
        None
    }
    pub fn branches(&self) -> usize {
        self.size
    }
    pub fn stages(&self) -> &[(usize, u32, usize)] {
        &self.stages
    }
    pub fn target(&self, parent: usize) -> Option<usize> {
        parent.checked_sub(self.stages.len())
    }

    /// Coordinates may shrink after another mode is projected. Compact
    /// before every step. Redundant high bits repeat maps, never omit one.
    /// None denotes an unperformed substitution, never a rank cut.
    pub fn child(&self, index: usize) -> Option<TensorF2> {
        self.image(index).map(|(tensor, _)| tensor)
    }
    /// Explicit stages in the original order, checked against the compact support.
    pub fn fixed(t: &TensorF2, stages: &[(usize, u32)]) -> Option<Self> {
        let root = concise(t)?.tensor;
        let mut dims = root.dims;
        let mut size = 1usize;
        let mut cuts = Vec::new();
        for &(axis, h) in stages {
            if axis >= 3 || dims[axis] < 2 || h == 0 || u64::from(h) >= (1u64 << dims[axis]) {
                return None;
            }
            dims[axis] -= 1;
            size = size.checked_mul(1usize.checked_shl(dims[axis] as u32)?)?;
            cuts.push((axis, h, dims[axis]));
        }
        Some(Self {
            root,
            stages: cuts,
            size,
        })
    }
    /// Kernel in the compact input coordinates of a single substitution.
    pub fn kernel(&self, index: usize) -> Option<u32> {
        let &[(_, h, _)] = self.stages() else {
            return None;
        };
        if index >= self.size {
            return None;
        }
        let pivot = 1u32 << h.trailing_zeros();
        let low = pivot - 1;
        let i = index as u32;
        let x = (i & low) | ((i & !low) << 1);
        Some(if (x & h).count_ones() & 1 == 0 {
            x | pivot
        } else {
            x
        })
    }

    /// First substitution, before any sorting of the intermediate axes.
    pub fn first(&self) -> Option<Self> {
        let &(axis, h, _) = self.stages.first()?;
        Self::fixed(&self.root, &[(axis, h)])
    }

    /// Actual second cover of a two-step plan at first index i. Branch j
    /// corresponds to i + first.branches() * j. Redundant high bits vanish.
    pub fn second(&self, i: usize) -> Option<Self> {
        let &[_, (axis, h, _)] = self.stages() else {
            return None;
        };
        let first = self.first()?;
        if i >= first.branches() {
            return None;
        }
        let t = first.compact_image(i)?;
        let mask = if u64::from(h) < 1u64 << t.dims[axis] {
            h
        } else {
            1
        };
        Self::fixed(&t, &[(axis, mask)])
    }

    /// Return the permutation as well, so recursion can address the same mode.
    pub fn image(&self, index: usize) -> Option<(TensorF2, [usize; 3])> {
        let t = self.compact_image(index)?;
        let mut order = [0, 1, 2];
        order.sort_by_key(|&a| t.dims[a]);
        Some((permute(&t, order), order))
    }

    fn compact_image(&self, mut index: usize) -> Option<TensorF2> {
        assert!(index < self.size);
        let mut t = self.root.clone();
        for &(axis, preferred, bits) in &self.stages {
            let n = t.dims[axis];
            if n <= 1 {
                return None;
            }
            assert!(n <= bits + 1);
            let image = index & ((1usize << (n - 1)) - 1);
            index >>= bits;
            let h = if preferred as u64 >= 1u64 << n {
                1
            } else {
                preferred
            };
            t = project(&t, axis, h, image)?.tensor;
        }
        Some(t)
    }
}

/// Retain the injections for lifting compact terms before axis sorting.
pub(super) fn project(t: &TensorF2, axis: usize, h: u32, image: usize) -> Option<Block> {
    let pivot = h.trailing_zeros() as usize;
    let mut rows = t
        .dims
        .map(|d| (0..d).map(|i| 1u32 << i).collect::<Vec<_>>());
    rows[axis].remove(pivot);
    for (j, v) in rows[axis].iter_mut().enumerate() {
        if image >> j & 1 != 0 {
            *v ^= h
        }
    }
    let u = transform(t, &rows);
    assert_eq!(independent(&u, axis).len(), t.dims[axis] - 1);
    concise(&u)
}

/// Number of nonzero matrices of rank at most two in the last slice
/// space. Enumerate independent slices, even for a nonconcise input.
pub fn small_rank_count(t: &TensorF2, max_dim: usize) -> Option<usize> {
    let [a, b, _] = t.dims;
    let mut pivots = [0; 32];
    for &word in &t.bits {
        super::adaptive::insert(&mut pivots, word);
    }
    // Pivot columns of the flattening select independent matrix slices.
    let mut indices = [0usize; 18];
    let mut dim = 0;
    for (k, &v) in pivots.iter().enumerate() {
        if v != 0 {
            if dim == max_dim.min(18) {
                return None;
            }
            indices[dim] = k;
            dim += 1;
        }
    }
    let ids = &indices[..dim];
    #[cfg(target_arch = "x86_64")]
    {
        let mut count = 0usize;
        if super::rank_lanes::visit(t, ids, |_, mask| {
            count += mask.count_ones() as usize;
            false
        })
        .is_some()
        {
            return Some(count);
        }
    }
    let mut slices = vec![[0u32; 32]; ids.len()];
    for (j, &k) in ids.iter().enumerate() {
        for (i, &word) in t.bits.iter().enumerate() {
            slices[j][i / b] |= ((word >> k) & 1) << (i % b)
        }
    }
    let mut rows = [0u32; 32];
    let mut count = 0;
    'matrix: for s in 1usize..(1 << ids.len()) {
        let delta = &slices[s.trailing_zeros() as usize];
        for i in 0..a {
            rows[i] ^= delta[i]
        }
        let (mut x, mut y) = (0, 0);
        for &v in &rows[..a] {
            if v == 0 || v == x || v == y || v == (x ^ y) {
                continue;
            }
            if x == 0 {
                x = v
            } else if y == 0 {
                y = v
            } else {
                continue 'matrix;
            }
        }
        count += 1
    }
    Some(count)
}

/// Permutation of a power-of-two cover. Use different offsets for plan
/// scoring and evaluation. Odd stride varies both early and late images.
pub fn sample_index(size: usize, i: usize, offset: usize) -> usize {
    assert!(size.is_power_of_two());
    i.wrapping_mul(0x9e3779b97f4a7c15u64 as usize)
        .wrapping_add(offset)
        & (size - 1)
}

/// Compare cuts on different modes with coordinate and low-rank directions.
/// Prefer a small quotient deficit, then low measured rank-one/two density.
/// Pilot scores never justify pruning. The returned axes refer to input modes.
pub fn discover(t: &TensorF2, cap: usize, k: usize, pilots: usize) -> Option<Mixed> {
    if !(2..=3).contains(&k) || pilots == 0 || k > cap {
        return None;
    }
    let t = concise(t)?.tensor;
    let dirs = directions(&t, 14);
    let mut best = None;
    for code in 0..3usize.pow(k as u32) {
        let axes: Vec<_> = (0..k).map(|j| (code / 3usize.pow(j as u32)) % 3).collect();
        if axes.iter().all(|&a| a == axes[0]) {
            continue;
        }
        // Modes are ordered to make adaptive second and third cuts possible.
        for variant in 0..3 {
            let mut dims = t.dims;
            let mut stages = vec![];
            let mut width = 0;
            for &a in &axes {
                if dims[a] <= 1 {
                    break;
                }
                dims[a] -= 1;
                let h = match variant {
                    0 => 1,
                    1 => dirs
                        .iter()
                        .find(|&&(axis, h, _)| axis == a && (h as u64) < (2u64 << dims[a]))
                        .map_or(1, |v| v.1),
                    _ => 1 << dims[a],
                };
                width += dims[a];
                stages.push((a, h, dims[a]));
            }
            if stages.len() != k || width >= usize::BITS as usize {
                continue;
            }
            let plan = Mixed {
                root: t.clone(),
                stages,
                size: 1usize << width,
            };
            let mut score = (0usize, 0usize, 0u64, width);
            for i in 0..pilots.min(64) {
                let Some(u) = plan.child(sample_index(plan.size, i, 0x356b)) else {
                    score.0 += 1;
                    continue;
                };
                let [a, b, c] = u.dims;
                let deficit = (cap - k).saturating_sub(c);
                if a * b > 64 || a + b > 16 || deficit > 5 {
                    score.0 += 1
                }
                score.1 += deficit;
                if let Some(low) = small_rank_count(&u, 16) {
                    score.2 += ((low as u64) << 24) / ((1u64 << c) - 1);
                } else {
                    score.0 += 1
                }
            }
            if best.as_ref().is_none_or(|(s, _)| score < *s) {
                best = Some((score, plan))
            }
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::super::{Bound, quotient};
    use super::*;
    #[test]
    fn small_rank_count_caps_the_dimension_after_removing_dependencies() {
        // The extra rows are zero. With only two nonzero rows every
        // combination has rank at most two, even in the scalar fallback.
        for a in [2, 17] {
            let mut t = TensorF2::zero([a, 10, 32]);
            for i in 0..18 {
                t.bits[i] = (1u32 << (i + 1)) | (1u32 << 31);
            }
            assert_eq!(small_rank_count(&t, 17), None);
            assert_eq!(small_rank_count(&t, 18), Some((1 << 18) - 1));
            t.bits[18] = 1u32 << 31;
            assert_eq!(small_rank_count(&t, 32), None);
        }
    }

    #[test]
    fn planted_and_redundant_modes() {
        for k in [2, 3] {
            let mut t = TensorF2::zero([5, 6, 5]);
            for i in 0..4 {
                t.toggle([(1 << i) | 16, (1 << i) | 32, (1 << i) | 16])
            }
            let p = discover(&t, 4, k, 3).unwrap();
            assert!(p.stages.iter().any(|s| s.0 != p.stages[0].0));
            let ids: std::collections::BTreeSet<_> =
                (0..p.size).map(|i| sample_index(p.size, i, 45)).collect();
            assert_eq!(ids.len(), p.size);
            assert!(
                ids.into_iter()
                    .filter_map(|i| p.child(i))
                    .any(|x| quotient(&x, 4 - k, 10000) == Bound::Open)
            );
            assert_eq!(p.target(4), Some(4 - k));
            assert_eq!(small_rank_count(&t, 4), Some(10));
            assert_eq!(small_rank_count(&t, 3), None);
        }
    }
}

/// Rank complete two-mode plans using a deterministic sample of the actual
/// reducer. All pilots are discarded. No decision or bound is imported.
/// Prefer high inner contraction ranks when the unresolved counts are close.
pub fn pilot_pair(
    t: &TensorF2,
    axes: [usize; 2],
    cap: usize,
    tree: &super::adaptive::ReductionTree,
    pilots: usize,
) -> Option<Mixed> {
    let [a, b] = axes;
    let goal = cap.checked_sub(2)?;
    if a == b || pilots == 0 {
        return None;
    }
    let t = concise(t)?.tensor;
    for i in axes {
        if !(2..=16).contains(t.dims.get(i)?) {
            return None;
        }
    }
    let dirs = directions(&t, 16);
    let mut plans = vec![];
    if let Some(old) = discover(&t, cap, 2, 4) {
        if old.stages.iter().all(|s| axes.contains(&s.0)) {
            plans.push(old);
        }
    }
    for [outer, inner] in [axes, [b, a]] {
        for which in 0..3 {
            let mask = |i: usize| match which {
                0 => 1,
                1 => 1 << (t.dims[i] - 1),
                _ => dirs.iter().find(|e| e.0 == i).map_or(1, |e| e.1),
            };
            let p = Mixed::fixed(&t, &[(outer, mask(outer)), (inner, mask(inner))])?;
            if !plans.iter().any(|q| q.stages == p.stages) {
                plans.push(p);
            }
        }
    }
    plans.into_iter().min_by_key(|p| {
        let mut missed = 0;
        let mut work = 0;
        let mut slack = 0u64;
        let first = p.first().unwrap();
        let count = pilots.min(64).min(p.size);
        for j in 0..count {
            let id = sample_index(p.size, j, 0xb7d3);
            let Some(u) = p.child(id) else {
                missed += 1;
                continue;
            };
            let result = tree.inspect(&u, goal);
            work += result.stats.visited as u128;
            if result.decision != super::adaptive::Decision::Excluded {
                missed += 1;
                let next = p.second(id % first.size).unwrap();
                let (axis, h, _) = next.stages[0];
                let oriented = permute(&next.root, [axis, (axis + 1) % 3, (axis + 2) % 3]);
                let k = super::rank(super::subspace::matrix(&oriented, h));
                slack += 1024 * next.size as u64 / k.max(1) as u64;
            }
        }
        // Ignore small pilot fluctuations within a two-count bucket.
        (missed / 2, slack, missed, work)
    })
}
#[cfg(test)]
mod pilot_tests {
    use super::*;
    #[test]
    fn alternate_cover_matches_every_live_subset_on_three_bits() {
        let mut t = TensorF2::zero([3; 3]);
        for i in 0..3 {
            t.toggle([1 << i; 3]);
        }
        for h in 1..8 {
            let plan = Mixed::fixed(&t, &[(0, h)]).unwrap();
            for live in 0u32..128 {
                let mut seen = 0u32;
                let found = plan.alternate_cover(|p, i| {
                    assert!(plan.same_quotients(p));
                    let bit = 1 << (p.kernel(i).unwrap() - 1);
                    assert_eq!(seen & bit, 0);
                    seen |= bit;
                    live & bit == 0
                });
                let expected = (1u32..8).find(|&m| {
                    m != h
                        && (1..8)
                            .all(|x| live & (1 << (x - 1)) == 0 || (x & m).count_ones() % 2 == 0)
                });
                assert_eq!(found, expected);
            }
        }
        assert_eq!(
            Mixed::fixed(&t, &[(0, 1), (1, 1)])
                .unwrap()
                .alternate_cover(|_, _| true),
            None
        );
    }
    #[test]
    fn ranking_keeps_complete_covers() {
        let mut t = TensorF2::zero([4, 5, 4]);
        for i in 0..4 {
            t.toggle([1 << i, (1 << i) | 16, 1 << i]);
        }
        let tree = super::super::adaptive::ReductionTree {
            config: Default::default(),
        };
        let p = pilot_pair(&t, [0, 1], 4, &tree, 16).unwrap();
        assert_eq!(p.branches(), 64);
        assert!(p.stages[0].0 != p.stages[1].0);
        assert_eq!(
            p.stages,
            pilot_pair(&t, [0, 1], 4, &tree, 16).unwrap().stages
        );
        assert!((0..64).filter_map(|i|p.child(i)).any(|u|tree.inspect(&u,2).decision!=super::super::adaptive::Decision::Excluded));
    }
}
