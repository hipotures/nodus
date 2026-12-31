//! Exact four-dimensional fallback on the unrestricted product set.
//! Here extension to cap is legal: coordinate products span all matrices.
//! Partition by the first two occupied labels (heavy labels come first).
use super::*;
use std::collections::HashSet;

impl ReductionTree {
    /// Unsupported sizes, cancellation and exhausted work return Unresolved.
    /// The input must already be concise with the largest mode last.
    pub fn quotient_four(
        &self,
        t: &TensorF2,
        cap: usize,
        mut stop: impl FnMut() -> bool,
    ) -> Decision {
        let [a, b, c] = t.dims;
        if cap != c + 4
            || cap > a * b
            || a * b > 64
            || a.max(b) > 10
            || c > 18
            || super::super::flattenings(t) != t.dims
            || stop()
        {
            return Decision::Unresolved;
        }
        let xs = (1..1 << a).collect::<Vec<_>>();
        let ys = (1..1 << b).collect::<Vec<_>>();
        let mut s = build(t, &xs, &ys, 4, self.config.nodes, &mut stop);
        match s.four(cap) {
            Ok(None) => Decision::Excluded,
            Ok(Some(w)) => {
                assert!(w.len() <= cap && t.verified(&w));
                Decision::VerifiedModel(w)
            }
            Err(()) => Decision::Unresolved,
        }
    }
}

type Result4 = Result<Option<Vec<[u32; 3]>>, ()>;
impl Search<'_> {
    pub(super) fn check4(&self, gens: [u64; 4], cap: usize) -> Option<Vec<[u32; 3]>> {
        let mut sub = [0; 16];
        let (mut p, mut r) = basis64(&self.zero);
        for (i, x) in gens.into_iter().enumerate() {
            for j in 0..1 << i {
                let v = x ^ sub[j];
                if v == 0 {
                    return None;
                }
                sub[j + (1 << i)] = v;
                if let Some(&k) = self.index.get(&v) {
                    for &m in &self.space[k].products {
                        r += usize::from(add(&mut p, m))
                    }
                }
            }
        }
        if r != cap {
            return None;
        }
        let mut pool = self.zero.clone();
        for v in sub {
            if let Some(&k) = self.index.get(&v) {
                pool.extend_from_slice(&self.space[k].products)
            }
        }
        Some(certificate(self.t, pool))
    }
    fn four(&mut self, cap: usize) -> Result4 {
        let (_, z) = basis64(&self.zero);
        let heavy = self.space.partition_point(|s| s.products.len() > 1);
        let mut budget = self.remaining;
        let mut tick = |stop: &mut dyn FnMut() -> bool| {
            budget = budget.checked_sub(1).ok_or(())?;
            if stop() {
                return Err(());
            }
            Ok(())
        };
        let mut bins = HashMap::<u64, usize>::new();
        let mut sorted = Vec::new();
        for (i, x) in self.space.iter().enumerate() {
            tick(self.stop)?;
            let a = x.q;
            let need = cap.saturating_sub(z + x.products.len());
            // With no further heavy point, at least need of 14 singleton
            // slots are occupied. In the 3-space modulo a, >= need-7
            // pairs are full. Four distinct points necessarily span it.
            if (11..=14).contains(&need) {
                let pairs = self.space[(i + 1).max(heavy)..]
                    .iter()
                    .filter_map(|s| {
                        let b = s.q;
                        (b < (a ^ b)
                            && self
                                .index
                                .get(&(a ^ b))
                                .is_some_and(|&j| j > i && j >= heavy))
                        .then_some(b)
                    })
                    .collect::<Vec<_>>();
                let full: HashSet<_> = pairs.iter().copied().collect();
                for (u, &b) in pairs.iter().enumerate() {
                    for &c in &pairs[u + 1..] {
                        tick(self.stop)?;
                        // Five full points force a line: a line-free set
                        // and its translate by a member are disjoint.
                        let bc = b ^ c;
                        if need >= 12 && !full.contains(&bc.min(bc ^ a)) {
                            continue;
                        }
                        for &d in &pairs {
                            if let Some(w) = self.check4([a, b, c, d], cap) {
                                return Ok(Some(w));
                            }
                        }
                    }
                }
            }
            // If need > 14 a further heavy point is mandatory. For low
            // demand include singleton second generators as well.
            let end = if need >= 11 { heavy } else { self.space.len() };
            for j in i + 1..end {
                tick(self.stop)?;
                let b = self.space[j].q;
                let ab = a ^ b;
                if self.index.get(&ab).is_some_and(|&k| k < j) {
                    continue;
                }
                let rem = need.saturating_sub(
                    self.index
                        .get(&ab)
                        .map_or(0, |&k| self.space[k].products.len()),
                );
                // Four points per affine class modulo <a,b>, including
                // pairs at distance a+b even when a+b is unoccupied.
                bins.clear();
                for s in &self.space[j + 1..] {
                    let v = s.q;
                    let k = v.min(v ^ a).min(v ^ b).min(v ^ ab);
                    if k != 0 {
                        *bins.entry(k).or_default() += s.products.len()
                    }
                }
                sorted.clear();
                sorted.extend(bins.iter().map(|(&v, &w)| (w, v)));
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                // The three outside classes are C,D,C+D. At least two
                // must be occupied, otherwise the products cannot span W.
                for (u, &(g, c)) in sorted.iter().enumerate() {
                    if 3 * g < rem {
                        break;
                    }
                    tick(self.stop)?;
                    for &(f, d) in &sorted[u + 1..] {
                        if g + 2 * f < rem {
                            break;
                        }
                        if g + f + bins.get(&(c ^ d)).copied().unwrap_or(0) < rem {
                            continue;
                        }
                        if let Some(w) = self.check4([a, b, c, d], cap) {
                            return Ok(Some(w));
                        }
                    }
                }
            }
        }
        Ok(None)
    }
}

#[test]
fn planted_and_limited() {
    let mut t = TensorF2::zero([3, 3, 5]);
    for i in 0..5 {
        t.toggle([1 << (i % 3), 1 << ((i + i / 3) % 3), 1 << i])
    }
    let mut tree = ReductionTree {
        config: Default::default(),
    };
    assert!(matches!(
        tree.quotient_four(&t, 9, || false),
        Decision::VerifiedModel(_)
    ));
    tree.config.nodes = 0;
    assert_eq!(tree.quotient_four(&t, 9, || false), Decision::Unresolved);
}
