//! Exact completion for a multiset of nonzero factors on one axis.
//! Partial profiles have their own outcome type. Only exhaustive enumeration
//! of every surviving length and multiset can exclude an unrestricted node.
use super::{
    TensorF2, Triple,
    adaptive::Decision,
    ones,
    pencil::transpose,
    rank,
    subspace::{self, matrix, orient},
};

#[derive(Debug, PartialEq, Eq)]
pub enum Completion {
    Impossible,
    Model(Vec<Triple>),
    Unresolved,
}
#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub visited: usize,
    pub profiles: usize,
    pub candidates: usize,
    pub conflicts: usize,
    pub tight: usize,
}

#[derive(Default, Clone)]
struct Equations([u32; 32]);
impl Equations {
    fn add(&mut self, mut x: u32) {
        while x != 0 {
            let p = &mut self.0[x.trailing_zeros() as usize];
            if *p == 0 {
                *p = x;
                break;
            }
            x ^= *p;
        }
    }
    fn kernel(&self, n: usize) -> Vec<u32> {
        let mut out = vec![];
        for j in 0..n {
            if self.0[j] != 0 {
                continue;
            }
            let mut x = 1u32 << j;
            for k in (0..j).rev() {
                x |= ((self.0[k] & x).count_ones() & 1) << k;
            }
            out.push(x);
        }
        out
    }
    // Require membership in span(vectors) by adding its orthogonal equations.
    fn restrict(&mut self, n: usize, vectors: &[u32]) {
        let mut span = Self::default();
        for &x in vectors {
            span.add(x)
        }
        for e in span.kernel(n) {
            self.add(e)
        }
    }
}

fn active(x: u32, h: u32) -> bool {
    (x & h).count_ones() & 1 != 0
}
fn vector(basis: &[u32], mask: u32) -> u32 {
    ones(mask).fold(0, |x, i| x ^ basis[i])
}
pub(super) fn restore(t: &TensorF2, axis: usize, mut w: Vec<Triple>) -> Vec<Triple> {
    for term in &mut w {
        term.rotate_right(axis);
    }
    assert!(t.verified(&w));
    w
}

struct Search {
    limit: usize,
    stats: Stats,
    required: Option<u32>,
}
impl Search {
    fn spend(&mut self) -> bool {
        if self.stats.visited == self.limit {
            return false;
        }
        self.stats.visited += 1;
        true
    }

    fn finish(&mut self, t: &TensorF2, factors: &[u32]) -> Completion {
        if factors.is_empty() {
            return if t.bits.iter().all(|&x| x == 0) {
                Completion::Model(vec![])
            } else {
                Completion::Impossible
            };
        }
        let [a, b, c] = t.dims;
        let mut domains = vec![(Equations::default(), Equations::default()); factors.len()];
        let mut critical = vec![];
        for h in 1..1 << a {
            let count = factors.iter().filter(|&&x| active(x, h)).count();
            let m = matrix(t, h);
            let d = rank(m.iter().copied());
            if d > count {
                self.stats.conflicts += 1;
                return Completion::Impossible;
            }
            if count == 0 || count > d + 1 {
                continue;
            }
            if count == d {
                // Equality forces both sets of factors to span exactly
                // the column and row spaces of this residual.
                self.stats.tight += 1;
                let cols = transpose(&m, c);
                for (&x, (left, right)) in factors.iter().zip(&mut domains) {
                    if active(x, h) {
                        left.restrict(b, &cols);
                        right.restrict(c, &m);
                    }
                }
            }
            critical.push((h, m, count));
        }
        let (i, left, right) = domains
            .into_iter()
            .enumerate()
            .map(|(i, (l, r))| (i, l.kernel(b), r.kernel(c)))
            .min_by_key(|(_, l, r)| ((1u64 << l.len()) - 1) * ((1u64 << r.len()) - 1))
            .unwrap();
        let x = factors[i];
        let mut rest = factors.to_vec();
        rest.swap_remove(i);
        if left.is_empty() || right.is_empty() {
            self.stats.conflicts += 1;
            return Completion::Impossible;
        }
        for u in 1..1u64 << left.len() {
            let y = vector(&left, u as u32);
            for v in 1..1u64 << right.len() {
                if !self.spend() {
                    return Completion::Unresolved;
                }
                self.stats.candidates += 1;
                let z = vector(&right, v as u32);
                // Test the actual rank-one update. Tight forms must drop
                // one rank, and slack-one forms must not increase in rank.
                if critical.iter().any(|(h, m, count)| {
                    active(x, *h)
                        && rank(
                            m.iter()
                                .enumerate()
                                .map(|(j, &row)| if y >> j & 1 != 0 { row ^ z } else { row }),
                        ) >= *count
                }) {
                    continue;
                }
                let mut next = t.clone();
                next.toggle([x, y, z]);
                match self.finish(&next, &rest) {
                    Completion::Model(mut w) => {
                        w.push([x, y, z]);
                        return Completion::Model(w);
                    }
                    Completion::Unresolved => return Completion::Unresolved,
                    Completion::Impossible => (),
                }
            }
        }
        Completion::Impossible
    }

    // Only permutations of terms are identified. Repeated factors are legal.
    fn multisets(
        &mut self,
        t: &TensorF2,
        rows: &[subspace::Row],
        counts: &mut [usize],
        xs: &mut Vec<u32>,
        left: usize,
    ) -> Completion {
        if !self.spend() {
            return Completion::Unresolved;
        }
        let mut demand = 0;
        let mut forced = vec![];
        for (row, &n) in rows.iter().zip(counts.iter()) {
            if n + left < row.lower {
                self.stats.conflicts += 1;
                return Completion::Impossible;
            }
            if row.forms.len() == 1 {
                demand += row.lower.saturating_sub(n);
            }
            if left > 0 && n + left == row.lower {
                forced.push(row);
            }
        }
        // The singleton dual rows enumerate each nonzero contraction once.
        // Every remaining factor contributes to exactly half the masks.
        if demand > left * (1usize << (t.dims[0] - 1)) {
            self.stats.conflicts += 1;
            return Completion::Impossible;
        }
        if left == 0 {
            self.stats.profiles += 1;
            if let Some(x) = self.required {
                xs.push(x);
                let result = self.finish(t, xs);
                xs.pop();
                return result;
            }
            return self.finish(t, xs);
        }
        for x in xs.last().copied().unwrap_or(1)..1 << t.dims[0] {
            if !forced.iter().all(|row| row.applies(x)) {
                continue;
            }
            xs.push(x);
            for (row, n) in rows.iter().zip(counts.iter_mut()) {
                *n += row.applies(x) as usize
            }
            let result = self.multisets(t, rows, counts, xs, left - 1);
            if result != Completion::Impossible {
                return result;
            }
            xs.pop();
            for (row, n) in rows.iter().zip(counts.iter_mut()) {
                *n -= row.applies(x) as usize
            }
        }
        Completion::Impossible
    }
}

/// Require exactly this multiset of nonzero factors in the original coordinates.
/// Invalid inputs and budget exhaustion are inconclusive.
pub fn complete(t: &TensorF2, axis: usize, factors: &[u32], budget: usize) -> (Completion, Stats) {
    let mut search = Search {
        limit: budget,
        stats: Stats::default(),
        required: None,
    };
    let Some(v) = orient(t, axis) else {
        return (Completion::Unresolved, search.stats);
    };
    if factors.len() > 32
        || factors.iter().any(|&x| x == 0 || x >= 1 << v.dims[0])
        || !search.spend()
    {
        return (Completion::Unresolved, search.stats);
    }
    search.stats.profiles = 1;
    let mut out = search.finish(&v, factors);
    if let Completion::Model(w) = out {
        out = Completion::Model(restore(t, axis, w))
    }
    (out, search.stats)
}

/// Unrestricted rank decision, with a shared budget for all lengths,
/// profile prefixes and attempted pairs, including rejected candidates.
pub fn search(t: &TensorF2, axis: usize, cap: usize, budget: usize) -> (Decision, Stats) {
    enumerate(t, axis, cap, budget, &[], None)
}

/// Run separation once. Even an inconclusive LP can supply exact
/// projection bounds for pruning profile prefixes of the same input.
pub fn resolve(
    t: &TensorF2,
    axis: usize,
    cap: usize,
    pivots: usize,
    budget: usize,
) -> (Decision, Stats, subspace::Report) {
    let lp = subspace::separate(t, axis, cap, pivots);
    if lp.certificate.is_some() {
        return (Decision::Excluded, Stats::default(), lp);
    }
    let (answer, stats) = enumerate(t, axis, cap, budget, &lp.constraints, None);
    (answer, stats, lp)
}

// Internal only. With a required factor an exclusion is branch-local.
pub(super) fn enumerate(
    t: &TensorF2,
    axis: usize,
    cap: usize,
    budget: usize,
    selected: &[subspace::Row],
    required: Option<u32>,
) -> (Decision, Stats) {
    let mut search = Search {
        limit: budget,
        stats: Stats::default(),
        required,
    };
    let Some(v) = orient(t, axis) else {
        return (Decision::Unresolved, search.stats);
    };
    if cap > 32 || budget == 0 {
        return (Decision::Unresolved, search.stats);
    }
    let initial;
    let rows = if selected.is_empty() {
        initial = subspace::contractions(&v);
        &initial[..]
    } else {
        selected
    };
    let fixed = usize::from(required.is_some());
    let floor = fixed.max(*super::flattenings(&v).iter().max().unwrap());
    let mut counts: Vec<_> = rows
        .iter()
        .map(|row| usize::from(required.is_some_and(|x| row.applies(x))))
        .collect();
    for r in (floor..=cap).rev() {
        match search.multisets(&v, rows, &mut counts, &mut vec![], r - fixed) {
            Completion::Impossible => (),
            Completion::Model(w) => {
                return (Decision::VerifiedModel(restore(t, axis, w)), search.stats);
            }
            Completion::Unresolved => return (Decision::Unresolved, search.stats),
        }
    }
    (Decision::Excluded, search.stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planted_and_restricted() {
        let mut t = TensorF2::zero([3, 5, 6]);
        let w = [[5, 3, 7], [5, 4, 8], [6, 9, 19], [7, 17, 33]];
        for term in w {
            t.toggle(term)
        }
        for axis in 0..3 {
            let mut xs = w.map(|term| term[axis]);
            xs.reverse();
            let (out, stats) = complete(&t, axis, &xs, 4096);
            let Completion::Model(model) = out else {
                panic!("{out:?}")
            };
            let mut found: Vec<_> = model.iter().map(|term| term[axis]).collect();
            found.sort();
            xs.sort();
            assert!(t.verified(&model) && stats.tight > 0);
            assert_eq!(found, xs);
        }
        assert_eq!(complete(&t, 0, &[1; 4], 100).0, Completion::Impossible);
        assert_eq!(complete(&t, 0, &[0], 100).0, Completion::Unresolved);
        assert_eq!(search(&t, 0, 4, 1).0, Decision::Unresolved);
        let mut large = TensorF2::zero([2, 32, 32]);
        large.toggle([1, 1 << 31, 1 << 31]);
        assert!(matches!(
            complete(&large, 0, &[1], 3).0,
            Completion::Model(_)
        ));
        assert_eq!(complete(&large, 0, &[1, 1], 2).0, Completion::Unresolved);
    }
}
