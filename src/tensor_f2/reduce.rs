//! Bounded substitution search for small binary tensors. Every projection is
//! a necessary condition in an OR cover. No projected model is a witness.
use super::{Answer, Encoding, TensorF2, Triple};

pub(super) fn ones(mut x: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let i = x.trailing_zeros();
        x &= x - 1;
        Some(i as usize)
    })
}
pub(super) fn rank(rows: impl IntoIterator<Item = u32>) -> usize {
    let mut piv = [0; 32];
    let mut r = 0;
    for mut x in rows {
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            if piv[i] == 0 {
                piv[i] = x;
                r += 1;
                break;
            }
            x ^= piv[i]
        }
    }
    r
}
pub(super) fn permute(t: &TensorF2, order: [usize; 3]) -> TensorF2 {
    let mut u = TensorF2::zero(order.map(|i| t.dims[i]));
    for (p, &x) in t.bits.iter().enumerate() {
        for k in ones(x) {
            let ijk = [p / t.dims[1], p % t.dims[1], k];
            let [i, j, z] = order.map(|d| ijk[d]);
            u.bits[i * u.dims[1] + j] |= 1 << z;
        }
    }
    u
}
// Selecting independent coordinate slices is an isomorphism on the
// flattening support. Each discarded slice is a linear combination of them.
fn independent(t: &TensorF2, axis: usize) -> Vec<usize> {
    let u = permute(t, [axis, (axis + 1) % 3, (axis + 2) % 3]);
    let mut basis: Vec<Option<Vec<u32>>> = vec![None; u.dims[1] * 32];
    let mut ids = vec![];
    for (i, s) in u.bits.chunks(u.dims[1]).enumerate() {
        let mut row = s.to_vec();
        while let Some(j) = row.iter().position(|v| *v != 0) {
            let key = j * 32 + row[j].trailing_zeros() as usize;
            if let Some(b) = &basis[key] {
                for (x, y) in row.iter_mut().zip(b) {
                    *x ^= *y
                }
            } else {
                basis[key] = Some(row);
                ids.push(i);
                break;
            }
        }
    }
    ids
}
pub fn flattenings(t: &TensorF2) -> [usize; 3] {
    std::array::from_fn(|i| independent(t, i).len())
}
/// Distinct nonzero contractions through the specified dual dimension limit.
/// Masks use original coordinates. Scores are slice ranks, never rank cuts on their own.
pub fn directions(t: &TensorF2, limit: usize) -> Vec<(usize, u32, usize)> {
    let mut result = vec![];
    for axis in 0..3 {
        let u = permute(t, [axis, (axis + 1) % 3, (axis + 2) % 3]);
        let ids = independent(t, axis);
        if ids.len() > limit.min(16) {
            continue;
        }
        let mut row = vec![0; u.dims[1]];
        let mut h = 0;
        for q in 1usize..1 << ids.len() {
            let i = ids[q.trailing_zeros() as usize];
            h ^= 1u32 << i;
            for (x, y) in row.iter_mut().zip(&u.bits[i * u.dims[1]..]) {
                *x ^= *y
            }
            let k = rank(row.iter().copied());
            if k > 0 {
                result.push((axis, h, k))
            }
        }
    }
    result.sort_by_key(|&(a, h, k)| (k, a, h));
    result
}
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub branches: usize,
    pub max_cuts: usize,
    pub candidates: usize,
}
impl Default for Budget {
    fn default() -> Self {
        Self {
            branches: 512,
            max_cuts: 3,
            candidates: 1600,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    order: [usize; 3],
    masks: Vec<u32>,
    fixed: TensorF2,
    contracted: Vec<Vec<u32>>,
    span: usize,
}
impl Plan {
    pub fn axes(&self) -> [usize; 3] {
        self.order
    }
    pub fn directions(&self) -> &[u32] {
        &self.masks
    }
    pub fn span(&self) -> usize {
        self.span
    }
    pub fn branches(&self) -> usize {
        1usize << (self.masks.len() * self.fixed.dims[0])
    }
    pub fn target(&self, parent: usize) -> Option<usize> {
        parent.checked_sub(self.masks.len())
    }
    /// In the returned tensor the substituted axis is first, the reference
    /// flattening is last. The first pivot image is the most significant digit.
    pub fn child(&self, index: usize) -> TensorF2 {
        assert!(index < self.branches());
        let mut u = self.fixed.clone();
        let [n, m, _] = u.dims;
        for (i, v) in self.contracted.iter().rev().enumerate() {
            for j in ones(((index >> (i * n)) & ((1usize << n) - 1)) as u32) {
                for (a, b) in u.bits[j * m..].iter_mut().zip(v) {
                    *a ^= *b
                }
            }
        }
        // The preimage coordinates have already been restricted to the
        // flattening support. Each remaining coordinate has a private unit
        // entry in the graph map, so its slice must still be independent.
        assert_eq!(independent(&u, 0).len(), n);
        u
    }
    fn preserves(&self) -> bool {
        let [n, m, _] = self.fixed.dims;
        if n * m > 64 {
            return (0..self.branches()).all(|i| rank(self.child(i).bits) == self.span);
        }
        let pack = |v: &[u32]| {
            let mut x = [0u64; 32];
            for (i, &w) in v.iter().enumerate() {
                for j in ones(w) {
                    x[j] |= 1 << i
                }
            }
            x
        };
        let base = pack(&self.fixed.bits);
        let shifts: Vec<_> = self.contracted.iter().map(|v| pack(v)).collect();
        let mut cur = base;
        // Gray order visits every projection, toggling one image bit per visit.
        for i in 0..self.branches() {
            if i > 0 {
                let bit = i.trailing_zeros() as usize;
                let offset = (bit % n) * m;
                for (x, y) in cur.iter_mut().zip(&shifts[bit / n]) {
                    *x ^= *y << offset
                }
            }
            if basis64(&cur).1 != self.span {
                return false;
            }
        }
        true
    }
}
fn basis64(rows: &[u64]) -> ([u64; 64], usize) {
    let mut basis = [0; 64];
    let mut r = 0;
    for &v in rows {
        if add(&mut basis, v) {
            r += 1
        }
    }
    (basis, r)
}
fn add(b: &mut [u64; 64], mut x: u64) -> bool {
    while x != 0 {
        let i = x.trailing_zeros() as usize;
        if b[i] == 0 {
            b[i] = x;
            return true;
        }
        x ^= b[i]
    }
    false
}

// Reduced row-echelon representatives enumerate dual spaces without
// duplicates. The limit affects discovery only. Every accepted plan is full.
fn spaces(n: usize, k: usize, limit: usize) -> Vec<Vec<u32>> {
    let mut sets = vec![];
    fn choose(n: usize, k: usize, start: usize, bits: u32, sets: &mut Vec<u32>) {
        if k == 0 {
            sets.push(bits);
            return;
        }
        for i in start..=n - k {
            choose(n, k - 1, i + 1, bits | (1 << i), sets)
        }
    }
    choose(n, k, 0, 0, &mut sets);
    let mut out: Vec<Vec<u32>> = sets
        .iter()
        .take(limit)
        .map(|&p| ones(p).map(|i| 1 << i).collect())
        .collect();
    if out.len() >= limit {
        return out;
    }
    for p in sets {
        let mut rows: Vec<u32> = ones(p).map(|i| 1 << i).collect();
        let free: Vec<_> = ones(p)
            .enumerate()
            .flat_map(|(i, j)| {
                (j + 1..n)
                    .filter(move |&a| p >> a & 1 == 0)
                    .map(move |a| (i, a))
            })
            .collect();
        for q in 1usize..(1usize.checked_shl(free.len() as u32).unwrap_or(usize::MAX)) {
            let (i, a) = free[q.trailing_zeros() as usize];
            rows[i] ^= 1 << a;
            out.push(rows.clone());
            if out.len() >= limit {
                return out;
            }
        }
    }
    out
}
/// Choose the largest affordable simultaneous cut preserving the largest
/// flattening in every branch. A seed affects ordering only.
/// If rank(T)<=r, the contracted slices for k independent functionals force
/// k generators with invertible evaluation matrix. Their factors span a
/// graph over the pivot coordinates. One of the 2^(k*(n-k)) maps kills
/// them all. Thus rank(child)<=r-k for at least one child.
pub fn discover(t: &TensorF2, cap: usize, seed: &[Triple], budget: Budget) -> Option<Plan> {
    let ids: [Vec<usize>; 3] = std::array::from_fn(|i| independent(t, i));
    let dims = ids.each_ref().map(Vec::len);
    let span = *dims.iter().max()?;
    if span == 0 || cap <= span || budget.candidates == 0 {
        return None;
    }
    let mut options = vec![];
    for output in 0..3 {
        if dims[output] != span {
            continue;
        }
        for a in 0..3 {
            if a == output {
                continue;
            }
            let n = dims[a];
            for k in 1..=budget.max_cuts.min(3).min(n - 1).min(cap - span) {
                let cost = k * (n - k);
                if cost < usize::BITS as usize && 1usize << cost <= budget.branches {
                    options.push((std::cmp::Reverse(k), cost, [a, 3 - a - output, output]))
                }
            }
        }
    }
    options.sort_unstable();
    for (std::cmp::Reverse(k), _, order) in options {
        let axis = order[0];
        let coord = &ids[axis];
        let u = permute(t, order);
        let m = u.dims[1];
        let mut planes = spaces(coord.len(), k, budget.candidates);
        let expand = |mask: u32| ones(mask).fold(0u32, |w, i| w | (1 << coord[i]));
        planes.sort_by_cached_key(|rows| {
            let masks: Vec<_> = rows.iter().copied().map(expand).collect();
            let touched = seed
                .iter()
                .filter(|x| masks.iter().any(|h| (x[axis] & h).count_ones() % 2 != 0))
                .count();
            (touched, rows.iter().map(|h| h.count_ones()).sum::<u32>())
        });
        for rows in planes {
            let masks: Vec<_> = rows.iter().copied().map(expand).collect();
            let piv = rows.iter().fold(0, |p, x| p | (x & x.wrapping_neg()));
            let mut fixed = TensorF2::zero([coord.len() - k, m, u.dims[2]]);
            let mut dst = fixed.bits.chunks_mut(m);
            for (i, &a) in coord.iter().enumerate() {
                if piv >> i & 1 == 0 {
                    dst.next()
                        .unwrap()
                        .copy_from_slice(&u.bits[a * m..a * m + m])
                }
            }
            let contracted = masks
                .iter()
                .map(|&h| {
                    let mut v = vec![0; m];
                    for a in ones(h) {
                        for (x, y) in v.iter_mut().zip(&u.bits[a * m..]) {
                            *x ^= *y
                        }
                    }
                    v
                })
                .collect();
            let plan = Plan {
                order,
                masks,
                fixed,
                contracted,
                span,
            };
            if plan.preserves() {
                // Check the actual contracted matrices, not just mask rank.
                // Concision discards only dependent slices. Each chosen
                // functional must contribute a new dimension in the image.
                let slices = TensorF2 {
                    dims: [k, m, u.dims[2]],
                    bits: plan.contracted.concat(),
                };
                assert_eq!(independent(&slices, 0).len(), k);
                assert_eq!(plan.fixed.dims[0] + k, dims[axis]);
                return Some(plan);
            }
        }
    }
    None
}

/// A positive projection, an unsupported dimension or exhausted work always
/// stays open. This type deliberately cannot carry a parent witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Excluded,
    Open,
    Limit,
}
fn normal(b: &[u64; 64], mut x: u64) -> u64 {
    let mut rem = 0;
    while x != 0 {
        let i = x.trailing_zeros() as usize;
        if b[i] == 0 {
            rem |= 1 << i;
            x &= x - 1
        } else {
            x ^= b[i]
        }
    }
    rem
}
pub mod adaptive;
pub mod capacity;
pub mod lift;
pub mod mixed;
pub mod pencil;
pub mod profile;
pub mod subspace;

#[derive(Default, Debug)]
pub struct DfsMetrics {
    pub visited: usize,
    pub extra_ns: u64,
    after: Option<std::time::Instant>,
}

struct Labels {
    groups: std::collections::BTreeMap<u64, Vec<u64>>,
    candidates: Vec<(usize, u64)>,

    goal: usize,
    d: usize,
}
impl Labels {
    // If U contains L and is generated by <=cap simple matrices, extend
    // it to dimension cap with more simple matrices. U/L has 2^d labels.
    // Each nonzero label contributes at most one generator plus its weight.
    fn visit(
        &self,
        sub: &mut Vec<u64>,
        start: usize,
        left: &mut usize,
        stats: &mut DfsMetrics,
        proof: &mut Option<Vec<u64>>,
    ) -> Bound {
        if *left == 0 {
            return Bound::Limit;
        }
        *left -= 1;
        if stats.visited == 4096 {
            stats.after = Some(std::time::Instant::now())
        }
        stats.visited += 1;

        let full = 1usize << self.d;
        let mut piv = [0; 64];
        let mut current = 0;
        for v in sub.iter().filter_map(|q| self.groups.get(q)).flatten() {
            current += add(&mut piv, *v) as usize;
        }
        if sub.len() == full {
            if current < self.goal {
                return Bound::Excluded;
            }
            if let Some(out) = proof {
                out.extend(
                    sub.iter()
                        .filter_map(|q| self.groups.get(q))
                        .flatten()
                        .copied(),
                );
            }
            return Bound::Open;
        }
        // Every feasible quotient has a greedy basis in descending weight
        // order. In that branch every outside class contributes at most
        // one representative and at most 'weight' differences modulo zero.
        for (i, &(weight, q)) in self.candidates.iter().enumerate().skip(start) {
            if current + (full - sub.len()) * (1 + weight) < self.goal {
                break;
            }
            if sub.contains(&q) {
                continue;
            }
            let old = sub.len();
            for j in 0..old {
                sub.push(q ^ sub[j])
            }
            let result = self.visit(sub, i + 1, left, stats, proof);
            sub.truncate(old);
            if result != Bound::Excluded {
                return result;
            }
        }
        Bound::Excluded
    }
}
/// Test the span of simple matrices over the last flattening. A cutoff
/// cannot prove exclusion. Work is bounded by the simple pool and node cap.
pub fn quotient(t: &TensorF2, cap: usize, nodes: usize) -> Bound {
    run_quotient(
        t,
        cap,
        nodes,
        &mut None,
        &mut None,
        &mut DfsMetrics::default(),
    )
}

/// Distinguish an exhausted DFS from a structural reason to defer to SAT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deferred {
    Dimensions,
    Deficit,
    /// Legacy status for callers reading earlier diagnostic results.
    LightLabels,
    Nodes,
}

/// Reconstruct simple generators and solve for output coordinates. The
/// resulting certificate concerns this tensor alone, never its preimage.
fn certificate(t: &TensorF2, pool: Vec<u64>) -> Vec<Triple> {
    let [a, b, _] = t.dims;
    let mut basis = [(0u64, 0u64); 64];
    let mut terms = Vec::new();
    for x in pool {
        if terms.len() == 64 {
            break;
        }
        let mut v = x;
        let mut c = 1u64 << terms.len();
        while v != 0 {
            let i = v.trailing_zeros() as usize;
            if basis[i].0 == 0 {
                basis[i] = (v, c);
                let mut term = [0u32; 3];
                for j in 0..a * b {
                    if x >> j & 1 != 0 {
                        term[0] |= 1 << (j / b);
                        term[1] |= 1 << (j % b);
                    }
                }
                terms.push(term);
                break;
            }
            v ^= basis[i].0;
            c ^= basis[i].1;
        }
    }
    for k in 0..t.dims[2] {
        let mut v = t
            .bits
            .iter()
            .enumerate()
            .fold(0u64, |m, (i, x)| m | ((((x >> k) & 1) as u64) << i));
        while v != 0 {
            let (row, mut c) = basis[v.trailing_zeros() as usize];
            assert_ne!(row, 0);
            v ^= row;
            while c != 0 {
                terms[c.trailing_zeros() as usize][2] ^= 1 << k;
                c &= c - 1;
            }
        }
    }
    terms.retain(|t| t[2] != 0);
    terms
}

#[derive(Debug)]
pub enum Outcome {
    Excluded,
    Cover(Vec<Triple>),
    Deferred(Deferred),
}

/// Same decisions as quotient, with explicit reasons and checked covers.
pub fn diagnose(t: &TensorF2, cap: usize, nodes: usize) -> Outcome {
    measured(t, cap, nodes, &mut DfsMetrics::default())
}
/// Report work past the first 4096 nodes without restarting the DFS.
pub fn measured(t: &TensorF2, cap: usize, nodes: usize, stats: &mut DfsMetrics) -> Outcome {
    *stats = Default::default();
    let mut proof = Some(Vec::new());
    let mut reason = None;
    match run_quotient(t, cap, nodes, &mut proof, &mut reason, stats) {
        Bound::Excluded => Outcome::Excluded,
        Bound::Limit => Outcome::Deferred(reason.unwrap()),
        Bound::Open => {
            let [a, b, _] = t.dims;
            let w = if cap >= a * b {
                t.bits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0)
                    .map(|(i, &v)| [1 << (i / b), 1 << (i % b), v])
                    .collect()
            } else {
                certificate(t, proof.unwrap())
            };
            assert!(w.len() <= cap && t.verified(&w));
            Outcome::Cover(w)
        }
    }
}

fn run_quotient(
    t: &TensorF2,
    cap: usize,
    nodes: usize,
    proof: &mut Option<Vec<u64>>,
    reason: &mut Option<Deferred>,
    stats: &mut DfsMetrics,
) -> Bound {
    let [a, b, _] = t.dims;
    if rank(t.bits.iter().copied()) > cap {
        return Bound::Excluded;
    }
    if cap >= a * b {
        return Bound::Open;
    }
    if pencil::bound(t).is_some_and(|p| p.lower() > cap) {
        return Bound::Excluded;
    }
    if a * b > 64 || a + b > 16 || nodes == 0 {
        *reason = Some(if nodes == 0 {
            Deferred::Nodes
        } else {
            Deferred::Dimensions
        });
        return Bound::Limit;
    }
    // Each simple term contributes to at most half the contractions of
    // a mode, including the zero functional in the denominator.
    for (n, m, transposed) in [(a, b, false), (b, a, true)] {
        if n > 7 {
            continue;
        }
        let mut v = [0u32; 32];
        let mut sum = 0;
        for s in 1usize..1 << n {
            let i = s.trailing_zeros() as usize;
            for (j, w) in v[..m].iter_mut().enumerate() {
                *w ^= t.bits[if transposed { j * b + i } else { i * b + j }]
            }
            sum += rank(v[..m].iter().copied());
        }
        if sum > cap * (1 << (n - 1)) {
            return Bound::Excluded;
        }
    }
    let mut rows = [0; 32];
    for (i, &v) in t.bits.iter().enumerate() {
        for j in ones(v) {
            rows[j] |= 1u64 << i
        }
    }
    let (l, r) = basis64(&rows);
    let d = cap - r;
    if d > 5 {
        *reason = Some(Deferred::Deficit);
        return Bound::Limit;
    }
    // Precompute the linear quotient map on each factor combination.
    let mut labels = Labels {
        groups: Default::default(),
        candidates: vec![],

        goal: cap,
        d,
    };
    let cols: Vec<_> = (0..a * b).map(|i| normal(&l, 1 << i)).collect();
    for x in 1u32..1 << a {
        let step = ones(x).fold(0u64, |z, i| z | (1 << (i * b)));
        let mut ylabels = [0u64; 16];
        for (j, h) in ylabels.iter_mut().enumerate().take(b) {
            *h = ones(x).fold(0, |z, i| z ^ cols[i * b + j])
        }
        let mut q = 0;
        for s in 1usize..1 << b {
            q ^= ylabels[s.trailing_zeros() as usize];
            if q == 0 || d != 0 {
                labels
                    .groups
                    .entry(q)
                    .or_default()
                    .push(step * ((s ^ (s >> 1)) as u64));
            }
        }
    }
    let (zero, k) = basis64(labels.groups.get(&0).map_or(&[], Vec::as_slice));
    if d == 0 {
        if k >= cap {
            if let Some(out) = proof {
                out.extend_from_slice(labels.groups.get(&0).map_or(&[], Vec::as_slice));
            }
        }
        return if k < cap {
            Bound::Excluded
        } else {
            Bound::Open
        };
    }

    // All differences of two generators in one class lie in L.
    // Count their joint rank, not their sum over classes. A d-dimensional
    // quotient adds at most one representative per nonzero label.
    let mut differences = zero;
    let mut joint = k;

    for (&q, xs) in &labels.groups {
        if q == 0 || xs.len() < 2 {
            continue;
        }
        let mut basis = zero;
        let mut w = 0;
        for x in &xs[1..] {
            if add(&mut basis, xs[0] ^ x) {
                w += 1;
                joint += add(&mut differences, xs[0] ^ x) as usize;
            }
        }
        if w > 0 {
            labels.candidates.push((w, q));
        }
    }
    if joint + (1usize << d) - 1 < cap {
        return Bound::Excluded;
    }
    labels.candidates.sort_unstable_by(|a, b| b.cmp(a));
    let top = |p: usize| {
        k + (1usize << d) - 1
            + labels
                .candidates
                .iter()
                .take((1usize << p) - 1)
                .map(|x| x.0)
                .sum::<usize>()
    };
    if top(d) < cap {
        return Bound::Excluded;
    }
    // A feasible quotient has a basis of occupied classes. When a
    // positive-weight basis is not forced we also need zero-weight classes.
    // The ordering stays deterministic even under a node budget.
    if top(d - 1) >= cap {
        let positive: std::collections::BTreeSet<_> =
            labels.candidates.iter().map(|&(_, q)| q).collect();
        labels.candidates.extend(
            labels
                .groups
                .keys()
                .filter(|q| **q != 0 && !positive.contains(*q))
                .map(|&q| (0, q)),
        );
    }
    let mut left = nodes;
    *reason = Some(Deferred::Nodes);
    let result = labels.visit(&mut vec![0], 0, &mut left, stats, proof);
    if let Some(after) = stats.after {
        stats.extra_ns = after.elapsed().as_nanos() as u64
    }
    result
}
impl Plan {
    /// Short-circuit only on an unresolved child. Excluding the parent
    /// requires successful tests of every graph in the cover.
    pub fn screen(&self, cap: usize, nodes_per_child: usize) -> (Bound, usize) {
        let Some(goal) = self.target(cap) else {
            return (Bound::Excluded, 0);
        };
        if goal < self.span {
            return (Bound::Excluded, 0);
        }
        for j in 0..self.branches() {
            let result = quotient(&self.child(j), goal, nodes_per_child);
            if result != Bound::Excluded {
                return (result, j + 1);
            }
        }
        (Bound::Excluded, self.branches())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhaustive_cubes() {
        // Exact ranks via breadth-first sums of simple tensors, independent of SAT.
        let mut dist = [usize::MAX; 256];
        dist[0] = 0;
        let mut queue = std::collections::VecDeque::from([0usize]);
        while let Some(x) = queue.pop_front() {
            for a in 1..4 {
                for b in 1..4 {
                    for c in 1..4 {
                        let mut y = x;
                        for i in 0..2 {
                            for j in 0..2 {
                                if a >> i & b >> j & 1 == 1 {
                                    y ^= c << (4 * i + 2 * j)
                                }
                            }
                        }
                        if dist[y] == usize::MAX {
                            dist[y] = 1 + dist[x];
                            queue.push_back(y)
                        }
                    }
                }
            }
        }
        for (x, r) in dist.into_iter().enumerate() {
            let mut t = TensorF2::zero([2; 3]);
            for i in 0..4 {
                t.bits[i] = ((x >> (2 * i)) & 3) as u32
            }
            capacity::tests::oracle(&t, r);
            for cap in r.saturating_sub(1)..=r + 1 {
                let (out, _) = profile::search(&t, 0, cap, 20000);
                if let Some(plan) = mixed::Mixed::fixed(&t, &[(0, 3)]) {
                    let tree = adaptive::ReductionTree {
                        config: Default::default(),
                    };
                    let result = lift::cover(&t, &plan, cap, &tree, 20_000, 8);
                    match result {
                        adaptive::Decision::Excluded => assert!(r > cap),
                        adaptive::Decision::VerifiedModel(w) => {
                            assert!(r <= cap && w.len() <= cap && t.verified(&w))
                        }
                        _ => panic!("incomplete lift"),
                    }
                }
                match out {
                    adaptive::Decision::Excluded => assert!(r > cap),
                    adaptive::Decision::VerifiedModel(w) => {
                        assert!(w.len() <= cap && t.verified(&w) && r <= cap)
                    }
                    _ => panic!("incomplete cube"),
                }
            }
            for cap in 0..=4 {
                let b = quotient(&t, cap, 2000);
                match diagnose(&t, cap, 2000) {
                    Outcome::Excluded => assert_eq!(b, Bound::Excluded),
                    Outcome::Deferred(_) => assert_eq!(b, Bound::Limit),
                    Outcome::Cover(w) => {
                        assert_eq!(b, Bound::Open);
                        assert!(t.verified(&w) && w.len() <= cap);
                    }
                }
                if cap >= r {
                    assert_ne!(b, Bound::Excluded)
                }
                if b == Bound::Open {
                    assert!(cap >= r)
                }
                if let Some(plan) = discover(&t, cap, &[], Budget::default()) {
                    if cap >= r {
                        assert_ne!(plan.screen(cap, 2000).0, Bound::Excluded)
                    }
                }
            }
        }
    }
    #[test]
    fn permuted_and_mixed() {
        let mut t = TensorF2::zero([5, 6, 7]);
        for i in 0..5 {
            t.toggle([
                (1 << i) ^ if i > 0 { 1 } else { 0 },
                (1 << i) ^ 32,
                (1 << i) ^ 64,
            ])
        }
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let x = permute(&t, order);
            assert_eq!(flattenings(&x), [5; 3]);
            assert_eq!(quotient(&x, 5, 1000), Bound::Open);
            assert_eq!(quotient(&x, 4, 0), Bound::Excluded);
            assert!(!directions(&x, 8).is_empty());
        }
        assert!(
            discover(
                &t,
                7,
                &[],
                Budget {
                    branches: 1,
                    ..Default::default()
                }
            )
            .is_none()
        );
    }
    #[test]
    fn distinct_row_spaces() {
        for (k, size) in [(1, 63), (2, 651), (3, 1395)] {
            let v = spaces(6, k, 2000);
            assert_eq!(v.len(), size);
            let mut unique = std::collections::BTreeSet::new();
            for rows in v {
                let mut all = vec![0u32];
                for r in rows {
                    for i in 0..all.len() {
                        all.push(all[i] ^ r)
                    }
                }
                all.sort_unstable();
                assert!(unique.insert(all))
            }
        }
    }
}

/// Select weak and strong slices in each mode, including dense functionals
/// when they have unusually small rank. Large modes still get axis tests.
pub fn selected(t: &TensorF2) -> Vec<(usize, u32, usize)> {
    let all = directions(t, 10);
    let mut out = vec![];
    for a in 0..3 {
        let mut hits: Vec<_> = all.iter().copied().filter(|x| x.0 == a).collect();
        if hits.is_empty() {
            let u = permute(t, [a, (a + 1) % 3, (a + 2) % 3]);
            for (i, s) in u.bits.chunks(u.dims[1]).enumerate() {
                let r = rank(s.iter().copied());
                if r > 0 {
                    hits.push((a, 1 << i, r))
                }
            }
        }
        hits.sort_by_key(|&(_, h, k)| (k, std::cmp::Reverse(h.count_ones()), h));
        out.extend(hits.iter().take(3).copied());
        out.extend(hits.iter().rev().take(2).copied());
    }
    out.sort_unstable();
    out.dedup();
    out
}

impl super::Formula {
    fn xor_pair(&mut self, a: i32, b: i32) -> i32 {
        let x = self.next();
        self.cnf.extend([
            vec![-a, -b, -x],
            vec![a, b, -x],
            vec![a, -b, x],
            vec![-a, b, x],
        ]);
        x
    }
    // Unary counter. State j is true iff at least j+1 literals seen were true.
    fn require_count(&mut self, xs: &[i32], k: usize) {
        if k == 0 {
            return;
        }
        if k > xs.len() {
            self.cnf.push(vec![]);
            return;
        }
        if k == 1 {
            self.cnf.push(xs.to_vec());
            return;
        }
        let mut row = vec![];
        for &x in xs {
            let old = row.len();
            if row.len() < k {
                let last = if let Some(&v) = row.last() {
                    self.and(v, x)
                } else {
                    x
                };
                row.push(last);
            }
            for j in (0..old).rev() {
                // The newly introduced threshold already has its exact value.
                if j == 0 {
                    row[0] = -self.and(-x, -row[0])
                } else {
                    let y = self.and(row[j - 1], x);
                    row[j] = -self.and(-row[j], -y)
                }
            }
        }
        self.cnf.push(vec![row[k - 1]])
    }
    pub(super) fn tensor_cuts(
        &mut self,
        t: &TensorF2,
        axes: &[Vec<usize>; 3],
        vars: &[[Vec<i32>; 3]],
    ) {
        for (a, h, k) in selected(t) {
            let xs: Vec<_> = vars
                .iter()
                .map(|row| {
                    axes[a]
                        .iter()
                        .zip(&row[a])
                        .filter_map(|(&j, &x)| ((h >> j) & 1 != 0).then_some(x))
                        .reduce(|u, v| self.xor_pair(u, v))
                        .unwrap()
                })
                .collect();
            self.require_count(&xs, k)
        }
    }
}

/// A projected SAT model certifies only a child. No API in this module
/// can return it as a decomposition of the parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChildCheck {
    Model(Vec<Triple>),
    DoubleUnsat,
    Unknown,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Review {
    pub result: Bound,
    pub visited: usize,
    pub algebraic_cuts: usize,
    pub koszul_tests: usize,
    pub koszul_cuts: usize,
    pub split_nodes: usize,
    pub removed: usize,
    pub checks: Vec<(usize, ChildCheck)>,
}
impl Plan {
    /// Visit the OR cover. If there are at most max_sat survivors, test those
    /// children on their own tensors, with independent parity encodings for
    /// negative decisions. Never use prefixes from another coordinate system.
    pub fn refine(&self, cap: usize, nodes: usize, max_sat: usize, ms: u64) -> Review {
        let mut report = Review {
            result: Bound::Limit,
            visited: 0,
            algebraic_cuts: 0,
            koszul_tests: 0,
            koszul_cuts: 0,
            split_nodes: 0,
            removed: 0,
            checks: vec![],
        };
        let Some(goal) = self.target(cap) else {
            report.result = Bound::Excluded;
            return report;
        };
        let mut pending = vec![];
        for i in 0..self.branches() {
            report.visited += 1;
            let t = self.child(i);
            let prep = super::centroid::prepare(&t, goal, 256);
            report.koszul_tests += prep.koszul_tests;
            report.koszul_cuts += prep.koszul_cut as usize;
            report.split_nodes += (prep.block_count > 1) as usize;
            report.removed += prep.removed.len();
            let b = if prep.bound > goal {
                Bound::Excluded
            } else if let Some(block) = &prep.remaining {
                quotient(&block.tensor, goal - prep.removed.len(), nodes)
            } else {
                Bound::Open
            };
            if b == Bound::Excluded {
                report.algebraic_cuts += 1;
                continue;
            }
            if b == Bound::Open {
                report.result = Bound::Open
            }
            if pending.len() == max_sat {
                return report;
            }
            pending.push((i, t, b, prep));
        }
        for (i, t, b, prep) in pending {
            let Some(block) = &prep.remaining else {
                report
                    .checks
                    .push((i, ChildCheck::Model(prep.restore(&t, &[]))));
                continue;
            };
            let subcap = goal - prep.removed.len();
            let result =
                match block
                    .tensor
                    .complete_ordered(subcap, ms, 1, &[], Encoding::NativeXor)
                {
                    Answer::Verified(w) => ChildCheck::Model(prep.restore(&t, &w)),
                    Answer::Unknown => ChildCheck::Unknown,
                    Answer::Unsat => {
                        match block
                            .tensor
                            .complete_ordered(subcap, ms, 1, &[], Encoding::ChainCnf)
                        {
                            Answer::Unsat => {
                                assert_ne!(
                                    b,
                                    Bound::Open,
                                    "SAT disagrees with a constructive quotient span"
                                );
                                ChildCheck::DoubleUnsat
                            }
                            Answer::Unknown => ChildCheck::Unknown,
                            Answer::Verified(_) => {
                                panic!("conflicting decisions for the same projection")
                            }
                        }
                    }
                };
            if let ChildCheck::Model(w) = &result {
                assert!(w.len() <= goal && t.verified(w));
                report.result = Bound::Open
            }
            report.checks.push((i, result));
        }
        if report.algebraic_cuts
            + report
                .checks
                .iter()
                .filter(|(_, r)| *r == ChildCheck::DoubleUnsat)
                .count()
            == self.branches()
        {
            report.result = Bound::Excluded
        }
        report
    }
}

#[cfg(test)]
mod controls {
    use super::*;
    fn next(s: &mut u32) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    }
    #[test]
    fn cardinality_truth_table() {
        for n in 1..=7 {
            for k in 0..=n + 1 {
                let mut f = super::super::Formula::default();
                let xs: Vec<_> = (0..n).map(|_| f.next()).collect();
                f.require_count(&xs, k);
                // Evaluate gate clauses by unit propagation with every input pinned.
                for mask in 0u32..1 << n {
                    let mut v = vec![None; f.n as usize + 1];
                    for i in 0..n {
                        v[i + 1] = Some(mask >> i & 1 != 0)
                    }
                    let mut ok = true;
                    for row in &f.cnf {
                        if row
                            .iter()
                            .any(|&lit| v[lit.unsigned_abs() as usize] == Some(lit > 0))
                        {
                            continue;
                        }
                        let un: Vec<_> = row
                            .iter()
                            .copied()
                            .filter(|lit| v[lit.unsigned_abs() as usize].is_none())
                            .collect();
                        if un.is_empty() {
                            ok = false;
                            break;
                        }
                        assert_eq!(un.len(), 1);
                        let x = un[0];
                        v[x.unsigned_abs() as usize] = Some(x > 0)
                    }
                    assert_eq!(ok, mask.count_ones() as usize >= k);
                }
            }
        }
    }
    #[test]
    fn planted_two_and_three() {
        for k in [2, 3] {
            let mut seed = 12345u32;
            let mut hits = 0;
            for _ in 0..128 {
                let mut t = TensorF2::zero([6, 6, 6]);
                let terms: Vec<Triple> = (0..9)
                    .map(|_| std::array::from_fn(|_| 1 + next(&mut seed) % 63))
                    .collect();
                for &term in &terms {
                    t.toggle(term)
                }
                if flattenings(&t) != [6; 3] {
                    continue;
                }
                let Some(p) = discover(
                    &t,
                    9,
                    &terms,
                    Budget {
                        max_cuts: k,
                        candidates: 32,
                        ..Budget::default()
                    },
                ) else {
                    continue;
                };
                if p.masks.len() != k {
                    continue;
                }
                assert!(t.verified(&terms));
                // Project the known decomposition independently of Plan::child.
                let [a, b, c] = p.axes();
                let nonpivots: Vec<_> = (0..6)
                    .filter(|&j| !p.masks.iter().any(|x| x.trailing_zeros() as usize == j))
                    .collect();
                let mut survived = 0;
                for i in 0..p.branches() {
                    let child = p.child(i);
                    let mut w = vec![];
                    for u in &terms {
                        let mut x = nonpivots
                            .iter()
                            .enumerate()
                            .fold(0u32, |w, (j, &q)| w | (((u[a] >> q) & 1) << j));
                        for (j, h) in p.masks.iter().rev().enumerate() {
                            if (u[a] & h).count_ones() % 2 != 0 {
                                x ^= ((i >> ((6 - k) * j)) & ((1 << (6 - k)) - 1)) as u32
                            }
                        }
                        if x != 0 {
                            w.push([x, u[b], u[c]])
                        }
                    }
                    assert!(child.verified(&w));
                    assert_eq!(flattenings(&child)[0], 6 - k);
                    if w.len() <= 9 - k {
                        survived += 1;
                        assert_ne!(quotient(&child, 9 - k, 4096), Bound::Excluded)
                    }
                }
                assert!(survived > 0);
                assert_ne!(p.refine(9, 256, 2, 0).result, Bound::Excluded);
                hits += 1;
                if hits >= 4 {
                    break;
                }
            }
            assert_eq!(hits, 4)
        }
    }
    #[test]
    fn sparse_child_sat_and_limits() {
        let mut t = TensorF2::zero([2, 2, 2]);
        for x in [[1, 1, 1], [1, 2, 2], [2, 1, 2]] {
            t.toggle(x)
        }
        let p = discover(&t, 3, &[], Budget::default()).unwrap();
        let budget = p.branches();
        let r = p.refine(3, 0, budget, 2000);
        assert_eq!(r.visited, budget);
        assert_eq!(r.result, Bound::Open);
        assert!(!r.checks.is_empty());
        for (i, v) in r.checks {
            let ChildCheck::Model(w) = v else { panic!() };
            assert!(p.child(i).verified(&w));
            assert!(w.len() <= 2)
        }
        assert_ne!(p.refine(3, 0, 0, 0).result, Bound::Excluded);
    }
}

#[cfg(test)]
mod extended_oracle {
    use super::*;
    #[test]
    fn exact_binary_2x3x2() {
        let mut moves = Vec::new();
        for a in 1..4 {
            for b in 1..8 {
                for c in 1..4 {
                    let mut t = TensorF2::zero([2, 3, 2]);
                    t.toggle([a, b, c]);
                    moves.push(t.bits.iter().rev().fold(0usize, |x, &v| 4 * x + v as usize));
                }
            }
        }
        let mut distance = [usize::MAX; 4096];
        distance[0] = 0;
        let mut q = std::collections::VecDeque::from([0]);
        while let Some(i) = q.pop_front() {
            for &m in &moves {
                if distance[i ^ m] == usize::MAX {
                    distance[i ^ m] = distance[i] + 1;
                    q.push_back(i ^ m)
                }
            }
        }
        for (i, d) in distance.into_iter().enumerate() {
            let t = TensorF2 {
                dims: [2, 3, 2],
                bits: (0..6).map(|j| ((i >> (2 * j)) & 3) as u32).collect(),
            };
            capacity::tests::oracle(&t, d);
            assert!(subspace::separate(&t, 1, d, 64).certificate.is_none());
            for cap in d.saturating_sub(1)..=5 {
                match diagnose(&t, cap, 4096) {
                    Outcome::Cover(w) => assert!(d <= cap && w.len() <= cap && t.verified(&w)),
                    Outcome::Excluded => assert!(d > cap),
                    Outcome::Deferred(reason) => panic!("unexpected deferral {reason:?}"),
                }
            }
        }
    }
}
