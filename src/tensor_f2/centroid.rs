//! Concision and direct sums over F2. Matrices below act on factor columns,
//! hence the three row matrices represent (X transpose, Y transpose, Z).
use super::{
    TensorF2, Triple,
    reduce::{ones, permute, rank},
};

pub type Maps = [Vec<u32>; 3];
fn apply(rows: &[u32], x: u32) -> u32 {
    rows.iter()
        .enumerate()
        .fold(0, |v, (i, r)| v | (((r & x).count_ones() & 1) << i))
}
fn compose(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter()
        .map(|&r| ones(r).fold(0, |v, i| v ^ b[i]))
        .collect()
}
fn mul(a: &Maps, b: &Maps) -> Maps {
    std::array::from_fn(|i| compose(&a[i], &b[i]))
}
fn identity(d: [usize; 3]) -> Maps {
    d.map(|n| (0..n).map(|i| 1 << i).collect())
}
pub fn transform(t: &TensorF2, m: &Maps) -> TensorF2 {
    let mut out = TensorF2::zero(m.each_ref().map(Vec::len));
    for (i, &r) in m[0].iter().enumerate() {
        for (j, &s) in m[1].iter().enumerate() {
            let mut x = 0;
            for a in ones(r) {
                for b in ones(s) {
                    x ^= t.bits[a * t.dims[1] + b]
                }
            }
            out.bits[i * out.dims[1] + j] = apply(&m[2], x);
        }
    }
    out
}
#[derive(Clone, Debug)]
pub struct Block {
    pub tensor: TensorF2,
    /// Coordinate injection of each compact factor into the original tensor.
    pub lift: Maps,
}
impl Block {
    pub fn expand(&self) -> TensorF2 {
        transform(&self.tensor, &self.lift)
    }
    pub fn lift_term(&self, x: Triple) -> Triple {
        std::array::from_fn(|i| apply(&self.lift[i], x[i]))
    }
    pub fn width(&self) -> usize {
        *self.tensor.dims.iter().max().unwrap()
    }
    /// A concise one-dimensional mode leaves an ordinary full rank matrix.
    pub fn matrix_terms(&self) -> Option<Vec<Triple>> {
        let a = self.tensor.dims.iter().position(|&n| n == 1)?;
        let b = (a + 1) % 3;
        let c = (a + 2) % 3;
        let u = permute(&self.tensor, [a, b, c]);
        let terms: Vec<_> = u
            .bits
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let mut x = [0; 3];
                x[a] = 1;
                x[b] = 1 << i;
                x[c] = r;
                self.lift_term(x)
            })
            .collect();
        assert_eq!(terms.len(), self.width());
        Some(terms)
    }
}
// Keep independent coordinate slices and record the inverse on the support.
fn support(t: &TensorF2, a: usize) -> (Vec<u32>, Vec<u32>) {
    let u = permute(t, [a, (a + 1) % 3, (a + 2) % 3]);
    let mut piv: Vec<Option<(Vec<u32>, u32)>> = vec![None; 32 * u.dims[1]];
    let mut ids = vec![];
    let mut back = vec![];
    for (i, s) in u.bits.chunks(u.dims[1]).enumerate() {
        let mut row = s.to_vec();
        let mut coeff = 0;
        while let Some(j) = row.iter().position(|&v| v != 0) {
            let k = j * 32 + row[j].trailing_zeros() as usize;
            if let Some((r, m)) = &piv[k] {
                for (x, y) in row.iter_mut().zip(r) {
                    *x ^= *y
                }
                coeff ^= m
            } else {
                let bit = 1u32 << ids.len();
                ids.push(1 << i);
                piv[k] = Some((row, coeff ^ bit));
                coeff = bit;
                break;
            }
        }
        back.push(coeff);
    }
    (ids, back)
}
/// The zero tensor has empty support and no blocks.
pub fn concise(t: &TensorF2) -> Option<Block> {
    if t.bits.iter().all(|&x| x == 0) {
        return None;
    }
    let axes: [_; 3] = std::array::from_fn(|a| support(t, a));
    let rows = axes.each_ref().map(|(r, _)| r.clone());
    Some(Block {
        tensor: transform(t, &rows),
        lift: axes.map(|(_, v)| v),
    })
}

// Stream equations. Only pivot rows are retained.
struct System {
    piv: Vec<Vec<u64>>,
    row: Vec<u64>,
    rank: usize,
}
fn set(v: &mut [u64], i: usize) {
    v[i / 64] ^= 1 << (i % 64)
}
fn bit(v: &[u64], i: usize) -> bool {
    v[i / 64] >> (i % 64) & 1 != 0
}
impl System {
    fn new(n: usize) -> Self {
        Self {
            piv: vec![vec![]; n],
            row: vec![0; n.div_ceil(64)],
            rank: 0,
        }
    }
    fn push(&mut self) {
        for a in 0..self.row.len() {
            while self.row[a] != 0 {
                let p = a * 64 + self.row[a].trailing_zeros() as usize;
                if self.piv[p].is_empty() {
                    self.piv[p] = self.row.clone();
                    self.rank += 1;
                    self.row.fill(0);
                    return;
                }
                for j in a..self.row.len() {
                    self.row[j] ^= self.piv[p][j]
                }
            }
        }
    }
    fn kernel(&self) -> Vec<Vec<u64>> {
        let mut out = vec![];
        for (i, r) in self.piv.iter().enumerate() {
            if !r.is_empty() {
                continue;
            }
            let mut v = vec![0; self.row.len()];
            set(&mut v, i);
            for (j, p) in self.piv.iter().enumerate().rev() {
                if p.iter()
                    .zip(&v)
                    .fold(0u64, |z, (x, y)| z ^ (x & y))
                    .count_ones()
                    % 2
                    != 0
                {
                    set(&mut v, j)
                }
            }
            out.push(v)
        }
        out
    }
}
fn basis(t: &TensorF2) -> Vec<Maps> {
    let [a, b, c] = t.dims;
    let off = [0, a * a, a * a + b * b];
    let n = off[2] + c * c;
    let mut sys = System::new(n);
    for i in 0..a {
        for j in 0..b {
            for k in 0..c {
                for axis in 0..2 {
                    for s in ones(t.bits[i * b + j]) {
                        set(&mut sys.row, off[2] + k * c + s)
                    }
                    if axis == 0 {
                        for x in 0..a {
                            if t.bits[x * b + j] >> k & 1 != 0 {
                                set(&mut sys.row, i * a + x)
                            }
                        }
                    } else {
                        for y in 0..b {
                            if t.bits[i * b + y] >> k & 1 != 0 {
                                set(&mut sys.row, off[1] + j * b + y)
                            }
                        }
                    }
                    sys.push();
                    // Identity always solves the remaining equations.
                    if sys.rank + 1 == n {
                        return vec![identity(t.dims)];
                    }
                }
            }
        }
    }
    sys.kernel()
        .iter()
        .map(|v| {
            std::array::from_fn(|a| {
                let m = t.dims[a];
                (0..m)
                    .map(|i| (0..m).fold(0, |x, j| x | ((bit(v, off[a] + i * m + j) as u32) << j)))
                    .collect()
            })
        })
        .collect()
}
fn idempotents(bs: &[Maps], dims: [usize; 3]) -> Vec<Maps> {
    if bs.len() == 1 {
        return vec![identity(dims)];
    }
    let mut sys = System::new(bs.len());
    let sq: Vec<_> = bs.iter().map(|v| mul(v, v)).collect();
    for a in 0..3 {
        for i in 0..dims[a] {
            for j in 0..dims[a] {
                for (k, v) in bs.iter().enumerate() {
                    if (sq[k][a][i] ^ v[a][i]) >> j & 1 != 0 {
                        set(&mut sys.row, k)
                    }
                }
                sys.push();
            }
        }
    }
    let e = sys.kernel();
    let mut parts = vec![identity(dims)];
    for v in &e {
        let b: Maps = std::array::from_fn(|a| {
            (0..dims[a])
                .map(|i| {
                    bs.iter()
                        .enumerate()
                        .filter(|(k, _)| bit(v, *k))
                        .fold(0, |z, (_, m)| z ^ m[a][i])
                })
                .collect()
        });
        let old = std::mem::take(&mut parts);
        for p in old {
            let one = mul(&p, &b);
            let other =
                std::array::from_fn(|a| p[a].iter().zip(&one[a]).map(|(x, y)| x ^ y).collect());
            for z in [one, other] {
                if z[0].iter().any(|&r| r != 0) {
                    parts.push(z)
                }
            }
        }
    }
    assert_eq!(parts.len(), e.len());
    parts
}
#[derive(Debug)]
pub struct Split {
    pub center: Vec<Maps>,
    pub projectors: Vec<Maps>,
    pub blocks: Vec<Block>,
}
impl Split {
    pub fn lower_bound(&self) -> usize {
        self.blocks.iter().map(Block::width).sum()
    }
    /// Lower bounds within different blocks cannot in general be added.
    pub fn improved(&self, bounds: &[usize]) -> usize {
        assert_eq!(bounds.len(), self.blocks.len());
        self.lower_bound()
            + self
                .blocks
                .iter()
                .zip(bounds)
                .map(|(x, &b)| b.saturating_sub(x.width()))
                .max()
                .unwrap_or(0)
    }
}
pub fn split(t: &TensorF2) -> Split {
    let Some(c) = concise(t) else {
        return Split {
            center: vec![],
            projectors: vec![],
            blocks: vec![],
        };
    };
    split_compact(c)
}
pub(super) fn split_compact(c: Block) -> Split {
    let center = basis(&c.tensor);
    let projectors = idempotents(&center, c.tensor.dims);
    if projectors.len() == 1 {
        return Split {
            center,
            projectors,
            blocks: vec![c],
        };
    }
    let blocks: Vec<_> = projectors
        .iter()
        .map(|p| {
            let mut b = concise(&transform(&c.tensor, p)).unwrap();
            b.lift = mul(&c.lift, &b.lift);
            b
        })
        .collect();
    for i in 0..3 {
        assert_eq!(
            blocks.iter().map(|b| b.tensor.dims[i]).sum::<usize>(),
            c.tensor.dims[i]
        )
    }
    Split {
        center,
        projectors,
        blocks,
    }
}

fn inverse(rows: &[u32]) -> Option<Vec<u32>> {
    let mut r = rows.to_vec();
    let mut inv: Vec<_> = (0..r.len()).map(|i| 1u32 << i).collect();
    for i in 0..r.len() {
        let j = (i..r.len()).find(|&j| r[j] >> i & 1 != 0)?;
        r.swap(i, j);
        inv.swap(i, j);
        for j in 0..r.len() {
            if j != i && r[j] >> i & 1 != 0 {
                r[j] ^= r[i];
                inv[j] ^= inv[i]
            }
        }
    }
    Some(inv)
}
impl Split {
    /// Candidate symmetries in the concise coordinates. Only sample basis
    /// elements and their translates by the identity. No group completeness claim.
    pub fn automorphisms(&self) -> Vec<Maps> {
        if self.center.len() < 2 {
            return vec![];
        }
        let id = identity(self.center[0].each_ref().map(Vec::len));
        let mut out = vec![];
        for b in &self.center {
            for add in [false, true] {
                let mut u = b.clone();
                if add {
                    for r in &mut u {
                        for (i, x) in r.iter_mut().enumerate() {
                            *x ^= 1 << i
                        }
                    }
                }
                if u == id {
                    continue;
                }
                let Some(inv) = inverse(&u[2]) else { continue };
                for a in 0..2 {
                    if rank(u[a].iter().copied()) != u[a].len() {
                        continue;
                    }
                    let mut v = id.clone();
                    v[a] = u[a].clone();
                    v[2] = inv.clone();
                    if !out.contains(&v) {
                        out.push(v)
                    }
                }
            }
        }
        out
    }
}

/// A block has a certificate at its flattening bound when one of the
/// widest modes has only rank-one coordinate slices in this basis.
fn tight(block: &Block) -> Option<Vec<Triple>> {
    if let Some(w) = block.matrix_terms() {
        return Some(w);
    }
    let t = &block.tensor;
    'axis: for a in 0..3 {
        if t.dims[a] != block.width() {
            continue;
        }
        let b = (a + 1) % 3;
        let c = (a + 2) % 3;
        let u = permute(t, [a, b, c]);
        let mut terms = vec![];
        for (i, s) in u.bits.chunks(u.dims[1]).enumerate() {
            let v = *s.iter().find(|&&x| x != 0)?;
            if s.iter().any(|&x| x != 0 && x != v) {
                continue 'axis;
            }
            let mut x = [0; 3];
            x[a] = 1 << i;
            x[b] = s
                .iter()
                .enumerate()
                .fold(0, |m, (j, &r)| m | (((r != 0) as u32) << j));
            x[c] = v;
            terms.push(block.lift_term(x))
        }
        return Some(terms);
    }
    None
}
#[derive(Debug)]
pub struct Prepared {
    pub bound: usize,
    pub block_count: usize,
    pub removed: Vec<Triple>,
    pub remaining: Option<Block>,
    pub koszul_tests: usize,
    pub koszul_cut: bool,
}
impl Prepared {
    pub fn restore(&self, t: &TensorF2, terms: &[Triple]) -> Vec<Triple> {
        let mut w = self.removed.clone();
        if let Some(b) = &self.remaining {
            w.extend(terms.iter().map(|&x| b.lift_term(x)))
        } else {
            assert!(terms.is_empty())
        }
        assert!(t.verified(&w));
        w
    }
}
/// Removing a block with a verified decomposition at its own maximum
/// flattening rank is exact by substitution. Keep other blocks together.
pub fn prepare(t: &TensorF2, cap: usize, limit: usize) -> Prepared {
    finish(t, cap, limit, screen(t, cap, limit))
}

/// Run inexpensive tests without computing the centroid.
pub(super) fn screen(t: &TensorF2, cap: usize, limit: usize) -> Prepared {
    let mut out = Prepared {
        bound: 0,
        block_count: 0,
        removed: vec![],
        remaining: None,
        koszul_tests: 0,
        koszul_cut: false,
    };
    let Some(c) = concise(t) else { return out };
    let test = super::koszul::compact(&c.tensor, cap, limit);
    out.koszul_tests = test.tested.len();
    out.bound = test.bound;
    if let Some(p) = super::reduce::pencil::bound(&c.tensor) {
        out.bound = out.bound.max(p.lower());
    }
    if out.bound > cap {
        out.koszul_cut = test.bound > cap && out.koszul_tests > 0;
    }
    out.remaining = Some(c);
    out
}

pub(super) fn finish(t: &TensorF2, cap: usize, limit: usize, mut out: Prepared) -> Prepared {
    if out.bound > cap {
        return out;
    }
    let Some(c) = out.remaining.take() else {
        return out;
    };
    let split = split_compact(c);
    out.block_count = split.blocks.len();
    let floor = split.lower_bound();
    out.bound = out.bound.max(floor);
    let mut rest = vec![];
    for b in split.blocks {
        if out.block_count > 1 && out.bound <= cap {
            let other = floor - b.width();
            let local = super::koszul::compact(&b.tensor, cap - other, limit);
            out.koszul_tests += local.tested.len();
            out.bound = out.bound.max(other + local.bound);
            if out.bound > cap {
                out.koszul_cut = true
            }
        }
        if let Some(ts) = tight(&b) {
            assert_eq!(ts.len(), b.width());
            assert!(b.expand().verified(&ts));
            out.removed.extend(ts)
        } else {
            rest.push(b)
        }
    }
    out.remaining = match rest.len() {
        0 => None,
        1 => rest.pop(),
        _ => {
            let mut residual = t.clone();
            for &x in &out.removed {
                residual.toggle(x)
            }
            concise(&residual)
        }
    };
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn next(s: &mut u32) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    }
    fn change(t: &TensorF2, s: &mut u32) -> TensorF2 {
        let mut m = identity(t.dims);
        for r in &mut m {
            for _ in 0..40 {
                let i = next(s) as usize % r.len();
                let j = next(s) as usize % r.len();
                if i != j {
                    r[i] ^= r[j]
                }
            }
        }
        transform(t, &m)
    }
    fn reconstruct(d: &Split, dims: [usize; 3]) -> TensorF2 {
        let mut t = TensorF2::zero(dims);
        for (i, p) in d.projectors.iter().enumerate() {
            assert_eq!(mul(p, p), *p);
            for q in &d.projectors[..i] {
                assert!(mul(p, q).iter().flatten().all(|&x| x == 0))
            }
            for (x, y) in t.bits.iter_mut().zip(d.blocks[i].expand().bits) {
                *x ^= y
            }
        }
        t
    }
    #[test]
    fn hidden_sum() {
        // A rank-three W tensor plus a full 1 x 3 x 3 matrix in padded space.
        let mut t = TensorF2::zero([5, 6, 7]);
        for x in [
            [1, 1, 2],
            [1, 2, 1],
            [2, 1, 1],
            [4, 4, 4],
            [4, 8, 8],
            [4, 16, 16],
        ] {
            t.toggle(x)
        }
        let mut seed = 76;
        for _ in 0..12 {
            let u = change(&t, &mut seed);
            let c = concise(&u).unwrap();
            assert_eq!(c.tensor.dims, [3, 5, 5]);
            assert_eq!(c.expand(), u);
            let d = split(&u);
            assert_eq!(d.blocks.len(), 2);
            assert_eq!(d.lower_bound(), 5);
            assert_eq!(reconstruct(&d, u.dims), u);
            let prep = prepare(&u, 6, 256);
            assert_eq!(prep.removed.len(), 3);
            assert_eq!(prep.remaining.as_ref().unwrap().tensor.dims, [2; 3]);
            let super::super::Answer::Verified(w) = u.complete(6, 2000, 1) else {
                panic!()
            };
            assert!(u.verified(&w));
            assert!(w.len() <= 6);
        }
    }
    #[test]
    fn field_and_units() {
        let mut f = TensorF2::zero([2; 3]);
        f.bits = vec![1, 2, 2, 3];
        let d = split(&f);
        assert_eq!(d.center.len(), 2);
        assert_eq!(d.blocks.len(), 1);
        let autos = d.automorphisms();
        assert!(!autos.is_empty());
        for m in autos {
            assert_eq!(transform(&f, &m), f)
        }
        assert!(split(&TensorF2::zero([3; 3])).blocks.is_empty());
    }
    #[test]
    fn planted() {
        let mut s = 13;
        for r in 1..=12 {
            for _ in 0..8 {
                let mut t = TensorF2::zero([5, 6, 7]);
                for _ in 0..r {
                    t.toggle([next(&mut s) & 31, next(&mut s) & 63, next(&mut s) & 127])
                }
                let d = split(&t);
                assert_eq!(reconstruct(&d, t.dims), t);
                assert!(d.lower_bound() <= r);
                let p = prepare(&t, r, 256);
                assert!(p.bound <= r);
                if p.remaining.is_none() {
                    assert!(t.verified(&p.removed))
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn three_incompatible_matrix_modes() {
    // The sum of block widths exceeds every individual flattening rank.
    let mut t = TensorF2::zero([5; 3]);
    for x in [
        [1, 1, 1],
        [1, 2, 2],
        [2, 4, 4],
        [4, 4, 8],
        [8, 8, 16],
        [16, 16, 16],
    ] {
        t.toggle(x)
    }
    let d = split(&t);
    assert_eq!(d.blocks.len(), 3);
    assert_eq!(d.lower_bound(), 6);
    assert_eq!(d.improved(&[3, 3, 3]), 7);
    let p = prepare(&t, 6, 256);
    assert_eq!(p.removed.len(), 6);
    assert!(p.remaining.is_none());
    assert!(t.verified(&p.removed));
    assert!(matches!(t.complete(5, 1000, 1), super::Answer::Unsat));
}
