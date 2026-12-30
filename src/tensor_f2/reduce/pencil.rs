//! Binary pencil lower bound from three contractions and singular pairs.
//! No assumption of block additivity or of a sufficiently large field.
use super::{TensorF2, ones, permute, rank};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pencil {
    pub ranks: [usize; 3],
    pub right: usize,
    pub left: usize,
    pub flattening: usize,
}

impl Pencil {
    /// Each term is active in two binary contractions. For t independent
    /// vectors z in M(ker N) intersect N(ker M), restrict the input to
    /// preimages with outputs (z,0),(0,z). These 2t columns are independent,
    /// so 2t term factors restrict to a basis there. Quotient out those
    /// factors and the span of z on the output. After the output quotient
    /// the remaining input support annihilates all selected columns, hence
    /// survives the factor quotient injectively. All three ranks drop by t.
    /// Transposed pairs annihilate z and survive, so repeat on the left.
    pub fn lower(self) -> usize {
        self.flattening
            .max((self.ranks.iter().sum::<usize>() + self.left + self.right).div_ceil(2))
    }
}

// Eliminate N while carrying M. Each dependency supplies the M image of
// one kernel generator. The columns are bit-packed vectors.
fn images(m: &[u32], n: &[u32]) -> Vec<u32> {
    let mut basis = [(0, 0); 32];
    let mut out = Vec::new();
    for (&a, &b) in m.iter().zip(n) {
        let (mut x, mut y) = (a, b);
        while y != 0 {
            let p = &mut basis[y.trailing_zeros() as usize];
            if p.1 == 0 {
                *p = (x, y);
                break;
            }
            x ^= p.0;
            y ^= p.1;
        }
        if y == 0 && x != 0 {
            out.push(x)
        }
    }
    out
}
fn pairs(m: &[u32], n: &[u32]) -> usize {
    let x = images(m, n);
    let y = images(n, m);
    rank(x.iter().copied()) + rank(y.iter().copied()) - rank(x.into_iter().chain(y))
}
pub(super) fn transpose(rows: &[u32], cols: usize) -> Vec<u32> {
    let mut out = vec![0; cols];
    for (i, &r) in rows.iter().enumerate() {
        for j in ones(r) {
            out[j] |= 1 << i
        }
    }
    out
}
pub(super) fn rows(m: &[u32], n: &[u32], cols: usize) -> Pencil {
    let mt = transpose(m, cols);
    let nt = transpose(n, cols);
    let ranks = [
        rank(m.iter().copied()),
        rank(n.iter().copied()),
        rank(m.iter().zip(n).map(|(x, y)| x ^ y)),
    ];
    let slices = (ranks.iter().filter(|&&v| v > 0).count()).saturating_sub(1);
    Pencil {
        ranks,
        right: pairs(&mt, &nt),
        left: pairs(m, n),
        flattening: slices
            .max(rank(m.iter().chain(n).copied()))
            .max(rank(mt.into_iter().chain(nt))),
    }
}

/// Use a two-dimensional axis in any orientation, including padded pencils.
pub fn bound(t: &TensorF2) -> Option<Pencil> {
    let i = t.dims.iter().position(|&n| n == 2)?;
    let v = permute(t, [i, (i + 1) % 3, (i + 2) % 3]);
    let (a, b) = v.bits.split_at(v.dims[1]);
    Some(rows(a, b, v.dims[2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_small_pencils() {
        let mut moves = vec![];
        for a in 1..4 {
            for b in 1..8 {
                for c in 1..8 {
                    let mut t = TensorF2::zero([2, 3, 3]);
                    t.toggle([a, b, c]);
                    moves.push(t.bits.iter().fold(0usize, |x, &y| 8 * x + y as usize));
                }
            }
        }
        let mut dist = vec![u8::MAX; 1 << 18];
        dist[0] = 0;
        let mut queue = std::collections::VecDeque::from([0]);
        while let Some(i) = queue.pop_front() {
            for m in &moves {
                let j = i ^ m;
                if dist[j] == u8::MAX {
                    dist[j] = dist[i] + 1;
                    queue.push_back(j);
                }
            }
        }
        for (i, d) in dist.into_iter().enumerate() {
            let v: [u32; 6] = std::array::from_fn(|j| ((i >> (3 * j)) & 7) as u32);
            assert_eq!(rows(&v[..3], &v[3..], 3).lower(), d as usize);
        }
    }

    #[test]
    fn rectangular_and_transposed() {
        let mut t = TensorF2::zero([2, 10, 14]);
        for i in 0..4 {
            t.bits[i] = 1 << (2 * i);
            t.bits[i + 10] = 2 << (2 * i);
        }
        for i in (4..10).step_by(2) {
            let bit = 1 << (i + 4);
            t.bits[i] = bit;
            t.bits[i + 1] = bit * 2;
            t.bits[i + 10] = bit * 2;
            t.bits[i + 11] = bit * 3;
        }
        let p = bound(&t).unwrap();
        assert_eq!((p.ranks, p.right, p.left, p.lower()), ([10; 3], 4, 0, 17));
        for order in [[2, 0, 1], [1, 2, 0], [0, 2, 1]] {
            let v = permute(&t, order);
            assert_eq!(bound(&v).unwrap().lower(), 17);
            assert_eq!(
                super::super::quotient(&v, 16, 1),
                super::super::Bound::Excluded
            );
        }
    }
}
