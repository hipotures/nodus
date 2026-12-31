//! Exterior flattenings over F2. Wedge insertion has no sign.
//! Matrices are materialized only after the size and ceiling tests.
use super::{
    TensorF2,
    centroid::concise,
    reduce::{ones, permute},
};
fn choose(n: usize, k: usize) -> usize {
    (1..=k.min(n - k)).fold(1, |r, i| r * (n + 1 - i) / i)
}
fn subsets(n: usize, k: usize) -> Vec<u32> {
    fn rec(n: usize, k: usize, start: usize, bits: u32, out: &mut Vec<u32>) {
        if k == 0 {
            out.push(bits);
            return;
        }
        for i in start..=n - k {
            rec(n, k - 1, i + 1, bits | (1 << i), out)
        }
    }
    let mut out = vec![];
    rec(n, k, 0, 0, &mut out);
    out
}
#[derive(Clone, Debug)]
pub struct Test {
    pub order: [usize; 3],
    pub p: usize,
    pub rows: usize,
    pub cols: usize,
    pub divisor: usize,
    pub rank: usize,
}
impl Test {
    pub fn bound(&self) -> usize {
        self.rank.div_ceil(self.divisor)
    }
    pub fn ceiling(&self) -> usize {
        self.rows.min(self.cols).div_ceil(self.divisor)
    }
}
#[derive(Default, Debug)]
pub struct Report {
    pub bound: usize,
    pub tested: Vec<Test>,
    pub skipped_size: usize,
    pub skipped_ceiling: usize,
    pub transposes: usize,
}
fn evaluate(u: &TensorF2, test: &Test) -> usize {
    let [m, b, c] = u.dims;
    let words = test.cols.div_ceil(64);
    let mut rows = vec![0u64; words * test.rows];
    let js = subsets(m, test.p + 1);
    // Sort by bit mask for lookup without allocating a table of size 2^m.
    let mut index = js.clone();
    index.sort_unstable();
    for (i, mask) in subsets(m, test.p).into_iter().enumerate() {
        for s in 0..m {
            if mask >> s & 1 != 0 {
                continue;
            }
            let j = index.binary_search(&(mask | (1 << s))).unwrap();
            for x in 0..b {
                let col = i * b + x;
                for y in ones(u.bits[s * b + x]) {
                    rows[(j * c + y) * words + col / 64] ^= 1 << (col % 64)
                }
            }
        }
    }
    let mut piv = vec![usize::MAX; test.cols];
    let mut r = 0;
    for i in 0..test.rows {
        let start = i * words;
        'row: for w in 0..words {
            while rows[start + w] != 0 {
                let col = w * 64 + rows[start + w].trailing_zeros() as usize;
                let k = piv[col];
                if k == usize::MAX {
                    piv[col] = start;
                    r += 1;
                    break 'row;
                }
                for j in w..words {
                    rows[start + j] ^= rows[k + j]
                }
            }
        }
    }
    r
}
/// Return a certified lower bound. No promise of the tightest bound if
/// an earlier configuration already excludes the requested cap.
pub fn filter(t: &TensorF2, cap: usize, limit: usize) -> Report {
    concise(t).map_or_else(Report::default, |c| compact(&c.tensor, cap, limit))
}
pub(super) fn compact(t: &TensorF2, cap: usize, limit: usize) -> Report {
    let mut out = Report {
        bound: *t.dims.iter().max().unwrap(),
        ..Default::default()
    };
    if out.bound > cap {
        return out;
    }
    let mut tests = vec![];
    for v in 0..3 {
        for x in 0..3 {
            if x == v {
                continue;
            }
            let order = [v, x, 3 - v - x];
            let [m, b, c] = order.map(|a| t.dims[a]);
            for p in 1..m {
                let test = Test {
                    order,
                    p,
                    rows: choose(m, p + 1) * c,
                    cols: choose(m, p) * b,
                    divisor: choose(m - 1, p),
                    rank: 0,
                };
                if test.ceiling() <= cap {
                    out.skipped_ceiling += 1;
                    continue;
                }
                if test.rows.max(test.cols) > limit.min(4096) {
                    out.skipped_size += 1;
                    continue;
                }
                // Complementary subsets identify (p,x,y) with the transpose
                // of (m-p-1,y,x). Keep the smaller exterior degree.
                let dual = m - 1 - p;
                if dual > 0 && (p, x) > (dual, order[2]) {
                    out.transposes += 1;
                    continue;
                }
                tests.push(test);
            }
        }
    }
    tests.sort_by_key(|t| t.rows * t.cols);
    for mut test in tests {
        test.rank = evaluate(&permute(t, test.order), &test);
        out.bound = out.bound.max(test.bound());
        out.tested.push(test);
        if out.bound > cap {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_residual_rejects_bad_pivots() {
        for a in 0..=2 {
            let t = TensorF2 {
                dims: [a, 1, 1],
                bits: vec![1; a],
            };
            assert!(!residual_k1(&t, 0, 0));
        }
        let mut t = TensorF2::zero([3; 3]);
        t.toggle([1, 1, 1]);
        assert!(residual_k1(&t, 2, 0));
        assert!(!residual_k1(&t, 3, 0));
    }
    #[test]
    fn packed_residual_agrees_with_materialized_k1() {
        let mut seed = 95931u32;
        for [m, b, c] in [[2, 3, 4], [5, 9, 14], [4, 6, 32]] {
            let mut t = TensorF2::zero([m, b, c]);
            for x in &mut t.bits {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *x = seed >> (32 - c);
            }
            let test = Test {
                order: [0, 2, 1],
                p: 1,
                rows: m * (m - 1) / 2 * b,
                cols: m * c,
                divisor: m - 1,
                rank: 0,
            };
            let rank = evaluate(&permute(&t, test.order), &test);
            for omit in 0..=m {
                let mut padded = t.clone();
                padded.dims[0] += 1;
                padded.bits.splice(omit * b..omit * b, vec![0; b]);
                for goal in 0..=rank / (m - 1) + 1 {
                    assert_eq!(residual_k1(&padded, omit, goal), rank > goal * (m - 1));
                }
            }
        }
    }
    #[test]
    fn simple_divisor() {
        for m in 2..9 {
            for p in 1..m {
                let mut t = TensorF2::zero([m, 3, 4]);
                t.toggle([(1 << m) - 1, 5, 11]);
                let test = Test {
                    order: [0, 1, 2],
                    p,
                    rows: choose(m, p + 1) * 4,
                    cols: choose(m, p) * 3,
                    divisor: choose(m - 1, p),
                    rank: 0,
                };
                assert_eq!(evaluate(&t, &test), test.divisor);
            }
        }
    }
    #[test]
    fn thresholds() {
        let mut t = TensorF2::zero([4, 10, 14]);
        let mut s = 177u32;
        for v in &mut t.bits {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = s & 16383
        }
        let report = filter(&t, 18, 256);
        let x = report
            .tested
            .iter()
            .find(|x| x.order == [0, 2, 1] && x.p == 1)
            .unwrap();
        assert_eq!((x.rows, x.cols, x.divisor, x.ceiling()), (60, 56, 3, 19));
        assert!(x.rank >= 55);
        assert!(filter(&t, 18, 55).tested.is_empty());
        assert!(filter(&t, 19, 256).tested.iter().all(|v| v.ceiling() > 19));
    }
    #[test]
    fn planted() {
        let mut s = 77u32;
        for r in 1..=18 {
            let mut t = TensorF2::zero([4, 10, 14]);
            for _ in 0..r {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                t.toggle([s & 15, s >> 4 & 1023, s >> 14 & 16383])
            }
            let q = filter(&t, r, 256);
            assert!(q.bound <= r);
            assert!(
                q.tested
                    .iter()
                    .all(|v| v.rank <= r * v.divisor && v.ceiling() > r)
            );
        }
    }
}

/// K1 with the last mode on the column side. Omit a pivot slice
/// of the vanishing contraction. The remaining slices give coordinates
/// on the kernel of the contraction (the omitted coordinate is forced).
pub(super) fn residual_k1(t: &TensorF2, omit: usize, goal: usize) -> bool {
    let [a, b, c] = t.dims;
    if a < 3 || omit >= a {
        return false;
    }
    let m = a - 1;
    if m * c > 128 {
        return false;
    }
    let limit = goal.saturating_mul(m - 1);
    if limit >= (m * c).min(m * (m - 1) / 2 * b) {
        return false;
    }
    let mut pivots = [0u128; 128];
    let mut rank = 0;
    for i in 0..m {
        let x = (i + usize::from(i >= omit)) * b;
        for j in 0..i {
            let y = (j + usize::from(j >= omit)) * b;
            for k in 0..b {
                let mut row =
                    ((t.bits[x + k] as u128) << (j * c)) ^ ((t.bits[y + k] as u128) << (i * c));
                while row != 0 {
                    let p = &mut pivots[row.trailing_zeros() as usize];
                    if *p == 0 {
                        *p = row;
                        rank += 1;
                        if rank > limit {
                            return true;
                        }
                        break;
                    }
                    row ^= *p;
                }
            }
        }
    }
    false
}
