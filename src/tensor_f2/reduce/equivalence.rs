//! Candidate indexing for concise binary tensors. Histograms and search
//! limits affect cache hits only. A hit always requires a checked GL triple.
use super::{TensorF2, ones, permute, rank};
use crate::tensor_f2::centroid::{Maps, transform};

fn ranks(t: &TensorF2, axis: usize) -> Vec<usize> {
    let u = permute(t, [axis, 1 - axis, 2]);
    let [a, b, _] = u.dims;
    (0..1u32 << a)
        .map(|h| rank((0..b).map(|j| ones(h).fold(0, |x, i| x ^ u.bits[i * b + j]))))
        .collect()
}

pub fn signature(t: &TensorF2) -> Option<Vec<usize>> {
    if t.dims[0].max(t.dims[1]) > 10 {
        return None;
    }
    let mut key = t.dims.to_vec();
    for axis in 0..2 {
        let mut hist = vec![0; t.dims[1 - axis] + 1];
        for k in ranks(t, axis) {
            hist[k] += 1
        }
        key.extend(hist);
    }
    Some(key)
}

pub fn verify(src: &TensorF2, dst: &TensorF2, m: &Maps) -> bool {
    src.dims == dst.dims
        && m.iter().zip(src.dims).all(|(rows, n)| {
            rows.len() == n
                && rows.iter().all(|&x| (x as u64) < (1u64 << n))
                && rank(rows.iter().copied()) == n
        })
        && transform(src, m) == *dst
}

// Extend the dual basis one row at a time, matching ranks of all sums.
// A histogram of pairs through a point splits many large rank classes.
fn colors(t: &TensorF2, axis: usize) -> Vec<Vec<usize>> {
    let r = ranks(t, axis);
    let n = t.dims[1 - axis] + 1;
    (0..r.len())
        .map(|x| {
            let mut h = vec![0; n * n + 1];
            h[n * n] = r[x];
            for y in 0..r.len() {
                h[r[y] * n + r[y ^ x]] += 1
            }
            h
        })
        .collect()
}

fn candidates(src: &TensorF2, dst: &TensorF2, axis: usize) -> Vec<Vec<u32>> {
    let r = colors(src, axis);
    let s = colors(dst, axis);
    let mut out = vec![];
    let mut todo = vec![vec![0usize]];
    let mut left = 4096;
    while let Some(images) = todo.pop() {
        let n = images.len();
        if n == s.len() {
            out.push((0..dst.dims[axis]).map(|i| images[1 << i] as u32).collect());
            if out.len() >= 64 {
                break;
            }
        } else {
            for x in (1..s.len()).rev() {
                if left == 0 {
                    return out;
                }
                if r[x] != s[n] {
                    continue;
                }
                left -= 1;
                if (0..n).all(|i| r[images[i] ^ x] == s[n + i]) && !images.contains(&x) {
                    let mut next = images.clone();
                    next.extend(images.iter().map(|&v| v ^ x));
                    todo.push(next)
                }
            }
        }
    }
    out
}

pub fn find(src: &TensorF2, dst: &TensorF2) -> Option<Maps> {
    if src.dims != dst.dims || src.dims[0].max(src.dims[1]) > 10 {
        return None;
    }
    let mut m: Maps = src.dims.map(|n| (0..n).map(|i| 1 << i).collect());
    if src == dst {
        return Some(m);
    }
    let c = src.dims[2];
    let bs = candidates(src, dst, 1);
    let mut budget = 256usize;
    for a in candidates(src, dst, 0) {
        m[0] = a;
        'trial: for b in &bs {
            budget = budget.checked_sub(1)?;
            m[1].clone_from(b);
            m[2] = (0..c).map(|i| 1 << i).collect();
            let u = transform(src, &m);
            // Each entry imposes C*x=y. Full third support determines C.
            let mut rows = [(0u32, 0u32); 32];
            for (mut x, mut y) in u.bits.into_iter().zip(dst.bits.iter().copied()) {
                while x != 0 {
                    let row = &mut rows[x.trailing_zeros() as usize];
                    if row.0 == 0 {
                        *row = (x, y);
                        y = 0;
                        break;
                    }
                    x ^= row.0;
                    y ^= row.1;
                }
                if y != 0 {
                    continue 'trial;
                }
            }
            if rows[..c].iter().any(|r| r.0 == 0) {
                continue;
            }
            m[2].fill(0);
            for k in (0..c).rev() {
                let (x, y) = rows[k];
                rows[k].1 = ones(x ^ (1 << k)).fold(y, |v, j| v ^ rows[j].1);
                for i in ones(rows[k].1) {
                    m[2][i] |= 1 << k
                }
            }
            if verify(src, dst, &m) {
                return Some(m);
            }
        }
    }
    None
}

#[test]
fn transfer_requires_full_rank_and_exact_bits() {
    let mut t = TensorF2::zero([3, 3, 3]);
    for i in 0..3 {
        t.toggle([1 << i; 3])
    }
    let dst = transform(&t, &[vec![1, 3, 4], vec![2, 1, 6], vec![4, 1, 2]]);
    assert_eq!(signature(&t), signature(&dst));
    let mut m = find(&t, &dst).unwrap();
    assert!(verify(&t, &dst, &m));
    m[2][0] = m[2][1];
    assert!(!verify(&t, &dst, &m))
}
