//! Count nonsingleton simple-matrix classes without generating the full
//! pool. Only complete rank-two lists on a rank-one-free space qualify.
use super::{
    super::{basis64, normal, ones},
    Scan,
};

const MAX_LOW: usize = 256;

// Retain an overflow marker. Truncation must never supply an exclusion.
pub(super) fn record(list: &mut Vec<u32>, z: u32) {
    if list.len() <= MAX_LOW {
        list.push(z);
    }
}

pub(super) fn excludes(scan: &Scan, x: usize, goal: usize) -> bool {
    let entry = &scan.entries[x];
    let (a, b) = (scan.rows, scan.width - 1);
    let Some(d) = goal.checked_sub(entry.dim) else {
        return false;
    };
    if !(1..=5).contains(&d)
        || entry.dim != scan.slices.len()
        || a * b > 64
        || goal > a * b
        || scan.low.len() + entry.extra.len() > MAX_LOW
    {
        return false;
    }
    let slots = (1usize << d) - 1;
    if slots >= goal {
        return false;
    }
    // Choose coordinates for the quotient by x. They need not be the same
    // coordinates chosen by Mixed. We use only a rank invariant here.
    let pivot = x.trailing_zeros();
    let low = (1u32 << pivot) - 1;
    let mut projected = [0u64; 18];
    for (m, slice) in projected.iter_mut().zip(&scan.slices) {
        for (i, &r) in slice[..a].iter().enumerate() {
            let r = if (r >> pivot) & 1 == 1 {
                r ^ x as u32
            } else {
                r
            };
            let row = (r & low) | ((r >> 1) & !low);
            *m |= u64::from(row) << (b * i);
        }
    }
    let (space, dim) = basis64(&projected);
    if dim != entry.dim {
        return false;
    }
    let matrices = scan
        .low
        .iter()
        .chain(&entry.extra)
        .map(|&z| ones(z).fold(0u64, |m, k| m ^ projected[k]));
    let Some(weights) = classes(a, b, &space, matrices) else {
        return false;
    };
    insufficient(&weights, d, goal - slots, 256)
}

fn outer(x: u32, y: u64, b: usize) -> u64 {
    ones(x).fold(0, |w, i| w | (y << (i * b)))
}

// X and Y in the same class differ by a slice of rank <= 2. If rank
// one occurs, the counting formula below is inapplicable. For rank two
// each ordered basis of the column space determines the two row factors.
// The six bases give exactly three unordered pairs.
fn classes(
    a: usize,
    b: usize,
    space: &[u64; 64],
    matrices: impl Iterator<Item = u64>,
) -> Option<Vec<(usize, u64)>> {
    let mut pairs = Vec::new();
    for m in matrices {
        let (mut u, mut v, mut p, mut q) = (0u32, 0u32, 0u64, 0u64);
        for i in 0..a {
            let row = (m >> (b * i)) & ((1u64 << b) - 1);
            if row == 0 {
                continue;
            }
            if p == 0 {
                p = row
            }
            if row == p {
                u |= 1 << i;
                continue;
            }
            if q == 0 {
                q = row
            }
            v |= 1 << i;
            if row != q {
                if row != p ^ q {
                    return None;
                }
                u |= 1 << i;
            }
        }
        if q == 0 {
            return None;
        }
        // m = u p^T + v q^T. One endpoint suffices for each pair.
        for (x, y) in [(u, p), (u ^ v, p), (u ^ v, q)] {
            let label = normal(space, outer(x, y, b));
            if label == 0 {
                return None;
            }
            pairs.push(label);
        }
    }
    pairs.sort_unstable();
    let mut weights = Vec::new();
    for group in pairs.chunk_by(|x, y| x == y) {
        // A class of n matrices contributes n choose 2 distinct pairs.
        let mut excess = 1;
        while excess * (excess + 1) / 2 < group.len() {
            excess += 1
        }
        if excess * (excess + 1) / 2 != group.len() {
            return None;
        }
        weights.push((excess, group[0]));
    }
    weights.sort_unstable_by(|a, b| b.cmp(a));
    Some(weights)
}

// Extend any feasible simple-generated space to dimension goal. Its
// quotient has d dimensions. Give each nonzero label a free representative,
// even when absent. A feasible quotient must supply at least need extras.
fn insufficient(weights: &[(usize, u64)], d: usize, need: usize, mut budget: usize) -> bool {
    let top = |n| weights.iter().take(n).map(|p| p.0).sum::<usize>();
    if top((1 << d) - 1) < need {
        return true;
    }
    if d != 3 || top(3) >= need {
        return false;
    }
    // Positives must span all three dimensions. Consider the greedy
    // independent triple of any feasible space in descending weight order.
    // Every remaining member outside a prefix has weight <= the next pivot.
    let value = |q| weights.iter().find(|p| p.1 == q).map_or(0, |p| p.0);
    for (i, &(wi, x)) in weights.iter().enumerate() {
        if wi * 7 < need {
            break;
        }
        for (j, &(wj, y)) in weights.iter().enumerate().skip(i + 1) {
            if wi + 6 * wj < need {
                break;
            }
            let w = wi + wj + value(x ^ y);
            for &(wk, z) in &weights[j + 1..] {
                if w + 4 * wk < need {
                    break;
                }
                if z == x ^ y {
                    continue;
                }
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                if w + wk + value(x ^ z) + value(y ^ z) + value(x ^ y ^ z) >= need {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_f2::reduce::rank;

    #[test]
    fn exact_classes_for_binary_three_by_three_pencils() {
        // Independent enumeration of every simple matrix for all two-spaces.
        let ranks: Vec<_> = (0..512u64)
            .map(|w| rank((0..3).map(|i| ((w >> (i * 3)) & 7) as u32)))
            .collect();
        for x in 1..512usize {
            for y in x + 1..512usize {
                if x ^ y <= y {
                    continue;
                }
                let (l, _) = basis64(&[x as u64, y as u64]);
                let low = [x, y, x ^ y]
                    .into_iter()
                    .filter(|&z| ranks[z] <= 2)
                    .map(|z| z as u64);
                let actual = classes(3, 3, &l, low);
                if [x, y, x ^ y].iter().any(|&v| ranks[v] == 1) {
                    assert!(actual.is_none());
                    continue;
                }
                let mut counts = std::collections::BTreeMap::new();
                for (m, &r) in ranks.iter().enumerate() {
                    if r == 1 {
                        *counts.entry(normal(&l, m as u64)).or_insert(0usize) += 1;
                    }
                }
                let mut expected: Vec<_> = counts
                    .into_iter()
                    .filter(|&(_, n)| n > 1)
                    .map(|(q, n)| (n - 1, q))
                    .collect();
                expected.sort_unstable_by(|a, b| b.cmp(a));
                assert_eq!(actual.unwrap(), expected);
            }
        }
    }

    #[test]
    fn triple_bound_respects_every_three_space_and_budget() {
        let mut seed = 3u32;
        let mut cuts = 0;
        for _ in 0..300 {
            let mut w = [0usize; 16];
            for v in &mut w[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 30) as usize;
            }
            // In dimension four every three-space is a hyperplane.
            let best = (1u32..16)
                .map(|h| {
                    (1u32..16)
                        .filter(|x| (x & h).count_ones() % 2 == 0)
                        .map(|x| w[x as usize])
                        .sum::<usize>()
                })
                .max()
                .unwrap();
            let mut labels: Vec<_> = w
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v > 0)
                .map(|(i, &v)| (v, i as u64))
                .collect();
            labels.sort_unstable_by(|a, b| b.cmp(a));
            assert!(!insufficient(&labels, 3, best, 256));
            if insufficient(&labels, 3, best + 1, 256) && !insufficient(&labels, 3, best + 1, 0) {
                cuts += 1;
            }
        }
        assert!(cuts > 0);
    }
    #[test]
    fn overflow_and_missing_dimension_do_not_cut() {
        let mut list = vec![];
        for i in 0..500 {
            record(&mut list, i);
        }
        assert_eq!(list.len(), MAX_LOW + 1);
        let mut scan = Scan {
            entries: vec![Default::default(); 2],
            rows: 5,
            width: 9,
            slices: vec![[0; 32]; 14],
            low: list,
        };
        scan.entries[1].dim = 14;
        assert!(!excludes(&scan, 1, 17));
        scan.low.clear();
        scan.entries[1].dim = 13;
        assert!(!excludes(&scan, 1, 17));
    }
}
