//! Lazy subspace capacity LP on a small mode. For a list of linear forms
//! F, let S be their common kernel. Every rank-r expression has at most
//! r - rank(F T) terms whose first factors belong to S. Shorter expressions
//! may be padded to r by zero products with arbitrary nonzero first factors.
//! Floating point is used only to propose multipliers and select new rows.
use super::adaptive::{Span, span_filter};
use super::{TensorF2, flattenings, ones, pencil, permute, rank};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    pub axis: usize,
    /// Dual forms defining a kernel, paired with a positive integer weight.
    pub weights: Vec<(Vec<u32>, u64)>,
}

pub(super) fn orient(t: &TensorF2, axis: usize) -> Option<TensorF2> {
    let &n = t.dims.get(axis)?;
    (2..=7)
        .contains(&n)
        .then(|| permute(t, [axis, (axis + 1) % 3, (axis + 2) % 3]))
}

pub(super) fn matrix(t: &TensorF2, h: u32) -> Vec<u32> {
    let b = t.dims[1];
    (0..b)
        .map(|j| ones(h).fold(0, |v, i| v ^ t.bits[i * b + j]))
        .collect()
}
fn inside(forms: &[u32], x: u32) -> bool {
    forms.iter().all(|h| (x & h).count_ones() & 1 == 0)
}

#[derive(Clone, Debug)]
pub(super) struct Row {
    pub forms: Vec<u32>,
    pub lower: usize,
}
impl Row {
    pub fn applies(&self, x: u32) -> bool {
        !inside(&self.forms, x)
    }
}

fn lower(t: &TensorF2, forms: &[u32]) -> usize {
    let [_, b, c] = t.dims;
    match forms {
        &[h] => rank(matrix(t, h)),
        &[h, k] => pencil::rows(&matrix(t, h), &matrix(t, k), c).lower(),
        _ => {
            let u = TensorF2 {
                dims: [forms.len(), b, c],
                bits: forms.iter().flat_map(|&h| matrix(t, h)).collect(),
            };
            let floor = *flattenings(&u).iter().max().unwrap();
            for g in (floor..=floor + 4).rev() {
                if matches!(span_filter(&u, g), Span::Flattening | Span::Excluded(_)) {
                    return g + 1;
                }
            }
            floor
        }
    }
}

impl Certificate {
    /// Rebuild all projections and bounds. Positive minimum coverage is
    /// essential. Reject invalid dimensions and arithmetic overflow.
    pub fn verify(&self, t: &TensorF2, cap: usize) -> bool {
        let Some(v) = orient(t, self.axis) else {
            return false;
        };
        let n = v.dims[0];
        let mut coverage = vec![0u128; (1 << n) - 1];
        let mut cost = 0u128;
        if self.weights.is_empty() || self.weights.len() > 512 {
            return false;
        }
        for (forms, w) in &self.weights {
            if *w == 0
                || forms.is_empty()
                || forms.len() >= n
                || forms.iter().any(|&h| h == 0 || h >= 1 << n)
                || rank(forms.iter().copied()) != forms.len()
            {
                return false;
            }
            let l = lower(&v, forms);
            if l > cap {
                return self.weights.len() == 1;
            }
            let w = u128::from(*w);
            let Some(sum) = ((cap - l) as u128)
                .checked_mul(w)
                .and_then(|b| cost.checked_add(b))
            else {
                return false;
            };
            cost = sum;
            for (i, c) in coverage.iter_mut().enumerate() {
                if inside(forms, i as u32 + 1) {
                    let Some(sum) = c.checked_add(w) else {
                        return false;
                    };
                    *c = sum;
                }
            }
        }
        let d = coverage.into_iter().min().unwrap();
        d > 0 && d.checked_mul(cap as u128).is_some_and(|rhs| cost < rhs)
    }
}

// Primal packing dictionary. Start with slack variables basic, maximize
// total mass. Only nonbasic columns need storage. Degeneracy, a pivot limit
// or inaccurate rounding can lose a cut, never justify one.
fn propose(
    rows: &[Row],
    width: usize,
    cap: usize,
    pivots: &mut usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let m = rows.len();
    let mut basis: Vec<_> = (width..width + m).collect();
    let mut col: Vec<_> = (0..width).collect();
    let mut a = vec![vec![0.; width + 1]; m + 1];
    for (i, row) in rows.iter().enumerate() {
        for j in 0..width {
            a[i][j] = u8::from(inside(&row.forms, j as u32 + 1)) as f64;
        }
        a[i][width] = cap.checked_sub(row.lower)? as f64;
    }
    a[m][..width].fill(-1.);
    loop {
        let Some(j) = (0..width)
            .filter(|&j| a[m][j] < -1e-8)
            .min_by(|&j, &k| a[m][j].total_cmp(&a[m][k]))
        else {
            break;
        };
        *pivots = pivots.checked_sub(1)?;
        let ratio = |i: usize| a[i][width] / a[i][j];
        let i = (0..m)
            .filter(|&i| a[i][j] > 1e-9)
            .min_by(|&i, &k| ratio(i).total_cmp(&ratio(k)).then(basis[i].cmp(&basis[k])))?;
        std::mem::swap(&mut basis[i], &mut col[j]);
        let d = a[i][j];
        a[i][j] = 1.;
        for x in &mut a[i] {
            *x /= d
        }
        let pivot = a[i].clone();
        for (k, row) in a.iter_mut().enumerate() {
            if i == k {
                continue;
            }
            let f = row[j];
            if f == 0. {
                continue;
            }
            row[j] = 0.;
            for (x, y) in row.iter_mut().zip(&pivot) {
                *x -= f * y
            }
        }
    }
    let mut primal = vec![0.; width];
    let mut dual = vec![0.; m];
    for (i, &id) in basis.iter().enumerate() {
        if id < width {
            primal[id] = a[i][width].max(0.);
        }
    }
    for (j, &id) in col.iter().enumerate() {
        if id >= width {
            dual[id - width] = a[m][j].max(0.);
        }
    }
    Some((primal, dual))
}

pub(super) fn contractions(t: &TensorF2) -> Vec<Row> {
    (1..1 << t.dims[0])
        .map(|h| Row {
            forms: vec![h],
            lower: rank(matrix(t, h)),
        })
        .collect()
}

// Orthogonal complement of a span of candidate factors.
fn annihilator(n: usize, xs: &[u32]) -> Vec<u32> {
    let mut basis = [0u32; 7];
    for &v in xs {
        let mut x = v;
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            if basis[i] == 0 {
                basis[i] = x;
                break;
            }
            x ^= basis[i];
        }
    }
    let mut out = vec![];
    for i in 0..n {
        if basis[i] != 0 {
            continue;
        }
        let mut h = 1 << i;
        for j in (0..i).rev() {
            if (basis[j] & h).count_ones() & 1 == 1 {
                h |= 1 << j;
            }
        }
        out.push(h)
    }
    out
}

#[derive(Default, Debug)]
pub struct Report {
    pub certificate: Option<Certificate>,
    pub pivots: usize,
    pub rows: usize,
    pub tested: usize,
    pub(super) constraints: Vec<Row>,
}

fn solve(
    t: &TensorF2,
    axis: usize,
    cap: usize,
    budget: usize,
    report: &mut Report,
) -> Option<Certificate> {
    let v = orient(t, axis)?;
    let n = v.dims[0];
    let width = (1usize << n) - 1;
    report.constraints = contractions(&v);
    let active = &mut report.constraints;
    let mut remaining = budget;
    let mut candidates = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for round in 0..=8 {
        report.rows = active.len();
        if let Some(row) = active.iter().find(|row| row.lower > cap) {
            let c = Certificate {
                axis,
                weights: vec![(row.forms.clone(), 1)],
            };
            return c.verify(t, cap).then_some(c);
        }
        let answer = propose(active, width, cap, &mut remaining);
        report.pivots = budget - remaining;
        let (mass, dual) = answer?;
        if mass.iter().sum::<f64>() < cap as f64 + 1e-7 {
            let weights = active
                .iter()
                .zip(dual)
                .filter_map(|(row, y)| {
                    let w = (y * 1_000_000_000.).round() as u64;
                    (w > 0).then(|| (row.forms.clone(), w))
                })
                .collect();
            let c = Certificate { axis, weights };
            if c.verify(t, cap) {
                return Some(c);
            }
        }
        if n < 3 || remaining == 0 || round == 8 {
            return None;
        }
        if round == 0 {
            let slices: Vec<_> = (1..=width as u32).map(|h| matrix(&v, h)).collect();
            for h in 1..=width {
                for k in h + 1..=width {
                    if k < (h ^ k) {
                        let bound = pencil::rows(&slices[h - 1], &slices[k - 1], v.dims[2]).lower();
                        candidates.push(Row {
                            forms: vec![h as u32, k as u32],
                            lower: bound,
                        });
                        report.tested += 1;
                    }
                }
            }
        }
        let mut heavy: Vec<_> = (1..=width).filter(|&i| mass[i - 1] > 1e-8).collect();
        heavy.sort_by(|&x, &y| mass[y - 1].total_cmp(&mass[x - 1]));
        heavy.truncate(6);
        for size in 1..=3.min(n - 3) {
            for mask in 1usize..1 << heavy.len() {
                if mask.count_ones() as usize != size {
                    continue;
                }
                let xs: Vec<_> = ones(mask as u32).map(|i| heavy[i] as u32).collect();
                let forms = annihilator(n, &xs);
                if forms.len() != n - size || !seen.insert(forms.clone()) {
                    continue;
                }
                let l = lower(&v, &forms);
                candidates.push(Row { forms, lower: l });
                report.tested += 1;
            }
        }
        let mut violated: Vec<_> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                let used = mass
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| !row.applies(*j as u32 + 1))
                    .map(|(_, x)| *x)
                    .sum::<f64>();
                let delta = used + row.lower as f64 - cap as f64;
                (delta > 1e-7).then_some((delta, i))
            })
            .collect();
        if violated.is_empty() {
            return None;
        }
        violated.sort_by(|a, b| b.0.total_cmp(&a.0));
        violated.truncate(16);
        violated.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (_, i) in violated {
            active.push(candidates.swap_remove(i))
        }
    }
    None
}

/// No certificate means unresolved. Pivot budget is shared across rounds.
pub fn separate(t: &TensorF2, axis: usize, cap: usize, pivots: usize) -> Report {
    let mut report = Report::default();
    if pivots > 0 && cap <= 64 {
        report.certificate = solve(t, axis, cap, pivots, &mut report);
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integer_duals_require_total_coverage() {
        let t = TensorF2 {
            dims: [2, 2, 2],
            bits: vec![1, 2, 2, 3],
        };
        let c = separate(&t, 0, 2, 32).certificate.unwrap();
        assert_eq!(c.weights.len(), 3);
        assert!(c.verify(&t, 2));
        assert!(!c.verify(&t, 3));
        assert!(separate(&t, 0, 2, 0).certificate.is_none());
        for i in 0..5 {
            let mut bad = c.clone();
            match i {
                0 => bad.weights.clear(),
                1 => {
                    bad.weights.pop();
                }
                2 => bad.weights[0].1 = 0,
                3 => bad.weights[0].0 = vec![0],
                _ => bad.weights[0].0 = vec![4],
            }
            assert!(!bad.verify(&t, 2));
        }
        let huge = Certificate {
            axis: 0,
            weights: vec![(vec![1], u64::MAX); 4],
        };
        assert!(!huge.verify(&t, usize::MAX));
    }

    #[test]
    fn lazy_pencil_and_planted_basis_changes() {
        // Each nonzero contraction has rank one, yet the other flattening
        // has rank three. The three hyperplane ranks alone cannot cut 2.
        let mut t = TensorF2::zero([3, 3, 2]);
        for i in 0..3 {
            t.toggle([1 << i, 1 << i, 1])
        }
        let a = separate(&t, 0, 2, 128);
        assert!(a.rows > 7 && a.certificate.unwrap().verify(&t, 2));
        for n in 3..=6 {
            let mut t = TensorF2::zero([n, 6, 6]);
            for i in 0..6 {
                t.toggle([1 << (i % n), 1 << i, 1 << i]);
            }
            for axis in 0..3 {
                assert!(separate(&t, axis, 6, 600).certificate.is_none());
            }
        }
        for h in 1..64 {
            for k in h + 1..64 {
                let b = annihilator(6, &[h, k]);
                assert_eq!(rank(b.iter().copied()), 4);
                assert!(inside(&b, h) && inside(&b, k));
            }
        }
    }
}
