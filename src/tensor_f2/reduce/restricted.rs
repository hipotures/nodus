//! Restricted-support quotient search over F2. For the slice span S and
//! allowed products A, rank <= cap iff some H <= V/S of dimension h <=
//! cap - dim S has dim span(A intersect preimage(H)) = dim S + h.
//! Indeed the preimage then has a basis of allowed products. Conversely
//! take the span of the products of any decomposition and quotient by S.
//! Always test shorter covers too: A need not span the ambient space.
use super::{
    TensorF2,
    adaptive::{Decision, ReductionTree},
    add, basis64,
    capacity::Capacity,
    certificate, normal, ones, permute,
};
use crate::tensor_f2::centroid::concise;
use table::Table;

mod flips;
mod four;
mod table;
struct Class {
    q: u64,
    products: Vec<u64>,
}
struct Search<'a> {
    t: &'a TensorF2,
    space: Vec<Class>,
    index: Table,
    zero: Vec<u64>,
    d: usize,
    remaining: usize,
    stop: &'a mut dyn FnMut() -> bool,
}

// Only choices survive across recursion. A child may overwrite the groups
// and suffix bound, and appends its new coset after the parent's prefix.
struct Scratch {
    groups: Table,
    choices: Vec<Vec<(usize, usize)>>,
    top: Vec<usize>,
    elems: Vec<u64>,
}

impl ReductionTree {
    /// With infer=false the support scan never lifts or applies contraction
    /// cuts. This also permits independent testing of the quotient engine.
    pub fn restricted(
        &self,
        t: &TensorF2,
        cap: usize,
        infer: bool,
        mut stop: impl FnMut() -> bool,
    ) -> Decision {
        let Some(block) = concise(t) else {
            return Decision::VerifiedModel(vec![]);
        };
        let mut order = [0, 1, 2];
        order.sort_by_key(|&i| block.tensor.dims[i]);
        let pt = permute(&block.tensor, order);
        let [a, b, c] = pt.dims;
        if cap < c {
            return Decision::Excluded;
        }
        if stop() || b > 10 || a * b > 64 || c > 18 {
            return Decision::Unresolved;
        }
        let result = (|| {
            let axis = |i, stop: &mut dyn FnMut() -> bool| {
                if pt.dims[i] == 1 {
                    Ok(vec![1])
                } else {
                    Capacity::sweep(&pt, i, cap, self, infer, stop)
                }
            };
            let x = axis(0, &mut stop)?;
            let y = axis(1, &mut stop)?;
            Ok(search(&pt, cap, &x, &y, self.config.nodes, &mut stop))
        })()
        .unwrap_or_else(|d| d);
        if let Decision::VerifiedModel(ws) = result {
            let terms = ws
                .into_iter()
                .map(|w| {
                    let mut v = [0; 3];
                    for i in 0..3 {
                        v[order[i]] = w[i]
                    }
                    block.lift_term(v)
                })
                .collect::<Vec<_>>();
            assert!(terms.len() <= cap && t.verified(&terms));
            Decision::VerifiedModel(terms)
        } else {
            result
        }
    }
}

fn search(
    t: &TensorF2,
    cap: usize,
    xs: &[u32],
    ys: &[u32],
    nodes: usize,
    stop: &mut dyn FnMut() -> bool,
) -> Decision {
    let [a, b, c] = t.dims;
    let d = cap.min(a * b) - c;
    if d > 8 || stop() {
        return Decision::Unresolved;
    }
    let mut s = build(t, xs, ys, d, nodes, stop);
    let (p, z) = basis64(&s.zero);
    let mut scratch = Scratch {
        groups: Table::new(s.space.len()),
        choices: (0..d).map(|_| Vec::with_capacity(s.space.len())).collect(),
        top: vec![0; 1 << d],
        elems: vec![0; 1 << d],
    };
    s.visit(0, 0, &mut scratch, &[0; 64], &p, z)
}

fn build<'a>(
    t: &'a TensorF2,
    xs: &[u32],
    ys: &[u32],
    d: usize,
    nodes: usize,
    stop: &'a mut dyn FnMut() -> bool,
) -> Search<'a> {
    let [_, b, c] = t.dims;
    let mut slices = vec![0; c];
    for (i, &word) in t.bits.iter().enumerate() {
        for k in ones(word) {
            slices[k] |= 1u64 << i
        }
    }
    let (basis, r) = basis64(&slices);
    assert_eq!(r, c);
    let bound = xs.len() * ys.len();
    let mut index = Table::new(bound);
    let mut space = Vec::with_capacity(bound);
    let mut zero = Vec::new();
    for &x in xs {
        for &y in ys {
            let m = ones(x).fold(0, |m, i| m | ((y as u64) << (b * i)));
            let q = normal(&basis, m);
            if q == 0 {
                zero.push(m);
                continue;
            }
            let j = *index.entry(q, space.len() as u32) as usize;
            if j == space.len() {
                space.push(Class {
                    q,
                    products: Vec::new(),
                });
            }
            space[j].products.push(m);
        }
    }
    let (piv, _) = basis64(&zero);
    // Keep actual rank-one columns, independent modulo the zero class.
    for class in &mut space {
        let mut p = piv;
        class.products.retain(|&x| add(&mut p, x));
    }
    space.sort_unstable_by_key(|s| (std::cmp::Reverse(s.products.len()), s.q));
    index.clear();
    for (i, s) in space.iter().enumerate() {
        index.entry(s.q, i as u32);
    }
    Search {
        t,
        space,
        index,
        zero,
        d,
        remaining: nodes,
        stop,
    }
}

impl Search<'_> {
    fn visit(
        &mut self,
        h: usize,
        start: usize,
        scratch: &mut Scratch,
        hp: &[u64; 64],
        piv: &[u64; 64],
        r: usize,
    ) -> Decision {
        if self.remaining == 0 || (self.stop)() {
            return Decision::Unresolved;
        }
        self.remaining -= 1;
        let c = self.t.dims[2];
        let n = 1 << h;
        if r == c + h {
            let mut pool = self.zero.clone();
            for &q in &scratch.elems[..n] {
                if let Some(j) = self.index.get(q) {
                    pool.extend_from_slice(&self.space[j].products)
                }
            }
            let w = certificate(self.t, pool);
            assert!(w.len() <= r && self.t.verified(&w));
            return Decision::VerifiedModel(w);
        }
        if h == self.d {
            return Decision::Excluded;
        }
        // Fixed global order. The first occupied label of each affine
        // coset is its only possible next greedy generator.
        let groups = &mut scratch.groups;
        groups.clear();
        let choices = &mut scratch.choices[h];
        choices.clear();
        for i in start..self.space.len() {
            let s = &self.space[i];
            let u = normal(hp, s.q);
            if u == 0 {
                continue;
            }
            let j = *groups.entry(u, choices.len() as u32) as usize;
            if j == choices.len() {
                choices.push((i, 0));
            }
            choices[j].1 += s.products.len();
        }
        // An extension to dimension t adds at most 2^(t-h)-1 affine
        // cosets. Bound the other gains by the largest in the suffix.
        let top = &mut scratch.top[..(1 << (self.d - h)) - 2];
        top.fill(0);
        for (i, g) in choices.iter_mut().rev() {
            let mut sum = r + *g;
            let mut used = 0;
            let feasible = (h + 1..=self.d).any(|t| {
                while used < (1 << (t - h)) - 2 {
                    sum += top[used];
                    used += 1
                }
                sum >= c + t
            });
            if let Some(last) = top.last_mut()
                && *g > *last
            {
                *last = *g;
                top.sort_unstable_by(|a, b| b.cmp(a));
            }
            if !feasible {
                *i = usize::MAX
            }
        }
        'next: for pos in 0..choices.len() {
            let i = scratch.choices[h][pos].0;
            if i == usize::MAX {
                continue;
            }
            let q = self.space[i].q;
            let mut p = *piv;
            let mut rank = r;
            for k in 0..n {
                let v = scratch.elems[k] ^ q;
                scratch.elems[n + k] = v;
                if let Some(j) = self.index.get(v) {
                    if j < i {
                        continue 'next;
                    }
                    for &x in &self.space[j].products {
                        rank += usize::from(add(&mut p, x))
                    }
                }
            }
            let mut qp = *hp;
            assert!(add(&mut qp, q));
            let out = self.visit(h + 1, i + 1, scratch, &qp, &p, rank);
            if out != Decision::Excluded {
                return out;
            }
        }
        Decision::Excluded
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_restricted_covers_and_interruptions() {
        for n in [14, 15] {
            let mut t = TensorF2::zero([5, 7, 13]);
            for i in 0..n {
                t.toggle([1 << (i % 5), 1 << (i / 5), 1 << (i % 13)])
            }
            let xs = [1, 2, 4, 8, 16];
            let ys = [1, 2, 4];
            {
                let cap = 17;
                let Decision::VerifiedModel(w) = search(&t, cap, &xs, &ys, 5000, &mut || false)
                else {
                    panic!()
                };
                assert!(w.len() <= 15 && t.verified(&w));
            }
            assert_eq!(
                search(&t, 17, &xs, &ys, 0, &mut || false),
                Decision::Unresolved
            );
        }
        let mut t = TensorF2::zero([2, 3, 6]);
        for i in 0..6 {
            t.toggle([1 << (i / 3), 1 << (i % 3), 1 << i]);
        }
        assert!(matches!(
            search(&t, 7, &[1, 2], &[1, 2, 4], 10, &mut || false),
            Decision::VerifiedModel(_)
        ));
    }
}
