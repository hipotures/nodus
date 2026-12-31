//! Exact F2 bilinear completion for tensors with at most 32 coordinates
//! per axis. The first two axes index the coefficient array. Each entry
//! is a bit set on the output axis. This module has no SS4 assumptions.
pub mod centroid;
pub mod koszul;
pub mod reduce;
use crate::{
    Lit, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, SolverConfig,
};
pub type Triple = [u32; 3];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorF2 {
    pub dims: [usize; 3],
    pub bits: Vec<u32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    NativeXor,
    ChainCnf,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    Verified(Vec<Triple>),
    Unsat,
    Unknown,
}
impl TensorF2 {
    pub fn zero(dims: [usize; 3]) -> Self {
        assert!(dims.iter().all(|d| (1..=32).contains(d)));
        Self {
            dims,
            bits: vec![0; dims[0] * dims[1]],
        }
    }
    pub fn symmetric(n: usize) -> Self {
        assert!((1..=5).contains(&n));
        let d = n * (n + 1) / 2;
        let mut t = Self::zero([d, d, n * n]);
        let index = |i: usize, j: usize| {
            let k = i.min(j);
            k * (2 * n - k + 1) / 2 + i.abs_diff(j)
        };
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    t.bits[d * index(i, j) + index(j, k)] ^= 1u32 << (i * n + k);
                }
            }
        }
        t
    }
    pub fn toggle(&mut self, term: Triple) {
        for (v, d) in term.iter().zip(self.dims) {
            assert!((*v as u64) < 1u64 << d);
        }
        let [a, b, c] = term;
        for i in 0..self.dims[0] {
            if a >> i & 1 == 0 {
                continue;
            }
            for j in 0..self.dims[1] {
                if b >> j & 1 != 0 {
                    self.bits[i * self.dims[1] + j] ^= c;
                }
            }
        }
    }
    pub fn verified(&self, w: &[Triple]) -> bool {
        let mut t = Self::zero(self.dims);
        for &v in w {
            t.toggle(v);
        }
        t == *self
    }
    pub fn support(&self) -> [Vec<usize>; 3] {
        let mut mask = [0u32; 3];
        for (i, &x) in self.bits.iter().enumerate() {
            if x != 0 {
                mask[0] |= 1 << (i / self.dims[1]);
                mask[1] |= 1 << (i % self.dims[1]);
                mask[2] |= x;
            }
        }
        mask.map(|x| (0..32).filter(|i| x >> i & 1 != 0).collect())
    }
    // Restrict to the coordinate support, which cannot increase length.
    // Encode a AND b followed by (a AND b) AND c and one XOR per coefficient.
    // Lexicographic ordering only fixes the permutation of the summands.
    // Empty terms are legal padding. Independent reconstruction uses full coordinates.
    pub fn complete(&self, r: usize, ms: u64, threads: usize) -> Answer {
        assert!(threads > 0);
        if ms == 0 {
            return self.complete_ordered(r, ms, threads, &[], Encoding::NativeXor);
        }
        let p = centroid::prepare(self, r, 256);
        if p.bound > r {
            return Answer::Unsat;
        }
        let Some(block) = &p.remaining else {
            return Answer::Verified(p.restore(self, &[]));
        };
        match block.tensor.complete_ordered(
            r - p.removed.len(),
            ms,
            threads,
            &[],
            Encoding::NativeXor,
        ) {
            Answer::Verified(ts) => Answer::Verified(p.restore(self, &ts)),
            other => other,
        }
    }
    /// Search padded, lexicographically sorted decompositions on the coordinate
    /// support. Each prefix fixes leading bits of one term, in axis order,
    /// low bit first within each supported axis. An empty slice fixes nothing.
    /// A restricted UNSAT only excludes this cell of the sorted search space.
    pub fn complete_ordered(
        &self,
        r: usize,
        ms: u64,
        threads: usize,
        prefixes: &[Vec<bool>],
        encoding: Encoding,
    ) -> Answer {
        assert!(threads > 0);
        assert!(self.dims.iter().all(|d| (1..=32).contains(d)));
        assert_eq!(self.bits.len(), self.dims[0] * self.dims[1]);
        assert!(
            self.bits
                .iter()
                .all(|&x| (x as u64) < (1u64 << self.dims[2]))
        );
        let axes = self.support();
        assert!(
            prefixes.len() <= r
                && prefixes
                    .iter()
                    .all(|p| p.len() <= axes.iter().map(Vec::len).sum())
        );
        if axes[0].is_empty() {
            return Answer::Verified(vec![]);
        }
        if r == 0 {
            return Answer::Unsat;
        }
        if ms == 0 {
            return Answer::Unknown;
        }
        let mut f = Formula::default();
        let vars: Vec<[Vec<i32>; 3]> = (0..r)
            .map(|_| std::array::from_fn(|j| axes[j].iter().map(|_| f.next()).collect()))
            .collect();
        // Keep the CNF recheck independent of the contraction cuts.
        if encoding == Encoding::NativeXor {
            f.tensor_cuts(self, &axes, &vars);
        }
        for (row, bits) in vars.iter().zip(prefixes) {
            for (&lit, &bit) in row.iter().flatten().zip(bits) {
                f.cnf.push(vec![if bit { lit } else { -lit }]);
            }
        }
        for w in vars.windows(2) {
            let mut equal: Option<i32> = None;
            for (&x, &y) in w[0].iter().flatten().zip(w[1].iter().flatten()) {
                let mut clause = vec![-x, y];
                if let Some(e) = equal {
                    clause.push(-e);
                }
                f.cnf.push(clause);
                let q = f.next();
                for (a, b) in [(x, y), (-x, -y)] {
                    let mut cl = vec![a, b, q];
                    if let Some(e) = equal {
                        cl.push(-e);
                    }
                    f.cnf.push(cl);
                }
                equal = Some(q);
            }
        }
        let mut equations = vec![];
        for (i, &a) in axes[0].iter().enumerate() {
            for (j, &b) in axes[1].iter().enumerate() {
                let pairs: Vec<_> = vars.iter().map(|v| f.and(v[0][i], v[1][j])).collect();
                for (k, &c) in axes[2].iter().enumerate() {
                    let bit = self.bits[a * self.dims[1] + b] >> c & 1 != 0;
                    let xs: Vec<u32> = pairs
                        .iter()
                        .zip(&vars)
                        .map(|(&p, v)| (f.and(p, v[2][k]) - 1) as u32)
                        .collect();
                    if encoding == Encoding::NativeXor {
                        equations.push((xs, bit));
                    } else {
                        let mut x = xs[0] as i32 + 1;
                        for &v in &xs[1..] {
                            let y = v as i32 + 1;
                            let z = f.next();
                            f.cnf.extend([
                                vec![-x, -y, -z],
                                vec![x, y, -z],
                                vec![x, -y, z],
                                vec![-x, y, z],
                            ]);
                            x = z;
                        }
                        f.cnf.push(vec![if bit { x } else { -x }]);
                    }
                }
            }
        }
        let mut s = PortfolioSolver::new(
            f.n as usize,
            PortfolioConfig {
                threads,
                pin: PinMode::Physical,
                base_config: SolverConfig {
                    enable_inproc: false,
                    enable_bve: false,
                    enable_sweep: false,
                    enable_sym_break: false,
                    enable_xor: encoding == Encoding::NativeXor,
                    ..Default::default()
                },
            },
        );
        for row in f.cnf {
            s.add_clause(&row.into_iter().map(Lit::from_dimacs).collect::<Vec<_>>());
        }
        for (xs, bit) in equations {
            s.add_xor(&xs, bit);
        }
        match s.solve_tensor(SolveBudget {
            timeout_ms: Some(ms),
            ..Default::default()
        }) {
            SolveStatus::Unsat => Answer::Unsat,
            SolveStatus::Interrupted => Answer::Unknown,
            SolveStatus::Sat => {
                let m = s.model().unwrap();
                let mut terms = vec![];
                let rows: Vec<Vec<bool>> = vars
                    .iter()
                    .map(|row| row.iter().flatten().map(|&l| m[l as usize - 1]).collect())
                    .collect();
                assert!(rows.windows(2).all(|p| p[0] <= p[1]));
                assert!(rows.iter().zip(prefixes).all(|(a, p)| a.starts_with(p)));
                for v in vars {
                    let z: Triple = std::array::from_fn(|h| {
                        v[h].iter()
                            .zip(&axes[h])
                            .fold(0, |acc, (&j, &k)| acc | ((m[j as usize - 1] as u32) << k))
                    });
                    if !z.contains(&0) {
                        terms.push(z);
                    }
                }
                assert!(self.verified(&terms));
                Answer::Verified(terms)
            }
        }
    }
}
#[derive(Default)]
struct Formula {
    n: i32,
    cnf: Vec<Vec<i32>>,
}
impl Formula {
    fn next(&mut self) -> i32 {
        self.n = self.n.checked_add(1).unwrap();
        self.n
    }
    fn and(&mut self, a: i32, b: i32) -> i32 {
        let x = self.next();
        self.cnf.extend([vec![-x, a], vec![-x, b], vec![-a, -b, x]]);
        x
    }
}
#[cfg(test)]
#[test]
fn controls() {
    // Generate all basis products in a different order than symmetric().
    for n in 2..=5 {
        let t = TensorF2::symmetric(n);
        let mut terms = vec![];
        let mut d = vec![vec![0u32; n]; n];
        let mut k = 0;
        for i in 0..n {
            for j in i..n {
                d[i][j] = 1 << k;
                d[j][i] = 1 << k;
                k += 1;
            }
        }
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    terms.push([d[i][j], d[j][k], 1 << (n * i + k)]);
                }
            }
        }
        assert!(t.verified(&terms));
        let mut part = t.clone();
        for &v in &terms[2..] {
            part.toggle(v);
        }
        assert!(matches!(part.complete(2, 2000, 2), Answer::Verified(_)));
        assert!(matches!(part.complete(1, 2000, 2), Answer::Unsat));
        assert!(matches!(part.complete(2, 0, 2), Answer::Unknown));
    }
    // Exhaustively compare SAT with the set of simple 2 x 2 x 2 tensors.
    let mut simple = std::collections::BTreeSet::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                let mut x = TensorF2::zero([2, 2, 2]);
                x.toggle([a, b, c]);
                simple.insert(x.bits);
            }
        }
    }
    for m in 0..256 {
        let mut t = TensorF2::zero([2, 2, 2]);
        for (j, w) in t.bits.iter_mut().enumerate() {
            *w = (m >> (j * 2)) & 3;
        }
        match t.complete(1, 2000, 1) {
            Answer::Verified(_) => assert!(simple.contains(&t.bits)),
            Answer::Unsat => assert!(!simple.contains(&t.bits)),
            Answer::Unknown => panic!("Incomplete control"),
        }
    }
    println!(
        "Generic F2 controls passed for all 256 binary cubes and planted residuals of SS2 through SS5."
    );
}

#[cfg(test)]
#[test]
fn ordered_partition() {
    let mut t = TensorF2::zero([32, 2, 2]);
    t.toggle([1, 1, 1]);
    t.toggle([1 << 31, 2, 2]);
    for mode in [Encoding::NativeXor, Encoding::ChainCnf] {
        assert_eq!(t.complete_ordered(1, 1000, 1, &[], mode), Answer::Unsat);
        for n in 0..=2 {
            let p: Vec<_> = (0..2).map(|i| vec![i >= n]).collect();
            let a = t.complete_ordered(2, 1000, 1, &p, mode);
            if n == 1 {
                assert!(matches!(a, Answer::Verified(_)))
            } else {
                assert_eq!(a, Answer::Unsat);
            }
        }
        assert!(matches!(
            t.complete_ordered(3, 1000, 1, &[vec![false; 6]], mode),
            Answer::Verified(_)
        ));
    }
}
