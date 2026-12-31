//! Constructive only. Walk decompositions by random flips and occasional
//! plus moves. At cap+1 also try every hyperplane of the product quotient.
use super::*;
use crate::tensor_f2::Triple;

struct Random(u64);
impl Random {
    fn pick(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as usize) % n
    }
}

fn seed(t: &TensorF2, axis: usize, rng: &mut Random) -> Vec<Triple> {
    let u = permute(t, [axis, (axis + 1) % 3, (axis + 2) % 3]);
    let [a, b, _] = u.dims;
    let mut xs = (0..a).map(|i| 1u32 << i).collect::<Vec<_>>();
    let mut mats = u.bits.chunks(b).map(|v| v.to_vec()).collect::<Vec<_>>();
    for _ in 0..3 * a {
        let (i, j) = (rng.pick(a), rng.pick(a));
        if i != j {
            xs[i] ^= xs[j];
            for k in 0..b {
                mats[j][k] ^= mats[i][k]
            }
        }
    }
    let mut out = vec![];
    for (x, mut rows) in xs.into_iter().zip(mats) {
        while let Some(&v) = rows.iter().find(|&&r| r != 0) {
            let mut y = 0;
            let bit = 1 << v.trailing_zeros();
            for (i, r) in rows.iter_mut().enumerate() {
                if *r & bit != 0 {
                    *r ^= v;
                    y |= 1 << i
                }
            }
            let mut w = [x, y, v];
            w.rotate_right(axis);
            out.push(w)
        }
    }
    out
}

fn step(w: &mut Vec<Triple>, rng: &mut Random, plus: bool) {
    let n = w.len();
    let mut i = rng.pick(n);
    let mut j = (i + 1 + rng.pick(n - 1)) % n;
    let mut a = rng.pick(3);
    if !plus {
        for _ in 0..24 {
            if w[i][a] == w[j][a] {
                break;
            }
            i = rng.pick(n);
            j = (i + 1 + rng.pick(n - 1)) % n;
            a = rng.pick(3);
        }
    }
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let mut extra = w[i];
    extra[a] ^= w[j][a];
    extra[c] = w[j][c];
    w[i][c] ^= w[j][c];
    w[j][b] ^= w[i][b];
    if extra[a] != 0 {
        w.push(extra)
    }
    // Merge products with two equal coordinates.
    for k in [i, j] {
        if k >= w.len() {
            continue;
        }
        for l in 0..w.len() {
            if k == l {
                continue;
            }
            let delta = [0, 1, 2].map(|p| w[k][p] ^ w[l][p]);
            if delta.iter().filter(|&&v| v != 0).count() <= 1 {
                for (p, d) in delta.into_iter().enumerate() {
                    if d != 0 {
                        w[k][p] = d
                    }
                }
                w[l] = [0; 3];
                if delta == [0; 3] {
                    w[k] = [0; 3]
                }
                break;
            }
        }
    }
    w.retain(|v| !v.contains(&0));
}

impl ReductionTree {
    pub fn flip_model(
        &self,
        t: &TensorF2,
        cap: usize,
        steps: usize,
        mut stop: impl FnMut() -> bool,
    ) -> Option<Vec<Triple>> {
        let [a, b, c] = t.dims;
        if cap != c + 4
            || a * b > 64
            || a.max(b) > 10
            || a.min(b) == 0
            || c == 0
            || stop()
            || super::super::flattenings(t) != t.dims
        {
            return None;
        }
        let mut rng = Random(0x51b5_4ad4_7789);
        let mut best = seed(t, 0, &mut rng);
        let mut w = best.clone();
        let mut slices = vec![0; c];
        for (i, &word) in t.bits.iter().enumerate() {
            for k in ones(word) {
                slices[k] |= 1u64 << i
            }
        }
        let (basis, _) = basis64(&slices);
        fn never_stop() -> bool {
            false
        }
        let mut table = None;
        let mut never = never_stop;
        let mut token = Some(&mut never);
        for i in 0..=steps {
            if i % 64 == 0 && stop() {
                return None;
            }
            if w.len() <= cap {
                assert!(t.verified(&w));
                return Some(w);
            }
            if i == steps {
                break;
            }
            if w.len() < best.len() {
                best.clone_from(&w)
            }
            if w.len() == cap + 1 && i % 16 == 0 {
                let mut p = [0; 64];
                let mut gens = vec![];
                for &[x, y, _] in &w {
                    let v = normal(&basis, ones(x).fold(0, |m, k| m | ((y as u64) << (b * k))));
                    if add(&mut p, v) {
                        gens.push(v)
                    }
                }
                if (4..=5).contains(&gens.len()) {
                    let s = table.get_or_insert_with(|| {
                        build(
                            t,
                            &(1..1 << a).collect::<Vec<_>>(),
                            &(1..1 << b).collect::<Vec<_>>(),
                            4,
                            0,
                            token.take().unwrap(),
                        )
                    });
                    let end = if gens.len() == 5 { 32 } else { 2 };
                    for h in 1u32..end {
                        let pivot = h.trailing_zeros() as usize;
                        let mut g = [0; 4];
                        let mut k = 0;
                        for (j, &v) in gens.iter().enumerate() {
                            if gens.len() == 5 && j == pivot {
                                continue;
                            }
                            g[k] = if gens.len() == 5 && h >> j & 1 == 1 {
                                v ^ gens[pivot]
                            } else {
                                v
                            };
                            k += 1
                        }
                        if let Some(model) = s.check4(g, cap) {
                            assert!(t.verified(&model));
                            return Some(model);
                        }
                    }
                }
            }
            if i % 2048 == 2047 {
                w = seed(t, rng.pick(3), &mut rng)
            } else if w.len() > best.len() + 3 {
                w.clone_from(&best)
            } else {
                step(&mut w, &mut rng, i % 113 == 112)
            }
        }
        None
    }
}

#[test]
fn moves_preserve_the_tensor() {
    let mut t = TensorF2::zero([5, 7, 13]);
    for i in 0..19 {
        t.toggle([i + 1, 3 * i + 1, 1 << (i % 13)])
    }
    let mut rng = Random(973);
    for axis in 0..3 {
        let mut w = seed(&t, axis, &mut rng);
        for i in 0..128 {
            step(&mut w, &mut rng, i % 5 == 0);
            assert!(t.verified(&w))
        }
    }
}
