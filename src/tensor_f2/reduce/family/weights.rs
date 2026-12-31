//! Bound the span of simple matrices by exact within-class differences.
//! A cover of length at most goal extends to goal independent simple
//! matrices when goal <= a*b. Its image modulo L then has dimension d.
//! Only a complete list of projected slices of rank at most two suffices.
#[cfg(test)]
use super::super::{basis64, normal};
use super::{
    super::{add, ones},
    Scan,
};
use std::cell::RefCell;

const MAX_LOW: usize = 256;
// Each of the two capped inputs yields at most three labels per matrix.
const HT_SIZE: usize = 8192;
const HT_MASK: usize = HT_SIZE - 1;
const NONE: u32 = u32::MAX;
const _: () = assert!(6 * MAX_LOW < HT_SIZE);

// Retain an overflow marker. Truncation must never supply an exclusion.
pub(super) fn record(list: &mut Vec<u32>, z: u32) {
    if list.len() <= MAX_LOW {
        list.push(z);
    }
}

fn outer(x: u32, y: u64, b: usize) -> u64 {
    ones(x).fold(0, |w, i| w | (y << (i * b)))
}

#[derive(Clone, Copy)]
struct Group {
    lbl: u64,
    rep: u64,
    first_cz: u32,
    head: u32,
}

#[derive(Clone, Copy)]
struct Heavy {
    w: usize,
    lbl: u64,
    rep: u64,
    start: usize,
    len: usize,
}

struct T1cScratch {
    s2: Vec<(u32, u64)>,
    groups: Vec<Group>,
    links: Vec<(u32, u32)>,
    heavy: Vec<Heavy>,
    diffs: Vec<u32>,
    ht_keys: Vec<u64>,
    ht_vals: Vec<u32>,
    ht_gen: Vec<u32>,
    epoch: u32,
}

impl Default for T1cScratch {
    fn default() -> Self {
        Self {
            s2: Vec::new(),
            groups: Vec::new(),
            links: Vec::new(),
            heavy: Vec::new(),
            diffs: Vec::new(),
            ht_keys: vec![0; HT_SIZE],
            ht_vals: vec![0; HT_SIZE],
            ht_gen: vec![0; HT_SIZE],
            epoch: 0,
        }
    }
}

impl T1cScratch {
    #[inline(always)]
    fn bump_gen(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.ht_gen.fill(0);
            self.epoch = 1;
        }
    }

    #[inline(always)]
    fn ht_find(&self, key: u64) -> Option<usize> {
        let mut slot = ((key.wrapping_mul(0x9e3779b97f4a7c15)) >> (64 - 13)) as usize;
        let epoch = self.epoch;
        loop {
            if self.ht_gen[slot] != epoch {
                return None;
            }
            if self.ht_keys[slot] == key {
                return Some(self.ht_vals[slot] as usize);
            }
            slot = (slot + 1) & HT_MASK;
        }
    }

    #[inline(always)]
    fn ht_insert(&mut self, key: u64, val: u32) {
        let mut slot = ((key.wrapping_mul(0x9e3779b97f4a7c15)) >> (64 - 13)) as usize;
        let epoch = self.epoch;
        loop {
            if self.ht_gen[slot] != epoch {
                self.ht_gen[slot] = epoch;
                self.ht_keys[slot] = key;
                self.ht_vals[slot] = val;
                return;
            }
            slot = (slot + 1) & HT_MASK;
        }
    }

    #[inline(always)]
    fn ht_get_or_insert_group(&mut self, lbl: u64, rep: u64, cz: u32) {
        let mut slot = ((lbl.wrapping_mul(0x9e3779b97f4a7c15)) >> (64 - 13)) as usize;
        let epoch = self.epoch;
        loop {
            if self.ht_gen[slot] != epoch {
                let id = self.groups.len() as u32;
                self.ht_gen[slot] = epoch;
                self.ht_keys[slot] = lbl;
                self.ht_vals[slot] = id;
                self.groups.push(Group {
                    lbl,
                    rep,
                    first_cz: cz,
                    head: NONE,
                });
                return;
            }
            if self.ht_keys[slot] == lbl {
                let g = &mut self.groups[self.ht_vals[slot] as usize];
                let next = g.head;
                g.head = self.links.len() as u32;
                self.links.push((cz, next));
                return;
            }
            slot = (slot + 1) & HT_MASK;
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<T1cScratch> = RefCell::default();
}

#[inline(always)]
fn add32(b: &mut [u32; 18], mut x: u32) -> bool {
    while x != 0 {
        let i = x.trailing_zeros() as usize;
        if b[i] == 0 {
            b[i] = x;
            return true;
        }
        x ^= b[i];
    }
    false
}

#[inline(always)]
fn add32_undo(b: &mut [u32; 18], undo: &mut [u8; 18], n_undo: &mut usize, mut x: u32) -> bool {
    while x != 0 {
        let i = x.trailing_zeros() as usize;
        if b[i] == 0 {
            b[i] = x;
            undo[*n_undo] = i as u8;
            *n_undo += 1;
            return true;
        }
        x ^= b[i];
    }
    false
}

#[inline(always)]
fn is_in_span32(b: &[u32; 18], mut x: u32) -> bool {
    while x != 0 {
        let i = x.trailing_zeros() as usize;
        if b[i] == 0 {
            return false;
        }
        x ^= b[i];
    }
    true
}

#[inline(always)]
fn outer_lbl(cols: &[u64; 64], x: u32, y: u64, b: usize) -> u64 {
    let mut lbl = 0u64;
    let mut xm = x;
    while xm != 0 {
        let base = (xm.trailing_zeros() as usize) * b;
        xm &= xm - 1;
        let mut ym = y;
        while ym != 0 {
            let j = ym.trailing_zeros() as usize;
            ym &= ym - 1;
            lbl ^= cols[base + j];
        }
    }
    lbl
}

#[inline(always)]
fn eval_coord(piv_orig: &[u64; 18], mut cz: u32) -> u64 {
    let mut m = 0u64;
    while cz != 0 {
        let k = cz.trailing_zeros() as usize;
        cz &= cz - 1;
        m ^= piv_orig[k];
    }
    m
}

pub(super) fn excludes(scan: &Scan, x: usize, goal: usize) -> bool {
    let entry = &scan.entries[x];
    let (a, b) = (scan.rows, scan.width - 1);
    let Some(d) = goal.checked_sub(entry.dim) else {
        return false;
    };
    if d > 5
        || a * b > 64
        // The extension to dimension goal requires room in the ambient
        // matrix space. At equality the coordinate matrices already suffice.
        || goal >= a * b
        || scan.low.len() > MAX_LOW
        || entry.extra.len() > MAX_LOW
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
    // Build space basis + exact coordinate mapping into F_2^dim (dim <= 18).
    let mut space = [0u64; 64];
    let mut space_coord = [0u32; 64];
    let mut piv_orig = [0u64; 18];
    let mut coord = [0u32; 18];
    let mut dim = 0usize;
    for k in 0..scan.slices.len() {
        let orig = projected[k];
        let mut v = orig;
        let mut track = 0u32;
        while v != 0 {
            let i = v.trailing_zeros() as usize;
            if space[i] == 0 {
                let bit = 1u32 << dim;
                space[i] = v;
                space_coord[i] = track ^ bit;
                piv_orig[dim] = orig;
                coord[k] = bit;
                dim += 1;
                track = u32::MAX;
                break;
            }
            v ^= space[i];
            track ^= space_coord[i];
        }
        if track != u32::MAX {
            coord[k] = track;
        }
    }
    if dim != entry.dim {
        return false;
    }
    let row_mask = (1u64 << b) - 1;
    let mut z_bas = [0u32; 18];
    let mut k_dim = 0usize;
    SCRATCH.with_borrow_mut(|sc| {
        sc.s2.clear();
        for &z in scan.low.iter().chain(&entry.extra) {
            let mut cz = 0u32;
            let mut m = 0u64;
            let mut tz = z;
            while tz != 0 {
                let k = tz.trailing_zeros() as usize;
                tz &= tz - 1;
                cz ^= coord[k];
                m ^= projected[k];
            }
            if cz == 0 {
                continue;
            }
            let mut p = 0u64;
            let mut is_r1 = true;
            for i in 0..a {
                let row = (m >> (b * i)) & row_mask;
                if row != 0 {
                    if p == 0 {
                        p = row;
                    } else if row != p {
                        is_r1 = false;
                        break;
                    }
                }
            }
            if is_r1 {
                if add32(&mut z_bas, cz) {
                    k_dim += 1;
                }
            } else {
                sc.s2.push((cz, m));
            }
        }
        if d == 0 {
            return k_dim < goal;
        }
        let need = goal - slots;
        // H = {0} is possible. Z and one representative per nonzero
        // class can already meet the goal without any heavy class.
        if k_dim >= need {
            return false;
        }
        let need_ex = need - k_dim;
        // Back-substitute `space` into `cols` so quotient labels take ~4-6 XORs.
        let mut cols = [0u64; 64];
        let ab = a * b;
        for i in (0..ab).rev() {
            let mut value = 1u64 << i;
            if space[i] != 0 {
                let mut tail = space[i] ^ value;
                value = 0;
                while tail != 0 {
                    value ^= cols[tail.trailing_zeros() as usize];
                    tail &= tail - 1;
                }
            }
            cols[i] = value;
        }
        sc.bump_gen();
        sc.groups.clear();
        sc.links.clear();
        for si in 0..sc.s2.len() {
            let (cz, m) = sc.s2[si];
            if is_in_span32(&z_bas, cz) {
                continue;
            }
            let (mut u, mut v, mut p, mut q) = (0u32, 0u32, 0u64, 0u64);
            for i in 0..a {
                let row = (m >> (b * i)) & row_mask;
                if row == 0 {
                    continue;
                }
                if p == 0 {
                    p = row;
                }
                if row == p {
                    u |= 1 << i;
                    continue;
                }
                if q == 0 {
                    q = row;
                }
                v |= 1 << i;
                if row != q {
                    if row != (p ^ q) {
                        return false;
                    }
                    u |= 1 << i;
                }
            }
            if q == 0 {
                continue;
            }
            for (ux, uy) in [(u, p), (u ^ v, p), (u ^ v, q)] {
                let lbl = outer_lbl(&cols, ux, uy, b);
                if lbl != 0 {
                    let rep = outer(ux, uy, b);
                    sc.ht_get_or_insert_group(lbl, rep, cz);
                }
            }
        }
        // Each nonzero quotient label contributes one representative and
        // the span of pair differences, modulo simple slices already in L.
        // For each rank-two matrix there are exactly three decompositions
        // into unordered simple pairs. Rank-one differences lie in z_bas.
        sc.heavy.clear();
        sc.diffs.clear();
        let mut joint_bas = z_bas;
        let mut joint_dim = k_dim;
        let mut work_bas = z_bas;
        let mut undo = [0u8; 18];
        for g in &sc.groups {
            let start = sc.diffs.len();
            if g.head == NONE {
                // Single entry, already checked not in z_bas.
                let cz = g.first_cz;
                sc.diffs.push(cz);
                if add32(&mut joint_bas, cz) {
                    joint_dim += 1;
                }
            } else {
                let mut n_undo = 0usize;
                if add32_undo(&mut work_bas, &mut undo, &mut n_undo, g.first_cz) {
                    sc.diffs.push(g.first_cz);
                    if add32(&mut joint_bas, g.first_cz) {
                        joint_dim += 1;
                    }
                }
                let mut cur = g.head;
                while cur != NONE {
                    let (cz, next) = sc.links[cur as usize];
                    cur = next;
                    if add32_undo(&mut work_bas, &mut undo, &mut n_undo, cz) {
                        sc.diffs.push(cz);
                        if add32(&mut joint_bas, cz) {
                            joint_dim += 1;
                        }
                    }
                }
                for &u in &undo[..n_undo] {
                    work_bas[u as usize] = 0;
                }
            }
            let len = sc.diffs.len() - start;
            if len > 0 {
                sc.heavy.push(Heavy {
                    w: len,
                    lbl: g.lbl,
                    rep: g.rep,
                    start,
                    len,
                });
            }
        }
        if joint_dim < need {
            return true;
        }
        sc.heavy
            .sort_unstable_by(|x, y| y.w.cmp(&x.w).then(y.lbl.cmp(&x.lbl)));
        if sc.heavy.iter().take(slots).map(|h| h.w).sum::<usize>() < need_ex {
            return true;
        }
        if sc.heavy[0].w >= need_ex {
            return false;
        }
        if d == 1 {
            return true;
        }
        sc.bump_gen();
        for i in 0..sc.heavy.len() {
            let lbl = sc.heavy[i].lbl;
            sc.ht_insert(lbl, i as u32);
        }
        // For a candidate subspace, insert all available differences and
        // one representative per selected heavy class. Give every other
        // label an independent vector for free. Even this relaxation must
        // reach goal if L extends to a simple-generated space of size goal.
        let check_xv = |bas32: &[u32; 18], dim_v: usize, reps: &[Option<usize>]| -> bool {
            let mut bas64 = [0u64; 64];
            for &cz in bas32 {
                if cz != 0 {
                    add(&mut bas64, eval_coord(&piv_orig, cz));
                }
            }
            let mut dim_xv = dim_v;
            let mut cnt = 0;
            for p in reps.iter().copied().flatten() {
                cnt += 1;
                if add(&mut bas64, sc.heavy[p].rep) {
                    dim_xv += 1;
                }
            }
            dim_xv + (slots - cnt) >= goal
        };
        let heavy = &sc.heavy;
        let diffs = &sc.diffs;
        // Enumerate the greedy basis of the heavy labels by decreasing
        // weight. Their span can be smaller than the quotient. Singletons
        // are already paid for by slots. A budget exit never proves a cut.
        for i in 0..heavy.len() {
            let hi = heavy[i];
            if hi.w * 3 < need_ex {
                break;
            }
            for j in (i + 1)..heavy.len() {
                let hj = heavy[j];
                if hi.w + 2 * hj.w < need_ex {
                    break;
                }
                let k_xy = sc.ht_find(hi.lbl ^ hj.lbl);
                if let Some(p) = k_xy {
                    if p < j {
                        continue;
                    }
                }
                if hi.w + hj.w + k_xy.map_or(0, |p| heavy[p].w) < need_ex {
                    continue;
                }
                let mut n_undo = 0usize;
                let mut dim_v = k_dim;
                for p in [Some(i), Some(j), k_xy].into_iter().flatten() {
                    let hp = heavy[p];
                    for &cz in &diffs[hp.start..hp.start + hp.len] {
                        if add32_undo(&mut work_bas, &mut undo, &mut n_undo, cz) {
                            dim_v += 1;
                        }
                    }
                }
                let ok = dim_v >= need && check_xv(&work_bas, dim_v, &[Some(i), Some(j), k_xy]);
                for &u in &undo[..n_undo] {
                    work_bas[u as usize] = 0;
                }
                if ok {
                    return false;
                }
            }
        }
        if d == 2 {
            return true;
        }
        if d == 3 {
            let mut rem = 256usize;
            for i in 0..heavy.len() {
                let hi = heavy[i];
                if hi.w * 7 < need_ex {
                    break;
                }
                for j in (i + 1)..heavy.len() {
                    let hj = heavy[j];
                    if hi.w + 6 * hj.w < need_ex {
                        break;
                    }
                    let xy = hi.lbl ^ hj.lbl;
                    let k_xy = sc.ht_find(xy);
                    if let Some(p) = k_xy {
                        if p < j {
                            continue;
                        }
                    }
                    let w2 = hi.w + hj.w + k_xy.map_or(0, |p| heavy[p].w);
                    let mut n_undo2 = 0usize;
                    let mut dim_v2 = k_dim;
                    for p in [Some(i), Some(j), k_xy].into_iter().flatten() {
                        let hp = heavy[p];
                        for &cz in &diffs[hp.start..hp.start + hp.len] {
                            if add32_undo(&mut work_bas, &mut undo, &mut n_undo2, cz) {
                                dim_v2 += 1;
                            }
                        }
                    }
                    let mut hit = false;
                    let mut exhausted = false;
                    for k in (j + 1)..heavy.len() {
                        let hk = heavy[k];
                        if w2 + 4 * hk.w < need_ex {
                            break;
                        }
                        if hk.lbl == xy {
                            continue;
                        }
                        let k_xz = sc.ht_find(hi.lbl ^ hk.lbl);
                        let k_yz = sc.ht_find(hj.lbl ^ hk.lbl);
                        let k_xyz = sc.ht_find(xy ^ hk.lbl);
                        if [k_xz, k_yz, k_xyz].into_iter().flatten().any(|p| p < k) {
                            continue;
                        }
                        if w2
                            + hk.w
                            + [k_xz, k_yz, k_xyz]
                                .into_iter()
                                .flatten()
                                .map(|p| heavy[p].w)
                                .sum::<usize>()
                            < need_ex
                        {
                            continue;
                        }
                        if rem == 0 {
                            exhausted = true;
                            break;
                        }
                        rem -= 1;
                        let mut n_undo = n_undo2;
                        let mut dim_v = dim_v2;
                        for p in [Some(k), k_xz, k_yz, k_xyz].into_iter().flatten() {
                            let hp = heavy[p];
                            for &cz in &diffs[hp.start..hp.start + hp.len] {
                                if add32_undo(&mut work_bas, &mut undo, &mut n_undo, cz) {
                                    dim_v += 1;
                                }
                            }
                        }
                        if dim_v >= need
                            && check_xv(
                                &work_bas,
                                dim_v,
                                &[Some(i), Some(j), k_xy, Some(k), k_xz, k_yz, k_xyz],
                            )
                        {
                            hit = true;
                        }
                        for &u in &undo[n_undo2..n_undo] {
                            work_bas[u as usize] = 0;
                        }
                        if hit {
                            break;
                        }
                    }
                    for &u in &undo[..n_undo2] {
                        work_bas[u as usize] = 0;
                    }
                    if hit || exhausted {
                        return false;
                    }
                }
            }
            return true;
        }
        false
    })
}

// X and Y in the same class differ by a slice of rank <= 2. If rank
// one occurs, the counting formula below is inapplicable. For rank two
// each ordered basis of the column space determines the two row factors.
// The six bases give exactly three unordered pairs.
#[cfg(test)]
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
#[cfg(test)]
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
    fn planted_covers_survive_projected_difference_bounds() {
        use super::super::super::{TensorF2, mixed::Mixed};
        let mut seed = 19u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let mut checked = 0;
        for _ in 0..48 {
            let mut t = TensorF2::zero([5, 6, 9]);
            for _ in 0..12 {
                t.toggle([(next() % 31) + 1, (next() % 63) + 1, (next() % 511) + 1]);
            }
            for axis in 0..2 {
                let Some(plan) = Mixed::fixed(&t, &[(axis, 1)]) else {
                    continue;
                };
                let Some(scan) = Scan::new(&plan) else {
                    continue;
                };
                for i in 0..plan.branches() {
                    let x = plan.kernel(i).unwrap() as usize;
                    assert!(!excludes(&scan, x, 12));
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn zero_heavy_span_and_oversized_goals_survive() {
        use super::super::super::{TensorF2, mixed::Mixed};
        let mut t = TensorF2::zero([4, 5, 6]);
        for i in 0..6 {
            t.toggle([1 << (i % 4), 1 << (i % 5), 1 << i]);
        }
        let plan = Mixed::fixed(&t, &[(1, 16)]).unwrap();
        let scan = Scan::new(&plan).unwrap();
        // Five independent simple slices remain. One ordinary label
        // suffices to extend Z to a six-dimensional cover.
        assert_eq!(scan.entries[16].dim, 5);
        assert!(!excludes(&scan, 16, 6));

        let mut t = TensorF2::zero([2, 4, 6]);
        for i in 0..6 {
            t.toggle([1 << (i / 3), 1 << (i % 3), 1 << i]);
        }
        t.toggle([2, 8, 1]);
        let plan = Mixed::fixed(&t, &[(1, 8)]).unwrap();
        let scan = Scan::new(&plan).unwrap();
        assert_eq!(scan.entries[8].dim, 6);
        for goal in [6, 7] {
            assert!(!excludes(&scan, 8, goal));
        }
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

#[test]
fn projected_cuts_agree_with_direct_simple_matrix_enumeration() {
    use crate::tensor_f2::reduce::rank;

    // In a minimal extension, some subset of its simple generators
    // projects to a basis modulo L. Try every such subset of labels
    // and compute the span of all simple matrices it makes available.
    fn covered(
        groups: &std::collections::BTreeMap<u32, Vec<u32>>,
        labels: &[u32],
        span: &[u32],
        goal: usize,
        left: usize,
    ) -> bool {
        if left == 0 {
            return rank(span.iter().filter_map(|q| groups.get(q)).flatten().copied()) == goal;
        }
        for (i, &q) in labels.iter().enumerate() {
            if !span.contains(&q) {
                let mut next = span.to_vec();
                next.extend(span.iter().map(|x| x ^ q));
                if covered(groups, &labels[i + 1..], &next, goal, left - 1) {
                    return true;
                }
            }
        }
        false
    }

    let mut random = 0x7d4321ab_u32;
    let mut cuts = [0; 4];
    for case in 0..=64 {
        let dim = if case == 0 { 4 } else { 5 };
        let mut words = vec![0u32];
        let mut scan = Scan {
            entries: vec![Default::default(); 17],
            rows: 3,
            width: 5,
            slices: Vec::new(),
            low: Vec::new(),
        };
        // Start with a space having no nonzero rank <= 2 matrices to
        // exercise definite cuts. Its rows are v, xv and x^2v modulo
        // x^4 + x + 1. Then try random five-dimensional spaces.
        while words.len() < 1 << dim {
            let w = if case == 0 {
                let step = |v: u32| (v << 1) ^ (0b10011 * (v >> 3));
                let v = 1u32 << scan.slices.len();
                v | (step(v) << 4) | (step(step(v)) << 8)
            } else {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                random & 4095
            };
            if words.contains(&w) {
                continue;
            }
            let mut rows = [0; 32];
            for i in 0..3 {
                rows[i] = (w >> (4 * i)) & 15;
            }
            scan.slices.push(rows);
            for j in 0..words.len() {
                words.push(words[j] ^ w);
            }
        }
        scan.entries[16].dim = dim;
        for (i, &w) in words.iter().enumerate().skip(1) {
            if rank((0..3).map(|j| (w >> (4 * j)) & 15)) <= 2 {
                scan.low.push(i as u32);
            }
        }
        let mut groups = std::collections::BTreeMap::<u32, Vec<u32>>::new();
        for x in 1u32..8 {
            for y in 1u32..16 {
                let m = (0..3)
                    .filter(|i| x >> i & 1 != 0)
                    .fold(0, |v, i| v | (y << (4 * i)));
                let label = words.iter().map(|s| s ^ m).min().unwrap();
                groups.entry(label).or_default().push(m);
            }
        }
        let labels = groups
            .keys()
            .copied()
            .filter(|&x| x != 0)
            .collect::<Vec<_>>();
        for d in 0..=3 {
            if excludes(&scan, 16, dim + d) {
                assert!(!covered(&groups, &labels, &[0], dim + d, d));
                cuts[d] += 1;
            }
        }
    }
    assert!(cuts[0] > 0 && cuts[1] > 0 && cuts[2] > 0);
}
