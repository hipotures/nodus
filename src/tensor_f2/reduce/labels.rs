//! Simple matrices grouped by their normal form modulo the slice space.
//! Reuse storage between calls, but never inference results.
use super::{Bound, DfsMetrics, add, basis64, ones};
use std::cell::RefCell;

thread_local! {
    static COSETS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static STORE: RefCell<Store> = RefCell::default();
}

#[derive(Default, Clone, Copy)]
struct Slot {
    key: u64,
    offset: u32,
    len: u16,
    index: u16,
}
#[derive(Default)]
struct Store {
    slots: Vec<Slot>,
    mask: usize,
    // Zero is empty. Every other entry indexes an exact key in slots.
    table: Vec<u16>,
    duplicates: Vec<usize>,
    links: Vec<(u64, u16)>,
    scratch: Vec<u64>,
    zero: Vec<u64>,
    pool: Vec<u64>,
    choices: Vec<Slot>,
    prefix: Vec<usize>,
    include_singletons: bool,
    heavy: usize,
}
const NONE: u16 = u16::MAX;
const TABLE_BITS: usize = 18;

#[inline]
fn hash(key: u64) -> usize {
    (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - TABLE_BITS)) as usize
}
impl Store {
    fn reset(&mut self, capacity: usize) {
        assert!(capacity < NONE as usize);
        // Most labels occur once. Sparse probing avoids a second filter
        // update on every insertion. The largest table uses 512 KiB and
        // still has more than four buckets per possible label.
        let size = (16 * capacity)
            .clamp(64, 1 << TABLE_BITS)
            .next_power_of_two();
        self.mask = size - 1;
        self.table.clear();
        self.table.resize(size, 0);
        self.slots.clear();
        self.slots.reserve(capacity);
        self.pool.clear();
        self.pool.reserve(capacity);
        self.duplicates.clear();
        self.links.clear();
        self.zero.clear();
        self.choices.clear();
    }
    fn insert(&mut self, key: u64, word: u64) {
        // a+b <= 16, hence at most 255^2 simple matrices. A u16
        // can index every duplicate link, with a separate sentinel.
        let mut bucket = hash(key) & self.mask;
        loop {
            let entry = self.table[bucket];
            if entry == 0 {
                self.slots.push(Slot {
                    key,
                    offset: self.pool.len() as u32,
                    len: 1,
                    index: NONE,
                });
                self.table[bucket] = self.slots.len() as u16;
                self.pool.push(word);
                return;
            }
            let i = usize::from(entry) - 1;
            if self.slots[i].key == key {
                let slot = &mut self.slots[i];
                if slot.index == NONE {
                    self.duplicates.push(i);
                }
                let next = slot.index;
                slot.index = self.links.len() as u16;
                self.links.push((word, next));
                return;
            }
            bucket = (bucket + 1) & self.mask;
        }
    }
    #[inline]
    fn find(&self, key: u64) -> Option<usize> {
        let mut bucket = hash(key) & self.mask;
        loop {
            let entry = self.table[bucket];
            if entry == 0 {
                return None;
            }
            let i = usize::from(entry) - 1;
            if self.slots[i].key == key {
                return Some(i);
            }
            bucket = (bucket + 1) & self.mask;
        }
    }
    #[inline]
    fn lookup(&self, key: u64) -> Option<Slot> {
        self.find(key).map(|i| self.slots[i])
    }
    fn words(&self, s: Slot) -> &[u64] {
        let i = s.offset as usize;
        &self.pool[i..i + s.len as usize]
    }
    fn group(&mut self, a: usize, b: usize, l: &[u64; 64], d: usize) {
        self.reset(((1 << a) - 1) * ((1 << b) - 1));
        let mut cols = [0; 64];
        // Each pivot has only higher bits in its tail. Their normal
        // forms have already been computed in this reverse traversal.
        for i in (0..a * b).rev() {
            let mut value = 1u64 << i;
            if l[i] != 0 {
                let mut tail = l[i] ^ value;
                value = 0;
                while tail != 0 {
                    value ^= cols[tail.trailing_zeros() as usize];
                    tail &= tail - 1;
                }
            }
            cols[i] = value;
        }
        for x in 1u32..1 << a {
            let step = ones(x).fold(0u64, |z, i| z | (1 << (i * b)));
            let mut labels = [0; 16];
            for (j, h) in labels[..b].iter_mut().enumerate() {
                *h = ones(x).fold(0, |z, i| z ^ cols[i * b + j]);
            }
            let (mut q, mut word) = (0, 0);
            for s in 1usize..1 << b {
                let j = s.trailing_zeros() as usize;
                q ^= labels[j];
                word ^= step << j;
                if q == 0 {
                    self.zero.push(word);
                } else if d != 0 {
                    self.insert(q, word);
                }
            }
        }
    }
    fn prepare(&mut self, zero: [u64; 64], k: usize, d: usize, goal: usize) -> bool {
        let mut differences = zero;
        let mut joint = k;
        // Keep a representative and actual simple matrices whose
        // differences from it form a basis modulo the zero class.
        for &i in &self.duplicates {
            let slot = &mut self.slots[i];
            let x = self.pool[slot.offset as usize];
            self.scratch.clear();
            while slot.index != NONE {
                let (v, next) = self.links[slot.index as usize];
                self.scratch.push(v);
                slot.index = next;
            }
            let mut basis = zero;
            slot.offset = self.pool.len() as u32;
            self.pool.push(x);
            for &v in self.scratch.iter().rev() {
                if add(&mut basis, x ^ v) {
                    joint += add(&mut differences, x ^ v) as usize;
                    self.pool.push(v);
                    slot.len += 1;
                }
            }
            if slot.len > 1 {
                self.choices.push(*slot);
            }
        }
        let count = (1 << d) - 1;
        if joint + count < goal {
            return false;
        }
        self.choices
            .sort_unstable_by_key(|s| std::cmp::Reverse((s.len, s.key)));
        let top = |p: usize| {
            k + count
                + self
                    .choices
                    .iter()
                    .take((1 << p) - 1)
                    .map(|s| s.len as usize - 1)
                    .sum::<usize>()
        };
        if top(d) < goal {
            return false;
        }
        self.heavy = self.choices.len();
        self.include_singletons = top(d - 1) >= goal;
        if self.include_singletons {
            let first = self.choices.len();
            self.choices
                .extend(self.slots.iter().copied().filter(|s| s.len == 1));
            // Insertion order is reproducible and ties have identical weight.
            // Historical checkpoints used ascending normal forms.
            if super::LEGACY.get() {
                self.choices[first..].sort_unstable_by_key(|s| s.key);
            }
        }
        self.prefix.clear();
        if !super::LEGACY.get() {
            self.prefix.push(0);
            let mut weight = 0;
            for (i, s) in self.choices.iter().enumerate() {
                weight += usize::from(s.len) - 1;
                self.prefix.push(weight);
                let at = self.find(s.key).unwrap();
                self.slots[at].index = i as u16;
            }
        }
        true
    }

    // In a greedy basis all occupied classes outside the current span
    // have index >= start. Omitted zero-weight classes can still each
    // contribute a representative when positives must span the quotient.
    fn remaining(&self, start: usize, count: usize) -> usize {
        let take = count.min(self.choices.len() - start);
        let reps = if self.include_singletons { take } else { count };
        reps + (self.prefix[start + take] - self.prefix[start])
    }
}

struct Search<'a> {
    store: &'a Store,
    goal: usize,
    full: usize,
    sub: [u64; 32],
    piv: [u64; 64],
    undo: [u8; 64],
    len: usize,
    k: usize,
    limit: usize,
    stats: &'a mut DfsMetrics,
    proof: &'a mut Option<Vec<u64>>,
}
impl Search<'_> {
    fn charge(&mut self) -> bool {
        if self.stats.visited == self.limit {
            return false;
        }
        if self.stats.visited == 4096 {
            self.stats.after = Some(std::time::Instant::now());
        }
        self.stats.visited += 1;
        true
    }
    fn witness(&mut self) -> Bound {
        if let Some(out) = self.proof {
            out.extend_from_slice(&self.store.zero);
            for &q in &self.sub[1..self.full] {
                if let Some(s) = self.store.lookup(q) {
                    out.extend_from_slice(self.store.words(s));
                }
            }
        }
        Bound::Open
    }
    fn push(&mut self, s: Slot) {
        for &word in self.store.words(s) {
            let mut v = word;
            while v != 0 {
                let i = v.trailing_zeros() as usize;
                if self.piv[i] == 0 {
                    self.piv[i] = v;
                    self.undo[self.len] = i as u8;
                    self.len += 1;
                    break;
                }
                v ^= self.piv[i];
            }
        }
    }
    // The current rank includes the zero class and *all* occupied
    // labels in H, even singletons. A completion adds at most one
    // representative per outside label. Extra contributions must fit
    // in the largest |W/H|-1 cosets of H in the fixed greedy suffix.
    fn insufficient_cosets(&self, old: usize, start: usize, current: usize) -> bool {
        let end = self.store.heavy;
        let need = self.goal.saturating_sub(current + self.full - old);
        if need == 0 || start >= end || end - start > 192 || old == 1 {
            return false;
        }
        let mut pairs = [(0u64, 0usize); 192];
        let mut n = 0;
        for s in &self.store.choices[start..end] {
            let key = self.sub[..old].iter().map(|h| h ^ s.key).min().unwrap();
            if key != 0 {
                pairs[n] = (key, usize::from(s.len) - 1);
                n += 1;
            }
        }
        pairs[..n].sort_unstable();
        let mut sums = [0usize; 192];
        let mut count = 0;
        for group in pairs[..n].chunk_by(|a, b| a.0 == b.0) {
            sums[count] = group.iter().map(|x| x.1).sum();
            count += 1;
        }
        let take = self.full / old - 1;
        if count > take {
            sums[..count].select_nth_unstable_by(take, |a, b| b.cmp(a));
        }
        sums[..take.min(count)].iter().sum::<usize>() < need
    }
    fn visit(&mut self, old: usize, start: usize) -> Bound {
        let leaf = 2 * old == self.full;
        let current = self.k + self.len;
        let canonical = !self.store.prefix.is_empty();
        if canonical && !leaf && COSETS.get() && self.insufficient_cosets(old, start, current) {
            return Bound::Excluded;
        }
        'choice: for i in start..self.store.choices.len() {
            let s = self.store.choices[i];
            let possible = if canonical {
                self.store.remaining(i, self.full - old)
            } else {
                (self.full - old) * usize::from(s.len)
            };
            if current + possible < self.goal {
                break;
            }
            if self.sub[..old].contains(&s.key) {
                continue;
            }
            if !self.charge() {
                return Bound::Limit;
            }
            // One charge per attempted extension, even if it is rejected
            // before recursion. A child does not pay for this edge twice.
            let outside = if canonical {
                self.store.remaining(i + 1, self.full - 2 * old)
            } else {
                0
            };
            let mut hits = [Slot::default(); 16];
            hits[0] = s;
            let mut n = 1;
            let mut upper = current + usize::from(s.len);
            self.sub[old] = s.key;
            for j in 1..old {
                let q = s.key ^ self.sub[j];
                self.sub[old + j] = q;
                if let Some(h) = self.store.lookup(q) {
                    // Every feasible subspace has a unique greedy basis.
                    // A smaller new label would have been chosen first.
                    if canonical && usize::from(h.index) < i {
                        continue 'choice;
                    }
                    hits[n] = h;
                    n += 1;
                    upper += usize::from(h.len);
                }
                if canonical && upper + (old - 1 - j) * usize::from(s.len) + outside < self.goal {
                    continue 'choice;
                }
            }
            if (leaf || canonical) && upper + outside < self.goal {
                continue;
            }
            // The new representative lies outside the previous quotient span.
            if leaf && current + 1 >= self.goal {
                return self.witness();
            }
            let saved = self.len;
            for &hit in &hits[..n] {
                self.push(hit);
            }
            if leaf {
                if self.k + self.len >= self.goal {
                    return self.witness();
                }
            } else {
                let result = if canonical && self.k + self.len + outside < self.goal {
                    Bound::Excluded
                } else {
                    self.visit(2 * old, i + 1)
                };
                if result != Bound::Excluded {
                    return result;
                }
            }
            // Insertion writes to exactly one previously empty pivot.
            for &j in &self.undo[saved..self.len] {
                self.piv[j as usize] = 0;
            }
            self.len = saved;
        }
        Bound::Excluded
    }
}

// A cover can be extended to dimension goal by adjoining simple matrices.
// Its quotient by the slice space has 2^d classes and an occupied basis.
pub(super) fn search(
    dims: [usize; 3],
    l: &[u64; 64],
    d: usize,
    goal: usize,
    limit: usize,
    stats: &mut DfsMetrics,
    proof: &mut Option<Vec<u64>>,
) -> Bound {
    STORE.with_borrow_mut(|store| {
        store.group(dims[0], dims[1], l, d);
        let (piv, k) = basis64(&store.zero);
        if d == 0 {
            if k < goal {
                return Bound::Excluded;
            }
            if let Some(out) = proof {
                out.extend_from_slice(&store.zero);
            }
            return Bound::Open;
        }
        if !store.prepare(piv, k, d, goal) {
            return Bound::Excluded;
        }
        let mut search = Search {
            store,
            goal,
            full: 1 << d,
            sub: [0; 32],
            piv,
            undo: [0; 64],
            len: 0,
            k,
            limit,
            stats,
            proof,
        };
        if !search.charge() {
            return Bound::Limit;
        }
        search.visit(1, 0)
    })
}
#[cfg(test)]
mod tests {
    use super::super::*;
    #[test]
    fn wraparound_collisions_keep_exact_keys_and_duplicate_links() {
        let mut store = super::Store::default();
        store.reset(4);
        let mut keys = (1u64..).filter(|&key| super::hash(key) & 63 == 63);
        let [a, b, c, absent] = std::array::from_fn(|_| keys.next().unwrap());
        store.insert(a, 1);
        store.insert(b, 2);
        store.insert(c, 4);
        store.insert(b, 8);
        assert_eq!(store.table[63], 1);
        assert_eq!(&store.table[..2], &[2, 3]);
        assert_eq!(store.find(a), Some(0));
        assert_eq!(store.find(b), Some(1));
        assert_eq!(store.find(c), Some(2));
        assert_eq!(store.find(absent), None);
        assert_eq!(store.duplicates, [1]);
        assert_eq!(store.links, [(8, super::NONE)]);
        store.reset(4);
        assert_eq!(store.find(b), None);
    }

    #[test]
    fn all_simple_eight_by_eight_words_fit_one_based_indices() {
        let mut store = super::Store::default();
        store.group(8, 8, &[0; 64], 1);
        assert_eq!(store.slots.len(), 255 * 255);
        assert!(store.table.len() > store.slots.len());
        for (i, key) in store.pool.iter().enumerate() {
            assert_eq!(store.find(*key), Some(i));
        }
    }

    #[test]
    fn dense_labels_match_independent_reduction_in_gray_order() {
        let mut store = super::Store::default();
        for (a, b) in [(8, 8), (2, 3), (5, 8), (6, 10), (1, 3)] {
            let mask = u64::MAX >> (64 - a * b);
            let (space, _) = basis64(&[3 & mask, 6 & mask, 0x8100_1011_8111_0110 & mask]);
            store.group(a, b, &space, 3);
            let mut keys = std::collections::BTreeMap::new();
            let mut zero = vec![];
            let mut next = 0;
            for x in 1u32..1 << a {
                for step in 1u64..1 << b {
                    let y = step ^ (step >> 1);
                    let word = ones(x).fold(0, |w, i| w | (y << (i * b)));
                    let key = normal(&space, word);
                    if key == 0 {
                        zero.push(word);
                    } else {
                        let at = *keys.entry(key).or_insert_with(|| {
                            let i = next;
                            next += 1;
                            assert_eq!(store.pool[i], word);
                            i
                        });
                        assert_eq!(store.find(key), Some(at));
                    }
                }
            }
            assert_eq!(store.slots.len(), next);
            assert_eq!(store.zero, zero);
            assert_eq!(store.find(0), None);
        }
    }

    #[test]
    fn sorted_tail_and_reused_storage() {
        let t = TensorF2 {
            dims: [3, 3, 1],
            bits: vec![0, 0, 1, 0, 1, 0, 1, 0, 0],
        };
        with_legacy_search(|| {
            for _ in 0..2 {
                let mut stats = DfsMetrics::default();
                assert!(matches!(
                    measured(&t, 3, 244, &mut stats),
                    Outcome::Deferred(Deferred::Nodes)
                ));
                assert_eq!(stats.visited, 244);
                assert!(matches!(
                    measured(&t, 3, 245, &mut stats),
                    Outcome::Cover(_)
                ));
                assert_eq!(stats.visited, 245);
                let u = TensorF2::zero([8, 8, 1]);
                assert_eq!(quotient(&u, 1, 2), Bound::Open);
            }
        });
    }

    #[test]
    fn rectangular_oracle_and_limits() {
        // BFS over all sums of binary simple tensors.
        let mut dist = [usize::MAX; 4096];
        dist[0] = 0;
        let mut queue = std::collections::VecDeque::from([0usize]);
        let mut words = vec![];
        for a in 1..4 {
            for b in 1..8 {
                for c in 1..4 {
                    let mut word = 0;
                    for i in 0..2 {
                        for j in 0..3 {
                            if a >> i & b >> j & 1 != 0 {
                                word |= c << (2 * (i * 3 + j));
                            }
                        }
                    }
                    words.push(word);
                }
            }
        }
        while let Some(x) = queue.pop_front() {
            for &word in &words {
                let y = x ^ word;
                if dist[y] == usize::MAX {
                    dist[y] = dist[x] + 1;
                    queue.push_back(y);
                }
            }
        }
        for (x, r) in dist.into_iter().enumerate() {
            let t = TensorF2 {
                dims: [2, 3, 2],
                bits: (0..6).map(|i| ((x >> (2 * i)) & 3) as u32).collect(),
            };
            for cap in 0..=6 {
                let b = quotient(&t, cap, 10000);
                assert_eq!(
                    b,
                    if r <= cap {
                        Bound::Open
                    } else {
                        Bound::Excluded
                    }
                );
                if cap >= r {
                    assert_ne!(quotient(&t, cap, 1), Bound::Excluded);
                }
            }
        }
    }
}

// Opt in only at the new proof boundary. Earlier checkpoints must
// reproduce their historical node counts and decisions.
impl super::adaptive::ReductionTree {
    pub fn inspect_cosets(&self, t: &super::TensorF2, goal: usize) -> super::adaptive::Report {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                COSETS.set(self.0)
            }
        }
        let _reset = Reset(COSETS.replace(true));
        self.inspect(t, goal)
    }
}
