//! Bounded u64 -> u32 map for quotient labels. All uses have at most
//! |X| * |Y| entries and total weight at most that many products.
//! Both factors have dimension <= 10, so indices and sums fit in u32.

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    generation: u32,
    value: u32,
}

pub(super) struct Table {
    slots: Vec<Slot>,
    shift: u32,
    generation: u32,
    len: usize,
}

impl Table {
    pub(super) fn new(bound: usize) -> Self {
        let size = (2 * bound.max(4)).next_power_of_two();
        Self {
            slots: vec![Slot::default(); size],
            shift: 64 - size.trailing_zeros(),
            generation: 1,
            len: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.slots.fill(Slot::default());
            self.generation = 1;
        }
    }

    // Only the bucket is hashed. Every hit compares all 64 bits.
    #[inline]
    fn probe(&self, key: u64) -> usize {
        let mut i = (key.wrapping_mul(0x9e3779b97f4a7c15) >> self.shift) as usize;
        loop {
            let slot = &self.slots[i];
            if slot.generation != self.generation || slot.key == key {
                return i;
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> Option<usize> {
        let slot = &self.slots[self.probe(key)];
        (slot.generation == self.generation).then_some(slot.value as usize)
    }

    #[inline]
    pub(super) fn entry(&mut self, key: u64, initial: u32) -> &mut u32 {
        let i = self.probe(key);
        if self.slots[i].generation != self.generation {
            // Always retain empty buckets, even if a caller gets its bound wrong.
            assert!(self.len < self.slots.len() / 2);
            self.len += 1;
            self.slots[i] = Slot {
                key,
                generation: self.generation,
                value: initial,
            };
        }
        &mut self.slots[i].value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_keys_survive_probe_wrap_and_generation_rollover() {
        let mut t = Table::new(4);
        let keys: Vec<_> = (0..1000).filter(|&k| t.probe(k) == 7).take(4).collect();
        assert_eq!(keys.len(), 4);
        for (i, &k) in keys.iter().enumerate() {
            *t.entry(k, i as u32) += 1;
        }
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(t.get(k), Some(i + 1));
            assert_eq!(*t.entry(k, 0), i as u32 + 1);
        }
        t.clear();
        assert!(keys.iter().all(|&k| t.get(k).is_none()));
        t.generation = u32::MAX;
        t.entry(0, 0);
        t.entry(u64::MAX, u32::MAX);
        assert_eq!(t.get(u64::MAX), Some(u32::MAX as usize));
        t.clear();
        assert!(keys.iter().all(|&k| t.get(k).is_none()));
        assert_eq!(t.get(0), None);
        assert_eq!(t.get(u64::MAX), None);
    }
}
