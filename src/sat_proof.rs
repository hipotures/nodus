//! Streaming ASCII LRAT proof writer (`sat_proof`).
//!
//! Format (compatible with Lean 4 `lrat_check`, `cake_lpr`, and `lrat-check`):
//! - Addition: `<id> <lit1> <lit2> ... 0 <hint1> <hint2> ... 0\n`
//! - Deletion: `<last_id> d <del1> <del2> ... 0\n`
//!
//! When `PROOF == false`, all LRAT tracking and emission compile out completely
//! via const-generic monomorphization in `sat_core`.

use crate::sat_core::Lit;
use std::io::{self, Write};

/// Monotonic 1-based LRAT clause identifier.
pub type ClauseId = u64;

const BUF_CAP: usize = 256 * 1024;
const FLUSH_THRESHOLD: usize = 240 * 1024;

/// Two-digit ASCII lookup table for fast integer formatting.
const DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline(always)]
fn push_u64(buf: &mut Vec<u8>, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    while n >= 100 {
        let r = ((n % 100) as usize) * 2;
        n /= 100;
        pos -= 2;
        tmp[pos] = DIGITS_2[r];
        tmp[pos + 1] = DIGITS_2[r + 1];
    }
    if n >= 10 {
        let r = (n as usize) * 2;
        pos -= 2;
        tmp[pos] = DIGITS_2[r];
        tmp[pos + 1] = DIGITS_2[r + 1];
    } else {
        pos -= 1;
        tmp[pos] = b'0' + (n as u8);
    }
    buf.extend_from_slice(&tmp[pos..]);
}

#[inline(always)]
fn push_i32(buf: &mut Vec<u8>, n: i32) {
    if n < 0 {
        buf.push(b'-');
        push_u64(buf, (n as i64).unsigned_abs());
    } else {
        push_u64(buf, n as u64);
    }
}

#[inline(always)]
fn push_i64(buf: &mut Vec<u8>, n: i64) {
    if n < 0 {
        buf.push(b'-');
        push_u64(buf, n.unsigned_abs());
    } else {
        push_u64(buf, n as u64);
    }
}

/// Tiny L1-resident O(1) stamp-resetting open-addressed hash set for LRAT hint dedup.
/// Zero allocation when `PROOF == false` (starts empty until `init` is called).
/// Handles arbitrary `u64` `ClauseId` magnitudes independent of `max_id`.
pub(crate) struct LratHintSet {
    keys: Vec<ClauseId>,
    stamps: Vec<u32>,
    mask: usize,
    stamp: u32,
    len: usize,
}

impl LratHintSet {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self {
            keys: Vec::new(),
            stamps: Vec::new(),
            mask: 0,
            stamp: 1,
            len: 0,
        }
    }

    pub(crate) fn ensure_init(&mut self) {
        if self.keys.is_empty() {
            const INIT_CAP: usize = 1024; // 1024 * (8 + 4) = 12 KiB
            self.keys = vec![0; INIT_CAP];
            self.stamps = vec![0; INIT_CAP];
            self.mask = INIT_CAP - 1;
            self.stamp = 1;
            self.len = 0;
        }
    }

    #[inline(always)]
    fn hash(id: ClauseId, mask: usize) -> usize {
        let h = (id ^ (id >> 16)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 32)) as usize) & mask
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamps.fill(0);
            self.stamp = 1;
        }
    }

    #[cold]
    fn grow(&mut self) {
        if self.keys.is_empty() {
            self.ensure_init();
            return;
        }
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0; new_cap];
        let mut new_stamps = vec![0; new_cap];
        let cur = self.stamp;
        for i in 0..self.keys.len() {
            if self.stamps[i] == cur {
                let k = self.keys[i];
                let mut idx = Self::hash(k, new_mask);
                while new_stamps[idx] == cur {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_stamps[idx] = cur;
            }
        }
        self.keys = new_keys;
        self.stamps = new_stamps;
        self.mask = new_mask;
    }

    /// Returns `true` if `id` was not already present (and is now inserted).
    #[inline]
    pub(crate) fn insert(&mut self, id: ClauseId) -> bool {
        if self.len.saturating_mul(2) >= self.keys.len() {
            self.grow();
        }
        let cur = self.stamp;
        let mask = self.mask;
        let mut idx = Self::hash(id, mask);
        loop {
            let st = unsafe { *self.stamps.get_unchecked(idx) };
            if st != cur {
                unsafe {
                    *self.stamps.get_unchecked_mut(idx) = cur;
                    *self.keys.get_unchecked_mut(idx) = id;
                }
                self.len += 1;
                return true;
            }
            if unsafe { *self.keys.get_unchecked(idx) } == id {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Buffered streaming ASCII LRAT proof writer.
pub struct LratWriter {
    sink: Box<dyn Write + Send>,
    last_id: ClauseId,
    buf: Vec<u8>,
    io_err: Option<io::Error>,
}

impl LratWriter {
    /// Wrap any `Write + Send` sink with an internal 256 KiB batch buffer.
    pub fn new(sink: Box<dyn Write + Send>) -> Self {
        Self {
            sink,
            last_id: 0,
            buf: Vec::with_capacity(BUF_CAP),
            io_err: None,
        }
    }

    #[inline]
    fn flush_buf(&mut self) {
        if self.buf.is_empty() || self.io_err.is_some() {
            self.buf.clear();
            return;
        }
        if let Err(e) = self.sink.write_all(&self.buf) {
            self.io_err = Some(e);
        }
        self.buf.clear();
    }

    /// Record the highest original clause ID loaded before proof steps begin.
    #[inline]
    pub fn set_last_id(&mut self, id: ClauseId) {
        if id > self.last_id {
            self.last_id = id;
        }
    }

    /// Current highest clause ID seen.
    #[inline]
    pub fn last_id(&self) -> ClauseId {
        self.last_id
    }

    /// Write an LRAT clause addition line: `<id> <lits...> 0 <hints...> 0\n`.
    pub fn add_clause(&mut self, id: ClauseId, lits: &[u32], hints: &[ClauseId]) {
        if self.io_err.is_some() {
            return;
        }
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf();
            if self.io_err.is_some() {
                return;
            }
        }
        push_u64(&mut self.buf, id);
        for &code in lits {
            self.buf.push(b' ');
            push_i32(&mut self.buf, Lit::from_code(code).to_dimacs());
        }
        self.buf.extend_from_slice(b" 0");
        for &h in hints {
            self.buf.push(b' ');
            push_u64(&mut self.buf, h);
        }
        self.buf.extend_from_slice(b" 0\n");
        self.last_id = id;
    }

    /// Write an LRAT RAT clause addition line allowing negative witness clause IDs:
    /// `<id> <pivot> <lits...> 0 <signed_hints...> 0\n`.
    pub fn add_clause_rat(&mut self, id: ClauseId, lits: &[u32], hints: &[i64]) {
        if self.io_err.is_some() {
            return;
        }
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf();
            if self.io_err.is_some() {
                return;
            }
        }
        push_u64(&mut self.buf, id);
        for &code in lits {
            self.buf.push(b' ');
            push_i32(&mut self.buf, Lit::from_code(code).to_dimacs());
        }
        self.buf.extend_from_slice(b" 0");
        for &h in hints {
            self.buf.push(b' ');
            push_i64(&mut self.buf, h);
        }
        self.buf.extend_from_slice(b" 0\n");
        self.last_id = id;
    }

    /// Write an LRAT deletion line: `<last_id> d <del_ids...> 0\n`.
    pub fn delete_clauses(&mut self, del_ids: &[ClauseId]) {
        if del_ids.is_empty() || self.io_err.is_some() {
            return;
        }
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf();
            if self.io_err.is_some() {
                return;
            }
        }
        let anchor = self.last_id.max(1);
        push_u64(&mut self.buf, anchor);
        self.buf.extend_from_slice(b" d");
        for &id in del_ids {
            self.buf.push(b' ');
            push_u64(&mut self.buf, id);
        }
        self.buf.extend_from_slice(b" 0\n");
    }

    /// Flush buffered bytes and return any accumulated I/O error.
    pub fn flush(&mut self) -> io::Result<()> {
        self.flush_buf();
        if let Some(e) = self.io_err.take() {
            return Err(e);
        }
        self.sink.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_int_formatting_edge_cases() {
        let mut b = Vec::new();
        for &v in &[0u64, 1, 9, 10, 42, 99, 100, 123456789, u64::MAX] {
            b.clear();
            push_u64(&mut b, v);
            assert_eq!(std::str::from_utf8(&b).unwrap(), v.to_string());
        }
        for &v in &[i32::MIN, -100, -10, -1, 0, 1, 10, 100, i32::MAX] {
            b.clear();
            push_i32(&mut b, v);
            assert_eq!(std::str::from_utf8(&b).unwrap(), v.to_string());
        }
        for &v in &[i64::MIN, -100, -1, 0, 1, 100, i64::MAX] {
            b.clear();
            push_i64(&mut b, v);
            assert_eq!(std::str::from_utf8(&b).unwrap(), v.to_string());
        }
    }

    #[test]
    fn test_hint_set_dedup_and_grow() {
        let mut hs = LratHintSet::empty();
        hs.ensure_init();
        for round in 0..3u64 {
            hs.clear();
            for i in 1..=2000u64 {
                let id = i * 1_000_003 + round;
                assert!(hs.insert(id));
                assert!(!hs.insert(id));
            }
        }
    }
}
