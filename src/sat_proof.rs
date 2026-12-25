//! Streaming ASCII LRAT proof writer (`sat_proof`).
//!
//! Format (compatible with Lean 4 `lrat_check`, `cake_lpr`, and `lrat-check`):
//! - Addition: `<id> <lit1> <lit2> ... 0 <hint1> <hint2> ... 0\n`
//! - Deletion: `<last_id> d <del1> <del2> ... 0\n`
//!
//! When `PROOF == false`, all LRAT tracking and emission compile out completely
//! via const-generic monomorphization in `sat_core`.

use crate::sat_core::Lit;
use std::io::{self, BufWriter, Write};

/// Monotonic 1-based LRAT clause identifier.
pub type ClauseId = u64;

/// Buffered streaming ASCII LRAT proof writer.
pub struct LratWriter {
    writer: BufWriter<Box<dyn Write + Send>>,
    last_id: ClauseId,
    line_buf: String,
    io_err: Option<io::Error>,
}

impl LratWriter {
    /// Wrap any `Write + Send` sink in a 64 KiB `BufWriter`.
    pub fn new(sink: Box<dyn Write + Send>) -> Self {
        Self {
            writer: BufWriter::with_capacity(65536, sink),
            last_id: 0,
            line_buf: String::with_capacity(256),
            io_err: None,
        }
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
        use std::fmt::Write as _;
        self.line_buf.clear();
        let _ = write!(self.line_buf, "{id}");
        for &code in lits {
            let d = Lit::from_code(code).to_dimacs();
            let _ = write!(self.line_buf, " {d}");
        }
        self.line_buf.push_str(" 0");
        for &h in hints {
            let _ = write!(self.line_buf, " {h}");
        }
        self.line_buf.push_str(" 0\n");
        if let Err(e) = self.writer.write_all(self.line_buf.as_bytes()) {
            self.io_err = Some(e);
        }
        self.last_id = id;
    }

    /// Write an LRAT RAT clause addition line allowing negative witness clause IDs:
    /// `<id> <pivot> <lits...> 0 <signed_hints...> 0\n`.
    pub fn add_clause_rat(&mut self, id: ClauseId, lits: &[u32], hints: &[i64]) {
        if self.io_err.is_some() {
            return;
        }
        use std::fmt::Write as _;
        self.line_buf.clear();
        let _ = write!(self.line_buf, "{id}");
        for &code in lits {
            let d = Lit::from_code(code).to_dimacs();
            let _ = write!(self.line_buf, " {d}");
        }
        self.line_buf.push_str(" 0");
        for &h in hints {
            let _ = write!(self.line_buf, " {h}");
        }
        self.line_buf.push_str(" 0\n");
        if let Err(e) = self.writer.write_all(self.line_buf.as_bytes()) {
            self.io_err = Some(e);
        }
        self.last_id = id;
    }

    /// Write an LRAT deletion line: `<last_id> d <del_ids...> 0\n`.
    pub fn delete_clauses(&mut self, del_ids: &[ClauseId]) {
        if del_ids.is_empty() || self.io_err.is_some() {
            return;
        }
        use std::fmt::Write as _;
        self.line_buf.clear();
        let anchor = self.last_id.max(1);
        let _ = write!(self.line_buf, "{anchor} d");
        for &id in del_ids {
            let _ = write!(self.line_buf, " {id}");
        }
        self.line_buf.push_str(" 0\n");
        if let Err(e) = self.writer.write_all(self.line_buf.as_bytes()) {
            self.io_err = Some(e);
        }
    }

    /// Flush buffered bytes and return any accumulated I/O error.
    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(e) = self.io_err.take() {
            return Err(e);
        }
        self.writer.flush()
    }
}
