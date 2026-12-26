//! Fast DIMACS CNF parser and model verifier.

use crate::Lit;
use std::fs;
use std::io;
use std::path::Path;

/// Parsed DIMACS CNF instance.
#[derive(Debug, Clone)]
pub struct CnfInstance {
    pub n_vars: usize,
    pub clauses: Vec<Vec<Lit>>,
}

/// Parse a DIMACS CNF file from disk.
pub fn parse_dimacs_file(path: &Path) -> io::Result<CnfInstance> {
    let bytes = fs::read(path)?;
    try_parse_dimacs_bytes(&bytes)
}

/// Parse DIMACS CNF from a byte slice, rejecting literal integer overflow or out-of-range variables.
pub fn parse_dimacs_bytes(bytes: &[u8]) -> CnfInstance {
    try_parse_dimacs_bytes(bytes).expect("invalid DIMACS CNF")
}

/// Maximum valid 1-based DIMACS variable index (stays clear of `Reason`'s top 2 tag bits).
const MAX_DIMACS_VAR: u32 = 0x3FFF_FFFF;

/// Fallible DIMACS CNF parser from a byte slice.
pub fn try_parse_dimacs_bytes(bytes: &[u8]) -> io::Result<CnfInstance> {
    let mut n_vars = 0usize;
    let mut clauses = Vec::new();
    let mut cur = Vec::with_capacity(8);
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        // Skip whitespace.
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let b = bytes[i];
        if b == b'c' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'p' {
            // Header: p cnf <vars> <clauses>
            let line_start = i;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            if let Ok(line) = std::str::from_utf8(&bytes[line_start..i]) {
                let mut it = line.split_whitespace();
                let _p = it.next();
                let _cnf = it.next();
                if let Some(v_tok) = it.next() {
                    if let Ok(v) = v_tok.parse::<usize>() {
                        if v > MAX_DIMACS_VAR as usize {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("DIMACS header variable count {v} exceeds {MAX_DIMACS_VAR}"),
                            ));
                        }
                        n_vars = n_vars.max(v);
                    }
                }
                if let Some(c_tok) = it.next() {
                    if let Ok(c) = c_tok.parse::<usize>() {
                        clauses.reserve(c);
                    }
                }
            }
            continue;
        }
        if b == b'%' {
            // Standard DIMACS EOF marker in some benchmark suites.
            break;
        }

        // Parse signed integer.
        let mut neg = false;
        if b == b'-' {
            neg = true;
            i += 1;
        } else if b == b'+' {
            i += 1;
        }
        let mut val: u32 = 0;
        let mut has_digit = false;
        while i < len && bytes[i].is_ascii_digit() {
            let d = (bytes[i] - b'0') as u32;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "DIMACS literal integer overflow")
                })?;
            if val > MAX_DIMACS_VAR {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("DIMACS literal {val} exceeds max variable index {MAX_DIMACS_VAR}"),
                ));
            }
            i += 1;
            has_digit = true;
        }
        if !has_digit {
            // Skip unexpected token until whitespace.
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        if val == 0 {
            clauses.push(std::mem::take(&mut cur));
        } else {
            let v = val as usize;
            if v > n_vars {
                n_vars = v;
            }
            cur.push(Lit::from_var(val - 1, neg));
        }
    }
    if !cur.is_empty() {
        clauses.push(cur);
    }

    Ok(CnfInstance { n_vars, clauses })
}

/// Verify that a model satisfies every clause in `clauses`.
pub fn verify_model<F>(clauses: &[Vec<Lit>], value_fn: F) -> bool
where
    F: Fn(Lit) -> Option<bool>,
{
    clauses
        .iter()
        .all(|cl| cl.iter().any(|&lit| value_fn(lit) == Some(true)))
}
