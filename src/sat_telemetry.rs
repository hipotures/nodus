//! Native Visualis protocol v1 atomic spool telemetry (`sat_telemetry`).
//!
//! Zero external crate dependencies: pure `std` JSON formatting + Linux
//! `renameat2(RENAME_NOREPLACE)` atomic publication.
//!
//! Protocol layout:
//! - `<spool>/<experiment_id>/definitions/00000001.json` (immutable ECharts 6.1.0 definition)
//! - `<spool>/<experiment_id>/pending/<uuid>.json` (immutable per-measurement payload)

use crate::sat_core::{SolveStatus, SolverStats};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const MAX_FILE_BYTES: usize = 1_048_576;

/// Validate a Visualis v1 identifier (`^[A-Za-z0-9_-]{1,80}$`, excluding reserved JS keys).
pub fn valid_id(s: &str) -> bool {
    if s.is_empty() || s.len() > 80 {
        return false;
    }
    if matches!(s, "__proto__" | "prototype" | "constructor") {
        return false;
    }
    s.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Sanitize an arbitrary string into a valid Visualis v1 identifier.
pub fn sanitize_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(80));
    for b in raw.bytes() {
        if out.len() >= 80 {
            break;
        }
        if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
            out.push(b as char);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || !valid_id(&out) {
        format!("nodus_{}", &fresh_uuid_hex()[..12])
    } else {
        out
    }
}

/// RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`) with zero external dependencies.
pub fn now_utc_rfc3339() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

/// Generate a fresh RFC 4122 UUIDv4 hex string (32 lowercase hex chars).
pub fn fresh_uuid_hex() -> String {
    let mut b = [0u8; 16];
    let mut filled = false;
    if let Ok(mut f) = File::open("/dev/urandom") {
        if f.read_exact(&mut b).is_ok() {
            filled = true;
        }
    }
    if !filled {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut x = (nanos as u64) ^ ((std::process::id() as u64).rotate_left(17));
        for chunk in b.chunks_exact_mut(8) {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
    }
    b[6] = (b[6] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;
    let mut out = String::with_capacity(32);
    for byte in b {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "null".to_string()
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn renameat2(
        olddirfd: i32,
        oldpath: *const i8,
        newdirfd: i32,
        newpath: *const i8,
        flags: u32,
    ) -> i32;
}

/// Publish an immutable JSON file atomically using:
/// non-JSON temp file -> `write_all` -> file `sync_all` -> `renameat2(RENAME_NOREPLACE)` -> dir `sync_all`.
fn publish_immutable_json(path: &Path, payload: &str) -> io::Result<()> {
    let bytes = payload.as_bytes();
    if bytes.len() > MAX_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Visualis document exceeds 1 MiB limit ({} > {MAX_FILE_BYTES})",
                bytes.len()
            ),
        ));
    }
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing spool directory"))?;
    let tmp = dir.join(format!(".{}.tmp", fresh_uuid_hex()));
    let mut f = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let res = (|| -> io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        #[cfg(target_os = "linux")]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            const AT_FDCWD: i32 = -100;
            const RENAME_NOREPLACE: u32 = 1;
            let from = CString::new(tmp.as_os_str().as_bytes()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in temp path")
            })?;
            let to = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in target path")
            })?;
            let rc = unsafe {
                renameat2(
                    AT_FDCWD,
                    from.as_ptr(),
                    AT_FDCWD,
                    to.as_ptr(),
                    RENAME_NOREPLACE,
                )
            };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            fs::hard_link(&tmp, path)?;
            fs::remove_file(&tmp)?;
        }
        File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Optional Visualis v1 session grouping metadata (allows grouping/archiving
/// related experiments together in the Visualis UI).
#[derive(Clone, Debug)]
pub struct TelemetrySession {
    pub id: String,
    pub title: String,
    pub group_id: String,
    pub group_title: String,
}

impl TelemetrySession {
    /// Resolve session metadata from environment (`A2_SESSION` / `VISUALIS_SESSION_ID`,
    /// `VISUALIS_SESSION_TITLE`, `VISUALIS_GROUP_ID`, `VISUALIS_GROUP_TITLE`).
    pub fn from_env(
        default_title: &str,
        default_group_id: &str,
        default_group_title: &str,
    ) -> Option<Self> {
        let env_nonempty = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        };
        let raw_id = env_nonempty("A2_SESSION").or_else(|| env_nonempty("VISUALIS_SESSION_ID"))?;
        let id = if valid_id(&raw_id) {
            raw_id
        } else {
            sanitize_id(&raw_id)
        };
        let raw_gid = env_nonempty("VISUALIS_GROUP_ID").unwrap_or_else(|| default_group_id.to_owned());
        let group_id = if valid_id(&raw_gid) {
            raw_gid
        } else {
            sanitize_id(&raw_gid)
        };
        Some(Self {
            id,
            title: env_nonempty("VISUALIS_SESSION_TITLE")
                .unwrap_or_else(|| default_title.to_owned()),
            group_id,
            group_title: env_nonempty("VISUALIS_GROUP_TITLE")
                .unwrap_or_else(|| default_group_title.to_owned()),
        })
    }
}

/// Configuration for the Visualis v1 atomic spool telemetry publisher.
#[derive(Clone, Debug)]
pub struct TelemetryConfig {
    pub spool_dir: PathBuf,
    pub experiment_id: String,
    pub title: String,
    pub interval: Duration,
    pub threads: usize,
    pub session: Option<TelemetrySession>,
}

/// Visualis v1 atomic spool telemetry emitter (zero hot-path cost when unused).
pub struct VisualisPublisher {
    experiment_id: String,
    pending_dir: PathBuf,
    interval: Duration,
    threads: usize,
    start: Instant,
    last_emit: Option<Instant>,
    prev_sample_time: Option<Instant>,
    prev_conflicts: u64,
    prev_propagations: u64,
    emitted_count: u64,
}

impl VisualisPublisher {
    /// Initialize `<spool>/<experiment_id>/{definitions,pending}` and publish
    /// the immutable `definitions/00000001.json` (if not already present).
    pub fn init(cfg: TelemetryConfig) -> io::Result<Self> {
        let exp_id = if valid_id(&cfg.experiment_id) {
            cfg.experiment_id.clone()
        } else {
            sanitize_id(&cfg.experiment_id)
        };
        let exp_dir = cfg.spool_dir.join(&exp_id);
        let defs_dir = exp_dir.join("definitions");
        let pending_dir = exp_dir.join("pending");
        fs::create_dir_all(&defs_dir)?;
        fs::create_dir_all(&pending_dir)?;

        let def_path = defs_dir.join("00000001.json");
        if !def_path.exists() {
            let def_json =
                build_definition_json(&exp_id, &cfg.title, cfg.threads, cfg.session.as_ref());
            publish_immutable_json(&def_path, &def_json)?;
        }

        Ok(Self {
            experiment_id: exp_id,
            pending_dir,
            interval: cfg.interval,
            threads: cfg.threads.max(1),
            start: Instant::now(),
            last_emit: None,
            prev_sample_time: None,
            prev_conflicts: 0,
            prev_propagations: 0,
            emitted_count: 0,
        })
    }

    /// Experiment identifier used in the spool directory.
    pub fn experiment_id(&self) -> &str {
        &self.experiment_id
    }

    /// Number of measurements successfully published so far.
    pub fn emitted_count(&self) -> u64 {
        self.emitted_count
    }

    /// Emit a periodic `"running"` sample if `interval` has elapsed since the last emission.
    pub fn maybe_emit_running(&mut self, stats: &SolverStats) -> io::Result<bool> {
        let now = Instant::now();
        if let Some(last) = self.last_emit {
            if now.duration_since(last) < self.interval {
                return Ok(false);
            }
        }
        self.emit_sample("running", stats)?;
        self.last_emit = Some(now);
        Ok(true)
    }

    /// Emit a terminal measurement on normal solver completion (including planned
    /// budget/timeout termination so Visualis marks the run `completed` rather than stalled).
    pub fn emit_terminal(&mut self, status: SolveStatus, stats: &SolverStats) -> io::Result<()> {
        let label = match status {
            SolveStatus::Sat => "sat",
            SolveStatus::Unsat => "unsat",
            SolveStatus::Interrupted => "timeout",
        };
        self.emit_sample_with_label("completed", label, stats)
    }

    /// Emit an explicit terminal failure measurement (`"failed"`).
    pub fn emit_failed(&mut self, stats: &SolverStats) -> io::Result<()> {
        self.emit_sample_with_label("failed", "failed", stats)
    }

    /// Emit one immutable measurement file under `pending/<uuid>.json`.
    pub fn emit_sample(&mut self, status: &str, stats: &SolverStats) -> io::Result<()> {
        self.emit_sample_with_label(status, status, stats)
    }

    fn emit_sample_with_label(
        &mut self,
        status: &str,
        kpi_status: &str,
        stats: &SolverStats,
    ) -> io::Result<()> {
        let status_norm = match status {
            "running" | "completed" | "failed" | "interrupted" => status,
            _ => "running",
        };
        let now = Instant::now();
        let elapsed_s = now.duration_since(self.start).as_secs_f64();
        let observed_at = now_utc_rfc3339();
        let meas_id = fresh_uuid_hex();

        // Cumulative averages for top KPI cards & summary table.
        let cum_conf_rate = if elapsed_s > 1e-6 {
            stats.conflicts as f64 / elapsed_s
        } else {
            f64::NAN
        };
        let cum_mprops_rate = if elapsed_s > 1e-6 {
            (stats.propagations as f64 / 1e6) / elapsed_s
        } else {
            f64::NAN
        };

        // Windowed interval rates (delta / delta_t since previous sample) for time-series chart
        // so real-time speedups and inprocessing stalls are immediately visible.
        let (win_conf_rate, win_mprops_rate) = if let Some(prev_t) = self.prev_sample_time {
            let dt = now.duration_since(prev_t).as_secs_f64();
            if dt > 1e-4 {
                let dc = stats.conflicts.saturating_sub(self.prev_conflicts) as f64;
                let dp = stats.propagations.saturating_sub(self.prev_propagations) as f64;
                (dc / dt, (dp / 1e6) / dt)
            } else {
                (cum_conf_rate, cum_mprops_rate)
            }
        } else {
            (cum_conf_rate, cum_mprops_rate)
        };
        self.prev_sample_time = Some(now);
        self.prev_conflicts = stats.conflicts;
        self.prev_propagations = stats.propagations;

        let lbd_fast = if stats.conflicts > 0 {
            stats.lbd_fast
        } else {
            f64::NAN
        };
        let lbd_slow = if stats.conflicts > 0 {
            stats.lbd_slow
        } else {
            f64::NAN
        };

        let payload = format!(
            concat!(
                "{{\"protocol_version\":1,\"experiment_id\":{},\"definition_version\":1,",
                "\"measurement_id\":{},\"observed_at\":{},\"status\":{},",
                "\"datasets\":{{",
                "\"nodus-progress-v1\":[{{",
                "\"time\":{},\"elapsed_s\":{},\"conflicts\":{},\"conflicts_per_s\":{},",
                "\"mprops_per_s\":{},\"decisions\":{},\"restarts\":{},",
                "\"lbd_fast\":{},\"lbd_slow\":{},\"clauses_core\":{},\"clauses_tier2\":{},",
                "\"clauses_local\":{},\"bin_clauses\":{},\"viv_strengthened\":{},",
                "\"xor_props\":{},\"shared_imported\":{}",
                "}}],",
                "\"nodus-kpis-v1\":[{{",
                "\"conflicts\":{},\"conflicts_per_s\":{},\"mprops_per_s\":{},",
                "\"decisions\":{},\"restarts\":{},\"bin_clauses\":{},",
                "\"viv_strengthened\":{},\"xor_props\":{},\"shared_imported\":{},",
                "\"threads\":{},\"status\":{}",
                "}}]",
                "}}}}"
            ),
            json_escape(&self.experiment_id),
            json_escape(&meas_id),
            json_escape(&observed_at),
            json_escape(status_norm),
            // nodus-progress-v1 row (windowed interval rates)
            json_escape(&observed_at),
            json_f64(elapsed_s, 3),
            stats.conflicts,
            json_f64(win_conf_rate, 1),
            json_f64(win_mprops_rate, 2),
            stats.decisions,
            stats.restarts,
            json_f64(lbd_fast, 2),
            json_f64(lbd_slow, 2),
            stats.clauses_core,
            stats.clauses_tier2,
            stats.clauses_local,
            stats.bin_clauses,
            stats.viv_strengthened,
            stats.xor_props,
            stats.shared_imported,
            // nodus-kpis-v1 row (cumulative averages)
            stats.conflicts,
            json_f64(cum_conf_rate, 1),
            json_f64(cum_mprops_rate, 2),
            stats.decisions,
            stats.restarts,
            stats.bin_clauses,
            stats.viv_strengthened,
            stats.xor_props,
            stats.shared_imported,
            self.threads,
            json_escape(kpi_status),
        );

        let path = self.pending_dir.join(format!("{meas_id}.json"));
        publish_immutable_json(&path, &payload)?;
        self.emitted_count += 1;
        Ok(())
    }
}

fn build_definition_json(
    experiment_id: &str,
    title: &str,
    threads: usize,
    session: Option<&TelemetrySession>,
) -> String {
    let desc = format!(
        "Nodus CDCL + AVX-512 XOR SAT solver telemetry (threads={}).",
        threads.max(1)
    );
    let session_field = if let Some(s) = session {
        let sid = if valid_id(&s.id) {
            s.id.clone()
        } else {
            sanitize_id(&s.id)
        };
        let gid = if valid_id(&s.group_id) {
            s.group_id.clone()
        } else {
            sanitize_id(&s.group_id)
        };
        format!(
            "\n  \"session\": {{\"id\": {}, \"title\": {}, \"group_id\": {}, \"group_title\": {}}},",
            json_escape(&sid),
            json_escape(&s.title),
            json_escape(&gid),
            json_escape(&s.group_title),
        )
    } else {
        String::new()
    };
    format!(
        r#"{{
  "protocol_version": 1,
  "experiment_id": {exp_id},
  "version": 1,
  "title": {title},
  "description": {desc},{session_field}
  "datasets": [
    {{
      "id": "nodus-progress-v1",
      "mode": "append",
      "dimensions": [
        {{"id": "time", "type": "time", "domain": "temporal"}},
        {{"id": "elapsed_s", "type": "number", "label": "Elapsed", "unit": "s", "nullable": false, "precision": 3}},
        {{"id": "conflicts", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Conflicts"}},
        {{"id": "conflicts_per_s", "type": "number", "label": "Conflicts/s", "unit": "conf/s", "nullable": true, "precision": 1}},
        {{"id": "mprops_per_s", "type": "number", "label": "BCP throughput", "unit": "Mprops/s", "nullable": true, "precision": 2}},
        {{"id": "decisions", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Decisions"}},
        {{"id": "restarts", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Restarts"}},
        {{"id": "lbd_fast", "type": "number", "label": "Fast LBD EMA", "nullable": true, "precision": 2}},
        {{"id": "lbd_slow", "type": "number", "label": "Slow LBD EMA", "nullable": true, "precision": 2}},
        {{"id": "clauses_core", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Core clauses"}},
        {{"id": "clauses_tier2", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Tier-2 clauses"}},
        {{"id": "clauses_local", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Local clauses"}},
        {{"id": "bin_clauses", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Binary clauses"}},
        {{"id": "viv_strengthened", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Vivified"}},
        {{"id": "xor_props", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "XOR props"}},
        {{"id": "shared_imported", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Shared imported"}}
      ]
    }},
    {{
      "id": "nodus-kpis-v1",
      "mode": "snapshot",
      "dimensions": [
        {{"id": "conflicts", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Conflicts"}},
        {{"id": "conflicts_per_s", "type": "number", "label": "Conflicts/s", "unit": "conf/s", "nullable": true, "precision": 1}},
        {{"id": "mprops_per_s", "type": "number", "label": "BCP throughput", "unit": "Mprops/s", "nullable": true, "precision": 2}},
        {{"id": "decisions", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Decisions"}},
        {{"id": "restarts", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Restarts"}},
        {{"id": "bin_clauses", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Binary clauses"}},
        {{"id": "viv_strengthened", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Vivified"}},
        {{"id": "xor_props", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "XOR props"}},
        {{"id": "shared_imported", "type": "integer", "domain": "discrete", "min": 0, "quantization": 1, "label": "Shared imported"}},
        {{"id": "threads", "type": "integer", "domain": "discrete", "min": 1, "quantization": 1, "label": "Threads"}},
        {{"id": "status", "type": "string", "label": "Status"}}
      ]
    }}
  ],
  "widgets": [
    {{"id": "kpi-conflicts", "title": "Conflicts", "kind": "kpi", "datasets": ["nodus-kpis-v1"], "field": "conflicts", "reduce": "last"}},
    {{"id": "kpi-mprops", "title": "BCP Mprops/s", "kind": "kpi", "datasets": ["nodus-kpis-v1"], "field": "mprops_per_s", "reduce": "last"}},
    {{"id": "kpi-conf-rate", "title": "Conflicts/s", "kind": "kpi", "datasets": ["nodus-kpis-v1"], "field": "conflicts_per_s", "reduce": "last"}},
    {{"id": "kpi-restarts", "title": "Restarts", "kind": "kpi", "datasets": ["nodus-kpis-v1"], "field": "restarts", "reduce": "last"}},
    {{"id": "kpi-summary", "title": "Solver summary", "kind": "table", "datasets": ["nodus-kpis-v1"]}},
    {{
      "id": "chart-throughput",
      "title": "Throughput over elapsed time",
      "kind": "chart",
      "datasets": ["nodus-progress-v1"],
      "option": {{
        "xAxis": {{"type": "value", "name": "Elapsed (s)"}},
        "yAxis": [
          {{"type": "value", "min": 0, "name": "Mprops/s", "position": "left"}},
          {{"type": "value", "min": 0, "name": "conf/s", "position": "right"}}
        ],
        "series": [
          {{"name": "Mprops/s", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 0, "encode": {{"x": "elapsed_s", "y": "mprops_per_s"}}}},
          {{"name": "Conflicts/s", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 1, "encode": {{"x": "elapsed_s", "y": "conflicts_per_s"}}}}
        ]
      }}
    }},
    {{
      "id": "chart-lbd",
      "title": "Glucose LBD EMA",
      "kind": "chart",
      "datasets": ["nodus-progress-v1"],
      "option": {{
        "xAxis": {{"type": "value", "name": "Elapsed (s)"}},
        "yAxis": {{"type": "value", "min": 0, "name": "LBD"}},
        "series": [
          {{"name": "Fast LBD", "type": "line", "showSymbol": false, "datasetIndex": 0, "encode": {{"x": "elapsed_s", "y": "lbd_fast"}}}},
          {{"name": "Slow LBD", "type": "line", "showSymbol": false, "datasetIndex": 0, "encode": {{"x": "elapsed_s", "y": "lbd_slow"}}}}
        ]
      }}
    }},
    {{
      "id": "chart-clauses",
      "title": "Clause database tiers",
      "kind": "chart",
      "datasets": ["nodus-progress-v1"],
      "option": {{
        "xAxis": {{"type": "value", "name": "Elapsed (s)"}},
        "yAxis": {{"type": "value", "min": 0, "minInterval": 1, "name": "Clauses"}},
        "series": [
          {{"name": "Core (LBD 1-2)", "type": "line", "showSymbol": false, "datasetIndex": 0, "encode": {{"x": "elapsed_s", "y": "clauses_core"}}}},
          {{"name": "Tier-2 (LBD 3-6)", "type": "line", "showSymbol": false, "datasetIndex": 0, "encode": {{"x": "elapsed_s", "y": "clauses_tier2"}}}},
          {{"name": "Local", "type": "line", "showSymbol": false, "datasetIndex": 0, "encode": {{"x": "elapsed_s", "y": "clauses_local"}}}},
          {{"name": "Binary", "type": "line", "showSymbol": false, "datasetIndex": 0, "encode": {{"x": "elapsed_s", "y": "bin_clauses"}}}}
        ]
      }}
    }}
  ],
  "layout": [
    {{
      "title": {title},
      "panels": [
        {{"title": "Key metrics", "columns": 4, "widgets": ["kpi-conflicts", "kpi-mprops", "kpi-conf-rate", "kpi-restarts"]}},
        {{"title": "Solver summary", "columns": 1, "widgets": ["kpi-summary"]}},
        {{"title": "Search diagnostics", "columns": 3, "widgets": ["chart-throughput", "chart-lbd", "chart-clauses"]}}
      ]
    }}
  ]
}}"#,
        exp_id = json_escape(experiment_id),
        title = json_escape(title),
        desc = json_escape(&desc),
        session_field = session_field,
    )
}
