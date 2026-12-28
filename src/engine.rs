use std::collections::BTreeMap;
use std::fmt;
use std::io::BufRead;

use crate::domain::{
    DomainError, ForecastResult, GridCell, IncidentRecord, Priority, SplitMix64, NYC_LAT_MIN_E5,
    NYC_LON_MIN_E5, SECONDS_PER_HOUR,
};
use crate::forecast::{build_cell_features, ForecastError, LogisticModel, RidgeModel, FEATURE_DIM};
use crate::json::{parse_incident_ndjson_line, JsonError};
use crate::linalg::{LinalgError, Matrix};
use crate::mining::{mine_rules, AssociationRule, MinerConfig, MiningError};

/// Base UTC epoch (2024-01-01T00:00:00Z) used for synthetic benchmark records.
pub const SYNTHETIC_BASE_EPOCH_S: i64 = 1_704_067_200;
/// Maximum allowed NDJSON chunk size to prevent unbounded pre-allocation.
pub const MAX_CHUNK_SIZE: usize = 1_048_576;
/// Maximum allowed worker thread count to prevent OS thread exhaustion.
pub const MAX_THREADS: usize = 256;
/// Maximum allowed byte length for a single NDJSON line (1 MiB).
pub const MAX_LINE_BYTES: usize = 1_048_576;

/// Policy governing malformed or invariant-violating NDJSON lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidRecordPolicy {
    SkipAndCount,
    Reject,
}

/// Configuration for streaming aggregation, forecasting, and mining.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineConfig {
    pub threads: usize,
    pub chunk_size: usize,
    pub policy: InvalidRecordPolicy,
    pub lambda_ridge: f64,
    pub lambda_logistic: f64,
    pub max_logistic_iter: usize,
    pub miner: MinerConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            threads: 4,
            chunk_size: 4096,
            policy: InvalidRecordPolicy::SkipAndCount,
            lambda_ridge: 1.0,
            lambda_logistic: 1.0,
            max_logistic_iter: 50,
            miner: MinerConfig {
                min_support: 0.05,
                min_confidence: 0.5,
                max_itemset_len: 3,
            },
        }
    }
}

impl EngineConfig {
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.threads == 0 || self.threads > MAX_THREADS {
            return Err(EngineError::InvalidConfig("threads must be in 1..=256"));
        }
        if self.chunk_size == 0 || self.chunk_size > MAX_CHUNK_SIZE {
            return Err(EngineError::InvalidConfig(
                "chunk_size must be in 1..=1048576",
            ));
        }
        if !self.lambda_ridge.is_finite() || self.lambda_ridge <= 0.0 {
            return Err(EngineError::InvalidConfig("lambda_ridge must be > 0"));
        }
        if !self.lambda_logistic.is_finite() || self.lambda_logistic <= 0.0 {
            return Err(EngineError::InvalidConfig("lambda_logistic must be > 0"));
        }
        if self.max_logistic_iter == 0 || self.max_logistic_iter > 50 {
            return Err(EngineError::InvalidConfig(
                "max_logistic_iter must be in 1..=50",
            ));
        }
        self.miner.validate()?;
        Ok(())
    }
}

/// Aggregated counters and sorted unique categories for one `(precinct, hour_bucket)` cell.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CellStats {
    pub count: u64,
    pub high_priority_count: u64,
    pub categories: Vec<u16>,
}

impl CellStats {
    pub fn add_record(&mut self, record: &IncidentRecord) {
        self.count = self.count.saturating_add(1);
        if record.priority == Priority::High {
            self.high_priority_count = self.high_priority_count.saturating_add(1);
        }
        if let Err(pos) = self.categories.binary_search(&record.category) {
            self.categories.insert(pos, record.category);
        }
    }

    pub fn merge_from(&mut self, other: CellStats) {
        self.count = self.count.saturating_add(other.count);
        self.high_priority_count = self
            .high_priority_count
            .saturating_add(other.high_priority_count);
        if self.categories.is_empty() {
            self.categories = other.categories;
            return;
        }
        if !other.categories.is_empty() {
            self.categories.extend(other.categories);
            self.categories.sort_unstable();
            self.categories.dedup();
        }
    }
}

/// Deterministic ordered aggregation output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AggregatedDataset {
    pub cells: BTreeMap<GridCell, CellStats>,
    pub total_records: u64,
    pub rejected_records: u64,
}

impl AggregatedDataset {
    fn merge_from(&mut self, other: AggregatedDataset) {
        self.total_records = self.total_records.saturating_add(other.total_records);
        self.rejected_records = self.rejected_records.saturating_add(other.rejected_records);
        for (cell, stats) in other.cells {
            self.cells.entry(cell).or_default().merge_from(stats);
        }
    }
}

/// Output of the spatio-temporal forecasting pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct ForecastOutput {
    pub total_records: u64,
    pub rejected_records: u64,
    pub cell_count: usize,
    pub ridge_weights: Vec<f64>,
    pub logistic_weights: Vec<f64>,
    pub logistic_iterations: usize,
    pub forecasts: Vec<ForecastResult>,
}

/// Output of the co-occurrence mining pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct MineOutput {
    pub total_records: u64,
    pub rejected_records: u64,
    pub transaction_count: usize,
    pub rules: Vec<AssociationRule>,
}

/// Combined end-to-end benchmark pipeline output.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchOutput {
    pub forecast: ForecastOutput,
    pub rules: Vec<AssociationRule>,
}

/// Errors produced by the streaming engine and pipeline orchestration layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    InvalidConfig(&'static str),
    InvalidCellStats(GridCell),
    Io(String),
    RejectedRecord { line: usize, reason: String },
    Domain(DomainError),
    Json(JsonError),
    Linalg(LinalgError),
    Forecast(ForecastError),
    Mining(MiningError),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            EngineError::InvalidCellStats(cell) => write!(
                f,
                "invalid cell stats for precinct {} hour {}: high_priority_count exceeds count",
                cell.precinct, cell.hour_bucket
            ),
            EngineError::Io(msg) => write!(f, "io error: {msg}"),
            EngineError::RejectedRecord { line, reason } => {
                write!(f, "rejected record at line {line}: {reason}")
            }
            EngineError::Domain(err) => write!(f, "{err}"),
            EngineError::Json(err) => write!(f, "{err}"),
            EngineError::Linalg(err) => write!(f, "{err}"),
            EngineError::Forecast(err) => write!(f, "{err}"),
            EngineError::Mining(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<DomainError> for EngineError {
    fn from(value: DomainError) -> Self {
        EngineError::Domain(value)
    }
}

impl From<JsonError> for EngineError {
    fn from(value: JsonError) -> Self {
        EngineError::Json(value)
    }
}

impl From<LinalgError> for EngineError {
    fn from(value: LinalgError) -> Self {
        EngineError::Linalg(value)
    }
}

impl From<ForecastError> for EngineError {
    fn from(value: ForecastError) -> Self {
        EngineError::Forecast(value)
    }
}

impl From<MiningError> for EngineError {
    fn from(value: MiningError) -> Self {
        EngineError::Mining(value)
    }
}

/// Streams NDJSON lines in bounded chunks and aggregates into deterministic precinct shards.
pub fn aggregate_ndjson<R: BufRead>(
    mut reader: R,
    config: &EngineConfig,
) -> Result<AggregatedDataset, EngineError> {
    config.validate()?;
    let mut merged = AggregatedDataset::default();
    let mut chunk: Vec<(usize, String)> = Vec::new();
    chunk
        .try_reserve_exact(config.chunk_size.min(65_536))
        .map_err(|_| EngineError::InvalidConfig("chunk_size exceeds available memory"))?;
    let mut line_no = 0usize;
    let mut raw_buf: Vec<u8> = Vec::new();

    loop {
        raw_buf.clear();
        let (bytes, truncated) = read_bounded_line(&mut reader, &mut raw_buf, MAX_LINE_BYTES)
            .map_err(|e| EngineError::Io(e.to_string()))?;
        if bytes == 0 {
            break;
        }
        line_no += 1;
        if truncated {
            match config.policy {
                InvalidRecordPolicy::SkipAndCount => {
                    merged.rejected_records = merged.rejected_records.saturating_add(1);
                    continue;
                }
                InvalidRecordPolicy::Reject => {
                    return Err(EngineError::RejectedRecord {
                        line: line_no,
                        reason: format!("line exceeds maximum length of {MAX_LINE_BYTES} bytes"),
                    });
                }
            }
        }
        let line_str = match std::str::from_utf8(&raw_buf) {
            Ok(s) => s,
            Err(err) => match config.policy {
                InvalidRecordPolicy::SkipAndCount => {
                    merged.rejected_records = merged.rejected_records.saturating_add(1);
                    continue;
                }
                InvalidRecordPolicy::Reject => {
                    return Err(EngineError::RejectedRecord {
                        line: line_no,
                        reason: format!("invalid utf-8: {err}"),
                    });
                }
            },
        };
        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            continue;
        }
        chunk.push((line_no, trimmed.to_string()));
        if chunk.len() == config.chunk_size {
            let chunk_agg = aggregate_line_chunk(&chunk, config)?;
            merged.merge_from(chunk_agg);
            chunk.clear();
        }
    }

    if !chunk.is_empty() {
        let chunk_agg = aggregate_line_chunk(&chunk, config)?;
        merged.merge_from(chunk_agg);
    }
    Ok(merged)
}

/// Aggregates an in-memory slice of records deterministically using `std::thread::scope`.
pub fn aggregate_records(
    records: &[IncidentRecord],
    config: &EngineConfig,
) -> Result<AggregatedDataset, EngineError> {
    config.validate()?;
    if records.is_empty() {
        return Ok(AggregatedDataset::default());
    }
    let workers = config.threads.min(records.len()).max(1);
    if workers == 1 || records.len() < 64 {
        return aggregate_record_slice(records, 0, config.policy);
    }

    let slice_len = records.len().div_ceil(workers);
    let partials: Vec<Result<AggregatedDataset, EngineError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_idx, chunk) in records.chunks(slice_len).enumerate() {
            let offset = chunk_idx * slice_len;
            let handle = std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    aggregate_record_slice(chunk, offset, config.policy)
                })
                .map_err(|e| EngineError::Io(format!("failed to spawn worker thread: {e}")))?;
            handles.push(handle);
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            let res = h
                .join()
                .map_err(|_| EngineError::Io("worker thread panicked".into()))?;
            out.push(res);
        }
        Ok::<_, EngineError>(out)
    })?;

    let mut merged = AggregatedDataset::default();
    let mut earliest_reject: Option<(usize, String)> = None;
    for partial in partials {
        match partial {
            Ok(agg) => merged.merge_from(agg),
            Err(EngineError::RejectedRecord { line, reason }) => match &earliest_reject {
                Some((best, _)) if *best <= line => {}
                _ => earliest_reject = Some((line, reason)),
            },
            Err(other) => return Err(other),
        }
    }
    if let Some((line, reason)) = earliest_reject {
        return Err(EngineError::RejectedRecord { line, reason });
    }
    Ok(merged)
}

/// Runs spatio-temporal Ridge and weighted Newton-IRLS Logistic forecasting on aggregated cells.
pub fn run_forecast(
    dataset: &AggregatedDataset,
    config: &EngineConfig,
) -> Result<ForecastOutput, EngineError> {
    config.validate()?;
    let n = dataset.cells.len();
    if n == 0 {
        return Err(EngineError::Forecast(ForecastError::EmptyDataset));
    }
    let cap = n
        .checked_mul(FEATURE_DIM)
        .ok_or(LinalgError::SizeOverflow)?;
    let mut x_data = Vec::new();
    x_data
        .try_reserve_exact(cap)
        .map_err(|_| LinalgError::SizeOverflow)?;
    let mut y_vol = Vec::with_capacity(n);
    let mut pos = Vec::with_capacity(n);
    let mut neg = Vec::with_capacity(n);
    let mut cells = Vec::with_capacity(n);

    for (&cell, stats) in &dataset.cells {
        if stats.high_priority_count > stats.count {
            return Err(EngineError::InvalidCellStats(cell));
        }
        x_data.extend_from_slice(&build_cell_features(cell.precinct, cell.hour_bucket));
        y_vol.push(stats.count as f64);
        pos.push(stats.high_priority_count);
        neg.push(stats.count - stats.high_priority_count);
        cells.push(cell);
    }

    let x = Matrix::from_vec(n, FEATURE_DIM, x_data)?;
    let ridge = RidgeModel::fit(&x, &y_vol, config.lambda_ridge)?;
    let logistic = LogisticModel::fit_weighted_counts(
        &x,
        &pos,
        &neg,
        config.lambda_logistic,
        config.max_logistic_iter,
    )?;

    let mut forecasts = Vec::with_capacity(n);
    for (idx, cell) in cells.into_iter().enumerate() {
        let row = x.row(idx)?;
        let result = ForecastResult {
            cell,
            predicted_volume: ridge.predict(row)?,
            high_priority_prob: logistic.predict_proba(row)?,
        };
        result.validate()?;
        forecasts.push(result);
    }

    Ok(ForecastOutput {
        total_records: dataset.total_records,
        rejected_records: dataset.rejected_records,
        cell_count: n,
        ridge_weights: ridge.weights,
        logistic_weights: logistic.weights,
        logistic_iterations: logistic.iterations,
        forecasts,
    })
}

/// Runs bitset Apriori association rule mining over per-cell category sets.
pub fn run_mine(
    dataset: &AggregatedDataset,
    config: &EngineConfig,
) -> Result<MineOutput, EngineError> {
    config.validate()?;
    let transactions: Vec<Vec<u16>> = dataset
        .cells
        .values()
        .map(|stats| stats.categories.clone())
        .collect();
    let transaction_count = transactions.iter().filter(|t| !t.is_empty()).count();
    let rules = mine_rules(&transactions, &config.miner)?;
    Ok(MineOutput {
        total_records: dataset.total_records,
        rejected_records: dataset.rejected_records,
        transaction_count,
        rules,
    })
}

/// Runs forecasting and co-occurrence mining together on an aggregated dataset.
pub fn run_bench(
    dataset: &AggregatedDataset,
    config: &EngineConfig,
) -> Result<BenchOutput, EngineError> {
    let forecast = run_forecast(dataset, config)?;
    let mine = run_mine(dataset, config)?;
    Ok(BenchOutput {
        forecast,
        rules: mine.rules,
    })
}

/// Generates deterministic synthetic NYC incident records using `SplitMix64`.
pub fn generate_synthetic_records(rows: usize, seed: u64) -> Vec<IncidentRecord> {
    let mut rng = SplitMix64::new(seed);
    let mut records = Vec::with_capacity(rows);
    for idx in 0..rows {
        let precinct = 1 + rng.next_bounded(30) as u16;
        let hour_offset = rng.next_bounded(168) as i64;
        let sec_offset = rng.next_bounded(3600) as i64;
        let ts_epoch_s = SYNTHETIC_BASE_EPOCH_S + hour_offset * SECONDS_PER_HOUR + sec_offset;
        let lat_e5 = NYC_LAT_MIN_E5 + rng.next_bounded(45_000) as i32;
        let lon_e5 = NYC_LON_MIN_E5 + rng.next_bounded(56_000) as i32;
        let cluster = rng.next_bounded(10);
        let category = if cluster < 3 {
            1 + rng.next_bounded(3) as u16
        } else if cluster < 6 {
            4 + rng.next_bounded(3) as u16
        } else {
            7 + rng.next_bounded(6) as u16
        };
        let night = !(6..20).contains(&(hour_offset % 24));
        let high_score = if night { 0.42 } else { 0.22 } + if category <= 3 { 0.18 } else { 0.0 };
        let priority = if rng.next_f64() < high_score {
            Priority::High
        } else {
            Priority::Low
        };
        records.push(IncidentRecord {
            id: (idx as u64) + 1,
            ts_epoch_s,
            precinct,
            lat_e5,
            lon_e5,
            category,
            priority,
        });
    }
    records
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<(usize, bool)> {
    let mut total = 0usize;
    let mut truncated = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if available.is_empty() {
            return Ok((total, truncated));
        }
        let (consume, found_nl) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (available.len(), false),
        };
        if !truncated {
            let remaining = max_bytes.saturating_sub(buf.len());
            if consume <= remaining {
                buf.extend_from_slice(&available[..consume]);
            } else {
                truncated = true;
                buf.clear();
            }
        }
        total = total.saturating_add(consume);
        reader.consume(consume);
        if found_nl {
            return Ok((total, truncated));
        }
    }
}

fn aggregate_line_chunk(
    lines: &[(usize, String)],
    config: &EngineConfig,
) -> Result<AggregatedDataset, EngineError> {
    let workers = config.threads.min(lines.len()).max(1);
    if workers == 1 || lines.len() < 64 {
        return parse_lines_slice(lines, config.policy);
    }

    let slice_len = lines.len().div_ceil(workers);
    let partials: Vec<Result<AggregatedDataset, EngineError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for slice in lines.chunks(slice_len) {
            let handle = std::thread::Builder::new()
                .spawn_scoped(scope, move || parse_lines_slice(slice, config.policy))
                .map_err(|e| EngineError::Io(format!("failed to spawn worker thread: {e}")))?;
            handles.push(handle);
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            let res = h
                .join()
                .map_err(|_| EngineError::Io("worker thread panicked".into()))?;
            out.push(res);
        }
        Ok::<_, EngineError>(out)
    })?;

    let mut merged = AggregatedDataset::default();
    let mut earliest_reject: Option<(usize, String)> = None;
    for partial in partials {
        match partial {
            Ok(agg) => merged.merge_from(agg),
            Err(EngineError::RejectedRecord { line, reason }) => match &earliest_reject {
                Some((best, _)) if *best <= line => {}
                _ => earliest_reject = Some((line, reason)),
            },
            Err(other) => return Err(other),
        }
    }
    if let Some((line, reason)) = earliest_reject {
        return Err(EngineError::RejectedRecord { line, reason });
    }
    Ok(merged)
}

fn parse_lines_slice(
    lines: &[(usize, String)],
    policy: InvalidRecordPolicy,
) -> Result<AggregatedDataset, EngineError> {
    let mut agg = AggregatedDataset::default();
    for (line_no, line) in lines {
        match parse_incident_ndjson_line(line) {
            Ok(record) => {
                agg.total_records = agg.total_records.saturating_add(1);
                agg.cells
                    .entry(record.grid_cell())
                    .or_default()
                    .add_record(&record);
            }
            Err(err) => match policy {
                InvalidRecordPolicy::SkipAndCount => {
                    agg.rejected_records = agg.rejected_records.saturating_add(1);
                }
                InvalidRecordPolicy::Reject => {
                    return Err(EngineError::RejectedRecord {
                        line: *line_no,
                        reason: err.to_string(),
                    });
                }
            },
        }
    }
    Ok(agg)
}

fn aggregate_record_slice(
    records: &[IncidentRecord],
    offset: usize,
    policy: InvalidRecordPolicy,
) -> Result<AggregatedDataset, EngineError> {
    let mut agg = AggregatedDataset::default();
    for (idx, record) in records.iter().enumerate() {
        match record.validate() {
            Ok(()) => {
                agg.total_records = agg.total_records.saturating_add(1);
                agg.cells
                    .entry(record.grid_cell())
                    .or_default()
                    .add_record(record);
            }
            Err(err) => match policy {
                InvalidRecordPolicy::SkipAndCount => {
                    agg.rejected_records = agg.rejected_records.saturating_add(1);
                }
                InvalidRecordPolicy::Reject => {
                    return Err(EngineError::RejectedRecord {
                        line: offset + idx + 1,
                        reason: err.to_string(),
                    });
                }
            },
        }
    }
    Ok(agg)
}
