//! Clean-room spatio-temporal forecasting and co-occurrence mining core.

pub mod domain;
pub mod engine;
pub mod forecast;
pub mod json;
pub mod linalg;
pub mod mining;

pub use domain::{
    DomainError, ForecastResult, GridCell, IncidentRecord, Priority, SplitMix64, EPOCH_MAX_S,
    EPOCH_MIN_S, NYC_LAT_MAX_E5, NYC_LAT_MIN_E5, NYC_LON_MAX_E5, NYC_LON_MIN_E5,
};
pub use engine::{
    aggregate_ndjson, aggregate_records, generate_synthetic_records, run_bench, run_forecast,
    run_mine, AggregatedDataset, BenchOutput, CellStats, EngineConfig, EngineError, ForecastOutput,
    InvalidRecordPolicy, MineOutput, MAX_CHUNK_SIZE, MAX_LINE_BYTES, MAX_THREADS,
    SYNTHETIC_BASE_EPOCH_S,
};
pub use forecast::{build_cell_features, ForecastError, LogisticModel, RidgeModel, FEATURE_DIM};
pub use json::{
    escape_json_string, format_f64, parse_incident_json, parse_incident_ndjson_line, parse_json,
    write_incident_ndjson, JsonError, JsonValue,
};
pub use linalg::{
    axpy, cholesky_decompose, cholesky_solve, dot, l2_norm, log1p_exp, log_sum_exp, sigmoid,
    solve_spd, LinalgError, Matrix,
};
pub use mining::{mine_rules, AssociationRule, MinerConfig, MiningError, MAX_ITEMSET_LEN};
