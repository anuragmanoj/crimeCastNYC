//! Clean-room spatio-temporal forecasting and co-occurrence mining core.

pub mod domain;
pub mod json;

pub use domain::{
    DomainError, ForecastResult, GridCell, IncidentRecord, Priority, SplitMix64, EPOCH_MAX_S,
    EPOCH_MIN_S, NYC_LAT_MAX_E5, NYC_LAT_MIN_E5, NYC_LON_MAX_E5, NYC_LON_MIN_E5,
};
pub use json::{
    escape_json_string, format_f64, parse_incident_json, parse_incident_ndjson_line, parse_json,
    write_incident_ndjson, JsonError, JsonValue,
};
