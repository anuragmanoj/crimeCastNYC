//! Clean-room spatio-temporal forecasting and co-occurrence mining core.

pub mod domain;

pub use domain::{
    DomainError, ForecastResult, GridCell, IncidentRecord, Priority, SplitMix64, EPOCH_MAX_S,
    EPOCH_MIN_S, NYC_LAT_MAX_E5, NYC_LAT_MIN_E5, NYC_LON_MAX_E5, NYC_LON_MIN_E5,
};
