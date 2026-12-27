use std::fmt;

/// Minimum allowed latitude in NYC bounding box (degrees * 1e5).
pub const NYC_LAT_MIN_E5: i32 = 4_047_000;
/// Maximum allowed latitude in NYC bounding box (degrees * 1e5).
pub const NYC_LAT_MAX_E5: i32 = 4_092_000;
/// Minimum allowed longitude in NYC bounding box (degrees * 1e5).
pub const NYC_LON_MIN_E5: i32 = -7_426_000;
/// Maximum allowed longitude in NYC bounding box (degrees * 1e5).
pub const NYC_LON_MAX_E5: i32 = -7_370_000;

/// Minimum accepted Unix timestamp (1970-01-01T00:00:00Z).
pub const EPOCH_MIN_S: i64 = 0;
/// Maximum accepted Unix timestamp (2100-01-01T00:00:00Z).
pub const EPOCH_MAX_S: i64 = 4_102_444_800;
/// Seconds per hourly aggregation bucket.
pub const SECONDS_PER_HOUR: i64 = 3_600;

/// Incident priority class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    Low = 0,
    High = 1,
}

impl Priority {
    pub fn as_u8(self) -> u8 {
        match self {
            Priority::Low => 0,
            Priority::High => 1,
        }
    }

    pub fn as_f64(self) -> f64 {
        f64::from(self.as_u8())
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Priority::Low => "low",
            Priority::High => "high",
        }
    }

    pub fn parse_label(label: &str) -> Result<Self, DomainError> {
        if label.eq_ignore_ascii_case("low") {
            Ok(Priority::Low)
        } else if label.eq_ignore_ascii_case("high") {
            Ok(Priority::High)
        } else {
            Err(DomainError::InvalidPriority(label.to_string()))
        }
    }

    pub fn from_code(code: u64) -> Result<Self, DomainError> {
        match code {
            0 => Ok(Priority::Low),
            1 => Ok(Priority::High),
            _ => Err(DomainError::InvalidPriority(code.to_string())),
        }
    }
}

/// Structured incident record without any free-text caller descriptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IncidentRecord {
    pub id: u64,
    pub ts_epoch_s: i64,
    pub precinct: u16,
    pub lat_e5: i32,
    pub lon_e5: i32,
    pub category: u16,
    pub priority: Priority,
}

/// Spatio-temporal aggregation key: (precinct, UTC hour bucket).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GridCell {
    pub precinct: u16,
    pub hour_bucket: i64,
}

/// Model forecast output for a single spatio-temporal grid cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForecastResult {
    pub cell: GridCell,
    pub predicted_volume: f64,
    pub high_priority_prob: f64,
}

/// Domain validation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainError {
    ZeroPrecinct,
    LatitudeOutOfBounds(i32),
    LongitudeOutOfBounds(i32),
    TimestampOutOfBounds(i64),
    InvalidPriority(String),
    NonFiniteValue(&'static str),
    ProbabilityOutOfBounds(String),
    NegativeVolume(String),
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DomainError::ZeroPrecinct => write!(f, "precinct must be non-zero"),
            DomainError::LatitudeOutOfBounds(v) => {
                write!(
                    f,
                    "lat_e5 {v} outside NYC bounds [{NYC_LAT_MIN_E5}, {NYC_LAT_MAX_E5}]"
                )
            }
            DomainError::LongitudeOutOfBounds(v) => {
                write!(
                    f,
                    "lon_e5 {v} outside NYC bounds [{NYC_LON_MIN_E5}, {NYC_LON_MAX_E5}]"
                )
            }
            DomainError::TimestampOutOfBounds(v) => {
                write!(
                    f,
                    "ts_epoch_s {v} outside bounds [{EPOCH_MIN_S}, {EPOCH_MAX_S}]"
                )
            }
            DomainError::InvalidPriority(v) => write!(f, "invalid priority: {v}"),
            DomainError::NonFiniteValue(field) => write!(f, "{field} must be finite"),
            DomainError::ProbabilityOutOfBounds(v) => {
                write!(f, "high_priority_prob {v} outside [0.0, 1.0]")
            }
            DomainError::NegativeVolume(v) => {
                write!(f, "predicted_volume {v} must be non-negative")
            }
        }
    }
}

impl std::error::Error for DomainError {}

impl IncidentRecord {
    /// Validates all domain safety invariants on this record.
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.precinct == 0 {
            return Err(DomainError::ZeroPrecinct);
        }
        if !(EPOCH_MIN_S..=EPOCH_MAX_S).contains(&self.ts_epoch_s) {
            return Err(DomainError::TimestampOutOfBounds(self.ts_epoch_s));
        }
        if !(NYC_LAT_MIN_E5..=NYC_LAT_MAX_E5).contains(&self.lat_e5) {
            return Err(DomainError::LatitudeOutOfBounds(self.lat_e5));
        }
        if !(NYC_LON_MIN_E5..=NYC_LON_MAX_E5).contains(&self.lon_e5) {
            return Err(DomainError::LongitudeOutOfBounds(self.lon_e5));
        }
        Ok(())
    }

    /// Maps the record to its deterministic hourly precinct grid cell.
    pub fn grid_cell(&self) -> GridCell {
        GridCell {
            precinct: self.precinct,
            hour_bucket: self.ts_epoch_s.div_euclid(SECONDS_PER_HOUR),
        }
    }
}

impl ForecastResult {
    /// Validates that forecast outputs are finite, non-negative, and probability-bounded.
    pub fn validate(&self) -> Result<(), DomainError> {
        validate_finite(self.predicted_volume, "predicted_volume")?;
        if self.predicted_volume < 0.0 {
            return Err(DomainError::NegativeVolume(
                self.predicted_volume.to_string(),
            ));
        }
        validate_finite(self.high_priority_prob, "high_priority_prob")?;
        if !(0.0..=1.0).contains(&self.high_priority_prob) {
            return Err(DomainError::ProbabilityOutOfBounds(
                self.high_priority_prob.to_string(),
            ));
        }
        Ok(())
    }
}

/// Ensures a scalar floating-point value is neither NaN nor infinite.
pub fn validate_finite(value: f64, field: &'static str) -> Result<(), DomainError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(DomainError::NonFiniteValue(field))
    }
}

/// Ensures every element of a slice is finite.
pub fn validate_finite_slice(values: &[f64], field: &'static str) -> Result<(), DomainError> {
    for &value in values {
        validate_finite(value, field)?;
    }
    Ok(())
}

/// Deterministic 64-bit SplitMix64 PRNG for repeatable synthetic data and tie-breaking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform value in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns a deterministic value in `0..bound` (returns 0 if `bound == 0`).
    pub fn next_bounded(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        self.next_u64() % bound
    }
}
