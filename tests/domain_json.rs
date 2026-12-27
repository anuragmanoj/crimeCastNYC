use crimecast_core::{
    domain::{validate_finite, validate_finite_slice},
    escape_json_string, format_f64, parse_incident_ndjson_line, parse_json, write_incident_ndjson,
    DomainError, ForecastResult, GridCell, IncidentRecord, JsonError, JsonValue, Priority,
    SplitMix64, EPOCH_MAX_S, NYC_LAT_MAX_E5, NYC_LAT_MIN_E5, NYC_LON_MAX_E5, NYC_LON_MIN_E5,
};

fn valid_record() -> IncidentRecord {
    IncidentRecord {
        id: 42,
        ts_epoch_s: 1_704_067_200,
        precinct: 14,
        lat_e5: 4_075_000,
        lon_e5: -7_399_000,
        category: 3,
        priority: Priority::High,
    }
}

#[test]
fn valid_record_and_grid_cell() {
    let rec = valid_record();
    assert!(rec.validate().is_ok());
    assert_eq!(
        rec.grid_cell(),
        GridCell {
            precinct: 14,
            hour_bucket: 1_704_067_200 / 3_600
        }
    );
}

#[test]
fn rejects_zero_precinct_and_out_of_bounds_coords() {
    let mut r = valid_record();
    r.precinct = 0;
    assert_eq!(r.validate(), Err(DomainError::ZeroPrecinct));

    r = valid_record();
    r.lat_e5 = NYC_LAT_MIN_E5 - 1;
    assert_eq!(
        r.validate(),
        Err(DomainError::LatitudeOutOfBounds(NYC_LAT_MIN_E5 - 1))
    );

    r = valid_record();
    r.lat_e5 = NYC_LAT_MAX_E5 + 1;
    assert_eq!(
        r.validate(),
        Err(DomainError::LatitudeOutOfBounds(NYC_LAT_MAX_E5 + 1))
    );

    r = valid_record();
    r.lon_e5 = NYC_LON_MIN_E5 - 1;
    assert_eq!(
        r.validate(),
        Err(DomainError::LongitudeOutOfBounds(NYC_LON_MIN_E5 - 1))
    );

    r = valid_record();
    r.lon_e5 = NYC_LON_MAX_E5 + 1;
    assert_eq!(
        r.validate(),
        Err(DomainError::LongitudeOutOfBounds(NYC_LON_MAX_E5 + 1))
    );
}

#[test]
fn rejects_timestamp_bounds_and_non_finite_values() {
    let mut r = valid_record();
    r.ts_epoch_s = -1;
    assert_eq!(r.validate(), Err(DomainError::TimestampOutOfBounds(-1)));

    r.ts_epoch_s = EPOCH_MAX_S + 1;
    assert_eq!(
        r.validate(),
        Err(DomainError::TimestampOutOfBounds(EPOCH_MAX_S + 1))
    );

    assert_eq!(
        validate_finite(f64::NAN, "x"),
        Err(DomainError::NonFiniteValue("x"))
    );
    assert_eq!(
        validate_finite(f64::INFINITY, "y"),
        Err(DomainError::NonFiniteValue("y"))
    );
    assert_eq!(
        validate_finite_slice(&[1.0, f64::NEG_INFINITY], "arr"),
        Err(DomainError::NonFiniteValue("arr"))
    );

    let bad_forecast = ForecastResult {
        cell: valid_record().grid_cell(),
        predicted_volume: f64::NAN,
        high_priority_prob: 0.5,
    };
    assert_eq!(
        bad_forecast.validate(),
        Err(DomainError::NonFiniteValue("predicted_volume"))
    );

    let cell = valid_record().grid_cell();
    assert!(ForecastResult {
        cell,
        predicted_volume: 0.0,
        high_priority_prob: 0.0,
    }
    .validate()
    .is_ok());
    assert!(ForecastResult {
        cell,
        predicted_volume: 3.5,
        high_priority_prob: 1.0,
    }
    .validate()
    .is_ok());
    assert!(matches!(
        ForecastResult {
            cell,
            predicted_volume: 1.0,
            high_priority_prob: -0.01,
        }
        .validate(),
        Err(DomainError::ProbabilityOutOfBounds(_))
    ));
    assert!(matches!(
        ForecastResult {
            cell,
            predicted_volume: 1.0,
            high_priority_prob: 1.01,
        }
        .validate(),
        Err(DomainError::ProbabilityOutOfBounds(_))
    ));
    assert!(matches!(
        ForecastResult {
            cell,
            predicted_volume: -0.5,
            high_priority_prob: 0.5,
        }
        .validate(),
        Err(DomainError::NegativeVolume(_))
    ));
}

#[test]
fn splitmix64_is_deterministic() {
    let mut a = SplitMix64::new(12345);
    let mut b = SplitMix64::new(12345);
    for _ in 0..16 {
        assert_eq!(a.next_u64(), b.next_u64());
        let f = a.next_f64();
        assert!((0.0..1.0).contains(&f));
        assert_eq!(f, b.next_f64());
    }
    assert_eq!(a.next_bounded(0), 0);
}

#[test]
fn ndjson_roundtrip_preserves_large_u64_id_and_ignores_extra_text() {
    let mut rec = valid_record();
    rec.id = u64::MAX - 5;
    let mut line = String::new();
    write_incident_ndjson(&rec, &mut line).expect("serialize");
    assert_eq!(parse_incident_ndjson_line(&line).expect("parse"), rec);

    let with_extra = "{\"id\":1,\"ts_epoch_s\":1704067200,\"precinct\":1,\"lat_e5\":4075000,\"lon_e5\":-7399000,\"category\":2,\"priority\":0,\"caller_notes\":\"redacted\"}";
    let parsed = parse_incident_ndjson_line(with_extra).expect("ignore extra fields");
    assert_eq!(parsed.priority, Priority::Low);
    assert_eq!(parsed.category, 2);
}

#[test]
fn json_parser_rejects_empty_trailing_overflow_and_bad_escapes() {
    assert_eq!(parse_json(""), Err(JsonError::UnexpectedEof));
    assert_eq!(parse_json("   "), Err(JsonError::UnexpectedEof));
    assert_eq!(parse_json("1 2"), Err(JsonError::TrailingCharacters));
    assert!(matches!(parse_json("01"), Err(JsonError::InvalidNumber(_))));
    assert!(matches!(
        parse_json("1e999"),
        Err(JsonError::InvalidNumber(_))
    ));
    assert!(matches!(
        parse_json("\"\\q\""),
        Err(JsonError::InvalidEscape(_))
    ));
    assert_eq!(format_f64(f64::NAN), Err(JsonError::NonFiniteNumber));
    assert_eq!(format_f64(-0.0).expect("zero"), "0");

    let mut deep = "[".repeat(70);
    deep.push_str(&"]".repeat(70));
    assert_eq!(parse_json(&deep), Err(JsonError::MaxDepthExceeded));
}

#[test]
fn json_unicode_surrogate_and_escape_roundtrip() {
    let val = parse_json("{\"msg\":\"hi\\n\\uD83D\\uDE00\"}").expect("surrogate pair");
    assert_eq!(val.get("msg").and_then(JsonValue::as_str), Some("hi\n😀"));
    let mut escaped = String::new();
    escape_json_string("a\"b\\c\n", &mut escaped);
    assert_eq!(escaped, "\"a\\\"b\\\\c\\n\"");
}
