use std::io::{self, BufRead, Cursor, Read};

use crimecast_core::{
    aggregate_ndjson, axpy, cholesky_decompose, cholesky_solve, dot, generate_synthetic_records,
    mine_rules, parse_incident_ndjson_line, parse_json, write_incident_ndjson, DomainError,
    EngineConfig, EngineError, ForecastError, IncidentRecord, InvalidRecordPolicy, JsonError,
    JsonValue, LinalgError, LogisticModel, Matrix, MinerConfig, MiningError, Priority, RidgeModel,
    EPOCH_MAX_S, EPOCH_MIN_S, MAX_CHUNK_SIZE, MAX_ITEMSET_LEN, MAX_LINE_BYTES, MAX_THREADS,
    NYC_LAT_MAX_E5, NYC_LAT_MIN_E5, NYC_LON_MAX_E5, NYC_LON_MIN_E5,
};

#[test]
fn matrix_bounds_overflow_and_non_finite_injection_return_errors() {
    assert_eq!(Matrix::zeros(usize::MAX, 2), Err(LinalgError::SizeOverflow));
    assert_eq!(
        Matrix::zeros(1 << 30, 1 << 30),
        Err(LinalgError::SizeOverflow)
    );

    let mut m = Matrix::zeros(2, 2).expect("2x2");
    assert_eq!(m.get(2, 0), Err(LinalgError::IndexOutOfBounds));
    assert_eq!(m.get(0, 2), Err(LinalgError::IndexOutOfBounds));
    assert_eq!(m.get(usize::MAX, 0), Err(LinalgError::IndexOutOfBounds));
    assert_eq!(m.row(2), Err(LinalgError::IndexOutOfBounds));
    assert_eq!(m.row(usize::MAX), Err(LinalgError::IndexOutOfBounds));

    assert_eq!(m.set(0, 0, f64::NAN), Err(LinalgError::NonFiniteInput));
    assert_eq!(m.set(0, 0, f64::INFINITY), Err(LinalgError::NonFiniteInput));
    assert_eq!(
        m.set(0, 0, f64::NEG_INFINITY),
        Err(LinalgError::NonFiniteInput)
    );
    assert_eq!(
        m.set(usize::MAX, 0, 1.0),
        Err(LinalgError::IndexOutOfBounds)
    );

    m.set(0, 0, f64::MAX).expect("finite max");
    assert_eq!(
        m.add_assign(0, 0, f64::MAX),
        Err(LinalgError::NonFiniteInput)
    );
    assert_eq!(m.get(0, 0), Ok(f64::MAX));
    assert_eq!(
        m.add_assign(0, 0, f64::NAN),
        Err(LinalgError::NonFiniteInput)
    );
    assert_eq!(m.add_assign(2, 0, 1.0), Err(LinalgError::IndexOutOfBounds));

    assert_eq!(dot(&[f64::MAX], &[2.0]), Err(LinalgError::NonFiniteInput));
    let mut y = [f64::MAX];
    assert_eq!(
        axpy(2.0, &[f64::MAX], &mut y),
        Err(LinalgError::NonFiniteInput)
    );
    assert_eq!(
        axpy(f64::NAN, &[1.0], &mut y),
        Err(LinalgError::NonFiniteInput)
    );

    let spd = Matrix::from_vec(2, 2, vec![4.0, 2.0, 2.0, 3.0]).expect("spd");
    let lower = cholesky_decompose(&spd).expect("chol");
    assert_eq!(
        cholesky_solve(&lower, &[1.0, f64::NAN]),
        Err(LinalgError::NonFiniteInput)
    );
    assert_eq!(
        spd.weighted_gram_matrix(&[1.0, f64::INFINITY]),
        Err(LinalgError::NonFiniteInput)
    );
    let huge = Matrix::from_vec(1, 1, vec![1e200]).expect("huge");
    assert_eq!(huge.mat_mul(&huge), Err(LinalgError::NonFiniteInput));
}

#[test]
fn ndjson_nesting_dos_and_config_bounds_are_enforced() {
    let deep_arr = format!("{}{}", "[".repeat(65), "]".repeat(65));
    assert_eq!(parse_json(&deep_arr), Err(JsonError::MaxDepthExceeded));

    let deep_obj = format!(
        "{}{}",
        "{\"a\":".repeat(65),
        "1".to_string() + &"}".repeat(65)
    );
    assert_eq!(parse_json(&deep_obj), Err(JsonError::MaxDepthExceeded));

    let bad_chunk = EngineConfig {
        chunk_size: MAX_CHUNK_SIZE + 1,
        ..EngineConfig::default()
    };
    assert!(matches!(
        bad_chunk.validate(),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_threads = EngineConfig {
        threads: MAX_THREADS + 1,
        ..EngineConfig::default()
    };
    assert!(matches!(
        bad_threads.validate(),
        Err(EngineError::InvalidConfig(_))
    ));

    let exact_limit = 1u64 << 53;
    assert_eq!(
        JsonValue::UInt(exact_limit).as_f64_exact(),
        Some(exact_limit as f64)
    );
    assert_eq!(JsonValue::UInt(exact_limit + 1).as_f64_exact(), None);
    assert_eq!(
        JsonValue::Int(-(exact_limit as i64)).as_f64_exact(),
        Some(-(exact_limit as f64))
    );
    assert_eq!(
        JsonValue::Int(-(exact_limit as i64) - 1).as_f64_exact(),
        None
    );
}

#[test]
fn oversized_ndjson_line_respects_policy_without_unbounded_growth() {
    let rec = generate_synthetic_records(1, 99)[0];
    let mut valid_line = String::new();
    write_incident_ndjson(&rec, &mut valid_line).expect("write");

    let mut stream = Vec::with_capacity(MAX_LINE_BYTES + valid_line.len() + 64);
    stream.extend_from_slice(&vec![b' '; MAX_LINE_BYTES + 32]);
    stream.push(b'\n');
    stream.extend_from_slice(valid_line.as_bytes());
    stream.push(b'\n');

    let skip_cfg = EngineConfig {
        threads: 1,
        policy: InvalidRecordPolicy::SkipAndCount,
        ..EngineConfig::default()
    };
    let agg = aggregate_ndjson(Cursor::new(&stream), &skip_cfg).expect("skip oversized");
    assert_eq!(agg.total_records, 1);
    assert_eq!(agg.rejected_records, 1);

    let reject_cfg = EngineConfig {
        policy: InvalidRecordPolicy::Reject,
        ..skip_cfg
    };
    assert!(matches!(
        aggregate_ndjson(Cursor::new(&stream), &reject_cfg),
        Err(EngineError::RejectedRecord { line: 1, .. })
    ));
}

#[test]
fn domain_solver_and_miner_boundary_fuzzing_never_panics() {
    let x = Matrix::from_vec(2, 2, vec![1.0, 0.0, 1.0, 1.0]).expect("x");
    let y = [1.0, 2.0];
    for bad_lambda in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            RidgeModel::fit(&x, &y, bad_lambda),
            Err(ForecastError::InvalidLambda)
        );
        assert_eq!(
            LogisticModel::fit(&x, &[0, 1], bad_lambda, 10),
            Err(ForecastError::InvalidLambda)
        );
    }

    for bad_iter in [0, 51, usize::MAX] {
        assert_eq!(
            LogisticModel::fit(&x, &[0, 1], 1.0, bad_iter),
            Err(ForecastError::InvalidMaxIterations)
        );
        let cfg = EngineConfig {
            max_logistic_iter: bad_iter,
            ..EngineConfig::default()
        };
        assert!(matches!(cfg.validate(), Err(EngineError::InvalidConfig(_))));
    }

    let bad_miner = MinerConfig {
        min_support: 0.1,
        min_confidence: 0.5,
        max_itemset_len: MAX_ITEMSET_LEN + 1,
    };
    assert_eq!(
        mine_rules(&[], &bad_miner),
        Err(MiningError::InvalidMaxItemsetLen)
    );

    let invalid_records = [
        IncidentRecord {
            id: 1,
            ts_epoch_s: EPOCH_MIN_S,
            precinct: 0,
            lat_e5: NYC_LAT_MIN_E5,
            lon_e5: NYC_LON_MIN_E5,
            category: 1,
            priority: Priority::Low,
        },
        IncidentRecord {
            id: 2,
            ts_epoch_s: EPOCH_MIN_S - 1,
            precinct: 1,
            lat_e5: NYC_LAT_MIN_E5,
            lon_e5: NYC_LON_MIN_E5,
            category: 1,
            priority: Priority::Low,
        },
        IncidentRecord {
            id: 3,
            ts_epoch_s: EPOCH_MAX_S + 1,
            precinct: 1,
            lat_e5: NYC_LAT_MIN_E5,
            lon_e5: NYC_LON_MIN_E5,
            category: 1,
            priority: Priority::Low,
        },
        IncidentRecord {
            id: 4,
            ts_epoch_s: EPOCH_MIN_S,
            precinct: 1,
            lat_e5: NYC_LAT_MAX_E5 + 1,
            lon_e5: NYC_LON_MIN_E5,
            category: 1,
            priority: Priority::High,
        },
        IncidentRecord {
            id: 5,
            ts_epoch_s: EPOCH_MIN_S,
            precinct: 1,
            lat_e5: NYC_LAT_MIN_E5,
            lon_e5: NYC_LON_MAX_E5 + 1,
            category: 1,
            priority: Priority::High,
        },
    ];
    for rec in invalid_records {
        assert!(matches!(
            rec.validate(),
            Err(DomainError::ZeroPrecinct
                | DomainError::TimestampOutOfBounds(_)
                | DomainError::LatitudeOutOfBounds(_)
                | DomainError::LongitudeOutOfBounds(_))
        ));
    }

    let hostile_lines = [
        "",
        "null",
        "[]",
        "{",
        "{\"id\":-1}",
        "{\"id\":1e999}",
        "\"\\uD800\"",
        "\"\\uDC00\"",
        "\"unterminated",
        "\x00\x01\x02",
        "{\"id\":1,\"ts_epoch_s\":0,\"precinct\":0,\"lat_e5\":4075000,\"lon_e5\":-7399000,\"category\":1,\"priority\":\"urgent\"}",
    ];
    for line in hostile_lines {
        assert!(parse_incident_ndjson_line(line).is_err());
    }
}

struct InterruptedBufReader {
    data: Vec<u8>,
    pos: usize,
    interrupted_once: bool,
}

impl Read for InterruptedBufReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let slice = self.fill_buf()?;
        let n = slice.len().min(buf.len());
        buf[..n].copy_from_slice(&slice[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for InterruptedBufReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.data.len() {
            return Ok(&[]);
        }
        if self.pos > 0 && !self.interrupted_once {
            self.interrupted_once = true;
            return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
        }
        let end = (self.pos + 16).min(self.data.len());
        Ok(&self.data[self.pos..end])
    }

    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.data.len());
    }
}

#[test]
fn bounded_line_reader_retries_on_interrupted_mid_line() {
    let rec = generate_synthetic_records(1, 7)[0];
    let mut line = String::new();
    write_incident_ndjson(&rec, &mut line).expect("write");
    line.push('\n');

    let reader = InterruptedBufReader {
        data: line.into_bytes(),
        pos: 0,
        interrupted_once: false,
    };
    let cfg = EngineConfig {
        threads: 1,
        policy: InvalidRecordPolicy::Reject,
        ..EngineConfig::default()
    };
    let agg = aggregate_ndjson(reader, &cfg).expect("retry interrupted");
    assert_eq!(agg.total_records, 1);
    assert_eq!(agg.rejected_records, 0);
}
