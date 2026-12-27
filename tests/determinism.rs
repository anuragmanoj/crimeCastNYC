use std::io::Cursor;

use crimecast_core::{
    aggregate_ndjson, aggregate_records, generate_synthetic_records, run_bench,
    write_incident_ndjson, EngineConfig, EngineError, InvalidRecordPolicy,
};

#[test]
fn ndjson_pipeline_is_bit_exact_across_threads_and_chunk_sizes() {
    let records = generate_synthetic_records(1_200, 99);
    let mut ndjson = String::new();
    for rec in &records {
        write_incident_ndjson(rec, &mut ndjson).expect("serialize");
        ndjson.push('\n');
    }

    let base_cfg = EngineConfig {
        threads: 1,
        chunk_size: 5_000,
        ..EngineConfig::default()
    };
    let base_agg = aggregate_ndjson(Cursor::new(ndjson.as_bytes()), &base_cfg).expect("base agg");
    let base_out = run_bench(&base_agg, &base_cfg).expect("base out");

    for (threads, chunk_size) in [(1, 7), (2, 13), (4, 64), (8, 97)] {
        let cfg = EngineConfig {
            threads,
            chunk_size,
            ..EngineConfig::default()
        };
        let agg = aggregate_ndjson(Cursor::new(ndjson.as_bytes()), &cfg).expect("agg");
        assert_eq!(agg, base_agg);
        let out = run_bench(&agg, &cfg).expect("out");
        assert_eq!(out, base_out);
    }
}

#[test]
fn parallel_reject_reports_earliest_global_line() {
    let records = generate_synthetic_records(300, 13);
    let mut ndjson = String::new();
    let mut line_no = 0usize;
    for (idx, rec) in records.iter().enumerate() {
        if idx == 15 || idx == 180 || idx == 260 {
            line_no += 1;
            ndjson.push_str("{\"bad\":true}\n");
        }
        line_no += 1;
        write_incident_ndjson(rec, &mut ndjson).expect("write");
        ndjson.push('\n');
    }
    assert!(line_no > 300);

    let cfg = EngineConfig {
        threads: 4,
        chunk_size: 500,
        policy: InvalidRecordPolicy::Reject,
        ..EngineConfig::default()
    };
    let err = aggregate_ndjson(Cursor::new(ndjson.as_bytes()), &cfg).expect_err("reject");
    assert!(matches!(err, EngineError::RejectedRecord { line: 16, .. }));

    let cross_chunk_cfg = EngineConfig {
        chunk_size: 10,
        ..cfg
    };
    let cross_err =
        aggregate_ndjson(Cursor::new(ndjson.as_bytes()), &cross_chunk_cfg).expect_err("cross");
    assert!(matches!(
        cross_err,
        EngineError::RejectedRecord { line: 16, .. }
    ));

    let mut bad_records = records;
    bad_records[20].precinct = 0;
    bad_records[200].precinct = 0;
    let rec_err = aggregate_records(&bad_records, &cross_chunk_cfg).expect_err("reject record");
    assert!(matches!(
        rec_err,
        EngineError::RejectedRecord { line: 21, .. }
    ));
}
