use std::io::Cursor;

use crimecast_core::{
    aggregate_ndjson, aggregate_records, generate_synthetic_records, run_bench,
    write_incident_ndjson, EngineConfig, EngineError, InvalidRecordPolicy,
};

#[test]
fn streaming_engine_handles_skip_and_reject_policies() {
    let records = generate_synthetic_records(120, 7);
    let mut payload = String::new();
    for (idx, rec) in records.iter().enumerate() {
        if idx == 10 {
            payload.push_str("{\"id\":999,\"bad\":true}\n");
        }
        write_incident_ndjson(rec, &mut payload).expect("write");
        payload.push('\n');
    }

    let skip_cfg = EngineConfig {
        threads: 4,
        chunk_size: 17,
        policy: InvalidRecordPolicy::SkipAndCount,
        ..EngineConfig::default()
    };
    let agg = aggregate_ndjson(Cursor::new(payload.as_bytes()), &skip_cfg).expect("skip ok");
    assert_eq!(agg.total_records, 120);
    assert_eq!(agg.rejected_records, 1);

    let reject_cfg = EngineConfig {
        policy: InvalidRecordPolicy::Reject,
        ..skip_cfg
    };
    let err = aggregate_ndjson(Cursor::new(payload.as_bytes()), &reject_cfg).expect_err("reject");
    assert!(matches!(err, EngineError::RejectedRecord { line: 11, .. }));
}

#[test]
fn sharded_aggregation_and_pipeline_match_single_thread() {
    let records = generate_synthetic_records(800, 42);
    let single = EngineConfig {
        threads: 1,
        chunk_size: 1000,
        ..EngineConfig::default()
    };
    let multi = EngineConfig {
        threads: 4,
        chunk_size: 73,
        ..EngineConfig::default()
    };

    let agg1 = aggregate_records(&records, &single).expect("single agg");
    let agg4 = aggregate_records(&records, &multi).expect("multi agg");
    assert_eq!(agg1, agg4);

    let out1 = run_bench(&agg1, &single).expect("single bench");
    let out4 = run_bench(&agg4, &multi).expect("multi bench");
    assert_eq!(out1, out4);
}
