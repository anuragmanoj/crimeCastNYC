use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{self, BufReader, Write};
use std::process;
use std::time::Instant;

use crimecast_core::{
    aggregate_ndjson, aggregate_records, generate_synthetic_records, run_bench, run_forecast,
    run_mine, AggregatedDataset, AssociationRule, EngineConfig, EngineError, ForecastResult,
    InvalidRecordPolicy, JsonValue,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    Ingest,
    Forecast,
    Mine,
    Bench,
}

struct CliArgs {
    command: Command,
    input: Option<String>,
    output: Option<String>,
    rows: Option<usize>,
    seed: u64,
    config: EngineConfig,
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliArgs, String> {
    let mut cmd: Option<Command> = None;
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut rows: Option<usize> = None;
    let mut seed: u64 = 42;
    let mut config = EngineConfig::default();

    let mut iter = args.into_iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--cmd" => {
                let val = next_val(&mut iter, "--cmd")?;
                cmd = Some(match val.as_str() {
                    "ingest" => Command::Ingest,
                    "forecast" => Command::Forecast,
                    "mine" => Command::Mine,
                    "bench" => Command::Bench,
                    other => return Err(format!("unknown --cmd value: {other}")),
                });
            }
            "--input" => input = Some(next_val(&mut iter, "--input")?),
            "--output" => output = Some(next_val(&mut iter, "--output")?),
            "--threads" => {
                config.threads = parse_num(&next_val(&mut iter, "--threads")?, "threads")?
            }
            "--chunk-size" => {
                config.chunk_size = parse_num(&next_val(&mut iter, "--chunk-size")?, "chunk-size")?;
            }
            "--lambda-ridge" => {
                config.lambda_ridge =
                    parse_num(&next_val(&mut iter, "--lambda-ridge")?, "lambda-ridge")?;
            }
            "--lambda-logistic" => {
                config.lambda_logistic = parse_num(
                    &next_val(&mut iter, "--lambda-logistic")?,
                    "lambda-logistic",
                )?;
            }
            "--min-support" => {
                config.miner.min_support =
                    parse_num(&next_val(&mut iter, "--min-support")?, "min-support")?;
            }
            "--min-confidence" => {
                config.miner.min_confidence =
                    parse_num(&next_val(&mut iter, "--min-confidence")?, "min-confidence")?;
            }
            "--max-itemset-len" => {
                config.miner.max_itemset_len = parse_num(
                    &next_val(&mut iter, "--max-itemset-len")?,
                    "max-itemset-len",
                )?;
            }
            "--rows" => rows = Some(parse_num(&next_val(&mut iter, "--rows")?, "rows")?),
            "--seed" => seed = parse_num(&next_val(&mut iter, "--seed")?, "seed")?,
            "--strict" => config.policy = InvalidRecordPolicy::Reject,
            "--help" | "-h" => {
                return Err(usage_text().to_string());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let command = cmd.ok_or_else(|| format!("missing required --cmd\n{}", usage_text()))?;
    config.validate().map_err(|e| e.to_string())?;
    Ok(CliArgs {
        command,
        input,
        output,
        rows,
        seed,
        config,
    })
}

fn next_val<I: Iterator<Item = String>>(iter: &mut I, flag: &str) -> Result<String, String> {
    let val = iter
        .next()
        .ok_or_else(|| format!("missing value for {flag}"))?;
    if val.starts_with("--") || val == "-h" {
        return Err(format!("missing value for {flag} before {val}"));
    }
    Ok(val)
}

fn parse_num<T: std::str::FromStr>(raw: &str, name: &str) -> Result<T, String> {
    raw.parse::<T>()
        .map_err(|_| format!("invalid value for --{name}: {raw}"))
}

fn usage_text() -> &'static str {
    "usage: crimecast --cmd <ingest|forecast|mine|bench> [--input PATH] [--output PATH] [--threads N] [--chunk-size N] [--lambda-ridge F] [--lambda-logistic F] [--min-support F] [--min-confidence F] [--max-itemset-len N] [--rows N] [--seed U64] [--strict]"
}

fn load_dataset(args: &CliArgs) -> Result<AggregatedDataset, EngineError> {
    if let Some(path) = &args.input {
        let file = File::open(path).map_err(|e| EngineError::Io(format!("{path}: {e}")))?;
        return aggregate_ndjson(BufReader::new(file), &args.config);
    }
    if args.command == Command::Bench {
        let rows = args.rows.unwrap_or(1_000);
        let records = generate_synthetic_records(rows, args.seed);
        return aggregate_records(&records, &args.config);
    }
    let stdin = io::stdin();
    aggregate_ndjson(stdin.lock(), &args.config)
}

fn forecasts_to_json(forecasts: &[ForecastResult]) -> JsonValue {
    JsonValue::Array(
        forecasts
            .iter()
            .map(|f| {
                let mut m = BTreeMap::new();
                m.insert(
                    "precinct".into(),
                    JsonValue::UInt(u64::from(f.cell.precinct)),
                );
                m.insert("hour_bucket".into(), JsonValue::Int(f.cell.hour_bucket));
                m.insert(
                    "predicted_volume".into(),
                    JsonValue::Float(f.predicted_volume),
                );
                m.insert(
                    "high_priority_prob".into(),
                    JsonValue::Float(f.high_priority_prob),
                );
                JsonValue::Object(m)
            })
            .collect(),
    )
}

fn rules_to_json(rules: &[AssociationRule]) -> JsonValue {
    JsonValue::Array(
        rules
            .iter()
            .map(|r| {
                let mut m = BTreeMap::new();
                m.insert(
                    "antecedent".into(),
                    JsonValue::Array(
                        r.antecedent
                            .iter()
                            .map(|&v| JsonValue::UInt(u64::from(v)))
                            .collect(),
                    ),
                );
                m.insert(
                    "consequent".into(),
                    JsonValue::UInt(u64::from(r.consequent)),
                );
                m.insert("support".into(), JsonValue::Float(r.support));
                m.insert("confidence".into(), JsonValue::Float(r.confidence));
                m.insert("count".into(), JsonValue::UInt(r.count as u64));
                JsonValue::Object(m)
            })
            .collect(),
    )
}

fn floats_to_json(values: &[f64]) -> JsonValue {
    JsonValue::Array(values.iter().map(|&v| JsonValue::Float(v)).collect())
}

fn run(args: CliArgs) -> Result<String, String> {
    let start = Instant::now();
    let dataset = load_dataset(&args).map_err(|e| e.to_string())?;
    let mut root = BTreeMap::new();

    match args.command {
        Command::Ingest => {
            root.insert("command".into(), JsonValue::Str("ingest".into()));
            root.insert(
                "total_records".into(),
                JsonValue::UInt(dataset.total_records),
            );
            root.insert(
                "rejected_records".into(),
                JsonValue::UInt(dataset.rejected_records),
            );
            root.insert(
                "cell_count".into(),
                JsonValue::UInt(dataset.cells.len() as u64),
            );
            let cells = dataset
                .cells
                .iter()
                .map(|(cell, stats)| {
                    let mut m = BTreeMap::new();
                    m.insert("precinct".into(), JsonValue::UInt(u64::from(cell.precinct)));
                    m.insert("hour_bucket".into(), JsonValue::Int(cell.hour_bucket));
                    m.insert("count".into(), JsonValue::UInt(stats.count));
                    m.insert(
                        "high_priority_count".into(),
                        JsonValue::UInt(stats.high_priority_count),
                    );
                    m.insert(
                        "categories".into(),
                        JsonValue::Array(
                            stats
                                .categories
                                .iter()
                                .map(|&c| JsonValue::UInt(u64::from(c)))
                                .collect(),
                        ),
                    );
                    JsonValue::Object(m)
                })
                .collect();
            root.insert("cells".into(), JsonValue::Array(cells));
        }
        Command::Forecast => {
            let out = run_forecast(&dataset, &args.config).map_err(|e| e.to_string())?;
            root.insert("command".into(), JsonValue::Str("forecast".into()));
            root.insert("total_records".into(), JsonValue::UInt(out.total_records));
            root.insert(
                "rejected_records".into(),
                JsonValue::UInt(out.rejected_records),
            );
            root.insert("cell_count".into(), JsonValue::UInt(out.cell_count as u64));
            root.insert("ridge_weights".into(), floats_to_json(&out.ridge_weights));
            root.insert(
                "logistic_weights".into(),
                floats_to_json(&out.logistic_weights),
            );
            root.insert(
                "logistic_iterations".into(),
                JsonValue::UInt(out.logistic_iterations as u64),
            );
            root.insert("forecasts".into(), forecasts_to_json(&out.forecasts));
        }
        Command::Mine => {
            let out = run_mine(&dataset, &args.config).map_err(|e| e.to_string())?;
            root.insert("command".into(), JsonValue::Str("mine".into()));
            root.insert("total_records".into(), JsonValue::UInt(out.total_records));
            root.insert(
                "rejected_records".into(),
                JsonValue::UInt(out.rejected_records),
            );
            root.insert(
                "transaction_count".into(),
                JsonValue::UInt(out.transaction_count as u64),
            );
            root.insert("rules".into(), rules_to_json(&out.rules));
        }
        Command::Bench => {
            let out = run_bench(&dataset, &args.config).map_err(|e| e.to_string())?;
            root.insert("command".into(), JsonValue::Str("bench".into()));
            root.insert(
                "total_records".into(),
                JsonValue::UInt(out.forecast.total_records),
            );
            root.insert(
                "rejected_records".into(),
                JsonValue::UInt(out.forecast.rejected_records),
            );
            root.insert(
                "cell_count".into(),
                JsonValue::UInt(out.forecast.cell_count as u64),
            );
            root.insert(
                "ridge_weights".into(),
                floats_to_json(&out.forecast.ridge_weights),
            );
            root.insert(
                "logistic_weights".into(),
                floats_to_json(&out.forecast.logistic_weights),
            );
            root.insert(
                "logistic_iterations".into(),
                JsonValue::UInt(out.forecast.logistic_iterations as u64),
            );
            root.insert(
                "forecasts".into(),
                forecasts_to_json(&out.forecast.forecasts),
            );
            root.insert("rules".into(), rules_to_json(&out.rules));
        }
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    root.insert("elapsed_ms".into(), JsonValue::Float(elapsed_ms));
    JsonValue::Object(root)
        .to_json_string()
        .map_err(|e| e.to_string())
}

fn write_output(path: Option<&str>, payload: &str) -> Result<(), String> {
    if let Some(target) = path {
        let mut file = File::create(target).map_err(|e| format!("{target}: {e}"))?;
        file.write_all(payload.as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .map_err(|e| format!("{target}: {e}"))
    } else {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        handle
            .write_all(payload.as_bytes())
            .and_then(|()| handle.write_all(b"\n"))
            .map_err(|e| e.to_string())
    }
}

fn main() {
    let args = match parse_args(env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(2);
        }
    };
    let output_path = args.output.clone();
    match run(args) {
        Ok(json_out) => {
            if let Err(err) = write_output(output_path.as_deref(), &json_out) {
                eprintln!("{err}");
                process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    }
}
