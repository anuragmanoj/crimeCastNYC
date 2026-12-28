use crimecast_core::{ForecastError, LogisticModel, Matrix, RidgeModel};

#[test]
fn ridge_handles_collinear_and_zero_columns() {
    // Column 1 duplicates column 0; column 2 is identically zero.
    let x = Matrix::from_vec(
        4,
        3,
        vec![
            1.0, 1.0, 0.0, //
            2.0, 2.0, 0.0, //
            3.0, 3.0, 0.0, //
            4.0, 4.0, 0.0, //
        ],
    )
    .expect("matrix");
    let y = [2.0, 4.0, 6.0, 8.0];
    let model = RidgeModel::fit(&x, &y, 0.1).expect("collinear ridge");
    assert!(model.weights.iter().all(|w| w.is_finite()));
    assert!((model.weights[0] - model.weights[1]).abs() < 1e-12);
    assert!(model.weights[2].abs() < 1e-12);
    let pred = model.predict(&[5.0, 5.0, 0.0]).expect("pred");
    assert!((pred - 10.0).abs() < 0.05);
}

#[test]
fn ridge_clamps_negative_predictions_and_rejects_bad_inputs() {
    let x = Matrix::from_vec(3, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0]).expect("x");
    let y = [1.0, 0.0, 0.0];
    let model = RidgeModel::fit(&x, &y, 1e-3).expect("fit");
    assert_eq!(model.predict(&[1.0, 100.0]).expect("clamped"), 0.0);
    assert!(model.predict_raw(&[1.0, 100.0]).expect("raw") < 0.0);
    assert_eq!(
        RidgeModel::fit(&x, &y, f64::NAN),
        Err(ForecastError::InvalidLambda)
    );
    assert_eq!(
        RidgeModel::fit(&x, &[1.0, 2.0], 1.0),
        Err(ForecastError::LengthMismatch)
    );
}

#[test]
fn logistic_weighted_counts_match_expanded_rows_exactly() {
    let x_compact = Matrix::from_vec(3, 2, vec![1.0, -1.5, 1.0, 0.2, 1.0, 1.8]).expect("x");
    let pos = [1u64, 3, 4];
    let neg = [4u64, 2, 1];
    let weighted = LogisticModel::fit_weighted_counts(&x_compact, &pos, &neg, 0.5, 50).expect("w");

    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for i in 0..3 {
        let r = x_compact.row(i).expect("row");
        let p_n = pos[i] as usize;
        let n_n = neg[i] as usize;
        for _ in 0..p_n {
            rows.extend_from_slice(r);
        }
        labels.resize(labels.len() + p_n, 1u8);
        for _ in 0..n_n {
            rows.extend_from_slice(r);
        }
        labels.resize(labels.len() + n_n, 0u8);
    }
    let x_expanded = Matrix::from_vec(labels.len(), 2, rows).expect("expanded");
    let direct = LogisticModel::fit(&x_expanded, &labels, 0.5, 50).expect("direct");

    assert_eq!(weighted.weights.len(), 2);
    assert_eq!(direct.weights.len(), 2);
    for (wa, wb) in weighted.weights.iter().zip(direct.weights.iter()) {
        assert!((wa - wb).abs() < 1e-11);
    }
}

#[test]
fn logistic_single_class_and_extreme_features_stay_finite() {
    let x = Matrix::from_vec(2, 2, vec![1.0, -500.0, 1.0, 500.0]).expect("x");
    let model = LogisticModel::fit(&x, &[0, 1], 1.0, 50).expect("extreme");
    for z in [-500.0, 0.0, 500.0] {
        let p = model.predict_proba(&[1.0, z]).expect("proba");
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
    }

    let only_neg =
        LogisticModel::fit_weighted_counts(&x, &[0, 0], &[10, 20], 1.0, 20).expect("neg");
    assert_eq!(only_neg.base_rate, Some(0.0));
    assert_eq!(only_neg.predict_proba(&[1.0, 500.0]).expect("p"), 0.0);

    let only_pos = LogisticModel::fit_weighted_counts(&x, &[7, 3], &[0, 0], 1.0, 20).expect("pos");
    assert_eq!(only_pos.base_rate, Some(1.0));
    assert_eq!(only_pos.predict_proba(&[1.0, -500.0]).expect("p"), 1.0);
}
