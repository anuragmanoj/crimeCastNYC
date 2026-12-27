use crimecast_core::{
    build_cell_features, cholesky_decompose, cholesky_solve, log1p_exp, log_sum_exp, mine_rules,
    sigmoid, solve_spd, ForecastError, LinalgError, LogisticModel, Matrix, MinerConfig,
    MiningError, RidgeModel, FEATURE_DIM,
};

#[test]
fn cholesky_solves_spd_and_rejects_bad_matrices() {
    let a = Matrix::from_vec(2, 2, vec![4.0, 2.0, 2.0, 3.0]).expect("matrix");
    let b = [1.0, 2.0];
    let lower = cholesky_decompose(&a).expect("cholesky");
    let x = cholesky_solve(&lower, &b).expect("solve");
    assert!((x[0] - (-0.125)).abs() < 1e-12);
    assert!((x[1] - 0.75).abs() < 1e-12);

    let x2 = solve_spd(&a, &b).expect("solve_spd");
    assert!((x[0] - x2[0]).abs() < 1e-12);
    assert!((x[1] - x2[1]).abs() < 1e-12);

    let not_pd = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).expect("indefinite");
    assert_eq!(
        cholesky_decompose(&not_pd),
        Err(LinalgError::NotPositiveDefinite)
    );

    let asym = Matrix::from_vec(2, 2, vec![1.0, 2.0, 0.0, 1.0]).expect("asym");
    assert_eq!(cholesky_decompose(&asym), Err(LinalgError::NotSymmetric));
}

#[test]
fn stable_log_sum_exp_and_sigmoid_avoid_overflow() {
    assert!((sigmoid(1000.0) - 1.0).abs() < 1e-15);
    assert!(sigmoid(-1000.0).abs() < 1e-15);
    assert!((log1p_exp(1000.0) - 1000.0).abs() < 1e-12);
    assert!(log1p_exp(-1000.0).abs() < 1e-12);
    let lse = log_sum_exp(&[1000.0, 1001.0, 1002.0]).expect("lse");
    let expected = 1002.0 + ((-2.0f64).exp() + (-1.0f64).exp() + 1.0).ln();
    assert!((lse - expected).abs() < 1e-12);
}

#[test]
fn ridge_recovers_linear_signal_and_clamps_negative_predictions() {
    let x = Matrix::from_vec(4, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]).expect("x");
    let y = [2.0, 5.0, 8.0, 11.0];
    let model = RidgeModel::fit(&x, &y, 1e-6).expect("fit");
    assert!((model.weights[0] - 2.0).abs() < 1e-4);
    assert!((model.weights[1] - 3.0).abs() < 1e-4);
    assert_eq!(model.predict(&[1.0, -10.0]).expect("clamped"), 0.0);
    assert_eq!(
        RidgeModel::fit(&x, &y, 0.0),
        Err(ForecastError::InvalidLambda)
    );
}

#[test]
fn logistic_fits_separable_data_and_handles_single_class() {
    let x = Matrix::from_vec(4, 2, vec![1.0, -2.0, 1.0, -1.0, 1.0, 1.0, 1.0, 2.0]).expect("x");
    let y = [0u8, 0, 1, 1];
    let model = LogisticModel::fit(&x, &y, 0.5, 50).expect("fit");
    assert!(model.predict_proba(&[1.0, -2.0]).expect("p0") < 0.25);
    assert!(model.predict_proba(&[1.0, 2.0]).expect("p1") > 0.75);

    let all_zero = LogisticModel::fit(&x, &[0, 0, 0, 0], 1.0, 20).expect("zero");
    assert_eq!(all_zero.predict_proba(&[1.0, 5.0]).expect("rate"), 0.0);
    let all_one = LogisticModel::fit(&x, &[1, 1, 1, 1], 1.0, 20).expect("one");
    assert_eq!(all_one.predict_proba(&[1.0, -5.0]).expect("rate"), 1.0);

    let f = build_cell_features(14, 100);
    assert_eq!(f.len(), FEATURE_DIM);
    assert_eq!(f[0], 1.0);
}

#[test]
fn logistic_handles_extreme_class_imbalance_without_cancellation() {
    let x = Matrix::from_vec(2, 1, vec![1.0, 1.0]).expect("x");
    let model =
        LogisticModel::fit_weighted_counts(&x, &[u64::MAX, 0], &[0, 1], 1.0, 50).expect("fit");
    let p = model.predict_proba(&[1.0]).expect("proba");
    assert!(p.is_finite() && p > 0.999_999);
    assert!(model.weights[0].is_finite() && model.weights[0] > 0.0);
}

#[test]
fn bitset_apriori_mines_expected_rules_and_validates_config() {
    let tx = vec![vec![1, 2, 3], vec![1, 2, 3], vec![1, 2], vec![2, 3], vec![]];
    let cfg = MinerConfig {
        min_support: 0.5,
        min_confidence: 0.75,
        max_itemset_len: 3,
    };
    let rules = mine_rules(&tx, &cfg).expect("mine");
    assert!(rules
        .iter()
        .any(|r| r.antecedent == vec![1] && r.consequent == 2 && r.count == 3));
    assert!(rules
        .iter()
        .any(|r| r.antecedent == vec![1, 3] && r.consequent == 2 && r.count == 2));

    let bad = MinerConfig {
        min_support: 0.0,
        min_confidence: 0.5,
        max_itemset_len: 3,
    };
    assert_eq!(mine_rules(&tx, &bad), Err(MiningError::InvalidMinSupport));
}
