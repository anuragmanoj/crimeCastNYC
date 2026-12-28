use std::f64::consts::TAU;
use std::fmt;

use crate::domain::validate_finite_slice;
use crate::linalg::{dot, l2_norm, log1p_exp, sigmoid, solve_spd, LinalgError, Matrix};

/// Number of deterministic cyclic and precinct features per grid cell.
pub const FEATURE_DIM: usize = 10;

/// Errors raised when fitting or evaluating forecasting models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForecastError {
    EmptyDataset,
    InvalidLambda,
    InvalidMaxIterations,
    InvalidBinaryLabel(u8),
    LengthMismatch,
    NonFiniteInput,
    NumericalInstability,
    LineSearchFailed,
    Linalg(LinalgError),
}

impl fmt::Display for ForecastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ForecastError::EmptyDataset => write!(f, "training dataset is empty"),
            ForecastError::InvalidLambda => write!(f, "lambda must be finite and > 0"),
            ForecastError::InvalidMaxIterations => {
                write!(f, "max_iter must be within 1..=50")
            }
            ForecastError::InvalidBinaryLabel(v) => {
                write!(f, "binary label must be 0 or 1, got {v}")
            }
            ForecastError::LengthMismatch => write!(f, "feature and target lengths do not match"),
            ForecastError::NonFiniteInput => write!(f, "input contains NaN or Inf"),
            ForecastError::NumericalInstability => {
                write!(f, "invalid Newton descent direction")
            }
            ForecastError::LineSearchFailed => {
                write!(f, "backtracking line search failed to decrease objective")
            }
            ForecastError::Linalg(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ForecastError {}

impl From<LinalgError> for ForecastError {
    fn from(value: LinalgError) -> Self {
        ForecastError::Linalg(value)
    }
}

/// Deterministic spatio-temporal feature vector (`d = 10 <= 32`) for a grid cell.
pub fn build_cell_features(precinct: u16, hour_bucket: i64) -> [f64; FEATURE_DIM] {
    let hour = hour_bucket.rem_euclid(24) as f64;
    let dow = hour_bucket.div_euclid(24).rem_euclid(7) as f64;
    let h_angle = TAU * hour / 24.0;
    let h2_angle = 2.0 * h_angle;
    let d_angle = TAU * dow / 7.0;
    let p_norm = f64::from(precinct) / 123.0;
    let p_angle = TAU * p_norm;
    [
        1.0,
        h_angle.sin(),
        h_angle.cos(),
        h2_angle.sin(),
        h2_angle.cos(),
        d_angle.sin(),
        d_angle.cos(),
        p_angle.sin(),
        p_angle.cos(),
        p_norm,
    ]
}

/// L2-regularized linear model solving `(X^T X + lambda * I) w = X^T y`.
#[derive(Debug, Clone, PartialEq)]
pub struct RidgeModel {
    pub weights: Vec<f64>,
    pub lambda: f64,
}

impl RidgeModel {
    pub fn fit(x: &Matrix, y: &[f64], lambda: f64) -> Result<Self, ForecastError> {
        if x.rows() == 0 || x.cols() == 0 {
            return Err(ForecastError::EmptyDataset);
        }
        if y.len() != x.rows() {
            return Err(ForecastError::LengthMismatch);
        }
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(ForecastError::InvalidLambda);
        }
        validate_finite_slice(y, "y").map_err(|_| ForecastError::NonFiniteInput)?;

        let mut gram = x.gram_matrix()?;
        for i in 0..x.cols() {
            gram.add_assign(i, i, lambda)?;
        }
        let rhs = x.transpose_mat_vec(y)?;
        let weights = solve_spd(&gram, &rhs)?;
        Ok(Self { weights, lambda })
    }

    pub fn predict_raw(&self, row: &[f64]) -> Result<f64, ForecastError> {
        validate_finite_slice(row, "row").map_err(|_| ForecastError::NonFiniteInput)?;
        Ok(dot(&self.weights, row)?)
    }

    /// Predicts non-negative incident volume (clamping negative linear estimates to `0.0`).
    pub fn predict(&self, row: &[f64]) -> Result<f64, ForecastError> {
        Ok(self.predict_raw(row)?.max(0.0))
    }
}

/// L2-regularized binary logistic regression trained via Newton-IRLS with backtracking line search.
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticModel {
    pub weights: Vec<f64>,
    pub lambda: f64,
    pub base_rate: Option<f64>,
    pub iterations: usize,
}

impl LogisticModel {
    /// Fits on unweighted binary labels (`0` or `1`).
    pub fn fit(
        x: &Matrix,
        labels: &[u8],
        lambda: f64,
        max_iter: usize,
    ) -> Result<Self, ForecastError> {
        if labels.len() != x.rows() {
            return Err(ForecastError::LengthMismatch);
        }
        let mut pos = Vec::with_capacity(labels.len());
        let mut neg = Vec::with_capacity(labels.len());
        for &label in labels {
            match label {
                0 => {
                    pos.push(0);
                    neg.push(1);
                }
                1 => {
                    pos.push(1);
                    neg.push(0);
                }
                other => return Err(ForecastError::InvalidBinaryLabel(other)),
            }
        }
        Self::fit_weighted_counts(x, &pos, &neg, lambda, max_iter)
    }

    /// Fits on aggregated `(pos_count, neg_count)` rows, mathematically identical to record-level MLE.
    pub fn fit_weighted_counts(
        x: &Matrix,
        pos_counts: &[u64],
        neg_counts: &[u64],
        lambda: f64,
        max_iter: usize,
    ) -> Result<Self, ForecastError> {
        if x.rows() == 0 || x.cols() == 0 {
            return Err(ForecastError::EmptyDataset);
        }
        if pos_counts.len() != x.rows() || neg_counts.len() != x.rows() {
            return Err(ForecastError::LengthMismatch);
        }
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(ForecastError::InvalidLambda);
        }
        if max_iter == 0 || max_iter > 50 {
            return Err(ForecastError::InvalidMaxIterations);
        }

        let total_pos: u128 = pos_counts.iter().map(|&c| u128::from(c)).sum();
        let total_neg: u128 = neg_counts.iter().map(|&c| u128::from(c)).sum();
        if total_pos + total_neg == 0 {
            return Err(ForecastError::EmptyDataset);
        }
        let d = x.cols();
        if total_pos == 0 {
            return Ok(Self {
                weights: vec![0.0; d],
                lambda,
                base_rate: Some(0.0),
                iterations: 0,
            });
        }
        if total_neg == 0 {
            return Ok(Self {
                weights: vec![0.0; d],
                lambda,
                base_rate: Some(1.0),
                iterations: 0,
            });
        }

        let grad_tol = 1e-10_f64.max(1e-13 * ((total_pos + total_neg) as f64));
        let mut weights = vec![0.0; d];
        let mut iterations = 0usize;
        let mut hess_diag_weights = vec![0.0; x.rows()];
        let mut grad_residuals = vec![0.0; x.rows()];
        let mut candidate = vec![0.0; d];

        for iter in 0..max_iter {
            let logits = x.mat_vec(&weights)?;
            let obj = logistic_objective(&logits, pos_counts, neg_counts, &weights, lambda);

            for i in 0..x.rows() {
                let p = sigmoid(logits[i]);
                let q = sigmoid(-logits[i]);
                let pos = pos_counts[i] as f64;
                let neg = neg_counts[i] as f64;
                let total = (u128::from(pos_counts[i]) + u128::from(neg_counts[i])) as f64;
                grad_residuals[i] = neg * p - pos * q;
                hess_diag_weights[i] = total * p * q;
            }

            let mut grad = x.transpose_mat_vec(&grad_residuals)?;
            for (g, &w) in grad.iter_mut().zip(weights.iter()) {
                *g += lambda * w;
            }
            if l2_norm(&grad) <= grad_tol {
                break;
            }

            let mut hess = x.weighted_gram_matrix(&hess_diag_weights)?;
            for i in 0..d {
                hess.add_assign(i, i, lambda)?;
            }
            let step = solve_spd(&hess, &grad)?;
            let directional = dot(&grad, &step)?;
            if !directional.is_finite() || directional <= 0.0 {
                return Err(ForecastError::NumericalInstability);
            }

            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..30 {
                for j in 0..d {
                    candidate[j] = weights[j] - alpha * step[j];
                }
                let cand_logits = x.mat_vec(&candidate)?;
                let cand_obj =
                    logistic_objective(&cand_logits, pos_counts, neg_counts, &candidate, lambda);
                if cand_obj.is_finite() && cand_obj <= obj - 1e-4 * alpha * directional {
                    weights.copy_from_slice(&candidate);
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            iterations = iter + 1;
            if !accepted {
                return Err(ForecastError::LineSearchFailed);
            }
        }

        Ok(Self {
            weights,
            lambda,
            base_rate: None,
            iterations,
        })
    }

    pub fn predict_proba(&self, row: &[f64]) -> Result<f64, ForecastError> {
        validate_finite_slice(row, "row").map_err(|_| ForecastError::NonFiniteInput)?;
        if let Some(rate) = self.base_rate {
            if row.len() != self.weights.len() {
                return Err(ForecastError::Linalg(LinalgError::ShapeMismatch));
            }
            return Ok(rate);
        }
        Ok(sigmoid(dot(&self.weights, row)?).clamp(0.0, 1.0))
    }
}

fn logistic_objective(
    logits: &[f64],
    pos_counts: &[u64],
    neg_counts: &[u64],
    weights: &[f64],
    lambda: f64,
) -> f64 {
    let mut loss = 0.0;
    for i in 0..logits.len() {
        let z = logits[i];
        let pos = pos_counts[i] as f64;
        let neg = neg_counts[i] as f64;
        if pos > 0.0 {
            loss += pos * log1p_exp(-z);
        }
        if neg > 0.0 {
            loss += neg * log1p_exp(z);
        }
    }
    let reg: f64 = weights.iter().map(|w| w * w).sum();
    loss + 0.5 * lambda * reg
}
