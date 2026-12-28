use std::fmt;

use crate::domain::validate_finite_slice;

/// Errors produced by dense linear algebra routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinalgError {
    ShapeMismatch,
    EmptyMatrix,
    NotSquare,
    SizeOverflow,
    IndexOutOfBounds,
    NonFiniteInput,
    NotSymmetric,
    NotPositiveDefinite,
}

impl fmt::Display for LinalgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LinalgError::ShapeMismatch => write!(f, "matrix or vector dimensions do not match"),
            LinalgError::EmptyMatrix => write!(f, "matrix must have non-zero dimensions"),
            LinalgError::NotSquare => write!(f, "matrix must be square"),
            LinalgError::SizeOverflow => write!(f, "matrix dimensions overflow usize"),
            LinalgError::IndexOutOfBounds => write!(f, "matrix index out of bounds"),
            LinalgError::NonFiniteInput => write!(f, "input contains NaN or Inf"),
            LinalgError::NotSymmetric => write!(f, "matrix must be symmetric"),
            LinalgError::NotPositiveDefinite => write!(f, "matrix is not positive definite"),
        }
    }
}

impl std::error::Error for LinalgError {}

/// Row-major dense matrix of finite `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a zero-initialized matrix after checking dimensions for overflow.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, LinalgError> {
        let len = rows.checked_mul(cols).ok_or(LinalgError::SizeOverflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| LinalgError::SizeOverflow)?;
        data.resize(len, 0.0);
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix from row-major storage, verifying length and finiteness.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, LinalgError> {
        let len = rows.checked_mul(cols).ok_or(LinalgError::SizeOverflow)?;
        if data.len() != len {
            return Err(LinalgError::ShapeMismatch);
        }
        validate_finite_slice(&data, "matrix").map_err(|_| LinalgError::NonFiniteInput)?;
        Ok(Self { rows, cols, data })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    fn checked_index(&self, row: usize, col: usize) -> Result<usize, LinalgError> {
        if row >= self.rows || col >= self.cols {
            return Err(LinalgError::IndexOutOfBounds);
        }
        row.checked_mul(self.cols)
            .and_then(|base| base.checked_add(col))
            .ok_or(LinalgError::SizeOverflow)
    }

    pub fn get(&self, row: usize, col: usize) -> Result<f64, LinalgError> {
        let idx = self.checked_index(row, col)?;
        self.data
            .get(idx)
            .copied()
            .ok_or(LinalgError::IndexOutOfBounds)
    }

    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<(), LinalgError> {
        if !value.is_finite() {
            return Err(LinalgError::NonFiniteInput);
        }
        let idx = self.checked_index(row, col)?;
        let slot = self
            .data
            .get_mut(idx)
            .ok_or(LinalgError::IndexOutOfBounds)?;
        *slot = value;
        Ok(())
    }

    pub fn add_assign(&mut self, row: usize, col: usize, delta: f64) -> Result<(), LinalgError> {
        if !delta.is_finite() {
            return Err(LinalgError::NonFiniteInput);
        }
        let idx = self.checked_index(row, col)?;
        let slot = self
            .data
            .get_mut(idx)
            .ok_or(LinalgError::IndexOutOfBounds)?;
        let next = *slot + delta;
        if !next.is_finite() {
            return Err(LinalgError::NonFiniteInput);
        }
        *slot = next;
        Ok(())
    }

    pub fn row(&self, row: usize) -> Result<&[f64], LinalgError> {
        if row >= self.rows {
            return Err(LinalgError::IndexOutOfBounds);
        }
        let start = row
            .checked_mul(self.cols)
            .ok_or(LinalgError::SizeOverflow)?;
        let end = start
            .checked_add(self.cols)
            .ok_or(LinalgError::SizeOverflow)?;
        self.data
            .get(start..end)
            .ok_or(LinalgError::IndexOutOfBounds)
    }

    pub fn transpose(&self) -> Result<Matrix, LinalgError> {
        let mut out = Matrix::zeros(self.cols, self.rows)?;
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c)?)?;
            }
        }
        Ok(out)
    }

    /// Computes `self * rhs`.
    pub fn mat_mul(&self, rhs: &Matrix) -> Result<Matrix, LinalgError> {
        if self.cols != rhs.rows {
            return Err(LinalgError::ShapeMismatch);
        }
        let mut out = Matrix::zeros(self.rows, rhs.cols)?;
        for r in 0..self.rows {
            let a_row = self.row(r)?;
            let out_start = r.checked_mul(rhs.cols).ok_or(LinalgError::SizeOverflow)?;
            let out_end = out_start
                .checked_add(rhs.cols)
                .ok_or(LinalgError::SizeOverflow)?;
            for (k, &a_rk) in a_row.iter().enumerate() {
                let b_row = rhs.row(k)?;
                for (dst, &b_kc) in out.data[out_start..out_end].iter_mut().zip(b_row.iter()) {
                    *dst += a_rk * b_kc;
                }
            }
        }
        validate_finite_slice(&out.data, "mat_mul").map_err(|_| LinalgError::NonFiniteInput)?;
        Ok(out)
    }

    /// Computes `self * vec`.
    pub fn mat_vec(&self, vec: &[f64]) -> Result<Vec<f64>, LinalgError> {
        if self.cols != vec.len() {
            return Err(LinalgError::ShapeMismatch);
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            out.push(dot(self.row(r)?, vec)?);
        }
        Ok(out)
    }

    /// Computes `self^T * vec`.
    pub fn transpose_mat_vec(&self, vec: &[f64]) -> Result<Vec<f64>, LinalgError> {
        if self.rows != vec.len() {
            return Err(LinalgError::ShapeMismatch);
        }
        let mut out = vec![0.0; self.cols];
        for (r, &scalar) in vec.iter().enumerate() {
            axpy(scalar, self.row(r)?, &mut out)?;
        }
        Ok(out)
    }

    /// Computes the symmetric Gram matrix `self^T * self`.
    pub fn gram_matrix(&self) -> Result<Matrix, LinalgError> {
        let d = self.cols;
        let mut out = Matrix::zeros(d, d)?;
        for r in 0..self.rows {
            let row = self.row(r)?;
            for (i, &ri) in row.iter().enumerate() {
                for (j, &rj) in row.iter().enumerate().skip(i) {
                    out.add_assign(i, j, ri * rj)?;
                }
            }
        }
        for i in 0..d {
            for j in (i + 1)..d {
                let val = out.get(i, j)?;
                out.set(j, i, val)?;
            }
        }
        Ok(out)
    }

    /// Computes the weighted symmetric matrix `self^T * diag(weights) * self`.
    pub fn weighted_gram_matrix(&self, weights: &[f64]) -> Result<Matrix, LinalgError> {
        if weights.len() != self.rows {
            return Err(LinalgError::ShapeMismatch);
        }
        validate_finite_slice(weights, "weights").map_err(|_| LinalgError::NonFiniteInput)?;
        let d = self.cols;
        let mut out = Matrix::zeros(d, d)?;
        for (r, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let row = self.row(r)?;
            for (i, &ri) in row.iter().enumerate() {
                let wri = w * ri;
                for (j, &rj) in row.iter().enumerate().skip(i) {
                    out.add_assign(i, j, wri * rj)?;
                }
            }
        }
        for i in 0..d {
            for j in (i + 1)..d {
                let val = out.get(i, j)?;
                out.set(j, i, val)?;
            }
        }
        Ok(out)
    }
}

/// Computes the Euclidean dot product of two equal-length slices.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64, LinalgError> {
    if a.len() != b.len() {
        return Err(LinalgError::ShapeMismatch);
    }
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    if !sum.is_finite() {
        return Err(LinalgError::NonFiniteInput);
    }
    Ok(sum)
}

/// Updates `y[i] += alpha * x[i]`.
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<(), LinalgError> {
    if x.len() != y.len() {
        return Err(LinalgError::ShapeMismatch);
    }
    if !alpha.is_finite() {
        return Err(LinalgError::NonFiniteInput);
    }
    for (dst, &src) in y.iter_mut().zip(x.iter()) {
        let next = *dst + alpha * src;
        if !next.is_finite() {
            return Err(LinalgError::NonFiniteInput);
        }
        *dst = next;
    }
    Ok(())
}

/// Returns the Euclidean L2 norm of `x`.
pub fn l2_norm(x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &v in x {
        sum += v * v;
    }
    sum.sqrt()
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-z))`.
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let e = (-z).exp();
        1.0 / (1.0 + e)
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Overflow-free `log(1 + exp(z))`.
pub fn log1p_exp(z: f64) -> f64 {
    if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

/// Overflow-free `log(sum_i exp(values[i]))`.
pub fn log_sum_exp(values: &[f64]) -> Result<f64, LinalgError> {
    if values.is_empty() {
        return Err(LinalgError::EmptyMatrix);
    }
    validate_finite_slice(values, "values").map_err(|_| LinalgError::NonFiniteInput)?;
    let max_v = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for &v in values {
        sum += (v - max_v).exp();
    }
    Ok(max_v + sum.ln())
}

/// Computes the lower-triangular Cholesky factor `L` such that `L * L^T = a`.
pub fn cholesky_decompose(a: &Matrix) -> Result<Matrix, LinalgError> {
    if a.rows == 0 || a.cols == 0 {
        return Err(LinalgError::EmptyMatrix);
    }
    if a.rows != a.cols {
        return Err(LinalgError::NotSquare);
    }
    validate_finite_slice(&a.data, "matrix").map_err(|_| LinalgError::NonFiniteInput)?;
    let n = a.rows;
    for i in 0..n {
        for j in (i + 1)..n {
            if (a.get(i, j)? - a.get(j, i)?).abs() > 1e-9 {
                return Err(LinalgError::NotSymmetric);
            }
        }
    }
    let mut lower = Matrix::zeros(n, n)?;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a.get(i, j)?;
            for k in 0..j {
                sum -= lower.get(i, k)? * lower.get(j, k)?;
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(LinalgError::NotPositiveDefinite);
                }
                lower.set(i, j, sum.sqrt())?;
            } else {
                lower.set(i, j, sum / lower.get(j, j)?)?;
            }
        }
    }
    Ok(lower)
}

/// Solves `(L * L^T) * x = b` given lower-triangular factor `L`.
pub fn cholesky_solve(lower: &Matrix, b: &[f64]) -> Result<Vec<f64>, LinalgError> {
    if lower.rows != lower.cols || lower.rows != b.len() {
        return Err(LinalgError::ShapeMismatch);
    }
    validate_finite_slice(b, "b").map_err(|_| LinalgError::NonFiniteInput)?;
    let n = lower.rows;
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for (k, &yk) in y.iter().enumerate().take(i) {
            sum -= lower.get(i, k)? * yk;
        }
        let diag = lower.get(i, i)?;
        if diag == 0.0 || !diag.is_finite() {
            return Err(LinalgError::NotPositiveDefinite);
        }
        y[i] = sum / diag;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for (k, &xk) in x.iter().enumerate().skip(i + 1) {
            sum -= lower.get(k, i)? * xk;
        }
        x[i] = sum / lower.get(i, i)?;
    }
    Ok(x)
}

/// Solves symmetric positive-definite system `a * x = b` via Cholesky decomposition.
pub fn solve_spd(a: &Matrix, b: &[f64]) -> Result<Vec<f64>, LinalgError> {
    let lower = cholesky_decompose(a)?;
    cholesky_solve(&lower, b)
}
