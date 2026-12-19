//! Minimal dense 2-D f32 tensor. Row-major, shape (rows, cols).

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Tensor { rows, cols, data: vec![0.0; rows * cols] }
    }
    pub fn ones(rows: usize, cols: usize) -> Self {
        Tensor { rows, cols, data: vec![1.0; rows * cols] }
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len(), "tensor size mismatch");
        Tensor { rows, cols, data }
    }
    pub fn from_rows(rows_data: &[&[f32]]) -> Self {
        let r = rows_data.len();
        let c = if r == 0 { 0 } else { rows_data[0].len() };
        let mut d = Vec::with_capacity(r * c);
        for row in rows_data { assert_eq!(row.len(), c); d.extend_from_slice(row); }
        Tensor { rows: r, cols: c, data: d }
    }
    pub fn eye(n: usize) -> Self {
        let mut t = Self::zeros(n, n);
        for i in 0..n { t.data[i * n + i] = 1.0; }
        t
    }
    #[inline] pub fn get(&self, i: usize, j: usize) -> f32 { self.data[i * self.cols + j] }
    #[inline] pub fn set(&mut self, i: usize, j: usize, v: f32) { self.data[i * self.cols + j] = v; }
    pub fn is_finite(&self) -> bool { self.data.iter().all(|v| v.is_finite()) }
    pub fn has_nan(&self) -> bool { self.data.iter().any(|v| v.is_nan()) }

    pub fn transpose(&self) -> Tensor {
        let mut out = Tensor::zeros(self.cols, self.rows);
        for i in 0..self.rows { for j in 0..self.cols { out.data[j * self.rows + i] = self.data[i * self.cols + j]; } }
        out
    }
    pub fn matmul(&self, o: &Tensor) -> Tensor {
        assert_eq!(self.cols, o.rows, "matmul shape {}x{} @ {}x{}", self.rows, self.cols, o.rows, o.cols);
        let (m, k, n) = (self.rows, self.cols, o.cols);
        let mut out = Tensor::zeros(m, n);
        for i in 0..m {
            for kk in 0..k {
                let a = self.data[i * k + kk];
                if a == 0.0 { continue; }
                for j in 0..n { out.data[i * n + j] += a * o.data[kk * n + j]; }
            }
        }
        out
    }
    pub fn add(&self, o: &Tensor) -> Tensor {
        assert_eq!((self.rows, self.cols), (o.rows, o.cols));
        Tensor::from_vec(self.rows, self.cols, self.data.iter().zip(&o.data).map(|(a, b)| a + b).collect())
    }
    pub fn sub(&self, o: &Tensor) -> Tensor {
        assert_eq!((self.rows, self.cols), (o.rows, o.cols));
        Tensor::from_vec(self.rows, self.cols, self.data.iter().zip(&o.data).map(|(a, b)| a - b).collect())
    }
    pub fn add_bias_row(&self, bias: &Tensor) -> Tensor {
        assert_eq!(bias.rows, 1); assert_eq!(bias.cols, self.cols);
        let mut out = self.clone();
        for i in 0..self.rows { for j in 0..self.cols { out.data[i * self.cols + j] += bias.data[j]; } }
        out
    }
    pub fn scale(&self, s: f32) -> Tensor {
        Tensor::from_vec(self.rows, self.cols, self.data.iter().map(|v| v * s).collect())
    }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor::from_vec(self.rows, self.cols, self.data.iter().map(|v| f(*v)).collect())
    }
    pub fn sum(&self) -> f32 { self.data.iter().sum() }
    pub fn sum_sq(&self) -> f32 { self.data.iter().map(|v| v * v).sum() }
    pub fn frobenius(&self) -> f32 { self.sum_sq().sqrt() }
    pub fn mean(&self) -> f32 { if self.data.is_empty() { 0.0 } else { self.sum() / self.data.len() as f32 } }

    pub fn col_means(&self) -> Vec<f32> {
        let mut m = vec![0.0f32; self.cols];
        for i in 0..self.rows { for j in 0..self.cols { m[j] += self.data[i * self.cols + j]; } }
        let n = self.rows.max(1) as f32;
        m.iter().map(|v| v / n).collect()
    }
    pub fn centered(&self) -> Tensor {
        let m = self.col_means();
        let mut out = self.clone();
        for i in 0..self.rows { for j in 0..self.cols { out.data[i * self.cols + j] -= m[j]; } }
        out
    }
    /// Empirical covariance (1/N convention), d x d.
    pub fn covariance(&self) -> Tensor {
        let c = self.centered();
        let g = c.transpose().matmul(&c);
        g.scale(1.0 / (self.rows.max(1) as f32))
    }
    pub fn row(&self, i: usize) -> &[f32] { &self.data[i * self.cols..(i + 1) * self.cols] }

    pub fn approx_eq(&self, o: &Tensor, tol: f32) -> bool {
        self.rows == o.rows && self.cols == o.cols && self.data.iter().zip(&o.data).all(|(a, b)| (a - b).abs() <= tol)
    }
}

pub fn gelu(x: f32) -> f32 {
    // tanh approximation (used identically in autodiff forward/backward)
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let u = c * (x + 0.044715f32 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}
pub fn gelu_grad(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let u = c * (x + 0.044715f32 * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 0.134145f32 * x * x)
}
