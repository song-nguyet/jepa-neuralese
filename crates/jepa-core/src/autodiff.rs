//! Minimal reverse-mode automatic differentiation over `Tensor`.
//!
//! A `Var` is an `Rc` handle to a graph node. Leaf values live behind a
//! `RefCell`, so the optimizer can update a parameter **through every clone**
//! (`set_value`). This is essential: replacing a `Var` in a params vector would
//! leave the layer holding the old value and silently disable learning.

use std::cell::RefCell;
use std::rc::Rc;

use crate::tensor::{gelu, gelu_grad, Tensor};

enum Op {
    Leaf,
    Add,
    Sub,
    MatMul,
    Transpose,
    BiasAdd,
    Scale(f32),
    Gelu,
    Relu,
    Cos,
    Sin,
    Log,
    LayerNormRow { eps: f32 },
    SoftmaxRow,
    SumAll,
    SumSq,
    ExpectileTd { kappa: f32 },
}

struct NodeData {
    value: RefCell<Tensor>,
    grad: RefCell<Option<Tensor>>,
    parents: Vec<Node>,
    op: Op,
}

type Node = Rc<NodeData>;

#[derive(Clone)]
pub struct Var {
    node: Node,
}

impl Var {
    pub fn new(value: Tensor) -> Self {
        Var { node: Rc::new(NodeData { value: RefCell::new(value), grad: RefCell::new(None), parents: vec![], op: Op::Leaf }) }
    }

    pub fn leaf(rng: &mut crate::rng::Pcg32, rows: usize, cols: usize, scale: f32) -> Self {
        Var::new(Tensor::from_vec(rows, cols, rng.gaussian_vec(rows * cols, scale)))
    }

    /// Read the current value (owned clone — safe across all Rc handles).
    pub fn value(&self) -> Tensor { self.node.value.borrow().clone() }

    /// Update a leaf value in place; all clones observe the change.
    pub fn set_value(&self, t: Tensor) {
        assert_eq!((t.rows, t.cols), self.shape(), "set_value shape mismatch");
        *self.node.value.borrow_mut() = t;
    }

    pub fn grad(&self) -> Option<Tensor> { self.node.grad.borrow().clone() }

    pub fn shape(&self) -> (usize, usize) {
        let v = self.node.value.borrow();
        (v.rows, v.cols)
    }

    fn op(value: Tensor, parents: Vec<Node>, op: Op) -> Var {
        Var { node: Rc::new(NodeData { value: RefCell::new(value), grad: RefCell::new(None), parents, op }) }
    }

    /// Run backprop from this (scalar) node, clearing stale gradients first.
    pub fn backward(&self) {
        let mut order: Vec<Node> = Vec::new();
        let mut seen: Vec<*const NodeData> = Vec::new();
        let mut stack: Vec<(Node, bool)> = vec![(self.node.clone(), false)];
        while let Some((n, expanded)) = stack.pop() {
            let key = Rc::as_ptr(&n);
            if expanded { order.push(n); continue; }
            if seen.contains(&key) { continue; }
            seen.push(key);
            stack.push((n.clone(), true));
            for p in &n.parents { stack.push((p.clone(), false)); }
        }
        for n in &order { *n.grad.borrow_mut() = None; }
        let root_shape = { let v = self.node.value.borrow(); (v.rows, v.cols) };
        *self.node.grad.borrow_mut() = Some(Tensor::ones(root_shape.0, root_shape.1));

        for n in order.iter().rev() {
            let d = match n.grad.borrow().clone() { Some(d) => d, None => continue };
            let parents = &n.parents;
            let mut parent_grads: Vec<Tensor> = Vec::with_capacity(parents.len());
            let pval = |i: usize| parents[i].value.borrow().clone();
            match n.op {
                Op::Leaf => {}
                Op::Add => parent_grads = vec![d.clone(), d.clone()],
                Op::Sub => parent_grads = vec![d.clone(), d.scale(-1.0)],
                Op::MatMul => {
                    let a = pval(0);
                    let b = pval(1);
                    parent_grads = vec![d.matmul(&b.transpose()), a.transpose().matmul(&d)];
                }
                Op::Transpose => parent_grads = vec![d.transpose()],
                Op::BiasAdd => {
                    let mut db = Tensor::zeros(1, d.cols);
                    for i in 0..d.rows { for j in 0..d.cols { db.data[j] += d.data[i * d.cols + j]; } }
                    parent_grads = vec![d.clone(), db];
                }
                Op::Scale(s) => parent_grads = vec![d.scale(s)],
                Op::Gelu => {
                    let x = pval(0);
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| g * gelu_grad(*v)).collect(),
                    )];
                }
                Op::Relu => {
                    let x = pval(0);
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| if *v > 0.0 { *g } else { 0.0 }).collect(),
                    )];
                }
                Op::Cos => {
                    let x = pval(0);
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| -g * v.sin()).collect(),
                    )];
                }
                Op::Sin => {
                    let x = pval(0);
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| g * v.cos()).collect(),
                    )];
                }
                Op::Log => {
                    let x = pval(0);
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| g / v.max(1e-12)).collect(),
                    )];
                }
                Op::LayerNormRow { eps } => {
                    let x = pval(0);
                    let mut dx = Tensor::zeros(x.rows, x.cols);
                    for i in 0..x.rows {
                        let row = x.row(i);
                        let drow = d.row(i);
                        let mu = row.iter().sum::<f32>() / x.cols as f32;
                        let var = row.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / x.cols as f32;
                        let inv = 1.0 / (var + eps).sqrt();
                        let y: Vec<f32> = row.iter().map(|v| (v - mu) * inv).collect();
                        let mean_dy = drow.iter().sum::<f32>() / x.cols as f32;
                        let mean_dy_y = drow.iter().zip(&y).map(|(a, b)| a * b).sum::<f32>() / x.cols as f32;
                        for j in 0..x.cols {
                            dx.data[i * x.cols + j] = inv * (drow[j] - mean_dy - y[j] * mean_dy_y);
                        }
                    }
                    parent_grads = vec![dx];
                }
                Op::SoftmaxRow => {
                    let y = n.value.borrow().clone();
                    let mut dx = Tensor::zeros(y.rows, y.cols);
                    for i in 0..y.rows {
                        let yrow = y.row(i);
                        let drow = d.row(i);
                        let dot: f32 = drow.iter().zip(yrow).map(|(a, b)| a * b).sum();
                        for j in 0..y.cols { dx.data[i * y.cols + j] = yrow[j] * (drow[j] - dot); }
                    }
                    parent_grads = vec![dx];
                }
                Op::SumAll => {
                    let x = pval(0);
                    let s = d.data[0];
                    parent_grads = vec![Tensor::from_vec(x.rows, x.cols, vec![s; x.rows * x.cols])];
                }
                Op::SumSq => {
                    let x = pval(0);
                    let s = d.data[0];
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols, x.data.iter().map(|v| 2.0 * v * s).collect(),
                    )];
                }
                Op::ExpectileTd { kappa } => {
                    // loss = mean_i w_i * (target_i - v_i)^2, w_i = 1-k if delta<0 else k
                    let v = pval(0);
                    let y = pval(1);
                    let n = v.data.len().max(1) as f32;
                    let mut dv = Vec::with_capacity(v.data.len());
                    let mut dy = Vec::with_capacity(y.data.len());
                    for (vi, yi) in v.data.iter().zip(&y.data) {
                        let delta = *yi - *vi;
                        let w = if delta < 0.0 { 1.0 - kappa } else { kappa };
                        dv.push(-2.0 * w * delta / n);
                        dy.push(2.0 * w * delta / n);
                    }
                    let dg = d.data[0];
                    parent_grads = vec![
                        Tensor::from_vec(v.rows, v.cols, dv.into_iter().map(|g| g * dg).collect()),
                        Tensor::from_vec(y.rows, y.cols, dy.into_iter().map(|g| g * dg).collect()),
                    ];
                }
            }
            for (p, g) in parents.iter().zip(parent_grads) {
                let mut slot = p.grad.borrow_mut();
                *slot = Some(match slot.take() { Some(prev) => prev.add(&g), None => g });
            }
        }
    }
}

pub fn add(a: &Var, b: &Var) -> Var {
    let (ra, rb) = (a.shape(), b.shape());
    assert_eq!(ra, rb, "add shape mismatch");
    let v = a.value().add(&b.value());
    Var::op(v, vec![a.node.clone(), b.node.clone()], Op::Add)
}

pub fn sub(a: &Var, b: &Var) -> Var {
    let (ra, rb) = (a.shape(), b.shape());
    assert_eq!(ra, rb, "sub shape mismatch");
    let v = a.value().sub(&b.value());
    Var::op(v, vec![a.node.clone(), b.node.clone()], Op::Sub)
}

pub fn matmul(a: &Var, b: &Var) -> Var {
    let v = a.value().matmul(&b.value());
    Var::op(v, vec![a.node.clone(), b.node.clone()], Op::MatMul)
}

pub fn transpose(a: &Var) -> Var {
    let v = a.value().transpose();
    Var::op(v, vec![a.node.clone()], Op::Transpose)
}

pub fn bias_add(a: &Var, bias: &Var) -> Var {
    let v = a.value().add_bias_row(&bias.value());
    Var::op(v, vec![a.node.clone(), bias.node.clone()], Op::BiasAdd)
}

pub fn scale(a: &Var, s: f32) -> Var {
    let v = a.value().scale(s);
    Var::op(v, vec![a.node.clone()], Op::Scale(s))
}

pub fn gelu_var(a: &Var) -> Var {
    let v = a.value().map(gelu);
    Var::op(v, vec![a.node.clone()], Op::Gelu)
}

pub fn relu(a: &Var) -> Var {
    let v = a.value().map(|x| x.max(0.0));
    Var::op(v, vec![a.node.clone()], Op::Relu)
}

pub fn cos_var(a: &Var) -> Var {
    let v = a.value().map(|x| x.cos());
    Var::op(v, vec![a.node.clone()], Op::Cos)
}

pub fn sin_var(a: &Var) -> Var {
    let v = a.value().map(|x| x.sin());
    Var::op(v, vec![a.node.clone()], Op::Sin)
}

pub fn log_var(a: &Var) -> Var {
    let v = a.value().map(|x| x.max(1e-12).ln());
    Var::op(v, vec![a.node.clone()], Op::Log)
}

pub fn layernorm_row(a: &Var, eps: f32) -> Var {
    let x = a.value();
    let mut out = Tensor::zeros(x.rows, x.cols);
    for i in 0..x.rows {
        let row = x.row(i);
        let mu = row.iter().sum::<f32>() / x.cols as f32;
        let var = row.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / x.cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..x.cols { out.data[i * x.cols + j] = (row[j] - mu) * inv; }
    }
    Var::op(out, vec![a.node.clone()], Op::LayerNormRow { eps })
}

pub fn softmax_row(a: &Var) -> Var {
    let x = a.value();
    let mut out = Tensor::zeros(x.rows, x.cols);
    for i in 0..x.rows {
        let row = x.row(i);
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let s: f32 = exps.iter().sum();
        for j in 0..x.cols { out.data[i * x.cols + j] = exps[j] / s; }
    }
    Var::op(out, vec![a.node.clone()], Op::SoftmaxRow)
}

pub fn sum_all(a: &Var) -> Var {
    let v = Tensor::from_vec(1, 1, vec![a.value().sum()]);
    Var::op(v, vec![a.node.clone()], Op::SumAll)
}

pub fn sum_sq(a: &Var) -> Var {
    let v = Tensor::from_vec(1, 1, vec![a.value().sum_sq()]);
    Var::op(v, vec![a.node.clone()], Op::SumSq)
}

pub fn mse(a: &Var, b: &Var) -> Var {
    let diff = sub(a, b);
    let (r, c) = a.shape();
    scale(&sum_sq(&diff), 1.0 / (r * c) as f32)
}

/// Expectile TD loss: mean( |kappa - 1(delta<0)| * delta^2 ) with delta = target - prediction.
pub fn expectile_td(pred: &Var, target: &Var, kappa: f32) -> Var {
    let p = pred.value();
    let y = target.value();
    assert_eq!((p.rows, p.cols), (y.rows, y.cols));
    let n = p.data.len().max(1) as f32;
    let mut loss = 0.0f32;
    for (vi, yi) in p.data.iter().zip(&y.data) {
        let delta = *yi - *vi;
        let w = if delta < 0.0 { 1.0 - kappa } else { kappa };
        loss += w * delta * delta / n;
    }
    Var::op(
        Tensor::from_vec(1, 1, vec![loss]),
        vec![pred.node.clone(), target.node.clone()],
        Op::ExpectileTd { kappa },
    )
}
