//! Minimal reverse-mode automatic differentiation over `Tensor`.
//!
//! A `Var` is an `Rc` handle to a node of a dynamic graph. `backward` runs a
//! topological sort from the root, seeds the root gradient with ones, and
//! accumulates gradients into every reachable node. Leaf values are immutable;
//! the optimizer replaces parameters with new leaves (functional update), which
//! keeps the whole design free of interior mutability except the gradient slot.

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
    LayerNormRow { eps: f32 },
    SoftmaxRow,
    SumAll,
    SumSq,
}

struct NodeData {
    value: Tensor,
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
        Var { node: Rc::new(NodeData { value, grad: RefCell::new(None), parents: vec![], op: Op::Leaf }) }
    }

    pub fn leaf(rng: &mut crate::rng::Pcg32, rows: usize, cols: usize, scale: f32) -> Self {
        let t = Tensor::from_vec(rows, cols, rng.gaussian_vec(rows * cols, scale));
        Var::new(t)
    }

    pub fn value(&self) -> &Tensor { &self.node.value }

    pub fn grad(&self) -> Option<Tensor> { self.node.grad.borrow().clone() }

    pub fn shape(&self) -> (usize, usize) { (self.node.value.rows, self.node.value.cols) }

    fn op(value: Tensor, parents: Vec<Node>, op: Op) -> Var {
        Var { node: Rc::new(NodeData { value, grad: RefCell::new(None), parents, op }) }
    }

    /// Run backprop from this (scalar) node, clearing stale gradients first.
    pub fn backward(&self) {
        let mut order: Vec<Node> = Vec::new();
        let mut seen: Vec<*const NodeData> = Vec::new();
        let mut stack: Vec<(Node, bool)> = vec![(self.node.clone(), false)];
        while let Some((n, expanded)) = stack.pop() {
            let key = Rc::as_ptr(&n);
            if expanded {
                order.push(n);
                continue;
            }
            if seen.contains(&key) { continue; }
            seen.push(key);
            stack.push((n.clone(), true));
            for p in &n.parents { stack.push((p.clone(), false)); }
        }
        for n in &order { *n.grad.borrow_mut() = None; }
        *self.node.grad.borrow_mut() = Some(Tensor::ones(self.node.value.rows, self.node.value.cols));

        for n in order.iter().rev() {
            let d = match n.grad.borrow().clone() { Some(d) => d, None => continue };
            let parents = &n.parents;
            let mut parent_grads: Vec<Tensor> = Vec::with_capacity(parents.len());
            match n.op {
                Op::Leaf => {}
                Op::Add => parent_grads = vec![d.clone(), d.clone()],
                Op::Sub => parent_grads = vec![d.clone(), d.scale(-1.0)],
                Op::MatMul => {
                    let a = &parents[0].value;
                    let b = &parents[1].value;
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
                    let x = &parents[0].value;
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| g * gelu_grad(*v)).collect(),
                    )];
                }
                Op::Relu => {
                    let x = &parents[0].value;
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| if *v > 0.0 { *g } else { 0.0 }).collect(),
                    )];
                }
                Op::Cos => {
                    let x = &parents[0].value;
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| -g * v.sin()).collect(),
                    )];
                }
                Op::Sin => {
                    let x = &parents[0].value;
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols,
                        d.data.iter().zip(&x.data).map(|(g, v)| g * v.cos()).collect(),
                    )];
                }
                Op::LayerNormRow { eps } => {
                    let x = &parents[0].value;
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
                    let y = &n.value;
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
                    let x = &parents[0].value;
                    let s = d.data[0];
                    parent_grads = vec![Tensor::from_vec(x.rows, x.cols, vec![s; x.rows * x.cols])];
                }
                Op::SumSq => {
                    let x = &parents[0].value;
                    let s = d.data[0];
                    parent_grads = vec![Tensor::from_vec(
                        x.rows, x.cols, x.data.iter().map(|v| 2.0 * v * s).collect(),
                    )];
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
    assert_eq!(a.shape(), b.shape(), "add shape mismatch");
    Var::op(a.value().add(b.value()), vec![a.node.clone(), b.node.clone()], Op::Add)
}

pub fn sub(a: &Var, b: &Var) -> Var {
    assert_eq!(a.shape(), b.shape(), "sub shape mismatch");
    Var::op(a.value().sub(b.value()), vec![a.node.clone(), b.node.clone()], Op::Sub)
}

pub fn matmul(a: &Var, b: &Var) -> Var {
    Var::op(a.value().matmul(b.value()), vec![a.node.clone(), b.node.clone()], Op::MatMul)
}

pub fn transpose(a: &Var) -> Var {
    Var::op(a.value().transpose(), vec![a.node.clone()], Op::Transpose)
}

pub fn bias_add(a: &Var, bias: &Var) -> Var {
    Var::op(a.value().add_bias_row(bias.value()), vec![a.node.clone(), bias.node.clone()], Op::BiasAdd)
}

pub fn scale(a: &Var, s: f32) -> Var {
    Var::op(a.value().scale(s), vec![a.node.clone()], Op::Scale(s))
}

pub fn gelu_var(a: &Var) -> Var {
    Var::op(a.value().map(gelu), vec![a.node.clone()], Op::Gelu)
}

pub fn relu(a: &Var) -> Var {
    Var::op(a.value().map(|v| v.max(0.0)), vec![a.node.clone()], Op::Relu)
}

pub fn cos_var(a: &Var) -> Var {
    Var::op(a.value().map(|v| v.cos()), vec![a.node.clone()], Op::Cos)
}

pub fn sin_var(a: &Var) -> Var {
    Var::op(a.value().map(|v| v.sin()), vec![a.node.clone()], Op::Sin)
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
    Var::op(Tensor::from_vec(1, 1, vec![a.value().sum()]), vec![a.node.clone()], Op::SumAll)
}

pub fn sum_sq(a: &Var) -> Var {
    Var::op(Tensor::from_vec(1, 1, vec![a.value().sum_sq()]), vec![a.node.clone()], Op::SumSq)
}

pub fn mse(a: &Var, b: &Var) -> Var {
    let diff = sub(a, b);
    let n = (a.shape().0 * a.shape().1) as f32;
    scale(&sum_sq(&diff), 1.0 / n)
}
