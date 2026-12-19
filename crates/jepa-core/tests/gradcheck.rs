//! Finite-difference gradient checks for every autodiff op.
//! Central difference, eps = 1e-3, f32 tolerance 1e-3 (relative, floored at 1).

use jepa_core::autodiff::*;
use jepa_core::rng::Pcg32;
use jepa_core::tensor::Tensor;

fn rand_tensor(rng: &mut Pcg32, r: usize, c: usize) -> Tensor {
    Tensor::from_vec(r, c, rng.gaussian_vec(r * c, 1.0))
}

fn check(name: &str, f: impl Fn(&[Var]) -> Var, params: &[Tensor], eps: f32, tol: f32) {
    let vars: Vec<Var> = params.iter().cloned().map(Var::new).collect();
    let out = f(&vars);
    assert_eq!((out.shape().0, out.shape().1), (1, 1), "{name}: output must be scalar");
    out.backward();
    let analytic: Vec<Tensor> = vars.iter().map(|v| v.grad().expect("missing grad")).collect();
    for (i, p) in params.iter().enumerate() {
        for idx in 0..p.data.len() {
            let eval = |delta: f32| -> f32 {
                let mut q: Vec<Tensor> = params.to_vec();
                q[i].data[idx] += delta;
                let vv: Vec<Var> = q.iter().cloned().map(Var::new).collect();
                f(&vv).value().data[0]
            };
            let numeric = (eval(eps) - eval(-eps)) / (2.0 * eps);
            let a = analytic[i].data[idx];
            let denom = numeric.abs().max(1.0);
            assert!(
                (a - numeric).abs() / denom < tol,
                "{name}: param {i} idx {idx}: analytic {a} vs numeric {numeric}"
            );
        }
    }
}

#[test]
fn gradcheck_every_op() {
    let mut rng = Pcg32::new(1234);
    // eps=1e-2 keeps f32 central-difference noise ~ loss*1e-7/eps below tol.
    let eps = 1e-2;
    let tol = 2e-3;

    // matmul
    let (a, b) = (rand_tensor(&mut rng, 3, 4), rand_tensor(&mut rng, 4, 2));
    check("matmul", |p| sum_all(&matmul(&p[0], &p[1])), &[a, b], eps, tol);

    // add / sub
    let (a, b) = (rand_tensor(&mut rng, 2, 3), rand_tensor(&mut rng, 2, 3));
    check("add", |p| sum_all(&add(&p[0], &p[1])), &[a.clone(), b.clone()], eps, tol);
    check("sub", |p| sum_all(&sub(&p[0], &p[1])), &[a, b], eps, tol);

    // bias_add
    let (a, bias) = (rand_tensor(&mut rng, 4, 3), rand_tensor(&mut rng, 1, 3));
    check("bias_add", |p| sum_sq(&bias_add(&p[0], &p[1])), &[a, bias], eps, tol);

    // scale
    let a = rand_tensor(&mut rng, 3, 3);
    check("scale", |p| sum_sq(&scale(&p[0], -0.7)), &[a], eps, tol);

    // gelu
    let a = rand_tensor(&mut rng, 4, 5);
    check("gelu", |p| sum_all(&gelu_var(&p[0])), &[a], eps, tol);

    // relu (avoid values near 0)
    let a = Tensor::from_vec(2, 3, vec![0.5, -0.8, 1.2, -1.5, 0.3, 2.0]);
    check("relu", |p| sum_sq(&relu(&p[0])), &[a], eps, tol);

    // layernorm
    let a = rand_tensor(&mut rng, 3, 6);
    check("layernorm", |p| sum_sq(&layernorm_row(&p[0], 1e-5)), &[a], eps, tol);

    // softmax
    let a = rand_tensor(&mut rng, 2, 5);
    check("softmax", |p| sum_sq(&softmax_row(&p[0])), &[a], eps, tol);

    // mse
    let (a, b) = (rand_tensor(&mut rng, 3, 4), rand_tensor(&mut rng, 3, 4));
    check("mse", |p| mse(&p[0], &p[1]), &[a, b], eps, tol);
}

#[test]
fn backward_accumulates_for_shared_input() {
    // y = sum(x + x) => dy/dx = 2 everywhere
    let x = Var::new(Tensor::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
    let y = sum_all(&add(&x, &x));
    y.backward();
    let g = x.grad().unwrap();
    assert!(g.approx_eq(&Tensor::from_vec(2, 2, vec![2.0; 4]), 1e-6), "got {:?}", g);
}

#[test]
fn stale_gradients_are_cleared_between_backward_calls() {
    let x = Var::new(Tensor::from_vec(1, 1, vec![3.0]));
    let y = sum_sq(&x);
    y.backward();
    assert_eq!(x.grad().unwrap().data[0], 6.0);
    y.backward(); // must not double to 12
    assert_eq!(x.grad().unwrap().data[0], 6.0);
}
