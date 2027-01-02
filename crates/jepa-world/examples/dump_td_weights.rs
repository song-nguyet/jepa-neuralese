use jepa_world::envs::{Env, ObservablePendulum};
use jepa_world::models::{collect_transitions, LiftedModel};
use jepa_world::{train_td_head, TdConfig};

fn arr(t: &jepa_core::tensor::Tensor) -> String {
    let mut s = String::from("{");
    for (i, v) in t.data.iter().enumerate() {
        if i > 0 { s.push_str(", "); }
        s.push_str(&format!("{v:.9e}"));
    }
    s.push('}');
    s
}

fn main() {
    let env = ObservablePendulum::new();
    let traj = collect_transitions(&env, 0, 400);
    let lifted = LiftedModel::fit(&traj, 3);
    let cfg = TdConfig { steps: 100, batch: 32, ..TdConfig::default() };
    let tr = train_td_head(&traj, &lifted, &env.goal(), 0, &cfg);
    let h = tr.head.online;
    println!("static const float td_w1[30*64] = {};", arr(&h.l1.w.value()));
    println!("static const float td_b1[64] = {};", arr(&h.l1.b.value()));
    println!("static const float td_w2[64*64] = {};", arr(&h.l2.w.value()));
    println!("static const float td_b2[64] = {};", arr(&h.l2.b.value()));
    println!("static const float td_w3[64] = {};", arr(&h.l3.w.value()));
    println!("static const float td_b3[1] = {};", arr(&h.l3.b.value()));
}