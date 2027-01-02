use jepa_world::envs::{Env, ObservablePendulum, TorqueLimitedPendulum};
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
    // v26 terminal 3-head ensemble on TorqueLimitedPendulum seed 0.
    let tenv = TorqueLimitedPendulum::new();
    let ttraj = collect_transitions(&tenv, 0, 400);
    let tlifted = LiftedModel::fit(&ttraj, 3);
    let tgoal = tenv.goal();
    for k in 0..3u64 {
        let tcfg = TdConfig { steps: 200, batch: 32, lr: 0.01, use_rank: true, ..TdConfig::default() };
        let tr = train_td_head(&ttraj, &tlifted, &tgoal, 10000 * k, &tcfg);
        let h = tr.head.online;
        println!("static const float td_e{}_w1[30*64] = {};", k, arr(&h.l1.w.value()));
        println!("static const float td_e{}_b1[64] = {};", k, arr(&h.l1.b.value()));
        println!("static const float td_e{}_w2[64*64] = {};", k, arr(&h.l2.w.value()));
        println!("static const float td_e{}_b2[64] = {};", k, arr(&h.l2.b.value()));
        println!("static const float td_e{}_w3[64] = {};", k, arr(&h.l3.w.value()));
        println!("static const float td_e{}_b3[1] = {};", k, arr(&h.l3.b.value()));
    }
}