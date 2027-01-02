"""Optional SJ-9 empirical bridge (CPU-only, never required by offline tests).

Requires local torch/transformers and either SmolLM2-135M-Instruct or another
small open-weight causal LM. Writes 60 deterministic arithmetic/deduction
prompts' mid/late hidden states projected to 32-D PCA into
artifacts/empirical_sj9_trace.json. No numbers are synthesized when weights
are unavailable.
"""
import argparse
import json
from pathlib import Path


def prompts():
    out = []
    for i in range(60):
        kind = "correct" if i < 30 else ("corrupt" if i < 45 else "shuffled")
        a, b = i % 9 + 1, (i * 7) % 9 + 1
        steps = [f"start {a}", f"add {b}", f"double", f"subtract {i % 3}"]
        if kind == "corrupt":
            steps[1] = f"add {b + 1}"
        elif kind == "shuffled":
            steps = [steps[0], steps[2], steps[1], steps[3]]
        text = " | ".join(steps) + f" => ? (case {i})"
        out.append({"prompt": text, "label": kind, "remaining": len(steps)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--out", default="artifacts/empirical_sj9_trace.json")
    ap.add_argument("--layer", type=int, default=-2)
    args = ap.parse_args()
    try:
        import torch
        import numpy as np
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except Exception as exc:
        raise SystemExit(f"Optional empirical dependencies missing: {exc}. "
                         "Install torch/transformers locally; offline Rust tests do not require this.")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    rows, labels, remaining = [], [], []
    with torch.no_grad():
        for p in prompts():
            enc = tok(p["prompt"], return_tensors="pt", truncation=True, max_length=128)
            h = model(**enc, output_hidden_states=True).hidden_states[args.layer][0, -1].cpu().numpy()
            rows.append(h.astype("float32"))
            labels.append(p["label"])
            remaining.append(p["remaining"])
    X = np.stack(rows)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = (Xc @ Vt[:32].T).astype("float32")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": args.model, "layer": args.layer, "z_dim": int(Z.shape[1]),
        "labels": labels, "remaining": remaining,
        "z": Z.tolist(),
    }), encoding="utf-8")
    print(f"wrote {out} ({Z.shape[0]} prompts, {Z.shape[1]}-D train-fit PCA)")


if __name__ == "__main__":
    main()
