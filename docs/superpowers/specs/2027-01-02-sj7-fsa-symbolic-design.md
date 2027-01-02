# SJ-7 FSA Symbolic Reasoning — Design Note

**Verdict:** `not_supported` on the pre-registered OOD gate.

The deterministic 16-bit FSA environment preserves exact verifier semantics. T33 trains matched SIGReg/no-SIGReg action-conditioned JEPA encoders and reports non-collapsed effective rank (5.962) with weak one-step successor retrieval (0.065 vs 0.059; untrained 0.073). T34 evaluates held-out depths 6–9 with exact verifier grading over 50 seeds: FSA-JEPA + TD-energy reaches 0.845 at H=4, H=2 0.540, H=1 0.415; matched AR policy reaches 1.000; random valid policy 0.000. The TD-minus-AR difference is -0.155 (Welch p=5.8e-9), so the required +0.20 advantage fails. SIGReg anti-collapse survives as a diagnostic, but length generalization does not.
