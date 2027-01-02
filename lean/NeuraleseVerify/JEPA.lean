import NeuraleseVerify.Basic

/-!
# JEPA-Neuralese — spectral canonical-correlation bounds and collapse spectrum

Formal cores of `spectral.rs` (SJ-1/SJ-2):
* Cauchy–Schwarz for finite-dimensional covariance data, hence every canonical
  correlation of a two-sided whitened predictor lies in `[0, 1]`;
* the collapse case: if the cross-covariance is zero (predictor independent of
  the input, e.g. a collapsed encoder), the canonical spectrum is identically
  zero;
* the linear-predictor residual variance is non-negative whenever the
  covariance matrix is positive semidefinite;
* scalar least squares without an intercept on `Fin n → Rat`: exact excess
  loss, optimal coefficient, and uniqueness for a nonzero predictor;
* positive scalar ridge regularization: exact excess loss and a unique
  optimal coefficient, including a zero predictor.
-/

namespace Neuralese.JEPA

/-- Two-sample Cauchy–Schwarz inequality over `Rat` (zero-mean data). -/
theorem cauchy_schwarz_2 (a0 a1 b0 b1 : Rat) :
    (a0*b0 + a1*b1)^2 ≤ (a0^2 + a1^2) * (b0^2 + b1^2) := by
  have h : (a0^2 + a1^2) * (b0^2 + b1^2) - (a0*b0 + a1*b1)^2 =
      (a0*b1 - a1*b0)^2 := by grind
  have hsq : 0 ≤ (a0*b1 - a1*b0)^2 := rat_sq_nonneg _
  have hnonneg : 0 ≤ (a0^2 + a1^2) * (b0^2 + b1^2) - (a0*b0 + a1*b1)^2 := by
    rw [h]; exact hsq
  exact rat_le_of_sub_nonneg hnonneg

/-- Squared canonical correlation `ρ² = cov² / (varX · varY)`. -/
def corrSq (cov varX varY : Rat) : Rat := cov^2 / (varX * varY)

/-- Generic canonical-correlation bound: if the covariance satisfies
Cauchy–Schwarz (`cov² ≤ varX·varY`) and the variances are non-negative, then
`corrSq ≤ 1`, including the zero-variance branch. -/
theorem corrSq_le_one_of_cs (cov varX varY : Rat)
    (hA : 0 ≤ varX) (hB : 0 ≤ varY) (hcs : cov^2 ≤ varX * varY) :
    corrSq cov varX varY ≤ 1 := by
  have hAB : 0 ≤ varX * varY := Rat.mul_nonneg hA hB
  simp only [corrSq]
  by_cases hz : varX * varY = 0
  · have hcov0 : cov^2 = 0 := by
      have hle : cov^2 ≤ 0 := by rwa [hz] at hcs
      have hge := rat_sq_nonneg cov
      exact Rat.le_antisymm hle hge
    rw [hz, hcov0, Rat.div_def, Rat.zero_mul]
    grind
  · have hpos : 0 < varX * varY := by grind
    have hsub : 0 ≤ (1 : Rat) - cov^2 / (varX * varY) := by
      have e : varX * varY - cov^2 =
          varX * varY * (1 - cov^2 / (varX * varY)) := by
        grind
      have hnonneg : 0 ≤ varX * varY - cov^2 := rat_sub_nonneg_of_le hcs
      rw [e] at hnonneg
      have hinv : 0 < (varX * varY)⁻¹ := (Rat.inv_pos).2 hpos
      have hm := Rat.mul_nonneg hnonneg (Rat.le_of_lt hinv)
      have heq : (varX * varY * (1 - cov^2 / (varX * varY))) *
          (varX * varY)⁻¹ = 1 - cov^2 / (varX * varY) := by
        rw [Rat.div_def]
        grind
      rwa [heq] at hm
    exact rat_le_of_sub_nonneg hsub

/-- SJ-1: after two-sided whitening, the linearised predictor's singular value
(canonical correlation) is bounded by one, with no positivity side condition. -/
theorem canonical_corr_sq_le_one (a0 a1 b0 b1 : Rat) :
    corrSq (a0*b0 + a1*b1) (a0^2 + a1^2) (b0^2 + b1^2) ≤ 1 := by
  have hcs := cauchy_schwarz_2 a0 a1 b0 b1
  have hA : 0 ≤ a0^2 + a1^2 := Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _)
  have hB : 0 ≤ b0^2 + b1^2 := Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _)
  have hAB : 0 ≤ (a0^2 + a1^2) * (b0^2 + b1^2) := Rat.mul_nonneg hA hB
  simp only [corrSq]
  by_cases hz : (a0^2 + a1^2) * (b0^2 + b1^2) = 0
  · have hcov0 : (a0*b0 + a1*b1)^2 = 0 := by
      have hle : (a0*b0 + a1*b1)^2 ≤ 0 := by rwa [hz] at hcs
      have hge := rat_sq_nonneg (a0*b0 + a1*b1)
      exact Rat.le_antisymm hle hge
    rw [hz, hcov0, Rat.div_def, Rat.zero_mul]
    grind
  · have hpos : 0 < (a0^2 + a1^2) * (b0^2 + b1^2) := by grind
    have hmul : 0 < (a0^2 + a1^2) * (b0^2 + b1^2) := hpos
    have hsub : 0 ≤ (1 : Rat) - (a0*b0 + a1*b1)^2 / ((a0^2 + a1^2) * (b0^2 + b1^2)) := by
      have e : (a0^2 + a1^2) * (b0^2 + b1^2) - (a0*b0 + a1*b1)^2 =
          (a0^2 + a1^2) * (b0^2 + b1^2) * (1 - (a0*b0 + a1*b1)^2 / ((a0^2 + a1^2) * (b0^2 + b1^2))) := by
        grind
      have hnonneg : 0 ≤ (a0^2 + a1^2) * (b0^2 + b1^2) - (a0*b0 + a1*b1)^2 := by
        exact rat_sub_nonneg_of_le hcs
      rw [e] at hnonneg
      have hinv : 0 < ((a0^2 + a1^2) * (b0^2 + b1^2))⁻¹ := (Rat.inv_pos).2 hmul
      have := Rat.mul_nonneg hnonneg (Rat.le_of_lt hinv)
      have heq : ((a0^2 + a1^2) * (b0^2 + b1^2) *
          (1 - (a0*b0 + a1*b1)^2 / ((a0^2 + a1^2) * (b0^2 + b1^2)))) *
          ((a0^2 + a1^2) * (b0^2 + b1^2))⁻¹ =
          1 - (a0*b0 + a1*b1)^2 / ((a0^2 + a1^2) * (b0^2 + b1^2)) := by
        rw [Rat.div_def]
        grind
      rwa [heq] at this
    exact rat_le_of_sub_nonneg hsub

/-- SJ-2 collapse: zero cross-covariance gives a zero canonical spectrum. -/
theorem collapsed_spectrum_zero (varX varY : Rat) :
    corrSq 0 varX varY = 0 := by
  unfold corrSq
  rw [Rat.div_def]
  grind

/-- If the predictor output is constant (zero covariance with every input
direction), the canonical correlation squared is zero. -/
theorem constant_predictor_collapses (varX varY : Rat) :
    corrSq (0 * 0 + 0 * 0) varX varY = 0 := by
  unfold corrSq
  rw [Rat.div_def]
  grind

/-- The residual variance of the optimal linear predictor is non-negative for
any positive-semidefinite 2x2 covariance (`cov² ≤ varX·varY`). -/
theorem linear_predictor_residual_nonneg (cov varX varY : Rat)
    (hvarX : 0 < varX)
    (hpsd : cov^2 ≤ varX * varY) :
    0 ≤ varY - cov^2 / varX := by
  have hnonneg : 0 ≤ varX * varY - cov^2 := rat_sub_nonneg_of_le hpsd
  have he : varX * (varY - cov^2 / varX) = varX * varY - cov^2 := by
    grind
  have hinv : 0 < varX⁻¹ := (Rat.inv_pos).2 hvarX
  have hm := Rat.mul_nonneg hnonneg (Rat.le_of_lt hinv)
  have heq : (varX * varY - cov^2) * varX⁻¹ = varY - cov^2 / varX := by
    rw [Rat.div_def]
    grind
  rwa [heq] at hm

/-- Three-coordinate Cauchy–Schwarz inequality over `Rat`. -/
theorem cauchy_schwarz_3 (a0 a1 a2 b0 b1 b2 : Rat) :
    (a0*b0 + a1*b1 + a2*b2)^2 ≤
      (a0^2 + a1^2 + a2^2) * (b0^2 + b1^2 + b2^2) := by
  have h : (a0^2 + a1^2 + a2^2) * (b0^2 + b1^2 + b2^2) -
      (a0*b0 + a1*b1 + a2*b2)^2 =
      (a0*b1 - a1*b0)^2 + (a0*b2 - a2*b0)^2 + (a1*b2 - a2*b1)^2 := by grind
  have hnonneg : 0 ≤ (a0^2 + a1^2 + a2^2) * (b0^2 + b1^2 + b2^2) -
      (a0*b0 + a1*b1 + a2*b2)^2 := by
    rw [h]
    exact Rat.add_nonneg (a := (a0*b1 - a1*b0)^2 + (a0*b2 - a2*b0)^2)
      (b := (a1*b2 - a2*b1)^2)
      (Rat.add_nonneg (a := (a0*b1 - a1*b0)^2) (b := (a0*b2 - a2*b0)^2)
        (rat_sq_nonneg _) (rat_sq_nonneg _))
      (rat_sq_nonneg _)
  exact rat_le_of_sub_nonneg hnonneg

/-- Four-coordinate Cauchy–Schwarz inequality over `Rat` (Lagrange identity). -/
theorem cauchy_schwarz_4 (a0 a1 a2 a3 b0 b1 b2 b3 : Rat) :
    (a0*b0 + a1*b1 + a2*b2 + a3*b3)^2 ≤
      (a0^2 + a1^2 + a2^2 + a3^2) * (b0^2 + b1^2 + b2^2 + b3^2) := by
  have h : (a0^2 + a1^2 + a2^2 + a3^2) * (b0^2 + b1^2 + b2^2 + b3^2) -
      (a0*b0 + a1*b1 + a2*b2 + a3*b3)^2 =
      (a0*b1 - a1*b0)^2 + (a0*b2 - a2*b0)^2 + (a0*b3 - a3*b0)^2 +
      (a1*b2 - a2*b1)^2 + (a1*b3 - a3*b1)^2 + (a2*b3 - a3*b2)^2 := by grind
  have hnonneg : 0 ≤ (a0^2 + a1^2 + a2^2 + a3^2) * (b0^2 + b1^2 + b2^2 + b3^2) -
      (a0*b0 + a1*b1 + a2*b2 + a3*b3)^2 := by
    rw [h]
    exact Rat.add_nonneg
      (Rat.add_nonneg
        (Rat.add_nonneg
          (Rat.add_nonneg
            (Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _))
            (rat_sq_nonneg _))
          (rat_sq_nonneg _))
        (rat_sq_nonneg _))
      (rat_sq_nonneg _)
  exact rat_le_of_sub_nonneg hnonneg

/-- Three-dimensional canonical correlation bound derived from `cauchy_schwarz_3`. -/
theorem canonical_corr_sq_le_one_3 (a0 a1 a2 b0 b1 b2 : Rat) :
    corrSq (a0*b0 + a1*b1 + a2*b2)
      (a0^2 + a1^2 + a2^2) (b0^2 + b1^2 + b2^2) ≤ 1 := by
  apply corrSq_le_one_of_cs
  · exact Rat.add_nonneg
      (Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _)) (rat_sq_nonneg _)
  · exact Rat.add_nonneg
      (Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _)) (rat_sq_nonneg _)
  · exact cauchy_schwarz_3 a0 a1 a2 b0 b1 b2

/-- Four-dimensional canonical correlation bound derived from `cauchy_schwarz_4`. -/
theorem canonical_corr_sq_le_one_4 (a0 a1 a2 a3 b0 b1 b2 b3 : Rat) :
    corrSq (a0*b0 + a1*b1 + a2*b2 + a3*b3)
      (a0^2 + a1^2 + a2^2 + a3^2) (b0^2 + b1^2 + b2^2 + b3^2) ≤ 1 := by
  apply corrSq_le_one_of_cs
  · exact Rat.add_nonneg
      (Rat.add_nonneg
        (Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _))
        (rat_sq_nonneg _)) (rat_sq_nonneg _)
  · exact Rat.add_nonneg
      (Rat.add_nonneg
        (Rat.add_nonneg (rat_sq_nonneg _) (rat_sq_nonneg _))
        (rat_sq_nonneg _)) (rat_sq_nonneg _)
  · exact cauchy_schwarz_4 a0 a1 a2 a3 b0 b1 b2 b3

private def dotOn {ι : Type} (u v : ι → Rat) : List ι → Rat
  | [] => 0
  | i :: rest => u i * v i + dotOn u v rest

private theorem dotOn_self_nonneg {ι : Type} (u : ι → Rat) (indices : List ι) :
    0 ≤ dotOn u u indices := by
  induction indices with
  | nil => exact Rat.le_refl
  | cons i rest ih =>
    exact Rat.add_nonneg (rat_mul_self_nonneg (u i)) ih

private theorem dotOn_zero_left {ι : Type} (u v : ι → Rat) (indices : List ι)
    (h : ∀ i ∈ indices, u i = 0) : dotOn u v indices = 0 := by
  induction indices with
  | nil => rfl
  | cons i rest ih =>
    rw [dotOn, h i List.mem_cons_self, Rat.zero_mul,
      ih (fun j hj => h j (List.mem_cons_of_mem _ hj))] <;> decide +kernel

private theorem dotOn_self_eq_zero {ι : Type} (u : ι → Rat) (indices : List ι)
    (h : dotOn u u indices = 0) : ∀ i ∈ indices, u i = 0 := by
  induction indices with
  | nil => intro i hi; simp at hi
  | cons i rest ih =>
    simp only [dotOn] at h
    have head_nonneg := rat_mul_self_nonneg (u i)
    have tail_nonneg := dotOn_self_nonneg u rest
    have head_zero : u i * u i = 0 := by grind
    have tail_zero : dotOn u u rest = 0 := by grind
    intro j hj
    rcases List.mem_cons.mp hj with hj | hj
    · subst j
      exact rat_nonneg_of_sq_zero head_zero
    · exact ih tail_zero j hj

private theorem dotOn_smul_right {ι : Type} (u v : ι → Rat) (indices : List ι)
    (scale : Rat) :
    dotOn u (fun i => scale * v i) indices = scale * dotOn u v indices := by
  induction indices with
  | nil => simp [dotOn] <;> grind
  | cons i rest ih =>
    simp only [dotOn, ih]
    grind

private theorem dotOn_residual_sq {ι : Type} (u v : ι → Rat) (indices : List ι)
    (scale projection : Rat) :
    dotOn (fun i => scale * v i - projection * u i)
        (fun i => scale * v i - projection * u i) indices =
      scale^2 * dotOn v v indices - 2 * scale * projection * dotOn u v indices +
        projection^2 * dotOn u u indices := by
  induction indices with
  | nil => simp [dotOn] <;> grind
  | cons i rest ih =>
    simp only [dotOn]
    rw [ih]
    grind

/-- Exact dot product over every coordinate of a finite rational vector. -/
def dotFin {n : Nat} (u v : Fin n → Rat) : Rat :=
  dotOn u v (List.finRange n)

theorem dotFin_self_nonneg {n : Nat} (u : Fin n → Rat) : 0 ≤ dotFin u u :=
  dotOn_self_nonneg u (List.finRange n)

private theorem dotOn_add_left {ι : Type} (u w v : ι → Rat) (indices : List ι) :
    dotOn (fun i => u i + w i) v indices = dotOn u v indices + dotOn w v indices := by
  induction indices with
  | nil => simp [dotOn] <;> grind
  | cons i rest ih =>
    simp only [dotOn, ih]
    grind

private theorem dotOn_smul_left {ι : Type} (c : Rat) (u v : ι → Rat) (indices : List ι) :
    dotOn (fun i => c * u i) v indices = c * dotOn u v indices := by
  induction indices with
  | nil => simp [dotOn] <;> grind
  | cons i rest ih =>
    simp only [dotOn, ih]
    grind

private theorem dotOn_comm {ι : Type} (u v : ι → Rat) (indices : List ι) :
    dotOn u v indices = dotOn v u indices := by
  induction indices with
  | nil => rfl
  | cons i rest ih =>
    simp only [dotOn, ih]
    rw [Rat.mul_comm (u i) (v i)]

theorem dotFin_comm {n : Nat} (u v : Fin n → Rat) : dotFin u v = dotFin v u :=
  dotOn_comm u v (List.finRange n)

theorem dotFin_add_left {n : Nat} (u w v : Fin n → Rat) :
    dotFin (fun i => u i + w i) v = dotFin u v + dotFin w v :=
  dotOn_add_left u w v (List.finRange n)

theorem dotFin_smul_left {n : Nat} (c : Rat) (u v : Fin n → Rat) :
    dotFin (fun i => c * u i) v = c * dotFin u v :=
  dotOn_smul_left c u v (List.finRange n)

theorem dotFin_smul_right {n : Nat} (c : Rat) (u v : Fin n → Rat) :
    dotFin u (fun i => c * v i) = c * dotFin u v :=
  dotOn_smul_right u v (List.finRange n) c

/-- A finite rational vector has zero squared norm exactly when it vanishes. -/
theorem dotFin_self_eq_zero_iff {n : Nat} (u : Fin n → Rat) :
    dotFin u u = 0 ↔ ∀ i, u i = 0 := by
  constructor
  · intro h i
    exact dotOn_self_eq_zero u (List.finRange n) h i (by simp)
  · intro h
    exact dotOn_zero_left u u (List.finRange n) (fun i _ => h i)

private theorem dotFin_gram_residual {n : Nat} (u v : Fin n → Rat) :
    let uu := dotFin u u
    let uv := dotFin u v
    let residual : Fin n → Rat := fun i => uu * v i - uv * u i
    dotFin residual residual = uu * (uu * dotFin v v - uv^2) := by
  dsimp only
  calc
    _ = (dotFin u u)^2 * dotFin v v - 2 * dotFin u u * dotFin u v * dotFin u v +
          (dotFin u v)^2 * dotFin u u :=
      dotOn_residual_sq u v (List.finRange n) (dotFin u u) (dotFin u v)
    _ = _ := by grind

/-- Cauchy–Schwarz in arbitrary finite dimension, including dimension zero. -/
theorem cauchy_schwarz_fin {n : Nat} (u v : Fin n → Rat) :
    (dotFin u v)^2 ≤ dotFin u u * dotFin v v := by
  let uu := dotFin u u
  let vv := dotFin v v
  let uv := dotFin u v
  change uv^2 ≤ uu * vv
  by_cases hzero : uu = 0
  · have huv : uv = 0 := dotOn_zero_left u v (List.finRange n)
      (fun i _ => (dotFin_self_eq_zero_iff u).mp hzero i)
    rw [hzero, huv]
    grind
  · have huu_nonneg : 0 ≤ uu := dotFin_self_nonneg u
    have huu : 0 < uu := by grind
    let residual : Fin n → Rat := fun i => uu * v i - uv * u i
    have hresidual : dotFin residual residual = uu * (uu * vv - uv^2) :=
      dotFin_gram_residual u v
    have hproduct : 0 ≤ uu * (uu * vv - uv^2) := hresidual ▸ dotFin_self_nonneg residual
    have hscaled := Rat.mul_nonneg hproduct (Rat.le_of_lt ((Rat.inv_pos).2 huu))
    have hcancel : (uu * (uu * vv - uv^2)) * uu⁻¹ = uu * vv - uv^2 := by grind
    rw [hcancel] at hscaled
    exact rat_le_of_sub_nonneg hscaled

/-- The squared correlation of two rational coordinate vectors is at most one. -/
theorem canonical_corr_sq_le_one_fin {n : Nat} (u v : Fin n → Rat) :
    corrSq (dotFin u v) (dotFin u u) (dotFin v v) ≤ 1 :=
  corrSq_le_one_of_cs _ _ _ (dotFin_self_nonneg u) (dotFin_self_nonneg v)
    (cauchy_schwarz_fin u v)

/-- When `u` is nonzero, equality in Cauchy–Schwarz means `v` is a scalar
multiple of `u`, including the case `v = 0`. -/
theorem cauchy_schwarz_fin_eq_iff {n : Nat} (u v : Fin n → Rat)
    (hu : dotFin u u ≠ 0) :
    (dotFin u v)^2 = dotFin u u * dotFin v v ↔
      ∃ scale : Rat, ∀ i, v i = scale * u i := by
  let uu := dotFin u u
  let uv := dotFin u v
  let vv := dotFin v v
  let residual : Fin n → Rat := fun i => uu * v i - uv * u i
  have huu : uu ≠ 0 := hu
  have hresidual : dotFin residual residual = uu * (uu * vv - uv^2) :=
    dotFin_gram_residual u v
  change uv^2 = uu * vv ↔ ∃ scale : Rat, ∀ i, v i = scale * u i
  constructor
  · intro h
    have hzero : dotFin residual residual = 0 := by
      rw [hresidual, h]
      grind
    refine ⟨uv / uu, fun i => ?_⟩
    have hcoord : uu * v i - uv * u i = 0 :=
      (dotFin_self_eq_zero_iff residual).mp hzero i
    calc
      v i = (uu * v i) * uu⁻¹ := by grind
      _ = uv / uu * u i := by rw [Rat.div_def]; grind
  · rintro ⟨scale, hv⟩
    have huv : uv = scale * uu := calc
      uv = dotFin u (fun i => scale * u i) := congrArg (dotFin u) (funext hv)
      _ = scale * uu := dotOn_smul_right u u (List.finRange n) scale
    have hzero : dotFin residual residual = 0 := by
      apply (dotFin_self_eq_zero_iff residual).mpr
      intro i
      change uu * v i - uv * u i = 0
      rw [hv i, huv]
      grind
    rw [hresidual] at hzero
    grind

/-- Squared correlation reaches one exactly for two nonzero proportional
vectors. If either vector has zero norm, `corrSq` is zero. -/
theorem canonical_corr_sq_eq_one_fin_iff {n : Nat} (u v : Fin n → Rat) :
    corrSq (dotFin u v) (dotFin u u) (dotFin v v) = 1 ↔
      dotFin u u ≠ 0 ∧ dotFin v v ≠ 0 ∧ ∃ scale : Rat, ∀ i, v i = scale * u i := by
  let uu := dotFin u u
  let uv := dotFin u v
  let vv := dotFin v v
  change corrSq uv uu vv = 1 ↔ uu ≠ 0 ∧ vv ≠ 0 ∧ ∃ scale : Rat, ∀ i, v i = scale * u i
  constructor
  · intro h
    have hden : uu * vv ≠ 0 := by
      intro hz
      have hcorr : corrSq uv uu vv = 0 := by
        rw [corrSq, hz, Rat.div_def]
        grind
      rw [hcorr] at h
      exact (by decide +kernel : (0 : Rat) ≠ 1) h
    have huu : uu ≠ 0 := by grind
    have hvv : vv ≠ 0 := by grind
    have hdet : uv^2 = uu * vv := by
      unfold corrSq at h
      grind
    exact ⟨huu, hvv, (cauchy_schwarz_fin_eq_iff u v huu).mp hdet⟩
  · rintro ⟨huu, hvv, hscale⟩
    have hdet : uv^2 = uu * vv := (cauchy_schwarz_fin_eq_iff u v huu).mpr hscale
    have hden : uu * vv ≠ 0 := by grind
    rw [corrSq, hdet]
    grind

/-- Least-squares coefficient for the scalar predictor `slope * u` with no
intercept. Rational division makes the coefficient zero when `u` vanishes. -/
def linearPredictorSlope {n : Nat} (u v : Fin n → Rat) : Rat :=
  dotFin u v / dotFin u u

/-- Squared error of a scalar predictor over every coordinate. -/
def linearPredictorLoss {n : Nat} (u v : Fin n → Rat) (slope : Rat) : Rat :=
  let residual : Fin n → Rat := fun i => v i - slope * u i
  dotFin residual residual

private theorem linear_predictor_loss_expand_fin {n : Nat} (u v : Fin n → Rat)
    (slope : Rat) :
    linearPredictorLoss u v slope =
      dotFin v v - 2 * slope * dotFin u v + slope^2 * dotFin u u := by
  have expanded : linearPredictorLoss u v slope =
      (1 : Rat)^2 * dotFin v v - 2 * 1 * slope * dotFin u v + slope^2 * dotFin u u := by
    simpa only [linearPredictorLoss, dotFin, Rat.one_mul] using
      dotOn_residual_sq u v (List.finRange n) 1 slope
  rw [expanded]
  grind

/-- Completing the square gives the exact excess loss at any coefficient.
The identity also holds for a zero predictor, when the loss is constant. -/
theorem linear_predictor_loss_decomposition_fin {n : Nat} (u v : Fin n → Rat)
    (slope : Rat) :
    linearPredictorLoss u v slope =
      dotFin v v - (dotFin u v)^2 / dotFin u u +
        dotFin u u * (slope - linearPredictorSlope u v)^2 := by
  let uu := dotFin u u
  let uv := dotFin u v
  let vv := dotFin v v
  let best := linearPredictorSlope u v
  have hnormal : uu * best = uv := by
    by_cases hzero : uu = 0
    · have huv : uv = 0 := dotOn_zero_left u v (List.finRange n)
        (fun i _ => (dotFin_self_eq_zero_iff u).mp hzero i)
      rw [hzero, huv, Rat.zero_mul]
    · change uu * (uv / uu) = uv
      rw [Rat.div_def]
      grind
  have hquotient : uv * best = uv^2 / uu := by
    change uv * (uv / uu) = uv^2 / uu
    simp only [Rat.div_def]
    grind
  change linearPredictorLoss u v slope = vv - uv^2 / uu + uu * (slope - best)^2
  calc
    _ = vv - 2 * slope * uv + slope^2 * uu := linear_predictor_loss_expand_fin u v slope
    _ = vv - uv * best + uu * (slope - best)^2 := by
      rw [← hnormal]
      grind
    _ = _ := by rw [hquotient]

/-- The squared error at the least-squares coefficient is the residual energy. -/
theorem linear_predictor_min_loss_fin {n : Nat} (u v : Fin n → Rat) :
    linearPredictorLoss u v (linearPredictorSlope u v) =
      dotFin v v - (dotFin u v)^2 / dotFin u u := by
  rw [linear_predictor_loss_decomposition_fin]
  grind

theorem linear_predictor_slope_minimizes_fin {n : Nat} (u v : Fin n → Rat)
    (slope : Rat) :
    linearPredictorLoss u v (linearPredictorSlope u v) ≤ linearPredictorLoss u v slope := by
  rw [linear_predictor_min_loss_fin u v, linear_predictor_loss_decomposition_fin u v slope]
  have hexcess := Rat.mul_nonneg (dotFin_self_nonneg u)
    (rat_sq_nonneg (slope - linearPredictorSlope u v))
  grind

/-- The optimal coefficient is unique unless the predictor vector vanishes. -/
theorem linear_predictor_loss_eq_min_iff_fin {n : Nat} (u v : Fin n → Rat)
    (slope : Rat) :
    linearPredictorLoss u v slope = linearPredictorLoss u v (linearPredictorSlope u v) ↔
      dotFin u u = 0 ∨ slope = linearPredictorSlope u v := by
  rw [linear_predictor_min_loss_fin u v, linear_predictor_loss_decomposition_fin u v slope]
  constructor
  · intro hmin
    by_cases hzero : dotFin u u = 0
    · exact Or.inl hzero
    · right
      have hsquared : (slope - linearPredictorSlope u v)^2 = 0 := by grind
      have hproduct :
          (slope - linearPredictorSlope u v) * (slope - linearPredictorSlope u v) = 0 := by grind
      have hdiff := rat_nonneg_of_sq_zero hproduct
      grind
  · rintro (hzero | heq)
    · rw [hzero]
      grind
    · rw [heq]
      grind

/-- Coefficient of the scalar ridge predictor through the origin. -/
def linearPredictorRidgeSlope {n : Nat} (u v : Fin n → Rat) (lambda : Rat) : Rat :=
  dotFin u v / (dotFin u u + lambda)

/-- Squared residual error plus the ridge penalty on the coefficient. -/
def linearPredictorRidgeLoss {n : Nat} (u v : Fin n → Rat) (lambda slope : Rat) : Rat :=
  linearPredictorLoss u v slope + lambda * slope^2

private theorem ridge_denominator_pos {n : Nat} (u : Fin n → Rat) (lambda : Rat)
    (hlambda : 0 < lambda) : 0 < dotFin u u + lambda := by
  have hnorm := dotFin_self_nonneg u
  grind

/-- Completing the square gives the exact excess loss above the ridge minimum. -/
theorem linear_predictor_ridge_loss_decomposition_fin {n : Nat} (u v : Fin n → Rat)
    (lambda slope : Rat) (hlambda : 0 < lambda) :
    linearPredictorRidgeLoss u v lambda slope =
      dotFin v v - (dotFin u v)^2 / (dotFin u u + lambda) +
        (dotFin u u + lambda) * (slope - linearPredictorRidgeSlope u v lambda)^2 := by
  let denominator := dotFin u u + lambda
  let cross := dotFin u v
  let best := linearPredictorRidgeSlope u v lambda
  have hpositive : 0 < denominator := ridge_denominator_pos u lambda hlambda
  have hnonzero : denominator ≠ 0 := by grind
  have hnormal : denominator * best = cross := by
    change denominator * (cross / denominator) = cross
    rw [Rat.div_def]
    grind
  have hquotient : cross * best = cross^2 / denominator := by
    change cross * (cross / denominator) = cross^2 / denominator
    simp only [Rat.div_def]
    grind
  rw [linearPredictorRidgeLoss, linear_predictor_loss_expand_fin]
  change dotFin v v - 2 * slope * cross + slope^2 * dotFin u u + lambda * slope^2 =
    dotFin v v - cross^2 / denominator + denominator * (slope - best)^2
  calc
    _ = dotFin v v - 2 * slope * cross + denominator * slope^2 := by
      dsimp only [denominator]
      grind
    _ = dotFin v v - cross * best + denominator * (slope - best)^2 := by
      rw [← hnormal]
      grind
    _ = _ := by rw [hquotient]

theorem linear_predictor_ridge_min_loss_fin {n : Nat} (u v : Fin n → Rat)
    (lambda : Rat) (hlambda : 0 < lambda) :
    linearPredictorRidgeLoss u v lambda (linearPredictorRidgeSlope u v lambda) =
      dotFin v v - (dotFin u v)^2 / (dotFin u u + lambda) := by
  rw [linear_predictor_ridge_loss_decomposition_fin u v lambda _ hlambda]
  grind

theorem linear_predictor_ridge_minimizes_fin {n : Nat} (u v : Fin n → Rat)
    (lambda slope : Rat) (hlambda : 0 < lambda) :
    linearPredictorRidgeLoss u v lambda (linearPredictorRidgeSlope u v lambda) ≤
      linearPredictorRidgeLoss u v lambda slope := by
  rw [linear_predictor_ridge_min_loss_fin u v lambda hlambda,
    linear_predictor_ridge_loss_decomposition_fin u v lambda slope hlambda]
  have hexcess := Rat.mul_nonneg (Rat.le_of_lt (ridge_denominator_pos u lambda hlambda))
    (rat_sq_nonneg (slope - linearPredictorRidgeSlope u v lambda))
  grind

/-- Positive regularization makes the minimizer unique even for a zero predictor. -/
theorem linear_predictor_ridge_loss_eq_min_iff_fin {n : Nat} (u v : Fin n → Rat)
    (lambda slope : Rat) (hlambda : 0 < lambda) :
    linearPredictorRidgeLoss u v lambda slope =
      linearPredictorRidgeLoss u v lambda (linearPredictorRidgeSlope u v lambda) ↔
      slope = linearPredictorRidgeSlope u v lambda := by
  constructor
  · intro h
    rw [linear_predictor_ridge_loss_decomposition_fin u v lambda slope hlambda,
      linear_predictor_ridge_min_loss_fin u v lambda hlambda] at h
    have hpositive := ridge_denominator_pos u lambda hlambda
    have hnonzero : dotFin u u + lambda ≠ 0 := by grind
    have hsquare : (slope - linearPredictorRidgeSlope u v lambda) *
        (slope - linearPredictorRidgeSlope u v lambda) = 0 := by grind
    have hdiff := rat_nonneg_of_sq_zero hsquare
    grind
  · intro h
    rw [h]


/-- Ridge-shrunk squared correlation: covariance squared divided by the
ridge-regularized variances. -/
def ridgeCorrSq {n : Nat} (u v : Fin n → Rat) (lambda : Rat) : Rat :=
  corrSq (dotFin u v) (dotFin u u + lambda) (dotFin v v + lambda)

theorem ridge_corr_sq_zero_ridge {n : Nat} (u v : Fin n → Rat) :
    ridgeCorrSq u v 0 = corrSq (dotFin u v) (dotFin u u) (dotFin v v) := by
  have h1 : dotFin u u + 0 = dotFin u u := by grind
  have h2 : dotFin v v + 0 = dotFin v v := by grind
  simp [ridgeCorrSq, h1, h2]

theorem ridge_corr_sq_nonneg_fin {n : Nat} (u v : Fin n → Rat) (lambda : Rat)
    (hlambda : 0 < lambda) :
    0 ≤ ridgeCorrSq u v lambda := by
  unfold ridgeCorrSq corrSq
  exact rat_div_nonneg (rat_sq_nonneg _)
    (Rat.mul_pos
      (by have h := dotFin_self_nonneg u; grind)
      (by have h := dotFin_self_nonneg v; grind))

theorem ridge_corr_sq_le_one_fin {n : Nat} (u v : Fin n → Rat) (lambda : Rat)
    (hlambda : 0 ≤ lambda) :
    ridgeCorrSq u v lambda ≤ 1 := by
  by_cases hzero : lambda = 0
  · rw [hzero, ridge_corr_sq_zero_ridge]
    exact canonical_corr_sq_le_one_fin u v
  · have hpos : 0 < lambda := by grind
    have hA : 0 ≤ dotFin u u + lambda := by
      have h := dotFin_self_nonneg u; grind
    have hB : 0 ≤ dotFin v v + lambda := by
      have h := dotFin_self_nonneg v; grind
    have hcs := cauchy_schwarz_fin u v
    have hprod_le : dotFin u v ^ 2 ≤
        (dotFin u u + lambda) * (dotFin v v + lambda) := by
      have hu := dotFin_self_nonneg u
      have hv := dotFin_self_nonneg v
      have hdiff : 0 ≤ (dotFin u u + lambda) * (dotFin v v + lambda) -
          dotFin u u * dotFin v v := by
        have hlv : 0 ≤ lambda * dotFin v v := Rat.mul_nonneg hlambda hv
        have hlu : 0 ≤ lambda * dotFin u u := Rat.mul_nonneg hlambda hu
        have hl2 : 0 ≤ lambda * lambda := Rat.mul_nonneg hlambda hlambda
        have e : (dotFin u u + lambda) * (dotFin v v + lambda) -
            dotFin u u * dotFin v v =
            lambda * dotFin v v + lambda * dotFin u u + lambda * lambda := by grind
        rw [e]
        exact Rat.add_nonneg (Rat.add_nonneg hlv hlu) hl2
      have hprod := rat_le_of_sub_nonneg hdiff
      exact Rat.le_trans hcs hprod
    unfold ridgeCorrSq
    exact corrSq_le_one_of_cs (dotFin u v)
      (dotFin u u + lambda) (dotFin v v + lambda) hA hB hprod_le


theorem ridge_corr_sq_lt_one_fin {n : Nat} (u v : Fin n → Rat) (lambda : Rat)
    (hlambda : 0 < lambda) : ridgeCorrSq u v lambda < 1 := by
  have hle := ridge_corr_sq_le_one_fin u v lambda (Rat.le_of_lt hlambda)
  have hu := dotFin_self_nonneg u
  have hv := dotFin_self_nonneg v
  have hden_pos : 0 < (dotFin u u + lambda) * (dotFin v v + lambda) :=
    Rat.mul_pos (by grind) (by grind)
  have hcs := cauchy_schwarz_fin u v
  have hgap : 0 < (dotFin u u + lambda) * (dotFin v v + lambda) - (dotFin u v)^2 := by
    have h1 : 0 ≤ dotFin u u * dotFin v v - (dotFin u v)^2 := rat_sub_nonneg_of_le hcs
    have h2 : 0 < (dotFin u u + lambda) * (dotFin v v + lambda) - dotFin u u * dotFin v v := by
      have hlv : 0 ≤ lambda * dotFin v v := Rat.mul_nonneg (Rat.le_of_lt hlambda) hv
      have hlu : 0 ≤ lambda * dotFin u u := Rat.mul_nonneg (Rat.le_of_lt hlambda) hu
      have hl2 : 0 < lambda * lambda := Rat.mul_pos hlambda hlambda
      have e : (dotFin u u + lambda) * (dotFin v v + lambda) - dotFin u u * dotFin v v =
          lambda * dotFin v v + lambda * dotFin u u + lambda * lambda := by grind
      rw [e]
      grind
    have e : (dotFin u u + lambda) * (dotFin v v + lambda) - (dotFin u v)^2 =
        ((dotFin u u + lambda) * (dotFin v v + lambda) - dotFin u u * dotFin v v) +
        (dotFin u u * dotFin v v - (dotFin u v)^2) := by grind
    rw [e]
    grind
  have hpos : 0 < (1 : Rat) - ridgeCorrSq u v lambda := by
    unfold ridgeCorrSq corrSq
    have e : (1 : Rat) - (dotFin u v)^2 / ((dotFin u u + lambda) * (dotFin v v + lambda)) =
        ((dotFin u u + lambda) * (dotFin v v + lambda) - (dotFin u v)^2) /
          ((dotFin u u + lambda) * (dotFin v v + lambda)) := by
      rw [Rat.div_def]
      grind
    rw [e]
    exact rat_div_pos hgap hden_pos
  grind


theorem ridge_corr_sq_comm {n : Nat} (u v : Fin n → Rat) (lambda : Rat) :
    ridgeCorrSq u v lambda = ridgeCorrSq v u lambda := by
  unfold ridgeCorrSq corrSq
  rw [dotFin_comm u v]
  grind

theorem ridge_corr_sq_eq_zero_iff {n : Nat} (u v : Fin n → Rat) (lambda : Rat)
    (hlambda : 0 < lambda) :
    ridgeCorrSq u v lambda = 0 ↔ dotFin u v = 0 := by
  constructor
  · intro h
    have hu := dotFin_self_nonneg u
    have hv := dotFin_self_nonneg v
    have hA : 0 < dotFin u u + lambda := by grind
    have hB : 0 < dotFin v v + lambda := by grind
    have hden_pos : 0 < (dotFin u u + lambda) * (dotFin v v + lambda) :=
      Rat.mul_pos hA hB
    have hinv_pos : 0 < ((dotFin u u + lambda) * (dotFin v v + lambda))⁻¹ :=
      (Rat.inv_pos).2 hden_pos
    have hinv_ne : ((dotFin u u + lambda) * (dotFin v v + lambda))⁻¹ ≠ 0 := by grind
    unfold ridgeCorrSq corrSq at h
    rw [Rat.div_def] at h
    have hsq : (dotFin u v)^2 = 0 := by
      rcases (Rat.mul_eq_zero).mp h with hnum | hinv0
      · exact hnum
      · exact absurd hinv0 hinv_ne
    have hprod : dotFin u v * dotFin u v = 0 := by grind
    exact rat_nonneg_of_sq_zero hprod
  · intro h
    unfold ridgeCorrSq corrSq
    rw [h, Rat.div_def]
    grind

theorem dotFin_neg_norm {n : Nat} (u : Fin n → Rat) :
    dotFin (fun i => -u i) (fun i => -u i) = dotFin u u := by
  have h1 : dotFin (fun i => -u i) (fun i => -u i) =
      -(dotFin u (fun i => -u i)) := by
    have h := dotFin_smul_left (-1) u (fun i => -u i)
    have hfun : (fun i => (-1 : Rat) * u i) = (fun i => -u i) := by funext i; grind
    rw [hfun] at h
    rw [h]
    grind
  have h2 : dotFin u (fun i => -u i) = -dotFin u u := by
    have h := dotFin_smul_right (-1) u u
    have hfun : (fun i => (-1 : Rat) * u i) = (fun i => -u i) := by funext i; grind
    rw [hfun] at h
    rw [h]
    grind
  rw [h1, h2]
  grind

theorem ridge_corr_sq_neg_left {n : Nat} (u v : Fin n → Rat) (lambda : Rat) :
    ridgeCorrSq (fun i => -u i) v lambda = ridgeCorrSq u v lambda := by
  have hcov : dotFin (fun i => -u i) v = -dotFin u v := by
    have h := dotFin_smul_left (-1) u v
    have hfun : (fun i => (-1 : Rat) * u i) = (fun i => -u i) := by funext i; grind
    rw [hfun] at h
    rw [h]
    grind
  have hnorm := dotFin_neg_norm u
  unfold ridgeCorrSq corrSq
  rw [hcov, hnorm]
  grind

theorem ridge_corr_sq_neg_right {n : Nat} (u v : Fin n → Rat) (lambda : Rat) :
    ridgeCorrSq u (fun i => -v i) lambda = ridgeCorrSq u v lambda := by
  rw [ridge_corr_sq_comm u (fun i => -v i) lambda]
  rw [ridge_corr_sq_neg_left v u lambda]
  rw [ridge_corr_sq_comm v u lambda]

private theorem rat_div_antitone_nonneg (a d1 d2 : Rat)
    (ha : 0 ≤ a) (hd1 : 0 < d1) (hd2 : 0 < d2) (hd12 : d1 ≤ d2) :
    a / d2 ≤ a / d1 := by
  have hgap : 0 ≤ a * (d2 - d1) := by
    apply Rat.mul_nonneg ha
    exact rat_sub_nonneg_of_le hd12
  have hdenpos : 0 < d1 * d2 := Rat.mul_pos hd1 hd2
  have hfrac : 0 ≤ a * (d2 - d1) / (d1 * d2) := rat_div_nonneg hgap hdenpos
  have heq : a / d1 - a / d2 = a * (d2 - d1) / (d1 * d2) := by
    rw [Rat.div_def, Rat.div_def]
    simp only [Rat.div_def]
    grind
  have hsub : 0 ≤ a / d1 - a / d2 := by rwa [heq]
  exact rat_le_of_sub_nonneg hsub

theorem ridge_corr_sq_antitone_fin {n : Nat} (u v : Fin n → Rat)
    {lambda1 lambda2 : Rat} (h1 : 0 < lambda1) (h12 : lambda1 ≤ lambda2) :
    ridgeCorrSq u v lambda2 ≤ ridgeCorrSq u v lambda1 := by
  let uu := dotFin u u
  let vv := dotFin v v
  let d1 := (uu + lambda1) * (vv + lambda1)
  let d2 := (uu + lambda2) * (vv + lambda2)
  have hu := dotFin_self_nonneg u
  have hv := dotFin_self_nonneg v
  have hd1 : 0 < d1 := by
    unfold d1
    apply Rat.mul_pos <;> grind
  have hd2 : 0 < d2 := by
    unfold d2
    apply Rat.mul_pos <;> grind
  have hdle : d1 ≤ d2 := by
    have hA : uu + lambda1 ≤ uu + lambda2 := by grind
    have hB : vv + lambda1 ≤ vv + lambda2 := by grind
    have hA0 : 0 ≤ uu + lambda1 := by grind
    have hB0 : 0 ≤ vv + lambda2 := by grind
    have hm1 := Rat.mul_le_mul_of_nonneg_left hB hA0
    have hm2 := Rat.mul_le_mul_of_nonneg_right hA hB0
    exact Rat.le_trans hm1 hm2
  unfold ridgeCorrSq corrSq
  simpa only [d1, d2] using
    rat_div_antitone_nonneg ((dotFin u v)^2) d1 d2 (rat_sq_nonneg _) hd1 hd2 hdle

theorem ridge_corr_sq_le_corr_sq_fin {n : Nat} (u v : Fin n → Rat)
    {lambda : Rat} (h : 0 ≤ lambda) :
    ridgeCorrSq u v lambda ≤ corrSq (dotFin u v) (dotFin u u) (dotFin v v) := by
  let uu := dotFin u u
  let vv := dotFin v v
  let cov := dotFin u v
  have hu := dotFin_self_nonneg u
  have hv := dotFin_self_nonneg v
  by_cases hlam0 : lambda = 0
  · rw [hlam0, ridge_corr_sq_zero_ridge]
    exact Rat.le_refl
  · have hden0_nonneg : 0 ≤ uu * vv := Rat.mul_nonneg hu hv
    by_cases hden0 : uu * vv = 0
    · have hcov0 : cov = 0 := by
        rcases Rat.mul_eq_zero.mp hden0 with huu | hvv
        · have hfun : ∀ i, u i = 0 := (dotFin_self_eq_zero_iff u).mp huu
          change dotFin u v = 0
          exact dotOn_zero_left u v (List.finRange n) (fun i _ => hfun i)
        · have hfun : ∀ i, v i = 0 := (dotFin_self_eq_zero_iff v).mp hvv
          change dotFin u v = 0
          rw [dotFin_comm u v]
          exact dotOn_zero_left v u (List.finRange n) (fun i _ => hfun i)
      unfold ridgeCorrSq corrSq
      change cov ^ 2 / ((uu + lambda) * (vv + lambda)) ≤ cov ^ 2 / (uu * vv)
      rw [hcov0, hden0, Rat.div_def, Rat.div_def]
      grind
    · have hden0_pos : 0 < uu * vv := by grind
      have hDpos : 0 < (uu + lambda) * (vv + lambda) := by
        apply Rat.mul_pos <;> grind
      have hDge : uu * vv ≤ (uu + lambda) * (vv + lambda) := by
        have hA0 : 0 ≤ lambda * vv := Rat.mul_nonneg h hv
        have hB0 : 0 ≤ lambda * uu := Rat.mul_nonneg h hu
        have hC : 0 ≤ lambda * lambda := Rat.mul_nonneg h h
        have e : (uu + lambda) * (vv + lambda) - uu * vv =
            lambda * vv + lambda * uu + lambda * lambda := by grind
        have hgap : 0 ≤ (uu + lambda) * (vv + lambda) - uu * vv := by
          rw [e]
          grind
        exact rat_le_of_sub_nonneg hgap
      have hratio := rat_div_antitone_nonneg (cov^2) (uu * vv)
        ((uu + lambda) * (vv + lambda)) (rat_sq_nonneg cov) hden0_pos hDpos hDge
      unfold ridgeCorrSq corrSq
      simpa only [uu, vv, cov] using hratio

theorem dotFin_zero_left {n : Nat} (v : Fin n → Rat) :
    dotFin (fun _ => 0) v = 0 := by
  unfold dotFin
  exact dotOn_zero_left (fun _ => 0) v (List.finRange n) (fun _ _ => rfl)

theorem dotFin_zero_right {n : Nat} (u : Fin n → Rat) :
    dotFin u (fun _ => 0) = 0 := by
  rw [dotFin_comm]
  exact dotFin_zero_left u

theorem ridge_corr_sq_neg_both {n : Nat} (u v : Fin n → Rat) (lambda : Rat) :
    ridgeCorrSq (fun i => -u i) (fun i => -v i) lambda =
      ridgeCorrSq u v lambda := by
  rw [ridge_corr_sq_neg_left u (fun i => -v i) lambda]
  rw [ridge_corr_sq_neg_right u v lambda]

end Neuralese.JEPA
