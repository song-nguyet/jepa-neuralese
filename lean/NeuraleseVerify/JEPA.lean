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
  covariance matrix is positive semidefinite.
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
    (hz : dotOn u u indices = 0) : dotOn u v indices = 0 := by
  induction indices with
  | nil => rfl
  | cons i rest ih =>
    simp only [dotOn] at hz ⊢
    have head_nonneg := rat_mul_self_nonneg (u i)
    have tail_nonneg := dotOn_self_nonneg u rest
    have head_zero : u i * u i = 0 := by grind
    have tail_zero : dotOn u u rest = 0 := by grind
    have coordinate_zero := rat_nonneg_of_sq_zero head_zero
    rw [coordinate_zero, Rat.zero_mul, ih tail_zero] <;> decide +kernel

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

/-- Cauchy–Schwarz in arbitrary finite dimension, including dimension zero. -/
theorem cauchy_schwarz_fin {n : Nat} (u v : Fin n → Rat) :
    (dotFin u v)^2 ≤ dotFin u u * dotFin v v := by
  let uu := dotFin u u
  let vv := dotFin v v
  let uv := dotFin u v
  change uv^2 ≤ uu * vv
  by_cases hzero : uu = 0
  · have huv : uv = 0 := dotOn_zero_left u v (List.finRange n) hzero
    rw [hzero, huv]
    grind
  · have huu_nonneg : 0 ≤ uu := dotFin_self_nonneg u
    have huu : 0 < uu := by grind
    let residual : Fin n → Rat := fun i => uu * v i - uv * u i
    have hresidual : dotFin residual residual = uu * (uu * vv - uv^2) := by
      calc
        dotFin residual residual = uu^2 * vv - 2 * uu * uv * uv + uv^2 * uu :=
          dotOn_residual_sq u v (List.finRange n) uu uv
        _ = uu * (uu * vv - uv^2) := by grind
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

end Neuralese.JEPA
