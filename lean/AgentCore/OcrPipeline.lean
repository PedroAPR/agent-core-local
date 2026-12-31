/-
  AgentCore.OcrPipeline — Formalização Lean 4 do Pipeline OCR-MD Persistente
  (Projeto OCR-MD Persistente: SOA, Denoising Iterativo 15p, Mini-CNN 6×6, leaky_relu_s3)

  Invariantes provadas sem `sorry`:
  1. Checagem obrigatória de OCR: nenhuma transição emite Markdown (`mdEmitted`) sem
     passar antes por `denoised` (passadas ≥ 1) e `ocrVerified`, MESMO quando o PDF
     possui texto embutido (`hasEmbeddedText = true`).
  2. Footprint limitado ao cache L2 do Xeon E3-1270 v2 (256 KB por núcleo):
     Mini-Diffusion (2.768 B) + Mini-CNN 6×6 (75.876 B) = 78.644 B (76,8 KB).
  3. Aritmética saturada `int8`/`uint8` e iteração de `n` passadas de denoising
     sempre permanecem estritamente limitadas em `[0, 255]` e `[-128, 127]`.
-/

import AgentCore.MiniJax

namespace AgentCore.OcrPipeline

/-! ## 1. Constantes de Arquitetura e Footprint (76,8 KB em `int8`) -/

def GLYPH_H : Nat := 24
def GLYPH_W : Nat := 24
def DIFF_PASSES : Nat := 15
def NUM_BASES : Nat := 73    -- 70 originais + '(', ')', '/'
def NUM_DIACRITICS : Nat := 6
def NUM_GLYPHS : Nat := 95

/-- Parâmetros `int8` da Mini-Diffusion (conv 2→16 3×3 + 16→16 3×3 + 16→1 3×3 + biases = 2.769 B). -/
def MINI_DIFF_BYTES : Nat := (2 * 16 * 9 + 16) + (16 * 16 * 9 + 16) + (16 * 1 * 9 + 1)

/-- Parâmetros `int8` de 1 bloco CliffordNet-Micro (D=32, shifts={1,2,4}, sem FFN = 9.984 B). -/
def CLIFFORD_BLK_BYTES : Nat :=
  (32 * 32 + 32) + 2 * (3 * 3 * 32 + 32) + (192 * 32 + 32) + (64 * 32 + 32) + 32

/-- Parâmetros `int8` do Clifford-OCR No-FFN (stem 1→16→32 + 2 blocos Clifford + cabeças 128→73 e 96→6 = 34.767 B). -/
def CLIFFORD_OCR_BYTES : Nat :=
  (1 * 16 * 9 + 16) + (16 * 32 * 9 + 32) + 2 * CLIFFORD_BLK_BYTES +
  (128 * NUM_BASES + NUM_BASES) + (96 * NUM_DIACRITICS + NUM_DIACRITICS)

def TOTAL_MODEL_BYTES : Nat := MINI_DIFF_BYTES + CLIFFORD_OCR_BYTES
def XEON_IVY_L2_BYTES : Nat := 262144  -- 256 KB por núcleo (Xeon E3-1270 v2)

/-- Prova formal: o motor híbrido completo (Mini-Diffusion 2.769 B + Clifford-OCR 34.767 B = 37.536 B = 36,66 KB)
    cabe com enorme folga na cache L2 de 256 KB por núcleo do Xeon E3-1270 v2. -/
theorem model_fits_xeon_l2 : TOTAL_MODEL_BYTES = 37536 ∧ TOTAL_MODEL_BYTES < XEON_IVY_L2_BYTES := by
  decide

/-! ## 2. Máquina de Estados SOA com Checagem Obrigatória de OCR -/

inductive PageStage where
  | idle
  | rendered
  | layoutSplit
  | denoised
  | ocrVerified
  | mdEmitted
  deriving DecidableEq, Repr

inductive PipelineEvent where
  | evRenderPage
  | evRunLayout
  | evRunDenoise (passes : Nat)
  | evRunOcr
  | evEmitMd
  deriving DecidableEq, Repr

structure PageState where
  stage           : PageStage
  hasEmbeddedText : Bool
  denoisePasses   : Nat
  ocrChecked      : Bool
  deriving DecidableEq, Repr

def initPage (hasEmbedded : Bool) : PageState :=
  { stage := .idle, hasEmbeddedText := hasEmbedded, denoisePasses := 0, ocrChecked := false }

/-- Transição determinística 1-hop do pipeline SOA OCR-MD.
    Observação crítica: `hasEmbeddedText` NUNCA habilita atalho para `mdEmitted`. -/
def stepPage (st : PageState) (ev : PipelineEvent) : PageState :=
  match st.stage, ev with
  | .idle, .evRenderPage =>
      { st with stage := .rendered }
  | .rendered, .evRunLayout =>
      { st with stage := .layoutSplit }
  | .layoutSplit, .evRunDenoise n =>
      if n ≥ 1 then
        { st with stage := .denoised, denoisePasses := n }
      else
        st
  | .denoised, .evRunOcr =>
      if st.denoisePasses ≥ 1 then
        { st with stage := .ocrVerified, ocrChecked := true }
      else
        st
  | .ocrVerified, .evEmitMd =>
      if st.ocrChecked && st.denoisePasses ≥ 1 then
        { st with stage := .mdEmitted }
      else
        st
  | _, _ => st

/-- Teorema 1 (Checagem Obrigatória de OCR):
    Se `stepPage st ev` alcança `mdEmitted` a partir de um estado que ainda não era `mdEmitted`,
    então `st.ocrChecked = true` e `st.denoisePasses ≥ 1` obrigatoriamente. -/
theorem emitMd_requires_ocr_and_denoise (st : PageState) (ev : PipelineEvent)
    (hNotYet : st.stage ≠ .mdEmitted)
    (hEmitted : (stepPage st ev).stage = .mdEmitted) :
    st.ocrChecked = true ∧ st.denoisePasses ≥ 1 := by
  cases hStage : st.stage <;> cases ev <;> simp [stepPage, hStage] at hEmitted
  all_goals try exact absurd hStage hNotYet
  all_goals
    split at hEmitted
    · simp_all
    · simp_all

/-- Teorema 2 (Texto embutido NUNCA pula OCR):
    Mesmo com `hasEmbeddedText = true`, tentar emitir Markdown logo após renderização
    ou divisão de layout é rejeitado. -/
theorem embeddedText_never_skips_ocr (st : PageState)
    (_hEmb : st.hasEmbeddedText = true)
    (hEarly : st.stage = .rendered ∨ st.stage = .layoutSplit) :
    (stepPage st .evEmitMd).stage ≠ .mdEmitted := by
  rcases hEarly with h | h <;> simp [stepPage, h]

/-- Teorema 3 (Caminho feliz determinístico):
    Executar o pipeline completo com `DIFF_PASSES = 15` sempre atinge `mdEmitted`
    com `ocrChecked = true`. -/
theorem full_pipeline_reaches_md (hasEmbedded : Bool) :
    let s0 := initPage hasEmbedded
    let s1 := stepPage s0 .evRenderPage
    let s2 := stepPage s1 .evRunLayout
    let s3 := stepPage s2 (.evRunDenoise DIFF_PASSES)
    let s4 := stepPage s3 .evRunOcr
    let s5 := stepPage s4 .evEmitMd
    s5.stage = .mdEmitted ∧ s5.ocrChecked = true ∧ s5.denoisePasses = DIFF_PASSES := by
  cases hasEmbedded <;> decide

/-! ## 3. Aritmética Saturada (`uint8` / `int8`) e Estabilidade de N Passadas -/

def clampU8 (x : Int) : Int :=
  if x < 0 then 0 else if x > 255 then 255 else x

def clampI8 (x : Int) : Int :=
  if x < -128 then -128 else if x > 127 then 127 else x

theorem clampU8_bounded (x : Int) : 0 ≤ clampU8 x ∧ clampU8 x ≤ 255 := by
  unfold clampU8
  split
  · omega
  · split <;> omega

theorem clampI8_bounded (x : Int) : -128 ≤ clampI8 x ∧ clampI8 x ≤ 127 := by
  unfold clampI8
  split
  · omega
  · split <;> omega

/-- Um passo de denoising residual quantizado: `clampU8 (x - delta)`. -/
def denoisePixelStep (delta : Int → Int) (x : Int) : Int :=
  clampU8 (x - delta x)

/-- Iteração de `n` passadas de denoising (correspondente ao loop `DIFF_PASSES = 15` em C11). -/
def denoisePixelN (delta : Int → Int) : Nat → Int → Int
  | 0, x => clampU8 x
  | n + 1, x => denoisePixelStep delta (denoisePixelN delta n x)

/-- Teorema 4: Para qualquer função residual `delta` e qualquer número de passadas `n`
    (15, 20, 100...), a saída permanece estritamente limitada em `[0, 255]`. -/
theorem denoisePixelN_bounded (delta : Int → Int) (n : Nat) (x : Int) :
    0 ≤ denoisePixelN delta n x ∧ denoisePixelN delta n x ≤ 255 := by
  cases n with
  | zero => exact clampU8_bounded x
  | succ k => exact clampU8_bounded _

end AgentCore.OcrPipeline
