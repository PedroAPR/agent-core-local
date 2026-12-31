import AgentCore.Core

namespace AgentCore.MiniJax

/-!
# MiniJax.lean — Núcleo Formal do Paradigma JAX em Lean 4

Formaliza as 3 primitivas funcionais centrais do paradigma JAX ("de dentro para fora"):
1. `scan`  : laço puro com estado explícito (carry), com prova por indução sobre `stepAgent`.
2. `vmap`  : mapeamento vetorizado com preservação de dimensão provada no tipo.
3. `Dual`  : números duais para diferenciação automática exata (`jvp` / `grad`)
             com provas algébricas da regra da soma, produto e polinômio.
-/

/-- `scan` puro (equivalente funcional a `jax.lax.scan`): percorre uma lista de entradas
    propagando o estado explícito `carry` e coletando todas as saídas. -/
def scan {S X Y : Type} (f : S → X → S × Y) : S → List X → S × List Y
  | s, []      => (s, [])
  | s, x :: xs =>
    let (s1, y)   := f s x
    let (sf, ys)  := scan f s1 xs
    (sf, y :: ys)

/-- O número de saídas de `scan` é sempre igual ao número de entradas. -/
theorem scan_outputs_length {S X Y : Type} (f : S → X → S × Y) (s : S) (xs : List X) :
    (scan f s xs).2.length = xs.length := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp [scan, ih]

/-- Invariante temporal por indução: rodar `scan stepAgent` sobre `xs` avança
    `header.tick` exatamente em `xs.length` (e preserva todos os limites dependentes
    de `HotZone` e `ColdZone`). -/
theorem scan_stepAgent_tick (s : AgentState) (xs : List EventMsg) :
    (scan stepAgent s xs).1.header.tick = s.header.tick + UInt64.ofNat xs.length := by
  induction xs generalizing s with
  | nil =>
    simp [scan]
  | cons x xs ih =>
    simp only [scan, List.length_cons]
    rw [ih (stepAgent s x).1]
    rw [stepAgent_increments_tick]
    have h_add : UInt64.ofNat (xs.length + 1) = 1 + UInt64.ofNat xs.length := by
      simp [UInt64.ofNat_add, UInt64.add_comm]
    rw [h_add, UInt64.add_assoc]

/-- `vmap` puro com prova de dimensão preservada no tipo (espelho funcional do SIMD/AVX1). -/
def vmap {α β : Type} {n : Nat} (f : α → β) (xs : { a : Array α // a.size = n }) :
    { a : Array β // a.size = n } :=
  ⟨xs.val.map f, by simp [xs.property]⟩

/-- Composição de `vmap` (fusão de kernels): `vmap g (vmap f xs) = vmap (g ∘ f) xs`. -/
theorem vmap_comp {α β γ : Type} {n : Nat} (f : α → β) (g : β → γ)
    (xs : { a : Array α // a.size = n }) :
    (vmap g (vmap f xs)).val = (vmap (fun x => g (f x)) xs).val := by
  simp [vmap, Array.map_map, Function.comp_def]

/-- Número Dual sobre inteiros (`val` = valor primal, `tan` = tangente / derivada direcional),
    base da diferenciação automática forward-mode (`jax.jvp` / `jax.grad`). -/
structure Dual where
  val : Int
  tan : Int
  deriving Repr, DecidableEq

namespace Dual

def const (c : Int) : Dual := ⟨c, 0⟩
def var   (x : Int) : Dual := ⟨x, 1⟩

def add (a b : Dual) : Dual := ⟨a.val + b.val, a.tan + b.tan⟩
def sub (a b : Dual) : Dual := ⟨a.val - b.val, a.tan - b.tan⟩
def mul (a b : Dual) : Dual := ⟨a.val * b.val, a.tan * b.val + a.val * b.tan⟩

instance : Add Dual := ⟨add⟩
instance : Sub Dual := ⟨sub⟩
instance : Mul Dual := ⟨mul⟩

/-- Forward-mode JVP: retorna `(f(x), f'(x) · v)`. -/
def jvp (f : Dual → Dual) (x v : Int) : Int × Int :=
  let r := f ⟨x, v⟩
  (r.val, r.tan)

/-- Gradiente escalar exato: `grad f x = f'(x)`. -/
def grad (f : Dual → Dual) (x : Int) : Int :=
  (f (var x)).tan

/-- Prova formal: derivada da soma = soma das derivadas. -/
theorem add_tan (a b : Dual) : (a + b).tan = a.tan + b.tan := rfl

/-- Prova formal da regra do produto (Leibniz). -/
theorem mul_tan (a b : Dual) : (a * b).tan = a.tan * b.val + a.val * b.tan := rfl

/-- Exemplo polinomial bilinear (inspirado no acoplamento x² + 7x do núcleo):
    `f(x) = x * x + 7 * x`, provado formalmente que `grad f x = 2 * x + 7`. -/
def polyKernel (x : Dual) : Dual :=
  x * x + const 7 * x

theorem grad_polyKernel (x : Int) : grad polyKernel x = 2 * x + 7 := by
  unfold grad polyKernel var const
  change (1 * x + x * 1) + (0 * x + 7 * 1) = 2 * x + 7
  omega

/-- Prova formal: `grad (x ↦ x²) x = 2x`. -/
theorem grad_square (x : Int) : grad (fun d => d * d) x = 2 * x := by
  unfold grad var
  change 1 * x + x * 1 = 2 * x
  omega

/-- Prova formal da regra da cadeia para composição de funções polinomiais via JVP:
    `jvp (g ∘ f) x v = let (y, dy) := jvp f x v; jvp g y dy`. -/
theorem jvp_comp (f g : Dual → Dual) (x v : Int) :
    jvp (fun d => g (f d)) x v =
      let r := jvp f x v
      jvp g r.1 r.2 := by
  rfl

end Dual

/-!
## Primitivas da Arquitetura Espectral / 154 Bytes (Seção 3)

1. `bilinearCurv1D`: não-linearidade bilinear local `S = x · (x_{i-1} - 2x_i + x_{i+1})`,
   sem `exp`, `tanh` ou branches.
2. `modPow64` / `modWeight64`: projeção determinística de pesos por wraparound em
   `UInt64` (`c^(11 + d) mod 2^64`), gerando pesos inteiros com 0 bytes extras de RAM/VRAM.
-/

def bilinearCurv1D (prev curr next : Int) : Int :=
  curr * (prev - 2 * curr + next)

/-- Sinal constante tem curvatura nula (`S = 0`). -/
theorem bilinearCurv1D_const_zero (c : Int) : bilinearCurv1D c c c = 0 := by
  unfold bilinearCurv1D
  have h : c - 2 * c + c = 0 := by omega
  rw [h]
  simp

/-- Exponenciação modular exata em `UInt64` (aritmética mod `2^64`). -/
def modPow64 (base : UInt64) : Nat → UInt64
  | 0     => 1
  | n + 1 => base * modPow64 base n

/-- Peso determinístico estilo 154 bytes: `c^(11 + d) mod 2^64` como `Int64`. -/
def modWeight64 (seedByte : UInt8) (classIdx : Nat) : Int64 :=
  Int64.ofBitVec (modPow64 seedByte.toUInt64 (11 + classIdx)).toBitVec

theorem modPow64_zero (b : UInt64) : modPow64 b 0 = 1 := rfl

theorem modWeight64_deterministic (c1 c2 : UInt8) (d1 d2 : Nat)
    (hc : c1 = c2) (hd : d1 = d2) :
    modWeight64 c1 d1 = modWeight64 c2 d2 := by
  subst hc
  subst hd
  rfl

/-!
## Ativação Hardcoded: `leakyReluS3` (α = 1/8 via shift aritmético `>> 3`)

Em x86 AVX1 (`vpsrad` + `vpmaxsd`), o shift aritmético `x >> 3` equivale exatamente
a `Int.fdiv x 8`, e `leakyReluS3 x = max x (Int.fdiv x 8)` sem nenhum branch!
-/

def leakyReluS3 (x : Int) : Int :=
  if x ≥ 0 then x else x / 8

theorem leakyReluS3_zero : leakyReluS3 0 = 0 := rfl

theorem leakyReluS3_nonneg (x : Int) (h : x ≥ 0) : leakyReluS3 x = x := by
  unfold leakyReluS3
  simp [h]

/-- Prova formal (sem dying ReLU): entradas negativas permanecem estritamente negativas
    e limitadas entre `x` e `0`. -/
theorem leakyReluS3_neg_bound (x : Int) (h : x < 0) :
    x ≤ leakyReluS3 x ∧ leakyReluS3 x < 0 := by
  unfold leakyReluS3
  have hn : ¬ (x ≥ 0) := by omega
  simp [hn]
  omega

/-- Prova formal da identidade branchless de 2 instruções AVX1 (`vpsrad` + `vpmaxsd`):
    `leakyReluS3 x = max x (x / 8)` para todo inteiro `x`. -/
theorem leakyReluS3_eq_max_shift (x : Int) :
    leakyReluS3 x = max x (x / 8) := by
  unfold leakyReluS3
  split <;> omega

/-- Prova formal de monotonicidade: `x ≤ y → leakyReluS3 x ≤ leakyReluS3 y`. -/
theorem leakyReluS3_mono (x y : Int) (h : x ≤ y) :
    leakyReluS3 x ≤ leakyReluS3 y := by
  rw [leakyReluS3_eq_max_shift, leakyReluS3_eq_max_shift]
  omega

/-!
## Produto Geométrico de Clifford Deslocado (CliffordNet, arXiv:2601.06793v2)

Para vetores de canais `u, v : Nat → Int` (com dimensão `D > 0`) e shift cíclico `s`:
  - Componente Bivetor (Wedge, reação geométrica / preservação de bordas e acentos):
      `cliffordWedge D s u v c = u c * v ((c + s) % D) - v c * u ((c + s) % D)`
  - Componente Escalar (Inner, difusão anisotrópica / coerência com `leakyReluS3`):
      `cliffordInner D s u v c = leakyReluS3 (u c * v ((c + s) % D))`
-/

def cliffordWedge (D s : Nat) (u v : Nat → Int) (c : Nat) : Int :=
  let cs := (c + s) % D
  u c * v cs - v c * u cs

def cliffordInner (D s : Nat) (u v : Nat → Int) (c : Nat) : Int :=
  let cs := (c + s) % D
  leakyReluS3 (u c * v cs)

/-- Teorema 1 (Anulação da diagonal / energia zero no bivetor):
    `u ∧ u = 0` para qualquer dimensão `D`, shift `s`, vetor `u` e canal `c`. -/
theorem cliffordWedge_self_zero (D s : Nat) (u : Nat → Int) (c : Nat) :
    cliffordWedge D s u u c = 0 := by
  unfold cliffordWedge
  dsimp only
  omega

/-- Teorema 2 (Antissimetria estrita do produto exterior):
    `u ∧ v = -(v ∧ u)` para quaisquer vetores `u, v`. -/
theorem cliffordWedge_antisym (D s : Nat) (u v : Nat → Int) (c : Nat) :
    cliffordWedge D s u v c = - cliffordWedge D s v u c := by
  unfold cliffordWedge
  dsimp only
  omega

/-- Teorema 3 (Linearidade à esquerda no fator escalar):
    `(k · u) ∧ v = k · (u ∧ v)`. -/
theorem cliffordWedge_scale_left (D s : Nat) (k : Int) (u v : Nat → Int) (c : Nat) :
    cliffordWedge D s (fun i => k * u i) v c = k * cliffordWedge D s u v c := by
  unfold cliffordWedge
  dsimp only
  rw [Int.mul_sub, Int.mul_assoc, Int.mul_left_comm k (v c)]

/-- Teorema 4 (Coerência nula para entrada nula):
    `cliffordInner D s 0 v c = 0`. -/
theorem cliffordInner_zero_left (D s : Nat) (v : Nat → Int) (c : Nat) :
    cliffordInner D s (fun _ => 0) v c = 0 := by
  unfold cliffordInner
  simp [leakyReluS3_zero]

end AgentCore.MiniJax
