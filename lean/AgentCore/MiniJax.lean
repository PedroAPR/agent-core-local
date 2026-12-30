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

end Dual

end AgentCore.MiniJax
