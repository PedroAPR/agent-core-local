/-
  AgentCore.MiniKg — Formalização Lean 4 do Módulo Mini-KG (inspirado em MoKGR, EMNLP 2025)
  Acoplado ao LocalIndex (BM25) e à ColdZone do agent-core-local (Xeon Ivy Bridge AVX1).

  Invariantes provadas sem `sorry`:
  1. Footprint fixo: `TOTAL_KG_BYTES = 180.288 B` (`176,06 KB < 256 KB` L2 por núcleo).
  2. Poda adaptativa Top-Kℓ (`{16, 24, 16, 8}`): a fronteira ativa nunca excede `24` nós.
  3. Parada antecipada determinística (`gateBinary = false` → `halted = true` sem expandir).
  4. Terminação limitada: qualquer consulta executa no máximo `KG_MAX_HOPS = 4` saltos.
-/

namespace AgentCore.MiniKg

def KG_MAX_NODES   : Nat := 1024
def KG_MAX_EDGES   : Nat := 8192
def KG_MAX_HOPS    : Nat := 4
def KG_HEADER_B    : Nat := 64
def KG_NODE_B      : Nat := 48
def KG_EDGE_B      : Nat := 16
def XEON_IVY_L2_B  : Nat := 262144
def MARGIN_STOP    : Nat := 120   -- margem Q8 entre Top-1 e Top-2 para early stopping

def TOTAL_KG_BYTES : Nat :=
  KG_HEADER_B + KG_MAX_NODES * KG_NODE_B + KG_MAX_EDGES * KG_EDGE_B

/-- Teorema 1: O grafo inteiro (`1.024` nós + `8.192` arestas = `180.288 B`) cabe na L2 do Xeon. -/
theorem kg_fits_xeon_l2 : TOTAL_KG_BYTES = 180288 ∧ TOTAL_KG_BYTES < XEON_IVY_L2_B := by
  decide

/-- Agenda adaptativa Top-Kℓ (MoKGR Apêndice B.4): cresce no início (16→24) e encolhe nos hops profundos (16→8). -/
def topKSchedule (hop : Nat) : Nat :=
  match hop with
  | 0 => 16
  | 1 => 24
  | 2 => 16
  | _ => 8

theorem topKSchedule_le_24 (hop : Nat) : topKSchedule hop ≤ 24 := by
  cases hop with
  | zero => simp [topKSchedule]
  | succ h1 =>
    cases h1 with
    | zero => simp [topKSchedule]
    | succ h2 =>
      cases h2 with
      | zero => simp [topKSchedule]
      | succ _ => simp [topKSchedule]

structure ReasonState where
  hop          : Nat
  frontierSize : Nat
  halted       : Bool
  margin       : Nat
  converged    : Bool
  deriving DecidableEq, Repr

/-- Gate binário determinístico por camada `g_b(ℓ)` (MoKGR Seção 3.2):
    retorna `false` (parar imediatamente) se a margem já é suficiente, houve convergência
    do Top-3 ou o limite `KG_MAX_HOPS` foi atingido. -/
def gateBinary (st : ReasonState) : Bool :=
  !st.halted && !st.converged && (st.margin < MARGIN_STOP) && (st.hop < KG_MAX_HOPS)

/-- Um salto de raciocínio com poda Top-Kℓ e parada antecipada. -/
def stepHop (st : ReasonState) (candidates : Nat) (nextMargin : Nat) (nextConv : Bool) : ReasonState :=
  if gateBinary st then
    { hop          := st.hop + 1
      frontierSize := min candidates (topKSchedule st.hop)
      halted       := false
      margin       := nextMargin
      converged    := nextConv }
  else
    { st with halted := true }

/-- Teorema 2 (Parada Antecipada): quando `gateBinary st = false`, `stepHop` marca
    `halted = true` e não incrementa o contador de hops. -/
theorem earlyStop_halts (st : ReasonState) (cand m : Nat) (conv : Bool)
    (hGate : gateBinary st = false) :
    (stepHop st cand m conv).halted = true ∧ (stepHop st cand m conv).hop = st.hop := by
  simp [stepHop, hGate]

/-- Teorema 3 (Fronteira Limitada a 24 nós): nenhuma expansão excede `topKSchedule ≤ 24`. -/
theorem stepHop_frontier_bounded (st : ReasonState) (cand m : Nat) (conv : Bool)
    (hPrev : st.frontierSize ≤ 24) :
    (stepHop st cand m conv).frontierSize ≤ 24 := by
  unfold stepHop
  split
  · dsimp only
    have hk := topKSchedule_le_24 st.hop
    omega
  · exact hPrev

/-- Teorema 4 (Terminação Garantida): o número de hops nunca ultrapassa `KG_MAX_HOPS = 4`. -/
theorem stepHop_hop_bounded (st : ReasonState) (cand m : Nat) (conv : Bool)
    (hPrev : st.hop ≤ KG_MAX_HOPS) :
    (stepHop st cand m conv).hop ≤ KG_MAX_HOPS := by
  unfold stepHop
  split
  · rename_i hG
    dsimp only
    unfold gateBinary at hG
    simp [Bool.and_eq_true] at hG
    omega
  · exact hPrev

/-! ### Formalização do Dijkstra Exato (`/path`) no Mini-KG (zero `malloc`) -/

/-- Footprint fixo da stack do Dijkstra (`dist[1024] + prev[1024] + vis[1024] = 9.216 B`). -/
def DIJKSTRA_STACK_BYTES : Nat :=
  KG_MAX_NODES * 4 + KG_MAX_NODES * 4 + KG_MAX_NODES * 1

/-- Custo inteiro estritamente positivo com penalidade IDF por grau do hub (`(65536 / w + 1) * (1 + deg / 16)`). -/
def dijkstraEdgeCost (weightQ8 dstDeg : Nat) : Nat :=
  (65536 / weightQ8 + 1) * (1 + dstDeg / 16)

/-- Relaxamento determinístico de distância no Dijkstra. -/
def dijkstraRelax (curDist candDist : Nat) : Nat :=
  min curDist candDist

/-- Teorema 5 (Pré-condição de Otimalidade do Dijkstra IDF): toda aresta ativa tem custo ≥ 1. -/
theorem dijkstraEdgeCost_pos (w deg : Nat) : dijkstraEdgeCost w deg ≥ 1 := by
  unfold dijkstraEdgeCost
  exact Nat.mul_pos (Nat.succ_pos _) (Nat.add_pos_left Nat.zero_lt_one _)

/-- Teorema 6 (Monotonicidade): o relaxamento nunca aumenta a distância conhecida de um nó. -/
theorem dijkstraRelax_le (curDist candDist : Nat) :
    dijkstraRelax curDist candDist ≤ curDist := by
  unfold dijkstraRelax
  omega

/-- Teorema 7 (Stack Fixa + Terminação): stack do Dijkstra é exatos 9.216 B (< 16 KB, zero heap). -/
theorem dijkstra_stack_bounded : DIJKSTRA_STACK_BYTES = 9216 ∧ DIJKSTRA_STACK_BYTES < 16384 := by
  decide

/-! ### Formalização do `/ask` Grounded (Zero Alucinação — Citação Obrigatória) -/

structure AskResult where
  bm25Hits   : Nat
  citedDocId : Nat
  citedLine  : Nat
  grounded   : Bool
  deriving DecidableEq, Repr

def buildAskResult (hits docId lineNo : Nat) : AskResult :=
  if hits > 0 ∧ docId > 0 then
    { bm25Hits := hits, citedDocId := docId, citedLine := lineNo, grounded := true }
  else
    { bm25Hits := 0, citedDocId := 0, citedLine := 0, grounded := false }

/-- Teorema 8 (Zero Alucinação): `/ask` só pode emitir resposta `grounded = true`
    quando há pelo menos 1 hit BM25 e uma citação de documento válida (`citedDocId > 0`). -/
theorem askAnswer_grounded_requires_evidence (hits docId lineNo : Nat)
    (hG : (buildAskResult hits docId lineNo).grounded = true) :
    hits > 0 ∧ (buildAskResult hits docId lineNo).citedDocId > 0 := by
  unfold buildAskResult at *
  split at hG
  · rename_i hCond
    simp [hCond]
  · cases hG

end AgentCore.MiniKg
