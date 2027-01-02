import AgentCore.Core
import AgentCore.MiniJax
import AgentCore.OcrPipeline
import AgentCore.MiniKg
import AgentCore.DeltaPc
import AgentCore.SafetyAndCost
import AgentCore.MiniEtr
import AgentCore.PtbrLexicon

open AgentCore

def hashWorkingState (ws : { a : Array Int16 // a.size = STATE_DIM }) : UInt32 :=
  ws.val.foldl (fun h x =>
    let u  := x.toBitVec.toNat
    let lo := UInt32.ofNat (u &&& 0xFF)
    let hi := UInt32.ofNat ((u >>> 8) &&& 0xFF)
    let h1 := (h ^^^ lo) * 16777619
    (h1 ^^^ hi) * 16777619
  ) 2166136261

def hex8 (v : UInt32) : String :=
  let digits := "0123456789abcdef".toList
  let rec go (n : Nat) (acc : String) : String :=
    match n with
    | 0 => acc
    | k + 1 =>
      let shift := UInt32.ofNat (k * 4)
      let nib := ((v >>> shift) &&& 0xF).toNat
      let ch := digits.getD nib '0'
      go k (acc.push ch)
  go 8 ""

def main : IO Unit := do
  let events : Array EventMsg := #[
    { timestamp := 1000, kind := EV_TG_CMD_STATUS,     flags := 0, payloadRef := 0 },
    { timestamp := 1001, kind := EV_TG_CMD_INGEST,     flags := 0, payloadRef := 1 },
    { timestamp := 1002, kind := EV_INGEST_DONE,       flags := 0, payloadRef := 42 },
    { timestamp := 1003, kind := EV_INGEST_DONE,       flags := 0, payloadRef := 0 },
    { timestamp := 1004, kind := EV_TG_CMD_SEARCH,     flags := 0, payloadRef := 2 },
    { timestamp := 1005, kind := EV_SEARCH_DONE,       flags := 0, payloadRef := 3 },
    { timestamp := 1006, kind := EV_INGEST_FILE_FOUND, flags := 0, payloadRef := 999 },
    { timestamp := 1007, kind := EV_GENERIC,           flags := 0, payloadRef := 500 },
    { timestamp := 1008, kind := EV_GENERIC,           flags := 0, payloadRef := 900 },
    { timestamp := 1009, kind := EV_GENERIC,           flags := 0, payloadRef := 1023 },
    { timestamp := 1010, kind := EV_GENERIC,           flags := 0, payloadRef := 1023 },
    { timestamp := 1011, kind := EV_GENERIC,           flags := 0, payloadRef := 1023 },
    { timestamp := 1012, kind := EV_GENERIC,           flags := 0, payloadRef := 1023 },
    { timestamp := 1013, kind := EV_GENERIC,           flags := 0, payloadRef := 1023 },
    { timestamp := 1014, kind := EV_GENERIC,           flags := 0, payloadRef := 1023 },
    { timestamp := 1015, kind := EV_TG_CMD_STATUS,     flags := 0, payloadRef := 0 }
  ]
  let mut st := initState
  for ev in events do
    let (st', act) := stepAgent st ev
    st := st'
    let energy := stateEnergy st.hot.workingState
    let wsHash := hashWorkingState st.hot.workingState
    IO.println s!"tick={st.header.tick} act={act.kind} svc={act.targetSvc} ref={act.payloadRef} aux={act.aux} res={act.reserved} cold={st.header.coldUsed} head={st.hot.ringHead} cnt={st.hot.ringCount} energy={energy} hash={hex8 wsHash}"
