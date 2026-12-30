namespace AgentCore

def MAGIC              : UInt64 := 0x31303030544E4741 -- "AGNT0001"
def SCHEMA_VERSION     : UInt32 := 2                  -- Schema v2: EventMsg + payload_pool
def EVENT_RING_CAP     : Nat    := 1024
def STATE_DIM          : Nat    := 4096
def COLD_ENTRY_CAP     : Nat    := 65536
def PAYLOAD_SLOTS      : Nat    := 64
def PAYLOAD_MAX_DATA   : Nat    := 254
def PAYLOAD_REF_NONE   : UInt32 := 0

def SAT_MAX            : Int    := 32767
def CONSOLIDATE_THRESH : Nat    := 4096 * 4000
def ALERT_THRESH       : Nat    := 4096 * 20000

-- ServiceId (contracts.h)
def SVC_ORCHESTRATOR : UInt16 := 0
def SVC_TELEGRAM     : UInt16 := 1
def SVC_INGEST       : UInt16 := 2
def SVC_SEARCH       : UInt16 := 3

-- EventKind (contracts.h)
def EV_GENERIC           : UInt16 := 0x0000
def EV_TG_CMD_STATUS     : UInt16 := 0x0101
def EV_TG_CMD_INGEST     : UInt16 := 0x0102
def EV_TG_CMD_SEARCH     : UInt16 := 0x0103
def EV_INGEST_FILE_FOUND : UInt16 := 0x0201
def EV_INGEST_DONE       : UInt16 := 0x0202
def EV_SEARCH_DONE       : UInt16 := 0x0301

-- ActionKind (contracts.h)
def ACT_NOOP           : UInt16 := 0
def ACT_TG_REPLY       : UInt16 := 1
def ACT_INGEST_ENQUEUE : UInt16 := 2
def ACT_SEARCH_ENQUEUE : UInt16 := 3
def ACT_CONSOLIDATE    : UInt16 := 4
def ACT_ALERT          : UInt16 := 5

structure SnapshotHeader where
  magic         : UInt64 := MAGIC
  schemaVersion : UInt32 := SCHEMA_VERSION
  flags         : UInt32 := 0
  tick          : UInt64 := 0
  hotOffset     : UInt64 := 64
  hotSize       : UInt64 := 40992
  coldOffset    : UInt64 := 41088
  coldUsed      : UInt64 := 0
  checksum      : UInt32 := 0
  reserved      : UInt32 := 0
  deriving Repr, DecidableEq

structure EventMsg where
  timestamp  : UInt64 := 0
  kind       : UInt16 := EV_GENERIC
  flags      : UInt16 := 0
  payloadRef : UInt32 := PAYLOAD_REF_NONE
  deriving Repr, DecidableEq

structure ActionMsg where
  kind       : UInt16 := ACT_NOOP
  targetSvc  : UInt16 := SVC_ORCHESTRATOR
  payloadRef : UInt32 := PAYLOAD_REF_NONE
  aux        : UInt32 := 0
  reserved   : UInt32 := 0
  deriving Repr, DecidableEq

structure PayloadSlot where
  data  : ByteArray := ByteArray.empty
  h_len : data.size ≤ PAYLOAD_MAX_DATA := by simp [PAYLOAD_MAX_DATA]

structure HotZone where
  ringHead     : Nat
  ringCount    : Nat
  payloadHead  : Nat
  h_head       : ringHead < EVENT_RING_CAP
  h_count      : ringCount ≤ EVENT_RING_CAP
  h_phead      : payloadHead < PAYLOAD_SLOTS
  events       : { a : Array EventMsg // a.size = EVENT_RING_CAP }
  workingState : { a : Array Int16 // a.size = STATE_DIM }
  payloadPool  : { a : Array PayloadSlot // a.size = PAYLOAD_SLOTS }

structure ColdEntry where
  tick   : UInt64
  tag    : UInt32
  weight : Int32
  deriving Repr, DecidableEq

structure ColdZone where
  entries : Array ColdEntry
  h_cap   : entries.size ≤ COLD_ENTRY_CAP

structure AgentState where
  header : SnapshotHeader
  hot    : HotZone
  cold   : ColdZone

def initState : AgentState :=
  { header := {}
    hot :=
      { ringHead     := 0
        ringCount    := 0
        payloadHead  := 0
        h_head       := by decide
        h_count      := by decide
        h_phead      := by decide
        events       := ⟨Array.replicate EVENT_RING_CAP {}, by simp⟩
        workingState := ⟨Array.replicate STATE_DIM 0, by simp⟩
        payloadPool  := ⟨Array.replicate PAYLOAD_SLOTS {}, by simp⟩ }
    cold :=
      { entries := #[]
        h_cap   := by decide } }

def payloadRefValid (ref : UInt32) : Bool :=
  ref ≥ 1 && ref.toNat ≤ PAYLOAD_SLOTS

def clamp16 (x : Int) : Int :=
  if x > SAT_MAX then SAT_MAX
  else if x < -SAT_MAX then -SAT_MAX
  else x

theorem clamp16_bounded (x : Int) :
    -SAT_MAX ≤ clamp16 x ∧ clamp16 x ≤ SAT_MAX := by
  unfold clamp16 SAT_MAX
  split <;> try split
  all_goals omega

def eventStimulus (ev : EventMsg) (i : Nat) : Int :=
  let mask := (ev.kind.toNat + i) % 2
  let mag  := Int.ofNat (ev.payloadRef.toNat % 1024)
  if mask == 0 then mag else -mag

-- Usa Int.tdiv (truncamento para zero) para coincidir bit a bit com `/` em C11
def stepCell (self neighbor stim : Int) : Int :=
  let decayed := Int.tdiv (self * 7) 8
  let gated   := Int.tdiv (self * neighbor) 32768
  clamp16 (decayed + gated + stim)

theorem stepCell_bounded (self neighbor stim : Int) :
    -SAT_MAX ≤ stepCell self neighbor stim ∧ stepCell self neighbor stim ≤ SAT_MAX := by
  unfold stepCell
  exact clamp16_bounded _

def stepWorking
    (ws : { a : Array Int16 // a.size = STATE_DIM })
    (ev : EventMsg)
    : { a : Array Int16 // a.size = STATE_DIM } :=
  let next := Array.ofFn (n := STATE_DIM) fun i =>
    let j     := (i.val + 1) % STATE_DIM
    let self  := (ws.val[i.val]'(by rw [ws.property]; exact i.isLt)).toInt
    let neigh := (ws.val[j]'(by rw [ws.property]; exact Nat.mod_lt _ (by decide))).toInt
    let stim  := eventStimulus ev i.val
    Int16.ofInt (stepCell self neigh stim)
  ⟨next, by simp [next]⟩

def stateEnergy (ws : { a : Array Int16 // a.size = STATE_DIM }) : Nat :=
  ws.val.foldl (fun acc x => acc + x.toInt.natAbs) 0

def pushEvent (hot : HotZone) (ev : EventMsg)
    (newWs : { a : Array Int16 // a.size = STATE_DIM }) : HotZone :=
  let nextHead  := (hot.ringHead + 1) % EVENT_RING_CAP
  let nextCount := min EVENT_RING_CAP (hot.ringCount + 1)
  let updated   := hot.events.val.set hot.ringHead ev (by rw [hot.events.property]; exact hot.h_head)
  { hot with
      ringHead     := nextHead
      ringCount    := nextCount
      h_head       := Nat.mod_lt _ (by decide)
      h_count      := Nat.min_le_left _ _
      events       := ⟨updated, by simp [updated, hot.events.property]⟩
      workingState := newWs }

def coldAppend (cold : ColdZone) (tick : UInt64) (tag : UInt32) (weight : Int32)
    : (ColdZone × Bool) :=
  if h : cold.entries.size < COLD_ENTRY_CAP then
    let entry : ColdEntry := { tick := tick, tag := tag, weight := weight }
    let arr := cold.entries.push entry
    (⟨arr, by simp [arr]; omega⟩, true)
  else
    (cold, false)

def routeEvent (cold : ColdZone) (ev : EventMsg) (nextTick : UInt64)
    : (ColdZone × ActionMsg) :=
  if ev.kind == EV_TG_CMD_STATUS then
    (cold,
     { kind       := ACT_TG_REPLY
       targetSvc  := SVC_TELEGRAM
       payloadRef := PAYLOAD_REF_NONE
       aux        := UInt32.ofNat cold.entries.size
       reserved   := nextTick.toUInt32 })
  else if ev.kind == EV_TG_CMD_INGEST || ev.kind == EV_INGEST_FILE_FOUND then
    if payloadRefValid ev.payloadRef then
      (cold,
       { kind       := ACT_INGEST_ENQUEUE
         targetSvc  := SVC_INGEST
         payloadRef := ev.payloadRef })
    else
      (cold,
       { kind       := ACT_ALERT
         targetSvc  := SVC_TELEGRAM
         payloadRef := PAYLOAD_REF_NONE
         aux        := ev.kind.toUInt32 })
  else if ev.kind == EV_TG_CMD_SEARCH then
    if payloadRefValid ev.payloadRef then
      (cold,
       { kind       := ACT_SEARCH_ENQUEUE
         targetSvc  := SVC_SEARCH
         payloadRef := ev.payloadRef })
    else
      (cold,
       { kind       := ACT_ALERT
         targetSvc  := SVC_TELEGRAM
         payloadRef := PAYLOAD_REF_NONE
         aux        := ev.kind.toUInt32 })
  else if ev.kind == EV_INGEST_DONE then
    if ev.payloadRef != PAYLOAD_REF_NONE then
      let (c2, ok) := coldAppend cold nextTick ev.kind.toUInt32 (Int32.ofInt (Int.ofNat ev.payloadRef.toNat))
      if ok then
        (c2,
         { kind       := ACT_CONSOLIDATE
           targetSvc  := SVC_ORCHESTRATOR
           payloadRef := ev.payloadRef
           aux        := UInt32.ofNat c2.entries.size })
      else
        (cold,
         { kind       := ACT_ALERT
           targetSvc  := SVC_TELEGRAM
           payloadRef := ev.payloadRef
           aux        := ev.kind.toUInt32 })
    else
      (cold,
       { kind       := ACT_ALERT
         targetSvc  := SVC_TELEGRAM
         payloadRef := ev.payloadRef
         aux        := ev.kind.toUInt32 })
  else if ev.kind == EV_SEARCH_DONE then
    (cold,
     { kind       := ACT_TG_REPLY
       targetSvc  := SVC_TELEGRAM
       payloadRef := ev.payloadRef })
  else
    (cold, {})

def stepAgent (s : AgentState) (ev : EventMsg) : (AgentState × ActionMsg) :=
  let newTick := s.header.tick + 1
  let newWs   := stepWorking s.hot.workingState ev
  let newHot  := pushEvent s.hot ev newWs
  let (c1, act1) := routeEvent s.cold ev newTick
  let (newCold, finalAct) :=
    if act1.kind == ACT_NOOP then
      let energy := stateEnergy newWs
      let energyU32 := UInt32.ofNat energy
      if energy ≥ ALERT_THRESH then
        (c1, { act1 with kind := ACT_ALERT, targetSvc := SVC_TELEGRAM, aux := energyU32 })
      else if energy ≥ CONSOLIDATE_THRESH then
        let (c2, ok) := coldAppend c1 newTick ev.kind.toUInt32 (Int32.ofInt (Int.ofNat energy))
        if ok then
          (c2, { act1 with kind := ACT_CONSOLIDATE, targetSvc := SVC_ORCHESTRATOR, aux := energyU32 })
        else
          (c1, { act1 with kind := ACT_ALERT, targetSvc := SVC_TELEGRAM, aux := energyU32 })
      else
        (c1, { act1 with aux := energyU32 })
    else
      (c1, act1)
  let newHeader : SnapshotHeader :=
    { s.header with
        tick     := newTick
        coldUsed := UInt64.ofNat newCold.entries.size }
  ({ header := newHeader, hot := newHot, cold := newCold }, finalAct)

-- Provas de contrato do Schema v2
theorem stepAgent_increments_tick (s : AgentState) (ev : EventMsg) :
    (stepAgent s ev).1.header.tick = s.header.tick + 1 := by
  rfl

theorem routeEvent_status_always_replies (cold : ColdZone) (ev : EventMsg) (t : UInt64)
    (h : ev.kind = EV_TG_CMD_STATUS) :
    (routeEvent cold ev t).2.kind = ACT_TG_REPLY ∧
    (routeEvent cold ev t).2.targetSvc = SVC_TELEGRAM ∧
    (routeEvent cold ev t).2.payloadRef = PAYLOAD_REF_NONE := by
  unfold routeEvent
  simp [h]

theorem routeEvent_ingest_invalid_alerts (cold : ColdZone) (ev : EventMsg) (t : UInt64)
    (hk : ev.kind = EV_TG_CMD_INGEST) (hr : payloadRefValid ev.payloadRef = false) :
    (routeEvent cold ev t).2.kind = ACT_ALERT ∧
    (routeEvent cold ev t).2.targetSvc = SVC_TELEGRAM := by
  unfold routeEvent
  simp [hk, hr, EV_TG_CMD_INGEST, EV_TG_CMD_STATUS]

end AgentCore
