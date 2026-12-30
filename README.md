# agent-core-local

Núcleo mínimo de agente persistente local em **C11** com especificação executável e provas formais em **Lean 4**, projetado para operação contínua em hardware local (**Intel Xeon E3-1270 v2** + **GTX 760 / `sm_30`**), sem alocação dinâmica no loop principal e sem ponteiros crus na persistência.

## Arquitetura Atual (Marco 1 + Espelho Lean 4)

- **`contracts.h`**: Contratos SOA fixos em 16 bytes (`EventMsg`, `ActionMsg`) e slots de payload de 256 bytes (`PayloadSlot`), validados em tempo de compilação com `_Static_assert`.
- **`core_layout.h`**: `AgentArena` contígua (`HotZone` de 40.992 B com `payload_pool[64]` + `ColdZone` de 1.048.576 B; `AGENT_SCHEMA_VERSION = 2`).
- **`step.c`**: `payload_put` / `payload_get` (anel fixo 1-based, zero `malloc`), roteador SOA em 1 salto (`route_event`) e transição discreta (`step_working` / `step_agent`).
- **`checkpoint.c`**: Persistência atômica (`write` + `fsync` + `rename` + `fsync` no diretório pai) com verificação de integridade CRC32 e limites da `HotZone`.
- **`lean/AgentCore/Core.lean`**: Especificação formal Schema v2 em **Lean 4.37.1** (usando `Int.tdiv` para semântica exata de divisão inteira do C11) com provas sem `sorry` (`clamp16_bounded`, `stepCell_bounded`, `stepAgent_increments_tick`, `routeEvent_status_always_replies`, `routeEvent_ingest_invalid_alerts`) e tipos dependentes garantindo os limites de `HotZone` e `ColdZone`.
- **`diff_test.c` + `lean/Main.lean`**: Teste diferencial automatizado (`make diff-test`) comprovando equivalência **bit a bit** entre o executável Lean 4 e o binário C11 (hash FNV-1a das 4.096 células `Int16`, `ActionMsg`, energia, `ColdZone` e ring buffer ao longo de 16 ticks).

## Como compilar e testar

```bash
git clone https://github.com/PedroAPR/agent-core-local.git
cd agent-core-local
make test       # Testes unitários C11 + persistência atômica + rejeição CRC32
make diff-test  # Compila Lean 4 (lake build) e valida C11 vs Lean 4 bit a bit
```

## Progresso dos Marcos

- [x] **Passo 1**: Integrar `contracts.h` ao `core_layout.h` / `step.c` (`route_event` + `payload_pool` na `HotZone`).
- [x] **Passo 5 (adiantado na arquitetura online)**: Espelho executável em Lean 4 + provas formais + teste diferencial bit a bit contra C11.
- [ ] **Passo 2**: Adaptador fino do Telegram (borda de rede convertendo comandos em `EventMsg`).
- [ ] **Passo 3**: Vetorização de `step_working` em AVX1 (`-mavx -mno-avx2 -mno-fma`) para o Xeon Ivy Bridge.
- [ ] **Passo 4**: Kernels PTX `sm_30` na GTX 760 apenas quando houver gargalo real medido.
