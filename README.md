# agent-core-local

Núcleo mínimo de agente persistente local em **C11 + AVX1** com especificação executável e provas formais em **Lean 4**, projetado para operação contínua em hardware local (**Intel Xeon E3-1270 v2** + **GTX 760 / `sm_30`**), sem alocação dinâmica no loop principal e sem ponteiros crus na persistência.

## Arquitetura Atual (Marco 1 + Lean 4 + AVX1 Ivy Bridge)

- **`contracts.h`**: Contratos SOA fixos em 16 bytes (`EventMsg`, `ActionMsg`) e slots de payload de 256 bytes (`PayloadSlot`), validados em tempo de compilação com `_Static_assert`.
- **`core_layout.h`**: `AgentArena` contígua (`HotZone` de 40.992 B com `payload_pool[64]` + `ColdZone` de 1.048.576 B; `AGENT_SCHEMA_VERSION = 2`) com alocador alinhado a 64 bytes (`agent_arena_alloc` via C11 `aligned_alloc`).
- **`step.c`**: `payload_put` / `payload_get` (anel fixo 1-based, zero `malloc`), roteador SOA em 1 salto (`route_event`), e `step_working` vetorizado em **AVX1 / VEX-encoded SSE4.1** (`-mavx -mno-avx2 -mno-fma`, 8 células `int16` por iteração, divisão truncada para zero exata sem `AVX2`/`FMA`, com fallback escalar automático).
- **`checkpoint.c`**: Persistência atômica (`write` + `fsync` + `rename` + `fsync` no diretório pai) com verificação de integridade CRC32 e limites da `HotZone`.
- **`lean/AgentCore/Core.lean`**: Especificação formal Schema v2 em **Lean 4.37.1** (`Int.tdiv` exato vs. C11 `/`) com provas sem `sorry` e limites garantidos por tipos dependentes.
- **`diff_test.c` + `lean/Main.lean` + `bench_avx1.c`**: Validação diferencial bit a bit (`make diff-test`), benchmark escalar vs. AVX1 (**3,08× speedup**, `2,18 µs/tick` para 4.096 células) e auditoria de ISA via `objdump` (`make verify-isa`).

## Como compilar e testar

```bash
git clone https://github.com/PedroAPR/agent-core-local.git
cd agent-core-local
make test        # Testes unitários C11 (AVX1) + persistência atômica + rejeição CRC32
make diff-test   # Compila Lean 4 (lake build) e valida C11 (AVX1) vs Lean 4 bit a bit
make bench       # Equivalência (4,096M células) + benchmark escalar vs AVX1
make verify-isa  # Confirma via objdump que não há AVX2/FMA/AVX-512 em step_working
```

## Progresso dos Marcos

- [x] **Passo 1**: Integrar `contracts.h` ao `core_layout.h` / `step.c` (`route_event` + `payload_pool` na `HotZone`).
- [x] **Passo 3**: Vetorização de `step_working` em AVX1 (`-mavx -mno-avx2 -mno-fma`, **3,08× speedup**, 0 divergências em 4,096M células e validado bit a bit contra Lean 4).
- [x] **Passo 5**: Espelho executável em Lean 4 + provas formais + teste diferencial bit a bit contra C11.
- [ ] **Passo 2**: Adaptador fino do Telegram (borda de rede convertendo comandos em `EventMsg`).
- [ ] **Passo 4**: Kernels PTX `sm_30` na GTX 760 apenas quando houver gargalo real medido.
