# agent-core-local

Núcleo mínimo de agente persistente local em **C11 + AVX1** com especificação executável e provas formais em **Lean 4** e adaptador fino de borda para **Telegram**, projetado para operação contínua em hardware local (**Intel Xeon E3-1270 v2** + **GTX 760 / `sm_30`**), sem alocação dinâmica no loop principal e sem ponteiros crus na persistência.

## Arquitetura Atual (Passos 1, 2, 3 e 5 Concluídos)

- **`contracts.h`**: Contratos SOA fixos em 16 bytes (`EventMsg`, `ActionMsg`) e slots de payload de 256 bytes (`PayloadSlot`), validados em tempo de compilação com `_Static_assert`.
- **`core_layout.h`**: `AgentArena` contígua (`HotZone` de 40.992 B com `payload_pool[64]` + `ColdZone` de 1.048.576 B; `AGENT_SCHEMA_VERSION = 2`) com alocador alinhado a 64 bytes (`agent_arena_alloc` via C11 `aligned_alloc`).
- **`step.c`**: `payload_put` / `payload_get` (anel fixo 1-based, zero `malloc`), roteador SOA em 1 salto (`route_event`), e `step_working` vetorizado em **AVX1 / VEX-encoded SSE4.1** (`-mavx -mno-avx2 -mno-fma`, 8 células `int16` por iteração, divisão truncada para zero exata sem `AVX2`/`FMA`, com fallback escalar automático).
- **`checkpoint.c`**: Persistência atômica (`write` + `fsync` + `rename` + `fsync` no diretório pai) com verificação de integridade CRC32 e limites da `HotZone`.
- **`telegram_adapter.h` / `telegram_adapter.c` / `agent_tg_cli.c`**: Parser e formatador C11 sem `malloc` (`/status`, `/ingest <arg>`, `/search <arg>`, aceitando `@BotName` e barrando payloads > 254 B via `ACT_ALERT`) + daemon stdio persistente (`./agent_tg_cli`).
- **`scripts/telegram_bridge.py`**: Borda de rede ultra-fina em Python 3 puro (zero `pip`, apenas `urllib.request`), com long-polling da Bot API e filtro por `TELEGRAM_ALLOWED_CHAT_ID`.
- **`lean/AgentCore/Core.lean`**: Especificação formal Schema v2 em **Lean 4.37.1** (`Int.tdiv` exato vs. C11 `/`) com provas sem `sorry` e limites garantidos por tipos dependentes.

## Como compilar, testar e rodar o bot

```bash
git clone https://github.com/PedroAPR/agent-core-local.git
cd agent-core-local
make test        # Testes unitários C11 (AVX1) + persistência atômica + rejeição CRC32
make test-tg     # Testes do adaptador Telegram + persistência E2E entre reinícios
make diff-test   # Compila Lean 4 (lake build) e valida C11 (AVX1) vs Lean 4 bit a bit
make bench       # Equivalência (4,096M células) + benchmark escalar vs AVX1 (3,08x)
make verify-isa  # Confirma via objdump que não há AVX2/FMA/AVX-512 em step_working
```

Para conectar a um bot real do Telegram (no PC ou servidor):

```bash
TELEGRAM_BOT_TOKEN="..." TELEGRAM_ALLOWED_CHAT_ID="..." python3 scripts/telegram_bridge.py
```

## Progresso dos Marcos

- [x] **Passo 1**: Integrar `contracts.h` ao `core_layout.h` / `step.c` (`route_event` + `payload_pool` na `HotZone`).
- [x] **Passo 2**: Adaptador fino do Telegram (`telegram_adapter.c`, `agent_tg_cli.c` e `scripts/telegram_bridge.py` sem dependências).
- [x] **Passo 3**: Vetorização de `step_working` em AVX1 (`-mavx -mno-avx2 -mno-fma`, **3,08× speedup**, validado bit a bit contra Lean 4).
- [x] **Passo 5**: Espelho executável em Lean 4 + provas formais + teste diferencial bit a bit contra C11.
- [ ] **Passo 4**: Kernels PTX `sm_30` na GTX 760 apenas quando houver gargalo real medido.
