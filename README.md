# agent-core-local

Núcleo mínimo de agente persistente local em **C11 + AVX1** com especificação executável e provas formais em **Lean 4**, adaptador fino para **Telegram** e **serviços locais de Ingestão (deduplicação FNV-1a) + Busca BM25**, projetado para operação contínua em hardware local (**Intel Xeon E3-1270 v2** + **GTX 760 / `sm_30`**).

## Arquitetura Atual (MVP Completo: Trio Telegram + Ingestão + Busca BM25)

- **`contracts.h`**: Contratos SOA fixos em 16 bytes (`EventMsg`, `ActionMsg`) e slots de payload de 256 bytes (`PayloadSlot`), validados em tempo de compilação com `_Static_assert`.
- **`core_layout.h`**: `AgentArena` contígua (`HotZone` de 40.992 B com `payload_pool[64]` + `ColdZone` de 1.048.576 B; `AGENT_SCHEMA_VERSION = 2`) com alocador alinhado a 64 bytes (`agent_arena_alloc` via C11 `aligned_alloc`).
- **`step.c`**: `payload_put` / `payload_get` (anel fixo 1-based, zero `malloc`), roteador SOA em 1 salto (`route_event`), e `step_working` vetorizado em **AVX1 / VEX-encoded SSE4.1** (`-mavx -mno-avx2 -mno-fma`, **3,08× speedup**, divisão truncada para zero exata sem `AVX2`/`FMA`).
- **`checkpoint.c`**: Persistência atômica (`write` + `fsync` + `rename` + `fsync` no diretório pai) com verificação CRC32.
- **`local_index.h` / `local_index.c`**: Índice invertido local de capacidade fixa (`256` docs, `4.096` termos, `16.384` postings) com **deduplicação por hash FNV-1a**, ranking **BM25** (`k1=1.5, b=0.75`) e persistência atômica com CRC32 (`<snap>.idx`).
- **`telegram_adapter.h` / `telegram_adapter.c` / `agent_tg_cli.c` / `scripts/telegram_bridge.py`**: Parser/formatador C11 sem `malloc`, loop SOA de 1 salto ligando `/ingest` → `SVC_INGEST` → `EV_INGEST_DONE` → `ColdZone` e `/search` → `SVC_SEARCH` → `EV_SEARCH_DONE` → `ACT_TG_REPLY`, mais ponte Telegram em Python 3 puro (zero `pip`).
- **`lean/AgentCore/Core.lean`**: Especificação formal Schema v2 em **Lean 4.37.1** (`Int.tdiv` exato vs. C11 `/`) com provas sem `sorry` e teste diferencial bit a bit (`make diff-test`).

## Como compilar, testar e rodar o bot

```bash
git clone https://github.com/PedroAPR/agent-core-local.git
cd agent-core-local
make test        # Testes unitários C11 (AVX1) + persistência atômica + rejeição CRC32
make test-index  # Testes de deduplicação FNV-1a, ranking BM25 e CRC32 do índice
make test-tg     # Fluxo E2E completo (/status, /ingest, /search) com reinício persistente
make diff-test   # Compila Lean 4 (lake build) e valida C11 (AVX1) vs Lean 4 bit a bit
make bench       # Equivalência (4,096M células) + benchmark escalar vs AVX1 (3,08x)
make verify-isa  # Confirma via objdump que não há AVX2/FMA/AVX-512 em step_working
```

Para conectar a um bot real do Telegram:

```bash
TELEGRAM_BOT_TOKEN="..." TELEGRAM_ALLOWED_CHAT_ID="..." python3 scripts/telegram_bridge.py
```

## Progresso dos Marcos

- [x] **Passo 1**: Integrar `contracts.h` ao `core_layout.h` / `step.c` (`route_event` + `payload_pool` na `HotZone`).
- [x] **Passo 2**: Adaptador fino do Telegram (`telegram_adapter.c`, `agent_tg_cli.c` e `scripts/telegram_bridge.py`).
- [x] **MVP Ingestão + Busca BM25**: Índice invertido fixo (`local_index.c`) com deduplicação FNV-1a, ranking BM25, consolidação na `ColdZone` e persistência atômica CRC32.
- [x] **Passo 3**: Vetorização de `step_working` em AVX1 (`-mavx -mno-avx2 -mno-fma`, **3,08× speedup**, validado bit a bit contra Lean 4).
- [x] **Passo 5**: Espelho executável em Lean 4 + provas formais + teste diferencial bit a bit contra C11.
- [ ] **Passo 4**: Kernels PTX `sm_30` na GTX 760 apenas quando houver gargalo real medido.
