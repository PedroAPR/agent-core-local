# agent-core-local

Núcleo mínimo de agente persistente local em **C11 + AVX1** com especificação executável e provas formais em **Lean 4**, adaptador fino para **Telegram**, **serviços locais de Ingestão (deduplicação FNV-1a) + Busca BM25** e **Watcher automático de pasta + Watchdog silencioso**, projetado para operação contínua em hardware local (**Intel Xeon E3-1270 v2** + **GTX 760 / `sm_30`**).

## Arquitetura Atual (Todos os 5 Serviços do MVP Operacionais)

1. **Orquestrador (`contracts.h`, `core_layout.h`, `step.c`, `checkpoint.c`):**
   - Contratos SOA fixos em 16 B (`EventMsg`, `ActionMsg`), `PayloadSlot` de 256 B (`payload_pool[64]`), `AgentArena` alinhada a 64 B (`aligned_alloc`), `step_working` em **AVX1 / VEX-encoded SSE4.1** (`-mavx -mno-avx2 -mno-fma`, **3,08× speedup**) e persistência atômica com **CRC32**.
2. **Conector Telegram (`telegram_adapter.h/.c`, `agent_tg_cli.c`, `scripts/telegram_bridge.py`):**
   - Parser/formatador C11 zero-`malloc`, loop SOA de 1 salto e ponte Python 3 stdlib (zero `pip`) com whitelist por `TELEGRAM_ALLOWED_CHAT_ID`.
3. **Ingestão de Documentos (`local_index.h/.c`):**
   - Deduplicação por hash **FNV-1a 32-bit**, tokenização e consolidação automática na `ColdZone`.
4. **Índice e Busca Local (`local_index.h/.c`):**
   - Índice invertido de capacidade fixa (`256` docs, `4.096` termos, `16.384` postings), ranking **BM25 (`k1=1.5, b=0.75`)** e persistência atômica CRC32 (`<snap>.idx`).
5. **Watcher de Pasta + Watchdog Silencioso (`agent_watcher.c` + `scripts/gdrive_inbox_sync.py`):**
   - Varre uma pasta inbox emitindo `EV_INGEST_FILE_FOUND` → `ACT_INGEST_ENQUEUE` → `EV_INGEST_DONE` (pula duplicados automaticamente), suporta `--once` e `--daemon <dir> <snap> <interval_sec>`, e roda watchdog silencioso de integridade CRC32 + alerta de capacidade (`>90%`).
   - `scripts/gdrive_inbox_sync.py`: ponte zero-dependência para `Hub_IA/00_Caixa_de_Entrada/` via CLI `gdrive` (exporta Google Docs/Sheets/Slides, baixa `.txt`/`.md`/`.c`/`.h`/`.lean`, cache por `(file_id, modifiedTime)` e backoff exponencial contra 403 `RATE_LIMIT_EXCEEDED`).
6. **Espelho Formal Lean 4 + Mini-JAX (`lean/AgentCore/Core.lean`, `lean/AgentCore/MiniJax.lean`, `lean/Main.lean`):**
   - Provas sem `sorry` (`clamp16_bounded`, `stepCell_bounded`, `scan_stepAgent_tick`, `vmap_comp`, `Dual.add_tan`, `Dual.mul_tan`, `Dual.grad_polyKernel`) + teste diferencial bit a bit (`make diff-test`) contra o binário C11 (AVX1).
7. **Memória de Cálculo Executável no Google Colab (`notebooks/01_memoria_calculo_minijax_lean4.ipynb`):**
   - Reproduz build C11/AVX1, audita `jax.lax.scan` + `jax.vmap(jax.grad)` contra C11 e Lean 4, e plota curva de energia e speedup AVX1.

## Como compilar, testar e rodar

```bash
git clone https://github.com/PedroAPR/agent-core-local.git
cd agent-core-local
make test          # Testes unitários C11 (AVX1) + persistência atômica + rejeição CRC32
make test-index    # Testes de deduplicação FNV-1a, ranking BM25 e CRC32 do índice
make test-tg       # Fluxo E2E completo (/status, /ingest, /search) com reinício persistente
make test-watcher  # Watcher automático de pasta + watchdog silencioso CRC32
make sync-drive    # Sincroniza Hub_IA/00_Caixa_de_Entrada/ do Drive -> agent_watcher
make diff-test     # Compila Lean 4 (lake build) e valida C11 (AVX1) vs Lean 4 bit a bit
make bench         # Equivalência (4,096M células) + benchmark escalar vs AVX1 (3,08x)
make verify-isa    # Confirma via objdump que não há AVX2/FMA/AVX-512 em step_working
```

Uso contínuo do watcher, sync do Drive e bot Telegram:

```bash
python3 scripts/gdrive_inbox_sync.py --daemon 60 --verbose
TELEGRAM_BOT_TOKEN="..." TELEGRAM_ALLOWED_CHAT_ID="..." python3 scripts/telegram_bridge.py
```
