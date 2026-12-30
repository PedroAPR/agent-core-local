# agent-core-local

Núcleo mínimo de agente persistente local em **C11** (alinhado à especificação formal em **Lean 4**), projetado para operação contínua em hardware local (**Intel Xeon E3-1270 v2** + **GTX 760 / `sm_30`**), sem alocação dinâmica no loop principal e sem ponteiros crus na persistência.

## Arquitetura do Marco 1 (Atual)

- **`contracts.h`**: Contratos SOA fixos em 16 bytes (`EventMsg`, `ActionMsg`) e slots de payload de 256 bytes (`PayloadSlot`), validados em tempo de compilação com `_Static_assert`.
- **`core_layout.h`**: `AgentArena` contígua (`HotZone` de 40.992 B com `payload_pool[64]` + `ColdZone` de 1.048.576 B; `AGENT_SCHEMA_VERSION = 2`).
- **`step.c`**: `payload_put` / `payload_get` (anel fixo 1-based, zero `malloc`), roteador SOA em 1 salto (`route_event`) e transição discreta (`step_working` / `step_agent`).
- **`checkpoint.c`**: Persistência atômica (`write` + `fsync` + `rename` + `fsync` no diretório pai) com verificação de integridade CRC32 e limites da `HotZone`.
- **`main.c`**: Suíte de testes validando os 6 eventos SOA, tratamento de erro, persistência/reload de `payload_pool` e rejeição de snapshot corrompido.

## Como compilar e testar (PC ou Google Colab)

```bash
git clone https://github.com/PedroAPR/agent-core-local.git
cd agent-core-local
make test
```

## Próximos Marcos

- [x] **Passo 1**: Integrar `contracts.h` ao `core_layout.h` / `step.c` (`route_event` + `payload_pool` na `HotZone`).
- [ ] **Passo 2**: Adaptador fino do Telegram (borda de rede convertendo comandos em `EventMsg`).
- [ ] **Passo 3**: Vetorização de `step_working` em AVX1 (sem AVX2/FMA) para o Xeon Ivy Bridge.
- [ ] **Passo 4**: Kernels PTX `sm_30` na GTX 760 apenas quando houver gargalo real medido.
- [ ] **Passo 5**: Espelho executável em Lean 4 para testes diferenciais contra o binário C11.
