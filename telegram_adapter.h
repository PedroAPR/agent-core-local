#ifndef TELEGRAM_ADAPTER_H
#define TELEGRAM_ADAPTER_H

#include "core_layout.h"
#include <stddef.h>
#include <stdint.h>

/*
 * Converte texto de comando Telegram (/status, /ingest <arg>, /search <arg>)
 * em EventMsg fixo (16 B), gravando o argumento no payload_pool da HotZone.
 *
 * Retorno:
 *   0  -> comando reconhecido (out_ev preenchido; se argumento faltar ou exceder
 *         PAYLOAD_MAX_DATA, payload_ref = PAYLOAD_REF_NONE para o nucleo emitir ACT_ALERT).
 *  -1  -> texto nulo, vazio ou comando desconhecido.
 */
int tg_parse_command(AgentArena *arena, uint64_t timestamp,
                     const char *text, EventMsg *out_ev);

/*
 * Formata uma ActionMsg produzida por step_agent em resposta textual legivel
 * para o Telegram, sem alocacao dinamica.
 * Retorna o numero de bytes escritos (excluindo '\0') ou -1 em erro.
 */
int tg_format_action(const AgentArena *arena, ActionMsg act,
                     char *buf, size_t buf_cap);

#endif /* TELEGRAM_ADAPTER_H */
