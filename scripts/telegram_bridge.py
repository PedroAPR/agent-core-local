#!/usr/bin/env python3
"""
Adaptador fino de borda de rede para o Telegram (zero dependencias externas).

Usa apenas a biblioteca padrao do Python 3 para fazer long-polling da Bot API
do Telegram e encaminhar cada comando ao binario C11 persistente (./agent_tg_cli)
via stdin/stdout.

Variaveis de ambiente obrigatorias:
  TELEGRAM_BOT_TOKEN       Token do BotFather
  TELEGRAM_ALLOWED_CHAT_ID Chat ID autorizado (seguranca: ignora outros chats)

Variaveis opcionais:
  AGENT_CLI_BIN            Caminho do binario (padrao: ./agent_tg_cli)
  AGENT_SNAP_PATH          Caminho do snapshot (padrao: ./agent_state.snap)
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def tg_api(token: str, method: str, params: dict, timeout: int = 35) -> dict:
    url = f"https://api.telegram.org/bot{token}/{method}"
    data = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    allowed_chat = os.environ.get("TELEGRAM_ALLOWED_CHAT_ID", "").strip()
    cli_bin = os.environ.get("AGENT_CLI_BIN", "./agent_tg_cli")
    snap_path = os.environ.get("AGENT_SNAP_PATH", "./agent_state.snap")

    if not token or not allowed_chat:
        print(
            "Erro: defina TELEGRAM_BOT_TOKEN e TELEGRAM_ALLOWED_CHAT_ID no ambiente.",
            file=sys.stderr,
        )
        return 1

    proc = subprocess.Popen(
        [cli_bin, snap_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    offset = 0
    print(f"[telegram_bridge] conectado ao core {cli_bin} ({snap_path})", file=sys.stderr)

    try:
        while True:
            try:
                res = tg_api(token, "getUpdates", {"offset": offset, "timeout": 25})
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"[telegram_bridge] erro de rede: {exc}", file=sys.stderr)
                time.sleep(3)
                continue

            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat_id = str((msg.get("chat") or {}).get("id", ""))
                text = (msg.get("text") or "").strip()

                if not text or chat_id != allowed_chat:
                    continue

                # Sanitiza quebras de linha para manter protocolo 1 linha = 1 comando
                one_line = " ".join(text.splitlines())
                proc.stdin.write(one_line + "\n")
                proc.stdin.flush()
                reply = proc.stdout.readline().strip()

                if reply:
                    try:
                        tg_api(token, "sendMessage", {"chat_id": chat_id, "text": reply}, timeout=15)
                    except urllib.error.URLError as exc:
                        print(f"[telegram_bridge] falha ao enviar resposta: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n[telegram_bridge] encerrando...", file=sys.stderr)
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
