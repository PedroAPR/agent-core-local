#!/usr/bin/env python3
"""
Ponte Google Drive (Hub_IA/00_Caixa_de_Entrada/) -> Watcher C11 (agent_watcher).

Zero dependencias externas (apenas stdlib Python 3 + CLI 'gdrive' autenticado).
- Lista arquivos da pasta do Drive via `gdrive readonly ls <folder_id> --json`.
- Exporta Google Docs para .md, Sheets para .csv/.txt e Slides para .txt;
  baixa arquivos de texto/codigo (.txt, .md, .c, .h, .lean) diretamente.
- Mantem estado leve (.drive_sync_state.json) por (file_id, modifiedTime) para
  evitar downloads redundantes e economizar cota da Drive API.
- Aciona `./agent_watcher --once <inbox_dir> <snap_path>` ao final de cada ciclo.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_FOLDER_ID = "12j8ESuvv7HpZHROS5PlyO_u5E2JnRq3j"  # Hub_IA/00_Caixa_de_Entrada/

GOOGLE_EXPORTS = {
    "application/vnd.google-apps.document": ("md", ".md"),
    "application/vnd.google-apps.spreadsheet": ("csv", ".txt"),
    "application/vnd.google-apps.presentation": ("txt", ".txt"),
}

SUPPORTED_RAW_EXTS = {".txt", ".md", ".c", ".h", ".lean"}


def sanitize_filename(name: str, forced_ext: str | None = None) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not clean:
        clean = "drive_item"
    if forced_ext:
        stem = Path(clean).stem if clean.lower().endswith(forced_ext) else clean
        clean = f"{stem}{forced_ext}"
    return clean[:120]


def run_cmd(cmd: list[str], retries: int = 3) -> subprocess.CompletedProcess:
    delay = 2.0
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for _ in range(retries):
        if proc.returncode == 0:
            return proc
        err = proc.stderr or ""
        if "RATE_LIMIT_EXCEEDED" not in err and "rateLimitExceeded" not in err:
            return proc
        time.sleep(delay)
        delay *= 2.0
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc


def load_state(state_file: Path) -> dict:
    if not state_file.exists():
        return {}
    try:
        return json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state_file: Path, state: dict) -> None:
    tmp = state_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(state_file)


def sync_once(
    folder_id: str,
    inbox_dir: Path,
    snap_path: Path,
    watcher_bin: str,
    verbose: bool,
) -> int:
    inbox_dir.mkdir(parents=True, exist_ok=True)
    state_file = inbox_dir / ".drive_sync_state.json"
    state = load_state(state_file)

    ls_proc = run_cmd(["gdrive", "readonly", "ls", folder_id, "--json"])
    if ls_proc.returncode != 0:
        print(f"[drive-sync] ERRO ao listar pasta {folder_id}: {ls_proc.stderr.strip()}", file=sys.stderr)
        return 1

    try:
        items = json.loads(ls_proc.stdout) if ls_proc.stdout.strip() else []
    except json.JSONDecodeError as exc:
        print(f"[drive-sync] ERRO JSON do gdrive: {exc}", file=sys.stderr)
        return 1

    downloaded = 0
    skipped = 0

    for item in items:
        fid = item.get("id", "")
        name = item.get("name", "")
        mime = item.get("mimeType", "")
        mtime = item.get("modifiedTime", "")

        if not fid or mime == "application/vnd.google-apps.folder":
            continue

        if state.get(fid) == mtime:
            skipped += 1
            continue

        if mime in GOOGLE_EXPORTS:
            fmt, ext = GOOGLE_EXPORTS[mime]
            out_name = sanitize_filename(name, forced_ext=ext)
            out_path = inbox_dir / out_name
            proc = run_cmd(["gdrive", "readonly", "export", fid, str(out_path), "--format", fmt])
        else:
            ext = Path(name).suffix.lower()
            if ext not in SUPPORTED_RAW_EXTS:
                if verbose:
                    print(f"[drive-sync] ignorado (extensao nao suportada): {name} ({mime})")
                continue
            out_name = sanitize_filename(name)
            out_path = inbox_dir / out_name
            proc = run_cmd(["gdrive", "readonly", "download", fid, "--out", str(out_path)])

        if proc.returncode != 0:
            print(f"[drive-sync] aviso: falha ao baixar {name}: {proc.stderr.strip()}", file=sys.stderr)
            continue

        state[fid] = mtime
        downloaded += 1
        if verbose:
            print(f"[drive-sync] sincronizado: {name} -> {out_path}")

    save_state(state_file, state)

    if verbose:
        print(f"[drive-sync] resumo Drive: baixados={downloaded} inalterados={skipped} total_itens={len(items)}")

    wcmd = [watcher_bin, "--once", str(inbox_dir), str(snap_path)]
    if verbose:
        wcmd.append("--verbose")
    wproc = subprocess.run(wcmd, check=False)
    return wproc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Sincroniza pasta do Google Drive com agent_watcher.")
    parser.add_argument("--folder-id", default=os.environ.get("DRIVE_INBOX_FOLDER_ID", DEFAULT_FOLDER_ID))
    parser.add_argument("--inbox-dir", default=os.environ.get("DRIVE_INBOX_DIR", "./inbox_drive"))
    parser.add_argument("--snap", default=os.environ.get("AGENT_SNAP_PATH", "./agent_state.snap"))
    parser.add_argument("--watcher", default=os.environ.get("AGENT_WATCHER_BIN", "./agent_watcher"))
    parser.add_argument("--daemon", type=int, default=0, help="Intervalo em segundos para rodar continuamente")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    inbox_dir = Path(args.inbox_dir)
    snap_path = Path(args.snap)

    if args.daemon > 0:
        interval = max(15, args.daemon)
        try:
            while True:
                sync_once(args.folder_id, inbox_dir, snap_path, args.watcher, args.verbose)
                time.sleep(interval)
        except KeyboardInterrupt:
            return 0
    else:
        return sync_once(args.folder_id, inbox_dir, snap_path, args.watcher, args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
