#!/usr/bin/env bash
# Startet SELECTA aus der bereits eingerichteten venv -- bewusst OHNE
# pip/apt/Download-Aufrufe. Wenn setup.sh einmal erfolgreich durchlief, muss
# dieser Weg garantiert ohne Internetverbindung funktionieren.
set -euo pipefail

VENV_DIR="$HOME/.local/share/selecta/venv"
MARKER="$HOME/.local/share/selecta/.setup_ok"

if [ ! -f "$MARKER" ] || [ ! -x "$VENV_DIR/bin/selecta" ]; then
    echo "SELECTA ist noch nicht (vollstaendig) eingerichtet." >&2
    echo "Bitte zuerst setup.bat ausfuehren (braucht einmalig Internet)." >&2
    exit 1
fi

if [ "$#" -gt 0 ]; then
    MUSIC_DIR="$(wslpath -a "$1")"
    exec "$VENV_DIR/bin/selecta" "$MUSIC_DIR"
else
    exec "$VENV_DIR/bin/selecta"
fi
