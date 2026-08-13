#!/usr/bin/env bash
# Einmalig, mit Internet: legt die venv in der WSL-eigenen Filesystem an,
# installiert Selecta editable aus diesem Ordner und laedt die Analyse-
# Modelle vorab herunter, damit startup.sh (Selecta selbst) danach garantiert
# offline funktioniert. Wird von setup.bat aus WSL heraus aufgerufen, kann
# aber auch direkt in einer WSL-Shell laufen ("bash setup.sh").
#
# Idempotent: mehrfaches Ausfuehren (z.B. nach einem Code-Update) ist billig
# und sicher -- pip/download_models() ueberspringen bereits Erfuellstes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$HOME/.local/share/selecta/venv"
MARKER="$HOME/.local/share/selecta/.setup_ok"

echo "== 1/5 Python-Version pruefen =="
if ! python3 --version 2>&1 | grep -q "Python 3\.14\."; then
    echo "Fehler: Python 3.14 wird benoetigt (essentia-tensorflow gibt es nur dafuer)." >&2
    echo "Gefunden: $(python3 --version 2>&1)" >&2
    echo "Fix: WSL-Distro auf aktuelles Ubuntu-LTS aktualisieren (wsl --install -d Ubuntu)." >&2
    exit 1
fi
echo "OK: $(python3 --version 2>&1)"

echo "== 2/5 venv-Unterbau pruefen (ensurepip) =="
if ! python3 -c "import ensurepip" >/dev/null 2>&1; then
    # Debian/Ubuntu trennen ensurepip vom Kern-Python-Paket ab; ohne
    # python3.14-venv legt "python3 -m venv" ein venv OHNE pip an und meldet
    # dabei trotzdem Exit 0 -- der Fehler faellt sonst erst viel spaeter auf.
    echo "Fehlendes Systempaket fuer venv/pip, installiere nach (fragt ggf. nach dem sudo-Passwort) ..."
    if ! sudo apt-get update -qq || ! sudo apt-get install -y python3.14-venv; then
        echo "Fehler: 'sudo apt-get install python3.14-venv' ist fehlgeschlagen." >&2
        echo "Fix (in einem WSL-Terminal): sudo apt-get install python3.14-venv" >&2
        exit 1
    fi
    if ! python3 -c "import ensurepip" >/dev/null 2>&1; then
        echo "Fehler: ensurepip ist weiterhin nicht verfuegbar." >&2
        exit 1
    fi
fi
echo "OK: ensurepip verfuegbar"

echo "== 3/5 venv anlegen =="
if [ -d "$VENV_DIR" ] && [ ! -x "$VENV_DIR/bin/pip" ]; then
    echo "Vorhandene venv ist unvollstaendig (kein pip), lege neu an ..."
    rm -rf "$VENV_DIR"
fi
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
if [ ! -x "$VENV_DIR/bin/pip" ]; then
    echo "Fehler: venv wurde angelegt, aber pip fehlt weiterhin." >&2
    exit 1
fi
echo "OK: $VENV_DIR"

echo "== 4/5 Selecta installieren =="
"$VENV_DIR/bin/pip" install --quiet --upgrade pip
"$VENV_DIR/bin/pip" install --quiet -e "$SCRIPT_DIR"
echo "OK"

echo "== 5/5 Analyse-Modelle herunterladen (~48 MB, einmalig) =="
"$VENV_DIR/bin/selecta" fetch-models

mkdir -p "$(dirname "$MARKER")"
date > "$MARKER"

echo
echo "Fertig. Ab jetzt startup.bat verwenden (funktioniert komplett offline)."
