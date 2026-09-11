"""Schreibt die 'filepath'-Spalte bestehender library_analysis.csv-Dateien von
absoluten auf relative Pfade um.

Bis zu diesem Umstieg stand in der CSV der absolute Pfad des analysierenden
Rechners ("/mnt/g/Media/Musik/..."). Damit war die CSV an Rechner und
Mountpoint gebunden: derselbe Ordner auf einem USB-Stick oder einem zweiten
Laptop fand keine einzige Zeile wieder und meldete "0 analysiert", obwohl die
Daten danebenlagen. Seitdem steht der Pfad relativ zum Ordner der CSV.

Das Script macht KEINE Analyse -- es fasst nur die Pfadspalte an und laesst
alle anderen Felder (inkl. Embeddings) unveraendert. Vor dem Schreiben legt es
<csv>.bak an.

Aufruf (in WSL, venv aktiv):
    python scripts/migrate_csv_paths.py /mnt/g/Media/Musik/House/HumanMusic [...]
    python scripts/migrate_csv_paths.py --dry-run <dir>

Mit -r/--recursive werden alle library_analysis.csv unterhalb der Ordner
gesucht statt nur die direkt darin liegende.
"""

import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selecta.config import CSV_FILENAME  # noqa: E402
from selecta.library import to_csv_path  # noqa: E402


def migrate_csv(csv_path: Path, dry_run: bool = False) -> tuple[int, int]:
    """(umgeschrieben, gesamt) fuer eine CSV.

    Bewusst ohne load_csv_data/compact_csv: die lesen bereits in der NEUEN
    Semantik (relativ zum CSV-Ordner) und wuerden die Altpfade verbiegen.
    Hier wird die Datei roh Zeile fuer Zeile umgeschrieben.
    """
    base = csv_path.parent
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not fieldnames or "filepath" not in fieldnames:
        return 0, 0

    changed = 0
    for row in rows:
        old = row["filepath"]
        new = to_csv_path(old, base)
        if new != old:
            row["filepath"] = new
            changed += 1

    if changed and not dry_run:
        shutil.copyfile(csv_path, csv_path.with_suffix(csv_path.suffix + ".bak"))
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return changed, len(rows)


def main(argv):
    dry_run = "--dry-run" in argv
    recursive = "-r" in argv or "--recursive" in argv
    dirs = [a for a in argv if not a.startswith("-")]
    if not dirs:
        print(__doc__)
        return 1

    for raw in dirs:
        music_dir = Path(raw)
        if not music_dir.is_dir():
            print(f"Kein Ordner: {music_dir}")
            continue
        paths = (sorted(music_dir.rglob(CSV_FILENAME)) if recursive
                 else [music_dir / CSV_FILENAME])
        for csv_path in paths:
            if not csv_path.exists():
                print(f"Keine CSV in {csv_path.parent}")
                continue
            changed, total = migrate_csv(csv_path, dry_run)
            note = " (dry-run)" if dry_run and changed else ""
            print(f"{csv_path}: {changed}/{total} Pfade umgeschrieben{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
