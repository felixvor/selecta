"""Traegt den Release-Monat in bestehende library_analysis.csv-Dateien nach.

Bis zum Umstieg auf mm/yyyy speicherte die CSV nur das Jahr ("2023"), obwohl
die ID3-Tags ein volles Datum tragen. Da 'year' in missing_parts() bewusst
nicht als fehlend gilt, holt kein normaler Analyse-Lauf das nach -- daher
dieses einmalige Script. Es liest nur ID3-Tags (kein Audio-Decode, keine
TensorFlow-Modelle) und laesst jedes andere Feld unangetastet.

Aufruf (in WSL, venv aktiv):
    python scripts/backfill_release.py /mnt/g/Media/Musik/House/HumanMusic [...]
    python scripts/backfill_release.py --dry-run <dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selecta.library import (  # noqa: E402
    compact_csv,
    csv_path_for,
    load_csv_data,
    read_existing_tags,
)


def backfill_dir(music_dir: Path, dry_run: bool = False) -> tuple[int, int]:
    """(geaendert, gesamt) fuer einen Musik-Ordner."""
    csv_path = csv_path_for(music_dir)
    if not csv_path.exists():
        print(f"  keine CSV in {music_dir} -- uebersprungen")
        return 0, 0

    csv_data = load_csv_data(csv_path)
    changed = 0
    for filepath_str, row in csv_data.items():
        current = (row.get("year") or "").strip()
        # Nur ergaenzen, nie verschlechtern: eine Zeile, die schon ein
        # genaueres Datum haelt, wird nicht wieder auf Tag-Stand gezogen.
        if len(current) > 4:
            continue
        path = Path(filepath_str)
        if not path.exists():
            continue
        fresh = read_existing_tags(path).get("year", "")
        if len(fresh) > 4 and fresh != current:
            row["year"] = fresh
            changed += 1

    if changed and not dry_run:
        compact_csv(csv_path, csv_data)
    return changed, len(csv_data)


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry_run = "--dry-run" in sys.argv[1:]
    if not args:
        print(__doc__)
        return 1

    total_changed = 0
    for arg in args:
        music_dir = Path(arg)
        print(f"{music_dir}:")
        changed, total = backfill_dir(music_dir, dry_run)
        total_changed += changed
        print(f"  {changed} von {total} Zeilen um den Monat ergaenzt"
              + ("  (dry-run, nichts geschrieben)" if dry_run else ""))
    print(f"\ngesamt: {total_changed} Zeilen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
