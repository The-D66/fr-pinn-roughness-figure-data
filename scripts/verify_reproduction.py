"""Compare a fresh scripts/reproduce.py export with the WRR figures and tables."""
import argparse
from pathlib import Path

import fitz
import numpy as np

from reproduce import FIGURES, ROOT, TAGS


def pixels(path):
    # Ignore PDF timestamps and identifiers. Compare a single page at 144 dpi.
    with fitz.open(path) as doc:
        if len(doc) != 1:
            raise ValueError(f"Expected one page in {path}")
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False, annots=False)
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def compare(directory, figures):
    tables = [f"{name}.csv" for name in (*TAGS.values(), "Table1", "Table4", "TableS10", "TableS11")]
    tables.extend(["TableS1.tex", "TableS3.tex", "TableS4.tex"])
    changed = []
    for name in tables:
        actual = directory / name
        if not actual.is_file() or actual.read_text() != (ROOT / "tables" / name).read_text():
            changed.append(name)
    print(f"Tables matched: {len(tables) - len(changed)}/{len(tables)}")

    for key in figures:
        name = f"Figure{key}.pdf"
        actual = directory / name
        if not actual.is_file():
            changed.append(name)
            continue
        ref = pixels(ROOT / "figures" / "pdf" / name)
        img = pixels(actual)
        if ref.shape != img.shape:
            print(name, "expected", ref.shape, "got", img.shape)
            changed.append(name)
        elif not np.array_equal(ref, img):
            print(name, np.count_nonzero(np.any(ref != img, axis=-1)), "different pixels")
            changed.append(name)
    if changed:
        raise SystemExit("Missing or different outputs: " + ", ".join(changed))
    print(f"Figures matched at 144 dpi: {len(figures)}/{len(figures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--figures", nargs="+", choices=tuple(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    compare(args.directory, args.figures)
