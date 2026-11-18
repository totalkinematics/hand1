"""Total the hand1 bill of materials.

Usage: uv run python bom/total.py [--csv PATH] [--budget USD]

Reads bom/bom.csv (Part, Qty, Category, Supplier, Link, Unit Price, Note). Line totals
are Qty x Unit Price and are computed here, never stored, so they cannot drift from
the unit prices (docs/decisions.md D3). Prints the lines, a subtotal per category and
the grand total. Exits 1 if the total is over the budget: spec section 7.3 sets
sum(Total) <= 600.00 USD (decisions D7, D9; raised from 400.00 on 2026-11-18).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlparse

BOM_CSV = Path(__file__).with_name("bom.csv")
COLUMNS = ("Part", "Qty", "Category", "Supplier", "Link", "Unit Price", "Note")
BUDGET = Decimal("600.00")  # decisions D9
CENT = Decimal("0.01")


@dataclass(frozen=True)
class Line:
    part: str
    qty: int
    category: str
    supplier: str
    link: str
    unit_price: Decimal
    note: str

    @property
    def total(self) -> Decimal:
        return (self.unit_price * self.qty).quantize(CENT)


def _price(text: str, where: str) -> Decimal:
    try:
        value = Decimal(text.strip().lstrip("$").replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError(f"{where}: unit price {text!r} is not a number") from exc
    if value <= 0:
        raise ValueError(f"{where}: unit price must be positive, got {value}")
    return value.quantize(CENT)


def load(path: Path = BOM_CSV) -> list[Line]:
    """Parse and validate every row. Raises ValueError naming the bad line."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames} != {list(COLUMNS)}")
        lines: list[Line] = []
        for n, row in enumerate(reader, start=2):
            where = f"{path.name}:{n}"
            part = row["Part"].strip()
            if not part:
                raise ValueError(f"{where}: empty part")
            try:
                qty = int(row["Qty"])
            except ValueError as exc:
                raise ValueError(f"{where}: quantity {row['Qty']!r} is not an integer") from exc
            if qty <= 0:
                raise ValueError(f"{where}: quantity must be positive, got {qty}")
            link = row["Link"].strip()
            url = urlparse(link)
            if url.scheme != "https" or not url.netloc:
                raise ValueError(f"{where}: link {link!r} is not an https URL")
            for key in ("Category", "Supplier"):
                if not row[key].strip():
                    raise ValueError(f"{where}: empty {key.lower()}")
            lines.append(
                Line(
                    part,
                    qty,
                    row["Category"].strip(),
                    row["Supplier"].strip(),
                    link,
                    _price(row["Unit Price"], where),
                    row["Note"].strip(),
                )
            )
    if not lines:
        raise ValueError(f"{path}: no BOM lines")
    return lines


def total(lines: list[Line]) -> Decimal:
    return sum((line.total for line in lines), Decimal("0.00"))


def by_category(lines: list[Line]) -> dict[str, Decimal]:
    out: dict[str, Decimal] = defaultdict(lambda: Decimal("0.00"))
    for line in lines:
        out[line.category] += line.total
    return dict(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=BOM_CSV, help="BOM file (default: bom/bom.csv)")
    ap.add_argument("--budget", type=Decimal, default=BUDGET, help="budget ceiling in USD (default: 600.00)")
    args = ap.parse_args(argv)
    lines = load(args.csv)
    width = max(len(line.part) for line in lines)
    for line in lines:
        print(f"{line.part:{width}s} {line.qty:>3d} x ${line.unit_price:>7} = ${line.total:>8}")
    print()
    for cat, sub in sorted(by_category(lines).items()):
        print(f"{cat:{width}s}       subtotal ${sub:>8}")
    grand = total(lines)
    ok = grand <= args.budget
    print(f"\nTOTAL ${grand} USD (budget ${args.budget}): {'within budget' if ok else 'OVER BUDGET'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
