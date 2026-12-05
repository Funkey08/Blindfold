"""Command line interface: `blindfold build | audit | explain | fix`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from blindfold.audit import AuditReport, audit, explain, leak_free_split
from blindfold.datasets import diabetes
from blindfold.graph import build_store, connect, set_split
from blindfold.spec import DatasetSpec, prepare
from blindfold.splits import TEST, TRAIN, random_split

DEFAULT_STORE = Path("data/diabetes/blindfold.rl")
DEFAULT_RAW = Path("data/raw/diabetes")


def _print_report(report: AuditReport, store: Path) -> None:
    pct = f"{100 * report.leaking_share:.1f}%"
    print(f"Blindfold audit: {report.dataset} ({store})")
    print(
        f"  leaking: {report.leaking} of {report.test_rows} test rows ({pct}) "
        "can reach the training set"
    )
    for kind, count in sorted(report.by_kind.items(), key=lambda kv: -kv[1]):
        print(f"    direct, through a shared {kind}: {count}")
    print(f"    transitive, only through other test rows: {report.transitive}")
    print(f"  clean: {report.clean} test rows have no path to the training set")


def _print_build(out: Path, stats) -> None:
    print(f"Built {out}: {stats.rows} rows ({stats.test_rows} test), entities {stats.entities}")


def _build_csv(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv, low_memory=False)
    spec = DatasetSpec(
        name=Path(args.csv).stem,
        id_column=args.id,
        entity_columns=tuple(args.entity),
        label_column=args.label,
        drop_columns=tuple(args.drop),
    )
    if args.split_column:
        sides = df.pop(args.split_column).astype(str).str.lower()
        bad = sorted(set(sides) - {TRAIN, TEST})
        if bad:
            raise SystemExit(f"split column has values other than train/test: {bad[:5]}")
        df = prepare(df, spec)
        split = dict(zip(df[spec.id_column], sides, strict=True))
    else:
        df = prepare(df, spec)
        split = random_split(df[spec.id_column].tolist(), args.test_size, args.seed)
    stats = build_store(args.out, df, spec, split)
    _print_build(args.out, stats)
    return 0


def _build_diabetes(args: argparse.Namespace) -> int:
    csv_path = diabetes.fetch(args.raw)
    df = diabetes.load(csv_path)
    split = random_split(df[diabetes.SPEC.id_column].tolist(), args.test_size, args.seed)
    stats = build_store(args.out, df, diabetes.SPEC, split)
    _print_build(args.out, stats)
    return 0


def _audit(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        report = audit(db)
    if args.json:
        print(json.dumps({**dataclasses.asdict(report), "leaking_share": report.leaking_share}))
    else:
        _print_report(report, args.store)
    return 1 if args.fail_on_leak and report.leaking else 0


def _explain(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        path = explain(db, args.row)
    if path is None:
        print(f"row {args.row} is clean: no path reaches the training set")
    else:
        print(f"{path.hops} link(s): {path.describe()}")
    return 0


def _fix(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        split = leak_free_split(db, test_size=args.test_size, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(split.items()), columns=["row", "split"]).to_csv(args.out, index=False)
    test_rows = sum(1 for side in split.values() if side == TEST)
    print(f"Wrote {args.out}: {test_rows} of {len(split)} rows in test, whole groups only")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "verify.rl"
        shutil.copyfile(args.store, copy)
        with connect(copy) as db:
            set_split(db, split)
            report = audit(db)
    print(f"Verified on a copy: {report.leaking} test rows can reach the training set")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="blindfold", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build an audit store")
    build_sub = build.add_subparsers(dest="source", required=True)

    csv = build_sub.add_parser("csv", help="any CSV with a row id and entity columns")
    csv.add_argument("csv")
    csv.add_argument("--id", required=True, help="column with a unique id per row")
    csv.add_argument("--entity", action="append", default=[], help="entity column (repeatable)")
    csv.add_argument("--label", help="target column (never used as a feature)")
    csv.add_argument("--drop", action="append", default=[], help="column to drop (repeatable)")
    csv.add_argument("--split-column", help="existing column with train/test values")
    csv.set_defaults(handler=_build_csv)

    dia = build_sub.add_parser("diabetes", help="UCI Diabetes 130-US (downloads once)")
    dia.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    dia.set_defaults(handler=_build_diabetes)

    for sp in (csv, dia):
        sp.add_argument("--out", type=Path, default=DEFAULT_STORE)
        sp.add_argument("--test-size", type=float, default=0.2)
        sp.add_argument("--seed", type=int, default=0)

    aud = sub.add_parser("audit", help="count leaking test rows")
    aud.add_argument("--json", action="store_true", help="print the report as JSON")
    aud.add_argument("--fail-on-leak", action="store_true", help="exit 1 if any row leaks")
    aud.set_defaults(handler=_audit)

    exp = sub.add_parser("explain", help="show the path from a test row to training")
    exp.add_argument("row")
    exp.set_defaults(handler=_explain)

    fix = sub.add_parser("fix", help="write a leak-free split and verify it on a copy")
    fix.add_argument("--out", type=Path, default=Path("leak_free_split.csv"))
    fix.add_argument("--test-size", type=float, default=0.2)
    fix.add_argument("--seed", type=int, default=0)
    fix.set_defaults(handler=_fix)

    for sp in (aud, exp, fix):
        sp.add_argument("--store", type=Path, default=DEFAULT_STORE)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    store = getattr(args, "store", None)
    if store is not None and not Path(store).exists():
        print(
            f"No Blindfold store at {store}. Build one first with "
            "`blindfold build diabetes` or `blindfold build csv ...`.",
            file=sys.stderr,
        )
        return 2
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
