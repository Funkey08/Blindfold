"""Command line interface: `blindfold build | audit | explain | fix | evaluate`."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import relate
import sklearn

import blindfold
from blindfold.audit import AuditReport, audit, explain, leak_free_split, row_components
from blindfold.datasets import diabetes
from blindfold.evaluate import MODEL_PARAMS, compare, summarize
from blindfold.graph import build_store, connect, set_split
from blindfold.spec import DatasetSpec, prepare
from blindfold.splits import DISCARD, TEST, TRAIN, random_split

DEFAULT_STORE = Path("data/diabetes/blindfold.rl")
DEFAULT_RAW = Path("data/raw/diabetes")
DEFAULT_RESULTS = Path("results")

Loaded = tuple[pd.DataFrame, DatasetSpec, dict[str, str] | None]


# Data sources shared by `build` and `evaluate` ------------------------------------------


def _load_csv(args: argparse.Namespace) -> Loaded:
    df = pd.read_csv(args.csv, low_memory=False)
    spec = DatasetSpec(
        name=Path(args.csv).stem,
        id_column=args.id,
        entity_columns=tuple(args.entity),
        label_column=args.label,
        drop_columns=tuple(args.drop),
    )
    split_column = getattr(args, "split_column", None)
    if not split_column:
        return prepare(df, spec), spec, None
    sides = df.pop(split_column).astype(str).str.lower()
    bad = sorted(set(sides) - {TRAIN, TEST})
    if bad:
        raise SystemExit(f"split column has values other than train/test: {bad[:5]}")
    df = prepare(df, spec)
    return df, spec, dict(zip(df[spec.id_column], sides, strict=True))


def _load_diabetes(args: argparse.Namespace) -> Loaded:
    return diabetes.load(diabetes.fetch(args.raw)), diabetes.SPEC, None


def _add_sources(command: argparse.ArgumentParser, handler) -> list[argparse.ArgumentParser]:
    sources = command.add_subparsers(dest="source", required=True)
    csv = sources.add_parser("csv", help="any CSV with a row id and entity columns")
    csv.add_argument("csv")
    csv.add_argument("--id", required=True, help="column with a unique id per row")
    csv.add_argument("--entity", action="append", default=[], help="entity column (repeatable)")
    csv.add_argument("--label", help="target column (never used as a feature)")
    csv.add_argument("--drop", action="append", default=[], help="column to drop (repeatable)")
    csv.set_defaults(handler=handler, load=_load_csv)
    dia = sources.add_parser("diabetes", help="UCI Diabetes 130-US (downloads once)")
    dia.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="download folder")
    dia.set_defaults(handler=handler, load=_load_diabetes)
    return [csv, dia]


# Commands ---------------------------------------------------------------------------------


def _build(args: argparse.Namespace) -> int:
    df, spec, split = args.load(args)
    if split is None:
        split = random_split(df[spec.id_column].tolist(), args.test_size, args.seed)
    stats = build_store(args.out, df, spec, split)
    entities = ", ".join(f"{count} {kind}" for kind, count in stats.entities.items())
    print(f"Built {args.out}: {stats.rows} rows ({stats.test_rows} test); entities: {entities}")
    return 0


def _print_report(report: AuditReport, store: Path) -> None:
    pct = f"{100 * report.leaking_share:.1f}%"
    print(f"Blindfold audit: {report.dataset} ({store})")
    print(f"  scenario: {' and '.join(report.unseen)} must be new at test time")
    print(
        f"  leaking: {report.leaking} of {report.test_rows} test rows ({pct}) "
        "can reach the training set"
    )
    for kind in [*report.unseen, "fingerprint"]:
        if kind in report.by_kind:
            what = f"a shared {kind}"
            if kind == "fingerprint":
                what = "an exact copy of a training row"
            print(f"    direct, through {what}: {report.by_kind[kind]}")
    print(f"    transitive, through a duplicate: {report.transitive}")
    if len(report.unseen) > 1:
        classes = ", ".join(f"{n} kind(s): {count}" for n, count in report.shared.items())
        print(f"  test rows by kinds shared with training: {classes}")
    print(f"  clean: {report.clean} test rows have no path to the training set")
    if report.discarded:
        print(f"  discarded: {report.discarded} rows are in neither split")


def _audit(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        report = audit(db, args.unseen)
    if args.json:
        print(json.dumps({**dataclasses.asdict(report), "leaking_share": report.leaking_share}))
    else:
        _print_report(report, args.store)
    return 1 if args.fail_on_leak and report.leaking else 0


def _explain(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        paths = explain(db, args.row, args.unseen)
    if not paths:
        print(f"row {args.row} is clean: no path reaches the training set")
    for path in paths:
        print(f"{path.hops} link(s): {path.describe()}")
    return 0


def _fix(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        split = leak_free_split(db, args.test_size, args.seed, args.unseen)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(split.items()), columns=["row", "split"]).to_csv(args.out, index=False)
    counts = Counter(split.values())
    print(
        f"Wrote {args.out}: {counts[TEST]} test, {counts[TRAIN]} train and "
        f"{counts[DISCARD]} discarded rows, out of {len(split)}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "verify.rl"
        shutil.copyfile(args.store, copy)
        with connect(copy) as db:
            set_split(db, split)
            report = audit(db, args.unseen)
    print(f"Verified on a copy: {report.leaking} test rows can reach the training set")
    return 0


def _print_evaluation(report: dict) -> None:
    def auc(metric: str) -> str:
        return f"AUC {report[metric]['mean']:.3f} ± {report[metric]['sd']:.3f}"

    params = report["model"]["params"]
    inflation = report["inflation"]
    share = 100 * report["leaking_share"]["mean"]
    print(
        f"Blindfold evaluation: {report['dataset']}, {report['seeds']} seed(s), gradient boosting "
        f"(max_iter {params['max_iter']}, learning_rate {params['learning_rate']})"
    )
    print(f"  random row split    {auc('random_auc')}   what train_test_split reports")
    print(f"    test rows with a path to training ({share:.1f}%)  {auc('leaked_auc')}")
    print(f"    test rows with no path to training        {auc('clean_auc')}")
    print(f"  leak-free split     {auc('leak_free_auc')}   whole connected groups on one side")
    print(
        f"  inflation           {inflation['mean']:+.3f} "
        f"(range {inflation['min']:+.3f} to {inflation['max']:+.3f} across seeds)"
    )


def _evaluate(args: argparse.Namespace) -> int:
    df, spec, _ = args.load(args)
    with connect(args.store, read_only=True) as db:
        groups = row_components(db)
    if set(groups) != set(df[spec.id_column]):
        print(
            f"The store at {args.store} was built from different data than {spec.name!r}. "
            "Rebuild it with `blindfold build` first.",
            file=sys.stderr,
        )
        return 2
    params = {"max_iter": args.max_iter, "learning_rate": args.learning_rate}
    results = compare(
        df, spec, groups, seeds=range(args.seeds), test_size=args.test_size, model_params=params
    )
    report = {
        "dataset": spec.name,
        "rows": len(df),
        "test_size": args.test_size,
        "model": {"name": "HistGradientBoostingClassifier", "params": {**MODEL_PARAMS, **params}},
        "versions": {
            "blindfold": blindfold.__version__,
            "relate": getattr(relate, "__version__", "unknown"),
            "scikit-learn": sklearn.__version__,
        },
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        **summarize(results),
    }
    out = args.out or DEFAULT_RESULTS / f"{spec.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    _print_evaluation(report)
    print(f"Wrote {out}")
    return 0


# Parser -----------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="blindfold", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build an audit store")
    build_sources = _add_sources(build, _build)
    build_sources[0].add_argument("--split-column", help="existing column with train/test values")
    for sp in build_sources:
        sp.add_argument("--out", type=Path, default=DEFAULT_STORE, help="store to write")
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

    evaluate = sub.add_parser(
        "evaluate", help="train one model on a random and on a leak-free split; compare AUC"
    )
    evaluate_sources = _add_sources(evaluate, _evaluate)
    for sp in evaluate_sources:
        sp.add_argument("--seeds", type=int, default=5, help="number of seeds (0, 1, ...)")
        sp.add_argument("--test-size", type=float, default=0.2)
        sp.add_argument("--out", type=Path, help="results JSON (default results/<dataset>.json)")
        sp.add_argument("--max-iter", type=int, default=MODEL_PARAMS["max_iter"])
        sp.add_argument("--learning-rate", type=float, default=MODEL_PARAMS["learning_rate"])

    for sp in (aud, exp, fix, *evaluate_sources):
        sp.add_argument("--store", type=Path, default=DEFAULT_STORE)
    for sp in (aud, exp, fix):
        sp.add_argument(
            "--unseen",
            action="append",
            metavar="KIND",
            help="entity kind that must be new at test time (repeatable; default: every kind)",
        )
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
