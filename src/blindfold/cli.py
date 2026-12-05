"""Command line interface: `blindfold build | audit | explain | show | fix | evaluate`."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import shutil
import statistics
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import relate
import sklearn

import blindfold
from blindfold.audit import AuditReport, audit, explain, leak_free_split, leaks, scenario
from blindfold.datasets import davis, diabetes
from blindfold.evaluate import ID_MODEL_PARAMS, MODEL_PARAMS, MODELS, compare, summarize
from blindfold.graph import build_store, connect, set_split
from blindfold.show import render
from blindfold.spec import DatasetSpec, prepare
from blindfold.splits import DISCARD, TEST, TRAIN, random_split

DEFAULT_STORE = Path("data/davis/blindfold.rl")
DEFAULT_RESULTS = Path("results")
MODEL_NAMES = {
    "boosting": "gradient boosting on the features",
    "ids": "identity-only logistic regression on one-hot entity ids",
}

Loaded = tuple[pd.DataFrame, DatasetSpec, dict[str, str] | None]


def default_store(name: str) -> Path:
    return Path("data") / name / "blindfold.rl"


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


def _load_davis(args: argparse.Namespace) -> Loaded:
    return davis.load(davis.fetch(args.raw)), davis.SPEC, None


def _add_sources(command: argparse.ArgumentParser, handler) -> list[argparse.ArgumentParser]:
    sources = command.add_subparsers(dest="source", required=True)
    csv = sources.add_parser("csv", help="any CSV with a row id and entity columns")
    csv.add_argument("csv")
    csv.add_argument("--id", required=True, help="column with a unique id per row")
    csv.add_argument("--entity", action="append", default=[], help="entity column (repeatable)")
    csv.add_argument("--label", help="target column (never used as a feature)")
    csv.add_argument("--drop", action="append", default=[], help="column to drop (repeatable)")
    csv.set_defaults(handler=handler, load=_load_csv)
    dia = sources.add_parser("diabetes", help="UCI Diabetes 130-US (downloads once, 3 MB)")
    dia.add_argument("--raw", type=Path, default=Path("data/raw/diabetes"), help="download folder")
    dia.set_defaults(handler=handler, load=_load_diabetes)
    dav = sources.add_parser("davis", help="DAVIS drug and kinase binding (downloads once, 21 MB)")
    dav.add_argument("--raw", type=Path, default=Path("data/raw/davis"), help="download folder")
    dav.set_defaults(handler=handler, load=_load_davis)
    return [csv, dia, dav]


def _add_unseen(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--unseen",
        action="append",
        metavar="KIND",
        help="entity kind that must be new at test time (repeatable; default: every kind)",
    )


def _missing_store(store: Path) -> int:
    print(
        f"No Blindfold store at {store}. Build one first with `blindfold build diabetes`, "
        "`blindfold build davis` or `blindfold build csv ...`.",
        file=sys.stderr,
    )
    return 2


# Commands ---------------------------------------------------------------------------------


def _build(args: argparse.Namespace) -> int:
    df, spec, split = args.load(args)
    if split is None:
        split = random_split(df[spec.id_column].tolist(), args.test_size, args.seed)
    out = args.out or default_store(spec.name)
    stats = build_store(out, df, spec, split)
    entities = ", ".join(f"{count} {kind}" for kind, count in stats.entities.items())
    print(f"Built {out}: {stats.rows} rows ({stats.test_rows} test); entities: {entities}")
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


def _show(args: argparse.Namespace) -> int:
    with connect(args.store, read_only=True) as db:
        page = render(db, args.row, args.unseen, args.context)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.row)
    out = args.out or Path("build") / f"show-{safe}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"Wrote {out}: open it in a browser to explore the graph")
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
    print(
        f"Blindfold evaluation: {report['dataset']}; "
        f"scenario: {' and '.join(report['unseen'])} must be new at test time"
    )
    for model, result in report["models"].items():

        def auc(metric: str, result: Mapping = result) -> str:
            value = result[metric]
            return "n/a" if value is None else f"AUC {value['mean']:.3f} ± {value['sd']:.3f}"

        def mean_of(key: str, result: Mapping = result) -> float:
            return statistics.fmean(seed[key] for seed in result["per_seed"])

        share = result["leaking_share"]["mean"] if result["leaking_share"] else 0.0
        inflation = result["inflation"]
        print(f"  {MODEL_NAMES[model]}, {result['seeds']} seed(s)")
        print(f"    random row split    {auc('random_auc')}   what train_test_split reports")
        print(f"      test rows that leak ({100 * share:.1f}%)  {auc('leaked_auc')}")
        print(f"      test rows that are clean      {auc('clean_auc')}")
        print(
            f"    leak-free split     {auc('leak_free_auc')}   on average "
            f"{mean_of('leak_free_test_rows'):.0f} test, {mean_of('leak_free_train_rows'):.0f} "
            f"train, {mean_of('leak_free_discarded'):.0f} discarded rows"
        )
        if inflation:
            print(
                f"    inflation           {inflation['mean']:+.3f} "
                f"(range {inflation['min']:+.3f} to {inflation['max']:+.3f} across seeds)"
            )


def _evaluate(args: argparse.Namespace) -> int:
    df, spec, _ = args.load(args)
    store = args.store or default_store(spec.name)
    if not store.exists():
        return _missing_store(store)
    models = list(MODELS) if args.model == "both" else [args.model]
    boosting = {"max_iter": args.max_iter, "learning_rate": args.learning_rate}
    report: dict = {"dataset": spec.name, "rows": len(df), "test_size": args.test_size}
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "evaluate.rl"
        shutil.copyfile(store, copy)
        with connect(copy) as db:
            rows = {r["id"] for r in db.execute("MATCH (r:Row) RETURN r.id AS id").fetchall()}
            if rows != set(df[spec.id_column]):
                print(
                    f"The store at {store} was built from different data than {spec.name!r}. "
                    "Rebuild it with `blindfold build` first.",
                    file=sys.stderr,
                )
                return 2
            kinds = scenario(db, args.unseen)
            fair: dict[int, dict[str, str]] = {}
            leaked: dict[frozenset, set[str]] = {}

            def leak_free(seed: int) -> dict[str, str]:
                if seed not in fair:
                    fair[seed] = leak_free_split(db, args.test_size, seed, kinds)
                return fair[seed]

            def leaking(split: Mapping[str, str]) -> set[str]:
                key = frozenset(row for row, side in split.items() if side == TEST)
                if key not in leaked:
                    set_split(db, split)
                    leaked[key] = set(leaks(db, kinds))
                return leaked[key]

            report["unseen"] = kinds
            report["models"] = {}
            for model in models:
                params = boosting if model == "boosting" else None
                results = compare(
                    df, spec, leak_free, leaking, seeds=range(args.seeds),
                    test_size=args.test_size, model=model, model_params=params,
                )
                defaults = MODEL_PARAMS if model == "boosting" else ID_MODEL_PARAMS
                report["models"][model] = {
                    "description": MODEL_NAMES[model],
                    "params": {**defaults, **(params or {})},
                    **summarize(results),
                }
    report["versions"] = {
        "blindfold": blindfold.__version__,
        "relate": getattr(relate, "__version__", "unknown"),
        "scikit-learn": sklearn.__version__,
    }
    report["created"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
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
        sp.add_argument("--out", type=Path, help="store to write (default data/<dataset>/)")
        sp.add_argument("--test-size", type=float, default=0.2)
        sp.add_argument("--seed", type=int, default=0)

    aud = sub.add_parser("audit", help="count leaking test rows")
    aud.add_argument("--json", action="store_true", help="print the report as JSON")
    aud.add_argument("--fail-on-leak", action="store_true", help="exit 1 if any row leaks")
    aud.set_defaults(handler=_audit)

    exp = sub.add_parser("explain", help="show the paths from a test row to training")
    exp.add_argument("row")
    exp.set_defaults(handler=_explain)

    show = sub.add_parser("show", help="draw a row's leak as an interactive HTML graph")
    show.add_argument("row")
    show.add_argument("--context", type=int, default=8, help="other rows to draw per entity")
    show.add_argument("--out", type=Path, help="HTML file (default build/show-<row>.html)")
    show.set_defaults(handler=_show)

    fix = sub.add_parser("fix", help="write a leak-free split and verify it on a copy")
    fix.add_argument("--out", type=Path, default=Path("build/leak_free_split.csv"))
    fix.add_argument("--test-size", type=float, default=0.2)
    fix.add_argument("--seed", type=int, default=0)
    fix.set_defaults(handler=_fix)

    for sp in (aud, exp, show, fix):
        sp.add_argument("--store", type=Path, default=DEFAULT_STORE)
        _add_unseen(sp)

    evaluate = sub.add_parser(
        "evaluate", help="train the same model on a random and a leak-free split; compare AUC"
    )
    for sp in _add_sources(evaluate, _evaluate):
        sp.add_argument("--store", type=Path, help="audit store (default data/<dataset>/)")
        _add_unseen(sp)
        sp.add_argument("--model", choices=[*MODELS, "both"], default="both")
        sp.add_argument("--seeds", type=int, default=5, help="number of seeds (0, 1, ...)")
        sp.add_argument("--test-size", type=float, default=0.2)
        sp.add_argument("--out", type=Path, help="results JSON (default results/<dataset>.json)")
        sp.add_argument("--max-iter", type=int, default=MODEL_PARAMS["max_iter"])
        sp.add_argument("--learning-rate", type=float, default=MODEL_PARAMS["learning_rate"])
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    store = getattr(args, "store", None)
    if store is not None and not Path(store).exists():
        return _missing_store(store)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
