"""Experiment: do kinases with similar sequences leak under a cold-kinase split of DAVIS?

A cold-kinase split holds out whole kinases, so no test kinase is seen in training. But
DAVIS holds families of closely related kinases (AKT1 to AKT3, JNK1 to JNK3, the CAMK2
isoforms), and a held-out kinase may have a sibling in training. If the model profits from
siblings, a split that holds out whole families should score lower.

Method: embed each kinase sequence as a vector of 3-mer counts, link kinases whose cosine
similarity reaches a threshold, and join linked kinases into families (connected
components). For each seed, hold out 20% of kinases one by one (single), and separately
20% of kinases as whole families (family), and score gradient boosting (the `boosting`
model of `blindfold evaluate`) on each split. Within the single split, also score the test
rows whose kinase has a sibling in training (near) and those whose kinase has none (far).

Run: uv run python experiments/similar_kinases.py --thresholds 0.5 0.4 --seeds 10
Writes results/similar_kinases.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from blindfold.datasets import davis
from blindfold.evaluate import make_model
from blindfold.splits import components

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def kmer_vectors(sequences: pd.Series, k: int = 3) -> np.ndarray:
    """Unit-length vectors of k-mer counts, one row per sequence."""
    index = {"".join(p): i for i, p in enumerate(itertools.product(AMINO_ACIDS, repeat=k))}
    out = np.zeros((len(sequences), len(index)))
    for row, seq in enumerate(sequences):
        for j in range(len(seq) - k + 1):
            i = index.get(seq[j : j + k])
            if i is not None:
                out[row, i] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def families(names: list[str], similarity: np.ndarray, threshold: float) -> dict[str, int]:
    """Kinases joined by any chain of pairs at or above the threshold."""
    rows, cols = np.where(np.triu(similarity >= threshold, 1))
    return components(names, [(names[i], names[j]) for i, j in zip(rows, cols, strict=True)])


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def run(threshold: float, seeds: int, raw: Path) -> dict:
    table = pd.read_csv(raw, sep="\t", dtype={"ID1": str, "ID2": str})
    sequences = table.drop_duplicates("ID2").set_index("ID2")["X2"]
    names = list(sequences.index)
    vectors = kmer_vectors(sequences)
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -1.0)
    family = families(names, similarity, threshold)
    members: dict[int, list[str]] = {}
    for name, group in family.items():
        members.setdefault(group, []).append(name)
    position = {name: i for i, name in enumerate(names)}

    df = davis.load(raw)
    x = df[davis.SPEC.features(df)].reset_index(drop=True)
    y = df[davis.SPEC.label_column].to_numpy()
    kinase = df["kinase"].to_numpy()
    target = 0.2 * len(names)

    per_seed = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        single = set(rng.permutation(names)[: round(target)])
        whole: set[str] = set()
        for group in rng.permutation(sorted(members)):
            if len(whole) >= target:
                break
            whole.update(members[group])
        out: dict = {"seed": seed}
        for label, held in (("single", single), ("family", whole)):
            test = np.isin(kinase, sorted(held))
            model = make_model(x, seed)
            model.fit(x[~test], y[~test])
            scores = model.predict_proba(x[test])[:, 1]
            out[f"{label}_auc"] = _auc(y[test], scores)
            out[f"{label}_test_rows"] = int(test.sum())
            if label == "single":
                train = [position[n] for n in names if n not in held]
                near = {n for n in held if similarity[position[n], train].max() >= threshold}
                has = np.isin(kinase[test], sorted(near))
                out["near_share"] = float(has.mean())
                out["near_auc"] = _auc(y[test][has], scores[has])
                out["far_auc"] = _auc(y[test][~has], scores[~has])
        per_seed.append(out)
        print(json.dumps(out), flush=True)

    def spread(key: str) -> dict:
        values = [row[key] for row in per_seed if row[key] is not None]
        return {"mean": statistics.fmean(values), "sd": statistics.stdev(values)}

    gaps = [row["single_auc"] - row["family_auc"] for row in per_seed]
    sizes = [len(group) for group in members.values()]
    return {
        "threshold": threshold,
        "kinases": len(names),
        "families": len(members),
        "kinases_in_multi_member_families": sum(size for size in sizes if size > 1),
        "largest_family": max(sizes),
        "single_auc": spread("single_auc"),
        "family_auc": spread("family_auc"),
        "gap_single_minus_family": {"mean": statistics.fmean(gaps), "sd": statistics.stdev(gaps)},
        "near_share": spread("near_share"),
        "near_auc": spread("near_auc"),
        "far_auc": spread("far_auc"),
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Similar kinases under a cold-kinase split")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.4])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/davis"))
    parser.add_argument("--out", type=Path, default=Path("results/similar_kinases.json"))
    args = parser.parse_args()
    raw = davis.fetch(args.raw)
    results = {"experiment": "similar kinases under a cold-kinase split of DAVIS", "runs": []}
    for threshold in args.thresholds:
        results["runs"].append(run(threshold, args.seeds, raw))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
