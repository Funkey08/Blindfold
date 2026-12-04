# Blindfold

**Before you trust a test score, see every path by which test data reached your training data.**

> Work in progress for the [Relate by Neo4j Hackathon](https://relate.devpost.com). Sections marked *planned* describe what is being built this week; everything else is implemented and tested.

## Use case

A held-out test set is supposed to be unseen. In practice it often is not: the same patient appears in both training and test data, two rows are copies of each other, or a preprocessing step was fitted on the whole dataset before the split. The model then looks better than it is, and nobody notices until it fails in the real world. Kapoor and Narayanan found leakage of this kind in 17 scientific fields, affecting 294 papers ([Patterns, 2023](https://pubmed.ncbi.nlm.nih.gov/37720327/)).

Blindfold is for anyone who reports a held-out metric: data scientists, students, reviewers, and coding agents that train a model and report its score. It answers one question: **by which paths can a test row reach the training set?** The relationships that matter are the entities rows belong to (a patient, a household, a device), exact and near-duplicate copies of rows, and the fitted steps that touch both splits.

## How it uses Relate

*Planned.* Blindfold builds an embedded Relate graph of rows, the entities they belong to and their duplicate links, stores it as a single `.rl` file, and answers leak questions with Cypher path queries, so every finding comes back as the path that explains it.

## Setup and run

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
git clone https://github.com/Funkey08/Blindfold.git
cd Blindfold
uv sync
uv run pytest
```

## Where the data lives

*Planned:* the committed audit store will live at `data/diabetes/blindfold.rl`.

## Data and licence

The demo dataset is the [UCI Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) dataset (Strack et al., 2014), released under CC BY 4.0. Blindfold drops the demographic columns (race, gender, age), weight and payer code before building the graph.

Blindfold's code is released under the MIT licence (see `LICENSE`).

## Disclosures

- **New project.** Blindfold was started on December 4, 2026, during the contest period. No earlier code is reused.
- **AI use.** The code and documentation are written with AI assistance (Anthropic Claude through the Hermes agent), directed and reviewed by the author.
