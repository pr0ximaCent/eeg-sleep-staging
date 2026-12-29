"""Cross-validate both models under both splits and save every prediction.

    python -m sleep_staging.train              # full experiment
    python -m sleep_staging.train --quick      # 3 folds, 1 epoch, to check the setup
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from .data import load_all
from .models import MODELS
from .splits import make_folds


def scores(truth, guess):
    return {
        "accuracy": accuracy_score(truth, guess),
        "macro_f1": f1_score(truth, guess, average="macro", labels=range(5), zero_division=0),
        "kappa": cohen_kappa_score(truth, guess),
    }


def cross_validate(name, split, x, y, people, n_folds=5, **options):
    """Every epoch is predicted once, by a model that did not train on it."""
    guess = np.full(len(y), -1)
    for train, val, test in make_folds(people, split, n_folds):
        model = MODELS[name](**options).fit(x[train], y[train], x[val], y[val])
        guess[test] = model.predict(x[test])
    return guess


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--splits", nargs="+", default=["person", "random"], choices=["person", "random"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.folds, args.epochs = 3, 1

    x, y, people = load_all(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved, summary = {"truth": y, "person": people}, []
    for name in args.models:
        for split in args.splits:
            options = {"epochs": args.epochs} if name == "cnn" else {}
            guess = cross_validate(name, split, x, y, people, args.folds, **options)
            saved[f"{name}_{split}"] = guess
            row = {"model": name, "split": split} | scores(y, guess)
            summary.append(row)
            print("  ".join(f"{k} {v:.3f}" if isinstance(v, float) else v for k, v in row.items()), flush=True)
    np.savez_compressed(out / "predictions.npz", **saved)
    config = {"people": len(np.unique(people)), "sleep_epochs": len(y), "folds": args.folds, "training_epochs": args.epochs}
    (out / "summary.json").write_text(json.dumps({"config": config, "scores": summary}, indent=2))
    print(f"saved results in {out}")


if __name__ == "__main__":
    main()
