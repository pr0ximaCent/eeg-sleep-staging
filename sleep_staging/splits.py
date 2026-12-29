"""Two ways to split the data. One is honest, the other flatters the model."""

import numpy as np
from sklearn.model_selection import GroupKFold, KFold


def make_folds(people, how="person", n_folds=5, seed=0):
    """Yield (train, validation, test) index arrays.

    person  everyone in the test fold is completely new to the model
    random  epochs are shuffled, so the same person is in training and test
    """
    index = np.arange(len(people))
    rng = np.random.default_rng(seed)
    if how == "person":
        # Outside the test fold there must be one person to train on and one to validate on.
        if n_folds < 3 or len(np.unique(people)) < n_folds:
            raise ValueError(f"need 3 or more folds and at least one person per fold, got {n_folds} folds "
                             f"and {len(np.unique(people))} people")
        for rest, test in GroupKFold(n_folds).split(index, groups=people):
            names = rng.permutation(np.unique(people[rest]))
            val = np.isin(people[rest], names[: max(1, len(names) // 5)])
            yield rest[~val], rest[val], test
    elif how == "random":
        for rest, test in KFold(n_folds, shuffle=True, random_state=seed).split(index):
            rest = rng.permutation(rest)
            cut = len(rest) // 5
            yield rest[cut:], rest[:cut], test
    else:
        raise ValueError(f"unknown split {how!r}, choose 'person' or 'random'")
