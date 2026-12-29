import sys

import numpy as np
import pytest

from sleep_staging import data, plot, train
from sleep_staging.models import BANDS, CNNModel, band_power
from sleep_staging.splits import make_folds


@pytest.fixture(scope="module")
def nights():
    return data.fake_nights()


def test_person_split_never_shares_a_person(nights):
    people = nights[2]
    tested = []
    for tr, va, te in make_folds(people, "person", 3):
        groups = [set(people[i]) for i in (tr, va, te)]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert all(groups)
        tested += list(te)
    assert sorted(tested) == list(range(len(people)))


def test_random_split_shares_people_but_not_epochs(nights):
    people = nights[2]
    for tr, va, te in make_folds(people, "random", 3):
        assert set(people[tr]) & set(people[te])
        assert len(np.unique(np.concatenate([tr, va, te]))) == len(people)


def test_three_people_with_very_different_amounts_of_data_still_work():
    people = np.repeat([0, 1, 2], [500, 20, 20])
    assert all(len(tr) and len(va) and len(te) for tr, va, te in make_folds(people, "person", 3))


@pytest.mark.parametrize("n_folds", [2, 5])
def test_too_few_folds_or_people_gives_a_clear_error(n_folds):
    with pytest.raises(ValueError, match="people"):
        list(make_folds(np.array([0, 0, 1, 1]), "person", n_folds))


def test_band_power_finds_a_slow_wave_in_the_delta_band():
    t = np.arange(3000) / 100
    x = np.sin(2 * np.pi * 2 * t)[None, None].repeat(2, axis=1)
    delta_share = band_power(x)[0, :2]
    assert (delta_share > 0.95).all()
    assert band_power(x).shape == (1, 2 * (len(BANDS) + 1))


def test_cnn_learns_an_easy_problem(nights):
    x, y, people = nights
    tr, va, te = next(make_folds(people, "person", 3))
    model = CNNModel(epochs=8, batch_size=32).fit(x[tr], y[tr], x[va], y[va])
    assert (model.predict(x[te]) == y[te]).mean() > 0.6  # chance is 0.2


def test_whole_pipeline_writes_every_output(nights, tmp_path, monkeypatch):
    x, y, people = nights
    for p in np.unique(people):
        np.savez(tmp_path / f"person{p:02d}_night1.npz", x=x[people == p], y=y[people == p], person=p, night=1)
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["train", "--quick", "--data", str(tmp_path), "--out", str(out)])
    train.main()
    figures = plot.make_all(out)
    assert {f.name for f in figures.iterdir()} == {"hypnogram.png", "confusion.png", "leak.png"}
    assert "New people" in (out / "table.md").read_text()
