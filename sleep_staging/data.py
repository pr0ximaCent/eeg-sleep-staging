"""Download nights from Sleep-EDF and cut them into labelled 30-second pieces.

    python -m sleep_staging.data --people 20
"""

import argparse
from pathlib import Path

import mne
import numpy as np

STAGES = ("Wake", "N1", "N2", "N3", "REM")
CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
RATE = 100  # samples per second
EPOCH_SECONDS = 30
# The recordings use an older scoring system with stages 3 and 4. Both become N3.
LABELS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
MISSING = {39, 68, 69, 78, 79}  # these person numbers do not exist in the dataset


def load_night(psg_path, hypnogram_path, wake_minutes=30):
    """Return (signals [epochs, channels, samples], stage of each epoch)."""
    raw = mne.io.read_raw_edf(psg_path, include=list(CHANNELS), preload=True, verbose="error")
    raw.pick(list(CHANNELS))
    raw.filter(0.3, 35.0, verbose="error")
    signal = raw.get_data() * 1e6  # volts to microvolts
    if raw.info["sfreq"] != RATE:
        raise ValueError(f"expected {RATE} Hz, got {raw.info['sfreq']}")

    size = RATE * EPOCH_SECONDS
    n = signal.shape[1] // size
    stages = np.full(n, -1)  # -1 marks movement and unscored time
    for note in mne.read_annotations(hypnogram_path):
        first = int(round(note["onset"] / EPOCH_SECONDS))
        last = first + int(round(note["duration"] / EPOCH_SECONDS))
        stages[first:last] = LABELS.get(note["description"], -1)

    # Recordings last about 20 hours. Keep the night plus some wake on each side.
    asleep = np.flatnonzero(stages > 0)
    if len(asleep) == 0:
        raise ValueError(f"no sleep found in {hypnogram_path}")
    margin = wake_minutes * 60 // EPOCH_SECONDS
    keep = np.zeros(n, dtype=bool)
    keep[max(0, asleep[0] - margin) : asleep[-1] + margin + 1] = True
    keep &= stages >= 0

    x = signal[:, : n * size].reshape(len(CHANNELS), n, size).transpose(1, 0, 2)[keep]
    # Scale each channel by its own night. This uses no labels.
    middle = np.median(x, axis=(0, 2), keepdims=True)
    spread = np.subtract(*np.percentile(x, [75, 25], axis=(0, 2), keepdims=True))
    x = np.clip((x - middle) / spread, -20, 20)
    return x.astype(np.float32), stages[keep].astype(np.int64)


def prepare(people, nights=(1,), root="data"):
    """Download and convert the chosen people. Finished nights are skipped."""
    root = Path(root)
    (root / "raw").mkdir(parents=True, exist_ok=True)
    for person in people:
        for night in nights:
            target = root / f"person{person:02d}_night{night}.npz"
            if target.exists():
                continue
            files = mne.datasets.sleep_physionet.age.fetch_data(
                subjects=[person], recording=[night], path=str(root / "raw"), on_missing="warn", verbose="error"
            )
            if not files:
                print(f"person {person}, night {night}: not in the dataset, skipped")
                continue
            x, y = load_night(*files[0])
            np.savez_compressed(target, x=x, y=y, person=person, night=night)
            print(f"person {person}, night {night}: {len(y)} epochs", flush=True)


def load_all(root="data"):
    """Return (x, y, person of each epoch) for every prepared night."""
    files = sorted(Path(root).glob("person*_night*.npz"))
    if not files:
        raise FileNotFoundError(f"no prepared nights in {root!r}; run: python -m sleep_staging.data")
    nights = [np.load(f) for f in files]
    return (
        np.concatenate([n["x"] for n in nights]),
        np.concatenate([n["y"] for n in nights]),
        np.concatenate([np.full(len(n["y"]), int(n["person"])) for n in nights]),
    )


def fake_nights(n_people=6, epochs=60, seed=0):
    """Noise plus a stage-specific rhythm. Used by the tests, never for results."""
    rng = np.random.default_rng(seed)
    t = np.arange(RATE * EPOCH_SECONDS) / RATE
    y = np.tile(np.arange(5), n_people * epochs // 5)
    wave = np.sin(2 * np.pi * np.array([10, 6, 13, 1.5, 4])[y][:, None] * t)[:, None, :]
    x = 2 * wave + rng.normal(size=(len(y), 2, len(t)))
    return x.astype(np.float32), y.astype(np.int64), np.repeat(np.arange(n_people), epochs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--people", type=int, default=20, help="how many people to download (about 48 MB per night)")
    p.add_argument("--nights", type=int, nargs="+", default=[1], choices=[1, 2])
    p.add_argument("--data", default="data")
    args = p.parse_args()
    available = [i for i in range(83) if i not in MISSING]
    prepare(available[: args.people], args.nights, args.data)
