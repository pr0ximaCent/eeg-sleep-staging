# Sleep Stages From EEG

**Can a model read sleep stages from brain signals of people it has never seen?**

![EEG in each sleep stage and an expert-labelled night](assets/cover.png)

*Real data: one person from the dataset, labelled by an expert. No model output is shown here.*

> **Status:** code complete and tested. The full experiment has not been run yet, so there are no results below.

## The question

During the night the brain moves through stages: light sleep (N1, N2), deep sleep (N3) and dreaming sleep (REM). Experts label them by hand, 30 seconds at a time, which is slow. A model could help, but only if it works on **new people**.

A common mistake hides this. If the 30-second pieces are shuffled before splitting, the same person ends up in both training and test. The model can then recognize the *person* instead of the *sleep stage*, and its score looks too good. This project measures both splits side by side to show how large that effect is.

## The two models

| Model | How it works | Why it is here |
|---|---|---|
| **Band power** | Measures how much of the signal is slow or fast, then uses logistic regression | Simple, quick and easy to explain |
| **Small CNN** | Learns its own filters from the raw signal | Shows whether learned filters add anything |

The brain-wave bands are delta (0.5–4 Hz), theta (4–8), alpha (8–12), sigma (12–16) and beta (16–30). Deep sleep is mostly delta, as the slow waves in the N3 row above show.

## Method

![Method](assets/method.png)

- **Signal:** two EEG channels (Fpz-Cz and Pz-Oz), 100 samples per second, filtered to 0.3–35 Hz
- **Pieces:** 30 seconds each; the night is kept with 30 minutes of wake on each side
- **Labels:** Wake, N1, N2, N3, REM; the older stages 3 and 4 are merged into N3
- **Scaling:** each channel is scaled by its own night, without using labels
- **Testing:** 5-fold cross-validation, so every piece is predicted once by a model that never trained on it
- **Scores:** macro F1 (every stage counts equally), kappa (agreement beyond chance) and accuracy

Accuracy alone is misleading here, because N1 is rare and a model can ignore it and still look good.

## Results

Not run yet. After running the steps below, these files appear in `results/`:

| File | What it shows | What to look for |
|---|---|---|
| `table.md` | All scores for both models and both splits, ready to paste here | The rows tested on new people are the honest ones |
| `figures/hypnogram.png` | One full night, expert against model | Uses the *median* person, not the best one |
| `figures/confusion.png` | Which stages get mixed up | N1 is usually the hardest |
| `figures/leak.png` | Scores on new people against shuffled pieces | The gap is the false gain from a bad split |
| `predictions.npz`, `summary.json` | The raw predictions and scores | |

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/eeg-sleep-staging.git
cd eeg-sleep-staging
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code picks the GPU by itself when there is one.

### 2. Check that it works

```bash
pytest                                       # tests on small made-up signals
python -m sleep_staging.data --people 3      # about 150 MB
python -m sleep_staging.train --quick
```

`--quick` uses 3 folds and needs at least 3 people. The full run uses 5 folds and needs at least 5.

### 3. Run the experiment

```bash
python -m sleep_staging.data --people 20     # about 1 GB, continues where it stopped
python -m sleep_staging.train
python -m sleep_staging.plot                 # writes the figures and the table
```

| Option | Default | Meaning |
|---|---|---|
| `data --people` | 20 | How many people to download, up to 78 |
| `data --nights` | 1 | Which nights to use: `1`, `2` or `1 2` |
| `train --models` | both | `bandpower`, `cnn` |
| `train --splits` | both | `person`, `random` |
| `train --epochs` | 20 | Training passes for the CNN |

## Files

```
sleep_staging/
  data.py      downloads nights, cuts and labels them
  splits.py    the honest split and the leaky one (start here)
  models.py    band power model and small CNN
  train.py     cross-validation and scores
  plot.py      figures and table
tests/         checks that no person is in two splits, and more
assets/        README images and the script that draws them
results/       created by the experiment
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Add your own model | Give it `fit` and `predict`, add it to `MODELS` in `models.py` and to `NAMES` in `plot.py` |
| Let the model see the pieces before and after | `load_all` in `data.py`, then `build_cnn` in `models.py` |
| Use one channel, as a home device would | `CHANNELS` in `data.py`, then delete the prepared `.npz` files |
| Compare younger and older people | Group the saved predictions by person |
| Show what the CNN looks at | The first layer in `build_cnn` holds half-second filters you can plot |

## Limitations

- Each piece is judged alone. Experts also look at what came before and after.
- All recordings come from one study of healthy people, so patients and other equipment are not covered.
- Labels come from one scoring per night, and experts do not always agree with each other.
- This is a learning project, not a medical tool.

## Data

[Sleep-EDF Database Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) from PhysioNet, Sleep Cassette part. Open Data Commons Attribution License. The data is not stored in this repo; the cover image is drawn from one recording.
