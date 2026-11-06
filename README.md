# deeplearning

Machine learning implemented from scratch in NumPy — no scikit-learn, no autograd.

```
linear_regression/
  file.ipynb          gradient descent on a 1D fit, then a vectorised
                      LinearRegression class; loss-surface and descent-path plots
  house_prices.ipynb  Kaggle House Prices end to end, including Ridge
decision_trees/
  tree.ipynb          binary decision tree classifier with Gini impurity
makemore/
  makemore.ipynb      character-level bigram model over 32k names
```

## Setup

Each folder has its own `requirements.txt`:

```bash
cd linear_regression        # or makemore, decision_trees
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Kaggle data (needed for `house_prices.ipynb`)

The dataset isn't committed. Download it into `linear_regression/data/`:

```bash
cd linear_regression
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/
unzip data/house-prices-advanced-regression-techniques.zip -d data/
```

Needs the Kaggle CLI (`pip install kaggle`) and an API token at `~/.kaggle/kaggle.json`
(Kaggle → Account → Create New API Token), `chmod 600`.

Or download manually from the [competition page](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
and unzip into `linear_regression/data/` so it contains `train.csv` and `test.csv`.

`makemore/names.txt` **is** committed — no setup needed there.

## Notes

- **Linear regression** — gradient descent by hand, both the scalar and the matrix
  formulation. The loss-surface plots show the actual path the parameters take downhill.
- **House prices** — missing-value handling, one-hot encoding, train/val split,
  standardisation **fitted on train only and applied to validation and test**, Ridge
  regularising the weights but not the bias, and an alpha sweep. The target is
  log-transformed and predictions are exponentiated back.
- **Decision trees** — Gini impurity per split, exhaustive search over every
  feature and unique threshold, recursion until `max_depth` or a pure node.
  Prediction walks the tree stored as nested dicts.
- **makemore** — bigram counts over 32k names, rows normalised into probability
  distributions, sampled with `torch.multinomial`. Following Karpathy's series.
