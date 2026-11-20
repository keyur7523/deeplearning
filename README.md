# deeplearning

Machine learning implemented from scratch — no scikit-learn. NumPy first; the later
folders use PyTorch tensors and autograd, but layers, softmax and losses are written by hand (`neural_network/nn2.ipynb` is the
one deliberate bridge to `nn.Module` and the built-in loss).

```
linear_regression/
  file.ipynb          gradient descent on a 1D fit, then a vectorised
                      LinearRegression class; loss-surface and descent-path plots
  house_prices.ipynb  Kaggle House Prices end to end, including Ridge
neural_network/
  nn.ipynb            2-3-1 sigmoid net in NumPy, backprop by hand, XOR across seeds
  nn2.ipynb           the same XOR net in PyTorch: autograd, then nn.Module + optim
decision_trees/
  tree.ipynb          binary decision tree classifier with Gini impurity
makemore/
  makemore.ipynb      character-level bigram model over 32k names
mnist/
  keyur7523-digitrecognizer.ipynb
                      784→128→10 MLP on Kaggle Digit Recognizer; logistic
                      baseline, full-batch vs mini-batch, error analysis,
                      Kaggle submission
convolutional_neural_network/
  keyur7523-digitrecognizer.ipynb
                      the MNIST notebook extended with a CNN: conv2d and
                      max-pool written by hand, verified against PyTorch;
                      Kaggle submission
```

## Setup

Each folder has its own `requirements.txt`:

```bash
cd linear_regression        # or neural_network, makemore, decision_trees, mnist, convolutional_neural_network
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

## Kaggle data (needed for `mnist/` and `convolutional_neural_network/`)

```bash
cd mnist                    # or convolutional_neural_network
kaggle competitions download -c digit-recognizer -p data/
unzip data/digit-recognizer.zip -d data/
```

`makemore/names.txt` **is** committed — no setup needed there.

## Notes

- **Linear regression** — gradient descent by hand, both the scalar and the matrix
  formulation. The loss-surface plots show the actual path the parameters take downhill.
- **House prices** — missing-value handling, one-hot encoding, train/val split,
  standardisation **fitted on train only and applied to validation and test**, Ridge
  regularising the weights but not the bias, and an alpha sweep. The target is
  log-transformed and predictions are exponentiated back.
- **Neural network** — forward pass, binary cross-entropy and backprop derived by hand
  for a 2-3-1 sigmoid net, checked against numerical gradients. Trained on XOR across
  several seeds: most solve it, one sits on a long plateau with saturated sigmoids.
  `nn2.ipynb` rebuilds it in PyTorch — manual tensors with autograd, then `nn.Module`,
  `BCEWithLogitsLoss` and `optim.SGD`.
- **Decision trees** — Gini impurity per split, exhaustive search over every
  feature and unique threshold, recursion until `max_depth` or a pure node.
  Prediction walks the tree stored as nested dicts.
- **makemore** — bigram counts over 32k names, rows normalised into probability
  distributions, sampled with `torch.multinomial`; then the same model as a one-hot 27×27 neural net
  trained by gradient descent, which converges to the counts model. Following Karpathy's series.
- **MNIST** — numerically stable log-softmax and cross-entropy by hand, He init,
  seeded 80/20 train/val split, evaluation under `no_grad`, trained on the GPU.
  Validation accuracy:

  | Model | Val acc |
  |---|---|
  | Logistic regression (784→10), 1000 full-batch steps | 0.897 |
  | MLP (784→128→10), 1000 full-batch steps | 0.932 |
  | MLP, mini-batches of 128, 45 epochs | 0.971 |

  Kaggle public score for the 45-epoch model: **0.970**, matching validation.

  Validation loss flattens around epoch 40 while train accuracy reaches 99.7% —
  the model starts memorising, so training stops there.

  Error analysis on the validation set: 9 is the weakest class (94% recall), 1 and 0
  the strongest (~98–99%). Most errors are symmetric pairs of digits that share strokes —
  4↔9 and 7↔9 (~20 each), 3↔8, 3↔5. Looking at the misclassified 9s, about half are
  ambiguous handwriting; the other half are clear 9s that are slanted or have a curled
  tail. The MLP has one weight per pixel position, so the same stroke shifted a few
  pixels looks unrelated to it — the motivation for a CNN next.
- **CNN** — same data, split and seed as the MLP. Convolution is written by hand as nine
  shifted patches each multiplied against one kernel position (`einsum`), with zero
  padding; max-pool is a reshape into 2×2 blocks and a max. Both are checked against
  `F.conv2d` / `F.max_pool2d` (max difference 2.4e-7 and 0). Architecture:
  conv 3×3 (1→8) → ReLU → pool → conv 3×3 (8→16) → ReLU → pool → linear (784→10).
  Mini-batches of 128, lr 0.1 dropped to 0.01 at epoch 10, 20 epochs.

  | | MLP | CNN |
  |---|---|---|
  | Val accuracy | 0.971 | **0.981** |
  | Val loss | 0.100 | **0.064** |
  | Val errors (of 8,400) | 240 | **157** |
  | Parameters | ~102k | **~9.1k** |
  | Train / val accuracy | 0.997 / 0.971 | 0.990 / 0.981 |
  | Kaggle public score | 0.970 | **0.981** |

  Better with 11× fewer parameters and a smaller train/val gap — one 3×3 filter is
  reused at every position, so a stroke is recognised wherever it sits. Recall on 9 rises
  from 94.2% to 96.6% and on 8 from 95.1% to 97.3%; the 4↔9 and 7↔9 confusions fall from
  ~20 to ~15. The remaining misclassified 9s are mostly ones with an open or broken loop.

  Caveat: two things changed at once. Before the learning-rate drop (epoch 9) the CNN was
  at 0.976; the drop added the rest. Training accuracy has also stalled at 99.0%, so with
  only 8 and 16 channels the model is now capacity-limited — wider layers are the next step.

  The CNN's Kaggle submission was checked against the MLP's before uploading: 28,000 rows,
  765 predictions changed, the largest group being MLP "4" → CNN "9" (44) — the same
  4/9 confusion the validation error analysis pointed to.
