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
  cifar-10.ipynb      CIFAR-10 loaded from the raw pickle batches; 3072→128→10 MLP
                      baseline with hand-written stable cross-entropy
decision_trees/
  tree.ipynb          binary decision tree classifier with Gini impurity
makemore/
  makemore.ipynb      character-level bigram model over 32k names
  makemore2.ipynb     MLP language model: 3-character context, learned embeddings
  makemore3.ipynb     same MLP with proper init and BatchNorm; then a 5-layer version
  makemore4.ipynb     backprop by hand through the MLP, BatchNorm and cross-entropy
  makemore5.ipynb     WaveNet-style tree: 8-character context merged two at a time
  mymm.ipynb          both models again from a blank notebook: raw tensors, no classes, no lecture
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
  cifar-10.ipynb      CIFAR-10 CNNs on the same hand-written conv/pool: 2-conv,
                      then 6-conv; normalisation, flip + crop augmentation,
                      confusion matrix; 82.9% on the test set, Kaggle 0.8288
  cifar_submission.csv
                      Kaggle CIFAR-10 late submission (300,000 rows)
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

## CIFAR-10 data (needed for both `cifar-10.ipynb` notebooks)

The official python version, unpacked into `<folder>/data/cifar-10/`:

```bash
cd neural_network           # or convolutional_neural_network
mkdir -p data/cifar-10 && cd data/cifar-10
curl -LO https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
md5sum cifar-10-python.tar.gz     # c58f30108f718f92721af3b95e74349a
tar xzf cifar-10-python.tar.gz    # → cifar-10-batches-py/
```

## Kaggle data (needed for `mnist/` and `convolutional_neural_network/`)

```bash
cd mnist                    # or convolutional_neural_network
kaggle competitions download -c digit-recognizer -p data/
unzip data/digit-recognizer.zip -d data/
```

## Kaggle CIFAR-10 data (only for the submission cells in `convolutional_neural_network/cifar-10.ipynb`)

Kaggle's test set is 300,000 PNGs in a 7-Zip archive; accept the competition rules on
Kaggle first.

```bash
cd convolutional_neural_network
kaggle competitions download -c cifar-10 -p data/cifar-10-kaggle/
cd data/cifar-10-kaggle
unzip cifar-10.zip test.7z sampleSubmission.csv
pip install py7zr
python -c "import py7zr; py7zr.SevenZipFile('test.7z').extractall('.')"   # → test/1.png … test/300000.png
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
- **CIFAR-10 MLP** — the five training batches are read straight from the pickle files,
  joined into 50,000 × 3072 and reshaped to 3 × 32 × 32 (the rows are already
  channel-major, so no transpose). Images and labels are checked visually after the
  seeded 80/20 shuffle. Cross-entropy is derived by hand from −Σ y log p: the max-shift
  guards against overflow and a zero denominator, and computing log p as
  z − log Σ eᶻ (instead of log of the softmax) avoids log(0). Mini-batches of 128,
  learning rate dropped ×10 at epoch 10, 20 epochs:

  | Run | Init (layer 1 / 2) | lr | Val acc |
  |---|---|---|---|
  | A | 0.01 / 0.01 | 0.1 → 0.01 | **0.484** |
  | B | He: 0.026 / 0.125 | 0.1 → 0.01 | 0.452 |
  | C | He: 0.026 / 0.125 | 0.05 → 0.005 | 0.475 |

  He init alone made it worse: the gradient reaching layer 1 is scaled by layer 2's
  weights, which He made 12× larger, so the same learning rate overshot. Halving the
  learning rate recovered most of it, but on a shallow net with un-centred 0–1 inputs
  the init scale barely matters (A vs C is within single-seed noise). ~48% is the ceiling
  of a flat MLP on CIFAR — it has no notion of neighbouring pixels — so the next step is a CNN.
  The notebook contains run C; A and B are recorded here.
- **Decision trees** — Gini impurity per split, exhaustive search over every
  feature and unique threshold, recursion until `max_depth` or a pure node.
  Prediction walks the tree stored as nested dicts.
- **makemore** — bigram counts over 32k names, rows normalised into probability
  distributions, sampled with `torch.multinomial`; then the same model as a one-hot 27×27 neural net
  trained by gradient descent, which converges to the counts model. Following Karpathy's series.
- **makemore 2** — an MLP over the previous 3 characters (Bengio et al. 2003): 10-dim
  learned embeddings, 200 tanh units, 11.9k params. Learning rate picked with a sweep
  (10^-3 to 1 over 1,000 steps), then 300k steps at 0.1, dropped to 0.01 after 200k.
  80/10/10 split by name. Loss: train 2.076, val 2.131, test 2.130 (the bigram counts model: 2.45, on all names).
- **makemore 3** — the same MLP, fixed at initialization. Scaled weights (5/3 tanh gain over
  √fan_in) and a near-zero output layer bring the first loss to 3.32, close to −log(1/27) = 3.30.
  BatchNorm by hand, with running stats used at eval. Then rebuilt as `Linear` /
  `BatchNorm1d` / `Tanh` classes, 5 hidden layers (47.6k params), with activation, gradient
  and update-ratio plots. Val loss:

  | Model | Train | Val |
  |---|---|---|
  | 1 hidden layer + init fix + BatchNorm | 2.068 | 2.108 |
  | 5 hidden layers + BatchNorm | 2.012 | 2.084 |

  Test, used once on the 5-layer model: 2.085, the same as val.
  Depth barely helps: with only 3 characters of context, there isn't much more to learn.
- **makemore 4** — no `loss.backward()`: every gradient written by hand, one forward variable
  at a time, from the loss through cross-entropy, tanh, BatchNorm and both linear layers down
  to the embedding table. Each is checked against PyTorch's autograd: all 26 match, exactly or
  to within 4e-9 (float32 rounding). Then the shortcuts: cross-entropy's backward in one line
  (softmax, minus 1 at the correct class, over n) and BatchNorm's in one formula; both match.
- **makemore 5** — a WaveNet-style tree (van den Oord et al. 2016) over the previous 8
  characters: `FlattenConsecutive(2)` merges neighbours in 3 rounds (8 → 4 → 2 → 1), each
  followed by `Linear` / `BatchNorm1d` / `Tanh`, wrapped in `Embedding` and `Sequential`
  classes. BatchNorm fixed for 3D input: statistics over batch *and* position, `dim=(0, 1)`.

  | Model | Train | Val |
  |---|---|---|
  | makemore 3, 5 layers, 3-char context | 2.012 | 2.084 |
  | WaveNet, 22k params (n_embd 10, n_hidden 68) | 1.914 | 2.021 |
  | WaveNet, 76k params (n_embd 24, n_hidden 128) | 1.665 | 2.061 |

  The longer context helps: 2.084 → 2.021 at a similar size. The 76k row is not a clean run:
  its training cell ran more than once on the same weights (step-0 loss 2.16, not ≈3.30), so it
  saw more than 200k steps and overfit (train–val gap 0.40 vs 0.11). The notebook holds this
  76k run; the 22k numbers are recorded here.
- **mymm** — makemore 3 and 5 rebuilt from scratch, without the lecture: raw tensors, no
  classes, BatchNorm by hand with running stats (over `(0, 1)` in the WaveNet). 8-character
  context, 30-dim embeddings, 128 hidden units, 40k steps (lr 0.1, then 0.01 after 20k).

  | Model | Train | Val |
  |---|---|---|
  | MLP + BatchNorm, 8 characters flattened at once | 2.017 | 2.068 |
  | WaveNet, 3 levels (~78k params) | 1.953 | 2.029 |

  Same data, context, steps and schedule: merging characters two at a time beats flattening
  all 8 into one layer. A first run reused the MLP's trained embeddings for the WaveNet
  (val 2.021); with fresh embeddings it's 2.029, a gap no bigger than seed noise.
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
- **CIFAR-10 CNN** — the same hand-written `convolution` and `max_pooling` as the MNIST CNN,
  now on 3-channel images; same seeded 40k/10k split as the CIFAR MLP. Every choice below
  was made on validation; the test set was evaluated once, at the end.

  - *Stage 1:* conv 3×3 (3→16) → ReLU → pool → conv (16→32) → ReLU → pool → linear
    (2048→10), He init.
  - *Per-channel normalisation:* mean and std of each colour channel computed on the
    training split only (0.491 / 0.482 / 0.447 and 0.247 / 0.244 / 0.262) and applied to
    train, val and test.
  - *Stage 2:* three blocks of conv → ReLU → conv → ReLU → pool with 32, 64 and 128
    channels, then linear (2048→10): 307,498 parameters. All 14 tensors sit in one
    `params` list, so the gradient reset and the SGD update are a loop.
  - *Augmentation (training batches only):* a random horizontal flip, then pad by 4 and
    take a random 32×32 crop (a shift of up to 4 px each way).
  - *Training:* mini-batches of 128, lr 0.05 dropped ×10 once; evaluation in chunks of
    1,000.

  | Model | Epochs (lr drop) | Train acc | Val acc |
  |---|---|---|---|
  | MLP (from `neural_network/`) | 20 (10) | 0.512 | 0.475 |
  | Stage 1 CNN | 20 (10) | 0.701 | 0.643 |
  | + normalisation | 20 (10) | 0.738 | 0.663 |
  | Stage 2 CNN | 20 (10) | 0.983 | 0.725 |
  | + flip | 20 (10) | 0.881 | 0.770 |
  | + flip and crop | 20 (10) | 0.800 | 0.766 |
  | + flip and crop | 40 (30) | 0.894 | **0.825** |

  **Test accuracy: 0.829** (loss 0.516), against 0.825 on validation.

  **Kaggle late submission: 0.82880** (public and private). Kaggle's test set is 300,000
  PNGs, with the real test images hidden among junk. They are read in file-number order,
  permuted from height × width × colour to colour-first, and normalised with the
  training-set statistics. Predictions are made in chunks of 1,000 and written out as
  class names.

  What the runs showed:
  - Stage 1 was capacity-limited: training accuracy stalled at ~0.74. Normalisation
    added 2 points and sped up the first epochs. Lowering the lr to 0.02 made
    the curve smoother but ended worse (0.643): the larger steps found a better region
    before the drop.
  - Stage 2 had the opposite problem. After epoch 10 training loss kept falling while
    validation loss climbed from 0.92 to 1.16 — memorisation. The flip cut the
    train–val gap from 26 to 11 points; the crop cut it to 3, but at 20 epochs accuracy
    didn't move. The harder task needed more training time, and 40 epochs with the drop at
    30 gave the last 6 points.
  - Confusion matrix on validation: cat is the weakest class (66% recall) and automobile
    the strongest (92%). Cat↔dog alone accounts for 272 of the 1,749 errors (16%). The
    next pairs are airplane↔bird (99) and airplane↔ship (87), possibly a shared sky or
    sea background. Only 19% of errors cross between animals and vehicles.

  Caveats: one seed per setting. The run is deterministic: a re-run after a kernel restart
  matched the earlier log to the 4th decimal on every epoch. The flip-only and the
  20-epoch flip-and-crop runs were recorded before the notebook was rearranged; their
  outputs are not in it. Flip-only was never trained for 40 epochs, so the final gain
  can't be split between the crop and the longer schedule.
