# Math Formula Images to LaTeX (im2latex-100k)

The input is an image of a math formula and the output is the corresponding sequence of LaTeX tokens. For example, the image of $x^I(\sigma + 2\pi, \tau)$ gives `x ^ { I } ( \sigma + 2 \pi , \tau )`. Two models are compared: DenseNet + LSTM (Model 1) and DenseNet + LSTM + attention (Model 2). Extensions: a GRU version of both models (replacing the LSTM), and beam search decoding instead of greedy.

## How to run

Each file runs top to bottom, and its parameters are variables at the top of the file (edit them in the file and rerun). Shared functions live in `data.py` (loading and preparing data), `model.py` (model architecture) and `decode.py` (greedy / beam search decoding).

| File | Purpose |
|---|---|
| `get_latex_dataset.py` | Downloads the dataset to `data/im2latex-100k/` (needed only once) |
| `eda.ipynb` | EDA notebook: image counts, sizes, empty labels, blank images, sample images and token statistics |
| `data.py` | Loads the dataset, converts images to grayscale, encodes formulas |
| `model.py` | Builds the encoder and the decoder with shared weights |
| `decode.py` | Generates sequences from images with greedy / beam search |
| `train.py` | Trains one model, selected by `CELL` (`"lstm"` / `"gru"`) and `USE_ATTENTION` (`True` / `False`) |
| `evaluate.py` | Evaluates the 4 models on the test set; the decoding method is set by `BEAM` (1 = greedy, 5 = beam search) |
| `figures.py` | Draws the figures for the report |

Open `eda.ipynb` in Jupyter or VS Code and run the cells from top to bottom. Run the other files from the project root:

```powershell
uv run python task3_im2latex/get_latex_dataset.py
uv run python task3_im2latex/train.py
uv run python task3_im2latex/evaluate.py
uv run python task3_im2latex/figures.py
```

**Evaluation** is on the test set, run only after the models are finalized. Results are written to `task3_im2latex/artifacts/eval_<tag>.json` (overall metrics and metrics by formula length), where `<tag>` is `test` (greedy) or `test_beam5`. Beam search is about 3.5 times slower than greedy.

**Report figures** (PNG, saved to `task3_im2latex/artifacts/figures/`): loss curves of the 4 models (`training_curves.png`) and attention maps of the two Model 2 versions (`attention_map_lstm.png`, `attention_map_gru.png`). They need the dataset, plus the vocabulary (`vocab.json`), training histories and weights saved in `task3_im2latex/artifacts/`.

## Data

The original split of [yuntian-deng/im2latex-100k](https://huggingface.co/datasets/yuntian-deng/im2latex-100k) is used as is. It is a pre-cropped version of the IM2LATEX-100K dataset (Deng et al., 2017).

| Split | Images | Used for |
|---|---|---|
| Train | 55,033 | Training the models, building the vocabulary |
| Val | 6,072 | Picking the best epoch, reducing the learning rate, early stopping |
| Test | 6,810 | Final evaluation. 22 images with empty labels are dropped, leaving 6,788 |

All images are 320×64, with the formula in the top-left corner at its original aspect ratio. Images are converted to grayscale and not resized. Formulas are already tokenized with spaces: the vocabulary has the 507 tokens of the training set plus 4 special tokens `<pad>`, `<start>`, `<end>`, `<unk>`. The longest formula in train and val has 150 tokens, so sequences are 152 long after adding `<start>` and `<end>`. Tokens not seen in train are replaced by `<unk>`; val and test each have only 8 formulas containing such tokens. `{` and `}` alone make up 33.6% of all tokens. Details: `eda.ipynb`.

## Model

**DenseNet encoder**, following the poster by Zheng, Zhou and Hu (Stanford):

- First layer: 3×3 conv, 64 channels, BN, ReLU, 2×2 max pooling.
- 4 dense blocks, each with 4 layers of BN–ReLU–1×1 conv (4g channels)–BN–ReLU–3×3 conv (g channels), with growth rate g of 16, 32, 32, 32 respectively. Each layer receives the features of all previous layers, which keeps small details such as superscripts and subscripts.
- Between blocks there is only BN and max pooling (2,2), (2,1), (1,2). The image is downsampled by exactly 8, giving an 8×40 grid with 64 + 4·(16+32+32+32) = 512 channels.
- The grid is flattened into 320 vectors, projected to 512 dimensions, and added to learned position vectors.
- All BN layers use momentum 0.9. With the default 0.99, the model trains well but ignores the image when it generates sequences on its own.

**LSTM decoder** with 512 units and 256-dimensional embeddings. The initial state comes from the mean of the 320 image vectors. The **GRU** version replaces the LSTM with a GRU of the same size (only an h state, no c state) and has fewer parameters: 3,525,311 (without attention) and 3,787,456 (with attention).

- **Model 1** (4,180,159 parameters): no attention; the decoder sees the image only through its initial state.
- **Model 2** (4,442,304 parameters): at each step, Luong-style attention (dot product with a learned scale factor) computes weights over the 320 image vectors. The context vector is concatenated with the LSTM output, passed through a 512-unit tanh Dense layer, then a softmax over 511 tokens. Bahdanau attention is not used because Keras's `AdditiveAttention` creates a batch×151×320×512 array, about 6 GB at batch size 64.

**Training** uses teacher forcing, cross-entropy that ignores `<pad>`, Adam 1e-3, batch size 64, at most 20 epochs, seed 42. The learning rate is halved when `val_loss` does not improve for 1 epoch (minimum 1e-5). Training stops when `val_loss` does not improve for 3 epochs, keeping the weights with the lowest `val_loss`. **Decoding** runs for at most 151 steps, with greedy search (pick the most likely token at each step) or beam search (keep the k sequences with the highest total log-probability at each step, then pick the sequence with the highest average log-probability per token so that short sequences are not favored).

## Evaluation

The output is a token sequence rather than a number, so the standard image-to-LaTeX metrics are used instead of R², NSE, MAE and RMSE. All three are computed at the token level on sequences the model generates on its own; 1 is perfect:

| Metric | Formula | Meaning |
|---|---|---|
| Exact match | $\frac{1}{N}\sum_i \mathbb{1}[\hat y_i = y_i]$ | % of formulas that are fully correct |
| BLEU-4 | $BP \cdot \exp\big(\tfrac14\sum_{n=1}^{4}\log p_n\big)$ | $p_n$: fraction of predicted n-grams found in the reference, computed over the whole set. $BP = 1$ if the total predicted length $c$ is greater than the reference length $r$, otherwise $e^{1-r/c}$ |
| Edit similarity | $1-\sum_i ED(y_i,\hat y_i) / \sum_i \max(\lvert y_i\rvert,\lvert \hat y_i\rvert)$ | $ED$: number of tokens to insert, delete or substitute (Levenshtein) |

Token-level exact match is lower than the real accuracy, because one formula can be written in several ways that render identically, for example `\qquad` and seven `\;`, or a redundant outer `{ }` pair.

## Results

Training results (val set, teacher forcing, for monitoring only):

| | Best epoch | `val_loss` | Token accuracy |
|---|---|---|---|
| Model 1: DenseNet + LSTM | 20/20 | 1.016 | 73.6% |
| Model 1: DenseNet + GRU | 20/20 | 1.024 | 73.5% |
| Model 2: DenseNet + LSTM + attention | 13/16 (early stopped) | 0.138 | 96.5% |
| Model 2: DenseNet + GRU + attention | 10/13 (early stopped) | 0.137 | 96.5% |

Both Model 1 versions are still improving slowly at epoch 20, with high train and val loss (about 0.8 and 1.0): the model underfits. For both Model 2 versions, from around epoch 10 the train loss keeps falling while `val_loss` levels off (at the best epoch, the LSTM version has a train loss of 0.055 against 0.138 on val): the train–val gap widens, but `val_loss` does not rise again, so the team considers it acceptable; early stopping kept the weights from the epoch with the lowest `val_loss`. The GRU version reaches a similar level to the LSTM version, 3 epochs earlier.

**Final results on the test set** (6,788 images):

| | Decoding | Exact match | BLEU-4 | Edit similarity |
|---|---|---|---|---|
| Model 1: DenseNet + LSTM | greedy | 0.9% | 0.392 | 0.435 |
| | beam 5 | 1.1% | 0.402 | 0.446 |
| Model 1: DenseNet + GRU | greedy | 0.8% | 0.401 | 0.445 |
| | beam 5 | 1.0% | 0.409 | 0.452 |
| Model 2: DenseNet + LSTM + attention | greedy | 40.0% | 0.892 | 0.917 |
| | beam 5 | **40.9%** | **0.896** | **0.926** |
| Model 2: DenseNet + GRU + attention | greedy | 39.5% | 0.889 | 0.914 |
| | beam 5 | 40.7% | 0.895 | 0.924 |

Observations:

- **Attention is the deciding factor.** Without attention, the decoder sees the image only through its initial state, so it gets almost no formula fully right (about 1%), with an edit similarity of about 0.44. With attention, exact match rises to about 40% and edit similarity to about 0.92.
- **LSTM and GRU are almost equal.** The gap is under 0.5 percentage points of exact match and at most 0.01 BLEU-4 / edit similarity: LSTM is slightly ahead in Model 2, GRU slightly ahead in Model 1. This gap is too small to say which is better. GRU has fewer parameters (3.79 million vs. 4.44 million in Model 2) and reaches its best `val_loss` 3 epochs earlier.
- **Beam 5 beats greedy for all 4 models on all 3 metrics.** For Model 2, exact match rises by 0.9 (LSTM) and 1.1 (GRU) percentage points. In return, beam search is about 3.5 times slower.
- **Longer formulas are harder.** Exact match of Model 2 (LSTM, greedy) drops from 65% (1–20 tokens) to 3% (over 100 tokens), but edit similarity only drops from 0.92 to 0.78: long formulas are still mostly right, just rarely fully right.

Best configuration: Model 2 (DenseNet + LSTM + attention) with beam 5. Report figures: `task3_im2latex/artifacts/figures/` (`training_curves.png`, `attention_map_*.png`).

## References

- Y. Deng, A. Kanervisto, J. Ling, A. M. Rush. *Image-to-Markup Generation with Coarse-to-Fine Attention*. ICML 2017. [arXiv:1609.04938](https://arxiv.org/abs/1609.04938)
- J. Zheng, Z. Zhou, Z. Hu. *Image To LaTeX: A Neural Network Approach*. Poster, Stanford University.
- G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. *Densely Connected Convolutional Networks*. CVPR 2017. [arXiv:1608.06993](https://arxiv.org/abs/1608.06993)
- M.-T. Luong, H. Pham, C. D. Manning. *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)
- K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL 2002.
