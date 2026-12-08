# Traffic-forecasting-Im2latex

This repo contains two deep learning tasks, implemented with TensorFlow/Keras, with the environment managed by [uv](https://docs.astral.sh/uv/).

| | Task | Model | Details |
|---|---|---|---|
| **Task 2** | Traffic volume forecasting on the I-94 interstate: 12 or 24 hours of history are used to forecast the next 5 hours | GRU encoder–decoder, with/without attention | [task2_forecasting/README.md](task2_forecasting/README.md) |
| **Task 3** | Recognizing math formula images as LaTeX token sequences (im2latex-100k) | DenseNet encoder + LSTM/GRU decoder, with/without attention; greedy or beam search decoding | [task3_im2latex/README.md](task3_im2latex/README.md) |

## Main results

**Task 2**, test set. `24h_profile_attention` is the configuration selected on validation, and `24h_profile_no_attention` is the version without attention. MAE and RMSE are in vehicles/hour.

| Configuration | MAE | RMSE | R² = NSE |
|---|---:|---:|---:|
| `24h_profile_attention` | 223.037 | 334.646 | 0.971 |
| `24h_profile_no_attention` | 225.883 | 331.348 | 0.972 |

**Task 3**, test set, beam 5 decoding:

| Model | Exact match | BLEU-4 | Edit similarity |
|---|---:|---:|---:|
| Model 1: DenseNet + LSTM | 1.1% | 0.402 | 0.446 |
| Model 2: DenseNet + LSTM + attention | **40.9%** | **0.896** | **0.926** |

The full tables (including the GRU versions and greedy decoding) are in each task's README.

## Repository structure

```text
.
├── task2_forecasting/   # Task 2: code and README
├── task3_im2latex/      # Task 3: code, EDA notebook (eda.ipynb) and README
├── pyproject.toml       # Project and dependency declaration
├── uv.lock              # Locked dependency versions
└── .python-version      # Python 3.11
```

Data and training outputs are not in git (see `.gitignore`):

| Folder | Contents | How to get it |
|---|---|---|
| `data/im2latex-100k/` | Task 3 dataset | Download with the script, see [Data](#data) |
| `task2_forecasting/data/` | Task 2 raw CSV and processed table | Provide the raw CSV yourself; preprocessing creates the processed table |
| `task2_forecasting/artifacts/` | Task 2 models and results | Created when running Task 2 training |
| `task3_im2latex/artifacts/` | Task 3 weights, vocabulary, training history, evaluation results and figures | Created by `train.py`, `evaluate.py` and `figures.py` (the models were trained on a Kaggle GPU) |

## Setup

All commands in this README are run from the repository root.

### 1. Install uv

On Linux/macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Reopen the terminal after installing, then check:

```bash
uv --version
```

See the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) for other operating systems.

### 2. Install Python and sync dependencies

The project uses Python 3.11, as set in `.python-version`.

```bash
uv python install 3.11
uv sync
```

`uv sync` creates the `.venv` environment and installs the dependencies from `pyproject.toml` and `uv.lock`, including `ipykernel` from the default `dev` group. When running commands with `uv run`, there is no need to activate `.venv` manually.

### 3. Activate the virtual environment (optional)

On Linux/macOS (Bash or Zsh):

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

After activation, the terminal usually shows a `(.venv)` prefix and `python` can be used directly. To leave the virtual environment:

```bash
deactivate
```

### 4. Register the notebook kernel

```bash
uv run python -m ipykernel install --user --name traffic-forecasting-im2latex --display-name "Python (traffic-forecasting-im2latex)"
```

In VS Code, install the **Python** and **Jupyter** extensions, open the `.ipynb` file, then choose **Select Kernel → Python (traffic-forecasting-im2latex)**.

If you use JupyterLab, start it with:

```bash
uv run --with jupyter jupyter lab
```

Open the notebook and choose the **Python (traffic-forecasting-im2latex)** kernel. See also the [guide to using uv with Jupyter](https://docs.astral.sh/uv/guides/integration/jupyter/).

## Data

### Task 2: Metro Interstate Traffic Volume

Place the raw CSV file ([UCI Machine Learning Repository](https://doi.org/10.24432/C5X60B)) at:

```text
task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv
```

### Task 3: im2latex-100k

Download the [yuntian-deng/im2latex-100k](https://huggingface.co/datasets/yuntian-deng/im2latex-100k) dataset from Hugging Face (the first download needs Internet access):

```bash
uv run python task3_im2latex/get_latex_dataset.py
```

The script saves the splits with `save_to_disk` to `data/im2latex-100k/`. The exploratory data analysis (EDA) is in `task3_im2latex/eda.ipynb`. To load the saved data:

```python
from pathlib import Path
from datasets import load_from_disk

# Works from the project root or from task3_im2latex/ (e.g. in a notebook).
project_root = Path.cwd()
if project_root.name == "task3_im2latex":
    project_root = project_root.parent

ds = load_from_disk(str(project_root / "data" / "im2latex-100k"))
print(ds)
```

## Running the tasks

### Task 2

Task 2 code uses relative imports within the `task2_forecasting` package, so it is run as modules (`-m`):

```bash
uv run python -m task2_forecasting.preprocessing
uv run python -m task2_forecasting.train
uv run python -m task2_forecasting.evaluate
```

`train` deletes the previous results in `task2_forecasting/artifacts/` before training again. See the [Task 2 README](task2_forecasting/README.md) for configuration selection, output files and the forecast command (`predict`).

### Task 3

Task 3 files import each other directly (`from data import ...`), so they are run as scripts:

```bash
uv run python task3_im2latex/train.py
uv run python task3_im2latex/evaluate.py
uv run python task3_im2latex/figures.py
```

- `train.py` trains one model (selected by `CELL` and `USE_ATTENTION` at the top of the file) and overwrites the previous weights in `task3_im2latex/artifacts/`.
- `evaluate.py` evaluates the 4 models on the test set. It needs `vocab.json` and the `<name>.weights.h5` weights of all 4 models (`no_attention`, `attention`, `gru_no_attention`, `gru_attention`) in `task3_im2latex/artifacts/`.
- `figures.py` draws the report figures. It needs `vocab.json`, the `history_<name>.json` files of the 4 models and the weights of the 2 attention models.

See the [Task 3 README](task3_im2latex/README.md) for model details, evaluation metrics and a discussion of the results.
