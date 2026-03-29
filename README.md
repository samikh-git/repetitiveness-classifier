# Repetitiveness / entropy calculator (backend)

Python tooling to **measure text entropy**, build **word n-gram entropy gradients**, and train a **classifier** (e.g. SVM) to separate *repetitive* vs *non-repetitive* writing—using either **LLM-generated** essays or your own CSV data.

## Features

- **Text pipeline** (`src/utils.py`): normalize text, word n-grams, Shannon entropy (bits), entropy gradient across n-gram sizes, and interpolation to a fixed-length feature vector.
- **Synthetic data** (`src/data_generation.py`): calls the Anthropic API with constrained prompts and writes labeled rows to `src/assets/data.csv`.
- **Training** (`src/svm_training.ipynb`): load CSV, featurize with `entropy_gradient` + `normalize_gradient`, train an sklearn `Pipeline` (scaler + SVM).

## Requirements

- **Python 3.12+**
- Dependencies are listed in `pyproject.toml`. Install with [uv](https://github.com/astral-sh/uv) or pip:

```bash
cd backend
uv sync
# or: pip install -e .
```

For the notebook you’ll also need **pandas** and a Jupyter environment (e.g. `pip install pandas jupyter` or your existing conda env).

## Configuration

Data generation expects an Anthropic API key. Create `backend/.env`:

```bash
ANTHROPIC_API_KEY=your_key_here
```

`data_generation.py` loads it via `dotenv`.

## Usage

**Generate labeled samples** (writes `src/assets/data.csv`):

```bash
cd backend
uv run python src/data_generation.py
```

**Train / evaluate**: open `src/svm_training.ipynb` and run cells from the top (point `read_csv` at `assets/data.csv` or another file with `text` and `label` columns).

**Library imports**: run notebooks or scripts with `backend` on `PYTHONPATH`, or from `backend/src`:

```bash
cd backend/src
python -c "from utils import entropy_gradient; print(entropy_gradient('a b c d e'))"
```

## Layout

| Path | Role |
|------|------|
| `src/utils.py` | Entropy, gradients, normalization |
| `src/data_generation.py` | LLM dataset builder |
| `src/svm_training.ipynb` | Featurization + SVM training |
| `src/assets/data.csv` | Example generated dataset |
| `src/assets/blogtext.csv` | Optional external corpus (large) |

## License

Add a license if you distribute this repo.
