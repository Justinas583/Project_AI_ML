# Restricted goods: data, baseline and DistilBERT

The project predicts from a product description whether the product is on the EU Common High Priority list
(`data/high_priority.csv`: 50 six-digit HS codes of goods the EU treats as a priority in preventing the circumvention of
sanctions). The baseline, which is also the alternative specification, is a TF-IDF logistic regression; the main model
is a fine-tuned multi-task DistilBERT. Three notebooks, run in this order from this folder:

| Notebook | What it does | Output |
|---|---|---|
| `1_data_cleaning.ipynb` | Combines the raw sources in `data/` into one cleaned dataset with a fixed train / validation / test split. Runs in under a minute. | `data/combined.csv` (896,595 rows) |
| `2_baseline.ipynb` | The baseline, a TF-IDF logistic regression: is a product on the EU Common High Priority list? Runs in about 2 minutes. | `tfidf_baseline.npz`, `data/baseline_scores.csv` |
| `3_distilbert_finetuning.ipynb` | Fine-tunes a multi-task DistilBERT and compares it with the TF-IDF baseline. Needs a GPU: about 9.5 hours on a Kaggle T4 (its results are visible on GitHub without running it). | `transformer_runs/` (`final_model.pt`, `config.json`, per-row scores) |

## Getting the files

The repository holds the raw data and the code; files the notebooks create are not stored (`data/combined.csv`,
`tfidf_baseline.npz`, `data/baseline_scores.csv`), so run notebook 1 and then notebook 2 first (about 3 minutes
in total). Their results are visible in the notebooks on GitHub without running anything.

`data/trained.csv` (140 MB) is stored with Git LFS, because GitHub doesn't accept files over 100 MB. Install Git LFS
once (`git lfs install`) before cloning, or download the file from its page on GitHub.

## How to run

**On your own computer:** open a terminal in this folder, install the packages, and open the notebooks (in VS Code, or
with the second command), then run `1_data_cleaning.ipynb` first and `2_baseline.ipynb` second:

```
python -m pip install numpy pandas scipy jupyter torch transformers scikit-learn matplotlib
python -m jupyter notebook
```

**On Google Colab:** upload this folder to My Drive (as `Project_AI_ML`), open a notebook in Colab, and add
this as its first cell (in notebooks 1 and 2; notebook 3 mounts Drive itself):

```python
from google.colab import drive
drive.mount("/content/drive")
import os
os.chdir("/content/drive/MyDrive/Project_AI_ML")
```

Needs Python 3.11 or newer.

## The data (`data/combined.csv`)

| Column | Meaning |
|---|---|
| `item_description` | product description, with any HS codes written in it removed |
| `hs_code` | six-digit HS code |
| `bool` | `True` if the code is on the EU Common High Priority list (`data/high_priority.csv`, 50 codes) |
| `split` | `train` (80%), `val` (10%) or `test` (10%), fixed with seed 42 |

Cleaning steps: leading zeros restored in `trained.csv` (it lost them in Excel: about 52,800 codes); US-only chapters
98/99 and non-existent chapters 00/77 removed; HS codes written inside descriptions removed (otherwise a model can read
the answer from the text); near-duplicate descriptions removed, conflicting codes resolved by majority.

About 1.2% of products are listed, so accuracy is meaningless ("never listed" is 98.8% right). Use **PR-AUC**.

## The baseline (`2_baseline.ipynb`)

A logistic regression written from scratch in NumPy on word and bigram TF-IDF features: the project's baseline, and the
alternative specification to the Transformer. The best epoch and the threshold are chosen on `val`; `test` is scored once.

| | PR-AUC | F1 | Caught | False alarms |
|---|---|---|---|---|
| Validation | 0.575 | 56.5% | | |
| **Test** (89,660 products, 1,103 listed) | **0.578** | 56.2% | 578 | 376 |
| External: 632 Alibaba listings (`data/test_data.jsonl`, 15 listed) | 0.371 | 33.3% | 5 | 10 |

## The fine-tuned Transformer (`3_distilbert_finetuning.ipynb`)

A pretrained DistilBERT, fine-tuned with three heads: HS chapter, HS heading and listed yes/no. Seven settings are
compared on validation, then the number of epochs and a second seed; the test set is scored once at the end. Run on
Kaggle (GPU T4, Internet on, the `data/` files as input); the trained model (`final_model.pt`, about 270 MB) is too
big for GitHub.

| Test (1,103 listed) | PR-AUC | Caught | False alarms |
|---|---|---|---|
| TF-IDF baseline | 0.578 | 578 | 376 |
| **DistilBERT** (learning rate 5e-5, 3 epochs) | **0.750** | **764** | **300** |

### Using the trained model

* **Model:** `final_model.pt` (270 MB) on Hugging Face:
  [evellee/distilBERT_finetuned](https://huggingface.co/evellee/distilBERT_finetuned). Download it in code with
  `hf_hub_download("evellee/distilBERT_finetuned", "final_model.pt")` (package `huggingface_hub`).
* **Settings:** `model/config.json`: the label lists (`chapters`, `headings`), `max_len` and the threshold
  `threshold_alone` = 0.468, chosen on validation.
* **Scoring a description:** build `MultiTaskDistilBert(len(chapters), len(headings))` as in Cell 3 of
  `3_distilbert_finetuning.ipynb`, load the weights, remove HS codes from the text with `strip_codes` (Cell 2), and take
  `sigmoid` of the listed head. The product counts as listed if P(listed) ≥ 0.468.
* **Other thresholds:** `model/thresholds.csv` gives, for every threshold from 0.01 to 0.99, how many of the 1,103
  listed test products are caught and how many false alarms there are (DistilBERT, test set). Its 0.47 row gives
  the same result as 0.468: 764 caught, 300 false alarms.
