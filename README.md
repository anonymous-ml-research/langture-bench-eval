# Langture-Bench: Evaluation Code

Evaluation code for **Langture-Bench**, a benchmark of African proverbs in Kinyarwanda, Yoruba, Amharic and Swahili. The code evaluates large language models on four tasks:

| Task | Notebook | Metric |
|---|---|---|
| 1. Multiple-choice understanding (5 options, incl. literal meaning) | `01_MCQ_understanding.ipynb` | Accuracy, literal-trap rate |
| 2. Proverb completion (last word masked) | `02_Proverb_completion.ipynb` | Exact match |
| 3. Topic classification (4 options) | `03_Topic_classification.ipynb` | Accuracy, macro-F1 |
| 4. Machine translation into English | `04_MT_translate.ipynb`, `05_MT_scoring.ipynb` | BLEU, chrF++, BERTScore |

`00_Llama3_8B_initial_run.ipynb` contains the initial run of Llama-3-8B on Tasks 1–3; its completion and topic results are those reported in the paper. `06_Collect_results.ipynb` combines all results into one overview table, per-language tables (CSV, Excel and LaTeX) and figures.

## Models

| Model | Hugging Face ID |
|---|---|
| Llama-3-8B | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Llama-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` |
| Gemma-2-9B | `google/gemma-2-9b-it` |
| Mistral-7B-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` |
| Aya-Expanse-8B | `CohereLabs/aya-expanse-8b` |
| InkubaLM-0.4B | `lelapa/InkubaLM-0.4B` |
| Lugha-Llama-8B | `Lugha-Llama/Lugha-Llama-8B-wura` |
| NLLB-200-3.3B (Task 4 only) | `facebook/nllb-200-3.3B` |

## Setup

The notebooks are designed for **Google Colab**.

1. Open a notebook in Colab and select a GPU runtime (**Runtime → Change runtime type**). An A100 was used for the paper. On GPUs with less than 30 GB of memory, models are loaded in 4-bit automatically.
2. Add a Hugging Face read token as a Colab secret named `HF_TOKEN` (key icon on the left) and enable notebook access.
3. Accept the licence on the Hugging Face pages of the gated models (Llama 3 / 3.1, Gemma 2, Mistral).

## Running as Python scripts

Each notebook also has a script version in `scripts/` with the same code, so the evaluation can be run outside Colab:

```bash
pip install -r requirements.txt
export LANGTURE_BASE=/path/to/Langture-Bench   # folder containing out/master/langture_bench_master.csv
export HF_TOKEN=your_huggingface_token
python scripts/01_MCQ_understanding.py
```

The scripts run the same steps in the same order as the notebooks (`00` → `06`). Results are written to `$LANGTURE_BASE/results`. For `05_MT_scoring.py`, use a separate environment with `sacrebleu`, `bert-score` and `transformers<5` installed. `scripts/colab_compat.py` lets the same code run both in Colab and on a local machine.

## Data

The dataset is not included in this repository. The notebooks expect a CSV file at:

```
My Drive/Langture-Bench/out/master/langture_bench_master.csv
```

with the following columns:

| Column | Description |
|---|---|
| `id` | Unique item ID |
| `language` | `Kinyarwanda`, `Yoruba`, `Amharic` or `Swahili` |
| `proverb` | The proverb in the original language |
| `literal_meaning` | Literal English translation |
| `figurative_meaning` | Figurative (intended) meaning in English |
| `distractor_1`, `distractor_2`, `distractor_3` | Human-written incorrect meanings |
| `topic` | One of ten topic labels |

To use a different location, set the `LANGTURE_BASE` environment variable or change `BASE` in Cell 2.

## Running

Run the notebooks in order: `01` → `02` → `03` → `04` → `05` → `06`.

- All evaluation is **zero-shot** with English prompts, formatted with each model's chat template.
- Tasks 1 and 3 select the answer letter with the highest next-token probability, so every model always returns a valid answer.
- Tasks 2 and 4 use greedy decoding (30 and 80 new tokens). NLLB-200 uses beam search with 4 beams.
- Answer options are shuffled once with a fixed seed (42), so all models see identical questions.
- Results are saved to `My Drive/Langture-Bench/results` after each model. Finished models are skipped if a notebook is run again (set `OVERWRITE = True` to re-run).
- Run `05_MT_scoring.ipynb` in a **fresh runtime**: run Cell 1, restart the session, then run the remaining cells. The scoring libraries conflict with the model libraries.
- `06_Collect_results.ipynb` needs no GPU.

## Outputs

For each model and task, the `results` folder contains:

- `{model}_{task}_predictions.csv`: the model's answer for every item
- `{model}_{task}_scores.csv`: scores per language
- `{model}_{task}_summary.csv`: macro-averaged scores

`06_Collect_results.ipynb` writes the combined tables and figures to `results/REPORT`.

## Licence

The code is released under the MIT Licence (see `LICENSE`).
