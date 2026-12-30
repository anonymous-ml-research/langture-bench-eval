# Cell 2: load every model's translations from Drive
import os
os.environ["USE_TF"] = "0"      # tell transformers to ignore TensorFlow
os.environ["USE_TORCH"] = "1"

import pandas as pd, numpy as np
import glob
from colab_compat import drive
drive.mount('/content/drive')  # a Google sign-in popup opens: click Allow
RESULTS = os.path.join(os.environ.get("LANGTURE_BASE", "/content/drive/MyDrive/Langture-Bench"), "results")

assert os.path.isdir(RESULTS), f"Folder not found: {RESULTS}."

files = sorted(glob.glob(f"{RESULTS}/*_mt_predictions.csv"))
MODELS_DONE = {os.path.basename(f).replace("_mt_predictions.csv", ""): f for f in files}
OVERWRITE = False   # True = re-score every model
todo = [k for k in MODELS_DONE
        if OVERWRITE or not os.path.exists(f"{RESULTS}/{k}_mt_scores.csv")]
print("numpy", np.__version__, "| pandas", pd.__version__)
print("Translations found:", list(MODELS_DONE))
print("To score now:", todo)

# %%
# Cell 3: load the scorers once
import sacrebleu
from bert_score import BERTScorer

bert = BERTScorer(lang="en", rescale_with_baseline=True)
REFS = {"figurative": "figurative_meaning"}   # figurative meaning only
print("Scorers ready.")

# %%
# Cell 4: score every model against the figurative meaning
for key in todo:
    print(f"\n===== {key} =====")
    mt = pd.read_csv(MODELS_DONE[key]).fillna("")
    mt["translation"] = mt["translation"].astype(str).str.strip()
    empty = mt["translation"] == ""

    for short, col in REFS.items():
        mt[f"bertscore_{short}"] = 0.0                      # empty translation = 0
        if (~empty).any():
            _, _, F = bert.score(mt.loc[~empty, "translation"].tolist(),
                                 mt.loc[~empty, col].tolist())
            mt.loc[~empty, f"bertscore_{short}"] = F.numpy() * 100

    rows = []
    for lang, g in mt.groupby("language"):
        for short, col in REFS.items():
            hyps, refs = g["translation"].tolist(), [g[col].tolist()]
            rows.append({"model": key, "language": lang, "reference": short,
                         "BLEU": round(sacrebleu.corpus_bleu(hyps, refs).score, 2),
                         "chrF++": round(sacrebleu.corpus_chrf(hyps, refs, word_order=2).score, 2),
                         "BERTScore": round(g[f"bertscore_{short}"].mean(), 2)})
    scores = pd.DataFrame(rows)
    scores.to_csv(f"{RESULTS}/{key}_mt_scores.csv", index=False)
    mt.to_csv(f"{RESULTS}/{key}_mt_predictions_scored.csv", index=False)
    print(scores.to_string(index=False))

# %%
# Cell 5: leaderboard (figurative meaning, macro-average over languages)
allsc = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RESULTS}/*_mt_scores.csv")])
board = (allsc.groupby(["model", "reference"])[["BLEU", "chrF++", "BERTScore"]]
              .mean().round(2).reset_index()
              .sort_values(["reference", "chrF++"], ascending=[True, False]))
board.to_csv(f"{RESULTS}/LEADERBOARD_mt.csv", index=False)
print(board)
