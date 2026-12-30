import os

# Cell 1: settings and Drive
import os, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from colab_compat import drive
drive.mount('/content/drive')   # a Google sign-in popup opens: click Allow
RESULTS = os.path.join(os.environ.get("LANGTURE_BASE", "/content/drive/MyDrive/Langture-Bench"), "results")
OUT = f"{RESULTS}/REPORT"
os.makedirs(OUT, exist_ok=True)

LANGS = ["Kinyarwanda", "Yoruba", "Amharic", "Swahili"]
NAMES = {   # file name -> name used in the paper (open models only)
    "llama3_8b": "Llama-3-8B", "llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B",
    "gemma2_9b": "Gemma-2-9B", "mistral_7b": "Mistral-7B-v0.3", "aya_expanse_8b": "Aya-Expanse-8B",
    "inkubalm_0.4b": "InkubaLM-0.4B", "lugha_llama_8b": "Lugha-Llama-8B",
    "nllb200_3.3b": "NLLB-200-3.3B"}
ORDER = list(NAMES.values())

def load(pattern):
    """Reads all files of one kind; keeps only the models listed in NAMES (skips tests, GPT, etc.)."""
    frames = []
    for f in glob.glob(f"{RESULTS}/{pattern}"):
        df = pd.read_csv(f)
        frames.append(df)
    if not frames:
        print("No files found for", pattern); return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[df["model"].isin(NAMES)].copy()
    df["model"] = df["model"].map(NAMES)
    return df

def tidy(df):
    df = df.set_index("model")
    return df.loc[[m for m in ORDER if m in df.index]]

print("Files in results:", len(os.listdir(RESULTS)))

# %%
# Cell 1b: rebuild missing summaries from prediction files that already exist
# (for models whose prediction files exist but whose summary file is missing)
import ast, unicodedata
from sklearn.metrics import f1_score
PUNCT = "።፣፤.,;:!?\"'“”‘’()"
def clean(w): return unicodedata.normalize("NFC", str(w)).lower().strip(PUNCT + " ")
def first_word(t):
    w = str(t).strip().split(); return w[0] if w else ""

for key in NAMES:
    # --- completion ---
    pred, summ = f"{RESULTS}/{key}_completion_predictions.csv", f"{RESULTS}/{key}_completion_summary.csv"
    if os.path.exists(pred) and not os.path.exists(summ):
        df = pd.read_csv(pred).fillna("")
        if "prediction" not in df and "raw_output" in df:
            df["prediction"] = df["raw_output"].apply(first_word)
        if {"language", "prediction", "answer"} <= set(df.columns):
            df["exact"] = [clean(p) == clean(a) for p, a in zip(df["prediction"], df["answer"])]
            res = (df.groupby("language")["exact"].mean() * 100).round(2)
            row = {"model": key, "macro_exact_match": round(res.mean(), 2),
                   **{f"exact_{l}": v for l, v in res.items()}}
            pd.DataFrame([row]).to_csv(summ, index=False)
            print(f"✅ rebuilt {key} completion: {row['macro_exact_match']}%  (n={len(df)})")
        else:
            print(f"❌ {key} completion file has columns {list(df.columns)}: cannot rebuild")

    # --- topic ---
    pred, summ = f"{RESULTS}/{key}_topic_predictions.csv", f"{RESULTS}/{key}_topic_summary.csv"
    if os.path.exists(pred) and not os.path.exists(summ):
        df = pd.read_csv(pred).fillna("")
        if {"language", "prediction", "answer", "topic", "options"} <= set(df.columns):
            opts = df["options"].apply(lambda o: o if isinstance(o, dict) else ast.literal_eval(o))
            df["predicted_topic"] = [o.get(p, "") for o, p in zip(opts, df["prediction"])]
            df["correct"] = df["prediction"] == df["answer"]
            acc = (df.groupby("language")["correct"].mean() * 100).round(2)
            f1 = df.groupby("language").apply(
                lambda g: f1_score(g["topic"], g["predicted_topic"], average="macro", zero_division=0) * 100)
            row = {"model": key, "macro_accuracy": round(acc.mean(), 2), "macro_f1": round(f1.mean(), 2),
                   **{f"acc_{l}": v for l, v in acc.items()}}
            pd.DataFrame([row]).to_csv(summ, index=False)
            print(f"✅ rebuilt {key} topic: {row['macro_accuracy']}%  (n={len(df)})")
        else:
            print(f"❌ {key} topic file has columns {list(df.columns)}: cannot rebuild")

# what is still missing
for task in ["completion", "topic"]:
    for key in list(NAMES)[:8]:
        if not os.path.exists(f"{RESULTS}/{key}_{task}_summary.csv"):
            has_pred = os.path.exists(f"{RESULTS}/{key}_{task}_predictions.csv")
            print(f"Still missing: {key} {task}" + ("" if has_pred else " (no predictions file at all: needs a run)"))

# %%
# Cell 2: one table per task (scores in %, per language + macro-average)
tables = {}

# Task 1: MCQ (random guess = 20%)
mcq = load("*_mcq_summary.csv")
if len(mcq):
    t = mcq[["model"] + [f"acc_{l}" for l in LANGS] + ["macro_accuracy"]].rename(
        columns={**{f"acc_{l}": l for l in LANGS}, "macro_accuracy": "Macro avg"})
    tables["T1_MCQ_accuracy"] = tidy(t)
    trap = mcq[["model"] + [f"literal_trap_{l}" for l in LANGS]].rename(
        columns={f"literal_trap_{l}": l for l in LANGS})
    tables["T1_MCQ_literal_trap"] = tidy(trap)          # % of wrong answers that chose the literal meaning
    tables["T1_MCQ_bias"] = tidy(mcq[["model", "pooled_accuracy", "balanced_macro_accuracy",
                                      "invalid_answers_%", "most_picked_letter_%"]])

# Task 2: completion (exact match)
comp = load("*_completion_summary.csv")
if len(comp):
    t = comp[["model"] + [f"exact_{l}" for l in LANGS] + ["macro_exact_match"]].rename(
        columns={**{f"exact_{l}": l for l in LANGS}, "macro_exact_match": "Macro avg"})
    tables["T2_Completion_exact_match"] = tidy(t)

# Task 3: topic (random guess = 25%)
top = load("*_topic_summary.csv")
if len(top):
    t = top[["model"] + [f"acc_{l}" for l in LANGS] + ["macro_accuracy", "macro_f1"]].rename(
        columns={**{f"acc_{l}": l for l in LANGS}, "macro_accuracy": "Macro avg", "macro_f1": "Macro-F1"})
    tables["T3_Topic_accuracy"] = tidy(t)

# Task 4: translation vs figurative meaning
mt = load("*_mt_scores.csv")
if len(mt):
    if "reference" in mt:
        mt = mt[mt["reference"] == "figurative"]
    for metric in ["chrF++", "BERTScore", "BLEU"]:
        t = mt.pivot_table(index="model", columns="language", values=metric)
        t = t.reindex(columns=[l for l in LANGS if l in t.columns])
        t["Macro avg"] = t.mean(axis=1)
        tables[f"T4_MT_{metric.replace('+', 'plus')}"] = t.loc[[m for m in ORDER if m in t.index]]

for name, t in tables.items():
    tables[name] = t.round(2)
    print(f"\n=== {name} ===")
    print(tables[name])

# %%
# Cell 3: overview table (one row per model, one column per task)
ov = pd.DataFrame(index=ORDER)
if "T1_MCQ_accuracy" in tables:          ov["MCQ acc."] = tables["T1_MCQ_accuracy"]["Macro avg"]
if "T2_Completion_exact_match" in tables: ov["Completion EM"] = tables["T2_Completion_exact_match"]["Macro avg"]
if "T3_Topic_accuracy" in tables:
    ov["Topic acc."] = tables["T3_Topic_accuracy"]["Macro avg"]
    ov["Topic F1"] = tables["T3_Topic_accuracy"]["Macro-F1"]
if "T4_MT_chrFplusplus" in tables:       ov["MT chrF++"] = tables["T4_MT_chrFplusplus"]["Macro avg"]
if "T4_MT_BERTScore" in tables:          ov["MT BERTScore"] = tables["T4_MT_BERTScore"]["Macro avg"]
ov = ov.dropna(how="all").round(2)
ov.index.name = "model"
tables = {"T0_Overview": ov, **tables}

# best score per column in bold (for viewing here)
print(ov.style.highlight_max(axis=0, props="font-weight:bold").format("{:.2f}", na_rep="–"))
print("\nMissing results (–): NLLB only does translation; anything else missing has not been run yet.")

# %%
# Cell 4: save everything (Excel with one tab per table, CSV and LaTeX)
from openpyxl.styles import Font, Alignment
xlsx = f"{OUT}/Langture-Bench_ALL_RESULTS.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    for name, t in tables.items():
        t.to_excel(w, sheet_name=name[:31])
        ws = w.sheets[name[:31]]
        for c in ws[1]:
            c.font = Font(bold=True); c.alignment = Alignment(horizontal="center", wrap_text=True)
        ws.column_dimensions["A"].width = 20
        for col in ws.iter_cols(min_col=2, max_col=ws.max_column):
            ws.column_dimensions[col[0].column_letter].width = 14

for name, t in tables.items():
    t.to_csv(f"{OUT}/{name}.csv")
    with open(f"{OUT}/{name}.tex", "w") as f:
        f.write(t.to_latex(float_format="%.2f", na_rep="--", caption=name.replace("_", " "),
                           label=f"tab:{name.lower()}"))
print("Saved to", OUT)
print(" -", os.path.basename(xlsx), "+", len(tables), "CSV and LaTeX tables")

# %%
# Cell 5: figures (paper style, saved as PDF and PNG)
plt.rcParams.update({"font.family": "serif", "font.size": 10})

def heat(t, title, fname, chance=None):
    t = t.drop(columns=[c for c in t.columns if c in ("Macro-F1",)], errors="ignore")
    fig, ax = plt.subplots(figsize=(1.3 * t.shape[1] + 2.5, 0.45 * t.shape[0] + 1.2))
    im = ax.imshow(t.values.astype(float), cmap="Blues", vmin=0, vmax=max(100, np.nanmax(t.values)))
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 60 else "black")
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels(t.columns, rotation=30, ha="right")
    ax.set_yticks(range(t.shape[0])); ax.set_yticklabels(t.index)
    ax.set_title(title + (f"  (chance = {chance}%)" if chance else ""))
    fig.savefig(f"{OUT}/{fname}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{fname}.png", dpi=300, bbox_inches="tight")
    plt.show()

if "T1_MCQ_accuracy" in tables:        heat(tables["T1_MCQ_accuracy"], "MCQ accuracy (%)", "FIG_mcq", 20)
if "T1_MCQ_literal_trap" in tables:    heat(tables["T1_MCQ_literal_trap"], "Literal-trap rate (% of errors)", "FIG_literal_trap")
if "T2_Completion_exact_match" in tables: heat(tables["T2_Completion_exact_match"], "Completion exact match (%)", "FIG_completion")
if "T3_Topic_accuracy" in tables:      heat(tables["T3_Topic_accuracy"], "Topic accuracy (%)", "FIG_topic", 25)
if "T4_MT_chrFplusplus" in tables:     heat(tables["T4_MT_chrFplusplus"], "Translation chrF++ vs figurative meaning", "FIG_mt_chrf")

# Overview: one grouped bar chart per task
ov_plot = tables["T0_Overview"][[c for c in ["MCQ acc.", "Topic acc.", "Completion EM", "MT chrF++"]
                                 if c in tables["T0_Overview"]]]
ax = ov_plot.plot.barh(figsize=(8, 0.5 * len(ov_plot) + 2), width=0.8)
ax.invert_yaxis(); ax.set_xlabel("Score (%)"); ax.set_title("Langture-Bench: all tasks (macro-average over languages)")
ax.legend(loc="lower right", fontsize=8)
plt.savefig(f"{OUT}/FIG_overview.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/FIG_overview.png", dpi=300, bbox_inches="tight")
plt.show()

# %%
# Cell 6: download the Excel file (everything is also in Drive -> Langture-Bench -> results -> REPORT)
from colab_compat import files
files.download(f"{OUT}/Langture-Bench_ALL_RESULTS.xlsx")
