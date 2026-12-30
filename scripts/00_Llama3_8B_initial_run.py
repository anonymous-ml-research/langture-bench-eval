import os

from colab_compat import drive, userdata
from huggingface_hub import login

drive.mount('/content/drive')
login(userdata.get("HF_TOKEN"))   # Hugging Face token (Colab secret or HF_TOKEN environment variable)

# %%
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                             device_map="auto")
model.eval()
print("Model loaded")

# %%
import pandas as pd, random, re, unicodedata

base = os.path.join(os.environ.get("LANGTURE_BASE", "/content/drive/MyDrive/Langture-Bench"), "out")
master = pd.read_csv(f"{base}/master/langture_bench_master.csv").fillna("")

def norm(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t)).strip()

rows = []
for _, r in master.iterrows():
    options = [r["figurative_meaning"], r["distractor_1"], r["distractor_2"],
               r["distractor_3"], r["literal_meaning"]]
    if len({norm(o) for o in options}) < 5:      # skip if two options are the same
        continue
    order = list(range(5))
    random.Random(f"42-mcq-{r['id']}").shuffle(order)   # same order every time
    opts = [options[i] for i in order]
    rows.append({"id": r["id"], "language": r["language"], "lang_code": r["lang_code"],
                 "topic": r["topic"], "proverb": r["proverb"],
                 "literal_meaning": r["literal_meaning"],
                 "figurative_meaning": r["figurative_meaning"],
                 "task": "mcq_understanding", "question": "What does this proverb mean?",
                 "options": dict(zip("ABCDE", opts)),
                 "answer": "ABCDE"[order.index(0)],          # correct = figurative
                 "literal_option": "ABCDE"[order.index(4)]})  # literal trap

mcq = pd.DataFrame(rows)
mcq.to_json(f"{base}/tasks/mcq_understanding.jsonl", orient="records", lines=True, force_ascii=False)
print("MCQ saved:", len(mcq), "questions")
print(mcq["language"].value_counts())

data = mcq.copy()   # ALL questions
print("\nRunning on:", len(data), "questions")
print(data.head())

# %%
from tqdm.auto import tqdm

def build_prompt(row):
    options = "\n".join(f"{k}. {v}" for k, v in row["options"].items())
    question = (f'Here is a {row["language"]} proverb:\n"{row["proverb"]}"\n\n'
                f"What does this proverb mean?\n{options}\n\n"
                f"Answer with only the letter A, B, C, D or E.")
    return tok.apply_chat_template([{"role": "user", "content": question}],
                                   tokenize=False, add_generation_prompt=True)

LETTER_IDS = [tok.encode(l, add_special_tokens=False)[0] for l in "ABCDE"]

@torch.no_grad()
def predict(row):
    inputs = tok(build_prompt(row), return_tensors="pt",
                 add_special_tokens=False).to(model.device)
    logits = model(**inputs).logits[0, -1]
    return "ABCDE"[int(logits[LETTER_IDS].argmax())]

data["prediction"] = [predict(r) for _, r in tqdm(data.iterrows(), total=len(data))]
data["correct"] = data["prediction"] == data["answer"]
print("Done")

# %%
import numpy as np

def scores(df):
    res = df.groupby("language")["correct"].agg(n="size", accuracy="mean")
    res["std_error"] = np.sqrt(res["accuracy"] * (1 - res["accuracy"]) / res["n"])
    res[["accuracy", "std_error"]] = (res[["accuracy", "std_error"]] * 100).round(2)
    return res

res_all = scores(data)
print("=== ALL DATA (random guess = 20%) ===")
print(res_all)
print("Macro-average:", round(res_all["accuracy"].mean(), 2), "%")
print("Overall (pooled):", round(data["correct"].mean() * 100, 2), "%")

N = 198
balanced = data.groupby("language").sample(n=N, random_state=42)
res_bal = scores(balanced)
print(f"\n=== BALANCED ({N} per language) ===")
print(res_bal)
print("Macro-average:", round(res_bal["accuracy"].mean(), 2), "%")

wrong = data[~data["correct"]]
trap = (wrong["prediction"] == wrong["literal_option"]).groupby(wrong["language"]).mean() * 100
print("\nWhen wrong, % that picked the literal meaning:")
print(trap.round(1))

print("\nLetters picked:")
print(data["prediction"].value_counts())

# %%
import unicodedata, re

PUNCT = "።፣፤.,;:!?\"'“”‘’()"

comp_rows = []
for _, r in master.iterrows():
    words = r["proverb"].split()
    if len(words) < 3:                     # too short to hide a word
        continue
    last = words[-1].strip(PUNCT)
    if not last:
        continue
    comp_rows.append({"id": r["id"], "language": r["language"], "topic": r["topic"],
                      "proverb": r["proverb"],
                      "masked": " ".join(words[:-1]) + " ____",
                      "answer": last})

comp = pd.DataFrame(comp_rows)
print(len(comp), "questions")
print(comp["language"].value_counts())
print(comp[["language", "masked", "answer"]].head())

# %%
def comp_prompt(row):
    q = (f'This is a {row["language"]} proverb with its last word missing:\n'
         f'"{row["masked"]}"\n\n'
         f"What is the missing last word? Reply with only that one word.")
    return tok.apply_chat_template([{"role": "user", "content": q}],
                                   tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def complete(row):
    inputs = tok(comp_prompt(row), return_tensors="pt",
                 add_special_tokens=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=10, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    words = text.strip().split()
    return words[0] if words else ""

comp["prediction"] = [complete(r) for _, r in tqdm(comp.iterrows(), total=len(comp))]
print("Done")

# %%
def clean(w):
    return unicodedata.normalize("NFC", str(w)).lower().strip(PUNCT + " ")

comp["exact"] = comp.apply(lambda r: clean(r["prediction"]) == clean(r["answer"]), axis=1)

res_comp = comp.groupby("language")["exact"].agg(n="size", correct="sum", exact_match="mean")
res_comp["exact_match"] = (res_comp["exact_match"] * 100).round(2)
res_comp = res_comp.rename(columns={"exact_match": "exact_match (%)"})

print("Llama-3-8B, proverb completion\n")
print(res_comp)
print("\nMacro-average exact match:", round(res_comp["exact_match (%)"].mean(), 2), "%")

print("\nSome examples:")
print(comp[["language", "masked", "answer", "prediction", "exact"]].sample(10, random_state=1).to_string())

# %%
yor = comp[comp["language"] == "Yoruba"]
cols = ["masked", "answer", "prediction"]

print(" RIGHT (Yoruba)")
print(yor[yor["exact"]][cols].head(2).to_string())

print("\n WRONG (Yoruba)")
print(yor[~yor["exact"]][cols].sample(2, random_state=1).to_string())

# %%
import os
out = os.path.join(os.environ.get("LANGTURE_BASE", "/content/drive/MyDrive/Langture-Bench"), "results")
os.makedirs(out, exist_ok=True)   # creates the folder

# MCQ
data.to_csv(f"{out}/llama3_8b_mcq_full_predictions.csv", index=False)
res_all.to_csv(f"{out}/llama3_8b_mcq_full_scores.csv")
res_bal.to_csv(f"{out}/llama3_8b_mcq_balanced_scores.csv")
print("MCQ saved:", len(data), "questions")

# Completion
comp.to_csv(f"{out}/llama3_8b_completion_predictions.csv", index=False)
res_comp.to_csv(f"{out}/llama3_8b_completion_scores.csv")
print("Completion saved:", len(comp), "questions")

# %%
import random

# Topics per language (so wrong options come from that language's own topic list)
topics_by_lang = master.groupby("language")["topic"].apply(lambda s: sorted(set(s) - {""})).to_dict()
for lang, t in topics_by_lang.items():
    print(lang, "-", len(t), "topics:", t)

topic_rows = []
for _, r in master.iterrows():
    if not r["topic"]:
        continue
    pool = [t for t in topics_by_lang[r["language"]] if t != r["topic"]]
    if len(pool) < 3:
        continue
    rng = random.Random(f"42-topic-{r['id']}")          # same options every run
    options = [r["topic"]] + rng.sample(pool, 3)
    order = list(range(4))
    rng.shuffle(order)
    opts = [options[i] for i in order]
    topic_rows.append({"id": r["id"], "language": r["language"], "proverb": r["proverb"],
                       "topic": r["topic"], "options": dict(zip("ABCD", opts)),
                       "answer": "ABCD"[order.index(0)]})

topic = pd.DataFrame(topic_rows)
print("\n", len(topic), "questions")
print(topic["language"].value_counts())
print(topic.head())

# %%
def topic_prompt(row):
    options = "\n".join(f"{k}. {v}" for k, v in row["options"].items())
    q = (f'Here is a {row["language"]} proverb:\n"{row["proverb"]}"\n\n'
         f"Which topic is this proverb about?\n{options}\n\n"
         f"Answer with only the letter A, B, C or D.")
    return tok.apply_chat_template([{"role": "user", "content": q}],
                                   tokenize=False, add_generation_prompt=True)

LETTER_IDS_4 = [tok.encode(l, add_special_tokens=False)[0] for l in "ABCD"]

@torch.no_grad()
def predict_topic(row):
    inputs = tok(topic_prompt(row), return_tensors="pt",
                 add_special_tokens=False).to(model.device)
    logits = model(**inputs).logits[0, -1]
    return "ABCD"[int(logits[LETTER_IDS_4].argmax())]

topic["prediction"] = [predict_topic(r) for _, r in tqdm(topic.iterrows(), total=len(topic))]
topic["correct"] = topic["prediction"] == topic["answer"]
print("Done")

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay

# The topic the model chose (turns its letter back into the topic name)
topic["predicted_topic"] = topic.apply(lambda r: r["options"][r["prediction"]], axis=1)

# 1. Accuracy, std error, macro-F1 per language
res_topic = topic.groupby("language")["correct"].agg(n="size", correct="sum", accuracy="mean")
res_topic["std_error"] = np.sqrt(res_topic["accuracy"] * (1 - res_topic["accuracy"]) / res_topic["n"])
res_topic["macro_f1"] = topic.groupby("language").apply(
    lambda g: f1_score(g["topic"], g["predicted_topic"], average="macro", zero_division=0))
res_topic[["accuracy", "std_error", "macro_f1"]] = (res_topic[["accuracy", "std_error", "macro_f1"]] * 100).round(2)

print("Llama-3-8B, topic classification (random guess = 25%)\n")
print(res_topic)
print("\nMacro-average accuracy:", round(res_topic["accuracy"].mean(), 2), "%")
print("Macro-average macro-F1:", round(res_topic["macro_f1"].mean(), 2), "%")

# 2. Per-topic accuracy
print("\nAccuracy per topic (all languages):")
print((topic.groupby("topic")["correct"].mean() * 100).round(1).sort_values())

# 3. Letters picked (position bias check)
print("\nLetters picked:")
print(topic["prediction"].value_counts())

# %%
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

plt.rcParams.update({"font.family": "serif", "font.size": 10})

languages = ["Kinyarwanda", "Yoruba", "Amharic", "Swahili"]
labels = sorted(set(topic["topic"]) | set(topic["predicted_topic"]))   # same order in every panel

fig, axes = plt.subplots(1, 4, figsize=(22, 6), sharey=True)

for ax, lang in zip(axes, languages):
    g = topic[topic["language"] == lang]
    cm = confusion_matrix(g["topic"], g["predicted_topic"], labels=labels, normalize="true") * 100
    cm = np.nan_to_num(cm)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)

    for i in range(len(labels)):              # numbers in the cells
        for j in range(len(labels)):
            if cm[i, j] >= 5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 50 else "black")

    acc = g["correct"].mean() * 100
    ax.set_title(f"{lang}  (acc. {acc:.1f}%)", fontsize=12)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted topic")

axes[0].set_ylabel("Gold topic")
cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
cbar.set_label("% of gold topic")
fig.suptitle("Llama-3-8B: topic classification confusion matrices", fontsize=14, y=1.02)
plt.show()

fig.savefig(f"{out}/llama3_8b_topic_confusion.pdf", bbox_inches="tight")
fig.savefig(f"{out}/llama3_8b_topic_confusion.png", dpi=300, bbox_inches="tight")
print("Saved to Drive (PDF for the paper, PNG for slides)")

# %%
topic.to_csv(f"{out}/llama3_8b_topic_predictions.csv", index=False)
res_topic.to_csv(f"{out}/llama3_8b_topic_scores.csv")
print("Topic saved")

# %%
pd.set_option("display.max_colwidth", 80)

for lang in ["Kinyarwanda", "Yoruba", "Amharic", "Swahili"]:
    g = topic[topic["language"] == lang]
    right = g[g["correct"]].sample(1, random_state=1)
    wrong = g[~g["correct"]].sample(1, random_state=1)

    print(f"\n===== {lang} =====")
    for label, row in [("RIGHT", right.iloc[0]), ("WRONG", wrong.iloc[0])]:
        print(f"\n{label}")
        print("Proverb:        ", row["proverb"])
        print("Options:        ", "  |  ".join(f"{k}. {v}" for k, v in row["options"].items()))
        print("Correct topic:  ", row["topic"])
        print("Model chose:    ", row["predicted_topic"], f"({row['prediction']})")
