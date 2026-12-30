import os

# Cell 2: settings, Drive, logins
import os, gc, re, time, random, unicodedata
import numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from colab_compat import drive, userdata

drive.mount('/content/drive')
BASE = os.environ.get("LANGTURE_BASE", "/content/drive/MyDrive/Langture-Bench")
MASTER = f"{BASE}/out/master/langture_bench_master.csv"
RESULTS = f"{BASE}/results"
os.makedirs(RESULTS, exist_ok=True)

# All models. Short name -> where it comes from.
MODELS = {
    # Open models (Hugging Face)
    "llama3_8b":       {"type": "hf", "id": "meta-llama/Meta-Llama-3-8B-Instruct"},
    "llama31_8b":      {"type": "hf", "id": "meta-llama/Llama-3.1-8B-Instruct"},
    "qwen25_7b":       {"type": "hf", "id": "Qwen/Qwen2.5-7B-Instruct"},
    "gemma2_9b":       {"type": "hf", "id": "google/gemma-2-9b-it"},
    "mistral_7b":      {"type": "hf", "id": "mistralai/Mistral-7B-Instruct-v0.3"},
    "aya_expanse_8b":  {"type": "hf", "id": "CohereLabs/aya-expanse-8b"},
    "inkubalm_0.4b":   {"type": "hf", "id": "lelapa/InkubaLM-0.4B", "trust_remote_code": True,
                        "plain_load": True},   # small custom model: load straight onto the GPU
    "lugha_llama_8b":  {"type": "hf", "id": "Lugha-Llama/Lugha-Llama-8B-wura"},   # African-adapted Llama-3.1-8B
}

# Which models to run in this session (they run one after another).
# Remove any you have already finished; finished models are skipped anyway.
MODELS_TO_RUN = ["llama3_8b", "llama31_8b", "qwen25_7b", "gemma2_9b", "mistral_7b",
                 "aya_expanse_8b", "inkubalm_0.4b", "lugha_llama_8b"]

OVERWRITE = False   # True = run again even if results already exist

# Hugging Face login: uses the HF_TOKEN Colab secret if you added it (key icon on the left)
from huggingface_hub import login
try:
    login(userdata.get("HF_TOKEN"))
except Exception:
    login()

gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
QUANTIZE_4BIT = gpu_mem < 30   # T4 / L4 -> 4-bit; A100 -> full quality
print(f"GPU memory: {gpu_mem:.0f} GB | 4-bit: {QUANTIZE_4BIT}")

# %%
# Cell 3: model runner (loads a model, asks questions, unloads it)
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

class Runner:
    def __init__(self, key):
        self.key, self.cfg = key, MODELS[key]
        self.type = self.cfg["type"]
        if self.type == "hf":
            trc = self.cfg.get("trust_remote_code", False)
            self.tok = AutoTokenizer.from_pretrained(self.cfg["id"], trust_remote_code=trc)
            if self.cfg.get("plain_load"):
                # small models with custom code (e.g. InkubaLM): no 4-bit, no device_map
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.cfg["id"], trust_remote_code=trc, torch_dtype=torch.float16).to("cuda").eval()
            else:
                kw = dict(device_map="auto", trust_remote_code=trc)
                if QUANTIZE_4BIT:
                    kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16)
                else:
                    kw["torch_dtype"] = torch.bfloat16
                self.model = AutoModelForCausalLM.from_pretrained(self.cfg["id"], **kw).eval()
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self._letter_ids = {}

    # --- prompt in the model's own chat format ---
    def _prompt(self, text):
        if getattr(self.tok, "chat_template", None):
            p = self.tok.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
            return self.tok(p, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        # base models with no chat format (e.g. InkubaLM)
        return self.tok(text + "\nAnswer:", return_tensors="pt").to(self.model.device)

    def _ids_for(self, letter):
        # token ids that mean this letter ("A" or " A", depending on the tokenizer)
        if letter not in self._letter_ids:
            ids = set()
            for s in (letter, " " + letter):
                for t in self.tok.encode(s, add_special_tokens=False):
                    if self.tok.decode([t]).strip() == letter:
                        ids.add(t)
            self._letter_ids[letter] = sorted(ids)
        return self._letter_ids[letter]

    # --- multiple choice: returns one letter ---
    @torch.no_grad()
    def choose(self, text, letters):
        logits = self.model(**self._prompt(text)).logits[0, -1].float()
        scores = [logits[self._ids_for(L)].max().item() for L in letters]
        return letters[int(np.argmax(scores))]

    # --- free text answer ---
    @torch.no_grad()
    def generate(self, text, max_new_tokens):
        inputs = self._prompt(text)
        extra = {"use_cache": False} if self.cfg.get("plain_load") else {}   # InkubaLM's old code can't use the new cache
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id, **extra)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip()

    def close(self):
        for a in ("model", "tok"):
            if hasattr(self, a):
                delattr(self, a)
        gc.collect()
        torch.cuda.empty_cache()
        # delete the downloaded model files so the Colab disk does not fill up
        import shutil
        cache = os.path.expanduser("~/.cache/huggingface/hub/models--" + self.cfg["id"].replace("/", "--"))
        shutil.rmtree(cache, ignore_errors=True)

def models_to_run(task):
    """Skips models with no ID yet, and models already finished for this task."""
    keep = []
    for k in MODELS_TO_RUN:
        if MODELS[k]["id"] is None:
            print(f"Skipping {k}: no model ID set yet")
        elif not OVERWRITE and os.path.exists(f"{RESULTS}/{k}_{task}_predictions.csv"):
            print(f"Skipping {k}: {task} already done")
        else:
            keep.append(k)
    return keep

# %%
# Cell 4: build the topic questions (1 correct topic + 3 others from the same language)
master = pd.read_csv(MASTER).fillna("")
topics_by_lang = master.groupby("language")["topic"].apply(lambda s: sorted(set(s) - {""})).to_dict()
for lang, t in topics_by_lang.items():
    print(lang, "-", len(t), "topics:", t)

rows = []
for _, r in master.iterrows():
    if not r["topic"]:
        continue
    pool = [t for t in topics_by_lang[r["language"]] if t != r["topic"]]
    if len(pool) < 3:
        continue
    rng = random.Random(f"42-topic-{r['id']}")
    options = [r["topic"]] + rng.sample(pool, 3)
    order = list(range(4))
    rng.shuffle(order)
    opts = [options[i] for i in order]
    rows.append({"id": r["id"], "language": r["language"], "proverb": r["proverb"],
                 "topic": r["topic"], "options": dict(zip("ABCD", opts)),
                 "answer": "ABCD"[order.index(0)]})
topic = pd.DataFrame(rows)
print("\n", len(topic), "questions")

def topic_text(row):
    options = "\n".join(f"{k}. {v}" for k, v in row["options"].items())
    return (f'Here is a {row["language"]} proverb:\n"{row["proverb"]}"\n\n'
            f"Which topic is this proverb about?\n{options}\n\n"
            f"Answer with only the letter A, B, C or D.")

# %%
# Cell 5: scoring and the confusion-matrix figure
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix
plt.rcParams.update({"font.family": "serif", "font.size": 10})
LANGS = ["Kinyarwanda", "Yoruba", "Amharic", "Swahili"]

def plot_confusion(df, key):
    labels = sorted(set(df["topic"]) | set(df["predicted_topic"]) - {""})
    fig, axes = plt.subplots(1, 4, figsize=(22, 6), sharey=True)
    for ax, lang in zip(axes, LANGS):
        g = df[df["language"] == lang]
        cm = np.nan_to_num(confusion_matrix(g["topic"], g["predicted_topic"],
                                            labels=labels, normalize="true") * 100)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] >= 5:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 50 else "black")
        ax.set_title(f"{lang}  (acc. {g['correct'].mean() * 100:.1f}%)", fontsize=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted topic")
    axes[0].set_ylabel("Gold topic")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01).set_label("% of gold topic")
    fig.suptitle(f"{key}: topic classification confusion matrices", fontsize=14, y=1.02)
    fig.savefig(f"{RESULTS}/{key}_topic_confusion.pdf", bbox_inches="tight")
    fig.savefig(f"{RESULTS}/{key}_topic_confusion.png", dpi=300, bbox_inches="tight")
    plt.show()

# %%
# Cell 6: run every model
for key in models_to_run("topic"):
    print(f"\n===== {key} =====")
    runner = Runner(key)
    df = topic.copy()
    df["prediction"] = [runner.choose(topic_text(r), "ABCD")
                        for _, r in tqdm(df.iterrows(), total=len(df), desc=key)]
    runner.close()
    df["correct"] = df["prediction"] == df["answer"]
    df["predicted_topic"] = df.apply(lambda r: r["options"].get(r["prediction"], ""), axis=1)

    res = df.groupby("language")["correct"].agg(n="size", correct="sum", accuracy="mean")
    res["std_error"] = np.sqrt(res["accuracy"] * (1 - res["accuracy"]) / res["n"])
    res["macro_f1"] = df.groupby("language").apply(
        lambda g: f1_score(g["topic"], g["predicted_topic"], average="macro", zero_division=0))
    res[["accuracy", "std_error", "macro_f1"]] = (res[["accuracy", "std_error", "macro_f1"]] * 100).round(2)

    summary = {"model": key, "macro_accuracy": round(res["accuracy"].mean(), 2),
               "macro_f1": round(res["macro_f1"].mean(), 2)}
    for lang, r in res.iterrows():
        summary[f"acc_{lang}"] = r["accuracy"]

    df.to_csv(f"{RESULTS}/{key}_topic_predictions.csv", index=False)
    res.to_csv(f"{RESULTS}/{key}_topic_scores.csv")
    pd.DataFrame([summary]).to_csv(f"{RESULTS}/{key}_topic_summary.csv", index=False)
    print(res)
    plot_confusion(df, key)

# %%
# Cell 7: leaderboard (random guess = 25%)
import glob
board = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RESULTS}/*_topic_summary.csv")])
board = board.sort_values("macro_accuracy", ascending=False).reset_index(drop=True)
board.to_csv(f"{RESULTS}/LEADERBOARD_topic.csv", index=False)
print(board)
