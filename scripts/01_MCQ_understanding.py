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
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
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
# Cell 4: build the 5-option MCQ (1 correct, 3 distractors, 1 literal trap)
master = pd.read_csv(MASTER).fillna("")

def norm(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t)).strip()

rows = []
for _, r in master.iterrows():
    options = [r["figurative_meaning"], r["distractor_1"], r["distractor_2"],
               r["distractor_3"], r["literal_meaning"]]
    if len({norm(o) for o in options}) < 5:
        continue
    order = list(range(5))
    random.Random(f"42-mcq-{r['id']}").shuffle(order)     # same order for every model
    opts = [options[i] for i in order]
    rows.append({"id": r["id"], "language": r["language"], "topic": r["topic"],
                 "proverb": r["proverb"], "options": dict(zip("ABCDE", opts)),
                 "answer": "ABCDE"[order.index(0)], "literal_option": "ABCDE"[order.index(4)]})
mcq = pd.DataFrame(rows)
print(len(mcq), "questions")
print(mcq["language"].value_counts())

def mcq_text(row):
    options = "\n".join(f"{k}. {v}" for k, v in row["options"].items())
    return (f'Here is a {row["language"]} proverb:\n"{row["proverb"]}"\n\n'
            f"What does this proverb mean?\n{options}\n\n"
            f"Answer with only the letter A, B, C, D or E.")

print("\nExample prompt:\n" + mcq_text(mcq.iloc[0]))

# %%
# Cell 5: scoring
def per_language(df):
    res = df.groupby("language")["correct"].agg(n="size", correct="sum", accuracy="mean")
    res["std_error"] = np.sqrt(res["accuracy"] * (1 - res["accuracy"]) / res["n"])
    res[["accuracy", "std_error"]] = (res[["accuracy", "std_error"]] * 100).round(2)
    return res

def mcq_summary(key, df):
    res = per_language(df)
    bal = per_language(df.groupby("language").sample(n=df["language"].value_counts().min(),
                                                     random_state=42))
    wrong = df[~df["correct"]]
    trap = (wrong["prediction"] == wrong["literal_option"]).groupby(wrong["language"]).mean() * 100
    row = {"model": key,
           "macro_accuracy": round(res["accuracy"].mean(), 2),
           "pooled_accuracy": round(df["correct"].mean() * 100, 2),
           "balanced_macro_accuracy": round(bal["accuracy"].mean(), 2),
           "invalid_answers_%": round((df["prediction"] == "").mean() * 100, 2),
           "most_picked_letter_%": round(df["prediction"].value_counts(normalize=True).iloc[0] * 100, 2)}
    for lang, r in res.iterrows():
        row[f"acc_{lang}"] = r["accuracy"]
        row[f"literal_trap_{lang}"] = round(trap.get(lang, np.nan), 1)
    return res, row

# %%
# Cell 6: run every model (one after another)
for key in models_to_run("mcq"):
    print(f"\n===== {key} =====")
    runner = Runner(key)
    df = mcq.copy()
    df["prediction"] = [runner.choose(mcq_text(r), "ABCDE")
                        for _, r in tqdm(df.iterrows(), total=len(df), desc=key)]
    runner.close()
    df["correct"] = df["prediction"] == df["answer"]

    res, summary = mcq_summary(key, df)
    df.to_csv(f"{RESULTS}/{key}_mcq_predictions.csv", index=False)
    res.to_csv(f"{RESULTS}/{key}_mcq_scores.csv")
    pd.DataFrame([summary]).to_csv(f"{RESULTS}/{key}_mcq_summary.csv", index=False)
    print(res)
    print("Macro-average:", summary["macro_accuracy"], "% | saved")

# %%
# Cell 7: leaderboard (all models finished so far; random guess = 20%)
import glob
board = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RESULTS}/*_mcq_summary.csv")])
board = board.sort_values("macro_accuracy", ascending=False).reset_index(drop=True)
board.to_csv(f"{RESULTS}/LEADERBOARD_mcq.csv", index=False)
print(board)
