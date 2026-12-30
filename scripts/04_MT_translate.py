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
# Cell 2b: the dedicated translation model (translation task only)
MODELS["nllb200_3.3b"] = {"type": "nllb", "id": "facebook/nllb-200-3.3B"}
MODELS_TO_RUN = MODELS_TO_RUN + ["nllb200_3.3b"]

NLLB_CODES = {"Kinyarwanda": "kin_Latn", "Yoruba": "yor_Latn", "Amharic": "amh_Ethi", "Swahili": "swh_Latn"}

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
# Cell 4: the proverbs to translate
master = pd.read_csv(MASTER).fillna("")
mt_base = master[["id", "language", "topic", "proverb", "literal_meaning", "figurative_meaning"]].copy()
print(len(mt_base), "proverbs")

def mt_text(row):
    return (f'Translate this {row["language"]} proverb into English:\n"{row["proverb"]}"\n\n'
            f"Reply with only the English translation.")

from transformers import AutoModelForSeq2SeqLM

def run_seq2seq(key, df):
    cfg = MODELS[key]
    codes = NLLB_CODES
    df = df[df["language"].isin(codes)].copy()
    tok = AutoTokenizer.from_pretrained(cfg["id"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["id"], torch_dtype=torch.float16).to("cuda").eval()
    target = tok.convert_tokens_to_ids("eng_Latn")
    outs = []
    with torch.no_grad():
        for _, r in tqdm(df.iterrows(), total=len(df), desc=key):
            tok.src_lang = codes[r["language"]]
            inputs = tok(r["proverb"], return_tensors="pt", truncation=True).to("cuda")
            o = model.generate(**inputs, forced_bos_token_id=target, max_new_tokens=80, num_beams=4)
            outs.append(tok.decode(o[0], skip_special_tokens=True))
    df["translation"] = outs
    del model, tok
    gc.collect(); torch.cuda.empty_cache()
    import shutil
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" + cfg["id"].replace("/", "--")),
                  ignore_errors=True)
    return df

# %%
# Cell 5: translate with every model (scoring happens in notebook 05)
for key in models_to_run("mt"):
    print(f"\n===== {key} =====")
    if MODELS[key]["type"] == "nllb":
        df = run_seq2seq(key, mt_base)
    else:
        runner = Runner(key)
        df = mt_base.copy()
        df["raw_output"] = [runner.generate(mt_text(r), 80)
                            for _, r in tqdm(df.iterrows(), total=len(df), desc=key)]
        # keep the first line that is not empty (some models start with a blank line)
        df["translation"] = df["raw_output"].apply(
            lambda t: next((l.strip().strip('"') for l in str(t).split("\n") if l.strip()), ""))
        runner.close()
    df.to_csv(f"{RESULTS}/{key}_mt_predictions.csv", index=False)
    print(df[["language", "proverb", "translation"]].head(3).to_string())
    print("saved", len(df), "translations")
