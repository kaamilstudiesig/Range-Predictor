# %% [markdown]
# # Full GPU pipeline: teacher labelling → FinBERT distillation
# # 1 · Teacher labelling (Qwen2.5-7B-Instruct via vLLM)
# Labels a sample of FNSPID headlines into 7 market categories + `other`, plus sentiment (-1/0/+1).
#
# **Run on Kaggle (GPU T4 x2, Internet ON — needs a phone-verified account) or Colab (T4).**
# You can run several copies at once: give each a different `SHARD_ID` (same `NUM_SHARDS`), then download
# every `teacher_shard*.csv` and feed them to notebook 2. Progress is checkpointed; re-running resumes.
# If installing vLLM asks you to restart the runtime, restart and run all cells again (the install is skipped the 2nd time).

# %%
SHARD_ID = 0          # 0..NUM_SHARDS-1  (e.g. Kaggle=0, Colab=1)
NUM_SHARDS = 1
N_SAMPLE_TOTAL = 16000  # headlines labelled across all shards (raise if fast)
SEED = 42
SAVE_TO_DRIVE = False   # Colab only: also copy checkpoints to Google Drive
USE_VLLM = False        # vLLM crashes on T4 (no FlashAttention 2) -> plain transformers
HF_MODEL = "Qwen/Qwen2.5-3B-Instruct"   # 3B: ~2-3x faster than 7B, fits one T4

# %%
import os, sys, subprocess, importlib.util
IN_KAGGLE = os.path.exists("/kaggle/working")
OUT = "/kaggle/working" if IN_KAGGLE else "/content/out"
os.makedirs(OUT, exist_ok=True)
if USE_VLLM and importlib.util.find_spec("vllm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "pyarrow"], check=False)
if SAVE_TO_DRIVE and not IN_KAGGLE:
    from google.colab import drive; drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/market_lab"; os.makedirs(OUT, exist_ok=True)
print("output dir:", OUT)

# %%
CANDIDATES = ["AAPL","MSFT","NVDA","AMD","INTC","GOOGL","META","NFLX","DIS","T","AMZN","TSLA","HD","NKE","MCD",
              "WMT","KO","PG","COST","JPM","BAC","GS","V","JNJ","PFE","UNH","MRK","XOM","CVX","COP","OXY",
              "BA","CAT","GE","UPS","LIN","FCX","NEM","DD","NEE","DUK","SO","AMT","PLD","O"]
LABELS = ["earnings","analyst","corporate","regulatory_legal","operations","product_market","macro_sector","other"]

# %%  Download + filter FNSPID (≈1.3 GB, takes a few minutes; cached after the first run)
import pandas as pd
from huggingface_hub import hf_hub_download
cache = f"{OUT}/headlines_candidates.parquet"
if os.path.exists(cache):
    news = pd.read_parquet(cache)
else:
    path = hf_hub_download("simon-mellergaard/FNSPID_reduced",
                           "Stock_news/news_data_2018-2023_summary_clean.csv", repo_type="dataset")
    parts = []
    for ch in pd.read_csv(path, usecols=["Date", "Article_title", "Stock_symbol"], chunksize=200_000):
        ch = ch[ch["Stock_symbol"].isin(CANDIDATES)].dropna()
        parts.append(ch)
    news = pd.concat(parts)
    news = pd.DataFrame({
        "date": pd.to_datetime(news["Date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d"),
        "ticker": news["Stock_symbol"],
        "title": news["Article_title"].astype(str).str.strip(),
    }).dropna().drop_duplicates(["ticker", "date", "title"]).reset_index(drop=True)
    news.to_parquet(cache)
print(len(news), "headlines;", news.ticker.nunique(), "tickers")
news.groupby("ticker").size().sort_values().head(10)

# %%  Sample (balanced across tickers), then take this shard's slice
per_ticker = max(1, N_SAMPLE_TOTAL // news.ticker.nunique())
sample = (news.groupby("ticker", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), per_ticker), random_state=SEED))
              .sample(frac=1, random_state=SEED).reset_index(drop=True))
sample["key"] = sample.ticker + "|" + sample.date + "|" + sample.title
shard = sample[sample.index % NUM_SHARDS == SHARD_ID].reset_index(drop=True)
ckpt = f"{OUT}/teacher_shard{SHARD_ID}.csv"
done = set(pd.read_csv(ckpt)["key"]) if os.path.exists(ckpt) else set()
todo = shard[~shard.key.isin(done)].reset_index(drop=True)
print(f"shard {SHARD_ID}: {len(shard)} total, {len(done)} done, {len(todo)} to go")

# %%  Prompt
SYSTEM = """You label financial news headlines for a stock-prediction model.
Return exactly: <category>,<sentiment>
category is one of:
earnings = results, guidance, revenue/EPS beats or misses
analyst = upgrades, downgrades, price targets, coverage initiations, ratings
corporate = M&A, buybacks, dividends, share offerings, splits, CEO/executive/board changes
regulatory_legal = regulation, lawsuits, investigations, fines, government or FDA/antitrust decisions
operations = supply chain, logistics, production, outages, strikes/labor, recalls, costs
product_market = product launches, major contracts/customers, partnerships, demand, market share
macro_sector = interest rates, inflation, economy, geopolitics, commodities, sector- or market-wide moves
other = listicles, options-trading chatter, "stocks to watch", anything not about the company's fundamentals
sentiment for the named company's stock: 1 = positive, 0 = neutral/unclear, -1 = negative.
Answer with the label only, no explanation."""
FEWSHOT = [
    ("AAPL", "Apple beats Q2 estimates as iPhone sales jump", "earnings,1"),
    ("BA", "FAA grounds 737 MAX fleet after second crash", "regulatory_legal,-1"),
    ("NKE", "Morgan Stanley downgrades Nike to Equal-Weight, cuts target", "analyst,-1"),
    ("XOM", "Oil slides as OPEC+ signals higher output", "macro_sector,-1"),
    ("TSLA", "Notable Thursday option activity: TSLA, AMD, NFLX", "other,0"),
    ("UPS", "UPS drivers ratify new contract, averting strike", "operations,1"),
]
def build_msgs(ticker, title):
    m = [{"role": "system", "content": SYSTEM}]
    for t, h, a in FEWSHOT:
        m += [{"role": "user", "content": f"Company: {t}\nHeadline: {h}"}, {"role": "assistant", "content": a}]
    m.append({"role": "user", "content": f"Company: {ticker}\nHeadline: {title}"})
    return m

import re
PAT = re.compile(r"(" + "|".join(LABELS) + r")\s*,\s*(-?1|0)")
def parse(text):
    m = PAT.search(text.strip().lower())
    return (m.group(1), int(m.group(2)), True) if m else ("other", 0, False)

# %%  Load model. Tries vLLM first (fast); if vLLM can't start on this GPU, falls back to plain transformers.
import torch
n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)])
BACKEND = None
try:
    if not USE_VLLM: raise RuntimeError("USE_VLLM=False")
    from vllm import LLM, SamplingParams
    if n_gpu >= 2:
        llm = LLM("Qwen/Qwen2.5-7B-Instruct", dtype="half", tensor_parallel_size=2,
                  max_model_len=1024, gpu_memory_utilization=0.80)
    else:
        llm = LLM("Qwen/Qwen2.5-7B-Instruct-AWQ", quantization="awq", dtype="half",
                  max_model_len=1024, gpu_memory_utilization=0.80)
    params = SamplingParams(temperature=0.0, max_tokens=8)
    def generate(msgs):
        return [o.outputs[0].text for o in llm.chat(msgs, params, use_tqdm=False)]
    BACKEND = "vllm"
except Exception as e:
    print("vLLM unavailable -> transformers fallback:", repr(e)[:300])
    from transformers import AutoTokenizer, AutoModelForCausalLM
    htok = AutoTokenizer.from_pretrained(HF_MODEL, padding_side="left")
    hmod = AutoModelForCausalLM.from_pretrained(HF_MODEL, torch_dtype=torch.float16, device_map="auto" if "7B" in HF_MODEL else {"": 0}).eval()
    @torch.no_grad()
    def generate(msgs, bs=96):
        out = []
        for i in range(0, len(msgs), bs):
            texts = [htok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs[i:i + bs]]
            enc = htok(texts, return_tensors="pt", padding=True).to(hmod.device)
            g = hmod.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=htok.eos_token_id)
            out += htok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return out
    BACKEND = f"hf:{HF_MODEL}"
print("backend:", BACKEND)

# %%  Label in batches, append-checkpoint every batch
import time
BATCH = 512
t0, n_bad = time.time(), 0
for s in range(0, len(todo), BATCH):
    b = todo.iloc[s:s + BATCH]
    outs = generate([build_msgs(r.ticker, r.title) for r in b.itertuples()])
    rows = []
    for r, o in zip(b.itertuples(), outs):
        cat, sent, ok = parse(o)
        n_bad += (not ok)
        rows.append({"key": r.key, "date": r.date, "ticker": r.ticker, "title": r.title,
                     "category": cat, "sentiment": sent, "raw": o.strip()[:30], "teacher": BACKEND})
    pd.DataFrame(rows).to_csv(ckpt, mode="a", header=not os.path.exists(ckpt), index=False)
    done_n = s + len(b)
    print(f"{done_n}/{len(todo)}  {done_n / (time.time() - t0):.1f}/s  unparsable={n_bad}")

# %%  Sanity check
lab = pd.read_csv(ckpt)
print(len(lab), "labelled")
print(lab.category.value_counts(normalize=True).round(3))
print(lab.sentiment.value_counts(normalize=True).round(3))
lab.sample(15, random_state=1)[["ticker", "title", "category", "sentiment"]]

# %% [markdown]
# **Next:** download `teacher_shard{SHARD_ID}.csv` (Kaggle: Output panel → `/kaggle/working`; Colab: Files panel → `/content/out`).
# If this same session will also run notebook 2, you can skip the download — it reads from the same folder.

# %%  Free GPU memory from the teacher before training the student
import gc
for _n in ("llm", "hmod"):
    if _n in globals(): del globals()[_n]
gc.collect(); torch.cuda.empty_cache()
try:
    from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
except Exception: pass
gc.collect(); torch.cuda.empty_cache()
# %% [markdown]
# # 2 · Distil the teacher into FinBERT, then label every headline
# Input: `teacher_shard*.csv` from notebook 1 (same session folder, or upload them into `OUT`).
# Output (download all three, put in the project's `data/` and `models/` folders):
# - `news_labeled.parquet` → `data/`
# - `distill.json` → `models/`
# - `finbert_cat.zip` → unzip into `models/finbert_cat/` (used by the live "Today" prediction)
#
# GPU: any single T4 is enough (Kaggle or Colab).

# %%
import os, sys, subprocess, glob, json
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "scikit-learn",
                "huggingface_hub", "pandas", "pyarrow"], check=False)
IN_KAGGLE = os.path.exists("/kaggle/working")
OUT = "/kaggle/working" if IN_KAGGLE else "/content/out"
os.makedirs(OUT, exist_ok=True)
# Kaggle: if shards were uploaded as a Dataset, they live under /kaggle/input/<name>/ — copy them here.
for f in glob.glob("/kaggle/input/**/teacher_shard*.csv", recursive=True):
    subprocess.run(["cp", f, OUT])
LABELS = ["earnings","analyst","corporate","regulatory_legal","operations","product_market","macro_sector","other"]
L2I = {l: i for i, l in enumerate(LABELS)}

# %%  Load teacher labels
import pandas as pd, numpy as np
shards = sorted(glob.glob(f"{OUT}/teacher_shard*.csv"))
assert shards, f"No teacher_shard*.csv in {OUT} — upload them first"
teacher = pd.concat(pd.read_csv(f) for f in shards).drop_duplicates("key")
teacher = teacher[teacher.category.isin(LABELS)].reset_index(drop=True)
print(len(teacher), "teacher labels from", len(shards), "shard(s)")
teacher.to_csv(f"{OUT}/teacher_labels.csv", index=False)
print(teacher.category.value_counts())

# %%  Train / test split (stratified)
from sklearn.model_selection import train_test_split
tr, te = train_test_split(teacher, test_size=0.15, stratify=teacher.category, random_state=42)

# %%  Fine-tune ProsusAI/finbert with a fresh 8-class category head
import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer)
BASE = "ProsusAI/finbert"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I, ignore_mismatched_sizes=True)

class DS(Dataset):
    def __init__(s, df): s.enc = tok(list(df.title), truncation=True, max_length=64, padding="max_length"); s.y = [L2I[c] for c in df.category]
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return {**{k: torch.tensor(v[i]) for k, v in s.enc.items()}, "labels": torch.tensor(s.y[i])}

# class weights so rare categories still get learned
counts = tr.category.value_counts().reindex(LABELS).fillna(1).values
weights = torch.tensor((counts.sum() / (len(LABELS) * counts)) ** 0.5, dtype=torch.float)
class WTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop("labels"); out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits, y, weight=weights.to(out.logits.device))
        return (loss, out) if return_outputs else loss

args = TrainingArguments(output_dir=f"{OUT}/ckpt", num_train_epochs=3, learning_rate=3e-5,
                         per_device_train_batch_size=32, per_device_eval_batch_size=128, warmup_ratio=0.06,
                         weight_decay=0.01, fp16=torch.cuda.is_available(), logging_steps=50,
                         save_strategy="no", report_to=[])
trainer = WTrainer(model=model, args=args, train_dataset=DS(tr))
trainer.train()

# %%  Evaluate student vs teacher on held-out headlines
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
pred = trainer.predict(DS(te)).predictions.argmax(-1)
y = np.array([L2I[c] for c in te.category])
distill = {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
           "n_train": int(len(tr)), "n_test": int(len(te)), "labels": LABELS,
           "confusion": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist(),
           "teacher": "Qwen2.5-7B-Instruct", "student": BASE}
print(classification_report(y, pred, target_names=LABELS))
print({k: distill[k] for k in ("accuracy", "macro_f1")})

# %%  Label ALL headlines: category from the student, sentiment from stock FinBERT
from huggingface_hub import hf_hub_download
cache = f"{OUT}/headlines_candidates.parquet"
if not os.path.exists(cache):
    CANDIDATES = sorted(set(teacher.ticker))
    path = hf_hub_download("simon-mellergaard/FNSPID_reduced", "Stock_news/news_data_2018-2023_summary_clean.csv", repo_type="dataset")
    parts = [ch[ch.Stock_symbol.isin(CANDIDATES)].dropna()
             for ch in pd.read_csv(path, usecols=["Date", "Article_title", "Stock_symbol"], chunksize=200_000)]
    n = pd.concat(parts)
    pd.DataFrame({"date": pd.to_datetime(n.Date, utc=True, errors="coerce").dt.strftime("%Y-%m-%d"),
                  "ticker": n.Stock_symbol, "title": n.Article_title.astype(str).str.strip()}
                 ).dropna().drop_duplicates(["ticker", "date", "title"]).reset_index(drop=True).to_parquet(cache)
allnews = pd.read_parquet(cache)
print(len(allnews), "headlines to label")

dev = "cuda" if torch.cuda.is_available() else "cpu"
@torch.no_grad()
def run(m, titles, bs=512):
    m.eval().to(dev); probs = []
    for i in range(0, len(titles), bs):
        enc = tok(titles[i:i + bs], truncation=True, max_length=64, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(dev, enabled=dev == "cuda"):
            probs.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(probs)

titles = allnews.title.tolist()
pc = run(trainer.model, titles)
allnews["category"] = [LABELS[i] for i in pc.argmax(1)]
allnews["cat_conf"] = pc.max(1).round(4)
senti = AutoModelForSequenceClassification.from_pretrained(BASE)          # labels: positive / negative / neutral
ps = run(senti, titles)
id2 = {v.lower(): k for k, v in senti.config.id2label.items()}
allnews["sent_score"] = (ps[:, id2["positive"]] - ps[:, id2["negative"]]).round(4)
allnews["sentiment"] = np.select([allnews.sent_score > 0.3, allnews.sent_score < -0.3], [1, -1], 0)
# agreement between stock-FinBERT sentiment and the teacher's sentiment (reported, not trained)
m = te.merge(allnews, on=["ticker", "date", "title"], suffixes=("_t", ""))
distill["sentiment_agreement_with_teacher"] = float((m.sentiment_t == m.sentiment).mean()) if len(m) else None
allnews["ts"] = pd.to_datetime(allnews.date, utc=True)
allnews.to_parquet(f"{OUT}/news_labeled.parquet")
json.dump(distill, open(f"{OUT}/distill.json", "w"), indent=1)
print(allnews.category.value_counts(normalize=True).round(3))

# %%  Export the student for local live inference
trainer.model.save_pretrained(f"{OUT}/finbert_cat"); tok.save_pretrained(f"{OUT}/finbert_cat")
subprocess.run(["bash", "-c", f"cd {OUT} && rm -f finbert_cat.zip && zip -qr finbert_cat.zip finbert_cat"])
print("Download:", [f"{OUT}/{f}" for f in ("news_labeled.parquet", "distill.json", "finbert_cat.zip", "teacher_labels.csv")])
