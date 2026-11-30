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
