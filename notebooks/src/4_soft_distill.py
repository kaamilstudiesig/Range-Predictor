# %% [markdown]
# # Soft-label distillation: Qwen teacher probabilities → FinBERT student
# Kaggle: GPU T4 x2, Internet ON. Run with **Save Version → Save & Run All (Commit)** so it keeps running
# in the background and the outputs survive. Outputs: `news_labeled.parquet`, `distill.json`, `finbert_cat.zip`,
# `teacher_soft.parquet`.
#
# Teacher: one forward pass per headline (no text generation). We read Qwen's next-token probabilities for
# the first token of each category name → a soft distribution over the 8 categories; then a second pass
# (prefilled with the argmax category) gives P(-1/0/+1) sentiment. The student learns the full
# distribution (KL divergence), like LLM knowledge distillation.

# %%
N_TEACHER = 10000
TEACHER = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42
import os, sys, subprocess, json, glob, time, threading
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "pyarrow", "scikit-learn"], check=False)
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content/out"
os.makedirs(OUT, exist_ok=True)
CANDIDATES = ["AAPL","MSFT","NVDA","AMD","INTC","GOOGL","META","NFLX","DIS","T","AMZN","TSLA","HD","NKE","MCD",
              "WMT","KO","PG","COST","JPM","BAC","GS","V","JNJ","PFE","UNH","MRK","XOM","CVX","COP","OXY",
              "BA","CAT","GE","UPS","LIN","FCX","NEM","DD","NEE","DUK","SO","AMT","PLD","O"]
LABELS = ["earnings","analyst","corporate","regulatory_legal","operations","product_market","macro_sector","other"]

# %%  Headlines (FNSPID reduced, 2018-2023)
import pandas as pd, numpy as np, torch
from huggingface_hub import hf_hub_download
cache = f"{OUT}/headlines_candidates.parquet"
if not os.path.exists(cache):
    path = hf_hub_download("simon-mellergaard/FNSPID_reduced", "Stock_news/news_data_2018-2023_summary_clean.csv", repo_type="dataset")
    parts = [ch[ch.Stock_symbol.isin(CANDIDATES)].dropna()
             for ch in pd.read_csv(path, usecols=["Date", "Article_title", "Stock_symbol"], chunksize=200_000)]
    n = pd.concat(parts)
    pd.DataFrame({"date": pd.to_datetime(n.Date, utc=True, errors="coerce").dt.strftime("%Y-%m-%d"),
                  "ticker": n.Stock_symbol, "title": n.Article_title.astype(str).str.strip()}
                 ).dropna().drop_duplicates(["ticker", "date", "title"]).reset_index(drop=True).to_parquet(cache)
allnews = pd.read_parquet(cache)
per = max(1, N_TEACHER // allnews.ticker.nunique())
sample = (allnews.groupby("ticker", group_keys=False).apply(lambda g: g.sample(min(len(g), per), random_state=SEED))
          .sample(frac=1, random_state=SEED).reset_index(drop=True))
print(len(allnews), "headlines;", len(sample), "for the teacher")

# %%  Teacher prompt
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
FEWSHOT = [("AAPL", "Apple beats Q2 estimates as iPhone sales jump", "earnings,1"),
           ("BA", "FAA grounds 737 MAX fleet after second crash", "regulatory_legal,-1"),
           ("NKE", "Morgan Stanley downgrades Nike to Equal-Weight, cuts target", "analyst,-1"),
           ("XOM", "Oil slides as OPEC+ signals higher output", "macro_sector,-1"),
           ("TSLA", "Notable Thursday option activity: TSLA, AMD, NFLX", "other,0"),
           ("UPS", "UPS drivers ratify new contract, averting strike", "operations,1")]
def msgs(t, h):
    m = [{"role": "system", "content": SYSTEM}]
    for a, b, c in FEWSHOT:
        m += [{"role": "user", "content": f"Company: {a}\nHeadline: {b}"}, {"role": "assistant", "content": c}]
    return m + [{"role": "user", "content": f"Company: {t}\nHeadline: {h}"}]

# %%  Load teacher on every GPU
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(TEACHER, padding_side="left")
n_gpu = max(1, torch.cuda.device_count())
models = [AutoModelForCausalLM.from_pretrained(TEACHER, torch_dtype=torch.float16, device_map={"": i}).eval()
          for i in range(n_gpu)]
cat_tok = [tok.encode(l, add_special_tokens=False)[0] for l in LABELS]
assert len(set(cat_tok)) == len(LABELS), f"category first tokens collide: {cat_tok}"
sent_tok = [tok.encode(s, add_special_tokens=False)[0] for s in ("-", "0", "1")]  # "-1" starts with "-"
print("GPUs", n_gpu, "cat tokens", cat_tok, "sent tokens", sent_tok)

@torch.no_grad()
def next_probs(m, texts, ids):
    enc = tok(texts, return_tensors="pt", padding=True).to(m.device)
    logits = m(**enc).logits[:, -1, :].float()
    return torch.softmax(logits[:, ids], -1).cpu().numpy()

def score(m, df, bs=48):
    rows = []
    for i in range(0, len(df), bs):
        b = df.iloc[i:i + bs]
        base = [tok.apply_chat_template(msgs(r.ticker, r.title), tokenize=False, add_generation_prompt=True)
                for r in b.itertuples()]
        pc = next_probs(m, base, cat_tok)
        top = [LABELS[k] for k in pc.argmax(1)]
        ps = next_probs(m, [t + c + "," for t, c in zip(base, top)], sent_tok)
        for r, p, q in zip(b.itertuples(), pc, ps):
            rows.append({"date": r.date, "ticker": r.ticker, "title": r.title,
                         **{f"p_{l}": float(x) for l, x in zip(LABELS, p)},
                         "p_neg": float(q[0]), "p_neu": float(q[1]), "p_pos": float(q[2])})
    return rows

# %%  Teacher pass, split across GPUs (threads), checkpoint per shard
ck = [f"{OUT}/teacher_soft_{i}.parquet" for i in range(n_gpu)]
parts = np.array_split(sample, n_gpu)
res = [None] * n_gpu
def work(i):
    if os.path.exists(ck[i]):
        res[i] = pd.read_parquet(ck[i]); return
    out, t0, d = [], time.time(), parts[i]
    for s in range(0, len(d), 960):
        out += score(models[i], d.iloc[s:s + 960])
        print(f"gpu{i}: {len(out)}/{len(d)} {len(out)/(time.time()-t0):.1f}/s", flush=True)
    res[i] = pd.DataFrame(out); res[i].to_parquet(ck[i])
th = [threading.Thread(target=work, args=(i,)) for i in range(n_gpu)]
[t.start() for t in th]; [t.join() for t in th]
teacher = pd.concat(res, ignore_index=True)
teacher.to_parquet(f"{OUT}/teacher_soft.parquet")
P = teacher[[f"p_{l}" for l in LABELS]].values
teacher["category"] = [LABELS[k] for k in P.argmax(1)]
print(teacher.category.value_counts(normalize=True).round(3))
del models; torch.cuda.empty_cache()

# %%  Student: FinBERT with a fresh 8-class head, trained on soft targets (KL)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
BASE = "ProsusAI/finbert"
stok = AutoTokenizer.from_pretrained(BASE)
student = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(LABELS), ignore_mismatched_sizes=True,
            id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
tr, te = train_test_split(teacher, test_size=0.15, stratify=teacher.category, random_state=SEED)
class DS(Dataset):
    def __init__(s, df):
        s.enc = stok(list(df.title), truncation=True, max_length=64, padding="max_length")
        s.y = df[[f"p_{l}" for l in LABELS]].values.astype("float32")
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return {**{k: torch.tensor(v[i]) for k, v in s.enc.items()}, "labels": torch.tensor(s.y[i])}
class SoftTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop("labels"); out = model(**inputs)
        T = 2.0  # temperature softens both distributions, standard in distillation
        logp = torch.log_softmax(out.logits / T, -1)
        q = torch.softmax(torch.log(y.clamp_min(1e-8)) / T, -1)
        loss = torch.nn.functional.kl_div(logp, q, reduction="batchmean") * T * T
        return (loss, out) if return_outputs else loss
args = TrainingArguments(output_dir=f"{OUT}/ckpt", num_train_epochs=3, learning_rate=3e-5, per_device_train_batch_size=32,
                         per_device_eval_batch_size=128, warmup_steps=50, weight_decay=0.01,
                         fp16=torch.cuda.is_available(), logging_steps=50, save_strategy="no", report_to=[])
trainer = SoftTrainer(model=student, args=args, train_dataset=DS(tr))
trainer.train()

# %%  Evaluate student vs teacher (held out)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
logits = trainer.predict(DS(te)).predictions
pred = logits.argmax(-1); y = te[[f"p_{l}" for l in LABELS]].values.argmax(1)
distill = {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
           "n_train": int(len(tr)), "n_test": int(len(te)), "labels": LABELS,
           "confusion": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist(),
           "teacher": TEACHER + " (soft probabilities)", "student": BASE + " (KL distillation, T=2)"}
print({k: distill[k] for k in ("accuracy", "macro_f1")})

# %%  Label every headline: student category + stock-FinBERT sentiment
dev = "cuda" if torch.cuda.is_available() else "cpu"
@torch.no_grad()
def run(m, titles, bs=512):
    m.eval().to(dev); out = []
    for i in range(0, len(titles), bs):
        enc = stok(titles[i:i + bs], truncation=True, max_length=64, padding=True, return_tensors="pt").to(dev)
        out.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)
titles = allnews.title.tolist()
pc = run(trainer.model, titles)
allnews["category"] = [LABELS[i] for i in pc.argmax(1)]
allnews["cat_conf"] = pc.max(1).round(4)
senti = AutoModelForSequenceClassification.from_pretrained(BASE)
ps = run(senti, titles)
id2 = {v.lower(): k for k, v in senti.config.id2label.items()}
allnews["sent_score"] = (ps[:, id2["positive"]] - ps[:, id2["negative"]]).round(4)
allnews["sentiment"] = np.select([allnews.sent_score > 0.3, allnews.sent_score < -0.3], [1, -1], 0)
allnews.to_parquet(f"{OUT}/news_labeled.parquet")
json.dump(distill, open(f"{OUT}/distill.json", "w"), indent=1)
trainer.model.save_pretrained(f"{OUT}/finbert_cat"); stok.save_pretrained(f"{OUT}/finbert_cat")
subprocess.run(["bash", "-c", f"cd {OUT} && rm -rf ckpt && zip -qr finbert_cat.zip finbert_cat"])
print("DONE", os.listdir(OUT))
