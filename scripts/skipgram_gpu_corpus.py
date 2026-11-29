# SkipGram (softmax complète) en PyTorch sur TOUT le corpus des 4 spécialités + comparaison Gensim
import sys, re, string, time, json
from collections import Counter
import numpy as np, pandas as pd, nltk, torch, torch.nn as nn
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
from gensim.models import Word2Vec
from sklearn.neighbors import NearestNeighbors
for p in ("punkt", "punkt_tab", "stopwords"): nltk.download(p, quiet=True)
csv = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
np.random.seed(42); torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Calcul sur :", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
specialties = ["Cardiovascular / Pulmonary", "Orthopedic", "Neurology", "Gastroenterology"]
df = pd.read_csv(csv).dropna(subset=["transcription"]); df["medical_specialty"] = df["medical_specialty"].str.strip()
selected = df[df["medical_specialty"].isin(specialties)].reset_index(drop=True)
stop_words = set(stopwords.words("english"))
def clean(s):
    for p in ",:.;": s = s.replace(p, " ")
    s = re.sub(r"(?<=\w)-(?=\w)", "TIRETINTERNE", s).replace("'", " ")
    return s.translate(str.maketrans("", "", string.punctuation)).replace("TIRETINTERNE", "-").lower()
def tokenize(text):
    return [[w for w in clean(s).split() if w not in stop_words and not w.isdigit()] for s in sent_tokenize(text, language="english")]
docs = [tokenize(t) for t in selected["transcription"]]
labels_docs = selected["medical_specialty"].tolist()
counts = Counter(w for d in docs for s in d for w in s)
vocab = [w for w, c in counts.most_common() if c >= 20]
w2i = {w: i for i, w in enumerate(vocab)}; i2w = dict(enumerate(vocab)); V = len(vocab)
docs = [[[w for w in s if w in w2i] for s in d] for d in docs]
X, Y = [], []
for d in docs:
    for s in d:
        for i, w in enumerate(s):
            for j in range(max(0, i - 2), min(len(s), i + 3)):
                if j != i: X.append(w2i[w]); Y.append(w2i[s[j]])
X = torch.tensor(X, device=device); Y = torch.tensor(Y, device=device)
print(f"Documents : {len(docs)} | Vocabulaire : {V} | Paires : {len(X)} | Époques : {EPOCHS}")
class SkipGram(nn.Module):
    def __init__(s, V, d):
        super().__init__(); s.emb = nn.Embedding(V, d); s.lin = nn.Linear(d, V)
    def forward(s, x): return s.lin(s.emb(x))
model = SkipGram(V, 50).to(device)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.9)
lossf = nn.CrossEntropyLoss(); n = len(X); t0 = time.time(); losses = []
for ep in range(EPOCHS):
    perm = torch.randperm(n, device=device); tot = 0.0
    for st in range(0, n, 1024):
        idx = perm[st:st + 1024]; loss = lossf(model(X[idx]), Y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
    sched.step(); losses.append(tot / n)
    if ep % 10 == 0 or ep == EPOCHS - 1: print(f"Epoch {ep}/{EPOCHS} loss {losses[-1]:.4f} ({time.time()-t0:.0f} s)")
print(f"Durée entraînement : {time.time()-t0:.0f} s")
E = model.emb.weight.detach().cpu().numpy()
np.save("embeddings_gpu_corpus.npy", E); json.dump(vocab, open("vocab_gpu_corpus.json", "w"))
# Gensim sur les mêmes phrases
sents = [s for d in [tokenize(t) for t in selected["transcription"]] for s in d if len(s) >= 3]
g = Word2Vec(sentences=sents, vector_size=50, window=2, min_count=20, workers=1, sg=1, negative=10, hs=0, epochs=20, seed=42)
# mots caractéristiques par spécialité (même score que le notebook)
full = {sp: Counter() for sp in specialties}
for d, sp in zip(docs, labels_docs):
    for s in d: full[sp].update(s)
total = sum(full.values(), Counter()); vs = [w for w in g.wv.index_to_key if total[w] >= 20 and w in w2i]; ws = {}
for sp in specialties:
    own = full[sp]; other = total - own; ot, oo = sum(own.values()), sum(other.values()); sc = {}
    for w in vs:
        if own[w] >= 10: sc[w] = np.log(((own[w] + .5) / (ot + .5 * len(vs))) / ((other[w] + .5) / (oo + .5 * len(vs))))
    for w, v in sorted(sc.items(), key=lambda kv: -kv[1])[:100]:
        if w not in ws or v > ws[w][1]: ws[w] = (sp, v)
words = list(ws); labs = np.array([ws[w][0] for w in words])
def purete(M):
    _, idx = NearestNeighbors(n_neighbors=6, metric="cosine").fit(M).kneighbors(M); return (labs[idx[:, 1:]] == labs[:, None]).mean()
def sim(w, k=8):
    v = E[w2i[w]]; s = E @ v / (np.linalg.norm(E, axis=1) * np.linalg.norm(v)); b = np.argsort(-s)[1:k+1]
    return [(i2w[i], round(float(s[i]), 2)) for i in b]
print(f"RESULTAT loss {losses[0]:.3f} -> {losses[-1]:.3f} | purete PyTorch {purete(np.vstack([E[w2i[w]] for w in words])):.1%} | purete Gensim {purete(np.vstack([g.wv[w] for w in words])):.1%} | mots {len(words)}")
for w in ["heart", "fracture", "brain", "lung"]:
    print("PYTORCH", w, sim(w)); print("GENSIM ", w, [(a, round(b, 2)) for a, b in g.wv.most_similar(w, topn=8)])
