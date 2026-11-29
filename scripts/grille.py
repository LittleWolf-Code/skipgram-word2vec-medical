# Série d'hyperparamètres SkipGram (PyTorch, softmax complète) avec 20 % de validation
# Usage : python grille.py chemin/mtsamples.csv [epochs_max]
import sys, re, string, time, json, csv as csvmod
from collections import Counter
import numpy as np, pandas as pd, nltk, torch, torch.nn as nn
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
from gensim.models import Word2Vec
from sklearn.neighbors import NearestNeighbors
for p in ("punkt", "punkt_tab", "stopwords"): nltk.download(p, quiet=True)
CSV = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
WINDOWS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,2,5,10").split(",")]; DIMS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "20,50,100").split(",")]; PATIENCE = 5
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Calcul sur :", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
specialties = ["Cardiovascular / Pulmonary", "Orthopedic", "Neurology", "Gastroenterology"]
df = pd.read_csv(CSV).dropna(subset=["transcription"]); df["medical_specialty"] = df["medical_specialty"].str.strip()
sel = df[df["medical_specialty"].isin(specialties)].reset_index(drop=True)
sw = set(stopwords.words("english"))
def clean(s):
    for p in ",:.;": s = s.replace(p, " ")
    s = re.sub(r"(?<=\w)-(?=\w)", "TIRETINTERNE", s).replace("'", " ")
    return s.translate(str.maketrans("", "", string.punctuation)).replace("TIRETINTERNE", "-").lower()
def tok(t): return [[w for w in clean(s).split() if w not in sw and not w.isdigit()] for s in sent_tokenize(t, language="english")]
docs = [tok(t) for t in sel["transcription"]]; labs_doc = sel["medical_specialty"].tolist()
# Séparation entraînement / validation PAR DOCUMENT (80 % / 20 %), stratifiée par spécialité
rng = np.random.RandomState(42); is_val = np.zeros(len(docs), bool)
for sp in specialties:
    idx = [i for i, l in enumerate(labs_doc) if l == sp]; rng.shuffle(idx); is_val[idx[:int(0.2 * len(idx))]] = True
counts = Counter(w for d, v in zip(docs, is_val) if not v for s in d for w in s)   # vocabulaire construit sur l'entraînement seulement
vocab = [w for w, c in counts.most_common() if c >= 20]; w2i = {w: i for i, w in enumerate(vocab)}; i2w = dict(enumerate(vocab)); V = len(vocab)
docs = [[[w for w in s if w in w2i] for s in d] for d in docs]
print(f"Documents : {len(docs)} ({(~is_val).sum()} entraînement / {is_val.sum()} validation) | Vocabulaire : {V}", flush=True)
def pairs(win, val):
    X, Y = [], []
    for d, v in zip(docs, is_val):
        if v != val: continue
        for s in d:
            for i, w in enumerate(s):
                for j in range(max(0, i - win), min(len(s), i + win + 1)):
                    if j != i: X.append(w2i[w]); Y.append(w2i[s[j]])
    return torch.tensor(X, device=device), torch.tensor(Y, device=device)
# mots caractéristiques de chaque spécialité (pour la mesure de "pureté")
full = {sp: Counter() for sp in specialties}
for d, sp in zip(docs, labs_doc):
    for s in d: full[sp].update(s)
tot = sum(full.values(), Counter()); ws = {}
for sp in specialties:
    own = full[sp]; oth = tot - own; ot, oo = sum(own.values()), sum(oth.values()); sc = {}
    for w in vocab:
        if own[w] >= 10: sc[w] = np.log(((own[w] + .5) / (ot + .5 * V)) / ((oth[w] + .5) / (oo + .5 * V)))
    for w, v in sorted(sc.items(), key=lambda kv: -kv[1])[:100]:
        if w not in ws or v > ws[w][1]: ws[w] = (sp, v)
words = list(ws); labs = np.array([ws[w][0] for w in words])
def purete(M):
    _, idx = NearestNeighbors(n_neighbors=6, metric="cosine").fit(M).kneighbors(M); return float((labs[idx[:, 1:]] == labs[:, None]).mean())
def voisins(E, w, k=5):
    v = E[w2i[w]]; s = E @ v / (np.linalg.norm(E, axis=1) * np.linalg.norm(v) + 1e-9); return [i2w[i] for i in np.argsort(-s)[1:k + 1]]
train_sents = [s for d, v in zip(docs, is_val) if not v for s in d if len(s) >= 3]
class SG(nn.Module):
    def __init__(s, V, d): super().__init__(); s.emb = nn.Embedding(V, d); s.lin = nn.Linear(d, V)
    def forward(s, x): return s.lin(s.emb(x))
lossf = nn.CrossEntropyLoss()
def eval_loss(m, X, Y):
    m.eval(); t = 0.0
    with torch.no_grad():
        for st in range(0, len(X), 8192): t += lossf(m(X[st:st + 8192]), Y[st:st + 8192]).item() * len(X[st:st + 8192])
    m.train(); return t / len(X)
results, curves = [], {}
for win in WINDOWS:
    Xt, Yt = pairs(win, False); Xv, Yv = pairs(win, True)
    for dim in DIMS:
        torch.manual_seed(42); m = SG(V, dim).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=0.01); sch = torch.optim.lr_scheduler.StepLR(opt, 10, 0.9)
        tr_l, va_l = [], []; best = (1e9, -1, None); t0 = time.time(); n = len(Xt)
        for ep in range(EPOCHS):
            perm = torch.randperm(n, device=device); t = 0.0
            for st in range(0, n, 1024):
                idx = perm[st:st + 1024]; loss = lossf(m(Xt[idx]), Yt[idx]); opt.zero_grad(); loss.backward(); opt.step(); t += loss.item() * len(idx)
            sch.step(); tr_l.append(t / n); va_l.append(eval_loss(m, Xv, Yv))
            if va_l[-1] < best[0]: best = (va_l[-1], ep, m.emb.weight.detach().cpu().numpy().copy())
            if ep - best[1] >= PATIENCE: break   # arrêt anticipé : la loss de validation ne baisse plus depuis 5 époques
        E = best[2]
        g = Word2Vec(sentences=train_sents, vector_size=dim, window=win, min_count=20, workers=1, sg=1, negative=10, hs=0, epochs=20, seed=42)
        gw = [w for w in words if w in g.wv]; gl = np.array([ws[w][0] for w in gw])
        _, gi = NearestNeighbors(n_neighbors=6, metric="cosine").fit(np.vstack([g.wv[w] for w in gw])).kneighbors(np.vstack([g.wv[w] for w in gw]))
        r = dict(window=win, dim=dim, paires_train=len(Xt), paires_val=len(Xv), epoques=len(tr_l), meilleure_epoque=best[1] + 1,
                 loss_train=round(tr_l[best[1]], 3), loss_val=round(best[0], 3), loss_train_fin=round(tr_l[-1], 3), loss_val_fin=round(va_l[-1], 3),
                 purete_pytorch=round(purete(np.vstack([E[w2i[w]] for w in words])), 3), purete_gensim=round(float((gl[gi[:, 1:]] == gl[:, None]).mean()), 3),
                 heart=", ".join(voisins(E, "heart")), fracture=", ".join(voisins(E, "fracture")), duree_s=round(time.time() - t0))
        results.append(r); curves[f"w{win}_d{dim}"] = {"train": tr_l, "val": va_l}
        print("RESULTAT", json.dumps(r, ensure_ascii=False), flush=True)
        json.dump(curves, open("courbes_grille.json", "w"))
        with open("resultats_grille.csv", "w", newline="", encoding="utf-8") as f:
            wr = csvmod.DictWriter(f, fieldnames=list(results[0])); wr.writeheader(); wr.writerows(results)
print("FIN – résultats dans resultats_grille.csv et courbes_grille.json")
