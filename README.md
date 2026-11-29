# SkipGram (Word2Vec) from scratch sur des comptes rendus médicaux

**Embeddings de mots : implémentation NumPy, passage à PyTorch sur GPU et comparaison avec Gensim, sur le corpus MTSamples**

> Projet réalisé dans le cadre d'un TP de traitement automatique du langage (novembre 2026). Rapport complet : [`rapport/compte_rendu_TP_embeddings.pdf`](rapport/compte_rendu_TP_embeddings.pdf).

![Projection t-SNE des trois modèles](figures/tsne_3_modeles.png)

---

## Table des matières

1. [Présentation du projet](#1-présentation-du-projet)
2. [Résultats clés](#2-résultats-clés)
3. [Démarche](#3-démarche)
4. [Choix des hyperparamètres](#4-choix-des-hyperparamètres)
5. [Structure du dépôt](#5-structure-du-dépôt)
6. [Reproduire les résultats](#6-reproduire-les-résultats)
7. [Limites et pistes](#7-limites-et-pistes)

---

## 1. Présentation du projet

Un embedding transforme chaque mot en un vecteur de nombres, de sorte que deux mots de sens proche soient des points proches. L'objectif était d'**implémenter à la main l'algorithme SkipGram** de Word2Vec (Mikolov et al., 2013), de l'appliquer à des transcriptions médicales réelles, puis de le **comparer à l'implémentation Word2Vec de Gensim**.

- **Données** : MTSamples, 4 spécialités au vocabulaire distinct (Cardiovascular / Pulmonary, Orthopedic, Neurology, Gastroenterology), soit 1 173 documents.
- **Prétraitement** : segmentation en phrases (NLTK), nettoyage adapté au corpus (rubriques collées par des virgules, tirets internes conservés pour `x-ray`, `l5-s1`…), stopwords, `min_count = 20`.
- **Modèle** : embedding → couche linéaire → softmax complète → entropie croisée.
- **Évaluation** : voisins les plus proches (similarité cosinus), projections PCA et t-SNE, et une mesure chiffrée : la **part des 5 plus proches voisins appartenant à la même spécialité** (sur les 400 mots les plus caractéristiques, hasard = 25 %).

**Stack** : Python, NumPy, PyTorch (CUDA), Gensim, NLTK, scikit-learn, Matplotlib. GPU : NVIDIA RTX 4070 Ti Super.

---

## 2. Résultats clés

| Modèle | Données | Voisins de même spécialité |
|---|---|---|
| SkipGram NumPy (SGD, une paire à la fois) | 400 documents, 3 000 paires | 34 % |
| SkipGram PyTorch (mini-batchs, Adam) | 400 documents, 208 000 paires | 77 % |
| SkipGram PyTorch sur GPU | 1 173 documents, ~890 000 paires | 88,2 % |
| Word2Vec Gensim (negative sampling) | 1 173 documents | 84,0 % |
| **SkipGram PyTorch, fenêtre 5 / dim 50, early stopping** | 80 % des documents, 20 % en validation | **95,6 %** (Gensim : 91,0 %) |

Avec le meilleur réglage, les voisins sont cohérents médicalement :

- `heart` → respiratory, congestive, rate, cardiac, rhythm
- `fracture` → radius, reduction, malleolus, displaced, fixation

**À retenir** : l'algorithme était correct dès la version NumPy ; ce qui manquait, c'était la quantité de données et la puissance de calcul. À données égales, notre softmax complète bat Gensim dans 10 configurations sur 12 (de 2 à 10 points), au prix d'un calcul plus lourd que le GPU rend acceptable (32 s pour le meilleur réglage).

---

## 3. Démarche

1. **NumPy** ([`01_skipgram_numpy.ipynb`](notebooks/01_skipgram_numpy.ipynb)) : forward, softmax stabilisée, gradient de l'entropie croisée et descente de gradient écrits à la main, avec décroissance du learning rate. La perte part de log(V) ≈ 6,99 (prédiction au hasard), ce qui valide l'initialisation, et descend à 1,78 : signe de sur-apprentissage sur seulement 3 000 paires.
2. **PyTorch** ([`02_skipgram_pytorch_gpu.ipynb`](notebooks/02_skipgram_pytorch_gpu.ipynb)) : même modèle, entraîné sur toutes les paires de l'échantillon par mini-batchs de 1 024 avec Adam. 200 époques en environ 3 minutes sur CPU, contre 1 h 30 à 2 h estimées avec la boucle NumPy.
3. **Corpus complet sur GPU** ([`03_skipgram_pytorch_corpus_complet.ipynb`](notebooks/03_skipgram_pytorch_corpus_complet.ipynb), [`scripts/skipgram_gpu_corpus.py`](scripts/skipgram_gpu_corpus.py)) : mêmes données que Gensim pour une comparaison équitable ; 200 époques en 2 min 29.
4. **Grille d'hyperparamètres** ([`scripts/grille.py`](scripts/grille.py)) : voir ci-dessous.

---

## 4. Choix des hyperparamètres

12 combinaisons : **fenêtre** 1, 2, 5, 10 × **dimension** 20, 50, 100 (5 min 36 au total sur GPU). 20 % des documents (233 sur 1 173, stratifiés par spécialité) sont mis de côté comme jeu de validation ; le vocabulaire est construit sur l'entraînement seulement. L'entraînement s'arrête quand la loss de validation ne baisse plus depuis 5 époques, et on garde les vecteurs de la meilleure époque. Gensim est entraîné avec les mêmes réglages.

![Loss d'entraînement et de validation](figures/fig_validation.png)

![Part des voisins de même spécialité pour chaque combinaison](figures/fig_heatmap.png)

- **La fenêtre compte le plus** : d'environ 75 % (fenêtre 1, voisins « de forme ») à 97 % (fenêtre 10, voisins « de thème »).
- **La dimension compte peu** : 20 ou 50 suffisent pour ~1 000 documents ; 100 provoque du sur-apprentissage (avec fenêtre 1, la loss de validation remonte dès l'époque 4).
- **Meilleur compromis : fenêtre 5, dimension 50.**

Toutes les courbes et projections sont en annexe : [loss des 12 configurations](figures/annexes/annexe_loss12.png), [t-SNE PyTorch](figures/annexes/annexe_tsne_pt.png), [t-SNE Gensim](figures/annexes/annexe_tsne_g.png).

---

## 5. Structure du dépôt

```
├── notebooks/
│   ├── 01_skipgram_numpy.ipynb                  # implémentation manuelle + comparaison Gensim
│   ├── 02_skipgram_pytorch_gpu.ipynb            # même modèle en PyTorch, toutes les paires
│   └── 03_skipgram_pytorch_corpus_complet.ipynb # tout le corpus des 4 spécialités
├── scripts/
│   ├── skipgram_gpu_corpus.py                   # entraînement GPU sur le corpus complet
│   └── grille.py                                # grille fenêtre × dimension, validation, early stopping
├── figures/                                     # figures du rapport (et annexes/)
├── rapport/compte_rendu_TP_embeddings.pdf
├── data/README.md                               # où télécharger mtsamples.csv
└── requirements.txt
```

---

## 6. Reproduire les résultats

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt                      # pour le GPU, installer torch avec CUDA (pytorch.org)
# placer mtsamples.csv dans data/ (voir data/README.md)

jupyter notebook notebooks/

python scripts/skipgram_gpu_corpus.py data/mtsamples.csv 200
python scripts/grille.py data/mtsamples.csv 100            # écrit resultats_grille.csv et courbes_grille.json
```

Les scripts utilisent le GPU s'il est disponible (CUDA), sinon le CPU.

---

## 7. Limites et pistes

- La softmax complète coûte O(V) par paire : elle passe ici (V ≈ 2 700) mais pas sur un gros vocabulaire, où le negative sampling ou la softmax hiérarchique s'imposent.
- Les mots hors vocabulaire n'ont pas de vecteur ; FastText (sous-mots) gérerait les termes rares ou mal orthographiés.
- Les expressions sans tiret (`vena_cava`, `ejection_fraction`) ont été détectées avec `gensim.models.Phrases` mais pas utilisées pour l'entraînement.
- La mesure « voisins de même spécialité » est une évaluation indirecte ; un jeu de similarités annoté par des médecins serait plus fiable.
