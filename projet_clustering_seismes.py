# %% [markdown]
# # Redécouvrir les frontières des plaques tectoniques avec DBSCAN et HDBSCAN
#
# **Projet de TP Machine Learning, option 4 : Clustering**
# **Réalisé par : Mohamed Ksiaa** (LSI-A03-02-02)  
# ISSAT Sousse, Département Informatique, A.U. 2026-2027, enseignant : A. TRAD
#
# **Idée :** on donne à un algorithme de clustering uniquement la position (latitude, longitude) de
# 23 000 séismes majeurs survenus entre 1965 et 2016, sans aucune information géologique.
# L'algorithme est-il capable de redessiner tout seul les grandes zones sismiques de la planète,
# c'est-à-dire les frontières entre plaques tectoniques ?
#
# On compare **DBSCAN** (imposé par la charte) et **HDBSCAN** (second algorithme, non vu en TP),
# avec **K-Means** (vu au TP3) comme simple référence. L'originalité de ce sujet : contrairement à
# la plupart des problèmes de clustering, on dispose d'une **vérité terrain indépendante**
# (le modèle de plaques PB2002, Bird 2003), qui permet de juger objectivement les clusters trouvés.
#
# **Plan (conforme à la charte du projet)**
# 1. Présentation du problème
# 2. Description du dataset
# 3. Prétraitement des données
# 4. Présentation des algorithmes
# 5. Implémentation
# 6. Évaluation
# 7. Comparaison et interprétation
# 8. Conclusion

# %%
# ---------------------------------------------------------------
# Imports et configuration
# ---------------------------------------------------------------
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.neighbors import BallTree, NearestNeighbors
from sklearn.datasets import make_moons, make_blobs
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, adjusted_mutual_info_score,
                             homogeneity_score, completeness_score)
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import haversine_distances

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
R_TERRE = 6371.0          # rayon moyen de la Terre en km
DATA = "data/"
FIG = "figures/"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 1. Présentation du problème
#
# **Contexte.** La surface de la Terre est découpée en une cinquantaine de plaques tectoniques qui se
# déplacent de quelques centimètres par an. L'essentiel des grands séismes se produit à leurs
# frontières : zones de subduction (Japon, Chili, Indonésie), dorsales océaniques, failles
# transformantes (Californie, Turquie), zones de collision (Himalaya, et la frontière Afrique-Eurasie
# qui traverse la Méditerranée, juste au nord de la Tunisie).
#
# **Objectif.** Regrouper automatiquement les séismes en **zones sismiques** cohérentes, à partir de
# leurs seules coordonnées, puis vérifier si ces zones correspondent aux vraies frontières de plaques.
#
# **Intérêt.**
# - *Scientifique* : retrouver une structure géophysique connue sans la donner à l'algorithme
#   est un excellent test de la capacité d'un algorithme de clustering à découvrir une structure réelle.
# - *Pratique* : la délimitation de zones sismiques sert à la cartographie de l'aléa sismique
#   (normes de construction parasismique, assurance, urbanisme).
# - *Méthodologique* : les zones sismiques ont des **formes allongées et arbitraires** (arcs, chaînes)
#   et des **densités très différentes**, avec des séismes isolés (bruit). C'est exactement le cas où
#   K-Means échoue et où les méthodes fondées sur la densité (DBSCAN, HDBSCAN) sont attendues.

# %% [markdown]
# ## 2. Description du dataset
#
# | Élément | Détail |
# |---|---|
# | **Dataset principal** | *Significant Earthquakes, 1965-2016*, catalogue de l'**USGS** (National Earthquake Information Center), publié sur Kaggle (`usgs/earthquake-database`). Version utilisée : extrait public `earthquakes-23k.csv` (dépôt GitHub `plotly/datasets`). |
# | **Observations** | 23 412 séismes de magnitude **≥ 5,5** dans le monde entier |
# | **Variables** | `Date`, `Latitude` (°), `Longitude` (°), `Magnitude` |
# | **Vérité terrain** | Modèle de frontières de plaques **PB2002** (P. Bird, 2003, *G-cubed*), 52 plaques, 241 segments de frontières (dépôt GitHub `fraxen/tectonicplates`) |
# | **Fond de carte** | Traits de côte *Natural Earth* (domaine public) |
#
# Les variables utilisées pour le clustering sont **Latitude et Longitude** uniquement. La magnitude
# et la date servent à l'analyse descriptive et à l'interprétation.

# %%
df_brut = pd.read_csv(DATA + "earthquakes_1965_2016.csv")
print("Dimensions :", df_brut.shape)
df_brut.head()

# %%
df_brut.info()
df_brut.describe().round(2)

# %%
# Fonctions utilitaires pour dessiner les cartes (sans bibliothèque cartographique externe)
def charger_lignes_geojson(chemin):
    """Renvoie une liste de tableaux (lon, lat) pour chaque ligne d'un fichier GeoJSON."""
    lignes = []
    for f in json.load(open(chemin))["features"]:
        g = f["geometry"]
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for p in parts:
            p = np.array(p)
            # couper la ligne quand elle traverse l'antiméridien (saut de longitude > 180°)
            coupures = np.where(np.abs(np.diff(p[:, 0])) > 180)[0] + 1
            lignes.extend(np.split(p, coupures))
    return lignes

COTES = charger_lignes_geojson(DATA + "ne_110m_coastline.geojson")
COTES_50 = charger_lignes_geojson(DATA + "ne_50m_coastline.geojson")
PLAQUES = charger_lignes_geojson(DATA + "PB2002_boundaries.json")

def fond_de_carte(ax, plaques=True, cotes=COTES, etendue=(-180, 180, -90, 90)):
    for l in cotes:
        ax.plot(l[:, 0], l[:, 1], color="#9a9a9a", lw=0.5, zorder=1)
    if plaques:
        for l in PLAQUES:
            ax.plot(l[:, 0], l[:, 1], color="#c0392b", lw=0.6, alpha=0.6, zorder=2)
    ax.set_xlim(etendue[0], etendue[1]); ax.set_ylim(etendue[2], etendue[3])
    ax.set_aspect("equal"); ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")

fig, ax = plt.subplots(figsize=(14, 7))
fond_de_carte(ax)
sc = ax.scatter(df_brut.Longitude, df_brut.Latitude, c=df_brut.Magnitude, s=3,
                cmap="viridis", zorder=3)
plt.colorbar(sc, ax=ax, shrink=0.6, label="Magnitude")
ax.set_title("23 412 séismes de magnitude ≥ 5,5 (1965-2016) et frontières de plaques PB2002 (rouge)")
plt.savefig(FIG + "01_carte_seismes.png"); plt.show()

# %% [markdown]
# On voit déjà à l'œil nu que les séismes dessinent les frontières de plaques (en rouge) :
# la « ceinture de feu » du Pacifique, l'arc indonésien, la chaîne alpine-himalayenne, les dorsales
# atlantique et indienne. C'est cette structure que l'on veut faire retrouver aux algorithmes.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].hist(df_brut.Magnitude, bins=np.arange(5.5, 9.2, 0.1), color="#2c7fb8")
axes[0].set_yscale("log"); axes[0].set_xlabel("Magnitude"); axes[0].set_ylabel("Nombre (échelle log)")
axes[0].set_title("Distribution des magnitudes (loi de Gutenberg-Richter)")
annees = pd.to_datetime(df_brut.Date, errors="coerce", format="mixed", utc=True).dt.year
annees.value_counts().sort_index().plot(ax=axes[1], color="#2c7fb8")
axes[1].set_title("Nombre de séismes par année"); axes[1].set_xlabel("Année")
plt.tight_layout(); plt.savefig(FIG + "02_magnitudes_annees.png"); plt.show()

# %% [markdown]
# La décroissance quasi linéaire en échelle log est la **loi de Gutenberg-Richter** : chaque unité de
# magnitude en plus divise le nombre de séismes par environ 10. Le pic de 2011 correspond aux
# répliques du séisme de Tōhoku (Japon, M 9,1).

# %% [markdown]
# ## 3. Prétraitement des données
#
# Étapes :
# 1. **Valeurs manquantes et doublons.**
# 2. **Dates mal formatées** : 3 lignes sont au format ISO au lieu de `MM/JJ/AAAA`.
# 3. **Suppression des explosions nucléaires.** Le catalogue USGS contient environ 170 essais
#    nucléaires souterrains (Nevada, Semipalatinsk, Novaya Zemlya, Lop Nur, Mururoa). Ce ne sont pas
#    des séismes tectoniques et ils formeraient des clusters artificiels très denses. Comme cette
#    version du dataset n'a pas la colonne `Type`, on les repère par les coordonnées des sites d'essais.
# 4. **Transformation des coordonnées.** Pas de `StandardScaler` ici : la latitude et la longitude
#    sont déjà dans la même unité, et les standardiser déformerait la géographie. Le vrai problème est
#    que la distance euclidienne sur (lat, lon) est **fausse** : 1° de longitude vaut 111 km à
#    l'équateur mais 0 km au pôle, et les longitudes -179° et +179° sont voisines (Fidji, Tonga).
#    On utilise donc :
#    - les coordonnées en **radians** avec la **distance de haversine** (distance réelle sur la sphère)
#      pour DBSCAN et HDBSCAN ;
#    - les coordonnées **cartésiennes 3D** sur la sphère unité (x, y, z) pour K-Means et pour les
#      métriques qui exigent une distance euclidienne (Davies-Bouldin, DBCV).

# %%
df = df_brut.copy()
print("Valeurs manquantes :\n", df.isna().sum().to_string())
print("\nDoublons exacts :", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

# 2. Dates : on accepte les deux formats
df["Date"] = pd.to_datetime(df["Date"], format="mixed", utc=True).dt.tz_localize(None)
df["Annee"] = df["Date"].dt.year
print("Dates non converties :", df["Date"].isna().sum())

# Contrôle des plages de valeurs
assert df.Latitude.between(-90, 90).all() and df.Longitude.between(-180, 180).all()

# %%
# 3. Repérage des essais nucléaires souterrains (boîtes autour des sites d'essais connus)
SITES_ESSAIS = {  # (lat_min, lat_max, lon_min, lon_max)
    "Nevada (USA)":          (36.6, 37.5, -116.7, -115.8),
    "Semipalatinsk (URSS)":  (49.6, 50.2,   77.5,   79.3),
    "Novaya Zemlya (URSS)":  (70.0, 76.5,   51.0,   58.0),
    "Lop Nur (Chine)":       (41.2, 42.0,   87.8,   89.6),
    "Mururoa (France)":      (-22.5, -21.6, -139.3, -138.5),
}
df["essai_nucleaire"] = False
for site, (a, b, c, d) in SITES_ESSAIS.items():
    m = df.Latitude.between(a, b) & df.Longitude.between(c, d)
    df.loc[m, "essai_nucleaire"] = True
    print(f"{site:24s}: {m.sum():3d} événements ({df.loc[m,'Annee'].min()}-{df.loc[m,'Annee'].max()})")
print("Total retiré :", df.essai_nucleaire.sum())

fig, ax = plt.subplots(figsize=(14, 6))
fond_de_carte(ax, plaques=False)
ax.scatter(df.Longitude, df.Latitude, s=1, c="#bbbbbb", zorder=2)
ax.scatter(df[df.essai_nucleaire].Longitude, df[df.essai_nucleaire].Latitude, s=40,
           marker="*", c="#e67e22", edgecolor="k", lw=0.3, zorder=3, label="Essais nucléaires retirés")
ax.legend(loc="lower left"); ax.set_title("Événements non tectoniques retirés du dataset")
plt.savefig(FIG + "03_essais_nucleaires.png"); plt.show()

df = df[~df.essai_nucleaire].reset_index(drop=True)
print("Dataset nettoyé :", df.shape[0], "séismes")

# %%
# 4. Transformations des coordonnées
X_rad = np.radians(df[["Latitude", "Longitude"]].values)       # pour la distance de haversine
lat, lon = X_rad[:, 0], X_rad[:, 1]
X_3d = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]  # sphère unité

def km_vers_rad(km):
    """DBSCAN avec haversine travaille en radians : eps (km) / rayon de la Terre."""
    return km / R_TERRE

# Vérification : distance Paris-Tunis par haversine (attendu ≈ 1 480 km)
from sklearn.metrics.pairwise import haversine_distances
p = np.radians([[48.8566, 2.3522], [36.8065, 10.1815]])
print("Paris-Tunis : %.0f km" % (haversine_distances(p)[0, 1] * R_TERRE))

# %% [markdown]
# ### Construction de la vérité terrain (zones tectoniques)
#
# Chaque séisme est rattaché au **segment de frontière de plaques le plus proche** (modèle PB2002).
# Son étiquette est la paire de plaques concernée, par exemple `AF-EU` (Afrique-Eurasie) ou `NA-PA`
# (Amérique du Nord-Pacifique). Les frontières sont densifiées (un point tous les 0,2°) puis on
# cherche le plus proche voisin avec un `BallTree` en haversine.
#
# Cette étiquette n'est **jamais donnée aux algorithmes** : elle sert uniquement à l'évaluation externe,
# comme les espèces d'Iris dans le TP3.

# %%
pts, noms, types = [], [], []
for f in json.load(open(DATA + "PB2002_boundaries.json"))["features"]:
    pr = f["properties"]
    nom = "-".join(sorted([pr["PlateA"], pr["PlateB"]]))
    c = np.array(f["geometry"]["coordinates"])
    for i in range(len(c) - 1):
        n = max(1, int(np.hypot(*(c[i + 1] - c[i])) / 0.2))
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append(c[i] + (c[i + 1] - c[i]) * t); noms.append(nom)
            types.append("subduction" if pr["Type"] == "subduction" else "autre")
pts, noms, types = np.array(pts), np.array(noms), np.array(types)

arbre = BallTree(np.radians(pts[:, [1, 0]]), metric="haversine")
dist, idx = arbre.query(X_rad, k=1)
df["zone_tectonique"] = noms[idx[:, 0]]
df["type_frontiere"] = types[idx[:, 0]]
df["dist_frontiere_km"] = dist[:, 0] * R_TERRE
y_zone = df["zone_tectonique"].values

print("Nombre de zones tectoniques (paires de plaques) :", df.zone_tectonique.nunique())
print(df.dist_frontiere_km.describe(percentiles=[.5, .75, .9, .95]).round(0).to_string())
df.zone_tectonique.value_counts().head(10)

# %% [markdown]
# 50 % des séismes sont à moins de 70 km d'une frontière de plaques et 90 % à moins de 270 km.
# L'hypothèse de départ est donc bien vérifiée : la sismicité suit les frontières de plaques.

# %% [markdown]
# ## 4. Présentation des algorithmes
#
# ### 4.1 DBSCAN (*Density-Based Spatial Clustering of Applications with Noise*, Ester et al., 1996)
#
# **Principe.** Un cluster est une région où les points sont **denses**, séparée des autres clusters
# par des régions peu denses. On définit, pour chaque point *p*, son **ε-voisinage** : l'ensemble des
# points à distance ≤ ε. On distingue trois types de points :
# - **point cœur** (*core point*) : son ε-voisinage contient au moins `min_samples` points (lui compris) ;
# - **point frontière** (*border point*) : pas cœur, mais dans le voisinage d'un point cœur ;
# - **bruit** (*noise*, étiquette -1) : ni l'un ni l'autre.
#
# **Algorithme.**
# 1. Prendre un point non visité. S'il est cœur, créer un nouveau cluster.
# 2. Ajouter au cluster tous les points **atteignables par densité** : on étend le cluster de proche en
#    proche à travers les voisinages des points cœurs (comme une contagion).
# 3. Recommencer jusqu'à ce que tous les points soient visités. Les points jamais atteints sont du bruit.
#
# **Paramètres principaux.**
# | Paramètre | Rôle | Choix ici |
# |---|---|---|
# | `eps` | rayon du voisinage | en km, converti en radians (÷ 6 371) |
# | `min_samples` | nombre minimal de voisins pour être cœur | grille de valeurs |
# | `metric` | distance utilisée | `haversine` |
# | `algorithm` | structure d'index pour les voisins | `ball_tree` (seule compatible haversine) |
#
# **Avantages.** Pas besoin de fixer le nombre de clusters. Trouve des clusters de **forme arbitraire**
# (arcs, chaînes). Détecte explicitement le **bruit** et les points aberrants. Accepte n'importe quelle
# distance (ici haversine). Complexité ≈ O(n log n) avec un index spatial.
#
# **Limites.** Un **seul** `eps` pour tout l'espace : il ne gère pas bien des clusters de **densités
# différentes** (un eps adapté au Japon, très dense, est trop petit pour la dorsale atlantique, peu
# dense). Très **sensible à eps**. **Effet de chaînage** : si eps est trop grand, deux zones reliées par
# une traînée de points fusionnent. Moins efficace en grande dimension.
#
# ### 4.2 HDBSCAN (*Hierarchical DBSCAN*, Campello, Moulavi & Sander, 2013)
#
# **Principe.** HDBSCAN revient à exécuter DBSCAN **pour toutes les valeurs de eps à la fois**, puis à
# garder, dans chaque région, les clusters les plus **stables**. Il gère donc des densités variables.
#
# **Algorithme.**
# 1. **Distance cœur** : core_k(p) = distance de *p* à son k-ième plus proche voisin (k = `min_samples`).
#    Grande dans les zones peu denses, petite dans les zones denses.
# 2. **Distance d'atteignabilité mutuelle** : d_mreach(a, b) = max(core_k(a), core_k(b), d(a, b)).
#    Elle « repousse » les points isolés, ce qui rend l'algorithme robuste au bruit.
# 3. **Arbre couvrant de poids minimal** (MST) sur ce graphe, puis **hiérarchie** de clusters (comme un
#    clustering hiérarchique par lien simple) en coupant les arêtes de la plus longue à la plus courte.
# 4. **Condensation** : on ne garde que les divisions qui créent deux sous-groupes d'au moins
#    `min_cluster_size` points ; les petits groupes qui se détachent sont considérés comme du bruit.
# 5. **Sélection** : pour chaque cluster on calcule sa **stabilité** (sa durée de vie dans la hiérarchie,
#    mesurée en λ = 1/distance). On choisit l'ensemble de clusters qui maximise la stabilité totale.
#
# **Paramètres principaux.**
# | Paramètre | Rôle |
# |---|---|
# | `min_cluster_size` | taille minimale d'un cluster (paramètre principal, intuitif) |
# | `min_samples` | lissage de la densité ; plus il est grand, plus l'algorithme est conservateur (plus de bruit). Par défaut = `min_cluster_size` |
# | `cluster_selection_method` | `eom` (*excess of mass*, par défaut) ou `leaf` (clusters plus fins) |
# | `metric` | `haversine` |
#
# **Avantages.** Plus de paramètre eps à régler. Gère des **densités différentes**. Robuste au bruit.
# Résultats plus **stables** vis-à-vis des paramètres. Fournit une probabilité d'appartenance
# (`probabilities_`) et une hiérarchie interprétable.
#
# **Limites.** Plus **lent** que DBSCAN (construction du MST). Plus complexe à expliquer. Peut
# classer beaucoup de points en bruit. `min_cluster_size` reste à choisir.
#
# ### 4.3 Référence : K-Means (vu au TP3)
#
# K-Means minimise l'inertie (somme des distances au carré aux centroïdes) pour un K fixé. Il produit
# des clusters **convexes et sphériques** et affecte **tous** les points, même isolés. On l'utilise ici
# uniquement comme point de comparaison, sur les coordonnées 3D (où la distance euclidienne est
# cohérente avec la géographie).

# %% [markdown]
# ### 4.4 Illustration sur des données jouets
#
# Avant les séismes, voici le comportement des trois algorithmes sur un cas d'école : deux « lunes »
# (formes non convexes), deux groupes de densités très différentes et du bruit uniforme.

# %%
rng = np.random.default_rng(RANDOM_STATE)
Xm, _ = make_moons(600, noise=0.06, random_state=RANDOM_STATE)
Xb1, _ = make_blobs(300, centers=[[3.2, 1.6]], cluster_std=0.12, random_state=1)
Xb2, _ = make_blobs(150, centers=[[3.2, -0.6]], cluster_std=0.45, random_state=2)
Xbruit = rng.uniform([-1.5, -1.5], [4.5, 2.5], size=(80, 2))
Xj = np.vstack([Xm, Xb1, Xb2, Xbruit])

modeles_jouets = {
    "K-Means (K=4)": KMeans(4, n_init=10, random_state=RANDOM_STATE),
    "DBSCAN (eps=0.15, min_samples=8)": DBSCAN(eps=0.15, min_samples=8),
    "HDBSCAN (min_cluster_size=30)": HDBSCAN(min_cluster_size=30),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, (nom, mod) in zip(axes, modeles_jouets.items()):
    l = mod.fit_predict(Xj)
    ax.scatter(Xj[l == -1, 0], Xj[l == -1, 1], s=6, c="#c8c8c8", label="bruit")
    ax.scatter(Xj[l != -1, 0], Xj[l != -1, 1], s=6, c=l[l != -1], cmap="tab10", vmin=0, vmax=9)
    ax.set_title(f"{nom}\n{len(set(l)) - (-1 in l)} clusters, {np.mean(l == -1):.0%} bruit")
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(FIG + "04_demo_jouet.png"); plt.show()

# %% [markdown]
# - **K-Means** coupe les lunes en morceaux et absorbe le bruit : il ne voit que des boules.
# - **DBSCAN** retrouve les lunes et le bruit, mais avec un seul eps il **fragmente** le groupe peu dense.
# - **HDBSCAN** retrouve les quatre structures malgré leurs densités différentes.
#
# C'est exactement la situation des séismes : des arcs allongés (subductions), des zones très denses
# (Japon, Indonésie) et des zones peu denses (dorsales océaniques).

# %% [markdown]
# ## 5. Implémentation
#
# ### 5.1 Métriques utilisées
#
# Les métriques classiques du TP3 doivent être adaptées au clustering par densité :
#
# | Métrique | Type | Pourquoi |
# |---|---|---|
# | **DBCV** (*Density-Based Clustering Validation*, Moulavi et al. 2014) | interne, ∈ [-1, 1], ↑ | Conçue pour les clusters de forme arbitraire et le bruit. **C'est le critère de sélection des hyperparamètres.** |
# | **Silhouette** (haversine) | interne, ∈ [-1, 1], ↑ | Vue au TP3. Favorise les clusters convexes, donc biaisée en faveur de K-Means : à interpréter avec prudence. |
# | **Davies-Bouldin** | interne, ≥ 0, ↓ | Rapport dispersion intra / séparation inter. Même biais « sphérique ». |
# | **% de bruit**, **nombre de clusters** | descriptif | Un bon clustering ne doit pas tout jeter en bruit. |
# | **ARI**, **AMI** | externe, ↑ | Accord avec les zones tectoniques PB2002 (ARI vu au TP3 ; AMI corrige le biais lié au grand nombre de classes). |
# | **Homogénéité / complétude** | externe, ↑ | Vues au TP3 : un cluster = une seule zone ? une zone = un seul cluster ? |
#
# Les métriques externes sont calculées sur les **points non-bruit** (ce que l'algorithme a choisi de
# regrouper). On donne aussi l'ARI sur tous les points, le bruit comptant comme une classe.
#
# **Règle de sélection (non supervisée).** On choisit les hyperparamètres qui **maximisent DBCV**, sous la
# contrainte **bruit ≤ 30 %** (au-delà, on ne décrit plus la sismicité mondiale). Les zones PB2002 ne
# servent **pas** au réglage, seulement à la validation finale : sinon l'évaluation serait biaisée.
#
# DBCV et silhouette demandent une matrice de distances complète (O(n²), soit 4 Go pour 23 000 points).
# On les calcule donc sur un **échantillon aléatoire fixe de 6 000 séismes**.

# %%
# Implémentation de DBCV (Moulavi et al., 2014), écrite ici pour ne dépendre que de numpy/scipy.
# Résultats identiques à hdbscan.validity.validity_index (vérifié), sans avoir à compiler le paquet hdbscan.
def dbcv_score(X, labels, d=None):
    """Indice DBCV (Moulavi et al., 2014), implémentation directe sans le paquet hdbscan."""
    X = np.asarray(X, dtype=float); labels = np.asarray(labels)
    d = X.shape[1] if d is None else d
    clusters = [c for c in np.unique(labels) if c != -1]
    core, internes, dsc = {}, {}, {}
    for c in clusters:
        Xc = X[labels == c]; n = len(Xc)
        D = cdist(Xc, Xc)
        with np.errstate(divide="ignore"):
            inv = (1.0 / D) ** d
        inv[~np.isfinite(inv)] = 0.0
        cd = (inv.sum(axis=1) / (n - 1)) ** (-1.0 / d)          # distance cœur « all-points »
        mr = np.maximum(D, np.maximum(cd[:, None], cd[None, :]))  # atteignabilité mutuelle
        np.fill_diagonal(mr, 0)
        mst = minimum_spanning_tree(mr).toarray()
        mst = np.maximum(mst, mst.T)
        deg = (mst > 0).sum(axis=1)
        interne = deg > 1
        if interne.sum() == 0: interne[:] = True
        aretes = mst[np.ix_(interne, interne)]
        dsc[c] = aretes.max() if aretes.size and aretes.max() > 0 else mst.max()
        core[c] = cd[interne]; internes[c] = Xc[interne]
    score = 0.0
    for c in clusters:
        dspc = min(np.maximum(cdist(internes[c], internes[o]),
                              np.maximum(core[c][:, None], core[o][None, :])).min()
                   for o in clusters if o != c)
        v = (dspc - dsc[c]) / max(dspc, dsc[c])
        score += (labels == c).sum() / len(labels) * v
    return score


ech = np.random.default_rng(0).choice(len(df), 6000, replace=False)

def dbcv(labels):
    """DBCV sur l'échantillon (coordonnées 3D, distance euclidienne = corde, monotone avec haversine)."""
    l = labels[ech]
    u, c = np.unique(l[l != -1], return_counts=True)
    garder = np.isin(l, u[c >= 3])              # DBCV exige au moins 3 points par cluster
    if len(np.unique(l[garder])) < 2:
        return np.nan
    return dbcv_score(X_3d[ech][garder], l[garder])

def evaluer(labels, nom=""):
    """Calcule toutes les métriques internes et externes d'un clustering."""
    m = labels != -1
    l_e, m_e = labels[ech], labels[ech] != -1
    return {
        "modèle": nom,
        "nb_clusters": int(len(np.unique(labels[m]))),
        "bruit_%": 100 * (1 - m.mean()),
        "DBCV": dbcv(labels),
        "silhouette": silhouette_score(X_rad[ech][m_e], l_e[m_e], metric="haversine"),
        "davies_bouldin": davies_bouldin_score(X_3d[m], labels[m]),
        "ARI": adjusted_rand_score(y_zone[m], labels[m]),
        "AMI": adjusted_mutual_info_score(y_zone[m], labels[m]),
        "homogénéité": homogeneity_score(y_zone[m], labels[m]),
        "complétude": completeness_score(y_zone[m], labels[m]),
        "ARI_tous_points": adjusted_rand_score(y_zone, labels),
    }

# %% [markdown]
# ### 5.2 DBSCAN
#
# **Étape 1 : graphe des k-distances.** Méthode standard pour choisir eps : pour chaque point on calcule
# la distance à son k-ième voisin (k = `min_samples`), on trie ces distances et on cherche le
# « coude » de la courbe. Les points à gauche du coude sont dans des zones denses, ceux à droite sont du bruit.

# %%
K_LISTE = [10, 20, 30, 50]
nn = NearestNeighbors(n_neighbors=max(K_LISTE), metric="haversine", algorithm="ball_tree").fit(X_rad)
dist_k, _ = nn.kneighbors(X_rad)
dist_k_km = dist_k * R_TERRE

fig, ax = plt.subplots(figsize=(9, 4.5))
for k in K_LISTE:
    courbe = np.sort(dist_k_km[:, k - 1])
    ax.plot(np.linspace(0, 100, len(courbe)), courbe, label=f"k = {k}")
for e in [100, 175]:
    ax.axhline(e, ls="--", lw=0.8, color="grey")
ax.set_ylim(0, 800); ax.set_xlabel("Points triés (%)"); ax.set_ylabel("Distance au k-ième voisin (km)")
ax.set_title("Graphe des k-distances : le coude se situe entre 70 % et 80 % des points")
ax.legend(); plt.savefig(FIG + "05_k_distance.png"); plt.show()

for k in K_LISTE:
    print(f"k={k:2d} : 70e centile = {np.percentile(dist_k_km[:, k-1], 70):4.0f} km, "
          f"80e centile = {np.percentile(dist_k_km[:, k-1], 80):4.0f} km")

# %% [markdown]
# Le coude se situe autour de 75 % des points, soit une distance de **50 à 250 km** selon k.
# On explore donc eps ∈ [25, 250] km et min_samples ∈ [5, 50].
#
# **Étape 2 : recherche sur grille.**

# %%
resultats_db = []
t0 = time.time()
for eps_km in [25, 50, 75, 100, 125, 150, 175, 200, 250]:
    for ms in [5, 10, 20, 30, 50]:
        lab = DBSCAN(eps=km_vers_rad(eps_km), min_samples=ms, metric="haversine",
                     algorithm="ball_tree").fit_predict(X_rad)
        r = evaluer(lab, "DBSCAN"); r.update(eps_km=eps_km, min_samples=ms)
        resultats_db.append(r)
grille_db = pd.DataFrame(resultats_db)
print(f"{len(grille_db)} configurations testées en {time.time()-t0:.0f} s")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, col, cm in [(axes[0], "DBCV", "RdYlGn"), (axes[1], "bruit_%", "Greys")]:
    piv = grille_db.pivot(index="min_samples", columns="eps_km", values=col)
    im = ax.imshow(piv.values, cmap=cm, aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}" if col == "DBCV" else f"{piv.values[i, j]:.0f}",
                    ha="center", va="center", fontsize=8)
    ax.set_xlabel("eps (km)"); ax.set_ylabel("min_samples"); ax.set_title(f"DBSCAN : {col}")
    plt.colorbar(im, ax=ax)
plt.tight_layout(); plt.savefig(FIG + "06_grille_dbscan.png"); plt.show()

# %%
BRUIT_MAX = 30
candidats = grille_db[grille_db["bruit_%"] <= BRUIT_MAX]
best_db = candidats.loc[candidats.DBCV.idxmax()]
EPS_KM, MS_DB = int(best_db.eps_km), int(best_db.min_samples)
print(f"DBSCAN retenu : eps = {EPS_KM} km, min_samples = {MS_DB}")
grille_db.sort_values("DBCV", ascending=False).query("`bruit_%` <= @BRUIT_MAX").head(6).round(3)

# %%
t0 = time.time()
dbscan = DBSCAN(eps=km_vers_rad(EPS_KM), min_samples=MS_DB, metric="haversine", algorithm="ball_tree")
labels_db = dbscan.fit_predict(X_rad)
temps_db = time.time() - t0
n_coeurs = len(dbscan.core_sample_indices_)
print(f"Temps : {temps_db:.2f} s | clusters : {labels_db.max()+1} | bruit : {np.mean(labels_db==-1):.1%}")
print(f"Points cœurs : {n_coeurs} | points frontière : {np.sum(labels_db!=-1)-n_coeurs} | bruit : {np.sum(labels_db==-1)}")

# %% [markdown]
# ### 5.3 HDBSCAN

# %%
resultats_h = []
t0 = time.time()
for mcs in [20, 30, 50, 75, 100]:
    for ms in [5, 10, None]:            # None => min_samples = min_cluster_size
        lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="haversine",
                      algorithm="ball_tree", copy=True).fit_predict(X_rad)
        r = evaluer(lab, "HDBSCAN"); r.update(min_cluster_size=mcs, min_samples=ms if ms else mcs)
        resultats_h.append(r)
grille_h = pd.DataFrame(resultats_h)
print(f"{len(grille_h)} configurations testées en {time.time()-t0:.0f} s")
grille_h[["min_cluster_size", "min_samples", "nb_clusters", "bruit_%", "DBCV", "silhouette"]].round(3)

# %%
candidats = grille_h[grille_h["bruit_%"] <= BRUIT_MAX]
best_h = candidats.loc[candidats.DBCV.idxmax()]
MCS, MS_H = int(best_h.min_cluster_size), int(best_h.min_samples)
print(f"HDBSCAN retenu : min_cluster_size = {MCS}, min_samples = {MS_H}")

t0 = time.time()
hdb = HDBSCAN(min_cluster_size=MCS, min_samples=MS_H, metric="haversine", algorithm="ball_tree", copy=True)
labels_h = hdb.fit_predict(X_rad)
temps_h = time.time() - t0
print(f"Temps : {temps_h:.2f} s | clusters : {labels_h.max()+1} | bruit : {np.mean(labels_h==-1):.1%}")

# %% [markdown]
# ### 5.4 Référence K-Means
#
# Pour une comparaison équitable, on donne à K-Means **le même nombre de clusters que HDBSCAN**
# (avantage que DBSCAN et HDBSCAN n'ont pas : eux trouvent K tout seuls). On trace aussi la courbe
# du coude et la silhouette, comme au TP3.

# %%
K_valeurs = [5, 10, 15, 20, 30, 40, 50, 60]
inerties, sils = [], []
for k in K_valeurs:
    km = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit(X_3d)
    inerties.append(km.inertia_)
    sils.append(silhouette_score(X_rad[ech], km.labels_[ech], metric="haversine"))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(K_valeurs, inerties, "o-"); axes[0].set_title("K-Means : méthode du coude"); axes[0].set_xlabel("K")
axes[1].plot(K_valeurs, sils, "o-", color="#e67e22"); axes[1].set_title("K-Means : silhouette"); axes[1].set_xlabel("K")
plt.tight_layout(); plt.savefig(FIG + "07_kmeans_coude.png"); plt.show()

K_KM = int(labels_h.max() + 1)
t0 = time.time()
labels_km = KMeans(K_KM, n_init=10, random_state=RANDOM_STATE).fit_predict(X_3d)
temps_km = time.time() - t0
print(f"K-Means avec K = {K_KM} : {temps_km:.2f} s")

# %% [markdown]
# ## 6. Évaluation
#
# ### 6.1 Cartes des clusters

# %%
def palette(n):
    base = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors + plt.get_cmap("Set1").colors
    return ListedColormap([base[i % len(base)] for i in range(max(n, 1))])

def carte_clusters(ax, labels, titre, etendue=(-180, 180, -90, 90), cotes=COTES, s=3):
    fond_de_carte(ax, plaques=True, cotes=cotes, etendue=etendue)
    b = labels == -1
    ax.scatter(df.Longitude[b], df.Latitude[b], s=s * 0.6, c="#b5b5b5", zorder=3, label="bruit")
    n = labels.max() + 1
    # permutation des couleurs pour que deux clusters voisins aient rarement la même couleur
    perm = np.random.default_rng(3).permutation(n)
    ax.scatter(df.Longitude[~b], df.Latitude[~b], s=s, c=perm[labels[~b]], cmap=palette(n),
               vmin=-0.5, vmax=n - 0.5, zorder=4)
    ax.set_title(titre)

modeles = {
    f"DBSCAN (eps={EPS_KM} km, min_samples={MS_DB})": labels_db,
    f"HDBSCAN (min_cluster_size={MCS})": labels_h,
    f"K-Means (K={K_KM})": labels_km,
}
for i, (nom, lab) in enumerate(modeles.items()):
    fig, ax = plt.subplots(figsize=(14, 7))
    n, b = lab.max() + 1, np.mean(lab == -1)
    carte_clusters(ax, lab, f"{nom} : {n} clusters, {b:.0%} de bruit (gris)")
    plt.savefig(FIG + f"08_carte_{['dbscan','hdbscan','kmeans'][i]}.png"); plt.show()

# %% [markdown]
# ### 6.2 Tableau des métriques

# %%
eval_db, eval_h, eval_km = evaluer(labels_db, "DBSCAN"), evaluer(labels_h, "HDBSCAN"), evaluer(labels_km, "K-Means")
for e, t in [(eval_db, temps_db), (eval_h, temps_h), (eval_km, temps_km)]:
    e["temps_s"] = t
tableau = pd.DataFrame([eval_db, eval_h, eval_km]).set_index("modèle")
tableau.round(3).T

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
couleurs = ["#3182bd", "#31a354", "#de2d26"]
for ax, col, sens in zip(axes, ["DBCV", "ARI", "AMI", "silhouette"], ["↑"] * 4):
    v = tableau[col]
    ax.bar(v.index, v.values, color=couleurs)
    for j, x in enumerate(v.values):
        ax.text(j, x + (0.02 if x >= 0 else -0.08), f"{x:.2f}", ha="center")
    ax.axhline(0, color="k", lw=0.6); ax.set_title(f"{col} ({sens} meilleur)")
plt.tight_layout(); plt.savefig(FIG + "09_metriques.png"); plt.show()

# %% [markdown]
# ### 6.3 Stabilité (robustesse au rééchantillonnage)
#
# Un bon clustering doit donner presque le même résultat si l'on change un peu les données. On tire
# 5 sous-échantillons de 80 %, on relance chaque algorithme avec les mêmes paramètres et on compare
# (ARI) avec le clustering obtenu sur le dataset complet, sur les points communs.

# %%
def stabilite(fabrique, X, labels_ref, n_rep=5, frac=0.8):
    scores = []
    for r in range(n_rep):
        idx = np.random.default_rng(100 + r).choice(len(X), int(frac * len(X)), replace=False)
        l = fabrique().fit_predict(X[idx])
        scores.append(adjusted_rand_score(labels_ref[idx], l))
    return np.mean(scores), np.std(scores)

stab = {
    "DBSCAN": stabilite(lambda: DBSCAN(eps=km_vers_rad(EPS_KM), min_samples=MS_DB, metric="haversine",
                                       algorithm="ball_tree"), X_rad, labels_db),
    "HDBSCAN": stabilite(lambda: HDBSCAN(min_cluster_size=MCS, min_samples=MS_H, metric="haversine",
                                         algorithm="ball_tree", copy=True), X_rad, labels_h),
    "K-Means": stabilite(lambda: KMeans(K_KM, n_init=10, random_state=RANDOM_STATE), X_3d, labels_km),
}
tableau["stabilité_ARI"] = [stab[m][0] for m in tableau.index]
tableau["stabilité_std"] = [stab[m][1] for m in tableau.index]
tableau[["stabilité_ARI", "stabilité_std"]].round(3)

# %% [markdown]
# ### 6.4 Sensibilité aux hyperparamètres
#
# Comment l'accord avec la tectonique (AMI) varie-t-il quand on change les paramètres ?

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ms in [10, 20, 30, 50]:
    g = grille_db[grille_db.min_samples == ms]
    axes[0].plot(g.eps_km, g.AMI, "o-", label=f"min_samples={ms}")
axes[0].set_xlabel("eps (km)"); axes[0].set_ylabel("AMI"); axes[0].set_title("DBSCAN : forte dépendance à eps")
axes[0].legend(fontsize=8)
for ms in [5, 10]:
    g = grille_h[(grille_h.min_samples == ms)]
    axes[1].plot(g.min_cluster_size, g.AMI, "o-", label=f"min_samples={ms}")
g = grille_h[grille_h.min_samples == grille_h.min_cluster_size]
axes[1].plot(g.min_cluster_size, g.AMI, "o-", label="min_samples=min_cluster_size")
axes[1].set_xlabel("min_cluster_size"); axes[1].set_title("HDBSCAN : AMI plus stable")
axes[1].legend(fontsize=8)
for ax in axes: ax.set_ylim(0.3, 1.0)
plt.tight_layout(); plt.savefig(FIG + "10_sensibilite.png"); plt.show()
print("Plage d'AMI DBSCAN  : %.2f à %.2f" % (grille_db.AMI.min(), grille_db.AMI.max()))
print("Plage d'AMI HDBSCAN : %.2f à %.2f" % (grille_h.AMI.min(), grille_h.AMI.max()))

# %% [markdown]
# Attention : l'AMI est calculé sur les points non-bruit. Les configurations DBSCAN avec un très petit
# eps obtiennent un AMI élevé simplement parce qu'elles rejettent plus de 80 % des séismes en bruit et
# ne gardent que les noyaux les plus denses. C'est pourquoi la sélection impose bruit ≤ 30 %.

# %% [markdown]
# ## 7. Comparaison et interprétation
#
# ### 7.1 Que représentent les clusters ?
#
# Pour chaque cluster HDBSCAN, on regarde la zone tectonique majoritaire et sa « pureté »
# (part des séismes du cluster qui appartiennent à cette zone).

# %%
NOMS_PLAQUES = {"AF": "Afrique", "AN": "Antarctique", "AR": "Arabie", "AU": "Australie", "CA": "Caraïbes",
    "CO": "Cocos", "EU": "Eurasie", "IN": "Inde", "JF": "Juan de Fuca", "NA": "Amérique du N.",
    "NZ": "Nazca", "PA": "Pacifique", "PS": "Mer des Philippines", "SA": "Amérique du S.",
    "SC": "Scotia", "SO": "Somalie", "OK": "Okhotsk", "AM": "Amour", "YA": "Yangtze", "SU": "Sonde",
    "BS": "Mer de Banda", "TI": "Timor", "BH": "Tête d'oiseau", "MS": "Mer des Moluques", "NH": "Nouvelles-Hébrides",
    "TO": "Tonga", "KE": "Kermadec", "SB": "Bismarck Sud", "SS": "Salomon", "AT": "Anatolie", "AS": "Égée",
    "ON": "Okinawa", "MA": "Mariannes", "ND": "Andes du Nord", "AP": "Altiplano", "PM": "Panama",
    "RI": "Rivera", "SW": "Sandwich", "NB": "Bismarck Nord", "WL": "Woodlark", "CL": "Caroline",
    "FT": "Futuna", "NI": "Niuafo'ou", "MN": "Manus", "BU": "Burma", "CR": "Conway Reef",
    "EA": "Île de Pâques", "GP": "Galápagos", "JZ": "Juan Fernández", "MO": "Maoke", "BR": "Balmoral Reef"}

def nommer(zone):
    a, b = zone.split("-")
    return f"{NOMS_PLAQUES.get(a, a)} / {NOMS_PLAQUES.get(b, b)}"

def resume_clusters(labels):
    d = df.assign(cluster=labels)[labels != -1]
    g = d.groupby("cluster").agg(n=("Magnitude", "size"), mag_max=("Magnitude", "max"),
                                 lat=("Latitude", "mean"), lon=("Longitude", "mean"),
                                 zone=("zone_tectonique", lambda s: s.value_counts().index[0]),
                                 purete=("zone_tectonique", lambda s: s.value_counts(normalize=True).iloc[0]),
                                 subduction=("type_frontiere", lambda s: (s == "subduction").mean()))
    g["frontière majoritaire"] = g.zone.map(nommer)
    return g.sort_values("n", ascending=False)

res_h = resume_clusters(labels_h)
print("Pureté moyenne pondérée HDBSCAN : %.1f %%" % (100 * np.average(res_h.purete, weights=res_h.n)))
res_db = resume_clusters(labels_db)
print("Pureté moyenne pondérée DBSCAN  : %.1f %%" % (100 * np.average(res_db.purete, weights=res_db.n)))
res_h.head(15).round(2)

# %% [markdown]
# ### 7.2 Le dilemme du eps unique de DBSCAN
#
# Avec un seul rayon eps pour toute la planète, DBSCAN est coincé entre deux défauts :
# - **eps petit** (notre choix, 50 km) : les zones très denses (Japon, Indonésie) sont bien isolées,
#   mais les zones peu denses comme les **dorsales océaniques** passent presque entièrement en bruit, et
#   les arcs denses sont **fragmentés** en dizaines de petits clusters (231 au total) ;
# - **eps grand** (150 km) : les dorsales sont captées, mais l'**effet de chaînage** relie de proche en
#   proche toute la ceinture de feu en **un seul cluster géant**.
#
# HDBSCAN, qui adapte la densité localement, évite les deux défauts.

# %%
labels_db_grand = DBSCAN(eps=km_vers_rad(150), min_samples=10, metric="haversine",
                         algorithm="ball_tree").fit_predict(X_rad)
v = pd.Series(labels_db_grand[labels_db_grand != -1]).value_counts()
geant = labels_db_grand == v.index[0]
print(f"DBSCAN eps=150 km : {labels_db_grand.max()+1} clusters, {np.mean(labels_db_grand==-1):.0%} de bruit")
print(f"  -> plus gros cluster : {geant.sum()} séismes ({geant.mean():.0%} du total), "
      f"{df.zone_tectonique[geant].nunique()} zones tectoniques différentes")
v_h = pd.Series(labels_h[labels_h != -1]).value_counts()
print(f"HDBSCAN : plus gros cluster = {v_h.iloc[0]} séismes ({v_h.iloc[0]/len(df):.0%}), "
      f"{df.zone_tectonique[labels_h == v_h.index[0]].nunique()} zones tectoniques")

# Dorsale médio-atlantique : frontières Eurasie/Amérique du N., Afrique/Amérique du N., Afrique/Amérique du S.
atlantique = df.zone_tectonique.isin(["EU-NA", "AF-NA", "AF-SA"]).values
print(f"\nDorsale médio-atlantique ({atlantique.sum()} séismes) : part classée en bruit")
for nom, lab in [("DBSCAN eps=50", labels_db), ("HDBSCAN", labels_h)]:
    print(f"  {nom:14s}: {np.mean(lab[atlantique] == -1):.0%}")

fig, ax = plt.subplots(figsize=(15, 6.5))
for l in COTES:
    for dec in (0, 360):
        ax.plot(l[:, 0] + dec, l[:, 1], color="#9a9a9a", lw=0.5, zorder=1)
for l in PLAQUES:
    for dec in (0, 360):
        ax.plot(l[:, 0] + dec, l[:, 1], color="#c0392b", lw=0.6, alpha=0.6, zorder=2)
ax.scatter(df.Longitude % 360, df.Latitude, s=1, c="#d0d0d0", zorder=3)
ax.scatter(df.Longitude[geant] % 360, df.Latitude[geant], s=3, c="#d62728", zorder=4,
           label=f"cluster géant ({geant.sum()} séismes)")
ax.set_xlim(60, 300); ax.set_ylim(-65, 65); ax.set_aspect("equal")
ax.set_xlabel("Longitude (°, 0-360, centrée sur le Pacifique)"); ax.set_ylabel("Latitude (°)")
ax.set_title("DBSCAN avec eps = 150 km : l'effet de chaînage fusionne la ceinture de feu en un seul cluster")
ax.legend(loc="lower left"); plt.savefig(FIG + "11_chainage.png"); plt.show()

# %% [markdown]
# ### 7.3 Que contient le bruit ?
#
# Le bruit n'est pas forcément « inutile » : il correspond à la sismicité **diffuse**, soit dans des
# zones de frontière peu actives (dorsales lentes), soit à l'**intérieur des plaques** (séismes
# intraplaques, rares mais réels).

# %%
fig, ax = plt.subplots(figsize=(9, 4))
bins = np.arange(0, 1000, 25)
for nom, lab, c in [("DBSCAN", labels_db, "#3182bd"), ("HDBSCAN", labels_h, "#31a354")]:
    ax.hist(df.dist_frontiere_km[lab == -1], bins=bins, histtype="step", lw=2, density=True, color=c,
            label=f"{nom} : bruit")
ax.hist(df.dist_frontiere_km[labels_h != -1], bins=bins, alpha=0.3, density=True, color="grey",
        label="HDBSCAN : points en cluster")
ax.set_xlabel("Distance à la frontière de plaques la plus proche (km)"); ax.set_ylabel("Densité")
ax.legend(); ax.set_title("Distance aux frontières : points en cluster vs bruit")
plt.savefig(FIG + "12_bruit_distance.png"); plt.show()

for nom, lab in [("DBSCAN", labels_db), ("HDBSCAN", labels_h)]:
    b = lab == -1
    print(f"{nom:8s} : séismes à plus de 300 km d'une frontière : "
          f"{(df.dist_frontiere_km[b] > 300).mean():.1%} du bruit vs "
          f"{(df.dist_frontiere_km[~b] > 300).mean():.1%} des points en cluster")

# %% [markdown]
# ### 7.4 Zoom sur la Méditerranée et la Tunisie
#
# La frontière Afrique-Eurasie traverse la Méditerranée. Que voient les algorithmes autour de nous ?

# %%
MED = (-12, 45, 28, 48)
SOUSSE = (10.64, 35.83)
fig, axes = plt.subplots(1, 2, figsize=(17, 6))
for ax, (nom, lab) in zip(axes, [("DBSCAN", labels_db), ("HDBSCAN", labels_h)]):
    carte_clusters(ax, lab, f"{nom} : Méditerranée", etendue=MED, cotes=COTES_50, s=14)
    ax.plot(*SOUSSE, marker="*", ms=16, color="gold", mec="k", zorder=6)
    ax.annotate("Sousse", SOUSSE, xytext=(5, -14), textcoords="offset points", fontsize=10, weight="bold")
plt.tight_layout(); plt.savefig(FIG + "13_zoom_mediterranee.png"); plt.show()

zone_med = df.Longitude.between(MED[0], MED[1]) & df.Latitude.between(MED[2], MED[3])
print("Séismes M≥5,5 dans la fenêtre Méditerranée :", zone_med.sum())
for nom, lab in [("DBSCAN", labels_db), ("HDBSCAN", labels_h)]:
    l = lab[zone_med]
    print(f"{nom:8s} : {len(np.unique(l[l!=-1]))} clusters présents, {np.mean(l==-1):.0%} de bruit")

d_sousse = haversine_distances(np.radians([[SOUSSE[1], SOUSSE[0]]]), X_rad)[0] * R_TERRE
proches = df.assign(d=d_sousse).nsmallest(5, "d")[["Date", "Latitude", "Longitude", "Magnitude", "d", "zone_tectonique"]]
print("\nLes 5 séismes M≥5,5 les plus proches de Sousse (1965-2016) :")
proches.assign(d=proches.d.round(0)).rename(columns={"d": "distance_km"})

# %% [markdown]
# La sismicité méditerranéenne est concentrée sur la Grèce et la Turquie (microplaques Égée et Anatolie),
# l'Italie du Sud et le nord de l'Algérie. **HDBSCAN** regroupe tout l'arc égéen en un cluster cohérent et
# isole l'Anatolie orientale/Caucase, alors que **DBSCAN** (eps = 50 km) laisse 85 % des séismes de la
# région en bruit : la Méditerranée est trop peu dense pour son eps global.
#
# La Tunisie se trouve dans une zone de sismicité modérée : entre 1965 et 2016, les séismes de
# magnitude ≥ 5,5 les plus proches de Sousse se sont produits en Sicile (Belice 1968, Palerme 2002), dans
# le nord-est de l'Algérie (Constantine 1985) et au large de la Libye, entre 300 et 440 km de Sousse.

# %% [markdown]
# ### 7.5 Synthèse

# %%
synthese = tableau[["nb_clusters", "bruit_%", "DBCV", "silhouette", "davies_bouldin", "ARI", "AMI",
                    "homogénéité", "complétude", "ARI_tous_points", "stabilité_ARI", "temps_s"]]
synthese.round(3).T

# %%
synthese.round(4).to_csv("resultats_metriques.csv")
df.assign(cluster_dbscan=labels_db, cluster_hdbscan=labels_h, cluster_kmeans=labels_km) \
  .to_csv(DATA + "seismes_nettoyes_avec_clusters.csv", index=False)
print("Résultats enregistrés.")

# %% [markdown]
# ## 8. Conclusion
#
# **Interprétation des résultats** (valeurs du tableau de synthèse ci-dessus) :
#
# 1. **HDBSCAN est le meilleur modèle pour ce problème.** À taux de bruit comparable (~28 %), il a de
#    loin le meilleur **DBCV** (0,52 contre 0,18 pour DBSCAN), le meilleur accord avec les frontières de
#    plaques (**ARI 0,59, AMI 0,82**) et la meilleure **complétude** (0,91 : une zone tectonique tombe
#    généralement dans un seul cluster). Il trouve **51 zones** sans qu'on lui donne ce nombre, et ces zones
#    ont un sens géologique : fosse Japon-Kouriles, subduction andine, arc de la Sonde, Tonga-Kermadec,
#    arc égéen, dorsale médio-atlantique, Himalaya...
# 2. **DBSCAN** retrouve les zones les plus actives mais souffre du **eps unique** : avec eps = 50 km il
#    **fragmente** la sismicité en 231 petits clusters (d'où une homogénéité élevée mais trompeuse) et
#    rejette en bruit 73 % de la dorsale médio-atlantique et 85 % de la Méditerranée ; avec eps = 150 km,
#    le **chaînage** fusionne la moitié des séismes du globe en un seul cluster. Il est aussi très **sensible**
#    à eps. Ses atouts : il est **60 fois plus rapide** que HDBSCAN et légèrement plus **stable** au
#    rééchantillonnage (ARI 0,84 contre 0,73), car ses petits clusters très denses changent peu.
# 3. **K-Means** (référence du TP3), même avec le bon K fourni, découpe la Terre en cellules convexes sans
#    rapport avec la forme des frontières et force les séismes isolés dans un cluster (DBCV négatif : -0,58).
#    Sa **silhouette** (0,52) est pourtant presque égale à celle de HDBSCAN : la silhouette vue en TP est
#    un mauvais critère pour des clusters de forme arbitraire. Son ARI « sur tous les points » est le plus
#    élevé uniquement parce qu'il n'a pas de bruit.
# 4. **Le bruit a un sens physique** : 17 % du bruit est à plus de 300 km d'une frontière de plaques,
#    contre 3 % des points en cluster. Le bruit contient la **sismicité intraplaque** (Chine, Asie
#    centrale) et la sismicité diffuse.
#
# **Choix du meilleur modèle : HDBSCAN**, parce que la caractéristique principale de la sismicité
# mondiale est la **variation de densité** entre zones, que DBSCAN ne peut pas gérer avec un seul eps.
#
# **Limites.**
# - La vérité terrain PB2002 est elle-même un modèle, et l'affectation « frontière la plus proche »
#   est approximative pour les séismes intraplaques.
# - Seuls les séismes de magnitude ≥ 5,5 sont inclus : les zones à sismicité modérée (comme la
#   Tunisie) sont sous-représentées.
# - DBCV et silhouette sont estimés sur un échantillon de 6 000 points.
#
# **Perspectives.**
# - Ajouter la **profondeur** pour séparer les séismes superficiels des séismes profonds des subductions
#   (plan de Wadati-Benioff).
# - Ajouter la **dimension temporelle** (ST-DBSCAN) pour isoler les séquences de répliques.
# - Utiliser un catalogue plus complet (magnitude ≥ 4) pour étudier la sismicité du Maghreb.
