# -*- coding: utf-8 -*-
"""
Interface de démonstration du projet : clustering des séismes avec DBSCAN et HDBSCAN.
Auteur : Mohamed Ksiaa (LSI-A03-02-02), ISSAT Sousse, 2026-2027.

Lancement (depuis ce dossier, dans Anaconda Prompt ou le terminal de VS Code) :
    streamlit run app_seismes.py
Le navigateur s'ouvre tout seul sur http://localhost:8501
"""
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics.pairwise import haversine_distances
from sklearn.neighbors import BallTree

R_TERRE = 6371.0
st.set_page_config(page_title="Clustering sismique", page_icon="🌍", layout="wide")


# ------------------------------------------------------------------
# 1. Données : chargement + prétraitement (mêmes étapes que le notebook)
# ------------------------------------------------------------------
@st.cache_data
def charger_donnees():
    df = pd.read_csv("data/earthquakes_1965_2016.csv").drop_duplicates().reset_index(drop=True)
    df["Annee"] = pd.to_datetime(df["Date"], format="mixed", utc=True).dt.year
    # retrait des essais nucléaires (ce ne sont pas des séismes tectoniques)
    sites = [(36.6, 37.5, -116.7, -115.8), (49.6, 50.2, 77.5, 79.3), (70.0, 76.5, 51.0, 58.0),
             (41.2, 42.0, 87.8, 89.6), (-22.5, -21.6, -139.3, -138.5)]
    nucl = np.zeros(len(df), bool)
    for a, b, c, d in sites:
        nucl |= df.Latitude.between(a, b) & df.Longitude.between(c, d)
    df = df[~nucl].reset_index(drop=True)

    # vérité terrain : frontière de plaques la plus proche (utilisée seulement pour l'évaluation)
    pts, noms = [], []
    for f in json.load(open("data/PB2002_boundaries.json"))["features"]:
        nom = "-".join(sorted([f["properties"]["PlateA"], f["properties"]["PlateB"]]))
        c = np.array(f["geometry"]["coordinates"])
        for i in range(len(c) - 1):
            n = max(1, int(np.hypot(*(c[i + 1] - c[i])) / 0.2))
            for t in np.linspace(0, 1, n, endpoint=False):
                pts.append(c[i] + (c[i + 1] - c[i]) * t)
                noms.append(nom)
    pts, noms = np.array(pts), np.array(noms)
    X_rad = np.radians(df[["Latitude", "Longitude"]].values)
    _, idx = BallTree(np.radians(pts[:, [1, 0]]), metric="haversine").query(X_rad, k=1)
    df["zone"] = noms[idx[:, 0]]
    plaques = [np.array(f["geometry"]["coordinates"]) for f in json.load(open("data/PB2002_boundaries.json"))["features"]]
    # les segments qui traversent la ligne de changement de date sont coupés pour ne pas barrer la carte
    def couper(c):
        morceaux, debut = [], 0
        for i in range(1, len(c)):
            if abs(c[i, 0] - c[i - 1, 0]) > 180:
                morceaux.append(c[debut:i]); debut = i
        morceaux.append(c[debut:])
        return morceaux
    plaques = [m for c in plaques for m in couper(c)]
    cotes = [np.array(f["geometry"]["coordinates"]) for f in json.load(open("data/ne_110m_coastline.geojson"))["features"]]
    cotes = [m for c in cotes for m in couper(c)]
    return df, X_rad, plaques, cotes


@st.cache_data(show_spinner=False)
def lancer(algo, p1, p2, _X_rad, n):
    """Exécute l'algorithme choisi et renvoie les étiquettes (-1 = bruit) et le temps de calcul."""
    t0 = time.time()
    if algo == "DBSCAN":
        lab = DBSCAN(eps=p1 / R_TERRE, min_samples=p2, metric="haversine", algorithm="ball_tree").fit_predict(_X_rad)
    elif algo == "HDBSCAN":
        lab = HDBSCAN(min_cluster_size=p1, min_samples=p2, metric="haversine", algorithm="ball_tree").fit_predict(_X_rad)
    else:  # K-Means sur les coordonnées 3D (x, y, z) de la sphère
        la, lo = _X_rad[:, 0], _X_rad[:, 1]
        X3 = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        lab = KMeans(p1, n_init=10, random_state=42).fit_predict(X3)
    return lab, time.time() - t0


df, X_rad, PLAQUES, COTES = charger_donnees()
PAL = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#469990",
       "#9a6324", "#800000", "#808000", "#000075", "#e6a817", "#1f78b4", "#33a02c", "#fb9a99", "#6a3d9a",
       "#b15928", "#17becf", "#bcbd22", "#8c564b", "#e377c2", "#2ca02c"]
couleur = lambda c: "#b0b0b0" if c < 0 else PAL[(c * 7 + 3) % len(PAL)]

# ------------------------------------------------------------------
# 2. Barre latérale : choix de l'algorithme et de ses paramètres
# ------------------------------------------------------------------
st.sidebar.title("Paramètres")
algo = st.sidebar.radio("Algorithme", ["HDBSCAN", "DBSCAN", "K-Means"])
if algo == "DBSCAN":
    p1 = st.sidebar.slider("eps : rayon du voisinage (km)", 25, 250, 50, 25)
    p2 = st.sidebar.slider("min_samples : voisins minimum", 3, 50, 10)
    st.sidebar.caption("Valeurs retenues dans le projet : eps = 50 km, min_samples = 10.")
elif algo == "HDBSCAN":
    p1 = st.sidebar.select_slider("min_cluster_size", [20, 30, 50, 75, 100], 50)
    p2 = p1
    st.sidebar.caption("Valeur retenue : 50. Le calcul prend environ 20 secondes.")
else:
    p1 = st.sidebar.slider("K : nombre de clusters", 5, 80, 51)
    p2 = 0
    st.sidebar.caption("Référence vue au TP3. K = 51 (comme HDBSCAN).")

st.title("Redécouvrir les frontières des plaques tectoniques")
st.write(f"**{len(df):,}**".replace(",", " ") + " séismes de magnitude ≥ 5,5 (USGS, 1965-2016). L'algorithme ne voit que "
         "la latitude et la longitude ; les lignes rouges sont les vraies frontières de plaques.")

onglet_carte, onglet_main = st.tabs(["🌍 Carte et test d'un séisme", "✋ DBSCAN à la main (exemple du cours)"])

with onglet_carte:
    with st.spinner(f"Calcul de {algo} en cours..."):
        labels, duree = lancer(algo, p1, p2, X_rad, len(df))
    m = labels != -1
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Clusters trouvés", int(len(np.unique(labels[m]))))
    k2.metric("Bruit", f"{100 * (1 - m.mean()):.1f} %")
    k3.metric("ARI (vs plaques)", f"{adjusted_rand_score(df.zone[m], labels[m]):.2f}")
    k4.metric("AMI (vs plaques)", f"{adjusted_mutual_info_score(df.zone[m], labels[m]):.2f}")
    k5.metric("Temps de calcul", f"{duree:.1f} s")

    # --- test d'un nouveau séisme ---
    st.subheader("Tester un nouveau séisme")
    LIEUX = {"Tokyo (Japon)": (35.7, 139.7), "Santiago (Chili)": (-33.45, -70.67), "Athènes (Grèce)": (37.98, 23.73),
             "Jakarta (Indonésie)": (-6.2, 106.85), "Sousse (Tunisie)": (35.83, 10.64), "Paris (France)": (48.86, 2.35),
             "Katmandou (Népal)": (27.7, 85.3), "Coordonnées libres": None}
    c1, c2, c3 = st.columns([2, 1, 1])
    lieu = c1.selectbox("Lieu", list(LIEUX))
    lat0, lon0 = LIEUX[lieu] or (36.0, 10.0)
    lat = c2.number_input("Latitude", -90.0, 90.0, float(lat0), 0.5)
    lon = c3.number_input("Longitude", -180.0, 180.0, float(lon0), 0.5)

    d = haversine_distances(np.radians([[lat, lon]]), X_rad)[0] * R_TERRE
    i = int(d.argmin())
    seuil = p1 if algo == "DBSCAN" else 50
    if algo != "K-Means" and (d[i] > seuil or labels[i] == -1):
        st.warning(f"**Bruit** : aucun cluster à moins de {seuil} km. Séisme le plus proche du catalogue : "
                   f"{d[i]:.0f} km (M {df.Magnitude[i]}, {df.Annee[i]}).")
    else:
        st.success(f"**Cluster {labels[i]}** : frontière {df.zone[i]}. Séisme le plus proche du catalogue : "
                   f"{d[i]:.0f} km (M {df.Magnitude[i]}, {df.Annee[i]}).")
    st.caption(f"Règle : le nouveau séisme prend le cluster du séisme le plus proche s'il est à moins de {seuil} km, "
               "sinon c'est du bruit. K-Means n'a pas de bruit.")

    # --- carte ---
    # Carte 100 % hors ligne : côtes et frontières lues dans data/ (pas besoin d'internet le jour de l'oral).
    def lignes(segs):
        xs, ys = [], []
        for c in segs:
            xs += list(c[:, 0]) + [None]; ys += list(c[:, 1]) + [None]
        return xs, ys
    cx, cy = lignes(COTES)
    px_, py_ = lignes(PLAQUES)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color="#9aa5ad", width=0.8),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines", line=dict(color="#d9480f", width=1),
                             hoverinfo="skip", name="frontière de plaques"))
    fig.add_trace(go.Scattergl(x=df.Longitude, y=df.Latitude, mode="markers",
                               marker=dict(size=4, color=[couleur(c) for c in labels], opacity=0.85),
                               text=[f"cluster {c}" if c >= 0 else "bruit" for c in labels],
                               hoverinfo="text", showlegend=False))
    fig.add_trace(go.Scatter(x=[lon], y=[lat], mode="markers",
                             marker=dict(size=20, symbol="star", color="gold", line=dict(color="black", width=1)),
                             name="séisme testé"))
    fig.update_xaxes(range=[-180, 180], showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(range=[-62, 85], showgrid=False, zeroline=False, visible=False, scaleanchor="x")
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="#eef3f7",
                      legend=dict(orientation="h", y=1.02, x=0))
    st.plotly_chart(fig, use_container_width=True)

with onglet_main:
    st.markdown("""
**10 points, eps = 1,5 et min_samples = 3** (le point compte dans son propre voisinage).
1. Pour chaque point, on compte les voisins à une distance ≤ eps.
2. **≥ 3 voisins → point cœur.** Moins de 3 mais voisin d'un cœur → **point frontière**. Sinon → **bruit**.
3. Les points cœurs voisins se relient et forment un cluster ; les points frontière s'y accrochent.
""")
    eps_m = st.slider("eps", 0.5, 3.0, 1.5, 0.1, key="eps_main")
    ms_m = st.slider("min_samples", 2, 6, 3, key="ms_main")
    P = {"A": (1, 1), "B": (2, 1), "C": (1, 2), "D": (2, 2), "E": (3.2, 2),
         "F": (6, 6), "G": (7, 6), "H": (6, 7), "I": (7, 7), "J": (4, 5)}
    Xm = np.array(list(P.values()), float)
    mod = DBSCAN(eps=eps_m, min_samples=ms_m).fit(Xm)
    D = np.sqrt(((Xm[:, None] - Xm[None]) ** 2).sum(-1))
    coeurs = set(mod.core_sample_indices_)
    lignes = []
    for j, nom in enumerate(P):
        vois = [n for k, n in enumerate(P) if D[j, k] <= eps_m]
        typ = "cœur" if j in coeurs else ("bruit" if mod.labels_[j] == -1 else "frontière")
        lignes.append({"Point": nom, "Coordonnées": str(P[nom]), "Voisins (≤ eps)": ", ".join(vois),
                       "Nombre": len(vois), "Type": typ,
                       "Cluster": "bruit" if mod.labels_[j] == -1 else str(mod.labels_[j])})
    a, b = st.columns([3, 2])
    a.dataframe(pd.DataFrame(lignes), hide_index=True, use_container_width=True)
    f2 = go.Figure()
    for j, nom in enumerate(P):
        typ = lignes[j]["Type"]
        f2.add_shape(type="circle", x0=Xm[j, 0] - eps_m, x1=Xm[j, 0] + eps_m, y0=Xm[j, 1] - eps_m,
                     y1=Xm[j, 1] + eps_m, line=dict(color="#cccccc", dash="dot"))
        f2.add_trace(go.Scatter(x=[Xm[j, 0]], y=[Xm[j, 1]], mode="markers+text", text=[nom], textposition="top center",
                                marker=dict(size=16 if typ == "cœur" else 12, color=couleur(int(mod.labels_[j])),
                                            symbol="circle" if typ == "cœur" else ("diamond" if typ == "frontière" else "x")),
                                showlegend=False))
    f2.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(range=[-1, 9]),
                     yaxis=dict(range=[-1, 9], scaleanchor="x"))
    b.plotly_chart(f2, use_container_width=True)
    b.caption("Rond = cœur, losange = frontière, croix = bruit. Les cercles pointillés ont le rayon eps.")
