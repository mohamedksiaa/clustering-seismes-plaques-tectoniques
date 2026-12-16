# Clustering des séismes : redécouvrir les plaques tectoniques avec DBSCAN et HDBSCAN

On donne à un algorithme de clustering **uniquement la position (latitude, longitude)** de 23 412 séismes majeurs (M ≥ 5,5, 1965-2016), sans aucune information géologique.
Est-il capable de redessiner tout seul les grandes zones sismiques de la planète, c'est-à-dire les frontières entre plaques tectoniques ?

Particularité du sujet : contrairement à la plupart des problèmes de clustering, on dispose d'une **vérité terrain indépendante** (le modèle de plaques PB2002, Bird 2003), qui permet d'évaluer objectivement les clusters trouvés.

Projet de TP Machine Learning (option 4 : clustering), ISSAT Sousse, 2026-2027.

![Clusters HDBSCAN](figures/08_carte_hdbscan.png)

## Résultats

| | DBSCAN | HDBSCAN | K-Means (référence) |
|---|---|---|---|
| Clusters | 231 | 51 | 51 (imposé) |
| Bruit | 29,5 % | 28,3 % | 0 % |
| DBCV ↑ | 0,18 | **0,52** | -0,58 |
| ARI ↑ | 0,57 | **0,59** | 0,46 |
| AMI ↑ | 0,80 | **0,82** | 0,79 |

**HDBSCAN est retenu** : il s'adapte aux densités très variables de la sismicité mondiale, là où DBSCAN (un seul `eps`) fragmente les zones peu denses et K-Means découpe le globe en cellules sans tenir compte de la forme des frontières.

| DBSCAN | K-Means |
|---|---|
| ![DBSCAN](figures/08_carte_dbscan.png) | ![K-Means](figures/08_carte_kmeans.png) |

## Démarche

1. **Données** : catalogue USGS « Significant Earthquakes 1965-2016 » (Kaggle), nettoyé (doublons, essais nucléaires retirés).
2. **Distance** : distance de haversine sur la sphère (`BallTree`), pour ne pas déformer les zones polaires ni couper la ligne de changement de date.
3. **Réglage de DBSCAN** : courbe des k-distances puis grille `eps` × `min_samples`.
4. **Évaluation** :
   - interne : DBCV (implémenté à la main dans le notebook, adapté aux clusters de densité), silhouette, Davies-Bouldin ;
   - externe : ARI, AMI, homogénéité, complétude par rapport aux frontières PB2002 ;
   - stabilité par rééchantillonnage et sensibilité aux hyperparamètres.
5. **Analyse** : effet de chaînage, répartition du bruit selon la distance aux frontières, zoom sur la Méditerranée.

| Courbe des k-distances | Métriques comparées |
|---|---|
| ![k-distance](figures/05_k_distance.png) | ![Métriques](figures/09_metriques.png) |

## Interface interactive

Une application Streamlit permet de relancer DBSCAN / HDBSCAN / K-Means en direct avec ses propres paramètres, de placer un nouveau séisme pour voir à quel cluster il serait rattaché, et de suivre un exemple de « DBSCAN à la main ».

![Démo de l'interface](assets/demo_interface.gif)

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `projet_clustering_seismes.ipynb` | Notebook complet, exécuté et commenté (livrable principal) |
| `projet_clustering_seismes.py` | Même code au format script (jupytext) |
| `app_seismes.py` | Interface de démonstration Streamlit |
| `lancer_demo.bat` | Lancement de l'interface sous Windows avec Anaconda |
| `data/earthquakes_1965_2016.csv` | Dataset brut (USGS / Kaggle) |
| `data/PB2002_boundaries.json` | Frontières de plaques PB2002 (Bird, 2003), vérité terrain |
| `data/ne_*_coastline.geojson` | Traits de côte Natural Earth (fonds de carte) |
| `data/seismes_nettoyes_avec_clusters.csv` | Dataset nettoyé avec le cluster attribué par chaque modèle |
| `resultats_metriques.csv` | Tableau final des métriques |
| `figures/` | Toutes les figures produites par le notebook |

## Exécution

```bash
pip install -r requirements.txt

# Notebook (environ 10 minutes d'exécution complète)
jupyter notebook projet_clustering_seismes.ipynb

# Interface interactive
streamlit run app_seismes.py
```

Aucune bibliothèque à compiler : `HDBSCAN` vient de scikit-learn (≥ 1.3) et DBCV est implémenté dans le notebook.

## Sources des données

- Séismes : USGS, via le dataset Kaggle « Significant Earthquakes, 1965-2016 ».
- Frontières de plaques : Bird, P. (2003), *An updated digital model of plate boundaries*, G³ (modèle PB2002).
- Traits de côte : [Natural Earth](https://www.naturalearthdata.com/) (domaine public).

## Auteurs

- Mohamed Ksiaa ([@mohamedksiaa](https://github.com/mohamedksiaa)), LSI, ISSAT Sousse
- Ranim ([@ranim-design](https://github.com/ranim-design))
- Zouhour ([@zouhourdaghrour](https://github.com/zouhourdaghrour))
