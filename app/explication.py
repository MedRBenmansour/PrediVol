"""Explication des prédictions PrédiVol avec les valeurs de Shapley (SHAP), par famille de variables.

Pourquoi pas shap.TreeExplainer ? Notre gradient boosting utilise des variables catégorielles natives
(compagnie, aéroports…). TreeExplainer ne gère pas ces coupures : la somme des contributions ne donnait
pas la prédiction. On calcule donc les valeurs de Shapley exactes nous-mêmes, sur 9 familles de variables :
- chaque famille est « présente » (valeurs du vol) ou « absente » (valeurs d'un vol de référence) ;
- on essaie les 2^9 = 512 combinaisons sur 50 vols de référence tirés au hasard dans les données ;
- les 5 variables combinées (route, charge relative…) sont recalculées à chaque fois par le modèle.
Résultat : base + somme des contributions = retard prévu (exactement).
"""
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

METEO = ["tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "pres"]

GROUPES = {
    "Compagnie": ["Airline"],
    "Aéroports et distance": ["Dep_Airport", "Arr_Airport", "Distance_type"],
    "Moment du départ": ["DepTime_label"],
    "Saison et calendrier": ["mois", "jour_semaine", "jours_ferie"],
    "Avion": ["Manufacturer", "Model", "Aicraft_age"],
    "Effet domino (vols de l'avion)": ["vols_jour_avion"],
    "Trafic aux aéroports": ["trafic_dep_jour", "trafic_arr_jour"],
    "Météo au départ": [f"{m}_dep" for m in METEO],
    "Météo à l'arrivée": [f"{m}_arr" for m in METEO],
}
NOMS = list(GROUPES)
K = len(NOMS)

# toutes les combinaisons de familles (512 lignes de 0/1)
MASQUES = np.array([[(i >> k) & 1 for k in range(K)] for i in range(2 ** K)], dtype=bool)
_INDEX = {tuple(m): i for i, m in enumerate(MASQUES)}

# Vols de référence tirés au hasard dans les données (graine 42). On en garde 50 :
# 512 combinaisons x 50 vols = 25 600 prédictions, environ 1 s.
N_FOND = 50
FOND = pd.read_csv(Path(__file__).with_name("fond_shap.csv")).head(N_FOND)


def _poids(taille: int) -> float:
    return factorial(taille) * factorial(K - taille - 1) / factorial(K)


def _modele_interne(modele_pyfunc):
    """Le gradient boosting principal (retard médian) et l'ajout des variables, sortis du modèle MLflow."""
    pm = modele_pyfunc.unwrap_python_model()
    return pm.ajouter_variables, pm.modele, pm.variables_modele, pm.entree


def expliquer(modele_pyfunc, vol: pd.DataFrame) -> dict:
    """Contributions (en minutes) de chaque famille au retard prévu d'UN vol (tableau d'une ligne)."""
    ajouter, modele, variables, entree = _modele_interne(modele_pyfunc)
    fond = FOND[entree]
    x = vol[entree].iloc[0]
    n_fond = len(fond)

    grand = pd.concat([fond] * len(MASQUES), ignore_index=True)
    lignes = np.repeat(MASQUES, n_fond, axis=0)              # quelle famille vient du vol, ligne par ligne
    for k, nom in enumerate(NOMS):
        for col in GROUPES[nom]:
            if grand[col].dtype == object:
                grand.loc[lignes[:, k], col] = x[col]
            else:
                grand.loc[lignes[:, k], col] = np.nan if pd.isna(x[col]) else float(x[col])

    pred = modele.predict(ajouter(grand)[variables])
    v = pred.reshape(len(MASQUES), n_fond).mean(axis=1)     # valeur moyenne de chaque combinaison

    contributions = {}
    for k, nom in enumerate(NOMS):
        autres = [j for j in range(K) if j != k]
        phi = 0.0
        for taille in range(K):
            for s in combinations(autres, taille):
                m = np.zeros(K, dtype=bool)
                m[list(s)] = True
                sans = v[_INDEX[tuple(m)]]
                m[k] = True
                avec = v[_INDEX[tuple(m)]]
                phi += _poids(taille) * (avec - sans)
        contributions[nom] = round(float(phi), 2)

    return {
        "base_min": round(float(v[0]), 2),           # retard moyen prévu sur les vols de référence
        "retard_prevu_min": round(float(v[-1]), 2),  # = base + somme des contributions
        "contributions_min": dict(sorted(contributions.items(), key=lambda kv: -abs(kv[1]))),
    }
