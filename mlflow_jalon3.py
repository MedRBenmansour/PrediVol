"""Envoie les expériences du Jalon 3 dans MLflow (DagsHub) et enregistre le classificateur dans le registre.

Les calculs ont été faits le 9 décembre 2026 (notebook, sections 33 et 34) : ce script enregistre leurs
paramètres et leurs résultats, et envoie le classificateur retenu (models/classif_gros_retards).

Lancement, depuis le dossier du projet (environnement avec requirements.txt) :
    python mlflow_jalon3.py
Le jeton DagsHub est demandé au lancement ; il n'est écrit nulle part.
"""
import json
import os
from getpass import getpass
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

DAGSHUB_UTILISATEUR = "gnichimariem1-cell"
DAGSHUB_DEPOT = "predivol"
NOM_EXPERIENCE = "predivol-jalon3"
NOM_MODELE_REGISTRE = "predivol-gros-retards"
SOURCE = "calculs du 9 déc. 2026, notebook sections 33-34"

os.environ["MLFLOW_TRACKING_USERNAME"] = input(f"Utilisateur DagsHub [{DAGSHUB_UTILISATEUR}] : ").strip() or DAGSHUB_UTILISATEUR
os.environ["MLFLOW_TRACKING_PASSWORD"] = getpass("Collez votre jeton DagsHub puis Entrée : ")
mlflow.set_tracking_uri(f"https://dagshub.com/{DAGSHUB_UTILISATEUR}/{DAGSHUB_DEPOT}.mlflow")
mlflow.set_experiment(NOM_EXPERIENCE)

# ---------- 1. Classificateur des gros retards : les essais (capture en validation) ----------
REGL_JALON2 = dict(learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=200, l2_regularization=0.05, max_features=0.6)
REGL_FINS = dict(learning_rate=0.03, max_leaf_nodes=255, min_samples_leaf=100, l2_regularization=0.1, max_features=0.5)
essais = [
    # nom, vols d'entraînement, seuil de la cible, réglages, arbres, capture validation, AUC, temps (s)
    ("classif-essai1-837k", 836_906, 60, dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=0.05), 659, 33.40, 0.7382, 67),
    ("classif-essai2-837k", 836_906, 60, REGL_JALON2, 418, 33.82, 0.7417, 57),
    ("classif-essai3-837k-balanced", 836_906, 60, dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=0.05, class_weight="balanced"), 307, 33.23, 0.7362, 43),
    ("classif-1.6M", 1_600_000, 60, REGL_JALON2, 693, 34.88, 0.7514, 160),
    ("classif-2.3M", 2_300_000, 60, REGL_JALON2, 895, 35.11, 0.7531, 303),
    ("classif-1.6M-seuil45", 1_600_000, 45, REGL_JALON2, 762, 35.10, 0.7520, 162),
    ("classif-1.6M-reglages-fins", 1_600_000, 60, REGL_FINS, 634, 35.37, 0.7528, 213),
    ("classif-2.3M-reglages-fins-seuil45", 2_300_000, 45, REGL_FINS, 1000, 35.46, 0.7552, 438),
]
for nom, n, seuil, regl, arbres, cap, auc, temps in essais:
    with mlflow.start_run(run_name=nom):
        mlflow.set_tags({"projet": "PrédiVol", "etape": "jalon 3 – gros retards", "source": SOURCE})
        mlflow.log_params({"modele": "HistGradientBoostingClassifier", "vols_entrainement": n,
                           "seuil_cible_min": seuil, **regl})
        mlflow.log_metrics({"capture_gros_retards_validation_pct": cap, "auc_validation": auc,
                            "arbres": arbres, "temps_entrainement_s": temps})
print(f"{len(essais)} essais du classificateur envoyés")

# ---------- 2. Le classificateur retenu (seuil 60 min, 2,3 M vols, réglages fins) ----------
dossier = Path("models/classif_gros_retards")
info = json.loads((dossier / "info.json").read_text(encoding="utf-8"))
classif = joblib.load(dossier / "classificateur.joblib")
with mlflow.start_run(run_name="classif-retenu-2.3M-seuil60") as run:
    mlflow.set_tags({"projet": "PrédiVol", "etape": "jalon 3 – gros retards", "retenu": "oui", "source": SOURCE})
    mlflow.log_params({"modele": "HistGradientBoostingClassifier", "vols_entrainement": info["vols_entrainement"],
                       "seuil_cible_min": 60, **info["reglages"], "seuil_signalement": info["seuil_signalement"]})
    mlflow.log_metrics({"capture_gros_retards_validation_pct": 35.61, "auc_validation": 0.7552, "arbres": 986,
                        "capture_gros_retards_test_pct": 35.02, "capture_regression_test_pct": 31.53})
    mlflow.log_artifact(str(dossier / "info.json"))
    if Path("capture_test.csv").exists():
        mlflow.log_artifact("capture_test.csv")
    try:
        mlflow.sklearn.log_model(classif, name="classificateur", registered_model_name=NOM_MODELE_REGISTRE)
        print(f"Classificateur enregistré dans le registre : {NOM_MODELE_REGISTRE}")
    except Exception as e:   # serveur MLflow plus ancien : on envoie au moins le fichier
        print("Registre indisponible, envoi du fichier seulement :", e)
        mlflow.log_artifact(str(dossier / "classificateur.joblib"))

# ---------- 3. Comparaison des méthodes de classement ----------
for nom, val, test in [("classement-regression-mediane", 31.25, 31.53), ("classement-borne-q90", 34.04, 33.28),
                       ("classement-combinaison-2classif-q90", 36.05, 35.21)]:
    with mlflow.start_run(run_name=nom):
        mlflow.set_tags({"projet": "PrédiVol", "etape": "jalon 3 – gros retards", "source": SOURCE})
        mlflow.log_metrics({"capture_gros_retards_validation_pct": val, "capture_gros_retards_test_pct": test})

# ---------- 4. Test de transférabilité sud → nord ----------
for nom, n_tr, mae_nord, mae_hiver, mae_neige, mae_sud in [
        ("transfert-modele-SUD", 600_000, 23.05, 25.50, 31.19, 21.34),
        ("transfert-modele-NORD-reference", 600_000, 21.26, 22.18, 27.44, 22.53),
        ("transfert-naif-route-nord", None, 25.78, 26.94, 29.29, None)]:
    with mlflow.start_run(run_name=nom):
        mlflow.set_tags({"projet": "PrédiVol", "etape": "jalon 3 – transférabilité", "source": SOURCE})
        mlflow.log_params({"aeroports": "26 nord / 26 sud (section 11)", "vols_test_nord": 200_000,
                           **({"vols_entrainement": n_tr} if n_tr else {})})
        metriques = {"MAE_nord_min": mae_nord, "MAE_nord_hiver_min": mae_hiver, "MAE_nord_neige_min": mae_neige}
        if mae_sud is not None:
            metriques["MAE_sud_min"] = mae_sud
        mlflow.log_metrics(metriques)
        if Path("transferabilite_sud_nord.csv").exists():
            mlflow.log_artifact("transferabilite_sud_nord.csv")

print("Terminé. Voir :", f"https://dagshub.com/{DAGSHUB_UTILISATEUR}/{DAGSHUB_DEPOT}.mlflow", "→ expérience", NOM_EXPERIENCE)
