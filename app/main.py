"""API PrédiVol : prédit le retard d'un vol à l'arrivée, avant le départ."""
import logging
import time
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.explication import expliquer as expliquer_vol
from app.interface import creer_interface
from app.model_loader import (charger_classificateur, charger_modele, infos_modele, obtenir_classificateur,
                              obtenir_modele)
from app.utils import Vol, niveau_risque, proba_gros_retard, vols_vers_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("predivol")


@asynccontextmanager
async def demarrage(app: FastAPI):
    try:
        charger_modele()
        log.info("Modèle chargé : %s", infos_modele().get("source"))
    except Exception as e:                     # l'API démarre quand même : /ready dira que le modèle manque
        log.error("Modèle non chargé : %s", e)
    try:
        if charger_classificateur() is not None:
            log.info("Classificateur des gros retards chargé")
    except Exception as e:
        log.error("Classificateur non chargé : %s", e)
    yield


app = FastAPI(title="API PrédiVol", version="1.0",
              description="Prédit, avant le départ, le retard d'un vol à l'arrivée (en minutes), avec une fourchette 10 %–90 %.",
              lifespan=demarrage)


class Requete(BaseModel):
    vols: list[Vol] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    retard_prevu_min: float
    borne_basse_min: float | None = None
    borne_haute_min: float | None = None
    risque: str
    proba_gros_retard: float | None = None     # probabilité d'un retard ≥ 60 min (classificateur)
    signale_gros_retard: bool | None = None    # True si le vol fait partie des 10 % les plus à risque
    facteurs: dict | None = None               # seulement avec ?expliquer=true


MAX_VOLS_EXPLIQUES = 20               # SHAP prend environ 1 s par vol


class Reponse(BaseModel):
    predictions: list[Prediction]
    modele: str
    duree_ms: float


@app.get("/health")
def health():
    """L'API répond (elle est en marche)."""
    return {"statut": "ok"}


@app.get("/ready")
def ready():
    """Le modèle est chargé et prêt à prédire."""
    if obtenir_modele() is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    classif, info = obtenir_classificateur()
    return {"statut": "prêt", **infos_modele(), "classificateur_gros_retards": bool(classif is not None),
            "seuil_signalement": info.get("seuil_signalement")}


@app.post("/predict", response_model=Reponse, response_model_exclude_none=True)
def predict(requete: Requete,
            expliquer: bool = Query(False, description="Ajouter les facteurs SHAP de chaque vol (20 vols au plus)")):
    """Envoie un ou plusieurs vols et reçoit le retard prévu (minutes) et sa fourchette."""
    modele = obtenir_modele()
    if modele is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    if expliquer and len(requete.vols) > MAX_VOLS_EXPLIQUES:
        raise HTTPException(status_code=422, detail=f"expliquer=true : {MAX_VOLS_EXPLIQUES} vols au plus par requête")
    debut = time.perf_counter()
    try:
        donnees = vols_vers_dataframe(requete.vols)
        sortie = modele.predict(donnees)
        facteurs = [expliquer_vol(modele, donnees.iloc[[i]]) for i in range(len(donnees))] if expliquer else None
        classif, info = obtenir_classificateur()
        probas = proba_gros_retard(modele, classif, donnees) if classif is not None else None
    except Exception as e:
        log.exception("Erreur de prédiction")
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}") from e
    predictions = []
    for i, (_, ligne) in enumerate(sortie.iterrows()):
        retard = float(ligne["retard_prevu_min"])
        haut = float(ligne["borne_haute_min"]) if "borne_haute_min" in ligne else None
        risque = niveau_risque(retard, haut)
        predictions.append(Prediction(retard_prevu_min=retard, risque=risque, borne_haute_min=haut,
                                      borne_basse_min=float(ligne["borne_basse_min"]) if "borne_basse_min" in ligne else None,
                                      proba_gros_retard=round(float(probas[i]), 3) if probas is not None else None,
                                      signale_gros_retard=bool(probas[i] >= info["seuil_signalement"]) if probas is not None else None,
                                      facteurs=facteurs[i] if facteurs else None))
    duree = (time.perf_counter() - debut) * 1000
    log.info("%d vol(s) prédit(s) en %.1f ms", len(predictions), duree)
    return Reponse(predictions=predictions, modele=infos_modele().get("source", ""), duree_ms=round(duree, 1))

# Interface web pour les planificateurs : http://localhost:8080/ui
app = gr.mount_gradio_app(app, creer_interface(), path="/ui", footer_links=[])
