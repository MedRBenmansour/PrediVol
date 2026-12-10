# PrédiVol – Prédire le retard d'un vol avant le départ

Projet IA du groupe 7 (Mohamed Ridha Benmansour et Mariem Gnichi) – Collège La Cité, automne 2026.

PrédiVol prédit, **avant le départ**, le retard d'un vol à l'arrivée (en minutes), avec une fourchette 10 %–90 %.
Client fictif : Air Numidia (planificateurs du centre de contrôle des opérations).

- Données : vols intérieurs américains 2023 (Kaggle, *US 2023 Civil Flights, Delays, Meteo and Aircrafts*)
- Modèle final : gradient boosting (perte absolue), MAE de **21,5 min** sur le test (naïf : 26,0 min, soit 17,5 % de mieux)
- Suivi des expériences : https://dagshub.com/gnichimariem1-cell/predivol.mlflow
- Modèle enregistré : `models:/predivol-retard-arrivee/1` (registre MLflow) et `models/predivol_modele/` (local)

## Structure du projet

```
app/main.py            API FastAPI : endpoints /health, /ready, /predict (+ interface /ui)
app/interface.py       interface web Gradio (formulaire, fourchette, risque, facteurs SHAP)
app/explication.py     valeurs de Shapley (SHAP) par famille de variables
app/donnees_interface.json  listes du formulaire (compagnies, aéroports…) et trafic habituel par aéroport
app/fond_shap.csv      vols de référence pour SHAP (tirés au hasard dans les données)
app/model_loader.py    chargement du modèle MLflow (mlflow.pyfunc.load_model)
app/utils.py           schéma d'un vol et préparation des données
models/predivol_modele modèle sérialisé avec MLflow (pyfunc)
models/classif_gros_retards  classificateur des retards ≥ 60 min (joblib) et son seuil (info.json)
test/                  tests de l'API, des prédictions et de SHAP (pytest)
notebooks/             dépendances du notebook
PrediVol.ipynb         données, modèles, optimisation (Jalons 1 et 2), sérialisation (sections 30 à 32)
requirements.txt       dépendances de l'API, versions épinglées
Dockerfile             image Docker de l'API
journal_de_projet.md   choix, versions et décisions
.env                   secrets (non versionné)
```

## Lancer l'API en local

Python **3.13** est obligatoire (même version que l'entraînement du modèle).
Vérifier avec `py -0` : la liste doit contenir `-V:3.13`. Sinon, l'installer :
`winget install -e --id Python.Python.3.13` (ou depuis python.org), puis rouvrir PowerShell.

```powershell
py -V:3.13 -m venv .venv-api
.venv-api\Scripts\activate
pip install -r requirements.txt pytest httpx
uvicorn app.main:app --port 8080
```

Ouvrir http://localhost:8080/docs pour l'API, ou http://localhost:8080/ui pour le formulaire
(la racine `/` renvoie 404, c'est normal).
L'installation (mlflow, scipy…) prend plusieurs minutes : ne pas l'interrompre.

## Tester

```powershell
python -m pytest -q test
```

32 tests :
- `test_api.py` (6) : `/health`, `/ready`, prédiction valide, prédiction sans météo, données invalides (erreur 422), temps de réponse (< 1 s) ;
- `test_predictions.py` (19) : valeur de référence, structure et plausibilité de la réponse, plusieurs vols, effet de la météo, cohérence du risque, valeurs inconnues, 1000 vols, 8 cas de données invalides (422) ;
- `test_explication.py` (7) : page /ui, pas de facteurs sans l'option, base + somme des facteurs = retard prévu, tempête de neige (la météo au départ est le 1er facteur), plus de 20 vols à expliquer (422), probabilité de gros retard plus forte par tempête, orage d'été à O'Hare signalé.

`python -m pytest -v test` affiche le détail test par test.

## Lancer avec Docker

**Démarrer Docker Desktop d'abord** et attendre « Engine running » (sinon : `failed to connect to the docker API … dockerDesktopLinuxEngine`). Vérifier avec `docker version` (section *Server* présente).

```powershell
docker build -t predivol-api:v1 .
docker run --rm -p 8080:8080 --env-file .env predivol-api:v1
```

Puis ouvrir http://localhost:8080/ui (formulaire) ou http://localhost:8080/docs (API).
Si le port 8080 est déjà utilisé : `-p 8081:8080`, puis ouvrir http://localhost:8081/ui.
Sans fichier `.env` (modèle local, cas par défaut), retirer `--env-file .env`.

## Faire une prédiction

`POST /predict` :

```json
{"vols": [{
  "date_vol": "2023-07-14", "compagnie": "Delta Air Lines Inc",
  "aeroport_depart": "ATL", "aeroport_arrivee": "LGA",
  "moment_depart": "Evening", "categorie_distance": "Short Haul >1500Mi",
  "vols_jour_avion": 4, "trafic_depart_jour": 950, "trafic_arrivee_jour": 520
}]}
```

Réponse :

```json
{"predictions": [{"retard_prevu_min": -4.4, "borne_basse_min": -20.2, "borne_haute_min": 24.5, "risque": "faible",
                  "proba_gros_retard": 0.025, "signale_gros_retard": false}],
 "modele": "models/predivol_modele", "duree_ms": 80.0}
```

`proba_gros_retard` : probabilité d'un retard de 60 min ou plus (classificateur du Jalon 3, notebook section 33).
`signale_gros_retard` : `true` si le vol fait partie des 10 % les plus à risque (probabilité ≥ 0,1415).
Capture des gros retards sur le test : 31,5 % en classant par le retard prévu, 35,0 % avec ce classificateur.

Météo : si on la donne, il faut au moins `tmin` et `tmax` (en plus de la neige, de la pluie et du vent).
Sans les températures, le modèle voit mal une tempête (exemple DEN → XNA avec 150 mm de neige : −0,4 min sans tmin/tmax, +31 min avec).

### Expliquer une prédiction (SHAP)

`POST /predict?expliquer=true` ajoute à chaque vol (20 vols au plus, environ 1 s par vol) :

```json
"facteurs": {"base_min": -5.19, "retard_prevu_min": -4.4,
             "contributions_min": {"Trafic aux aéroports": 4.88, "Compagnie": -3.81, "Saison et calendrier": 2.82, "...": 0}}
```

`base_min` est le retard moyen prévu sur 50 vols de référence ; base + somme des contributions = retard prévu.
Les 9 familles : compagnie, aéroports et distance, moment du départ, saison et calendrier, avion, effet domino,
trafic, météo au départ, météo à l'arrivée. Ce sont des facteurs du modèle, pas des causes prouvées du retard.

## Interface web (/ui)

Formulaire Gradio monté dans la même API (même port, même modèle) : menus déroulants (compagnie, aéroports,
moment, distance), calendrier, curseurs (avion, trafic, météo) et 4 exemples cliquables. Choisir les aéroports
remplit la catégorie de distance et le trafic habituel. Le résultat montre la fourchette 10–90 %, une jauge de
risque et le graphique des facteurs SHAP.

## Fichier .env

```
MODEL_URI=models/predivol_modele
# MODEL_URI=models:/predivol-retard-arrivee/1
DAGSHUB_USER=gnichimariem1-cell
DAGSHUB_TOKEN=votre_jeton
```