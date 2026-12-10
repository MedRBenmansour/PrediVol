"""Tests de l'explication SHAP (?expliquer=true) et de l'interface web /ui."""
import pytest
from fastapi.testclient import TestClient

from app.main import app

VOL = {
    "date_vol": "2023-05-01", "compagnie": "Frontier Airlines Inc.", "aeroport_depart": "DEN", "aeroport_arrivee": "XNA",
    "moment_depart": "Night", "categorie_distance": "Short Haul >1500Mi", "constructeur": "AIRBUS", "modele_avion": "A320",
    "age_avion": 5, "vols_jour_avion": 6, "trafic_depart_jour": 805, "trafic_arrivee_jour": 34,
}
TEMPETE = {"tmin": -12, "tmax": -4, "tavg": -8, "prcp": 25, "snow": 150, "wspd": 45}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def expliquer(client, vol):
    r = client.post("/predict?expliquer=true", json={"vols": [vol]})
    assert r.status_code == 200, r.text
    return r.json()["predictions"][0]


def test_interface_ui(client):
    """La page du formulaire répond."""
    assert client.get("/ui/").status_code == 200


def test_sans_option_pas_de_facteurs(client):
    p = client.post("/predict", json={"vols": [VOL]}).json()["predictions"][0]
    assert "facteurs" not in p


def test_somme_des_contributions(client):
    """Propriété de SHAP : base + somme des contributions = retard prévu."""
    p = expliquer(client, VOL)
    f = p["facteurs"]
    assert len(f["contributions_min"]) == 9
    total = f["base_min"] + sum(f["contributions_min"].values())
    assert total == pytest.approx(f["retard_prevu_min"], abs=0.1)
    assert f["retard_prevu_min"] == pytest.approx(p["retard_prevu_min"], abs=0.1)


def test_tempete_meteo_premier_facteur(client):
    """Avec une tempête de neige au départ, la météo au départ doit être le facteur qui ajoute le plus de retard."""
    f = expliquer(client, {**VOL, "meteo_depart": TEMPETE})["facteurs"]["contributions_min"]
    assert max(f, key=f.get) == "Météo au départ"
    assert f["Météo au départ"] > 10


def test_trop_de_vols_a_expliquer(client):
    r = client.post("/predict?expliquer=true", json={"vols": [VOL] * 21})
    assert r.status_code == 422


def test_tempete_augmente_la_proba_de_gros_retard(client):
    """Le classificateur doit juger une tempête de neige plus risquée qu'un beau temps."""
    beau = {"tmin": 4, "tmax": 23, "tavg": 13.5, "prcp": 1.3, "snow": 0, "wspd": 19}
    r = client.post("/predict", json={"vols": [{**VOL, "meteo_depart": beau}, {**VOL, "meteo_depart": TEMPETE}]})
    p_beau, p_tempete = (x["proba_gros_retard"] for x in r.json()["predictions"])
    assert p_tempete > p_beau


def test_orage_d_ete_signale(client):
    """Orage d'été un soir à Chicago O'Hare (jour chargé) : vol parmi les 10 % les plus à risque."""
    vol = {**VOL, "date_vol": "2023-07-14", "compagnie": "American Airlines Inc.", "aeroport_depart": "ORD",
           "aeroport_arrivee": "LGA", "moment_depart": "Evening", "trafic_depart_jour": 1000, "trafic_arrivee_jour": 600,
           "meteo_depart": {"tmin": 22, "tmax": 33, "tavg": 27, "prcp": 40, "snow": 0, "wspd": 35}}
    p = client.post("/predict", json={"vols": [vol]}).json()["predictions"][0]
    assert p["signale_gros_retard"] is True
    assert p["proba_gros_retard"] > 0.5
