"""Interface web PrédiVol (Gradio), montée dans l'API sur /ui.

Le formulaire utilise exactement le même modèle et la même préparation des données que POST /predict.
"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
import plotly.graph_objects as go

from app.explication import expliquer
from app.model_loader import obtenir_classificateur, obtenir_modele
from app.utils import Meteo, Vol, niveau_risque, proba_gros_retard, vols_vers_dataframe

INFO = json.loads(Path(__file__).with_name("donnees_interface.json").read_text(encoding="utf-8"))

MOMENTS = [("Matin", "Morning"), ("Après-midi", "Afternoon"), ("Soir", "Evening"), ("Nuit", "Night")]
DISTANCES = [("Court-courrier (Short Haul)", "Short Haul >1500Mi"),
             ("Moyen-courrier (Medium Haul)", "Medium Haul <3000Mi"),
             ("Long-courrier (Long Haul)", "Long Haul <6000Mi")]
TOUS_MODELES = sorted({m for modeles in INFO["constructeurs"].values() for m in modeles})
COULEURS = {"faible": "#2E7D32", "modéré": "#EF6C00", "élevé": "#C62828"}


# ---------- graphiques ----------

def graphique_fourchette(retard, bas, haut):
    fig = go.Figure()
    fig.add_trace(go.Bar(y=["Retard"], x=[haut - bas], base=[bas], orientation="h", marker_color="#90CAF9",
                         name="Fourchette 10 %–90 %", hovertemplate="de %{base:.0f} à %{x:.0f} min<extra></extra>"))
    fig.add_trace(go.Scatter(y=["Retard"], x=[retard], mode="markers+text", marker=dict(size=16, color="#0D47A1"),
                             text=[f"{retard:+.0f} min"], textposition="top center", name="Retard prévu"))
    for x, txt, pos in [(0, "à l'heure", "top left"), (15, "15 min", "top right"), (60, "gros retard", "top")]:
        fig.add_vline(x=x, line_dash="dot", line_color="#757575", annotation_text=txt, annotation_position=pos)
    fig.update_layout(title="Retard prévu et fourchette probable (minutes)", height=230, showlegend=False,
                      margin=dict(l=20, r=20, t=70, b=30), xaxis=dict(range=[min(-40, bas - 5), max(90, haut + 10)]))
    return fig


def graphique_jauge(proba, seuil):
    """Probabilité d'un retard de 60 min ou plus ; le trait noir = seuil des 10 % de vols les plus à risque."""
    pct, s = proba * 100, seuil * 100
    signale = proba >= seuil
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(pct), number={"suffix": " %"},
        title={"text": "Probabilité d'un gros retard (≥ 60 min)<br><sub>" +
                       ("vol signalé : parmi les 10 % les plus à risque" if signale else "vol non signalé") + "</sub>"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#C62828" if signale else "#2E7D32"},
               "steps": [{"range": [0, s], "color": "#E8F5E9"}, {"range": [s, 100], "color": "#FFEBEE"}],
               "threshold": {"line": {"color": "black", "width": 3}, "value": s}}))
    fig.update_layout(height=260, margin=dict(l=30, r=30, t=80, b=10))
    return fig


def graphique_facteurs(expl):
    contrib = list(expl["contributions_min"].items())                 # déjà triées : la plus forte en premier
    cumul = np.cumsum([expl["base_min"]] + [v for _, v in contrib])
    bas, haut = min(0, cumul.min()), max(0, cumul.max())
    marge = (haut - bas) * 0.15 + 2
    fig = go.Figure(go.Waterfall(
        orientation="h",
        y=["Retard moyen de référence"] + [n for n, _ in contrib] + ["Retard prévu"],
        x=[expl["base_min"]] + [v for _, v in contrib] + [0],
        measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
        text=[f"{expl['base_min']:+.1f}"] + [f"{v:+.1f}" for _, v in contrib] + [f"{expl['retard_prevu_min']:+.1f}"],
        textposition="outside",
        increasing={"marker": {"color": "#C62828"}}, decreasing={"marker": {"color": "#2E7D32"}},
        totals={"marker": {"color": "#0D47A1"}}))
    fig.update_layout(title="Facteurs qui expliquent la prédiction (SHAP, en minutes)", height=460,
                      margin=dict(l=20, r=40, t=50, b=30), yaxis=dict(autorange="reversed"),
                      xaxis=dict(range=[bas - marge, haut + marge]))
    return fig


# ---------- prédiction ----------

def _meteo(connue, tmin, tmax, prcp, snow, wspd):
    """Le modèle a besoin des températures min. et max. (sans elles, il voit mal la neige) ; la moyenne est leur milieu."""
    if not connue:
        return None
    tmin, tmax = min(tmin, tmax), max(tmin, tmax)
    return Meteo(tmin=tmin, tmax=tmax, tavg=round((tmin + tmax) / 2, 1), prcp=prcp, snow=snow, wspd=wspd)


def predire(date_vol, compagnie, depart, arrivee, moment, distance, constructeur, modele_avion, age, vols_avion,
            trafic_dep, trafic_arr, meteo_dep_connue, tmin_d, tmax_d, prcp_d, snow_d, wspd_d,
            meteo_arr_connue, tmin_a, tmax_a, prcp_a, snow_a, wspd_a):
    modele = obtenir_modele()
    if modele is None:
        raise gr.Error("Le modèle n'est pas chargé (voir /ready).")
    try:
        vol = Vol(date_vol=str(date_vol)[:10], compagnie=compagnie, aeroport_depart=depart, aeroport_arrivee=arrivee,
                  moment_depart=moment, categorie_distance=distance, constructeur=constructeur or None,
                  modele_avion=modele_avion or None, age_avion=age, vols_jour_avion=vols_avion,
                  trafic_depart_jour=trafic_dep, trafic_arrivee_jour=trafic_arr,
                  meteo_depart=_meteo(meteo_dep_connue, tmin_d, tmax_d, prcp_d, snow_d, wspd_d),
                  meteo_arrivee=_meteo(meteo_arr_connue, tmin_a, tmax_a, prcp_a, snow_a, wspd_a))
    except Exception as e:
        raise gr.Error(f"Données invalides : {e}")

    donnees = vols_vers_dataframe([vol])
    sortie = modele.predict(donnees).iloc[0]
    retard, bas, haut = float(sortie["retard_prevu_min"]), float(sortie["borne_basse_min"]), float(sortie["borne_haute_min"])
    risque = niveau_risque(retard, haut)
    expl = expliquer(modele, donnees)
    classif, info = obtenir_classificateur()
    proba = float(proba_gros_retard(modele, classif, donnees)[0]) if classif is not None else None

    sens = "de retard" if retard >= 0 else "d'avance"
    resume = (f"## Retard prévu : {retard:+.0f} min ({abs(retard):.0f} min {sens})\n"
              f"Fourchette probable : de **{bas:+.0f}** à **{haut:+.0f} min** · "
              f"Risque de retard (≥ 15 min) : <span style='color:{COULEURS[risque]};font-weight:bold'>{risque}</span>"
              + (f" · Probabilité d'un retard de 60 min ou plus : **{proba * 100:.0f} %**" if proba is not None else ""))
    note = ("Les barres montrent ce qui pèse dans la prédiction du modèle, par rapport à un vol moyen "
            f"({expl['base_min']:+.1f} min). Ce ne sont pas des causes prouvées du retard."
            + ("" if meteo_dep_connue and meteo_arr_connue else
               " Quand la météo n'est pas renseignée, sa barre compare « météo inconnue » à une météo moyenne."))
    jauge = graphique_jauge(proba, info["seuil_signalement"]) if proba is not None else None
    return resume, graphique_fourchette(retard, bas, haut), jauge, graphique_facteurs(expl), note


# ---------- aides du formulaire ----------

def maj_route(depart, arrivee):
    """Quand on choisit les aéroports : catégorie de distance la plus fréquente et trafic habituel."""
    distance = INFO["distance_route"].get(f"{depart}|{arrivee}")
    return (gr.update(value=distance) if distance else gr.update(),
            gr.update(value=INFO["trafic_depart"].get(depart, 300)),
            gr.update(value=INFO["trafic_arrivee"].get(arrivee, 300)))


def maj_modeles(constructeur):
    choix = INFO["constructeurs"].get(constructeur, [])
    return gr.update(choices=choix, value=choix[0] if choix else None)


EXEMPLES = [
    # date, compagnie, départ, arrivée, moment, distance, constructeur, modèle, âge, vols avion, trafic dép., trafic arr.,
    # météo départ connue, tmin, tmax, prcp, snow, wspd, météo arrivée connue, tmin, tmax, prcp, snow, wspd
    ["2023-05-01", "Frontier Airlines Inc.", "DEN", "XNA", "Night", "Short Haul >1500Mi", "AIRBUS", "A320", 5, 6, 805, 34,
     True, 3.9, 23.3, 1.3, 0, 19.1, True, 18.3, 28.9, 0, 0, 14.8],
    ["2023-05-01", "Frontier Airlines Inc.", "DEN", "XNA", "Night", "Short Haul >1500Mi", "AIRBUS", "A320", 5, 6, 805, 34,
     True, -12, -4, 25, 150, 45, True, 18.3, 28.9, 0, 0, 14.8],
    ["2023-07-14", "Delta Air Lines Inc", "ATL", "LGA", "Evening", "Short Haul >1500Mi", "BOEING", "737 NG", 12, 4, 950, 520,
     False, 10, 20, 0, 0, 10, False, 10, 20, 0, 0, 10],
    ["2023-12-22", "American Airlines Inc.", "ORD", "MIA", "Afternoon", "Medium Haul <3000Mi", "AIRBUS", "A321", 8, 3, 1000, 450,
     True, -9, -2, 8, 60, 30, True, 20, 27, 0, 0, 15],
    ["2023-07-14", "American Airlines Inc.", "ORD", "LGA", "Evening", "Short Haul >1500Mi", "BOEING", "737 NG", 15, 5, 1000, 600,
     True, 22, 33, 40, 0, 35, True, 22, 31, 5, 0, 15],
]
NOMS_EXEMPLES = ["Beau temps, DEN → XNA de nuit", "Tempête de neige, DEN → XNA de nuit",
                 "Delta ATL → LGA, soir de juillet (sans météo)", "Chicago → Miami avant Noël, neige au départ",
                 "Orage d'été le soir, Chicago → New York"]


def _bloc_meteo(titre, ouvert, connue_par_defaut=True):
    with gr.Accordion(titre, open=ouvert):
        connue = gr.Checkbox(value=connue_par_defaut, label="Météo connue (prévision du jour)")
        with gr.Row():
            tmin = gr.Slider(-35, 40, value=10, step=0.5, label="Température minimale (°C)")
            tmax = gr.Slider(-30, 45, value=20, step=0.5, label="Température maximale (°C)")
        with gr.Row():
            prcp = gr.Slider(0, 100, value=0, step=0.5, label="Précipitations (mm)")
            snow = gr.Slider(0, 300, value=0, step=5, label="Neige (mm)")
            wspd = gr.Slider(0, 80, value=10, step=1, label="Vent (km/h)")
    return [connue, tmin, tmax, prcp, snow, wspd]


def creer_interface() -> gr.Blocks:
    with gr.Blocks(title="PrédiVol", analytics_enabled=False) as demo:
        gr.Markdown("# PrédiVol : retard prévu d'un vol avant le départ\n"
                    "Remplissez le vol (ou cliquez sur un exemple en bas), puis **Prédire le retard**. "
                    "Seules des informations connues avant le départ sont utilisées.")
        with gr.Row():
            with gr.Column(scale=5):
                with gr.Group():
                    date_vol = gr.DateTime(value="2023-07-14", include_time=False, type="string", label="Date du vol")
                    compagnie = gr.Dropdown(INFO["compagnies"], value="Delta Air Lines Inc", label="Compagnie", filterable=True)
                    with gr.Row():
                        depart = gr.Dropdown(INFO["aeroports"], value="ATL", label="Aéroport de départ", filterable=True)
                        arrivee = gr.Dropdown(INFO["aeroports"], value="LGA", label="Aéroport d'arrivée", filterable=True)
                    with gr.Row():
                        moment = gr.Dropdown(MOMENTS, value="Evening", label="Moment du départ")
                        distance = gr.Dropdown(DISTANCES, value="Short Haul >1500Mi", label="Catégorie de distance")
                with gr.Accordion("Avion et trafic", open=False):
                    with gr.Row():
                        constructeur = gr.Dropdown(list(INFO["constructeurs"]), value="BOEING", label="Constructeur")
                        modele_avion = gr.Dropdown(TOUS_MODELES, value="737 NG", label="Modèle", allow_custom_value=True)
                    with gr.Row():
                        age = gr.Slider(0, 60, value=12, step=1, label="Âge de l'avion (années)")
                        vols_avion = gr.Slider(1, 13, value=4, step=1, label="Vols de cet avion ce jour-là")
                    with gr.Row():
                        trafic_dep = gr.Slider(0, 1100, value=950, step=10, label="Vols prévus à l'aéroport de départ")
                        trafic_arr = gr.Slider(0, 1100, value=520, step=10, label="Vols prévus à l'aéroport d'arrivée")
                meteo_dep = _bloc_meteo("Météo au départ", True)
                meteo_arr = _bloc_meteo("Météo à l'arrivée (cochez « connue » pour l'utiliser)", False, connue_par_defaut=False)
                bouton = gr.Button("Prédire le retard", variant="primary")

            with gr.Column(scale=6):
                resume = gr.Markdown("Le résultat s'affichera ici.")
                with gr.Row():
                    fig_fourchette = gr.Plot(label="Fourchette")
                with gr.Row():
                    fig_jauge = gr.Plot(label="Gros retard")
                fig_facteurs = gr.Plot(label="Facteurs (SHAP)")
                note = gr.Markdown()

        entrees = [date_vol, compagnie, depart, arrivee, moment, distance, constructeur, modele_avion, age, vols_avion,
                   trafic_dep, trafic_arr, *meteo_dep, *meteo_arr]
        sorties = [resume, fig_fourchette, fig_jauge, fig_facteurs, note]

        gr.Examples(EXEMPLES, inputs=entrees, example_labels=NOMS_EXEMPLES, label="Exemples (cliquez pour remplir)")

        depart.input(maj_route, [depart, arrivee], [distance, trafic_dep, trafic_arr])
        arrivee.input(maj_route, [depart, arrivee], [distance, trafic_dep, trafic_arr])
        constructeur.input(maj_modeles, constructeur, modele_avion)
        bouton.click(predire, entrees, sorties, api_name="predire")
    return demo
