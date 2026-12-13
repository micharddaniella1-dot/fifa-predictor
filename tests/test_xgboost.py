"""Tests v3 : XGBoost, entrainement quotidien, score exact.

L'historique synthetique contient un motif apprenable : chaque equipe a
une force d'attaque et une faiblesse defensive stables, donc la forme
recente predit vraiment les buts du match suivant.
"""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import main
from main import app

client = TestClient(app)

EQUIPES = ["France", "Espagne", "Bresil", "Argentine",
           "Italie", "Allemagne", "Portugal", "Pays-Bas"]
# Force d'attaque / faiblesse defensive stables par equipe.
ATTAQUE = {e: 2.5 + i * 0.9 for i, e in enumerate(EQUIPES)}
DEFENSE = {e: 1.35 - i * 0.09 for i, e in enumerate(EQUIPES)}


@pytest.fixture(autouse=True)
def cache_vide():
    main._CACHE_MODELES.clear()
    main._RAPPORTS_ENTRAINEMENT.clear()
    main._DERNIER_ENTRAINEMENT = None
    yield


def historique_apprenable(n=320, avec_mi_temps=True, mode="4x4", graine=11):
    rng = random.Random(graine)
    matchs = []
    for _ in range(n):
        dom, ext = rng.sample(EQUIPES, 2)
        mu_dom = ATTAQUE[dom] * DEFENSE[ext]
        mu_ext = ATTAQUE[ext] * DEFENSE[dom] * 0.9
        buts_dom = max(0, round(rng.gauss(mu_dom, 1.7)))
        buts_ext = max(0, round(rng.gauss(mu_ext, 1.7)))
        match = {
            "dom": dom,
            "ext": ext,
            "buts_dom": buts_dom,
            "buts_ext": buts_ext,
            "mode": mode,
        }
        if avec_mi_temps:
            match["mi_temps_dom"] = sum(
                1 for _ in range(buts_dom) if rng.random() < 0.45
            )
            match["mi_temps_ext"] = sum(
                1 for _ in range(buts_ext) if rng.random() < 0.45
            )
        matchs.append(match)
    return matchs


def analyser(hist, mode="4x4", dom="Pays-Bas", ext="France"):
    reponse = client.post(
        "/analyser-fifa",
        json={
            "match_a_analyser": {
                "equipe_domicile": dom,
                "equipe_exterieur": ext,
                "mode": mode,
            },
            "historique": hist,
        },
    )
    assert reponse.status_code == 200, reponse.text
    return reponse.json()


def test_petit_historique_reste_statistique():
    resultat = analyser(historique_apprenable(n=40))
    assert resultat["modele"]["type"] == "statistique"
    assert resultat["modele"]["poids_xgboost"] == 0


def test_entrainer_et_modele():
    hist = historique_apprenable(n=320) + historique_apprenable(
        n=30, mode="3x3", graine=3
    )
    reponse = client.post("/entrainer", json={"historique": hist})
    assert reponse.status_code == 200, reponse.text
    rapport = reponse.json()
    assert rapport["statut"] == "termine"
    assert rapport["source"] == "historique_envoye"
    assert rapport["modes"]["4x4"]["matchs"] == 320
    assert rapport["modes"]["4x4"]["poids_xgboost"] > 0
    assert rapport["modes"]["4x4"]["validation"] is not None
    assert "buts_dom" in rapport["modes"]["4x4"]["modeles_entraines"]
    # Mode avec trop peu de matchs : pas d'XGBoost, explique dans le rapport.
    assert rapport["modes"]["3x3"]["statut"] == "donnees_insuffisantes"
    assert rapport["modes"]["3x3"]["poids_xgboost"] == 0

    etat = client.get("/modele")
    assert etat.status_code == 200
    etat = etat.json()
    assert etat["version_api"] == "3.0.0"
    assert etat["dernier_entrainement"] is not None
    assert etat["modes"]["4x4"]["matchs"] == 320


def test_analyse_melange_xgboost():
    resultat = analyser(historique_apprenable(n=320))
    modele = resultat["modele"]
    assert modele["type"] == "xgboost+statistique"
    assert 0 < modele["poids_xgboost"] <= 0.65
    assert modele["matchs_entrainement"] == 320
    assert modele["validation"]["amelioration_relative"] is not None
    # L'equipe forte (Pays-Bas) doit etre favorite face a la faible (France).
    assert resultat["buts_attendus"]["domicile"] > resultat["buts_attendus"]["exterieur"]
    assert resultat["marches"]["resultat"]["1"] > resultat["marches"]["resultat"]["2"]
    # Coherence des marches melanges.
    assert abs(sum(resultat["marches"]["resultat"].values()) - 100) < 0.5
    assert abs(sum(resultat["marches"]["mt_fin"].values()) - 100) < 0.5


def test_score_exact():
    resultat = analyser(historique_apprenable(n=320))
    scores = resultat["marches"]["score_exact"]
    assert len(scores) == 12
    probabilites = [s["probabilite"] for s in scores]
    assert probabilites == sorted(probabilites, reverse=True)
    assert all(p > 0 for p in probabilites)
    assert sum(probabilites) < 100
    assert all("-" in s["score"] for s in scores)

    scores_mt = resultat["marches"]["score_exact_mi_temps"]
    assert len(scores_mt) == 8
    probas_mt = [s["probabilite"] for s in scores_mt]
    assert probas_mt == sorted(probas_mt, reverse=True)
    assert sum(probas_mt) < 100


def test_sans_mi_temps_score_exact_mi_temps_null():
    resultat = analyser(historique_apprenable(n=320, avec_mi_temps=False))
    assert resultat["marches"]["score_exact"]
    assert resultat["marches"]["score_exact_mi_temps"] is None
    assert resultat["marches"]["mt_fin"] is None


def test_cibles_une_seule_classe_ne_plantent_pas():
    # Total toujours pair (12), chaque equipe toujours >= 5 buts :
    # les classifieurs concernes sont ignores, pas de plantage.
    hist = []
    rng = random.Random(5)
    for _ in range(200):
        dom, ext = rng.sample(EQUIPES, 2)
        buts_dom = rng.choice([5, 6, 7])
        hist.append(
            {
                "dom": dom,
                "ext": ext,
                "buts_dom": buts_dom,
                "buts_ext": 12 - buts_dom,
                "mode": "4x4",
                "mi_temps_dom": 2,
                "mi_temps_ext": 2,
            }
        )
    reponse = client.post("/entrainer", json={"historique": hist})
    assert reponse.status_code == 200, reponse.text
    rapport = reponse.json()["modes"]["4x4"]
    assert "total_pair" not in rapport["modeles_entraines"]
    resultat = analyser(hist)
    # Le classifieur a une seule classe est ignore : le marche vient de la
    # simulation (parite proche de 50 %), sans plantage ni fausse certitude.
    pair = resultat["marches"]["total_pair"]
    assert abs(pair["oui"] + pair["non"] - 100) < 0.1
    assert resultat["marches"]["score_exact"]


def test_entrainer_sans_donnees_ni_supabase(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_KEY", raising=False)
    reponse = client.post("/entrainer", json={})
    assert reponse.status_code == 200
    assert reponse.json()["statut"] == "en_attente_configuration"


def test_token_entrainement(monkeypatch):
    monkeypatch.setenv("TRAINING_TOKEN", "secret-de-test")
    hist = historique_apprenable(n=100)
    refuse = client.post("/entrainer", json={"historique": hist})
    assert refuse.status_code == 401
    accepte = client.post(
        "/entrainer",
        json={"historique": hist},
        headers={"X-Training-Token": "secret-de-test"},
    )
    assert accepte.status_code == 200, accepte.text
