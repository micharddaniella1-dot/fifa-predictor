import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def historique(n=80, avec_mi_temps=True, mode="4x4"):
    rng = random.Random(7)
    equipes = ["France", "Espagne", "Bresil", "Argentine", "Italie", "Allemagne"]
    matchs = []
    for _ in range(n):
        dom, ext = rng.sample(equipes, 2)
        # Scores eleves, typiques des ligues FIFA de Richmond.
        buts_dom = rng.randint(2, 10)
        buts_ext = rng.randint(2, 10)
        match = {
            "dom": dom,
            "ext": ext,
            "buts_dom": buts_dom,
            "buts_ext": buts_ext,
            "mode": mode,
        }
        if avec_mi_temps:
            match["mi_temps_dom"] = rng.randint(0, buts_dom)
            match["mi_temps_ext"] = rng.randint(0, buts_ext)
        matchs.append(match)
    return matchs


def analyser(hist, mode="4x4"):
    reponse = client.post(
        "/analyser-fifa",
        json={
            "match_a_analyser": {
                "equipe_domicile": "France",
                "equipe_exterieur": "Espagne",
                "mode": mode,
            },
            "historique": hist,
        },
    )
    assert reponse.status_code == 200, reponse.text
    return reponse.json()


def test_racine():
    assert client.get("/").status_code == 200


def test_ancien_bug_tous_les_matchs_au_dessus_de_4_5():
    # Cas qui faisait planter l'ancien serveur : aucun match sous 4,5 buts.
    hist = [
        {"dom": "France", "ext": "Espagne", "buts_dom": 7, "buts_ext": 6, "mode": "4x4"}
        for _ in range(40)
    ]
    resultat = analyser(hist)
    assert resultat["statut"] == "OK"
    assert resultat["marches"]["total"]


def test_tous_les_marches_avec_mi_temps():
    resultat = analyser(historique())
    marches = resultat["marches"]
    assert set(marches["total_pair"]) == {"oui", "non"}
    assert abs(marches["total_pair"]["oui"] + marches["total_pair"]["non"] - 100) < 0.1
    assert len(marches["mt_fin"]) == 9
    assert abs(sum(marches["mt_fin"].values()) - 100) < 0.5
    assert set(marches["score_dans_chaque_mi_temps"]) == {"1>2", "1=2", "1<2"}
    assert set(marches["deux_equipes_vont_marquer"]) == {
        "chaque_equipe_5_ou_plus",
        "chaque_equipe_6_ou_plus",
        "chaque_equipe_7_ou_plus",
        "chaque_equipe_8_ou_plus",
    }
    assert marches["total_premiere_mi_temps"]
    assert marches["total_deuxieme_mi_temps"]
    for lignes in (
        marches["total"],
        marches["total_premiere_mi_temps"],
        marches["total_deuxieme_mi_temps"],
    ):
        for valeurs in lignes.values():
            assert abs(valeurs["plus"] + valeurs["moins"] - 100) < 0.1


def test_sans_mi_temps_marches_mi_temps_a_null():
    resultat = analyser(historique(avec_mi_temps=False))
    marches = resultat["marches"]
    assert marches["mt_fin"] is None
    assert marches["total_premiere_mi_temps"] is None
    assert marches["total"]  # les autres marches restent calcules


def test_filtre_par_mode_et_petit_historique():
    hist = historique(n=12, mode="3x3") + historique(n=50, mode="Penalty")
    resultat = analyser(hist, mode="3x3")
    assert resultat["total_matchs_analyses"] == 12
    assert resultat["statut"] == "Analyse provisoire"


def test_aucun_match_du_mode():
    resultat = analyser(historique(n=40, mode="Penalty"), mode="3x3")
    assert resultat["statut"] == "Manque de données"
    assert resultat["marches"] is None


def test_requete_incomplete():
    reponse = client.post(
        "/analyser-fifa",
        json={"match_a_analyser": {"mode": "4x4"}, "historique": []},
    )
    assert reponse.status_code == 422
