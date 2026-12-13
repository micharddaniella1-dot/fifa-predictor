"""
FIFA Predictor API.

Analyse un match a partir de l'historique reel envoye par l'application
(goal-predictor-pro) et renvoie les probabilites des marches utilises dans
la section "Combiner" :

- Total de buts du match (Plus de / Moins de, plusieurs lignes)
- Total pair : Oui / Non
- MT-Fin (resultat a la mi-temps / resultat final, 9 combinaisons)
- Score dans chaque mi-temps : 1>2, 1=2, 1<2
- Deux equipes vont marquer : chaque equipe marque 5+/6+/7+/8+ (Oui/Non)
- Total premiere mi-temps et total deuxieme mi-temps

Principe : on estime le nombre de buts attendu de chaque equipe a partir
de sa forme recente dans le meme mode (buts marques / encaisses, a
domicile ou a l'exterieur, avec ponderation des matchs recents), puis on
simule le match un grand nombre de fois avec une loi binomiale negative
(qui tient compte de la forte variance des scores FIFA). Les marches de
mi-temps ne sont calcules que si l'historique contient les scores a la
mi-temps ; sinon ils sont renvoyes a null avec l'explication, plutot que
d'inventer des chiffres.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="FIFA Predictor API", version="2.0.0")

NB_SIMULATIONS = 120_000
SEUILS_DEUX_EQUIPES = (5, 6, 7, 8)


# --- Structure des donnees recues de Lovable -------------------------------
class MatchHistorique(BaseModel):
    dom: str
    ext: str
    buts_dom: int = Field(ge=0)
    buts_ext: int = Field(ge=0)
    mode: str  # ex: "3x3", "4x4", "Penalty"
    # Scores a la mi-temps (optionnels pour rester compatible avec
    # l'ancien format ; indispensables pour les marches de mi-temps).
    mi_temps_dom: Optional[int] = Field(default=None, ge=0)
    mi_temps_ext: Optional[int] = Field(default=None, ge=0)


class RequeteAnalyse(BaseModel):
    match_a_analyser: Dict[str, Any]
    historique: List[MatchHistorique]


@app.get("/")
def read_root():
    return {"status": "API FIFA Predictor est en ligne !"}


# --- Utilitaires ------------------------------------------------------------
def _normaliser_mode(mode: Any) -> str:
    return str(mode or "").strip().lower().replace(" ", "")


def _nom_equipe(nom: Any) -> str:
    return str(nom or "").strip().lower()


def _poids_recence(n: int) -> np.ndarray:
    """Poids croissants : le dernier match de la liste compte le plus.

    L'historique est suppose envoye du plus ancien au plus recent.
    """
    if n == 0:
        return np.array([])
    ages = np.arange(n - 1, -1, -1, dtype=float)
    return 0.97 ** ages


def _moyenne_ponderee(valeurs: np.ndarray, poids: np.ndarray) -> float:
    if len(valeurs) == 0 or poids.sum() == 0:
        return 0.0
    return float(np.average(valeurs, weights=poids))


def _ratio_reduit(ratio: float, nb_matchs: float, prior: float = 8.0) -> float:
    """Ramene un ratio vers 1 quand l'equipe a peu de matchs connus."""
    if nb_matchs <= 0:
        return 1.0
    return (ratio * nb_matchs + prior) / (nb_matchs + prior)


def _pct(probabilite: float) -> float:
    return round(float(probabilite) * 100, 2)


def _lignes_autour(moyenne: float, nb: int = 13) -> List[float]:
    """Lignes de total (x.5) centrees sur le total attendu."""
    centre = int(round(moyenne))
    debut = max(0, centre - nb // 2)
    return [debut + i + 0.5 for i in range(nb)]


def _marches_total(totaux: np.ndarray, lignes: List[float]) -> Dict[str, Dict[str, float]]:
    return {
        f"{ligne}": {
            "plus": _pct(np.mean(totaux > ligne)),
            "moins": _pct(np.mean(totaux < ligne)),
        }
        for ligne in lignes
    }


# --- Estimation des buts attendus -------------------------------------------
def _estimer_buts_attendus(
    historique: List[MatchHistorique], equipe_dom: str, equipe_ext: str
) -> Dict[str, Any]:
    n = len(historique)
    poids = _poids_recence(n)
    buts_dom = np.array([m.buts_dom for m in historique], dtype=float)
    buts_ext = np.array([m.buts_ext for m in historique], dtype=float)

    moy_dom_ligue = _moyenne_ponderee(buts_dom, poids)
    moy_ext_ligue = _moyenne_ponderee(buts_ext, poids)
    # Evite les divisions par zero si l'historique est tres pauvre.
    moy_dom_ligue = max(moy_dom_ligue, 0.5)
    moy_ext_ligue = max(moy_ext_ligue, 0.5)

    def stats_equipe(equipe: str, a_domicile: bool):
        """Buts marques/encaisses de l'equipe dans la position demandee."""
        marques, encaisses, poids_equipe = [], [], []
        for match, p in zip(historique, poids):
            if a_domicile and _nom_equipe(match.dom) == equipe:
                marques.append(match.buts_dom)
                encaisses.append(match.buts_ext)
                poids_equipe.append(p)
            elif not a_domicile and _nom_equipe(match.ext) == equipe:
                marques.append(match.buts_ext)
                encaisses.append(match.buts_dom)
                poids_equipe.append(p)
        return (
            np.array(marques, dtype=float),
            np.array(encaisses, dtype=float),
            np.array(poids_equipe, dtype=float),
        )

    def ratios(equipe: str, a_domicile: bool):
        marques, encaisses, p = stats_equipe(equipe, a_domicile)
        nb = float(p.sum())
        if nb == 0:
            # Aucun match dans cette position : on regarde tous ses matchs.
            marques_dom, encaisses_dom, p_dom = stats_equipe(equipe, True)
            marques_ext, encaisses_ext, p_ext = stats_equipe(equipe, False)
            marques = np.concatenate([marques_dom, marques_ext])
            encaisses = np.concatenate([encaisses_dom, encaisses_ext])
            p = np.concatenate([p_dom, p_ext])
            nb = float(p.sum())
            if nb == 0:
                return 1.0, 1.0, 0
            moy_ligue = (moy_dom_ligue + moy_ext_ligue) / 2
            attaque = _moyenne_ponderee(marques, p) / moy_ligue
            defense = _moyenne_ponderee(encaisses, p) / moy_ligue
        else:
            ref_marques = moy_dom_ligue if a_domicile else moy_ext_ligue
            ref_encaisses = moy_ext_ligue if a_domicile else moy_dom_ligue
            attaque = _moyenne_ponderee(marques, p) / ref_marques
            defense = _moyenne_ponderee(encaisses, p) / ref_encaisses
        return _ratio_reduit(attaque, nb), _ratio_reduit(defense, nb), int(round(nb))

    attaque_dom, defense_dom, nb_dom = ratios(equipe_dom, True)
    attaque_ext, defense_ext, nb_ext = ratios(equipe_ext, False)

    buts_attendus_dom = moy_dom_ligue * attaque_dom * defense_ext
    buts_attendus_ext = moy_ext_ligue * attaque_ext * defense_dom
    buts_attendus_dom = float(np.clip(buts_attendus_dom, 0.1, 15.0))
    buts_attendus_ext = float(np.clip(buts_attendus_ext, 0.1, 15.0))

    # Dispersion : variance des buts par equipe dans l'historique.
    # k petit = scores tres variables (cas typique des ligues FIFA).
    tous_buts = np.concatenate([buts_dom, buts_ext])
    moyenne = float(tous_buts.mean()) if n else 3.0
    variance = float(tous_buts.var()) if n else moyenne * 2
    if variance > moyenne > 0:
        k = moyenne ** 2 / (variance - moyenne)
    else:
        k = 20.0  # proche d'une loi de Poisson
    k = float(np.clip(k, 1.5, 20.0))

    confrontations = sum(
        1
        for m in historique
        if {_nom_equipe(m.dom), _nom_equipe(m.ext)} == {equipe_dom, equipe_ext}
    )

    return {
        "buts_attendus_dom": buts_attendus_dom,
        "buts_attendus_ext": buts_attendus_ext,
        "dispersion_k": k,
        "matchs_equipe_dom": nb_dom,
        "matchs_equipe_ext": nb_ext,
        "confrontations_directes": confrontations,
        "moyenne_buts_ligue": round(moy_dom_ligue + moy_ext_ligue, 2),
    }


def _part_premiere_mi_temps(
    historique: List[MatchHistorique], equipe_dom: str, equipe_ext: str
) -> Optional[Dict[str, Any]]:
    """Part des buts marques en premiere mi-temps, si l'historique la contient."""
    valides = [
        m
        for m in historique
        if m.mi_temps_dom is not None
        and m.mi_temps_ext is not None
        and m.mi_temps_dom <= m.buts_dom
        and m.mi_temps_ext <= m.buts_ext
    ]
    if not valides:
        return None

    buts_mt = sum(m.mi_temps_dom + m.mi_temps_ext for m in valides)
    buts_total = sum(m.buts_dom + m.buts_ext for m in valides)
    # Prior prudent de 45 % tant que les donnees de mi-temps sont rares.
    part_ligue = (buts_mt + 0.45 * 200) / (buts_total + 200) if buts_total else 0.45

    def part_equipe(equipe: str) -> float:
        mt = total = 0
        for m in valides:
            if _nom_equipe(m.dom) == equipe:
                mt += m.mi_temps_dom
                total += m.buts_dom
            elif _nom_equipe(m.ext) == equipe:
                mt += m.mi_temps_ext
                total += m.buts_ext
        if total == 0:
            return part_ligue
        return float(np.clip((mt + part_ligue * 100) / (total + 100), 0.15, 0.85))

    return {
        "part_dom": part_equipe(equipe_dom),
        "part_ext": part_equipe(equipe_ext),
        "matchs_avec_mi_temps": len(valides),
    }


# --- Simulation ---------------------------------------------------------------
def _simuler(buts_dom: float, buts_ext: float, k: float, rng: np.random.Generator):
    """Buts simules par equipe (binomiale negative via melange gamma-Poisson)."""

    def buts(moyenne: float) -> np.ndarray:
        intensite = rng.gamma(shape=k, scale=moyenne / k, size=NB_SIMULATIONS)
        return rng.poisson(intensite)

    return buts(buts_dom), buts(buts_ext)


def _resultat(buts_a: np.ndarray, buts_b: np.ndarray) -> np.ndarray:
    """0 = domicile, 1 = nul, 2 = exterieur."""
    return np.where(buts_a > buts_b, 0, np.where(buts_a == buts_b, 1, 2))


# --- Route d'analyse ------------------------------------------------------------
@app.post("/analyser-fifa")
def analyser_fifa(requete: RequeteAnalyse):
    match = requete.match_a_analyser
    equipe_dom_brut = match.get("equipe_domicile") or match.get("dom")
    equipe_ext_brut = match.get("equipe_exterieur") or match.get("ext")
    mode_brut = match.get("mode")
    if not equipe_dom_brut or not equipe_ext_brut or not mode_brut:
        raise HTTPException(
            status_code=422,
            detail="match_a_analyser doit contenir equipe_domicile, "
            "equipe_exterieur et mode.",
        )

    equipe_dom = _nom_equipe(equipe_dom_brut)
    equipe_ext = _nom_equipe(equipe_ext_brut)
    mode = _normaliser_mode(mode_brut)

    # On n'analyse qu'avec l'historique du meme mode.
    historique = [m for m in requete.historique if _normaliser_mode(m.mode) == mode]
    if not historique:
        return {
            "match": f"{equipe_dom_brut} vs {equipe_ext_brut}",
            "mode": mode_brut,
            "statut": "Manque de données",
            "message": "Aucun match historique dans ce mode pour analyser "
            "cette rencontre.",
            "pronostic": None,
            "confiance": 0.0,
            "total_matchs_analyses": 0,
            "marches": None,
        }

    estimation = _estimer_buts_attendus(historique, equipe_dom, equipe_ext)
    rng = np.random.default_rng(42)
    buts_dom, buts_ext = _simuler(
        estimation["buts_attendus_dom"],
        estimation["buts_attendus_ext"],
        estimation["dispersion_k"],
        rng,
    )
    total = buts_dom + buts_ext
    total_attendu = estimation["buts_attendus_dom"] + estimation["buts_attendus_ext"]

    lignes_demandees = match.get("lignes_total")
    if isinstance(lignes_demandees, list) and lignes_demandees:
        try:
            lignes = sorted(float(l) for l in lignes_demandees)
        except (TypeError, ValueError):
            lignes = _lignes_autour(total_attendu)
    else:
        lignes = _lignes_autour(total_attendu)

    marches: Dict[str, Any] = {
        "total": _marches_total(total, lignes),
        "total_pair": {
            "oui": _pct(np.mean(total % 2 == 0)),
            "non": _pct(np.mean(total % 2 == 1)),
        },
        "deux_equipes_vont_marquer": {
            f"chaque_equipe_{seuil}_ou_plus": {
                "oui": _pct(np.mean((buts_dom >= seuil) & (buts_ext >= seuil))),
                "non": _pct(np.mean((buts_dom < seuil) | (buts_ext < seuil))),
            }
            for seuil in SEUILS_DEUX_EQUIPES
        },
        "resultat": {
            "1": _pct(np.mean(buts_dom > buts_ext)),
            "X": _pct(np.mean(buts_dom == buts_ext)),
            "2": _pct(np.mean(buts_dom < buts_ext)),
        },
    }

    # Marches de mi-temps : seulement si l'historique contient les scores
    # a la mi-temps, sinon on le dit clairement au lieu d'inventer.
    mi_temps = _part_premiere_mi_temps(historique, equipe_dom, equipe_ext)
    if mi_temps is None:
        marches["mt_fin"] = None
        marches["score_dans_chaque_mi_temps"] = None
        marches["total_premiere_mi_temps"] = None
        marches["total_deuxieme_mi_temps"] = None
        marches["mi_temps_message"] = (
            "Historique sans scores a la mi-temps : impossible de calculer "
            "MT-Fin et les totaux par mi-temps. Envoyer mi_temps_dom et "
            "mi_temps_ext pour chaque match historique."
        )
    else:
        mt_dom = rng.binomial(buts_dom, mi_temps["part_dom"])
        mt_ext = rng.binomial(buts_ext, mi_temps["part_ext"])
        deuxieme_dom = buts_dom - mt_dom
        deuxieme_ext = buts_ext - mt_ext
        total_mt = mt_dom + mt_ext
        total_deuxieme = deuxieme_dom + deuxieme_ext

        resultat_mt = _resultat(mt_dom, mt_ext)
        resultat_fin = _resultat(buts_dom, buts_ext)
        etiquettes = ["1", "X", "2"]
        marches["mt_fin"] = {
            f"{etiquettes[i]}/{etiquettes[j]}": _pct(
                np.mean((resultat_mt == i) & (resultat_fin == j))
            )
            for i in range(3)
            for j in range(3)
        }
        marches["score_dans_chaque_mi_temps"] = {
            "1>2": _pct(np.mean(total_mt > total_deuxieme)),
            "1=2": _pct(np.mean(total_mt == total_deuxieme)),
            "1<2": _pct(np.mean(total_mt < total_deuxieme)),
        }
        marches["total_premiere_mi_temps"] = _marches_total(
            total_mt, _lignes_autour(float(total_mt.mean()), nb=9)
        )
        marches["total_deuxieme_mi_temps"] = _marches_total(
            total_deuxieme, _lignes_autour(float(total_deuxieme.mean()), nb=9)
        )

    # Pronostic principal (compatibilite avec l'ancien format) : la ligne
    # de total dont le "Plus de" est le plus proche de 70 %.
    meilleur = min(
        marches["total"].items(), key=lambda item: abs(item[1]["plus"] - 70)
    )
    pronostic = f"Plus de {meilleur[0]} buts"
    confiance = meilleur[1]["plus"]

    nb_matchs = len(historique)
    statut = "OK" if nb_matchs >= 30 else "Analyse provisoire"
    message = (
        None
        if nb_matchs >= 30
        else f"Seulement {nb_matchs} matchs dans ce mode : probabilites "
        "provisoires, elles deviendront plus fiables avec l'historique."
    )

    return {
        "match": f"{equipe_dom_brut} vs {equipe_ext_brut}",
        "mode": mode_brut,
        "statut": statut,
        "message": message,
        "pronostic": pronostic,
        "confiance": confiance,
        "total_matchs_analyses": nb_matchs,
        "buts_attendus": {
            "domicile": round(estimation["buts_attendus_dom"], 2),
            "exterieur": round(estimation["buts_attendus_ext"], 2),
            "total": round(total_attendu, 2),
        },
        "base_analyse": {
            "matchs_equipe_domicile": estimation["matchs_equipe_dom"],
            "matchs_equipe_exterieur": estimation["matchs_equipe_ext"],
            "confrontations_directes": estimation["confrontations_directes"],
            "moyenne_buts_du_mode": estimation["moyenne_buts_ligue"],
            "matchs_avec_mi_temps": (
                mi_temps["matchs_avec_mi_temps"] if mi_temps else 0
            ),
        },
        "marches": marches,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
