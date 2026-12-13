"""
Modele XGBoost du serveur FIFA Predictor (v3).

Principe
--------
Pour chaque mode (3x3, 4x4, Penalty), on entraine des modeles XGBoost sur
l'historique des matchs termines. Les variables d'entree d'un match sont
calculees UNIQUEMENT a partir des matchs anterieurs (forme recente des
equipes, moyennes du mode, confrontations directes...) : aucune fuite du
resultat du match lui-meme dans ses propres variables.

Modeles entraines :
- regresseurs : buts attendus domicile / exterieur, et buts a la mi-temps
  domicile / exterieur quand l'historique contient les scores a la pause ;
- classifieurs : total pair, resultat 1/X/2, MT-Fin (9 classes), score
  dans chaque mi-temps (1>2 / 1=2 / 1<2) et seuils "chaque equipe marque
  5+/6+/7+/8+".

Le resultat XGBoost n'est jamais utilise seul : il est melange avec le
modele statistique de main.py (simulation binomiale negative). Le poids
d'XGBoost vaut 0 tant qu'il y a moins de 80 matchs dans le mode, grandit
avec le nombre de matchs, et depend d'une validation chronologique
(entrainement sur les matchs anciens, evaluation sur les plus recents,
comparee a une baseline naive). Si la validation est mauvaise, le poids
retombe a 0 et le modele statistique reste seul.

Entrainement quotidien : POST /entrainer (voir main.py), declenche par
GitHub Actions (.github/workflows/entrainement-quotidien.yml). L'historique
peut etre envoye dans le corps de la requete par l'application, ou lu
depuis Supabase si les variables d'environnement SUPABASE_URL et
SUPABASE_SERVICE_KEY sont definies sur Render (jamais de secret en dur).
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import xgboost as xgb

    XGB_DISPONIBLE = True
except Exception:  # pragma: no cover - securite si l'installation echoue
    xgb = None  # type: ignore
    XGB_DISPONIBLE = False

# En dessous de ce nombre de matchs dans un mode, XGBoost n'est pas utilise.
MIN_MATCHS_XGBOOST = 80
# Premiers matchs de l'historique : pas assez de forme connue, ils servent
# uniquement a alimenter les variables des matchs suivants.
MATCHS_ECHAUFFEMENT = 20
POIDS_XGBOOST_MAX = 0.65
SEUILS_DEUX_EQUIPES = (5, 6, 7, 8)

PARAMS_COMMUNS = {
    "max_depth": 3,
    "eta": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "lambda": 2.0,
    "tree_method": "hist",
    "nthread": 1,  # Render gratuit : 1 coeur, on reste leger
    "seed": 42,
}
NB_ARBRES = 140


def _nom(nom: Any) -> str:
    return str(nom or "").strip().lower()


def _mi_temps_valide(match: Dict[str, Any]) -> bool:
    mtd, mte = match.get("mi_temps_dom"), match.get("mi_temps_ext")
    return (
        mtd is not None
        and mte is not None
        and 0 <= mtd <= match["buts_dom"]
        and 0 <= mte <= match["buts_ext"]
    )


# --- Etat incremental pour les variables (sans fuite) -----------------------
class _EtatHistorique:
    """Accumule les matchs passes pour calculer les variables du suivant."""

    def __init__(self) -> None:
        self.nb = 0
        self.somme_buts_dom = 0.0
        self.somme_buts_ext = 0.0
        self.nb_mi_temps = 0
        self.buts_mi_temps = 0.0
        self.buts_total_mi_temps = 0.0
        # Par equipe : listes chronologiques des buts marques / encaisses.
        self.marques: Dict[str, List[float]] = defaultdict(list)
        self.encaisses: Dict[str, List[float]] = defaultdict(list)
        self.marques_dom: Dict[str, List[float]] = defaultdict(list)
        self.encaisses_dom: Dict[str, List[float]] = defaultdict(list)
        self.marques_ext: Dict[str, List[float]] = defaultdict(list)
        self.encaisses_ext: Dict[str, List[float]] = defaultdict(list)
        self.buts_mt_equipe: Dict[str, float] = defaultdict(float)
        self.buts_equipe_mt: Dict[str, float] = defaultdict(float)
        # Confrontations directes, cle = (equipe_a, equipe_b) triees.
        self.h2h: Dict[Tuple[str, str], Dict[str, float]] = {}

    # -- moyennes de la ligue / du mode --
    @property
    def moy_dom(self) -> float:
        return self.somme_buts_dom / self.nb if self.nb else 3.0

    @property
    def moy_ext(self) -> float:
        return self.somme_buts_ext / self.nb if self.nb else 3.0

    @property
    def part_mi_temps_ligue(self) -> float:
        if self.buts_total_mi_temps > 0:
            # Prior prudent de 45 % tant que les donnees sont rares.
            return (self.buts_mi_temps + 0.45 * 200) / (
                self.buts_total_mi_temps + 200
            )
        return 0.45

    def _bloc_equipe(self, equipe: str, a_domicile: bool) -> List[float]:
        moy_equipe = (self.moy_dom + self.moy_ext) / 2
        ref_marques = self.moy_dom if a_domicile else self.moy_ext
        ref_encaisses = self.moy_ext if a_domicile else self.moy_dom
        marques = self.marques.get(equipe, [])
        encaisses = self.encaisses.get(equipe, [])
        marques_venue = (
            self.marques_dom.get(equipe, [])
            if a_domicile
            else self.marques_ext.get(equipe, [])
        )
        encaisses_venue = (
            self.encaisses_dom.get(equipe, [])
            if a_domicile
            else self.encaisses_ext.get(equipe, [])
        )

        def moy(valeurs: Sequence[float], fenetre: Optional[int], defaut: float):
            if not valeurs:
                return defaut
            selection = valeurs[-fenetre:] if fenetre else valeurs
            return float(np.mean(selection))

        total_mt = self.buts_equipe_mt.get(equipe, 0.0)
        if total_mt > 0:
            part_mt = (self.buts_mt_equipe.get(equipe, 0.0) + self.part_mi_temps_ligue * 100) / (
                total_mt + 100
            )
            part_mt = float(np.clip(part_mt, 0.15, 0.85))
        else:
            part_mt = self.part_mi_temps_ligue

        return [
            moy(marques, 5, moy_equipe),
            moy(marques, 10, moy_equipe),
            moy(marques, None, moy_equipe),
            moy(encaisses, 5, moy_equipe),
            moy(encaisses, 10, moy_equipe),
            moy(encaisses, None, moy_equipe),
            moy(marques_venue, 5, ref_marques),
            moy(marques_venue, 10, ref_marques),
            moy(marques_venue, None, ref_marques),
            moy(encaisses_venue, 5, ref_encaisses),
            moy(encaisses_venue, 10, ref_encaisses),
            moy(encaisses_venue, None, ref_encaisses),
            float(len(marques)),
            float(len(marques_venue)),
            part_mt,
        ]

    def variables(self, equipe_dom: str, equipe_ext: str) -> List[float]:
        bloc_dom = self._bloc_equipe(equipe_dom, True)
        bloc_ext = self._bloc_equipe(equipe_ext, False)
        cle = tuple(sorted((equipe_dom, equipe_ext)))
        h2h = self.h2h.get(cle)
        if h2h and h2h["nb"] > 0:
            nb_h2h = h2h["nb"]
            moy_total_h2h = h2h["total"] / nb_h2h
            victoires_dom = h2h["victoires"].get(equipe_dom, 0.0) / nb_h2h
            nuls = h2h["nuls"] / nb_h2h
        else:
            nb_h2h, moy_total_h2h, victoires_dom, nuls = (
                0.0,
                self.moy_dom + self.moy_ext,
                0.4,
                0.2,
            )
        return (
            [
                self.moy_dom,
                self.moy_ext,
                self.moy_dom + self.moy_ext,
                self.part_mi_temps_ligue,
                float(self.nb_mi_temps),
            ]
            + bloc_dom
            + bloc_ext
            + [
                nb_h2h,
                moy_total_h2h,
                victoires_dom,
                nuls,
                # Differentiels attaque / defense (forme sur 10 matchs).
                bloc_dom[1] - bloc_ext[4],
                bloc_ext[1] - bloc_dom[4],
                bloc_dom[7] - bloc_ext[10],
                bloc_ext[7] - bloc_dom[10],
            ]
        )

    def ajouter(self, match: Dict[str, Any]) -> None:
        dom, ext = match["dom"], match["ext"]
        bd, be = float(match["buts_dom"]), float(match["buts_ext"])
        self.nb += 1
        self.somme_buts_dom += bd
        self.somme_buts_ext += be
        self.marques[dom].append(bd)
        self.encaisses[dom].append(be)
        self.marques[ext].append(be)
        self.encaisses[ext].append(bd)
        self.marques_dom[dom].append(bd)
        self.encaisses_dom[dom].append(be)
        self.marques_ext[ext].append(be)
        self.encaisses_ext[ext].append(bd)
        if _mi_temps_valide(match):
            mtd, mte = float(match["mi_temps_dom"]), float(match["mi_temps_ext"])
            self.nb_mi_temps += 1
            self.buts_mi_temps += mtd + mte
            self.buts_total_mi_temps += bd + be
            self.buts_mt_equipe[dom] += mtd
            self.buts_equipe_mt[dom] += bd
            self.buts_mt_equipe[ext] += mte
            self.buts_equipe_mt[ext] += be
        cle = tuple(sorted((dom, ext)))
        entree = self.h2h.setdefault(
            cle, {"nb": 0.0, "total": 0.0, "nuls": 0.0, "victoires": {}}
        )
        entree["nb"] += 1
        entree["total"] += bd + be
        if bd > be:
            entree["victoires"][dom] = entree["victoires"].get(dom, 0.0) + 1
        elif be > bd:
            entree["victoires"][ext] = entree["victoires"].get(ext, 0.0) + 1
        else:
            entree["nuls"] += 1


# --- Construction du jeu d'entrainement --------------------------------------
def _cibles(match: Dict[str, Any]) -> Dict[str, Any]:
    bd, be = int(match["buts_dom"]), int(match["buts_ext"])
    total = bd + be
    cibles: Dict[str, Any] = {
        "buts_dom": bd,
        "buts_ext": be,
        "total_pair": int(total % 2 == 0),
        "resultat": 0 if bd > be else (1 if bd == be else 2),
    }
    for seuil in SEUILS_DEUX_EQUIPES:
        cibles[f"seuil_{seuil}"] = int(bd >= seuil and be >= seuil)
    if _mi_temps_valide(match):
        mtd, mte = int(match["mi_temps_dom"]), int(match["mi_temps_ext"])
        res_mt = 0 if mtd > mte else (1 if mtd == mte else 2)
        total_mt = mtd + mte
        total_2e = total - total_mt
        cibles["mi_temps_dom"] = mtd
        cibles["mi_temps_ext"] = mte
        cibles["mt_fin"] = res_mt * 3 + cibles["resultat"]
        cibles["score_mi_temps"] = (
            0 if total_mt > total_2e else (1 if total_mt == total_2e else 2)
        )
    return cibles


def _construire_dataset(historique: List[Dict[str, Any]]):
    """Variables (avant-match uniquement) + cibles, et etat final."""
    etat = _EtatHistorique()
    lignes: List[List[float]] = []
    cibles: List[Dict[str, Any]] = []
    for i, match in enumerate(historique):
        if i >= MATCHS_ECHAUFFEMENT:
            lignes.append(etat.variables(match["dom"], match["ext"]))
            cibles.append(_cibles(match))
        etat.ajouter(match)
    X = np.array(lignes, dtype=float) if lignes else np.empty((0, 43))
    return X, cibles, etat


# --- Entrainement des modeles -------------------------------------------------
def _entrainer_regresseur(X: np.ndarray, y: np.ndarray):
    params = {**PARAMS_COMMUNS, "objective": "reg:squarederror"}
    return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=NB_ARBRES)


def _entrainer_classifieur(X: np.ndarray, y: np.ndarray, nb_classes: int):
    """None si une seule classe presente (jamais de plantage)."""
    if len(np.unique(y)) < 2:
        return None
    if nb_classes == 2:
        params = {**PARAMS_COMMUNS, "objective": "binary:logistic"}
    else:
        params = {
            **PARAMS_COMMUNS,
            "objective": "multi:softprob",
            "num_class": nb_classes,
        }
    return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=NB_ARBRES)


# Definition des cibles : nom -> (type, nb_classes, exige_mi_temps)
_CIBLES = {
    "buts_dom": ("regression", None, False),
    "buts_ext": ("regression", None, False),
    "mi_temps_dom": ("regression", None, True),
    "mi_temps_ext": ("regression", None, True),
    "total_pair": ("classification", 2, False),
    "resultat": ("classification", 3, False),
    "mt_fin": ("classification", 9, True),
    "score_mi_temps": ("classification", 3, True),
    **{f"seuil_{s}": ("classification", 2, False) for s in SEUILS_DEUX_EQUIPES},
}


def _extraire_cible(cibles: List[Dict[str, Any]], nom: str):
    """(indices des lignes concernees, valeurs) pour une cible."""
    indices, valeurs = [], []
    for i, c in enumerate(cibles):
        if nom in c:
            indices.append(i)
            valeurs.append(c[nom])
    return np.array(indices, dtype=int), np.array(valeurs, dtype=float)


def _entrainer_modeles(X, cibles, indices_lignes=None):
    """Entraine tous les modeles possibles sur les lignes donnees."""
    if indices_lignes is None:
        indices_lignes = np.arange(len(cibles))
    autorisees = set(int(i) for i in indices_lignes)
    modeles: Dict[str, Any] = {}
    for nom, (type_cible, nb_classes, _mt) in _CIBLES.items():
        indices, y = _extraire_cible(cibles, nom)
        masque = np.array([i in autorisees for i in indices], dtype=bool)
        indices, y = indices[masque], y[masque]
        if len(y) < 30:
            continue
        if type_cible == "regression":
            modeles[nom] = _entrainer_regresseur(X[indices], y)
        else:
            modele = _entrainer_classifieur(X[indices], y.astype(int), nb_classes)
            if modele is not None:
                modeles[nom] = modele
    return modeles


def _predire_modele(modele, x: np.ndarray) -> np.ndarray:
    return np.asarray(modele.predict(xgb.DMatrix(x.reshape(1, -1))), dtype=float)


# --- Validation chronologique ---------------------------------------------------
def _logloss_binaire(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _logloss_multi(y: np.ndarray, probas: np.ndarray) -> float:
    probas = np.clip(probas, 1e-6, 1.0)
    probas = probas / probas.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(probas[np.arange(len(y)), y.astype(int)])))


def _valider(X, cibles) -> Optional[Dict[str, Any]]:
    """Entraine sur le passe, evalue sur la tranche la plus recente.

    Compare XGBoost a une baseline naive (moyennes / frequences de la
    periode d'entrainement). Renvoie l'amelioration relative moyenne :
    positive = XGBoost fait mieux que la baseline.
    """
    n = len(cibles)
    if n < 60:
        return None
    nb_validation = max(15, int(round(0.2 * n)))
    coupure = n - nb_validation
    indices_train = np.arange(coupure)
    indices_val = np.arange(coupure, n)
    modeles = _entrainer_modeles(X, cibles, indices_train)
    if "buts_dom" not in modeles or "buts_ext" not in modeles:
        return None

    ameliorations: List[float] = []
    detail: Dict[str, Any] = {}

    # Buts : erreur absolue moyenne vs moyenne naive.
    y_dom = np.array([c["buts_dom"] for c in cibles], dtype=float)
    y_ext = np.array([c["buts_ext"] for c in cibles], dtype=float)
    pred_dom = np.asarray(
        modeles["buts_dom"].predict(xgb.DMatrix(X[indices_val])), dtype=float
    )
    pred_ext = np.asarray(
        modeles["buts_ext"].predict(xgb.DMatrix(X[indices_val])), dtype=float
    )
    mae_xgb = float(
        (np.mean(np.abs(pred_dom - y_dom[indices_val]))
         + np.mean(np.abs(pred_ext - y_ext[indices_val]))) / 2
    )
    mae_base = float(
        (np.mean(np.abs(y_dom[indices_train].mean() - y_dom[indices_val]))
         + np.mean(np.abs(y_ext[indices_train].mean() - y_ext[indices_val]))) / 2
    )
    if mae_base > 0:
        ameliorations.append((mae_base - mae_xgb) / mae_base)
    detail["mae_buts_xgboost"] = round(mae_xgb, 3)
    detail["mae_buts_baseline"] = round(mae_base, 3)

    # Classifieurs cles : log-loss vs frequence de base.
    logloss_xgb_liste, logloss_base_liste = [], []
    for nom, nb_classes in (
        ("total_pair", 2),
        ("resultat", 3),
        ("seuil_5", 2),
        ("mt_fin", 9),
        ("score_mi_temps", 3),
    ):
        if nom not in modeles:
            continue
        indices, y = _extraire_cible(cibles, nom)
        train_m = indices < coupure
        val_m = indices >= coupure
        if val_m.sum() < 10 or train_m.sum() < 30:
            continue
        y_train, y_val = y[train_m], y[val_m]
        probas = np.asarray(
            modeles[nom].predict(xgb.DMatrix(X[indices[val_m]])), dtype=float
        )
        if nb_classes == 2:
            ll_xgb = _logloss_binaire(y_val, probas)
            frequence = float(np.clip(y_train.mean(), 1e-4, 1 - 1e-4))
            ll_base = _logloss_binaire(y_val, np.full(len(y_val), frequence))
        else:
            if probas.ndim == 1:
                continue
            ll_xgb = _logloss_multi(y_val, probas)
            frequences = np.array(
                [np.mean(y_train == k) for k in range(nb_classes)], dtype=float
            )
            frequences = np.clip(frequences, 1e-4, None)
            frequences /= frequences.sum()
            ll_base = _logloss_multi(
                y_val, np.tile(frequences, (len(y_val), 1))
            )
        if ll_base > 0:
            ameliorations.append((ll_base - ll_xgb) / ll_base)
            logloss_xgb_liste.append(ll_xgb)
            logloss_base_liste.append(ll_base)
            detail[f"logloss_{nom}"] = {
                "xgboost": round(ll_xgb, 3),
                "baseline": round(ll_base, 3),
            }

    if not ameliorations:
        return None
    return {
        "matchs_validation": int(nb_validation),
        "amelioration_relative": round(float(np.mean(ameliorations)), 4),
        "logloss_xgboost": (
            round(float(np.mean(logloss_xgb_liste)), 3) if logloss_xgb_liste else None
        ),
        "logloss_baseline": (
            round(float(np.mean(logloss_base_liste)), 3) if logloss_base_liste else None
        ),
        "detail": detail,
    }


def _poids_xgboost(nb_matchs_mode: int, validation: Optional[Dict[str, Any]]) -> float:
    """0 avec peu de donnees, croissant ensuite, module par la validation."""
    if nb_matchs_mode < MIN_MATCHS_XGBOOST or not XGB_DISPONIBLE:
        return 0.0
    base = 0.15 + 0.5 * (1 - math.exp(-(nb_matchs_mode - MIN_MATCHS_XGBOOST) / 250))
    if validation is None:
        facteur = 0.5  # pas encore de validation possible : prudence
    else:
        # Egalite avec la baseline -> 0.5 ; +17 % -> 1 ; -17 % -> 0.
        facteur = float(
            np.clip(0.5 + 3 * validation["amelioration_relative"], 0.0, 1.0)
        )
    return round(min(POIDS_XGBOOST_MAX, base * facteur), 3)


# --- Entrainement complet d'un mode ---------------------------------------------
def entrainer_mode(mode: str, historique: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Entraine les modeles d'un mode. Renvoie {bundle, rapport}.

    bundle vaut None si les donnees sont insuffisantes ou si XGBoost est
    indisponible ; le rapport explique toujours pourquoi.
    """
    maintenant = datetime.now(timezone.utc).isoformat()
    nb = len(historique)
    nb_mt = sum(1 for m in historique if _mi_temps_valide(m))
    rapport: Dict[str, Any] = {
        "mode": mode,
        "matchs": nb,
        "matchs_avec_mi_temps": nb_mt,
        "poids_xgboost": 0.0,
        "validation": None,
        "modeles_entraines": [],
        "entraine_le": maintenant,
    }
    if not XGB_DISPONIBLE:
        rapport["statut"] = "xgboost_indisponible"
        rapport["message"] = (
            "Le paquet xgboost n'est pas installe sur le serveur ; "
            "le modele statistique reste seul."
        )
        return {"bundle": None, "rapport": rapport}
    if nb < MIN_MATCHS_XGBOOST:
        rapport["statut"] = "donnees_insuffisantes"
        rapport["message"] = (
            f"{nb} matchs dans ce mode : XGBoost demande au moins "
            f"{MIN_MATCHS_XGBOOST} matchs pour commencer a etre utilise "
            "(des centaines pour etre vraiment performant). "
            "Le modele statistique reste seul en attendant."
        )
        return {"bundle": None, "rapport": rapport}

    X, cibles, etat = _construire_dataset(historique)
    validation = _valider(X, cibles)
    poids = _poids_xgboost(nb, validation)
    modeles = _entrainer_modeles(X, cibles)
    rapport.update(
        {
            "statut": "entraine" if poids > 0 else "entraine_poids_zero",
            "lignes_entrainement": int(len(cibles)),
            "poids_xgboost": poids,
            "validation": validation,
            "modeles_entraines": sorted(modeles.keys()),
        }
    )
    if poids == 0:
        rapport["message"] = (
            "XGBoost entraine mais validation insuffisante face a la "
            "baseline : poids 0, le modele statistique reste seul "
            "jusqu'au prochain entrainement."
        )
    bundle = {
        "mode": mode,
        "modeles": modeles,
        "etat": etat,
        "poids": poids,
        "rapport": rapport,
    }
    return {"bundle": bundle, "rapport": rapport}


def predire_xgboost(
    bundle: Dict[str, Any], equipe_dom: str, equipe_ext: str
) -> Dict[str, Any]:
    """Predictions XGBoost brutes pour un match (avant melange)."""
    x = np.array(
        bundle["etat"].variables(_nom(equipe_dom), _nom(equipe_ext)), dtype=float
    )
    modeles = bundle["modeles"]
    prediction: Dict[str, Any] = {}

    def regression(nom: str) -> Optional[float]:
        if nom not in modeles:
            return None
        return float(np.clip(_predire_modele(modeles[nom], x)[0], 0.05, 15.0))

    def binaire(nom: str) -> Optional[float]:
        if nom not in modeles:
            return None
        return float(np.clip(_predire_modele(modeles[nom], x)[0], 0.001, 0.999))

    def multi(nom: str, nb_classes: int) -> Optional[List[float]]:
        if nom not in modeles:
            return None
        probas = _predire_modele(modeles[nom], x).ravel()
        if len(probas) != nb_classes:
            return None
        probas = np.clip(probas, 0.001, None)
        probas = probas / probas.sum()
        return [float(p) for p in probas]

    prediction["buts_attendus_dom"] = regression("buts_dom")
    prediction["buts_attendus_ext"] = regression("buts_ext")
    prediction["mi_temps_dom"] = regression("mi_temps_dom")
    prediction["mi_temps_ext"] = regression("mi_temps_ext")
    prediction["total_pair_oui"] = binaire("total_pair")
    prediction["resultat"] = multi("resultat", 3)
    prediction["mt_fin"] = multi("mt_fin", 9)
    prediction["score_mi_temps"] = multi("score_mi_temps", 3)
    prediction["seuils"] = {
        seuil: binaire(f"seuil_{seuil}") for seuil in SEUILS_DEUX_EQUIPES
    }
    return prediction


# --- Supabase (optionnel, uniquement via variables d'environnement) -------------
def supabase_configure() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"))


def _requete_supabase(chemin: str, methode: str = "GET", corps: Any = None):
    url = os.environ["SUPABASE_URL"].rstrip("/") + chemin
    donnees = json.dumps(corps).encode() if corps is not None else None
    requete = urllib.request.Request(url, data=donnees, method=methode)
    cle = os.environ["SUPABASE_SERVICE_KEY"]
    requete.add_header("apikey", cle)
    requete.add_header("Authorization", f"Bearer {cle}")
    requete.add_header("Content-Type", "application/json")
    if methode == "POST":
        requete.add_header("Prefer", "resolution=merge-duplicates")
    with urllib.request.urlopen(requete, timeout=30) as reponse:
        texte = reponse.read().decode()
        return json.loads(texte) if texte else None


# Correspondances de colonnes acceptees dans la table des matchs.
_ALIAS_COLONNES = {
    "dom": ("dom", "equipe_domicile", "domicile", "home_team", "home"),
    "ext": ("ext", "equipe_exterieur", "exterieur", "away_team", "away"),
    "buts_dom": ("buts_dom", "score_dom", "home_goals", "goals_home"),
    "buts_ext": ("buts_ext", "score_ext", "away_goals", "goals_away"),
    "mode": ("mode", "league_mode", "type"),
    "mi_temps_dom": ("mi_temps_dom", "score_mi_temps_dom", "ht_home", "home_ht_goals"),
    "mi_temps_ext": ("mi_temps_ext", "score_mi_temps_ext", "ht_away", "away_ht_goals"),
}


def _normaliser_ligne_supabase(ligne: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sortie: Dict[str, Any] = {}
    for champ, alias in _ALIAS_COLONNES.items():
        valeur = next((ligne[a] for a in alias if ligne.get(a) is not None), None)
        sortie[champ] = valeur
    if (
        not sortie["dom"]
        or not sortie["ext"]
        or sortie["buts_dom"] is None
        or sortie["buts_ext"] is None
        or not sortie["mode"]
    ):
        return None
    try:
        sortie["buts_dom"] = int(sortie["buts_dom"])
        sortie["buts_ext"] = int(sortie["buts_ext"])
        for champ in ("mi_temps_dom", "mi_temps_ext"):
            if sortie[champ] is not None:
                sortie[champ] = int(sortie[champ])
    except (TypeError, ValueError):
        return None
    sortie["dom"] = _nom(sortie["dom"])
    sortie["ext"] = _nom(sortie["ext"])
    return sortie


def lire_historique_supabase() -> List[Dict[str, Any]]:
    """Lit tout l'historique depuis Supabase (table configurable).

    Table par defaut : matchs_historique (SUPABASE_TABLE_MATCHS pour changer),
    triee par created_at croissant (SUPABASE_ORDER_COLUMN pour changer).
    """
    table = os.environ.get("SUPABASE_TABLE_MATCHS", "matchs_historique")
    colonne_tri = os.environ.get("SUPABASE_ORDER_COLUMN", "created_at")
    lignes = _requete_supabase(
        f"/rest/v1/{table}?select=*&order={colonne_tri}.asc&limit=20000"
    )
    historique = []
    for ligne in lignes or []:
        normalisee = _normaliser_ligne_supabase(ligne)
        if normalisee is not None:
            historique.append(normalisee)
    return historique


def sauvegarder_rapport_supabase(rapport: Dict[str, Any]) -> Optional[str]:
    """Sauvegarde le rapport d'entrainement (best effort).

    Renvoie un message d'avertissement en cas d'echec, None si tout va bien
    ou si Supabase n'est pas configure. Le modele lui-meme n'est pas stocke :
    il est re-entraine chaque jour / a la demande depuis l'historique.
    """
    if not supabase_configure():
        return None
    table = os.environ.get("SUPABASE_TABLE_MODELES", "modeles_xgboost")
    try:
        _requete_supabase(
            f"/rest/v1/{table}?on_conflict=mode",
            methode="POST",
            corps={
                "mode": rapport["mode"],
                "rapport": rapport,
                "entraine_le": rapport["entraine_le"],
            },
        )
        return None
    except Exception as exc:  # table absente, droits, reseau...
        return f"Rapport non sauvegarde dans Supabase ({table}) : {exc}"
