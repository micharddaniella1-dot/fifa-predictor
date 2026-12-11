from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import pandas as pd
import xgboost as xgb
import numpy as np
import uvicorn
import requests

app = FastAPI(title="FIFA Predictor API")

# --- Lien 1xBet ---
API_1XBET_URL = "https://1xbet.com/service-api/LiveFeed/Get1x2_VZip?sports=85&count=120&lng=fr&mode=4&virtualSports=true"

# --- Structure des données reçues de Lovable ---
class MatchHistorique(BaseModel):
    dom: str
    ext: str
    buts_dom: int
    buts_ext: int
    mode: str # ex: "3x3", "4x4", "Penalty"

class RequeteAnalyse(BaseModel):
    match_a_analyser: Dict[str, Any]
    historique: List[MatchHistorique]

@app.get("/")
def read_root():
    return {"status": "API FIFA Predictor est en ligne !"}

# --- NOUVELLE ROUTE : Récupérer les données 1xBet ---
@app.get("/live-1xbet")
def get_live_1xbet():
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(API_1XBET_URL, headers=headers, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la récupération des données 1xBet : {str(e)}")

# --- ROUTE D'ANALYSE XGBOOST ---
@app.post("/analyser-fifa")
def analyser_fifa(requete: RequeteAnalyse):
    df = pd.DataFrame([h.dict() for h in requete.historique])
    
    if len(df) < 30:
        # Pas assez de données pour entraîner XGBoost, on renvoie une prédiction par défaut
        return {
            "match": f"{requete.match_a_analyser['equipe_domicile']} vs {requete.match_a_analyser['equipe_exterieur']}",
            "statut": "Manque de données",
            "message": "L'application a besoin d'au moins 30 matchs historiques pour que l'IA XGBoost fasse une analyse fiable.",
            "pronostic": "Plus de 3.5 buts (Estimation de base)",
            "confiance": 50.0
        }

    # 1. Préparation des données (Feature Engineering)
    df['total_buts'] = df['buts_dom'] + df['buts_ext']
    
    # Cible : Est-ce qu'il y a eu plus de 4.5 buts ?
    df['target_over_4_5'] = (df['total_buts'] > 4.5).astype(int)
    
    # Encodage du mode de jeu
    mode_mapping = {"3x3": 0, "4x4": 1, "Penalty": 2}
    df['mode_encoded'] = df['mode'].map(mode_mapping).fillna(1)
    
    # Calcul des moyennes glissantes (sur les 10 derniers matchs)
    df['moyenne_buts_dom'] = df['buts_dom'].rolling(window=10, min_periods=1).mean()
    df['moyenne_buts_ext'] = df['buts_ext'].rolling(window=10, min_periods=1).mean()
    
    X = df[['mode_encoded', 'moyenne_buts_dom', 'moyenne_buts_ext']]
    y = df['target_over_4_5']
    
    # 2. Entraînement ultra-rapide de XGBoost
    model = xgb.XGBClassifier(
        n_estimators=50, 
        max_depth=3, 
        learning_rate=0.1, 
        use_label_encoder=False, 
        eval_metric='logloss'
    )
    model.fit(X, y)
    
    # 3. Préparation du match actuel à analyser
    mode_match = mode_mapping.get(requete.match_a_analyser['mode'], 1)
    
    derniere_moyenne_dom = df['moyenne_buts_dom'].iloc[-1]
    derniere_moyenne_ext = df['moyenne_buts_ext'].iloc[-1]
    
    X_predict = pd.DataFrame({
        'mode_encoded': [mode_match],
        'moyenne_buts_dom': [derniere_moyenne_dom],
        'moyenne_buts_ext': [derniere_moyenne_ext]
    })
    
    # 4. Prédiction
    proba_over = model.predict_proba(X_predict)[0][1]
    confiance = round(proba_over * 100, 2)
    
    # 5. Logique de décision pour le pronostic
    if proba_over > 0.60:
        pronostic = "Plus de 4.5 buts"
    elif proba_over > 0.45:
        pronostic = "Plus de 3.5 buts"
    else:
        pronostic = "Moins de 4.5 buts / BTTS (Prudence)"
        
    return {
        "match": f"{requete.match_a_analyser['equipe_domicile']} vs {requete.match_a_analyser['equipe_exterieur']}",
        "mode": requete.match_a_analyser['mode'],
        "pronostic": pronostic,
        "confiance": confiance,
        "total_matchs_analyses": len(df)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
