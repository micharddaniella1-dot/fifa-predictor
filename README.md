# FIFA Predictor — serveur d'analyse Render

Serveur FastAPI qui analyse les matchs des ligues FIFA virtuelles de
l'application **goal-predictor-pro** (Lovable) à partir de l'historique
réel des matchs déjà joués. Déployé sur Render :
`https://fifa-predictor-56kt.onrender.com`

## Architecture (v3)

Deux modèles mélangés, jamais de probabilités inventées :

1. **Modèle statistique** (`main.py`) : forme récente de chaque équipe
   dans le même mode (buts marqués/encaissés, domicile/extérieur),
   buts attendus, puis simulation binomiale négative (120 000 matchs
   simulés) dont sortent tous les marchés.
2. **XGBoost** (`xgboost_model.py`) : un jeu de modèles par mode
   (3x3, 4x4, Penalty) entraîné sur l'historique. Les variables d'un
   match sont calculées **uniquement à partir des matchs antérieurs**
   (forme sur 5/10/tous les matchs, à domicile et à l'extérieur,
   moyennes du mode, confrontations directes, part des buts en
   1re mi-temps) : aucune fuite du résultat dans ses propres variables.
   - Régresseurs : buts attendus domicile/extérieur, buts à la
     mi-temps domicile/extérieur (si scores à la pause disponibles).
   - Classifieurs : Total pair, Résultat 1/X/2, MT-Fin (9 classes),
     Score dans chaque mi-temps (1>2 / 1=2 / 1<2), seuils
     « chaque équipe marque 5+/6+/7+/8+ ».

### Mélange et validation (garde-fou qualité)

XGBoost ne remplace jamais le modèle statistique d'un coup :

- **Poids 0** tant qu'il y a moins de **80 matchs** dans le mode.
- Le poids grandit ensuite avec le nombre de matchs (plafond 0,65).
- Il dépend d'une **validation chronologique** : entraînement sur les
  matchs anciens, évaluation sur les 20 % les plus récents, comparée à
  une baseline naïve (moyennes/fréquences) en MAE des buts et log-loss
  des classifieurs. Si XGBoost fait moins bien que la baseline, son
  poids retombe à 0 et le modèle statistique reste seul jusqu'au
  prochain entraînement.
- Le champ `modele` de chaque réponse `/analyser-fifa` indique le type
  (`statistique` ou `xgboost+statistique`), le poids, le nombre de
  matchs d'entraînement et les scores de validation.

L'entraînement a lieu soit via `POST /entrainer` (quotidien, voir
ci-dessous), soit à la demande lors d'une analyse si l'historique fourni
compte au moins 80 matchs dans le mode. Les modèles sont mis en cache en
mémoire, clé = empreinte de l'historique : les analyses répétées ne
ré-entraînent pas. Sur Render gratuit, la mémoire est perdue au
redémarrage ; l'entraînement quotidien et celui à la demande la
reconstruisent.

## Endpoints

### `POST /analyser-fifa`

```json
{
  "match_a_analyser": {
    "equipe_domicile": "Crystal Palace",
    "equipe_exterieur": "Sheffield United",
    "mode": "4x4"
  },
  "historique": [
    {"dom": "Crystal Palace", "ext": "Liverpool", "buts_dom": 7,
     "buts_ext": 6, "mode": "4x4", "mi_temps_dom": 3, "mi_temps_ext": 2}
  ]
}
```

Historique du **même mode uniquement**, du plus ancien au plus récent.
`mi_temps_dom` / `mi_temps_ext` sont optionnels mais indispensables pour
les marchés de mi-temps (sinon ils sont renvoyés à `null` avec un message,
jamais inventés).

Réponse : `match`, `mode`, `statut`, `message`, `pronostic`,
`confiance`, `total_matchs_analyses`, `modele`, `buts_attendus`,
`base_analyse`, et `marches` :

- `total` : lignes Plus de / Moins de
- `total_pair` : Oui / Non
- `mt_fin` : les 9 combinaisons 1/1 … 2/2
- `score_dans_chaque_mi_temps` : `1>2`, `1=2`, `1<2`
- `deux_equipes_vont_marquer` : `chaque_equipe_5_ou_plus` … `_8_ou_plus`
- `total_premiere_mi_temps`, `total_deuxieme_mi_temps`
- `resultat` : 1 / X / 2
- `score_exact` : les 12 scores exacts finaux les plus probables,
  `[{score: "7-6", probabilite: %}]` triés par probabilité décroissante,
  issus de la même simulation mélangée que les autres marchés
- `score_exact_mi_temps` : les 8 scores exacts à la mi-temps les plus
  probables, ou `null` sans scores à la pause dans l'historique

### `POST /entrainer` — entraînement quotidien

Deux façons de fournir l'historique :

1. **Corps de la requête** (l'application envoie tout son historique) :
   `{"historique": [...tous les matchs terminés, tous modes...]}`
2. **Corps vide `{}`** : le serveur lit l'historique depuis Supabase si
   `SUPABASE_URL` et `SUPABASE_SERVICE_KEY` sont définis sur Render.

Renvoie un rapport par mode : nombre de matchs, matchs avec mi-temps,
poids XGBoost, scores de validation, modèles entraînés, date.

Protection optionnelle : si `TRAINING_TOKEN` est défini sur Render, la
requête doit porter l'en-tête `X-Training-Token` avec la même valeur.

### `GET /modele`

État du dernier entraînement par mode, version de l'API, Supabase
configuré ou non.

### `GET /`

Contrôle de vie.

## Entraînement quotidien automatique

`.github/workflows/entrainement-quotidien.yml` appelle
`POST /entrainer` chaque jour à **03:00 UTC** (04:00 à Abidjan), corps
vide (lecture Supabase). À configurer :

1. Sur Render : variables `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`,
   `TRAINING_TOKEN` (valeur au choix, longue et aléatoire).
2. Sur GitHub : secret `TRAINING_TOKEN` avec la même valeur
   (Settings → Secrets and variables → Actions).

Sans Supabase, le workflow reçoit un statut `en_attente_configuration`
et l'application peut à la place envoyer elle-même l'historique à
`/entrainer` une fois par jour.

## Variables d'environnement (Render)

| Variable | Rôle |
|---|---|
| `TRAINING_TOKEN` | Protège `POST /entrainer` (optionnel mais recommandé) |
| `SUPABASE_URL` | URL du projet Supabase, ex. `https://xxxx.supabase.co` |
| `SUPABASE_SERVICE_KEY` | Clé service_role Supabase (secrète, uniquement sur Render) |
| `SUPABASE_TABLE_MATCHS` | Table de l'historique (défaut `matchs_historique`) |
| `SUPABASE_ORDER_COLUMN` | Colonne de tri chronologique (défaut `created_at`) |
| `SUPABASE_TABLE_MODELES` | Table des rapports d'entraînement (défaut `modeles_xgboost`) |

Aucun secret n'est écrit dans le code.

### Tables Supabase attendues

```sql
create table if not exists matchs_historique (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  dom text not null,
  ext text not null,
  buts_dom int not null,
  buts_ext int not null,
  mode text not null,            -- '3x3', '4x4' ou 'Penalty'
  mi_temps_dom int,              -- score à la pause (important !)
  mi_temps_ext int
);

create table if not exists modeles_xgboost (
  mode text primary key,
  rapport jsonb not null,
  entraine_le timestamptz not null
);
```

La table des matchs peut porter un autre nom (variable
`SUPABASE_TABLE_MATCHS`) et les colonnes des alias courants sont acceptés
(`equipe_domicile`, `home_team`, `home_goals`, `ht_home`, etc.). Seul le
**rapport** d'entraînement est sauvegardé dans Supabase ; le modèle
lui-même est ré-entraîné chaque jour / à la demande depuis l'historique.

## Limites honnêtes

- XGBoost ne devient utile qu'avec **des centaines de matchs par mode**.
  Avec quelques dizaines de matchs, il apprend par cœur : c'est pour ça
  que son poids vaut 0 sous 80 matchs et reste modéré ensuite, sous
  contrôle de la validation chronologique.
- Sans **scores à la mi-temps** dans l'historique, MT-Fin, les totaux par
  mi-temps et le score exact à la mi-temps restent impossibles — ni le
  modèle statistique ni XGBoost ne les inventent.
- De meilleures probabilités ne garantissent pas de gains : les cotes du
  bookmaker contiennent sa marge, et ces ligues restent très aléatoires.

## Développement

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest httpx
.venv/bin/python -m pytest tests -q
.venv/bin/uvicorn main:app --reload
```

Dépendance notable : `xgboost-cpu` (variante CPU officielle, ~6 Mo)
plutôt que `xgboost` standard qui tire ~300 Mo de dépendances CUDA —
inutile et risqué sur le plan gratuit de Render. L'API native XGBoost
(`xgb.train`) est utilisée, donc pas besoin de scikit-learn/scipy.
