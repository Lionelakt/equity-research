# Equity Research Automation

Système automatisé d'analyse de portefeuille boursier — données réelles S&P 500 via Yahoo Finance.

## Objectif

Construire un pipeline complet de data science financière : collecte de données, feature engineering, machine learning et visualisation, dans un contexte proche d'un desk quantitatif.

## Stack

- **Python** — Pandas, Polars, NumPy, Scikit-learn, XGBoost, Statsmodels
- **Base de données** — SQLite via SQLAlchemy
- **Finance** — yfinance, SciPy (Black-Scholes, vol implicite)
- **Visualisation** — Matplotlib

## Structure
equity_research/
├── src/
│   ├── data_pipeline.py   # Téléchargement et stockage des données
│   ├── features.py        # Feature engineering financier
│   ├── ml_models.py       # Modèles ML et clustering
│   └── visualizations.py  # Graphiques
├── data/                  # Base SQLite
├── outputs/               # Graphiques générés
└── requirements.txt

## Pipeline

### 1. Data Pipeline
Téléchargement des prix de clôture ajustés (splits, dividendes) via yfinance pour 10 actions sur 5 ans (2019–2024). Stockage en SQLite via SQLAlchemy — format long (date, ticker, close).

### 2. Feature Engineering
Calcul des métriques financières par ticker :
- Sharpe ratio, volatilité annualisée, rendement annualisé
- Beta (CAPM), momentum, RSI
- Volatilité implicite et smile de volatilité (Black-Scholes + Brentq)

### 3. Machine Learning

**Classification — prédire la direction du prix (J+1) :**
- 12 380 observations temporelles (10 actions × ~1 257 jours)
- Features : rendements glissants (1j, 5j, 20j), volatilité 20j, signal MM20
- Modèles : Régression logistique, Arbre de décision, Random Forest, XGBoost
- Évaluation : TimeSeriesSplit (5 folds) — respect de la chronologie
- Résultats : ~51% accuracy — cohérent avec l'hypothèse d'efficience des marchés

**Régression OLS (statsmodels) :**
- Prédire le rendement annualisé cross-sectionnel
- R² = 0.986 — momentum (p=0.000) et beta (p=0.049) significatifs
- Volatilité non significative (p=0.147)

**Clustering PCA + KMeans :**
- PCA : 1 257 dimensions → 2 composantes (55.6% variance expliquée)
- 3 clusters identifiés sans information sectorielle a priori :
  - Tech/Growth : AAPL, AMZN, GOOG, MSFT, JNJ
  - Financials : BAC, GS, JPM, XOM
  - Outlier : TSLA (comportement atypique)

### 4. Visualisations
- Frontière efficiente Markowitz (3 000 portefeuilles simulés)
- VaR 95% Monte Carlo sur le portefeuille optimal
- Smile de volatilité AAPL (vol implicite vs moneyness)
- Clustering PCA

## Choix techniques

| Choix | Justification |
|-------|--------------|
| Brentq pour vol implicite | Plus robuste que Newton-Raphson (pas de divergence si Vega ≈ 0) et plus rapide que la bissection pure |
| TimeSeriesSplit | En finance on ne peut pas mélanger passé et futur — le modèle doit être entraîné sur le passé uniquement |
| ~51% accuracy | Résultat attendu — les marchés sont quasi-efficients. Des features plus sophistiquées (sentiment, données macro) pourraient améliorer ce résultat |
| StandardScaler sur régression logistique uniquement | Les arbres sont insensibles à l'échelle ; la normalisation est nécessaire pour les modèles qui optimisent des distances |
| Polars dans features.py | Plus rapide que Pandas sur les calculs matriciels ; Pandas conservé pour l'interopérabilité avec SQLAlchemy et sklearn |
| OLS séparé des classifieurs | Régression (variable continue) vs classification (0/1) — interfaces et métriques différentes |

## Pistes d'amélioration

- Ridge/Lasso pour régulariser l'OLS (multicolinéarité détectée)
- GridSearchCV pour optimiser les hyperparamètres
- Validation des hypothèses OLS (normalité des résidus, homoscédasticité)
- Étendre au S&P 500 complet (500 actions)
- Intégrer des données macro (taux, VIX) comme features

## Lancer le projet

```bash
pip install -r requirements.txt
python src/data_pipeline.py   # télécharge et stocke les données
python src/features.py        # calcule les métriques
python src/ml_models.py       # entraîne les modèles
python src/visualizations.py  # génère les graphiques
```