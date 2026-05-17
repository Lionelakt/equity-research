import polars as pl
import numpy as np
import sqlalchemy as sa
from scipy.optimize import brentq
from scipy.stats import norm
import pandas as pd
import yfinance as yf
print("Démarrage features.py...")
# --- CHARGEMENT ---

def load_prices(engine):
    """Charge les prix depuis SQLite → converti en Polars"""
    query = "SELECT * FROM prices ORDER BY ticker, date"
    # SQLAlchemy parle Pandas — on convertit ensuite en Polars
    df_pd = pd.read_sql(query, engine)
    df = pl.from_pandas(df_pd)
    df = df.with_columns(
        pl.col("date").str.to_datetime().cast(pl.Date)
    )
    return df

def compute_returns(df):
    """Calcule les rendements journaliers par ticker"""
    df = df.sort(["ticker", "date"])
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("ticker") - 1)
        .alias("return")
    )
    return df

def compute_metrics(df):
    """Calcule Sharpe, volatilité, beta, momentum, RSI par ticker"""
    
    # Rendement marché — moyenne de tous les tickers par jour
    market = (
        df.group_by("date")
        .agg(pl.col("return").mean().alias("market_return"))
    )
    df = df.join(market, on="date", how="left")
    
    # Métriques par ticker
    metrics = (
        df.group_by("ticker")
        .agg([
            # Sharpe & Vol
            (pl.col("return").mean() * 252 * 100).alias("rendement_annualise"),
            (pl.col("return").std() * np.sqrt(252) * 100).alias("volatilite_annualisee"),
            (pl.col("return").mean() * 252 /
             (pl.col("return").std() * np.sqrt(252))).alias("sharpe"),
            
            # Beta — covariance / variance marché
            (pl.corr("return", "market_return") *
            pl.col("return").std() /
            pl.col("market_return").std()).alias("beta"),
            
            # Momentum — rendement total
            ((pl.col("close").last() / pl.col("close").first() - 1) * 100)
            .alias("momentum"),
            
            # RSI moyen
            pl.col("return").mean().alias("rsi_proxy")  # simplifié
        ])
    )
    
    return metrics

# --- VOLATILITÉ IMPLICITE ---

def black_scholes_call(S, K, T, r, sigma):
    """Prix d'un call Black-Scholes"""
    d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

def implied_volatility(market_price, S, K, T, r):
    """
    Calcule la vol implicite par root finding (Brent method)
    Trouve sigma tel que BS(sigma) = market_price
    """
    if T <= 0 or market_price <= 0:
        return np.nan
    
    try:
        # brentq cherche le zéro de f(sigma) = BS(sigma) - market_price
        # sur l'intervalle [0.001, 5] = entre 0.1% et 500% de vol
        iv = brentq(
            lambda sigma: black_scholes_call(S, K, T, r, sigma) - market_price,
            a=0.001,   # borne inférieure
            b=5.0,     # borne supérieure
            xtol=1e-6  # précision
        )
        return iv
    except ValueError:
        return np.nan  # pas de solution trouvée

def compute_vol_surface(ticker, r=0.05):  
    # yf.Ticker("AAPL") — crée un objet qui représente une action: direct pandas donc pour stocker en sql pas besoin de to_pandas()
    # c'est la porte d'entrée vers toutes les données Yahoo Finance pour ce ticker
    stock = yf.Ticker(ticker)
    
    # stock.history() — télécharge l'historique de prix
    # period="1d" → juste aujourd'hui
    # ["Close"] → colonne prix de clôture → Series
    # .iloc[-1] → dernière valeur = prix actuel
    S = stock.history(period="1d")["Close"].iloc[-1]
    
    # stock.options — liste des dates d'expiration disponibles
    # exemple : ["2024-01-19", "2024-02-16", "2024-03-15", ...]
    if not stock.options:
        return None  # pas d'options disponibles pour ce ticker
    
    # On prend la première expiration — la plus proche
    expiry = stock.options[0]  # ex: "2024-01-19"
    
    # stock.option_chain(expiry) — télécharge le tableau des options pour cette date
    # .calls → seulement les calls (pas les puts)
    # résultat : DataFrame avec colonnes strike, lastPrice, bid, ask, volume...
    calls = stock.option_chain(expiry).calls
    
    # Temps jusqu'à expiration en années
    # pd.to_datetime(expiry) → convertit "2024-01-19" en datetime
    # pd.Timestamp.now() → datetime actuel
    # .days → différence en jours
    # / 365 → convertit en années (BS attend T en années)
    T = (pd.to_datetime(expiry) - pd.Timestamp.now()).days / 365
    
    if T <= 0:
        return None  # option déjà expirée
    
    # Garder seulement les options avec un vrai prix de marché
    # lastPrice = dernier prix de transaction de l'option
    calls = calls[calls["lastPrice"] > 0].copy()
    
    # Calculer la vol implicite pour chaque ligne (chaque strike)
    # apply(lambda row: ..., axis=1) → applique la fonction à chaque ligne
    # row["lastPrice"] → prix de marché de l'option
    # row["strike"] → strike K de cette option
    calls["implied_vol"] = calls.apply(
        lambda row: implied_volatility(row["lastPrice"], S, row["strike"], T, r),
        axis=1
    )
    
    # Moneyness = K/S
    # = 1 → ATM (at the money)
    # < 1 → OTM (out of the money) pour un call
    # > 1 → ITM (in the money) pour un call
    calls["moneyness"] = calls["strike"] / S
    
    # Retourner seulement les colonnes utiles, sans NaN
    return calls[["strike", "moneyness", "implied_vol"]].dropna()
""""stock = yf.Ticker("AAPL")

stock.history(period="1d")    # DataFrame prix récents
stock.history(period="1y")    # 1 an d'historique
stock.options                 # liste dates expiration options
stock.option_chain("2024-01-19").calls  # DataFrame calls
stock.option_chain("2024-01-19").puts   # DataFrame puts
stock.info                    # dict infos générales (market cap, secteur...)
stock.financials              # bilans financiers"""

def run_features(engine):
    """Orchestre tout le pipeline de features"""
    
    print("Chargement des prix...")
    df = load_prices(engine)
    
    print("Calcul des rendements...")
    df = compute_returns(df)
    
    print("Calcul des métriques...")
    metrics = compute_metrics(df)
    
    print("Calcul de la volatilité implicite (AAPL)...")
    smile = compute_vol_surface("AAPL")
    
    print("Stockage des métriques en base...")
    # Polars → Pandas pour to_sql
    store_to_db = lambda df_pl, name: df_pl.to_pandas().to_sql(
        name, engine, if_exists="replace", index=False
    )
    store_to_db(metrics, "metrics")
    
    if smile is not None:
        smile.to_sql("vol_surface", engine, if_exists="replace", index=False)
        print(f"✓ Smile calculé : {len(smile)} strikes")
    
    print("\n✓ Features terminées !")
    print(metrics)
    return df, metrics, smile


print("Arrivé au main de features.py...")
if __name__ == "__main__":
    from data_pipeline import create_engine
    engine = create_engine()
    df, metrics, smile = run_features(engine)