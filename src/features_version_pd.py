import pandas as pd
import numpy as np
import sqlalchemy as sa
from scipy.optimize import brentq
from scipy.stats import norm

# --- FEATURES FINANCIÈRES ---

def load_prices(engine):
    """Charge les prix depuis SQLite"""
    query = "SELECT * FROM prices ORDER BY ticker, date"
    df = pd.read_sql(query, engine)
    df["date"] = pd.to_datetime(df["date"])
    return df

def compute_returns(df):
    """Calcule les rendements journaliers par ticker"""
    df = df.sort_values(["ticker", "date"])
    df["return"] = df.groupby("ticker")["close"].pct_change()
    return df
def compute_metrics(df):
    """Calcule Sharpe, volatilité, beta, momentum par ticker"""
    
    metrics = []
    
    # Rendement du marché (on utilise le rendement moyen de tous les tickers comme proxy)
    market_return = df.groupby("date")["return"].mean().rename("market_return")
    df = df.merge(market_return, on="date", how="left")
    
    for ticker in df["ticker"].unique():
        t = df[df["ticker"] == ticker].dropna(subset=["return"])
        
        # --- Sharpe & Volatilité ---
        mu = t["return"].mean() * 252           # rendement annualisé
        sigma = t["return"].std() * np.sqrt(252) # vol annualisée
        sharpe = mu / sigma if sigma > 0 else 0
        
        # --- Beta ---
        # Covariance(ticker, marché) / Variance(marché)
        cov = np.cov(t["return"], t["market_return"])[0, 1]
        var_market = t["market_return"].var()
        beta = cov / var_market if var_market > 0 else 1
        
        # --- Momentum ---
        # Rendement sur les 12 derniers mois
        momentum = t["close"].iloc[-1] / t["close"].iloc[0] - 1
        
        # --- RSI (14 jours) ---
        delta = t["return"]
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        rsi_mean = rsi.mean()
        
        metrics.append({
            "ticker": ticker,
            "rendement_annualise": round(mu * 100, 2),
            "volatilite_annualisee": round(sigma * 100, 2),
            "sharpe": round(sharpe, 3),
            "beta": round(beta, 3),
            "momentum": round(momentum * 100, 2),
            "rsi_moyen": round(rsi_mean, 2)
        })
    
    return pd.DataFrame(metrics)
"""
Version sans boucle for en pandas, mais plus complexe à lire, sans beta ni RSI (car plus compliqué à vectoriser)
def compute_metrics(df):
    market = df.groupby("date")["return"].mean().rename("market_return")"
    df = df.merge(market, on="date", how="left")
    
    metrics = df.groupby("ticker").agg(
        rendement_annualise=("return", lambda x: x.mean() * 252 * 100),
        volatilite=("return", lambda x: x.std() * np.sqrt(252) * 100),
        sharpe=("return", lambda x: x.mean() * 252 / (x.std() * np.sqrt(252))),
        momentum=("close", lambda x: (x.iloc[-1] / x.iloc[0] - 1) * 100)
    ).reset_index()
    
    return metrics"""