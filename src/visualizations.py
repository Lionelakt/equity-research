import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import sys, os
from scipy.stats import norm
from scipy.optimize import brentq

sys.path.append("src")
from data_pipeline import create_engine
from ml_models import run_clustering
from features import implied_volatility

# --- DONNÉES ---
engine = create_engine()
prices = pd.read_sql("SELECT * FROM prices ORDER BY ticker, date", engine)
prices["date"] = pd.to_datetime(prices["date"])
prices_wide = prices.pivot_table(values="close", index="date", columns="ticker")
rendements = prices_wide.pct_change().dropna()
os.makedirs("outputs", exist_ok=True)

# --- 1. CLUSTERING ---
cluster_df = run_clustering(rendements)
fig, ax = plt.subplots(figsize=(8, 6))
for cid, color in enumerate(["b", "r", "g"]):
    s = cluster_df[cluster_df["cluster"] == cid]
    ax.scatter(s["pca1"], s["pca2"], color=color, s=150)
    for _, row in s.iterrows():
        ax.annotate(row["ticker"], (row["pca1"], row["pca2"]))
ax.set_title("Clustering PCA + KMeans")
ax.grid(alpha=0.3)
plt.savefig("outputs/clustering.png", dpi=150)
print("✓ clustering.png")

# --- 2. MARKOWITZ ---
n = len(rendements.columns)
cov, mu = rendements.cov() * 252, rendements.mean() * 252
portfolios = [np.random.dirichlet(np.ones(n)) for _ in range(3000)]
vols = [np.sqrt(w @ cov @ w) * 100 for w in portfolios]
rnds = [(mu * w).sum() * 100 for w in portfolios]
sharpes = [r/v for r, v in zip(rnds, vols)]
best = np.argmax(sharpes)

fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(vols, rnds, c=sharpes, cmap="viridis", alpha=0.4, s=8)
ax.scatter(vols[best], rnds[best], c="r", s=150, label="Optimal")
plt.colorbar(sc, label="Sharpe")
ax.set_xlabel("Volatilité (%)"), ax.set_ylabel("Rendement (%)")
ax.set_title("Frontière efficiente — Markowitz")
ax.legend(), ax.grid(alpha=0.3)
plt.savefig("outputs/markowitz.png", dpi=150)
print("✓ markowitz.png")

# --- 3. VaR MONTE CARLO ---
w_opt = portfolios[best]
sims = np.random.normal(
    (rendements.mean() * w_opt).sum(),
    np.sqrt(w_opt @ rendements.cov() @ w_opt),
    10000
)
var_95 = np.percentile(sims, 5)

fig, ax = plt.subplots(figsize=(8, 6))
ax.hist(sims, bins=80, color="b", alpha=0.6)
ax.axvline(var_95, color="r", lw=2, label=f"VaR 95% : {var_95*100:.2f}%/jour")
ax.set_title("VaR Monte Carlo — Portefeuille optimal")
ax.legend(), ax.grid(alpha=0.3)
plt.savefig("outputs/var_mc.png", dpi=150)
print(f"✓ var_mc.png — VaR 95% : {var_95*100:.2f}%")

# --- 4. SMILE DE VOLATILITÉ ---
stock = yf.Ticker("AAPL")
S = stock.history(period="1d")["Close"].iloc[-1]
expiry = stock.options[2]
calls = stock.option_chain(expiry).calls
T = (pd.to_datetime(expiry) - pd.Timestamp.now()).days / 365
calls = calls[calls["lastPrice"] > 0].copy()
calls["iv"] = calls.apply(
    lambda row: implied_volatility(row["lastPrice"], S, row["strike"], T, r=0.05), axis=1
)
calls["moneyness"] = calls["strike"] / S
calls = calls.dropna(subset=["iv"])
calls = calls[calls["iv"] > 0]

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(calls["moneyness"], calls["iv"] * 100, "o-", color="m", lw=2)
ax.axvline(1, color="k", linestyle="--", label="ATM")
ax.set_title(f"Smile de volatilité — AAPL ({expiry})")
ax.set_xlabel("Moneyness (K/S)"), ax.set_ylabel("Vol implicite (%)")
ax.legend(), ax.grid(alpha=0.3)
plt.savefig("outputs/smile_vol.png", dpi=150)
print("✓ smile_vol.png")