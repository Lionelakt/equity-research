import pandas as pd
import numpy as np
import sqlalchemy as sa
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# --- CHARGEMENT ---

def load_data(engine):
    """Charge et prépare les données pour le ML"""
    prices = pd.read_sql("SELECT * FROM prices ORDER BY ticker, date", engine)
    metrics = pd.read_sql("SELECT * FROM metrics", engine)
    
    prices["date"] = pd.to_datetime(prices["date"])
    prices_wide = prices.pivot_table(
        values="close",
        index="date",
        columns="ticker"
    )
    rendements = prices_wide.pct_change().dropna()
    
    print(f"✓ {len(rendements)} jours de rendements, {len(metrics)} tickers")
    print(metrics[["ticker", "sharpe", "beta", "momentum"]].to_string(index=False))
    
    return rendements, metrics


def prepare_features_temporal(prices):
    """Features glissantes par jour × action — ~12 500 observations"""
    df = prices.copy()
    df = df.sort_values(["ticker", "date"])  # ordre chronologique indispensable
    
    df["ret_1d"]    = df.groupby("ticker")["close"].pct_change()
    df["ret_5d"]    = df.groupby("ticker")["close"].pct_change(5)
    df["ret_20d"]   = df.groupby("ticker")["close"].pct_change(20)
    df["vol_20d"]   = df.groupby("ticker")["ret_1d"].transform(
                         lambda x: x.rolling(20).std() * np.sqrt(252))
    df["mm20"]      = df.groupby("ticker")["close"].transform(
                         lambda x: x.rolling(20).mean())
    df["signal_mm"] = (df["close"] > df["mm20"]).astype(int)
    
    # Cible — le prix monte-t-il demain ?
    df["target"] = (df.groupby("ticker")["close"]
                      .shift(-1) > df["close"]).astype(int)
    
    feature_cols = ["ret_1d", "ret_5d", "ret_20d", "vol_20d", "signal_mm"]
    df = df.dropna(subset=feature_cols + ["target"])
    
    X = df[feature_cols]
    y = df["target"]
    
    print(f"✓ {len(df)} observations, {len(feature_cols)} features")
    print(f"  Cible : {y.value_counts().to_dict()}")  # détecter déséquilibre de classes
    
    return X, y, feature_cols


def run_models(X, y, feature_cols):
    """Entraîne et compare les modèles — TimeSeriesSplit (5 folds)"""
    
    # Convertir en numpy — uniforme pour numpy et sklearn
    X_arr = X.values
    y_arr = y.values
    
    # Normalisation — fit sur tout X (on normalise avant le split pour simplifier)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arr)
    
    models = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree":       DecisionTreeClassifier(max_depth=4),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost":             XGBClassifier(n_estimators=100, random_state=42)
    }
    
    # TimeSeriesSplit — respecte l'ordre chronologique
    # 5 folds : train grandit à chaque fold, test toujours dans le futur
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}
    
    for name, model in models.items():
        # Régression logistique → données normalisées
        # Arbres/XGBoost → données brutes (insensibles à l'échelle)
        X_use = X_scaled if name == "Logistic Regression" else X_arr
        accs = []
        
        for train_idx, test_idx in tscv.split(X_use):
            X_train, X_test = X_use[train_idx], X_use[test_idx]
            y_train, y_test = y_arr[train_idx], y_arr[test_idx]
            
            model.fit(X_train, y_train)
            acc = (model.predict(X_test) == y_test).mean()
            accs.append(acc)
        
        mean_acc = round(np.mean(accs), 3)
        std_acc  = round(np.std(accs), 3)
        results[name] = {"model": model, "accuracy": mean_acc}
        print(f"{name:25s} — Accuracy CV: {mean_acc:.3f} (±{std_acc:.3f})")
    
    return results


def run_clustering(rendements):
    """PCA + KMeans sur les rendements journaliers"""
    
    X = rendements.T  # (10 tickers, 1257 jours) — chaque ticker = une observation
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA — réduire 1257 dimensions → 2 pour visualisation
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Variance expliquée par 2 composantes : {pca.explained_variance_ratio_.sum():.1%}")
    
    # KMeans — 3 clusters, n_init=10 pour robustesse
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_pca)
    
    cluster_df = pd.DataFrame({
        "ticker":  rendements.columns,
        "cluster": clusters,
        "pca1":    X_pca[:, 0],
        "pca2":    X_pca[:, 1]
    })
    
    print(cluster_df[["ticker", "cluster"]].to_string(index=False))
    return cluster_df


def run_ml(engine):
    """Orchestre tout le pipeline ML"""
    
    print("=== CHARGEMENT ===")
    rendements, metrics = load_data(engine)
    
    print("\n=== FEATURES TEMPORELLES ===")
    prices_raw = pd.read_sql("SELECT * FROM prices ORDER BY ticker, date", engine)
    prices_raw["date"] = pd.to_datetime(prices_raw["date"])
    X, y, feature_cols = prepare_features_temporal(prices_raw)
    
    print("\n=== MODÈLES (TimeSeriesSplit 5 folds) ===")
    results = run_models(X, y, feature_cols)
    
    print("\n=== RÉGRESSION LINÉAIRE OLS (statsmodels) ===")
    # Analyse cross-sectionnelle — expliquer le rendement annualisé par ticker
    y_reg = metrics["rendement_annualise"]
    X_reg = sm.add_constant(metrics[["beta", "momentum", "volatilite_annualisee"]].fillna(0))
    model_ols = sm.OLS(y_reg, X_reg).fit()
    print(model_ols.summary())
    
    print("\n=== CLUSTERING PCA + KMeans ===")
    cluster_df = run_clustering(rendements)
    
    return results, model_ols, cluster_df


if __name__ == "__main__":
    from data_pipeline import create_engine
    engine = create_engine()
    results, model_ols, cluster_df = run_ml(engine)