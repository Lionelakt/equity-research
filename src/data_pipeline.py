import yfinance as yf
import pandas as pd
import sqlalchemy as sa
from datetime import datetime
import os

# --- CONFIGURATION ---
DB_PATH = "data/equity_research.db"          # chemin vers la base SQLite
START_DATE = "2019-01-01"
END_DATE = "2024-01-01"

# Liste réduite pour commencer — on testera avec 10 actions
TICKERS = [
    "AAPL", "GOOG", "MSFT", "TSLA", "AMZN",
    "JPM", "GS", "BAC", "XOM", "JNJ"
]

def create_engine():
    """Crée la connexion à la base SQLite; porte d'entrée vers la base
    à passer à toute fonction qui doit lire/écrire dans SQLite."""
    os.makedirs("data", exist_ok=True)
    engine = sa.create_engine(f"sqlite:///{DB_PATH}")
    return engine

def download_prices(tickers, start, end):
    """Télécharge les prix de clôture depuis Yahoo Finance"""
    print(f"Téléchargement de {len(tickers)} actions...")
    
    # yfinance télécharge tout en une fois
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)
    
    # On garde seulement les prix de clôture
    prices = raw["Close"]
    
    # Format wide → long, standard pour les bases de données relationnelles
    prices = prices.reset_index().melt(
        id_vars="Date",
        var_name="ticker",
        value_name="close"
    )
    
    # Nettoyer
    prices = prices.dropna(subset=["close"])
    prices["Date"] = pd.to_datetime(prices["Date"])
    prices.columns = ["date", "ticker", "close"]
    prices.drop_duplicates(inplace=True)
    print(f"✓ {len(prices)} lignes téléchargées")
    
    return prices

def store_to_db(df, table_name, engine):
    """Stocke un DataFrame dans la base SQLite"""
    df.to_sql(
        name=table_name,        # nom de la table dans SQLite
        con=engine,             # connexion à la base
        if_exists="replace",    # remplace la table si elle existe déjà
        index=False             # ne pas stocker l'index Pandas
    )
    print(f"✓ Table '{table_name}' stockée ({len(df)} lignes)") # '{table_name}' pour sqlite


def run_pipeline():
    """Fonction principale — orchestre tout le pipeline"""
    engine = create_engine()
    
    # 1. Télécharger les prix
    prices = download_prices(TICKERS, START_DATE, END_DATE)
    
    # 2. Stocker en base
    store_to_db(prices, "prices", engine)
    
    print("\n✓ Pipeline terminé !")
    print(f"Base de données : {DB_PATH}")
    print('Dimensions :', prices.shape)
    print('Colonnes :', prices.columns.tolist())
    print("Head", prices.head())
    print("Description", prices.describe())
    print("Informations", prices.info())
    print('Prix négatifs ou nuls :', prices[prices["close"] <= 0].shape[0])
    return engine


# Point d'entrée
if __name__ == "__main__":
    engine = run_pipeline()