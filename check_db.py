import sqlite3

conn = sqlite3.connect("data/equity_research.db")
cursor = conn.cursor()

# Lister toutes les tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
print(cursor.fetchall())

# Voir les 5 premières lignes de metrics
cursor.execute("SELECT * FROM metrics LIMIT 5")
print(cursor.fetchall())

conn.close()