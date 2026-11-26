
import sqlite3
from pathlib import Path

import pandas as pd

# Project folders
project_dir = Path(__file__).resolve().parent.parent
csv_path = project_dir / "Data-raw" / "Telco-Customer-Churn-Cleaned.csv"
db_path = project_dir / "Sql" / "customer_churn.db"

# Load the cleaned dataset
df = pd.read_csv(csv_path)

# Create the database and import customers
with sqlite3.connect(db_path) as conn:
    df.to_sql(
        "customers",
        conn,
        if_exists="replace",
        index=False
    )

    count = conn.execute(
        "SELECT COUNT(*) FROM customers"
    ).fetchone()[0]

print("Database created successfully!")
print(f"Total customers imported: {count}")
print(f"Database location: {db_path}")
