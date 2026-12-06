import sqlite3
import pandas as pd
from database import create_table, save_news

# Step 1: Read existing SQLite data
sqlite_connection = sqlite3.connect("data/news.db")

df = pd.read_sql_query(
    "SELECT * FROM news",
    sqlite_connection
)

sqlite_connection.close()

print("Total records in SQLite:", len(df))

# Step 2: Create table in Neon PostgreSQL
create_table()

# Step 3: Remove old IDs (Neon will generate new IDs)
df = df.drop(columns=["id"], errors="ignore")

# Step 4: Transfer data to Neon
save_news(df)

print("Data successfully migrated to Neon PostgreSQL!")