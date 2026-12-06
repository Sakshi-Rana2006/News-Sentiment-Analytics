import sqlite3
import os

DB_PATH = "data/news.db"


def create_table():
    # Create data folder if it doesn't exist
    os.makedirs("data", exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    # Create news table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS news (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            description TEXT,
            source TEXT,
            published_at TEXT,
            url TEXT,
            sentiment_score REAL,
            sentiment TEXT
        )
    """)

    # Remove duplicate URLs, keeping the oldest record
    cursor.execute("""
        DELETE FROM news
        WHERE url IS NOT NULL
          AND url != ''
          AND id NOT IN (
              SELECT MIN(id)
              FROM news
              WHERE url IS NOT NULL AND url != ''
              GROUP BY url
          )
    """)

    # Prevent duplicate URLs in future
    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_news_url_unique
        ON news(url)
        WHERE url IS NOT NULL AND url != ''
    """)

    connection.commit()
    connection.close()


def save_news(df):
    connection = sqlite3.connect(DB_PATH)

    try:
        for _, row in df.iterrows():
            connection.execute("""
                INSERT INTO news
                (title, description, source, published_at, url,
                 sentiment_score, sentiment)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT DO NOTHING
            """, (
                row["title"],
                row["description"],
                row["source"],
                str(row["published_at"]),
                row["url"],
                row["sentiment_score"],
                row["sentiment"]
            ))

        connection.commit()

    finally:
        connection.close()