import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        try:
            import streamlit as st
            database_url = st.secrets["DATABASE_URL"]
        except Exception:
            raise ValueError("DATABASE_URL not found!")

    return psycopg2.connect(database_url)


def create_table():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS news (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                title TEXT,
                description TEXT,
                source TEXT,
                published_at TEXT,
                url TEXT,
                sentiment_score DOUBLE PRECISION,
                sentiment TEXT
            )
        """)

        cursor.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_news_url_unique
            ON news(url)
            WHERE url IS NOT NULL AND url != ''
        """)

        connection.commit()
        cursor.close()

    finally:
        connection.close()


def save_news(df):
    connection = get_connection()

    try:
        cursor = connection.cursor()

        for _, row in df.iterrows():
            cursor.execute("""
                INSERT INTO news
                (title, description, source, published_at, url,
                 sentiment_score, sentiment)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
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
        cursor.close()

    finally:
        connection.close()