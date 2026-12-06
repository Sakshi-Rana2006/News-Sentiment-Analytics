import requests

from data_processing import process_news
from sentiment import analyze_sentiment
from database import create_table, save_news
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NEWS_API_KEY")
if not API_KEY:
    try:
        import streamlit as st
        API_KEY = st.secrets["NEWS_API_KEY"]
    except Exception:
        API_KEY = None
URL = "https://newsapi.org/v2/everything"


def fetch_and_save_news():

    params = {
        "q": "technology OR business OR science OR politics",
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 50,
        "apiKey": API_KEY
    }

    create_table()

    try:
        response = requests.get(URL, params=params, timeout=20)
        response.raise_for_status()

        data = response.json()

        if data.get("status") != "ok":
            print("API Error:", data.get("message"))
            return

        articles = data.get("articles", [])

        if not articles:
            print("No news articles found.")
            return

        df = process_news(articles)

        if df.empty:
            print("No valid news articles found.")
            return

        df["text"] = (
            df["title"].fillna("")
            + " "
            + df["description"].fillna("")
        )

        df["sentiment_score"], df["sentiment"] = zip(
            *df["text"].apply(analyze_sentiment)
        )

        save_news(df)

        print("News fetched successfully!")
        print("News database updated successfully!")

    except requests.RequestException as error:
        print("Network/API error:", error)


if __name__ == "__main__":
    fetch_and_save_news()