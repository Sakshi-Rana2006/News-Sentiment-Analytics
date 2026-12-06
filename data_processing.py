import pandas as pd


def process_news(articles):
    news_data = []

    for article in articles:
        news_data.append({
            "title": article.get("title"),
            "description": article.get("description"),
            "source": article.get("source", {}).get("name"),
            "published_at": article.get("publishedAt"),
            "url": article.get("url")
        })

    df = pd.DataFrame(news_data)

    # Remove news with missing titles
    df = df.dropna(subset=["title"])

    # Remove duplicate news
    df = df.drop_duplicates(subset=["title"])

    # Convert date into proper datetime format
    df["published_at"] = pd.to_datetime(
        df["published_at"],
        errors="coerce"
    )

    return df