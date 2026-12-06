import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
from streamlit_autorefresh import st_autorefresh
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
# Page settings
st.set_page_config(
    page_title="News Sentiment Analytics",
    page_icon="📰",
    layout="wide"
)

# ---------------- PASTEL LIGHT THEME ----------------
st.markdown("""
<style>
    :root {
        --bg: #fbfaf8;
        --ink: #3f4148;
        --muted: #777985;
    }
    .stApp { background: var(--bg); color: var(--ink); }
    [data-testid="stSidebar"] { background: #f3f0f5; }
    [data-testid="stHeader"] { background: rgba(251,250,248,0.85); }
    h1, h2, h3 { color: #41414a; letter-spacing: -0.3px; }
    h1 { font-weight: 750; }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #eee9e8;
        padding: 16px 18px;
        border-radius: 14px;
        box-shadow: 0 2px 10px rgba(80, 70, 70, 0.045);
    }
    [data-testid="stMetricLabel"] { color: #777985; }
    [data-testid="stMetricValue"] { color: #41414a; }
    [data-testid="stTabs"] button {
        border-radius: 10px 10px 0 0;
        padding: 10px 16px;
        font-weight: 600;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid #eee9e8;
        border-radius: 12px;
        overflow: hidden;
    }
    .stButton > button, .stDownloadButton > button, .stLinkButton > a {
        border-radius: 10px;
        border: 1px solid #e7dfe5;
    }
    div[data-testid="stAlert"] { border-radius: 12px; }
    .block-container { padding-top: 1.8rem; padding-bottom: 3rem; }
</style>
""", unsafe_allow_html=True)

# Auto refresh
st_autorefresh(
    interval=60 * 1000,
    key="dashboard_auto_refresh"
)
# Dashboard title
st.title("📰 Real-Time News Sentiment Analytics")
from datetime import datetime
import pytz

india = pytz.timezone("Asia/Kolkata")
current_time = datetime.now(india)

st.caption(
    f"🕒 Dashboard Last Refreshed: "
    f"{current_time.strftime('%d %B %Y, %I:%M:%S %p')}"
)

# Connect to Neon PostgreSQL database
from database import get_connection

connection = get_connection()

# Read news from database
df = pd.read_sql_query(
    "SELECT * FROM news",
    connection
)

connection.close()
# Date-wise News Filter

# ---------------- DATE FILTER ----------------

df["published_at"] = pd.to_datetime(
    df["published_at"],
    errors="coerce",
    utc=True
)

df["published_at"] = df["published_at"].dt.tz_convert(
    "Asia/Kolkata"
)

# Keep original data before filtering
all_news_df = df.copy()

st.sidebar.subheader("📅 Date Filter")

date_filter = st.sidebar.selectbox(
    "Select News Period",
    ["All News", "Today", "Last 7 Days", "Last 30 Days"]
)

now = pd.Timestamp.now(tz="Asia/Kolkata")

if date_filter == "Today":
    start_date = now.normalize()

elif date_filter == "Last 7 Days":
    start_date = now - pd.Timedelta(days=7)

elif date_filter == "Last 30 Days":
    start_date = now - pd.Timedelta(days=30)

else:
    start_date = None

if start_date is not None:

    df = df[
        (df["published_at"] >= start_date) &
        (df["published_at"] <= now)
    ].copy()

# Display filter information
st.sidebar.caption(f"Matching Articles: {len(df)}")

if not all_news_df.empty:

    st.sidebar.caption(
        f"Oldest News: {all_news_df['published_at'].min().strftime('%d %b %Y')}"
    )

    st.sidebar.caption(
        f"Latest News: {all_news_df['published_at'].max().strftime('%d %b %Y')}"
    )

# Consistent pastel chart palette
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#A8C7E7", "#F2B7B5", "#B9D9C5", "#D7C6E8", "#F4D89A", "#BFD8D2"]


overview_tab, trends_tab, explorer_tab, lab_tab = st.tabs([
    "📊 Overview",
    "📈 Trends & Topics",
    "📰 News Explorer",
    "🧠 Sentiment Lab"
])

with overview_tab:

    st.write("Showing News:", len(df))
    # Download filtered news
    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download News as CSV",
        data=csv_data,
        file_name="news_sentiment_report.csv",
        mime="text/csv"
    )
    # Sentiment percentage calculation

    total = len(df)

    if total > 0:
        positive_percent = (len(df[df["sentiment"] == "Positive"]) / total) * 100
        negative_percent = (len(df[df["sentiment"] == "Negative"]) / total) * 100
        neutral_percent = (len(df[df["sentiment"] == "Neutral"]) / total) * 100
    else:
        positive_percent = 0
        negative_percent = 0
        neutral_percent = 0
    # ---------------- KPI CARDS ----------------

    total_news = len(df)

    positive_news = len(df[df["sentiment"] == "Positive"])
    neutral_news = len(df[df["sentiment"] == "Neutral"])
    negative_news = len(df[df["sentiment"] == "Negative"])


    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📰 Total News", total_news)

    with col2:
        st.metric("😊 Positive", positive_news)

    with col3:
        st.metric("😐 Neutral", neutral_news)

    with col4:
        st.metric("😞 Negative", negative_news)

    st.subheader("📈 Sentiment Distribution (%)")

    col1, col2, col3 = st.columns(3)

    col1.metric("Positive News", f"{positive_percent:.1f}%")
    col2.metric("Negative News", f"{negative_percent:.1f}%")
    col3.metric("Neutral News", f"{neutral_percent:.1f}%")

    # ---------------- SENTIMENT CHART ----------------

    st.subheader("📊 Sentiment Distribution")


    sentiment_counts = (
        df["sentiment"]
        .value_counts()
        .reset_index()
    )

    sentiment_counts.columns = ["Sentiment", "Count"]


    fig = px.pie(
        sentiment_counts,
        names="Sentiment",
        values="Count",
        title="News Sentiment Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)


    # ---------------- LATEST NEWS ----------------

    st.subheader("📰 Latest News")


    st.dataframe(
        df[
            [
                "title",
                "source",
                "published_at",
                "sentiment_score",
                "sentiment"
            ]
        ],
        use_container_width=True
    )
    # ---------------- SENTIMENT TREND ----------------

    st.subheader("📈 Sentiment Trend Over Time")

    # Convert published_at into datetime
    df["published_at"] = pd.to_datetime(
        df["published_at"],
        errors="coerce"
    )

    # Remove rows where date is missing
    trend_df = df.dropna(subset=["published_at"]).copy()

    # Extract date
    trend_df["date"] = trend_df["published_at"].dt.date

    # Count sentiments for each date
    trend_data = (
        trend_df
        .groupby(["date", "sentiment"])
        .size()
        .reset_index(name="count")
    )

    # Create line chart
    trend_fig = px.line(
        trend_data,
        x="date",
        y="count",
        color="sentiment",
        markers=True,
        title="Daily News Sentiment Trend"
    )

    st.plotly_chart(
        trend_fig,
        use_container_width=True
    )
    # ---------------- SOURCE-WISE ANALYSIS ----------------

    st.subheader("📊 News by Source")

    source_data = (
        df["source"]
        .value_counts()
        .reset_index()
    )

    source_data.columns = ["Source", "Count"]

    source_fig = px.bar(
        source_data,
        x="Source",
        y="Count",
        title="Number of News Articles by Source",
        text="Count"
    )

    st.plotly_chart(
        source_fig,
        use_container_width=True
    )
    # Top 10 News Sources

    st.subheader("🏆 Top 10 News Sources")

    top_sources = (
        df["source"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_sources.columns = ["Source", "Total Articles"]

    fig = px.bar(
        top_sources,
        x="Total Articles",
        y="Source",
        orientation="h",
        title="Top 10 Sources by News Coverage",
        text="Total Articles"
    )

    st.plotly_chart(fig, use_container_width=True)

with trends_tab:

    # ---------------- WORD CLOUD ----------------

    # ---------------- PROFESSIONAL WORD CLOUD ----------------

    st.subheader("☁️ Trending News Keywords")

    st.caption(
        "Visual analysis of frequently occurring keywords "
        "across collected news headlines and descriptions."
    )

    if not df.empty:

        # Combine headlines and descriptions
        titles = df["title"].fillna("").astype(str)

        if "description" in df.columns:
            descriptions = df["description"].fillna("").astype(str)
            text_data = " ".join(titles + " " + descriptions)
        else:
            text_data = " ".join(titles)

        # Remove URLs and unnecessary characters
        text_data = re.sub(r"http\S+|www\S+", "", text_data)
        text_data = re.sub(r"[^a-zA-Z\s]", " ", text_data)

        # Remove common and less meaningful words
        custom_stopwords = STOPWORDS.union({
            "says", "said", "new", "one", "two",
            "year", "years", "also", "first",
            "last", "now", "get", "make",
            "made", "according", "could", "would",
            "may", "must", "will", "many"
        })

        if text_data.strip():

            wordcloud = WordCloud(
                width=1400,
                height=600,
                background_color="#fbfaf8",
                stopwords=custom_stopwords,
                max_words=60,
                min_font_size=12,
                max_font_size=110,
                colormap="Pastel1",
                collocations=False,
                random_state=42
            ).generate(text_data)

            fig, ax = plt.subplots(figsize=(14, 6))

            ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")

            fig.patch.set_facecolor("#101827")

            st.pyplot(fig, use_container_width=True)

            plt.close(fig)

        else:
            st.info("Not enough text available to generate Word Cloud.")

    else:
        st.warning("No news available for Word Cloud.")
        # ---------------- AUTOMATED NEWS INSIGHTS ----------------

    st.subheader("🤖 Automated News Insights")

    if not df.empty:

        total_news = len(df)

        sentiment_counts = df["sentiment"].value_counts()

        positive_count = sentiment_counts.get("Positive", 0)
        negative_count = sentiment_counts.get("Negative", 0)
        neutral_count = sentiment_counts.get("Neutral", 0)

        positive_percentage = (positive_count / total_news) * 100
        negative_percentage = (negative_count / total_news) * 100
        neutral_percentage = (neutral_count / total_news) * 100

        col1, col2, col3 = st.columns(3)

        col1.metric("Positive News", f"{positive_percentage:.1f}%")
        col2.metric("Negative News", f"{negative_percentage:.1f}%")
        col3.metric("Neutral News", f"{neutral_percentage:.1f}%")

        dominant_sentiment = sentiment_counts.idxmax()

        st.info(
            f"Out of {total_news} collected articles, "
            f"{dominant_sentiment} sentiment is dominant "
            f"with {sentiment_counts.max()} articles."
        )

        if positive_count > negative_count:
            st.success("Positive news coverage is higher than negative news coverage.")

        elif negative_count > positive_count:
            st.warning("Negative news coverage is higher than positive news coverage.")

        else:
            st.info("Positive and negative news coverage is equal.")

    else:
        st.warning("No news data available for generating insights.")

    st.subheader("📉 Sentiment Shift Detection")

    st.caption(
        "Track how positive, negative and neutral news coverage "
        "changes over time."
    )

    if not df.empty:

        trend_df = df.copy()

        trend_df["published_at"] = pd.to_datetime(
            trend_df["published_at"],
            errors="coerce",
            utc=True
        )

        trend_df = trend_df.dropna(
            subset=["published_at", "sentiment"]
        )

        trend_df["Date"] = (
            trend_df["published_at"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.date
        )

        sentiment_trend = (
            trend_df.groupby(["Date", "sentiment"])
            .size()
            .reset_index(name="News Count")
        )

        pivot_df = sentiment_trend.pivot(
            index="Date",
            columns="sentiment",
            values="News Count"
        ).fillna(0)

        # Calculate percentages
        percentage_df = pivot_df.div(
            pivot_df.sum(axis=1), axis=0
        ) * 100

        percentage_df = percentage_df.reset_index()

        percentage_columns = [
            col for col in ["Positive", "Negative", "Neutral"]
            if col in percentage_df.columns
        ]

        if not percentage_df.empty:

            fig = px.line(
                percentage_df,
                x="Date",
                y=percentage_columns,
                markers=True,
                title="Daily Sentiment Percentage Trend",
                labels={
                    "value": "Sentiment Percentage (%)",
                    "variable": "Sentiment"
                }
            )

            fig.update_layout(
                hovermode="x unified",
                yaxis_range=[0, 100]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Detect sentiment shift
            if len(percentage_df) >= 2:

                latest = percentage_df.iloc[-1]
                previous = percentage_df.iloc[-2]

                st.markdown("### 🔍 Latest Sentiment Changes")

                col1, col2, col3 = st.columns(3)

                for col, sentiment in zip(
                    [col1, col2, col3],
                    ["Positive", "Negative", "Neutral"]
                ):

                    if sentiment in percentage_columns:

                        change = (
                            latest[sentiment] - previous[sentiment]
                        )

                        col.metric(
                            sentiment,
                            f"{latest[sentiment]:.1f}%",
                            f"{change:+.1f}%"
                        )

        else:
            st.info("Not enough data for sentiment trend analysis.")

    else:
        st.warning("No news data available.")
        # ---------------- TRENDING TOPIC DETECTOR ----------------

    st.subheader("🔥 Trending Topics Detector")

    st.caption(
        "Identify frequently discussed topics from collected news articles."
    )

    if not df.empty:

        # Combine headlines and descriptions
        headlines = df["title"].fillna("").astype(str)

        if "description" in df.columns:
            descriptions = df["description"].fillna("").astype(str)
            text_data = " ".join(headlines + " " + descriptions)
        else:
            text_data = " ".join(headlines)

        # Convert text to lowercase
        text_data = text_data.lower()

        # Extract words
        words = re.findall(r'\b[a-z]{3,}\b', text_data)

        # Remove common words
        stopwords = {
            "the", "and", "for", "that", "with",
            "this", "from", "are", "was", "has",
            "have", "will", "about", "after",
            "before", "their", "they", "been",
            "were", "into", "more", "than",
            "says", "said", "new", "year",
            "today", "could", "would", "also"
        }

        filtered_words = [
            word for word in words
            if word not in stopwords
        ]

        # Count keywords
        word_counts = Counter(filtered_words)

        top_topics = word_counts.most_common(10)

        if top_topics:

            topics_df = pd.DataFrame(
                top_topics,
                columns=["Topic", "Frequency"]
            )

            col1, col2 = st.columns([2, 1])

            with col1:

                fig = px.bar(
                    topics_df,
                    x="Frequency",
                    y="Topic",
                    orientation="h",
                    title="Top 10 Trending Keywords",
                    text="Frequency"
                )

                fig.update_layout(
                    yaxis={"categoryorder": "total ascending"}
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                st.markdown("### 🏆 Top Topic")

                st.metric(
                    "Most Discussed Keyword",
                    topics_df.iloc[0]["Topic"].title()
                )

                st.metric(
                    "Keyword Frequency",
                    int(topics_df.iloc[0]["Frequency"])
                )

            st.dataframe(
                topics_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No trending keywords found.")

    else:
        st.warning("No news data available.")

    # ---------------- TOPIC-WISE SENTIMENT ANALYSIS ----------------

    st.subheader("📊 Topic-wise Sentiment Analysis")

    # Select a topic keyword
    topic_input = st.text_input(
        "Enter a topic to analyze:",
        placeholder="Example: AI, technology, politics..."
    )

    if topic_input:

        # Search topic in news titles and descriptions
        topic_mask = (
            df["title"].fillna("").str.contains(
                topic_input, case=False, na=False
            )
            |
            df["description"].fillna("").str.contains(
                topic_input, case=False, na=False
            )
        )

        topic_df = df[topic_mask].copy()

        if not topic_df.empty:

            st.write(
                f"**{len(topic_df)} news articles found "
                f"for '{topic_input}'**"
            )

            # Count sentiment categories
            topic_sentiment = (
                topic_df["sentiment"]
                .value_counts()
                .reindex(
                    ["Positive", "Neutral", "Negative"],
                    fill_value=0
                )
                .reset_index()
            )

            topic_sentiment.columns = ["Sentiment", "Count"]

            # Display chart
            topic_fig = px.bar(
                topic_sentiment,
                x="Sentiment",
                y="Count",
                color="Sentiment",
                text="Count",
                title=f"Sentiment Analysis for {topic_input}"
            )

            st.plotly_chart(
                topic_fig,
                use_container_width=True
            )

            # Display matching news
            st.dataframe(
                topic_df[
                    [
                        "title",
                        "source",
                        "sentiment_score",
                        "sentiment"
                    ]
                ],
                use_container_width=True
            )

        else:
            st.info(
                f"No news articles found for '{topic_input}'. "
                "Try another keyword."
            )
            # ---------------- HISTORICAL SENTIMENT ANALYSIS ----------------

    st.subheader("📅 Historical Sentiment Analysis")

    # Convert publication date into datetime
    df["published_at"] = pd.to_datetime(
        df["published_at"],
        errors="coerce",
        utc=True
    )

    # Keep valid dates
    history_df = df.dropna(subset=["published_at"]).copy()

    if not history_df.empty:

        # Extract date
        history_df["date"] = history_df["published_at"].dt.date

        # Count sentiment by date
        history_data = (
            history_df.groupby(["date", "sentiment"])
            .size()
            .reset_index(name="count")
        )

        # Create historical chart
        history_fig = px.bar(
            history_data,
            x="date",
            y="count",
            color="sentiment",
            barmode="group",
            title="Historical Sentiment Comparison",
            labels={
                "date": "Date",
                "count": "Number of News Articles",
                "sentiment": "Sentiment"
            }
        )

        st.plotly_chart(
            history_fig,
            use_container_width=True
        )

        # Display historical records
        st.subheader("📋 Historical Sentiment Records")

        history_table = history_data.pivot(
            index="date",
            columns="sentiment",
            values="count"
        ).fillna(0).reset_index()

        st.dataframe(
            history_table,
            use_container_width=True
        )

    else:
        st.info("No historical news data is available yet.")

with explorer_tab:

        # ---------------- NEWS DETAIL VIEW ----------------

    st.subheader("🔍 Explore News Details")

    st.caption("Select an article to explore its complete information.")

    if not df.empty:

        available_news = df.dropna(subset=["title"]).copy()

        if not available_news.empty:

            selected_news = st.selectbox(
                "Select a News Article",
                available_news["title"].unique(),
                key="news_detail_select"
            )

            news_details = available_news[
                available_news["title"] == selected_news
            ].iloc[0]

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 📰 Article Information")
                st.write("**Source:**", news_details["source"])
                st.write("**Sentiment:**", news_details["sentiment"])

            with col2:
                st.markdown("### 📅 Publication Details")
                st.write("**Published At:**", news_details["published_at"])

            st.markdown("### 📝 Description")
            st.write(news_details["description"] or "Description not available.")

            st.markdown("### 🔗 Read Full Article")

            if pd.notna(news_details["url"]):
                st.link_button("Open News Article", news_details["url"])

        else:
            st.info("No news articles available.")

    else:
        st.warning("No news data available.")
        # ---------------- SIMILAR NEWS DETECTION ----------------

    st.subheader("🔎 Similar News Detection")

    st.caption(
        "Identify similar news stories published by different sources "
        "using TF-IDF and Cosine Similarity."
    )

    if len(df) >= 2:

        news_df = df.dropna(subset=["title"]).copy()

        news_df["title"] = news_df["title"].astype(str)

        # Combine title and description
        news_df["combined_text"] = (
            news_df["title"] + " " +
            news_df["description"].fillna("").astype(str)
        )

        # Similarity threshold
        threshold = st.slider(
            "Similarity Threshold (%)",
            min_value=30,
            max_value=95,
            value=60,
            step=5
        )

        try:

            # Convert news text into TF-IDF vectors
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )

            tfidf_matrix = vectorizer.fit_transform(
                news_df["combined_text"]
            )

            # Calculate cosine similarity
            similarity_matrix = cosine_similarity(tfidf_matrix)

            similar_pairs = []

            for i in range(len(news_df)):

                for j in range(i + 1, len(news_df)):

                    similarity_score = similarity_matrix[i][j] * 100

                    if similarity_score >= threshold:

                        similar_pairs.append({
                            "News 1": news_df.iloc[i]["title"],
                            "Source 1": news_df.iloc[i]["source"],
                            "Sentiment 1": news_df.iloc[i]["sentiment"],
                            "News 2": news_df.iloc[j]["title"],
                            "Source 2": news_df.iloc[j]["source"],
                            "Sentiment 2": news_df.iloc[j]["sentiment"],
                            "Similarity (%)": round(similarity_score, 2)
                        })

            if similar_pairs:

                result_df = pd.DataFrame(similar_pairs)

                result_df = result_df.sort_values(
                    by="Similarity (%)",
                    ascending=False
                )

                st.success(
                    f"Found {len(result_df)} similar news pairs."
                )

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.metric(
                    "Highest Similarity",
                    f"{result_df['Similarity (%)'].max()}%"
                )

            else:

                st.info(
                    "No similar news stories found at this threshold. "
                    "Try lowering the similarity threshold."
                )

        except ValueError:

            st.warning(
                "Not enough meaningful text available for similarity analysis."
            )

    else:

        st.info("At least two news articles are required.")

    # ---------------- SEARCH & FILTERS ----------------

    st.subheader("🔎 Search & Filter News")

    # Search box
    search_text = st.text_input(
        "Search news by title:",
        placeholder="Enter a keyword..."
    )

    # Sentiment filter
    sentiment_filter = st.multiselect(
        "Filter by Sentiment:",
        options=["Positive", "Neutral", "Negative"],
        default=[]
    )

    # Source filter
    source_options = df["source"].dropna().unique().tolist()

    source_filter = st.multiselect(
        "Filter by Source:",
        options=source_options,
        default=[]
    )

    # Apply filters
    filtered_df = df.copy()

    # Search filter
    if search_text:
        filtered_df = filtered_df[
            filtered_df["title"].str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    # Sentiment filter
    if sentiment_filter:
        filtered_df = filtered_df[
            filtered_df["sentiment"].isin(sentiment_filter)
        ]

    # Source filter
    if source_filter:
        filtered_df = filtered_df[
            filtered_df["source"].isin(source_filter)
        ]


    # Show filtered results
    st.write(f"**{len(filtered_df)} news articles found**")

    st.dataframe(
        filtered_df[
            [
                "title",
                "source",
                "published_at",
                "sentiment_score",
                "sentiment"
            ]
        ],
        use_container_width=True
    )

with lab_tab:

        # ---------------- SENTIMENT ALERT SYSTEM ----------------

    st.subheader("🚨 Sentiment Alert System")

    st.caption(
        "Monitor sentiment distribution and generate alerts "
        "when selected thresholds are crossed."
    )

    if not df.empty:

        total_news = len(df)

        sentiment_counts = df["sentiment"].value_counts()

        positive_count = sentiment_counts.get("Positive", 0)
        negative_count = sentiment_counts.get("Negative", 0)
        neutral_count = sentiment_counts.get("Neutral", 0)

        negative_percentage = (negative_count / total_news) * 100
        positive_percentage = (positive_count / total_news) * 100

        # User-defined alert threshold
        threshold = st.slider(
            "Set Negative Sentiment Alert Threshold (%)",
            min_value=10,
            max_value=90,
            value=50,
            step=5,
            key="negative_alert_threshold"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Current Negative News",
            f"{negative_percentage:.1f}%"
        )

        col2.metric(
            "Alert Threshold",
            f"{threshold}%"
        )

        if negative_percentage >= threshold:

            st.error(
                f"⚠️ Negative Sentiment Alert! "
                f"Negative news coverage is {negative_percentage:.1f}%, "
                f"which has reached or crossed the {threshold}% threshold."
            )

        else:

            st.success(
                f"✅ No Negative Sentiment Alert. "
                f"Current negative coverage is {negative_percentage:.1f}%."
            )

        if positive_percentage >= 60:

            st.info(
                f"📈 Positive news coverage is high: "
                f"{positive_percentage:.1f}%."
            )

    else:

        st.warning("No news data available for sentiment monitoring.")
        # Explainable Sentiment Analysis

    st.header("🔍 Explainable Sentiment Analysis")

    if not df.empty:

        selected_news = st.selectbox(
            "Select a news article:",
            df["title"].dropna().unique(),
            key="explainable_news"
        )
        news_row = df[df["title"] == selected_news].iloc[0]

        nltk.download("vader_lexicon", quiet=True)
        analyzer = SentimentIntensityAnalyzer()

        text_to_analyze = str(selected_news) + " " + str(
       news_row.get("description", "")
   )
        scores = analyzer.polarity_scores(text_to_analyze)

        compound = scores["compound"]

        if compound >= 0.05:
            prediction = "Positive"
            explanation = "Compound score is greater than or equal to 0.05."
        elif compound <= -0.05:
            prediction = "Negative"
            explanation = "Compound score is less than or equal to -0.05."
        else:
            prediction = "Neutral"
            explanation = "Compound score lies between -0.05 and 0.05."

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted Sentiment", prediction)

        with col2:
            st.metric("Compound Score", round(compound, 3))

        st.subheader("Sentiment Score Breakdown")

        score_data = {
            "Positive": scores["pos"],
            "Negative": scores["neg"],
            "Neutral": scores["neu"]
        }

        st.bar_chart(score_data)

        st.info(f"**Explanation:** {explanation}")

        st.caption(
            "VADER uses a lexicon-based approach. "
            "Scores represent positive, negative and neutral language proportions."
        )

    else:
        st.warning("No news articles available.")
