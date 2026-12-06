import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER lexicon
nltk.download("vader_lexicon", quiet=True)

# Create sentiment analyzer
sia = SentimentIntensityAnalyzer()


def analyze_sentiment(text):
    if not text:
        return 0.0, "Neutral"

    scores = sia.polarity_scores(text)
    compound_score = scores["compound"]

    if compound_score >= 0.05:
        sentiment = "Positive"
    elif compound_score <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return compound_score, sentiment