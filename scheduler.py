from apscheduler.schedulers.blocking import BlockingScheduler
from news_api import fetch_and_save_news

scheduler = BlockingScheduler()

def update_news():
    print("\nFetching latest news...")
    fetch_and_save_news()

# Fetch news every 10 minutes
scheduler.add_job(
    update_news,
    trigger="interval",
    minutes=10,
    id="news_update",
    max_instances=1
)

if __name__ == "__main__":
    print("News scheduler started!")
    
    # Fetch news immediately when scheduler starts
    update_news()

    print("Next news update will run after 10 minutes.")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("News scheduler stopped.")