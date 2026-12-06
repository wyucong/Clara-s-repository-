# nodes.py
import feedparser
import ssl
from datetime import datetime, timedelta
from dateutil import parser as date_parser   # or use datetime.strptime
from state import AgentState, Post
import requests

def fetch_node(state: AgentState) -> AgentState:
    """Fetch LangChain blog posts from the last 30 days."""
    # Disable SSL verification (local debugging only)
    # ssl._create_default_https_context = ssl._create_unverified_context
    feed_url = "https://www.langchain.com/blog/rss.xml"
    

    feed = feedparser.parse(feed_url)

    cutoff = datetime.utcnow() - timedelta(days=30)
    posts = []

    for entry in feed.entries:
        # RSS dates are usually in published or updated
        pub_str = entry.get("published") or entry.get("updated")
        if not pub_str:
            continue

        try:
            pub_date = date_parser.parse(pub_str).replace(tzinfo=None)
        except Exception:
            continue

        if pub_date < cutoff:
            continue

        post = Post(
            title=entry.get("title", ""),
            link=entry.get("link", ""),
            pub_date=pub_date.strftime("%Y-%m-%d"),
            description=entry.get("summary", entry.get("description", "")),
        )
        posts.append(post)

    # Optional: sort newest first
    posts.sort(key=lambda p: p.pub_date, reverse=True)

    return {"posts": posts}



