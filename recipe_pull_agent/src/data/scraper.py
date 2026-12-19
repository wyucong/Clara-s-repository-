import time
import requests
from config import HEADERS, CRAWL_DELAY

session = requests.Session()
session.headers.update(HEADERS)

def fetch(url: str) -> str | None:
    time.sleep(CRAWL_DELAY)
    try:
        r = session.get(url, timeout=15)
        if r.status_code == 200 and "humancheck" not in r.url:
            return r.text
        # captcha or block → log and return None
        return None
    except requests.RequestException:
        return None

def scrape_recipe(url: str) -> dict | None:
    html = fetch(url)
    if not html:
        return None
    return parse_recipe_page(html, url)

def scrape_explore_page(page: int = 1) -> list[str]:
    url = f"{BASE_URL}/explore/?page={page}"
    html = fetch(url)
    return parse_explore_list(html) if html else []