#!/usr/bin/env python3
"""
Scraper with cover images + detailed debug logging.
"""

import time
import sqlite3
import re
from datetime import datetime
from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

TARGET = 2000
DB_PATH = "/Users/yucongweng/Clara-s-repository--1/recipe_pull_agent/xiachufang_recipes.db"
BASE_URL = "https://www.xiachufang.com"
DELAY = 2.5

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS recipes (
            id TEXT PRIMARY KEY,
            title TEXT,
            cover_url TEXT,
            rating REAL,
            cooked_count INTEGER,
            author TEXT,
            description TEXT,
            source_url TEXT UNIQUE,
            scraped_at TEXT,
            ingredients TEXT,
            steps TEXT
        )
    """)
    conn.commit()
    return conn

def get_cover_url(page) -> str | None:
    selectors = [
        "meta[property='og:image']",
        ".cover img",
        "img.cover",
        ".recipe-cover img",
        ".recipe-show img",
    ]
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if loc.count() == 0:
                continue
            url = loc.get_attribute("content") if sel.startswith("meta") else loc.get_attribute("src")
            if url:
                if url.startswith("//"):
                    return "https:" + url
                if url.startswith("/"):
                    return "https://www.xiachufang.com" + url
                return url
        except Exception:
            continue
    return None

def needs_update(conn, recipe_id: str) -> bool:
    cur = conn.cursor()
    cur.execute("SELECT cover_url FROM recipes WHERE id = ?", (recipe_id,))
    row = cur.fetchone()
    if row is None:
        return True
    return not row[0]

def save_or_update(conn, r):
    conn.execute("""
        INSERT INTO recipes (id, title, cover_url, rating, cooked_count, author,
                             description, source_url, scraped_at, ingredients, steps)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            cover_url = COALESCE(excluded.cover_url, cover_url),
            title = excluded.title,
            rating = excluded.rating,
            cooked_count = excluded.cooked_count,
            ingredients = excluded.ingredients,
            steps = excluded.steps,
            scraped_at = excluded.scraped_at
    """, (
        r["id"], r["title"], r.get("cover_url"), r.get("rating"),
        r.get("cooked_count"), r.get("author"), r.get("description"),
        r["source_url"], datetime.utcnow().isoformat(),
        r.get("ingredients", ""), r.get("steps", ""),
    ))
    conn.commit()

def parse_stats(page):
    rating = cooked = None
    body = page.inner_text("body")
    m = re.search(r"([\d.]+)\s*综合评分", body)
    if m:
        try:
            val = float(m.group(1))
            if 0 < val <= 10:
                rating = val
        except:
            pass
    m = re.search(r"(\d+)\s*人做过这道菜", body)
    if m:
        cooked = int(m.group(1))
    return rating, cooked

def main():
    print(f"Scraper → target {TARGET}")
    print(f"Database: {DB_PATH}")
    conn = init_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM recipes")
    total = cur.fetchone()[0]
    print(f"Already have {total} recipes")

    if total >= TARGET:
        print("Target already reached.")
        conn.close()
        return

    with Stealth().use_sync(sync_playwright()) as p:
        browser = p.chromium.launch(headless=False, args=["--disable-blink-features=AutomationControlled"])
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            locale="zh-CN",
            viewport={"width": 1366, "height": 768},
        )
        page = context.new_page()

        scraped = total
        page_num = 1

        while scraped < TARGET and page_num <= 100:
            url = f"{BASE_URL}/explore/?page={page_num}"
            print(f"\n=== Page {page_num} → {url} ===")
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=60000)
                time.sleep(4)
                print(f"  Loaded: {page.url}")
                print(f"  Title: {page.title()}")
            except Exception as e:
                print(f"  Load failed: {type(e).__name__}: {e}")
                print(f"  Current URL: {page.url}")
                break

            if "humancheck" in page.url:
                print("  Captcha detected — solve it in the browser, then press Enter")
                input()
                time.sleep(2)

            try:
                links = page.eval_on_selector_all(
                    "a[href*='/recipe/']",
                    "els => [...new Set(els.map(e => e.href.split('?')[0]))]"
                )
            except Exception as e:
                print(f"  Failed to extract links: {e}")
                page_num += 1
                continue

            recipe_urls = [u for u in links if "/recipe/" in u]
            print(f"  Found {len(recipe_urls)} recipe links")

            for recipe_url in recipe_urls:
                if scraped >= TARGET:
                    break
                m = re.search(r"/recipe/(\d+)", recipe_url)
                if not m:
                    continue
                rid = m.group(1)

                if not needs_update(conn, rid):
                    print(f"  Skip (already complete): {rid}")
                    continue

                print(f"  Opening recipe: {recipe_url}")
                try:
                    page.goto(recipe_url, wait_until="domcontentloaded", timeout=30000)
                    time.sleep(DELAY)
                    print(f"    Loaded: {page.url}")
                except Exception as e:
                    print(f"    Navigation failed: {e}")
                    continue

                if "humancheck" in page.url:
                    print("    Captcha on recipe — solve it, then press Enter")
                    input()

                try:
                    title = page.locator("h1").first.inner_text(timeout=4000).strip()
                except Exception as e:
                    print(f"    No title: {e}")
                    continue
                if not title:
                    print("    Empty title")
                    continue

                cover = get_cover_url(page)
                rating, cooked = parse_stats(page)

                ingredients = " | ".join(
                    el.inner_text().strip()
                    for el in page.locator(".ings tr, .ingredients li, table.ings tr").all()
                    if el.inner_text().strip()
                )
                steps = " ||| ".join(
                    el.inner_text().strip()
                    for el in page.locator(".steps li, .recipe-steps li, #steps li").all()
                    if el.inner_text().strip()
                )

                clean_url = f"https://www.xiachufang.com/recipe/{rid}/"
                save_or_update(conn, {
                    "id": rid,
                    "title": title,
                    "cover_url": cover,
                    "rating": rating,
                    "cooked_count": cooked,
                    "source_url": clean_url,
                    "ingredients": ingredients,
                    "steps": steps,
                })
                scraped += 1
                print(f"    Saved ({scraped}/{TARGET}): {title}")

            page_num += 1
            time.sleep(2)

        browser.close()

    conn.close()
    print(f"\nDone. Total in DB: {scraped}")

if __name__ == "__main__":
    main()