#!/usr/bin/env python3
"""
Faster scraper: collect recipes first, filter later with SQL.
Target 2000 recipes, extract rating & cooked when available.
"""

import time
import sqlite3
import re
from datetime import datetime
from pathlib import Path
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

def already_have(conn, recipe_id: str) -> bool:
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM recipes WHERE id = ?", (recipe_id,))
    return cur.fetchone() is not None

def save_recipe(conn, r):
    conn.execute("""
        INSERT OR REPLACE INTO recipes VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, (
        r["id"], r["title"], r.get("cover_url"), r.get("rating"),
        r.get("cooked_count"), r.get("author"), r.get("description"),
        r["source_url"], datetime.utcnow().isoformat(),
        r.get("ingredients", ""), r.get("steps", "")
    ))
    conn.commit()

def parse_stats(page):
    rating = None
    cooked = None
    body = page.inner_text("body")

    # Rating: "7.4 综合评分"
    m = re.search(r"([\d.]+)\s*综合评分", body)
    if m:
        try:
            val = float(m.group(1))
            if 0 < val <= 10:
                rating = val
        except:
            pass

    # Cooked: "151 人做过这道菜"
    m = re.search(r"(\d+)\s*人做过这道菜", body)
    if m:
        cooked = int(m.group(1))

    return rating, cooked

def main():
    print(f"Fast scraper → target {TARGET} recipes")
    print(f"Database: {DB_PATH}")
    conn = init_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM recipes")
    already = cur.fetchone()[0]
    print(f"Already have {already} recipes")

    if already >= TARGET:
        print("Target reached.")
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

        scraped = already
        page_num = 1

        while scraped < TARGET and page_num <= 100:
            url = f"{BASE_URL}/explore/?page={page_num}"
            print(f"\n=== Page {page_num} ===")
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=60000)
                time.sleep(4)
            except Exception as e:
                print(f"Load failed: {e}")
                break

            if "humancheck" in page.url:
                print("Captcha — solve it, then press Enter")
                input()

            try:
                links = page.eval_on_selector_all(
                    "a[href*='/recipe/']",
                    "els => [...new Set(els.map(e => e.href.split('?')[0]))]"
                )
            except Exception as e:
                print(f"Failed to extract links: {e}")
                page_num += 1
                continue

            recipe_urls = [u for u in links if "/recipe/" in u]
            print(f"Found {len(recipe_urls)} links")

            for recipe_url in recipe_urls:
                if scraped >= TARGET:
                    break
                rid_match = re.search(r"/recipe/(\d+)", recipe_url)
                if not rid_match:
                    print(f"  Skip (bad url): {recipe_url}")
                    continue
                rid = rid_match.group(1)

                if already_have(conn, rid):
                    print(f"  Skip (already have): {rid}")
                    continue

                print(f"  Opening: {recipe_url}")
                try:
                    page.goto(recipe_url, wait_until="domcontentloaded", timeout=30000)
                    time.sleep(DELAY)
                except Exception as e:
                    print(f"  Navigation failed: {e}")
                    continue

                if "humancheck" in page.url:
                    print("  Captcha on recipe — solve it, then press Enter")
                    input()

                try:
                    title = page.locator("h1").first.inner_text(timeout=4000).strip()
                except Exception as e:
                    print(f"  No title found: {e}")
                    continue
                if not title:
                    print("  Empty title, skipping")
                    continue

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

                save_recipe(conn, {
                    "id": rid,
                    "title": title,
                    "rating": rating,
                    "cooked_count": cooked,
                    "source_url": clean_url,
                    "ingredients": ingredients,
                    "steps": steps,
                })
                scraped += 1
                print(f"  Saved ({scraped}/{TARGET}): {title}  [rating={rating}, cooked={cooked}]")

            page_num += 1
            time.sleep(2)

        browser.close()

    conn.close()
    print(f"\nDone. Total recipes in DB: {scraped}")

if __name__ == "__main__":
    main()