#!/usr/bin/env python3
"""
Recommend recipes from the local xiachufang SQLite database
based on a list of ingredients the user has.
"""

import sqlite3
from typing import List, Dict
import re
from pathlib import Path

DB_PATH = str(Path(__file__).resolve().parent.parent / "xiachufang_recipes.db")

# Minimum quality filters
MIN_RATING = 8.0
MIN_COOKED = 50

# Alias / synonym map
ALIASES = {
    "牛肉": ["牛肉", "牛腩", "牛腱", "牛排", "牛里脊", "牛柳"],
    "肥牛": ["肥牛", "肥牛卷", "肥牛片"],
    "牛腩": ["牛腩", "牛腩肉"],
    "鸡蛋": ["鸡蛋", "蛋", "土鸡蛋", "鸡蛋清", "蛋清"],
    "番茄": ["番茄", "西红柿"],
    "土豆": ["土豆", "马铃薯"],
    "青椒": ["青椒", "柿子椒", "彩椒"],
    "猪肉": ["猪肉", "五花肉", "里脊", "肉末", "肉丝", "肉片", "肉"],
    "肉": ["肉", "猪肉", "五花肉", "里脊", "肉末", "肉丝", "肉片"],
    # Chicken parts are now strictly separate
    "鸡胸": ["鸡胸", "鸡胸肉", "鸡胸脯"],
    "鸡翅": ["鸡翅", "鸡翅膀", "翅中", "翅根"],
    "鸡腿": ["鸡腿", "鸡腿肉"],
    "鸡肉": ["鸡肉"],   # only exact "鸡肉", not the parts
    "虾": ["虾", "虾仁", "大虾", "基围虾", "明虾", "虾米"],
    "虾滑": ["虾滑", "虾浆", "虾球"],
    "羊肉": ["羊肉", "羊肉片", "羊腿", "羊排", "羊肉卷"],
    "羊肉片": ["羊肉片", "羊肉"],
    "四季豆": ["四季豆", "豆角", "芸豆"],
}

def normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r"\d+[gG克个只片块斤两]|适量|少许|一些", "", text)
    return text.strip()

def expand_ingredient(ing: str) -> List[str]:
    ing = normalize(ing)
    for key, variants in ALIASES.items():
        if ing == key or ing in [normalize(v) for v in variants]:
            return [normalize(v) for v in variants]
    return [ing]

def ingredients_match(user_ing: str, recipe_ing: str) -> bool:
    user_variants = expand_ingredient(user_ing)
    r = normalize(recipe_ing)

    if not r:
        return False

    for u in user_variants:
        if not u:
            continue

        # Exact match only
        if u == r:
            return True

        # Very tight containment: extra characters <= 1 AND the shorter term is at least 2 chars
        # This stops 鸡胸 matching 鸡翅
        if len(u) >= 2 and len(r) >= 2:
            if u in r and (len(r) - len(u)) <= 1:
                return True
            if r in u and (len(u) - len(r)) <= 1:
                return True

    return False

def recommend_recipes(
    user_ingredients: List[str],
    min_match: int = 1,
    limit: int = 10
) -> List[Dict]:
    if not user_ingredients:
        return []

    user_ings = [ing.strip() for ing in user_ingredients if ing.strip()]

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("""
        SELECT id, title, author, rating, cooked_count,
               ingredients, steps, source_url, cover_url, cook_time, calories
        FROM recipes
        WHERE ingredients IS NOT NULL 
          AND ingredients != ''
          AND rating >= ?
          AND cooked_count >= ?
    """, (MIN_RATING, MIN_COOKED))
    rows = cur.fetchall()
    conn.close()

    results = []
    for row in rows:
        recipe_ings = [
            part.strip()
            for part in (row["ingredients"] or "").split("|")
            if part.strip()
        ]

        matched = []
        for u_ing in user_ings:
            for r_ing in recipe_ings:
                if ingredients_match(u_ing, r_ing):
                    matched.append(u_ing)
                    break

        match_count = len(set(matched))
        if match_count >= min_match:
            score = match_count * 100 + (row["cooked_count"] or 0) * 0.01
            results.append({
                "id": row["id"],
                "title": row["title"],
                "author": row["author"],
                "rating": row["rating"],
                "cooked_count": row["cooked_count"],
                "source_url": row["source_url"],
                "cover_url": row["cover_url"],
                "ingredients": row["ingredients"],
                "steps": row["steps"],
                "matched_ingredients": list(set(matched)),
                "match_count": match_count,
                "score": round(score, 2),
                "cook_time": row["cook_time"],
                "calories": row["calories"],
            })

    # Deduplicate by title – keep higher score, then higher rating
    seen = {}
    for r in results:
        title = r["title"]
        if title not in seen:
            seen[title] = r
        else:
            existing = seen[title]
            if (r["score"] > existing["score"] or
                (r["score"] == existing["score"] and (r.get("rating") or 0) > (existing.get("rating") or 0))):
                seen[title] = r

    results = list(seen.values())
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]

def print_recommendations(recs: List[Dict]):
    if not recs:
        print("No matching recipes found.")
        return
    for i, r in enumerate(recs, 1):
        print(f"{i}. {r['title']}  (match: {r['match_count']} | rating: {r['rating']} | cooked: {r['cooked_count']})")
        print(f"   Matched: {', '.join(r['matched_ingredients'])}")
        print(f"   URL: {r['source_url']}")
        print()

if __name__ == "__main__":
    my_ingredients = ["牛肉", "土豆", "五花肉"]
    recommendations = recommend_recipes(my_ingredients, min_match=1, limit=8)
    print(f"Found {len(recommendations)} recipes for: {my_ingredients}\n")
    print_recommendations(recommendations)