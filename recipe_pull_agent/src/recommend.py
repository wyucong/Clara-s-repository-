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

MIN_RATING = 7.5
MIN_COOKED = 50

ALIASES = {
    "牛肉": ["牛肉", "牛腩", "牛腱", "牛里脊", "牛柳"],
    "肥牛": ["肥牛", "肥牛卷", "肥牛片"],
    "牛腩": ["牛腩", "牛腩肉"],
    "牛排": ["牛排", "西冷", "眼肉", "菲力"],
    "牛排骨": ["牛排骨", "牛肋骨", "牛肋排"],
    "排骨": ["排骨", "猪排骨", "肋排", "小排"],
    "鸡蛋": ["鸡蛋", "蛋", "土鸡蛋", "鸡蛋清", "蛋清"],
    "番茄": ["番茄", "西红柿"],
    "土豆": ["土豆", "马铃薯"],
    "青椒": ["青椒", "柿子椒", "彩椒"],
    "猪肉": ["猪肉", "五花肉", "里脊", "肉末", "肉丝", "肉片", "肉"],
    "肉": ["肉", "猪肉", "五花肉", "里脊", "肉末", "肉丝", "肉片"],
    "鸡胸": ["鸡胸", "鸡胸肉", "鸡胸脯"],
    "鸡翅": ["鸡翅", "鸡翅膀", "翅中", "翅根"],
    "鸡腿": ["鸡腿", "鸡腿肉"],
    "鸡肉": ["鸡肉"],
    "虾": ["虾", "虾仁", "大虾", "基围虾", "明虾", "虾米"],
    "虾滑": ["虾滑", "虾浆", "虾球"],
    "鱼": ["鱼", "鱼肉", "鱼片", "鱼块"],
    "鱼滑": ["鱼滑", "鱼浆", "鱼丸"],
    "羊肉": ["羊肉", "羊肉片", "羊腿", "羊排", "羊肉卷"],
    "羊肉片": ["羊肉片", "羊肉"],
    "四季豆": ["四季豆", "豆角", "芸豆"],
    "卷心菜": ["卷心菜", "包菜", "圆白菜", "甘蓝"],
    "包菜": ["包菜", "卷心菜", "圆白菜", "甘蓝"],   
}

def normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    # 去掉数量、单位、空格
    text = re.sub(r"\d+[gG克个只片块斤两半个]+|适量|少许|一些|半个|一个|两", "", text)
    text = re.sub(r"\s+", "", text)          # 去掉所有空格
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
        u = normalize(u)
        if not u:
            continue

        # 精确匹配
        if u == r:
            return True

        # 阻止已知误匹配
        if u == "牛排骨" and r in ["牛排", "排骨"]:
            return False
        if u == "排骨" and r == "牛排":
            return False
        if u == "鱼滑" and r == "鱼":
            return False
        if u == "虾滑" and r == "虾":
            return False

        # 宽松包含（只要用户词完整出现在食材里就匹配）
        if len(u) >= 2 and u in r:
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
        # print("FOUND CANDIDATE:", row["title"], "| rating:", row["rating"], "| cooked:", row["cooked_count"])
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

    # Deduplicate by normalized title
    seen = {}
    for r in results:
        norm_title = re.sub(r"[^\w\u4e00-\u9fff]", "", r["title"]).lower()
        if norm_title not in seen:
            seen[norm_title] = r
        else:
            existing = seen[norm_title]
            if (r["score"] > existing["score"] or
                (r["score"] == existing["score"] and (r.get("rating") or 0) > (existing.get("rating") or 0))):
                seen[norm_title] = r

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
    my_ingredients = ["牛排骨", "土豆"]
    recommendations = recommend_recipes(my_ingredients, min_match=1, limit=8)
    print(f"Found {len(recommendations)} recipes for: {my_ingredients}\n")
    print_recommendations(recommendations)