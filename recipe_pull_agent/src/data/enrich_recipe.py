#!/usr/bin/env python3
"""
One-time enrichment: ask LLM for cook_time and calories, then save to DB.
"""

import sqlite3
import json
import os
import time
from pathlib import Path
from openai import OpenAI

DB_PATH = "/Users/yucongweng/Clara-s-repository--1/recipe_pull_agent/xiachufang_recipes.db"

client = OpenAI(
    api_key=os.environ.get("XAI_API_KEY"),
    base_url="https://api.x.ai/v1",
)

def estimate(title: str, ingredients: str, steps: str) -> dict:
    prompt = f"""Estimate cooking time and calories per serving for this recipe.

Title: {title}
Ingredients: {ingredients[:400]}
Steps: {steps[:400]}

Return ONLY valid JSON:
{{
  "cook_time": "25 minutes",
  "calories_per_serving": 420
}}

Rules:
- cook_time: always a number + "minutes" (e.g. "15 minutes", "45 minutes")
- calories_per_serving: integer only
- Be realistic for a home-style Chinese dish
"""

    response = client.chat.completions.create(
        model="grok-3",
        messages=[
            {"role": "system", "content": "You estimate recipe nutrition and time. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=200,
    )

    raw = response.choices[0].message.content.strip()
    if "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()
        if raw.startswith("json"):
            raw = raw[4:].strip()

    return json.loads(raw)

def main():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Only process recipes that are still missing the data
    cur.execute("""
        SELECT id, title, ingredients, steps
        FROM recipes
        WHERE (cook_time IS NULL OR cook_time = '')
           OR calories IS NULL
        LIMIT 200
    """)
    rows = cur.fetchall()
    print(f"Found {len(rows)} recipes to enrich")

    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row['title']}")
        try:
            result = estimate(
                row["title"],
                row["ingredients"] or "",
                row["steps"] or "",
            )
            cook_time = result.get("cook_time", "30 minutes")
            calories = int(result.get("calories_per_serving", 400))

            conn.execute(
                "UPDATE recipes SET cook_time = ?, calories = ? WHERE id = ?",
                (cook_time, calories, row["id"]),
            )
            conn.commit()
            print(f"   → {cook_time}, {calories} kcal")
        except Exception as e:
            print(f"   Failed: {e}")

        time.sleep(0.8)   # gentle rate limit

    conn.close()
    print("Done.")

if __name__ == "__main__":
    main()