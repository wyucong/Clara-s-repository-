#!/usr/bin/env python3
"""
LLM review step using xAI (Grok).
"""

import os
import json
from typing import List, Dict
from pathlib import Path
from openai import OpenAI

from recommend import recommend_recipes

client = OpenAI(
    api_key=os.environ.get("XAI_API_KEY"),
    base_url="https://api.x.ai/v1",
)

def format_candidates(candidates: List[Dict]) -> str:
    lines = []
    for i, r in enumerate(candidates, 1):
        ings = (r.get("ingredients") or "")[:200]
        steps_preview = (r.get("steps") or "")[:150]
        matched = ", ".join(r.get("matched_ingredients", []))
        lines.append(
            f"{i}. {r['title']}\n"
            f"   Matched: {matched}\n"
            f"   Ingredients: {ings}\n"
            f"   Steps preview: {steps_preview}\n"
            f"   URL: {r['source_url']}"
        )
    return "\n\n".join(lines)
def dedupe_by_llm(candidates: List[Dict], max_results: int = 8) -> List[Dict]:
    """Ask the LLM to remove near-duplicate titles."""
    if len(candidates) <= 1:
        return candidates

    titles = "\n".join(f"{i+1}. {c['title']}" for i, c in enumerate(candidates))

    prompt = f"""You are given a list of recipe titles. Some are near-duplicates 
    (same dish with slightly different wording, e.g. "可乐鸡翅" and "超级下饭可乐鸡翅").

    Keep only the distinct dishes. Prefer the one that sounds more complete or popular.

    Return at most {max_results} titles.

    Titles:
    {titles}

    Return ONLY valid JSON:
    {{"keep": ["title1", "title2", ...]}}
    """

    try:
        response = client.chat.completions.create(
            model="grok-3",
            messages=[
                {"role": "system", "content": "You remove near-duplicate recipe titles. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=500,
        )
        raw = response.choices[0].message.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        data = json.loads(raw)
        keep_titles = set(data.get("keep", []))

        # Preserve original order and extra fields
        filtered = [c for c in candidates if c["title"] in keep_titles]
        return filtered[:max_results] if filtered else candidates[:max_results]

    except Exception:
        return candidates[:max_results]

def llm_review_recipes(
    user_ingredients: List[str],
    candidates: List[Dict],
    taste_profile: Dict,
    model: str = "grok-3",
    max_results: int = 8,
) -> List[Dict]:
    if not candidates:
        return []

    profile_text = json.dumps(
        {
            "taste_summary": taste_profile.get("taste_summary", ""),
            "liked": taste_profile.get("liked", []),
            "disliked": taste_profile.get("disliked", []),
            "cuisines": taste_profile.get("cuisines", []),
            "dietary": taste_profile.get("dietary", []),
        },
        ensure_ascii=False,
        indent=2,
    )

    prompt = f"""You are a helpful cooking assistant.

    User's taste profile:
    {profile_text}

    User currently has these ingredients:
    {', '.join(user_ingredients)}

    Below are candidate recipes that match some of the ingredients.

    When judging how well a recipe fits the user, apply these interaction signal strengths
    (if the profile or past behavior implies them):

    - Direct "open recipe" (clicked Open without first saving) = strong positive signal
    - "Save" then later "open recipe" = weaker positive signal
    - "Save" only (never opened) = even weaker positive signal
    - "Skip" = negative signal

    Select a balanced set of recommendations:
    - Prefer recipes that align with strong positive signals.
    - Include some the user is likely to enjoy and some that are plausible but less certain.
    - Avoid recipes that resemble things the user has skipped.

    Return at most {max_results} recipes total, ranked with the best fits first.

    For each selected recipe return:
    - title
    - reason (one short sentence, do not mention the signal rules)
    - cook_time (estimated, e.g. "25 minutes"; use "unknown" if unclear)
    - url

    Return valid JSON in this exact format:
    {{
    "recommendations": [
        {{
        "title": "...",
        "reason": "...",
        "cook_time": "30 minutes",
        "url": "..."
        }}
    ]
    }}

    Candidate recipes:
    {format_candidates(candidates)}
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a precise cooking recommendation assistant. Always return valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1500,
    )

    raw = response.choices[0].message.content.strip()

    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()

    try:
        data = json.loads(raw)
        results = data.get("recommendations", [])

        # Restore original fields (cover_url, id, etc.) by matching title or URL
        by_title = {c.get("title"): c for c in candidates}
        by_url = {c.get("source_url"): c for c in candidates}

        enriched = []
        for rec in results:
            original = by_title.get(rec.get("title")) or by_url.get(rec.get("url"))
            if original:
                rec["cover_url"] = original.get("cover_url")
                rec["id"] = original.get("id")
                rec["rating"] = original.get("rating")
                rec["source_url"] = original.get("source_url")
                rec["cooked_count"] = original.get("cooked_count")
                rec["cook_time"] = original.get("cook_time") or rec.get("cook_time")
                rec["calories"] = original.get("calories")
            enriched.append(rec)

        enriched = dedupe_by_llm(enriched, max_results=max_results)
        return enriched

    except json.JSONDecodeError:
        print("Failed to parse LLM response:")
        print(raw)
        return []

if __name__ == "__main__":
    user_ingredients = ["牛肉", "土豆", "卷心菜", "五花肉"]
    print(f"Searching database for: {user_ingredients}")
    candidates = recommend_recipes(user_ingredients, min_match=1, limit=12)
    print(f"Found {len(candidates)} candidate recipes\n")

    if not candidates:
        print("No candidates found.")
        exit()

    profile_path = Path("profiles/user123.json")
    if profile_path.exists():
        taste = json.loads(profile_path.read_text(encoding="utf-8"))
    else:
        taste = {
            "taste_summary": "Likes tomato-egg dishes and potatoes. Prefers home-style, less oily food. Dislikes cilantro.",
            "liked": ["番茄", "鸡蛋", "土豆", "家常菜"],
            "disliked": ["香菜"],
            "cuisines": ["家常菜"],
            "dietary": ["少油"],
        }

    results = llm_review_recipes(
        user_ingredients=user_ingredients,
        candidates=candidates,
        taste_profile=taste,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))