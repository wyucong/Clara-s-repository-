#!/usr/bin/env python3
"""
LLM review step using xAI (Grok).
Uses the real recommend_recipes() function from recommend.py for testing.
"""

import os
import json
from typing import List, Dict
from pathlib import Path
from openai import OpenAI

# Import your existing matcher
from recommend import recommend_recipes

# Point the OpenAI client at xAI
client = OpenAI(
    api_key=os.environ.get("XAI_API_KEY"),
    base_url="https://api.x.ai/v1",
)

def format_candidates(candidates: List[Dict]) -> str:
    """Turn candidate recipes into a compact text block for the prompt."""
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

def llm_review_recipes(
    user_ingredients: List[str],
    candidates: List[Dict],
    taste_profile: Dict,
    model: str = "grok-3",
    max_results: int = 5,
) -> List[Dict]:
    """
    Ask Grok to review candidates against the user's taste profile.
    Returns a mix of high-confidence and uncertain recommendations,
    including estimated cook time.
    """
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

Select a balanced set of recommendations:
- About half should be recipes the user is MOST likely to enjoy (high confidence).
- About half should be recipes you are NOT very sure about (interesting but uncertain fit).

Return at most {max_results} recipes total, ranked with the highest-confidence ones first.

For each selected recipe return:
- title
- reason (one short sentence)
- confidence ("high" or "uncertain")
- cook_time (estimated cooking time, e.g. "20 minutes", "45 minutes". If unknown, say "unknown")
- url

Return valid JSON in this exact format:
{{
  "recommendations": [
    {{
      "title": "...",
      "reason": "...",
      "confidence": "high",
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

    # Extract JSON if wrapped in markdown
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()

    try:
        data = json.loads(raw)
        return data.get("recommendations", [])
    except json.JSONDecodeError:
        print("Failed to parse LLM response:")
        print(raw)
        return []

# ---------------- Test with real data ----------------
if __name__ == "__main__":
    # 1. User ingredients (change these to test)
    user_ingredients = ["牛肉", "土豆", "卷心菜", "五花肉"]

    # 2. Get real candidates from your database
    print(f"Searching database for: {user_ingredients}")
    candidates = recommend_recipes(user_ingredients, min_match=1, limit=12)
    print(f"Found {len(candidates)} candidate recipes\n")

    if not candidates:
        print("No candidates found. Check your database or try different ingredients.")
        exit()

    # 3. Load taste profile (or use a default)
    profile_path = Path("profiles/user123.json")
    if profile_path.exists():
        taste = json.loads(profile_path.read_text(encoding="utf-8"))
        print("Loaded existing profile")
    else:
        taste = {
            "taste_summary": "Likes tomato-egg dishes and potatoes. Prefers home-style, less oily food. Dislikes cilantro.",
            "liked": ["番茄", "鸡蛋", "土豆", "家常菜"],
            "disliked": ["香菜"],
            "cuisines": ["家常菜"],
            "dietary": ["少油"],
        }
        print("Using default test profile")

    # 4. Ask Grok to review
    print("\nAsking Grok to review candidates...\n")
    results = llm_review_recipes(
        user_ingredients=user_ingredients,
        candidates=candidates,
        taste_profile=taste,
        max_results=5,
    )

    # 5. Show results
    print("=" * 50)
    print("LLM Recommendations:")
    print("=" * 50)
    print(json.dumps(results, ensure_ascii=False, indent=2))