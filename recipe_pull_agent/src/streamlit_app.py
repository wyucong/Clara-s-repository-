#!/usr/bin/env python3
"""
Streamlit recipe recommender with optional LLM review
and taste profile updates from interactions.
"""

import streamlit as st
import json
import os
from pathlib import Path
from datetime import datetime
import sys
from openai import OpenAI

# Allow local imports
sys.path.append(str(Path(__file__).parent))

from recommend import recommend_recipes
from review import llm_review_recipes

# ---------- Paths ----------
PROFILE_DIR = Path(__file__).resolve().parent.parent / "profiles"
INTERACTION_DIR = Path(__file__).resolve().parent.parent / "interactions"
PROFILE_DIR.mkdir(exist_ok=True)
INTERACTION_DIR.mkdir(exist_ok=True)

# ---------- LLM Client ----------
client = OpenAI(
    api_key=os.environ.get("XAI_API_KEY"),
    base_url="https://api.x.ai/v1",
)

# ---------- Helpers ----------
def load_profile(user_id: str) -> dict:
    path = PROFILE_DIR / f"{user_id}.json"
    if not path.exists():
        return {
            "user_id": user_id,
            "taste_summary": "No strong preferences recorded yet.",
            "liked": [],
            "disliked": [],
            "cuisines": [],
            "dietary": [],
            "last_updated": None,
        }
    return json.loads(path.read_text(encoding="utf-8"))

def log_interaction(user_id: str, recipe_id: str, action: str, title: str = ""):
    path = INTERACTION_DIR / f"{user_id}.jsonl"
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "recipe_id": recipe_id,
        "title": title,
        "action": action,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def update_taste_profile(user_id: str, max_interactions: int = 20) -> dict:
    """Read recent interactions and ask the LLM to rewrite a concise taste profile."""
    profile = load_profile(user_id)

    log_path = INTERACTION_DIR / f"{user_id}.jsonl"
    interactions = []
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        for line in lines[-max_interactions:]:
            try:
                interactions.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not interactions:
        st.info("No interactions yet — nothing to update.")
        return profile

    interactions_text = "\n".join(
        f"- {i['action'].upper()}: {i.get('title', i.get('recipe_id', 'unknown'))}"
        for i in interactions
    )

    prompt = f"""You maintain a concise user taste profile for a recipe app.

Current profile:
{json.dumps(profile, ensure_ascii=False, indent=2)}

Recent interactions:
{interactions_text}

Rewrite the entire profile so it stays concise.
- taste_summary: max 100 words
- liked / disliked / cuisines / dietary: max 8 items each
- Remove outdated or contradicted information
- Return ONLY valid JSON in the same schema (keep user_id).
"""

    try:
        response = client.chat.completions.create(
            model="grok-3",
            messages=[
                {"role": "system", "content": "You update user taste profiles. Always return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=800,
        )
        raw = response.choices[0].message.content.strip()
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        new_profile = json.loads(raw)
        new_profile["user_id"] = user_id
        new_profile["last_updated"] = datetime.utcnow().isoformat()

        path = PROFILE_DIR / f"{user_id}.json"
        path.write_text(json.dumps(new_profile, ensure_ascii=False, indent=2), encoding="utf-8")
        return new_profile

    except Exception as e:
        st.error(f"Failed to update profile: {e}")
        return profile

# ---------- UI ----------
st.set_page_config(page_title="Recipe Recommender", layout="wide")

# Light visual polish
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    div[data-testid="stVerticalBlock"] > div:has(div.recipe-card) {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

st.title("Recipe Recommender")

# Sidebar – only User ID + update button (profile hidden)
user_id = st.sidebar.text_input("User ID", value="demo_user")
if not user_id:
    st.warning("Please enter a User ID")
    st.stop()

profile = load_profile(user_id)

with st.sidebar:
    if st.button("Update Taste from Interactions", use_container_width=True):
        with st.spinner("Updating taste profile..."):
            update_taste_profile(user_id)
        st.success("Profile updated!")
        st.rerun()

# Main input
st.subheader("What ingredients do you have?")
ingredients_text = st.text_input(
    "Enter ingredients (comma separated)",
    placeholder="鸡蛋, 番茄, 土豆",
    label_visibility="collapsed",
)
ingredients = [x.strip() for x in ingredients_text.replace("，", ",").split(",") if x.strip()]

use_llm = st.checkbox("Use AI taste review", value=True)

col_search, col_clear = st.columns([1, 5])
with col_search:
    search_clicked = st.button("Find Recipes", type="primary", use_container_width=True)
with col_clear:
    if st.button("Clear Results"):
        for k in ["results", "last_ingredients", "is_reviewed"]:
            st.session_state.pop(k, None)
        st.rerun()

# Search
if search_clicked:
    if not ingredients:
        st.warning("Please enter at least one ingredient.")
    else:
        with st.spinner("Searching database..."):
            candidates = recommend_recipes(ingredients, min_match=1, limit=10)

        if use_llm and candidates:
            with st.spinner("Asking AI to review..."):
                results = llm_review_recipes(
                    user_ingredients=ingredients,
                    candidates=candidates,
                    taste_profile=profile,
                    max_results=5,
                )
            st.session_state["is_reviewed"] = True
        else:
            results = candidates
            st.session_state["is_reviewed"] = False

        st.session_state["results"] = results
        st.session_state["last_ingredients"] = ingredients
        st.rerun()

# Display results
if st.session_state.get("results"):
    label = "AI Recommendations" if st.session_state.get("is_reviewed") else "Recommendations"
    st.subheader(f"{label} for: {', '.join(st.session_state.get('last_ingredients', []))}")

    for i, r in enumerate(st.session_state["results"]):
        with st.container():
            st.markdown(f"**{r.get('title', 'Untitled')}**")

            # Meta line
            meta_parts = []
            if r.get("confidence"):
                meta_parts.append(f"{r['confidence'].title()} confidence")
            if r.get("cook_time"):
                meta_parts.append(r["cook_time"])
            if r.get("rating"):
                meta_parts.append(f"Rating {r['rating']}")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

            if r.get("reason"):
                st.info(r["reason"])

            # Buttons
            url = r.get("url") or r.get("source_url")
            rid = r.get("id", str(i))

            b1, b2, b3 = st.columns(3)
            with b1:
                if url:
                    if st.button("Open Recipe", key=f"open_{rid}_{i}", use_container_width=True):
                        log_interaction(user_id, rid, "click", r.get("title", ""))
                        st.link_button("Go to recipe →", url)
            with b2:
                if st.button("Like", key=f"like_{rid}_{i}", use_container_width=True):
                    log_interaction(user_id, rid, "like", r.get("title", ""))
                    st.toast("Liked")
            with b3:
                if st.button("Skip", key=f"skip_{rid}_{i}", use_container_width=True):
                    log_interaction(user_id, rid, "skip", r.get("title", ""))
                    st.toast("Skipped")

            st.divider()