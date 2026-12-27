#!/usr/bin/env python3
"""
Streamlit recipe recommender – one-at-a-time interface with cover images
"""

import streamlit as st
import json
import os
import requests
from io import BytesIO
from pathlib import Path
from datetime import datetime
import sys
from openai import OpenAI

sys.path.append(str(Path(__file__).parent))

from recommend import recommend_recipes
from review import llm_review_recipes

PROFILE_DIR = Path(__file__).resolve().parent.parent / "profiles"
INTERACTION_DIR = Path(__file__).resolve().parent.parent / "interactions"
PROFILE_DIR.mkdir(exist_ok=True)
INTERACTION_DIR.mkdir(exist_ok=True)

client = OpenAI(
    api_key=os.environ.get("XAI_API_KEY"),
    base_url="https://api.x.ai/v1",
)

def show_cover(url, width=None):
    """Load cover image with Referer so chuimg.com allows it."""
    if not url:
        return
    try:
        resp = requests.get(
            url,
            timeout=10,
            headers={"Referer": "https://www.xiachufang.com/"}
        )
        if resp.status_code == 200:
            if width:
                st.image(BytesIO(resp.content), width=width)
            else:
                st.image(BytesIO(resp.content))
    except Exception:
        pass

def load_profile(user_id: str) -> dict:
    path = PROFILE_DIR / f"{user_id}.json"
    if not path.exists():
        return {
            "user_id": user_id,
            "taste_summary": "No strong preferences recorded yet.",
            "liked": [], "disliked": [], "cuisines": [], "dietary": [],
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

def update_taste_profile(user_id: str, max_interactions: int = 30) -> dict:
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
        return profile

    interactions_text = "\n".join(
        f"- {i['action'].upper()}: {i.get('title', 'unknown')}" for i in interactions
    )

    prompt = f"""You maintain a concise user taste profile for a recipe app.

Current profile:
{json.dumps(profile, ensure_ascii=False, indent=2)}

Recent interactions (interpret with these strengths):
- OPEN (direct open) = strong positive
- SAVE then OPEN = weaker positive
- SAVE only = even weaker positive
- SKIP = negative

{interactions_text}

Rewrite the entire profile so it stays concise.
- taste_summary: max 100 words
- liked / disliked / cuisines / dietary: max 8 items each
- Weight strong positive signals more heavily than weak ones.
- Remove outdated or contradicted information.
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
        if "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
        new_profile = json.loads(raw)
        new_profile["user_id"] = user_id
        new_profile["last_updated"] = datetime.utcnow().isoformat()
        (PROFILE_DIR / f"{user_id}.json").write_text(
            json.dumps(new_profile, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return new_profile
    except Exception:
        return profile

# ---------- Session state ----------
if "candidates" not in st.session_state:
    st.session_state.candidates = []
if "current_index" not in st.session_state:
    st.session_state.current_index = 0
if "saved" not in st.session_state:
    st.session_state.saved = []

# ---------- UI ----------
st.set_page_config(page_title="Recipe Recommender", layout="centered")

st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.2rem; }
    .recipe-box {
        background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid #e9ecef;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin: 1.5rem 0;
    }
    .stButton>button { border-radius: 10px; height: 3rem; font-weight: 500; }
    img { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">Recipe Recommender</p>', unsafe_allow_html=True)
st.caption("Tell me what you have — I’ll suggest one recipe at a time")

with st.sidebar:
    user_id = st.text_input("User ID", value="demo_user")
    if st.button("Update Taste", use_container_width=True):
        with st.spinner("Updating..."):
            update_taste_profile(user_id)
        st.success("Done")

if not user_id:
    st.stop()

profile = load_profile(user_id)

ingredients_text = st.text_input("Ingredients", placeholder="鸡蛋, 番茄, 土豆", label_visibility="collapsed")
ingredients = [
    x.strip() 
    for x in ingredients_text.replace("，", ",").replace("、", ",").split(",") 
    if x.strip()
]
use_llm = st.checkbox("AI taste review", value=True)

if st.button("Find Recipes", type="primary", use_container_width=True):
    if not ingredients:
        st.warning("Enter at least one ingredient")
    else:
        with st.spinner("Searching..."):
            candidates = recommend_recipes(ingredients, min_match=1, limit=15)
        if use_llm and candidates:
            with st.spinner("Personalizing..."):
                results = llm_review_recipes(ingredients, candidates, profile)
        else:
            results = candidates
        st.session_state.candidates = results
        st.session_state.current_index = 0
        st.rerun()

candidates = st.session_state.candidates
idx = st.session_state.current_index

if candidates and idx < len(candidates):
    r = candidates[idx]
    url = r.get("url") or r.get("source_url")
    rid = r.get("id", str(idx))
    title = r.get("title", "Untitled")
    cover = r.get("cover_url")

    st.markdown('<div class="recipe-box">', unsafe_allow_html=True)

    if cover:
        show_cover(cover)

    st.markdown(f"### {title}")

    # Meta line: cook time · calories · rating
    meta = []
    if r.get("cook_time") and str(r.get("cook_time")).lower() != "unknown":
        meta.append(r["cook_time"])
    if r.get("calories"):
        meta.append(f"{r['calories']} kcal")
    if r.get("rating"):
        meta.append(f"★ {r['rating']}")
    if meta:
        st.caption(" · ".join(meta))

    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if url:
            st.link_button("Open Recipe", url, use_container_width=True)
    with c2:
        if st.button("Save", use_container_width=True):
            log_interaction(user_id, rid, "save", title)
            if not any(s.get("id") == rid or s.get("url") == url for s in st.session_state.saved):
                st.session_state.saved.append(r)
            st.session_state.current_index += 1
            st.rerun()
    with c3:
        if st.button("Skip", use_container_width=True):
            log_interaction(user_id, rid, "skip", title)
            st.session_state.current_index += 1
            st.rerun()

    st.caption(f"Recipe {idx + 1} of {len(candidates)}")

elif candidates:
    st.success("You’ve seen all suggestions for now.")
    if st.button("Start over"):
        st.session_state.current_index = 0
        st.rerun()

if st.session_state.saved:
    st.divider()
    st.subheader("Saved Candidates")
    for s in st.session_state.saved:
        surl = s.get("url") or s.get("source_url")
        cover = s.get("cover_url")
        cols = st.columns([1, 3, 1])
        with cols[0]:
            if cover:
                show_cover(cover, width=80)
        cols[1].write(s.get("title", "Untitled"))
        if surl:
            cols[2].link_button("Open", surl)