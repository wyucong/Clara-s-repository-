#!/usr/bin/env python3
"""
Streamlit recipe recommender
- Remembers last user on the same device
- Existing name on a new device requires explicit choice
"""

import streamlit as st
import json
import os
import random
import string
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
LAST_USER_FILE = Path(__file__).resolve().parent.parent / "last_user.txt"
PROFILE_DIR.mkdir(exist_ok=True)
INTERACTION_DIR.mkdir(exist_ok=True)

client = OpenAI(
    api_key=os.environ.get("XAI_API_KEY"),
    base_url="https://api.x.ai/v1",
)

def make_user_id(name: str) -> str:
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    clean = "".join(c for c in name.strip() if c.isalnum() or c in " _-")[:20]
    return f"{clean}_{suffix}" if clean else f"user_{suffix}"

def get_last_user() -> str | None:
    if LAST_USER_FILE.exists():
        uid = LAST_USER_FILE.read_text(encoding="utf-8").strip()
        if uid and (PROFILE_DIR / f"{uid}.json").exists():
            return uid
    return None

def set_last_user(user_id: str):
    LAST_USER_FILE.write_text(user_id, encoding="utf-8")

def show_cover(url, width=None):
    if not url:
        return
    try:
        resp = requests.get(url, timeout=10, headers={"Referer": "https://www.xiachufang.com/"})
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
            "display_name": user_id,
            "taste_summary": "No strong preferences recorded yet.",
            "liked": [], "disliked": [], "cuisines": [], "dietary": [],
            "last_updated": None,
        }
    return json.loads(path.read_text(encoding="utf-8"))

def save_profile(profile: dict):
    path = PROFILE_DIR / f"{profile['user_id']}.json"
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

def find_existing_profile(display_name: str):
    name = display_name.strip().lower()
    matches = []
    for p in PROFILE_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("display_name", "").strip().lower() == name:
                matches.append(data)
        except Exception:
            continue
    if matches:
        matches.sort(key=lambda x: x.get("last_updated") or "", reverse=True)
        return matches[0]
    return None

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

def count_interactions(user_id: str) -> int:
    path = INTERACTION_DIR / f"{user_id}.jsonl"
    if not path.exists():
        return 0
    return len([l for l in path.read_text(encoding="utf-8").strip().splitlines() if l])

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
Recent interactions:
- OPEN = strong positive
- SAVE = weaker positive
- SKIP = negative
Hard constraints: {', '.join(profile.get('disliked', []))}
{interactions_text}
Rewrite concisely. Keep hard avoidances in "disliked".
Return ONLY valid JSON (keep user_id and display_name).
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
        new_profile["display_name"] = profile.get("display_name", user_id)
        new_profile["last_updated"] = datetime.utcnow().isoformat()
        save_profile(new_profile)
        return new_profile
    except Exception:
        return profile

def maybe_auto_update(user_id: str):
    n = count_interactions(user_id)
    if n > 0 and n % 4 == 0:
        update_taste_profile(user_id)
        st.toast("Learning your taste…")

# ---------- Session ----------
if "user_id" not in st.session_state:
    st.session_state.user_id = get_last_user()

if "page" not in st.session_state:
    st.session_state.page = "search" if st.session_state.user_id else "onboarding"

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
        border-radius: 16px; padding: 1.5rem;
        border: 1px solid #e9ecef; box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin: 1.5rem 0;
    }
    .stButton>button { border-radius: 10px; height: 3rem; font-weight: 500; }
    img { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ==================== PAGE 1: ONBOARDING ====================
if st.session_state.page == "onboarding":
    st.markdown('<p class="main-title">Welcome</p>', unsafe_allow_html=True)
    st.caption("Enter your name")

    name = st.text_input("Name or nickname", placeholder="e.g. 小明")
    existing = find_existing_profile(name) if name.strip() else None

    if existing:
        st.warning(f"“{name.strip()}” already exists.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Continue as this user", type="primary", use_container_width=True):
                st.session_state.user_id = existing["user_id"]
                set_last_user(existing["user_id"])
                st.session_state.page = "search"
                st.rerun()
        with col2:
            if st.button("I’m someone else", use_container_width=True):
                st.error("This name is taken. Please choose a different name.")
                st.stop()
    else:
        cuisines = st.multiselect(
            "Cuisines you enjoy (optional)",
            ["家常菜", "川菜", "粤菜", "湘菜", "东北菜", "西餐", "日料", "韩料", "东南亚", "甜品"],
        )
        disliked = st.multiselect(
            "Ingredients you dislike or avoid",
            ["香菜", "芹菜", "葱", "姜", "蒜", "辣椒", "内脏", "海鲜", "羊肉", "豆腐", "茄子", "苦瓜"],
        )
        if st.button("Start", type="primary", use_container_width=True):
            if not name.strip():
                st.warning("Please enter a name")
            else:
                user_id = make_user_id(name)
                profile = {
                    "user_id": user_id,
                    "display_name": name.strip(),
                    "taste_summary": "Initial preferences from survey.",
                    "liked": [],
                    "disliked": disliked,
                    "cuisines": cuisines,
                    "dietary": [],
                    "last_updated": datetime.utcnow().isoformat(),
                }
                save_profile(profile)
                set_last_user(user_id)
                st.session_state.user_id = user_id
                st.session_state.page = "search"
                st.rerun()

# ==================== PAGE 2: SEARCH ====================
else:
    user_id = st.session_state.user_id
    if not user_id:
        st.session_state.page = "onboarding"
        st.rerun()

    profile = load_profile(user_id)
    st.markdown('<p class="main-title">What’s in your fridge?</p>', unsafe_allow_html=True)
    st.caption(f"Hi {profile.get('display_name', user_id)}")

    ingredients_text = st.text_input("Ingredients", placeholder="鸡蛋, 番茄, 土豆", label_visibility="collapsed")
    ingredients = [x.strip() for x in ingredients_text.replace("，", ",").replace("、", ",").split(",") if x.strip()]
    use_llm = st.checkbox("AI taste review", value=True)

    if st.button("Find Recipes", type="primary", use_container_width=True):
        if not ingredients:
            st.warning("Enter at least one ingredient")
        else:
            with st.spinner("Searching..."):
                candidates = recommend_recipes(ingredients, min_match=1, limit=15)

            disliked = [d.lower() for d in profile.get("disliked", [])]
            if disliked:
                candidates = [c for c in candidates if not any(d in (c.get("ingredients") or "").lower() for d in disliked)]

            preferred = [c.lower() for c in profile.get("cuisines", [])]
            if preferred and candidates:
                def cuisine_score(recipe):
                    text = ((recipe.get("title") or "") + " " + (recipe.get("ingredients") or "")).lower()
                    bonus = 30 if any(p in text for p in preferred) else 0
                    return recipe.get("score", 0) + bonus
                candidates.sort(key=cuisine_score, reverse=True)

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
                if not any(s.get("id") == rid for s in st.session_state.saved):
                    st.session_state.saved.append(r)
                st.session_state.current_index += 1
                maybe_auto_update(user_id)
                st.rerun()
        with c3:
            if st.button("Skip", use_container_width=True):
                log_interaction(user_id, rid, "skip", title)
                st.session_state.current_index += 1
                maybe_auto_update(user_id)
                st.rerun()

        st.caption(f"Recipe {idx + 1} of {len(candidates)}")

    elif candidates:
        st.success("You’ve seen all suggestions.")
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

    with st.sidebar:
        st.write(f"**User:** {profile.get('display_name', user_id)}")
        if st.button("Switch user"):
            st.session_state.page = "onboarding"
            st.session_state.user_id = None
            st.rerun()