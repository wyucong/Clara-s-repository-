"""Graph state.

One dict is created here and passed through every node.
Later nodes only add keys.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TypedDict

sys.path.append(str(Path(__file__).resolve().parent))
from load_memory import load_memory


class Memory(TypedDict):
    taste: str
    sauces: list[str]


class Recipe(TypedDict):
    id: str
    title: str
    image: str
    meal: str          # 早餐 | 午餐 | 晚餐 | 甜点 | 小吃
    cuisine: str       # 中餐 | 泰国菜 | ...
    rating: float
    rating_count: int
    ingredients: list[str]


class Card(TypedDict):
    id: str
    title: str
    image: str
    meal: str
    cuisine: str


class State(TypedDict):
    user_text: str
    taste: str
    sauces: list[str]


class SearchState(State, total=False):
    meal_hint: str | None          # parse_input: meal word they typed, or None
    typed_ingredients: list[str]   # parse_input
    candidates: list[Recipe]       # retrieve, then fit
    cards: list[Card]              # pick


def new_state(user_text: str) -> SearchState:
    state: SearchState = {
        "user_text": user_text,
        "taste": "",
        "sauces": [],
    }
    return load_memory(state)


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "鸡蛋，番茄"
    print(json.dumps(new_state(text), ensure_ascii=False, indent=2))