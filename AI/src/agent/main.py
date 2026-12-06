from state import AgentState
from state import Post
from fetch_node import fetch_node
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import os


load_dotenv()

# print("TRACING:", os.getenv("LANGSMITH_TRACING"))
# print("PROJECT:", os.getenv("LANGSMITH_PROJECT"))
# print("API KEY set:", bool(os.getenv("LANGSMITH_API_KEY")))

initial_state = AgentState()          # all defaults: empty posts, iteration=0, etc.

fetched_posts = fetch_node(initial_state)
# print(f"Fetched {len(update['posts'])} posts")

print("pulling posts into the state...")
update = initial_state.model_copy(update=fetched_posts)
print(update.model_dump_json(indent=2))
# print(update["posts"])

from extract_node import extract_node

extracted_posts = extract_node(update)
update2 = update.model_copy(update = extracted_posts)

print(update2.model_dump_json(indent=2))