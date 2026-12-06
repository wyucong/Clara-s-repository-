from state import AgentState
from state import Post
from fetch_node import fetch_node
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import os
from graph import app


load_dotenv()

# print("TRACING:", os.getenv("LANGSMITH_TRACING"))
# print("PROJECT:", os.getenv("LANGSMITH_PROJECT"))
# print("API KEY set:", bool(os.getenv("LANGSMITH_API_KEY")))

initial_state = AgentState()          # all defaults: empty posts, iteration=0, etc.

result = app.invoke(initial_state)
import json
print(json.dumps(result, indent=2, default=str))
print(f"Fetched & extracted {len(result['posts'])} posts\n")
for p in result['posts'][:3]:          # preview first 3
    print(f"- {p.title}")
    print(f"  Why it matters: {p.why_it_matters}\n")