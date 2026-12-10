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
brief = result["brief"]
with open("agent_blog_fetch/brief_eval.html", "w") as f:
    f.write(brief)

print("Saved brief_eval.html")
print("Current folder:", os.getcwd())   # add this to see where it went