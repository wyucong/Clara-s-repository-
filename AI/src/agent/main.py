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

update = fetch_node(initial_state)
# print(f"Fetched {len(update['posts'])} posts")
print("pulling posts into the state...")
print(update.model_dump_json(indent=2))
# print(update["posts"])

llm = init_chat_model("xai:grok-4.3", temperature=0)

# Structured output schema the LLM must return
class Extracted(BaseModel):
    key_points: List[str] = Field(description="3-5 concise bullet points")
    why_it_matters: str = Field(description="One sentence on why this matters for latest AI tech")

structured_llm = llm.with_structured_output(Extracted)

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You extract key points from AI blog posts."),
    ("human", "Title: {title}\n\nDescription: {description}")
])

chain = prompt | structured_llm 

recent_posts = update.posts
for p in recent_posts:
    extracted: Extracted = chain.invoke({
    "title": p.title,
    "description": p.description
    })  
    print("extracted p.title:")
    print(extracted.model_dump_json(indent=2))

    # 3. Update state
    p.key_points = extracted.key_points
    p.why_it_matters = extracted.why_it_matters


print("\n--- After LLM extract ---")
print(update.model_dump_json(indent=2))
