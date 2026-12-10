from state import AgentState
from state import Post
from fetch_node import fetch_node
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import os
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Structured output schema the LLM must return
class Extracted(BaseModel):
    key_points: List[str] = Field(description="3-5 concise bullet points")
    why_it_matters: str = Field(description="One sentence on why this matters for latest AI tech")

def extract_node(state: AgentState) -> dict:
    feedback = state.feedback or ""
    
    llm = init_chat_model("xai:grok-4.3", temperature=0)
    structured_llm = llm.with_structured_output(Extracted)
    system_msg = "You extract key points from AI blog posts."
    if feedback:
        system_msg += f"\n\nPrevious feedback to address: {feedback}"
    prompt = ChatPromptTemplate.from_messages([
    ("system", "You extract key points from AI blog posts."),
    ("human", "Title: {title}\n\nDescription: {description}")
    ])

    chain = prompt | structured_llm 

    updated_posts = []
    for p in state.posts:
        extracted = chain.invoke({ "title": p.title,
    "description": p.description})
        updated = p.model_copy(update = {"key_points": extracted.key_points,
                                         "why_it_matters": extracted.why_it_matters})
        updated_posts.append(updated)

    return {"posts": updated_posts}
