from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Post(BaseModel):
    title: str
    link: str
    pub_date: str
    description: str
    key_points: Optional[List[str]] = None
    why_it_matters: Optional[str] = None

class Topic(BaseModel):
    name: str = Field(description = "short topic name, e.g. Agent Observability")
    summary: str = Field(description = "1-2 sentence overview of this topic")
    post_link: List[str] = Field(description="Links of posts that belong to this topic")

class AgentState(BaseModel):
    posts: List[Post] = Field(default_factory=list)
    topics: List[Topic] = Field(default_factory=list)
    brief: Optional[str] = None
    qa_scores: Optional[Dict[str, Any]] = None
    decision: Optional[str] = None
    feedback: Optional[str] = None
    issues: Optional[List[str]] = None
    iteration: int = 0
    max_iterations: int = 3
    errors: List[str] = Field(default_factory=list)