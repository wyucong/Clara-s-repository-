from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Post(BaseModel):
    title: str
    link: str
    pub_date: str
    description: str
    key_points: Optional[List[str]] = None
    why_it_matters: Optional[str] = None

class AgentState(BaseModel):
    posts: List[Post] = Field(default_factory=list)
    brief: Optional[str] = None
    qa_scores: Optional[Dict[str, Any]] = None
    decision: Optional[str] = None
    feedback: Optional[str] = None
    issues: Optional[List[str]] = None
    iteration: int = 0
    max_iterations: int = 3
    errors: List[str] = Field(default_factory=list)