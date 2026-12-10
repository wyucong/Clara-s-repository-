from datetime import datetime
from state import AgentState, Topic
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

class TopicList(BaseModel):
    topics: List[Topic] = Field(description="3-6 main topics that cover the posts")

def compile_node(state: AgentState) -> dict:
    """Turn enriched posts into a clean HTML brief.
    Top 10 (newest first) get full details; the rest get title + link only.
    """
    if not state.posts:
        brief = "<p><em>No posts found in the last 30 days.</em></p>"
        return {"brief": brief}
    
    # --- LLM: group posts into topics ---
    llm = init_chat_model("xai:grok-4.3", temperature=0)
    structured_llm = llm.with_structured_output(TopicList)

    posts_text = "\n\n".join(
        f"Title: {p.title}\nLink: {p.link}\nDescription: {p.description}\nWhy: {p.why_it_matters or ''}"
        for p in state.posts
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You group AI blog posts into 3-6 clear main topics. "
                   "Assign every post to exactly one topic via its link. "
                   "Give each topic a short name and a 1-2 sentence summary."),
        ("human", "Posts:\n\n{posts_text}")
    ])

    chain = prompt | structured_llm
    result: TopicList = chain.invoke({"posts_text": posts_text})
    topics = result.topics

    
    # --- Build HTML grouped by topic ---
    link_to_post = {p.link: p for p in state.posts}
    generated = datetime.utcnow().strftime("%Y-%m-%d")
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="UTF-8">',
        "<title>LangChain Blog Brief</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:800px;margin:2rem auto;line-height:1.5;color:#222}"
        "h1{border-bottom:2px solid #eee}h2{margin-top:2rem;color:#333}"
        ".why{background:#f8f9fa;padding:.6rem 1rem;border-left:3px solid #0066cc;margin:.8rem 0}"
        "a{color:#0066cc}</style></head><body>",
        f"<h1>LangChain Blog Brief – Last 30 Days</h1>",
        f'<p><em>Generated on {generated} • {len(state.posts)} posts • {len(topics)} topics</em></p>',
    ]

    for topic in topics:
        lines.append(f"<h2>{topic.name}</h2>")
        lines.append(f"<p>{topic.summary}</p>")
        for link in topic.post_link:
            post = link_to_post.get(link)
            if not post:
                continue
            lines.append(f"<h3>{post.title}</h3>")
            lines.append(f'<p class="meta"><strong>{post.pub_date}</strong></p>')
            if post.description:
                lines.append(f"<p>{post.description}</p>")
            if post.why_it_matters:
                lines.append(f'<div class="why"><strong>Why it matters:</strong> {post.why_it_matters}</div>')
            if post.key_points:
                lines.append("<ul>")
                for pt in post.key_points:
                    lines.append(f"<li>{pt}</li>")
                lines.append("</ul>")
            lines.append(f'<p><a href="{post.link}">Read more</a></p><hr>')

    lines.append("</body></html>")
    brief = "\n".join(lines)

    return {"topics": topics, "brief": brief}