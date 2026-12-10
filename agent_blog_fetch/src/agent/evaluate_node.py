from state import AgentState
import re
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class JudgeResult(BaseModel):
    topic_quality: int = Field(description = "1-10 how coherent and well-separated the topics are")
    readability: int = Field(description = "1-10 how clear and easy to scan the brief is")
    faithfulness: int = Field(description="1-10 how accurate the summaries stay to original posts")
    feedback: str = Field(description="Concrete suggestions if any score < 7, else 'Looks good'")

def evaluate_node(state: AgentState) -> dict:
    """Deterministic QA checks on the compiled brief and topics."""
    issues = []
    scores = {}
    feedback_parts = []

    posts = state.posts or []
    topics = state.topics or []
    brief = state.brief or ""

    # ---------- 1. Completeness ----------
    all_links = {p.link for p in posts}
    links_in_brief = set(re.findall(r'href="([^"]+)"', brief))
    if all_links:
        completeness = len(all_links & links_in_brief) / len(all_links)
    else:
        completeness = 1.0
    scores["completeness"] = round(completeness, 2)
    if completeness < 0.9:
        missing = all_links - links_in_brief
        issues.append("incomplete")
        feedback_parts.append(f"Missing {len(missing)} posts. Include them.")

    # ---------- 2. Topic quality ----------
    topic_count = len(topics)
    scores["topic_count"] = topic_count
    if not (3 <= topic_count <= 6):
        issues.append("topic_count")
        feedback_parts.append(f"Topic count is {topic_count}. Aim for 3-6 topics.")

    # ---------- 3. Coverage ----------
    assigned_links = {link for t in topics for link in t.post_link}
    if all_links:
        coverage = len(assigned_links & all_links) / len(all_links)
    else:
        coverage = 1.0
    scores["coverage"] = round(coverage, 2)
    if coverage < 0.95:
        issues.append("poor_coverage")
        feedback_parts.append("Some posts are not assigned to any topic.")

    # ---------- 4. Format ----------
    format_ok = (
        brief.strip().startswith("<!DOCTYPE html>")
        and "</html>" in brief
        and "<h1>" in brief
        and "<h2>" in brief
    )
    scores["format"] = 1.0 if format_ok else 0.0
    if not format_ok:
        issues.append("bad_format")
        feedback_parts.append("HTML structure is incomplete or malformed.")

    # ========== LLM-as-judge ==========
    llm = init_chat_model("xai:grok-4.3", temperature=0)
    structured_llm = llm.with_structured_output(JudgeResult)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an editor evaluating an AI blog brief. "
                   "Score 1-10 and give short actionable feedback."),
        ("human", "Brief HTML:\n{brief}\n\nTopics:\n{topics}")
    ])
    chain = prompt|structured_llm
    topics_text = "\n".join(f"- {t.name}: {t.summary}" for t in topics)
    judge: JudgeResult = chain.invoke({
        "brief": brief[:12000],          # safety trim
        "topics": topics_text
    })

    scores["topic_quality"] = judge.topic_quality
    scores["readability"] = judge.readability
    scores["faithfulness"] = judge.faithfulness

    if judge.topic_quality < 7 or judge.readability < 7 or judge.faithfulness < 7:
        issues.append("llm_low_score")
        feedback_parts.append(judge.feedback)

    # ---------- Decision ----------
    critical_fail = (
        completeness < 0.9
        or not format_ok
        or coverage < 0.9
        or not (3 <= topic_count <= 6)
        or judge.topic_quality < 7
        or judge.readability < 7
        or judge.faithfulness < 7
    )
    decision = "refine" if critical_fail or issues else "pass"
    feedback = " ".join(feedback_parts) if feedback_parts else "All checks passed."
    return {
        "qa_scores": scores,
        "decision": decision,
        "feedback": feedback,
        "issues": issues,
        "iteration": state.iteration + 1,
    }