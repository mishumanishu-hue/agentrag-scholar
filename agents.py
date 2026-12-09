"""Phase 2: Planner + Retriever agents connected with LangGraph."""
import json
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
import rag


class State(TypedDict):
    question: str
    sub_questions: List[str]
    chunks: List[dict]


def planner(state: State):
    prompt = (
        "Split the question below into 2 to 4 short, simple "
        "sub-questions that help find the answer in documents. "
        "Reply ONLY with a JSON list of strings.\n\n"
        f"Question: {state['question']}"
    )
    try:
        resp = rag.llm.models.generate_content(
            model=rag.MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        subs = json.loads(resp.text)
        if not isinstance(subs, list) or not subs:
            subs = [state["question"]]
    except Exception:
        subs = [state["question"]]  # fallback: use the original question
    return {"sub_questions": subs[:4]}


def retriever(state: State):
    seen, chunks = set(), []
    for q in state["sub_questions"]:
        for cid, text, meta in rag.hybrid_search(q, rag.SETTINGS["top_k"]):
            if cid in seen:
                continue
            seen.add(cid)
            chunks.append({
                "id": cid,
                "text": text,
                "page": meta["page"],
                "source": meta["source"],
                "from_sub_question": q,
            })
    return {"chunks": chunks}


graph = StateGraph(State)
graph.add_node("planner", planner)
graph.add_node("retriever", retriever)
graph.add_edge(START, "planner")
graph.add_edge("planner", "retriever")
graph.add_edge("retriever", END)
app_graph = graph.compile()


if __name__ == "__main__":
    q = input("Ask a question: ")
    out = app_graph.invoke({"question": q})
    print("\nSUB-QUESTIONS:")
    for s in out["sub_questions"]:
        print(" -", s)
    print("\nRETRIEVED CHUNKS:")
    for c in out["chunks"]:
        print(f"[{c['source']}, Page {c['page']}] {c['text'][:120]}...")