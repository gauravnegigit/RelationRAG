import json
import re
import sys
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI


sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import GOOGLE_API_KEY, CHAT_MODEL

def get_llm():
    if not GOOGLE_API_KEY:
        raise EnvironmentError("Set GOOGLE_API_KEY or GEMINI_API_KEY in .env")
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0,
        google_api_key=GOOGLE_API_KEY,
    )

def parse_json_response(content):
    if isinstance(content, list):
        content = " ".join(str(x) for x in content)
    text = str(content).strip()
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("LLM did not return a JSON object: " + text[:300])
    return json.loads(text[start:end + 1])

def generate_grounded_answer(question, evidence, graph_paths=None):
    if not evidence:
        return "I could not find sufficient supporting evidence in the indexed corpus."
    blocks = []
    for i, item in enumerate(evidence, 1):
        meta = item.get("metadata", {})
        source = item.get("source_file") or meta.get("source_file", "unknown")
        page = item.get("page_number") or meta.get("page_number")
        loc = f"{source}" + (f", page {page}" if page else "")
        blocks.append(f"[S{i}] Source: {loc}\n{item['text']}")
    prompt = f"""You are a careful research assistant. Answer the question using ONLY the supplied evidence.
Cite every factual claim using [S1], [S2], etc.
If evidence is insufficient or contradictory, say so. Do not invent facts.
Explain relationship chains when relevant.

Question: {question}

Graph paths (navigation hints, not independent evidence):
{json.dumps(graph_paths or [], ensure_ascii=False)}

Evidence:
{chr(10).join(blocks)}
"""
    return get_llm().invoke(prompt).content
