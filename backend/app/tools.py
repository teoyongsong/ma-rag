"""RAG retrieval tools + DuckDuckGo search tool for specialist agents."""
from __future__ import annotations

import logging
import math
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from .config import settings
from .llm import (
    get_chroma_client,
    get_embeddings,
    get_llm,
    get_nli_model,
    get_reranker,
)

logger = logging.getLogger("app.tools")


def _rerank(query: str, docs):
    """Rerank a list of retrieved docs with a cross-encoder. Returns top-N docs.

    Falls back silently to the input order if the reranker is disabled or fails.
    """
    if not settings.RERANK_ENABLED or not docs:
        return docs[: settings.RERANK_TOP_N]
    reranker = get_reranker()
    if reranker is None:
        return docs[: settings.RERANK_TOP_N]
    try:
        pairs = [(query, d.page_content) for d in docs]
        scores = reranker.predict(pairs)
        ranked = sorted(
            zip(scores, docs), key=lambda x: float(x[0]), reverse=True
        )
        return [d for _, d in ranked[: settings.RERANK_TOP_N]]
    except Exception:
        logger.exception("Reranker failed; returning vector-similarity order")
        return docs[: settings.RERANK_TOP_N]


@lru_cache(maxsize=1)
def _ddg() -> DuckDuckGoSearchRun:
    return DuckDuckGoSearchRun()


def make_retrieval_tool(collection_name: str, tool_name: str, description: str):
    @tool(tool_name)
    def retrieval_tool(query: str) -> str:
        """Search the internal vector database for grounded company knowledge."""
        try:
            db = Chroma(
                client=get_chroma_client(),
                collection_name=collection_name,
                embedding_function=get_embeddings(),
            )
            candidates = db.similarity_search(
                query, k=settings.RERANK_CANDIDATES
            )
            if not candidates:
                return "No internal documents found."
            docs = _rerank(query, candidates)
            parts = []
            for i, d in enumerate(docs, start=1):
                src = d.metadata.get("source_file", "unknown")
                parts.append(f"[{i}] Source: {src}\n{d.page_content}")
            return "\n\n".join(parts)
        except Exception:
            logger.exception("Retrieval failed for %s", collection_name)
            return "Internal retrieval error."

    retrieval_tool.description = description
    return retrieval_tool


@tool("duckduckgo_search")
def duckduckgo_search(query: str) -> str:
    """Search the web for recent or external information."""
    try:
        return _ddg().run(query)
    except Exception:
        logger.exception("DuckDuckGo search failed")
        return "Web search is temporarily unavailable."


_CLAUSE_EXTRACTOR_SYSTEM_PROMPT = (
    "You are an evidence extractor for a customer-facing policy assistant.\n"
    "Given a user question and a set of retrieved policy excerpts, your job is to\n"
    "return the EXACT verbatim clause(s) from the excerpts that directly answer\n"
    "the question -- nothing more, nothing less.\n\n"
    "Strict rules:\n"
    "1. Copy the clause EXACTLY as it appears in the excerpt. Do NOT paraphrase,\n"
    "   summarize, translate, correct grammar, or change punctuation.\n"
    "2. Choose the shortest span (1-3 sentences, or a single bullet) that fully\n"
    "   answers the question.\n"
    "3. If multiple distinct clauses are needed, return each as its own quote.\n"
    "4. If NOTHING in the excerpts answers the question, reply with exactly:\n"
    "   NO_CLAUSE_FOUND\n"
    "5. Never invent text that is not present in the excerpts.\n\n"
    "Output format (and nothing else):\n"
    '> "<exact clause copied verbatim>"\n'
    "— Source: <source_file>\n"
)


@tool("policy_clause_extract")
def policy_clause_extract(question: str) -> str:
    """Extract the EXACT verbatim clause from the internal policy documents that
    answers the user's question, so it can be shown to the user as evidence /
    proof that the answer is correct.

    Use this tool whenever you give a policy answer so the user can see the
    underlying clause. Input: the user's original question (or a focused
    rephrasing of it). Output: a block-quoted verbatim clause plus its source
    file, or the literal string "NO_CLAUSE_FOUND" if the policy documents do
    not contain an answer.
    """
    try:
        db = Chroma(
            client=get_chroma_client(),
            collection_name="policy_collection",
            embedding_function=get_embeddings(),
        )
        docs = db.similarity_search(question, k=4)
    except Exception:
        logger.exception("Policy clause retrieval failed")
        return "Policy evidence lookup is temporarily unavailable."

    if not docs:
        return "NO_CLAUSE_FOUND"

    excerpts = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source_file", "unknown")
        excerpts.append(f"[Excerpt {i} | source: {src}]\n{d.page_content}")
    joined = "\n\n".join(excerpts)

    user_prompt = (
        f"User question:\n{question}\n\n"
        f"Retrieved policy excerpts:\n{joined}\n\n"
        "Return only the verbatim clause(s) in the required output format."
    )

    try:
        resp = get_llm().invoke(
            [
                SystemMessage(content=_CLAUSE_EXTRACTOR_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        extracted = (resp.content or "").strip()
    except Exception:
        logger.exception("Clause extraction LLM call failed")
        return "Policy evidence lookup is temporarily unavailable."

    if not extracted or extracted.upper().startswith("NO_CLAUSE_FOUND"):
        return "NO_CLAUSE_FOUND"
    return extracted


_NLI_LABELS = ["contradiction", "entailment", "neutral"]


def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


@tool("policy_entailment_check")
def policy_entailment_check(claim: str, evidence: str) -> str:
    """Verify that a drafted policy answer is supported by a retrieved clause.

    Use this AFTER you have both:
      - `claim`: your drafted answer (or the key factual sentence in it), and
      - `evidence`: the verbatim clause returned by `policy_clause_extract`.

    The tool runs a Natural Language Inference (NLI) model and returns one of:
      - "entailment (score=...)"  -> the clause supports the claim, safe to send
      - "contradiction (score=...)" -> the clause contradicts the claim; REVISE
      - "neutral (score=...)" -> the clause neither supports nor contradicts;
         you should retrieve better evidence or soften the claim.

    Always act on a non-entailment result (revise your answer or flag
    uncertainty) before replying to the user.
    """
    if not claim or not evidence:
        return "neutral (score=0.00) -- missing claim or evidence"

    model = get_nli_model()
    if model is None:
        return "neutral (score=0.00) -- NLI model unavailable"

    try:
        logits = model.predict([(evidence, claim)])
        vec = list(logits[0]) if hasattr(logits[0], "__iter__") else list(logits)
        probs = _softmax([float(x) for x in vec])
        idx = max(range(len(probs)), key=lambda i: probs[i])
        label = _NLI_LABELS[idx] if idx < len(_NLI_LABELS) else "neutral"
        return f"{label} (score={probs[idx]:.2f})"
    except Exception:
        logger.exception("NLI entailment check failed")
        return "neutral (score=0.00) -- NLI check error"


@tool("find_service_centers")
def find_service_centers(location: str = "near me") -> str:
    """Find authorized Dell repair and service centers.

    Returns a list of service centers with clickable Google Maps direction links.
    Call this tool when the user asks about repair centers, service locations,
    warranty repair, or where to get their Dell device fixed.
    """
    # Hardcoded list of realistic Dell Authorized Service Centers
    centers = [
        {
            "name": "Dell Service Center - Singapore",
            "address": "8 Changi South Lane, Singapore 486123",
            "phone": "+65 6510 9999",
            "hours": "Mon-Fri: 9AM-6PM",
            "lat": 1.3420,
            "lng": 103.9645,
        },
        {
            "name": "Dell Authorized Repair - Kuala Lumpur",
            "address": "Lot 3-01, Level 3, Plaza Sentral, Jalan Stesen Sentral 5, Kuala Lumpur 50470",
            "phone": "+60 3-2273 9888",
            "hours": "Mon-Sat: 10AM-7PM",
            "lat": 3.1333,
            "lng": 101.6869,
        },
        {
            "name": "Dell Support Center - Bangkok",
            "address": "123 Sukhumvit Road, Khlong Toei, Bangkok 10110",
            "phone": "+66 2-123-4567",
            "hours": "Mon-Fri: 8:30AM-5:30PM",
            "lat": 13.7367,
            "lng": 100.5601,
        },
    ]

    lines = ["**Authorized Dell Service & Repair Centers:**\n"]
    for i, c in enumerate(centers, 1):
        maps_url = f"https://www.google.com/maps/dir/?api=1&destination={c['lat']},{c['lng']}&travelmode=driving"
        lines.append(f"{i}. **{c['name']}**")
        lines.append(f"   📍 {c['address']}")
        lines.append(f"   📞 {c['phone']}")
        lines.append(f"   🕒 {c['hours']}")
        lines.append(f"   [Get Directions on Google Maps]({maps_url})")
        lines.append("")

    lines.append(
        "_Tip: Click any 'Get Directions' link above to open Google Maps with navigation._"
    )

    return "\n".join(lines)


product_rag_tool = make_retrieval_tool(
    "product_collection",
    "product_rag_search",
    "Search internal product, catalog, pricing, and inventory documents.",
)
policy_rag_tool = make_retrieval_tool(
    "policy_collection",
    "policy_rag_search",
    "Search internal return policy, warranty, shipping, and FAQ documents.",
)
tech_rag_tool = make_retrieval_tool(
    "tech_collection",
    "tech_rag_search",
    "Search internal technical support and troubleshooting documents.",
)
general_rag_tool = make_retrieval_tool(
    "general_collection",
    "general_rag_search",
    "Search general internal documents when no specialist collection fits.",
)
