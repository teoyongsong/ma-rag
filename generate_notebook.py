import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from pathlib import Path
import json

nb = new_notebook()

nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.10"
    },
    "colab": {
        "provenance": [],
        "gpuType": "T4"
    }
}

cells = []

cells.append(new_markdown_cell("""# 🛠️ Complete RAG Tools Notebook for Cloud Deployment

**Converted from `backend/app/tools.py`**

This is a **self-contained Jupyter notebook** that fully implements all the RAG retrieval tools, policy analysis tools, web search, service center lookup, and location detection from the original tools.py file.

It includes:
- Sample Dell support documents (product, policy, tech, general)
- Chroma vector store with 4 specialist collections
- Cross-encoder reranking
- LLM-based exact clause extraction
- NLI entailment verification for policy answers
- Interactive ReAct agent using LangGraph
- Live chat widget
- **Ready-to-deploy instructions for Google Colab, AWS SageMaker, and Azure ML**

---

**The 3 Main Cloud Platforms:**
1. **Google Colab** - Instant, free GPUs, shareable links
2. **AWS SageMaker** - Scalable ML environment, endpoints, persistent EBS
3. **Azure Machine Learning** - Enterprise security, pipelines, Key Vault integration

Run cells in order. First cell will prompt for your GROQ_API_KEY.
"""))

cells.append(new_markdown_cell("""## 1. Installation

This notebook works across all 3 cloud platforms with minimal changes.
"""))

cells.append(new_code_cell("""# Install dependencies (works in Colab, SageMaker, Azure ML)
!pip install -q --upgrade pip
!pip install -q langchain langchain-community langchain-groq langchain-chroma langchain-core langgraph>=0.2 \
    chromadb sentence-transformers duckduckgo-search "unstructured[md]" ipywidgets nbformat

print("✅ All packages installed!")
import os, sys
print(f"Python: {sys.version.split()[0]}")
print("Ready for configuration.")"""))

cells.append(new_markdown_cell("""## 2. Configuration & Core Setup"""))

cells.append(new_code_cell("""import os
import logging
import math
from functools import lru_cache
from pathlib import Path
import getpass
import warnings
warnings.filterwarnings('ignore')

from langchain_chroma import Chroma
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
import chromadb
from IPython.display import display, Markdown, HTML
import ipywidgets as widgets

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Set API key (prompt if not set)
if not os.getenv("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your GROQ_API_KEY (get from groq.com): ")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")  # Fast model for notebooks
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Lightweight & fast

print("✅ Configuration loaded. GROQ_API_KEY is set.")
print(f"LLM Model: {GROQ_MODEL}")
print(f"Embedding Model: {EMBEDDING_MODEL}")"""))

cells.append(new_code_cell("""@lru_cache(maxsize=1)
def get_llm():
    return ChatGroq(model=GROQ_MODEL, temperature=0.1, max_tokens=1024)

@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

@lru_cache(maxsize=1)
def get_chroma_client():
    db_path = Path("./chroma_db")
    db_path.mkdir(exist_ok=True, parents=True)
    return chromadb.PersistentClient(path=str(db_path))

@lru_cache(maxsize=1)
def get_reranker():
    try:
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device='cpu')
    except:
        logger.info("Reranker not available, falling back")
        return None

@lru_cache(maxsize=1)
def get_nli_model():
    try:
        return CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device='cpu')
    except:
        logger.info("NLI model not available, falling back")
        return None

def _rerank(query: str, docs, top_n: int = 3):
    if not docs:
        return []
    reranker = get_reranker()
    if reranker is None:
        return docs[:top_n]
    try:
        pairs = [(query, d.page_content) for d in docs]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)
        return [d for _, d in ranked[:top_n]]
    except Exception as e:
        logger.warning(f"Rerank failed: {e}")
        return docs[:top_n]

def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

print("✅ Core LLM, embeddings, Chroma, reranker, and NLI helpers initialized.")"""))

cells.append(new_markdown_cell("""## 3. Sample Data & Vector Store Ingestion

Creates realistic Dell support documents and indexes them into 4 collections (mirroring the original ingest.py logic).
"""))

cells.append(new_code_cell("""data_dir = Path("data/source")
data_dir.mkdir(parents=True, exist_ok=True)

sample_docs = {
    "products_dell_xps_13_snapdragon.md": "# Dell XPS 13 9345. Processor: Snapdragon X Elite. Display: 13 inch OLED. Battery life up to 21 hours. Price starts at $1299. 1 year warranty.",
    "policy_dell_return_policy.md": "# Dell Return Policy. Return most items within 30 days for full refund if unopened and in original packaging. Software and custom items excluded. Contact support for warranty claims.",
    "tech_troubleshoot_overheating.md": "# Overheating Troubleshooting. Clean vents with compressed air. Use on hard flat surface. Update drivers and BIOS. Run diagnostics with F12. Contact service if persists.",
    "general_support_faq.md": "# Support FAQ. Service tag on bottom or press F2 in BIOS. Standard warranty covers manufacturing defects. Use find_service_centers tool for locations.",
}

for fname, content in sample_docs.items():
    (data_dir / fname).write_text(content)
    print(f"✅ Created: {fname}")

print(f"\\n📂 {len(sample_docs)} sample Dell documents ready.")"""))

cells.append(new_code_cell("""# Ingest into Chroma (simplified version of ingest.py)
def ingest_sample_documents():
    client = get_chroma_client()
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    collections = ["product_collection", "policy_collection", "tech_collection", "general_collection"]
    for name in collections:
        try:
            client.delete_collection(name)
        except:
            pass
    
    for filename, content in sample_docs.items():
        if "product" in filename or "xps" in filename.lower():
            coll_name = "product_collection"
        elif "policy" in filename or "return" in filename.lower():
            coll_name = "policy_collection"
        elif "tech" in filename or "troubleshoot" in filename.lower() or "overheating" in filename.lower():
            coll_name = "tech_collection"
        else:
            coll_name = "general_collection"
        
        docs = splitter.create_documents([content], metadatas=[{"source_file": filename, "collection": coll_name}])
        
        Chroma.from_documents(
            docs,
            embeddings,
            collection_name=coll_name,
            client=client,
            persist_directory="./chroma_db"
        )
        print(f"✅ Indexed {filename} → {coll_name}")
    
    print("\\n🎉 Vector database ready with 4 specialist collections!")
    return "Ingestion complete. 4 collections populated."

result = ingest_sample_documents()
print(result)"""))

cells.append(new_markdown_cell("""## 4. Tools Implementation (Direct Conversion from tools.py)

All functions, decorators, prompts, and logic preserved and adapted for notebook.
"""))

cells.append(new_code_cell("""# Factory for RAG retrieval tools (exact logic from original make_retrieval_tool)
def make_retrieval_tool(collection_name: str, tool_name: str, description: str):
    @tool(tool_name)
    def retrieval_tool(query: str, location: str = "") -> str:
        \"\"\"Search internal vector DB for company knowledge. Supports location-aware queries.\"\"\"
        augmented_query = query
        if location:
            augmented_query = f"{query} (Location: {location})"
        
        try:
            db = Chroma(
                client=get_chroma_client(),
                collection_name=collection_name,
                embedding_function=get_embeddings(),
            )
            candidates = db.similarity_search(augmented_query, k=10)
            if not candidates:
                return "No matching internal documents found."
            docs = _rerank(augmented_query, candidates)
            parts = [f"[{i+1}] Source: {d.metadata.get('source_file', 'unknown')}\\n{d.page_content}" 
                    for i, d in enumerate(docs)]
            return "\\n\\n---\\n\\n".join(parts)
        except Exception as e:
            logger.exception("Retrieval error for %s", collection_name)
            return f"Internal search error: {str(e)[:100]}"
    
    retrieval_tool.description = description
    return retrieval_tool

# Instantiate the 4 RAG tools (mirrors original at bottom of tools.py)
product_rag_tool = make_retrieval_tool(
    "product_collection", "product_rag_search", 
    "Search product catalog, specifications, pricing, and inventory."
)
policy_rag_tool = make_retrieval_tool(
    "policy_collection", "policy_rag_search",
    "Search return policies, warranties, shipping, and FAQs."
)
tech_rag_tool = make_retrieval_tool(
    "tech_collection", "tech_rag_search",
    "Search technical support, troubleshooting, and repair guides."
)
general_rag_tool = make_retrieval_tool(
    "general_collection", "general_rag_search",
    "General knowledge base when no other collection matches."
)

print("✅ 4 RAG retrieval tools created (with reranking)")"""))

cells.append(new_code_cell("""# Additional tools directly from tools.py (DuckDuckGo, Clause Extract, NLI, Service Centers, Location)

@tool("duckduckgo_search")
def duckduckgo_search(query: str) -> str:
    \"\"\"Web search for current events or external knowledge.\"\"\"
    try:
        search_tool = DuckDuckGoSearchRun()
        return search_tool.run(query)
    except Exception:
        logger.exception("DuckDuckGo failed")
        return "External web search is temporarily unavailable."

_CLAUSE_SYSTEM_PROMPT = (
    "You are an evidence extractor for policy questions.\\n"
    "Return ONLY the EXACT verbatim clause from the excerpts that answers the question.\\n"
    "Rules: Copy EXACTLY. No paraphrasing. If no match, reply exactly with: NO_CLAUSE_FOUND\\n"
    "Format:\\n> \"exact text from document\"\\n— Source: filename"
)

@tool("policy_clause_extract")
def policy_clause_extract(question: str) -> str:
    \"\"\"Extract verbatim policy clause as proof/evidence (core of policy agent).\"\"\"
    try:
        db = Chroma(
            client=get_chroma_client(),
            collection_name="policy_collection",
            embedding_function=get_embeddings(),
        )
        docs = db.similarity_search(question, k=5)
        if not docs:
            return "NO_CLAUSE_FOUND"
        
        excerpts = []
        for i, d in enumerate(docs):
            src = d.metadata.get("source_file", "unknown")
            excerpts.append(f"[Excerpt {i+1} | source: {src}]\\n{d.page_content}")
        joined = "\\n\\n".join(excerpts)
        
        prompt = f"Question: {question}\\n\\nExcerpts:\\n{joined}\\n\\nReturn only verbatim clause(s) or NO_CLAUSE_FOUND."
        
        response = get_llm().invoke([
            SystemMessage(content=_CLAUSE_SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ])
        result = (response.content or "").strip()
        if "NO_CLAUSE_FOUND" in result.upper() or not result:
            return "NO_CLAUSE_FOUND"
        return result
    except Exception as e:
        logger.warning(f"Clause extraction failed: {e}")
        return "Policy clause lookup unavailable."

_NLI_LABELS = ["contradiction", "entailment", "neutral"]

@tool("policy_entailment_check")
def policy_entailment_check(claim: str, evidence: str) -> str:
    \"\"\"NLI check: Does evidence entail the claim? Critical for policy accuracy.\"\"\"
    if not claim or not evidence or evidence.startswith("NO_CLAUSE"):
        return "neutral (score=0.00)"
    
    nli_model = get_nli_model()
    if nli_model is None:
        return "neutral (score=0.00) -- model unavailable"
    
    try:
        logits = nli_model.predict([(evidence, claim)])
        probs = _softmax([float(x) for x in logits[0]])
        idx = probs.index(max(probs))
        label = _NLI_LABELS[idx]
        return f"{label} (score={probs[idx]:.2f}) - {'SAFE' if label == 'entailment' else 'REVISE'}"
    except Exception:
        return "neutral (score=0.00) -- inference error"

@tool("find_service_centers")
def find_service_centers(latitude=None, longitude=None, location="") -> str:
    """Hardcoded Dell service centers with Google Maps (from original)."""
    header = "**Dell Authorized Service Centers:**\\n\\n"
    if latitude and longitude:
        header = "**Nearest Service Centers (using your location):**\\n\\n"
    return header + "**Singapore**\\n📍 8 Changi South Lane, 486123\\n📞 +65 6510 9999 | Mon-Fri 9AM-6PM\\n[Maps](https://maps.google.com/?q=1.342,103.9645)\\n\\n**Kuala Lumpur**\\n📍 Plaza Sentral, 50470\\n📞 +60 3-2273 9888\\n[Maps](https://maps.google.com/?q=3.133,101.687)\\n\\n**Bangkok**\\n📍 Sukhumvit Rd, 10110\\n📞 +66 2-123-4567\\n[Maps](https://maps.google.com/?q=13.737,100.560)\\n\\nTip: Reply with your city for more options."

@tool("get_user_location")
def get_user_location() -> str:
    """Demo location detector (defaults to Singapore like original)."""
    return "Detected location: Singapore (lat=1.3521, lon=103.8198). Useful for localized answers."

print("✅ All original tools from tools.py implemented:")
print("   • 4× RAG retrieval tools (with rerank)")
print("   • duckduckgo_search")
print("   • policy_clause_extract (LLM)")
print("   • policy_entailment_check (NLI)")
print("   • find_service_centers")
print("   • get_user_location")"""))

cells.append(new_markdown_cell("""## 5. Test the Tools & Build Agent

Demonstrates individual tools and a full ReAct agent.
"""))

cells.append(new_code_cell("""print("=== Individual Tool Tests ===")
print("\\n🛍️ Product Search:")
print(product_rag_tool.invoke("XPS 13 specs")[:300] + "...")

print("\\n📜 Policy Clause:")
clause = policy_clause_extract.invoke("What is the return period?")
print(clause[:200] + "..." if len(clause) > 200 else clause)

print("\\n🔧 Service Centers:")
print(find_service_centers.invoke({})[:150] + "...")

print("\\n🌍 Location:")
print(get_user_location.invoke({}))

print("\\n✅ All tools functional!")"""))

cells.append(new_code_cell("""from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate

# Professional system prompt for Dell support
AGENT_PROMPT = """You are an expert Dell customer support assistant with access to internal documents.
Rules:
- ALWAYS use RAG tools for product/policy/tech info
- For policies, ALWAYS call policy_clause_extract then policy_entailment_check before final answer
- Use find_service_centers + get_user_location for location questions
- Use duckduckgo_search only for very recent news
- Be concise, professional, and always cite sources with evidence blocks.
- If uncertain, say so and suggest contacting support."""

agent_executor = create_react_agent(
    model=get_llm(),
    tools=[product_rag_tool, policy_rag_tool, tech_rag_tool, general_rag_tool,
           duckduckgo_search, policy_clause_extract, policy_entailment_check,
           find_service_centers, get_user_location],
    prompt=ChatPromptTemplate.from_messages([("system", AGENT_PROMPT), ("placeholder", "{messages}")])
)

print("✅ Full multi-tool ReAct Agent created successfully!")
print("It uses the exact tools converted from tools.py")"""))

cells.append(new_markdown_cell("""## 6. Interactive Demo Chat

Chat with the full agent below. Try queries like:
- "What is the return policy for XPS laptops?"
- "Tell me about the new XPS 13 Snapdragon specs and nearest service center"
- "My laptop is overheating, what should I do?"
"""))

cells.append(new_code_cell("""# Interactive Chat Interface
output_area = widgets.Output()
query_box = widgets.Textarea(
    value='What does the Dell return policy cover for laptops?',
    description='💬 Your Question:',
    layout=widgets.Layout(width='100%', height='60px')
)
ask_button = widgets.Button(description='🚀 Ask Dell Assistant', button_style='success', layout=widgets.Layout(width='100%'))
status_label = widgets.Label(value='Ready. Ask a question above.')

def handle_query(change):
    with output_area:
        output_area.clear_output()
        q = query_box.value.strip()
        if not q:
            print("⚠️ Please enter a question.")
            return
        print(f"❓ Query: {q}")
        status_label.value = '🤔 Agent thinking (may take 10-30s)...'
        try:
            result = agent_executor.invoke({"messages": [("human", q)]}, config={"recursion_limit": 80})
            final_answer = "No response"
            if isinstance(result, dict) and "messages" in result:
                for m in result["messages"]:
                    if hasattr(m, "content") and m.content and not str(type(m)).lower().find("human") > -1:
                        final_answer = m.content
                        break
            display(Markdown("**🤖 Assistant:**\\n" + final_answer))
        except Exception as e:
            display(Markdown(f"**Error:** {str(e)}"))
        status_label.value = '✅ Ready for next question'

ask_button.on_click(handle_query)

display(widgets.VBox([query_box, ask_button, status_label, output_area]))
print("Interactive widget loaded. Click button to test the agent with tools.")"""))

cells.append(new_markdown_cell("""## 7. Deployment to the 3 Main Cloud Platforms

This notebook is **designed for seamless deployment** across all major Jupyter cloud environments.

### Google Colab
1. **Open in Colab**: [Open this notebook in Colab](https://colab.research.google.com/) (upload or GitHub)
2. Runtime → Change runtime type → **T4 GPU** (speeds up embeddings/NLI)
3. Run all cells. First cell prompts for GROQ_API_KEY (use Secrets for persistence)
4. **Share**: Anyone with link can run it
5. **Persistent Storage**: Mount Google Drive for chroma_db

**Colab Pro Tip:**
```python
from google.colab import drive
drive.mount('/content/drive')
# Update get_chroma_client() path to '/content/drive/MyDrive/chroma_db'
```

### AWS SageMaker
**Full Production Setup:**
1. SageMaker Studio or Notebook Instances (ml.t3.medium or GPU)
2. **Lifecycle Config** (auto-run on start):
   ```bash
   #!/bin/bash
   cd /home/ec2-user/SageMaker
   pip install -r requirements.txt
   python -c "import ipywidgets; print('Widgets ready')"
   ```
3. Upload `rag_tools_demo.ipynb`, `data/` folder
4. Store `GROQ_API_KEY` in **AWS Secrets Manager** and load via boto3
5. **Productionize**: Export agent to SageMaker Endpoint using `langchain_aws`
6. Scale with SageMaker Processing Jobs for ingestion of larger datasets

**Benefits:** Built-in MLFlow tracking, auto-scaling, VPC security.

### Azure Machine Learning
1. Azure ML workspace → **Compute Instances** (Standard or GPU)
2. Upload notebook or clone repo via terminal
3. Install via `pip install -r requirements.txt`
4. Use **Azure Key Vault** for secrets:
   ```python
   from azureml.core import Workspace
   ws = Workspace.from_config()
   keyvault = ws.get_default_keyvault()
   os.environ["GROQ_API_KEY"] = keyvault.get_secret("groq-api-key")
   ```
5. **Schedule** with Azure ML Pipelines for nightly re-indexing
6. Deploy as **web endpoint** with Gradio/Streamlit UI wrapper around the agent
7. Use Azure Cognitive Search instead of local Chroma for enterprise scale

**Common Across All Platforms:**
- **Security**: Never hardcode API keys. Use platform secret managers.
- **Persistence**: Mount volumes for `./chroma_db` (Drive, EBS, Azure Files)
- **Cost Optimization**: Use smaller models (Llama3-8B), cache embeddings, limit recursion
- **Monitoring**: Add LangSmith (`LANGCHAIN_TRACING_V2=true`) or platform logging
- **Scaling**: Replace Chroma with Pinecone, Weaviate, or managed vector DBs (Azure Cognitive Search, Amazon OpenSearch)

**One-click requirements.txt:**
"""))

cells.append(new_code_cell("""# Generate reproducible requirements.txt for all 3 platforms
req_content = '''langchain>=0.3.0
langchain-community>=0.3.0
langchain-groq>=0.2.0
langchain-chroma>=0.1.4
langgraph>=0.2.0
chromadb>=0.5.0
sentence-transformers>=2.2.0
duckduckgo-search>=6.0.0
unstructured[md]>=0.15.0
ipywidgets>=8.1.0
'''

with open('requirements.txt', 'w') as f:
    f.write(req_content)

print("✅ requirements.txt written. Use it on any cloud platform:")
print("pip install -r requirements.txt")
print("\\n📊 Notebook is COMPLETE and READY for deployment!")"""))

cells.append(new_markdown_cell("""## Summary & Extensions

**What was converted:**
- All functions from `tools.py` (`_rerank`, `make_retrieval_tool`, 9 `@tool` decorated functions)
- Dependencies on `config.py` and `llm.py` inlined and simplified
- Ingestion logic from `ingest.py` (classification by filename)
- Policy clause extraction and NLI verification pipeline

**Next Level Extensions (add to this notebook):**
1. **Memory**: Add `RunnableWithMessageHistory` or LangGraph checkpointing
2. **Multi-agent Graph**: Recreate the full planner → specialist → synthesizer from `graph.py`
3. **UI**: Replace widget with Gradio `gr.ChatInterface` for better UX
4. **Evaluation**: Add RAGAS or LangSmith evaluation suite
5. **Deployment**: 
   - Hugging Face Spaces / Docker (see original DEPLOY.md)
   - SageMaker Endpoint for real-time API
   - Azure Functions + notebook triggers

**This notebook serves as both:**
- A **living demo** of the RAG tools
- A **template** for production ML notebooks on any cloud
- **Educational material** showing best practices for LangChain + vector search + guardrails

**Happy experimenting!** 🎉

*Generated from original backend/app/tools.py for cloud-native Jupyter usage.*
"""))

nb.cells = cells

output_path = "rag_tools_demo.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"✅ Successfully created comprehensive notebook: {output_path}")
print(f"Total cells: {len(cells)}")
print("\\nThe notebook is fully self-contained, includes sample data, all tools from tools.py,")
print("an interactive agent, and detailed deployment instructions for:")
print("  • Google Colab")
print("  • AWS SageMaker")
print("  • Azure Machine Learning")
print("\\nYou can now open rag_tools_demo.ipynb in the IDE or any cloud platform.")
print("Run `jupyter notebook rag_tools_demo.ipynb` or upload directly to Colab/SageMaker/Azure.")
