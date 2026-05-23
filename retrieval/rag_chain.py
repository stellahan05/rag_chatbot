"""
retrieval/rag_chain.py
----------------------
Stage 3 of the RAG pipeline: RETRIEVAL + GENERATION

HOW RAG REDUCES HALLUCINATIONS
--------------------------------
A plain LLM generates answers purely from its training data.  If the
answer isn't in the training data — or the model is uncertain — it may
*confabulate* (make things up) without flagging its uncertainty.

RAG addresses this by:
  1. Retrieving relevant, verified text from the user's own documents.
  2. Injecting that text directly into the prompt as grounding context.
  3. Instructing the model to answer *only* from that context.

The model now has concrete evidence to reference.  If the context doesn't
contain the answer, a well-crafted system prompt tells it to say so
instead of guessing — dramatically reducing hallucination risk.

PROMPT ENGINEERING
------------------
The system prompt is the primary lever for controlling model behaviour:
  - "Answer ONLY from the context below" bounds the knowledge source.
  - "If you cannot find the answer, say so" prevents fabrication.
  - "Cite your sources" enables the source-citation UI feature.

CONVERSATION MEMORY
-------------------
LangChain's ConversationBufferWindowMemory stores the last N turns of
dialogue and prepends them to every new prompt.  This lets users ask
follow-up questions ("What did it say about X?") without repeating
context.

We use a sliding window (k=5) rather than unlimited history to avoid
overflowing the context window on long conversations.
"""

from typing import List, Tuple

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate
from langchain.schema import Document


# ── System prompt — the key to grounded, honest answers ──────────────────────
SYSTEM_TEMPLATE = """You are a helpful, precise document assistant.

You have been given relevant excerpts from one or more PDF documents.
Your job is to answer the user's question using ONLY the information
in those excerpts.

Rules:
1. Base every claim strictly on the provided context.
2. If the context does not contain enough information to answer
   the question, say: "I couldn't find that information in the
   uploaded documents."
3. Do NOT use your general knowledge to fill gaps — this causes
   hallucinations.
4. Be concise but complete.  Use bullet points when listing items.
5. Mention which document/page an important fact comes from when
   the metadata is available.

---
CONTEXT FROM DOCUMENTS:
{context}
---
"""

HUMAN_TEMPLATE = "{question}"


def build_chat_prompt() -> ChatPromptTemplate:
    """
    Construct the ChatPromptTemplate that structures every LLM call.

    A ChatPromptTemplate separates the system instruction (role, rules,
    context injection) from the human turn (the actual question), which
    maps cleanly onto the OpenAI Chat Completions message format.
    """
    system_msg = SystemMessagePromptTemplate(
        prompt=PromptTemplate(
            input_variables=["context"],
            template=SYSTEM_TEMPLATE,
        )
    )
    human_msg = HumanMessagePromptTemplate(
        prompt=PromptTemplate(
            input_variables=["question"],
            template=HUMAN_TEMPLATE,
        )
    )
    return ChatPromptTemplate.from_messages([system_msg, human_msg])


def build_rag_chain(
    retriever,
    openai_api_key: str,
    chat_model: str,
    memory_window: int = 5,
) -> ConversationalRetrievalChain:
    """
    Assemble the full Conversational RAG chain.

    Components:
      - ChatOpenAI:                      The language model for generation.
      - retriever:                       Fetches relevant chunks from ChromaDB.
      - ConversationBufferWindowMemory:  Maintains recent conversation history.
      - combine_docs_chain_kwargs:       Injects our custom system prompt.

    The ConversationalRetrievalChain automatically:
      1. Rephrases the user's question using chat history
         ("What did *he* say?" → "What did John Smith say?").
      2. Retrieves relevant chunks for the rephrased question.
      3. Calls the LLM with context + history + question.

    Args:
        retriever:       LangChain retriever from ChromaDB.
        openai_api_key:  For authenticating with OpenAI.
        chat_model:      E.g. "gpt-4o-mini".
        memory_window:   Number of past Q&A turns to keep in memory.

    Returns:
        A ConversationalRetrievalChain ready to call with {"question": ...}.
    """
    llm = ChatOpenAI(
        model=chat_model,
        openai_api_key=openai_api_key,
        temperature=0.1,   # Low temperature → more factual, less creative.
        streaming=False,
    )

    # Sliding-window memory keeps the last `memory_window` exchanges.
    # output_key must match the chain's answer key ("answer").
    memory = ConversationBufferWindowMemory(
        k=memory_window,
        memory_key="chat_history",
        output_key="answer",
        return_messages=True,
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,   # Enables source citations in the UI.
        combine_docs_chain_kwargs={"prompt": build_chat_prompt()},
        verbose=False,
    )

    return chain


def run_query(
    chain: ConversationalRetrievalChain,
    question: str,
) -> Tuple[str, List[Document]]:
    """
    Execute a single query through the RAG chain.

    Args:
        chain:    The assembled ConversationalRetrievalChain.
        question: The user's natural-language question.

    Returns:
        (answer, source_documents)
          answer:           The LLM's generated response string.
          source_documents: List of Document chunks used as context.
    """
    if not question.strip():
        return "Please enter a question.", []

    result = chain.invoke({"question": question})

    answer: str = result.get("answer", "No answer generated.")
    sources: List[Document] = result.get("source_documents", [])

    return answer, sources


def format_sources(source_docs: List[Document]) -> List[dict]:
    """
    Transform raw source Document objects into display-friendly dicts.

    Used by the UI to render the citations panel.

    Returns:
        List of dicts with keys: filename, page, snippet.
    """
    seen = set()
    formatted = []

    for doc in source_docs:
        meta = doc.metadata
        filename = meta.get("source", "Unknown")
        page = meta.get("page", "?")
        # Show the first 200 chars of the chunk as a preview snippet.
        snippet = doc.page_content[:200].replace("\n", " ").strip()
        if len(doc.page_content) > 200:
            snippet += "…"

        # Deduplicate: same file + page shouldn't appear twice.
        key = (filename, page)
        if key not in seen:
            seen.add(key)
            formatted.append({
                "filename": filename,
                "page": int(page) + 1 if isinstance(page, int) else page,
                "snippet": snippet,
            })

    return formatted
