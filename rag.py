"""The RAG pipeline from the notebook, plus follow-up question handling."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MAX_HISTORY_TURNS,
    TOP_K,
)

# The answer prompt, unchanged from the notebook.
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

# Used only for follow-ups: "what else did he say about it?" has no meaning
# to the retriever, so we first rewrite it as a complete question.
condense_prompt = PromptTemplate.from_template(
    """Rewrite the follow-up question so that it makes sense without the chat history.
Replace words such as "he", "it" or "that" with what they refer to.
If the question already makes sense on its own, return it unchanged.
Do not answer the question. Return only the question.

Chat history:
{history}

Follow-up question: {question}
Standalone question:"""
)


# Used only by the "Summarize video" button. It gets the whole transcript,
# not just 4 chunks, so that no topic is missed.
summary_prompt = PromptTemplate.from_template(
    """Summarize the video using ONLY the transcript below.
Start with a short overview, then list the main topics as bullet points.

Transcript:
{transcript}"""
)


def load_embeddings():
    """Load the local embedding model (slow the first time)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_llm():
    """Create the Gemini chat model."""
    return ChatGoogleGenerativeAI(model=LLM_MODEL)


def build_retriever(transcript: str, embeddings):
    """Split the transcript, embed the chunks and return a retriever."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.create_documents([transcript])

    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(chunks)

    return vector_store.as_retriever(search_kwargs={"k": TOP_K})


def format_docs(retrieved_docs):
    """Join the retrieved chunks into one context string."""
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


def make_standalone_question(question: str, history: list, llm) -> str:
    """Rewrite a follow-up using recent history.

    history is a list of (question, answer) pairs, oldest first.
    The first question of a chat is returned as it is.
    """
    if not history:
        return question

    history_text = "\n".join(
        f"User: {past_question}\nAssistant: {past_answer}"
        for past_question, past_answer in history[-MAX_HISTORY_TURNS:]
    )
    chain = condense_prompt | llm | StrOutputParser()
    rewritten = chain.invoke({"history": history_text, "question": question}).strip()
    return rewritten or question


def stream_answer(question: str, docs: list, llm):
    """Answer the question from the retrieved chunks, piece by piece.

    The notebook's chain did retrieval and answering in one go. Here the caller
    retrieves first, so that it can also show the chunks that were used.
    """
    chain = prompt | llm | StrOutputParser()
    return chain.stream({"context": format_docs(docs), "question": question})


def stream_summary(transcript: str, llm):
    """Summarize the full transcript, piece by piece."""
    chain = summary_prompt | llm | StrOutputParser()
    return chain.stream({"transcript": transcript})

