"""Streamlit frontend. Run with:  streamlit run app.py"""

import logging

import streamlit as st

from config import has_api_key
from rag import (
    build_retriever,
    load_embeddings,
    load_llm,
    make_standalone_question,
    stream_answer,
    stream_summary,
)
from transcript import TranscriptError, extract_video_id, get_transcript

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎬")


# ---------- Cached resources ----------
# Streamlit reruns this whole script after every click or message.
# Caching stops us from repeating slow work each time.

@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embeddings():
    return load_embeddings()


@st.cache_resource
def get_llm():
    return load_llm()


@st.cache_data(max_entries=5, show_spinner=False)
def get_cached_transcript(video_id: str):
    """Download each transcript once; used for both search and summary."""
    return get_transcript(video_id)


@st.cache_resource(max_entries=5, show_spinner="Reading and indexing the video...")
def get_retriever(video_id: str):
    """Build the index once per video. Failures are not cached."""
    transcript = get_cached_transcript(video_id)
    return build_retriever(transcript, get_embeddings())


# ---------- Helpers ----------

def show_sources(sources: dict):
    """Collapsible panel with the chunks used for one answer."""
    with st.expander("Sources"):
        if sources["search_question"]:
            st.caption(f"Follow-up understood as: {sources['search_question']}")
        for number, chunk in enumerate(sources["chunks"], start=1):
            st.markdown(f"**Chunk {number}**")
            st.text(chunk)


def show_error(message: str, error: Exception):
    """Friendly message on screen, full details in the terminal and an expander."""
    logging.error(message, exc_info=error)
    st.error(message)
    with st.expander("Technical details"):
        st.code(f"{type(error).__name__}: {error}")


# ---------- Page ----------

st.title("🎬 YouTube RAG Chatbot")

if not has_api_key():
    st.error(
        "GOOGLE_API_KEY is missing. Add it to a file named .env in the project "
        "folder, then restart the app."
    )
    st.stop()

# session_state keeps values between reruns, separately for each browser tab.
st.session_state.setdefault("video_id", None)
st.session_state.setdefault("messages", [])

summarize = False

with st.sidebar:
    st.header("Video")
    with st.form("video_form"):
        url = st.text_input(
            "YouTube URL", placeholder="https://www.youtube.com/watch?v=..."
        )
        submitted = st.form_submit_button("Process video")

    if submitted:
        try:
            new_video_id = extract_video_id(url)
            get_retriever(new_video_id)
        except TranscriptError as error:
            st.error(str(error))
        except Exception as error:
            show_error("The video could not be processed.", error)
        else:
            if new_video_id != st.session_state.video_id:
                st.session_state.video_id = new_video_id
                st.session_state.messages = []  # new video, new chat

    if st.session_state.video_id:
        st.success("Ready to chat about this video:")
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")
        summarize = st.button("Summarize video")
        if st.button("Clear chat"):
            st.session_state.messages = []

if not st.session_state.video_id:
    st.info("Paste a YouTube link in the sidebar and click **Process video**.")
    st.stop()

# Redraw the conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            show_sources(message["sources"])

question = st.chat_input("Ask a question about the video")

# The summary is saved like a normal chat turn, so follow-ups work on it too.
if summarize:
    request = "Summarize this video"
    with st.chat_message("user"):
        st.markdown(request)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Reading the whole transcript..."):
                transcript = get_cached_transcript(st.session_state.video_id)
            summary = st.write_stream(stream_summary(transcript, get_llm()))
            if not summary:
                raise ValueError("The model returned an empty summary.")
        except TranscriptError as error:
            st.error(str(error))
        except Exception as error:
            show_error("The summary failed. Check your quota and try again.", error)
        else:
            st.session_state.messages += [
                {"role": "user", "content": request},
                {"role": "assistant", "content": summary},
            ]

if question:
    with st.chat_message("user"):
        st.markdown(question)

    # Pair up earlier messages as (question, answer) for follow-up memory.
    messages = st.session_state.messages
    history = [
        (messages[i]["content"], messages[i + 1]["content"])
        for i in range(0, len(messages) - 1, 2)
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the transcript..."):
                llm = get_llm()
                standalone = make_standalone_question(question, history, llm)
                retriever = get_retriever(st.session_state.video_id)
                docs = retriever.invoke(standalone)

            answer = st.write_stream(stream_answer(standalone, docs, llm))
            if not answer:
                raise ValueError("The model returned an empty answer.")

        except TranscriptError as error:  # index had to be rebuilt and failed
            st.error(str(error))
        except Exception as error:
            show_error(
                "Gemini or the search step failed. Check your API key, quota and "
                "internet connection, then ask again.",
                error,
            )
        else:
            sources = {
                "search_question": standalone if standalone != question else None,
                "chunks": [doc.page_content for doc in docs],
            }
            show_sources(sources)
            # Only successful turns are saved, so errors never enter the memory.
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "sources": sources},
            ]
