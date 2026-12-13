# YouTube RAG Chatbot

Ask questions about any YouTube video and get answers grounded in its transcript. Built with Streamlit, LangChain and Google Gemini.

![App screenshot](screenshot.png)

## Features

- **Chat with a video:** paste a YouTube link, then ask questions in plain language.
- **Retrieval-augmented answers:** the app finds the most relevant parts of the transcript and answers only from them. If the transcript does not contain the answer, it says so.
- **Follow-up memory:** questions like "what else did he say about it?" work, because the last few exchanges are used to rewrite a follow-up into a complete question.
- **Source panel:** every answer has a collapsible section showing the exact transcript chunks that were used.
- **Video summary:** one click summarizes the whole transcript, not just a few chunks.
- **Friendly error handling:** clear messages for invalid links, videos without captions, blocked YouTube requests, a missing API key and Gemini failures.
- **Fast reruns:** the embedding model and each video's index are cached, so they are not rebuilt on every interaction.

## How it works

```
YouTube link -> transcript -> split into chunks -> embeddings -> vector store
                                                                     |
question -> (rewrite if follow-up) -> retrieve top 4 chunks -> prompt -> Gemini -> answer + sources
```

| Step | Choice |
|---|---|
| Transcript | `youtube-transcript-api` (English captions) |
| Chunking | `RecursiveCharacterTextSplitter`, 1000 characters, 200 overlap |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (runs locally) |
| Vector store | LangChain `InMemoryVectorStore`, top 4 chunks |
| LLM | Google Gemini via `langchain-google-genai` |
| UI | Streamlit chat interface |

## Project structure

```
yt-chatbot/
├── app.py            # Streamlit interface
├── config.py         # Model names, chunk size, retrieval settings
├── transcript.py     # URL parsing and transcript fetching
├── rag.py            # Embeddings, retriever, prompts and answer streaming
├── requirements.txt
└── utube_chatbot.ipynb   # Original notebook prototype
```

## Run locally

1. Clone the repository and create an environment (Python 3.11 recommended).

2. Install the packages:

   ```
   pip install -r requirements.txt
   ```

3. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/) and create a file named `.env` in the project folder:

   ```
   GOOGLE_API_KEY=your_key_here
   ```

4. Start the app:

   ```
   python -m streamlit run app.py
   ```

5. Open `http://localhost:8501`, paste a YouTube link in the sidebar and click **Process video**.

## Limitations

- Only videos with English captions are supported.
- The index is kept in memory, so it is rebuilt after the app restarts.
- YouTube often blocks transcript requests from cloud servers, so the app works best when run locally.

## Tech stack

Python, Streamlit, LangChain, Google Gemini, sentence-transformers, youtube-transcript-api
