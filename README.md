# RAG Chatbot with LangChain, Chroma, OpenAI, and Streamlit

A small document-question-answering app. Upload PDF, TXT, or Markdown files, index them in a local Chroma vector database, and ask questions in a chat interface. Answers are grounded in retrieved chunks and show the source file/page where available.

## Features

- PDF, TXT, and Markdown upload
- PDF page metadata retained for source references
- Text chunking with overlap
- OpenAI embeddings (`text-embedding-3-small`)
- Persistent local Chroma vector store (`./chroma_db`)
- Conversation-aware follow-up question rewriting
- Source labels in answers and expandable source excerpts
- Re-indexing a file with the same filename replaces its previous chunks

## 1. Create and activate a virtual environment

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

## 3. Add your OpenAI API key

Copy `.env.example` to `.env` and set your key:

```env
OPENAI_API_KEY=your_real_api_key
```

You can also enter the key in the app's sidebar. Do not commit `.env` or share your key.

## 4. Run the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, upload one or more files in the sidebar, and click **Index documents**. Then ask a question in the chat box.

## How the RAG flow works

1. **Load:** extract text from PDF pages or decode TXT/Markdown files.
2. **Split:** create overlapping chunks with `RecursiveCharacterTextSplitter`.
3. **Embed and store:** generate embeddings and store the chunks in persistent Chroma.
4. **Retrieve:** rewrite follow-up questions as standalone queries and search for the most relevant chunks.
5. **Generate:** send the retrieved context and recent conversation history to the chat model. The prompt instructs the model to answer only from the retrieved context and cite source labels.

## Customize

- Change `DEFAULT_CHAT_MODEL` in `app.py` to a chat model available to your OpenAI account.
- Change `EMBEDDING_MODEL`, `CHUNK_SIZE`, and `CHUNK_OVERLAP` near the top of `app.py`.
- Change the `top_k` slider range/default to retrieve more or fewer chunks.
- The local Chroma index is stored in `chroma_db/`. Delete that folder to reset the knowledge base. Re-index all documents after changing the embedding model.

## Notes

- This is a local-development starter, not a production multi-user deployment.
- OpenAI API usage may incur charges.
- Uploaded document text is sent to OpenAI for embedding, and retrieved text is sent to the chat model to generate answers. Do not upload confidential material unless your organization's policies permit it.
- Scanned PDFs that contain only images need OCR before this app can retrieve their contents.
