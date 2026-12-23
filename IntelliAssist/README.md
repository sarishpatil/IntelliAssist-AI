# IntelliAssist AI: Smart Document AI Assistant

Upload PDF, TXT or DOCX files, then ask questions, search, summarise and analyse them.

## How it works
1. Text is extracted (pypdf, python-docx) and split into overlapping 1000-character chunks.
2. Each chunk is turned into a vector by a BERT-based model (all-MiniLM-L6-v2) and stored in FAISS. A TF-IDF index is built for keyword search.
3. For a question, the 4 closest chunks are retrieved and sent to Gemini with the question (RAG, using LangChain components).
4. Gemini answers with numbered citations; the passages are shown under "Sources".

Summary, sentiment and intent analysis are done by Gemini on the selected document.

## Run it (Python 3.11 or newer)
    python -m venv .venv
    .venv\Scripts\activate        (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

Get a free API key at https://aistudio.google.com/apikey and paste it in the sidebar, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put it there. Never commit the real key.

Run tests with `pip install pytest` and then `pytest`.

## Deploy on Streamlit Community Cloud
Push this folder to GitHub, create an app at https://share.streamlit.io with `app.py` as the main file, and add `GOOGLE_API_KEY = "..."` under Advanced settings > Secrets. Anyone using the deployed app will then use your key's quota.

## Limitations
- Scanned (image-only) PDFs are not read.
- Documents and chat history are kept only for the current session.
- Text is sent to Google's Gemini API, so don't upload private documents.
