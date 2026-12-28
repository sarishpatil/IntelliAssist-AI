# IntelliAssist AI: Smart Document AI Assistant

Upload PDF, Word or text files, ask questions in plain words, and see the passage each answer came from. It can also search, summarise, and analyse sentiment and intent.

**Live app:** https://intelliassist-ai-cmuhzyfv3fcazregjyxyp5.streamlit.app/

Capstone project for the LaunchED internship (Artificial Intelligence), by Sarish Chandrakant Patil, BTech CS, VIT Pune.

## How it works
1. Text is read from the file (pypdf, python-docx) and split into overlapping pieces of up to 500 characters.
2. A BERT-based model (all-MiniLM-L6-v2) turns each piece into a vector, stored in FAISS. A TF-IDF index is built for keyword search.
3. For a question, the 4 closest pieces are sent to Gemini with the question (RAG, using LangChain components).
4. Gemini answers with numbered citations, and the pieces are shown under "Sources".

Summary, sentiment and intent are done by Gemini on the selected document.

## Files
Everything is in the `IntelliAssist` folder:

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit screens |
| `core.py` | Reading files, splitting, searching, asking Gemini |
| `tests/test_core.py` | Automated tests (stand-in models, no key needed) |
| `tests/evaluate_search.py` | Compares meaning search with keyword search |
| `sample_docs/` | Two made-up sample files |

## Search test
12 questions on `library_handbook.docx` (9 pieces). "First" means the right piece was the first result.

| Questions | Meaning search | Keyword search |
| --- | --- | --- |
| Same words as the document | 4 of 6 first | 6 of 6 first |
| Different words | 5 of 6 first | 2 of 6 first |
| Right piece in the 4 sent to Gemini | 12 of 12 | 11 of 12 |

This is a small test on one short document. The 500-character size was chosen using the same questions, so expect lower scores on other files.

## Run it (Python 3.12)
    cd IntelliAssist
    py -3.12 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

On Mac or Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate`. FAISS did not install on Python 3.15.

Get a Gemini API key at https://aistudio.google.com/apikey and paste it in the sidebar. Never put the key in the code or on GitHub.

Tests: `pip install pytest`, then `pytest`. Search comparison: `python tests/evaluate_search.py`.

## Deploy on Streamlit Community Cloud
Create an app at https://share.streamlit.io with `IntelliAssist/app.py` as the main file, choose Python 3.12, and add `GOOGLE_API_KEY = "..."` (with the quotes) under Secrets. Everyone who opens the app then uses that key's quota.

## Limitations
- Scanned (image-only) PDFs are not read.
- Documents and chats are kept only for the current session.
- Text is sent to Google's Gemini API, so don't upload private documents.
