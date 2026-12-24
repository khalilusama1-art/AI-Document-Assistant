# AI Document Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) app built with Streamlit, Sentence Transformers, FAISS and Groq.

## Features

- Upload PDF, DOCX, TXT and Markdown (`.md`) documents.
- Load publicly shared Google Drive files or folders.
- Extract text while retaining filenames and page numbers where available.
- Split text into overlapping chunks.
- Create embeddings with `all-MiniLM-L6-v2`.
- Search using FAISS semantic similarity and keyword matching.
- Ask questions using Groq `openai/gpt-oss-120b`.
- Display retrieved source chunks below each answer.
- Cache the embedding model and chunk embeddings to avoid repeating work.

## 1. Create a Groq API key

1. Open https://console.groq.com/keys
2. Sign in and create an API key.
3. Keep the key private. Do not paste it into `app.py` or commit it to GitHub.

## 2. Run locally

Python 3.10 or newer is required. Python 3.11 is a practical choice.

Open a terminal in the project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

Create a folder named `.streamlit`, then create a file inside it named `secrets.toml`:

```toml
GROQ_API_KEY = "paste_your_groq_api_key_here"
```

Run the app:

```bash
streamlit run app.py
```

## 3. Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt` and `README.md`.
3. Open https://share.streamlit.io/ and deploy the repository.
4. In the deployed app, open **App settings → Secrets**.
5. Add the following TOML secret:

```toml
GROQ_API_KEY = "paste_your_groq_api_key_here"
```

6. Save the secret and reboot the app if required.

Do not upload `.streamlit/secrets.toml` to GitHub.

## 4. Google Drive access

- The file or folder must be shared as **Anyone with the link – Viewer**.
- Paste a Google Drive file link or folder link in the Google Drive tab.
- The app downloads supported PDF, DOCX, TXT and MD files.
- Private files requiring Google account authentication are not supported in this version.
- Google Drive may apply download limits or block public downloads. If that happens, download the file and use the local uploader.

## 5. Important notes

- PDF page numbers are preserved.
- DOCX, TXT and MD files do not have reliable page boundaries, so their page is shown as unavailable.
- Scanned/image-only PDFs need OCR. OCR is not included in this simple version.
- The first embedding-model download can take time and requires internet access.
- Embeddings are cached by chunk text. The app also retains the FAISS index in Streamlit session state, so questions do not recreate document embeddings.
- Streamlit session state is temporary. If the app session resets or the server restarts, upload/process the documents again.
- FAISS is CPU-based in this project.

## 6. How the RAG pipeline works

1. **Load:** Upload files or download public Drive files.
2. **Extract:** Read text from each supported file.
3. **Chunk:** Split text into overlapping pieces and keep source metadata.
4. **Embed:** Convert each chunk into a numerical vector.
5. **Index:** Store vectors in a FAISS index.
6. **Retrieve:** Convert the question into a vector and combine semantic and keyword search.
7. **Generate:** Send the question and retrieved text to Groq.
8. **Cite sources:** Show the source filename, page when available, and retrieved text.

## Troubleshooting

- **Missing Groq key:** Check the `GROQ_API_KEY` value in Streamlit Secrets.
- **Drive permission error:** Change the Drive sharing setting to Anyone with the link.
- **Unsupported Drive file:** Use PDF, DOCX, TXT or MD.
- **PDF has no extracted text:** It may be scanned; OCR is required.
- **Deployment memory or build issue:** The embedding model and PyTorch dependencies are relatively large. Use a Streamlit environment with sufficient memory and allow the first model download to finish.
