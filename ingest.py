from pathlib import Path
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ifab_laws"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def find_rules_pdf() -> Path:
    """Locate the IFAB Laws of the Game PDF in data/rules or data/rule."""
    preferred = BASE_DIR / "data" / "rules" / "ifab_laws.pdf"
    if preferred.exists():
        return preferred

    for folder_name in ("rules", "rule"):
        folder = BASE_DIR / "data" / folder_name
        if folder.exists():
            pdfs = sorted(folder.glob("*.pdf"))
            if pdfs:
                return pdfs[0]

    raise FileNotFoundError(
        "File PDF aturan tidak ditemukan di data/rules/ifab_laws.pdf maupun data/rule/*.pdf"
    )


def ingest_pdf():
    pdf_path = find_rules_pdf()
    print(f"[INFO] Membaca PDF: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

    texts: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    chunk_idx = 0
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue
        chunks = splitter.split_text(raw_text)
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append({"page": page_num, "source": pdf_path.name})
            ids.append(f"ifab_p{page_num}_c{chunk_idx}")
            chunk_idx += 1

    print(f"[INFO] Total {len(texts)} chunks dari {len(reader.pages)} halaman.")
    print(f"[INFO] Memuat model embedding: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    passages = [f"passage: {t}" for t in texts]
    embeddings = model.encode(passages, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 200
    for start in range(0, len(texts), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end],
        )

    print(f"[OK] Indexing selesai. {collection.count()} chunks tersimpan di {CHROMA_DIR}")


if __name__ == "__main__":
    ingest_pdf()
