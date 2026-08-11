import os

from loaders.pdf_loader import PDFLoader
from vectorstore.vector_store import create_vectorstore


PDF_PATH = "data/kahaanifinalreport.pdf"


if not os.path.exists(PDF_PATH):
    print(f"❌ PDF not found: {PDF_PATH}")
    exit()


print("📄 Loading PDF...")

documents = PDFLoader.load_pdf(PDF_PATH)

print(f"✅ Pages loaded: {len(documents)}")

print("🔄 Creating vector database...")

vector_db = create_vectorstore(documents)

print("✅ PDF successfully stored in ChromaDB!")