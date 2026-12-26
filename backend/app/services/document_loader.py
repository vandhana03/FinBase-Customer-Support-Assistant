"""
document_loader.py - Step 1 of the RAG pipeline.

Reads each PDF file in backend/data/ using PyMuPDF (fitz), extracts
both normal text and tables, and returns a list of simple dictionaries
with source metadata preserved.
"""

from pathlib import Path
import pymupdf  # PyMuPDF

from app.config import DATA_DIR, PDF_METADATA


def format_table_rows(table_data):
    """
    Convert a table (list of rows) into easy-to-read structured text.

    Example:
        ["Tenure Bucket: 7 days to 180 days | Regular Rate: 5.50% p.a."]
    This helps the retriever and LLM keep column names paired with values.
    """
    if not table_data or len(table_data) < 2:
        return ""

    # First row is usually the header row
    headers = []
    for cell in table_data[0]:
        clean_header = " ".join(str(cell or "").split())
        headers.append(clean_header)

    lines = []
    for row in table_data[1:]:
        parts = []
        for index, cell in enumerate(row):
            clean_value = " ".join(str(cell or "").split())
            if not clean_value:
                continue
            header = headers[index] if index < len(headers) and headers[index] else f"Column {index + 1}"
            parts.append(f"{header}: {clean_value}")
        if parts:
            lines.append(" | ".join(parts))

    return "\n".join(lines)


def load_single_pdf(pdf_path):
    """
    Load one PDF file and return one record per page.

    Each record looks like:
    {
        "text": "...",
        "metadata": {
            "source": "sample_5.pdf",
            "page": 2,
            "category": "personal_loans",
            "product_name": "Personal Loans",
            "document_title": "...",
            "effective_date": "October 1, 2026"
        }
    }
    """
    path = Path(pdf_path)
    filename = path.name
    info = PDF_METADATA.get(
        filename,
        {
            "category": "general",
            "product_name": path.stem,
            "document_title": path.stem,
            "effective_date": "Unknown",
        },
    )

    records = []
    document = pymupdf.open(path)

    try:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            text = page.get_text("text") or ""

            # Try to extract tables so column headers stay paired with values
            table_texts = []
            try:
                tables = page.find_tables()
                if tables and tables.tables:
                    for table in tables.tables:
                        formatted = format_table_rows(table.extract())
                        if formatted:
                            table_texts.append(formatted)
            except Exception:
                # If table extraction fails on a page, still keep the normal text
                pass

            combined_text = text.strip()
            if table_texts:
                tables_block = "\n\nStructured Table Data:\n" + "\n\n".join(table_texts)
                combined_text = combined_text + tables_block

            if combined_text:
                records.append(
                    {
                        "text": combined_text,
                        "metadata": {
                            "source": filename,
                            "page": page_number,
                            "category": info["category"],
                            "product_name": info["product_name"],
                            "document_title": info["document_title"],
                            "effective_date": info["effective_date"],
                        },
                    }
                )
    finally:
        document.close()

    return records


def load_all_pdfs(data_dir=None):
    """
    Load all PDF files inside the data folder (sample_1.pdf to sample_6.pdf).
    Returns a list of page-level document records.
    """
    folder = Path(data_dir) if data_dir else DATA_DIR
    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found: {folder}")

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {folder}. Please place sample_1.pdf to sample_6.pdf there."
        )

    all_records = []
    for pdf_file in pdf_files:
        page_records = load_single_pdf(pdf_file)
        all_records.extend(page_records)
        print(f"Loaded {pdf_file.name}: {len(page_records)} pages")

    return all_records


if __name__ == "__main__":
    # Quick manual test: run from backend/ as `python -m app.services.document_loader`
    docs = load_all_pdfs()
    print(f"\nTotal pages loaded: {len(docs)}")
    if docs:
        print("\nSample record from first page:")
        print(docs[0]["metadata"])
        print(docs[0]["text"][:500])
