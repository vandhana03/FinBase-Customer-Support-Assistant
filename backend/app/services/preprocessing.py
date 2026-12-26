"""
preprocessing.py - Step 2 of the RAG pipeline.

Cleans extracted PDF text while carefully preserving:
- Financial numbers, percentages, and GST values
- The Rupee symbol (fixes PDF extraction bugs where ₹ becomes ■)
- Section headings and policy clause references
- Meaningful paragraph breaks
"""

import re


def fix_currency_symbols(text):
    """
    Some PDFs extract the Indian Rupee symbol (₹) as a black square (■)
    or replacement box character. Fix those without changing the numbers.
    """
    # Replace square/box characters immediately before digits with ₹
    text = re.sub(r"[■□▪◻\ufffd]\s*(?=\d)", "₹", text)
    # Also fix rare standalone bullet-like boxes placed before amounts
    text = text.replace("■", "₹")
    # Fix small typo in sample_4 / sample_5 PDFs where ₹5,00,0 appears or ₹1,00,0
    # Note: we do NOT alter real amounts; we only clean broken symbol spacing.
    text = re.sub(r"₹\s+(\d)", r"₹\1", text)
    return text


def remove_toc_noise(text):
    """
    Remove markdown-style Table of Contents lines like:
        • [Section 1: Policy Clause 1](#section-1)
    These add no policy facts and clutter retrieval results.
    """
    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        # Skip the "Table of Contents" heading itself
        if stripped.lower() == "table of contents":
            continue
        # Skip TOC anchor links like "[Section 1: ...](#section-1)"
        if re.search(r"\(#section-\d+\)", stripped):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def clean_text(text):
    """
    Clean raw PDF text into readable paragraphs while keeping headings,
    numbers, percentages, and policy codes intact.
    """
    if not text:
        return ""

    # 1. Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Fix broken rupee symbols
    text = fix_currency_symbols(text)

    # 3. Remove Table of Contents link lines
    text = remove_toc_noise(text)

    # 4. Remove raw markdown bold markers (**text**) left in the PDF text
    text = text.replace("**", "")

    # 5. Clean up extra spaces inside each line, keep line breaks for headings/bullets
    lines = []
    for line in text.split("\n"):
        # Replace tabs/multiple spaces with a single space
        line = re.sub(r"[ \t]+", " ", line).strip()

        # Skip standalone page numbers like "Page 3" or "3"
        if re.fullmatch(r"Page\s+\d+(\s+of\s+\d+)?", line, flags=re.IGNORECASE):
            continue

        # Fix hyphenated words broken across lines later; store clean line
        lines.append(line)

    # 6. Join broken sentences while preserving headings, bullets, and blank lines
    merged_lines = []
    for line in lines:
        if not line:
            if merged_lines and merged_lines[-1] != "":
                merged_lines.append("")
            continue

        is_heading = bool(
            re.match(r"^(Section\s+[\w.-]+:|\d+\.\d+\s+|Q\d{3}:)", line, flags=re.IGNORECASE)
        )
        is_bullet = line.startswith(("•", "-", "*", "Structured Table Data:"))
        is_numbered_item = bool(re.match(r"^\d+\.\s+", line))

        if (
            merged_lines
            and merged_lines[-1] != ""
            and not is_heading
            and not is_bullet
            and not is_numbered_item
            and not merged_lines[-1].endswith((".", ":", "?", "!", "|"))
            and not merged_lines[-1].startswith("Structured Table Data:")
            and not re.match(r"^(Section\s+[\w.-]+:|\d+\.\d+\s+|Q\d{3}:)", merged_lines[-1], flags=re.IGNORECASE)
        ):
            # Join line that wrapped mid-sentence inside the PDF
            merged_lines[-1] = merged_lines[-1] + " " + line
        else:
            merged_lines.append(line)

    # 7. Collapse 3+ newlines into 2 newlines
    cleaned = "\n".join(merged_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def extract_document_code(text):
    """Extract document code like 'FB-POL-PL-2026-V4' if present."""
    match = re.search(r"Document Code:\s*([A-Z0-9-]+)", text)
    return match.group(1) if match else ""


def extract_effective_date(text):
    """Extract effective date like 'October 1, 2026' if present."""
    match = re.search(r"Effective Date:\s*([A-Za-z0-9,\s]+)", text)
    return match.group(1).strip().split("\n")[0] if match else ""


def preprocess_documents(raw_records):
    """
    Clean a list of page-level records returned by document_loader.load_all_pdfs().
    Preserves all metadata and enriches it with document_code and effective_date.
    """
    cleaned_records = []

    # First pass: collect document-level code and effective date per PDF file
    doc_info_by_source = {}
    for record in raw_records:
        source = record["metadata"]["source"]
        text = record["text"]
        info = doc_info_by_source.setdefault(source, {"document_code": "", "effective_date": ""})
        if not info["document_code"]:
            info["document_code"] = extract_document_code(text)
        if not info["effective_date"]:
            info["effective_date"] = extract_effective_date(text)

    # Second pass: clean every page and attach document-level metadata
    for record in raw_records:
        cleaned_text = clean_text(record["text"])
        if not cleaned_text:
            continue

        metadata = dict(record["metadata"])
        source_info = doc_info_by_source.get(metadata["source"], {})
        if source_info.get("document_code"):
            metadata["document_code"] = source_info["document_code"]
        if source_info.get("effective_date"):
            metadata["effective_date"] = source_info["effective_date"]

        cleaned_records.append(
            {
                "text": cleaned_text,
                "metadata": metadata,
            }
        )

    return cleaned_records
