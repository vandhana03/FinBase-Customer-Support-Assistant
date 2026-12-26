"""
chunking.py - Step 3 of the RAG pipeline.

Splits cleaned documents into meaningful, section-aware chunks so that:
- Section headings stay attached to their content
- FAQ questions stay together with their answers
- Tables stay readable with their headers
- Policy clauses and source page numbers are preserved in metadata
- Exact repeated boilerplate FAQs/clauses don't crowd out unique answers
"""

import re

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text_recursively(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=None):
    """
    Beginner-friendly recursive character text splitter.

    Tries to split on paragraphs first ("\\n\\n"), then lines ("\\n"),
    then sentences (". "), then spaces (" "), so sentences stay intact
    while keeping each chunk close to `chunk_size` with `chunk_overlap`.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    # Pick the largest separator that actually exists in the text
    chosen_separator = ""
    for sep in separators:
        if sep == "" or sep in text:
            chosen_separator = sep
            break

    if chosen_separator == "":
        # Fallback: hard slice by characters
        chunks = []
        step = max(1, chunk_size - chunk_overlap)
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(piece)
        return chunks

    parts = text.split(chosen_separator)
    chunks = []
    current = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue

        candidate = f"{current}{chosen_separator}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
                # Keep the tail of the previous chunk for overlap continuity
                overlap_text = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                candidate_with_overlap = (
                    f"{overlap_text}{chosen_separator}{part}" if overlap_text else part
                )
                if len(candidate_with_overlap) <= chunk_size:
                    current = candidate_with_overlap
                else:
                    current = part
            else:
                # A single part is still larger than chunk_size; recurse with smaller separators
                next_separators = separators[separators.index(chosen_separator) + 1 :]
                sub_chunks = split_text_recursively(part, chunk_size, chunk_overlap, next_separators)
                chunks.extend(sub_chunks)
                current = ""

    if current.strip():
        chunks.append(current.strip())

    return chunks

# Regex to detect major section headings like "Section 6: Prepayment..."
SECTION_PATTERN = re.compile(r"^(Section\s+[\w.-]+\s*:\s*.+)$", re.MULTILINE)

# Regex to detect FAQ items like "Q001: What is the foreclosure charge...?"
FAQ_PATTERN = re.compile(r"^(Q\d{3}\s*:\s*.+)$", re.MULTILINE)


def normalize_for_dedup(text):
    """
    Create a simplified fingerprint to spot repeated FAQ answers or
    repeated template sections (for example Q001, Q011, Q021 with the exact
    same question and answer, or Section 7..20 repeating identical clauses).
    """
    # Lowercase and remove numbered suffixes / clause IDs so duplicates match
    simplified = text.lower()
    simplified = re.sub(r"\[reference[^\]]*\]", "", simplified)
    simplified = re.sub(r"\((wealth product query|payment incident case|card operational case|operational inquiry|operational case|security case)\s*\d+\)", "", simplified)
    simplified = re.sub(r"\b(fb-[a-z-]+-\d+|met-pl-\d+|pay-err-\d+|cc-sec-\d+|sav-ops-\d+|wlth-sebi-\d+|pay-rec-\d+|cc-bill-\d+|sav-aud-\d+|pl-val-\d+|sec-log-\d+|wlt-cat-\d+|sav-cat-\d+|pl-\d+|reg-\d+)\b", "", simplified)
    simplified = re.sub(r"\b(section|standard|rule|guideline|protocol|clause)\s+\d+(\.\d+)?\b", "", simplified)
    simplified = re.sub(r"\bq\d{3}\b", "", simplified)
    simplified = re.sub(r"\s+", " ", simplified).strip()
    return simplified


def split_into_sections(page_records):
    """
    Group all pages of each PDF into section blocks while remembering
    the starting page number and section heading.
    """
    # Organize pages by source PDF
    pages_by_source = {}
    for record in page_records:
        source = record["metadata"]["source"]
        pages_by_source.setdefault(source, []).append(record)

    sections = []

    for source, records in pages_by_source.items():
        current_section = "Overview"
        current_page = records[0]["metadata"]["page"]
        current_lines = []
        base_metadata = dict(records[0]["metadata"])

        def save_current_section():
            body = "\n".join(current_lines).strip()
            if body:
                sections.append(
                    {
                        "text": body,
                        "metadata": {
                            "source": base_metadata["source"],
                            "category": base_metadata["category"],
                            "product_name": base_metadata["product_name"],
                            "document_title": base_metadata.get("document_title", source),
                            "document_code": base_metadata.get("document_code", ""),
                            "effective_date": base_metadata.get("effective_date", "October 1, 2026"),
                            "page": current_page,
                            "section": current_section,
                        },
                    }
                )

        for record in sorted(records, key=lambda item: item["metadata"]["page"]):
            page_num = record["metadata"]["page"]
            for line in record["text"].split("\n"):
                stripped = line.strip()
                if SECTION_PATTERN.match(stripped):
                    # Save the previous section before starting a new one
                    save_current_section()
                    current_section = stripped
                    current_page = page_num
                    current_lines = [stripped]
                else:
                    current_lines.append(line)

        save_current_section()

    return sections


def split_faq_section(section_record):
    """
    Split a Section 23 FAQ directory into individual Q&A chunks so that
    each question stays paired with its exact answer.
    """
    text = section_record["text"]
    metadata = section_record["metadata"]
    lines = text.split("\n")

    faq_chunks = []
    current_faq_id = ""
    current_lines = []

    def save_faq():
        body = "\n".join(current_lines).strip()
        if not body or not current_faq_id:
            return
        # Extract policy clause reference if available
        clause_match = re.search(r"Clause\s+([A-Z0-9-]+)", body)
        chunk_meta = dict(metadata)
        chunk_meta["faq_id"] = current_faq_id
        chunk_meta["policy_clause"] = clause_match.group(1) if clause_match else ""
        faq_chunks.append({"text": body, "metadata": chunk_meta})

    for line in lines:
        stripped = line.strip()
        if FAQ_PATTERN.match(stripped):
            save_faq()
            current_faq_id = stripped.split(":")[0].strip()
            current_lines = [stripped]
        elif current_faq_id:
            current_lines.append(line)

    save_faq()
    return faq_chunks


def chunk_documents(cleaned_records, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """
    Split cleaned page records into section-aware, metadata-rich chunks.
    Uses our recursive paragraph/sentence splitter for long sections.
    """
    sections = split_into_sections(cleaned_records)
    final_chunks = []
    seen_fingerprints = set()
    skipped_duplicates = 0

    for section in sections:
        section_name = section["metadata"]["section"]
        source = section["metadata"]["source"]

        # Special handling for FAQ directory so Q and A stay together
        if "faq directory" in section_name.lower():
            candidate_chunks = split_faq_section(section)
        else:
            split_texts = split_text_recursively(
                section["text"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            candidate_chunks = []
            for part in split_texts:
                # Keep the section heading at the top of each chunk for clear context
                if not part.strip().startswith(section_name) and section_name != "Overview":
                    chunk_text = f"{section_name}\n{part.strip()}"
                else:
                    chunk_text = part.strip()

                clause_match = re.search(r"((?:FB|WLTH|PAY|CC|SAV|PL|SEC)-[A-Z0-9-]+)", chunk_text)
                chunk_meta = dict(section["metadata"])
                chunk_meta["faq_id"] = ""
                chunk_meta["policy_clause"] = clause_match.group(1) if clause_match else ""
                candidate_chunks.append({"text": chunk_text, "metadata": chunk_meta})

        # Deduplicate exact repeated template chunks/FAQs per PDF
        for chunk in candidate_chunks:
            fingerprint = f"{source}::{normalize_for_dedup(chunk['text'])}"
            if fingerprint in seen_fingerprints:
                skipped_duplicates += 1
                continue
            seen_fingerprints.add(fingerprint)
            final_chunks.append(chunk)

    print(
        f"Created {len(final_chunks)} unique chunks "
        f"(skipped {skipped_duplicates} repeated duplicate chunks)."
    )
    return final_chunks
