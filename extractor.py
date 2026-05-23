import sys, pymupdf, json
from typing import List, Dict, Any

def extract_document_spans(file_path: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract text spans and document data from a PDF file.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Tuple of (document_data, extracted_file_spans)
    """
    doc = pymupdf.open(file_path)
    document_data = []
    extracted_file_spans = []
    
    page_num = 0
    for page in doc: 
        page_dict = page.get_text("dict")
        document_data.append(page_dict)
        
        for block in page_dict.get("blocks", []):
            if block.get("type") == 0:  # text block
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            extracted_file_spans.append({
                                "page": page_num,
                                "text": span.get("text"),
                                "font_size": span.get("size", None),
                                "is_bold": bool(span.get("flags", 0) & 0x10)
                            })
        page_num += 1
    
    doc.close()
    return document_data, extracted_file_spans

def get_page_image(file_path: str, page_num: int, zoom: float = 2.0) -> bytes:
    """
    Convert a PDF page to an image (PNG).
    
    Args:
        file_path: Path to the PDF file
        page_num: Page number (0-indexed)
        zoom: Zoom level
        
    Returns:
        PNG image bytes
    """
    doc = pymupdf.open(file_path)
    page = doc[page_num]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes

def get_page_count(file_path: str) -> int:
    """Get the number of pages in a PDF."""
    doc = pymupdf.open(file_path)
    count = len(doc)
    doc.close()
    return count


def extract_text_from_spans(extracted_file_spans: list) -> str:
    """
    Extract combined text from spans.
    
    Args:
        extracted_file_spans: List of span dictionaries
        
    Returns:
        Combined text
    """
    full_text = " ".join([span["text"] for span in extracted_file_spans])
    return full_text

def extract_text_by_page(extracted_file_spans: list) -> list:
    pages = {}
    for span in extracted_file_spans:
        page = span["page"]
        pages[page] = pages.get(page, "") + " " + span["text"]
    
    return [
        {"page": page, "text": text.strip()}
        for page, text in sorted(pages.items())
    ]
