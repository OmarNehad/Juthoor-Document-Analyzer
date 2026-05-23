from typing import List, Dict, Any

def extract_headings(extracted_file_spans: List[Dict[str, Any]], 
                     min_font_size: int = 12, 
                     must_be_bold: bool = True) -> List[Dict[str, Any]]:
    """
    Extract headings from extracted file spans based on font size and boldness.
    
    Args:
        extracted_file_spans: List of span dictionaries from extractor
        min_font_size: Minimum font size to consider as heading
        must_be_bold: Whether heading must be bold
        
    Returns:
        List of heading dictionaries with text and page info
    """
    headings = []
    
    for span in extracted_file_spans:
        if span.get("font_size", 0) > min_font_size:
            if not must_be_bold or span.get("is_bold"):
                headings.append({
                    "text": span.get("text"),
                    "page": span.get("page"),
                    "font_size": span.get("font_size"),
                    "is_bold": span.get("is_bold")
                })
    
    return headings