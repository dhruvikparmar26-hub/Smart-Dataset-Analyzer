"""
utils.py — Helper utilities for frontend rendering.
"""

def clean_html(html: str) -> str:
    """
    Strip leading and trailing whitespace from every line of an HTML string.
    Guarantees no line starts with 4+ spaces, preventing Streamlit's Markdown
    parser from incorrectly rendering HTML as markdown code blocks.
    """
    if not html:
        return ""
    return "\n".join(line.strip() for line in html.strip().splitlines() if line.strip())
