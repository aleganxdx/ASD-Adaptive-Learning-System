"""
content_selector.py — Simple Adaptive Content Logic
===================================================
A minimal content selector that adapts based on attention.
"""

def get_content_suggestion(attention_status):
    """
    Returns a content suggestion based on the user's attention status.
    
    Args:
        attention_status (str): Should be "Engaged" or "Distracted"
        
    Returns:
        str: A content suggestion string.
    """
    if attention_status.lower() == "engaged":
        return "Normal Content: Standard learning material and regular pace."
    elif attention_status.lower() == "distracted":
        return "Simplified Content: Visual summaries, slower pace, and simplified text."
    else:
        return "Unknown: Please provide a valid attention status."


if __name__ == "__main__":
    # Quick tests to verify the logic
    print("--- Content Selector Tests ---")
    print(f"Status: Engaged    → {get_content_suggestion('Engaged')}")
    print(f"Status: Distracted → {get_content_suggestion('Distracted')}")
