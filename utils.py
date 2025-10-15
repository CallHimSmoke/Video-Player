"""
Utility functions for the video feed player.
"""

import os
from typing import Set

def calculate_jaccard_similarity(set1: Set, set2: Set) -> float:
    """Calculate Jaccard similarity index between two sets.
    
    The Jaccard index measures similarity between finite sample sets,
    defined as the size of the intersection divided by the size of the union.
    
    Args:
        set1: First set
        set2: Second set
        
    Returns:
        Similarity score between 0.0 (no overlap) and 1.0 (identical)
    """
    if not set1 and not set2:
        return 1.0  # Both empty sets are considered identical
    
    if not set1 or not set2:
        return 0.0  # One empty, one not - no similarity
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    if union == 0:
        return 0.0
    
    return intersection / union

def format_duration(seconds: float) -> str:
    """Format duration in seconds to MM:SS format.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted string like "03:45"
    """
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"

def validate_video_path(path: str) -> bool:
    """Check if a video file path exists and is accessible.
    
    Args:
        path: Path to the video file
        
    Returns:
        True if file exists and is accessible, False otherwise
    """
    return os.path.exists(path) and os.path.isfile(path)

def get_video_filename(path: str) -> str:
    """Extract filename from a full video path.
    
    Args:
        path: Full path to the video file
        
    Returns:
        Just the filename with extension
    """
    return os.path.basename(path)
