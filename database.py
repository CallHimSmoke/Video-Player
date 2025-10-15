"""
Database module for managing video metadata and tags.
"""

import sqlite3
from typing import List, Dict, Optional
from datetime import datetime
import os

class VideoDatabase:
    """Handles all database operations for video metadata."""
    
    def __init__(self, db_path: str = "tags.db"):
        """Initialize database connection.
        
        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = db_path
        self.connection = None
        self._connect()
        self._create_tables()
    
    def _connect(self):
        """Establish database connection."""
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
    
    def _create_tables(self):
        """Create necessary tables if they don't exist."""
        cursor = self.connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL UNIQUE,
                duration REAL,
                tags TEXT,
                added_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.connection.commit()
    
    def get_all_videos(self) -> List[Dict]:
        """Retrieve all videos from the database.
        
        Returns:
            List of video dictionaries with id, path, duration, and tags
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT id, path, duration, tags FROM videos")
        rows = cursor.fetchall()
        
        videos = []
        for row in rows:
            videos.append({
                'id': row['id'],
                'path': row['path'],
                'duration': row['duration'],
                'tags': self._parse_tags(row['tags'])
            })
        return videos
    
    def get_video_by_id(self, video_id: int) -> Optional[Dict]:
        """Retrieve a single video by ID.
        
        Args:
            video_id: The video's database ID
            
        Returns:
            Video dictionary or None if not found
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT id, path, duration, tags FROM videos WHERE id = ?", (video_id,))
        row = cursor.fetchone()
        
        if row:
            return {
                'id': row['id'],
                'path': row['path'],
                'duration': row['duration'],
                'tags': self._parse_tags(row['tags'])
            }
        return None
    
    def add_video(self, path: str, duration: float, tags: List[str]) -> int:
        """Add a new video to the database.
        
        Args:
            path: Absolute path to the video file
            duration: Video duration in seconds
            tags: List of tag strings
            
        Returns:
            The ID of the newly added video
        """
        cursor = self.connection.cursor()
        tags_str = ','.join(tags)
        cursor.execute(
            "INSERT INTO videos (path, duration, tags, added_at) VALUES (?, ?, ?, ?)",
            (path, duration, tags_str, datetime.now())
        )
        self.connection.commit()
        return cursor.lastrowid
    
    def get_all_tags(self) -> set:
        """Get a set of all unique tags in the database.
        
        Returns:
            Set of all tag strings
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT tags FROM videos")
        rows = cursor.fetchall()
        
        all_tags = set()
        for row in rows:
            if row['tags']:
                tags = self._parse_tags(row['tags'])
                all_tags.update(tags)
        return all_tags
    
    def clear_all_videos(self):
        """Remove all videos from the database."""
        cursor = self.connection.cursor()
        cursor.execute("DELETE FROM videos")
        self.connection.commit()
    
    def video_exists(self, path: str) -> bool:
        """Check if a video already exists in the database.
        
        Args:
            path: Path to check
            
        Returns:
            True if video exists, False otherwise
        """
        cursor = self.connection.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM videos WHERE path = ?", (path,))
        result = cursor.fetchone()
        return result['count'] > 0
    
    def _parse_tags(self, tags_str: str) -> List[str]:
        """Parse comma-separated tags string into a list.
        
        Args:
            tags_str: Comma-separated tags string
            
        Returns:
            List of individual tag strings
        """
        if not tags_str:
            return []
        return [tag.strip() for tag in tags_str.split(',') if tag.strip()]
    
    def close(self):
        """Close the database connection."""
        if self.connection:
            self.connection.close()

def create_sample_database(db_path: str = "sample_tags.db"):
    """Create a sample database with test data.
    
    Args:
        db_path: Path where the sample database should be created
    """
    # Remove existing file if present
    if os.path.exists(db_path):
        os.remove(db_path)
    
    db = VideoDatabase(db_path)
    
    # Sample video entries (using placeholder paths)
    sample_videos = [
        {"path": "C:/Videos/sample_video_01.mp4", "duration": 180.5, "tags": ["blonde", "solo", "mirror"]},
        {"path": "C:/Videos/sample_video_02.mp4", "duration": 240.0, "tags": ["brunette", "duo", "bedroom"]},
        {"path": "C:/Videos/sample_video_03.mp4", "duration": 300.2, "tags": ["blonde", "outdoor", "pool"]},
        {"path": "C:/Videos/sample_video_04.mp4", "duration": 195.8, "tags": ["redhead", "solo", "shower"]},
        {"path": "C:/Videos/sample_video_05.mp4", "duration": 420.0, "tags": ["brunette", "duo", "couch"]},
        {"path": "C:/Videos/sample_video_06.mp4", "duration": 150.5, "tags": ["blonde", "solo", "bed"]},
        {"path": "C:/Videos/sample_video_07.mp4", "duration": 280.3, "tags": ["asian", "duo", "kitchen"]},
        {"path": "C:/Videos/sample_video_08.mp4", "duration": 360.0, "tags": ["latina", "solo", "mirror"]},
        {"path": "C:/Videos/sample_video_09.mp4", "duration": 210.7, "tags": ["blonde", "outdoor", "beach"]},
        {"path": "C:/Videos/sample_video_10.mp4", "duration": 190.0, "tags": ["brunette", "solo", "bedroom"]},
    ]
    
    for video in sample_videos:
        db.add_video(video['path'], video['duration'], video['tags'])
    
    db.close()
    print(f"Sample database created at: {db_path}")

if __name__ == "__main__":
    # Create sample database when run directly
    create_sample_database()
