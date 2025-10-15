"""
Video Feed Player - Main Entry Point
A TikTok-style video feed player for local video libraries with session-based recommendations.
"""

import sys
from PyQt6.QtWidgets import QApplication
from ui import VideoFeedPlayer

def main():
    """Initialize and run the application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Video Feed Player")
    
    # Create and show the main window
    player = VideoFeedPlayer()
    player.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
