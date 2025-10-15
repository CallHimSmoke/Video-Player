"""
Unit tests for session management.
"""

import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from session import Session

class TestSession:
    """Test cases for the Session class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.session = Session()
    
    def test_initial_state(self):
        """Test that session starts with empty state."""
        assert len(self.session.tag_weights) == 0
        assert len(self.session.shown_videos) == 0
        assert len(self.session.disliked_videos) == 0
        assert len(self.session.liked_videos) == 0
    
    def test_watched_video_high_completion(self):
        """Test tag weight updates for highly watched videos."""
        tags = ['blonde', 'solo', 'mirror']
        
        # Watch 95% of video
        self.session.update_weights_watched(tags, 0.95)
        
        # All tags should increase by 1
        assert self.session.get_tag_weight('blonde') == 1.0
        assert self.session.get_tag_weight('solo') == 1.0
        assert self.session.get_tag_weight('mirror') == 1.0
    
    def test_watched_video_low_completion(self):
        """Test tag weight updates for skipped videos."""
        tags = ['brunette', 'duo', 'bedroom']
        
        # Watch only 15% of video (skip)
        self.session.update_weights_watched(tags, 0.15)
        
        # All tags should decrease by 1
        assert self.session.get_tag_weight('brunette') == -1.0
        assert self.session.get_tag_weight('duo') == -1.0
        assert self.session.get_tag_weight('bedroom') == -1.0
    
    def test_watched_video_medium_completion(self):
        """Test that medium completion doesn't change weights."""
        tags = ['redhead', 'outdoor']
        
        # Watch 50% of video (neither skip nor complete)
        self.session.update_weights_watched(tags, 0.50)
        
        # No changes should occur
        assert self.session.get_tag_weight('redhead') == 0.0
        assert self.session.get_tag_weight('outdoor') == 0.0
    
    def test_liked_video(self):
        """Test tag weight updates for liked videos."""
        tags = ['blonde', 'solo']
        video_id = 1
        
        # Like the video
        self.session.update_weights_liked(tags, video_id)
        
        # Tags should increase by 2
        assert self.session.get_tag_weight('blonde') == 2.0
        assert self.session.get_tag_weight('solo') == 2.0
        
        # Video should be in liked set
        assert video_id in self.session.liked_videos
    
    def test_disliked_video(self):
        """Test tag weight updates and exclusion for disliked videos."""
        tags = ['brunette', 'duo']
        video_id = 2
        
        # Dislike the video
        self.session.update_weights_disliked(tags, video_id)
        
        # Tags should decrease by 1
        assert self.session.get_tag_weight('brunette') == -1.0
        assert self.session.get_tag_weight('duo') == -1.0
        
        # Video should be excluded
        assert self.session.is_video_excluded(video_id)
        assert video_id in self.session.disliked_videos
    
    def test_cumulative_tag_weights(self):
        """Test that tag weights accumulate across multiple videos."""
        # Watch multiple videos with 'blonde' tag
        self.session.update_weights_watched(['blonde', 'solo'], 0.95)
        self.session.update_weights_watched(['blonde', 'outdoor'], 0.92)
        self.session.update_weights_liked(['blonde', 'mirror'], 1)
        
        # 'blonde' should have accumulated weight: +1 +1 +2 = 4
        assert self.session.get_tag_weight('blonde') == 4.0
    
    def test_mark_video_shown(self):
        """Test marking videos as shown."""
        video_id = 5
        
        assert not self.session.was_video_shown(video_id)
        
        self.session.mark_video_shown(video_id)
        
        assert self.session.was_video_shown(video_id)
    
    def test_record_watch_percentage(self):
        """Test recording watch percentages."""
        video_id = 3
        percentage = 0.87
        
        self.session.record_watch_percentage(video_id, percentage)
        
        assert video_id in self.session.watch_history
        assert self.session.watch_history[video_id] == percentage
    
    def test_get_top_tags(self):
        """Test retrieving top tags by weight."""
        # Set various tag weights
        self.session.tag_weights['tag1'] = 10.0
        self.session.tag_weights['tag2'] = 5.0
        self.session.tag_weights['tag3'] = 8.0
        self.session.tag_weights['tag4'] = 2.0
        
        top_tags = self.session.get_top_tags(n=3)
        
        assert len(top_tags) == 3
        assert top_tags[0] == ('tag1', 10.0)
        assert top_tags[1] == ('tag3', 8.0)
        assert top_tags[2] == ('tag2', 5.0)
    
    def test_reset(self):
        """Test that reset clears all session data."""
        # Add some data
        self.session.tag_weights['test'] = 5.0
        self.session.mark_video_shown(1)
        self.session.update_weights_disliked(['test'], 2)
        self.session.update_weights_liked(['test'], 3)
        
        # Reset
        self.session.reset()
        
        # Everything should be cleared
        assert len(self.session.tag_weights) == 0
        assert len(self.session.shown_videos) == 0
        assert len(self.session.disliked_videos) == 0
        assert len(self.session.liked_videos) == 0
        assert len(self.session.watch_history) == 0
    
    def test_negative_weights(self):
        """Test that tag weights can go negative."""
        tags = ['test_tag']
        
        # Dislike multiple videos with same tag
        self.session.update_weights_disliked(tags, 1)
        self.session.update_weights_disliked(tags, 2)
        self.session.update_weights_disliked(tags, 3)
        
        # Weight should be -3
        assert self.session.get_tag_weight('test_tag') == -3.0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
