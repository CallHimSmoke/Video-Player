"""
Unit tests for the recommendation engine.
"""

import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from session import Session
from recommender import Recommender
from utils import calculate_jaccard_similarity

class TestRecommender:
    """Test cases for the Recommender class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.session = Session()
        self.recommender = Recommender(self.session, exploration_ratio=0.2)
        
        # Sample video data
        self.sample_videos = [
            {'id': 1, 'path': 'video1.mp4', 'duration': 180, 'tags': ['blonde', 'solo', 'mirror']},
            {'id': 2, 'path': 'video2.mp4', 'duration': 240, 'tags': ['brunette', 'duo', 'bedroom']},
            {'id': 3, 'path': 'video3.mp4', 'duration': 300, 'tags': ['blonde', 'outdoor', 'pool']},
            {'id': 4, 'path': 'video4.mp4', 'duration': 195, 'tags': ['redhead', 'solo', 'shower']},
            {'id': 5, 'path': 'video5.mp4', 'duration': 420, 'tags': ['brunette', 'duo', 'couch']},
        ]
    
    def test_initial_feed_diversity(self):
        """Test that initial feed avoids consecutive similar videos."""
        initial_feed = self.recommender.get_initial_feed(self.sample_videos, count=3)
        
        assert len(initial_feed) <= 3
        assert len(initial_feed) > 0
        
        # Check that consecutive videos aren't too similar
        for i in range(len(initial_feed) - 1):
            tags1 = set(initial_feed[i]['tags'])
            tags2 = set(initial_feed[i + 1]['tags'])
            similarity = calculate_jaccard_similarity(tags1, tags2)
            assert similarity < 0.6, f"Consecutive videos too similar: {similarity}"
    
    def test_exploration_mode(self):
        """Test that exploration mode returns unshown videos."""
        # Force exploration mode
        self.recommender.exploration_ratio = 1.0
        
        # Mark some videos as shown
        self.session.mark_video_shown(1)
        self.session.mark_video_shown(2)
        
        # Get next video - should prefer unshown
        next_video = self.recommender.get_next_video(self.sample_videos)
        
        assert next_video is not None
        # In exploration mode, it should pick from unshown videos when possible
        assert next_video['id'] in [3, 4, 5]
    
    def test_preference_based_selection(self):
        """Test that tag weights influence video selection."""
        # Set exploration to 0 to force exploitation
        self.recommender.exploration_ratio = 0.0
        
        # Give high weight to 'blonde' tag
        self.session.tag_weights['blonde'] = 10.0
        self.session.tag_weights['solo'] = 5.0
        
        # Get next video multiple times and check if blonde videos are preferred
        blonde_picks = 0
        for _ in range(5):
            next_video = self.recommender.get_next_video(self.sample_videos)
            if next_video and 'blonde' in next_video['tags']:
                blonde_picks += 1
        
        # Should pick blonde videos most of the time
        assert blonde_picks >= 3, "Should prefer videos with high-weight tags"
    
    def test_disliked_videos_excluded(self):
        """Test that disliked videos are not recommended."""
        # Dislike video 1
        self.session.update_weights_disliked(self.sample_videos[0]['tags'], 1)
        
        # Get next video many times
        for _ in range(10):
            next_video = self.recommender.get_next_video(self.sample_videos)
            assert next_video is None or next_video['id'] != 1, "Disliked video should not be recommended"
    
    def test_diversity_check(self):
        """Test diversity filter prevents similar consecutive videos."""
        # Set last video tags
        self.recommender.last_video_tags = ['blonde', 'solo', 'mirror']
        
        # Try to select video with identical tags
        identical_video = {'id': 10, 'tags': ['blonde', 'solo', 'mirror']}
        
        passes_diversity = self.recommender._passes_diversity_check(identical_video)
        assert not passes_diversity, "Identical tags should fail diversity check"
        
        # Try to select video with different tags
        different_video = {'id': 11, 'tags': ['brunette', 'duo', 'bedroom']}
        
        passes_diversity = self.recommender._passes_diversity_check(different_video)
        assert passes_diversity, "Different tags should pass diversity check"
    
    def test_video_scoring(self):
        """Test video scoring calculation."""
        # Set some tag weights
        self.session.tag_weights['blonde'] = 5.0
        self.session.tag_weights['solo'] = 3.0
        self.session.tag_weights['mirror'] = 2.0
        
        # Score a video with these tags
        video = {'id': 1, 'tags': ['blonde', 'solo', 'mirror']}
        score = self.recommender._calculate_video_score(video)
        
        # Score should be base_score + sum of tag weights
        expected_score = 0.1 + 5.0 + 3.0 + 2.0
        assert abs(score - expected_score) < 0.01, f"Expected {expected_score}, got {score}"

class TestJaccardSimilarity:
    """Test cases for Jaccard similarity calculation."""
    
    def test_identical_sets(self):
        """Test similarity of identical sets."""
        set1 = {'a', 'b', 'c'}
        set2 = {'a', 'b', 'c'}
        
        similarity = calculate_jaccard_similarity(set1, set2)
        assert similarity == 1.0, "Identical sets should have similarity of 1.0"
    
    def test_no_overlap(self):
        """Test similarity of completely different sets."""
        set1 = {'a', 'b', 'c'}
        set2 = {'d', 'e', 'f'}
        
        similarity = calculate_jaccard_similarity(set1, set2)
        assert similarity == 0.0, "No overlap should result in similarity of 0.0"
    
    def test_partial_overlap(self):
        """Test similarity of partially overlapping sets."""
        set1 = {'a', 'b', 'c'}
        set2 = {'b', 'c', 'd'}
        
        # Intersection: {b, c} = 2 elements
        # Union: {a, b, c, d} = 4 elements
        # Similarity = 2/4 = 0.5
        
        similarity = calculate_jaccard_similarity(set1, set2)
        assert abs(similarity - 0.5) < 0.01, f"Expected 0.5, got {similarity}"
    
    def test_empty_sets(self):
        """Test similarity of empty sets."""
        set1 = set()
        set2 = set()
        
        similarity = calculate_jaccard_similarity(set1, set2)
        assert similarity == 1.0, "Empty sets should be considered identical"
    
    def test_one_empty_set(self):
        """Test similarity when one set is empty."""
        set1 = {'a', 'b'}
        set2 = set()
        
        similarity = calculate_jaccard_similarity(set1, set2)
        assert similarity == 0.0, "One empty set should result in 0.0 similarity"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
