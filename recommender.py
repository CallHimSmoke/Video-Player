"""
Recommendation engine for selecting videos based on session preferences.
"""

import random
from typing import List, Dict, Optional
from session import Session
from utils import calculate_jaccard_similarity

class Recommender:
    """Generates video recommendations based on session preferences."""
    
    def __init__(self, session: Session, exploration_ratio: float = 0.15):
        """Initialize the recommender.
        
        Args:
            session: The current session object
            exploration_ratio: Percentage of recommendations that should be random (0.0-1.0)
        """
        self.session = session
        self.exploration_ratio = exploration_ratio
        self.base_score = 0.1  # Base score for unseen videos
        self.diversity_threshold = 0.6  # Maximum Jaccard similarity for consecutive videos
        self.last_video_tags = []  # Tags from the most recently shown video
    
    def get_initial_feed(self, all_videos: List[Dict], count: int = 15) -> List[Dict]:
        """Generate an initial diverse feed of videos to start the session.
        
        Args:
            all_videos: List of all available videos
            count: Number of videos to include in initial feed
            
        Returns:
            List of selected video dictionaries
        """
        if not all_videos:
            return []
        
        # Select random videos with diversity
        selected = []
        available = all_videos.copy()
        random.shuffle(available)
        
        for video in available:
            if len(selected) >= count:
                break
            
            # Check diversity with already selected videos
            if not selected:
                selected.append(video)
            else:
                # Check if this video is too similar to the last selected one
                last_tags = set(selected[-1]['tags'])
                current_tags = set(video['tags'])
                similarity = calculate_jaccard_similarity(last_tags, current_tags)
                
                if similarity < self.diversity_threshold:
                    selected.append(video)
        
        # If we couldn't get enough diverse videos, add remaining randomly
        while len(selected) < count and available:
            for video in available:
                if video not in selected:
                    selected.append(video)
                    if len(selected) >= count:
                        break
        
        return selected
    
    def get_next_video(self, all_videos: List[Dict]) -> Optional[Dict]:
        """Select the next video to play based on current session preferences.
        
        Args:
            all_videos: List of all available videos
            
        Returns:
            Selected video dictionary or None if no suitable video found
        """
        # Filter out excluded and disliked videos
        available_videos = [
            v for v in all_videos 
            if not self.session.is_video_excluded(v['id'])
        ]
        
        if not available_videos:
            return None
        
        # Decide: exploration or exploitation
        if random.random() < self.exploration_ratio:
            # Exploration: pick a random unshown video
            unshown = [v for v in available_videos if not self.session.was_video_shown(v['id'])]
            if unshown:
                return self._apply_diversity_filter(unshown)
            else:
                # All videos shown, pick from available with diversity
                return self._apply_diversity_filter(available_videos)
        else:
            # Exploitation: pick based on tag weights
            return self._select_by_preference(available_videos)
    
    def _select_by_preference(self, videos: List[Dict]) -> Optional[Dict]:
        """Select a video based on learned tag preferences.
        
        Args:
            videos: List of candidate videos
            
        Returns:
            Best matching video or None
        """
        if not videos:
            return None
        
        # Calculate score for each video
        scored_videos = []
        for video in videos:
            score = self._calculate_video_score(video)
            scored_videos.append((video, score))
        
        # Sort by score descending
        scored_videos.sort(key=lambda x: x[1], reverse=True)
        
        # Apply diversity filter on top candidates
        for video, score in scored_videos[:10]:  # Check top 10 candidates
            if self._passes_diversity_check(video):
                self.last_video_tags = video['tags']
                return video
        
        # If no video passes diversity, return highest scored
        if scored_videos:
            self.last_video_tags = scored_videos[0][0]['tags']
            return scored_videos[0][0]
        
        return None
    
    def _calculate_video_score(self, video: Dict) -> float:
        """Calculate recommendation score for a video.
        
        Args:
            video: Video dictionary with tags
            
        Returns:
            Recommendation score (higher is better)
        """
        score = self.base_score
        
        for tag in video['tags']:
            tag_weight = self.session.get_tag_weight(tag)
            score += tag_weight
        
        return score
    
    def _passes_diversity_check(self, video: Dict) -> bool:
        """Check if video is sufficiently different from the last video shown.
        
        Args:
            video: Video to check
            
        Returns:
            True if video is diverse enough, False otherwise
        """
        if not self.last_video_tags:
            return True
        
        current_tags = set(video['tags'])
        last_tags = set(self.last_video_tags)
        
        similarity = calculate_jaccard_similarity(current_tags, last_tags)
        return similarity < self.diversity_threshold
    
    def _apply_diversity_filter(self, videos: List[Dict]) -> Optional[Dict]:
        """Select a random video from list that passes diversity check.
        
        Args:
            videos: List of candidate videos
            
        Returns:
            Selected video or None
        """
        if not videos:
            return None
        
        # Try to find a diverse video
        random.shuffle(videos)
        for video in videos:
            if self._passes_diversity_check(video):
                self.last_video_tags = video['tags']
                return video
        
        # If none pass diversity, return first one
        self.last_video_tags = videos[0]['tags']
        return videos[0]
    
    def update_last_video_tags(self, tags: List[str]):
        """Update the tags of the last shown video.
        
        Args:
            tags: List of tags from the video just shown
        """
        self.last_video_tags = tags
