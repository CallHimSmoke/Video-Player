"""
Session management for tracking user preferences during a single app run.
All session data is stored in memory and discarded when the app closes.
Enhanced with sophisticated engagement scoring for variable-length videos.
"""

from typing import Dict, List, Set, Tuple
from collections import defaultdict
import time

class Session:
    """Manages user preferences and interaction history for the current session."""
    
    def __init__(self):
        """Initialize a new session with empty state."""
        # Tag weights: key=tag, value=score
        self.tag_weights: Dict[str, float] = defaultdict(float)
        
        # Videos shown in this session
        self.shown_videos: Set[int] = set()
        
        # Videos that were disliked (excluded from future playback)
        self.disliked_videos: Set[int] = set()
        
        # Track watch completion for each video
        self.watch_history: Dict[int, Dict] = {}  # video_id -> engagement data
        
        # Track likes
        self.liked_videos: Set[int] = set()
        
        # Track seeking behavior (indicates interest)
        self.seek_events: Dict[int, List[float]] = defaultdict(list)  # video_id -> [positions]
        
        # Engagement thresholds based on video duration
        self.engagement_config = {
            'short_video': 30,  # seconds - videos under this are "short"
            'long_video': 600,  # seconds - videos over this are "long"
            'min_watch_short': 0.7,  # 70% for short videos
            'min_watch_medium': 0.6,  # 60% for medium videos  
            'min_watch_long': 0.4,  # 40% for long videos
            'skip_threshold_short': 0.15,  # Skip if <15% on short videos
            'skip_threshold_medium': 0.10,  # Skip if <10% on medium videos
            'skip_threshold_long': 0.05,  # Skip if <5% on long videos
            'seek_bonus': 0.5,  # Bonus weight for seeking behavior
            'replay_bonus': 1.5,  # Bonus weight for replaying
        }
    
    def calculate_engagement_score(self, duration: float, watch_time: float, 
                                   seek_count: int, is_replay: bool = False) -> float:
        """Calculate sophisticated engagement score based on video characteristics.
        
        Args:
            duration: Video duration in seconds
            watch_time: Time actually watched in seconds
            seek_count: Number of times user seeked through video
            is_replay: Whether this is a replay
            
        Returns:
            Engagement score (can be positive or negative)
        """
        if duration <= 0:
            return 0.0
        
        watch_percentage = watch_time / duration
        
        # Categorize video length
        if duration <= self.engagement_config['short_video']:
            category = 'short'
            min_watch = self.engagement_config['min_watch_short']
            skip_threshold = self.engagement_config['skip_threshold_short']
        elif duration >= self.engagement_config['long_video']:
            category = 'long'
            min_watch = self.engagement_config['min_watch_long']
            skip_threshold = self.engagement_config['skip_threshold_long']
        else:
            category = 'medium'
            min_watch = self.engagement_config['min_watch_medium']
            skip_threshold = self.engagement_config['skip_threshold_medium']
        
        # Calculate base score
        if watch_percentage >= min_watch:
            # Positive engagement
            # For long videos, watching 40% is great; for short, need 70%
            score = 2.0 * (watch_percentage / min_watch)  # Max ~2.0 for complete watch
            
        elif watch_percentage <= skip_threshold:
            # Skipped early - strong negative signal
            score = -2.0
            
        else:
            # Partial watch - mild interest or mild disinterest
            # Scale from -0.5 to +0.5 based on how much was watched
            relative_position = (watch_percentage - skip_threshold) / (min_watch - skip_threshold)
            score = -0.5 + (relative_position * 1.0)
        
        # Seeking behavior indicates engagement (scrubbing to find good parts)
        if seek_count > 0:
            # Seeking shows active engagement, add bonus
            # But cap it to avoid over-weighting
            seek_bonus = min(seek_count * self.engagement_config['seek_bonus'], 1.5)
            score += seek_bonus
        
        # Replay bonus
        if is_replay:
            score *= self.engagement_config['replay_bonus']
        
        # For very long videos, give extra credit for any meaningful watch time
        if category == 'long' and watch_time > 120:  # Watched > 2 minutes of long video
            score += 0.5
        
        return score
    
    def update_weights_watched(self, tags: List[str], duration: float, 
                              watch_time: float, seek_count: int = 0, 
                              is_replay: bool = False):
        """Update tag weights based on sophisticated engagement analysis.
        
        Args:
            tags: List of tags associated with the watched video
            duration: Total video duration in seconds
            watch_time: Actual time watched in seconds
            seek_count: Number of seek events
            is_replay: Whether this was a replay
        """
        engagement_score = self.calculate_engagement_score(
            duration, watch_time, seek_count, is_replay
        )
        
        # Apply the engagement score to all tags
        for tag in tags:
            self.tag_weights[tag] += engagement_score
    
    def update_weights_liked(self, tags: List[str], video_id: int):
        """Update tag weights for a liked video.
        
        Args:
            tags: List of tags associated with the liked video
            video_id: ID of the liked video
        """
        self.liked_videos.add(video_id)
        for tag in tags:
            self.tag_weights[tag] += 3.0  # Strong positive signal
    
    def update_weights_disliked(self, tags: List[str], video_id: int):
        """Update tag weights for a disliked video and exclude it from session.
        
        Args:
            tags: List of tags associated with the disliked video
            video_id: ID of the disliked video
        """
        self.disliked_videos.add(video_id)
        for tag in tags:
            self.tag_weights[tag] -= 2.0  # Strong negative signal
    
    def mark_video_shown(self, video_id: int):
        """Mark a video as shown in this session.
        
        Args:
            video_id: ID of the video that was shown
        """
        self.shown_videos.add(video_id)
    
    def record_seek(self, video_id: int, position: float):
        """Record a seek event (user scrubbing through video).
        
        Args:
            video_id: ID of the video
            position: Position seeked to (in seconds)
        """
        self.seek_events[video_id].append(position)
    
    def get_seek_count(self, video_id: int) -> int:
        """Get number of seek events for a video.
        
        Args:
            video_id: ID of the video
            
        Returns:
            Number of times user seeked in this video
        """
        return len(self.seek_events.get(video_id, []))
    
    def record_engagement(self, video_id: int, duration: float, watch_time: float,
                         seek_count: int = 0, is_replay: bool = False):
        """Record complete engagement data for a video.
        
        Args:
            video_id: ID of the video
            duration: Total video duration
            watch_time: Time actually watched
            seek_count: Number of seek events
            is_replay: Whether this was a replay
        """
        engagement_score = self.calculate_engagement_score(
            duration, watch_time, seek_count, is_replay
        )
        
        self.watch_history[video_id] = {
            'duration': duration,
            'watch_time': watch_time,
            'watch_percentage': watch_time / duration if duration > 0 else 0,
            'seek_count': seek_count,
            'engagement_score': engagement_score,
            'is_replay': is_replay,
            'timestamp': time.time()
        }
    
    def is_video_excluded(self, video_id: int) -> bool:
        """Check if a video should be excluded from playback.
        
        Args:
            video_id: ID of the video to check
            
        Returns:
            True if the video is disliked (excluded), False otherwise
        """
        return video_id in self.disliked_videos
    
    def was_video_shown(self, video_id: int) -> bool:
        """Check if a video was already shown in this session.
        
        Args:
            video_id: ID of the video to check
            
        Returns:
            True if the video was shown, False otherwise
        """
        return video_id in self.shown_videos
    
    def get_tag_weight(self, tag: str) -> float:
        """Get the current weight for a specific tag.
        
        Args:
            tag: The tag to query
            
        Returns:
            Current weight of the tag (0.0 if never seen)
        """
        return self.tag_weights.get(tag, 0.0)
    
    def get_top_tags(self, n: int = 10) -> List[Tuple[str, float]]:
        """Get the top N tags by weight.
        
        Args:
            n: Number of top tags to return
            
        Returns:
            List of (tag, weight) tuples sorted by weight descending
        """
        sorted_tags = sorted(self.tag_weights.items(), key=lambda x: x[1], reverse=True)
        return sorted_tags[:n]
    
    def get_engagement_stats(self) -> Dict:
        """Get session engagement statistics.
        
        Returns:
            Dictionary with session stats
        """
        if not self.watch_history:
            return {
                'total_videos': 0,
                'avg_engagement': 0.0,
                'total_watch_time': 0.0,
                'likes': 0,
                'dislikes': 0
            }
        
        total_engagement = sum(v['engagement_score'] for v in self.watch_history.values())
        total_watch_time = sum(v['watch_time'] for v in self.watch_history.values())
        
        return {
            'total_videos': len(self.watch_history),
            'avg_engagement': total_engagement / len(self.watch_history),
            'total_watch_time': total_watch_time,
            'likes': len(self.liked_videos),
            'dislikes': len(self.disliked_videos),
            'unique_tags_learned': len(self.tag_weights)
        }
    
    def reset(self):
        """Reset the session to initial state (called when app closes)."""
        self.tag_weights.clear()
        self.shown_videos.clear()
        self.disliked_videos.clear()
        self.watch_history.clear()
        self.liked_videos.clear()
        self.seek_events.clear()
