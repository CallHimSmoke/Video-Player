"""
AI-powered NSFW video tagging module using NudeNet for frame analysis.
Extracts frames from videos and generates tags based on visual content.
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Callable
import threading
from pathlib import Path

# Try to import NudeNet
try:
    from nudenet import NudeDetector
    NUDENET_AVAILABLE = True
except ImportError:
    NUDENET_AVAILABLE = False
    print("NudeNet not available. Install with: pip install nudenet")

class VideoTagger:
    """Handles automatic tagging of videos using AI models."""
    
    def __init__(self, model_path: str = None):
        """Initialize the video tagger.
        
        Args:
            model_path: Path to the AI model (optional, will download if needed)
        """
        self.model_path = model_path
        self.model = None
        self.is_loaded = False
        self.nsfw_tags = self._get_nsfw_tag_vocabulary()
        
        # NudeNet label mapping to our tags
        self.nudenet_label_map = {
            # NudeNet labels -> Our tags
            'FEMALE_GENITALIA_COVERED': ['clothed', 'panties'],
            'FEMALE_GENITALIA_EXPOSED': ['nude', 'pussy', 'shaved'],
            'FEMALE_BREAST_COVERED': ['clothed', 'bra'],
            'FEMALE_BREAST_EXPOSED': ['nude', 'tits', 'breasts'],
            'MALE_GENITALIA_EXPOSED': ['nude', 'dick', 'cock'],
            'ANUS_EXPOSED': ['nude', 'ass', 'anal'],
            'FEET_EXPOSED': ['feet'],
            'BELLY_EXPOSED': ['stomach', 'belly'],
            'BUTTOCKS_EXPOSED': ['ass', 'butt', 'nude'],
            'FEMALE_FACE': ['female', 'woman', 'face'],
            'MALE_FACE': ['male', 'man', 'face'],
            'ARMPITS_EXPOSED': ['armpits']
        }
        
    def _get_nsfw_tag_vocabulary(self) -> Dict[str, List[str]]:
        """Define the vocabulary of NSFW tags to detect.
        
        Returns:
            Dictionary of tag categories and their variations
        """
        return {
            # Hair color (detailed)
            'hair_color': [
                'blonde', 'platinum_blonde', 'dirty_blonde', 
                'brunette', 'light_brown', 'dark_brown',
                'black_hair', 'jet_black',
                'redhead', 'ginger', 'auburn',
                'gray_hair', 'silver_hair', 'white_hair',
                'dyed_hair', 'blue_hair', 'pink_hair', 'purple_hair', 'green_hair',
                'ombre', 'highlights', 'balayage'
            ],
            
            # Hair style
            'hair_style': [
                'long_hair', 'short_hair', 'medium_hair',
                'straight_hair', 'curly_hair', 'wavy_hair',
                'ponytail', 'pigtails', 'bun', 'updo',
                'bob_cut', 'pixie_cut', 'shoulder_length',
                'bangs', 'side_part', 'messy_hair'
            ],
            
            # Ethnicity/Race (detailed)
            'ethnicity': [
                'caucasian', 'white', 'european',
                'latina', 'hispanic', 'mexican', 'colombian', 'brazilian',
                'asian', 'japanese', 'chinese', 'korean', 'thai', 'vietnamese', 'indian',
                'ebony', 'black', 'african', 'african_american',
                'middle_eastern', 'arab', 'persian',
                'mixed_race', 'biracial', 'exotic'
            ],
            
            # Body type (detailed)
            'body_type': [
                'petite', 'small', 'tiny', 'spinner',
                'slim', 'skinny', 'thin', 'slender',
                'average', 'normal', 'medium_build',
                'curvy', 'thick', 'voluptuous',
                'athletic', 'fit', 'toned', 'muscular', 'abs',
                'chubby', 'plump', 'bbw', 'ssbbw',
                'tall', 'short', 'midget'
            ],
            
            # Breast size
            'breast_size': [
                'flat_chest', 'small_tits', 'a_cup', 'b_cup',
                'medium_tits', 'c_cup',
                'big_tits', 'large_breasts', 'd_cup', 'dd_cup',
                'huge_tits', 'massive_tits', 'e_cup', 'f_cup',
                'natural_tits', 'fake_tits', 'implants',
                'saggy_tits', 'perky_tits', 'firm_tits'
            ],
            
            # Ass characteristics
            'ass_type': [
                'small_ass', 'flat_ass',
                'round_ass', 'bubble_butt',
                'big_ass', 'huge_ass', 'fat_ass', 'thick_ass',
                'pawg', 'phat_ass'
            ],
            
            # Age appearance (legal only)
            'age_appearance': [
                'teen', '18+', '19yo', 'young',
                'milf', '30s', '40s', 'mature',
                'granny', 'gilf', 'older_woman',
                'age_gap', 'young_old'
            ],
            
            # Gender identity and presentation
            'gender': [
                'female', 'woman', 'girl',
                'male', 'man', 'guy',
                'trans', 'transgender', 'trans_woman', 'trans_man', 'mtf', 'ftm',
                'shemale', 'tgirl', 't_girl', 'ladyboy',
                'femboy', 'trap', 'sissy',
                'crossdresser', 'cd',
                'non_binary', 'genderfluid', 'androgynous'
            ],
            
            # Sexual characteristics (trans-specific)
            'trans_features': [
                'pre_op', 'post_op', 'non_op',
                'with_dick', 'no_dick',
                'small_cock', 'big_cock', 'huge_cock',
                'feminine_body', 'passing',
                'hormones', 'breast_growth'
            ],
            
            # Genitalia (detailed)
            'genitalia': [
                'shaved', 'trimmed', 'hairy', 'bush', 'landing_strip',
                'small_dick', 'average_dick', 'big_dick', 'huge_dick', 'monster_cock',
                'uncut', 'circumcised',
                'small_pussy', 'tight_pussy', 'fat_pussy', 'meaty_pussy',
                'innie', 'outie', 'pink_pussy'
            ],
            
            # Body features
            'features': [
                'tattoo', 'tattooed', 'full_sleeve', 'back_tattoo',
                'piercing', 'nipple_piercing', 'belly_piercing', 'nose_piercing',
                'glasses', 'sunglasses', 'nerd_glasses',
                'freckles', 'dimples', 'moles',
                'tan', 'pale', 'dark_skin', 'fair_skin',
                'muscles', 'veins', 'abs', 'six_pack'
            ],
            
            # Clothing/Lingerie (detailed)
            'clothing': [
                'lingerie', 'bra', 'panties', 'thong', 'g_string',
                'stockings', 'fishnets', 'pantyhose', 'tights',
                'heels', 'high_heels', 'boots', 'stilettos',
                'dress', 'skirt', 'mini_skirt', 'tight_dress',
                'yoga_pants', 'leggings', 'shorts', 'booty_shorts',
                'bikini', 'swimsuit', 'one_piece',
                'corset', 'bodysuit', 'teddy',
                'leather', 'latex', 'pvc',
                'schoolgirl', 'uniform', 'costume',
                'topless', 'bottomless', 'naked', 'nude', 'clothed'
            ],
            
            # Number of people (detailed)
            'count': [
                'solo', 'solo_female', 'solo_male', 'solo_trans',
                'duo', 'couple', 'pair', 'two_people',
                'threesome', 'ffm', 'mmf', 'fff', 'mmm',
                'foursome', 'group', 'orgy', 'gangbang',
                'multiple_partners', 'many_people'
            ],
            
            # Partner combinations
            'pairing': [
                'straight', 'heterosexual', 'male_female', 'mf',
                'lesbian', 'girl_girl', 'ff', 'female_female',
                'gay', 'male_male', 'mm',
                'bisexual', 'bi', 'mmf', 'ffm',
                'trans_female', 'trans_male', 'trans_trans',
                'shemale_female', 'shemale_male', 'shemale_shemale'
            ],
            
            # Location/Setting (detailed)
            'location': [
                'bedroom', 'bed', 'hotel', 'motel',
                'bathroom', 'shower', 'bathtub', 'toilet',
                'kitchen', 'dining_room', 'living_room', 'couch', 'sofa',
                'office', 'desk', 'workplace',
                'outdoor', 'outside', 'nature', 'forest', 'woods',
                'pool', 'swimming_pool', 'jacuzzi', 'hot_tub',
                'beach', 'ocean', 'lake', 'river',
                'car', 'vehicle', 'backseat', 'parking_lot',
                'gym', 'locker_room', 'changing_room',
                'public', 'street', 'alley', 'park',
                'club', 'bar', 'party',
                'dungeon', 'sex_room', 'playroom'
            ],
            
            # Setting characteristics
            'setting': [
                'indoor', 'outdoor',
                'private', 'public', 'semi_public',
                'daytime', 'night', 'evening', 'morning',
                'natural_light', 'dim_light', 'dark', 'bright',
                'messy', 'clean', 'luxurious', 'cheap'
            ],
            
            # Camera/Production (detailed)
            'production': [
                'pov', 'first_person', 'point_of_view',
                'amateur', 'homemade', 'selfie', 'self_shot',
                'professional', 'studio', 'produced',
                'hidden_camera', 'spy_cam', 'voyeur',
                'webcam', 'cam_show', 'chaturbate', 'onlyfans',
                'phone', 'mobile', 'vertical_video',
                'hd', '4k', 'high_quality', 'low_quality', 'grainy',
                'vr', 'virtual_reality', '360',
                'close_up', 'wide_shot', 'full_body'
            ],
            
            # Acts/Activities (broad categories, not explicit)
            'activity': [
                'solo_play', 'masturbation', 'touching',
                'oral', 'blowjob', 'cunnilingus', 'rimming',
                'sex', 'intercourse', 'penetration',
                'anal', 'anal_sex',
                'double_penetration', 'dp',
                'creampie', 'cumshot', 'facial', 'cum_in_mouth',
                'titjob', 'boobjob', 'tittyfuck',
                'handjob', 'footjob',
                'fingering', 'fisting',
                'toys', 'dildo', 'vibrator', 'butt_plug',
                'bdsm', 'bondage', 'tied_up', 'restrained',
                'spanking', 'slapping', 'choking',
                'roleplay', 'dominant', 'submissive',
                'rough', 'hard', 'soft', 'gentle', 'sensual',
                'kissing', 'making_out',
                'stripping', 'striptease', 'teasing',
                'dancing', 'twerking', 'grinding',
                'posing', 'modeling', 'flexing',
                'yoga', 'stretching', 'workout',
                'massage', 'oiling', 'oil',
                'shower', 'bathing', 'washing'
            ],
            
            # Position/Pose
            'position': [
                'standing', 'sitting', 'kneeling', 'lying_down',
                'bent_over', 'doggy_style', 'missionary', 'cowgirl', 'reverse_cowgirl',
                'on_back', 'on_stomach', 'on_side', 'spooning',
                'spread_legs', 'legs_up', 'legs_closed',
                'ass_up', 'face_down'
            ],
            
            # Mood/Intensity
            'mood': [
                'sensual', 'romantic', 'intimate', 'passionate',
                'rough', 'hard', 'aggressive', 'intense',
                'soft', 'gentle', 'slow', 'tender',
                'fast', 'quick', 'hurried',
                'playful', 'fun', 'silly',
                'serious', 'focused'
            ],
            
            # Special characteristics
            'special': [
                'first_time', 'virgin', 'inexperienced',
                'experienced', 'expert', 'skilled',
                'drunk', 'tipsy', 'party',
                'sleeping', 'waking_up',
                'surprised', 'caught', 'unexpected',
                'reluctant', 'shy', 'nervous',
                'confident', 'bold', 'aggressive',
                'sweaty', 'wet', 'messy', 'dirty',
                'compilation', 'best_of', 'highlights'
            ],
            
            # Relationship context
            'relationship': [
                'girlfriend', 'boyfriend', 'couple',
                'wife', 'husband', 'married',
                'ex', 'ex_girlfriend', 'ex_boyfriend',
                'stranger', 'random', 'hookup',
                'friend', 'best_friend', 'roommate',
                'neighbor', 'coworker',
                'teacher', 'student',
                'stepmother', 'stepfather', 'stepsister', 'stepbrother',
                'cheating', 'affair', 'cuckold'
            ],
            
            # Audio/Sound
            'audio': [
                'moaning', 'loud', 'quiet', 'silent',
                'talking', 'dirty_talk', 'verbal',
                'music', 'background_music',
                'no_sound', 'muted'
            ]
        }
    
    def load_model(self):
        """Load the AI tagging model."""
        try:
            if NUDENET_AVAILABLE:
                print("Loading NudeNet detector...")
                self.model = NudeDetector()
                self.is_loaded = True
                print("NudeNet loaded successfully!")
            else:
                print("NudeNet not available. Using rule-based analysis.")
                print("Install NudeNet for better accuracy: pip install nudenet")
                self.is_loaded = False
            
        except Exception as e:
            print(f"Error loading NudeNet: {e}")
            print("Falling back to rule-based analysis")
            self.is_loaded = False
    
    def extract_frames(self, video_path: str, num_frames: int = 10) -> List[np.ndarray]:
        """Extract evenly-spaced frames from a video.
        
        Args:
            video_path: Path to the video file
            num_frames: Number of frames to extract
            
        Returns:
            List of frame images as numpy arrays
        """
        frames = []
        
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                print(f"Warning: Could not read frames from {video_path}")
                cap.release()
                return frames
            
            # Calculate frame indices to extract (evenly spaced)
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
            
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
            
            cap.release()
            
        except Exception as e:
            print(f"Error extracting frames from {video_path}: {e}")
        
        return frames
    
    def get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Duration in seconds, or 0 if cannot be determined
        """
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            if fps > 0:
                return frame_count / fps
            
        except Exception as e:
            print(f"Error getting duration for {video_path}: {e}")
        
        return 0.0
    
    def analyze_frames_rule_based(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """Analyze frames using rule-based heuristics (fallback method).
        
        This uses color analysis, skin detection, and basic computer vision techniques.
        
        Args:
            frames: List of frame images
            
        Returns:
            Dictionary of tags and confidence scores
        """
        tags = {}
        
        if not frames:
            return tags
        
        # Aggregate metrics across all frames
        total_skin_percentage = 0
        brightness_values = []
        dominant_colors = []
        
        # Analyze each frame
        for frame in frames:
            height, width = frame.shape[:2]
            
            # Convert to different color spaces for analysis
            hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
            lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB)
            
            # === SKIN DETECTION ===
            # Multiple skin tone ranges to catch different ethnicities
            skin_masks = []
            
            # Light skin tones
            lower_skin1 = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin1 = np.array([20, 255, 255], dtype=np.uint8)
            skin_masks.append(cv2.inRange(hsv, lower_skin1, upper_skin1))
            
            # Medium skin tones
            lower_skin2 = np.array([0, 15, 50], dtype=np.uint8)
            upper_skin2 = np.array([25, 255, 200], dtype=np.uint8)
            skin_masks.append(cv2.inRange(hsv, lower_skin2, upper_skin2))
            
            # Darker skin tones
            lower_skin3 = np.array([0, 10, 30], dtype=np.uint8)
            upper_skin3 = np.array([30, 200, 150], dtype=np.uint8)
            skin_masks.append(cv2.inRange(hsv, lower_skin3, upper_skin3))
            
            # Combine all skin masks
            skin_mask = cv2.bitwise_or(skin_masks[0], skin_masks[1])
            skin_mask = cv2.bitwise_or(skin_mask, skin_masks[2])
            
            skin_percentage = np.sum(skin_mask > 0) / skin_mask.size
            total_skin_percentage += skin_percentage
            
            # High skin percentage suggests nudity/closeups
            if skin_percentage > 0.4:
                tags['nude'] = tags.get('nude', 0) + 0.3
                tags['naked'] = tags.get('naked', 0) + 0.3
            elif skin_percentage > 0.25:
                tags['partial_nude'] = tags.get('partial_nude', 0) + 0.2
            
            # === HAIR COLOR DETECTION ===
            # Sample top 30% of frame (where hair usually is)
            top_region = frame[:int(height*0.3), :]
            avg_color_top = np.mean(top_region, axis=(0, 1))
            r, g, b = avg_color_top
            
            # Hair color classification
            if r > 180 and g > 150 and b > 120:  # Blonde
                tags['blonde'] = tags.get('blonde', 0) + 0.35
                tags['light_hair'] = tags.get('light_hair', 0) + 0.2
            elif r < 70 and g < 70 and b < 70:  # Black
                tags['black_hair'] = tags.get('black_hair', 0) + 0.35
                tags['dark_hair'] = tags.get('dark_hair', 0) + 0.2
            elif r > 150 and g < 100 and b < 100:  # Red
                tags['redhead'] = tags.get('redhead', 0) + 0.35
                tags['ginger'] = tags.get('ginger', 0) + 0.2
            elif r > 100 and r < 180 and g > 70 and g < 150:  # Brown
                tags['brunette'] = tags.get('brunette', 0) + 0.35
                tags['brown_hair'] = tags.get('brown_hair', 0) + 0.2
            
            # === ETHNICITY HINTS ===
            # Based on average skin tone in LAB color space
            avg_lab = np.mean(lab, axis=(0, 1))
            l_val, a_val, b_val = avg_lab
            
            if l_val > 170:  # Very light
                tags['caucasian'] = tags.get('caucasian', 0) + 0.2
                tags['pale'] = tags.get('pale', 0) + 0.2
            elif l_val < 100:  # Darker
                tags['ebony'] = tags.get('ebony', 0) + 0.25
                tags['dark_skin'] = tags.get('dark_skin', 0) + 0.2
            elif 120 < l_val < 150:  # Medium
                tags['latina'] = tags.get('latina', 0) + 0.15
                tags['asian'] = tags.get('asian', 0) + 0.15
                tags['tan'] = tags.get('tan', 0) + 0.2
            
            # === BRIGHTNESS/LIGHTING ===
            brightness = np.mean(frame)
            brightness_values.append(brightness)
            
            if brightness > 180:
                tags['bright'] = tags.get('bright', 0) + 0.2
                tags['well_lit'] = tags.get('well_lit', 0) + 0.15
            elif brightness < 80:
                tags['dark'] = tags.get('dark', 0) + 0.2
                tags['dim_light'] = tags.get('dim_light', 0) + 0.15
            
            # === COLOR ANALYSIS ===
            # Detect dominant colors
            avg_color = np.mean(frame, axis=(0, 1))
            dominant_colors.append(avg_color)
            r_avg, g_avg, b_avg = avg_color
            
            # Blue tones (pool/water/outdoor)
            if b_avg > r_avg * 1.3 and b_avg > g_avg * 1.2:
                tags['pool'] = tags.get('pool', 0) + 0.25
                tags['water'] = tags.get('water', 0) + 0.2
                tags['blue_tones'] = tags.get('blue_tones', 0) + 0.15
            
            # Green tones (outdoor/nature)
            if g_avg > r_avg * 1.2 and g_avg > b_avg * 1.2:
                tags['outdoor'] = tags.get('outdoor', 0) + 0.2
                tags['nature'] = tags.get('nature', 0) + 0.15
            
            # Warm tones (indoor/bedroom)
            if r_avg > b_avg * 1.2 and r_avg > g_avg * 1.1:
                tags['indoor'] = tags.get('indoor', 0) + 0.2
                tags['warm_lighting'] = tags.get('warm_lighting', 0) + 0.15
            
            # === EDGE DETECTION (for tattoos, details) ===
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.sum(edges > 0) / edges.size
            
            if edge_density > 0.15:
                tags['detailed'] = tags.get('detailed', 0) + 0.1
                tags['tattoo'] = tags.get('tattoo', 0) + 0.15  # High edges might indicate tattoos
            
            # === TEXTURE ANALYSIS ===
            # Detect smooth vs textured surfaces
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            if laplacian_var < 100:
                tags['smooth'] = tags.get('smooth', 0) + 0.1
                tags['soft'] = tags.get('soft', 0) + 0.1
            else:
                tags['textured'] = tags.get('textured', 0) + 0.1
        
        # === AGGREGATE ANALYSIS ===
        num_frames = len(frames)
        avg_skin = total_skin_percentage / num_frames
        avg_brightness = np.mean(brightness_values)
        
        # High skin across all frames = likely solo or intimate
        if avg_skin > 0.35:
            tags['solo'] = tags.get('solo', 0) + 0.4
            tags['close_up'] = tags.get('close_up', 0) + 0.3
        elif avg_skin > 0.25:
            tags['duo'] = tags.get('duo', 0) + 0.3
        
        # Lighting consistency
        if avg_brightness > 150:
            tags['outdoor'] = tags.get('outdoor', 0) + 0.25
            tags['daytime'] = tags.get('daytime', 0) + 0.2
        elif avg_brightness < 100:
            tags['indoor'] = tags.get('indoor', 0) + 0.25
            tags['night'] = tags.get('night', 0) + 0.2
        
        # Production quality based on consistency
        color_variance = np.std([np.linalg.norm(c) for c in dominant_colors])
        if color_variance < 20:
            tags['professional'] = tags.get('professional', 0) + 0.2
            tags['studio'] = tags.get('studio', 0) + 0.15
        else:
            tags['amateur'] = tags.get('amateur', 0) + 0.2
            tags['homemade'] = tags.get('homemade', 0) + 0.15
        
        # Normalize scores by number of frames
        for tag in list(tags.keys()):
            tags[tag] = min(1.0, tags[tag] / num_frames)
        
        return tags
    
    def analyze_video_with_ai(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """Analyze frames using AI model (NudeNet when available).
        
        Args:
            frames: List of frame images
            
        Returns:
            Dictionary of tags and confidence scores
        """
        if not self.is_loaded or not self.model:
            print("  NudeNet not loaded, using rule-based analysis")
            # Fall back to rule-based analysis
            return self.analyze_frames_rule_based(frames)
        
        tags = {}
        detection_count = 0
        
        # NudeNet detection
        print(f"  Analyzing {len(frames)} frames with NudeNet...")
        
        for idx, frame in enumerate(frames):
            try:
                # NudeNet expects BGR format (OpenCV default), but we have RGB
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                # Detect NSFW elements in this frame
                detections = self.model.detect(frame_bgr)
                
                if detections:
                    detection_count += len(detections)
                    print(f"    Frame {idx+1}: Found {len(detections)} detections")
                
                # Process each detection
                for detection in detections:
                    label = detection['class']
                    confidence = detection['score']
                    
                    print(f"      - {label}: {confidence:.2f}")
                    
                    # Map NudeNet labels to our tags
                    if label in self.nudenet_label_map:
                        for tag in self.nudenet_label_map[label]:
                            # Keep highest confidence for each tag
                            tags[tag] = max(tags.get(tag, 0), confidence)
                    
                    # Also keep the raw label
                    tags[label.lower().replace('_', ' ')] = max(tags.get(label.lower().replace('_', ' '), 0), confidence)
                
            except Exception as e:
                print(f"    Error processing frame {idx}: {e}")
                continue
        
        print(f"  Total detections across all frames: {detection_count}")
        print(f"  NudeNet tags found: {list(tags.keys())[:10]}")
        
        if detection_count == 0:
            print("  WARNING: NudeNet found no detections! Falling back to rule-based.")
            return self.analyze_frames_rule_based(frames)
        
        # Enhance with rule-based analysis for attributes NudeNet doesn't detect
        print("  Adding rule-based attributes (hair, ethnicity, lighting)...")
        rule_based_tags = self.analyze_frames_rule_based(frames)
        
        # Merge tags - NudeNet takes priority for body parts, rule-based for hair/ethnicity
        for tag, score in rule_based_tags.items():
            if tag in ['blonde', 'brunette', 'redhead', 'black_hair',
                      'caucasian', 'asian', 'ebony', 'latina',
                      'indoor', 'outdoor', 'pool', 'bright', 'dark',
                      'amateur', 'professional', 'long_hair', 'short_hair',
                      'pale', 'tan', 'dark_skin']:
                # Keep rule-based score for these attributes
                if tag not in tags or tags[tag] < score:
                    tags[tag] = score
        
        # Infer count from detections
        self._infer_count_from_detections(tags, frames)
        
        # Infer gender and trans from body parts detected
        self._infer_gender_from_detections(tags)
        
        print(f"  Final tag count: {len(tags)}")
        
        return tags
    
    def _infer_count_from_detections(self, tags: Dict[str, float], frames: List[np.ndarray]):
        """Infer number of people from NudeNet detections.
        
        Args:
            tags: Current tag dictionary to update
            frames: Original frames for additional analysis
        """
        # Count unique faces detected
        face_count = 0
        if 'female_face' in tags or 'male_face' in tags:
            # Rough estimate: if both present, at least 2 people
            if 'female_face' in tags and 'male_face' in tags:
                face_count = 2
                tags['duo'] = 0.8
            elif 'female_face' in tags or 'male_face' in tags:
                face_count = 1
                tags['solo'] = 0.7
        
        # Detect multiple body parts suggesting multiple people
        body_part_count = sum(1 for tag in tags.keys() if 'genitalia' in tag or 'breast' in tag or 'buttocks' in tag)
        
        if body_part_count >= 4:
            tags['duo'] = 0.8
            tags['couple'] = 0.7
        elif body_part_count >= 2:
            # Could be solo or duo
            if face_count >= 2:
                tags['duo'] = 0.7
            else:
                tags['solo'] = 0.6
    
    def _infer_gender_from_detections(self, tags: Dict[str, float]):
        """Infer gender and trans status from body parts detected.
        
        Args:
            tags: Current tag dictionary to update
        """
        has_female_parts = any(x in tags for x in ['female_genitalia_exposed', 'female_genitalia_covered', 
                                                     'female_breast_exposed', 'female_breast_covered'])
        has_male_parts = 'male_genitalia_exposed' in tags
        has_female_face = 'female_face' in tags
        has_male_face = 'male_face' in tags
        
        # Trans detection: feminine features + male genitalia
        if has_female_face and has_male_parts:
            tags['trans'] = 0.9
            tags['trans_woman'] = 0.9
            tags['pre_op'] = 0.8
            tags['with_dick'] = 0.9
            # Remove regular female tag
            if 'female' in tags:
                del tags['female']
        
        # Regular female
        elif has_female_parts and not has_male_parts:
            tags['female'] = max(tags.get('female', 0), 0.8)
            tags['woman'] = 0.7
        
        # Male
        elif has_male_parts and has_male_face:
            tags['male'] = 0.8
            tags['man'] = 0.7
        
        # Lesbian pairing
        if has_female_face and has_female_parts and not has_male_parts:
            if 'duo' in tags:
                tags['lesbian'] = 0.7
                tags['girl_girl'] = 0.7
        
        # Straight pairing
        if has_female_face and has_male_face and has_male_parts:
            if 'duo' in tags:
                tags['straight'] = 0.7
                tags['heterosexual'] = 0.6
    
    def tag_video(self, video_path: str) -> Tuple[List[str], float]:
        """Tag a single video file.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Tuple of (list of tags, duration in seconds)
        """
        # Get duration
        duration = self.get_video_duration(video_path)
        
        # Extract frames
        frames = self.extract_frames(video_path, num_frames=10)
        
        if not frames:
            print(f"Warning: No frames extracted from {video_path}")
            return (['untagged'], duration)
        
        # Analyze frames
        tag_scores = self.analyze_video_with_ai(frames)
        
        # Filter tags by confidence threshold
        confidence_threshold = 0.3
        final_tags = [tag for tag, score in tag_scores.items() if score >= confidence_threshold]
        
        # === POST-PROCESSING: Add logical tags ===
        
        # Count-related defaults
        count_tags = [t for t in final_tags if t in self.nsfw_tags['count']]
        if not count_tags:
            # Default to solo if no count detected
            final_tags.append('solo')
        
        # Gender defaults
        gender_tags = [t for t in final_tags if t in self.nsfw_tags['gender']]
        if not gender_tags:
            # Default to female if no gender specified
            final_tags.append('female')
        
        # Location inference
        location_tags = [t for t in final_tags if t in self.nsfw_tags['location']]
        if not location_tags:
            # If indoor/outdoor detected, add generic location
            if 'indoor' in final_tags:
                final_tags.append('bedroom')  # Most common indoor
            elif 'outdoor' in final_tags:
                final_tags.append('outside')
        
        # Setting inference
        if 'outdoor' not in final_tags and 'indoor' not in final_tags:
            # Default to indoor (most common)
            final_tags.append('indoor')
        
        # Production quality
        production_tags = [t for t in final_tags if t in self.nsfw_tags['production']]
        if not production_tags:
            # Add amateur as default
            final_tags.append('amateur')
        
        # Body type inference
        body_tags = [t for t in final_tags if t in self.nsfw_tags['body_type']]
        if not body_tags:
            final_tags.append('average')  # Default body type
        
        # Clothing state
        if 'nude' in final_tags or 'naked' in final_tags:
            # If detected as nude, remove clothing tags
            clothing_tags = [t for t in final_tags if t in self.nsfw_tags['clothing']]
            for ct in clothing_tags:
                if ct in final_tags:
                    final_tags.remove(ct)
        
        # Trans-specific logic
        trans_keywords = ['trans', 'transgender', 'shemale', 'tgirl', 'ladyboy', 'femboy']
        has_trans = any(t in final_tags for t in trans_keywords)
        
        if has_trans:
            # Add trans category if not present
            if 'trans' not in final_tags and 'transgender' not in final_tags:
                final_tags.append('trans')
            
            # Check for specific trans features
            if 'female' in final_tags:
                final_tags.remove('female')
                if 'trans_woman' not in final_tags:
                    final_tags.append('trans_woman')
        
        # Hair color + style combinations
        hair_colors = [t for t in final_tags if t in self.nsfw_tags['hair_color']]
        hair_styles = [t for t in final_tags if t in self.nsfw_tags['hair_style']]
        
        if not hair_colors:
            final_tags.append('brunette')  # Most common default
        
        if not hair_styles:
            final_tags.append('long_hair')  # Common default
        
        # Ethnicity defaults
        ethnicity_tags = [t for t in final_tags if t in self.nsfw_tags['ethnicity']]
        if not ethnicity_tags:
            # Use caucasian as default if not detected
            final_tags.append('caucasian')
        
        # Age appearance defaults
        age_tags = [t for t in final_tags if t in self.nsfw_tags['age_appearance']]
        if not age_tags:
            final_tags.append('young')  # Safe default
        
        # Pairing logic based on count
        if 'duo' in final_tags or 'couple' in final_tags:
            pairing_tags = [t for t in final_tags if t in self.nsfw_tags['pairing']]
            if not pairing_tags:
                # Default to straight for duo
                if not has_trans:
                    final_tags.append('straight')
        
        # Remove duplicates and sort
        final_tags = sorted(list(set(final_tags)))
        
        # If still no meaningful tags, add 'untagged'
        if not final_tags or len(final_tags) < 3:
            final_tags.append('untagged')
        
        return (final_tags, duration)
    
    def tag_directory(self, directory: str, extensions: List[str] = None, 
                     progress_callback: Callable = None) -> List[Dict]:
        """Tag all videos in a directory.
        
        Args:
            directory: Path to directory containing videos
            extensions: List of video extensions to process (e.g., ['.mp4', '.avi'])
            progress_callback: Optional callback function(current, total, filename)
            
        Returns:
            List of dictionaries with video metadata and tags
        """
        if extensions is None:
            extensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.m4v', '.mpg', '.mpeg']
        
        # Find all video files recursively
        video_files = []
        for ext in extensions:
            video_files.extend(Path(directory).rglob(f'*{ext}'))
            # Also check uppercase
            video_files.extend(Path(directory).rglob(f'*{ext.upper()}'))
        
        # Remove duplicates
        video_files = list(set(video_files))
        
        results = []
        total = len(video_files)
        
        print(f"Found {total} video files to process...")
        
        for idx, video_path in enumerate(video_files):
            video_path_str = str(video_path.absolute())
            
            if progress_callback:
                progress_callback(idx + 1, total, video_path.name)
            
            try:
                print(f"Processing [{idx+1}/{total}]: {video_path.name}")
                tags, duration = self.tag_video(video_path_str)
                
                results.append({
                    'path': video_path_str,
                    'filename': video_path.name,
                    'duration': duration,
                    'tags': tags
                })
                
                print(f"  → Tags: {', '.join(tags[:8])}{'...' if len(tags) > 8 else ''}")
                
            except Exception as e:
                print(f"Error tagging {video_path}: {e}")
                # Add with error tag
                results.append({
                    'path': video_path_str,
                    'filename': video_path.name,
                    'duration': 0.0,
                    'tags': ['error', 'untagged']
                })
                continue
        
        print(f"\nTagging complete! Successfully processed {len(results)} videos.")
        return results


class TaggingThread(threading.Thread):
    """Background thread for tagging videos without blocking UI."""
    
    def __init__(self, tagger: VideoTagger, directory: str, 
                 progress_callback: Callable, complete_callback: Callable):
        """Initialize tagging thread.
        
        Args:
            tagger: VideoTagger instance
            directory: Directory to scan
            progress_callback: Called with (current, total, filename)
            complete_callback: Called with results when done
        """
        super().__init__(daemon=True)
        self.tagger = tagger
        self.directory = directory
        self.progress_callback = progress_callback
        self.complete_callback = complete_callback
        self.results = None
        self.is_cancelled = False
    
    def run(self):
        """Run the tagging process."""
        try:
            self.results = self.tagger.tag_directory(
                self.directory,
                progress_callback=self.progress_callback
            )
            
            if not self.is_cancelled and self.complete_callback:
                self.complete_callback(self.results)
                
        except Exception as e:
            print(f"Error in tagging thread: {e}")
    
    def cancel(self):
        """Cancel the tagging process."""
        self.is_cancelled = True