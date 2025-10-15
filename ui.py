"""
Settings dialog for configuring the video feed player.
Includes video library management, tagging, and playback preferences.
"""

from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, 
                              QLabel, QLineEdit, QFileDialog, QTabWidget, 
                              QWidget, QListWidget, QProgressBar, QGroupBox,
                              QSpinBox, QDoubleSpinBox, QCheckBox, QMessageBox,
                              QTextEdit, QApplication)
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from pathlib import Path
import json

from database import VideoDatabase
from tagger import VideoTagger, TaggingThread

class SettingsDialog(QDialog):
    """Main settings dialog with tabbed interface."""
    
    # Signal emitted when settings are saved
    settings_changed = pyqtSignal(dict)
    
    def __init__(self, parent=None, db_path: str = "tags.db"):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumSize(800, 600)
        self.db_path = db_path
        self.db = VideoDatabase(db_path)
        self.tagger = VideoTagger()
        self.tagging_thread = None
        
        # Load or create default settings
        self.settings = self.load_settings()
        
        self._init_ui()
    
    def _init_ui(self):
        """Initialize the settings user interface."""
        layout = QVBoxLayout(self)
        
        # Create tabbed interface
        self.tabs = QTabWidget()
        
        # Add tabs
        self.tabs.addTab(self._create_library_tab(), "📁 Library")
        self.tabs.addTab(self._create_tagging_tab(), "🏷️ AI Tagging")
        self.tabs.addTab(self._create_playback_tab(), "▶️ Playback")
        self.tabs.addTab(self._create_recommendation_tab(), "🎯 Recommendations")
        
        layout.addWidget(self.tabs)
        
        # Bottom buttons
        button_layout = QHBoxLayout()
        
        save_btn = QPushButton("Save Settings")
        save_btn.clicked.connect(self.save_settings)
        button_layout.addWidget(save_btn)
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)
        
        layout.addLayout(button_layout)
    
    def _create_library_tab(self) -> QWidget:
        """Create the library management tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Video directory section
        dir_group = QGroupBox("Video Library Location")
        dir_layout = QVBoxLayout()
        
        dir_select_layout = QHBoxLayout()
        self.video_dir_input = QLineEdit()
        self.video_dir_input.setText(self.settings.get('video_directory', ''))
        self.video_dir_input.setPlaceholderText("Select folder containing your videos...")
        dir_select_layout.addWidget(self.video_dir_input)
        
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_video_directory)
        dir_select_layout.addWidget(browse_btn)
        
        dir_layout.addLayout(dir_select_layout)
        dir_group.setLayout(dir_layout)
        layout.addWidget(dir_group)
        
        # Database info section
        db_group = QGroupBox("Database Information")
        db_layout = QVBoxLayout()
        
        self.db_info_label = QLabel()
        self._update_db_info()
        db_layout.addWidget(self.db_info_label)
        
        db_button_layout = QHBoxLayout()
        
        refresh_btn = QPushButton("Refresh Database Info")
        refresh_btn.clicked.connect(self._update_db_info)
        db_button_layout.addWidget(refresh_btn)
        
        clear_btn = QPushButton("Clear Database")
        clear_btn.clicked.connect(self._clear_database)
        clear_btn.setStyleSheet("background-color: #ff4444; color: white;")
        db_button_layout.addWidget(clear_btn)
        
        db_layout.addLayout(db_button_layout)
        db_group.setLayout(db_layout)
        layout.addWidget(db_group)
        
        # File extensions
        ext_group = QGroupBox("Supported Video Extensions")
        ext_layout = QVBoxLayout()
        
        self.extensions_input = QLineEdit()
        self.extensions_input.setText(self.settings.get('video_extensions', '.mp4,.avi,.mkv,.mov,.wmv,.webm'))
        self.extensions_input.setPlaceholderText("Comma-separated list (e.g., .mp4,.avi,.mkv)")
        ext_layout.addWidget(QLabel("Extensions:"))
        ext_layout.addWidget(self.extensions_input)
        ext_group.setLayout(ext_layout)
        layout.addWidget(ext_group)
        
        layout.addStretch()
        return widget
    
    def _create_tagging_tab(self) -> QWidget:
        """Create the AI tagging tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Instructions
        info_label = QLabel(
            "<b>Automatic Video Tagging</b><br>"
            "Scan your video library and automatically generate tags using AI analysis. "
            "This process extracts frames from each video and identifies visual content."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        
        # Tagging controls
        control_group = QGroupBox("Tagging Process")
        control_layout = QVBoxLayout()
        
        # Progress display
        self.tagging_progress = QProgressBar()
        self.tagging_progress.setVisible(False)
        control_layout.addWidget(self.tagging_progress)
        
        self.tagging_status_label = QLabel("")
        control_layout.addWidget(self.tagging_status_label)
        
        # Start tagging button
        button_layout = QHBoxLayout()
        
        self.start_tagging_btn = QPushButton("Start Tagging Videos")
        self.start_tagging_btn.clicked.connect(self._start_tagging)
        button_layout.addWidget(self.start_tagging_btn)
        
        self.stop_tagging_btn = QPushButton("Stop")
        self.stop_tagging_btn.clicked.connect(self._stop_tagging)
        self.stop_tagging_btn.setEnabled(False)
        self.stop_tagging_btn.setStyleSheet("background-color: #ff4444; color: white;")
        button_layout.addWidget(self.stop_tagging_btn)
        
        control_layout.addLayout(button_layout)
        control_group.setLayout(control_layout)
        layout.addWidget(control_group)
        
        # Tagging options
        options_group = QGroupBox("Tagging Options")
        options_layout = QVBoxLayout()
        
        self.frames_spinbox = QSpinBox()
        self.frames_spinbox.setMinimum(5)
        self.frames_spinbox.setMaximum(30)
        self.frames_spinbox.setValue(self.settings.get('frames_per_video', 10))
        frames_layout = QHBoxLayout()
        frames_layout.addWidget(QLabel("Frames to analyze per video:"))
        frames_layout.addWidget(self.frames_spinbox)
        frames_layout.addStretch()
        options_layout.addLayout(frames_layout)
        
        self.confidence_spinbox = QDoubleSpinBox()
        self.confidence_spinbox.setMinimum(0.1)
        self.confidence_spinbox.setMaximum(1.0)
        self.confidence_spinbox.setSingleStep(0.05)
        self.confidence_spinbox.setValue(self.settings.get('confidence_threshold', 0.3))
        confidence_layout = QHBoxLayout()
        confidence_layout.addWidget(QLabel("Confidence threshold:"))
        confidence_layout.addWidget(self.confidence_spinbox)
        confidence_layout.addStretch()
        options_layout.addLayout(confidence_layout)
        
        self.skip_existing_checkbox = QCheckBox("Skip already tagged videos")
        self.skip_existing_checkbox.setChecked(self.settings.get('skip_existing', True))
        options_layout.addWidget(self.skip_existing_checkbox)
        
        options_group.setLayout(options_layout)
        layout.addWidget(options_group)
        
        # Results display
        results_group = QGroupBox("Tagging Results")
        results_layout = QVBoxLayout()
        
        self.tagging_results = QTextEdit()
        self.tagging_results.setReadOnly(True)
        self.tagging_results.setMaximumHeight(200)
        results_layout.addWidget(self.tagging_results)
        
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        
        layout.addStretch()
        return widget
    
    def _create_playback_tab(self) -> QWidget:
        """Create the playback settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Engagement scoring
        engagement_group = QGroupBox("Engagement Scoring")
        engagement_layout = QVBoxLayout()
        
        info = QLabel(
            "These settings control how the app interprets your viewing behavior. "
            "Different thresholds are used for short, medium, and long videos."
        )
        info.setWordWrap(True)
        engagement_layout.addWidget(info)
        
        # Short video threshold
        short_layout = QHBoxLayout()
        short_layout.addWidget(QLabel("Short video duration (seconds):"))
        self.short_duration_spin = QSpinBox()
        self.short_duration_spin.setMinimum(10)
        self.short_duration_spin.setMaximum(120)
        self.short_duration_spin.setValue(self.settings.get('short_video_threshold', 30))
        short_layout.addWidget(self.short_duration_spin)
        short_layout.addStretch()
        engagement_layout.addLayout(short_layout)
        
        # Long video threshold
        long_layout = QHBoxLayout()
        long_layout.addWidget(QLabel("Long video duration (seconds):"))
        self.long_duration_spin = QSpinBox()
        self.long_duration_spin.setMinimum(300)
        self.long_duration_spin.setMaximum(3600)
        self.long_duration_spin.setValue(self.settings.get('long_video_threshold', 600))
        long_layout.addWidget(self.long_duration_spin)
        long_layout.addStretch()
        engagement_layout.addLayout(long_layout)
        
        # Watch percentage thresholds
        engagement_layout.addWidget(QLabel("<b>Minimum watch percentage for positive signal:</b>"))
        
        short_watch_layout = QHBoxLayout()
        short_watch_layout.addWidget(QLabel("Short videos:"))
        self.short_watch_spin = QDoubleSpinBox()
        self.short_watch_spin.setMinimum(0.5)
        self.short_watch_spin.setMaximum(1.0)
        self.short_watch_spin.setSingleStep(0.05)
        self.short_watch_spin.setValue(self.settings.get('min_watch_short', 0.7))
        self.short_watch_spin.setSuffix("%")
        short_watch_layout.addWidget(self.short_watch_spin)
        short_watch_layout.addStretch()
        engagement_layout.addLayout(short_watch_layout)
        
        medium_watch_layout = QHBoxLayout()
        medium_watch_layout.addWidget(QLabel("Medium videos:"))
        self.medium_watch_spin = QDoubleSpinBox()
        self.medium_watch_spin.setMinimum(0.5)
        self.medium_watch_spin.setMaximum(1.0)
        self.medium_watch_spin.setSingleStep(0.05)
        self.medium_watch_spin.setValue(self.settings.get('min_watch_medium', 0.6))
        self.medium_watch_spin.setSuffix("%")
        medium_watch_layout.addWidget(self.medium_watch_spin)
        medium_watch_layout.addStretch()
        engagement_layout.addLayout(medium_watch_layout)
        
        long_watch_layout = QHBoxLayout()
        long_watch_layout.addWidget(QLabel("Long videos:"))
        self.long_watch_spin = QDoubleSpinBox()
        self.long_watch_spin.setMinimum(0.3)
        self.long_watch_spin.setMaximum(1.0)
        self.long_watch_spin.setSingleStep(0.05)
        self.long_watch_spin.setValue(self.settings.get('min_watch_long', 0.4))
        self.long_watch_spin.setSuffix("%")
        long_watch_layout.addWidget(self.long_watch_spin)
        long_watch_layout.addStretch()
        engagement_layout.addLayout(long_watch_layout)
        
        engagement_group.setLayout(engagement_layout)
        layout.addWidget(engagement_group)
        
        # Seek behavior
        seek_group = QGroupBox("Seek Behavior")
        seek_layout = QVBoxLayout()
        
        seek_info = QLabel(
            "Seeking (scrubbing) through a video indicates active engagement. "
            "Configure how much seeking affects preference learning."
        )
        seek_info.setWordWrap(True)
        seek_layout.addWidget(seek_info)
        
        seek_bonus_layout = QHBoxLayout()
        seek_bonus_layout.addWidget(QLabel("Seek bonus per event:"))
        self.seek_bonus_spin = QDoubleSpinBox()
        self.seek_bonus_spin.setMinimum(0.0)
        self.seek_bonus_spin.setMaximum(2.0)
        self.seek_bonus_spin.setSingleStep(0.1)
        self.seek_bonus_spin.setValue(self.settings.get('seek_bonus', 0.5))
        seek_bonus_layout.addWidget(self.seek_bonus_spin)
        seek_bonus_layout.addStretch()
        seek_layout.addLayout(seek_bonus_layout)
        
        seek_group.setLayout(seek_layout)
        layout.addWidget(seek_group)
        
        layout.addStretch()
        return widget
    
    def _create_recommendation_tab(self) -> QWidget:
        """Create the recommendation settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Exploration ratio
        exploration_group = QGroupBox("Exploration vs Exploitation")
        exploration_layout = QVBoxLayout()
        
        exp_info = QLabel(
            "Balance between showing videos based on learned preferences (exploitation) "
            "and showing random videos to discover new content (exploration)."
        )
        exp_info.setWordWrap(True)
        exploration_layout.addWidget(exp_info)
        
        exp_ratio_layout = QHBoxLayout()
        exp_ratio_layout.addWidget(QLabel("Exploration ratio:"))
        self.exploration_spin = QDoubleSpinBox()
        self.exploration_spin.setMinimum(0.0)
        self.exploration_spin.setMaximum(0.5)
        self.exploration_spin.setSingleStep(0.05)
        self.exploration_spin.setValue(self.settings.get('exploration_ratio', 0.15))
        exp_ratio_layout.addWidget(self.exploration_spin)
        exp_ratio_layout.addWidget(QLabel("(0.0 = all preferences, 0.5 = half random)"))
        exp_ratio_layout.addStretch()
        exploration_layout.addLayout(exp_ratio_layout)
        
        exploration_group.setLayout(exploration_layout)
        layout.addWidget(exploration_group)
        
        # Diversity settings
        diversity_group = QGroupBox("Diversity Filter")
        diversity_layout = QVBoxLayout()
        
        div_info = QLabel(
            "Prevent similar videos from playing back-to-back by checking tag similarity. "
            "Higher values allow more similar consecutive videos."
        )
        div_info.setWordWrap(True)
        diversity_layout.addWidget(div_info)
        
        div_threshold_layout = QHBoxLayout()
        div_threshold_layout.addWidget(QLabel("Similarity threshold:"))
        self.diversity_spin = QDoubleSpinBox()
        self.diversity_spin.setMinimum(0.3)
        self.diversity_spin.setMaximum(0.9)
        self.diversity_spin.setSingleStep(0.05)
        self.diversity_spin.setValue(self.settings.get('diversity_threshold', 0.6))
        div_threshold_layout.addWidget(self.diversity_spin)
        div_threshold_layout.addWidget(QLabel("(0.3 = very diverse, 0.9 = similar OK)"))
        div_threshold_layout.addStretch()
        diversity_layout.addLayout(div_threshold_layout)
        
        diversity_group.setLayout(diversity_layout)
        layout.addWidget(diversity_group)
        
        # Initial feed
        initial_group = QGroupBox("Initial Feed")
        initial_layout = QVBoxLayout()
        
        initial_count_layout = QHBoxLayout()
        initial_count_layout.addWidget(QLabel("Initial videos to load:"))
        self.initial_count_spin = QSpinBox()
        self.initial_count_spin.setMinimum(5)
        self.initial_count_spin.setMaximum(50)
        self.initial_count_spin.setValue(self.settings.get('initial_feed_count', 15))
        initial_count_layout.addWidget(self.initial_count_spin)
        initial_count_layout.addStretch()
        initial_layout.addLayout(initial_count_layout)
        
        initial_group.setLayout(initial_layout)
        layout.addWidget(initial_group)
        
        layout.addStretch()
        return widget
    
    def _browse_video_directory(self):
        """Open directory browser for video library."""
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select Video Library Folder",
            self.video_dir_input.text()
        )
        
        if directory:
            self.video_dir_input.setText(directory)
    
    def _update_db_info(self):
        """Update database information display."""
        videos = self.db.get_all_videos()
        all_tags = self.db.get_all_tags()
        
        info_text = f"""
        <b>Database:</b> {self.db_path}<br>
        <b>Total Videos:</b> {len(videos)}<br>
        <b>Unique Tags:</b> {len(all_tags)}<br>
        <b>Tags:</b> {', '.join(sorted(list(all_tags))[:20])}{"..." if len(all_tags) > 20 else ""}
        """
        
        self.db_info_label.setText(info_text)
    
    def _clear_database(self):
        """Clear all videos from the database."""
        reply = QMessageBox.question(
            self,
            "Clear Database",
            "Are you sure you want to remove all videos from the database? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            self.db.clear_all_videos()
            QMessageBox.information(self, "Clear Database", "Database cleared successfully!")
            self._update_db_info()
    
    def _start_tagging(self):
        """Start the automatic tagging process."""
        video_dir = self.video_dir_input.text()
        
        if not video_dir or not Path(video_dir).exists():
            QMessageBox.warning(
                self,
                "Invalid Directory",
                "Please select a valid video directory first."
            )
            return
        
        # Disable start button, enable stop button
        self.start_tagging_btn.setEnabled(False)
        self.stop_tagging_btn.setEnabled(True)
        self.tagging_progress.setVisible(True)
        self.tagging_progress.setValue(0)
        self.tagging_results.clear()
        
        # Load tagger model if not loaded
        if not self.tagger.is_loaded:
            self.tagging_status_label.setText("Loading NudeNet AI model (this may take a minute)...")
            QApplication.processEvents()  # Update UI
            self.tagger.load_model()
            
            # Check if it loaded successfully
            if self.tagger.is_loaded:
                self.tagging_results.append("✓ NudeNet loaded successfully! Using AI detection.")
            else:
                self.tagging_results.append("⚠ NudeNet not available. Using rule-based analysis.")
                self.tagging_results.append("  Install NudeNet for better accuracy: pip install nudenet")
        
        # Start tagging thread
        self.tagging_thread = TaggingThread(
            self.tagger,
            video_dir,
            self._on_tagging_progress,
            self._on_tagging_complete
        )
        self.tagging_thread.start()
    
    def _stop_tagging(self):
        """Stop the tagging process."""
        if self.tagging_thread:
            self.tagging_thread.cancel()
        
        self.start_tagging_btn.setEnabled(True)
        self.stop_tagging_btn.setEnabled(False)
        self.tagging_status_label.setText("Tagging stopped by user")
    
    def _on_tagging_progress(self, current: int, total: int, filename: str):
        """Handle tagging progress updates."""
        progress = int((current / total) * 100)
        self.tagging_progress.setValue(progress)
        self.tagging_status_label.setText(f"Tagging: {current}/{total} - {filename}")
    
    def _on_tagging_complete(self, results: list):
        """Handle tagging completion."""
        self.start_tagging_btn.setEnabled(True)
        self.stop_tagging_btn.setEnabled(False)
        self.tagging_status_label.setText(f"Tagging complete! Processed {len(results)} videos.")
        
        # Save results to database
        for result in results:
            try:
                self.db.add_video(
                    result['path'],
                    result['duration'],
                    result['tags']
                )
                self.tagging_results.append(
                    f"✓ {result['filename']}: {', '.join(result['tags'])}"
                )
            except Exception as e:
                self.tagging_results.append(f"✗ {result['filename']}: Error - {e}")
        
        # Update database info
        self._update_db_info()
        
        QMessageBox.information(
            self,
            "Tagging Complete",
            f"Successfully tagged {len(results)} videos!"
        )
    
    def load_settings(self) -> dict:
        """Load settings from file or return defaults."""
        settings_file = Path("settings.json")
        
        if settings_file.exists():
            try:
                with open(settings_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        
        # Default settings
        return {
            'video_directory': '',
            'video_extensions': '.mp4,.avi,.mkv,.mov,.wmv,.webm',
            'frames_per_video': 10,
            'confidence_threshold': 0.3,
            'skip_existing': True,
            'short_video_threshold': 30,
            'long_video_threshold': 600,
            'min_watch_short': 0.7,
            'min_watch_medium': 0.6,
            'min_watch_long': 0.4,
            'seek_bonus': 0.5,
            'exploration_ratio': 0.15,
            'diversity_threshold': 0.6,
            'initial_feed_count': 15
        }
    
    def save_settings(self):
        """Save settings to file."""
        self.settings = {
            'video_directory': self.video_dir_input.text(),
            'video_extensions': self.extensions_input.text(),
            'frames_per_video': self.frames_spinbox.value(),
            'confidence_threshold': self.confidence_spinbox.value(),
            'skip_existing': self.skip_existing_checkbox.isChecked(),
            'short_video_threshold': self.short_duration_spin.value(),
            'long_video_threshold': self.long_duration_spin.value(),
            'min_watch_short': self.short_watch_spin.value(),
            'min_watch_medium': self.medium_watch_spin.value(),
            'min_watch_long': self.long_watch_spin.value(),
            'seek_bonus': self.seek_bonus_spin.value(),
            'exploration_ratio': self.exploration_spin.value(),
            'diversity_threshold': self.diversity_spin.value(),
            'initial_feed_count': self.initial_count_spin.value()
        }
        
        # Save to file
        with open("settings.json", 'w') as f:
            json.dump(self.settings, indent=2, fp=f)
        
        # Emit signal
        self.settings_changed.emit(self.settings)
        
        QMessageBox.information(self, "Settings Saved", "Settings have been saved successfully!")
        self.accept()
    
    def closeEvent(self, event):
        """Handle dialog close event."""
        if self.tagging_thread and self.tagging_thread.is_alive():
            self._stop_tagging()
        
        self.db.close()
        event.accept()
