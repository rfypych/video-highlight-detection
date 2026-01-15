"""
Visual-based highlight detection for Minecraft PVP.
Detects low health situations for clutch moments.
"""
import cv2
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class VisualHighlight:
    """Represents a visually-detected highlight."""
    timestamp: float
    type: str  # 'low_health', 'clutch'
    health_level: float  # Estimated hearts
    confidence: float


class VisualDetector:
    """
    Detects visual highlights based on health bar and other HUD elements.
    """
    
    def __init__(self, config: dict):
        """
        Initialize visual detector.
        
        Args:
            config: Visual detection configuration
        """
        self.health_region = config.get('health_region', [320, 1010, 560, 1040])
        self.low_health_threshold = config.get('low_health_threshold', 4)
        self.sample_fps = config.get('sample_fps', 2)
        
        # Minecraft heart colors (red range in HSV)
        self.heart_red_low = np.array([0, 100, 100])
        self.heart_red_high = np.array([10, 255, 255])
        self.heart_red_low2 = np.array([160, 100, 100])  # Red wraps around
        self.heart_red_high2 = np.array([180, 255, 255])
        
        # For hardcore hearts (slightly different shade)
        self.hardcore_low = np.array([0, 50, 50])
        self.hardcore_high = np.array([15, 255, 255])
    
    def detect(self, video_path: str) -> List[VisualHighlight]:
        """
        Analyze video and detect low-health clutch moments.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of visual highlights
        """
        from utils.video_utils import frames_generator
        
        highlights = []
        health_history = []  # Track health over time for clutch detection
        
        for timestamp, frame in frames_generator(video_path, self.sample_fps):
            health = self._estimate_health(frame)
            
            if health is not None:
                health_history.append((timestamp, health))
                
                # Detect low health moment
                if health <= self.low_health_threshold:
                    highlights.append(VisualHighlight(
                        timestamp=timestamp,
                        type='low_health',
                        health_level=health,
                        confidence=0.7
                    ))
        
        # Post-process: identify clutch moments (low health -> survival/kill)
        clutch_highlights = self._detect_clutches(health_history)
        highlights.extend(clutch_highlights)
        
        # Merge and deduplicate
        highlights = self._merge_highlights(highlights)
        
        return highlights
    
    def detect_frame(self, frame: np.ndarray, timestamp: float) -> Tuple[Optional[float], Optional[VisualHighlight]]:
        """
        Detect health in a single frame.
        
        Args:
            frame: Video frame (BGR format)
            timestamp: Frame timestamp
            
        Returns:
            Tuple of (health_level, highlight if low health)
        """
        health = self._estimate_health(frame)
        
        if health is None:
            return None, None
        
        highlight = None
        if health <= self.low_health_threshold:
            highlight = VisualHighlight(
                timestamp=timestamp,
                type='low_health',
                health_level=health,
                confidence=0.7
            )
        
        return health, highlight
    
    def _estimate_health(self, frame: np.ndarray) -> Optional[float]:
        """
        Estimate player health by analyzing the health bar region.
        
        Returns:
            Estimated health in hearts (0-10) or None if detection failed
        """
        # Extract health bar region
        health_img = self._extract_region(frame, self.health_region)
        
        if health_img is None or health_img.size == 0:
            return None
        
        # Convert to HSV for color detection
        hsv = cv2.cvtColor(health_img, cv2.COLOR_BGR2HSV)
        
        # Create mask for red heart pixels
        mask1 = cv2.inRange(hsv, self.heart_red_low, self.heart_red_high)
        mask2 = cv2.inRange(hsv, self.heart_red_low2, self.heart_red_high2)
        mask = cv2.bitwise_or(mask1, mask2)
        
        # Calculate how much of the health bar is filled
        total_pixels = mask.shape[0] * mask.shape[1]
        red_pixels = cv2.countNonZero(mask)
        
        if total_pixels == 0:
            return None
        
        fill_ratio = red_pixels / total_pixels
        
        # Convert to hearts (0-10 scale)
        # Calibration: full health bar should have ~30-40% red pixels
        # Empty bar should have ~0-5%
        max_fill = 0.35  # Estimated max fill ratio
        min_fill = 0.02  # Estimated min fill ratio
        
        normalized = (fill_ratio - min_fill) / (max_fill - min_fill)
        hearts = max(0, min(10, normalized * 10))
        
        return round(hearts, 1)
    
    def _extract_region(self, frame: np.ndarray, region: List[int]) -> Optional[np.ndarray]:
        """
        Extract a region from the frame.
        """
        x1, y1, x2, y2 = region
        
        height, width = frame.shape[:2]
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        return frame[y1:y2, x1:x2]
    
    def _detect_clutches(self, health_history: List[Tuple[float, float]]) -> List[VisualHighlight]:
        """
        Identify clutch moments from health history.
        A clutch is when player goes low health then survives (health recovers).
        
        Args:
            health_history: List of (timestamp, health) tuples
            
        Returns:
            List of clutch highlights
        """
        clutches = []
        
        if len(health_history) < 3:
            return clutches
        
        in_clutch = False
        clutch_start = 0
        lowest_health = 10
        
        for i, (timestamp, health) in enumerate(health_history):
            if health <= self.low_health_threshold:
                if not in_clutch:
                    in_clutch = True
                    clutch_start = timestamp
                    lowest_health = health
                else:
                    lowest_health = min(lowest_health, health)
            elif in_clutch:
                # Health recovered above threshold - potential clutch
                if health > self.low_health_threshold + 2:  # +2 hearts buffer
                    # This was a clutch moment!
                    clutches.append(VisualHighlight(
                        timestamp=clutch_start,
                        type='clutch',
                        health_level=lowest_health,
                        confidence=0.85
                    ))
                in_clutch = False
                lowest_health = 10
        
        return clutches
    
    def _merge_highlights(self, highlights: List[VisualHighlight], 
                          tolerance: float = 3.0) -> List[VisualHighlight]:
        """
        Merge overlapping highlights, preferring clutch type over low_health.
        """
        if not highlights:
            return highlights
        
        # Sort by timestamp
        sorted_highlights = sorted(highlights, key=lambda h: h.timestamp)
        
        merged = []
        
        for h in sorted_highlights:
            if not merged:
                merged.append(h)
                continue
            
            last = merged[-1]
            
            # Check if within tolerance
            if h.timestamp - last.timestamp < tolerance:
                # Prefer clutch over low_health
                if h.type == 'clutch' and last.type == 'low_health':
                    merged[-1] = h
                elif h.type == 'clutch' and last.type == 'clutch':
                    # Keep lower health one
                    if h.health_level < last.health_level:
                        merged[-1] = h
            else:
                merged.append(h)
        
        return merged
