"""
OCR-based highlight detection for Minecraft PVP.
Detects death messages in chat to identify kills.
"""
import cv2
import numpy as np
import pytesseract
import re
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class OCRHighlight:
    """Represents an OCR-detected highlight (kill message)."""
    timestamp: float
    type: str  # 'kill'
    message: str
    victim: Optional[str] = None
    confidence: float = 1.0


class OCRDetector:
    """
    Detects kills by reading death messages from Minecraft chat.
    """
    
    def __init__(self, config: dict, player_name: str = ""):
        """
        Initialize OCR detector.
        
        Args:
            config: OCR detection configuration
            player_name: The player's in-game name (to filter kills by this player)
        """
        self.chat_region = config.get('chat_region', [10, 400, 500, 700])
        self.language = config.get('language', 'eng')
        self.kill_keywords = config.get('kill_keywords', [
            "was slain by",
            "was killed by", 
            "was shot by",
            "was blown up by",
            "was fireballed by",
            "was pummeled by",
            "was doomed to fall by",
            "was knocked into the void by",
            "was squashed by",
            "walked into a cactus whilst trying to escape",
            "was pricked to death",
        ])
        self.player_name = player_name.lower() if player_name else ""
        
        # Tesseract config for Minecraft font
        self.tesseract_config = '--psm 6 --oem 3'
    
    def detect(self, video_path: str, sample_fps: float = 1.0) -> List[OCRHighlight]:
        """
        Analyze video frames and detect kill messages.
        
        Args:
            video_path: Path to video file
            sample_fps: How many frames per second to sample
            
        Returns:
            List of detected kill highlights
        """
        from utils.video_utils import frames_generator
        
        highlights = []
        last_messages = set()  # To avoid duplicate detection
        
        for timestamp, frame in frames_generator(video_path, sample_fps):
            # Extract chat region
            chat_img = self._extract_chat_region(frame)
            
            if chat_img is None:
                continue
            
            # Preprocess for OCR
            processed = self._preprocess_for_ocr(chat_img)
            
            # Run OCR
            text = pytesseract.image_to_string(processed, lang=self.language, 
                                                config=self.tesseract_config)
            
            # Parse death messages
            kills = self._parse_death_messages(text)
            
            for victim, message in kills:
                # Create a message key to avoid duplicates
                msg_key = f"{victim}_{message[:20]}"
                
                if msg_key not in last_messages:
                    last_messages.add(msg_key)
                    
                    highlights.append(OCRHighlight(
                        timestamp=timestamp,
                        type='kill',
                        message=message,
                        victim=victim,
                        confidence=0.8 if self.player_name else 0.6
                    ))
                    
                    # Clear old messages after 10 seconds worth
                    if len(last_messages) > 20:
                        last_messages.clear()
        
        return highlights
    
    def detect_frame(self, frame: np.ndarray, timestamp: float) -> List[OCRHighlight]:
        """
        Detect kills in a single frame.
        
        Args:
            frame: Video frame (BGR format)
            timestamp: Frame timestamp
            
        Returns:
            List of detected highlights
        """
        highlights = []
        
        chat_img = self._extract_chat_region(frame)
        if chat_img is None:
            return highlights
        
        processed = self._preprocess_for_ocr(chat_img)
        text = pytesseract.image_to_string(processed, lang=self.language,
                                            config=self.tesseract_config)
        
        kills = self._parse_death_messages(text)
        
        for victim, message in kills:
            highlights.append(OCRHighlight(
                timestamp=timestamp,
                type='kill',
                message=message,
                victim=victim
            ))
        
        return highlights
    
    def _extract_chat_region(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract the chat region from a frame.
        """
        x1, y1, x2, y2 = self.chat_region
        
        # Validate region
        height, width = frame.shape[:2]
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        return frame[y1:y2, x1:x2]
    
    def _preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR accuracy.
        Minecraft text is usually white/yellow on dark background.
        """
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Increase contrast
        gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)
        
        # Threshold to get white text
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        # Scale up for better OCR
        scale = 2
        resized = cv2.resize(thresh, None, fx=scale, fy=scale, 
                            interpolation=cv2.INTER_CUBIC)
        
        # Slight blur to smooth edges
        blurred = cv2.GaussianBlur(resized, (3, 3), 0)
        
        return blurred
    
    def _parse_death_messages(self, text: str) -> List[tuple]:
        """
        Parse OCR text for death messages.
        
        Returns:
            List of (victim_name, full_message) tuples for kills by player
        """
        kills = []
        lines = text.strip().split('\n')
        
        for line in lines:
            line_lower = line.lower()
            
            # Check if any kill keyword is present
            for keyword in self.kill_keywords:
                if keyword.lower() in line_lower:
                    # Check if this is a kill by our player
                    if self.player_name:
                        if self.player_name in line_lower:
                            # Extract victim name (usually at the start)
                            victim = self._extract_victim_name(line, keyword)
                            kills.append((victim, line.strip()))
                            break
                    else:
                        # No player name filter, capture all kills
                        victim = self._extract_victim_name(line, keyword)
                        kills.append((victim, line.strip()))
                        break
        
        return kills
    
    def _extract_victim_name(self, message: str, keyword: str) -> str:
        """
        Extract the victim's name from death message.
        Usually in format: "VictimName was slain by KillerName"
        """
        try:
            idx = message.lower().index(keyword.lower())
            victim = message[:idx].strip()
            # Clean up any special characters
            victim = re.sub(r'[^\w\s]', '', victim).strip()
            return victim if victim else "Unknown"
        except ValueError:
            return "Unknown"
