"""
Video utility functions for highlight detection.
"""
import subprocess
import json
import os
import tempfile
from typing import Tuple, Optional
import cv2
import numpy as np


def get_video_info(video_path: str) -> dict:
    """
    Get video metadata using FFprobe.
    
    Returns:
        dict with keys: duration, width, height, fps
    """
    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_format', '-show_streams', video_path
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        
        video_stream = None
        for stream in data.get('streams', []):
            if stream['codec_type'] == 'video':
                video_stream = stream
                break
        
        if not video_stream:
            raise ValueError("No video stream found")
        
        # Parse FPS (can be "30/1" format)
        fps_str = video_stream.get('r_frame_rate', '30/1')
        if '/' in fps_str:
            num, den = map(int, fps_str.split('/'))
            fps = num / den if den != 0 else 30
        else:
            fps = float(fps_str)
        
        return {
            'duration': float(data['format']['duration']),
            'width': int(video_stream['width']),
            'height': int(video_stream['height']),
            'fps': fps
        }
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFprobe failed: {e.stderr}")
    except (KeyError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Failed to parse video info: {e}")


def extract_audio(video_path: str, output_path: Optional[str] = None) -> str:
    """
    Extract audio from video file.
    
    Args:
        video_path: Path to input video
        output_path: Optional output path. If None, creates temp file.
        
    Returns:
        Path to extracted audio file (WAV format)
    """
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix='.wav')
        os.close(fd)
    
    cmd = [
        'ffmpeg', '-y', '-i', video_path,
        '-vn',  # No video
        '-acodec', 'pcm_s16le',  # PCM format
        '-ar', '22050',  # Sample rate
        '-ac', '1',  # Mono
        output_path
    ]
    
    try:
        subprocess.run(cmd, capture_output=True, check=True)
        return output_path
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Audio extraction failed: {e.stderr.decode()}")


def extract_frame(video_path: str, timestamp: float) -> np.ndarray:
    """
    Extract a single frame at the given timestamp.
    
    Args:
        video_path: Path to video file
        timestamp: Time in seconds
        
    Returns:
        Frame as numpy array (BGR format)
    """
    cap = cv2.VideoCapture(video_path)
    
    try:
        # Set position
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read frame at {timestamp}s")
        
        return frame
    finally:
        cap.release()


def frames_generator(video_path: str, sample_fps: float = 1.0):
    """
    Generator that yields frames at specified sample rate.
    
    Args:
        video_path: Path to video file
        sample_fps: Frames per second to sample
        
    Yields:
        Tuple of (timestamp, frame)
    """
    cap = cv2.VideoCapture(video_path)
    
    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(video_fps / sample_fps)
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                timestamp = frame_count / video_fps
                yield timestamp, frame
            
            frame_count += 1
    finally:
        cap.release()
