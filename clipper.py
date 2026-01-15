"""
Video clipper for extracting highlight segments.
Uses FFmpeg to cut and export clips.
"""
import subprocess
import os
import json
from typing import List, Optional
from dataclasses import dataclass, asdict


@dataclass
class Highlight:
    """Unified highlight structure."""
    timestamp: float
    type: str
    confidence: float
    duration: float = 0.0
    source: str = ""  # 'audio', 'ocr', 'visual'
    extra: dict = None
    
    def __post_init__(self):
        if self.extra is None:
            self.extra = {}


@dataclass
class Clip:
    """Represents a clip to be extracted."""
    start_time: float
    end_time: float
    highlights: List[Highlight]
    output_path: str = ""


class Clipper:
    """
    Extracts highlight clips from video using FFmpeg.
    """
    
    def __init__(self, config: dict):
        """
        Initialize clipper.
        
        Args:
            config: Output configuration
        """
        self.padding_before = config.get('clip_padding_before', 4.0)
        self.padding_after = config.get('clip_padding_after', 2.0)
        self.min_gap = config.get('min_clip_gap', 5.0)
        self.codec = config.get('codec', 'libx264')
        self.crf = config.get('crf', 23)
    
    def create_clips(self, highlights: List[Highlight], 
                     video_path: str, video_duration: float) -> List[Clip]:
        """
        Group highlights into clips with padding.
        
        Args:
            highlights: List of detected highlights
            video_path: Path to source video
            video_duration: Total video duration in seconds
            
        Returns:
            List of Clip objects
        """
        if not highlights:
            return []
        
        # Sort by timestamp
        sorted_highlights = sorted(highlights, key=lambda h: h.timestamp)
        
        clips = []
        current_clip_highlights = [sorted_highlights[0]]
        
        for h in sorted_highlights[1:]:
            last = current_clip_highlights[-1]
            
            # Check if this highlight should be merged with current clip
            last_end = last.timestamp + last.duration
            gap = h.timestamp - last_end
            
            if gap < self.min_gap:
                current_clip_highlights.append(h)
            else:
                # Create clip from accumulated highlights
                clips.append(self._create_clip(current_clip_highlights, video_duration))
                current_clip_highlights = [h]
        
        # Don't forget the last clip
        if current_clip_highlights:
            clips.append(self._create_clip(current_clip_highlights, video_duration))
        
        return clips
    
    def _create_clip(self, highlights: List[Highlight], 
                     video_duration: float) -> Clip:
        """
        Create a Clip from a group of highlights.
        """
        first_timestamp = min(h.timestamp for h in highlights)
        last_timestamp = max(h.timestamp + h.duration for h in highlights)
        
        start_time = max(0, first_timestamp - self.padding_before)
        end_time = min(video_duration, last_timestamp + self.padding_after)
        
        return Clip(
            start_time=start_time,
            end_time=end_time,
            highlights=highlights
        )
    
    def export_clips(self, clips: List[Clip], video_path: str, 
                     output_dir: str, prefix: str = "highlight") -> List[str]:
        """
        Export clips to video files.
        
        Args:
            clips: List of clips to export
            video_path: Source video path
            output_dir: Output directory
            prefix: Filename prefix
            
        Returns:
            List of exported file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        exported = []
        
        for i, clip in enumerate(clips, 1):
            output_path = os.path.join(
                output_dir, 
                f"{prefix}_{i:03d}_{self._format_time(clip.start_time)}.mp4"
            )
            
            success = self._export_clip(video_path, clip.start_time, 
                                        clip.end_time, output_path)
            
            if success:
                clip.output_path = output_path
                exported.append(output_path)
                print(f"✓ Exported: {os.path.basename(output_path)}")
            else:
                print(f"✗ Failed: {os.path.basename(output_path)}")
        
        return exported
    
    def _export_clip(self, video_path: str, start: float, 
                     end: float, output_path: str) -> bool:
        """
        Export a single clip using FFmpeg.
        """
        duration = end - start
        
        cmd = [
            'ffmpeg', '-y',
            '-ss', str(start),  # Seek before input (faster)
            '-i', video_path,
            '-t', str(duration),
            '-c:v', self.codec,
            '-crf', str(self.crf),
            '-c:a', 'aac',
            '-b:a', '128k',
            '-movflags', '+faststart',
            output_path
        ]
        
        try:
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True,
                check=True
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg error: {e.stderr}")
            return False
    
    def export_merged(self, clips: List[Clip], video_path: str, 
                      output_path: str) -> bool:
        """
        Export all clips merged into a single video.
        
        Args:
            clips: List of clips
            video_path: Source video
            output_path: Output merged video path
            
        Returns:
            True if successful
        """
        if not clips:
            return False
        
        # Create a concat file for FFmpeg
        import tempfile
        
        temp_dir = tempfile.mkdtemp()
        concat_file = os.path.join(temp_dir, 'concat.txt')
        
        try:
            # First, export individual clips to temp
            temp_clips = []
            for i, clip in enumerate(clips):
                temp_path = os.path.join(temp_dir, f"clip_{i:03d}.mp4")
                success = self._export_clip(video_path, clip.start_time, 
                                           clip.end_time, temp_path)
                if success:
                    temp_clips.append(temp_path)
            
            if not temp_clips:
                return False
            
            # Create concat file
            with open(concat_file, 'w') as f:
                for path in temp_clips:
                    # Escape path for FFmpeg
                    escaped = path.replace("'", "'\\''")
                    f.write(f"file '{escaped}'\n")
            
            # Merge clips
            cmd = [
                'ffmpeg', '-y',
                '-f', 'concat',
                '-safe', '0',
                '-i', concat_file,
                '-c', 'copy',
                output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            return result.returncode == 0
            
        finally:
            # Cleanup temp files
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    def _format_time(self, seconds: float) -> str:
        """
        Format seconds as MM-SS for filenames.
        """
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}-{secs:02d}"
    
    def save_timestamps(self, clips: List[Clip], output_path: str):
        """
        Save clip timestamps to JSON file.
        """
        data = {
            'clips': [
                {
                    'start_time': clip.start_time,
                    'end_time': clip.end_time,
                    'duration': clip.end_time - clip.start_time,
                    'output_path': clip.output_path,
                    'highlights': [
                        {
                            'timestamp': h.timestamp,
                            'type': h.type,
                            'confidence': h.confidence,
                            'source': h.source,
                            'extra': h.extra
                        }
                        for h in clip.highlights
                    ]
                }
                for clip in clips
            ],
            'total_clips': len(clips),
            'total_highlight_seconds': sum(c.end_time - c.start_time for c in clips)
        }
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✓ Saved timestamps to {output_path}")
