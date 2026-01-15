"""
Minecraft PVP Highlight Detector
Automatically detect kills and clutches from gameplay videos.
"""
import argparse
import os
import sys
import yaml
from typing import List
from tqdm import tqdm

from detectors import AudioDetector, OCRDetector, VisualDetector
from clipper import Clipper, Highlight
from utils import extract_audio, get_video_info


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def merge_highlights(audio_highlights, ocr_highlights, visual_highlights) -> List[Highlight]:
    """
    Merge highlights from all detectors into unified list.
    """
    all_highlights = []
    
    # Convert audio highlights
    for h in audio_highlights:
        all_highlights.append(Highlight(
            timestamp=h.timestamp,
            type=h.type,
            confidence=h.confidence,
            duration=h.duration,
            source='audio'
        ))
    
    # Convert OCR highlights  
    for h in ocr_highlights:
        all_highlights.append(Highlight(
            timestamp=h.timestamp,
            type=h.type,
            confidence=h.confidence,
            source='ocr',
            extra={'message': h.message, 'victim': h.victim}
        ))
    
    # Convert visual highlights
    for h in visual_highlights:
        all_highlights.append(Highlight(
            timestamp=h.timestamp,
            type=h.type,
            confidence=h.confidence,
            source='visual',
            extra={'health': h.health_level}
        ))
    
    # Sort by timestamp
    all_highlights.sort(key=lambda x: x.timestamp)
    
    return all_highlights


def run_detection(video_path: str, config: dict, 
                  enable_audio: bool = True,
                  enable_ocr: bool = True,
                  enable_visual: bool = True) -> List[Highlight]:
    """
    Run all enabled detectors on video.
    """
    audio_highlights = []
    ocr_highlights = []
    visual_highlights = []
    
    player_name = config.get('player_name', '')
    detection_config = config.get('detection', {})
    
    # Audio detection
    if enable_audio:
        print("\n🎵 Running audio detection...")
        try:
            audio_path = extract_audio(video_path)
            detector = AudioDetector(detection_config.get('audio', {}))
            audio_highlights = detector.detect(audio_path)
            print(f"   Found {len(audio_highlights)} audio highlights")
            
            # Cleanup temp audio
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except Exception as e:
            print(f"   ⚠ Audio detection failed: {e}")
    
    # OCR detection
    if enable_ocr:
        print("\n📝 Running OCR detection...")
        try:
            detector = OCRDetector(detection_config.get('ocr', {}), player_name)
            ocr_highlights = detector.detect(video_path, sample_fps=1.0)
            print(f"   Found {len(ocr_highlights)} kill messages")
        except Exception as e:
            print(f"   ⚠ OCR detection failed: {e}")
    
    # Visual detection
    if enable_visual:
        print("\n❤️ Running visual detection...")
        try:
            detector = VisualDetector(detection_config.get('visual', {}))
            visual_highlights = detector.detect(video_path)
            print(f"   Found {len(visual_highlights)} visual highlights")
        except Exception as e:
            print(f"   ⚠ Visual detection failed: {e}")
    
    # Merge all highlights
    return merge_highlights(audio_highlights, ocr_highlights, visual_highlights)


def main():
    parser = argparse.ArgumentParser(
        description='Minecraft PVP Highlight Detector',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python main.py video.mp4 --output ./clips
  python main.py video.mp4 --timestamps-only
  python main.py video.mp4 --player YourName --no-visual
        '''
    )
    
    parser.add_argument('video', help='Path to input video file')
    parser.add_argument('--output', '-o', default='./clips',
                        help='Output directory for clips (default: ./clips)')
    parser.add_argument('--timestamps', '-t', default='highlights.json',
                        help='Output path for timestamps JSON (default: highlights.json)')
    parser.add_argument('--config', '-c', default='config.yaml',
                        help='Path to config file (default: config.yaml)')
    parser.add_argument('--player', '-p', default='',
                        help='Your in-game name (for kill message filtering)')
    
    # Detection toggles
    parser.add_argument('--no-audio', action='store_true',
                        help='Disable audio-based detection')
    parser.add_argument('--no-ocr', action='store_true',
                        help='Disable OCR-based detection')
    parser.add_argument('--no-visual', action='store_true',
                        help='Disable visual-based detection')
    
    # Output options
    parser.add_argument('--timestamps-only', action='store_true',
                        help='Only output timestamps, do not export clips')
    parser.add_argument('--merge', action='store_true',
                        help='Also create a merged video of all highlights')
    parser.add_argument('--prefix', default='highlight',
                        help='Prefix for output clip filenames')
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    # Load config
    config = load_config(args.config)
    
    # Override player name if provided
    if args.player:
        config['player_name'] = args.player
    
    print("=" * 50)
    print("🎮 Minecraft PVP Highlight Detector")
    print("=" * 50)
    
    # Get video info
    try:
        video_info = get_video_info(args.video)
        print(f"\n📹 Video: {os.path.basename(args.video)}")
        print(f"   Duration: {video_info['duration']:.1f}s")
        print(f"   Resolution: {video_info['width']}x{video_info['height']}")
        print(f"   FPS: {video_info['fps']:.1f}")
    except Exception as e:
        print(f"Error reading video: {e}")
        sys.exit(1)
    
    # Run detection
    highlights = run_detection(
        args.video,
        config,
        enable_audio=not args.no_audio,
        enable_ocr=not args.no_ocr,
        enable_visual=not args.no_visual
    )
    
    if not highlights:
        print("\n⚠ No highlights detected!")
        sys.exit(0)
    
    print(f"\n✨ Total highlights found: {len(highlights)}")
    
    # Summary by type
    types_count = {}
    for h in highlights:
        types_count[h.type] = types_count.get(h.type, 0) + 1
    for t, count in types_count.items():
        print(f"   - {t}: {count}")
    
    # Create clips
    output_config = config.get('output', {})
    clipper = Clipper(output_config)
    
    clips = clipper.create_clips(highlights, args.video, video_info['duration'])
    print(f"\n📦 Generated {len(clips)} clips")
    
    # Save timestamps
    clipper.save_timestamps(clips, args.timestamps)
    
    # Export clips if requested
    if not args.timestamps_only:
        print(f"\n✂️ Exporting clips to {args.output}...")
        exported = clipper.export_clips(clips, args.video, args.output, args.prefix)
        print(f"\n✅ Exported {len(exported)} clips")
        
        # Merge if requested
        if args.merge and len(clips) > 1:
            merged_path = os.path.join(args.output, f"{args.prefix}_merged.mp4")
            print(f"\n🔗 Creating merged video...")
            if clipper.export_merged(clips, args.video, merged_path):
                print(f"✅ Merged video: {merged_path}")
            else:
                print("⚠ Failed to create merged video")
    
    print("\n" + "=" * 50)
    print("🎉 Done!")
    print("=" * 50)


if __name__ == '__main__':
    main()
