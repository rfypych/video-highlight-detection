"""
Audio-based highlight detection for Minecraft PVP.
Detects kill sounds, combat intensity, and volume spikes.
"""
import numpy as np
import librosa
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class AudioHighlight:
    """Represents an audio-detected highlight."""
    timestamp: float
    type: str  # 'kill_sound', 'combat', 'volume_spike'
    confidence: float
    duration: float = 0.0


class AudioDetector:
    """
    Detects highlights based on audio analysis.
    """
    
    def __init__(self, config: dict):
        """
        Initialize audio detector with config.
        
        Args:
            config: Audio detection configuration
        """
        self.kill_threshold = config.get('kill_sound_threshold', 0.7)
        self.combat_window = config.get('combat_intensity_window', 3.0)
        self.volume_threshold = config.get('volume_spike_threshold', 0.8)
        
        # Minecraft kill sound frequency range (XP orb "ding")
        # The XP orb sound is around 1000-2000 Hz
        self.kill_sound_freq_low = 800
        self.kill_sound_freq_high = 2500
        
        # Combat sounds (sword hits, bow shots) are typically lower
        self.combat_freq_low = 200
        self.combat_freq_high = 1000
    
    def detect(self, audio_path: str) -> List[AudioHighlight]:
        """
        Analyze audio file and detect highlights.
        
        Args:
            audio_path: Path to audio file (WAV format)
            
        Returns:
            List of detected audio highlights
        """
        # Load audio
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        
        highlights = []
        
        # Detect kill sounds (high-pitched dings)
        kill_highlights = self._detect_kill_sounds(y, sr)
        highlights.extend(kill_highlights)
        
        # Detect combat intensity (sustained action)
        combat_highlights = self._detect_combat_intensity(y, sr)
        highlights.extend(combat_highlights)
        
        # Detect volume spikes (hype moments)
        spike_highlights = self._detect_volume_spikes(y, sr)
        highlights.extend(spike_highlights)
        
        # Sort by timestamp and remove duplicates
        highlights = self._merge_overlapping(highlights)
        
        return highlights
    
    def _detect_kill_sounds(self, y: np.ndarray, sr: int) -> List[AudioHighlight]:
        """
        Detect XP orb pickup sounds (indicates kill).
        Uses bandpass filtering to isolate the "ding" sound frequency.
        """
        highlights = []
        
        # Compute spectrogram
        D = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        
        # Find frequency bins for kill sound range
        freq_mask = (freqs >= self.kill_sound_freq_low) & (freqs <= self.kill_sound_freq_high)
        
        # Get energy in kill sound frequency band over time
        kill_band_energy = np.mean(D[freq_mask, :], axis=0)
        
        # Normalize
        if np.max(kill_band_energy) > 0:
            kill_band_energy = kill_band_energy / np.max(kill_band_energy)
        
        # Find peaks above threshold
        times = librosa.times_like(D, sr=sr)
        
        peaks = self._find_peaks(kill_band_energy, self.kill_threshold)
        
        for peak_idx in peaks:
            if peak_idx < len(times):
                highlights.append(AudioHighlight(
                    timestamp=times[peak_idx],
                    type='kill_sound',
                    confidence=float(kill_band_energy[peak_idx])
                ))
        
        return highlights
    
    def _detect_combat_intensity(self, y: np.ndarray, sr: int) -> List[AudioHighlight]:
        """
        Detect periods of intense combat based on sustained mid-frequency activity.
        """
        highlights = []
        
        # Use onset detection to find attack/hit sounds
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        times = librosa.times_like(onset_env, sr=sr)
        
        # Calculate rolling mean of onset strength
        window_frames = int(self.combat_window * sr / 512)  # hop_length default is 512
        if window_frames < 1:
            window_frames = 1
        
        # Rolling sum approach
        combat_intensity = np.convolve(onset_env, np.ones(window_frames)/window_frames, mode='same')
        
        # Normalize
        if np.max(combat_intensity) > 0:
            combat_intensity = combat_intensity / np.max(combat_intensity)
        
        # Find sustained high-intensity periods
        high_intensity = combat_intensity > 0.6
        
        # Group consecutive high-intensity frames
        regions = self._find_regions(high_intensity, min_duration=1.0, sr=sr)
        
        for start_time, end_time in regions:
            duration = end_time - start_time
            # Only count as combat if sustained for at least 2 seconds
            if duration >= 2.0:
                highlights.append(AudioHighlight(
                    timestamp=start_time,
                    type='combat',
                    confidence=0.7,
                    duration=duration
                ))
        
        return highlights
    
    def _detect_volume_spikes(self, y: np.ndarray, sr: int) -> List[AudioHighlight]:
        """
        Detect sudden volume increases (player reactions, explosions).
        """
        highlights = []
        
        # Compute RMS energy over time
        hop_length = 512
        rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
        times = librosa.times_like(rms, sr=sr, hop_length=hop_length)
        
        # Normalize
        if np.max(rms) > 0:
            rms_norm = rms / np.max(rms)
        else:
            return highlights
        
        # Compute the derivative to find sudden changes
        rms_diff = np.diff(rms_norm)
        rms_diff = np.insert(rms_diff, 0, 0)  # Pad to match length
        
        # Find sudden increases
        peaks = self._find_peaks(rms_diff, self.volume_threshold * 0.3)
        
        for peak_idx in peaks:
            if peak_idx < len(times):
                highlights.append(AudioHighlight(
                    timestamp=times[peak_idx],
                    type='volume_spike',
                    confidence=float(min(rms_diff[peak_idx] * 3, 1.0))
                ))
        
        return highlights
    
    def _find_peaks(self, signal: np.ndarray, threshold: float, 
                    min_distance: int = 10) -> List[int]:
        """
        Find peaks in signal above threshold with minimum distance between peaks.
        """
        peaks = []
        
        for i in range(1, len(signal) - 1):
            if signal[i] > threshold:
                # Check if it's a local maximum
                if signal[i] > signal[i-1] and signal[i] >= signal[i+1]:
                    # Check minimum distance from last peak
                    if not peaks or (i - peaks[-1]) >= min_distance:
                        peaks.append(i)
        
        return peaks
    
    def _find_regions(self, mask: np.ndarray, min_duration: float, 
                      sr: int, hop_length: int = 512) -> List[Tuple[float, float]]:
        """
        Find continuous regions where mask is True.
        """
        regions = []
        
        in_region = False
        region_start = 0
        
        for i, val in enumerate(mask):
            if val and not in_region:
                in_region = True
                region_start = i
            elif not val and in_region:
                in_region = False
                start_time = region_start * hop_length / sr
                end_time = i * hop_length / sr
                if end_time - start_time >= min_duration:
                    regions.append((start_time, end_time))
        
        # Handle region that extends to end
        if in_region:
            start_time = region_start * hop_length / sr
            end_time = len(mask) * hop_length / sr
            if end_time - start_time >= min_duration:
                regions.append((start_time, end_time))
        
        return regions
    
    def _merge_overlapping(self, highlights: List[AudioHighlight], 
                           tolerance: float = 1.0) -> List[AudioHighlight]:
        """
        Merge highlights that are within tolerance seconds of each other.
        Keep the one with highest confidence.
        """
        if not highlights:
            return highlights
        
        # Sort by timestamp
        sorted_highlights = sorted(highlights, key=lambda h: h.timestamp)
        
        merged = [sorted_highlights[0]]
        
        for h in sorted_highlights[1:]:
            last = merged[-1]
            # Check if within tolerance
            if h.timestamp - last.timestamp < tolerance:
                # Keep the one with higher confidence
                if h.confidence > last.confidence:
                    merged[-1] = h
            else:
                merged.append(h)
        
        return merged
