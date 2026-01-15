# 🎮 Game Highlight Detector

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Required-red.svg)](https://ffmpeg.org)

**Zero-cost automatic highlight detection** for gaming videos. Detects kills, clutches, and hype moments using audio analysis, OCR, and visual processing.

Originally built for **Minecraft PVP**, but adaptable to other games like Valorant, CS2, Apex Legends, and more.

---

## ✨ Features

| Detection Method       | What It Finds                                            |
| ---------------------- | -------------------------------------------------------- |
| 🎵 **Audio Analysis**   | Kill sounds, combat intensity, volume spikes (reactions) |
| 📝 **OCR Detection**    | Death messages, kill feed text                           |
| ❤️ **Visual Detection** | Low health moments, clutch situations                    |
| ✂️ **Auto Clipper**     | Export individual clips or merged highlight reel         |

---

## 📦 Installation

### Prerequisites

| Tool              | Required  | Installation                                                                                         |
| ----------------- | --------- | ---------------------------------------------------------------------------------------------------- |
| **Python**        | 3.9+      | [python.org](https://python.org)                                                                     |
| **FFmpeg**        | ✅ Yes     | [ffmpeg.org/download](https://ffmpeg.org/download.html)                                              |
| **Tesseract OCR** | Optional* | [Windows](https://github.com/UB-Mannheim/tesseract/wiki) / [Linux](https://tesseract-ocr.github.io/) |

> *Only needed if using OCR-based detection

### Setup

```bash
# Clone or download
git clone https://github.com/yourusername/mc-highlight-detector.git
cd mc-highlight-detector

# Install Python dependencies
pip install -r requirements.txt

# Verify FFmpeg is installed
ffmpeg -version
```

---

## 🚀 Quick Start

### Basic Usage

```bash
python main.py video.mp4 --output ./clips
```

### With Player Name (for kill filtering)

```bash
python main.py video.mp4 --player YourIGN --output ./clips
```

### Timestamps Only (no video export)

```bash
python main.py video.mp4 --timestamps-only
```

### Create Merged Highlight Reel

```bash
python main.py video.mp4 --output ./clips --merge
```

---

## ⚙️ Configuration

Edit `config.yaml` to customize detection:

```yaml
# Your in-game name (filters kills by you)
player_name: "YourUsername"

detection:
  audio:
    kill_sound_threshold: 0.7      # Sensitivity (0.0 - 1.0)
    combat_intensity_window: 3.0   # Seconds to detect sustained combat
    
  ocr:
    # Chat region [x1, y1, x2, y2] - adjust for your resolution
    chat_region: [10, 400, 500, 700]    # 1080p default
    kill_keywords:
      - "was slain by"
      - "was killed by"
      
  visual:
    health_region: [320, 1010, 560, 1040]  # Health bar position
    low_health_threshold: 4                 # Hearts (triggers clutch detection)

output:
  clip_padding_before: 4.0   # Seconds before highlight
  clip_padding_after: 2.0    # Seconds after highlight
  min_clip_gap: 5.0          # Merge clips closer than this
```

### Resolution Presets

<details>
<summary>1920x1080 (1080p)</summary>

```yaml
chat_region: [10, 400, 500, 700]
health_region: [320, 1010, 560, 1040]
```
</details>

<details>
<summary>2560x1440 (1440p)</summary>

```yaml
chat_region: [15, 550, 650, 950]
health_region: [430, 1350, 750, 1390]
```
</details>

<details>
<summary>3840x2160 (4K)</summary>

```yaml
chat_region: [20, 800, 1000, 1400]
health_region: [640, 2020, 1120, 2080]
```
</details>

---

## 🎯 Game Presets

### Minecraft (Default)
Works out of the box with default config.

### Valorant / CS2
```yaml
detection:
  ocr:
    chat_region: [50, 50, 500, 400]  # Killfeed top-left
    kill_keywords:
      - "killed"
      - "headshot"
      - "eliminated"
```

### Apex Legends
```yaml
detection:
  audio:
    kill_sound_freq_low: 500
    kill_sound_freq_high: 1500
  ocr:
    kill_keywords:
      - "eliminated"
      - "knocked"
```

---

## 📁 Output

| Output                          | Description                              |
| ------------------------------- | ---------------------------------------- |
| `clips/highlight_001_00-45.mp4` | Individual clip at timestamp 0:45        |
| `clips/highlight_merged.mp4`    | All highlights combined (with `--merge`) |
| `highlights.json`               | Timestamps and detection metadata        |

### Example `highlights.json`

```json
{
  "clips": [
    {
      "start_time": 45.2,
      "end_time": 52.5,
      "highlights": [
        {
          "timestamp": 47.3,
          "type": "kill_sound",
          "confidence": 0.85,
          "source": "audio"
        }
      ]
    }
  ],
  "total_clips": 5,
  "total_highlight_seconds": 35.8
}
```

---

## 🔧 CLI Options

```
usage: main.py [-h] [--output OUTPUT] [--timestamps TIMESTAMPS]
               [--config CONFIG] [--player PLAYER]
               [--no-audio] [--no-ocr] [--no-visual]
               [--timestamps-only] [--merge] [--prefix PREFIX]
               video

positional arguments:
  video                 Path to input video file

optional arguments:
  -h, --help            Show help message
  --output, -o          Output directory for clips (default: ./clips)
  --timestamps, -t      Output path for JSON (default: highlights.json)
  --config, -c          Config file path (default: config.yaml)
  --player, -p          Your in-game name for kill filtering

detection toggles:
  --no-audio            Disable audio-based detection
  --no-ocr              Disable OCR-based detection
  --no-visual           Disable visual-based detection

output options:
  --timestamps-only     Only save timestamps, don't export clips
  --merge               Create merged video of all highlights
  --prefix              Filename prefix (default: highlight)
```

---

## 🧪 Performance

| Video Size | Duration   | Processing Time* |
| ---------- | ---------- | ---------------- |
| 500 MB     | 5 min      | ~1-2 min         |
| 2 GB       | 15 min     | ~4-6 min         |
| 4.5 GB     | 7 min (4K) | ~3-5 min         |

*Depends on enabled detectors and hardware

---

## 📄 License

MIT License - feel free to use and modify!

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch
3. Submit a PR

---

<p align="center">
  Made with ❤️ for gamers who want to share their best moments
</p>
