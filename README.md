# railroadtrespassing

Video-based railroad crossing light state extraction.

## What this does
- Accepts a video from a fixed railroad intersection camera.
- Uses two bounding boxes (left and right signal lights).
- Labels each frame as one of:
  - `off`
  - `ambig`
  - `left_on`
  - `right_on`
- Outputs per-frame labels and merged time intervals for light-on/off periods.

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install opencv-python numpy
```

## Usage
### 1) First run (interactive ROI selection)
```bash
python railroad_trespass_analyzer.py path/to/video.mp4 --roi-json rois.json --output-dir outputs
```
This opens a frame so you can select:
1. left signal light ROI
2. right signal light ROI

### 2) Reuse saved ROIs
```bash
python railroad_trespass_analyzer.py path/to/video.mp4 --roi-json rois.json --output-dir outputs
```

## Outputs
- `outputs/rois.json`: bounding boxes used.
- `outputs/frame_states.csv`: frame-by-frame state and confidence scores.
- `outputs/intervals.json`: merged contiguous intervals with:
  - `state`
  - `start_s`
  - `end_s`
  - `duration_s`
  - `light_on` (boolean)

## Robustness against weather/time-of-day issues
The scoring logic uses:
- Red-hue detection in HSV color space.
- Saturation weighting to reduce white glare and headlight artifacts.
- Adaptive brightness normalization per ROI (95th percentile) to handle day/night and cloudy/sunny shifts.
- An `ambig` class for uncertain frames (both lights appearing active or near-threshold disagreement).

Tune with:
- `--on-threshold`
- `--ambig-margin`
