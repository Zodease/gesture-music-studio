# Gesture Music Studio

Real-time computer-vision music studio built with **Python**, **OpenCV**, **MediaPipe**, **NumPy**, and **SoundDevice**. Track hand, pose, and face landmarks via webcam to synthesize pentatonic melodies, gesture-driven semitone shifts, and chord progressions in real time.

## Features

- **Real-Time Hand, Pose & Face Tracking:** Uses MediaPipe Tasks (`HandLandmarker`, `PoseLandmarker`, `FaceLandmarker`) in video mode for low-latency visual tracking.
- **Gesture-Controlled Pitch & Intervals:** Maps hand position to a C3–E5 pentatonic scale and applies live semitone shifts based on recognized hand gestures (octave, fifth, fourth, third, and more).
- **Real-Time Audio Synthesis:** Generates polyphonic notes and chord backing tracks dynamically via `numpy` and `sounddevice`.
- **Automatic Model Fetching:** Automatically downloads missing MediaPipe landmark models on startup.

## Tech Stack

- **Language:** Python 3
- **Computer Vision:** OpenCV (`opencv-python`), MediaPipe (`mediapipe`)
- **Audio & DSP:** NumPy (`numpy`), SoundDevice (`sounddevice`)

## Getting Started

```bash
pip install -r requirements.txt
python el_muzik_studyo.py
```

> Make sure a webcam is connected and `hand_landmarker.task` is available in the parent directory (or download the MediaPipe Hand Landmarker model from Google MediaPipe).
