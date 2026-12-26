

from collections import deque
import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import threading
import time
import os
import urllib.request

# Model yollari
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
POSE_MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_lite.task")
FACE_MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")

MODEL_URLS = {
    POSE_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    FACE_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}

def ensure_model(path):
    if os.path.exists(path):
        return True
    url = MODEL_URLS.get(path)
    if not url:
        return False
    try:
        print(f"Model indiriliyor: {os.path.basename(path)} ...")
        urllib.request.urlretrieve(url, path)
        print(f"Indirildi: {os.path.basename(path)}")
        return True
    except Exception as e:
        print(f"Model indirilemedi ({os.path.basename(path)}): {e}")
        return False

# MediaPipe ayarlari
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
LIPS_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Nota skalasi (Pentatonik C3 - E5: her nota birbiriyle uyumlu, kulagi tirmalamayan sicak aralik)
SCALE_NOTES = [
    ("C3", 130.81), ("D3", 146.83), ("E3", 164.81), ("G3", 196.00), ("A3", 220.00),
    ("C4", 261.63), ("D4", 293.66), ("E4", 329.63), ("G4", 392.00), ("A4", 440.00),
    ("C5", 523.25), ("D5", 587.33), ("E5", 659.25),
]

# Hareketlere gore yarim ton (semitone) kaydirma
GESTURE_SEMITONE_SHIFT = {
    "Birlestirme": 12,     # +1 oktav (bas ve isaret parmagi birlesince)
    "Rock Isareti": 7,     # +5'li aralik
    "Orta Parmak": 5,      # +4'lu aralik
    "Baris Isareti": 4,    # +3'lu aralik
    "Uc Parmak": 2,        # +2 yarim ton
    "Serce Parmak": -7,    # -5'li aralik (kalin)
    "Telefon": -5,         # -4'lu aralik
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def freq_to_note_name(freq):
    midi = int(round(69 + 12 * np.log2(freq / 440.0)))
    name = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"

# Careless Whisper (George Michael) - Re Minor, 77 BPM (1/8 = 0.195s, 1/4 = 0.39s, 3/8 = 0.585s)
CARELESS_WHISPER = [
    # 1-2. Olcu (Dm7): E5 - D5 - A4 - F4  |  E5 - D5 - A4 - F4
    (659.25, 0.585), (587.33, 0.195), (440.00, 0.390), (349.23, 0.780),
    (659.25, 0.390), (587.33, 0.195), (440.00, 0.390), (349.23, 0.195), (None, 0.195),
    # 3-4. Olcu (Gm7): C5 - Bb4 - F4 - D4  |  C5 - Bb4 - F4 - D4
    (523.25, 0.585), (466.16, 0.195), (349.23, 0.390), (293.66, 0.780),
    (523.25, 0.390), (466.16, 0.195), (349.23, 0.390), (293.66, 0.195), (None, 0.195),
    # 5-6. Olcu (Bbmaj7): Bb4 - A4 - F4 - D4  |  C4 - D4 - F4 - G4
    (466.16, 0.585), (440.00, 0.195), (349.23, 0.390), (293.66, 0.780),
    (261.63, 0.390), (293.66, 0.390), (349.23, 0.390), (392.00, 0.195), (None, 0.195),
    # 7-8. Olcu (Am7 donus): A4 - G4 - F4 - E4  |  D4 - F4 - A4 - C5
    (440.00, 0.585), (392.00, 0.195), (349.23, 0.390), (329.63, 0.780),
    (293.66, 0.390), (349.23, 0.390), (440.00, 0.390), (523.25, 0.195), (None, 0.195),
]
CARELESS_WHISPER_CHORDS = [
    # (bas_freq, [akor notalari], sure_sn) - her akor 2 olcu (3.315s)
    (73.42, [146.83, 174.61, 220.00, 261.63], 3.315),  # Dm7
    (98.00, [196.00, 233.08, 293.66, 349.23], 3.315),  # Gm7
    (116.54, [233.08, 293.66, 349.23, 440.00], 3.315), # Bbmaj7
    (110.00, [220.00, 261.63, 329.63, 392.00], 3.315), # Am7
]

# Stay With Me / Mayonaka no Door (Miki Matsubara) - 108 BPM (1/16=0.139s, 1/8=0.278s, 1/4=0.556s)
MAYONAKA_DOOR = [
    # "Stay with me..." (C5 - D5 - E5---)
    (523.25, 0.278), (587.33, 0.278), (659.25, 0.834), (None, 0.278),
    # "Ma-yo-na-ka no do-a o ta-ta-ki"
    (523.25, 0.278), (659.25, 0.278), (659.25, 0.278), (587.33, 0.278),
    (587.33, 0.278), (587.33, 0.417),
    (783.99, 0.278), (783.99, 0.278), (698.46, 0.278), (698.46, 0.278),
    (659.25, 0.695),
    # Aradaki ikonik synth/brass cevabi (E4 - G4 - B4 - D5 - C5)
    (329.63, 0.139), (392.00, 0.139), (493.88, 0.139), (587.33, 0.139), (523.25, 0.278),
    # "Kae-ra-nai-de to nai-ta"
    (523.25, 0.278), (659.25, 0.278), (659.25, 0.278), (587.33, 0.278),
    (587.33, 0.278), (587.33, 0.417),
    (698.46, 0.278), (659.25, 0.278), (659.25, 0.278), (523.25, 0.834), (None, 0.278),
    # "A-no ki-se-tsu ga i-ma me no ma-e"
    (440.00, 0.278), (523.25, 0.278), (659.25, 0.278), (698.46, 0.278),
    (783.99, 0.417), (523.25, 0.278), (440.00, 0.278), (523.25, 0.278),
    (659.25, 0.278), (698.46, 0.695), (None, 0.278),
    # "Stay with me... Ku-chi-gu-se wo i-i-na-ga-ra"
    (523.25, 0.278), (587.33, 0.278), (659.25, 0.834), (None, 0.139),
    (523.25, 0.278), (659.25, 0.278), (587.33, 0.278), (783.99, 0.278),
    (698.46, 0.278), (659.25, 0.278), (587.33, 0.278), (523.25, 0.834), (None, 0.278),
]
MAYONAKA_DOOR_CHORDS = [
    # City Pop inen akor yuruyusu (108 BPM): Fmaj7 -> Em7 -> Dm7 -> G7 -> Cmaj7 -> Am7 -> Dm7 -> G7
    (87.31, [174.61, 220.00, 261.63, 329.63], 2.222),  # Fmaj7
    (82.41, [164.81, 196.00, 246.94, 293.66], 2.222),  # Em7
    (73.42, [146.83, 174.61, 220.00, 261.63], 2.222),  # Dm7
    (98.00, [196.00, 246.94, 293.66, 349.23], 2.222),  # G7
    (130.81, [261.63, 329.63, 392.00, 493.88], 2.222), # Cmaj7
    (110.00, [220.00, 261.63, 329.63, 392.00], 2.222), # Am7
    (73.42, [146.83, 174.61, 220.00, 261.63], 2.222),  # Dm7
    (98.00, [196.00, 246.94, 293.66, 349.23], 2.222),  # G7
]

def lm_dist(p1, p2):
    return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5

def get_hand_scale(landmarks):
    # Bilek (0) -> orta parmak kok eklemi (9): elin kameraya uzakligina gore olcek
    return max(lm_dist(landmarks[0], landmarks[9]), 1e-4)

def is_finger_open(landmarks, tip_idx, pip_idx):
    # Egik ellerde bile dogru calismasi icin bilege olan mesafeyi karsilastir
    wrist = landmarks[0]
    return lm_dist(landmarks[tip_idx], wrist) > lm_dist(landmarks[pip_idx], wrist) * 1.12

def is_korean_heart(landmarks):
    # Gercek Kore kalbi: bas (4) ve isaret (8) yukari dogru acik ve uclari yakin,
    # diger 3 parmak (12, 16, 20) kapali (yumruk ile karismamasi icin 8 ve 4 avuca gomulu olmamali)
    scale = get_hand_scale(landmarks)
    wrist = landmarks[0]
    pinch = lm_dist(landmarks[4], landmarks[8]) < scale * 0.36
    index_raised = lm_dist(landmarks[8], wrist) > lm_dist(landmarks[6], wrist) * 1.05
    thumb_raised = lm_dist(landmarks[4], wrist) > lm_dist(landmarks[5], wrist) * 1.15
    others_closed = not any(
        is_finger_open(landmarks, tip, pip)
        for tip, pip in [(12, 10), (16, 14), (20, 18)]
    )
    return pinch and index_raised and thumb_raised and others_closed

def is_heart_gesture(hand1, hand2):
    # Iki elin boyutuna gore olcekli kalp hareketi: isaret (8) ve basparmak (4) uclari yakin
    avg_scale = (get_hand_scale(hand1) + get_hand_scale(hand2)) * 0.5
    thresh = avg_scale * 0.65
    idx_dist = lm_dist(hand1[8], hand2[8])
    thm_dist = lm_dist(hand1[4], hand2[4])
    avg_idx_y = (hand1[8].y + hand2[8].y) * 0.5
    avg_thm_y = (hand1[4].y + hand2[4].y) * 0.5
    return idx_dist < thresh and thm_dist < thresh and avg_idx_y < avg_thm_y

def get_note_from_height(y_norm, prev_idx=None):
    # y_norm: 0.0 (ust/tiz) -> 1.0 (alt/pes), histerezis ile sinir titremesini onle
    clamped = max(0.05, min(0.95, y_norm))
    pos = (1.0 - (clamped - 0.05) / 0.90) * (len(SCALE_NOTES) - 1)
    if prev_idx is not None and abs(pos - prev_idx) < 0.72:
        idx = prev_idx
    else:
        idx = int(round(pos))
    idx = max(0, min(len(SCALE_NOTES) - 1, idx))
    return idx, SCALE_NOTES[idx][0], SCALE_NOTES[idx][1]

class ContinuousSynth:
    INSTRUMENTS = {
        "1": "Yan Flut",
        "2": "Piyano",
        "3": "Retro Synth",
        "5": "Akustik Gitar",
    }

    def __init__(self, sample_rate=44100, device=3):
        self.sample_rate = sample_rate
        self.lock = threading.Lock()
        self.instrument = "1"
        self.latest_wave = np.zeros(120, dtype=np.float32)
        self.voices = {}  # handedness -> {"target_freq": float, "freq": float, "target_amp": float, "amp": float, "phase": float, "vib_phase": float}
        # Coklu enstruman eslik (akor pad, bas, davul/ritim) durumu
        self.backing_active = False
        self.backing_gain = 0.0
        self.backing_style = None  # "sax" veya "epiano"
        self.backing_bpm = 110.0
        self.chord_freqs = [146.83, 174.61, 220.00, 261.63]
        self.chord_phases = [0.0, 0.0, 0.0, 0.0]
        self.bass_freq = 73.42
        self.bass_phase = 0.0
        self.sample_counter = 0
        self.beat_enabled = False
        self.beat_gain = 0.0
        self.beat_sample_counter = 0
        self.rng = np.random.default_rng(42)
        # Hafif studyo yankisi (cift tapli dairesel gecikme tamponu)
        self.reverb_enabled = True
        self.reverb_len = int(sample_rate * 0.45)
        self.reverb_buf = np.zeros(self.reverb_len, dtype=np.float32)
        self.reverb_pos = 0
        self.stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=1024,
            latency="high",
            device=device,
            callback=self._callback,
        )

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()

    def set_instrument(self, key):
        if key in self.INSTRUMENTS:
            with self.lock:
                self.instrument = key

    def toggle_reverb(self):
        with self.lock:
            self.reverb_enabled = not self.reverb_enabled

    def toggle_beat(self):
        with self.lock:
            self.beat_enabled = not self.beat_enabled

    def set_backing(self, active, style=None, bpm=110.0, bass_freq=None, chord_freqs=None):
        with self.lock:
            self.backing_active = active
            if active:
                self.backing_style = style
                self.backing_bpm = bpm
                if bass_freq is not None:
                    self.bass_freq = bass_freq
                if chord_freqs is not None:
                    self.chord_freqs = list(chord_freqs)

    def update_hands(self, active_freqs):
        # active_freqs: dict[str, float | None] (None = sustur)
        with self.lock:
            for hand, freq in active_freqs.items():
                if hand not in self.voices:
                    self.voices[hand] = {
                        "target_freq": freq or 440.0,
                        "freq": freq or 440.0,
                        "target_amp": 0.16 if freq else 0.0,
                        "amp": 0.0,
                        "phase": 0.0,
                        "phase2": 0.0,
                        "vib_phase": 0.0,
                        "age": 0.0,
                        "breath_state": 0.0,
                        "last_sample": 0.0,
                        "declick": False,
                    }
                else:
                    if freq is not None:
                        note_changed = abs(self.voices[hand]["target_freq"] - freq) > 1.0
                        was_silent = self.voices[hand]["amp"] < 0.015
                        is_percussive = (
                            self.instrument in ("2", "5")
                            or (hand == "Melody" and self.backing_active and self.backing_style == "epiano")
                        )
                        if was_silent or (note_changed and is_percussive):
                            self.voices[hand]["age"] = 0.0
                            if not was_silent:
                                self.voices[hand]["declick"] = True
                        self.voices[hand]["target_freq"] = freq
                        self.voices[hand]["target_amp"] = 0.16
                    else:
                        self.voices[hand]["target_amp"] = 0.0

            for hand in list(self.voices.keys()):
                if hand not in active_freqs:
                    self.voices[hand]["target_amp"] = 0.0

    def _callback(self, outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        with self.lock:
            to_remove = []
            for hand, v in self.voices.items():
                # Melodi sesi icin keskin ve net nota gecisi, el sesi icin yumusak gecis
                freq_smooth = 0.90 if hand == "Melody" else 0.20
                prev_freq = v["freq"]
                prev_amp = v["amp"]
                v["freq"] += (v["target_freq"] - v["freq"]) * freq_smooth
                v["amp"] += (v["target_amp"] - v["amp"]) * 0.25

                if v["amp"] < 0.0005 and v["target_amp"] == 0.0:
                    to_remove.append(hand)
                    continue

                t_arr = v["age"] + np.arange(frames, dtype=np.float64) / self.sample_rate
                v["age"] += frames / self.sample_rate
                freq_arr = np.linspace(prev_freq, v["freq"], frames, dtype=np.float64)
                amp_arr = np.linspace(prev_amp, v["amp"], frames, dtype=np.float64)

                if hand == "Melody" and self.backing_active and self.backing_style == "sax":
                    # Gercekci Saksafon (Careless Whisper): gecikmeli vibrato, nefes atagi, sicak kamis harmonikleri
                    vib_depth = 0.0045 * np.clip((t_arr - 0.16) / 0.25, 0.0, 1.0)
                    vib_inc = 2.0 * np.pi * 5.2 / self.sample_rate
                    vib_phases = v["vib_phase"] + vib_inc * np.arange(frames, dtype=np.float64)
                    v["vib_phase"] = float((vib_phases[-1] + vib_inc) % (2.0 * np.pi))
                    inst_freq = freq_arr * (1.0 + vib_depth * np.sin(vib_phases))
                    phases = v["phase"] + np.cumsum(2.0 * np.pi * inst_freq / self.sample_rate)
                    attack = 1.0 - np.exp(-t_arr * 28.0)
                    bright = 0.75 + 0.25 * np.exp(-t_arr * 3.5)
                    raw_n = self.rng.uniform(-1.0, 1.0, frames)
                    breath = 0.025 * np.exp(-t_arr * 12.0) * (raw_n - np.roll(raw_n, 1))
                    wave = attack * (
                        0.72 * np.sin(phases)
                        + 0.38 * bright * np.sin(2.0 * phases)
                        + 0.20 * bright * np.sin(3.0 * phases)
                        + 0.08 * bright * np.sin(4.0 * phases)
                        + 0.03 * np.sin(5.0 * phases)
                    ) + breath
                elif hand == "Melody" and self.backing_active and self.backing_style == "epiano":
                    # Gercekci 80s Rhodes / DX7 Elektro Piyano (Stay With Me): parlak tiz atak + yumusak tremolo govde
                    phases = v["phase"] + np.cumsum(2.0 * np.pi * freq_arr / self.sample_rate)
                    attack = 1.0 - np.exp(-t_arr * 180.0)
                    body_env = np.exp(-t_arr * 1.8)
                    tine_env = np.exp(-t_arr * 13.0)
                    trem = 0.90 + 0.10 * np.sin(2.0 * np.pi * 4.2 * t_arr)
                    fm_mod = 0.65 * tine_env * np.sin(4.0 * phases)
                    wave = attack * trem * (
                        0.82 * body_env * np.sin(phases + fm_mod)
                        + 0.22 * np.exp(-t_arr * 3.2) * np.sin(2.0 * phases)
                    )
                elif self.instrument == "1":
                    # Gercekci Yan Flut: yumusak nefes atagi, hafif hava sesi ve gecikmeli dogal vibrato
                    vib_depth = 0.0024 * np.clip((t_arr - 0.20) / 0.30, 0.0, 1.0)
                    vib_inc = 2.0 * np.pi * 4.8 / self.sample_rate
                    vib_phases = v["vib_phase"] + vib_inc * np.arange(frames, dtype=np.float64)
                    v["vib_phase"] = float((vib_phases[-1] + vib_inc) % (2.0 * np.pi))
                    vib_sin = np.sin(vib_phases)
                    inst_freq = freq_arr * (1.0 + vib_depth * vib_sin)
                    phases = v["phase"] + np.cumsum(2.0 * np.pi * inst_freq / self.sample_rate)
                    attack = 1.0 - np.exp(-t_arr * 18.0)
                    breath_trem = 1.0 + 0.035 * np.clip((t_arr - 0.20) / 0.30, 0.0, 1.0) * vib_sin
                    # Yumusak ufleme hava sesi (atakta biraz daha belirgin, devaminda cok hafif)
                    raw_n = self.rng.uniform(-1.0, 1.0, frames)
                    air = np.convolve(raw_n, np.array([0.25, 0.5, 0.25]), mode="same")
                    air_env = 0.012 + 0.040 * np.exp(-t_arr * 16.0)
                    wave = attack * breath_trem * (
                        0.88 * np.sin(phases)
                        + 0.22 * np.sin(2.0 * phases)
                        + 0.045 * np.sin(3.0 * phases)
                        + 0.012 * np.sin(4.0 * phases)
                    ) + air_env * air
                elif self.instrument == "2":
                    # Gercekci Akustik Piyano: cift akortlu tel (unison detune) + harmonik basina dogal sonumlenme
                    phases = v["phase"] + np.cumsum(2.0 * np.pi * freq_arr / self.sample_rate)
                    phases2 = v["phase2"] + np.cumsum(2.0 * np.pi * (freq_arr * 1.0012) / self.sample_rate)
                    v["phase2"] = float(phases2[-1] % (2.0 * np.pi))
                    attack = 1.0 - np.exp(-t_arr * 240.0)
                    h1 = 0.65 * np.exp(-t_arr * 1.35) * (0.55 * np.sin(phases) + 0.45 * np.sin(phases2))
                    h2 = 0.32 * np.exp(-t_arr * 2.50) * (0.55 * np.sin(2.0 * phases) + 0.45 * np.sin(2.0 * phases2))
                    h3 = 0.16 * np.exp(-t_arr * 4.40) * np.sin(3.0 * phases)
                    h4 = 0.08 * np.exp(-t_arr * 7.50) * np.sin(4.0 * phases)
                    h5 = 0.04 * np.exp(-t_arr * 13.0) * np.sin(5.0 * phases)
                    wave = 1.35 * attack * (h1 + h2 + h3 + h4 + h5)
                elif self.instrument == "5":
                    # Gercekci Akustik Gitar: pena vurusu + sicak ahsap govde + hizli sonen tiz teller
                    phases = v["phase"] + np.cumsum(2.0 * np.pi * freq_arr / self.sample_rate)
                    phases2 = v["phase2"] + np.cumsum(2.0 * np.pi * (freq_arr * 1.0018) / self.sample_rate)
                    v["phase2"] = float(phases2[-1] % (2.0 * np.pi))
                    attack = 1.0 - np.exp(-t_arr * 320.0)
                    raw_n = self.rng.uniform(-1.0, 1.0, frames)
                    pick = 0.14 * np.exp(-t_arr * 140.0) * (raw_n - np.roll(raw_n, 1))
                    g1 = 0.58 * np.exp(-t_arr * 1.85) * (0.6 * np.sin(phases) + 0.4 * np.sin(phases2))
                    g2 = 0.36 * np.exp(-t_arr * 3.10) * np.sin(2.0 * phases)
                    g3 = 0.22 * np.exp(-t_arr * 5.00) * np.sin(3.0 * phases)
                    g4 = 0.12 * np.exp(-t_arr * 8.20) * np.sin(4.0 * phases)
                    g5 = 0.06 * np.exp(-t_arr * 13.5) * np.sin(5.0 * phases)
                    g6 = 0.03 * np.exp(-t_arr * 20.0) * np.sin(6.0 * phases)
                    wave = 1.40 * attack * (g1 + g2 + g3 + g4 + g5 + g6) + pick
                else:
                    # Sicak Analog Synth: hafif akort farkli cift osilator (Juno/Prophet tarzi chorus)
                    phases = v["phase"] + np.cumsum(2.0 * np.pi * freq_arr / self.sample_rate)
                    phases2 = v["phase2"] + np.cumsum(2.0 * np.pi * (freq_arr * 1.0045) / self.sample_rate)
                    v["phase2"] = float(phases2[-1] % (2.0 * np.pi))
                    attack = 1.0 - np.exp(-t_arr * 35.0)
                    osc1 = (2.0 / np.pi) * np.arcsin(np.sin(phases))
                    osc2 = (2.0 / np.pi) * np.arcsin(np.sin(phases2))
                    wave = attack * (0.48 * osc1 + 0.42 * osc2 + 0.16 * np.sin(2.0 * phases))

                v["phase"] = float(phases[-1] % (2.0 * np.pi))
                voice_out = amp_arr * wave
                if v.get("declick"):
                    # 6ms yumusak gecis (pıt/citirti patlamasini onler)
                    fade_n = min(frames, 256)
                    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float64)
                    voice_out[:fade_n] = v["last_sample"] * (1.0 - ramp) + voice_out[:fade_n] * ramp
                    v["declick"] = False
                v["last_sample"] = float(voice_out[-1])
                out += voice_out.astype(np.float32)

            for hand in to_remove:
                del self.voices[hand]

            # Eslik enstrumanlari: akor pad + bas gitar + yumusak 80s davul ritmi
            prev_bg = self.backing_gain
            target_bg = 1.0 if self.backing_active else 0.0
            self.backing_gain += (target_bg - self.backing_gain) * 0.12
            bg_arr = np.linspace(prev_bg, self.backing_gain, frames, dtype=np.float64)

            if self.backing_gain > 0.001 or prev_bg > 0.001:
                idx_arr = np.arange(frames, dtype=np.float64)
                abs_samples = self.sample_counter + idx_arr
                self.sample_counter += frames

                # 1) Yumusak Elektro Piyano / Pad Akorlari
                chord_mix = np.zeros(frames, dtype=np.float64)
                for ci, c_freq in enumerate(self.chord_freqs[:4]):
                    c_inc = 2.0 * np.pi * c_freq / self.sample_rate
                    c_ph = self.chord_phases[ci] + c_inc * idx_arr
                    self.chord_phases[ci] = float((c_ph[-1] + c_inc) % (2.0 * np.pi))
                    chord_mix += np.sin(c_ph) + 0.16 * np.sin(2.0 * c_ph)
                chord_mix *= 0.042

                # 2) Sarkiya ozel Bas Gitar (City Pop: oktavli disco-funk bas / Ballad: root-besli groove)
                samples_per_beat = self.sample_rate * 60.0 / self.backing_bpm
                beat_frac = (abs_samples % samples_per_beat) / samples_per_beat
                beat_num = (abs_samples // samples_per_beat).astype(np.int64) % 4
                eighth_num = (abs_samples // (samples_per_beat * 0.5)).astype(np.int64) % 8
                eighth_frac = (abs_samples % (samples_per_beat * 0.5)) / (samples_per_beat * 0.5)

                if self.backing_style == "epiano":
                    # City Pop oktavli funk bas (kok - oktav - kok - besli)
                    bass_mult = np.where((eighth_num % 2) == 1, 2.0, np.where(eighth_num == 6, 1.5, 1.0))
                    bass_env = 0.45 + 0.55 * np.exp(-eighth_frac * 5.5)
                else:
                    # Careless Whisper 80s ballad bas (kok - kok - besli - oktav)
                    bass_mult = np.where(eighth_num == 5, 1.5, np.where(eighth_num == 7, 2.0, 1.0))
                    bass_env = 0.55 + 0.45 * np.exp(-beat_frac * 4.5)

                b_incs = 2.0 * np.pi * (self.bass_freq * bass_mult) / self.sample_rate
                b_ph = self.bass_phase + np.cumsum(b_incs)
                self.bass_phase = float(b_ph[-1] % (2.0 * np.pi))
                bass_mix = 0.14 * bass_env * (np.sin(b_ph) + 0.28 * np.sin(2.0 * b_ph) + 0.08 * np.sin(3.0 * b_ph))

                # 3) Sarkiya ozel 80s Davul Ritmi
                t_beat = beat_frac * (60.0 / self.backing_bpm)
                t_eighth = eighth_frac * (30.0 / self.backing_bpm)
                noise = self.rng.uniform(-1.0, 1.0, frames)

                if self.backing_style == "epiano":
                    # City Pop / Disco-Funk: 4-on-the-floor kick + 2-4 snare + canli 16'lik hi-hat
                    kick_env = np.exp(-t_beat * 26.0)
                    kick_wave = 0.17 * kick_env * np.sin(2.0 * np.pi * (50.0 + 80.0 * np.exp(-t_beat * 36.0)) * t_beat)
                    snare_mask = (beat_num == 1) | (beat_num == 3)
                    snare_env = np.where(snare_mask, np.exp(-t_beat * 35.0), 0.0)
                    snare_wave = 0.055 * snare_env * (noise + 0.45 * np.sin(2.0 * np.pi * 195.0 * t_beat))
                    sixteenth_frac = (abs_samples % (samples_per_beat * 0.25)) / (samples_per_beat * 0.25)
                    t_16 = sixteenth_frac * (15.0 / self.backing_bpm)
                    hat_decay = np.where((eighth_num % 2) == 1, 35.0, 80.0)
                    hat_wave = 0.020 * np.exp(-t_16 * hat_decay) * noise
                else:
                    # Careless Whisper: derin ballad kick (1 ve 2.5) + yumusak rimshot/snare (2 ve 4) + 8'lik hi-hat
                    kick_mask = (eighth_num == 0) | (eighth_num == 3) | (eighth_num == 4)
                    kick_env = np.where(kick_mask, np.exp(-t_eighth * 24.0), 0.0)
                    kick_wave = 0.16 * kick_env * np.sin(2.0 * np.pi * (46.0 + 70.0 * np.exp(-t_eighth * 34.0)) * t_eighth)
                    snare_mask = (beat_num == 1) | (beat_num == 3)
                    snare_env = np.where(snare_mask, np.exp(-t_beat * 42.0), 0.0)
                    snare_wave = 0.045 * snare_env * (0.7 * noise + 0.6 * np.sin(2.0 * np.pi * 220.0 * t_beat))
                    hat_wave = 0.015 * np.exp(-t_eighth * 75.0) * noise

                out += (bg_arr * (chord_mix + bass_mix + kick_wave + snare_wave + hat_wave)).astype(np.float32)

            # Bagimsiz Ritim Makinesi (B tusu - Lo-Fi / City Pop 100 BPM davul ritmi)
            prev_bt = self.beat_gain
            target_bt = 1.0 if (self.beat_enabled and not self.backing_active) else 0.0
            self.beat_gain += (target_bt - self.beat_gain) * 0.12
            bt_arr = np.linspace(prev_bt, self.beat_gain, frames, dtype=np.float64)
            if self.beat_gain > 0.001 or prev_bt > 0.001:
                b_idx = np.arange(frames, dtype=np.float64)
                b_abs = self.beat_sample_counter + b_idx
                self.beat_sample_counter += frames
                spb = self.sample_rate * 60.0 / 100.0
                bf = (b_abs % spb) / spb
                bn = (b_abs // spb).astype(np.int64) % 4
                ef = (b_abs % (spb * 0.5)) / (spb * 0.5)
                en = (b_abs // (spb * 0.5)).astype(np.int64) % 8
                tb = bf * 0.60
                te = ef * 0.30
                b_noise = self.rng.uniform(-1.0, 1.0, frames)
                k_mask = (en == 0) | (en == 3) | (en == 4)
                k_wave = 0.17 * np.where(k_mask, np.exp(-te * 25.0), 0.0) * np.sin(2.0 * np.pi * (48.0 + 75.0 * np.exp(-te * 35.0)) * te)
                s_mask = (bn == 1) | (bn == 3)
                s_wave = 0.05 * np.where(s_mask, np.exp(-tb * 36.0), 0.0) * (b_noise + 0.45 * np.sin(2.0 * np.pi * 190.0 * tb))
                h_wave = 0.016 * np.exp(-te * 70.0) * b_noise
                out += (bt_arr * (k_wave + s_wave + h_wave)).astype(np.float32)

            # Hafif studyo yankisi (Reverb / Echo: 110ms + 230ms)
            if self.reverb_enabled:
                pos = self.reverb_pos
                buf_len = self.reverb_len
                idxs = (pos + np.arange(frames)) % buf_len
                tap1 = (idxs - int(self.sample_rate * 0.11)) % buf_len
                tap2 = (idxs - int(self.sample_rate * 0.23)) % buf_len
                wet = 0.22 * self.reverb_buf[tap1] + 0.12 * self.reverb_buf[tap2]
                self.reverb_buf[idxs] = out + 0.30 * wet
                self.reverb_pos = int((pos + frames) % buf_len)
                out = out + wet

        clipped = np.clip(out, -0.8, 0.8)
        outdata[:, 0] = clipped
        step = max(1, len(clipped) // 120)
        self.latest_wave = clipped[::step][:120].copy()
def recognize_gesture(landmarks):
    scale = get_hand_scale(landmarks)

    # Bas ve isaret parmagi birlesmesi (el boyutuna gore olcekli)
    if lm_dist(landmarks[4], landmarks[8]) < scale * 0.35:
        return "Birlestirme"

    # Basparmak: serce parmak kokune (17) olan mesafe (egime ve sol/sag ele bagimsiz)
    thumb_open = lm_dist(landmarks[4], landmarks[17]) > scale * 0.92

    # Dort parmagin acikligini bilege gore kontrol et (egik elde de kararli)
    fingers = [
        is_finger_open(landmarks, tip, pip)
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]
    ]

    count = sum(fingers)

    if thumb_open and count == 0:
        return "Bas Parmak"
    if thumb_open and fingers == [False, False, False, True]:
        return "Telefon"
    if count == 0:
        return "Yumruk"
    if count == 4:
        return "Acik El"
    if fingers == [True, False, False, True]:
        return "Rock Isareti"
    if fingers == [False, True, False, False]:
        return "Orta Parmak"
    if fingers == [False, False, False, True]:
        return "Serce Parmak"
    if fingers == [True, True, False, False]:
        return "Baris Isareti"
    if fingers == [True, False, False, False]:
        return "Isaret Parmagi"
    if fingers == [True, True, True, False]:
        return "Uc Parmak"

    return "Bilinmeyen"

COLOR_RANGES = [
    ("MAVI", np.array([90, 100, 50]), np.array([130, 255, 255]), (255, 0, 0)),
    ("YESIL", np.array([35, 80, 50]), np.array([85, 255, 255]), (0, 255, 0)),
    ("KIRMIZI", np.array([0, 100, 50]), np.array([10, 255, 255]), (0, 0, 255)),
]
RED_UPPER_LOW = np.array([170, 100, 50])
RED_UPPER_HIGH = np.array([180, 255, 255])

def detect_colors(frame, small_hsv, scale_x=2.0, scale_y=2.0):
    min_area = 500.0 / (scale_x * scale_y)

    for name, lower, upper, color in COLOR_RANGES:
        mask = cv2.inRange(small_hsv, lower, upper)

        if name == "KIRMIZI":
            mask2 = cv2.inRange(small_hsv, RED_UPPER_LOW, RED_UPPER_HIGH)
            mask = cv2.bitwise_or(mask, mask2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            x, y = int(x * scale_x), int(y * scale_y)
            w, h = int(w * scale_x), int(h * scale_y)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame, name, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

# Sanal Piyano tuslari (C4 - E5: 10 beyaz + 7 siyah tus) ve 4 dokunmatik akor pedi
PIANO_WHITE_KEYS = [
    ("C4", 261.63), ("D4", 293.66), ("E4", 329.63), ("F4", 349.23),
    ("G4", 392.00), ("A4", 440.00), ("B4", 493.88),
    ("C5", 523.25), ("D5", 587.33), ("E5", 659.25),
]
# (isim, frekans, hangi beyaz tusun sag kenarinda durdugu)
PIANO_BLACK_KEYS = [
    ("C#4", 277.18, 0), ("D#4", 311.13, 1),
    ("F#4", 369.99, 3), ("G#4", 415.30, 4), ("A#4", 466.16, 5),
    ("C#5", 554.37, 7), ("D#5", 622.25, 8),
]
CHORD_PADS = [
    ("Cmaj7",  [261.63, 329.63, 392.00]),
    ("Dm7",    [293.66, 349.23, 440.00]),
    ("Em7",    [164.81, 196.00, 246.94]),
    ("Fmaj7",  [174.61, 220.00, 261.63]),
    ("G7",     [196.00, 246.94, 293.66]),
    ("Am7",    [220.00, 261.63, 329.63]),
    ("Bbmaj7", [233.08, 293.66, 349.23]),
    ("C7",     [261.63, 329.63, 466.16]),
]

def shift_note_label(label, oct_shift):
    if oct_shift == 0:
        return label
    return f"{label[:-1]}{int(label[-1]) + oct_shift}"

def process_virtual_piano(frame, hand_landmarks_list, fw, fh, piano_octave=0):
    active_freqs = {}
    pressed_names = []
    oct_mult = 2.0 ** piano_octave

    # Parmak uclari (iki elin isaret=8 ve orta=12 parmaklari ile polifonik calim)
    fingertips = []
    if hand_landmarks_list:
        for hand in hand_landmarks_list:
            for tip_idx in (8, 12):
                fingertips.append((int(hand[tip_idx].x * fw), int(hand[tip_idx].y * fh)))

    # 1) 8 Akor pedi (alt kisim, HUD cubugunun hemen ustu)
    pad_y1, pad_y2 = fh - 122, fh - 60
    pad_margin = 40
    pad_gap = 10
    n_pads = len(CHORD_PADS)
    pad_w = (fw - 2 * pad_margin - (n_pads - 1) * pad_gap) // n_pads

    # 2) Piyano klavyesi (ust bolge)
    kb_x1, kb_x2 = int(fw * 0.08), int(fw * 0.92)
    kb_y1, kb_y2 = 62, 252
    w_count = len(PIANO_WHITE_KEYS)
    key_w = (kb_x2 - kb_x1) / w_count
    bk_w = int(key_w * 0.60)
    bk_h = int((kb_y2 - kb_y1) * 0.60)

    black_rects = []
    for name, freq, w_idx in PIANO_BLACK_KEYS:
        bx = int(kb_x1 + (w_idx + 1) * key_w - bk_w / 2)
        lbl = shift_note_label(name, piano_octave)
        black_rects.append((lbl, freq * oct_mult, bx, kb_y1, bx + bk_w, kb_y1 + bk_h))

    white_rects = []
    for idx, (name, freq) in enumerate(PIANO_WHITE_KEYS):
        wx1 = int(kb_x1 + idx * key_w)
        wx2 = int(kb_x1 + (idx + 1) * key_w)
        lbl = shift_note_label(name, piano_octave)
        white_rects.append((lbl, freq * oct_mult, wx1, kb_y1, wx2, kb_y2))

    # Hangi tuslar / pedler basili tespit et (once akor pedleri, sonra siyah, sonra beyaz tuslar)
    active_blacks = set()
    active_whites = set()
    active_pads = set()

    for fx, fy in fingertips:
        hit = False
        for p_idx, (p_name, p_freqs) in enumerate(CHORD_PADS):
            px1 = pad_margin + p_idx * (pad_w + pad_gap)
            px2 = px1 + pad_w
            if px1 <= fx <= px2 and pad_y1 <= fy <= pad_y2:
                active_pads.add(p_idx)
                for j, f in enumerate(p_freqs):
                    active_freqs[f"Pad_{p_idx}_{j}"] = f
                if p_name not in pressed_names:
                    pressed_names.append(p_name)
                hit = True
                break
        if hit:
            continue

        for name, freq, bx1, by1, bx2, by2 in black_rects:
            if bx1 <= fx <= bx2 and by1 <= fy <= by2:
                active_blacks.add(name)
                active_freqs[f"Key_{name}"] = freq
                if name not in pressed_names:
                    pressed_names.append(name)
                hit = True
                break
        if hit:
            continue

        for name, freq, wx1, wy1, wx2, wy2 in white_rects:
            if wx1 <= fx <= wx2 and wy1 <= fy <= wy2:
                active_whites.add(name)
                active_freqs[f"Key_{name}"] = freq
                if name not in pressed_names:
                    pressed_names.append(name)
                break

    # Yari saydam klavye + 8 alt akor pedi cizimi
    overlay = frame.copy()
    soft_red = (110, 110, 230)
    bright_coral = (145, 145, 255)

    for p_idx, (p_name, _) in enumerate(CHORD_PADS):
        px1 = pad_margin + p_idx * (pad_w + pad_gap)
        px2 = px1 + pad_w
        fill = bright_coral if p_idx in active_pads else (45, 40, 75)
        cv2.rectangle(overlay, (px1, pad_y1), (px2, pad_y2), fill, -1)
        cv2.rectangle(overlay, (px1, pad_y1), (px2, pad_y2), soft_red, 2)
        cv2.putText(overlay, p_name, (px1 + 14, pad_y1 + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 240, 255), 2, cv2.LINE_AA)

    for name, _, wx1, wy1, wx2, wy2 in white_rects:
        fill = bright_coral if name in active_whites else (235, 230, 240)
        cv2.rectangle(overlay, (wx1 + 2, wy1), (wx2 - 2, wy2), fill, -1)
        cv2.rectangle(overlay, (wx1 + 2, wy1), (wx2 - 2, wy2), soft_red, 2)
        txt_col = (255, 255, 255) if name in active_whites else (60, 50, 90)
        cv2.putText(overlay, name, (wx1 + 22, wy2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt_col, 2, cv2.LINE_AA)

    for name, _, bx1, by1, bx2, by2 in black_rects:
        fill = (120, 100, 240) if name in active_blacks else (35, 30, 50)
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), fill, -1)
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), soft_red, 1)
        cv2.putText(overlay, name, (bx1 + 6, by2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 235, 250), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

    # Dokunan parmak uclarini vurgula
    for fx, fy in fingertips:
        cv2.circle(frame, (fx, fy), 9, bright_coral, 2, cv2.LINE_AA)

    return active_freqs, pressed_names

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Kamera acilamadi!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("TeknoCeri El Muzik Studyosu baslatildi!")
    print("Cikmak icin Q tusuna bas.")

    start_time = time.monotonic()
    last_timestamp = -1
    prev_frame_t = start_time
    fps_smooth = 30.0
    color_detect_enabled = True
    pose_enabled = True
    face_enabled = True
    piano_mode = True       # 4 tusuyla Sanal Piyano <-> Hava Theremin gecisi
    piano_octave = 0        # Z / X tuslariyla piyano oktav kaydirma (-1, 0, +1)
    smooth_y = {}           # El yuksekligi EMA yumusatma
    gesture_hist = {}       # Hareket kararli kilma (son 4 kare cogunluk oylamasi)
    last_note_idx = {}      # Histerezisli nota indeksi
    last_octave_shift = 0   # Histerezisli sol el oktav durumu
    last_seen_time = {}     # Kisa kopma toleransi (grace period)
    last_active_freq = {}   # Kisa kopmada korunacak son frekans

    synth = ContinuousSynth(device=3)
    synth.start()

    pose_landmarker = None
    face_landmarker = None
    if ensure_model(POSE_MODEL_PATH):
        pose_options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        pose_landmarker = PoseLandmarker.create_from_options(pose_options)
    if ensure_model(FACE_MODEL_PATH):
        face_options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        face_landmarker = FaceLandmarker.create_from_options(face_options)

    try:
        with HandLandmarker.create_from_options(options) as landmarker:

            while True:
                ret, frame = cap.read()

                if not ret:
                    print("Goruntu alinamadi!")
                    break

                frame = cv2.flip(frame, 1)
                now_frame = time.monotonic()
                dt = max(now_frame - prev_frame_t, 1e-4)
                prev_frame_t = now_frame
                fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15

                # 4x hizlanma icin 640x360 kopya uzerinde renk ve el algilama
                fh, fw, _ = frame.shape
                small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)

                if color_detect_enabled:
                    small_hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                    detect_colors(frame, small_hsv, fw / 640.0, fh / 360.0)

                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )
                if timestamp <= last_timestamp:
                    timestamp = last_timestamp + 1
                last_timestamp = timestamp

                result = landmarker.detect_for_video(
                    mp_image, timestamp
                )

                # Vucut (Pose) algilama ve cizimi
                if pose_enabled and pose_landmarker is not None:
                    pose_res = pose_landmarker.detect_for_video(mp_image, timestamp)
                    if pose_res.pose_landmarks:
                        p_lms = pose_res.pose_landmarks[0]
                        for a, b in POSE_CONNECTIONS:
                            if p_lms[a].visibility > 0.4 and p_lms[b].visibility > 0.4:
                                pt1 = (int(p_lms[a].x * fw), int(p_lms[a].y * fh))
                                pt2 = (int(p_lms[b].x * fw), int(p_lms[b].y * fh))
                                cv2.line(frame, pt1, pt2, (195, 165, 130), 2, cv2.LINE_AA)
                        for idx_p in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                            if p_lms[idx_p].visibility > 0.4:
                                pt = (int(p_lms[idx_p].x * fw), int(p_lms[idx_p].y * fh))
                                cv2.circle(frame, pt, 4, (235, 215, 190), -1, cv2.LINE_AA)

                # Yuz (Face) kontur, goz ve dudak cizimi
                if face_enabled and face_landmarker is not None:
                    face_res = face_landmarker.detect_for_video(mp_image, timestamp)
                    if face_res.face_landmarks:
                        f_lms = face_res.face_landmarks[0]
                        for loop_idx, col, thick in [
                            (FACE_OVAL_IDX, (150, 145, 225), 1),
                            (LEFT_EYE_IDX, (180, 190, 255), 1),
                            (RIGHT_EYE_IDX, (180, 190, 255), 1),
                            (LIPS_IDX, (130, 130, 245), 1),
                        ]:
                            pts = np.array(
                                [(int(f_lms[k].x * fw), int(f_lms[k].y * fh)) for k in loop_idx],
                                dtype=np.int32
                            )
                            cv2.polylines(frame, [pts], True, col, thick, cv2.LINE_AA)

                active_freqs = {}
                octave_shift = 0
                hand_labels = []
                heart_active = False
                active_ruler_idx = None
                active_hand_y = None

                if result.hand_landmarks and len(result.hand_landmarks) == 2:
                    if is_heart_gesture(result.hand_landmarks[0], result.hand_landmarks[1]):
                        heart_active = True
                        hand_labels.append("Kalp Algilandi! - Careless Whisper (Saksafon + Grup)")
                        now_m = time.monotonic()
                        if not hasattr(main, "_melody_last_seen") or now_m - main._melody_last_seen > 0.8:
                            main._melody_idx = 0
                            main._melody_next_t = 0.0
                            main._melody_freq = None
                            main._cw_chord_idx = 0
                            main._cw_chord_next_t = 0.0
                        main._melody_last_seen = now_m
                        if now_m >= main._melody_next_t:
                            m_freq, m_dur = CARELESS_WHISPER[main._melody_idx]
                            main._melody_idx = (main._melody_idx + 1) % len(CARELESS_WHISPER)
                            main._melody_next_t = now_m + m_dur
                            main._melody_freq = m_freq
                        if now_m >= main._cw_chord_next_t:
                            c_bass, c_notes, c_dur = CARELESS_WHISPER_CHORDS[main._cw_chord_idx]
                            main._cw_chord_idx = (main._cw_chord_idx + 1) % len(CARELESS_WHISPER_CHORDS)
                            main._cw_chord_next_t = now_m + c_dur
                            main._cw_bass, main._cw_notes = c_bass, c_notes
                        synth.set_backing(True, style="sax", bpm=77.0, bass_freq=main._cw_bass, chord_freqs=main._cw_notes)
                        # Tekrarlanan notalarin net duyulmasi icin nota sonunda kisa bosluk
                        if main._melody_freq is not None and now_m < main._melody_next_t - 0.045:
                            active_freqs["Melody"] = main._melody_freq
                        else:
                            active_freqs["Melody"] = None

                if not heart_active and result.hand_landmarks:
                    for hand in result.hand_landmarks:
                        if is_korean_heart(hand):
                            heart_active = True
                            hand_labels.append("Kore Kalbi! - Stay With Me (City Pop Grup)")
                            now_k = time.monotonic()
                            if not hasattr(main, "_k_last_seen") or now_k - main._k_last_seen > 0.8:
                                main._k_idx = 0
                                main._k_next_t = 0.0
                                main._k_freq = None
                                main._md_chord_idx = 0
                                main._md_chord_next_t = 0.0
                            main._k_last_seen = now_k
                            if now_k >= main._k_next_t:
                                k_freq, k_dur = MAYONAKA_DOOR[main._k_idx]
                                main._k_idx = (main._k_idx + 1) % len(MAYONAKA_DOOR)
                                main._k_next_t = now_k + k_dur
                                main._k_freq = k_freq
                            if now_k >= main._md_chord_next_t:
                                c_bass, c_notes, c_dur = MAYONAKA_DOOR_CHORDS[main._md_chord_idx]
                                main._md_chord_idx = (main._md_chord_idx + 1) % len(MAYONAKA_DOOR_CHORDS)
                                main._md_chord_next_t = now_k + c_dur
                                main._md_bass, main._md_notes = c_bass, c_notes
                            synth.set_backing(True, style="epiano", bpm=108.0, bass_freq=main._md_bass, chord_freqs=main._md_notes)
                            if main._k_freq is not None and now_k < main._k_next_t - 0.045:
                                active_freqs["Melody"] = main._k_freq
                            else:
                                active_freqs["Melody"] = None
                            break

                if not heart_active:
                    synth.set_backing(False)

                # Mod 1: Sanal Piyano (polifonik) / Mod 2: Hava Theremin
                seen_hands = set()
                if not heart_active and piano_mode:
                    p_freqs, p_names = process_virtual_piano(frame, result.hand_landmarks, fw, fh, piano_octave)
                    active_freqs.update(p_freqs)
                    if p_names:
                        hand_labels.append("Calinan: " + " + ".join(p_names))
                elif not heart_active and result.hand_landmarks:
                    # Once sol eli kontrol et (histerezisli oktav belirleme)
                    for i, hand in enumerate(result.hand_landmarks):
                        if i < len(result.handedness) and result.handedness[i]:
                            handedness = result.handedness[i][0].category_name
                        else:
                            handedness = f"Hand_{i}"

                        if handedness == "Left":
                            seen_hands.add("Left")
                            last_seen_time["Left"] = now_frame
                            raw_y = hand[9].y
                            prev_y = smooth_y.get("Left", raw_y)
                            y_pos = prev_y + 0.35 * (raw_y - prev_y)
                            smooth_y["Left"] = y_pos
                            if last_octave_shift == 12:
                                if y_pos > 0.375:
                                    last_octave_shift = 0
                            elif last_octave_shift == -12:
                                if y_pos < 0.625:
                                    last_octave_shift = 0
                            else:
                                if y_pos < 0.325:
                                    last_octave_shift = 12
                                elif y_pos > 0.675:
                                    last_octave_shift = -12
                            octave_shift = last_octave_shift
                            oct_text = "+1 Oktav" if octave_shift == 12 else ("-1 Oktav" if octave_shift == -12 else "0 Oktav")
                            hand_labels.append(f"Sol El (Oktav): {oct_text}")

                if result.hand_landmarks:
                    for i, hand in enumerate(result.hand_landmarks):

                        if i < len(result.handedness) and result.handedness[i]:
                            handedness = result.handedness[i][0].category_name
                        else:
                            handedness = f"Hand_{i}"

                        if not heart_active and not piano_mode:
                            seen_hands.add(handedness)
                            last_seen_time[handedness] = now_frame
                            raw_gesture = recognize_gesture(hand)
                            hist = gesture_hist.setdefault(handedness, deque(maxlen=4))
                            hist.append(raw_gesture)
                            gesture = max(set(hist), key=hist.count)

                            raw_y = hand[9].y
                            prev_y = smooth_y.get(handedness, raw_y)
                            y_smooth = prev_y + 0.35 * (raw_y - prev_y)
                            smooth_y[handedness] = y_smooth
                            note_idx, note_name, note_freq = get_note_from_height(
                                y_smooth, last_note_idx.get(handedness)
                            )
                            last_note_idx[handedness] = note_idx

                            if handedness != "Left":
                                if gesture == "Yumruk":
                                    active_freqs[handedness] = None
                                    last_active_freq[handedness] = None
                                    hand_labels.append(f"Sag El (Nota): {gesture} (Sessiz)")
                                else:
                                    shift = GESTURE_SEMITONE_SHIFT.get(gesture, 0) + octave_shift
                                    shifted_freq = min(max(note_freq * (2.0 ** (shift / 12.0)), 65.41), 784.0)
                                    active_freqs[handedness] = shifted_freq
                                    last_active_freq[handedness] = shifted_freq
                                    playing_note = freq_to_note_name(shifted_freq)
                                    hand_labels.append(f"Sag El (Nota): {playing_note} - {gesture}")
                                    active_hand_y = y_smooth
                                    active_ruler_idx = note_idx

                        # El iskeletini ciz (kalp modunda da gorunur, yumusak mercan/mavi-gri ton)
                        h, w, _ = frame.shape
                        if heart_active:
                            bone_color = (145, 130, 250)
                        else:
                            bone_color = (130, 140, 235) if handedness != "Left" else (210, 170, 130)
                        joint_color = (225, 230, 255)

                        for a, b in [
                            (0,1),(1,2),(2,3),(3,4),
                            (0,5),(5,6),(6,7),(7,8),
                            (5,9),(9,10),(10,11),(11,12),
                            (9,13),(13,14),(14,15),(15,16),
                            (13,17),(17,18),(18,19),(19,20),
                            (0,17)
                        ]:
                            p1 = (
                                int(hand[a].x*w),
                                int(hand[a].y*h)
                            )
                            p2 = (
                                int(hand[b].x*w),
                                int(hand[b].y*h)
                            )
                            cv2.line(frame, p1, p2, bone_color, 2, cv2.LINE_AA)

                        for idx_pt, point in enumerate(hand):
                            px = int(point.x*w)
                            py = int(point.y*h)
                            if idx_pt in (4, 8, 12, 16, 20):
                                cv2.circle(frame, (px, py), 6, bone_color, 2, cv2.LINE_AA)
                                cv2.circle(frame, (px, py), 3, joint_color, -1, cv2.LINE_AA)
                            else:
                                cv2.circle(frame, (px, py), 3, joint_color, -1, cv2.LINE_AA)

                for idx, h_label in enumerate(hand_labels):
                    cv2.putText(
                        frame,
                        h_label,
                        (20, 50 + idx * 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (120, 120, 235), 2
                    )

                # Kisa kopma toleransi (120ms) ve uzun sure kaybolan el verisini temizleme (350ms)
                if not heart_active and not piano_mode:
                    for h_name in list(last_seen_time.keys()):
                        if h_name not in seen_hands:
                            elapsed = now_frame - last_seen_time[h_name]
                            if elapsed < 0.12 and h_name != "Left" and last_active_freq.get(h_name) is not None:
                                active_freqs[h_name] = last_active_freq[h_name]
                            elif elapsed > 0.35:
                                smooth_y.pop(h_name, None)
                                gesture_hist.pop(h_name, None)
                                last_note_idx.pop(h_name, None)
                                last_active_freq.pop(h_name, None)
                                last_seen_time.pop(h_name, None)
                                if h_name == "Left":
                                    last_octave_shift = 0

                synth.update_hands(active_freqs)

                # Gorsel nota cetveli (sag kenar - yumusak kirmizi ton) ve aktif nota vurgusu
                soft_red = (110, 110, 230)
                soft_red_light = (140, 140, 245)
                bright_coral = (170, 180, 255)
                cv2.putText(
                    frame,
                    f"FPS: {int(round(fps_smooth))}",
                    (fw - 135, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, soft_red_light, 2, cv2.LINE_AA
                )
                if not piano_mode:
                    for idx, (n_name, _) in enumerate(SCALE_NOTES):
                        ny = int(fh * (0.95 - (idx / (len(SCALE_NOTES) - 1)) * 0.90))
                        if idx == active_ruler_idx:
                            cv2.line(frame, (fw - 72, ny), (fw - 35, ny), bright_coral, 3, cv2.LINE_AA)
                            cv2.circle(frame, (fw - 75, ny), 6, soft_red, -1, cv2.LINE_AA)
                            cv2.circle(frame, (fw - 75, ny), 6, bright_coral, 2, cv2.LINE_AA)
                            cv2.putText(frame, n_name, (fw - 32, ny + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, bright_coral, 2, cv2.LINE_AA)
                        else:
                            cv2.line(frame, (fw - 55, ny), (fw - 35, ny), soft_red, 1)
                            if idx % 2 == 0:
                                cv2.putText(frame, n_name, (fw - 32, ny + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, soft_red_light, 1)

                    if active_hand_y is not None:
                        iy = int(fh * max(0.05, min(0.95, active_hand_y)))
                        cv2.circle(frame, (fw - 55, iy), 4, bright_coral, -1, cv2.LINE_AA)

                inst_name = synth.INSTRUMENTS[synth.instrument]
                mod_str = f"Sanal Piyano(Okt:{piano_octave:+d})" if piano_mode else "Theremin"
                yanki_str = "Acik" if synth.reverb_enabled else "Kapali"
                ritim_str = "Acik" if synth.beat_enabled else "Kapali"
                cv2.putText(
                    frame,
                    f"{mod_str} [{inst_name}] | 1-3,5/G:Enstr  4:Mod  Z/X:Okt  B:Ritim({ritim_str})  E:Yanki({yanki_str})  C/V/Y  Q:Cikis",
                    (20, fh - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, soft_red_light, 2
                )

                # Canli ses dalgasi gorsellestirici (alt sag)
                wave_pts = []
                w_data = synth.latest_wave
                w_start_x = fw - 260
                w_base_y = fh - 35
                for wi, val in enumerate(w_data):
                    wx = w_start_x + wi * 2
                    wy = int(w_base_y - val * 45)
                    wave_pts.append((wx, wy))
                if len(wave_pts) > 1:
                    cv2.polylines(frame, [np.array(wave_pts, dtype=np.int32)], False, soft_red_light, 2, cv2.LINE_AA)

                cv2.imshow("TeknoCeri - El Muzik Studyosu", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key in (ord("1"), ord("2"), ord("3"), ord("5")):
                    synth.set_instrument(chr(key))
                elif key == ord("g"):
                    synth.set_instrument("5")
                elif key == ord("4"):
                    piano_mode = not piano_mode
                elif key == ord("z"):
                    piano_octave = max(-1, piano_octave - 1)
                elif key == ord("x"):
                    piano_octave = min(1, piano_octave + 1)
                elif key == ord("b"):
                    synth.toggle_beat()
                elif key == ord("e"):
                    synth.toggle_reverb()
                elif key == ord("c"):
                    color_detect_enabled = not color_detect_enabled
                elif key == ord("v"):
                    pose_enabled = not pose_enabled
                elif key == ord("y"):
                    face_enabled = not face_enabled

    finally:
        if pose_landmarker is not None:
            pose_landmarker.close()
        if face_landmarker is not None:
            face_landmarker.close()
        synth.stop()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
