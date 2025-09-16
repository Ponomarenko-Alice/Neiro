import os
import numpy as np
import librosa
import scipy.signal as sps
import parselmouth
from parselmouth.praat import call
import speech_recognition as sr
import subprocess
import soundfile as sf

def read_audio_from_video(path, sr_out=22050):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл: {path}")
    tmp = os.path.splitext(path)[0] + "_tmp.wav"
    cmd = ["ffmpeg", "-y", "-i", path, "-vn", "-ac", "1", "-ar", str(sr_out), tmp]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0 or not os.path.exists(tmp):
        raise RuntimeError("FFmpeg не смог извлечь аудио")
    y, sr = sf.read(tmp, dtype="float32", always_2d=False)
    os.remove(tmp)
    if sr != sr_out:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_out)
        sr = sr_out
    return y, sr

def bandpass(y, sr, lo=80, hi=8000, order=5):
    sos = sps.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sps.sosfilt(sos, y)

def trim_silence(y, sr, thr_db=-40, frame=2048, hop=512):
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    db = librosa.amplitude_to_db(rms + 1e-9, ref=np.max)
    mask = db > thr_db
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return y
    start = max(0, int((idx[0] * hop)))
    end = min(len(y), int((idx[-1] * hop + frame)))
    return y[start:end]

def spectral_feats(y, sr, frame=2048, hop=512):
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame, hop_length=hop)[0]
    S = np.abs(librosa.stft(y, n_fft=frame, hop_length=hop))
    S = S / (np.sum(S, axis=0, keepdims=True) + 1e-9)
    flx = np.sqrt(np.sum(np.diff(S, axis=1)**2, axis=0))
    flx = np.concatenate([[0.0], flx])
    return cent, flx

def rms_db_series(y, frame=2048, hop=512):
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    return librosa.amplitude_to_db(rms + 1e-9, ref=np.max)

def pitch_jitter_shimmer(y, sr):
    try:
        snd = parselmouth.Sound(y, sampling_frequency=sr)
        pitch = call(snd, "To Pitch", 0.0, 75, 600)
        f0 = float(np.nanmean(pitch.selected_array["frequency"]))
        point = call(snd, "To PointProcess (periodic, cc)", 75, 600)
        if np.isnan(f0) or f0 <= 0:
            return 0.0, 0.0, 0.0
        jitt = float(call([snd, point], "Get jitter (local)", 0, 0.02, 1.3, 1.6))
        shimmer = float(call([snd, point], "Get shimmer (apq3)", 0, 0.02, 1.3, 1.6))
        return f0, jitt * 100.0, shimmer
    except Exception:
        return 0.0, 0.0, 0.0
def analyze_audio(video_path, return_series=False):
    y, sr = read_audio_from_video(video_path)
    if y is None or len(y) == 0:
        feats = {
            'spectral_centroid_mean': 0.0,
            'spectral_flux_mean': 0.0,
            'rms_db_mean': 0.0,
            'f0_mean_hz': 0.0,
            'jitter_percent': 0.0,
            'shimmer_db': 0.0,
            'speech_rate_wpm': 0.0,
        }
        if return_series:
            return feats, np.array([0.0]), np.array([0.0]), np.array([0.0]), sr
        return feats

    y = bandpass(y, sr)
    y = trim_silence(y, sr)
    if len(y) < 2048:
        feats = {
            'spectral_centroid_mean': 0.0,
            'spectral_flux_mean': 0.0,
            'rms_db_mean': 0.0,
            'f0_mean_hz': 0.0,
            'jitter_percent': 0.0,
            'shimmer_db': 0.0,
            'speech_rate_wpm': 0.0,
        }
        if return_series:
            return feats, np.array([0.0]), np.array([0.0]), np.array([0.0]), sr
        return feats

    cent, flx = spectral_feats(y, sr)
    rms = rms_db_series(y)
    f0, jit, shm = pitch_jitter_shimmer(y, sr)
    wpm = 0.0

    feats = {
        'spectral_centroid_mean': float(np.mean(cent)),
        'spectral_flux_mean': float(np.mean(flx)),
        'rms_db_mean': float(np.mean(rms)),
        'f0_mean_hz': float(f0),
        'jitter_percent': float(jit),
        'shimmer_db': float(shm),
        'speech_rate_wpm': float(wpm),
    }
    if return_series:
        return feats, cent, flx, rms, sr
    return feats
