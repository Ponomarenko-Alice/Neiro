import math

EPS = 1e-6

FEATURE_WEIGHTS = {
    'blink_rate': 0.18,
    'avg_dur': 0.17,
    'spectral_centroid_mean': 0.06,
    'spectral_flux_mean': 0.07,
    'rms_db_mean': 0.10,
    'f0_mean_hz': 0.09,
    'jitter_percent': 0.12,
    'shimmer_db': 0.09,
    'speech_rate_wpm': 0.12,
}

FEATURE_DIRECTIONS = {
    'blink_rate': 1,
    'avg_dur': 1,
    'spectral_centroid_mean': -1,
    'spectral_flux_mean': 1,
    'rms_db_mean': -1,
    'f0_mean_hz': -1,
    'jitter_percent': 1,
    'shimmer_db': 1,
    'speech_rate_wpm': -1,
}

FEATURE_SCALE = {
    'blink_rate': 60.0,
    'avg_dur': 0.30,
    'spectral_centroid_mean': 3000.0,
    'spectral_flux_mean': 1.0,
    'rms_db_mean': 60.0,
    'f0_mean_hz': 200.0,
    'jitter_percent': 2.0,
    'shimmer_db': 3.0,
    'speech_rate_wpm': 180.0,
}

def _denom(name: str, base: float) -> float:
    v = abs(base)
    if v < EPS:
        v = FEATURE_SCALE.get(name, 1.0)
    return v

def fatigue_score(baseline: dict, current: dict) -> float:
    total = 0.0
    wsum = 0.0
    for k, w in FEATURE_WEIGHTS.items():
        b = float(baseline.get(k, 0.0))
        c = float(current.get(k, 0.0))
        if math.isnan(b) or math.isnan(c):
            continue
        d = FEATURE_DIRECTIONS.get(k, 1)
        frac = (c - b) / _denom(k, b)
        total += w * d * frac
        wsum += w
    if wsum == 0:
        return 0.0
    s = total / wsum
    s = max(0.0, min(1.0, 0.5 + 0.5 * s))
    return float(s)

def to_kss_absolute(score: float, kss0: float) -> int:
    delta = 3.0 * score
    kss = kss0 + delta
    return int(round(min(9, max(1, kss))))
