import numpy as np

def timing_data_validator(press, release):
    if press.ndim != 1 or release.shape != press.shape:
        raise ValueError("Press and release times must be matching 1D arrays.")
    if not np.all(np.isfinite(press)) or not np.all(np.isfinite(release)):
        raise ValueError("Press and release times must be finite.")
    if np.any(np.diff(press) < 0):
        raise ValueError("Events must be ordered by press time.")

def timing_features(press_ms, release_ms):
    press = np.asarray(press_ms, dtype=np.float64)
    release = np.asarray(release_ms, dtype=np.float64)

    timing_data_validator(press, release)

    hold = np.clip(release - press, 0, 1000)

    flight = np.zeros_like(press)
    flight[1:] = press[1:] - release[:-1]
    flight = np.clip(flight, -500, 2000)

    press_press = np.zeros_like(press)
    press_press[1:] = np.clip(np.diff(press), 0, 2000)
    
    return np.log1p(np.stack([hold, flight + 500, press_press], axis=1)).astype(np.float32)
