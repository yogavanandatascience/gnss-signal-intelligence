
import numpy as np

from scipy.signal import periodogram


def extract_signal_features(signal, fs=1.0):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    if len(signal) < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.isfinite(signal).all():
        raise ValueError(
            "Signal contains invalid values."
        )

    frequencies, power = periodogram(
        signal,
        fs=fs,
        window="hann",
        detrend="constant",
        scaling="density"
    )

    non_dc_power = power[1:]
    non_dc_frequency = frequencies[1:]

    if (
        len(non_dc_power) > 0
        and non_dc_power.max() > 0
    ):
        dominant_frequency = float(
            non_dc_frequency[
                np.argmax(non_dc_power)
            ]
        )
    else:
        dominant_frequency = 0.0

    frequency_resolution = fs / len(signal)

    spectral_energy = float(
        np.sum(non_dc_power)
        * frequency_resolution
    )

    return {
        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "rms": float(
            np.sqrt(np.mean(signal ** 2))
        ),
        "min": float(np.min(signal)),
        "max": float(np.max(signal)),
        "median": float(np.median(signal)),
        "peak_to_peak": float(np.ptp(signal)),
        "mean_abs_diff": float(
            np.mean(np.abs(np.diff(signal)))
        ),
        "spectral_energy": spectral_energy,
        "dominant_frequency": dominant_frequency
    }
