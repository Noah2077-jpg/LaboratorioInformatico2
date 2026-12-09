"""Función auxiliar de análisis espectral para LabInf 2 (curso 2026-27).
Se mantiene el orden de salida del archivo original: (amplitud, frecuencias).
La amplitud se normaliza para señales reales mediante espectro unilateral.
La entrada debe ser una señal MONO de una dimensión y no estar vacía.
"""
import numpy as np


def genera_fft(signal, s_rate):
    """Devuelve (amplitudes, frecuencias_Hz), espectro unilateral de una señal real."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError('genera_fft requiere una señal mono 1D, no vacía.')
    if s_rate <= 0:
        raise ValueError('La frecuencia de muestreo debe ser positiva.')
    n = x.size
    freqs = np.fft.rfftfreq(n, d=1.0 / s_rate)
    amps = np.abs(np.fft.rfft(x)) / n
    if n % 2 == 0:
        amps[1:-1] *= 2.0  # no duplicar ni DC ni Nyquist
    else:
        amps[1:] *= 2.0   # no duplicar DC
    return amps, freqs
