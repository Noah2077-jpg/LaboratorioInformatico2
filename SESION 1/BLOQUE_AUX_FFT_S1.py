# BLOQUE AUXILIAR S1: FFT y figuras (facilitar SOLO después de los dos WAV)
# Colocar genera_fft_plantilla_2026.py en la MISMA carpeta que el script.
from genera_fft_plantilla_2026 import genera_fft
import matplotlib.pyplot as plt

for nombre, señal in [('pura', melodia_pura), ('componentes', melodia_componentes)]:
    magnitud, frecs = genera_fft(señal, fs)
    plt.figure(figsize=(10, 4.2))
    plt.plot(frecs, magnitud, linewidth=1.1)
    plt.xlim(100, 1200)
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Amplitud espectral (normalizada por N)')
    plt.title('FFT de la escala diatónica ' + nombre)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(SALIDAS / ('fft_escala_' + nombre + '.png'), dpi=160)
    plt.show()
    plt.close()
