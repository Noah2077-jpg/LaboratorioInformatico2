# LIBRERIAS Y CONFIG

from pathlib import Path # para operar con rutas de archivos y directorios
import numpy as np
from scipy.io import wavfile

CARPETA = Path(__file__).parent.resolve()  # Carpeta donde está este script
SALIDAS = CARPETA / 'salidas'  # Carpeta para guardar los resultados
SALIDAS.mkdir(exist_ok=True)  # Crear la carpeta si no existe

fs=44100  # Frecuencia de muestreo (Hz)
T_nota=1 # Duración de cada nota (s)

# BLOQUE 2 - LA4

f=440 # frecuencia de la nota LA4 (Hz)
t = np.arange(0, T_nota, 1/fs)  # Vector de tiempo
nota_La = np.sin(2 * np.pi * f * t)  # Melodía pura (onda senoidal)
print ("B2: Nota LA4 generada con frecuencia:", f, "Hz y duración:", T_nota, "s")
import matplotlib.pyplot as plt

# Representar los primeros 10 ms
N_visual = int(0.010 * fs)

plt.figure(figsize=(9, 3.5))

plt.plot(
    t[:N_visual] * 1000,
    nota_La[:N_visual],
    color="steelblue"
)

plt.title("Representación temporal de la nota La4 (440 Hz)")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud relativa")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    SALIDAS / "nota_LA4_temporal.png",
    dpi=300
)

plt.show()

## BLOQUE 3 - convertir a PCM 

ruta_la=SALIDAS / 'nota_LA4.wav'  # Ruta para guardar el archivo WAV
pcm_la= np.round(0.8 * 32767 * nota_La).astype(np.int16)  # Convertir a PCM (16 bits)
wavfile.write(ruta_la, fs, pcm_la)  # Guardar como WAV

print ("B3: Nota LA4 convertida a PCM y guardada en:", ruta_la, "con peso de ", pcm_la.nbytes, "bytes")


## BLOQUE 4 - Escala temperada

nombres=['DO4', 'RE4', 'MI4', 'FA4', 'SOL4', 'LA4', 'SI4']  # Nombres de las notas
#desplazamientos de frecuencia para cada nota en la escala temperada (en semitonos)
desplazamientos = np.array([-9, -7, -5, -4, -2, 0, 2], dtype=float)  # Desplazamientos de frecuencia (en semitonos)
notas_temperadas = []  # Lista para almacenar las notas generadas

frecuencias = 440 * 2 ** (desplazamientos / 12)  # Calcular frecuencias de las notas
for nombre, freq in zip(nombres, frecuencias):
    print(f'{nombre}: {freq:.2f} Hz')  # Mostrar la frecuencia de cada nota

## Bloque 5 -  concatenar notas mediante funcion

def generar_nota(frecuencia, duracion):
    instantes= np.arange(int(round(fs*duracion)))/fs  # Vector de tiempo para la duración especificada

    return np.sin(2 * np.pi * frecuencia * instantes)  # Generar la nota como onda senoidal

melodia_pura= np.concatenate([generar_nota(freq, T_nota) for freq in frecuencias])  # Concatenar todas las notas en una sola melodía

# BLoque 6 - Guardar la melodía en un archivo WAV

# funcion para el guardado 
def guardar_wav(nombre_archivo, senyal):
    pico= float(np.max(np.abs(senyal)))  # Calcular el valor máximo absoluto de la señal
    if pico ==0 or not np.isfinite(pico):
        raise ValueError("La señal es nula o contiene valores no finitos")  # Verificar que la señal no sea nula o infinita
    pcm= np.round(0.8 * 32767 * senyal / pico).astype(np.int16)  # Normalizar y convertir a PCM (16 bits)
    ruta = SALIDAS / nombre_archivo  # Ruta para guardar el archivo WAV
    wavfile.write(ruta, fs, pcm)  # Guardar como WAV
    return ruta

ruta_pura=guardar_wav('melodia_pura.wav', melodia_pura)  # Guardar la melodía pura en un archivo WAV
print ("B6: Melodía pura guardada en:", ruta_pura, "con peso de ", melodia_pura.nbytes, "bytes")

#BLoque 7 - Superposicion
# creamos una funcion para generar tonos de 3 componentes
def generar_nota_compuesta(frecuencia, duracion):
    instantes = np.arange(int(round(fs*duracion)))/fs
    return (0.25*np.sin(2*np.pi*(frecuencia/2)*instantes)
          + 0.50*np.sin(2*np.pi*frecuencia*instantes)
          + 0.25*np.sin(2*np.pi*(2*frecuencia)*instantes))

melodia_componenetes=np.concatenate([generar_nota_compuesta(freq, T_nota) for freq in frecuencias])  # Concatenar todas las notas compuestas en una sola melodía

ruta_componentes=guardar_wav('melodia_compuesta.wav', melodia_componenetes)  # Guardar la melodía compuesta en un archivo WAV


# BLOQUE AUXILIAR S1: FFT y figuras (facilitar SOLO después de los dos WAV)
# Colocar genera_fft_plantilla_2026.py en la MISMA carpeta que el script.
from genera_fft_plantilla_2026 import genera_fft
import matplotlib.pyplot as plt

for nombre, señal in [('pura', melodia_pura), ('componentes', melodia_componenetes)]:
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
