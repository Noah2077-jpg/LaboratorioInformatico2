## Bloque 1 - librerias y config
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from genera_fft_plantilla_2026 import genera_fft

CARPETA = Path(__file__).resolve().parent
SALIDAS= CARPETA / 'salidas'
SALIDAS.mkdir(exist_ok=True)
archivo= CARPETA / 'cumple-1.wav'

# Bloque 2 - lectura de archivo
if not archivo.exists():
    raise FileNotFoundError(f'Emm como que no existe {archivo} xd')

fs,audio=wavfile.read(str(archivo))

print('B2, Archivo', archivo.name, 'leido con fs=',fs, 'Hz y', 'Tipo:', audio.dtype)

if audio.ndim !=2 or audio.shape[1] != 2:
    raise ValueError('El audio debe ser estéreo (2 canales), el ejercicio lo necesita.')

# Bloque3 - recortar audio y extraer canales

tinicio= 0.68
tfinal=3.68
i0= int(round(tinicio*fs))
i1= int(round(tfinal*fs))

if i0<0 or i1>len(audio) or i1<=i0:
    raise ValueError('Aprende a elegir bien los intervalos xd')

# pasamos de PCM a amplitud relativa [-1,1] para trabajar con floats
fragmento= audio[i0:i1,:].astype(np.float64)/32768.0  # normalizar a [-1,1]

izq= fragmento[:,0]
der= fragmento[:,1]

print ('Muestras por canal:', len(izq), 'duración (s):', izq.size/fs)



# Bloque 4 - Comparacion temporal y RMS

rms_izq= np.sqrt(np.mean(izq**2))

rms_der= np.sqrt(np.mean(der**2))

print('B4: RMS canal izquierdo:', rms_izq, 'RMS canal derecho:', rms_der)

print('B4, ¿son identicos los canales? ', np.array_equal(izq,der))

# Bloque 5 - FFT por canal

magnitud_izq, freqs_izq= genera_fft(izq, fs) # Espectro izq

magnitud_der, freqs_der= genera_fft(der, fs) # Espectro der

print('B5, resolucion frecuencial;',round(fs/len(izq),4), 'Hz')

print('B5, bins por canal:' , len(magnitud_izq), len(magnitud_der))


# B6 · PEGAR COMPLETO después del checkpoint B5. NO escribirlo a mano.
import matplotlib.pyplot as plt             # visualización temporal y FFT

n_vista = int(round(0.035 * fs))            # 35 milisegundos de señal
instantes_ms = 1000 * (tinicio + np.arange(n_vista)/fs)  # eje temporal absoluto

plt.close('all')                            # evitar ventanas repetidas
fig_t, ax_t = plt.subplots(2, 1, figsize=(9.8, 6.3), sharex=True, sharey=True)
ax_t[0].plot(instantes_ms, izq[:n_vista], color='#298FCC', linewidth=1.1)
ax_t[1].plot(instantes_ms, der[:n_vista], color='#CE743F', linewidth=1.1)
for ax, lado in zip(ax_t, ['Izquierdo', 'Derecho']):
    ax.set_ylabel('Amplitud relativa')
    ax.set_title('Canal ' + lado)
    ax.grid(alpha=0.25)
ax_t[1].set_xlabel('Tiempo en la grabación (ms)')
fig_t.suptitle(archivo.stem + ' · señal temporal (mismos 35 ms)')
fig_t.tight_layout()
fig_t.savefig(SALIDAS / (archivo.stem + '_temporal_canales.png'), dpi=170)

fig_f, ax_f = plt.subplots(2, 1, figsize=(9.8, 6.3), sharex=True, sharey=True)
ax_f[0].plot(freqs_izq, magnitud_izq, color='#298FCC', linewidth=1.1)
ax_f[1].plot(freqs_der, magnitud_der, color='#CE743F', linewidth=1.1)
for ax, lado in zip(ax_f, ['Izquierdo', 'Derecho']):
    ax.set_ylabel('Amplitud FFT')
    ax.set_title('Canal ' + lado)
    ax.set_xlim(0, 1200)
    ax.grid(alpha=0.25)
ax_f[1].set_xlabel('Frecuencia (Hz)')
fig_f.suptitle(archivo.stem + ' · FFT del mismo fragmento de 3 s')
fig_f.tight_layout()
fig_f.savefig(SALIDAS / (archivo.stem + '_FFT_canales.png'), dpi=170)
plt.show()                                  # abrir las dos figuras; cerrar para terminar
