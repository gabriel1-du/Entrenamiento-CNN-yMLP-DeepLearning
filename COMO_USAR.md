# Cómo usar `PresentacionFusionada.ipynb`

Hay **dos formas** de trabajar. Elige una:

| Forma | Cuándo usarla | Qué necesita |
| --- | --- | --- |
| **A. VS Code + `.venv` / `.env`** | Recomendada para editar y ejecutar el notebook en tu máquina | Python 3.11+ y VS Code |
| **B. Docker + JupyterLab** | Para no instalar nada en el sistema o para otra persona con Docker | Docker |

En ambos casos el notebook se ejecuta desde la **raíz del proyecto**, porque usa rutas relativas:

```text
dataset/Intel Image Classification/...
copy/Intel Image Classification/...   <- se reconstruye desde dataset/ en cada ejecución
models/cnn_paisajes_64x64.keras
```

> ⚠️ No borres `dataset/`. El notebook trabaja sobre una copia en `copy/`, así que el original siempre queda intacto. La copia se reconstruye al ejecutar la sección 5 para recuperar `seg_test` completo (3.000 imágenes) y regenerar la perspectiva suave.

---

## A) Usarlo con `.env` desde Visual Studio Code

### Archivos que hacen la magia

| Archivo | Función |
| --- | --- |
| `.venv/` | Entorno virtual real con TensorFlow, Keras, Jupyter, etc. (instalado desde `requirements.txt`). |
| `.env` | Variables de entorno que VS Code carga (`VIRTUAL_ENV`, `PYTHONPATH`, `TF_CPP_MIN_LOG_LEVEL`, ...). |
| `.vscode/settings.json` | Le dice a VS Code qué intérprete usar y dónde está el `.env`. |
| `requirements.txt` | Lista de dependencias. |

> El `.env` **no instala nada** por sí solo: quien tiene las librerías es `.venv/`.

### En esta máquina ya está listo

Solo haz esto:

1. Abre **VS Code** en la carpeta del proyecto.
2. Instala las extensiones **Python** y **Jupyter** si no las tienes.
3. Abre `PresentacionFusionada.ipynb`.
4. Arriba a la derecha elige el kernel **`Python (paisajes-mlp)`**.
5. Ejecuta las celdas normalmente.

`.vscode/settings.json` ya apunta a `.venv/bin/python` y carga `.env`, así que no deberías necesitar configurar nada a mano.

Si VS Code no aparece con el kernel:

```text
Ctrl+Shift+P → Python: Select Interpreter → .venv/bin/python
```

### Para otra persona (o si se borra `.venv/`)

El `.venv/` está en `.gitignore` porque pesa ~2 GB. Quien clone el repo debe ejecutar **una sola vez**:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user \
  --name paisajes-mlp --display-name "Python (paisajes-mlp)"
```

Luego abre VS Code y selecciona el kernel `Python (paisajes-mlp)`. `.vscode/settings.json` sí se comparte; `.env` está en `.gitignore`, así que cada persona debe generarlo (toma segundos):

```bash
cat > .env <<'EOF'
VIRTUAL_ENV=${workspaceFolder}/.venv
PYTHONPATH=${workspaceFolder}
PYTHONDONTWRITEBYTECODE=1
PYTHONUNBUFFERED=1
TF_CPP_MIN_LOG_LEVEL=2
EOF
```

### Opcional: terminal dentro de VS Code

No es necesario, pero si quieres usar la terminal:

```bash
source .venv/bin/activate
python -c "import tensorflow, keras, torch, torchvision, Augmentor, keras_tuner; print(tensorflow.__version__, keras.__version__, torch.__version__, torchvision.__version__, keras_tuner.__version__)"
```

> `requirements.txt` ya incluye PyTorch CPU (`torch` + `torchvision`) y `Augmentor`, así que el `pip install -r requirements.txt` de arriba instala todo. La sección 5 reconstruye `copy/` desde `dataset/`, y la sección 6.1 regenera las copias con perspectiva suave en `copy/.../seg_train_perspectiva` (15 % extra por clase, `skew` con `magnitude=0.05`).

---

## B) Usarlo con el Dockerfile

La imagen **no incluye** el dataset ni el modelo (para que el build sea rápido). Se montan desde tu carpeta al arrancar.

### 1. Construir la imagen

```bash
sudo docker build -t paisajes-dev .
```

Si ya agregaste tu usuario al grupo `docker`, puedes quitar `sudo`:

```bash
sudo usermod -aG docker $USER && newgrp docker
docker build -t paisajes-dev .
```

### 2. Arrancar JupyterLab

```bash
sudo docker run --rm -p 8899:8888 -v "$PWD":/app --name paisajes paisajes-dev
```

Explicación de los flags:

- `-p 8899:8888`: el contenedor escucha en `8888`, pero lo publicamos en el host en `8899` para no chocar con otros servicios (por ejemplo SeaweedFS u otros Jupyter).
- `-v "$PWD":/app`: monta tu carpeta actual dentro del contenedor. Así ve el `dataset/`, `models/` y guarda los cambios del notebook en tu disco real.
- `--name paisajes`: nombre cómodo para detenerlo después.

### 3. Abrir en el navegador

```text
http://localhost:8899/lab/tree/PresentacionFusionada.ipynb?token=paisajes
```

El token es `paisajes` (está definido en el `CMD` del `Dockerfile`). Si abres la URL sin el token aparece un **403**.

Si quieres entrar al launcher de JupyterLab en vez del archivo directo:

```text
http://localhost:8899/lab?token=paisajes
```

### 4. Detener y limpiar

```bash
# Detener
sudo docker stop paisajes

# Ver contenedores activos
sudo docker ps

# Borrar la imagen cuando ya no la quieras
sudo docker rmi paisajes-dev
```

Con `Ctrl+C` en la terminal donde arrancaste el contenedor también se detiene.

### Problemas comunes con Docker

| Síntoma | Solución |
| --- | --- |
| `permission denied ... /var/run/docker.sock` | Pon `sudo` delante o agrégate al grupo `docker` (comando arriba). |
| `address already in use` en 8888 | Usa otro puerto del host, por ejemplo `-p 8899:8888`. |
| `HTTP ERROR 403` al abrir la URL | Agrega `?token=paisajes` al final de la URL. |
| No encuentra el dataset | Asegúrate de estar en la raíz del proyecto cuando ejecutas `docker run` (el `-v "$PWD":/app` depende de eso). |

---

## Qué hace el notebook (orden de las celdas)

1. **EDA:** cuenta imágenes por clase, muestra el gráfico de barras de clases con más/menos fotos y características generales.
2. **Preprocesamiento (sección 5):**
   - La copia en `copy/` se reconstruye desde `dataset/` en cada ejecución.
   - **Ajuste de cantidad de imágenes:** solo `seg_train` se balancea a 2.191 por clase; `seg_test` se deja completo (3.000 imágenes).
   - Redimensionamiento a 64×64, normalización y etiquetado.
3. **Aumento suave y class-aware (sección 6):**
   - **Perspectiva con Augmentor:** 329 copias por clase (15 %), guardadas en `seg_train_perspectiva` y usadas solo para entrenar. La magnitud del `skew` es class-aware (`0.03` en `buildings`/`street`, `0.05` en el resto) pero la **cantidad es igual para todas**, de modo que cada clase queda con 2.520 imágenes. Al final de la sección 6.3 se imprime el desglose por clase y la verificación de equilibrio.
   - **Transformaciones con PyTorch:** flip horizontal y `RandomAffine` leve para todas; sin gris/vertical/90° en `buildings`/`street` y sin gris en `glacier`/`sea`; `forest`/`mountain` conservan las probabilidades bajas (5 %, 5 % y 10 %). Todo mantiene `64×64×3`.
4. **Modelo (sección 7):** **CNN híbrida desacoplada** del notebook `utils/Evaluacion-Parcial-2-CNN.ipynb`: `Conv2D(32)` → `Conv2D(96)` → `SeparableConv2D(128)` → `SeparableConv2D(256)` → `GlobalAveragePooling2D` → `Dense(128)` → `Dense(6, softmax)`, con `AdamW(learning_rate≈4.77e-4, weight_decay≈1.33e-4)`. La CNN base tiene **97.958 parámetros** y el modelo final con los mejores hiperparámetros queda en **111.686** (~112 mil); el MLP histórico tenía ~6,46 millones.
   - **Sin doble normalización:** los lotes ya llegan en `[0,1]` (`ToTensor` en train, `Rescaling` en test), así que la CNN **no incluye** `layers.Rescaling`.
   - **Sin doble aumento:** tampoco incluye `RandomFlip`/`RandomRotation`/`RandomZoom`/`RandomContrast`; el aumento class-aware ya se aplica en `tf.data`.
5. **Bayesian Optimization sobre CNN (sección 8):** `Keras Tuner` prueba filtros (32/64/128/256), neuronas densas, `dropout` espacial/denso, `learning_rate` en `[3e-4, 7e-4]` y `weight_decay` en `[1e-5, 3e-4]`; usa un validation interno separado por archivo desde `seg_train` (**sin fuga**) y **no toca `seg_test`**. Los *defaults* del espacio reproducen la CNN original.
   - Presupuesto de la corrida guardada: **7 trials**, una ejecución por trial y hasta **15 épocas** por ajuste (~41 minutos en CPU). La configuración completa prevista es **35 trials × 2 ejecuciones = 70 ajustes**, hasta **30 épocas**; para repetirla, sube `max_trials` a 35 y `epochs` a 30 (y añade `executions_per_trial=2` si lo deseas).
   - El modelo final **ya usa los mejores hiperparámetros** (`USAR_CONFIGURACION_ORIGINAL = False`). Cambia la variable a `True` solo para comparar con la CNN fija.
   - Si te resulta lento, mantén `max_trials` bajo (7–15) y `epochs` en 15.
   - Los resultados temporales van a `tuning_keras/cnn_paisajes_bayes` (ignorado por Git).
   - El algoritmo de búsqueda es **`BayesianOptimization`**, no `RandomSearch` (el algoritmo con "random" en el nombre, usado en versiones anteriores). La parte aleatoria son los 10 puntos iniciales (`num_initial_points=10`), fijados con `seed=42`; el optimizador de la CNN es `AdamW`, una pieza distinta.
6. **Entrenamiento (sección 9):** `EarlyStopping(patience=12, min_delta=0.001)` + `ReduceLROnPlateau(patience=5)` con el pipeline class-aware y el mejor modelo del buscador bayesiano.
7. **Evaluación (sección 10):** `classification_report`, matriz de confusión y ejemplos acertados/erróneos.
8. **Auditoría (sección 11):**
   - Distribución de muestras por clase con `pandas` (`value_counts`) y `seaborn.countplot`, contando train real, perspectiva, train total y test real: permite detectar sesgos de datos.
   - Gráfico de `accuracy` y `loss` (train vs validación) del historial real, con la época óptima marcada, avisos de sobreajuste/inestabilidad y accuracy por clase.
9. **Guardado (sección 14):** `models/cnn_paisajes_64x64.keras`.

Como `copy/` se reconstruye desde el original, la celda de ajuste y la de perspectiva siempre parten del mismo estado: la primera elimina el excedente de `seg_train` y la segunda genera 329 copias por clase. **Si habías generado antes solo 219 copias en `buildings`/`street`, vuelve a ejecutar la sección 6.1** (ella misma completa las 110 que faltan) o desde la sección 5 para reconstruir `copy/` completo; así el print de la 6.3 mostrará las 6 clases equilibradas. Para repetir la búsqueda de hiperparámetros desde cero, la celda ya viene con `overwrite=True`.

> Los outputs guardados y parte de la narrativa de resultados corresponden a la corrida anterior del MLP. Después de aplicar estos cambios, vuelve a ejecutar el notebook para actualizar métricas, curvas y reportes con la CNN y el test completo de 3.000 imágenes. El diagrama histórico `diagrama_mlp_matplotlib.png` se conservó; la celda 64 genera uno nuevo en `diagrama_cnn_matplotlib.png`.
