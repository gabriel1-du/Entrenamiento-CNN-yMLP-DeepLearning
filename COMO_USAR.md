# Cómo usar `PresentacionFusionada.ipynb`

Hay **dos formas** de trabajar. Elige una:

| Forma | Cuándo usarla | Qué necesita |
| --- | --- | --- |
| **A. VS Code + `.venv` / `.env`** | Recomendada para editar y ejecutar el notebook en tu máquina | Python 3.11+ y VS Code |
| **B. Docker + JupyterLab** | Para no instalar nada en el sistema o para otra persona con Docker | Docker |

En ambos casos el notebook se ejecuta desde la **raíz del proyecto**, porque usa rutas relativas:

```text
dataset/Intel Image Classification/...
copy/Intel Image Classification/...   <- se genera automáticamente
models/mlp_paisajes_64x64.keras
```

> ⚠️ No borres `dataset/`. El notebook trabaja sobre una copia en `copy/`, así que el original siempre queda intacto.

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

> `requirements.txt` ya incluye PyTorch CPU (`torch` + `torchvision`) y `Augmentor`, así que el `pip install -r requirements.txt` de arriba instala todo. La primera vez que llegues a la sección 5 del notebook se generan las copias con perspectiva en `copy/.../seg_train_perspectiva` (tarda unos segundos); las veces siguientes se reutilizan.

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
   - Copia y limpieza del dataset en `copy/`.
   - **Ajuste de cantidad de imágenes:** todas las clases se recortan a la cantidad de la clase minoritaria (por train y por test).
   - Redimensionamiento a 64×64, normalización y etiquetado.
3. **Aumento de datos (sección 6):**
   - **Perspectiva con Augmentor:** copias extra con `skew`, guardadas en `seg_train_perspectiva` y usadas solo para entrenar.
   - **Creación de funciones para transformación con PyTorch:** flips horizontales/verticales, escala de grises y rotaciones de 90° al vuelo, conservando `64×64×3`.
4. **Modelo (sección 7):** MLP `512 → 256 → 128` con BatchNorm y Dropout.
5. **Random Search (sección 8):** `Keras Tuner` prueba neuronas, dropout y `learning_rate`; usa un validation interno del train y **no toca `seg_test`**.
   - Si te resulta lento, baja `max_trials` de 8 a 4 en la celda.
   - Los resultados temporales van a `tuning_keras/` (ignorado por Git).
6. **Entrenamiento (sección 9):** `EarlyStopping` + `ReduceLROnPlateau` con el pipeline aumentado y el mejor modelo de la búsqueda.
7. **Evaluación (sección 10):** `classification_report`, matriz de confusión y ejemplos acertados/erróneos.
8. **Guardado (sección 13):** `models/mlp_paisajes_64x64.keras`.

La celda de ajuste de cantidad se puede volver a ejecutar sin problema: como ya equilibró las clases, la segunda vez no elimina nada. Lo mismo pasa con la celda de perspectiva: si ya se generaron las 548 copias por clase, no crea más. Para repetir la búsqueda de hiperparámetros desde cero, la celda ya viene con `overwrite=True`.
