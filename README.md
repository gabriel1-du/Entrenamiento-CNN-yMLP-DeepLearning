# Clasificación de paisajes con CNN para recomendación turística

**Proyecto académico de Técnicas Avanzadas de Machine Learning**

> Repositorio desarrollado exclusivamente con fines académicos. El trabajo aplica una red neuronal convolucional (CNN) para clasificar imágenes de paisajes en seis categorías y las interpreta como insumo para un recomendador de destinos turísticos. Los resultados, modelos y documentos aquí presentados no constituyen un producto comercial ni deben utilizarse para tomar decisiones de alto impacto.

| Dataset | Modelo | Accuracy en test | Macro-F1 |
| :--- | :--- | :---: | :---: |
| Intel Image Classification | CNN híbrida con aumento class-aware | **89,07 %** | **0,89** |

El notebook principal es **`Notebook(CnnEv3).ipynb`**. La documentación complementaria se encuentra en [Construcción de un modelo CNN.pdf](documentos/Construcci%C3%B3n%20de%20un%20modelo%20CNN.pdf) y [Guion para video: Modelo CNN.docx](documentos/Guion_para_video_Modelo_CNN.docx). Las instrucciones de ejecución se detallan en `COMO_USAR.md`.

---

## Índice

- [0. Contexto académico e integrantes](#0-contexto-académico-e-integrantes)
- [1. Tecnologías, lenguajes y librerías](#1-tecnologías-lenguajes-y-librerías)
- [2. Caso de negocio y estudio](#2-caso-de-negocio-y-estudio)
  - [2.1 Contexto del negocio](#21-contexto-del-negocio)
  - [2.2 Restricciones del estudio](#22-restricciones-del-estudio)
  - [2.3 Objetivos y KPIs](#23-objetivos-y-kpis)
- [3. Análisis de los datos](#3-análisis-de-los-datos)
  - [3.1 Composición del dataset](#31-composición-del-dataset)
  - [3.2 Distribución y posible sesgo](#32-distribución-y-posible-sesgo)
  - [3.3 Resolución, canales y patrones visuales](#33-resolución-canales-y-patrones-visuales)
- [4. Preprocesamiento de los datos](#4-preprocesamiento-de-los-datos)
- [5. Particionamiento de datos](#5-particionamiento-de-datos)
- [6. Enriquecimiento de los datos](#6-enriquecimiento-de-los-datos)
  - [6.1 Perspectiva con Augmentor](#61-perspectiva-con-augmentor)
  - [6.2 Transformaciones con PyTorch](#62-transformaciones-con-pytorch)
- [7. Construcción del modelo](#7-construcción-del-modelo)
- [8. Optimizador bayesiano](#8-optimizador-bayesiano)
  - [8.1 Espacio de búsqueda](#81-espacio-de-búsqueda)
  - [8.2 Configuración final](#82-configuración-final)
- [9. Resultados](#9-resultados)
  - [9.1 Métricas globales en test](#91-métricas-globales-en-test)
  - [9.2 Reporte por clase](#92-reporte-por-clase)
  - [9.3 Comportamiento del entrenamiento](#93-comportamiento-del-entrenamiento)
  - [9.4 Cumplimiento de KPIs](#94-cumplimiento-de-kpis)
  - [9.5 Comparación con el modelo anterior](#95-comparación-con-el-modelo-anterior)
- [10. Gráficos de desempeño](#10-gráficos-de-desempeño)
- [11. Matriz de confusión](#11-matriz-de-confusión)
- [12. Auditoría de imágenes para prevenir sesgo](#12-auditoría-de-imágenes-para-prevenir-sesgo)
- [13. Conclusiones](#13-conclusiones)
- [Documentación de referencia](#documentación-de-referencia)

---

## 0. Contexto académico e integrantes

Este proyecto fue desarrollado para la asignatura **Técnicas Avanzadas de Machine Learning**. Su finalidad es estrictamente formativa: recorrer el ciclo completo de un proyecto de Deep Learning, desde la comprensión del negocio y el análisis exploratorio hasta el entrenamiento, la evaluación, la auditoría y la documentación del modelo.

**Integrantes del equipo:**

| Integrante |
| :--- |
| Gabriel Durán |
| Francisco Salazar |
| Martin Higuera |

**Entregables principales:**

- `Notebook(CnnEv3).ipynb`: desarrollo completo del análisis, preprocesamiento, entrenamiento y evaluación.
- `models/cnn_paisajes_64x64.keras`: modelo CNN final entrenado.
- `documentos/Construcción de un modelo CNN.pdf`: presentación técnica del proyecto.
- `documentos/Guion_para_video_Modelo_CNN.docx`: guion de apoyo para la exposición.
- `imagenes_readme/`: figuras utilizadas en este README.

---

## 1. Tecnologías, lenguajes y librerías

El notebook se implementó en **Python 3.12** y se ejecutó en **Jupyter Notebook/Lab**. Las dependencias principales están declaradas en `requirements.txt`.

| Categoría | Herramienta | Uso en el proyecto |
| :--- | :--- | :--- |
| Lenguaje | **Python 3.12** | Desarrollo del notebook y del pipeline de datos. |
| Entorno | **JupyterLab / Jupyter Notebook** | Ejecución interactiva y documentación de resultados. |
| Deep Learning | **TensorFlow 2.21 / Keras 3.15** | Construcción, entrenamiento y evaluación de la CNN; carga de datos con `tf.data`. |
| Aumento de datos | **PyTorch 2.15 / torchvision 0.29** | Transformaciones al vuelo dentro del pipeline (`flip`, `RandomAffine`, rotaciones y escala de grises). |
| Aumento de datos | **Augmentor 0.2.12** | Generación de copias con perspectiva suave (`skew`) por clase. |
| Hiperparámetros | **Keras Tuner 1.4.8** | Búsqueda bayesiana de hiperparámetros con `BayesianOptimization`. |
| Cálculo numérico | **NumPy** | Operaciones matriciales, métricas y análisis de arreglos. |
| Análisis tabular | **pandas** | Conteo de imágenes y auditoría de distribución por clase y origen. |
| Métricas | **scikit-learn** | `classification_report`, `confusion_matrix` y métricas por clase. |
| Visualización | **Matplotlib y Seaborn** | Curvas de aprendizaje, distribución de clases y matriz de confusión. |
| Imágenes | **Pillow (PIL)** | Lectura y verificación de archivos de imagen. |
| Utilidades | **`os`, `shutil`, `random`** | Copia segura del dataset, limpieza de archivos y control de reproducibilidad. |

> El repositorio incluye un `Dockerfile` para un despliegue opcional, pero el notebook se ejecuta directamente con el entorno definido en `requirements.txt`.

---

## 2. Caso de negocio y estudio

### 2.1 Contexto del negocio

Una empresa de **turismo y viajes** desea ofrecer a sus clientes un recomendador de destinos. El usuario sube una fotografía de un paisaje —playa, montaña, bosque, ciudad, entre otros— y el sistema identifica el tipo de entorno para sugerir paquetes turísticos coherentes con ese estilo de viaje. La clasificación de la imagen es el primer paso para conectar lo que el cliente quiere ver con lo que la empresa vende.

El proyecto no se limita a un ejercicio académico de clasificación: la salida se interpreta como **tipo de destino** (glaciar → destinos fríos; mar → destinos costeros; montaña → turismo de naturaleza; ciudad → turismo urbano, etc.). Además, se prioriza el **macro-F1** y el **val_loss** por sobre el accuracy aislado, porque un recomendador que acierte solo en las clases mayoritarias arruina la experiencia de usuario.

### 2.2 Restricciones del estudio

- **Entrada de 64×64 píxeles** en formato RGB, para reducir el costo computacional.
- **Ejecución en CPU**, sin depender de una GPU dedicada.
- **Dataset público** Intel Image Classification, con seis categorías y aproximadamente 24.335 imágenes.
- **Reproducibilidad** garantizada mediante la semilla `42`.

### 2.3 Objetivos y KPIs

| Indicador | Meta | Propósito |
| :--- | :---: | :--- |
| **Test Accuracy** | > 80,00 % | Superar con holgura el azar uniforme para seis clases (16,67 %). |
| **Brecha Train/Test** | ≤ 5,00 % | Detectar sobreajuste comparando entrenamiento y prueba. |
| **Macro-F1** | ≥ 0,70 | Verificar un rendimiento equilibrado entre las seis clases. |
| **Test Loss** | < 1,0000 | Medir la calibración de las probabilidades predichas. |
| **Tiempo por época** | < 120 s | Mantener el entrenamiento viable en CPU. |

---

## 3. Análisis de los datos

### 3.1 Composición del dataset

El dataset **Intel Image Classification** contiene imágenes JPG de paisajes naturales y urbanos, organizadas en tres carpetas:

- `seg_train`: 14.034 imágenes etiquetadas para entrenamiento.
- `seg_test`: 3.000 imágenes etiquetadas para la evaluación final.
- `seg_pred`: 7.301 imágenes sin etiqueta, destinadas a predicciones sobre fotografías nuevas.

En total, el dataset reúne **24.335 imágenes** y **seis clases**: `buildings`, `forest`, `glacier`, `mountain`, `sea` y `street`.

| Clase | Train | Test | Total etiquetado |
| :--- | ---: | ---: | ---: |
| `buildings` | 2.191 | 437 | 2.628 |
| `forest` | 2.271 | 474 | 2.745 |
| `glacier` | 2.404 | 553 | 2.957 |
| `mountain` | 2.512 | 525 | 3.037 |
| `sea` | 2.274 | 510 | 2.784 |
| `street` | 2.382 | 501 | 2.883 |
| **Total** | **14.034** | **3.000** | **17.034** |

### 3.2 Distribución y posible sesgo

La distribución inicial no es perfectamente uniforme. En `train`, la clase con más imágenes es `mountain` (2.512) y la menor es `buildings` (2.191), con una diferencia de **321 imágenes** (aproximadamente un 15 %). En `test`, el máximo corresponde a `glacier` (553) y el mínimo a `buildings` (437), con **116 imágenes** de diferencia (aproximadamente un 27 %).

Aunque la desigualdad no es crítica, puede introducir un **sesgo de origen de entrada**: el modelo podría favorecer a las clases con más ejemplos. Por esa razón, el conjunto de entrenamiento se equilibra en la etapa de preprocesamiento, mientras que `seg_test` se conserva intacto para que la evaluación final sea comparable y honesta.

### 3.3 Resolución, canales y patrones visuales

Las imágenes originales tienen una resolución nativa de **150×150 píxeles** y **3 canales RGB**, es decir, 67.500 valores numéricos por fotografía. Al cargarlas con `image_dataset_from_directory` sin especificar `image_size`, Keras aplica por defecto un redimensionamiento a 256×256; el notebook lo evidencia y luego fija explícitamente el tamaño de trabajo en 64×64.

Visualmente, cada clase presenta patrones característicos:

- `buildings`: líneas rectas, ventanas, paredes y estructuras urbanas.
- `forest`: predominio del verde, troncos, ramas y texturas vegetales.
- `glacier`: blancos, azules y celestes, con formas de hielo y nieve.
- `mountain`: picos, formas triangulares y relieves rocosos.
- `sea`: tonalidades azules, horizontes amplios y pocas figuras definidas.
- `street`: espacios urbanos angostos, asfalto, vehículos y personas.

La variabilidad de iluminación, ángulo, estación y cercanía explica las confusiones naturales entre `glacier` y `sea` (tonos azulados/blancos) y entre `buildings` y `street` (grises y geometría urbana). Este análisis guía las decisiones de aumento de datos y el análisis de errores.

---

## 4. Preprocesamiento de los datos

El preprocesamiento se realizó sobre una **copia de seguridad** del dataset, con el fin de no alterar los archivos originales. Las etapas fueron las siguientes:

| Etapa | Decisión aplicada | Resultado |
| :--- | :--- | :--- |
| **Copia y limpieza** | Reconstrucción de `copy/` desde `dataset/` y eliminación de archivos con extensiones no válidas. | 0 archivos inválidos; dataset original intacto. |
| **Balanceo de train** | Recorte de cada clase de `seg_train` a la cantidad de la clase minoritaria. | 2.191 imágenes por clase; 888 imágenes eliminadas. |
| **Redimensionamiento** | Transformación de 150×150 a 64×64 con `image_size=(64, 64)`. | De 67.500 a 12.288 valores por imagen (82 % menos datos). |
| **Normalización** | División de cada píxel entre 255 para llevarlo al rango `[0, 1]`. | Una sola normalización, sin duplicarla dentro del modelo. |
| **Etiquetado** | Asignación automática de enteros según el orden alfabético de las carpetas. | 0: `buildings`, 1: `forest`, 2: `glacier`, 3: `mountain`, 4: `sea`, 5: `street`. |

El conjunto `seg_test` **no se recorta ni se aumenta**: conserva sus 3.000 imágenes originales para que la evaluación final refleje el desempeño sobre datos reales. La normalización se aplica una sola vez: `ToTensor()` en entrenamiento y `Rescaling(1./255)` en validación/test. Por eso la CNN no incluye una capa `Rescaling` interna, lo que evita dividir dos veces por 255.

---

## 5. Particionamiento de datos

El proyecto utiliza tres particiones funcionales:

| Conjunto | Composición | Imágenes | Uso |
| :--- | :--- | ---: | :--- |
| **Entrenamiento** | `seg_train` equilibrado + copias con perspectiva | 13.146 + 1.974 = **15.120** | Ajuste de pesos. Cada clase queda con 2.520 imágenes. |
| **Validación interna del tuner** | 12 % del `seg_train` real, separado por archivo antes del aumento | ≈ 12 % | Selección de hiperparámetros, sin fuga de datos. |
| **Validación / Test final** | `seg_test` original, sin recortar ni aumentar | **3.000** | Monitoreo época a época y examen final. |

El conjunto de entrenamiento se procesa en **473 lotes de 32 imágenes**; el test, en **94 lotes**. La semilla `42` fija el orden de las particiones y de las transformaciones. Es importante señalar que **no existe un tercer conjunto independiente**: `seg_test` se utiliza como validación durante el entrenamiento y como examen final, pero nunca se ajustan pesos con él. La validación interna del buscador se toma únicamente del `seg_train` real, sin copias de perspectiva, para evitar fuga de información.

---

## 6. Enriquecimiento de los datos

El enriquecimiento combina dos técnicas complementarias y se aplica **solo al entrenamiento**:

### 6.1 Perspectiva con Augmentor

Se generan **329 copias por clase** (15 % de 2.191) con `probability=0.5`, almacenadas en `copy/.../seg_train_perspectiva`. La cantidad es idéntica para todas las clases, de modo que cada una queda con **2.520 imágenes** de entrenamiento. La magnitud del `skew` es class-aware: `0.03` en `buildings` y `street`, y `0.05` en el resto.

### 6.2 Transformaciones con PyTorch

Las transformaciones se aplican al vuelo en cada época, conservando la forma `64×64×3`. Todas las clases reciben flip horizontal (50 %) y `RandomAffine` leve (±10°, ±2 % de traslación y escala 0.95–1.05). Luego se aplican reglas por clase:

| Clases | Reglas aplicadas | Justificación |
| :--- | :--- | :--- |
| `buildings`, `street` | Sin flip vertical, sin escala de grises y sin rotaciones de 90°/180°/270°. | Preservar la geometría urbana y el color. |
| `glacier`, `sea` | Sin escala de grises; flip vertical (5 %) y rotación de 90° (10 %). | El azul y el blanco son pistas clave para separarlas. |
| `forest`, `mountain` | Flip vertical (5 %), escala de grises (5 %) y rotación de 90° (10 %). | Son patrones más robustos a la orientación. |

El modelo **no incluye** capas `RandomFlip`, `RandomRotation`, `RandomZoom` ni `RandomContrast`, y tampoco una capa `Rescaling` interna. Así se evita el doble aumento y la doble normalización, y la validación refleja fielmente el tipo de dato que verá el modelo en producción.

---

## 7. Construcción del modelo

La CNN es una red **híbrida y desacoplada**: conserva la estructura bidimensional de la imagen, extrae patrones locales mediante convoluciones y reduce la dimensionalidad antes de clasificar. La arquitectura final, obtenida con los mejores hiperparámetros de la búsqueda bayesiana, es la siguiente:

<p align="center">
  <img src="imagenes_readme/ModeloDiagrama.png" alt="Diagrama de la arquitectura CNN" width="900">
</p>
<p align="center"><em>Figura 1. Arquitectura de la CNN híbrida utilizada en el proyecto.</em></p>

> El diagrama resume la organización de los bloques. Los valores finales de filtros y dropout, obtenidos con la búsqueda bayesiana, se detallan en la tabla siguiente.

| Bloque | Capas | Salida |
| :--- | :--- | :--- |
| **Entrada** | Imagen RGB de 64×64 | `64×64×3` |
| **Bloque 1** | `Conv2D(32)` + `BatchNorm` + `ReLU` + `MaxPooling2D` | `32×32×32` |
| **Bloque 2** | `Conv2D(96)` + `BatchNorm` + `ReLU` + `MaxPooling2D` | `16×16×96` |
| **Bloque 3** | `SeparableConv2D(128)` + `BatchNorm` + `ReLU` + `MaxPooling2D` + `SpatialDropout2D(0.15)` | `8×8×128` |
| **Bloque 4** | `SeparableConv2D(256)` + `BatchNorm` + `ReLU` + `MaxPooling2D` | `4×4×256` |
| **Cabeza** | `GlobalAveragePooling2D` → `Dense(128)` + `BatchNorm` + `ReLU` + `Dropout(0.5)` | 128 |
| **Salida** | `Dense(6, softmax)` | 6 clases |

**Decisiones de diseño:**

- **`SeparableConv2D`** en los bloques profundos: separa el filtrado espacial del mezclado de canales, reduce parámetros y disminuye el sobreajuste.
- **`GlobalAveragePooling2D`** en lugar de `Flatten`: evita convertir `4×4×256` en 4.096 valores y reduce el riesgo de memorización.
- **`BatchNormalization`** después de cada convolución y de la capa densa: estabiliza las activaciones y acelera la convergencia.
- **`SpatialDropout2D(0.15)` y `Dropout(0.5)`**: regularizan mapas completos y la cabeza densa, respectivamente.
- **Sin aumento ni normalización internos**: ambas operaciones ya ocurren en `tf.data`.

El modelo final tiene **111.686 parámetros** (~112 mil), aproximadamente **58 veces menos** que el MLP histórico de ~6,46 millones. Esta reducción mantiene la capacidad de extracción de características y hace viable el entrenamiento en CPU.

---

## 8. Optimizador bayesiano

La búsqueda de hiperparámetros se realizó con **`BayesianOptimization`** de Keras Tuner. El algoritmo construye un modelo probabilístico del desempeño y selecciona la siguiente combinación con base en las pruebas anteriores, a diferencia de `RandomSearch`, que no aprende de los resultados previos. El objetivo fue minimizar **`val_loss`**.

### 8.1 Espacio de búsqueda

| Hiperparámetro | Valores evaluados |
| :--- | :--- |
| `filtros_1` / `filtros_2` | 32/48/64 y 64/96/128 |
| `filtros_3` / `filtros_4` | 128/192/256 y 256/384 |
| `neuronas_densas` | 128 / 192 / 256 |
| `dropout_espacial` | 0.10 / 0.15 / 0.20 |
| `dropout_denso` | 0.30 / 0.40 / 0.50 |
| `learning_rate` | `[3e-4, 7e-4]` en escala logarítmica |
| `weight_decay` | `[1e-5, 3e-4]` en escala logarítmica |

### 8.2 Configuración final

| Hiperparámetro | Mejor valor |
| :--- | :---: |
| Filtros `Conv2D` / `SeparableConv2D` | 32 / 96 / 128 / 256 |
| Neuronas de la capa densa | 128 |
| Dropout espacial / denso | 0.15 / 0.50 |
| Learning rate (`AdamW`) | 4,77 × 10⁻⁴ |
| Weight decay | 1,33 × 10⁻⁴ |

La corrida guardada utilizó **7 trials**, una ejecución por trial y hasta **15 épocas**, con un tiempo total de **40 minutos 54 segundos** en CPU y un mejor `val_loss` de **0,5762** durante la búsqueda. La configuración completa prevista permite 35 trials × 2 ejecuciones y 30 épocas, pero se redujo el presupuesto para que la búsqueda terminara en un tiempo razonable. La validación interna se separó por archivo desde `seg_train` con un 12 % para validación y `seed=42`; `seg_test` no participó en la selección de hiperparámetros.

Con `max_trials=7` y `num_initial_points=10`, la corrida se apoyó en los puntos iniciales aleatorios —reproducibles gracias a `seed=42`—, por lo que la exploración fue acotada y no alcanzó a explotar plenamente el modelo probabilístico. Aun así, la mejor combinación encontrada se usó para entrenar el modelo final.

El optimizador del modelo es **`AdamW`**, que ajusta los pesos de la CNN dentro de cada prueba. No debe confundirse con el algoritmo de búsqueda: `BayesianOptimization` decide qué hiperparámetros probar; `AdamW` entrena la red.

---

## 9. Resultados

### 9.1 Métricas globales en test

La evaluación final se realizó sobre las **3.000 imágenes de `seg_test`**, sin aumento y sin ajuste de pesos:

| Métrica | Valor |
| :--- | :---: |
| **Test Accuracy** | **0,8907 (89,07 %)** |
| **Test Loss** | **0,3665** |
| **Precision macro** | 0,89 |
| **Recall macro** | 0,89 |
| **F1 macro** | **0,89** |
| **F1 weighted** | 0,89 |

### 9.2 Reporte por clase

| Clase | Precision | Recall | F1-score | Soporte |
| :--- | :---: | :---: | :---: | ---: |
| `buildings` | 0,89 | 0,88 | 0,88 | 437 |
| `forest` | 0,96 | 0,98 | **0,97** | 474 |
| `glacier` | 0,87 | 0,82 | 0,84 | 553 |
| `mountain` | 0,83 | 0,85 | 0,84 | 525 |
| `sea` | 0,87 | 0,93 | 0,90 | 510 |
| `street` | 0,93 | 0,90 | 0,91 | 501 |

La clase con mejor desempeño fue `forest` (F1 = 0,97), seguida por `street` (0,91) y `sea` (0,90). Las más difíciles fueron `glacier` y `mountain` (F1 = 0,84 cada una), debido a la similitud de tonos, texturas y formas.

### 9.3 Comportamiento del entrenamiento

- **Épocas ejecutadas:** 50. `EarlyStopping` no se activó.
- **Mejor `val_loss`:** 0,3665 en la época 47; se restauraron los pesos de esa época.
- **Última época (50):** accuracy de 0,8809 en entrenamiento y 0,8873 en validación; loss de 0,3751 y 0,3683, respectivamente.
- **Modelo restaurado (época 47):** accuracy de validación de 0,8907 y `val_loss` de 0,3665.
- **Brecha train/validación:** 0,64 %.
- **Brecha train/test:** 0,98 %.
- **Tiempo promedio por época:** aproximadamente 74 segundos en CPU.

### 9.4 Cumplimiento de KPIs

| KPI | Meta | Resultado | Estado |
| :--- | :---: | :---: | :---: |
| Test Accuracy | > 80,00 % | **89,07 %** | Cumplido |
| Brecha Train/Test | ≤ 5,00 % | **0,98 %** | Cumplido |
| Macro-F1 | ≥ 0,70 | **0,89** | Cumplido |
| Test Loss | < 1,0000 | **0,3665** | Cumplido |
| Tiempo por época | < 120 s | **≈ 74 s** | Cumplido |

### 9.5 Comparación con el modelo anterior

| Métrica (test = 3.000) | Modelo anterior | CNN actual | Diferencia |
| :--- | :---: | :---: | :---: |
| Test Loss | 0,4850 | **0,3665** | −0,1185 (−24,4 %) |
| Test Accuracy | 0,8450 | **0,8907** | +4,57 puntos porcentuales |
| F1 Macro | 0,8456 | **0,8900** | +0,0444 |
| F1 Weighted | 0,8440 | **0,8900** | +0,0460 |
| Peor clase (F1) | `mountain` (0,79) | `glacier` / `mountain` (0,84) | +0,05 |

La mejora más relevante está en la **pérdida**: una reducción del 24,4 % indica predicciones mejor calibradas y menos errores graves, incluso cuando la exactitud ya era competitiva en el modelo anterior.

---

## 10. Gráficos de desempeño

<p align="center">
  <img src="imagenes_readme/grficosDesempe%C3%B1o.png" alt="Curvas de accuracy y loss durante el entrenamiento" width="900">
</p>
<p align="center"><em>Figura 2. Evolución de la exactitud y de la pérdida en entrenamiento y validación.</em></p>

Las curvas muestran una convergencia estable a lo largo de las 50 épocas. La exactitud de entrenamiento asciende de forma sostenida y la de validación la acompaña, llegando incluso a superarla ligeramente al final (0,8873 frente a 0,8809). La pérdida desciende en ambos conjuntos y se mantiene cerca de su mínimo, sin señales de sobreajuste ni de subajuste.

El callback `ReduceLROnPlateau` redujo la tasa de aprendizaje en las mesetas (hasta aproximadamente 2,98 × 10⁻⁵), lo que permitió un ajuste fino en las últimas épocas. La línea punteada marca la época 47 como el mejor `val_loss` (0,3665). La brecha train/validación de **0,64 %** está muy por debajo del límite del 5 %.

---

## 11. Matriz de confusión

<p align="center">
  <img src="imagenes_readme/MatrizConfusi%C3%B3n.png" alt="Matriz de confusión del modelo CNN" width="750">
</p>
<p align="center"><em>Figura 3. Matriz de confusión sobre las 3.000 imágenes de test.</em></p>

La diagonal principal concentra la mayor parte de las predicciones, lo que confirma un aprendizaje sólido clase por clase. Los aciertos por categoría fueron:

| Clase | Aciertos | Precisión | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `forest` | 465 / 474 | 0,96 | 0,98 | 0,97 |
| `street` | 450 / 501 | 0,93 | 0,90 | 0,91 |
| `sea` | 475 / 510 | 0,87 | 0,93 | 0,90 |
| `buildings` | 386 / 437 | 0,89 | 0,88 | 0,88 |
| `mountain` | 445 / 525 | 0,83 | 0,85 | 0,84 |
| `glacier` | 451 / 553 | 0,87 | 0,82 | 0,84 |

Las confusiones se concentran en pares visualmente similares:

- **`glacier` ↔ `sea` / `mountain`**: comparten tonos azulados, blancos, nieve y formas de roca.
- **`buildings` ↔ `street`**: ambas presentan grises, líneas rectas y estructuras urbanas.

La clase más sólida es `forest`, con un recall de **0,98**: su color verde dominante la hace fácil de separar. Las clases con mayor dificultad son `glacier` y `mountain`, cuyas formas y paletas se solapan con otros entornos naturales.

---

## 12. Auditoría de imágenes para prevenir sesgo

<p align="center">
  <img src="imagenes_readme/auditoriaDestribucion.png" alt="Distribución de imágenes por clase y origen" width="900">
</p>
<p align="center"><em>Figura 4. Auditoría de la distribución de muestras por clase y origen.</em></p>

La auditoría verifica que el modelo no favorezca a una clase por tener más archivos. Se contaron las imágenes reales, las copias sintéticas y el conjunto de test empleado en la evaluación:

| Origen | Total | Mínimo por clase | Máximo por clase | Ratio máx./mín. |
| :--- | ---: | ---: | ---: | :---: |
| **Train total** | 15.120 | 2.520 | 2.520 | **1,00** |
| **Train real balanceado** | 13.146 | 2.191 | 2.191 | **1,00** |
| **Perspectiva (Augmentor)** | 1.974 | 329 | 329 | **1,00** |
| **Test real** | 3.000 | 437 | 553 | 1,27 |

Los tres orígenes de entrenamiento tienen un ratio de **1,00**, lo que confirma que las seis clases reciben exactamente la misma cantidad de ejemplos. El test conserva su distribución original (ratio 1,27) porque no se utiliza para ajustar pesos; para no ocultar diferencias, la evaluación reporta precision, recall y F1 por clase, además del macro-F1.

La auditoría también revisa el sesgo del modelo mediante el accuracy por clase:

| Clase | Accuracy |
| :--- | :---: |
| `glacier` | 0,8156 |
| `mountain` | 0,8476 |
| `buildings` | 0,8833 |
| `street` | 0,8982 |
| `sea` | 0,9314 |
| `forest` | 0,9810 |

No se observa una clase abandonada: todas superan el 81 % de acierto. Las menores precisiones en `glacier` y `mountain` se explican por su similitud visual con otros paisajes naturales, no por falta de muestras.

---

## 13. Conclusiones

El proyecto cumplió todos los KPIs definidos. La CNN final alcanzó **89,07 % de accuracy**, **0,89 de macro-F1** y **0,3665 de pérdida** en el conjunto de prueba, con una brecha train/validación de **0,64 %** y una brecha train/test de **0,98 %**. El entrenamiento se completó en 50 épocas y aproximadamente 74 segundos por época en CPU.

Los factores que explican el resultado son:

1. **Equilibrio de clases:** el recorte de `seg_train` a 2.191 imágenes por clase y la generación de 329 copias de perspectiva por clase eliminaron el sesgo por cantidad de archivos.
2. **Aumento class-aware:** las transformaciones respetaron las pistas visuales críticas de cada categoría, evitando borrar el color en `sea`/`glacier` o deformar la geometría en `buildings`/`street`.
3. **Arquitectura adecuada:** la combinación de `Conv2D`, `SeparableConv2D` y `GlobalAveragePooling2D` extrae patrones locales con un costo paramétrico mucho menor que el MLP.
4. **Búsqueda bayesiana:** la optimización de filtros, neuronas, dropout y tasa de aprendizaje permitió encontrar una configuración mejor calibrada.
5. **Auditoría:** la revisión de la distribución por clase y del accuracy por categoría permitió verificar que el desempeño no depende de una clase mayoritaria.

La comparación con el modelo anterior muestra una mejora de **+4,57 puntos porcentuales** en accuracy y una reducción del **24,4 %** en la pérdida, lo que confirma que la CNN es más precisa y, sobre todo, mejor calibrada.

**Limitaciones y trabajo futuro:**

- `glacier` y `mountain` siguen siendo las clases más difíciles por su similitud visual.
- El dataset puede tener un sesgo geográfico y cultural, ya que las imágenes provienen de fuentes de Internet y no cubren por igual todos los paisajes del mundo; el rendimiento podría disminuir en regiones subrepresentadas.
- El test conserva una distribución ligeramente desigual; futuras versiones podrían reportar intervalos de confianza por clase.
- El entrenamiento está optimizado para CPU; con GPU se podría ampliar la búsqueda de hiperparámetros y el número de épocas.
- Como trabajo futuro se propone incorporar técnicas de explicabilidad (por ejemplo, Grad-CAM), validación cruzada y un conjunto de validación independiente.

Este repositorio tiene fines **exclusivamente académicos**. El modelo no debe utilizarse para inferir ubicaciones exactas, rastrear personas ni tomar decisiones comerciales sin una evaluación adicional.

---

## Documentación de referencia

- [Notebook(CnnEv3).ipynb](Notebook%28CnnEv3%29.ipynb): notebook principal con el desarrollo completo.
- [Construcción de un modelo CNN.pdf](documentos/Construcci%C3%B3n%20de%20un%20modelo%20CNN.pdf): presentación técnica y resultados.
- [Guion para video: Modelo CNN.docx](documentos/Guion_para_video_Modelo_CNN.docx): guion de exposición.
- `COMO_USAR.md`: instrucciones de ejecución y mantenimiento del entorno.
- `requirements.txt`: dependencias del proyecto.
- Intel Image Classification: dataset público utilizado con fines académicos.
