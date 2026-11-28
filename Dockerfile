# Entorno rápido y reproducible para PresentacionFusionada.ipynb
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Solo se copia requirements.txt. El dataset y models/ se montan en runtime,
# así el build no copia ni chown-ea cientos de MB.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Usuario no root con el mismo UID que tu usuario de Linux (1000),
# para poder guardar el notebook montado desde el host sin permisos raros.
RUN useradd --create-home --uid 1000 dev
USER dev

COPY --chown=dev:dev PresentacionFusionada.ipynb ./

EXPOSE 8888

# Jupyter Lab con token fijo (solo desarrollo local).
# OJO: en formato JSON no hay shell, por eso NO se escriben comillas alrededor del token.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/app", "--IdentityProvider.token=paisajes"]
