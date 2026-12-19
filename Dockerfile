FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GRIOT_DATA_DIR=/tmp/griot_data \
    PORT=7860

WORKDIR /app

RUN useradd -m -u 1000 griot && mkdir -p /tmp/griot_data && chown -R griot:griot /tmp/griot_data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=griot:griot src ./src
COPY --chown=griot:griot assets ./assets
COPY --chown=griot:griot notebooks ./notebooks
COPY --chown=griot:griot scripts ./scripts
COPY --chown=griot:griot pyproject.toml README.md ./

USER griot

EXPOSE 7860

CMD ["python", "scripts/launch_ui.py", "--host", "0.0.0.0", "--no-browser"]
