FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir \
    "mcp>=1.9.0" \
    numpy \
    pandas \
    matplotlib \
    seaborn \
    scipy \
    sympy \
    pillow \
    pypdf \
    openpyxl \
    tabulate

RUN useradd -m -u 1000 runner && mkdir -p /workspace && chown -R runner:runner /workspace
WORKDIR /app
COPY server.py /app/server.py
USER runner

EXPOSE 8095
CMD ["python3", "/app/server.py"]
