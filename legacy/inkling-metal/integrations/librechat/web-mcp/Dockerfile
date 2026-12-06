FROM python:3.12-slim

RUN pip install --no-cache-dir \
    "mcp>=1.9.0" \
    uvicorn \
    ddgs \
    httpx \
    beautifulsoup4 \
    lxml

RUN useradd -m -u 1000 webrunner

WORKDIR /app
COPY server.py /app/server.py
RUN chown -R webrunner:webrunner /app

USER webrunner
EXPOSE 8096
CMD ["python3", "/app/server.py"]
