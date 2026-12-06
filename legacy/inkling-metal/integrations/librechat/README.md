# LibreChat + Inkling-2-Mini Local AI Stack

Drop-in templates for running **LibreChat** with `ink-server` (`inkling-metal`), featuring:
- **Adjustable Thinking Effort slider** (`none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`) + collapsible Thinking traces (`reasoning_content`) + true zero-thinking mode (`inkling-2-mini-nothink`)
- **KaTeX LaTeX rendering**, **Artifacts**, **Memories** (backed by zero-think `inkling-2-mini-nothink`), **Meilisearch**, **PDF/CSV/Excel uploads**, and **5 ready-to-use presets**
- **Sandboxed Python 3.12 MCP (`sandbox`)**: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `sympy`, `pillow`, `pypdf`, `openpyxl` with automatic inline chart capture (`ImageContent`)
- **Zero-API-Key Web Search & Reader MCP (`browse`)**: DuckDuckGo `search_web` + SSRF-safe `fetch_url`

## Quick Start
1. Start `ink-server` on your Apple Silicon Mac:
   ```bash
   ./inkling-metal/scripts/serve_inkling_metal.sh
   ```
2. Clone LibreChat and copy these files into its root directory:
   ```bash
   git clone https://github.com/danny-avila/LibreChat.git
   cp -r inkling-metal/integrations/librechat/* LibreChat/
   ```
3. In `LibreChat/librechat.yaml`, set `baseURL` to `http://host.docker.internal:8080/v1` (same machine) or your M1's LAN/Tailscale IP (`http://<m1-ip>:8080/v1`).
4. In `LibreChat/.env`, set `SEARCH=true`, a random `MEILI_MASTER_KEY`, and `SCHEDULES_SINGLE_PROCESS=true`.
5. Launch:
   ```bash
   cd LibreChat
   docker compose -f docker-compose.yml -f docker-compose.override.yml up -d --build
   ```
   Open `http://localhost:3080`.
