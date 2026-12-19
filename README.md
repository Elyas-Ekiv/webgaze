# WebGaze

Multimodal deep learning for predicting where people look on a static desktop webpage.

ResNet reads the image, a small transformer reads layout/DOM regions, fusion draws the saliency map. SALICON pretrains the visual encoder, UEyes fine-tunes on webpages, FiWi is the held-out test.

## Setup

```powershell
$py = "$env:USERPROFILE\anaconda3\python.exe"
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m playwright install chromium
```

## Run

```powershell
$py = "$env:USERPROFILE\anaconda3\python.exe"
& $py -m src.data.download
& $py -m src.data.preprocess
& $py -m src.eda
& $py -m src.train --seeds 42,43,44
& $py -m src.train --no-pretrain --seeds 42,43,44 --models resnet_only,concat,attention
& $py -m src.evaluate
& $py -m src.runtime_eval
& $py -m src.report
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 — weights live in `models/best_multimodal_model.pth`.

The results panel asks an instruction model to turn the measured saliency drops into page edits. With no API set, it runs `Qwen/Qwen2.5-3B-Instruct` on CPU. Save an OpenAI key in the demo page under **OpenAI key**; it is stored in `data/explain_api.json` on the server and is not returned to the browser. In Dokploy the same file lives on the `webgaze-explain` volume. Environment variables `EXPLAIN_API_BASE`, `EXPLAIN_API_KEY`, and `EXPLAIN_MODEL` still override the saved key.

If you only changed DOM features: `python -m src.data.rebuild_struct` then retrain.

## Docker

CPU image for Dokploy. The first request writes an initialized demo checkpoint if `models/best_multimodal_model.pth` is not in the image, and the page draws the layout gaze map. Paste an OpenAI key in the page under **OpenAI key** for the screenshot write-up. That file is `data/explain_api.json`.

```powershell
docker compose up --build
```

### Dokploy (full backend + frontend)

Use a **Compose** application pointed at this branch. The image builds from `Dockerfile` (Python API + static UI). `docker-compose.yml` exposes container port **8000** internally — do not bind host `8000:8000`, or Dokploy will fight whatever else already owns that port.

1. Source: this repo + branch (Compose / GitHub).
2. Domain → service name **`attention`**, container port **`8000`**, path `/`.
3. Redeploy after changing the domain.
4. Keep the `webgaze-explain` volume (or mount `/app/data`) so a saved OpenAI key survives redeploys.

No env vars are required for the heatmap. Optional: `EXPLAIN_API_KEY`, `EXPLAIN_API_BASE=https://api.openai.com/v1`, `EXPLAIN_MODEL=gpt-4o-mini`. The footer FiWi scores stay the historical results. This image does not include the trained FiWi weights or the local Qwen model — it does **not** train on your server. Set `EXPLAIN_LOCAL=1` only on a machine that should download and run `Qwen/Qwen2.5-3B-Instruct` on CPU.

### MCP agents (Cursor / Claude / VS Code)

The same container serves **Streamable HTTP MCP** at `/mcp/`. Open the **Agents** section on the site for copy-paste configs.

Optional env:
- `WEBGAZE_PUBLIC_URL` — public origin used in the Agents panel (example `https://webgaze.example.com`)
- `MCP_API_TOKEN` — if set, clients must send `Authorization: Bearer <token>`

Optional static-only image: `Dockerfile.frontend` (nginx, port **80**) for UI-only demos without Torch/Playwright.
