"""TBIO connector for Claude (MCP server, runs on Railway).

Settings (Railway -> Variables):
  TBIO_API_KEY   your tbio key (sk-tbio-...)            required
  SECRET_PATH    a long random word only you know        required
                 Claude connector URL = https://<app>.up.railway.app/<SECRET_PATH>/mcp
"""
import os

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

BASE_URL = os.environ.get("TBIO_BASE_URL", "https://chat.tbio.ai/v1").rstrip("/")
API_KEY = os.environ.get("TBIO_API_KEY", "")
SECRET = os.environ.get("SECRET_PATH", "").strip("/")
MODELS = ["tobe-large", "tobe-mini", "tobe-vision"]

if not SECRET:
    raise SystemExit("Set SECRET_PATH in Railway Variables before starting.")

mcp = FastMCP(
    "tbio",
    instructions="Send prompts to TBIO AI models (tobe-large, tobe-mini, tobe-vision) and return their replies.",
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8000")),
    streamable_http_path=f"/{SECRET}/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


def _headers() -> dict:
    if not API_KEY:
        raise RuntimeError("TBIO_API_KEY is not set in Railway Variables.")
    return {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


@mcp.tool()
async def ask_tbio(
    prompt: str,
    model: str = "tobe-large",
    system: str = "",
    image_url: str = "",
    temperature: float = 0.7,
) -> str:
    """Send a prompt to TBIO AI and return its answer.

    prompt: what to ask TBIO.
    model: tobe-large (best), tobe-mini (fast, cheap) or tobe-vision (for images).
    system: optional instructions for how TBIO should behave.
    image_url: optional public image link (use with tobe-vision).
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    if image_url:
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    else:
        content = prompt
    messages.append({"role": "user", "content": content})

    payload = {"model": model, "messages": messages, "temperature": temperature}
    async with httpx.AsyncClient(timeout=180) as client:
        r = await client.post(f"{BASE_URL}/chat/completions", headers=_headers(), json=payload)
    if r.status_code != 200:
        return f"TBIO error {r.status_code}: {r.text[:800]}"
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"] or "(empty reply)"
    except (KeyError, IndexError):
        return f"Unexpected TBIO reply: {str(data)[:800]}"


@mcp.tool()
async def tbio_models() -> str:
    """List the models your TBIO key can use (also a quick test that the key works)."""
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(f"{BASE_URL}/models", headers=_headers())
    if r.status_code != 200:
        return f"TBIO error {r.status_code}: {r.text[:500]}. Known models: {', '.join(MODELS)}"
    ids = [m.get("id", "?") for m in r.json().get("data", [])]
    return "Available models: " + (", ".join(ids) if ids else ", ".join(MODELS))


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
