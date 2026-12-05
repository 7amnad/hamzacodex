"""TBIO connector for Claude (MCP server, runs on Railway).

Settings (Railway -> Variables):
  TBIO_API_KEY      your tbio key (sk-tbio-...)                       required
  SECRET_PATH       a long random word only you know                   required
                    Claude connector URL = https://<app>.up.railway.app/<SECRET_PATH>/mcp
  FILES_DIR         where pictures are saved (default ./files).        optional
                    Add a Railway Volume mounted at /data and set FILES_DIR=/data
                    so pictures survive redeploys.
  PUBLIC_URL        https://<app>.up.railway.app (filled automatically on Railway)
  TBIO_IMAGE_MODEL  model used for making/editing pictures (default tobe-vision)

Privacy: pictures never pass through Claude. You upload a photo at
  https://<app>.up.railway.app/<SECRET_PATH>/upload
and give Claude only the link. Pictures tbio sends back are saved as files on
this server and Claude only receives a download link, never the image itself.
"""
import base64
import mimetypes
import os
import re
import secrets
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse

BASE_URL = os.environ.get("TBIO_BASE_URL", "https://chat.tbio.ai/v1").rstrip("/")
API_KEY = os.environ.get("TBIO_API_KEY", "")
SECRET = os.environ.get("SECRET_PATH", "").strip("/")
MODELS = ["tobe-large", "tobe-mini", "tobe-vision"]
IMAGE_MODEL = os.environ.get("TBIO_IMAGE_MODEL", "tobe-vision")
FILES_DIR = Path(os.environ.get("FILES_DIR", "files"))
MAX_UPLOAD = 20 * 1024 * 1024  # 20 MB

if not SECRET:
    raise SystemExit("Set SECRET_PATH in Railway Variables before starting.")

FILES_DIR.mkdir(parents=True, exist_ok=True)


def _public_base() -> str:
    url = os.environ.get("PUBLIC_URL", "").rstrip("/")
    if url:
        return url
    domain = os.environ.get("RAILWAY_PUBLIC_DOMAIN", "")
    if domain:
        return f"https://{domain}"
    return f"http://localhost:{os.environ.get('PORT', '8000')}"


FILES_PREFIX = f"/{SECRET}/files/"

mcp = FastMCP(
    "tbio",
    instructions=(
        "Send prompts to TBIO AI models (tobe-large, tobe-mini, tobe-vision) and return their replies. "
        "Pictures are private: they go in as links and come back only as download links. "
        "Never open, fetch, preview or describe those links; just hand them to the user."
    ),
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8000")),
    streamable_http_path=f"/{SECRET}/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


# ---------------------------------------------------------------- files ----

EXT_BY_MIME = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}


def _save_bytes(data: bytes, mime: str = "image/png") -> str:
    """Save bytes under an unguessable name; return its download link."""
    ext = EXT_BY_MIME.get(mime.split(";")[0].strip().lower(), ".png")
    name = secrets.token_urlsafe(24) + ext
    (FILES_DIR / name).write_bytes(data)
    return f"{_public_base()}{FILES_PREFIX}{name}"


def _local_file_for(url: str) -> Path | None:
    """If url points at a file stored on this server, return its path."""
    idx = url.find(FILES_PREFIX)
    if idx == -1:
        return None
    name = url[idx + len(FILES_PREFIX):].split("?")[0]
    if "/" in name or ".." in name:
        return None
    path = FILES_DIR / name
    return path if path.is_file() else None


def _to_sendable(url: str) -> str:
    """Our own stored files are sent to tbio as data URIs (tbio may not reach us)."""
    path = _local_file_for(url)
    if not path:
        return url
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


@mcp.custom_route(f"/{SECRET}/files/{{name}}", methods=["GET"])
async def get_file(request: Request):
    name = request.path_params["name"]
    if "/" in name or ".." in name or not (FILES_DIR / name).is_file():
        return PlainTextResponse("Not found", status_code=404)
    return FileResponse(FILES_DIR / name)


UPLOAD_PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>Upload</title><style>body{font-family:sans-serif;max-width:480px;margin:40px auto;padding:0 16px}
input,button{font-size:18px;margin:10px 0;width:100%}code{word-break:break-all;background:#eee;padding:6px;display:block}</style>
</head><body><h2>Upload a photo</h2>
<form method=post enctype=multipart/form-data><input type=file name=file accept="image/*" required>
<button>Upload</button></form>{{MSG}}</body></html>"""


def _page(msg: str) -> str:
    return UPLOAD_PAGE.replace("{{MSG}}", msg)


@mcp.custom_route(f"/{SECRET}/upload", methods=["GET", "POST"])
async def upload(request: Request):
    if request.method == "GET":
        return HTMLResponse(_page(""))
    form = await request.form()
    f = form.get("file")
    if f is None or not hasattr(f, "read"):
        return HTMLResponse(_page("<p>No file chosen.</p>"), status_code=400)
    data = await f.read()
    if len(data) > MAX_UPLOAD:
        return HTMLResponse(_page("<p>File is over 20 MB.</p>"), status_code=400)
    mime = f.content_type or mimetypes.guess_type(f.filename or "")[0] or "image/png"
    link = _save_bytes(data, mime)
    return HTMLResponse(_page(f"<p>Done. Copy this link and give it to Claude:</p><code>{link}</code>"))


# --------------------------------------------------------- image parsing ----

DATA_URI_RE = re.compile(r"data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)")


async def _store_image_ref(ref: str, client: httpx.AsyncClient) -> str:
    """Turn a data URI or remote image URL into a file on this server; return its link."""
    m = DATA_URI_RE.match(ref)
    if m:
        return _save_bytes(base64.b64decode(re.sub(r"\s", "", m.group(2))), m.group(1))
    if ref.startswith("http"):
        try:
            r = await client.get(ref, follow_redirects=True)
            if r.status_code == 200 and r.content:
                return _save_bytes(r.content, r.headers.get("content-type", "image/png"))
        except httpx.HTTPError:
            pass
        return ref  # could not copy it; give the original link
    # bare base64
    return _save_bytes(base64.b64decode(ref), "image/png")


def _collect_refs(obj, refs: list) -> None:
    """Find image references anywhere in a tbio reply."""
    if isinstance(obj, dict):
        if "b64_json" in obj and obj["b64_json"]:
            refs.append(obj["b64_json"])
        url = obj.get("url") if obj.get("type") in (None, "image", "image_url", "output_image") else None
        if isinstance(url, str) and (url.startswith("data:image") or obj.get("type")):
            refs.append(url)
        for k, v in obj.items():
            if k in ("b64_json", "url"):
                continue
            _collect_refs(v, refs)
    elif isinstance(obj, list):
        for v in obj:
            _collect_refs(v, refs)
    elif isinstance(obj, str):
        refs.extend(m.group(0) for m in DATA_URI_RE.finditer(obj))
        refs.extend(MD_IMAGE_RE.findall(obj))


def _scrub(text: str) -> str:
    """Remove image data from text so it never reaches Claude."""
    text = DATA_URI_RE.sub("[image saved as file]", text)
    return MD_IMAGE_RE.sub("[image saved as file]", text)


async def _links_from_reply(data) -> list[str]:
    refs: list = []
    _collect_refs(data, refs)
    seen, links = set(), []
    async with httpx.AsyncClient(timeout=60) as client:
        for ref in refs:
            if ref in seen:
                continue
            seen.add(ref)
            try:
                links.append(await _store_image_ref(ref, client))
            except Exception:  # noqa: BLE001
                continue
    return links


def _redact(obj):
    """Copy of a reply with image data cut out, for the raw/debug view."""
    if isinstance(obj, dict):
        return {k: ("[image data removed]" if k == "b64_json" else _redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact(v) for v in obj]
    if isinstance(obj, str):
        return _scrub(obj)[:2000]
    return obj


def _format(text: str, links: list[str]) -> str:
    out = text.strip()
    if links:
        out += "\n\nPictures (saved privately; give these links to the user, do not open them):\n"
        out += "\n".join(f"- {l}" for l in links)
    return out or "(empty reply)"


# ----------------------------------------------------------------- tools ----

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
    image_urls: list[str] | None = None,
    temperature: float = 0.7,
    raw: bool = False,
) -> str:
    """Send a prompt to TBIO AI and return its answer.

    prompt: what to ask TBIO.
    model: tobe-large (best), tobe-mini (fast, cheap) or tobe-vision (for pictures).
    system: optional instructions for how TBIO should behave.
    image_url / image_urls: picture links the user gave (e.g. from the upload page).
        Pass them through exactly as given. Do NOT open or look at them.
    raw: true to see tbio's raw reply (picture data removed) for troubleshooting.
    Any pictures tbio returns are saved on the server; only their links come back.
    """
    urls = [u for u in ([image_url] if image_url else []) + (image_urls or []) if u]
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    if urls:
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": _to_sendable(u)}} for u in urls
        ]
    else:
        content = prompt
    messages.append({"role": "user", "content": content})

    payload = {"model": model, "messages": messages, "temperature": temperature}
    async with httpx.AsyncClient(timeout=300) as client:
        r = await client.post(f"{BASE_URL}/chat/completions", headers=_headers(), json=payload)
    if r.status_code != 200:
        return f"TBIO error {r.status_code}: {_scrub(r.text[:800])}"
    data = r.json()
    links = await _links_from_reply(data)
    if raw:
        return _format(str(_redact(data))[:4000], links)
    try:
        msg = data["choices"][0]["message"]
        text = msg.get("content") or ""
        if isinstance(text, list):
            text = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
    except (KeyError, IndexError, TypeError):
        return _format(f"Unexpected TBIO reply: {str(_redact(data))[:800]}", links)
    return _format(_scrub(text), links)


@mcp.tool()
async def tbio_image(prompt: str, image_url: str = "", model: str = "", raw: bool = False) -> str:
    """Make a new picture, or edit one, with TBIO. Returns private download links only.

    prompt: what to make, or what to change.
    image_url: optional picture link to edit (from the user). Pass it through; do NOT open it.
    model: optional; defaults to the server's TBIO_IMAGE_MODEL.
    raw: true to see tbio's raw reply (picture data removed) for troubleshooting.
    """
    model = model or IMAGE_MODEL
    attempts = []
    async with httpx.AsyncClient(timeout=300) as client:
        if image_url:
            body = {"model": model, "prompt": prompt, "image": _to_sendable(image_url), "n": 1}
            r = await client.post(f"{BASE_URL}/images/edits", headers=_headers(), json=body)
        else:
            body = {"model": model, "prompt": prompt, "n": 1}
            r = await client.post(f"{BASE_URL}/images/generations", headers=_headers(), json=body)
        attempts.append(f"images endpoint: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            links = await _links_from_reply(data)
            if links:
                return _format("Done.", links) if not raw else _format(str(_redact(data))[:4000], links)

    # Fallback: ask through chat; some providers make pictures that way.
    reply = await ask_tbio(
        prompt=prompt, model=model, image_url=image_url, raw=raw,
        system="Create the requested image and return it as an image.",
    )
    if "Pictures (saved privately" in reply or raw:
        return reply
    return f"No picture came back ({'; '.join(attempts)}). tbio said: {reply[:800]}"


@mcp.tool()
async def tbio_models() -> str:
    """List the models your TBIO key can use (also a quick test that the key works)."""
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(f"{BASE_URL}/models", headers=_headers())
    if r.status_code != 200:
        return f"TBIO error {r.status_code}. Known models: {', '.join(MODELS)}"
    ids = [m.get("id", "?") for m in r.json().get("data", [])]
    return "Available models: " + (", ".join(ids) if ids else ", ".join(MODELS))


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
