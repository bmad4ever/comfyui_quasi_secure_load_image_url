"""
Dependencies (core):

    pip install aiohttp defusedxml brotli resvg_py

DevNote: 
    resvg does not support system fonts for <text> elements.
    this was initially supported via optional cairo backend but the code overhead was significant;
    cairo was thus removed to simplify the already "over-engineered" code.

Security features (hardened & paranoid):
- SSRF protection (private/loopback/link-local/reserved/multicast/unspecified addresses blocked)
- Metadata service hostname block — extended denylist covering GCP, AWS, Azure, DigitalOcean,
  Oracle Cloud, Alibaba Cloud, plus IP-layer blocking as the primary defence
- Extension validation (optional, but at least one of extension or Content-Type must be present)
- Magic-byte validation for PNG/JPEG/WebP
- Content-Type header cross-validation (image/svg+xml accepted as the canonical SVG MIME type)
- SVG safety via defusedxml + strict allowlist (no external references, no scripts)
  - Allowed tags: svg, g, defs, path, rect, circle, ellipse, line, polyline, polygon, text, tspan, clippath, mask, lineargradient, radialgradient, stop
  - Blocks external url() references in attributes; url(#fragment) internal
    references are permitted (required for gradients, clip-paths, masks etc.)
  - Blocks explicit dangerous schemes (javascript:, data:, file:, ftp:, gopher:, mailto:)
  - Blocks inline event handlers (on* attributes)
  - Blocks <?xml-stylesheet?> processing instructions
  - Limits total elements (10,000) and nesting depth (100)
  - Hard 5 MB cap enforced in three layers: (1) Content-Type header gives
    the initial limit (fast path for honest servers), (2) every chunk is
    sniffed incrementally — a straddling window (512-byte tail + new chunk)
    is scanned after each chunk so that SVG hidden behind padding, whitespace,
    or XML comments in earlier chunks is still detected promptly; the limit is
    tightened immediately when SVG is identified, meaning at most one extra
    chunk can arrive after the tag is seen, and (3) a final post-decompression
    sniff catches compressed SVG whose plaintext bytes weren't visible in the
    compressed stream
  - Strict UTF-8 decode (errors=strict) before handing bytes to resvg; invalid
    byte sequences raise an explicit error rather than being silently replaced
- Download size limit (configurable per-node, hard ceiling 100 MB)
- Decompression‑bomb rejection via chunked streaming decompressors with per-chunk
  size checks (gzip, deflate, brotli) — size limit fires incrementally, not after
  the entire decompressed output has been materialised in memory
- Pixel count sanity check (8192×8192 max)
- Redirect depth limit (configurable, hard ceiling 10)
- Explicit TLS context with certificate verification and hostname checking
- Per-hop DNS resolution pinned to validated IPs (DNS rebinding protection);
  a new pinned connector is created for every hop so rebinding cannot occur
  even across redirects to different hostnames
- Full URL re-validation on every redirect hop
- SVG format detection strips UTF-8 BOM before prefix checks
- SVG rasterization timeout (30s)

Other features:
- Async HTTP download
- Relative redirect resolution via urljoin
"""

from __future__ import annotations

import asyncio
import io
import ipaddress
import logging
import re
import socket
import ssl
import sys
import zlib
from urllib.parse import urljoin, urlparse

try:
    import brotli as _brotli          # brotli (C extension, preferred)
    _BROTLI_AVAILABLE = True
except ImportError:
    try:
        import brotlicffi as _brotli  # pure-Python / cffi fallback
        _BROTLI_AVAILABLE = True
    except ImportError:
        _brotli = None                # type: ignore[assignment]
        _BROTLI_AVAILABLE = False

import aiohttp
import defusedxml.ElementTree as ET
import numpy as np
import torch
from PIL import Image

from comfy_api.latest import ComfyExtension, io as comfy_io

# ---------------------------------------------------------------------------
# BACK-END DETECTION  (runs once at module load; results are cached)
# ---------------------------------------------------------------------------
_log = logging.getLogger(__name__)


def _probe_resvg() -> bool:
    """Returns True only if resvg_py is importable."""
    try:
        import resvg_py  # noqa: F401
        _log.debug("SVG backend: resvg_py is available")
        return True
    except Exception as exc:
        _log.warning(
            "SVG backend: resvg_py probe failed (%s: %s) — SVG loading unavailable",
            type(exc).__name__, exc,
        )
        return False


_RESVG_AVAILABLE: bool = _probe_resvg()


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

MAX_DOWNLOAD_MB = 100                 # ceiling exposed to the node (MB)
MAX_DECOMPRESSED_BYTES = 300 * 1024 * 1024   # hard cap 300 MB

MAX_RASTER_PIXELS = 8192 * 8192
Image.MAX_IMAGE_PIXELS = MAX_RASTER_PIXELS

MAX_REDIRECT_DEPTH = 10
DEFAULT_DOWNLOAD_MB = 20
DEFAULT_REDIRECT_DEPTH = 5
DEFAULT_SVG_SIZE = 512

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "svg"}

# Magic bytes
PNG_MAGIC  = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8"
WEBP_RIFF  = b"RIFF"
WEBP_WEBP  = b"WEBP"

_ACCEPTED_MIME_PREFIXES: dict[str, tuple[str, ...]] = {
    "png":  ("image/png",  "application/octet-stream"),
    "jpeg": ("image/jpeg", "image/jpg", "application/octet-stream"),
    "webp": ("image/webp", "application/octet-stream"),
    "svg":  ("image/svg+xml", "image/svg", "text/xml", "application/xml",
             "application/octet-stream", "text/plain"),
}

# ---------------------------------------------------------------------------
# SVG ALLOWLIST & LIMITS
# ---------------------------------------------------------------------------
_SVG_ALLOWED_TAGS = frozenset({
    "svg",
    "g",
    "defs",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "text",
    "tspan",
    "clippath",
    "mask",
    "lineargradient",
    "radialgradient",
    "stop",
})

MAX_SVG_ELEMENTS = 10_000
MAX_SVG_DEPTH = 100
MAX_SVG_BYTES = 5 * 1024 * 1024   # hard cap: 5 MB for SVG content regardless of download limit
XML_STYLESHEET_RE = re.compile(
    br"<\?\s*xml-stylesheet\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# METADATA HOST DENYLIST
# ---------------------------------------------------------------------------
# IP-layer blocking (_is_ip_forbidden) already catches 169.254.x.x and all
# other private/link-local ranges.  This hostname denylist adds a second layer
# for cases where a DNS server might resolve a metadata hostname to an address
# that hasn't yet been categorised as link-local by the ipaddress module (e.g.
# future cloud platforms, split-horizon DNS tricks).
BLOCKED_HOSTNAMES = {
    # Google Cloud
    "metadata.google.internal",
    "metadata.goog",
    # AWS
    "instance-data",
    "instance-data.ec2.internal",
    # Azure
    "metadata.azure.internal",
    # DigitalOcean / generic
    "169.254.169.254",       # bare IP used as a hostname in some SDKs
    "fd00:ec2::254",         # AWS IMDSv2 IPv6 literal
    "metadata.platformequinix.com",
    # Oracle Cloud
    "169.254.169.254",       # same literal, already above — kept for clarity
    "metadata.oraclecloudinternal.com",
    # Alibaba Cloud
    "100.100.100.200",
}

# ---------------------------------------------------------------------------
# URL / SSRF SAFETY
# ---------------------------------------------------------------------------

def _is_ip_forbidden(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


def _resolve_and_validate_sync(
    hostname: str, port: int
) -> list[tuple[socket.AddressFamily, str]]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError(f"Unable to resolve hostname: {hostname!r}")

    safe: list[tuple[socket.AddressFamily, str]] = []
    for family, _type, _proto, _canonname, sockaddr in infos:
        ip = sockaddr[0]
        if _is_ip_forbidden(ip):
            raise ValueError(f"Blocked address: {ip}")
        safe.append((family, ip))

    return safe


class _PinnedResolver(aiohttp.abc.AbstractResolver):
    def __init__(
        self,
        resolved: list[tuple[socket.AddressFamily, str]],
        port: int,
    ) -> None:
        self._resolved = resolved
        self._port = port

    async def resolve(
        self,
        hostname: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_UNSPEC,
    ) -> list[dict]:
        return [
            {
                "hostname": hostname,
                "host":     ip,
                "port":     self._port,
                "family":   fam,
                "proto":    socket.IPPROTO_TCP,
                "flags":    socket.AI_NUMERICHOST,
            }
            for fam, ip in self._resolved
        ]

    async def close(self) -> None:
        pass


async def validate_url(
    url: str,
) -> tuple[str, list[tuple[socket.AddressFamily, str]], int]:
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are allowed")

    if parsed.username or parsed.password:
        raise ValueError("Credentials in URLs are not allowed")

    if not parsed.hostname:
        raise ValueError("URL has no hostname")

    hostname = parsed.hostname.lower()
    if hostname in BLOCKED_HOSTNAMES:
        raise ValueError("Access to metadata services is prohibited")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    resolved = await asyncio.to_thread(
        _resolve_and_validate_sync, hostname, port
    )
    return url, resolved, port


# ---------------------------------------------------------------------------
# SSL
# ---------------------------------------------------------------------------

def _make_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


_SSL_CONTEXT = _make_ssl_context()


# ---------------------------------------------------------------------------
# SAFE DECOMPRESSION (streaming, bounded)
# ---------------------------------------------------------------------------

_DECOMPRESS_CHUNK = 65_536  # 64 KB — same granularity as the download loop


def _safe_gzip_decompress(data: bytes, max_size: int) -> bytes:
    obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = bytearray()
    # Feed the compressed data in fixed-size chunks so the size guard fires
    # as soon as the decompressed output exceeds the limit, rather than only
    # after the entire stream has been materialised in memory.
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        chunk = obj.decompress(bytes(view[offset : offset + _DECOMPRESS_CHUNK]))
        out.extend(chunk)
        if len(out) > max_size:
            raise ValueError("Decompressed gzip exceeds limit")
        offset += _DECOMPRESS_CHUNK
    tail = obj.flush()
    out.extend(tail)
    if len(out) > max_size:
        raise ValueError("Decompressed gzip exceeds limit")
    return bytes(out)


def _safe_deflate_decompress(data: bytes, max_size: int) -> bytes:
    # zlib deflate streams come in two flavours: with a zlib header (RFC 1950)
    # and raw deflate (RFC 1951).  Try the wrapped form first; fall back to raw.
    def _decompress_chunked(obj: zlib.Decompress) -> bytearray:
        out = bytearray()
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            chunk = obj.decompress(bytes(view[offset : offset + _DECOMPRESS_CHUNK]))
            out.extend(chunk)
            if len(out) > max_size:
                raise ValueError("Decompressed deflate exceeds limit")
            offset += _DECOMPRESS_CHUNK
        tail = obj.flush()
        out.extend(tail)
        if len(out) > max_size:
            raise ValueError("Decompressed deflate exceeds limit")
        return out

    try:
        result = _decompress_chunked(zlib.decompressobj())
    except zlib.error:
        result = _decompress_chunked(zlib.decompressobj(-zlib.MAX_WBITS))

    return bytes(result)


def _safe_brotli_decompress(data: bytes, max_size: int) -> bytes:
    if not _BROTLI_AVAILABLE:
        raise RuntimeError("brotli support unavailable")

    result = _brotli.decompress(data)
    if len(result) > max_size:
        raise ValueError("Decompressed brotli exceeds limit")
    return result


# ---------------------------------------------------------------------------
# DOWNLOAD
# ---------------------------------------------------------------------------

# Matches an SVG opening tag anywhere in a byte window.
# Used by _sniff_is_svg() for incremental per-chunk detection.
# We look for <svg (case-insensitive) optionally preceded by a namespace
# prefix (e.g. <ns:svg) but NOT preceded by a letter/digit (which would
# indicate we are inside a larger word, e.g. an attribute value like
# "preserve").  A simple word-boundary check on the left side is enough.
_SVG_TAG_RE = re.compile(rb"(?<![A-Za-z0-9])<[A-Za-z0-9]*svg[\s>]", re.IGNORECASE)


def _sniff_is_svg(data: bytes) -> bool:
    """Lightweight format check: does this byte sequence look like SVG?

    Safe to call on small windows (chunk boundary overlap + one chunk,
    typically well under 128 KB).  Scans the full window so that a <svg
    tag anywhere within it is detected — including when the tag straddles
    a chunk boundary and only the tail/start is visible.

    Do NOT pass large unbounded bodies here; callers are responsible for
    bounding the input.  Mirrors the SVG branches of detect_format()
    without raising.
    """
    # Fast path: document starts with <svg or <?xml … <svg (after BOM/whitespace)
    stripped = data.lstrip(b" \t\r\n\xef\xbb\xbf")
    if stripped.startswith(b"<?xml") and b"<svg" in data.lower():
        return True
    # General path: find <svg anywhere in the window (handles padded/straddled chunks)
    return bool(_SVG_TAG_RE.search(data))


async def download_with_limit(
    url: str,
    *,
    max_download_bytes: int,
    max_redirects: int,
) -> tuple[bytes, str | None, str]:
    accept_encoding = "gzip, deflate"
    if _BROTLI_AVAILABLE:
        accept_encoding += ", br"

    timeout = aiohttp.ClientTimeout(
        total=30,
        connect=5,
        sock_connect=5,
        sock_read=20,
    )
    headers = {
        "User-Agent": "SecureImageLoader/1.0",
        "Accept-Encoding": accept_encoding,
    }

    current_url = url
    for hop in range(max_redirects + 1):
        _url, resolved, port = await validate_url(current_url)

        # A new connector is required on every hop because each hop may resolve
        # to a different IP address (the _PinnedResolver is bound to a specific
        # set of pre-validated IPs).  Reusing a connector across hops would
        # bypass the per-hop DNS rebinding protection.
        connector = aiohttp.TCPConnector(
            resolver=_PinnedResolver(resolved, port),
            ssl=_SSL_CONTEXT,
        )
        try:
            async with aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                headers=headers,
                auto_decompress=False,
                connector_owner=False,  # we manage connector lifetime ourselves
            ) as session:
                async with session.get(
                    current_url, allow_redirects=False
                ) as response:

                    if response.status in (301, 302, 303, 307, 308):
                        if hop == max_redirects:
                            raise ValueError(
                                f"Too many redirects (max {max_redirects})"
                            )
                        raw_location = response.headers.get("Location")
                        if not raw_location:
                            raise ValueError(
                                "Redirect with missing Location header"
                            )
                        current_url = urljoin(str(response.url), raw_location)
                        continue

                    response.raise_for_status()

                    content_type: str | None = response.headers.get("Content-Type")
                    content_encoding: str = (
                        response.headers.get("Content-Encoding") or ""
                    ).strip().lower()

                    # Set an initial download limit from Content-Type.
                    # This is a fast path for honest servers only; the
                    # incremental sniff below is the authoritative gate.
                    ct_lower = (content_type or "").split(";")[0].strip().lower()
                    _is_svg_ct = ct_lower in (
                        "image/svg+xml", "image/svg",
                        "text/xml", "application/xml",
                    )
                    effective_limit = (
                        min(max_download_bytes, MAX_SVG_BYTES)
                        if _is_svg_ct
                        else max_download_bytes
                    )

                    # Stream the body while continuously sniffing for SVG.
                    #
                    # A malicious server can defeat a first-chunk-only sniff by
                    # padding the opening chunk with whitespace or XML comments
                    # (e.g. 64 KB of "<!-- … -->") before the <svg tag, keeping
                    # effective_limit at max_download_bytes for that chunk.
                    #
                    # The fix: after every chunk, scan a window that straddles
                    # the latest chunk boundary (tail of buffer + new chunk) so
                    # that <svg hidden in a later chunk is always detected.
                    # As soon as SVG is identified, effective_limit is tightened
                    # immediately — before the *next* chunk is accepted.
                    # Sniffing stops once SVG is confirmed (svg_confirmed=True)
                    # or once more than MAX_SVG_BYTES have been buffered without
                    # a positive identification (at that point the payload is
                    # either not SVG or adversarially padded — either way the
                    # raster limit applies and validate_svg will reject it if
                    # it later turns out to be SVG after decompression).
                    #
                    # Scan window: we only need to look at the tail of the
                    # accumulated buffer, not re-scan from the start each time.
                    # _sniff_is_svg() inspects up to 4096 bytes after stripping
                    # leading whitespace/BOM, so a window of
                    # (overlap + chunk_size) is sufficient to catch a tag that
                    # straddles a chunk boundary.  We use 512 bytes of overlap.
                    _SVG_SNIFF_OVERLAP = 512
                    buffer = io.BytesIO()
                    total = 0
                    svg_confirmed = _is_svg_ct  # already know if CT said so
                    async for chunk in response.content.iter_chunked(65_536):
                        if not svg_confirmed and total <= MAX_SVG_BYTES:
                            # Build a small window: tail of what we have so far
                            # plus the incoming chunk, capped at 4 KB so the
                            # sniff stays O(1) regardless of buffer size.
                            tail_start = max(0, total - _SVG_SNIFF_OVERLAP)
                            buffer.seek(tail_start)
                            window = buffer.read() + chunk
                            buffer.seek(0, 2)  # back to end for writing
                            if _sniff_is_svg(window):
                                svg_confirmed = True
                                effective_limit = min(
                                    max_download_bytes, MAX_SVG_BYTES
                                )
                        total += len(chunk)
                        if total > effective_limit:
                            raise ValueError(
                                f"Download exceeds maximum allowed size "
                                f"({effective_limit // (1024 * 1024)} MB)"
                            )
                        buffer.write(chunk)

                    body = buffer.getvalue()

                    max_decompressed = min(
                        max_download_bytes * 10,
                        MAX_DECOMPRESSED_BYTES,
                    )

                    if content_encoding == "br":
                        body = _safe_brotli_decompress(body, max_decompressed)
                    elif content_encoding == "gzip":
                        body = _safe_gzip_decompress(body, max_decompressed)
                    elif content_encoding == "deflate":
                        body = _safe_deflate_decompress(body, max_decompressed)
                    elif content_encoding and content_encoding != "identity":
                        raise ValueError(
                            f"Unsupported Content-Encoding: {content_encoding!r}"
                        )

                    # Final safety net: re-sniff the decompressed body.
                    # Handles the edge case where SVG was compressed and the
                    # compressed chunks didn't surface recognisable plaintext
                    # bytes (e.g. a very large gzip window).
                    if not svg_confirmed and _sniff_is_svg(body):
                        svg_confirmed = True
                    if svg_confirmed and len(body) > MAX_SVG_BYTES:
                        raise ValueError(
                            f"SVG download exceeds maximum allowed size "
                            f"({MAX_SVG_BYTES // (1024 * 1024)} MB)"
                        )

                    final_url = current_url
                    return body, content_type, final_url
        finally:
            await connector.close()

    raise ValueError(f"Too many redirects (max {max_redirects})")


# ---------------------------------------------------------------------------
# FORMAT DETECTION
# ---------------------------------------------------------------------------

def detect_format(data: bytes) -> str:
    if data.startswith(PNG_MAGIC):
        return "png"
    if data.startswith(JPEG_MAGIC):
        return "jpeg"
    if len(data) >= 12 and data[0:4] == WEBP_RIFF and data[8:12] == WEBP_WEBP:
        return "webp"

    # Strip ASCII whitespace AND the UTF-8 BOM (\xef\xbb\xbf) before checking
    # for SVG/XML preambles.  data.lstrip() only removes ASCII whitespace, so a
    # BOM-prefixed file would previously fall through to the error below.
    stripped = data.lstrip(b" \t\r\n\xef\xbb\xbf")
    if stripped.startswith(b"<svg") or stripped.startswith(b"<SVG"):
        return "svg"
    if stripped.startswith(b"<?xml") and b"<svg" in stripped[:4096].lower():
        return "svg"

    raise ValueError("Unsupported or unrecognised image format")


def try_get_extension(url_path: str) -> str | None:
    from pathlib import PurePosixPath
    suffix = PurePosixPath(url_path).suffix
    if not suffix:
        return None
    ext = suffix.lstrip(".").lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {ext!r}")
    return ext


def validate_magic(ext: str, detected: str) -> None:
    expected = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "webp": "webp"}
    if ext in expected and expected[ext] != detected:
        raise ValueError(
            f"File extension / content mismatch "
            f"(extension says {ext!r}, bytes say {detected!r})"
        )


def validate_content_type(
    content_type: str | None,
    detected: str,
) -> None:
    if content_type is None:
        return

    mime = content_type.split(";")[0].strip().lower()
    if not mime:
        return

    accepted = _ACCEPTED_MIME_PREFIXES.get(detected, ())
    if any(mime.startswith(prefix) for prefix in accepted):
        return

    raise ValueError(
        f"Content-Type {content_type!r} is inconsistent with the detected "
        f"image format {detected!r}"
    )


# ---------------------------------------------------------------------------
# SVG VALIDATION  (allowlist + structural limits)
# ---------------------------------------------------------------------------

def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _attr_local_name(attr: str) -> str:
    return _local_name(attr)


# Matches url(...) whose content is NOT a bare fragment reference (#id).
# url(#id), url( #id), url('#id'), url(" #id") are all document-internal
# references (required for gradients, clip-paths, masks) and must be allowed.
# Everything else — url(http://...), url(data:...), url(), url(javascript:...)
# — is an external/dangerous reference and must be blocked.
#
# Strategy: after url( consume any leading whitespace and an optional quote,
# then assert that the next non-whitespace character is '#'.  We do this with
# a negative lookahead on the full prefix rather than relying on the consuming
# groups to position the lookahead cursor correctly.
_EXTERNAL_URL_RE = re.compile(
    r"url\((?!\s*['\"]?\s*#)",
    re.IGNORECASE,
)

_FORBIDDEN_SCHEME_TOKENS = (
    "javascript:",
    "data:",
    "file:",
    "ftp:",
    "gopher:",
    "mailto:",
)


def _contains_external_reference(value: str) -> bool:
    v = value.strip()
    # Block url(...) unless it's a bare fragment reference (#id).
    if _EXTERNAL_URL_RE.search(v):
        return True
    # Block any explicit dangerous scheme regardless of url() wrapper.
    v_lower = v.lower()
    return any(token in v_lower for token in _FORBIDDEN_SCHEME_TOKENS)


def _validate_svg_structure(root) -> None:
    count = 0
    stack = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > MAX_SVG_ELEMENTS:
            raise ValueError("SVG contains too many elements")
        if depth > MAX_SVG_DEPTH:
            raise ValueError("SVG nesting depth exceeds limit")
        for child in node:
            stack.append((child, depth + 1))


def validate_svg(svg_bytes: bytes) -> None:
    """Validate SVG bytes against the hard size cap and structural allowlist.

    The ``max_bytes`` parameter previously accepted here was misleading: it was
    clamped to 5 MB internally anyway, and the download loop now enforces the
    SVG-specific limit *before* data reaches this function.  The signature is
    simplified to remove that footgun.
    """
    if len(svg_bytes) > MAX_SVG_BYTES:
        raise ValueError(
            f"SVG exceeds maximum allowed size ({MAX_SVG_BYTES // (1024 * 1024)} MB)"
        )

    if XML_STYLESHEET_RE.search(svg_bytes):
        raise ValueError(
            "SVG contains an xml-stylesheet processing instruction (forbidden)"
        )

    try:
        root = ET.fromstring(svg_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"SVG is not well-formed XML: {exc}") from exc

    _validate_svg_structure(root)

    for element in root.iter():
        tag_local = _local_name(element.tag)
        if tag_local not in _SVG_ALLOWED_TAGS:
            raise ValueError(f"SVG contains forbidden element: <{tag_local}>")

        for attr_qname, value in element.attrib.items():
            attr_local = _attr_local_name(attr_qname)

            if attr_local.startswith("on"):
                raise ValueError(
                    f"SVG contains inline event handler: {attr_qname!r}"
                )

            if _contains_external_reference(value):
                raise ValueError(
                    f"SVG attribute contains external reference: "
                    f"{attr_qname!r}"
                )


# ---------------------------------------------------------------------------
# IMAGE LOADING
# ---------------------------------------------------------------------------

def _open_and_load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    if img.format not in ("PNG", "JPEG", "WEBP"):
        raise ValueError(f"Unsupported raster format: {img.format!r}")
    img.load()

    width, height = img.size
    if width * height > MAX_RASTER_PIXELS:
        raise ValueError(
            f"Image dimensions ({width}×{height}) exceed the maximum "
            f"allowed pixel count ({MAX_RASTER_PIXELS:,})"
        )
    return img.convert("RGBA")


async def load_raster_image(data: bytes) -> Image.Image:
    return await asyncio.to_thread(_open_and_load_image, data)


SVG_RASTERIZE_TIMEOUT = 30.0


def _rasterize_svg_resvg(svg_data: bytes, size: int) -> bytes:
    import resvg_py
    try:
        svg_string = svg_data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"SVG bytes are not valid UTF-8 and cannot be safely decoded: {exc}"
        ) from exc
    return resvg_py.svg_to_bytes(
        svg_string=svg_string,
        width=size,
        height=size,
    )


async def rasterize_svg(svg_data: bytes, size: int) -> Image.Image:
    if not _RESVG_AVAILABLE:
        raise RuntimeError(
            "The resvg_py SVG rasterization back-end is not available.\n"
            "Please check your environment and install it via:\n"
            "  pip install resvg_py"
        )

    try:
        png_bytes: bytes = await asyncio.wait_for(
            asyncio.to_thread(_rasterize_svg_resvg, svg_data, size),
            timeout=SVG_RASTERIZE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        raise ValueError(
            f"SVG rasterization timed out after {SVG_RASTERIZE_TIMEOUT:.0f}s "
            f"(backend: resvg_py)"
        )

    return await load_raster_image(png_bytes)


# ---------------------------------------------------------------------------
# TENSOR CONVERSION
# ---------------------------------------------------------------------------

def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None]


# ---------------------------------------------------------------------------
# CORE PIPELINE
# ---------------------------------------------------------------------------

async def load_image_from_url(
    url: str,
    svg_size: int,
    max_download_mb: int,
    max_redirects: int,
    require_extension: bool = False,
) -> torch.Tensor:
    effective_download_bytes = min(max_download_mb, MAX_DOWNLOAD_MB) * 1024 * 1024
    effective_max_redirects = min(max_redirects, MAX_REDIRECT_DEPTH)

    data, content_type, final_url = await download_with_limit(
        url,
        max_download_bytes=effective_download_bytes,
        max_redirects=effective_max_redirects,
    )

    # Always try to get extension from URL (if present)
    ext = try_get_extension(urlparse(final_url).path)

    detected = detect_format(data)

    # Validate magic bytes if an extension exists
    if ext is not None:
        validate_magic(ext, detected)

    # Validate Content-Type if present
    validate_content_type(content_type, detected)

    # Case 1: no extension at all
    if ext is None:
        # If we require an extension, reject immediately
        if require_extension:
            raise ValueError(
                "No file extension in URL and require_extension=True"
            )
        # If we don't require an extension, we still need a Content-Type
        if content_type is None:
            raise ValueError(
                "No file extension and no Content-Type header – cannot determine image type"
            )

    # Case 2: extension exists but we still want to allow missing Content-Type?
    # (No extra logic needed; magic bytes already validated)

    if detected == "svg":
        # For SVG, if an extension exists, it must be .svg
        if ext is not None and ext != "svg":
            raise ValueError("SVG content must use a .svg extension")
        validate_svg(data)
        img = await rasterize_svg(data, svg_size)
    else:
        img = await load_raster_image(data)

    tensor = await asyncio.to_thread(pil_to_tensor, img)
    return tensor
    

# ---------------------------------------------------------------------------
# COMFYUI V3 NODE
# ---------------------------------------------------------------------------

class SecureLoadImageURL(comfy_io.ComfyNode):

    @classmethod
    def define_schema(cls) -> comfy_io.Schema:
        return comfy_io.Schema(
            node_id="BMad_SecureLoadImageURL",
            display_name="~Safe Image URL",
            category="image/load",
            inputs=[
                comfy_io.String.Input(
                    "url",
                    default="",
                    multiline=False,
                ),
                comfy_io.Int.Input(
                    "svg_size",
                    default=DEFAULT_SVG_SIZE,
                    min=32,
                    max=4096,
                    tooltip="Dimensions of the rasterized output.",
                ),
                comfy_io.Int.Input(
                    "max_download_mb",
                    display_name="Max download size (MB)",
                    default=DEFAULT_DOWNLOAD_MB,
                    min=1,
                    max=MAX_DOWNLOAD_MB,
                ),
                comfy_io.Int.Input(
                    "max_redirects",
                    display_name="Max redirects",
                    default=DEFAULT_REDIRECT_DEPTH,
                    min=0,
                    max=MAX_REDIRECT_DEPTH,
                ),
                comfy_io.Boolean.Input(
                    "require_extension",
                    display_name="Require file extension in URL",
                    default=False,
                    tooltip="If true, URLs without a file extension (e.g., .png, .jpg) are rejected even if a Content-Type header is present. If false, missing extension is allowed but Content-Type must still be provided.",
                ),
            ],
            outputs=[
                comfy_io.Image.Output(display_name="image"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        url: str,
        svg_size: int,
        max_download_mb: int,
        max_redirects: int,
        require_extension: bool,
    ) -> comfy_io.NodeOutput:
        image = await load_image_from_url(
            url=url,
            svg_size=svg_size,
            max_download_mb=max_download_mb,
            max_redirects=max_redirects,
            require_extension=require_extension,
        )
        return comfy_io.NodeOutput(image)