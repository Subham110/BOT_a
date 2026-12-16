import ipaddress
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from app.agents.guardrails import wrap_untrusted_text
from app.ingestion.cleaner import clean_and_scan_text
from app.tools.registry import ToolSpec


class PageReadArgs(BaseModel):
    url: str = Field(min_length=8, max_length=1024)
    max_chars: int = Field(default=5000, ge=500, le=12000)


def _assert_safe_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only valid http/https URLs are permitted.")

    hostname = parsed.hostname
    if hostname.lower() in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        raise ValueError("Access to local or loopback addresses is blocked.")

    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname: {hostname}") from exc

    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
        ):
            raise ValueError("Access to private or internal network addresses is blocked.")
    return url


async def read_web_page(url: str, max_chars: int = 5000) -> dict[str, str | bool]:
    safe_url = _assert_safe_public_url(url)
    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, max_redirects=3) as client:
        resp = await client.get(safe_url, headers={"User-Agent": "BOT-A-ResearchAgent/1.0"})
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            raise ValueError(f"Unsupported page content type: {content_type}")

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
            tag.decompose()
        title = (soup.title.string.strip() if soup.title and soup.title.string else "")[:200]
        text = soup.get_text(separator="\n", strip=True)
        cleaned, flagged = clean_and_scan_text(text)
        excerpt = cleaned[:max_chars]
        return {
            "url": str(resp.url),
            "title": title,
            "injection_flagged": flagged,
            "content": wrap_untrusted_text(str(resp.url), excerpt, title),
        }


def make_page_reader_tool() -> ToolSpec:
    async def _run(args: PageReadArgs) -> dict[str, str | bool]:
        return await read_web_page(args.url, max_chars=args.max_chars)

    return ToolSpec(
        name="read_web_page",
        description="Safely fetch and extract readable text from a public http/https URL.",
        args_schema=PageReadArgs,
        handler=_run,
        allowed_domains=("all",),
        timeout_seconds=18.0,
    )
