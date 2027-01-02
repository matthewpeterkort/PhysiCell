"""Fetch public PDFs identified by DOI. Run in the job's downloader container."""

import hashlib
import ipaddress
import json
import re
import secrets
import socket
import ssl
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import monotonic
from urllib.parse import quote, unquote, urljoin, urlsplit

DOI = re.compile(r"10\.\d{4,9}/[-._;()/:a-zA-Z0-9]{1,200}")
PDF_LIMIT = 32 * 1024**2
METADATA_LIMIT = 2 * 1024**2
DOWNLOAD_ERRORS = (OSError, ValueError, subprocess.SubprocessError)
METADATA_ERRORS = (*DOWNLOAD_ERRORS, KeyError, TypeError, AttributeError)
REDIRECTS = {"301", "302", "303", "307", "308"}


def public_destination(url):
    if len(url) > 2048 or not url.isascii() or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        raise ValueError("Invalid download URL")
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
            or parsed.port not in (None, 443)
            or not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host)
            or host.endswith((".local", ".internal", ".localhost", ".home.arpa"))):
        raise ValueError("Destination must be a public HTTPS hostname")
    # IPv4 avoids differences in how clients represent mapped IPv6 addresses.
    records = socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)
    addresses = {ipaddress.IPv4Address(row[4][0]) for row in records}
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
        raise ValueError("Destination resolved to a non-public address")
    return host, str(min(addresses))


def download(url, limit, deadline, *, metadata_host=None):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "body"
        for _ in range(4):
            if metadata_host and urlsplit(url).hostname != metadata_host:
                raise ValueError("Metadata redirect changed host")
            host, address = public_destination(url)
            remaining = min(8, deadline - monotonic())
            if remaining <= 0:
                raise ValueError("Download deadline reached")
            # Pin the validated address while retaining TLS hostname verification.
            result = subprocess.run(
                ["/usr/bin/curl", "-q", "-fsS", "--noproxy", "*", "--proto", "=https",
                 "--resolve", f"{host}:443:{address}", "--connect-timeout", "4",
                 "--max-time", str(remaining), "--max-filesize", str(limit), "--globoff",
                 "--output", str(target), "--write-out", "%{http_code}\n%{redirect_url}", "--", url],
                capture_output=True, text=True, check=True, timeout=remaining + 1,
                env={"PATH": "/usr/bin:/bin"},
            )
            status, _, redirect = result.stdout.partition("\n")
            if status in REDIRECTS and redirect:
                url = urljoin(url, redirect)
                continue
            if status != "200" or not 0 < target.stat().st_size <= limit:
                raise ValueError("Unexpected download response")
            return target.read_bytes(), url
    raise ValueError("Too many redirects")


def pdf_candidates(key, provider, deadline):
    escaped = quote(key, safe="/")
    if provider == "openalex":
        host, path = "api.openalex.org", f"/works/https://doi.org/{escaped}?select=doi,locations"
    else:
        host, path = "api.crossref.org", f"/works/{escaped}"
    data = json.loads(download(f"https://{host}{path}", METADATA_LIMIT, deadline, metadata_host=host)[0])
    if provider == "openalex":
        if data["doi"].lower() != f"https://doi.org/{key}":
            return []
        links = [entry["pdf_url"] for entry in data["locations"]
                 if entry.get("is_oa") and isinstance(entry.get("pdf_url"), str)]
    else:
        work = data["message"]
        if work["DOI"].lower() != key:
            return []
        links = [entry["URL"] for entry in work.get("link", [])
                 if entry.get("content-type") == "application/pdf" and isinstance(entry.get("URL"), str)]
        if re.fullmatch(r"10\.1371/journal\.pone\.\d+", key):
            links.insert(0, f"https://journals.plos.org/plosone/article/file?id={escaped}&type=printable")
    return list(dict.fromkeys(links))[:5]


class PaperRequest(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        print(f"Paper download HTTP {code}", flush=True)

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            return
        if len(self.path) > 768 or not self.path.startswith("/v1/papers/"):
            self.send_error(404)
            return
        authorization = self.headers.get("Authorization", "")
        if not secrets.compare_digest(authorization.encode(), self.server.authorization):
            self.send_error(401)
            return
        route = self.path.removeprefix("/v1/papers/").split("/", 2)
        if (len(route) != 3 or route[0] not in {"openalex", "crossref"}
                or route[1] not in {"0", "1", "2", "3", "4"} or not DOI.fullmatch(unquote(route[2]).lower())):
            self.send_error(400, "Expected a provider, candidate index, and DOI")
            return
        provider, index, escaped = route
        key = unquote(escaped).lower()
        deadline = monotonic() + 28
        cache_key = (provider, key)
        try:
            links = self.server.candidates.get(cache_key)
            if links is None:
                links = pdf_candidates(key, provider, deadline)
                if len(self.server.candidates) < 64:
                    self.server.candidates[cache_key] = links
            number = int(index)
            if number >= len(links):
                self.send_error(410, "Provider has no candidate at this index")
                return
            data, source = download(links[number], PDF_LIMIT, deadline)
            if not data.startswith(b"%PDF-"):
                raise ValueError("Candidate did not yield a PDF")
        except METADATA_ERRORS:
            self.send_error(404, "This provider candidate did not yield a public PDF")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Paper-Source", source)
        self.send_header("X-Paper-SHA256", hashlib.sha256(data).hexdigest())
        self.end_headers()
        self.wfile.write(data)


class PaperServer(HTTPServer):
    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(8)
        return connection, address


if __name__ == "__main__":
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain("/srv/paper/server.crt", "/srv/paper/server.key")
    with PaperServer(("0.0.0.0", 8443), PaperRequest) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
        token = Path("/srv/paper/paper-download.token").read_bytes().strip()
        if not re.fullmatch(rb"[A-Za-z0-9_-]{43}", token):
            raise ValueError("Missing or invalid paper download token")
        server.authorization = b"Bearer " + token
        server.candidates = {}
        server.serve_forever()
