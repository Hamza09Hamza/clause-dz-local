"""Zero-dependency local web interface for the fast contract audit."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import threading
import urllib.error
import urllib.request
from email.parser import BytesParser
from email.policy import default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .fast_audit import audit_documents


ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = ROOT / "web"
CONTEXT_ROOT = ROOT / "context"
MAX_UPLOAD = 120 * 1024 * 1024
AUDIT_LOCK = threading.Lock()


def _safe_name(value: str, fallback: str) -> str:
    name = Path(value or fallback).name
    cleaned = re.sub(r"[^\w .()\-À-ÿ]", "_", name, flags=re.UNICODE).strip(". ")
    return cleaned[:160] or fallback


def _multipart(headers: Any, body: bytes) -> list[tuple[str, str | None, bytes]]:
    content_type = headers.get("Content-Type", "")
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    )
    if not message.is_multipart():
        raise ValueError("La requête ne contient pas de formulaire de fichiers valide.")
    fields = []
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        fields.append((name, part.get_filename(), part.get_payload(decode=True) or b""))
    return fields


class AppHandler(BaseHTTPRequestHandler):
    server_version = "LegalLens/0.1"

    def log_message(self, format: str, *args: object) -> None:
        print(f"[web] {self.address_string()} — {format % args}")

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _asset(self, name: str, content_type: str) -> None:
        path = WEB_ROOT / name
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            self._asset("index.html", "text/html; charset=utf-8")
        elif self.path == "/styles.css":
            self._asset("styles.css", "text/css; charset=utf-8")
        elif self.path.startswith("/app.js"):
            self._asset("app.js", "text/javascript; charset=utf-8")
        elif self.path == "/favicon.ico" or self.path.startswith("/.well-known/"):
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        elif self.path == "/api/health":
            try:
                with urllib.request.urlopen("http://127.0.0.1:8082/health", timeout=2) as response:
                    ready = json.loads(response.read()).get("status") == "ok"
            except (OSError, urllib.error.URLError, json.JSONDecodeError):
                ready = False
            self._json({"status": "ready" if ready else "model_offline", "local": True})
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/analyze":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD:
            self._json({"error": "La taille totale doit être comprise entre 1 octet et 120 Mo."}, 413)
            return
        if not AUDIT_LOCK.acquire(blocking=False):
            self._json({"error": "Une analyse est déjà en cours sur ce Mac."}, 409)
            return
        try:
            fields = _multipart(self.headers, self.rfile.read(length))
            demo = any(name == "demo" and data.decode(errors="ignore") == "1" for name, _, data in fields)
            with tempfile.TemporaryDirectory(prefix="legal-lens-") as temp:
                temp_path = Path(temp)
                if demo:
                    laws = [CONTEXT_ROOT / "90-11.pdf", CONTEXT_ROOT / "F2026001.pdf"]
                    contract = CONTEXT_ROOT / "cdd_directeur.txt"
                else:
                    laws, contract = [], None
                    for number, (name, filename, data) in enumerate(fields):
                        if name not in {"laws", "contract"} or not filename:
                            continue
                        suffix = Path(filename).suffix.lower()
                        allowed = {".pdf", ".docx", ".txt", ".md"}
                        if suffix not in allowed:
                            raise ValueError(f"Format non pris en charge : {filename}")
                        upload_dir = temp_path / f"{number:02d}"
                        upload_dir.mkdir()
                        saved = upload_dir / _safe_name(filename, "document" + suffix)
                        saved.write_bytes(data)
                        if name == "laws":
                            laws.append(saved)
                        else:
                            contract = saved
                    if not laws:
                        raise ValueError("Ajoutez au moins un texte de loi.")
                    if contract is None:
                        raise ValueError("Ajoutez un contrat à contrôler.")
                report = audit_documents(laws, contract, db=ROOT / ".legal-rag" / "legal.db")
            self._json(report)
        except (ValueError, OSError, RuntimeError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # keep the local prototype recoverable
            self._json({"error": f"L’analyse a échoué : {exc}"}, 500)
        finally:
            AUDIT_LOCK.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local browser interface for contract auditing")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"Legal Lens ready at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
