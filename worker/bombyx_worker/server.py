from dataclasses import dataclass, field
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import uuid

from .byo import BombyxMiner
from .decode import generate
from .openai import parse_batch
from .retrieval import infer_embeddings, infer_rerank, parse_embedding_batch, parse_rerank_batch

DEFAULT_MAX_BODY_BYTES = 16 << 20
MINABLE_DECODE_BATCH = 74


@dataclass
class _PendingChat:
    req: object
    prompt: list[int]
    on_delta: object
    done: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: Exception | None = None


class ByoRuntime:
    def __init__(
        self,
        *,
        tok,
        model,
        miner: BombyxMiner,
        model_name: str,
        kind: str = "chat",
        max_output_tokens: int = 1024,
        batch_lines: int = 16,
        batch_window_ms: int = 0,
        max_batch_size: int = 128,
        pooling: str = "mean",
        dimensions: int | None = None,
        normalize: bool = True,
        encoding_format: str = "float",
        scoring: str = "sigmoid",
        api_key: str | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ):
        self.tok = tok
        self.model = model
        self.miner = miner
        self.model_name = model_name
        self.kind = kind
        self.max_output_tokens = max_output_tokens
        self.batch_lines = batch_lines
        self.batch_window_ms = max(0, int(batch_window_ms))
        self.max_batch_size = max(1, int(max_batch_size))
        self.pooling = pooling
        self.dimensions = dimensions
        self.normalize = normalize
        self.encoding_format = encoding_format
        self.scoring = scoring
        self.api_key = api_key
        self.max_body_bytes = max_body_bytes
        self.lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._pending: list[_PendingChat] = []
        self._draining = False
        self._batch_stats = {
            "batch_window_ms": self.batch_window_ms,
            "max_batch_size": self.max_batch_size,
            "batches_executed": 0,
            "requests_batched": 0,
            "max_observed_batch": 0,
            "minable_decode_batches": 0,
        }

    def _eos(self) -> set[int]:
        gen_cfg = getattr(self.model, "generation_config", None)
        eos = getattr(gen_cfg, "eos_token_id", None)
        if eos is None:
            return {self.tok.eos_token_id}
        return set(eos) if isinstance(eos, list) else {eos}

    def _execute_chat_batch(self, batch: list[_PendingChat]) -> None:
        try:
            with self.lock:
                enc = self.tok.pad({"input_ids": [item.prompt for item in batch]}, padding=True, return_tensors="pt").to(self.model.device)
                eos = self._eos()
                detok = lambda ids: self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

                def fanout_delta(idx: int, delta: str) -> None:
                    cb = batch[idx].on_delta
                    if cb is not None:
                        try:
                            cb(delta)
                        except Exception:
                            # Isolate disconnected/failing streaming clients so they never abort or fail peer requests in the batch.
                            batch[idx].on_delta = None

                has_stream = any(item.on_delta is not None for item in batch)
                outs = generate(
                    self.model,
                    enc["input_ids"],
                    enc["attention_mask"],
                    [item.req for item in batch],
                    eos,
                    detok,
                    None,
                    log=self.miner.log,
                    on_delta=fanout_delta if has_stream else None,
                )
                now = int(time.time())
                for item, (text, finish_reason) in zip(batch, outs):
                    prompt_tokens = len(item.prompt)
                    completion_tokens = len(self.tok.encode(text, add_special_tokens=False))
                    item.result = {
                        "id": f"chatcmpl-{uuid.uuid4().hex}",
                        "object": "chat.completion",
                        "created": now,
                        "model": item.req.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }
            with self._queue_lock:
                bsz = len(batch)
                self._batch_stats["batches_executed"] += 1
                self._batch_stats["requests_batched"] += bsz
                if bsz > self._batch_stats["max_observed_batch"]:
                    self._batch_stats["max_observed_batch"] = bsz
                if bsz >= MINABLE_DECODE_BATCH:
                    self._batch_stats["minable_decode_batches"] += 1
        except Exception as e:
            for item in batch:
                if item.result is None:
                    item.error = e
        finally:
            for item in batch:
                item.done.set()

    def chat_completion(self, payload: dict, on_delta=None) -> dict:
        if self.kind != "chat":
            raise ValueError(f"server loaded as kind={self.kind!r}, not 'chat'")
        body = dict(payload)
        body.setdefault("model", self.model_name)
        line = json.dumps({"custom_id": "byo-1", "method": "POST", "url": "/v1/chat/completions", "body": body}) + "\n"
        reqs = parse_batch(line.encode("utf-8"), self.max_output_tokens)
        req = reqs[0]
        prompt = self.tok.apply_chat_template(req.messages, add_generation_prompt=True, enable_thinking=False, return_dict=False)
        context = getattr(getattr(self.model.config, "text_config", self.model.config), "max_position_embeddings", 8192)
        if len(prompt) + req.max_out > context:
            raise ValueError(f"{len(prompt)} prompt tokens + {req.max_out} output tokens > {context}")

        item = _PendingChat(req=req, prompt=prompt, on_delta=on_delta)
        with self._queue_lock:
            if len(self._pending) >= max(self.max_batch_size * 4, 256):
                raise RuntimeError("inference queue is full, retry later")
            self._pending.append(item)
            become_drainer = not self._draining
            if become_drainer:
                self._draining = True

        if become_drainer:
            try:
                while True:
                    if self.batch_window_ms > 0:
                        deadline = time.monotonic() + self.batch_window_ms / 1000.0
                        while True:
                            with self._queue_lock:
                                if len(self._pending) >= self.max_batch_size:
                                    break
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            time.sleep(min(0.002, rem))
                    with self._queue_lock:
                        if not self._pending:
                            self._draining = False
                            break
                        batch = self._pending[: self.max_batch_size]
                        del self._pending[: self.max_batch_size]
                    self._execute_chat_batch(batch)
            except BaseException:
                with self._queue_lock:
                    self._draining = False
                raise
        else:
            item.done.wait()

        if item.error is not None:
            raise item.error
        assert item.result is not None
        return item.result

    def mining_stats(self) -> dict:
        out = self.miner.stats()
        with self._queue_lock:
            out["dynamic_batching"] = dict(self._batch_stats)
        return out

    def embeddings(self, payload: dict) -> dict:
        if self.kind != "embedding":
            raise ValueError(f"server loaded as kind={self.kind!r}, not 'embedding'")
        body = dict(payload)
        body.setdefault("model", self.model_name)
        line = json.dumps({"custom_id": "byo-emb-1", "method": "POST", "url": "/v1/embeddings", "body": body}) + "\n"
        reqs = parse_embedding_batch(line.encode("utf-8"))
        encoding = str(body.get("encoding_format") or self.encoding_format)
        dims = body.get("dimensions", self.dimensions)
        if dims is not None:
            if isinstance(dims, bool) or not isinstance(dims, int) or dims < 1:
                raise ValueError("dimensions must be a positive integer")
        with self.lock:
            out_lines = infer_embeddings(
                self.tok,
                self.model,
                reqs,
                self.batch_lines,
                pooling=self.pooling,
                dimensions=dims,
                normalize=self.normalize,
                encoding_format=encoding,
                log=self.miner.log,
            )
        parsed = json.loads(out_lines[0])
        if parsed.get("error"):
            raise ValueError(parsed["error"].get("message", "embedding failed"))
        return parsed["response"]["body"]

    def rerank(self, payload: dict) -> dict:
        if self.kind != "rerank":
            raise ValueError(f"server loaded as kind={self.kind!r}, not 'rerank'")
        body = dict(payload)
        body.setdefault("model", self.model_name)
        return_docs = body.get("return_documents", False)
        if not isinstance(return_docs, bool):
            raise ValueError("return_documents must be a boolean")
        line = json.dumps({"custom_id": "byo-rr-1", "method": "POST", "url": "/v1/rerank", "body": body}) + "\n"
        reqs = parse_rerank_batch(line.encode("utf-8"))
        with self.lock:
            out_lines = infer_rerank(
                self.tok,
                self.model,
                reqs,
                self.batch_lines,
                scoring=self.scoring,
                log=self.miner.log,
            )
        parsed = json.loads(out_lines[0])
        if parsed.get("error"):
            raise ValueError(parsed["error"].get("message", "rerank failed"))
        res_body = parsed["response"]["body"]
        if return_docs:
            docs = reqs[0].documents
            for item in res_body.get("results", []):
                item["document"] = {"text": docs[item["index"]]}
        return res_body


def make_handler(runtime: ByoRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30.0

        def setup(self):
            super().setup()
            self.connection.settimeout(30.0)

        def log_message(self, fmt, *args):
            return

        def _send_json(self, status: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_error(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
            self._send_json(status, {"error": {"message": message, "type": kind, "param": None, "code": None}})

        def _check_auth(self) -> bool:
            if not runtime.api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not hdr.startswith(prefix):
                self._send_error(401, "missing or invalid Bearer token", "authentication_error")
                return False
            token = hdr[len(prefix) :]
            if not hmac.compare_digest(token.encode("utf-8"), runtime.api_key.encode("utf-8")):
                self._send_error(401, "missing or invalid Bearer token", "authentication_error")
                return False
            return True

        def _is_loopback_bind(self) -> bool:
            host = str(self.server.server_address[0] or "").lower()
            return host in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1")

        def _check_origin_and_host(self) -> bool:
            if not self._is_loopback_bind():
                return True
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if host_hdr:
                if host_hdr.startswith("["):
                    host_only = host_hdr.split("]", 1)[0][1:]
                else:
                    host_only = host_hdr.split(":", 1)[0]
                if host_only not in ("127.0.0.1", "::1", "localhost"):
                    self._send_error(403, "invalid Host header for loopback server")
                    return False
            sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sfs in ("cross-site", "same-site"):
                self._send_error(403, "cross-origin browser requests are forbidden")
                return False
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                from urllib.parse import urlparse

                parsed = urlparse(origin)
                if (parsed.hostname or "").lower() not in ("127.0.0.1", "::1", "localhost"):
                    self._send_error(403, "cross-origin requests are forbidden")
                    return False
            return True

        def _read_json(self) -> dict | None:
            ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ct != "application/json":
                self._send_error(415, "Content-Type must be application/json")
                return None
            raw_len = self.headers.get("Content-Length")
            try:
                length = int(raw_len) if raw_len is not None else 0
            except ValueError:
                self._send_error(400, "invalid Content-Length")
                return None
            if length < 0 or length > runtime.max_body_bytes:
                self._send_error(413, f"request body exceeds {runtime.max_body_bytes} bytes")
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_error(400, f"invalid JSON: {e}")
                return None
            if not isinstance(data, dict):
                self._send_error(400, "request body must be a JSON object")
                return None
            return data

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if not self._check_origin_and_host():
                return
            if path == "/health":
                self._send_json(200, {"status": "ok", "kind": runtime.kind, "model": runtime.model_name})
                return
            if not self._check_auth():
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": runtime.model_name,
                                "object": "model",
                                "created": 0,
                                "owned_by": "byo",
                                "bombyx": {"kind": runtime.kind, "byo": True},
                            }
                        ],
                    },
                )
                return
            if path == "/v1/mining/stats":
                self._send_json(200, runtime.mining_stats())
                return
            self._send_error(404, f"unknown route {path}")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if not self._check_origin_and_host():
                return
            if not self._check_auth():
                return
            body = self._read_json()
            if body is None:
                return
            if path == "/v1/chat/completions":
                stream = body.get("stream", False)
                if not isinstance(stream, bool):
                    self._send_error(400, "stream must be a boolean")
                    return
                if not stream:
                    try:
                        self._send_json(200, runtime.chat_completion(body))
                    except ValueError as e:
                        self._send_error(400, str(e))
                    except Exception as e:
                        self._send_error(500, str(e), "server_error")
                    return
                self._handle_chat_stream(body)
                return
            if path == "/v1/embeddings":
                try:
                    self._send_json(200, runtime.embeddings(body))
                except ValueError as e:
                    self._send_error(400, str(e))
                except Exception as e:
                    self._send_error(500, str(e), "server_error")
                return
            if path == "/v1/rerank":
                try:
                    self._send_json(200, runtime.rerank(body))
                except ValueError as e:
                    self._send_error(400, str(e))
                except Exception as e:
                    self._send_error(500, str(e), "server_error")
                return
            self._send_error(404, f"unknown route {path}")

        def _handle_chat_stream(self, body: dict) -> None:
            cid = f"chatcmpl-{uuid.uuid4().hex}"
            created = int(time.time())
            model_id = str(body.get("model") or runtime.model_name)
            headers_sent = False

            import queue

            delta_q: queue.Queue[str | None] = queue.Queue(maxsize=512)
            stream_broken = False

            def write_sse(data: str) -> None:
                nonlocal headers_sent, stream_broken
                if stream_broken:
                    return
                try:
                    if not headers_sent:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        role_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    stream_broken = True

            def on_delta(delta: str) -> None:
                if stream_broken:
                    return
                try:
                    delta_q.put_nowait(delta)
                except queue.Full:
                    pass

            def drain_sse() -> None:
                while True:
                    d = delta_q.get()
                    if d is None:
                        break
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": d}, "finish_reason": None}],
                    }
                    write_sse(json.dumps(chunk, ensure_ascii=False))

            writer_thread = threading.Thread(target=drain_sse, daemon=True)
            writer_thread.start()
            try:
                res = runtime.chat_completion(body, on_delta=on_delta)
                delta_q.put(None)
                writer_thread.join(timeout=10.0)
                if not stream_broken:
                    final_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": res["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": res["choices"][0]["finish_reason"]}],
                        "usage": res["usage"],
                    }
                    write_sse(json.dumps(final_chunk, ensure_ascii=False))
                    if not stream_broken:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
            except ValueError as e:
                delta_q.put(None)
                writer_thread.join(timeout=2.0)
                if not headers_sent:
                    self._send_error(400, str(e))
                elif not stream_broken:
                    write_sse(json.dumps({"error": {"message": str(e)}}, ensure_ascii=False))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            except Exception as e:
                delta_q.put(None)
                writer_thread.join(timeout=2.0)
                if not headers_sent:
                    self._send_error(500, str(e), "server_error")
                elif not stream_broken:
                    write_sse(json.dumps({"error": {"message": str(e)}}, ensure_ascii=False))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            self.close_connection = True

    return Handler


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    max_connections = 128

    def __init__(self, server_address, RequestHandlerClass):
        super().__init__(server_address, RequestHandlerClass)
        self._conn_sem = threading.BoundedSemaphore(self.max_connections)

    def process_request(self, request, client_address):
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except Exception:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


def create_server(host: str, port: int, runtime: ByoRuntime) -> ThreadingHTTPServer:
    return _BoundedThreadingHTTPServer((host, port), make_handler(runtime))
