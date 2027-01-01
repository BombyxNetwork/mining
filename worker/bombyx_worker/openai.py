import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    custom_id: str
    model: str
    messages: list[dict]
    max_out: int
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    stop: tuple[str, ...] = ()
    schema: str | None = None


MAX_SCHEMA_BYTES = 8192
MAX_MESSAGES = 256
MAX_PROMPT_CHARS = 512 * 1024


def response_format(v) -> str | None:
    if not isinstance(v, dict) or v.get("type") not in ("text", "json_object", "json_schema"):
        raise ValueError("response_format.type must be text, json_object or json_schema")
    if v["type"] != "json_schema":
        if set(v) != {"type"}:
            raise ValueError("response_format has only the key type")
        return None if v["type"] == "text" else '{"type":"object"}'
    s = v.get("json_schema")
    if set(v) != {"type", "json_schema"} or not isinstance(s, dict) or not {"name", "schema"} <= set(s) <= {"name", "schema", "description", "strict"}:
        raise ValueError("response_format.json_schema has the keys name, schema, and optionally description, strict")
    name = s["name"]
    if not isinstance(name, str) or not 1 <= len(name) <= 64 or not all(c.isascii() and (c.isalnum() or c in "_-") for c in name):
        raise ValueError("response_format.json_schema.name must be 1..=64 characters of [A-Za-z0-9_-]")
    if not isinstance(s["schema"], dict) or not isinstance(s.get("description", ""), str) or not isinstance(s.get("strict", False), bool):
        raise ValueError("response_format.json_schema: schema must be an object, description a string, strict a boolean")
    text = json.dumps(s["schema"], ensure_ascii=False, separators=(",", ":"))
    if len(text.encode()) > MAX_SCHEMA_BYTES:
        raise ValueError(f"response_format.json_schema.schema exceeds {MAX_SCHEMA_BYTES} bytes")
    return text


def parse_request(line: bytes, max_output_tokens: int) -> Request:
    row = json.loads(line)
    if not isinstance(row, dict) or set(row) != {"custom_id", "method", "url", "body"}:
        raise ValueError("a request line has exactly the keys custom_id, method, url, body")
    if row["method"] != "POST" or row["url"] != "/v1/chat/completions":
        raise ValueError("only POST /v1/chat/completions is supported")
    body, custom_id = row["body"], row["custom_id"]
    if not isinstance(custom_id, str) or not isinstance(body, dict) or not isinstance(body.get("model"), str):
        raise ValueError("custom_id and body.model must be strings")
    messages = body.get("messages")
    if not isinstance(messages, list) or not (1 <= len(messages) <= MAX_MESSAGES):
        raise ValueError(f"body.messages must be an array of 1..={MAX_MESSAGES} messages")
    total_chars = 0
    for m in messages:
        if not isinstance(m, dict) or set(m) != {"role", "content"} or not isinstance(m["content"], str):
            raise ValueError("a message has exactly the keys role and content, with string content")
        if m["role"] not in ("system", "user", "assistant"):
            raise ValueError(f"unknown role {m['role']!r}")
        total_chars += len(m["content"])
        if total_chars > MAX_PROMPT_CHARS:
            raise ValueError(f"total message content exceeds {MAX_PROMPT_CHARS} characters")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("give max_tokens or max_completion_tokens, not both")
    max_out = body.get("max_tokens", body.get("max_completion_tokens", max_output_tokens))
    if type(max_out) is not int or not 1 <= max_out <= max_output_tokens:
        raise ValueError(f"the output limit must be in 1..={max_output_tokens}")
    stop = body.get("stop", [])
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
        raise ValueError("stop must be a string or an array of strings")
    if len(stop) > 4:
        raise ValueError("stop may contain at most 4 sequences")
    if any(len(s) > 128 for s in stop):
        raise ValueError("each stop sequence must be at most 128 characters")
    temperature, top_p, seed = body.get("temperature", 0), body.get("top_p", 1), body.get("seed", 0)
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be in 0..=2")
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    schema = response_format(body["response_format"]) if "response_format" in body else None
    return Request(custom_id, body["model"], messages, max_out, float(temperature), float(top_p), seed, tuple(s for s in stop if s), schema)


def parse_batch(data: bytes, max_output_tokens: int) -> list[Request]:
    rows = []
    for i, line in enumerate(data.split(b"\n"), 1):
        if line.strip():
            try:
                rows.append(parse_request(line, max_output_tokens))
            except ValueError as e:
                raise ValueError(f"line {i}: {e}") from None
    if not rows:
        raise ValueError("input is empty")
    if len({r.custom_id for r in rows}) != len(rows):
        raise ValueError("custom_id must be unique within the batch")
    return rows


def ok_line(req: Request, content: str, finish_reason: str, count) -> str:
    prompt = sum(count(m["content"]) + 5 for m in req.messages) + 3
    completion = min(count(content), req.max_out)
    body = {
        "object": "chat.completion",
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
    }
    return _line(req, {"status_code": 200, "body": body}, None)


def error_line(req: Request, code: str, message: str) -> str:
    return _line(req, None, {"code": code, "message": message})


def _line(req: Request, response, error) -> str:
    row = {"id": f"batch_req_{req.custom_id}", "custom_id": req.custom_id, "response": response, "error": error}
    return json.dumps(row, ensure_ascii=False) + "\n"
