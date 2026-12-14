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
    if not isinstance(messages, list) or not messages:
        raise ValueError("body.messages must be a non-empty array")
    for m in messages:
        if not isinstance(m, dict) or set(m) != {"role", "content"} or not isinstance(m["content"], str):
            raise ValueError("a message has exactly the keys role and content, with string content")
        if m["role"] not in ("system", "user", "assistant"):
            raise ValueError(f"unknown role {m['role']!r}")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("give max_tokens or max_completion_tokens, not both")
    max_out = body.get("max_tokens", body.get("max_completion_tokens", max_output_tokens))
    if type(max_out) is not int or not 1 <= max_out <= max_output_tokens:
        raise ValueError(f"the output limit must be in 1..={max_output_tokens}")
    stop = body.get("stop", [])
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
        raise ValueError("stop must be a string or an array of strings")
    temperature, top_p, seed = body.get("temperature", 0), body.get("top_p", 1), body.get("seed", 0)
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be in 0..=2")
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    return Request(custom_id, body["model"], messages, max_out, float(temperature), float(top_p), seed, tuple(s for s in stop if s))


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
