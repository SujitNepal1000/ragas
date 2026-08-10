"""
Generic adapter that calls YOUR application (the RAG + multi-agent system
being tested) over HTTP, using the shape defined in config.yaml, and
extracts (answer, contexts, agent_trace) from its response via dot-paths.

No knowledge of your app's internals is hard-coded here - everything comes
from config.yaml's `target_app` section, so this file should rarely need edits.
"""
import time
from typing import Any, List, Optional, Tuple

import requests
from tenacity import retry, stop_after_attempt, wait_exponential


def _get_path(obj: Any, path: str):
    """Resolve a dot-path like 'data.sources[].content' against a JSON object.
    '[]' means: treat current value as a list and map the rest of the path
    over each element."""
    if path is None:
        return None
    parts = path.split(".")
    return _walk(obj, parts)


def _walk(obj: Any, parts: List[str]):
    if not parts:
        return obj
    part = parts[0]
    rest = parts[1:]

    if part.endswith("[]"):
        key = part[:-2]
        current = obj.get(key) if key else obj
        if current is None:
            return []
        if not isinstance(current, list):
            current = [current]
        return [_walk(item, rest) for item in current]

    current = obj.get(part) if isinstance(obj, dict) else None
    return _walk(current, rest)


def _flatten_strings(value) -> List[str]:
    """Contexts may resolve to a nested list (e.g. list of dicts already
    flattened by _walk) - normalize to a flat list[str]."""
    out = []
    if value is None:
        return out
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, list):
        for v in value:
            out.extend(_flatten_strings(v))
    else:
        out.append(str(value))
    return out


class AppClient:
    def __init__(self, target_app_config: dict):
        self.cfg = target_app_config

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=15))
    def _call(self, query: str) -> dict:
        body_template = self.cfg["request_body"]
        body = _fill_query(body_template, query)

        resp = requests.request(
            method=self.cfg.get("method", "POST"),
            url=self.cfg["url"],
            headers=self.cfg.get("headers", {}),
            json=body,
            timeout=self.cfg.get("timeout_seconds", 60),
        )
        resp.raise_for_status()
        return resp.json()

    def ask(self, query: str) -> Tuple[str, List[str], Optional[Any], float]:
        """Returns (answer, contexts, agent_trace_or_None, latency_seconds)."""
        t0 = time.time()
        raw = self._call(query)
        latency = time.time() - t0

        mapping = self.cfg["response_mapping"]
        answer_val = _get_path(raw, mapping["answer_path"])
        answer = answer_val if isinstance(answer_val, str) else str(answer_val)

        contexts_val = _get_path(raw, mapping["contexts_path"])
        contexts = _flatten_strings(contexts_val)

        agent_trace = None
        if mapping.get("agent_trace_path"):
            agent_trace = _get_path(raw, mapping["agent_trace_path"])

        return answer, contexts, agent_trace, latency


def _fill_query(template, query: str):
    if isinstance(template, str):
        return template.replace("{query}", query)
    if isinstance(template, dict):
        return {k: _fill_query(v, query) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill_query(v, query) for v in template]
    return template
