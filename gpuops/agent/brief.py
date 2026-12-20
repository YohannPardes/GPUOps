"""What an investigation starts from: a summary of the fleet's recent telemetry and the knowledge base's best hits
for the trigger. The agent gets it before its first tool call; the evaluation's one-call LLM config gets the same."""

import json
import logging
from dataclasses import dataclass
from datetime import timedelta
from statistics import mean
from typing import Any

from gpuops.agent.prompts import TELEMETRY
from gpuops.agent.tools import Backend
from gpuops.domain.jobs import Job
from gpuops.domain.knowledge import Hit
from gpuops.domain.monitoring import Anomaly

__all__ = ["TELEMETRY", "Brief", "brief"]

WINDOW = timedelta(minutes=15)  # the telemetry the summary covers
LESSONS = 2  # lessons searched apart from the runbooks, so these can't crowd them out
MB_PER_GB = 1024

log = logging.getLogger(__name__)


@dataclass
class Brief:
    telemetry: list[dict[str, Any]]  # per node: status, last report, CPU and per-GPU spreads, throttle reasons
    hits: list[Hit]  # runbooks and past incidents first, then lessons

    def text(self) -> str:
        """The brief as the model reads it: the telemetry summary as JSON, then each hit with its doc id."""
        parts = [f"Telemetry summary ('{TELEMETRY}'), last {WINDOW.seconds // 60} min:\n{json.dumps(self.telemetry)}"]
        for h in self.hits:
            label = "Lesson from your past mistakes" if h.chunk.metadata.kind == "lesson" else "Knowledge document"
            parts.append(f"{label} {h.chunk.metadata.doc_id}:\n{h.chunk.text}")
        return "\n\n".join(parts)


def brief(backend: Backend, about: Anomaly | Job) -> Brief:
    """The telemetry summary over WINDOW, and the hits for the trigger's words plus every throttle reason seen.
    A knowledge base that can't be searched (e.g. the embedder is down) gives no hits rather than failing."""
    telemetry = _summary(backend)
    words = " ".join(about.log_tail) if isinstance(about, Job) else about.message
    reasons = {r for node in telemetry for gpu in node.get("gpus", []) for r in gpu["throttle_reasons"]}
    query = " ".join([words, *sorted(reasons)])
    try:
        hits = backend.knowledge.search(query)
        seen = {h.chunk.id for h in hits}
        hits += [h for h in backend.knowledge.search(query, LESSONS, {"kind": "lesson"}) if h.chunk.id not in seen]
    except Exception as e:  # the agent can still search with its tool, or do without
        log.warning("brief without knowledge hits: %s", e)
        hits = []
    return Brief(telemetry, hits)


def _summary(backend: Backend) -> list[dict[str, Any]]:
    now = backend.clock()
    nodes = []
    for node in backend.nodes.list():
        batches = backend.metrics.recent(node.id, now - WINDOW)
        summary: dict[str, Any] = {"node_id": node.id, "kind": node.kind, "status": node.status}
        if batches:
            summary["last_report_s_ago"] = (now - batches[-1].collected_at).total_seconds()
            summary["cpu_pct"] = _spread([b.system.cpu_pct for b in batches])
            summary["gpus"] = []
            for index in [g.index for g in batches[-1].gpus]:
                gpu = [g for b in batches for g in b.gpus if g.index == index]
                memory = [g.memory_used_mb / MB_PER_GB for g in gpu]
                summary["gpus"].append(
                    {
                        "index": index,
                        "utilization_pct": _spread([g.utilization_pct for g in gpu]),
                        "memory_used_gb": {"first": round(memory[0], 1), "last": round(memory[-1], 1)}
                        | _spread(memory),
                        "memory_total_gb": gpu[-1].memory_total_mb / MB_PER_GB,
                        "temperature_c": _spread([g.temperature_c for g in gpu]),
                        "power_w": _spread([g.power_w for g in gpu]),
                        "throttle_reasons": sorted({r for g in gpu for r in g.throttle_reasons}),
                    }
                )
        nodes.append(summary)
    return nodes


def _spread(values: list[float]) -> dict[str, float]:
    return {"min": round(min(values), 1), "mean": round(mean(values), 1), "max": round(max(values), 1)}
