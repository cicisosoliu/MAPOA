"""
Orchestrator Agent (OA)
=======================
Coordinates the full MAPOA pipeline, routes tasks, and handles
agent failures by rescheduling or isolating faulty components.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from mapoa.utils import ProvenanceLog, get_logger

logger = get_logger("OA")


class AgentResult:
    """Container for an agent's output plus status metadata."""

    def __init__(self, agent_name: str, payload: Any, success: bool = True,
                 error: Optional[str] = None, latency_ms: float = 0.0):
        self.agent_name = agent_name
        self.payload = payload
        self.success = success
        self.error = error
        self.latency_ms = latency_ms

    def __repr__(self):
        status = "OK" if self.success else f"ERR({self.error})"
        return f"<AgentResult agent={self.agent_name} status={status}>"


class OrchestratorAgent:
    """
    Orchestrates the sequential agent pipeline.

    Each stage is registered as a (name, callable) pair.  The orchestrator
    calls each stage in order, passing the result of the previous stage.
    On failure it either retries (up to max_retries) or marks the run as
    degraded and continues with the last good output.
    """

    def __init__(self, max_retries: int = 2, provenance_log: Optional[ProvenanceLog] = None):
        self.max_retries = max_retries
        self.provenance_log = provenance_log or ProvenanceLog()
        self._stages: List[Dict[str, Any]] = []
        self._results: List[AgentResult] = []
        logger.info("OrchestratorAgent initialised (max_retries=%d)", max_retries)

    def register_stage(self, name: str, agent_fn: Callable, required: bool = True):
        """Register an agent callable as a pipeline stage."""
        self._stages.append({"name": name, "fn": agent_fn, "required": required})
        logger.debug("Stage registered: %s", name)

    def run(self, initial_input: Any) -> Dict[str, Any]:
        """
        Execute the full pipeline.

        Parameters
        ----------
        initial_input : Any
            The raw DataFrame or collection of records passed to stage 0.

        Returns
        -------
        dict with keys:
            'final_output'  – payload from the last successful stage
            'results'       – list of AgentResult per stage
            'provenance'    – ProvenanceLog
            'success'       – whether all required stages completed
        """
        logger.info("Pipeline START — %d stages", len(self._stages))
        current = initial_input
        self._results = []
        all_ok = True

        for stage in self._stages:
            name = stage["name"]
            fn = stage["fn"]
            required = stage["required"]

            result = self._invoke(name, fn, current)
            self._results.append(result)

            if result.success:
                current = result.payload
                self.provenance_log.append(name, "pipeline", "STAGE_COMPLETE",
                                           {"latency_ms": result.latency_ms})
            else:
                logger.warning("Stage %s FAILED: %s", name, result.error)
                self.provenance_log.append(name, "pipeline", "STAGE_FAILED",
                                           {"error": result.error})
                if required:
                    all_ok = False
                    logger.error("Required stage %s failed — pipeline aborted", name)
                    break
                # Non-required: pass through unchanged
                logger.warning("Non-required stage %s skipped; continuing", name)

        logger.info("Pipeline END — success=%s", all_ok)
        return {
            "final_output": current,
            "results": self._results,
            "provenance": self.provenance_log,
            "success": all_ok,
        }

    def _invoke(self, name: str, fn: Callable, data: Any) -> AgentResult:
        """Call agent function with retry logic."""
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                t0 = time.perf_counter()
                output = fn(data)
                latency = (time.perf_counter() - t0) * 1000
                if attempt > 0:
                    logger.info("Stage %s succeeded on attempt %d", name, attempt + 1)
                return AgentResult(name, output, success=True, latency_ms=latency)
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                logger.debug("Stage %s attempt %d error: %s", name, attempt + 1, exc)
                time.sleep(0.1 * (attempt + 1))

        return AgentResult(name, None, success=False, error=last_error)

    @property
    def stage_names(self) -> List[str]:
        return [s["name"] for s in self._stages]

    def summary(self) -> str:
        lines = ["=== Orchestrator Pipeline Summary ==="]
        for r in self._results:
            status = "✓" if r.success else "✗"
            lines.append(f"  {status} {r.agent_name:30s}  {r.latency_ms:8.1f} ms")
        return "\n".join(lines)
