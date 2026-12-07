"""High-level client for querying the in-memory Decider model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from models.decider_models import (
    ChoiceResult,
    DeciderConfigError,
    LocateResult,
    LocateSpan,
    NoulResult,
    RuntimeStatus,
    ScoreResult,
)
from models.decider_runtime import DEFAULT_MLX_MODEL_DIR, DeciderRuntime, get_default_runtime


class DeciderClient:
    """Client for running binary, multiple-choice, scoring, and locate evaluations."""

    def __init__(
        self,
        runtime: DeciderRuntime | None = None,
        *,
        model_dir: str | Path = DEFAULT_MLX_MODEL_DIR,
    ) -> None:
        self.runtime = runtime if runtime is not None else get_default_runtime(model_dir)

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying model is currently in memory."""
        return self.runtime.is_loaded

    def load(self) -> None:
        """Explicitly load model weights into memory."""
        self.runtime.load()

    def unload(self) -> None:
        """Unload model from memory and clear GPU/Metal caches."""
        self.runtime.unload()

    def status(self) -> RuntimeStatus:
        """Get current runtime status."""
        return self.runtime.status()

    def noul(
        self,
        state: Any,
        question: str | None = None,
        *,
        true_description: str | None = None,
        false_description: str | None = None,
        temperature: float | None = None,
        **_kwargs: Any,
    ) -> NoulResult:
        """Run a binary yes/no (noul) evaluation."""
        q_payload: dict[str, Any] = {"type": "noul"}
        if question:
            q_payload["instructions"] = question
        if true_description is not None or false_description is not None:
            criteria: dict[str, str] = {}
            if true_description is not None:
                criteria["true"] = true_description
            if false_description is not None:
                criteria["false"] = false_description
            q_payload["criteria"] = criteria

        resp: Any = self.runtime.run_decide(
            {"state": state, "questions": {"q": q_payload}},
            temperature=temperature,
        )
        ans = resp["answers"]["q"]
        p_true = max(0.0, min(1.0, float(ans["noul"])))
        p_false = 1.0 - p_true
        return NoulResult(
            answer=p_true >= 0.5,
            p_true=p_true,
            p_false=p_false,
            confidence=max(p_true, p_false),
        )

    def choice(
        self,
        state: Any,
        options: Sequence[str] | Mapping[str, str | None],
        question: str | None = None,
        *,
        temperature: float | None = None,
        **_kwargs: Any,
    ) -> ChoiceResult:
        """Select best option from 1-255 choices."""
        if isinstance(options, Mapping):
            criteria = {str(k): (None if v is None else str(v)) for k, v in options.items()}
        else:
            criteria = {str(opt): None for opt in options}

        if not 1 <= len(criteria) <= 255:
            raise DeciderConfigError(f"Choice requires 1 to 255 options, got {len(criteria)}.")

        q_payload: dict[str, Any] = {"type": "choice", "criteria": criteria}
        if question:
            q_payload["instructions"] = question

        resp: Any = self.runtime.run_decide(
            {"state": state, "questions": {"q": q_payload}},
            temperature=temperature,
        )
        ans = resp["answers"]["q"]
        return ChoiceResult(
            choice=str(ans["choice"]),
            probabilities={str(k): float(v) for k, v in ans["probabilities"].items()},
            confidence=float(ans.get("confidence", 1.0)),
        )

    def score(
        self,
        state: Any,
        levels: Sequence[str],
        question: str | None = None,
        *,
        temperature: float | None = None,
        **_kwargs: Any,
    ) -> ScoreResult:
        """Evaluate state against an ordered rubric."""
        levels_list = [str(l) for l in levels]
        if not 2 <= len(levels_list) <= 255:
            raise DeciderConfigError(f"Score requires 2 to 255 levels, got {len(levels_list)}.")

        q_payload: dict[str, Any] = {"type": "score", "criteria": levels_list}
        if question:
            q_payload["instructions"] = question

        resp: Any = self.runtime.run_decide(
            {"state": state, "questions": {"q": q_payload}},
            temperature=temperature,
        )
        ans = resp["answers"]["q"]
        sc = float(ans["score"])
        return ScoreResult(
            score=sc,
            rounded_level=int(round(sc)),
            probabilities=[float(v) for v in ans["probabilities"].values()],
            legend=ans.get("legend"),
            confidence=float(ans.get("confidence", 1.0)),
        )

    def locate(
        self,
        state: str,
        queries: str | Sequence[str] | Mapping[str, str],
        **_kwargs: Any,
    ) -> LocateResult | dict[str, LocateResult]:
        """Extract character spans matching query instructions from gemma_agent."""
        if not isinstance(state, str) or not state:
            raise DeciderConfigError("locate requires a non-empty string 'state'.")

        single = isinstance(queries, str)
        if single:
            q_map = {"q": {"type": "locate", "instructions": queries}}
        elif isinstance(queries, Mapping):
            q_map = {str(k): {"type": "locate", "instructions": str(v)} for k, v in queries.items()}
        else:
            q_map = {str(q): {"type": "locate", "instructions": str(q)} for q in queries}

        if not q_map:
            raise DeciderConfigError("locate requires at least one query.")

        resp: Any = self.runtime.run_decide({"state": state, "questions": q_map})
        results: dict[str, LocateResult] = {}
        for q_id, q_ans in resp.get("answers", {}).items():
            spans = [
                LocateSpan(
                    start=int(s["start"]),
                    end=int(s["end"]),
                    text=str(s["text"]),
                    score=float(s["score"]),
                )
                for s in q_ans.get("spans", [])
            ]
            results[q_id] = LocateResult(spans=spans)

        return results["q"] if single else results

    def decide(
        self,
        requests: dict[str, Any] | Sequence[dict[str, Any]],
        *,
        temperature: float | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Direct raw access to the underlying decide API."""
        return self.runtime.run_decide(requests, temperature=temperature)
