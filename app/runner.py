from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Tuple

from lm_eval import evaluator

from app.schemas import ModelConfig, RunConfig, RunStatus


def _flatten_metrics(metric_tree: Dict[str, Any]) -> List[Tuple[str, float]]:
    flattened: List[Tuple[str, float]] = []
    for key, value in metric_tree.items():
        if key.endswith("|stderr"):
            continue
        if isinstance(value, dict):
            flattened.extend(_flatten_metrics(value))
        else:
            try:
                flattened.append((key, float(value)))
            except (TypeError, ValueError):
                continue
    return flattened


class EvaluationRunner:
    def __init__(self) -> None:
        self._runs: Dict[str, RunStatus] = {}
        self._lock = threading.Lock()

    def register_run(self, config: RunConfig) -> RunStatus:
        run_id = uuid.uuid4().hex[:10]
        status = RunStatus(
            run_id=run_id,
            run_name=config.run_name,
            status="queued",
            started_at=time.time(),
            log_path=str(Path(config.log_dir) / f"{run_id}.log"),
            output_path=str(Path(config.output_dir) / run_id),
        )
        with self._lock:
            self._runs[run_id] = status
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        return status

    def run(self, run_id: str, config: RunConfig) -> RunStatus:
        logger = self._build_logger(config.log_dir, run_id)
        with self._lock:
            status = self._runs.get(run_id)
        if status is None:
            status = self.register_run(config)

        logger.info("Starting evaluation run: %s", run_id)
        status.status = "running"
        self._update_status(status)

        results: Dict[str, Any] = {}
        for model_cfg in config.models:
            logger.info("Evaluating model '%s' on tasks %s", model_cfg.name, config.tasks)
            raw = evaluator.simple_evaluate(
                model=model_cfg.model,
                model_args=model_cfg.model_args,
                tasks=config.tasks,
                num_fewshot=model_cfg.num_fewshot,
                batch_size=model_cfg.batch_size,
                max_batch_size=model_cfg.max_batch_size,
                device=model_cfg.device,
                use_cache=config.use_cache,
                cache_requests=config.cache_requests,
                limit=model_cfg.limit or config.limit,
                log_samples=config.log_samples,
                system_instruction=config.system_instruction,
                apply_chat_template=config.apply_chat_template,
                fewshot_as_multiturn=config.fewshot_as_multiturn,
                gen_kwargs=model_cfg.gen_kwargs,
                predict_only=config.predict_only,
                random_seed=config.random_seed,
                numpy_random_seed=config.numpy_random_seed,
                torch_random_seed=config.torch_random_seed,
                fewshot_random_seed=config.fewshot_random_seed,
            )
            flattened = _flatten_metrics(raw.get("results", {}))
            macro = mean([metric for _, metric in flattened]) if flattened else None
            results[model_cfg.name] = {
                "raw": raw,
                "macro_avg": macro,
                "metrics": {key: value for key, value in flattened},
            }
            self._export_model_results(config.output_dir, run_id, model_cfg.name, raw)
            logger.info("Model '%s' finished. Macro avg: %s", model_cfg.name, macro)

        summary = self._summarize(results)
        summary_path = Path(config.output_dir) / run_id / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        status.status = "completed"
        status.finished_at = time.time()
        status.summary = summary
        self._update_status(status)
        logger.info("Run %s completed", run_id)
        return status

    def get_runs(self) -> List[RunStatus]:
        with self._lock:
            return list(self._runs.values())

    def get_run(self, run_id: str) -> RunStatus:
        with self._lock:
            status = self._runs.get(run_id)
        if status:
            return status
        raise KeyError(f"Run {run_id} not found")

    def _update_status(self, status: RunStatus) -> None:
        with self._lock:
            self._runs[status.run_id] = status

    @staticmethod
    def _build_logger(log_dir: Path, run_id: str) -> logging.Logger:
        logger = logging.getLogger(f"llm-evaluator-{run_id}")
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(Path(log_dir) / f"{run_id}.log")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            logger.addHandler(handler)
        return logger

    @staticmethod
    def _export_model_results(output_dir: Path, run_id: str, model_name: str, raw: Dict[str, Any]) -> None:
        run_dir = Path(output_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{model_name}.json"
        path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    @staticmethod
    def _summarize(results: Dict[str, Any]) -> Dict[str, Any]:
        leaderboard: List[Dict[str, Any]] = []
        for model_name, payload in results.items():
            leaderboard.append(
                {
                    "model": model_name,
                    "macro_avg": payload.get("macro_avg"),
                    "metrics": payload.get("metrics"),
                }
            )

        best_macro = None
        best_model = None
        for entry in leaderboard:
            macro = entry.get("macro_avg")
            if macro is None:
                continue
            if best_macro is None or macro > best_macro:
                best_macro = macro
                best_model = entry.get("model")

        return {
            "leaderboard": sorted(
                leaderboard,
                key=lambda x: x.get("macro_avg") or 0.0,
                reverse=True,
            ),
            "best_model": best_model,
            "generated_at": time.time(),
        }
