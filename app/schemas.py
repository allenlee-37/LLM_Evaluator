from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class ModelConfig(BaseModel):
    name: str = Field(..., description="Human friendly identifier for the model run")
    model: str = Field("hf", description="Model provider key expected by lm-eval-harness")
    model_args: Union[str, Dict[str, Any]] = Field(
        default_factory=dict, description="Arguments forwarded to the model factory"
    )
    num_fewshot: Optional[int] = None
    batch_size: Optional[Union[int, str]] = "auto"
    max_batch_size: Optional[int] = None
    device: Optional[str] = None
    limit: Optional[Union[int, float]] = None
    gen_kwargs: Optional[Dict[str, Any]] = None

    @field_validator("model_args")
    @classmethod
    def coerce_model_args(cls, value: Union[str, Dict[str, Any]]) -> Union[str, Dict[str, Any]]:
        if isinstance(value, str):
            return value
        return value or {}


class RunConfig(BaseModel):
    run_name: Optional[str] = Field(None, description="Label shown in dashboards and logs")
    tasks: List[str]
    models: List[ModelConfig]
    output_dir: Path = Field(Path("output/runs"), description="Where JSON exports are written")
    log_dir: Path = Field(Path("output/logs"), description="Where structured logs are written")
    use_cache: Optional[str] = None
    cache_requests: Optional[str] = None
    log_samples: bool = False
    system_instruction: Optional[str] = None
    apply_chat_template: Union[bool, str] = False
    fewshot_as_multiturn: bool = False
    predict_only: bool = False
    limit: Optional[Union[int, float]] = None
    random_seed: Optional[int] = 0
    numpy_random_seed: Optional[int] = 1234
    torch_random_seed: Optional[int] = 1234
    fewshot_random_seed: Optional[int] = 1234

    @field_validator("tasks")
    @classmethod
    def ensure_tasks(cls, value: List[str]) -> List[str]:
        if not value:
            raise ValueError("At least one task must be provided")
        return value


class RunRequest(BaseModel):
    config_path: Optional[str] = Field(None, description="Path to YAML config under configs/")
    config: Optional[RunConfig] = Field(
        None, description="Inline config payload when not reading from file"
    )
    run_name: Optional[str] = None

    @field_validator("config", mode="before")
    @classmethod
    def parse_config_dict(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return RunConfig(**value)
        return value

    @field_validator("config_path")
    @classmethod
    def normalize_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return str(Path(value))

    def require_config(self) -> RunConfig:
        if self.config:
            return self.config
        if not self.config_path:
            raise ValueError("Either config or config_path must be supplied")
        raise ValueError("Config not loaded yet")


class RunStatus(BaseModel):
    run_id: str
    run_name: Optional[str]
    status: str
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    output_path: Optional[str] = None
    log_path: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None


class RunResponse(BaseModel):
    run_id: str
    status: str
    message: str
    run_name: Optional[str] = None


class RunListResponse(BaseModel):
    runs: List[RunStatus]
