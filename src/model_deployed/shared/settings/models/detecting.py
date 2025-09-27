from __future__ import annotations

from shared.base import BaseModel


class DetectingSettings(BaseModel):
    model_path: str
    task_name: str
    input_mean_available: float
    input_std_available: float
    input_mean_unavailable: float
    input_std_unavailable: float
