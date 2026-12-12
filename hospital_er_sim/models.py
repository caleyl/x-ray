from dataclasses import dataclass
from enum import IntEnum
from typing import Optional
from config import TIER_CONFIG


class UrgencyTier(IntEnum):
    LIFE_THREATENING = 1
    COMPROMISING_BODY_PART = 2
    COMPROMISING_FUNCTIONALITY = 3
    ROUTINE = 4


@dataclass
class Patient:
    patient_id: int
    arrival_time: float
    true_tier: UrgencyTier
    max_safe_wait: float

    # Pre-sampled durations & AI draws (Common Random Numbers across accuracy levels)
    manual_triage_duration: float = 3.75
    ai_triage_duration: float = 4.25
    xray_duration: float = 3.9
    doctor_duration: float = 14.5
    ai_confidence_draw: float = 0.0
    ai_wrong_tier: UrgencyTier = UrgencyTier.ROUTINE

    assigned_tier: Optional[UrgencyTier] = None
    triage_start: Optional[float] = None
    xray_start: Optional[float] = None
    doctor_start: Optional[float] = None
    discharge_time: Optional[float] = None

    @property
    def label(self) -> str:
        return TIER_CONFIG[int(self.true_tier)][0]

    @property
    def wait_for_doctor(self) -> float:
        if self.doctor_start is None:
            return 0.0
        return self.doctor_start - self.arrival_time

    @property
    def total_time_in_er(self) -> float:
        if self.discharge_time is None:
            return 0.0
        return self.discharge_time - self.arrival_time

    @property
    def suffered_critical_event(self) -> bool:
        """True if the patient waited longer than their tier's safe window."""
        return self.wait_for_doctor > self.max_safe_wait


class AITriageModel:
    """Deterministic-threshold ML classifier parameterized by target accuracy."""

    def __init__(self, accuracy: float, seed: int = 99):
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("Accuracy must be between 0.0 and 1.0")
        self.accuracy = accuracy

    def predict_tier(self, patient: Patient) -> UrgencyTier:
        if patient.ai_confidence_draw < self.accuracy:
            return patient.true_tier
        return patient.ai_wrong_tier