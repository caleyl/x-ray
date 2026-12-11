from dataclasses import dataclass
from enum import IntEnum
import random
from typing import Optional
from config import AI_MODEL_CONFUSION_MATRIX, TIER_CONFIG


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
    assigned_tier: Optional[UrgencyTier] = None

    # Timestamps recorded as the patient moves through hospital stations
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
        """True if the patient waited longer than their medical tolerance window."""
        return self.wait_for_doctor > self.max_safe_wait


class AITriageModel:
    """Wraps your team's X-ray ML classifiers to predict urgency tiers."""

    def __init__(self, seed: int = 99):
        self.rng = random.Random(seed)

    def predict_tier(self, patient: Patient) -> UrgencyTier:
        distribution = AI_MODEL_CONFUSION_MATRIX[int(patient.true_tier)]
        tiers = list(distribution.keys())
        weights = list(distribution.values())
        predicted = self.rng.choices(tiers, weights=weights, k=1)[0]
        return UrgencyTier(predicted)