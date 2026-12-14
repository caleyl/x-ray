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
    is_clinically_obvious: bool = False

    # Pre-sampled durations & diagnostic draws (Common Random Numbers)
    intake_duration: float = 1.5
    xray_duration: float = 2.0
    manual_review_duration: float = 2.25
    ai_inference_duration: float = 0.05
    doctor_duration: float = 3.5

    manual_confidence_draw: float = 0.0
    manual_wrong_tier: UrgencyTier = UrgencyTier.ROUTINE
    ai_confidence_draw: float = 0.0
    ai_wrong_tier: UrgencyTier = UrgencyTier.ROUTINE

    assigned_tier: Optional[UrgencyTier] = None
    intake_start: Optional[float] = None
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
        """True if door-to-doctor wait exceeded the tier's safe threshold."""
        return self.wait_for_doctor > self.max_safe_wait


class TierClassifier:
    """Assigns urgency tiers according to a target diagnostic accuracy."""

    def __init__(self, accuracy: float, use_ai_draws: bool = True):
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("Accuracy must be between 0.0 and 1.0")
        self.accuracy = accuracy
        self.use_ai_draws = use_ai_draws

    def classify(self, patient: Patient) -> UrgencyTier:
        draw = patient.ai_confidence_draw if self.use_ai_draws else patient.manual_confidence_draw
        wrong = patient.ai_wrong_tier if self.use_ai_draws else patient.manual_wrong_tier
        return patient.true_tier if draw < self.accuracy else wrong