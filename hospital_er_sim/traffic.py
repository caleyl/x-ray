import random
from typing import List
from config import (
    HOURLY_ARRIVAL_RATES,
    OBVIOUS_TIER1_CLINICAL_RATE,
    SERVICE_TIMES,
    SIMULATION_DURATION_MINS,
    TIER_CONFIG,
    TIER_PROBABILITIES,
)
from models import Patient, UrgencyTier


class PatientGenerator:
    """Creates reproducible 24-hour arrival cohorts with pre-sampled service times."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _sample_true_tier(self) -> UrgencyTier:
        tiers = list(TIER_PROBABILITIES.keys())
        weights = list(TIER_PROBABILITIES.values())
        chosen = self.rng.choices(tiers, weights=weights, k=1)[0]
        return UrgencyTier(chosen)

    def _sample_duration(self, step_name: str) -> float:
        low, high = SERVICE_TIMES[step_name]
        return self.rng.uniform(low, high)

    def generate_day(self) -> List[Patient]:
        patients: List[Patient] = []
        current_time = 0.0
        patient_id = 1

        while current_time < SIMULATION_DURATION_MINS:
            hour_of_day = int(current_time // 60) % 24
            hourly_rate = HOURLY_ARRIVAL_RATES[hour_of_day]
            rate_per_minute = hourly_rate / 60.0

            inter_arrival = self.rng.expovariate(rate_per_minute)
            current_time += inter_arrival

            if current_time >= SIMULATION_DURATION_MINS:
                break

            true_tier = self._sample_true_tier()
            base_tolerance = TIER_CONFIG[int(true_tier)][1]
            tolerance = base_tolerance * self.rng.uniform(0.90, 1.10)
            other_tiers = [t for t in UrgencyTier if t != true_tier]
            is_obvious = (
                true_tier == UrgencyTier.LIFE_THREATENING
                and self.rng.random() < OBVIOUS_TIER1_CLINICAL_RATE
            )

            patients.append(
                Patient(
                    patient_id=patient_id,
                    arrival_time=current_time,
                    true_tier=true_tier,
                    max_safe_wait=tolerance,
                    is_clinically_obvious=is_obvious,
                    intake_duration=self._sample_duration("nurse_intake"),
                    xray_duration=self._sample_duration("xray_scan"),
                    manual_review_duration=self._sample_duration("manual_tier_review"),
                    ai_inference_duration=self._sample_duration("ai_tier_inference"),
                    doctor_duration=self._sample_duration("doctor_consult"),
                    manual_confidence_draw=self.rng.random(),
                    manual_wrong_tier=self.rng.choice(other_tiers),
                    ai_confidence_draw=self.rng.random(),
                    ai_wrong_tier=self.rng.choice(other_tiers),
                )
            )
            patient_id += 1

        return patients