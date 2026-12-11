import random
from typing import List
from config import (
    HOURLY_ARRIVAL_RATES,
    SIMULATION_DURATION_MINS,
    TIER_CONFIG,
    TIER_PROBABILITIES,
)
from models import Patient, UrgencyTier


class PatientGenerator:
    """Creates a reproducible 24-hour arrival schedule with peak-hour surges."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _sample_true_tier(self) -> UrgencyTier:
        tiers = list(TIER_PROBABILITIES.keys())
        weights = list(TIER_PROBABILITIES.values())
        chosen = self.rng.choices(tiers, weights=weights, k=1)[0]
        return UrgencyTier(chosen)

    def generate_day(self) -> List[Patient]:
        patients: List[Patient] = []
        current_time = 0.0
        patient_id = 1

        while current_time < SIMULATION_DURATION_MINS:
            hour_of_day = int(current_time // 60) % 24
            hourly_rate = HOURLY_ARRIVAL_RATES[hour_of_day]
            rate_per_minute = hourly_rate / 60.0

            # Exponential inter-arrival time (standard Poisson traffic model)
            inter_arrival = self.rng.expovariate(rate_per_minute)
            current_time += inter_arrival

            if current_time >= SIMULATION_DURATION_MINS:
                break

            true_tier = self._sample_true_tier()
            base_tolerance = TIER_CONFIG[int(true_tier)][1]
            # Add +/- 15% natural biological variation per patient
            tolerance = base_tolerance * self.rng.uniform(0.85, 1.15)

            patients.append(
                Patient(
                    patient_id=patient_id,
                    arrival_time=current_time,
                    true_tier=true_tier,
                    max_safe_wait=tolerance,
                )
            )
            patient_id += 1

        return patients