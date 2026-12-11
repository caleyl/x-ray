from statistics import mean
from typing import Dict, List
from config import HospitalCapacity, TIER_CONFIG
from models import Patient, UrgencyTier


class SimulationMetrics:
    """Aggregates KPIs from completed patient journeys."""

    def __init__(
        self,
        name: str,
        patients: List[Patient],
        busy_time: Dict[str, float],
        total_sim_time: float,
        capacity: HospitalCapacity,
    ):
        self.name = name
        self.patients = patients
        self.busy_time = busy_time
        self.total_sim_time = total_sim_time
        self.capacity = capacity

    def avg_doctor_wait_by_tier(self, tier: UrgencyTier) -> float:
        waits = [p.wait_for_doctor for p in self.patients if p.true_tier == tier]
        return mean(waits) if waits else 0.0

    def critical_events_count(self) -> int:
        return sum(1 for p in self.patients if p.suffered_critical_event)

    def tier1_critical_events(self) -> int:
        return sum(
            1
            for p in self.patients
            if p.true_tier == UrgencyTier.LIFE_THREATENING and p.suffered_critical_event
        )

    def utilization(self, resource_key: str, units: int) -> float:
        available_minutes = self.total_sim_time * units
        return (self.busy_time[resource_key] / available_minutes) * 100.0

    def print_report(self):
        print(f"\n{'=' * 55}")
        print(f"SCENARIO: {self.name} (Total Patients: {len(self.patients)})")
        print(f"{'=' * 55}")
        print("Average Door-to-Doctor Wait Time by True Severity:")
        for tier in UrgencyTier:
            label = TIER_CONFIG[int(tier)][0]
            avg_wait = self.avg_doctor_wait_by_tier(tier)
            print(f"  Tier {int(tier)} ({label:<26}): {avg_wait:6.1f} mins")

        print("\nClinical & Operational Outcomes:")
        print(f"  Total Critical Deteriorations : {self.critical_events_count()}")
        print(f"  Tier 1 (Life-Threatening) Harm: {self.tier1_critical_events()}")
        print(
            f"  Triage Nurse Utilization      : "
            f"{self.utilization('nurses', self.capacity.triage_nurses):5.1f}%"
        )
        print(
            f"  X-Ray Machine Utilization     : "
            f"{self.utilization('xray', self.capacity.xray_machines):5.1f}%"
        )
        print(
            f"  ER Doctor Utilization         : "
            f"{self.utilization('doctors', self.capacity.er_doctors):5.1f}%"
        )