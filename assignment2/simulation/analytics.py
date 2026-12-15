from statistics import mean
from typing import Dict, List
from config import HospitalCapacity, TIER_CONFIG
from models import Patient, UrgencyTier


class SimulationMetrics:
    """Aggregates clinical and operational KPIs across simulated shifts."""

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

    def total_in_tier(self, tier: UrgencyTier) -> int:
        return sum(1 for p in self.patients if p.true_tier == tier)

    def avg_doctor_wait_by_tier(self, tier: UrgencyTier) -> float:
        waits = [p.wait_for_doctor for p in self.patients if p.true_tier == tier]
        return mean(waits) if waits else 0.0

    def harm_count_by_tier(self, tier: UrgencyTier) -> int:
        return sum(
            1
            for p in self.patients
            if p.true_tier == tier and p.suffered_critical_event
        )

    def utilization(self, resource_key: str, units: int) -> float:
        available_minutes = self.total_sim_time * units
        return (self.busy_time[resource_key] / available_minutes) * 100.0

    def print_report(self):
        t1_total = self.total_in_tier(UrgencyTier.LIFE_THREATENING)
        t2_total = self.total_in_tier(UrgencyTier.COMPROMISING_BODY_PART)
        t1_harm = self.harm_count_by_tier(UrgencyTier.LIFE_THREATENING)
        t2_harm = self.harm_count_by_tier(UrgencyTier.COMPROMISING_BODY_PART)

        print(f"\n{'=' * 66}")
        print(f"SCENARIO: {self.name} (Total Patients: {len(self.patients)})")
        print(f"{'=' * 66}")
        print("Average Door-to-Doctor Wait Time by True Severity:")
        for tier in UrgencyTier:
            label = TIER_CONFIG[int(tier)][0]
            avg_wait = self.avg_doctor_wait_by_tier(tier)
            count = self.total_in_tier(tier)
            print(f"  Tier {int(tier)} ({label:<26} | n={count:>4}): {avg_wait:5.1f} mins")

        print("\nClinical & Operational Outcomes:")
        print(f"  Tier 1 Critical Events (>10m wait) : {t1_harm} / {t1_total} patients")
        print(f"  Tier 2 Complications (>60m wait)   : {t2_harm} / {t2_total} patients")
        print(
            f"  Triage Nurse Utilization ({self.capacity.triage_nurses} nurses) : "
            f"{self.utilization('nurses', self.capacity.triage_nurses):5.1f}%"
        )
        print(
            f"  X-Ray Utilization ({self.capacity.xray_machines} machines)      : "
            f"{self.utilization('xray', self.capacity.xray_machines):5.1f}%"
        )
        print(
            f"  ER Doctor Utilization ({self.capacity.er_doctors} doctors)    : "
            f"{self.utilization('doctors', self.capacity.er_doctors):5.1f}%"
        )