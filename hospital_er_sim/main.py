import copy
from analytics import SimulationMetrics
from config import ACCURACY_LEVELS, HospitalCapacity, NUM_DAYS
from hospital import AIHospitalER, ManualHospitalER
from models import Patient, UrgencyTier
from traffic import PatientGenerator


def run_multi_day_manual(cohorts: list[list[Patient]], capacity: HospitalCapacity) -> SimulationMetrics:
    all_patients: list[Patient] = []
    total_busy = {"triage_room": 0.0, "xray": 0.0, "doctors": 0.0}
    total_time = 0.0

    for day_cohort in cohorts:
        day_patients = copy.deepcopy(day_cohort)
        er = ManualHospitalER(capacity=capacity)
        total_time += er.run(day_patients)
        all_patients.extend(day_patients)
        for k in total_busy:
            total_busy[k] += er.busy_time[k]

    return SimulationMetrics(
        name=f"Manual Triage Baseline ({NUM_DAYS}-Day Madrid ER)",
        patients=all_patients,
        busy_time=total_busy,
        total_sim_time=total_time,
        capacity=capacity,
    )


def run_multi_day_ai(
    cohorts: list[list[Patient]], capacity: HospitalCapacity, accuracy: float
) -> SimulationMetrics:
    all_patients: list[Patient] = []
    total_busy = {"triage_room": 0.0, "xray": 0.0, "doctors": 0.0}
    total_time = 0.0

    for day_idx, day_cohort in enumerate(cohorts):
        day_patients = copy.deepcopy(day_cohort)
        er = AIHospitalER(capacity=capacity, accuracy=accuracy, seed=1000 + day_idx)
        total_time += er.run(day_patients)
        all_patients.extend(day_patients)
        for k in total_busy:
            total_busy[k] += er.busy_time[k]

    return SimulationMetrics(
        name=f"AI Triage ({int(accuracy * 100)}%)",
        patients=all_patients,
        busy_time=total_busy,
        total_sim_time=total_time,
        capacity=capacity,
    )


def main():
    # 1. Generate 30 identical 24-hour cohorts (~225 patients/day = ~6,750 total)
    generator = PatientGenerator(seed=42)
    cohorts = [generator.generate_day() for _ in range(NUM_DAYS)]
    capacity = HospitalCapacity()

    # 2. Run Manual Triage Baseline across all 30 days
    baseline = run_multi_day_manual(cohorts, capacity)
    baseline.print_report()

    t1_total = baseline.total_in_tier(UrgencyTier.LIFE_THREATENING)
    t2_total = baseline.total_in_tier(UrgencyTier.COMPROMISING_BODY_PART)
    base_t1_harm = baseline.harm_count_by_tier(UrgencyTier.LIFE_THREATENING)
    base_t2_harm = baseline.harm_count_by_tier(UrgencyTier.COMPROMISING_BODY_PART)

    # 3. Sweep AI Accuracy from 50% to 100% across the same 30 days
    print(f"\n{'=' * 92}")
    print(f"AI TRIAGE ACCURACY SWEEP ({NUM_DAYS}-Day Simulation | ~{len(baseline.patients) // NUM_DAYS} patients/day)")
    print(f"{'=' * 92}")
    header = (
        f"{'AI Acc':>6} | {'T1 Wait':>7} | {'T2 Wait':>7} | {'T4 Wait':>7} | "
        f"{'T1 Harm/Day':>11} | {'Lives Saved (30d)':>17} | {'T2 Delays/Day':>13} | {'Triage Util':>11}"
    )
    print(header)
    print("-" * len(header))

    for acc in ACCURACY_LEVELS:
        metrics = run_multi_day_ai(cohorts, capacity, accuracy=acc)

        t1_wait = metrics.avg_doctor_wait_by_tier(UrgencyTier.LIFE_THREATENING)
        t2_wait = metrics.avg_doctor_wait_by_tier(UrgencyTier.COMPROMISING_BODY_PART)
        t4_wait = metrics.avg_doctor_wait_by_tier(UrgencyTier.ROUTINE)
        t1_harm = metrics.harm_count_by_tier(UrgencyTier.LIFE_THREATENING)
        t2_harm = metrics.harm_count_by_tier(UrgencyTier.COMPROMISING_BODY_PART)
        lives_saved_30d = base_t1_harm - t1_harm
        triage_util = metrics.utilization("triage_room", capacity.triage_rooms)

        print(
            f"{int(acc * 100):>5}% | "
            f"{t1_wait:>5.1f}m | "
            f"{t2_wait:>5.1f}m | "
            f"{t4_wait:>5.1f}m | "
            f"{t1_harm / NUM_DAYS:>5.1f}/{t1_total / NUM_DAYS:<5.1f} | "
            f"{lives_saved_30d:>+17} | "
            f"{t2_harm / NUM_DAYS:>6.1f}/{t2_total / NUM_DAYS:<6.1f} | "
            f"{triage_util:>10.1f}%"
        )

    print(
        f"\nBaseline Daily Avg: {base_t1_harm / NUM_DAYS:.1f}/{t1_total / NUM_DAYS:.1f} T1 harm/day, "
        f"{base_t2_harm / NUM_DAYS:.1f}/{t2_total / NUM_DAYS:.1f} T2 delays/day."
    )


if __name__ == "__main__":
    main()