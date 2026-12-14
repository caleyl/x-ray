import copy
from analytics import SimulationMetrics
from charts import plot_accuracy_sweep, plot_realtime_resource_usage
from config import (
    ACCURACY_LEVELS,
    HospitalCapacity,
    MANUAL_BASELINE_ACCURACY,
    NUM_DAYS,
)
from hospital import AIHospitalER, ManualHospitalER
from models import Patient, UrgencyTier
from traffic import PatientGenerator


def run_30_days_manual(cohorts: list[list[Patient]], capacity: HospitalCapacity):
    all_patients: list[Patient] = []
    total_busy = {"nurses": 0.0, "xray": 0.0, "doctors": 0.0}
    total_time = 0.0
    sample_timeline = None

    for day_idx, day_cohort in enumerate(cohorts):
        day_patients = copy.deepcopy(day_cohort)
        er = ManualHospitalER(capacity=capacity, record_timeline=(day_idx == 0))
        total_time += er.run(day_patients)
        all_patients.extend(day_patients)
        for k in total_busy:
            total_busy[k] += er.busy_time[k]
        if day_idx == 0:
            sample_timeline = er.timeline

    metrics = SimulationMetrics(
        name=f"No-AI Baseline ({int(MANUAL_BASELINE_ACCURACY * 100)}% Acc, 1.5-3min Review | {NUM_DAYS} Days)",
        patients=all_patients,
        busy_time=total_busy,
        total_sim_time=total_time,
        capacity=capacity,
    )
    return metrics, sample_timeline


def run_30_days_ai(
    cohorts: list[list[Patient]], capacity: HospitalCapacity, accuracy: float
):
    all_patients: list[Patient] = []
    total_busy = {"nurses": 0.0, "xray": 0.0, "doctors": 0.0}
    total_time = 0.0
    sample_timeline = None

    for day_idx, day_cohort in enumerate(cohorts):
        day_patients = copy.deepcopy(day_cohort)
        er = AIHospitalER(
            capacity=capacity, accuracy=accuracy, record_timeline=(day_idx == 0)
        )
        total_time += er.run(day_patients)
        all_patients.extend(day_patients)
        for k in total_busy:
            total_busy[k] += er.busy_time[k]
        if day_idx == 0:
            sample_timeline = er.timeline

    metrics = SimulationMetrics(
        name=f"AI Triage ({int(accuracy * 100)}% Acc, 3s Review | {NUM_DAYS} Days)",
        patients=all_patients,
        busy_time=total_busy,
        total_sim_time=total_time,
        capacity=capacity,
    )
    return metrics, sample_timeline


def main():
    # 1. Generate 30 identical 24-hour cohorts (~572 patients/day, 3/10/25/62% tier mix)
    generator = PatientGenerator(seed=42)
    cohorts = [generator.generate_day() for _ in range(NUM_DAYS)]
    capacity = HospitalCapacity()

    # 2. Run 30-Day No-AI Baseline
    baseline, manual_timeline = run_30_days_manual(cohorts, capacity)
    baseline.print_report()

    t1_total = baseline.total_in_tier(UrgencyTier.LIFE_THREATENING)
    base_t1_harm = baseline.harm_count_by_tier(UrgencyTier.LIFE_THREATENING)
    base_t1_wait = baseline.avg_doctor_wait_by_tier(UrgencyTier.LIFE_THREATENING)

    # 3. Run 30-Day AI Accuracy Sweep (50% to 100% in 5% increments)
    print(f"\n{'=' * 94}")
    print(
        f"30-DAY AI ACCURACY SWEEP vs. NO-AI BASELINE "
        f"({int(MANUAL_BASELINE_ACCURACY * 100)}% Acc, 1.5-3min Manual Review)"
    )
    print(f"{'=' * 94}")
    header = (
        f"{'AI Acc':>6} | {'T1 Wait':>7} | {'T2 Wait':>7} | {'T4 Wait':>7} | "
        f"{'T1 Harm (30d)':>13} | {'Lives Saved (30d)':>17} | {'Nurse Util':>10}"
    )
    print(header)
    print("-" * len(header))

    sweep_rows = []
    ai_90_timeline = None

    for acc in ACCURACY_LEVELS:
        metrics, timeline = run_30_days_ai(cohorts, capacity, accuracy=acc)
        if round(acc, 2) == 0.90:
            ai_90_timeline = timeline

        t1_wait = metrics.avg_doctor_wait_by_tier(UrgencyTier.LIFE_THREATENING)
        t2_wait = metrics.avg_doctor_wait_by_tier(UrgencyTier.COMPROMISING_BODY_PART)
        t4_wait = metrics.avg_doctor_wait_by_tier(UrgencyTier.ROUTINE)
        t1_harm = metrics.harm_count_by_tier(UrgencyTier.LIFE_THREATENING)
        lives_saved = base_t1_harm - t1_harm
        nurse_util = metrics.utilization("nurses", capacity.triage_nurses)

        print(
            f"{int(acc * 100):>5}% | "
            f"{t1_wait:>5.1f}m | "
            f"{t2_wait:>5.1f}m | "
            f"{t4_wait:>5.1f}m | "
            f"{t1_harm:>6}/{t1_total:<6} | "
            f"{lives_saved:>+17} | "
            f"{nurse_util:>9.1f}%"
        )

        sweep_rows.append(
            {
                "accuracy_pct": int(acc * 100),
                "t1_wait": t1_wait,
                "lives_saved_30d": lives_saved,
            }
        )

    # 4. Generate Real-Time Resource Usage and Accuracy Sweep Graphs
    if manual_timeline is not None and ai_90_timeline is not None:
        plot_realtime_resource_usage(
            manual_timeline=manual_timeline,
            ai_timeline=ai_90_timeline,
            day_patients=cohorts[0],
            ai_accuracy_label="90%",
        )
    plot_accuracy_sweep(sweep_rows=sweep_rows, baseline_t1_wait=base_t1_wait)


if __name__ == "__main__":
    main()