import copy
from analytics import SimulationMetrics
from config import HospitalCapacity
from hospital import AIHospitalER, ManualHospitalER
from traffic import PatientGenerator


def main():
    # 1. Generate one identical 24-hour patient cohort for fair A/B comparison
    generator = PatientGenerator(seed=42)
    base_cohort = generator.generate_day()

    manual_patients = copy.deepcopy(base_cohort)
    ai_patients = copy.deepcopy(base_cohort)

    # 2. Configure hospital staffing & equipment
    capacity = HospitalCapacity(
        triage_nurses=2,
        xray_machines=2,
        er_doctors=3,
    )

    # 3. Run Scenario A: Manual Triage Baseline
    manual_er = ManualHospitalER(capacity=capacity, seed=7)
    manual_end_time = manual_er.run(manual_patients)
    manual_metrics = SimulationMetrics(
        name="Manual Triage (Baseline)",
        patients=manual_patients,
        busy_time=manual_er.busy_time,
        total_sim_time=manual_end_time,
        capacity=capacity,
    )

    # 4. Run Scenario B: AI-Assisted Triage
    ai_er = AIHospitalER(capacity=capacity, seed=7)
    ai_end_time = ai_er.run(ai_patients)
    ai_metrics = SimulationMetrics(
        name="AI-Assisted Triage",
        patients=ai_patients,
        busy_time=ai_er.busy_time,
        total_sim_time=ai_end_time,
        capacity=capacity,
    )

    # 5. Display Comparison
    manual_metrics.print_report()
    ai_metrics.print_report()

    lives_saved = manual_metrics.critical_events_count() - ai_metrics.critical_events_count()
    print(f"\n>>> NET CRITICAL EVENTS PREVENTED BY AI TRIAGE: {lives_saved} <<<\n")


if __name__ == "__main__":
    main()