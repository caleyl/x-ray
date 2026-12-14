from typing import Dict, List
import simpy
from config import (
    HospitalCapacity,
    MANUAL_BASELINE_ACCURACY,
    MONITOR_INTERVAL_MINS,
    SIMULATION_DURATION_MINS,
)
from models import Patient, TierClassifier, UrgencyTier


class BaseHospitalER:
    """Shared SimPy discrete-event hospital engine and real-time resource monitor."""

    def __init__(self, capacity: HospitalCapacity, record_timeline: bool = False):
        self.env = simpy.Environment()
        self.capacity = capacity
        self.record_timeline = record_timeline

        self.nurses = simpy.Resource(self.env, capacity=capacity.triage_nurses)
        self.xray = simpy.PriorityResource(self.env, capacity=capacity.xray_machines)
        self.doctors = simpy.PriorityResource(self.env, capacity=capacity.er_doctors)

        self.busy_time: Dict[str, float] = {
            "nurses": 0.0,
            "xray": 0.0,
            "doctors": 0.0,
        }

        self.timeline: Dict[str, List[float]] = {
            "time_hours": [],
            "nurse_util_pct": [],
            "xray_util_pct": [],
            "doctor_util_pct": [],
            "total_waiting_queue": [],
            "doctor_waiting_queue": [],
        }

    def patient_journey(self, patient: Patient):
        raise NotImplementedError("Subclasses must implement patient_journey.")

    def _monitor_resources(self):
        while self.env.now <= SIMULATION_DURATION_MINS:
            self.timeline["time_hours"].append(self.env.now / 60.0)
            self.timeline["nurse_util_pct"].append(
                (self.nurses.count / self.capacity.triage_nurses) * 100.0
            )
            self.timeline["xray_util_pct"].append(
                (self.xray.count / self.capacity.xray_machines) * 100.0
            )
            self.timeline["doctor_util_pct"].append(
                (self.doctors.count / self.capacity.er_doctors) * 100.0
            )
            total_q = (
                len(self.nurses.queue)
                + len(self.xray.queue)
                + len(self.doctors.queue)
            )
            self.timeline["total_waiting_queue"].append(total_q)
            self.timeline["doctor_waiting_queue"].append(len(self.doctors.queue))
            yield self.env.timeout(MONITOR_INTERVAL_MINS)

    def _spawn_arrivals(self, patients: List[Patient]):
        for patient in patients:
            wait_until_arrival = patient.arrival_time - self.env.now
            if wait_until_arrival > 0:
                yield self.env.timeout(wait_until_arrival)
            self.env.process(self.patient_journey(patient))

    def run(self, patients: List[Patient]) -> float:
        if self.record_timeline:
            self.env.process(self._monitor_resources())
        self.env.process(self._spawn_arrivals(patients))
        self.env.run()
        return self.env.now


class ManualHospitalER(BaseHospitalER):
    """
    No-AI Baseline Pipeline:
    1. Triage Nurse Intake (obvious emergencies fast-tracked immediately)
    2. X-Ray Scan
    3. Manual X-Ray Review & Tier Assignment for non-obvious cases (1.5-3m @ 85% acc)
    4. Priority ER Doctor Consultation (2-5 mins)
    """

    def __init__(self, capacity: HospitalCapacity, record_timeline: bool = False):
        super().__init__(capacity, record_timeline=record_timeline)
        self.classifier = TierClassifier(
            accuracy=MANUAL_BASELINE_ACCURACY, use_ai_draws=False
        )

    def patient_journey(self, patient: Patient):
        # 1. Triage Nurse Intake
        with self.nurses.request() as req:
            yield req
            patient.intake_start = self.env.now
            yield self.env.timeout(patient.intake_duration)
            self.busy_time["nurses"] += patient.intake_duration

        if patient.is_clinically_obvious:
            # Visually critical at intake -> Priority 1 X-ray, skips second nurse queue
            patient.assigned_tier = UrgencyTier.LIFE_THREATENING
            with self.xray.request(priority=1) as req:
                yield req
                patient.xray_start = self.env.now
                yield self.env.timeout(patient.xray_duration)
                self.busy_time["xray"] += patient.xray_duration
        else:
            # Standard X-Ray followed by manual nurse X-ray evaluation
            with self.xray.request(priority=3) as req:
                yield req
                patient.xray_start = self.env.now
                yield self.env.timeout(patient.xray_duration)
                self.busy_time["xray"] += patient.xray_duration

            with self.nurses.request() as req:
                yield req
                yield self.env.timeout(patient.manual_review_duration)
                self.busy_time["nurses"] += patient.manual_review_duration
                patient.assigned_tier = self.classifier.classify(patient)

        # Priority ER Doctor Consult (2-5 minutes)
        priority = int(patient.assigned_tier)
        with self.doctors.request(priority=priority) as req:
            yield req
            patient.doctor_start = self.env.now
            yield self.env.timeout(patient.doctor_duration)
            self.busy_time["doctors"] += patient.doctor_duration

        patient.discharge_time = self.env.now


class AIHospitalER(BaseHospitalER):
    """
    AI-Assisted Pipeline:
    1. Triage Nurse Intake
    2. X-Ray Scan + 3-Second AI Classification (50%-100% accuracy)
    3. Priority ER Doctor Consultation (2-5 mins)
    """

    def __init__(
        self,
        capacity: HospitalCapacity,
        accuracy: float = 0.90,
        record_timeline: bool = False,
    ):
        super().__init__(capacity, record_timeline=record_timeline)
        self.classifier = TierClassifier(accuracy=accuracy, use_ai_draws=True)

    def patient_journey(self, patient: Patient):
        # 1. Triage Nurse Intake
        with self.nurses.request() as req:
            yield req
            patient.intake_start = self.env.now
            yield self.env.timeout(patient.intake_duration)
            self.busy_time["nurses"] += patient.intake_duration

        # 2. X-Ray Scan + 3-Second AI Classification
        xray_priority = 1 if patient.is_clinically_obvious else 3
        with self.xray.request(priority=xray_priority) as req:
            yield req
            patient.xray_start = self.env.now
            yield self.env.timeout(patient.xray_duration + patient.ai_inference_duration)
            self.busy_time["xray"] += patient.xray_duration
            if patient.is_clinically_obvious:
                patient.assigned_tier = UrgencyTier.LIFE_THREATENING
            else:
                patient.assigned_tier = self.classifier.classify(patient)

        # 3. Priority ER Doctor Consult (2-5 minutes)
        priority = int(patient.assigned_tier)
        with self.doctors.request(priority=priority) as req:
            yield req
            patient.doctor_start = self.env.now
            yield self.env.timeout(patient.doctor_duration)
            self.busy_time["doctors"] += patient.doctor_duration

        patient.discharge_time = self.env.now