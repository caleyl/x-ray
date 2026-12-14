from typing import Dict, List
import matplotlib
matplotlib.use("Agg")  # Render PNGs directly without requiring Tcl/Tk GUI windows
import matplotlib.pyplot as plt
from models import Patient, UrgencyTier


def _smooth(values: List[float], window: int = 4) -> List[float]:
    """20-minute moving average (4 x 5-min samples) for readable utilization curves."""
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start : i + 1]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed


def plot_realtime_resource_usage(
    manual_timeline: Dict[str, List[float]],
    ai_timeline: Dict[str, List[float]],
    day_patients: List[Patient],
    ai_accuracy_label: str = "90%",
    output_path: str = "realtime_resource_usage.png",
):
    hours = manual_timeline["time_hours"]
    t1_arrival_hours = [
        p.arrival_time / 60.0
        for p in day_patients
        if p.true_tier == UrgencyTier.LIFE_THREATENING
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

    # Highlight morning (09:00-11:00) and evening (19:00-21:00) rush hours
    for idx, ax in enumerate(axes):
        ax.axvspan(
            9, 11, color="#f39c12", alpha=0.14,
            label="Rush Hours (09–11 & 19–21)" if idx == 0 else "",
        )
        ax.axvspan(19, 21, color="#f39c12", alpha=0.14)

    # Panel 1: Triage Nurse Utilization (Bottleneck Removal)
    axes[0].plot(
        hours,
        _smooth(manual_timeline["nurse_util_pct"]),
        color="#c0392b",
        linewidth=2,
        label="No AI (Manual 1.5-3min Review)",
    )
    axes[0].plot(
        hours,
        _smooth(ai_timeline["nurse_util_pct"]),
        color="#2980b9",
        linewidth=2,
        label=f"With AI ({ai_accuracy_label} Acc, 3s Review)",
    )
    axes[0].set_ylabel("Nurse Util (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title(
        f"Real-Time 24h Resource Usage & Queue Spikes "
        f"(Sample Day: {len(day_patients)} Patients, {len(t1_arrival_hours)} Tier 1 Emergencies)"
    )
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=3)
    axes[0].grid(alpha=0.25)

    # Panel 2: Doctor Waiting Queue + Tier 1 Arrival Markers
    axes[1].plot(
        hours,
        manual_timeline["doctor_waiting_queue"],
        color="#c0392b",
        linewidth=1.8,
        label="No AI Doctor Queue",
    )
    axes[1].plot(
        hours,
        ai_timeline["doctor_waiting_queue"],
        color="#16a085",
        linewidth=1.8,
        label=f"With AI ({ai_accuracy_label}) Doctor Queue",
    )
    axes[1].scatter(
        t1_arrival_hours,
        [0.4] * len(t1_arrival_hours),
        color="#e74c3c",
        marker="^",
        s=45,
        zorder=5,
        label="Tier 1 Emergency Arrival (Preempts Queue)",
    )
    axes[1].set_ylabel("Patients Waiting for Doctor")
    axes[1].legend(loc="upper left", fontsize=8.5, ncol=3)
    axes[1].grid(alpha=0.25)

    # Panel 3: Total ER Waiting Queue Across All Stations
    axes[2].plot(
        hours,
        manual_timeline["total_waiting_queue"],
        color="#c0392b",
        linewidth=1.8,
        label="No AI Total ER Queue",
    )
    axes[2].plot(
        hours,
        ai_timeline["total_waiting_queue"],
        color="#2980b9",
        linewidth=1.8,
        label=f"With AI ({ai_accuracy_label}) Total ER Queue",
    )
    axes[2].set_ylabel("Total Patients Waiting")
    axes[2].set_xlabel("Hour of Day (00:00 – 24:00)")
    axes[2].set_xticks(range(0, 25, 2))
    axes[2].legend(loc="upper left", fontsize=8.5, ncol=2)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved real-time resource chart -> {output_path}")


def plot_accuracy_sweep(
    sweep_rows: List[dict],
    baseline_t1_wait: float,
    output_path: str = "accuracy_sweep_impact.png",
):
    accuracies = [row["accuracy_pct"] for row in sweep_rows]
    lives_saved = [row["lives_saved_30d"] for row in sweep_rows]
    t1_waits = [row["t1_wait"] for row in sweep_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: 30-Day Net Tier 1 Lives Saved vs. No-AI Baseline (85% Acc, 2-4m)
    colors = ["#e74c3c" if val < 0 else "#27ae60" for val in lives_saved]
    ax1.bar(accuracies, lives_saved, width=3.4, color=colors, edgecolor="black", alpha=0.85)
    ax1.axhline(0, color="black", linewidth=1.2, linestyle="--", label="No-AI Baseline (85% Acc)")
    ax1.set_title("30-Day Net Tier 1 Lives Saved vs. No-AI Baseline")
    ax1.set_xlabel("AI Model Accuracy (%)")
    ax1.set_ylabel("Net Critical Events Prevented (30 Days)")
    ax1.set_xticks(accuracies)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    # Right: Average Tier 1 Door-to-Doctor Wait Time
    ax2.plot(accuracies, t1_waits, marker="o", color="#2980b9", linewidth=2.2, label="AI Triage T1 Wait")
    ax2.axhline(
        baseline_t1_wait,
        color="#c0392b",
        linestyle="--",
        linewidth=1.5,
        label=f"No-AI Baseline ({baseline_t1_wait:.1f}m)",
    )
    ax2.axhline(10.0, color="#e67e22", linestyle=":", linewidth=1.5, label="10.0m Critical Limit")
    ax2.set_title("Tier 1 Average Door-to-Doctor Wait Time")
    ax2.set_xlabel("AI Model Accuracy (%)")
    ax2.set_ylabel("Wait Time (Minutes)")
    ax2.set_xticks(accuracies)
    ax2.legend()
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved accuracy sweep chart -> {output_path}")