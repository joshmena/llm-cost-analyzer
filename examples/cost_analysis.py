#!/usr/bin/env python3
"""
LLM Cost Analysis Examples

Usage:
    python -m examples.cost_analysis                      # Run full comparison
    python -m examples.cost_analysis --measure             # Measure real token usage
    python -m examples.cost_analysis --roi                 # ROI analysis
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analyzer import CostAnalyzer


def run_comparison(analyzer: CostAnalyzer):
    """Compare costs across all models for common security AI tasks."""
    print("\n" + "="*70)
    print("SECURITY AI TASK COST COMPARISON")
    print("="*70)

    tasks = {
        "Alert Triage (simple)":   {"input": 800,   "output": 400,  "daily": 5000},
        "Alert Triage (complex)":  {"input": 2000,  "output": 1000, "daily": 500},
        "Log Analysis":            {"input": 4000,  "output": 1500, "daily": 200},
        "Policy Check":            {"input": 3000,  "output": 800,  "daily": 200},
        "Investigation Report":    {"input": 6000,  "output": 3000, "daily": 50},
        "Executive Summary":       {"input": 8000,  "output": 2000, "daily": 10},
    }

    for task_name, params in tasks.items():
        print(analyzer.comparison_report(
            params["input"], params["output"], params["daily"]
        ))


def run_measurement(analyzer: CostAnalyzer):
    """Measure actual token usage for a security triage task."""
    print("\nMeasuring real token consumption...")

    profile = analyzer.measure_task(
        task_name="alert_triage",
        system_prompt=(
            "You are a security alert triage agent. Classify the alert, "
            "assign severity (critical/high/medium/low/informational), "
            "and determine escalation routing. Respond in JSON."
        ),
        user_message=(
            "Alert: Multiple failed SSH login attempts (247 in 5 minutes) "
            "from IP 198.51.100.45 against server db-prod-01. Source IP "
            "is not in any allowlist. Last successful login from this IP: never."
        ),
        model="claude-sonnet-4-20250514",
        runs=3,
    )

    print(f"\nTask Profile: {profile.task_name}")
    print(f"  Avg input tokens:  {profile.avg_input_tokens:,}")
    print(f"  Avg output tokens: {profile.avg_output_tokens:,}")
    print(f"  P50 latency: {profile.p50_latency_ms:.0f}ms")

    # Now compare costs across models with real data
    print(analyzer.comparison_report(
        profile.avg_input_tokens,
        profile.avg_output_tokens,
        tasks_per_day=5000,
    ))

    # Get routing recommendation
    for quality in ["frontier", "balanced", "fast"]:
        rec = analyzer.recommend_model("alert_triage", 5000, quality)
        print(f"  [{quality}] -> {rec.recommended_model}: "
              f"${rec.cost_per_task:.4f}/task, "
              f"saves ${rec.monthly_savings_vs_frontier:.2f}/mo vs frontier")


def run_roi(analyzer: CostAnalyzer):
    """Run ROI analysis for agent deployment."""
    # Use estimated profile if no measurements exist
    if "alert_triage" not in analyzer.task_profiles:
        from src.analyzer import TaskProfile
        analyzer.task_profiles["alert_triage"] = TaskProfile(
            task_name="alert_triage",
            avg_input_tokens=1200,
            avg_output_tokens=600,
            sample_count=0,
        )

    roi = analyzer.roi_analysis(
        task_name="alert_triage",
        model="claude-haiku-4-5-20251001",
        tasks_per_day=5000,
        human_cost_per_task=2.50,  # ~$50/hr analyst, 3 min per alert
        human_accuracy=0.92,
        agent_accuracy=0.88,
    )

    print(f"\n{'='*60}")
    print(f"ROI ANALYSIS: Alert Triage Agent")
    print(f"{'='*60}")
    print(f"Volume: {roi['volume']['tasks_per_day']:,} alerts/day")
    print(f"\nHuman cost:  ${roi['human_cost']['monthly']:.2f}/month ({roi['human_cost']['accuracy']} accuracy)")
    print(f"Agent cost:  ${roi['agent_cost']['monthly']:.2f}/month ({roi['agent_cost']['accuracy']} accuracy)")
    print(f"\nRaw savings: ${roi['savings']['monthly']:.2f}/month ({roi['savings']['roi_percent']}% ROI)")
    print(f"Quality-adjusted: ${roi['quality_adjusted']['monthly_savings']:.2f}/month")
    print(f"  ({roi['quality_adjusted']['note']})")
    print(f"\nAnnual savings: ${roi['savings']['annual']:,.2f}")
    print(f"\nVerdict: {roi['recommendation']}")
    print(f"{'='*60}\n")

    # Blended cost for multi-model architecture
    analyzer.task_profiles["investigation"] = TaskProfile(
        task_name="investigation", avg_input_tokens=5000, avg_output_tokens=2500,
    )
    analyzer.task_profiles["executive_report"] = TaskProfile(
        task_name="executive_report", avg_input_tokens=8000, avg_output_tokens=3000,
    )

    blended = analyzer.calculate_blended_cost({
        "alert_triage": ("claude-haiku-4-5-20251001", 5000),
        "investigation": ("claude-sonnet-4-20250514", 100),
        "executive_report": ("claude-opus-4-6", 10),
    })

    print(f"\n{'='*60}")
    print(f"BLENDED COST: Multi-Model Architecture")
    print(f"{'='*60}")
    for task, data in blended["tasks"].items():
        if "error" not in data:
            print(f"  {task}: {data['model'].split('-')[1]} x {data['daily_volume']}/day = ${data['monthly_cost']:.2f}/mo")
    print(f"\n  Total: ${blended['totals']['total_monthly_cost']:.2f}/month")
    print(f"  Blended cost: ${blended['totals']['blended_cost_per_task']:.6f}/task")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="LLM Cost Analysis")
    parser.add_argument("--measure", action="store_true", help="Measure real token usage")
    parser.add_argument("--roi", action="store_true", help="Run ROI analysis")
    args = parser.parse_args()

    analyzer = CostAnalyzer()

    if args.measure:
        run_measurement(analyzer)
    elif args.roi:
        run_roi(analyzer)
    else:
        run_comparison(analyzer)
        run_roi(analyzer)


if __name__ == "__main__":
    main()
