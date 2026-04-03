"""
LLM Cost Analyzer — Token Economics for Production AI

A practical toolkit for calculating, comparing, and optimizing
LLM costs across providers and model tiers.

Skill demonstrated: Cost & Token Economics (Skill 7)
"Is it worth it to build an agent for this job?"
"""

import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import anthropic


# ============================================================
# MODEL PRICING DATABASE (March 2026)
# Prices per 1M tokens. Update as providers change pricing.
# ============================================================
MODEL_CATALOG = {
    # Anthropic
    "claude-opus-4-6": {
        "provider": "Anthropic", "tier": "frontier",
        "input": 15.00, "output": 75.00,
        "context_window": 200_000, "max_output": 32_000,
    },
    "claude-sonnet-4-20250514": {
        "provider": "Anthropic", "tier": "balanced",
        "input": 3.00, "output": 15.00,
        "context_window": 200_000, "max_output": 16_000,
    },
    "claude-haiku-4-5-20251001": {
        "provider": "Anthropic", "tier": "fast",
        "input": 0.80, "output": 4.00,
        "context_window": 200_000, "max_output": 8_000,
    },
    # OpenAI
    "gpt-4o": {
        "provider": "OpenAI", "tier": "balanced",
        "input": 2.50, "output": 10.00,
        "context_window": 128_000, "max_output": 16_384,
    },
    "gpt-4o-mini": {
        "provider": "OpenAI", "tier": "fast",
        "input": 0.15, "output": 0.60,
        "context_window": 128_000, "max_output": 16_384,
    },
    # Google
    "gemini-2.5-pro": {
        "provider": "Google", "tier": "frontier",
        "input": 1.25, "output": 10.00,
        "context_window": 1_000_000, "max_output": 65_536,
    },
    "gemini-2.5-flash": {
        "provider": "Google", "tier": "fast",
        "input": 0.15, "output": 0.60,
        "context_window": 1_000_000, "max_output": 65_536,
    },
}


@dataclass
class TaskProfile:
    """Measured token usage profile for a task type."""
    task_name: str
    avg_input_tokens: int
    avg_output_tokens: int
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    sample_count: int = 0
    measurements: list = field(default_factory=list)


@dataclass
class CostEstimate:
    """Cost estimate for running a task on a specific model."""
    model: str
    provider: str
    tier: str
    cost_per_task: float
    daily_cost: float
    monthly_cost: float
    annual_cost: float
    input_cost_pct: float
    output_cost_pct: float


@dataclass
class RoutingDecision:
    """Model routing recommendation for a task."""
    task_name: str
    recommended_model: str
    reason: str
    cost_per_task: float
    monthly_savings_vs_frontier: float
    quality_tradeoff: str


class CostAnalyzer:
    """
    Analyzes and compares LLM costs across models and providers.

    Provides:
    - Cost estimation for task types across all models
    - Prototype measurement (run a task and measure actual token usage)
    - Model routing recommendations based on cost-quality tradeoffs
    - ROI analysis for agent deployment decisions
    - Blended cost calculation for multi-model architectures
    """

    def __init__(self, catalog: Optional[dict] = None):
        self.catalog = catalog or MODEL_CATALOG
        self.task_profiles: dict[str, TaskProfile] = {}

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        tasks_per_day: int = 1,
        model: Optional[str] = None,
    ) -> list[CostEstimate] | CostEstimate:
        """
        Estimate costs across all models (or a specific model).

        Returns a list of CostEstimate objects sorted by monthly cost.
        """
        models = {model: self.catalog[model]} if model else self.catalog
        estimates = []

        for model_name, pricing in models.items():
            input_cost = (input_tokens / 1_000_000) * pricing["input"]
            output_cost = (output_tokens / 1_000_000) * pricing["output"]
            total = input_cost + output_cost
            daily = total * tasks_per_day
            monthly = daily * 30
            annual = daily * 365

            total_cost = input_cost + output_cost
            estimates.append(CostEstimate(
                model=model_name,
                provider=pricing["provider"],
                tier=pricing["tier"],
                cost_per_task=round(total, 6),
                daily_cost=round(daily, 4),
                monthly_cost=round(monthly, 2),
                annual_cost=round(annual, 2),
                input_cost_pct=round(input_cost / total_cost * 100, 1) if total_cost else 0,
                output_cost_pct=round(output_cost / total_cost * 100, 1) if total_cost else 0,
            ))

        estimates.sort(key=lambda e: e.monthly_cost)

        if model:
            return estimates[0]
        return estimates

    def measure_task(
        self,
        task_name: str,
        system_prompt: str,
        user_message: str,
        model: str = "claude-sonnet-4-20250514",
        runs: int = 3,
    ) -> TaskProfile:
        """
        Measure actual token consumption for a task type by running prototypes.

        Runs the task multiple times and records token usage statistics.
        This is how you get real data instead of guessing.
        """
        client = anthropic.Anthropic()
        measurements = []

        print(f"\nMeasuring '{task_name}' across {runs} runs on {model}...")

        for i in range(runs):
            start = time.time()
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                temperature=0.0,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
            latency = (time.time() - start) * 1000

            measurement = {
                "run": i + 1,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "latency_ms": round(latency, 1),
            }
            measurements.append(measurement)
            print(f"  Run {i+1}: {measurement['input_tokens']}in / {measurement['output_tokens']}out ({latency:.0f}ms)")

        avg_input = int(sum(m["input_tokens"] for m in measurements) / len(measurements))
        avg_output = int(sum(m["output_tokens"] for m in measurements) / len(measurements))
        latencies = sorted(m["latency_ms"] for m in measurements)
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)] if len(latencies) >= 2 else latencies[-1]

        profile = TaskProfile(
            task_name=task_name,
            avg_input_tokens=avg_input,
            avg_output_tokens=avg_output,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            sample_count=runs,
            measurements=measurements,
        )
        self.task_profiles[task_name] = profile
        return profile

    def recommend_model(
        self,
        task_name: str,
        tasks_per_day: int,
        quality_requirement: str = "balanced",
    ) -> RoutingDecision:
        """
        Recommend the optimal model for a task based on cost and quality.

        quality_requirement:
          - "frontier": Must use the best model available
          - "balanced": Good quality, reasonable cost
          - "fast": Cheapest viable option
        """
        profile = self.task_profiles.get(task_name)
        if not profile:
            raise ValueError(f"No measurements for task '{task_name}'. Run measure_task() first.")

        estimates = self.estimate_cost(
            profile.avg_input_tokens,
            profile.avg_output_tokens,
            tasks_per_day,
        )

        tier_map = {
            "frontier": ["frontier"],
            "balanced": ["balanced", "frontier"],
            "fast": ["fast", "balanced", "frontier"],
        }
        acceptable_tiers = tier_map.get(quality_requirement, ["balanced"])

        # Find cheapest model in acceptable tiers
        for estimate in estimates:
            if estimate.tier in acceptable_tiers:
                recommended = estimate
                break
        else:
            recommended = estimates[0]

        # Calculate savings vs frontier
        frontier_costs = [e for e in estimates if e.tier == "frontier"]
        frontier_monthly = max(e.monthly_cost for e in frontier_costs) if frontier_costs else 0
        savings = frontier_monthly - recommended.monthly_cost

        quality_notes = {
            "frontier": "Highest quality, highest cost. Use for complex reasoning tasks.",
            "balanced": "Strong quality at moderate cost. Good default for most tasks.",
            "fast": "Adequate for pattern matching and classification. Significant cost savings.",
        }

        return RoutingDecision(
            task_name=task_name,
            recommended_model=recommended.model,
            reason=f"Best {quality_requirement}-tier option at ${recommended.cost_per_task:.4f}/task",
            cost_per_task=recommended.cost_per_task,
            monthly_savings_vs_frontier=round(savings, 2),
            quality_tradeoff=quality_notes.get(recommended.tier, ""),
        )

    def calculate_blended_cost(
        self,
        routing_table: dict[str, tuple[str, int]],
    ) -> dict:
        """
        Calculate blended cost for a multi-model architecture.

        Args:
            routing_table: {task_name: (model, tasks_per_day)}

        Example:
            analyzer.calculate_blended_cost({
                "alert_triage": ("claude-haiku-4-5-20251001", 5000),
                "investigation": ("claude-sonnet-4-20250514", 100),
                "executive_report": ("claude-opus-4-6", 10),
            })
        """
        results = {"tasks": {}, "totals": {}}
        total_daily = 0.0
        total_tasks = 0

        for task_name, (model, daily_volume) in routing_table.items():
            profile = self.task_profiles.get(task_name)
            if not profile:
                results["tasks"][task_name] = {"error": "No measurement data"}
                continue

            estimate = self.estimate_cost(
                profile.avg_input_tokens,
                profile.avg_output_tokens,
                daily_volume,
                model=model,
            )

            results["tasks"][task_name] = {
                "model": model,
                "daily_volume": daily_volume,
                "cost_per_task": estimate.cost_per_task,
                "daily_cost": estimate.daily_cost,
                "monthly_cost": estimate.monthly_cost,
            }
            total_daily += estimate.daily_cost
            total_tasks += daily_volume

        results["totals"] = {
            "total_daily_tasks": total_tasks,
            "total_daily_cost": round(total_daily, 4),
            "total_monthly_cost": round(total_daily * 30, 2),
            "total_annual_cost": round(total_daily * 365, 2),
            "blended_cost_per_task": round(total_daily / total_tasks, 6) if total_tasks else 0,
        }
        return results

    def roi_analysis(
        self,
        task_name: str,
        model: str,
        tasks_per_day: int,
        human_cost_per_task: float,
        human_accuracy: float = 0.95,
        agent_accuracy: float = 0.90,
    ) -> dict:
        """
        Calculate ROI of deploying an agent vs human workers.

        Args:
            human_cost_per_task: Fully loaded cost of a human doing this task
            human_accuracy: Human accuracy rate on this task
            agent_accuracy: Measured agent accuracy rate
        """
        profile = self.task_profiles.get(task_name)
        if not profile:
            raise ValueError(f"No measurements for '{task_name}'")

        estimate = self.estimate_cost(
            profile.avg_input_tokens,
            profile.avg_output_tokens,
            tasks_per_day,
            model=model,
        )

        human_daily = human_cost_per_task * tasks_per_day
        agent_daily = estimate.daily_cost
        savings_daily = human_daily - agent_daily
        savings_monthly = savings_daily * 30
        roi_pct = (savings_daily / human_daily * 100) if human_daily else 0

        # Quality-adjusted savings (account for accuracy difference)
        accuracy_gap = human_accuracy - agent_accuracy
        error_cost_estimate = accuracy_gap * tasks_per_day * human_cost_per_task * 0.5
        quality_adjusted_savings = savings_daily - error_cost_estimate

        return {
            "task": task_name,
            "model": model,
            "volume": {"tasks_per_day": tasks_per_day, "tasks_per_month": tasks_per_day * 30},
            "human_cost": {
                "per_task": human_cost_per_task,
                "daily": round(human_daily, 2),
                "monthly": round(human_daily * 30, 2),
                "accuracy": f"{human_accuracy:.0%}",
            },
            "agent_cost": {
                "per_task": estimate.cost_per_task,
                "daily": round(agent_daily, 4),
                "monthly": estimate.monthly_cost,
                "accuracy": f"{agent_accuracy:.0%}",
            },
            "savings": {
                "daily": round(savings_daily, 2),
                "monthly": round(savings_monthly, 2),
                "annual": round(savings_daily * 365, 2),
                "roi_percent": round(roi_pct, 1),
            },
            "quality_adjusted": {
                "daily_savings": round(quality_adjusted_savings, 2),
                "monthly_savings": round(quality_adjusted_savings * 30, 2),
                "note": f"Accounts for {accuracy_gap:.0%} accuracy gap between human and agent",
            },
            "recommendation": self._roi_recommendation(roi_pct, accuracy_gap),
        }

    def _roi_recommendation(self, roi_pct: float, accuracy_gap: float) -> str:
        if roi_pct > 90 and accuracy_gap < 0.05:
            return "STRONG DEPLOY: High ROI with minimal accuracy tradeoff."
        elif roi_pct > 70:
            return "DEPLOY WITH MONITORING: Good ROI. Implement sampling-based human review."
        elif roi_pct > 30:
            return "HYBRID RECOMMENDED: Use agent for initial triage, human for final review."
        else:
            return "RE-EVALUATE: ROI may not justify deployment. Consider different task scope."

    def comparison_report(
        self,
        input_tokens: int,
        output_tokens: int,
        tasks_per_day: int,
    ) -> str:
        """Generate a human-readable cost comparison report."""
        estimates = self.estimate_cost(input_tokens, output_tokens, tasks_per_day)

        lines = [
            f"\n{'='*70}",
            f"LLM COST COMPARISON REPORT",
            f"{'='*70}",
            f"Task profile: {input_tokens:,} input tokens, {output_tokens:,} output tokens",
            f"Volume: {tasks_per_day:,} tasks/day",
            f"",
            f"{'Model':<35} {'Per Task':>10} {'Daily':>10} {'Monthly':>12} {'Tier':>10}",
            f"{'-'*77}",
        ]

        for e in estimates:
            lines.append(
                f"{e.model:<35} ${e.cost_per_task:>8.4f} ${e.daily_cost:>8.2f} "
                f"${e.monthly_cost:>10.2f} {e.tier:>10}"
            )

        cheapest = estimates[0]
        priciest = estimates[-1]
        savings = priciest.monthly_cost - cheapest.monthly_cost

        lines.extend([
            f"",
            f"Cheapest: {cheapest.model} at ${cheapest.monthly_cost:.2f}/month",
            f"Most expensive: {priciest.model} at ${priciest.monthly_cost:.2f}/month",
            f"Max savings: ${savings:.2f}/month ({savings/priciest.monthly_cost*100:.0f}%)" if priciest.monthly_cost else "",
            f"{'='*70}\n",
        ])
        return "\n".join(lines)
