# LLM Cost Analyzer

A practical toolkit for calculating, comparing, and optimizing LLM costs across providers and model tiers. Built to answer the question every AI architect faces: *is it worth building an agent for this task?*

## What This Is

A framework for making data-driven model selection and deployment decisions. Instead of guessing token costs, you measure them with prototypes and project production costs with real data.

| Feature | What It Does |
|---------|-------------|
| **Cost comparison** | Side-by-side pricing across Claude, GPT, and Gemini model families |
| **Prototype measurement** | Run a task 3+ times and measure actual token consumption |
| **Model routing** | Recommend cheapest viable model per quality requirement tier |
| **Blended cost** | Calculate costs for multi-model architectures (cheap for simple, expensive for complex) |
| **ROI analysis** | Compare agent cost vs human cost with quality-adjusted savings |

## Quick Start

```bash
git clone https://github.com/joshmena/llm-cost-analyzer.git
cd llm-cost-analyzer
pip install anthropic

# Run cost comparison across all models
python -m examples.cost_analysis

# Measure real token usage for a task
python -m examples.cost_analysis --measure

# Run ROI analysis (agent vs human)
python -m examples.cost_analysis --roi
```

## Sample Output

```
LLM COST COMPARISON REPORT
======================================================================
Task profile: 1,200 input tokens, 600 output tokens
Volume: 5,000 tasks/day

Model                               Per Task      Daily      Monthly       Tier
-----------------------------------------------------------------------------
gemini-2.5-flash                    $0.0005     $2.70       $81.00       fast
gpt-4o-mini                         $0.0005     $2.63       $78.90       fast
claude-haiku-4-5-20251001           $0.0034    $16.80      $504.00       fast
gpt-4o                              $0.0090    $45.00    $1,350.00   balanced
claude-sonnet-4-20250514            $0.0126    $63.00    $1,890.00   balanced
gemini-2.5-pro                      $0.0075    $37.50    $1,125.00   frontier
claude-opus-4-6                     $0.0630   $315.00    $9,450.00   frontier

Max savings: $9,371.10/month (99%)
======================================================================

ROI ANALYSIS: Alert Triage Agent
============================================================
Volume: 5,000 alerts/day

Human cost:  $375,000.00/month (92% accuracy)
Agent cost:  $504.00/month (88% accuracy)

Raw savings: $374,496.00/month (99.9% ROI)
Quality-adjusted: $368,746.00/month

Annual savings: $4,493,952.00

Verdict: STRONG DEPLOY: High ROI with minimal accuracy tradeoff.
============================================================
```

## Key Concepts

### Model Routing
Not every task needs the most expensive model. Route by complexity:

```python
analyzer.calculate_blended_cost({
    "alert_triage":     ("claude-haiku-4-5-20251001", 5000),  # High volume, pattern matching
    "investigation":    ("claude-sonnet-4-20250514", 100),     # Complex reasoning
    "executive_report": ("claude-opus-4-6", 10),               # Highest quality
})
# Result: $550/month blended vs $9,450/month all-Opus
```

### Prototype Measurement
Don't guess token costs — measure them:

```python
profile = analyzer.measure_task(
    task_name="alert_triage",
    system_prompt="Your system prompt here...",
    user_message="Sample task input...",
    runs=5,
)
# Returns: avg input/output tokens, latency percentiles
```

### ROI Analysis
Compare agent deployment costs against human labor, adjusted for quality differences:

```python
roi = analyzer.roi_analysis(
    task_name="alert_triage",
    model="claude-haiku-4-5-20251001",
    tasks_per_day=5000,
    human_cost_per_task=2.50,  # $50/hr analyst, 3 min per alert
    human_accuracy=0.92,
    agent_accuracy=0.88,
)
```

## Why This Matters

At $500K+ AI roles, you're expected to answer: "Should we build this agent, and what will it cost?" This tool gives you the framework to answer with data instead of vibes.

## License

MIT

## Author

Josh Mena — [LinkedIn](https://linkedin.com/in/joshmena) · [GitHub](https://github.com/joshmena)
