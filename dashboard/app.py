
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = ROOT / "evidence"

st.set_page_config(
    page_title="Retrieval Assessment Dashboard",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Implement Retrievers Assessment")
st.caption("Dense • Sparse BM25 • Hybrid RRF • Metadata Filtering")

benchmark_path = REPORTS / "task5_benchmark.json"
evidence_path = EVIDENCE / "assessment_evidence.json"

if not benchmark_path.exists():
    st.error("Benchmark report not found. Run tasks\\task5_benchmark.py first.")
    st.stop()

if not evidence_path.exists():
    st.error("Evidence file not found. Run tasks\\generate_evidence.py first.")
    st.stop()

benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

strategies = {}
for name, metrics in benchmark.items():
    if isinstance(metrics, dict) and "recall_at_5" in metrics:
        strategies[name] = metrics

if not strategies:
    st.error("No benchmark strategy metrics were found.")
    st.stop()

st.subheader("Assessment Overview")

test_data = evidence.get("automated_tests", {})
task_data = evidence.get("tasks", {})

col1, col2, col3, col4 = st.columns(4)
col1.metric("Tasks Completed", f"{len(task_data)}/5")
col2.metric("Tests Passed", f"{test_data.get('passed', 0)}/{test_data.get('total', 0)}")
col3.metric("Test Failures", test_data.get("failed", 0))
col4.metric("Overall Status", evidence.get("overall_status", "unknown").title())

st.divider()
st.subheader("Retrieval Benchmark")

rows = []
for name, metrics in strategies.items():
    rows.append({
        "Strategy": name.title(),
        "Recall@5": metrics["recall_at_5"],
        "p95 Latency (ms)": metrics["p95_latency_ms"],
        "Mean Latency (ms)": metrics.get("mean_latency_ms", 0),
    })

df = pd.DataFrame(rows)

metric_col1, metric_col2, metric_col3 = st.columns(3)
for col, (_, row) in zip(
    [metric_col1, metric_col2, metric_col3],
    df.iterrows(),
):
    col.metric(
        f"{row['Strategy']} Recall@5",
        f"{row['Recall@5']:.1%}",
    )
    col.caption(f"p95: {row['p95 Latency (ms)']:.2f} ms")

st.dataframe(
    df.style.format({
        "Recall@5": "{:.1%}",
        "p95 Latency (ms)": "{:.2f}",
        "Mean Latency (ms)": "{:.2f}",
    }),
    use_container_width=True,
    hide_index=True,
)

left, right = st.columns(2)

with left:
    st.markdown("**Recall@5 Comparison**")
    st.bar_chart(df.set_index("Strategy")[["Recall@5"]])

with right:
    st.markdown("**p95 Latency Comparison (ms)**")
    st.bar_chart(df.set_index("Strategy")[["p95 Latency (ms)"]])

st.divider()
st.subheader("Task Completion")

for task_name, details in task_data.items():
    status = details.get("status", "unknown")
    st.write(
        f"{'✅' if status == 'passed' else '❌'} "
        f"**{task_name.replace('_', ' ').title()}** — {status.title()}"
    )

    if "filtered_documents" in details:
        st.caption(
            f"Documents matching metadata filter: "
            f"{details['filtered_documents']}"
        )

st.divider()
st.subheader("Evaluation Details")

st.write(f"**Python:** {evidence['environment']['python']}")
st.write(f"**Platform:** {evidence['environment']['platform']}")
st.write(f"**Generated:** {evidence['generated_at_utc']}")

st.info(
    "Benchmark results are based on the assessment's 12-document corpus "
    "and 12 labelled queries. Latency is environment-dependent."
)

st.caption("Implement Retrievers Assessment | LangChain for Agent Engineering")
