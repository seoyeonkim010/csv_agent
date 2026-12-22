import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
from langchain_openai import ChatOpenAI

from .operators import infer_schema

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DEFAULT_DATA_DIR = REPO_ROOT / "csv_agent" / "data"
DATA_DIR = Path(os.getenv("CSV_AGENT_DATA_DIR", str(DEFAULT_DATA_DIR))).resolve()
ALLOW_MODEL_DATA = os.getenv("CSV_AGENT_ALLOW_MODEL_DATA", "false").strip().lower() == "true"
MAX_RESULT_ROWS = 100
llm = ChatOpenAI(
    model="gpt-5.4-mini", timeout=20, max_retries=0, max_tokens=4096, store=False
)


class CSVPlanAgentState(TypedDict, total=False):
    question: str
    csv_files: List[str]
    tables: Dict[str, pd.DataFrame]
    table_summaries: List[Dict[str, Any]]
    selected_table: Optional[str]
    selected_schema: Dict[str, str]
    plan: Dict[str, Any]
    result_df: Optional[pd.DataFrame]
    chart_plan: Dict[str, Any]
    summary: Optional[str]
    table: Optional[Dict[str, Any]]
    chart: Optional[Dict[str, Any]]
    insight: Optional[str]
    error: Optional[str]


def invoke_json(prompt: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    try:
        response = llm.invoke(prompt, response_format={"type": "json_object"})
        data = json.loads(response.content)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return fallback


def list_csv_files(data_dir: str | Path = DATA_DIR) -> List[str]:
    data_path = Path(data_dir)
    if not data_path.is_dir():
        return []

    return sorted(
        [
            path.name
            for path in data_path.iterdir()
            if path.suffix == ".csv" and not path.is_symlink() and path.is_file()
        ]
    )


def format_table_data(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "columns": list(df.columns),
        "rows": df.head(MAX_RESULT_ROWS).astype(str).values.tolist(),
    }


def serialize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (pd.Timedelta,)):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def serialize_records(df: pd.DataFrame, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    trimmed = df.head(limit) if limit is not None else df
    return [
        {column: serialize_value(value) for column, value in row.items()}
        for row in trimmed.to_dict(orient="records")
    ]


def _default_chart_title(question: str) -> str:
    return question.strip().rstrip("?") or "Chart"


def build_fallback_chart_plan(question: str, result_df: pd.DataFrame) -> Dict[str, Any]:
    schema = infer_schema(result_df)
    numeric_cols = [column for column, dtype in schema.items() if dtype == "number"]
    datetime_cols = [column for column, dtype in schema.items() if dtype == "datetime"]
    categorical_cols = [column for column, dtype in schema.items() if dtype in {"string", "bool"}]
    row_count = len(result_df)

    if row_count == 0:
        return {"steps": []}

    x_col = None
    chart_type = None
    steps: List[Dict[str, Any]] = []

    if datetime_cols and numeric_cols:
        x_col = datetime_cols[0]
        chart_type = "line"
    elif categorical_cols and numeric_cols:
        x_col = categorical_cols[0]
        if row_count <= 6 and len(numeric_cols) == 1:
            chart_type = "pie"
        elif len(numeric_cols) >= 2:
            chart_type = "composed"
        else:
            chart_type = "bar"
    elif len(numeric_cols) >= 2:
        x_col = numeric_cols[0]
        chart_type = "scatter"

    if not chart_type:
        return {"steps": []}

    if x_col:
        if chart_type != "scatter":
            steps.append(
                {
                    "op": "sort_data",
                    "sort_by": [{"column": x_col, "direction": "asc"}],
                }
            )
        steps.append(
            {
                "op": "set_x_axis",
                "column": x_col,
                "label": x_col.replace("_", " ").title(),
                "data_type": schema.get(x_col, "category"),
            }
        )
        if chart_type in {"line", "area"} and categorical_cols:
            group_candidates = [column for column in categorical_cols if column != x_col]
            if group_candidates:
                steps.append(
                    {
                        "op": "set_group_by",
                        "column": group_candidates[0],
                        "label": group_candidates[0].replace("_", " ").title(),
                    }
                )

    steps.append({"op": "set_chart_type", "type": chart_type})
    steps.append({"op": "set_title", "title": _default_chart_title(question)})

    if chart_type == "pie":
        y_col = numeric_cols[0]
        steps.append(
            {
                "op": "add_series",
                "column": y_col,
                "label": y_col.replace("_", " ").title(),
                "chart_type": "pie",
                "axis": "left",
            }
        )
    elif chart_type == "scatter":
        steps.append(
            {
                "op": "add_series",
                "column": numeric_cols[1],
                "label": numeric_cols[1].replace("_", " ").title(),
                "chart_type": "scatter",
                "axis": "left",
            }
        )
    elif chart_type == "composed":
        steps.append(
            {
                "op": "add_series",
                "column": numeric_cols[0],
                "label": numeric_cols[0].replace("_", " ").title(),
                "chart_type": "bar",
                "axis": "left",
            }
        )
        steps.append(
            {
                "op": "add_series",
                "column": numeric_cols[1],
                "label": numeric_cols[1].replace("_", " ").title(),
                "chart_type": "line",
                "axis": "right",
            }
        )
    else:
        for index, numeric_col in enumerate(numeric_cols[:2]):
            steps.append(
                {
                    "op": "add_series",
                    "column": numeric_col,
                    "label": numeric_col.replace("_", " ").title(),
                    "chart_type": chart_type,
                    "axis": "left" if index == 0 else "right",
                }
            )

    steps.append(
        {
            "op": "set_options",
            "show_labels": row_count <= 12,
            "show_legend": len(numeric_cols) > 1,
            "show_tooltip": True,
            "orientation": "vertical",
            "stacked": False,
        }
    )
    steps.append({"op": "limit_data", "k": min(20, row_count)})
    return {"steps": steps}


def generate_chart_plan(question: str, result_df: pd.DataFrame) -> Dict[str, Any]:
    if result_df.empty:
        return {"steps": []}

    schema = infer_schema(result_df)
    preview_rows = serialize_records(result_df, limit=10) if ALLOW_MODEL_DATA else []
    fallback = build_fallback_chart_plan(question, result_df)

    prompt = f"""
    You are a chart planning agent for a CSV analytics system.
    Build a strict JSON chart plan for the dataframe result below.

    User question:
    {question}

    Result schema:
    {json.dumps(schema, indent=2)}

    Sample rows:
    {json.dumps(preview_rows, indent=2)}

    Return strict JSON with a top-level "steps" array.

    The chart plan is executed in order. Use only these chart operators:
    - sort_data
      - fields:
        - sort_by: [{{"column": str, "direction": "asc"|"desc"}}]
    - limit_data
      - fields:
        - k: int
    - rename_columns
      - fields:
        - mapping: {{"old_name": "new_name"}}
    - set_chart_type
      - fields:
        - type: "bar"|"line"|"area"|"scatter"|"pie"|"composed"
    - set_title
      - fields:
        - title: str
        - subtitle: str optional
    - set_x_axis
      - fields:
        - column: str
        - label: str optional
        - data_type: "category"|"number"|"datetime" optional
    - set_group_by
      - fields:
        - column: str
        - label: str optional
    - add_series
      - fields:
        - column: str
        - label: str optional
        - axis: "left"|"right" optional
        - chart_type: "bar"|"line"|"area"|"scatter"|"pie" optional
        - color: str optional
        - stack_id: str optional
    - set_options
      - fields:
        - orientation: "vertical"|"horizontal" optional
        - stacked: bool optional
        - show_labels: bool optional
        - show_legend: bool optional
        - show_tooltip: bool optional
        - donut: bool optional

    Hard rules:
    - Use exact column names from the schema only.
    - Prefer charts that are easy to read and explain the answer.
    - For time series, prefer line or area charts.
    - For category comparisons, prefer bar charts.
    - For a share-of-total view with one metric and a few rows, pie is allowed.
    - Use "composed" when mixing bar and line or when a second y-axis is useful.
    - If two numeric measures differ in scale, put one on the right axis.
    - If there are many rows, sort and limit the data.
    - Enable labels only when the number of points is reasonably small.
    - Use `set_group_by` when one metric should be split into multiple series by a categorical column, such as one line per test program.
    - Keep the plan minimal but sufficient.
    - Example output JSON:
      {{
        "steps": [
          {{
            "op": "sort_data",
            "sort_by": [
              {{"column": "timestamp", "direction": "asc"}}
            ]
          }},
          {{
            "op": "limit_data",
            "k": 30
          }},
          {{
            "op": "set_chart_type",
            "type": "line"
          }},
          {{
            "op": "set_title",
            "title": "Daily Yield Trend by Test Program",
            "subtitle": "Yield over time for each test program"
          }},
          {{
            "op": "set_x_axis",
            "column": "timestamp",
            "label": "Date",
            "data_type": "datetime"
          }},
          {{
            "op": "set_group_by",
            "column": "test_program",
            "label": "Test Program"
          }},
          {{
            "op": "add_series",
            "column": "daily_yield",
            "label": "Daily Yield",
            "axis": "left",
            "chart_type": "line",
            "color": "#4dd0b3"
          }},
          {{
            "op": "set_options",
            "orientation": "vertical",
            "stacked": false,
            "show_labels": true,
            "show_legend": true,
            "show_tooltip": true
          }}
        ]
      }}
    - Return valid JSON only with no markdown or explanation.
    """

    plan = invoke_json(prompt, fallback)
    if not plan.get("steps"):
        return fallback
    return plan


def generate_insight(question: str, result_df: pd.DataFrame, chart: Optional[Dict[str, Any]]) -> Optional[str]:
    if result_df.empty or not chart:
        return None

    series = chart.get("series") or []
    insight_prompt = f"""
    You are a data analyst.

    User question:
    {question}

    Chart configuration:
    {json.dumps({
        "type": chart.get("type"),
        "x": chart.get("x"),
        "y": chart.get("y"),
        "y2": chart.get("y2"),
        "series": series,
        "options": chart.get("options"),
    }, indent=2)}

    Chart data sample:
    {json.dumps(chart.get("data", [])[:12], indent=2)}

    Provide ONE concise insight grounded in the data.
    Mention a trend, outlier, leading category, or contrast if one is visible.
    """

    try:
        return llm.invoke(insight_prompt).content.strip()
    except Exception:
        return None
