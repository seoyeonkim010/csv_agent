from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

import pandas as pd

from .operators import (
    SortSpec,
    ensure_columns_exist,
    limit_rows,
    rename_columns,
    sort_rows,
)


@dataclass
class ChartSeriesSpec:
    column: str
    label: Optional[str] = None
    axis: Literal["left", "right"] = "left"
    chart_type: Optional[Literal["bar", "line", "area", "scatter", "pie"]] = None
    color: Optional[str] = None
    stack_id: Optional[str] = None


@dataclass
class ChartAxisSpec:
    column: str
    label: Optional[str] = None
    data_type: Optional[Literal["category", "number", "datetime"]] = None


def serialize_chart_value(value: Any) -> Any:
    """Convert pandas/scalar values into JSON-safe chart payload values."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def serialize_chart_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Serialize a dataframe into chart-ready row dictionaries."""
    return [
        {column: serialize_chart_value(value) for column, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def set_chart_type(chart: Dict[str, Any], chart_type: str) -> Dict[str, Any]:
    """Return a chart spec with its top-level chart type updated."""
    out = chart.copy()
    out["type"] = chart_type
    return out


def set_chart_title(chart: Dict[str, Any], title: str, subtitle: Optional[str] = None) -> Dict[str, Any]:
    """Attach a title and optional subtitle to the chart spec."""
    out = chart.copy()
    out["title"] = title
    if subtitle:
        out["subtitle"] = subtitle
    return out


def set_x_axis(chart: Dict[str, Any], spec: ChartAxisSpec) -> Dict[str, Any]:
    """Configure the x-axis column and its display metadata."""
    out = chart.copy()
    out["x"] = spec.column
    options = dict(out.get("options", {}))
    x_axis = dict(options.get("x_axis", {}))
    x_axis["column"] = spec.column
    if spec.label:
        x_axis["label"] = spec.label
    if spec.data_type:
        x_axis["data_type"] = spec.data_type
    options["x_axis"] = x_axis
    out["options"] = options
    return out


def set_group_by(chart: Dict[str, Any], column: str, label: Optional[str] = None) -> Dict[str, Any]:
    """Declare the categorical column used to split one metric into grouped series."""
    out = chart.copy()
    out["group_by"] = column
    if label:
        options = dict(out.get("options", {}))
        options["group_label"] = label
        out["options"] = options
    return out


def add_chart_series(chart: Dict[str, Any], spec: ChartSeriesSpec) -> Dict[str, Any]:
    """Append a series definition and update legacy y/y2 shortcuts when needed."""
    out = chart.copy()
    series = list(out.get("series", []))
    series.append(
        {
            "column": spec.column,
            "label": spec.label or spec.column,
            "axis": spec.axis,
            "chart_type": spec.chart_type or out.get("type") or "bar",
            "color": spec.color,
            "stack_id": spec.stack_id,
        }
    )
    out["series"] = series
    if "y" not in out:
        out["y"] = spec.column
    elif spec.axis == "right" and "y2" not in out:
        out["y2"] = spec.column
    return out


def set_chart_options(chart: Dict[str, Any], options_update: Dict[str, Any]) -> Dict[str, Any]:
    """Merge non-null display options into the chart spec."""
    out = chart.copy()
    options = dict(out.get("options", {}))
    options.update({key: value for key, value in options_update.items() if value is not None})
    out["options"] = options
    return out


def validate_chart_plan(plan: Dict[str, Any], df: pd.DataFrame) -> None:
    """Validate that each chart-plan step references supported ops and known columns."""
    current_cols = set(df.columns)
    has_chart_type = False
    for index, step in enumerate(plan.get("steps", [])):
        op = step.get("op")
        if not op:
            raise ValueError(f"Chart step {index}: missing op")

        if op == "sort_data":
            for sort_spec in step.get("sort_by", []):
                if sort_spec["column"] not in current_cols:
                    raise ValueError(f"Chart step {index}: unknown sort column '{sort_spec['column']}'")
        elif op == "limit_data":
            k = step.get("k")
            if not isinstance(k, int) or k < 0:
                raise ValueError(f"Chart step {index}: invalid k '{k}'")
        elif op == "rename_columns":
            mapping = step.get("mapping", {})
            for old in mapping:
                if old not in current_cols:
                    raise ValueError(f"Chart step {index}: unknown rename column '{old}'")
            current_cols = {mapping.get(col, col) for col in current_cols}
        elif op == "set_chart_type":
            if step.get("type") not in {"bar", "line", "area", "scatter", "pie", "composed"}:
                raise ValueError(f"Chart step {index}: unsupported chart type '{step.get('type')}'")
            has_chart_type = True
        elif op == "set_title":
            if not step.get("title"):
                raise ValueError(f"Chart step {index}: title is required")
        elif op == "set_x_axis":
            column = step.get("column")
            if column not in current_cols:
                raise ValueError(f"Chart step {index}: unknown x-axis column '{column}'")
        elif op == "set_group_by":
            column = step.get("column")
            if column not in current_cols:
                raise ValueError(f"Chart step {index}: unknown group_by column '{column}'")
        elif op == "add_series":
            column = step.get("column")
            if column not in current_cols:
                raise ValueError(f"Chart step {index}: unknown series column '{column}'")
            axis = step.get("axis", "left")
            if axis not in {"left", "right"}:
                raise ValueError(f"Chart step {index}: unsupported axis '{axis}'")
            chart_type = step.get("chart_type")
            if chart_type and chart_type not in {"bar", "line", "area", "scatter", "pie"}:
                raise ValueError(f"Chart step {index}: unsupported series chart_type '{chart_type}'")
        elif op == "set_options":
            orientation = step.get("orientation")
            if orientation and orientation not in {"vertical", "horizontal"}:
                raise ValueError(f"Chart step {index}: unsupported orientation '{orientation}'")
        else:
            raise ValueError(f"Chart step {index}: unsupported operator '{op}'")

    if plan.get("steps") and not has_chart_type:
        raise ValueError("Chart plan must include set_chart_type")


def execute_chart_plan(
    df: pd.DataFrame, plan: Dict[str, Any], max_rows: int | None = None
) -> Optional[Dict[str, Any]]:
    """Execute a validated chart plan and return the final chart payload."""
    if not plan.get("steps"):
        return None

    current = df.copy()
    chart: Dict[str, Any] = {
        "type": "bar",
        "series": [],
        "options": {
            "orientation": "vertical",
            "stacked": False,
            "show_labels": False,
            "show_legend": False,
            "show_tooltip": True,
        },
    }

    for step in plan.get("steps", []):
        op = step["op"]
        if op == "sort_data":
            current = sort_rows(current, [SortSpec(**spec) for spec in step.get("sort_by", [])])
        elif op == "limit_data":
            current = limit_rows(current, step["k"])
        elif op == "rename_columns":
            current = rename_columns(current, step.get("mapping", {}))
        elif op == "set_chart_type":
            chart = set_chart_type(chart, step["type"])
        elif op == "set_title":
            chart = set_chart_title(chart, step["title"], step.get("subtitle"))
        elif op == "set_x_axis":
            chart = set_x_axis(
                chart,
                ChartAxisSpec(
                    column=step["column"],
                    label=step.get("label"),
                    data_type=step.get("data_type"),
                ),
            )
        elif op == "set_group_by":
            chart = set_group_by(chart, step["column"], step.get("label"))
        elif op == "add_series":
            chart = add_chart_series(
                chart,
                ChartSeriesSpec(
                    column=step["column"],
                    label=step.get("label"),
                    axis=step.get("axis", "left"),
                    chart_type=step.get("chart_type"),
                    color=step.get("color"),
                    stack_id=step.get("stack_id"),
                ),
            )
        elif op == "set_options":
            chart = set_chart_options(
                chart,
                {
                    "orientation": step.get("orientation"),
                    "stacked": step.get("stacked"),
                    "show_labels": step.get("show_labels"),
                    "show_legend": step.get("show_legend"),
                    "show_tooltip": step.get("show_tooltip"),
                    "donut": step.get("donut"),
                },
            )
        else:
            raise ValueError(f"Unsupported chart operator during execution: {op}")

    if not chart.get("series"):
        return None

    x_column = chart.get("x")
    required_columns = [series["column"] for series in chart["series"]]
    if x_column:
        required_columns.insert(0, x_column)
    if chart.get("group_by"):
        required_columns.append(chart["group_by"])
    ensure_columns_exist(current, required_columns, "execute_chart_plan")

    chart_columns = list(dict.fromkeys(required_columns))
    chart_rows = current.head(max_rows) if max_rows is not None else current

    if len(chart["series"]) > 1 and "y2" not in chart:
        right_series = next((series for series in chart["series"] if series.get("axis") == "right"), None)
        if right_series:
            chart["y2"] = right_series["column"]

    if chart.get("type") == "pie" and not chart.get("x"):
        first_column = current.columns[0]
        chart["x"] = first_column
        if first_column not in chart_columns:
            chart_columns.insert(0, first_column)

    chart["data"] = serialize_chart_records(chart_rows.loc[:, chart_columns])
    return chart
