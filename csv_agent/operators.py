from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Union

import pandas as pd

FilterOp = Literal["=", "!=", "<", "<=", ">", ">=", "contains", "in"]
LogicOp = Literal["AND", "OR"]
SortDir = Literal["asc", "desc"]
AggFunc = Literal["sum", "avg", "mean", "min", "max", "count", "nunique"]
SchemaType = Literal["number", "datetime", "bool", "string"]

TRUE_VALUES = {"true", "1", "yes", "y", "t"}
FALSE_VALUES = {"false", "0", "no", "n", "f"}


@dataclass
class Condition:
    column: str
    operator: FilterOp
    value: Any


@dataclass
class SortSpec:
    column: str
    direction: SortDir = "asc"


@dataclass
class MetricSpec:
    function: AggFunc
    column: str
    as_name: Optional[str] = None


@dataclass
class DerivedColumnSpec:
    new_column: str
    type: Literal["arithmetic", "datetime", "string"]
    operation: str
    left: Optional[Dict[str, Any]] = None
    right: Optional[Dict[str, Any]] = None
    column: Optional[str] = None
    value: Optional[str] = None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized column names for planner-safe access."""
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
    return out


def infer_schema(df: pd.DataFrame) -> Dict[str, SchemaType]:
    """Infer a simplified schema mapping for the dataframe columns."""
    schema: Dict[str, SchemaType] = {}
    for col, dtype in df.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            schema[col] = "bool"
        elif pd.api.types.is_numeric_dtype(dtype):
            schema[col] = "number"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            schema[col] = "datetime"
        elif is_datetime_like(df[col]):
            schema[col] = "datetime"
        else:
            schema[col] = "string"
    return schema


def parse_datetime(value: Any) -> Any:
    """Parse a value into pandas datetime form, coercing invalid inputs to null."""
    try:
        return pd.to_datetime(value, errors="coerce", format="mixed")
    except TypeError:
        return pd.to_datetime(value, errors="coerce")


def is_datetime_like(series: pd.Series, sample_size: int = 20, threshold: float = 0.8) -> bool:
    """Detect whether a series looks like datetimes using a small non-null sample."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return False

    sample = series.dropna().astype(str).head(sample_size)
    if sample.empty:
        return False

    parsed = parse_datetime(sample)
    return parsed.notna().mean() >= threshold

def ensure_columns_exist(df: pd.DataFrame, cols: List[str], context: str) -> None:
    """Raise an error when any required columns are missing from the dataframe."""
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{context}: unknown columns: {missing}")


def coerce_bool_value(value: Any, column: str) -> bool:
    """Convert a loose boolean-like value into a strict Python bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not pd.isna(value) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in TRUE_VALUES:
            return True
        if normalized in FALSE_VALUES:
            return False
    raise ValueError(f"Invalid boolean value for {column}: {value}")


def coerce_filter_value(value: Any, col_type: SchemaType, column: str) -> Any:
    """Cast a filter value to the expected type for the target column."""
    if col_type == "datetime":
        return parse_datetime(value)
    if col_type == "number":
        try:
            return float(value)
        except Exception as exc:
            raise ValueError(f"Invalid numeric value for {column}: {value}") from exc
    if col_type == "bool":
        return coerce_bool_value(value, column)
    return value


def resolve_operand(df: pd.DataFrame, operand: Dict[str, Any]) -> Union[pd.Series, int, float, str]:
    """Resolve a derive operand into either a dataframe column or a constant value."""
    operand_type = operand.get("type")
    value = operand.get("value")
    if operand_type == "column":
        if value not in df.columns:
            raise ValueError(f"Unknown column in derive expression: {value}")
        return df[value]
    if operand_type == "constant":
        return value
    raise ValueError(f"Invalid operand type: {operand_type}")


def apply_arithmetic(df: pd.DataFrame, spec: DerivedColumnSpec) -> pd.Series:
    """Compute an arithmetic derived column from the provided specification."""
    if spec.left is None:
        raise ValueError("Arithmetic derive requires a left operand")

    left = resolve_operand(df, spec.left)
    right = resolve_operand(df, spec.right) if spec.right is not None else None
    op = spec.operation

    if op in {"add", "subtract", "multiply", "divide"} and right is None:
        raise ValueError(f"Arithmetic operation '{op}' requires both left and right operands")
    if op == "add":
        return left + right
    if op == "subtract":
        return left - right
    if op == "multiply":
        return left * right
    if op == "divide":
        if isinstance(right, pd.Series):
            safe_right = right.replace(0, pd.NA)
            return left / safe_right
        if right == 0:
            raise ValueError("Division by zero in derive expression")
        return left / right
    if op == "abs":
        if isinstance(left, pd.Series):
            return left.abs()
        return pd.Series([abs(left)] * len(df), index=df.index)
    if op == "round":
        digits = 2
        if spec.right and spec.right.get("type") == "constant":
            digits = int(spec.right["value"])
        if isinstance(left, pd.Series):
            return left.round(digits)
        return pd.Series([round(left, digits)] * len(df), index=df.index)
    raise ValueError(f"Unsupported arithmetic operation: {op}")


def apply_datetime(df: pd.DataFrame, spec: DerivedColumnSpec) -> pd.Series:
    """Compute a datetime-based derived column such as year or quarter."""
    if not spec.column:
        raise ValueError("Datetime derive requires 'column'")
    if spec.column not in df.columns:
        raise ValueError(f"Unknown datetime column: {spec.column}")

    series = parse_datetime(df[spec.column])
    op = spec.operation
    if op == "year":
        return series.dt.year
    if op == "month":
        return series.dt.month
    if op == "day":
        return series.dt.day
    if op == "weekday":
        return series.dt.weekday
    if op == "week":
        return series.dt.isocalendar().week.astype("Int64")
    if op == "quarter":
        return series.dt.quarter
    raise ValueError(f"Unsupported datetime operation: {op}")


def apply_string(df: pd.DataFrame, spec: DerivedColumnSpec) -> pd.Series:
    """Compute a string-based derived column such as lowercase or length."""
    if not spec.column:
        raise ValueError("String derive requires 'column'")
    if spec.column not in df.columns:
        raise ValueError(f"Unknown string column: {spec.column}")

    series = df[spec.column].astype("string")
    op = spec.operation
    if op == "lower":
        return series.str.lower()
    if op == "upper":
        return series.str.upper()
    if op == "strip":
        return series.str.strip()
    if op == "length":
        return series.str.len()
    if op == "contains":
        if spec.value is None:
            raise ValueError("String derive 'contains' requires 'value'")
        return series.str.contains(str(spec.value), case=False, na=False, regex=False)
    raise ValueError(f"Unsupported string operation: {op}")


def derive_columns(df: pd.DataFrame, specs: List[DerivedColumnSpec]) -> pd.DataFrame:
    """Apply one or more derived-column specifications in sequence."""
    out = df.copy()
    for spec in specs:
        if spec.type == "arithmetic":
            out[spec.new_column] = apply_arithmetic(out, spec)
        elif spec.type == "datetime":
            out[spec.new_column] = apply_datetime(out, spec)
        elif spec.type == "string":
            out[spec.new_column] = apply_string(out, spec)
        else:
            raise ValueError(f"Unsupported derive type: {spec.type}")
    return out


def build_mask(df: pd.DataFrame, condition: Condition, schema: Dict[str, SchemaType]) -> pd.Series:
    """Build a boolean mask for a single filter condition."""
    col = condition.column
    op = condition.operator
    val = condition.value
    if col not in df.columns:
        raise ValueError(f"Unknown column in filter: {col}")

    series = df[col]
    col_type = schema.get(col, "string")
    if col_type == "datetime":
        series = parse_datetime(series)
    if op in {"<", "<=", ">", ">=", "=", "!="}:
        val = coerce_filter_value(val, col_type, col)

    if op == "=":
        return series == val
    if op == "!=":
        return series != val
    if op == "<":
        return series < val
    if op == "<=":
        return series <= val
    if op == ">":
        return series > val
    if op == ">=":
        return series >= val
    if op == "contains":
        if col_type != "string":
            raise ValueError(f"Operator 'contains' is only supported for string columns, not '{col_type}' ({col})")
        return series.astype("string").str.contains(str(val), case=False, na=False, regex=False)
    if op == "in":
        if not isinstance(val, list):
            raise ValueError("Operator 'in' expects a list")
        coerced_values = [coerce_filter_value(item, col_type, col) for item in val]
        return series.isin(coerced_values)
    raise ValueError(f"Unsupported filter operator: {op}")


def filter_rows(
    df: pd.DataFrame,
    conditions: List[Condition],
    schema: Dict[str, SchemaType],
    logic: LogicOp = "AND",
) -> pd.DataFrame:
    """Filter rows by combining condition masks with AND or OR logic."""
    if not conditions:
        return df.copy()
    masks = [build_mask(df, condition, schema) for condition in conditions]
    combined = masks[0]
    for mask in masks[1:]:
        if logic == "AND":
            combined = combined & mask
        elif logic == "OR":
            combined = combined | mask
        else:
            raise ValueError(f"Unsupported logic operator: {logic}")
    return df.loc[combined].copy()


def select_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Return a copy containing only the requested columns."""
    if not columns:
        return df.copy()
    ensure_columns_exist(df, columns, "select_columns")
    return df.loc[:, columns].copy()


def sort_rows(df: pd.DataFrame, sort_by: List[SortSpec]) -> pd.DataFrame:
    """Sort rows by one or more column and direction specifications."""
    if not sort_by:
        return df.copy()
    cols = [spec.column for spec in sort_by]
    ensure_columns_exist(df, cols, "sort_rows")
    ascending = [spec.direction == "asc" for spec in sort_by]
    return df.sort_values(by=cols, ascending=ascending).copy()


def limit_rows(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Return the first k rows of the dataframe."""
    if k < 0:
        raise ValueError("limit_rows: k must be non-negative")
    return df.head(k).copy()


def distinct_rows(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    """Drop duplicate rows, optionally considering only a subset of columns."""
    if subset:
        ensure_columns_exist(df, subset, "distinct_rows")
    return df.drop_duplicates(subset=subset).copy()


def rename_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """Rename columns using the provided old-to-new mapping."""
    ensure_columns_exist(df, list(mapping.keys()), "rename_columns")
    return df.rename(columns=mapping).copy()


def fill_nulls(df: pd.DataFrame, values: Dict[str, Any]) -> pd.DataFrame:
    """Fill null values in specific columns with the provided replacements."""
    ensure_columns_exist(df, list(values.keys()), "fill_nulls")
    return df.fillna(value=values).copy()


def group_and_aggregate(df: pd.DataFrame, group_by: List[str], metrics: List[MetricSpec]) -> pd.DataFrame:
    """Group rows and compute the requested aggregate metrics."""
    if not group_by:
        raise ValueError("group_and_aggregate: group_by is required")
    if not metrics:
        raise ValueError("group_and_aggregate: at least one metric is required")

    ensure_columns_exist(df, group_by, "group_and_aggregate.group_by")
    ensure_columns_exist(df, [metric.column for metric in metrics], "group_and_aggregate.metrics")

    agg_dict: Dict[str, List[str]] = {}
    for metric in metrics:
        func = "mean" if metric.function == "avg" else metric.function
        agg_dict.setdefault(metric.column, []).append(func)

    grouped = df.groupby(group_by, dropna=False).agg(agg_dict).reset_index()

    flat_cols: List[str] = []
    for col in grouped.columns:
        if isinstance(col, tuple):
            base, func = col
            flat_cols.append(base if func == "" else f"{base}_{func}")
        else:
            flat_cols.append(col)
    grouped.columns = flat_cols

    rename_map: Dict[str, str] = {}
    for metric in metrics:
        func = "mean" if metric.function == "avg" else metric.function
        old_name = f"{metric.column}_{func}"
        if metric.as_name:
            rename_map[old_name] = metric.as_name

    if rename_map:
        grouped = grouped.rename(columns=rename_map)

    return grouped.copy()


def validate_plan(plan: Dict[str, Any], df: pd.DataFrame) -> None:
    """Validate that a plan references existing columns at each execution step."""
    current_cols = set(df.columns)
    for index, step in enumerate(plan.get("steps", [])):
        op = step.get("op")
        if not op:
            raise ValueError(f"Step {index}: missing op")

        if op == "filter_rows":
            for cond in step.get("conditions", []):
                if cond["column"] not in current_cols:
                    raise ValueError(f"Step {index}: unknown filter column '{cond['column']}'")
        elif op == "fill_nulls":
            for col in step.get("values", {}):
                if col not in current_cols:
                    raise ValueError(f"Step {index}: unknown fill_nulls column '{col}'")
        elif op == "derive_columns":
            for derive in step.get("derive", []):
                dtype = derive.get("type")
                if dtype == "arithmetic":
                    if "left" not in derive:
                        raise ValueError(f"Step {index}: arithmetic derive requires 'left'")
                    for side in ["left", "right"]:
                        operand = derive.get(side)
                        if operand and operand.get("type") == "column" and operand["value"] not in current_cols:
                            raise ValueError(f"Step {index}: unknown derive column '{operand['value']}'")
                elif dtype in {"datetime", "string"}:
                    col = derive.get("column")
                    if col not in current_cols:
                        raise ValueError(f"Step {index}: unknown {dtype} derive column '{col}'")
                else:
                    raise ValueError(f"Step {index}: unsupported derive type '{dtype}'")
                current_cols.add(derive["new_column"])
        elif op == "group_and_aggregate":
            for col in step.get("group_by", []):
                if col not in current_cols:
                    raise ValueError(f"Step {index}: unknown group_by column '{col}'")
            new_cols = set(step.get("group_by", []))
            for metric in step.get("metrics", []):
                if metric["column"] not in current_cols:
                    raise ValueError(f"Step {index}: unknown metric column '{metric['column']}'")
                func = "mean" if metric["function"] == "avg" else metric["function"]
                new_cols.add(metric.get("as") or f"{metric['column']}_{func}")
            current_cols = new_cols
        elif op == "rename_columns":
            mapping = step.get("mapping", {})
            for old in mapping:
                if old not in current_cols:
                    raise ValueError(f"Step {index}: unknown rename column '{old}'")
            current_cols = {mapping.get(col, col) for col in current_cols}
        elif op == "sort_rows":
            for sort_spec in step.get("sort_by", []):
                if sort_spec["column"] not in current_cols:
                    raise ValueError(f"Step {index}: unknown sort column '{sort_spec['column']}'")
        elif op == "limit_rows":
            k = step.get("k")
            if not isinstance(k, int) or k < 0:
                raise ValueError(f"Step {index}: invalid k '{k}'")
        elif op == "select_columns":
            for col in step.get("columns", []):
                if col not in current_cols:
                    raise ValueError(f"Step {index}: unknown select column '{col}'")
            current_cols = set(step.get("columns", []))
        elif op == "distinct_rows":
            for col in step.get("subset") or []:
                if col not in current_cols:
                    raise ValueError(f"Step {index}: unknown distinct subset column '{col}'")
        else:
            raise ValueError(f"Step {index}: unsupported operator '{op}'")


def execute_plan(df: pd.DataFrame, plan: Dict[str, Any]) -> pd.DataFrame:
    """Execute a validated structured plan against a dataframe step by step."""
    current = df.copy()
    schema = infer_schema(current)
    for step in plan.get("steps", []):
        op = step["op"]
        if op == "filter_rows":
            current = filter_rows(
                current,
                [Condition(**condition) for condition in step.get("conditions", [])],
                schema,
                step.get("logic", "AND"),
            )
        elif op == "fill_nulls":
            current = fill_nulls(current, step.get("values", {}))
        elif op == "derive_columns":
            current = derive_columns(
                current,
                [
                    DerivedColumnSpec(
                        new_column=derive["new_column"],
                        type=derive["type"],
                        operation=derive["operation"],
                        left=derive.get("left"),
                        right=derive.get("right"),
                        column=derive.get("column"),
                        value=derive.get("value"),
                    )
                    for derive in step.get("derive", [])
                ],
            )
        elif op == "group_and_aggregate":
            current = group_and_aggregate(
                current,
                step.get("group_by", []),
                [
                    MetricSpec(
                        function=metric["function"],
                        column=metric["column"],
                        as_name=metric.get("as"),
                    )
                    for metric in step.get("metrics", [])
                ],
            )
        elif op == "rename_columns":
            current = rename_columns(current, step.get("mapping", {}))
        elif op == "sort_rows":
            current = sort_rows(current, [SortSpec(**spec) for spec in step.get("sort_by", [])])
        elif op == "limit_rows":
            current = limit_rows(current, step["k"])
        elif op == "select_columns":
            current = select_columns(current, step.get("columns", []))
        elif op == "distinct_rows":
            current = distinct_rows(current, step.get("subset"))
        else:
            raise ValueError(f"Unsupported operator during execution: {op}")
        schema = infer_schema(current)
    return current


def load_plan(path: str) -> Dict[str, Any]:
    """Load a JSON execution plan from disk."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def print_schema(df: pd.DataFrame) -> None:
    """Print the inferred simplified schema for a dataframe."""
    schema = infer_schema(df)
    print("Schema:")
    for col, typ in schema.items():
        print(f"  - {col}: {typ}")


def main() -> None:
    """Run the CSV plan executor as a command-line tool."""
    parser = argparse.ArgumentParser(description="Run a structured query plan on one CSV")
    parser.add_argument("csv_path", help="Path to input CSV")
    parser.add_argument("--plan", help="Path to JSON plan file")
    parser.add_argument("--out", help="Optional output CSV path")
    parser.add_argument(
        "--show-schema",
        action="store_true",
        help="Print inferred schema before running the plan; if no plan is provided, exit afterward",
    )
    parser.add_argument("--rows", type=int, default=20, help="Rows to print (default: 20)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    df = normalize_columns(df)

    if args.show_schema:
        print_schema(df)

    if not args.plan:
        if args.show_schema:
            return
        raise SystemExit("Error: --plan is required unless --show-schema is used")

    plan = load_plan(args.plan)
    validate_plan(plan, df)
    result = execute_plan(df, plan)

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(result.head(args.rows).to_string(index=False))

    print(f"\nRows: {len(result)}")

    if args.out:
        result.to_csv(args.out, index=False)
        print(f"Saved result to: {args.out}")


if __name__ == "__main__":
    main()


# Example usage:

# cd csv_agent

# python -m operators data/weekly.csv \
#   --plan plans/sample.json \
#   --out results/result_sample.csv \
#   --show-schema \
#   --rows 20
