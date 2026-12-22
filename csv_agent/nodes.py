import json
import os
from typing import Any, Dict

import pandas as pd
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(), override=False)

from .chart_operators import execute_chart_plan, validate_chart_plan
from .helpers import (
    ALLOW_MODEL_DATA,
    DATA_DIR,
    MAX_RESULT_ROWS,
    CSVPlanAgentState,
    build_fallback_chart_plan,
    format_table_data,
    generate_chart_plan,
    generate_insight,
    invoke_json,
    list_csv_files,
    llm,
)
from .operators import execute_plan, infer_schema, normalize_columns, validate_plan


def load_tables_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    csv_files = list_csv_files(DATA_DIR)
    if not csv_files:
        return {
            "csv_files": [],
            "tables": {},
            "table_summaries": [],
            "error": "No CSV files found.",
        }

    tables: Dict[str, pd.DataFrame] = {}
    table_summaries = []
    for file_name in csv_files:
        path = os.path.join(DATA_DIR, file_name)
        df = pd.read_csv(path)
        df = normalize_columns(df)
        tables[file_name] = df

        schema = infer_schema(df)
        table_summaries.append(
            {
                "table_name": file_name,
                "columns": [{"name": col, "type": schema[col]} for col in df.columns],
            }
        )

    return {
        "csv_files": csv_files,
        "tables": tables,
        "table_summaries": table_summaries,
        "error": None,
    }


def select_table_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    if state.get("error"):
        return {}

    prompt = f"""
    You are a table selection agent for CSV analytics.

    User question:
    {state["question"]}

    Available tables:
    {json.dumps(state["table_summaries"], indent=2)}

    Choose the single best table for answering the question.
    Use only the table names, their columns, and the user question.

    Return strict JSON:
    {{
      "table_name": "exact table name from the list"
    }}
    """

    result = invoke_json(prompt, {})
    selected_table = result.get("table_name")
    if not isinstance(selected_table, str) or selected_table not in state["tables"]:
        return {"error": "Could not select a table. Try rephrasing your question."}

    selected_schema = infer_schema(state["tables"][selected_table])
    return {
        "selected_table": selected_table,
        "selected_schema": selected_schema,
    }


def generate_plan_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    if state.get("error"):
        return {}

    selected_table = state["selected_table"]
    preview_rows = []
    if ALLOW_MODEL_DATA:
        df = state["tables"][selected_table]
        preview_rows = df.head(3).astype(str).to_dict(orient="records")

    prompt = f"""
    You are a CSV query planner.
    Create a plan that can be executed exactly by a constrained pandas-based engine.

    User question:
    {state["question"]}

    Selected table:
    {selected_table}

    Table schema:
    {json.dumps(state["selected_schema"], indent=2)}

    Sample rows:
    {json.dumps(preview_rows, indent=2)}

    Return strict JSON with a top-level "steps" array.

    Important execution model:
    - The plan runs strictly in order from the first step to the last step.
    - Sequence matters. Later steps may use columns created by earlier steps, but earlier steps cannot use columns that do not exist yet.
    - Within a derive_columns step, treat each derive item as a simple one-layer expression. Do not nest one arithmetic expression inside another.
    - If a calculation needs multiple arithmetic operations, split it across multiple derive_columns steps, and create an intermediate column at each stage.

    Build the plan only from these supported operations:
    - filter_rows (contains matches literal text)
      - fields:
        - conditions: [{{"column": str, "operator": "=|!=|<|<=|>|>=|contains|in", "value": any}}]
        - logic: "AND" or "OR"
    - derive_columns
      - fields:
        - derive: [{{...}}]
      - each derive item must use exactly one of these shapes:
        - arithmetic: {{"new_column": str, "type": "arithmetic", "operation": "add"|"subtract"|"multiply"|"divide"|"abs"|"round", "left": {{"type": "column"|"constant", "value": any}}, "right": {{"type": "column"|"constant", "value": any}} optional for "abs", optional or constant digits for "round"}}
          - left and right operands must be only "column" or "constant"
          - never use {{"type": "arithmetic", ...}} as an operand
          - for chained math, create an intermediate column in one derive_columns step, then reference that column in a later derive_columns step
        - datetime: {{"new_column": str, "type": "datetime", "operation": "year"|"month"|"day"|"weekday"|"week"|"quarter", "column": str}}
        - string: {{"new_column": str, "type": "string", "operation": "lower"|"upper"|"strip"|"length"|"contains", "column": str, "value": str only when operation is "contains"}}
    - fill_nulls
      - fields:
        - values: {{"column_name": value}}
    - group_and_aggregate
      - fields:
        - group_by: [str]
        - metrics: [{{"function": "sum"|"avg"|"mean"|"min"|"max"|"count"|"nunique", "column": str, "as": str optional}}]
    - rename_columns
      - fields:
        - mapping: {{"old_name": "new_name"}}
    - sort_rows
      - fields:
        - sort_by: [{{"column": str, "direction": "asc"|"desc"}}]
    - limit_rows
      - fields:
        - k: int
    - select_columns
      - fields:
        - columns: [str]
    - distinct_rows
      - fields:
        - subset: [str]

    Hard rules:
    - Use exact column names from the schema only.
    - Do not invent columns, operations, functions, or step types.
    - If you create a derived column and use it later, refer to it by the exact new column name.
    - Respect execution order. If a derived value depends on another derived value, put them in separate steps in the correct sequence.
    - For arithmetic ratios like yield, rate, percentage, or average per unit, use `derive_columns` first, then aggregate if needed.
    - For "top", "highest", "lowest", or ranking questions, use `sort_rows` and then `limit_rows`.
    - For grouped summary questions, use `group_and_aggregate`.
    - Keep the plan minimal but sufficient.
    - Omit steps that are not needed.
    - Example: to compute abs(pass_rate - 1), first derive `pass_rate_minus_one` with `subtract`, then in a later derive_columns step derive `abnormality` with `abs` using `pass_rate_minus_one`.
    - Return valid JSON only, with no markdown and no explanation.
    - Example Output JSON:
    {{
      "steps": [
        {{
          "op": "filter_rows",
          "conditions": [
            {{
              "column": "exact_column_name",
              "operator": "=",
              "value": "example_value"
            }}
          ],
          "logic": "AND"
        }},
        {{
          "op": "group_and_aggregate",
          "group_by": ["category_column"],
          "metrics": [
            {{
              "function": "sum",
              "column": "numeric_column",
              "as": "total_numeric_column"
            }}
          ]
        }},
        {{
          "op": "sort_rows",
          "sort_by": [
            {{
              "column": "total_numeric_column",
              "direction": "desc"
            }}
          ]
        }},
        {{
          "op": "limit_rows",
          "k": 5
        }},
        {{
          "op": "select_columns",
          "columns": ["category_column", "total_numeric_column"]
        }}
      ]
    }}

    Return strict JSON only.
    """

    plan = invoke_json(prompt, {})
    steps = plan.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 25:
        return {"error": "Could not generate a valid plan. Try rephrasing your question."}
    return {"plan": plan}


def execute_plan_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    if state.get("error"):
        return {}

    df = state["tables"][state["selected_table"]]
    plan = state["plan"]
    try:
        validate_plan(plan, df)
        result_df = execute_plan(df, plan)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return {
            "result_df": None,
            "error": "Could not execute the generated plan. Try rephrasing your question.",
        }

    if result_df.empty:
        return {
            "result_df": result_df,
            "error": "No matching records found.",
        }

    result_df = result_df.drop_duplicates()
    return {"result_df": result_df, "error": None}

# Chart generation is split into two stages so planning and execution can
# evolve independently and fail separately when needed.
def generate_chart_plan_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    result_df = state.get("result_df")
    if state.get("error") or result_df is None or result_df.empty:
        return {"chart_plan": {"steps": []}}

    fallback_plan = build_fallback_chart_plan(state["question"], result_df)
    try:
        chart_plan = generate_chart_plan(state["question"], result_df)
        validate_chart_plan(chart_plan, result_df)
    except Exception:
        try:
            validate_chart_plan(fallback_plan, result_df)
            chart_plan = fallback_plan
        except Exception:
            return {"chart_plan": {"steps": []}}

    return {"chart_plan": chart_plan}


def execute_chart_plan_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    result_df = state.get("result_df")
    chart_plan = state.get("chart_plan") or {"steps": []}
    if state.get("error") or result_df is None or result_df.empty:
        return {"chart": None}

    try:
        chart = execute_chart_plan(result_df, chart_plan, max_rows=MAX_RESULT_ROWS)
        return {"chart": chart}
    except Exception:
        return {"chart": None}


def generate_insight_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    result_df = state.get("result_df")
    chart = state.get("chart")
    if not ALLOW_MODEL_DATA or state.get("error") or result_df is None or result_df.empty or not chart:
        return {"insight": None}
    
    insight = generate_insight(state["question"], result_df, chart)
    return {"insight": insight}


def finalize_response_node(state: CSVPlanAgentState) -> Dict[str, Any]:
    error = state.get("error")
    result_df = state.get("result_df")

    if error and result_df is None:
        return {"summary": error, "table": None, "chart": None, "insight": None}
    if result_df is None or result_df.empty:
        return {
            "summary": "No matching records found.",
            "table": None,
            "chart": None,
            "insight": None,
        }

    row_count = len(result_df)
    summary = f"Found {row_count} {'row' if row_count == 1 else 'rows'}."
    if ALLOW_MODEL_DATA:
        summary_prompt = f"""
    Provide a concise summary grounded in this sample of at most 12 result rows.

    User question:
    {state["question"]}

    Selected table:
    {state["selected_table"]}

    Result sample:
    {result_df.head(12).to_string(index=False)}
    """
        try:
            summary = llm.invoke(summary_prompt).content
        except Exception:
            pass

    if row_count > MAX_RESULT_ROWS:
        summary += f" Showing the first {MAX_RESULT_ROWS} of {row_count} rows."

    return {
        "summary": summary,
        "table": format_table_data(result_df),
        "chart": state.get("chart"),
        "insight": state.get("insight"),
    }
