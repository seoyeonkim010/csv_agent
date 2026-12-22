from typing import Any, Dict

from langgraph.graph import StateGraph

from .helpers import CSVPlanAgentState
from .nodes import *


def build_csv_plan_graph():
    graph = StateGraph(CSVPlanAgentState)
    graph.add_node("load_tables", load_tables_node)
    graph.add_node("select_table", select_table_node)
    graph.add_node("generate_plan", generate_plan_node)
    graph.add_node("execute_plan", execute_plan_node)
    graph.add_node("generate_chart_plan", generate_chart_plan_node)
    graph.add_node("execute_chart_plan", execute_chart_plan_node)
    graph.add_node("generate_insight", generate_insight_node)
    graph.add_node("finalize_response", finalize_response_node)

    graph.set_entry_point("load_tables")
    graph.add_edge("load_tables", "select_table")
    graph.add_edge("select_table", "generate_plan")
    graph.add_edge("generate_plan", "execute_plan")
    graph.add_edge("execute_plan", "generate_chart_plan")
    graph.add_edge("generate_chart_plan", "execute_chart_plan")
    graph.add_edge("execute_chart_plan", "generate_insight")
    graph.add_edge("generate_insight", "finalize_response")
    graph.set_finish_point("finalize_response")
    return graph.compile()


csv_plan_graph = build_csv_plan_graph()


def intelligent_csv_query_langgraph(question: str) -> Dict[str, Any]:
    result = csv_plan_graph.invoke({"question": question})

    return {
        "summary": result.get("summary"),
        "table": result.get("table"),
        "chart": result.get("chart"),
        "insight": result.get("insight"),
    }


if __name__ == "__main__":
    intelligent_csv_query_langgraph("What is the test program with the highest yield?")
