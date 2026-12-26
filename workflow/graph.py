from typing import TypedDict

from langgraph.graph import StateGraph, END

from agents.data_agent import data_agent
from agents.eda_agent import eda_agent
from agents.insight_agent import insight_agent


class AnalysisState(TypedDict):
    df: object
    data_results: dict
    eda_results: dict
    insight_results: list


# =========================================================
# DATA AGENT
# =========================================================

def data_agent_node(state):

    print("Data Agent working...")

    result = data_agent(
        state["df"]
    )

    return {
        "data_results": result
    }


# =========================================================
# EDA AGENT
# =========================================================

def eda_agent_node(state):

    print("EDA Agent working...")

    result = eda_agent(
        state["df"]
    )

    return {
        "eda_results": result
    }


# =========================================================
# INSIGHT AGENT
# =========================================================

def insight_agent_node(state):

    print("Insight Agent working...")

    result = insight_agent(
        state["df"]
    )

    return {
        "insight_results": result
    }


# =========================================================
# RUN LANGGRAPH
# =========================================================

def run_analysis(df):

    workflow = StateGraph(
        AnalysisState
    )


    workflow.add_node(
        "data_agent",
        data_agent_node
    )

    workflow.add_node(
        "eda_agent",
        eda_agent_node
    )

    workflow.add_node(
        "insight_agent",
        insight_agent_node
    )


    workflow.set_entry_point(
        "data_agent"
    )


    workflow.add_edge(
        "data_agent",
        "eda_agent"
    )

    workflow.add_edge(
        "eda_agent",
        "insight_agent"
    )

    workflow.add_edge(
        "insight_agent",
        END
    )


    app = workflow.compile()


    result = app.invoke(
        {
            "df": df
        }
    )


    return {
        "summary": result["data_results"],
        "eda": result["eda_results"],
        "insights": result["insight_results"]
    }