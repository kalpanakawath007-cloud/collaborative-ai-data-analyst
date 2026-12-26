import streamlit as st
import pandas as pd
import ollama

from utils.data_loader import load_data
from workflow.graph import run_analysis
from agents.visualization_agent import visualization_agent


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Collaborative AI Data Analyst",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# SESSION STATE
# ============================================================

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None

if "figures" not in st.session_state:
    st.session_state.figures = []

if "ai_report" not in st.session_state:
    st.session_state.ai_report = None

if "llm_error" not in st.session_state:
    st.session_state.llm_error = None

if "current_file" not in st.session_state:
    st.session_state.current_file = None


# ============================================================
# TITLE
# ============================================================

st.title("🤖 Collaborative Multi-Agent AI Data Analyst")

st.write(
    "An intelligent data analytics platform that uses "
    "specialized agents for data analysis, EDA, insights, "
    "visualization and AI-powered reporting."
)

st.caption(
    "📁 Data Agent  →  📊 EDA Agent  →  💡 Insight Agent  "
    "→  📈 Visualization Agent  →  🤖 LLM Lead Analyst"
)

st.divider()


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "📂 Upload your CSV dataset",
    type=["csv"]
)


# ============================================================
# EMPTY STATE
# ============================================================

if uploaded_file is None:

    st.info(
        "👆 Upload a CSV file above to start the analysis."
    )

    st.subheader("🧠 How the Multi-Agent System Works")

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            """
            📁 **Data Agent**

            Examines dataset structure, columns,
            missing values and duplicate records.
            """
        )

        st.success(
            """
            📊 **EDA Agent**

            Performs descriptive statistics
            and correlation analysis.
            """
        )

        st.warning(
            """
            💡 **Insight Agent**

            Finds important patterns,
            comparisons and observations.
            """
        )

    with col2:

        st.error(
            """
            📈 **Visualization Agent**

            Automatically creates meaningful
            charts based on the dataset.
            """
        )

        st.info(
            """
            🤖 **LLM Lead Analyst**

            Uses Llama 3.2 through Ollama
            to generate the final analytical report.
            """
        )

    st.stop()


# ============================================================
# RESET WHEN NEW FILE IS UPLOADED
# ============================================================

if st.session_state.current_file != uploaded_file.name:

    st.session_state.analysis_results = None
    st.session_state.figures = []
    st.session_state.ai_report = None
    st.session_state.llm_error = None

    st.session_state.current_file = uploaded_file.name


# ============================================================
# LOAD DATA
# ============================================================

try:

    df = load_data(uploaded_file)

except Exception as e:

    st.error(
        f"❌ Could not read the CSV file.\n\n{str(e)}"
    )

    st.stop()


# ============================================================
# SUCCESS MESSAGE
# ============================================================

st.success(
    f"✅ Dataset loaded successfully — "
    f"{len(df):,} rows × {len(df.columns)} columns"
)


# ============================================================
# DATASET PREVIEW
# ============================================================

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# DATASET SNAPSHOT
# ============================================================

st.subheader("📌 Dataset Snapshot")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Rows",
        f"{len(df):,}"
    )

with col2:

    st.metric(
        "Columns",
        len(df.columns)
    )

with col3:

    st.metric(
        "Numerical Columns",
        len(
            df.select_dtypes(
                include="number"
            ).columns
        )
    )

with col4:

    st.metric(
        "Missing Values",
        int(
            df.isnull()
            .sum()
            .sum()
        )
    )


st.divider()


# ============================================================
# AGENT WORKFLOW
# ============================================================

st.subheader("🤖 Agent Workflow")

agent1, agent2, agent3 = st.columns(3)

with agent1:

    st.info(
        """
        ### 📁 Data Agent

        **Dataset Understanding**

        Examines:

        • Rows and columns  
        • Column names  
        • Missing values  
        • Duplicate records
        """
    )


with agent2:

    st.success(
        """
        ### 📊 EDA Agent

        **Statistical Analysis**

        Performs:

        • Descriptive statistics  
        • Numerical analysis  
        • Correlation analysis
        """
    )


with agent3:

    st.warning(
        """
        ### 💡 Insight Agent

        **Pattern Discovery**

        Finds:

        • Minimum values  
        • Maximum values  
        • Averages  
        • Important observations
        """ 
    )


agent4, agent5 = st.columns(2)

with agent4:

    st.error(
        """
        ### 📈 Visualization Agent

        **Visual Analytics**

        Creates meaningful:

        • Bar charts  
        • Scatter plots  
        • Correlation heatmaps  
        • Time-series charts
        """
    )


with agent5:

    st.info(
        """
        ### 🤖 LLM Lead Analyst

        **AI-Powered Reporting**

        Uses:

        • Ollama  
        • Llama 3.2:3b  
        • Agent-generated analysis  
        • Natural-language reporting
        """
    )


st.divider()


# ============================================================
# ANALYZE DATASET
# ============================================================

if st.button(
    "🚀 Analyze Dataset",
    use_container_width=True
):

    st.session_state.ai_report = None
    st.session_state.llm_error = None

    progress = st.progress(0)

    status = st.empty()


    # --------------------------------------------------------
    # DATA AGENT
    # --------------------------------------------------------

    status.info(
        "📁 Data Agent → examining dataset..."
    )

    progress.progress(20)


    # --------------------------------------------------------
    # LANGGRAPH ANALYSIS
    # --------------------------------------------------------

    try:

        results = run_analysis(df)

    except Exception as e:

        progress.empty()
        status.empty()

        st.error(
            f"❌ Analysis failed:\n\n{str(e)}"
        )

        st.stop()


    progress.progress(70)


    # --------------------------------------------------------
    # VISUALIZATION AGENT
    # --------------------------------------------------------

    status.info(
        "📈 Visualization Agent → creating charts..."
    )

    try:

        figures = visualization_agent(df)

    except Exception as e:

        figures = []

        st.warning(
            f"⚠️ Visualization issue:\n\n{str(e)}"
        )


    progress.progress(100)

    status.success(
        "✅ All analysis agents completed successfully!"
    )


    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    st.session_state.analysis_results = results
    st.session_state.figures = figures


# ============================================================
# DISPLAY RESULTS
# ============================================================

if st.session_state.analysis_results is not None:

    results = st.session_state.analysis_results

    summary = results["summary"]


    st.divider()


    # ========================================================
    # DATASET OVERVIEW
    # ========================================================

    st.subheader("📁 Dataset Overview")

    overview1, overview2 = st.columns(2)

    with overview1:

        st.write(
            f"**Rows:** {summary['rows']}"
        )

        st.write(
            f"**Columns:** {summary['columns']}"
        )

        st.write(
            f"**Duplicate Rows:** "
            f"{summary['duplicates']}"
        )


    with overview2:

        st.write("**Column Names:**")

        st.write(
            ", ".join(
                summary["column_names"]
            )
        )


    # ========================================================
    # DATA QUALITY
    # ========================================================

    st.subheader("🔎 Data Quality")

    missing_df = pd.DataFrame(
        list(
            summary[
                "missing_values"
            ].items()
        ),
        columns=[
            "Column",
            "Missing Values"
        ]
    )


    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # KEY INSIGHTS
    # ========================================================

    st.subheader("💡 Key Insights")

    insights = results["insights"]


    if len(insights) == 0:

        st.info(
            "No specific insights were detected."
        )

    else:

        for insight in insights:

            st.info(
                str(insight)
            )


    # ========================================================
    # STATISTICAL ANALYSIS
    # ========================================================

    st.subheader("📊 Statistical Analysis")

    statistics = results[
        "eda"
    ][
        "statistics"
    ]


    if statistics.empty:

        st.info(
            "No numerical columns available "
            "for statistical analysis."
        )

    else:

        st.dataframe(
            statistics.round(2),
            use_container_width=True
        )


    # ========================================================
    # CORRELATION
    # ========================================================

    st.subheader("🔗 Correlation Analysis")

    correlation = results[
        "eda"
    ][
        "correlation"
    ]


    if correlation.empty:

        st.info(
            "Correlation analysis requires "
            "at least two numerical columns."
        )

    else:

        st.dataframe(
            correlation.round(2),
            use_container_width=True
        )


    # ========================================================
    # VISUALIZATIONS
    # ========================================================

    st.divider()

    st.subheader("📈 Dynamic Visualizations")

    st.caption(
        "Charts are automatically selected according "
        "to the structure and data types of the dataset."
    )


    figures = st.session_state.figures


    if len(figures) == 0:

        st.info(
            "No suitable visualizations were generated."
        )

    else:

        for i in range(
            0,
            len(figures),
            2
        ):

            chart_col1, chart_col2 = st.columns(2)


            with chart_col1:

                st.pyplot(
                    figures[i],
                    use_container_width=True
                )


            if i + 1 < len(figures):

                with chart_col2:

                    st.pyplot(
                        figures[i + 1],
                        use_container_width=True
                    )


    # ========================================================
    # AI LEAD ANALYST
    # ========================================================

    st.divider()

    st.subheader("🤖 AI Lead Analyst")

    st.write(
        "Use the local Llama 3.2 model through Ollama "
        "to convert the multi-agent analysis into "
        "a professional analytical report."
    )


    # ========================================================
    # GENERATE AI REPORT
    # ========================================================

    if st.button(
        "🤖 Generate AI Report",
        use_container_width=True
    ):

        summary = results["summary"]

        eda = results["eda"]

        insights = results["insights"]


        # ----------------------------------------------------
        # INSIGHTS
        # ----------------------------------------------------

        insights_text = "\n".join(
            f"- {str(item)}"
            for item in insights[:8]
        )


        # ----------------------------------------------------
        # STATISTICS
        # ----------------------------------------------------

        if not eda["statistics"].empty:

            statistics_text = (
                eda["statistics"]
                .round(2)
                .iloc[:5, :8]
                .to_string()
            )

        else:

            statistics_text = "No numerical statistics available."


        # ----------------------------------------------------
        # CORRELATION
        # ----------------------------------------------------

        if not eda["correlation"].empty:

            correlation_text = (
                eda["correlation"]
                .round(2)
                .iloc[:8, :8]
                .to_string()
            )

        else:

            correlation_text = "No correlation data available."


        # ----------------------------------------------------
        # LLM PROMPT
        # ----------------------------------------------------

        prompt = f"""
You are the Lead Data Analyst in a collaborative
multi-agent data analysis system.

Several specialized agents have already analyzed
the dataset.

Your job is to synthesize their results into
a professional analytical report.

IMPORTANT RULES:

1. Use ONLY the information provided below.
2. Do not invent numbers.
3. Do not invent facts.
4. Do not assume information that is not provided.
5. Explain important patterns clearly.
6. Give practical recommendations based on the findings.
7. Keep the report professional and concise.

DATASET

Rows: {summary['rows']}

Columns: {summary['columns']}

Column Names:
{", ".join(summary['column_names'])}

Duplicate Rows:
{summary['duplicates']}


KEY INSIGHTS

{insights_text}


STATISTICAL SUMMARY

{statistics_text}


CORRELATION ANALYSIS

{correlation_text}


Write the final report using exactly these sections:

## Executive Summary

## Key Findings

## Important Patterns

## Recommendations

## Conclusion

Keep the report below 300 words.
"""


        # ----------------------------------------------------
        # CALL OLLAMA
        # ----------------------------------------------------

        with st.spinner(
            "🧠 Llama 3.2 is analyzing the results..."
        ):

            try:

                # Connect to local Ollama server
                client = ollama.Client(
                    host="http://127.0.0.1:11434",
                    timeout=120
                )


                # Send prompt to Llama
                response = client.chat(
                    model="llama3.2:3b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    options={
                        "temperature": 0.2,
                        "num_predict": 300
                    }
                )


                # Extract generated response
                report = response[
                    "message"
                ][
                    "content"
                ]


                # Save successful report
                st.session_state.ai_report = report
                st.session_state.llm_error = None


            except Exception as e:

                st.session_state.ai_report = None

                st.session_state.llm_error = str(e)


    # ========================================================
    # DISPLAY AI REPORT
    # ========================================================

    if st.session_state.llm_error is not None:

        st.error(
            "❌ Llama/Ollama could not generate the report."
        )

        st.code(
            st.session_state.llm_error
        )

        st.info(
            "Make sure Ollama is running and "
            "llama3.2:3b is installed."
        )


    elif st.session_state.ai_report is not None:

        st.success(
            "🟢 Llama 3.2 generated the report successfully!"
        )

        st.subheader("📄 AI-Generated Report")

        st.markdown(
            st.session_state.ai_report
        )


        # ----------------------------------------------------
        # DOWNLOAD
        # ----------------------------------------------------

        st.download_button(
            label="📥 Download AI Report",
            data=st.session_state.ai_report,
            file_name="AI_Data_Analysis_Report.txt",
            mime="text/plain",
            use_container_width=True
        )