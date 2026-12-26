import ollama


def lead_analyst(data_summary, eda_results, insights):

    rows = data_summary["rows"]
    columns = data_summary["columns"]
    column_names = data_summary["column_names"]
    duplicates = data_summary["duplicates"]

    # Keep prompt small so the local 3B model responds quickly
    insights_text = "\n".join(
        f"- {str(insight)}"
        for insight in insights[:8]
    )

    prompt = f"""
You are the Lead Data Analyst.

Analyze ONLY the information provided below.
Do not invent any numbers or facts.

Dataset:
- Rows: {rows}
- Columns: {columns}
- Column names: {", ".join(column_names)}
- Duplicate rows: {duplicates}

Key findings:
{insights_text}

Write a concise professional report with exactly these sections:

## Executive Summary
## Key Findings
## Recommendations
## Conclusion

Keep the report under 300 words.
"""

    try:

        client = ollama.Client(
            host="http://127.0.0.1:11434",
            timeout=60
        )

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

        report = response["message"]["content"]

        status = "AI report generated successfully."

    except Exception as e:

        report = f"""
## Executive Summary

The dataset contains {rows} rows and {columns} columns.

## Key Findings

{insights_text}

## Recommendations

Review the identified patterns and focus on the
highest-performing categories and numerical metrics.

## Conclusion

The dataset was successfully analyzed by the
multi-agent analysis pipeline.
"""

        status = f"LLM Error: {str(e)}"

    return {
        "summary": data_summary,
        "eda": eda_results,
        "insights": insights,
        "report": report,
        "llm_status": status
    }