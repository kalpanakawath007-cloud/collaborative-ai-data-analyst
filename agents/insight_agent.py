
def insight_agent(df):

    insights = []

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    # Numerical analysis
    for column in numerical_columns:

        mean_value = df[column].mean()
        max_value = df[column].max()
        min_value = df[column].min()

        max_index = df[column].idxmax()
        min_index = df[column].idxmin()

        insights.append(
            f"📊 {column}: Average = {mean_value:.2f}, "
            f"Minimum = {min_value:.2f}, "
            f"Maximum = {max_value:.2f}"
        )

        insights.append(
            f"🔝 Highest {column}: {max_value:.2f}"
        )

        insights.append(
            f"🔻 Lowest {column}: {min_value:.2f}"
        )

        # Compare maximum with average
        if mean_value != 0:

            difference = (
                (max_value - mean_value)
                / abs(mean_value)
            ) * 100

            insights.append(
                f"📈 Maximum {column} is "
                f"{difference:.1f}% above its average."
            )

    # Categorical analysis
    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    for column in categorical_columns:

        values = df[column].dropna()

        if len(values) > 0:

            counts = values.value_counts()

            most_common = counts.index[0]
            most_common_count = counts.iloc[0]

            insights.append(
                f"🏆 Most common {column}: "
                f"{most_common} "
                f"({most_common_count} records)"
            )

            if len(counts) > 1:

                second_common = counts.index[1]

                insights.append(
                    f"📌 Second most common {column}: "
                    f"{second_common}"
                )

    return insights
