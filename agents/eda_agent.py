def eda_agent(df):

    numerical_data = df.select_dtypes(include="number")

    statistics = numerical_data.describe()

    correlation = numerical_data.corr()

    return {
        "statistics": statistics,
        "correlation": correlation
    }