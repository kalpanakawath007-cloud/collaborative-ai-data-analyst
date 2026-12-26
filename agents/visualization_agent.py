import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def visualization_agent(df):

    figures = []

    # =========================================================
    # GET COLUMN TYPES
    # =========================================================

    numerical_columns = list(
        df.select_dtypes(include="number").columns
    )

    categorical_columns = list(
        df.select_dtypes(exclude="number").columns
    )

    # =========================================================
    # GRAPH STYLE
    # =========================================================

    plt.rcParams.update({
        "figure.facecolor": "#0b1020",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "axes.titlecolor": "#ffffff",
        "font.size": 10
    })

    # =========================================================
    # HELPER FUNCTION
    # =========================================================

    def style_axis(ax, title):

        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=15
        )

        ax.grid(
            True,
            alpha=0.12,
            linestyle="--"
        )

        for spine in ax.spines.values():
            spine.set_alpha(0.25)

    # =========================================================
    # 1. CATEGORY VS NUMERICAL BAR CHART
    # =========================================================

    if (
        len(categorical_columns) > 0
        and len(numerical_columns) > 0
    ):

        category_column = categorical_columns[0]

        # Prefer important business columns
        preferred_numbers = [
            column
            for column in numerical_columns
            if any(
                word in column.lower()
                for word in [
                    "sales",
                    "revenue",
                    "profit",
                    "amount",
                    "price",
                    "income"
                ]
            )
        ]

        if len(preferred_numbers) > 0:
            selected_numbers = preferred_numbers[:2]
        else:
            selected_numbers = numerical_columns[:2]

        for value_column in selected_numbers:

            grouped = (
                df.groupby(category_column)[value_column]
                .sum()
                .sort_values(ascending=False)
                .head(8)
            )

            if len(grouped) == 0:
                continue

            fig, ax = plt.subplots(
                figsize=(8, 4.5)
            )

            bars = ax.bar(
                grouped.index.astype(str),
                grouped.values
            )

            style_axis(
                ax,
                f"{value_column} by {category_column}"
            )

            ax.set_xlabel(category_column)
            ax.set_ylabel(value_column)

            plt.xticks(
                rotation=25,
                ha="right"
            )

            # Show values above bars
            for bar in bars:

                height = bar.get_height()

                ax.text(
                    bar.get_x()
                    + bar.get_width() / 2,
                    height,
                    f"{height:,.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold"
                )

            plt.tight_layout()

            figures.append(fig)

    # =========================================================
    # 2. SCATTER PLOT
    # =========================================================

    if len(numerical_columns) >= 2:

        x_column = numerical_columns[0]
        y_column = numerical_columns[1]

        plot_data = df[
            [x_column, y_column]
        ].dropna()

        if len(plot_data) >= 3:

            fig, ax = plt.subplots(
                figsize=(8, 4.5)
            )

            sns.scatterplot(
                data=plot_data,
                x=x_column,
                y=y_column,
                s=90,
                alpha=0.75,
                ax=ax
            )

            # Add trend line
            try:

                sns.regplot(
                    data=plot_data,
                    x=x_column,
                    y=y_column,
                    scatter=False,
                    ax=ax,
                    line_kws={
                        "linewidth": 2
                    }
                )

            except Exception:
                pass

            style_axis(
                ax,
                f"{x_column} vs {y_column}"
            )

            ax.set_xlabel(x_column)
            ax.set_ylabel(y_column)

            plt.tight_layout()

            figures.append(fig)

    # =========================================================
    # 3. CORRELATION HEATMAP
    # =========================================================

    if len(numerical_columns) >= 2:

        correlation = df[
            numerical_columns
        ].corr()

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            linewidths=0.5,
            cmap="mako",
            center=0,
            ax=ax
        )

        style_axis(
            ax,
            "Feature Correlation Analysis"
        )

        plt.tight_layout()

        figures.append(fig)

    # =========================================================
    # 4. DATE / TIME TREND
    # =========================================================

    date_column = None

    for column in df.columns:

        if any(
            word in column.lower()
            for word in [
                "date",
                "time",
                "month",
                "year"
            ]
        ):

            converted = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            if converted.notna().sum() > 2:

                date_column = column

                df = df.copy()

                df["_converted_date"] = converted

                break

    if (
        date_column is not None
        and len(numerical_columns) > 0
    ):

        value_column = numerical_columns[0]

        trend_data = (
            df[
                [
                    "_converted_date",
                    value_column
                ]
            ]
            .dropna()
            .sort_values("_converted_date")
        )

        if len(trend_data) > 2:

            fig, ax = plt.subplots(
                figsize=(8, 4.5)
            )

            ax.plot(
                trend_data["_converted_date"],
                trend_data[value_column],
                marker="o",
                linewidth=2.5,
                markersize=5
            )

            style_axis(
                ax,
                f"{value_column} Trend Over Time"
            )

            ax.set_xlabel(date_column)
            ax.set_ylabel(value_column)

            plt.xticks(
                rotation=30,
                ha="right"
            )

            plt.tight_layout()

            figures.append(fig)

    # =========================================================
    # 5. HISTOGRAM FALLBACK
    # =========================================================

    if len(figures) == 0:

        for column in numerical_columns[:3]:

            fig, ax = plt.subplots(
                figsize=(8, 4.5)
            )

            sns.histplot(
                df[column].dropna(),
                kde=True,
                ax=ax
            )

            style_axis(
                ax,
                f"Distribution of {column}"
            )

            ax.set_xlabel(column)
            ax.set_ylabel("Frequency")

            plt.tight_layout()

            figures.append(fig)

    return figures