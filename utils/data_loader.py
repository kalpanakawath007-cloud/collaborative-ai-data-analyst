import pandas as pd


def load_data(file):
    df = pd.read_csv(file)
    return df


def get_data_summary(df):
    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }

    return summary