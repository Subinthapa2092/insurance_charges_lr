import pandas as pd


# def load_data(path: str = 'data/raw/insurance.csv') -> pd.DataFrame: ### C:\Users\User\Desktop\insurance_charges_lr\data\raw\insurance.csv
def load_data(path: str = r'data\raw\insurance.csv') -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("Outlier Detection\n")
    for col in ['bmi', 'charges']:
        Q1       = df[col].quantile(0.25)
        Q3       = df[col].quantile(0.75)
        IQR      = Q3 - Q1
        lower    = Q1 - 1.5 * IQR
        upper    = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        print(f"{col}: {len(outliers)} outliers (keeping - medical data is naturally skewed)")

    before = len(df)
    df     = df.drop_duplicates().reset_index(drop=True)
    after  = len(df)

    print(f"\nDuplicate rows removed: {before - after}")
    print(f"Dataset shape after cleaning: {df.shape}")
    return df