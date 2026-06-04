import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df_model = df.copy()

    df_model['bmi_category'] = pd.cut(
        df_model['bmi'],
        bins=[0, 18.5, 24.9, 29.9, 100],
        labels=['Underweight', 'Normal', 'Overweight', 'Obese']
    )

    df_model['age_group'] = pd.cut(
        df_model['age'],
        bins=[0, 25, 40, 55, 100],
        labels=['Young', 'Adult', 'Middle', 'Senior']
    )

    df_model['smoker_obese'] = (
        (df_model['smoker'] == 'yes') & (df_model['bmi'] > 30)
    ).astype(int)

    print("New features added:")
    print(df_model[['bmi_category', 'age_group', 'smoker_obese']].head())
    return df_model


def encode_features(df_model: pd.DataFrame) -> pd.DataFrame:
    df_model['sex']    = (df_model['sex'] == 'male').astype(int)
    df_model['smoker'] = (df_model['smoker'] == 'yes').astype(int)

    df_model = pd.get_dummies(
        df_model,
        columns=['region', 'bmi_category', 'age_group'],
        drop_first=True
    )

    df_model = df_model.astype(
        {col: int for col in df_model.select_dtypes('bool').columns}
    )

    print("\nShape after encoding:", df_model.shape)
    print("Columns:", df_model.columns.tolist())
    return df_model


def apply_log_transform(df_model: pd.DataFrame) -> pd.DataFrame:
    print("\nCharges skew BEFORE log:", df_model['charges'].skew().round(4))
    df_model['charges_log'] = np.log(df_model['charges'])
    print("Charges skew AFTER log: ", df_model['charges_log'].skew().round(4))
    return df_model