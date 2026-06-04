
# Insurance Charges Prediction Using Linear Regression
# Author: Subin Thapa
# Run: python main.py

from src.data_loader import load_data, clean_data
from src.features    import engineer_features, encode_features, apply_log_transform
from src.visualize   import plot_eda, plot_log_transform, plot_results
from src.model       import (
    split_and_scale,
    run_base_model,
    train_linear_regression,
    diagnose_fit,
    run_cross_validation,
    final_metrics
)


def main():

    # Step 1 - Load Data
    print("=" * 50)
    print("Step 1: Data Loading and Exploration")
    print("=" * 50)
    # df = load_data('data/raw/insurance.csv')
    df = load_data(r'data\raw\insurance.csv')
    print("Shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head())
    print("\nStatistics:\n", df.describe())
    print("\nMissing Values:\n", df.isnull().sum())

    # Step 2 - Clean Data
    print("\n" + "=" * 50)
    print("Step 2: Data Cleaning")
    print("=" * 50)
    df = clean_data(df)

    # Step 3 - EDA
    print("\n" + "=" * 50)
    print("Step 3: Data Visualization (EDA)")
    print("=" * 50)
    plot_eda(df)

    # Step 4 - Feature Engineering
    print("\n" + "=" * 50)
    print("Step 4: Feature Engineering")
    print("=" * 50)
    df_model = engineer_features(df)

    # Step 5 - Encoding
    print("\n" + "=" * 50)
    print("Step 5: Preprocessing and Encoding")
    print("=" * 50)
    df_model = encode_features(df_model)

    # Step 6 - Log Transform
    print("\n" + "=" * 50)
    print("Step 6: Log Transform")
    print("=" * 50)
    df_model = apply_log_transform(df_model)
    plot_log_transform(df_model)

    # Step 7 - Split and Scale
    print("\n" + "=" * 50)
    print("Step 7: Train/Test Split and Feature Scaling")
    print("=" * 50)
    X_train_sc, X_test_sc, y_train, y_test = split_and_scale(df_model)

    # Step 8 - Base Model and Linear Regression
    print("\n" + "=" * 50)
    print("Step 8: Base Model and Linear Regression")
    print("=" * 50)
    run_base_model(y_train, y_test)
    lr, y_pred_train, y_pred_test, train_rmse, test_rmse = train_linear_regression(
        X_train_sc, X_test_sc, y_train, y_test
    )

    # Step 9 - Overfitting Check and Cross Validation
    print("\n" + "=" * 50)
    print("Step 9: Overfitting Check and Cross Validation")
    print("=" * 50)
    diagnose_fit(train_rmse, test_rmse)
    run_cross_validation(lr, X_train_sc, y_train)

    # Step 10 - Final Plots and Results
    print("\n" + "=" * 50)
    print("Step 10: Final Plots and Results")
    print("=" * 50)
    y_test_actual, y_pred_actual = plot_results(y_test, y_pred_test)
    final_metrics(y_test_actual, y_pred_actual)

    print("\n" + "=" * 50)
    print("Pipeline Complete")
    print("=" * 50)


if __name__ == '__main__':
    main()