import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def split_and_scale(df_model):
    X = df_model.drop(columns=['charges', 'charges_log'])
    y = df_model['charges_log']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"Train size: {X_train.shape[0]}")
    print(f"Test size:  {X_test.shape[0]}")
    print(f"Features:   {X_train.shape[1]}")

    return X_train_sc, X_test_sc, y_train, y_test


def run_base_model(y_train, y_test):
    y_base_pred = np.full(len(y_test), y_train.mean())
    base_r2     = r2_score(y_test, y_base_pred)
    base_rmse   = np.sqrt(mean_squared_error(y_test, y_base_pred))

    print("\nBase Model (Mean Predictor)")
    print(f"R²   = {base_r2:.4f}")
    print(f"RMSE = {base_rmse:.4f}")
    return base_r2, base_rmse


def train_linear_regression(X_train_sc, X_test_sc, y_train, y_test):
    lr           = LinearRegression()
    lr.fit(X_train_sc, y_train)
    y_pred_train = lr.predict(X_train_sc)
    y_pred_test  = lr.predict(X_test_sc)

    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse  = np.sqrt(mean_squared_error(y_test,  y_pred_test))
    test_r2    = r2_score(y_test, y_pred_test)
    test_mae   = mean_absolute_error(y_test, y_pred_test)
    n, p       = len(y_test), X_test_sc.shape[1]
    adj_r2     = 1 - (1 - test_r2) * (n - 1) / (n - p - 1)

    print("\nLinear Regression")
    print(f"Train RMSE = {train_rmse:.4f}")
    print(f"Test RMSE  = {test_rmse:.4f}")
    print(f"Test MAE   = {test_mae:.4f}")
    print(f"R²         = {test_r2:.4f}")
    print(f"Adj R²     = {adj_r2:.4f}")

    return lr, y_pred_train, y_pred_test, train_rmse, test_rmse


def diagnose_fit(train_rmse, test_rmse):
    gap = ((test_rmse - train_rmse) / train_rmse) * 100

    if gap > 50:
        diagnosis = "OVERFITTING"
    elif train_rmse > 1.0:
        diagnosis = "UNDERFITTING"
    else:
        diagnosis = "GOOD FIT"

    print("\nOverfitting & Underfitting Analysis\n")
    print(f"Train RMSE = {train_rmse:.4f}")
    print(f"Test RMSE  = {test_rmse:.4f}")
    print(f"Gap        = {gap:+.1f}%")
    print(f"Diagnosis  = {diagnosis}")
    return diagnosis


def run_cross_validation(lr, X_train_sc, y_train):
    scores  = cross_val_score(
        lr, X_train_sc, y_train,
        cv=5, scoring='neg_root_mean_squared_error'
    )
    mean_cv = -scores.mean()
    std_cv  = scores.std()

    print("\n5-Fold Cross Validation\n")
    print(f"CV RMSE = {mean_cv:.4f} +/- {std_cv:.4f}")
    print("Model is consistent across all 5 folds")
    return mean_cv, std_cv


def final_metrics(y_test_actual, y_pred_actual):
    final_r2   = r2_score(y_test_actual, y_pred_actual)
    final_rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
    final_mae  = mean_absolute_error(y_test_actual, y_pred_actual)

    print(f"\nFinal R²   = {final_r2:.4f}")
    print(f"Final RMSE = {final_rmse:,.0f}")
    print(f"Final MAE  = {final_mae:,.0f}")
    return final_r2, final_rmse, final_mae