import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_eda(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 4))
    sns.histplot(df['charges'], kde=True, ax=axes[0], color='steelblue')
    axes[0].set_title('Charges Distribution (Right Skewed)')
    sns.boxplot(x='smoker', y='charges', data=df, ax=axes[1])
    axes[1].set_title('Smoker vs Charges')
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(df['age'], df['charges'], alpha=0.4, color='purple')
    axes[0].set_title('Age vs Charges')
    axes[0].set_xlabel('Age')
    axes[0].set_ylabel('Charges')
    sns.heatmap(
        df.select_dtypes(include='number').corr(),
        annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1]
    )
    axes[1].set_title('Correlation Matrix')
    plt.tight_layout()
    plt.show()


def plot_log_transform(df_model):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df_model['charges'],     kde=True, ax=axes[0], color='red')
    axes[0].set_title('Charges Before Log (Skewed)')
    sns.histplot(df_model['charges_log'], kde=True, ax=axes[1], color='green')
    axes[1].set_title('Charges After Log (Normal)')
    plt.tight_layout()
    plt.show()


def plot_results(y_test, y_pred_test):
    y_pred_actual = np.exp(y_pred_test)
    y_test_actual = np.exp(y_test)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].scatter(y_test_actual, y_pred_actual, alpha=0.5, color='steelblue')
    axes[0].plot(
        [y_test_actual.min(), y_test_actual.max()],
        [y_test_actual.min(), y_test_actual.max()],
        'r--'
    )
    axes[0].set(title='Actual vs Predicted', xlabel='Actual', ylabel='Predicted')

    residuals = y_test_actual - y_pred_actual
    axes[1].scatter(y_pred_actual, residuals, alpha=0.5, color='coral')
    axes[1].axhline(0, color='red', ls='--')
    axes[1].set(title='Residuals', xlabel='Predicted', ylabel='Error')

    plt.tight_layout()
    plt.show()

    return y_test_actual, y_pred_actual