import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

from evidently.report import Report
from evidently.metrics import DataDriftPreset


def main():
    # Загружаем датасет
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    target_col = "target"
    df[target_col] = data.target

    # Берём те же 5 признаков, что и в модели
    feature_cols = df.columns[:5].tolist()
    print("Признаки для анализа дрейфа:", feature_cols)

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    reference = X_train.copy()
    reference[target_col] = y_train.values

    current = X_test.copy()
    current[target_col] = y_test.values

    # Создаём отчёт Evidently (новый API)
    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference,
        current_data=current,
    )

    # Сохраняем HTML
    reports_dir = os.path.join(os.getcwd(), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "evidently_drift_report.html")
    report.save_html(report_path)

    print("Отчёт Evidently сохранён в:", report_path)


if __name__ == "__main__":
    main()

