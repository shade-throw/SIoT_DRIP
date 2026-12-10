
# ============================================================
# SMART LAUNDRY DRYING - COMPLETE ML PIPELINE
# With separate cloth-weight CSV file and trial-wise LOTO regression diagnostics\n# Random Forest only: regression + classification
#
# SENSOR CSV COLUMNS:
# elapsed_time_sec
# Ambient_T
# Cloth_T
# Ambient_RH
# Cloth_RH
#
# WEIGHT CSV COLUMNS:
# trial_id
# dry_weight_g
# initial_wet_weight_g
# final_weight_g
#
# OUTPUT:
# ML_outputs/
# ============================================================

from pathlib import Path
import json
import warnings
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. FILE LOCATIONS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "drying_data"
OUTPUT_DIR = BASE_DIR / "ML_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRIAL_FILES = [
    f"trial_{i:02d}.csv"
    for i in range(1, 8)
]

WEIGHT_FILE_CANDIDATES = [
    "filetrial_weights.csv",
    "trial_weights.csv"
]

ROLLING_WINDOW = "300s"

MAX_INTERPOLATION_GAP_SEC = 300

RANDOM_STATE = 42

# Coarsen elapsed time for model input only. Exact elapsed_time_sec
# remains available for target construction, validation output and plots.
TIME_BUCKET_MINUTES = int(os.getenv("TIME_BUCKET_MINUTES", "15"))
if TIME_BUCKET_MINUTES not in (15, 30):
    raise ValueError("TIME_BUCKET_MINUTES must be 15 or 30")


# ============================================================
# 2. EXACT COLUMN NAMES
# ============================================================

SENSOR_COLUMNS = [
    "elapsed_time_sec",
    "Ambient_T",
    "Cloth_T",
    "Ambient_RH",
    "Cloth_RH"
]

WEIGHT_COLUMNS = [
    "trial_id",
    "dry_weight_g",
    "initial_wet_weight_g",
    "final_weight_g"
]


# ============================================================
# 3. MODEL FEATURES
# ============================================================

# Final weight and final residual water are intentionally
# excluded because they are known only after drying ends.

FEATURES = [

    # Sensor measurements
    "Ambient_T",
    "Cloth_T",
    "Ambient_RH",
    "Cloth_RH",

    # Vapour pressure features
    "e_ambient",
    "e_cloth",
    "VPD_difference",
    "VPD_ambient",
    "VPD_cloth",

    # Temperature and humidity differences
    "RH_difference",
    "temperature_difference",

    # Elapsed time
    "elapsed_time_bucket_min",

    # Rate of change
    "VPD_difference_rate",
    "RH_difference_rate",
    "Cloth_T_rate",
    "Cloth_RH_rate",

    # Rolling averages
    "VPD_difference_rolling_mean",
    "VPD_ambient_rolling_mean",
    "VPD_cloth_rolling_mean",
    "RH_difference_rolling_mean",
    "temperature_difference_rolling_mean",

    # Initial cloth-weight features
    "dry_weight_g",
    "initial_wet_weight_g",
    "initial_water_content_g",
    "initial_moisture_percent"
]


# ============================================================
# 4. FIND WEIGHT FILE
# ============================================================

def find_weight_file():

    for filename in WEIGHT_FILE_CANDIDATES:

        path = DATA_DIR / filename

        if path.exists():

            print("\nWeight file found:", filename)

            return path

    raise FileNotFoundError(
        "Could not find trial_weights.csv "
        "or trial_weights.csv in drying_data."
    )


# ============================================================
# 5. LOAD AND VALIDATE WEIGHT DATA
# ============================================================

def load_weight_data():

    weight_path = find_weight_file()

    weights = pd.read_csv(weight_path)

    weights.columns = weights.columns.str.strip()

    missing = [
        col for col in WEIGHT_COLUMNS
        if col not in weights.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in weight file: {missing}"
        )

    weights = weights[WEIGHT_COLUMNS].copy()

    weights["trial_id"] = (
        weights["trial_id"]
        .astype(str)
        .str.strip()
    )

    for col in WEIGHT_COLUMNS[1:]:

        weights[col] = pd.to_numeric(
            weights[col],
            errors="coerce"
        )

    if weights["trial_id"].duplicated().any():

        raise ValueError(
            "Duplicate trial_id values in weight file."
        )

    if weights.isna().any().any():

        raise ValueError(
            "Weight file contains missing or non-numeric values."
        )

    if (weights["dry_weight_g"] <= 0).any():

        raise ValueError(
            "Dry weight must be greater than zero."
        )

    if (
        weights["initial_wet_weight_g"]
        < weights["dry_weight_g"]
    ).any():

        raise ValueError(
            "Initial wet weight cannot be lower than dry weight."
        )

    if (
        weights["final_weight_g"]
        < weights["dry_weight_g"]
    ).any():

        raise ValueError(
            "Final weight cannot be lower than dry weight. "
            "Check the measurements."
        )

    # Calculate initial moisture information
    weights["initial_water_content_g"] = (
        weights["initial_wet_weight_g"]
        - weights["dry_weight_g"]
    )

    weights["initial_moisture_percent"] = (
        weights["initial_water_content_g"]
        / weights["initial_wet_weight_g"]
    ) * 100

    # Final measurements are diagnostic only
    weights["final_residual_water_g"] = (
        weights["final_weight_g"]
        - weights["dry_weight_g"]
    )

    weights["water_removed_g"] = (
        weights["initial_wet_weight_g"]
        - weights["final_weight_g"]
    )

    weights.to_csv(
        OUTPUT_DIR / "weight_data_summary.csv",
        index=False
    )

    print("\nWEIGHT DATA SUMMARY")
    print(weights.to_string(index=False))

    return weights


# ============================================================
# 6. INTERPOLATE SHORT INTERNAL MISSING GAPS
# ============================================================

def interpolate_short_gaps(df, column):

    # Explicitly create writable independent arrays.
    # This prevents read-only NumPy assignment errors.

    values = np.array(
        df[column].to_numpy(dtype=float),
        dtype=float,
        copy=True
    )

    times = np.array(
        df["elapsed_time_sec"].to_numpy(dtype=float),
        dtype=float,
        copy=True
    )

    missing_positions = np.where(
        np.isnan(values)
    )[0]

    for idx in missing_positions:

        previous = idx - 1
        following = idx + 1

        while (
            previous >= 0
            and np.isnan(values[previous])
        ):
            previous -= 1

        while (
            following < len(values)
            and np.isnan(values[following])
        ):
            following += 1

        # Do not extrapolate at the edges
        if previous < 0 or following >= len(values):
            continue

        gap = times[following] - times[previous]

        if (
            gap > 0
            and gap <= MAX_INTERPOLATION_GAP_SEC
        ):

            fraction = (
                times[idx] - times[previous]
            ) / gap

            values[idx] = (
                values[previous]
                + fraction * (
                    values[following] - values[previous]
                )
            )

    # Assign the writable array back to the DataFrame
    df[column] = values

    return df


# ============================================================
# 7. CLEAN INDIVIDUAL TRIAL
# ============================================================

def clean_trial(file_path):

    trial_id = file_path.stem

    original = pd.read_csv(file_path)

    original.columns = original.columns.str.strip()

    missing = [
        col for col in SENSOR_COLUMNS
        if col not in original.columns
    ]

    if missing:

        raise ValueError(
            f"{file_path.name} is missing columns: {missing}"
        )

    df = original[SENSOR_COLUMNS].copy()

    original_rows = len(df)

    # Convert all measurements to numeric
    for col in SENSOR_COLUMNS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remove missing elapsed time
    df = df.dropna(
        subset=["elapsed_time_sec"]
    ).copy()

    df = df[
        df["elapsed_time_sec"] >= 0
    ].copy()

    # Mark physically invalid sensor values as missing.
    # Short internal gaps can then be interpolated.

    valid_ranges = {
        "Ambient_T": (-20, 80),
        "Cloth_T": (-20, 80),
        "Ambient_RH": (0, 100),
        "Cloth_RH": (0, 100)
    }

    for col, (low, high) in valid_ranges.items():

        invalid = ~df[col].between(
            low,
            high,
            inclusive="both"
        )

        df.loc[invalid, col] = np.nan

    # Sort by elapsed time
    df = df.sort_values(
        "elapsed_time_sec"
    )

    # Merge duplicate timestamps using mean
    df = (
        df.groupby(
            "elapsed_time_sec",
            as_index=False
        )[[
            "Ambient_T",
            "Cloth_T",
            "Ambient_RH",
            "Cloth_RH"
        ]]
        .mean()
    )

    # Interpolate short internal gaps
    for col in [
        "Ambient_T",
        "Cloth_T",
        "Ambient_RH",
        "Cloth_RH"
    ]:

        df = interpolate_short_gaps(
            df,
            col
        )

    # Remove rows that still have missing sensor values
    df = df.dropna(
        subset=[
            "Ambient_T",
            "Cloth_T",
            "Ambient_RH",
            "Cloth_RH"
        ]
    ).copy()

    if len(df) < 3:

        raise ValueError(
            f"Insufficient valid readings in {file_path.name}"
        )

    df["trial_id"] = trial_id

    completion_time = float(
        df["elapsed_time_sec"].max()
    )

    summary = {

        "trial_id": trial_id,
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "rows_removed_or_merged": (
            original_rows - len(df)
        ),
        "completion_time_sec": completion_time

    }

    print(
        f"\nCleaning: {trial_id}"
        f"\nOriginal rows: {original_rows}"
        f"\nCleaned rows: {len(df)}"
        f"\nRows removed or merged: "
        f"{original_rows - len(df)}"
        f"\nCompletion time: {completion_time:.1f} sec"
    )

    return df, summary


# ============================================================
# 8. LOAD ALL TEN SENSOR FILES
# ============================================================

def load_all_trials():

    all_trials = []

    cleaning_summaries = []

    for filename in TRIAL_FILES:

        file_path = DATA_DIR / filename

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing trial file: {filename}"
            )

        cleaned, summary = clean_trial(
            file_path
        )

        all_trials.append(cleaned)

        cleaning_summaries.append(summary)

    combined = pd.concat(
        all_trials,
        ignore_index=True
    )

    summary_df = pd.DataFrame(
        cleaning_summaries
    )

    summary_df.to_csv(
        OUTPUT_DIR / "cleaning_summary.csv",
        index=False
    )

    return combined


# ============================================================
# 9. VAPOUR PRESSURE CALCULATIONS
# ============================================================

def saturation_vapour_pressure(temp_c):

    # Magnus equation, output in kPa

    return (
        0.6108
        * np.exp(
            (17.27 * temp_c)
            / (temp_c + 237.3)
        )
    )


def add_psychrometric_features(df):

    df = df.copy()

    # Saturation vapour pressure
    df["es_ambient"] = saturation_vapour_pressure(
        df["Ambient_T"]
    )

    df["es_cloth"] = saturation_vapour_pressure(
        df["Cloth_T"]
    )

    # Actual vapour pressure
    df["e_ambient"] = (
        df["Ambient_RH"] / 100
    ) * df["es_ambient"]

    df["e_cloth"] = (
        df["Cloth_RH"] / 100
    ) * df["es_cloth"]

    # Main drying-driving feature
    df["VPD_difference"] = (
        df["e_cloth"] - df["e_ambient"]
    )

    # Additional features
    df["VPD_ambient"] = (
        df["es_ambient"] - df["e_ambient"]
    )

    df["VPD_cloth"] = (
        df["es_cloth"] - df["e_cloth"]
    )

    df["RH_difference"] = (
        df["Cloth_RH"] - df["Ambient_RH"]
    )

    df["temperature_difference"] = (
        df["Cloth_T"] - df["Ambient_T"]
    )

    return df


# ============================================================
# 10. MERGE WEIGHT DATA WITH SENSOR DATA
# ============================================================

def merge_weight_data(sensor_data, weights):

    merged = sensor_data.merge(
        weights,
        on="trial_id",
        how="left",
        validate="many_to_one"
    )

    if merged["dry_weight_g"].isna().any():

        missing_trials = (
            merged.loc[
                merged["dry_weight_g"].isna(),
                "trial_id"
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Weight data missing for trials: "
            f"{missing_trials}"
        )

    return merged


# ============================================================
# 11. FEATURE ENGINEERING
# ============================================================

def engineer_features(df):

    df = df.copy()

    df = df.sort_values(
        ["trial_id", "elapsed_time_sec"]
    ).copy()

    # ----------------------------------------
    # A. RATE OF CHANGE
    # ----------------------------------------

    rate_columns = [
        "VPD_difference",
        "RH_difference",
        "Cloth_T",
        "Cloth_RH"
    ]

    for col in rate_columns:

        rate_name = col + "_rate"

        # Initialise output column
        df[rate_name] = np.nan

        for trial_id, indices in df.groupby(
            "trial_id"
        ).groups.items():

            group = df.loc[indices]

            # Explicit writable copies
            values = np.array(
                group[col].to_numpy(dtype=float),
                dtype=float,
                copy=True
            )

            times = np.array(
                group["elapsed_time_sec"].to_numpy(dtype=float),
                dtype=float,
                copy=True
            )

            dt = np.diff(times)
            dv = np.diff(values)

            # New writable array
            rate = np.full(
                len(values),
                np.nan,
                dtype=float
            )

            valid = dt > 0

            valid_positions = (
                np.where(valid)[0] + 1
            )

            rate[valid_positions] = (
                dv[valid] / dt[valid]
            )

            df.loc[
                indices,
                rate_name
            ] = rate

    # ----------------------------------------
    # B. ROLLING MEAN FEATURES
    # ----------------------------------------

    rolling_columns = [
        "VPD_difference",
        "VPD_ambient",
        "VPD_cloth",
        "RH_difference",
        "temperature_difference"
    ]

    for col in rolling_columns:

        rolling_name = (
            col + "_rolling_mean"
        )

        df[rolling_name] = np.nan

        for trial_id, indices in df.groupby(
            "trial_id"
        ).groups.items():

            group = df.loc[indices].copy()

            time_index = pd.to_timedelta(
                group["elapsed_time_sec"].to_numpy(
                    dtype=float,
                    copy=True
                ),
                unit="s"
            )

            series = pd.Series(
                group[col].to_numpy(
                    dtype=float,
                    copy=True
                ),
                index=time_index
            )

            rolling = series.rolling(
                ROLLING_WINDOW,
                min_periods=1
            ).mean()

            df.loc[
                indices,
                rolling_name
            ] = rolling.to_numpy(
                dtype=float,
                copy=True
            )

    # ----------------------------------------
    # C. COARSENED ELAPSED-TIME MODEL FEATURE
    # ----------------------------------------
    # Round to the nearest 15- or 30-minute bucket. The exact
    # elapsed_time_sec is deliberately retained only for targets,
    # diagnostics and plots; it is NOT passed to the estimator.
    bucket_seconds = TIME_BUCKET_MINUTES * 60
    df["elapsed_time_bucket_min"] = (
        np.round(df["elapsed_time_sec"] / bucket_seconds)
        * TIME_BUCKET_MINUTES
    )

    # ----------------------------------------
    # D. REMAINING TIME TARGET (exact time)
    # ----------------------------------------

    completion_times = (
        df.groupby("trial_id")[
            "elapsed_time_sec"
        ].max()
    )

    df["completion_time_sec"] = (
        df["trial_id"].map(completion_times)
    )

    df["remaining_time_sec"] = (
        df["completion_time_sec"]
        - df["elapsed_time_sec"]
    ).clip(lower=0)

    # ----------------------------------------
    # E. DRYING STAGE CLASSIFICATION
    # ----------------------------------------

    progress = (
        df["elapsed_time_sec"]
        / df["completion_time_sec"]
    )

    df["drying_stage"] = np.select(
        [
            progress < (1 / 3),
            progress < (2 / 3)
        ],
        [
            "Wet",
            "Intermediate"
        ],
        default="Nearly dry"
    )

    return df


# ============================================================
# 12. PREPARE COMPLETE DATASET
# ============================================================

def prepare_dataset():

    print("\nLoading weight data...")

    weights = load_weight_data()

    print("\nLoading and cleaning sensor data...")

    sensor_data = load_all_trials()

    print("\nCalculating psychrometric features...")

    sensor_data = add_psychrometric_features(
        sensor_data
    )

    print("\nMerging cloth-weight information...")

    sensor_data = merge_weight_data(
        sensor_data,
        weights
    )

    print("\nEngineering model features...")

    data = engineer_features(
        sensor_data
    )

    missing_features = [
        col for col in FEATURES
        if col not in data.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data.to_csv(
        OUTPUT_DIR / "cleaned_combined_data.csv",
        index=False
    )

    print("\nDATASET SUMMARY")
    print("-----------------------------")

    print("Total observations:", len(data))

    print(
        "Number of trials:",
        data["trial_id"].nunique()
    )

    print("\nDrying-stage distribution:")

    print(
        data["drying_stage"].value_counts()
    )

    return data


# ============================================================
# 13. CREATE REGRESSION MODELS
# ============================================================

def create_regressor():
    """Create the Random Forest remaining-time regressor."""

    return Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "model",
            RandomForestRegressor(
                # Hybrid sensor-dominant configuration selected by 7-fold LOTO.
                # max_features=0.30 limits how often elapsed-time can compete
                # with the sensor/psychrometric feature group at each split.
                n_estimators=100,
                max_features=0.30,
                max_depth=5,
                min_samples_leaf=6,
                min_samples_split=12,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )

    ])

# ============================================================
# 14. CREATE CLASSIFICATION MODEL
# ============================================================

def create_classifier():

    return Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "model",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )

    ])


# ============================================================
# 15. LEAVE-ONE-TRIAL-OUT REGRESSION
# ============================================================

def evaluate_regression(data):

    X = data[FEATURES].copy()
    y = data["remaining_time_sec"].copy()
    groups = data["trial_id"].copy()

    logo = LeaveOneGroupOut()
    results = []
    fold_metrics = []

    from sklearn.base import clone

    fold_number = 0
    total_folds = groups.nunique()

    for train_index, test_index in logo.split(X, y, groups):

        fold_number += 1
        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]
        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]
        test_trial = str(groups.iloc[test_index].iloc[0])

        regressor = clone(create_regressor())
        regressor.fit(X_train, y_train)
        predictions_fold = regressor.predict(X_test)

        actual = y_test.to_numpy(dtype=float)
        predicted = np.asarray(predictions_fold, dtype=float)
        fold_mae = mean_absolute_error(actual, predicted)
        fold_rmse = np.sqrt(mean_squared_error(actual, predicted))
        fold_r2 = r2_score(actual, predicted) if len(actual) >= 2 else np.nan

        fold_metrics.append({
            "fold": fold_number,
            "held_out_trial": test_trial,
            "training_trials": total_folds - 1,
            "readings": len(test_index),
            "MAE_sec": fold_mae,
            "MAE_min": fold_mae / 60.0,
            "RMSE_sec": fold_rmse,
            "RMSE_min": fold_rmse / 60.0,
            "R2": fold_r2
        })

        fold_result = pd.DataFrame({
            "trial_id": groups.iloc[test_index].to_numpy(copy=True),
            "elapsed_time_sec": data.iloc[test_index]["elapsed_time_sec"].to_numpy(copy=True),
            "actual_remaining_time_sec": actual,
            "RF_predicted_sec": predicted
        })
        results.append(fold_result)

        print(
            f"LOTO regression fold {fold_number}/{total_folds}: {test_trial} | "
            f"MAE={fold_mae / 60:.2f} min, RMSE={fold_rmse / 60:.2f} min, R2={fold_r2:.3f}"
        )

    predictions = pd.concat(results, ignore_index=True)
    predictions = predictions.sort_values(["trial_id", "elapsed_time_sec"])
    predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # One metrics row for every held-out trial / LOTO fold.
    fold_metrics_df = pd.DataFrame(fold_metrics)
    fold_metrics_df.to_csv(OUTPUT_DIR / "loto_fold_regression_metrics.csv", index=False)

    actual_all = predictions["actual_remaining_time_sec"]
    predicted_all = predictions["RF_predicted_sec"]
    overall_mae = mean_absolute_error(actual_all, predicted_all)
    overall_rmse = np.sqrt(mean_squared_error(actual_all, predicted_all))
    overall_r2 = r2_score(actual_all, predicted_all)

    overall_metrics = pd.DataFrame([{
        "model": "Hybrid sensor-dominant Random Forest",
        "LOTO_folds": total_folds,
        "readings": len(predictions),
        "MAE_sec": overall_mae,
        "MAE_min": overall_mae / 60.0,
        "RMSE_sec": overall_rmse,
        "RMSE_min": overall_rmse / 60.0,
        "R2": overall_r2
    }])
    overall_metrics.to_csv(OUTPUT_DIR / "regression_metrics.csv", index=False)

    # Per-trial error table mirrors the fold metrics and includes all three metrics.
    fold_metrics_df.rename(columns={"held_out_trial": "trial_id"}).to_csv(
        OUTPUT_DIR / "per_trial_errors.csv", index=False
    )

    print("\nLOTO REGRESSION METRICS BY HELD-OUT TRIAL")
    print(fold_metrics_df.to_string(index=False))
    print("\nOVERALL OUT-OF-FOLD REGRESSION METRICS")
    print(overall_metrics.to_string(index=False))

    return predictions


def plot_loto_prediction_trends(predictions):
    """Plot actual and LOTO-predicted remaining-time trends for every held-out trial."""

    trial_ids = sorted(predictions["trial_id"].astype(str).unique())
    n_trials = len(trial_ids)
    ncols = 2
    nrows = int(np.ceil(n_trials / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.2 * nrows), squeeze=False)
    axes_flat = axes.ravel()

    metrics = pd.read_csv(OUTPUT_DIR / "loto_fold_regression_metrics.csv")
    metrics_by_trial = metrics.set_index("held_out_trial")

    for ax, trial_id in zip(axes_flat, trial_ids):
        group = predictions[predictions["trial_id"].astype(str) == trial_id].sort_values("elapsed_time_sec")
        x = group["elapsed_time_sec"].to_numpy(dtype=float) / 60.0
        actual = group["actual_remaining_time_sec"].to_numpy(dtype=float) / 60.0
        predicted = group["RF_predicted_sec"].to_numpy(dtype=float) / 60.0

        ax.plot(x, actual, label="Actual remaining time", linewidth=2)
        ax.plot(x, predicted, label="LOTO RF prediction", linewidth=2, linestyle="--")
        ax.set_title(f"{trial_id} — held out from training")
        ax.set_xlabel("Elapsed drying time (min)")
        ax.set_ylabel("Remaining drying time (min)")
        ax.grid(True, alpha=0.3)

        if trial_id in metrics_by_trial.index:
            m = metrics_by_trial.loc[trial_id]
            ax.text(
                0.03, 0.97,
                f"MAE: {m['MAE_min']:.2f} min\nRMSE: {m['RMSE_min']:.2f} min\nR²: {m['R2']:.3f}",
                transform=ax.transAxes, va="top", ha="left",
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8}
            )
        ax.legend(loc="best", fontsize=8)

    for ax in axes_flat[n_trials:]:
        ax.set_visible(False)

    fig.suptitle("Hybrid Sensor-Dominant RF — LOTO Actual vs Predicted Trends", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUTPUT_DIR / "loto_prediction_vs_actual_by_trial.png", dpi=300)
    plt.close(fig)

    # Also save a separate full-resolution plot for each held-out trial.
    individual_dir = OUTPUT_DIR / "loto_trial_plots"
    individual_dir.mkdir(parents=True, exist_ok=True)
    for trial_id in trial_ids:
        group = predictions[predictions["trial_id"].astype(str) == trial_id].sort_values("elapsed_time_sec")
        plt.figure(figsize=(9, 5))
        plt.plot(group["elapsed_time_sec"] / 60, group["actual_remaining_time_sec"] / 60,
                 label="Actual remaining time", linewidth=2)
        plt.plot(group["elapsed_time_sec"] / 60, group["RF_predicted_sec"] / 60,
                 label="LOTO RF prediction", linewidth=2, linestyle="--")
        plt.xlabel("Elapsed drying time (min)")
        plt.ylabel("Remaining drying time (min)")
        plt.title(f"{trial_id}: LOTO Actual vs Predicted")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", trial_id)
        plt.savefig(individual_dir / f"{safe_name}_actual_vs_predicted.png", dpi=300)
        plt.close()

    print("LOTO trial-wise prediction plots saved.")

# ============================================================
# 16. LEAVE-ONE-TRIAL-OUT CLASSIFICATION
# ============================================================

def evaluate_classification(data):

    X = data[FEATURES].copy()

    y = data["drying_stage"].copy()

    groups = data["trial_id"].copy()

    logo = LeaveOneGroupOut()

    actual_all = []
    predicted_all = []
    trial_all = []

    labels = [
        "Wet",
        "Intermediate",
        "Nearly dry"
    ]

    fold_number = 0

    for train_index, test_index in logo.split(
        X,
        y,
        groups
    ):

        fold_number += 1

        from sklearn.base import clone

        classifier = clone(
            create_classifier()
        )

        classifier.fit(
            X.iloc[train_index],
            y.iloc[train_index]
        )

        predicted = classifier.predict(
            X.iloc[test_index]
        )

        actual_all.extend(
            y.iloc[test_index].tolist()
        )

        predicted_all.extend(
            predicted.tolist()
        )

        trial_all.extend(
            groups.iloc[test_index].tolist()
        )

        print(
            f"Classification fold {fold_number}/{groups.nunique()} completed"
        )

    accuracy = accuracy_score(
        actual_all,
        predicted_all
    )

    balanced_accuracy = balanced_accuracy_score(
        actual_all,
        predicted_all
    )

    macro_f1 = f1_score(
        actual_all,
        predicted_all,
        average="macro",
        zero_division=0
    )

    print("\nCLASSIFICATION RESULTS")

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f}"
    )

    print(f"Macro F1: {macro_f1:.4f}")

    report = classification_report(
        actual_all,
        predicted_all,
        labels=labels,
        zero_division=0
    )

    print("\nClassification report:")
    print(report)

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    matrix = confusion_matrix(
        actual_all,
        predicted_all,
        labels=labels
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    pd.DataFrame({

        "trial_id": trial_all,
        "actual_stage": actual_all,
        "predicted_stage": predicted_all

    }).to_csv(
        OUTPUT_DIR / "classification_predictions.csv",
        index=False
    )

    pd.DataFrame([{

        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_F1": macro_f1

    }]).to_csv(
        OUTPUT_DIR / "classification_metrics.csv",
        index=False
    )


# ============================================================
# 17. TRAIN FINAL MODELS ON ALL AVAILABLE TRIALS
# ============================================================

def train_final_models(data):

    X = data[FEATURES].copy()

    y_regression = data[
        "remaining_time_sec"
    ].copy()

    y_classification = data[
        "drying_stage"
    ].copy()

    from sklearn.base import clone

    rf = clone(create_regressor())
    classifier = clone(create_classifier())

    print("\\nTraining final Random Forest regressor...")

    rf.fit(
        X,
        y_regression
    )

    print("Training Random Forest classifier...")

    classifier.fit(
        X,
        y_classification
    )

    joblib.dump(
        rf,
        OUTPUT_DIR / "random_forest_regressor.pkl"
    )

    joblib.dump(
        classifier,
        OUTPUT_DIR / "random_forest_classifier.pkl"
    )

    with open(
        OUTPUT_DIR / "model_features.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {"features": FEATURES, "elapsed_time_bucket_minutes": TIME_BUCKET_MINUTES,
             "elapsed_time_sec_used_as_model_feature": False,
             "elapsed_time_bucket_min_used_as_model_feature": True,
             "target_uses_exact_elapsed_time": True,
             "regression_model": {"type": "RandomForestRegressor",
                                  "n_estimators": 100, "max_features": 0.30,
                                  "max_depth": 5, "min_samples_leaf": 6,
                                  "min_samples_split": 12}},
            file,
            indent=4
        )

    print("\\nFinal Random Forest models saved.")

    return rf, classifier

# ============================================================
# 18. FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model,
    output_filename
):

    estimator = model.named_steps["model"]

    importance = estimator.feature_importances_

    importance_df = pd.DataFrame({

        "feature": FEATURES,
        "importance": importance

    }).sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / output_filename,
        index=False
    )

    print("\nFEATURE IMPORTANCE:", output_filename)

    print(
        importance_df.to_string(index=False)
    )

    return importance_df


# ============================================================
# 19. GENERATE PLOTS
# ============================================================

def generate_plots(
    data,
    predictions,
    regression_importance,
    classification_importance
):

    # Actual vs predicted
    plt.figure(figsize=(8, 6))

    actual = (
        predictions["actual_remaining_time_sec"]
        / 60
    )

    predicted = (
        predictions["RF_predicted_sec"]
        / 60
    )

    plt.scatter(
        actual,
        predicted,
        alpha=0.35
    )

    max_value = max(
        actual.max(),
        predicted.max()
    )

    plt.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual remaining time (minutes)")
    plt.ylabel("Predicted remaining time (minutes)")
    plt.title("Random Forest: Actual vs Predicted")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # Regression feature importance
    plt.figure(figsize=(9, 7))

    plot_data = (
        regression_importance
        .head(15)
        .sort_values("importance")
    )

    plt.barh(
        plot_data["feature"],
        plot_data["importance"]
    )

    plt.xlabel("Feature importance")
    plt.title("Regression Feature Importance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "regression_feature_importance.png",
        dpi=300
    )

    plt.close()

    # Classification feature importance
    plt.figure(figsize=(9, 7))

    plot_data = (
        classification_importance
        .head(15)
        .sort_values("importance")
    )

    plt.barh(
        plot_data["feature"],
        plot_data["importance"]
    )

    plt.xlabel("Feature importance")
    plt.title("Classification Feature Importance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "classification_feature_importance.png",
        dpi=300
    )

    plt.close()

    # VPD difference across all trials
    plt.figure(figsize=(10, 6))

    for trial_id, group in data.groupby("trial_id"):

        plt.plot(
            group["elapsed_time_sec"] / 60,
            group["VPD_difference"],
            label=trial_id,
            alpha=0.8
        )

    plt.xlabel("Elapsed time (minutes)")
    plt.ylabel("Vapour pressure difference (kPa)")
    plt.title("VPD Difference During Drying")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "vpd_difference_trials.png",
        dpi=300
    )

    plt.close()

    print("\nAll plots saved.")


# ============================================================
# 20. MAIN PROGRAM
# ============================================================

def main():

    print("\n========================================")
    print("SMART LAUNDRY DRYING ML SYSTEM - HYBRID SENSOR-DOMINANT RF")
    print("========================================")

    # Step 1: Prepare complete dataset
    data = prepare_dataset()

    # Step 2: Regression validation
    predictions = evaluate_regression(
        data
    )

    # Plot actual vs predicted remaining-time trends for every held-out LOTO trial.
    plot_loto_prediction_trends(predictions)

    # Step 3: Classification validation
    evaluate_classification(
        data
    )

    # Step 4: Train final models
    rf, classifier = train_final_models(
        data
    )

    # Step 5: Feature importance
    regression_importance = save_feature_importance(
        rf,
        "regression_feature_importance.csv"
    )

    classification_importance = save_feature_importance(
        classifier,
        "classification_feature_importance.csv"
    )

    # Step 6: Generate plots
    generate_plots(
        data,
        predictions,
        regression_importance,
        classification_importance
    )

    print("\n========================================")
    print("HYBRID SENSOR-DOMINANT ML PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Elapsed-time input resolution: {TIME_BUCKET_MINUTES}-minute buckets")
    print("Regression RF: max_features=0.30, max_depth=5, min_samples_leaf=6, min_samples_split=12")
    print("========================================")

    print(
        f"\nOutput folder: {OUTPUT_DIR}"
    )

    print(
        "\nFinal cloth weight was excluded "
        "from model prediction features."
    )


if __name__ == "__main__":
    main()
