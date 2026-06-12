"""
Predict CPU Burst Time using the trained XGBoost model.
Usage:
    python predict_burst_time.py
"""

import xgboost as xgb
import numpy as np
import os

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "burst_time_model.json",
)

# Feature order must match training:
# cpu_usage, mem_usage,
# inst_cpu_mean, inst_cpu_std,
# inst_mem_mean, inst_mem_std,
# inst_burst_mean, inst_burst_std,
# inst_count

FEATURE_NAMES = [
    "cpu_usage", "mem_usage",
    "inst_cpu_mean", "inst_cpu_std",
    "inst_mem_mean", "inst_mem_std",
    "inst_burst_mean", "inst_burst_std",
    "inst_count",
]

# Load model
model = xgb.XGBRegressor()
model.load_model(MODEL_PATH)
print("✅ Model loaded successfully!\n")


def predict(cpu_usage, mem_usage,
            inst_cpu_mean=None, inst_cpu_std=0.0,
            inst_mem_mean=None, inst_mem_std=0.0,
            inst_burst_mean=300000.0, inst_burst_std=0.0,
            inst_count=1):
    """
    Predict burst time in microseconds.

    Args:
        cpu_usage:       Current CPU usage (e.g., 0.005)
        mem_usage:       Current memory usage (e.g., 0.003)
        inst_cpu_mean:   Historical mean CPU for this instance (defaults to cpu_usage)
        inst_cpu_std:    Historical std of CPU for this instance
        inst_mem_mean:   Historical mean memory for this instance (defaults to mem_usage)
        inst_mem_std:    Historical std of memory for this instance
        inst_burst_mean: Historical mean burst time for this instance (µs)
        inst_burst_std:  Historical std of burst time for this instance (µs)
        inst_count:      Number of past records for this instance

    Returns:
        Predicted burst time in microseconds.
    """
    if inst_cpu_mean is None:
        inst_cpu_mean = cpu_usage
    if inst_mem_mean is None:
        inst_mem_mean = mem_usage

    features = np.array([[
        cpu_usage, mem_usage,
        inst_cpu_mean, inst_cpu_std,
        inst_mem_mean, inst_mem_std,
        inst_burst_mean, inst_burst_std,
        inst_count,
    ]])

    prediction = model.predict(features)[0]
    return prediction


# ─────────────── Interactive Mode ───────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  CPU Burst Time Predictor")
    print("=" * 50)
    print("\nEnter values to predict burst time.")
    print("(For instance history features, press Enter to use defaults)\n")

    while True:
        try:
            cpu = float(input("CPU usage (e.g. 0.005): "))
            mem = float(input("Memory usage (e.g. 0.003): "))

            # Optional: instance history features
            hist = input("Enter instance history? (y/N): ").strip().lower()
            if hist == "y":
                icm = float(input("  inst_cpu_mean: "))
                ics = float(input("  inst_cpu_std: "))
                imm = float(input("  inst_mem_mean: "))
                ims = float(input("  inst_mem_std: "))
                ibm = float(input("  inst_burst_mean (µs): "))
                ibs = float(input("  inst_burst_std (µs): "))
                ic  = int(input("  inst_count: "))
                result = predict(cpu, mem, icm, ics, imm, ims, ibm, ibs, ic)
            else:
                result = predict(cpu, mem)

            print(f"\n🔮 Predicted Burst Time: {result:,.2f} µs ({result / 1_000_000:.4f} s)\n")

        except ValueError:
            print("⚠️  Invalid input. Please enter numeric values.\n")
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
