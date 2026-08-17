"""
Main Experiment
===============
Runs the complete study: generates the dataset, solves for the optimal
schedule, trains the learned controller on the first eight months and
evaluates every controller on the held out final four months.

This is the one file I actually run start to finish when I want the
full result. Everything else (data_generation.py, battery_model.py,
ml_controller.py) is building blocks, this is where they get wired
together in the right order and the numbers actually come out.

Author: Hafiz Abdul Rehman
"""

import json
import numpy as np
import pandas as pd

from data_generation import generate_microgrid_dataset, CONFIG
from battery_model import (BatteryModel, rule_based_controller,
                           simulate, summarise)
from ml_controller import (generate_optimal_schedule, build_features,
                           MLController, make_ml_controller_fn,
                           no_battery_controller)


def new_battery():
    # A tiny helper so every controller below gets its own fresh
    # BatteryModel built from the same config, rather than accidentally
    # sharing one instance and leaking state of charge between runs.
    return BatteryModel(
        capacity_kwh=CONFIG["battery_capacity_kwh"],
        power_kw=CONFIG["battery_power_kw"],
        eff_charge=CONFIG["battery_efficiency_charge"],
        eff_discharge=CONFIG["battery_efficiency_discharge"],
        soc_min=CONFIG["soc_min"],
        soc_max=CONFIG["soc_max"],
        soc_initial=CONFIG["soc_initial"],
    )


def main():
    print("=" * 62)
    print("Microgrid Energy Management Study")
    print("=" * 62)

    # ---------------- Data ----------------
    print("\n[1/5] Generating dataset ...")
    df = generate_microgrid_dataset()
    print(f"      {len(df):,} hourly records for {CONFIG['year']}")
    print(f"      PV {df['pv_generation_kw'].sum():,.0f} kWh, "
          f"load {df['facility_load_kw'].sum():,.0f} kWh")

    # ---------------- Optimal benchmark ----------------
    # Solved as two separate continuous linear programs, one for the
    # training window and one for the test window, each starting from
    # the same initial state of charge that the simulator resets every
    # controller to. This keeps the comparison fair: every controller,
    # including the optimal benchmark, begins the test period from an
    # identical battery state and is judged only on what it does with
    # perfect foresight of the test period itself, not on foresight it
    # would not actually have had into an earlier training window.
    print("\n[2/5] Solving the perfect foresight linear program ...")

    split = "2024-09-01"
    train_mask = df.index < split
    test_mask = df.index >= split

    df.loc[train_mask, "optimal_battery_kw"] = generate_optimal_schedule(
        df[train_mask], CONFIG, soc_start=CONFIG["soc_initial"])
    df.loc[test_mask, "optimal_battery_kw"] = generate_optimal_schedule(
        df[test_mask], CONFIG, soc_start=CONFIG["soc_initial"])
    print(f"      Solved for {train_mask.sum():,} training hours "
          f"and {test_mask.sum():,} test hours")

    # ---------------- Train and test split ----------------
    # Split by time, deliberately, not a random shuffle. A random split
    # would let the model see hours from both sides of a day it is
    # trying to predict, which leaks information no real deployment
    # would have. Training on the first eight months and testing on the
    # last four is a harder, more honest test, and it also means the
    # test period sits in a different season than most of training,
    # which is exactly the kind of shift a real model has to survive.
    X = build_features(df)
    y = df["optimal_battery_kw"]

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"\n[3/5] Training learned controller ...")
    print(f"      Train {len(X_train):,} hours (Jan to Aug)")
    print(f"      Test  {len(X_test):,} hours (Sep to Dec, held out)")

    model = MLController().fit(X_train, y_train)
    train_metrics = model.evaluate(X_train, y_train)
    test_metrics = model.evaluate(X_test, y_test)
    print(f"      Train  MAE {train_metrics['mae_kw']} kW, "
          f"R2 {train_metrics['r2']}")
    print(f"      Test   MAE {test_metrics['mae_kw']} kW, "
          f"R2 {test_metrics['r2']}")

    # ---------------- Simulate every controller on the test period ----------------
    print("\n[4/5] Simulating controllers on the held out period ...")
    df_test = df[test_mask]

    results = {}

    results["no_battery"] = simulate(
        df_test, new_battery(), no_battery_controller,
        CONFIG, label="No battery")

    results["rule_based"] = simulate(
        df_test, new_battery(), rule_based_controller,
        CONFIG, label="Rule based")

    ml_predictions = model.predict(X_test)
    ml_fn = make_ml_controller_fn(ml_predictions, df_test.index)
    results["ml"] = simulate(
        df_test, new_battery(), ml_fn, CONFIG, label="Machine learning")

    optimal_fn = make_ml_controller_fn(
        df_test["optimal_battery_kw"].values, df_test.index)
    results["optimal"] = simulate(
        df_test, new_battery(), optimal_fn, CONFIG,
        label="Optimal (perfect foresight)")

    # ---------------- Report ----------------
    print("\n[5/5] Results\n")
    summary = pd.DataFrame([summarise(r) for r in results.values()])

    baseline_cost = summary.loc[
        summary["controller"] == "No battery", "annual_cost_eur"].iloc[0]
    summary["saving_vs_no_battery_eur"] = (
        baseline_cost - summary["annual_cost_eur"]).round(2)
    summary["saving_pct"] = (
        100.0 * summary["saving_vs_no_battery_eur"] / baseline_cost).round(2)

    pd.set_option("display.width", 200)
    print(summary[["controller", "annual_cost_eur", "saving_vs_no_battery_eur",
                   "saving_pct", "self_consumption_pct",
                   "self_sufficiency_pct", "equivalent_full_cycles"]]
          .to_string(index=False))

    # How much of the achievable benefit did the learned policy capture
    rule_saving = summary.loc[
        summary["controller"] == "Rule based", "saving_vs_no_battery_eur"].iloc[0]
    ml_saving = summary.loc[
        summary["controller"] == "Machine learning",
        "saving_vs_no_battery_eur"].iloc[0]
    opt_saving = summary.loc[
        summary["controller"] == "Optimal (perfect foresight)",
        "saving_vs_no_battery_eur"].iloc[0]

    gap_closed = 100.0 * (ml_saving - rule_saving) / (opt_saving - rule_saving)

    print(f"\nLearned controller improvement over the rule based policy: "
          f"{ml_saving - rule_saving:,.2f} EUR")
    print(f"Share of the remaining optimality gap closed: {gap_closed:.1f}%")

    # ---------------- Persist ----------------
    df.to_csv("../data/microgrid_dataset.csv")
    summary.to_csv("../results/controller_comparison.csv", index=False)
    for name, result in results.items():
        result.to_csv(f"../results/simulation_{name}.csv")
    model.feature_importance().to_csv("../results/feature_importance.csv")

    with open("../results/metrics.json", "w") as f:
        json.dump({
            "train": train_metrics,
            "test": test_metrics,
            "gap_closed_pct": round(gap_closed, 2),
            "summary": summary.to_dict(orient="records"),
        }, f, indent=2)

    print("\nSaved dataset, simulation traces and metrics.")
    return df, results, summary, model


if __name__ == "__main__":
    main()
