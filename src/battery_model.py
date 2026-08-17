"""
Battery Model and Rule Based Controller
========================================
Physical model of a lithium ion battery energy storage system together
with a rule based energy management controller.

The rule based controller is the white box baseline for this study. It
encodes the operating policy an engineer would write by hand: store
surplus solar, discharge to cover the evening peak, and never violate
the state of charge or power limits. It has no knowledge of what happens
later in the day, which is exactly the limitation the learned controller
is designed to overcome.

Author: Hafiz Abdul Rehman
"""

import numpy as np
import pandas as pd


class BatteryModel:
    """
    Energy balance model of a battery storage system.

    State of charge is tracked as a fraction between zero and one. Round
    trip losses are applied on both the charge and the discharge path, so
    energy stored is always less than energy drawn from the source.

    I kept this deliberately simple, no thermal effects, no degradation
    over time, just clean energy accounting with efficiency losses and
    hard limits. That is a real simplification (see the limitations
    section of the README), but it is the same level of detail the rule
    based and optimal controllers are compared against, so the comparison
    between them stays fair even if none of them capture everything a
    physical battery does.
    """

    def __init__(self, capacity_kwh, power_kw, eff_charge=0.95,
                 eff_discharge=0.95, soc_min=0.15, soc_max=0.95,
                 soc_initial=0.50):
        self.capacity_kwh = capacity_kwh
        self.power_kw = power_kw
        self.eff_charge = eff_charge
        self.eff_discharge = eff_discharge
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.soc_initial = soc_initial

        self.soc = soc_initial
        self.total_throughput_kwh = 0.0

    def reset(self):
        """Return the battery to its initial state before a new run."""
        # Every controller gets evaluated from the exact same starting
        # point, otherwise a comparison between them would not be fair.
        self.soc = self.soc_initial
        self.total_throughput_kwh = 0.0

    def available_charge_kw(self, dt_hours=1.0):
        """Maximum charging power the battery can absorb this step."""
        # Two separate limits can bind here: the battery's own power
        # rating, or simply running out of headroom before hitting
        # soc_max. Whichever is smaller wins.
        headroom_kwh = (self.soc_max - self.soc) * self.capacity_kwh
        # Account for charging losses: more goes in than gets stored
        max_by_energy = headroom_kwh / (self.eff_charge * dt_hours)
        return float(np.clip(min(self.power_kw, max_by_energy), 0.0, None))

    def available_discharge_kw(self, dt_hours=1.0):
        """Maximum discharging power the battery can deliver this step."""
        usable_kwh = (self.soc - self.soc_min) * self.capacity_kwh
        # Account for discharge losses: less comes out than was stored
        max_by_energy = usable_kwh * self.eff_discharge / dt_hours
        return float(np.clip(min(self.power_kw, max_by_energy), 0.0, None))

    def step(self, power_kw, dt_hours=1.0):
        """
        Apply a charge or discharge command for one time step.

        Positive power_kw charges the battery, negative discharges it.
        The command is clipped to whatever the battery can physically do,
        so the caller can never drive the state of charge out of bounds.

        Returns the power actually delivered or absorbed at the terminals.
        """
        # This is the one place in the whole project where a controller's
        # wish and physical reality meet. It does not matter whether the
        # command came from the simple rule based controller, the linear
        # program, or the trained model, it all funnels through here and
        # gets clipped the same way, so none of them can ever cheat by
        # asking for more than the hardware allows.
        if power_kw > 0:
            actual = min(power_kw, self.available_charge_kw(dt_hours))
            stored_kwh = actual * self.eff_charge * dt_hours
            self.soc += stored_kwh / self.capacity_kwh
        elif power_kw < 0:
            actual = -min(-power_kw, self.available_discharge_kw(dt_hours))
            drawn_kwh = (-actual) * dt_hours / self.eff_discharge
            self.soc -= drawn_kwh / self.capacity_kwh
        else:
            actual = 0.0

        # Belt and braces: the two branches above should already keep
        # soc inside bounds, but I clip again here so a rounding error
        # can never sneak the state of charge outside its allowed range.
        self.soc = float(np.clip(self.soc, self.soc_min, self.soc_max))
        self.total_throughput_kwh += abs(actual) * dt_hours

        return actual


# ----------------------------------------------------------------------
# Rule based controller: the white box baseline
# ----------------------------------------------------------------------
# This is meant to represent what a competent engineer would actually
# write without reaching for machine learning: a short, defensible
# priority list. I deliberately did not tune this to be clever, since
# the whole point of the study is to measure how much a learned policy
# beats a sensible but simple one, not to see how far I could push hand
# written rules.

def rule_based_controller(net_power_kw, price, hour, battery,
                          price_high_threshold, price_low_threshold):
    """
    Decide the battery command for one hour using fixed engineering rules.

    Priority order:
        1. Surplus solar always charges the battery before it is exported.
        2. During expensive hours, discharge to cover the facility load.
        3. During very cheap hours, charge from the grid for later use.
        4. Otherwise stay idle.

    The controller sees only the current hour. It cannot anticipate that
    a cheap hour is about to be followed by an expensive one.
    """
    if net_power_kw > 0:
        # Surplus solar available, store as much of it as possible
        return min(net_power_kw, battery.available_charge_kw())

    deficit_kw = -net_power_kw

    if price >= price_high_threshold:
        # Expensive electricity, cover the deficit from storage
        return -min(deficit_kw, battery.available_discharge_kw())

    if price <= price_low_threshold and battery.soc < 0.80:
        # Cheap electricity, top up so the evening peak is covered. The
        # 0.6 factor and the 0.80 soc cap are just sensible defaults, not
        # tuned parameters, this really is meant to be the "obvious"
        # policy rather than an optimised one.
        return min(battery.power_kw * 0.6, battery.available_charge_kw())

    return 0.0


# ----------------------------------------------------------------------
# Simulation engine
# ----------------------------------------------------------------------

def simulate(df, battery, controller_fn, config, label="controller"):
    """
    Run an hourly simulation of the microgrid over the whole dataset.

    The controller function receives the current conditions and returns a
    battery power command. The energy balance, grid exchange and cost are
    then settled for that hour.

    Returns a DataFrame with one row per hour describing what happened.
    """
    battery.reset()

    price_high = df["grid_price_eur_kwh"].quantile(0.70)
    price_low = df["grid_price_eur_kwh"].quantile(0.30)

    grid_import_limit = config["grid_import_limit_kw"]
    grid_export_limit = config["grid_export_limit_kw"]
    export_tariff_ratio = 0.35   # export earns a fraction of the import price

    records = []

    for timestamp, row in df.iterrows():
        net_kw = row["net_power_kw"]
        price = row["grid_price_eur_kwh"]

        command_kw = controller_fn(
            net_power_kw=net_kw,
            price=price,
            hour=row["hour"],
            battery=battery,
            price_high_threshold=price_high,
            price_low_threshold=price_low,
        )

        # Grid connection interlock.
        #
        # A real installation has a protection scheme that prevents the
        # battery from pushing the connection past its rated capacity.
        # Charging adds to import, so it is capped by the headroom left
        # after the facility load is served. Discharging adds to export
        # when there is already a solar surplus, so it is capped the
        # same way at the export limit.
        #
        # This is enforced here rather than inside each controller so
        # that every strategy is held to the same physical constraint.
        if command_kw > 0:
            charge_headroom = grid_import_limit + net_kw
            command_kw = min(command_kw, max(0.0, charge_headroom))
        elif command_kw < 0:
            discharge_headroom = net_kw - grid_export_limit
            command_kw = max(command_kw, min(0.0, discharge_headroom))

        soc_before = battery.soc
        battery_kw = battery.step(command_kw, dt_hours=1.0)

        # Settle the energy balance at the point of common coupling.
        # Positive residual means the site needs power from the grid.
        residual_kw = -net_kw + battery_kw

        if residual_kw >= 0:
            grid_import_kw = min(residual_kw, grid_import_limit)
            grid_export_kw = 0.0
            unserved_kw = residual_kw - grid_import_kw
        else:
            grid_import_kw = 0.0
            grid_export_kw = min(-residual_kw, grid_export_limit)
            unserved_kw = 0.0

        cost_eur = (grid_import_kw * price
                    - grid_export_kw * price * export_tariff_ratio)

        records.append({
            "timestamp": timestamp,
            "pv_generation_kw": row["pv_generation_kw"],
            "facility_load_kw": row["facility_load_kw"],
            "grid_price_eur_kwh": price,
            "battery_power_kw": battery_kw,
            "soc_before": soc_before,
            "soc_after": battery.soc,
            "grid_import_kw": grid_import_kw,
            "grid_export_kw": grid_export_kw,
            "unserved_kw": unserved_kw,
            "cost_eur": cost_eur,
        })

    result = pd.DataFrame(records).set_index("timestamp")
    result.attrs["label"] = label
    result.attrs["capacity_kwh"] = battery.capacity_kwh
    return result


def summarise(result, label=None, capacity_kwh=None):
    """Produce the headline performance figures for one simulation run."""
    label = label or result.attrs.get("label", "controller")
    capacity_kwh = capacity_kwh or result.attrs.get("capacity_kwh", 800.0)

    total_cost = result["cost_eur"].sum()
    total_import = result["grid_import_kw"].sum()
    total_export = result["grid_export_kw"].sum()
    total_load = result["facility_load_kw"].sum()
    total_pv = result["pv_generation_kw"].sum()

    # Self consumption: the share of solar used on site rather than exported
    self_consumed = total_pv - total_export
    self_consumption_rate = 100.0 * self_consumed / total_pv if total_pv else 0.0

    # Self sufficiency: the share of demand met without importing
    self_sufficiency = 100.0 * (total_load - total_import) / total_load

    throughput = result["battery_power_kw"].abs().sum()
    equivalent_cycles = throughput / 2.0 / capacity_kwh   # charge plus discharge

    return {
        "controller": label,
        "annual_cost_eur": round(total_cost, 2),
        "grid_import_kwh": round(total_import, 1),
        "grid_export_kwh": round(total_export, 1),
        "self_consumption_pct": round(self_consumption_rate, 2),
        "self_sufficiency_pct": round(self_sufficiency, 2),
        "battery_throughput_kwh": round(throughput, 1),
        "equivalent_full_cycles": round(equivalent_cycles, 1),
        "unserved_energy_kwh": round(result["unserved_kw"].sum(), 2),
    }


if __name__ == "__main__":
    from data_generation import generate_microgrid_dataset, CONFIG

    data = generate_microgrid_dataset()

    battery = BatteryModel(
        capacity_kwh=CONFIG["battery_capacity_kwh"],
        power_kw=CONFIG["battery_power_kw"],
        eff_charge=CONFIG["battery_efficiency_charge"],
        eff_discharge=CONFIG["battery_efficiency_discharge"],
        soc_min=CONFIG["soc_min"],
        soc_max=CONFIG["soc_max"],
        soc_initial=CONFIG["soc_initial"],
    )

    rule_result = simulate(data, battery, rule_based_controller,
                           CONFIG, label="rule_based")

    import json
    print(json.dumps(summarise(rule_result), indent=2))
