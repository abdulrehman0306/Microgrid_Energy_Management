"""
Optimal Benchmark and Machine Learning Controller
==================================================
This module contains the two remaining controllers in the study.

The optimal controller solves a single linear program over the entire
period being evaluated, assuming perfect knowledge of solar generation,
load and prices throughout. It is not implementable in reality because
the future is not known, but it establishes the theoretical minimum cost
and therefore tells us how much room for improvement the rule based
controller actually leaves.

An earlier version of this module solved the linear program one day at a
time, carrying an assumed state of charge forward from each day's own
solution to the next. That approach had a real flaw: a single day's
objective only prices that day's import and export cost, so it has no
reason to value energy left in the battery at midnight. With multiple
equally cheap ways to end the day, the solver had no incentive to prefer
one final state of charge over another, and in practice it consistently
drifted towards emptying the battery by the last hour purely as an
artefact of solver tie breaking rather than because that was genuinely
optimal. The state of charge assumed by that day-to-day bookkeeping then
disagreed with the state of charge the physical simulator actually
reached, which made a handful of the resulting commands infeasible when
replayed. Solving the whole evaluation period as one linear program with
the state of charge as an explicit, continuously linked variable removes
the artefact entirely: the value of energy at any hour is set by every
opportunity that follows it, not reset to zero at midnight.

The machine learning controller is trained to imitate the optimal policy
using only information that would genuinely be available at decision
time: the current conditions, recent history and a short term forecast.
This is the practical contribution, since it recovers a large share of
the optimal benefit without needing to see the future.

Author: Hafiz Abdul Rehman
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ----------------------------------------------------------------------
# Optimal controller: one linear program over the whole period
# ----------------------------------------------------------------------

def solve_optimal_period(net_power, price, soc_start, config,
                         export_tariff_ratio=0.35):
    """
    Find the least cost battery schedule for an entire period at once.

    Decision variables for each of the n hours: charge power, discharge
    power, grid import, grid export, curtailment, and the state of charge
    itself. Curtailment represents solar output spilled because neither
    the battery nor the export connection can absorb it at that moment,
    exactly as a real inverter curtails production it has nowhere to
    send. Without it the problem can become infeasible on days when
    generation genuinely exceeds the site's total absorption capacity,
    since there would be no variable left free to make the energy
    balance close. Treating the state of charge as an explicit variable
    linked hour to hour by an equality constraint, with soc_min and
    soc_max enforced as simple variable bounds, means the value of
    stored energy at any hour is determined by every future hour that
    can use it. There is no artificial reset at day boundaries.

    Uses a sparse constraint matrix since the problem can span an entire
    year at hourly resolution.
    """
    n = len(net_power)

    cap = config["battery_capacity_kwh"]
    p_max = config["battery_power_kw"]
    eff_c = config["battery_efficiency_charge"]
    eff_d = config["battery_efficiency_discharge"]
    soc_min = config["soc_min"]
    soc_max = config["soc_max"]

    # Variable layout: [charge(n), discharge(n), import(n), export(n),
    #                    curtail(n), soc(n)]
    i_ch, i_dis, i_imp, i_exp, i_cur, i_soc = 0, n, 2*n, 3*n, 4*n, 5*n
    n_vars = 6 * n

    c = np.zeros(n_vars)
    c[i_imp:i_imp + n] = price
    c[i_exp:i_exp + n] = -price * export_tariff_ratio
    # Curtailment costs nothing directly, but it is never preferred over
    # a paid export or a useful charge because those either earn money
    # or save a future cost, so the solver only spills what it has to.

    rows, cols, data = [], [], []
    b_eq = np.zeros(2 * n)

    # Energy balance at every hour:
    #   charge - discharge - import + export + curtail = net_power
    for t in range(n):
        r = t
        rows += [r, r, r, r, r]
        cols += [i_ch + t, i_dis + t, i_imp + t, i_exp + t, i_cur + t]
        data += [1.0, -1.0, -1.0, 1.0, 1.0]
        b_eq[r] = net_power[t]

    # State of charge dynamics, linking every hour to the next:
    #   soc[t] = soc[t-1] + (charge[t]*eff_c - discharge[t]/eff_d) / cap
    # with soc[-1] taken as the given starting state of charge.
    for t in range(n):
        r = n + t
        rows += [r, r, r]
        cols += [i_soc + t, i_ch + t, i_dis + t]
        data += [1.0, -eff_c / cap, (1.0 / eff_d) / cap]
        if t > 0:
            rows.append(r)
            cols.append(i_soc + t - 1)
            data.append(-1.0)
            b_eq[r] = 0.0
        else:
            b_eq[r] = soc_start

    A_eq = sparse.csr_matrix((data, (rows, cols)), shape=(2 * n, n_vars))

    bounds = (
        [(0, p_max)] * n
        + [(0, p_max)] * n
        + [(0, config["grid_import_limit_kw"])] * n
        + [(0, config["grid_export_limit_kw"])] * n
        + [(0, None)] * n                                    # curtailment
        + [(soc_min, soc_max)] * n
    )

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success:
        raise RuntimeError(f"Optimal schedule failed to solve: {res.message}")

    charge = res.x[i_ch:i_ch + n]
    discharge = res.x[i_dis:i_dis + n]
    battery_kw = charge - discharge
    soc_trace = res.x[i_soc:i_soc + n]
    curtailed_kw = res.x[i_cur:i_cur + n]

    return battery_kw, soc_trace, curtailed_kw


def generate_optimal_schedule(df, config, soc_start=None):
    """
    Solve the optimal battery schedule for every hour in df as a single
    linear program, so the state of charge is continuously consistent
    from the first hour to the last with no artificial reset.
    """
    if soc_start is None:
        soc_start = config["soc_initial"]

    battery_kw, soc_trace, curtailed_kw = solve_optimal_period(
        df["net_power_kw"].values,
        df["grid_price_eur_kwh"].values,
        soc_start,
        config,
    )
    return battery_kw


# ----------------------------------------------------------------------
# Feature engineering for the learned controller
# ----------------------------------------------------------------------
# The rule here that I kept coming back to while building this: every
# column has to be something the controller could plausibly know at the
# moment it makes a decision. Nothing sneaks in information from further
# ahead than a genuine day ahead forecast would give a real site. That
# is also why there is a whole leakage test for this in the project,
# because it would be very easy to accidentally get this wrong.

def build_features(df):
    """
    Construct the inputs available to a controller operating in real time.

    Nothing here uses information from beyond the current decision point
    except the short horizon forecast columns, which represent a day ahead
    solar and price forecast of the kind a real site would receive.
    """
    X = pd.DataFrame(index=df.index)

    # Current conditions
    X["pv_generation_kw"] = df["pv_generation_kw"]
    X["facility_load_kw"] = df["facility_load_kw"]
    X["net_power_kw"] = df["net_power_kw"]
    X["grid_price_eur_kwh"] = df["grid_price_eur_kwh"]
    X["ambient_temp_c"] = df["ambient_temp_c"]

    # Calendar context, encoded cyclically so midnight sits next to 23:00.
    # A plain integer hour would tell the model that hour 23 and hour 0
    # are as far apart as possible, which is exactly wrong.
    X["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    X["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    X["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    X["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    X["is_weekend"] = df["is_weekend"]

    # Recent history, which tells the model what the day has done so far
    X["net_power_lag_1h"] = df["net_power_kw"].shift(1)
    X["net_power_lag_2h"] = df["net_power_kw"].shift(2)
    X["price_lag_1h"] = df["grid_price_eur_kwh"].shift(1)
    X["net_power_rolling_6h"] = df["net_power_kw"].rolling(6).mean()
    X["price_rolling_24h"] = df["grid_price_eur_kwh"].rolling(24).mean()

    # Day ahead forecast information. These are the only columns that
    # look forward at all, and only six hours forward at that, which is
    # a modest, realistic forecast horizon rather than the model somehow
    # knowing the whole rest of the day.
    X["price_next_1h"] = df["grid_price_eur_kwh"].shift(-1)
    X["price_next_3h"] = df["grid_price_eur_kwh"].shift(-3)
    X["net_power_next_1h"] = df["net_power_kw"].shift(-1)
    X["net_power_next_3h"] = df["net_power_kw"].shift(-3)
    X["price_forecast_min_6h"] = (
        df["grid_price_eur_kwh"].shift(-6).rolling(6).min())
    X["price_forecast_max_6h"] = (
        df["grid_price_eur_kwh"].shift(-6).rolling(6).max())
    X["surplus_forecast_6h"] = (
        df["net_power_kw"].clip(lower=0).shift(-6).rolling(6).sum())

    # How the current price compares to the rest of the day. This turned
    # out to be the single most useful feature by a wide margin, which
    # makes intuitive sense: storage arbitrage is fundamentally about
    # knowing whether right now is relatively cheap or expensive, not
    # about the absolute price level.
    daily_mean = df.groupby(df.index.normalize())["grid_price_eur_kwh"] \
        .transform("mean")
    X["price_vs_daily_mean"] = df["grid_price_eur_kwh"] - daily_mean

    return X


# ----------------------------------------------------------------------
# Learned controller
# ----------------------------------------------------------------------
# Gradient boosting was not the first thing I reached for by default, it
# is just a solid, fast, well behaved regressor that does not need much
# tuning to get a reasonable result, and it comes with a built in feature
# importance readout which was genuinely useful for sanity checking that
# the model had learned something sensible rather than an artefact.

class MLController:
    """
    A gradient boosted regressor trained to reproduce the optimal battery
    command from causally available features.

    At run time the raw prediction is clipped to whatever the battery can
    physically deliver, so the learned policy can never violate the
    physical constraints of the asset even if the model extrapolates.
    """

    def __init__(self, **kwargs):
        # These hyperparameters were not swept exhaustively, they are a
        # reasonable starting point (moderate depth, a fairly low
        # learning rate with a few hundred trees, some row subsampling
        # to fight overfitting) that turned out to work well enough that
        # I did not feel the need to chase a smaller improvement at the
        # cost of a much longer write up.
        params = dict(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            random_state=42,
        )
        params.update(kwargs)
        self.model = GradientBoostingRegressor(**params)
        self.feature_names = None
        self.fill_values = None

    def fit(self, X, y):
        # A few of the lag and forecast features are undefined for the
        # very first or very last few hours of a period, since there is
        # nothing to look back or forward to yet. Filling those with the
        # training median is a simple, defensible choice rather than
        # dropping rows and losing data.
        self.feature_names = list(X.columns)
        self.fill_values = X.median()
        X_clean = X.fillna(self.fill_values)
        self.model.fit(X_clean, y)
        return self

    def predict(self, X):
        X_clean = X[self.feature_names].fillna(self.fill_values)
        return self.model.predict(X_clean)

    def evaluate(self, X, y):
        pred = self.predict(X)
        return {
            "mae_kw": round(mean_absolute_error(y, pred), 2),
            "r2": round(r2_score(y, pred), 4),
        }

    def feature_importance(self):
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)


def make_ml_controller_fn(predictions, index):
    """
    Wrap precomputed model predictions into the controller interface used
    by the simulation engine, clipping each command to the battery limits.
    """
    # The simulator expects to call a controller function hour by hour,
    # but it is far more efficient to run the trained model once over the
    # whole test set and hand back predictions in bulk. This little
    # wrapper bridges the two: it just walks through the precomputed
    # predictions in order and hands one back each time it is called,
    # while still enforcing the same battery limits every other
    # controller has to respect.
    lookup = pd.Series(predictions, index=index)
    state = {"position": 0}
    timestamps = list(index)

    def controller_fn(net_power_kw, price, hour, battery,
                      price_high_threshold, price_low_threshold):
        timestamp = timestamps[state["position"]]
        state["position"] += 1
        command = float(lookup.loc[timestamp])

        if command > 0:
            return min(command, battery.available_charge_kw())
        if command < 0:
            return -min(-command, battery.available_discharge_kw())
        return 0.0

    controller_fn.reset = lambda: state.update({"position": 0})
    return controller_fn


# ----------------------------------------------------------------------
# Baseline with no storage at all
# ----------------------------------------------------------------------

def no_battery_controller(net_power_kw, price, hour, battery,
                          price_high_threshold, price_low_threshold):
    """Reference case: solar feeds the site directly, no storage."""
    return 0.0
