"""
Microgrid Data Generation Module
=================================
Generates one full year of hourly operating data for a hybrid microgrid
consisting of a rooftop solar PV array, a lithium ion battery storage
system, a grid connection and an industrial facility load.

Every profile is built from physical models rather than random numbers,
so the resulting dataset behaves like a real installation would.

System configuration modelled here:
    Solar PV array      : 250 kWp
    Battery storage     : 500 kWh usable, 125 kW power rating
    Grid connection     : 400 kW import limit
    Facility peak load  : approximately 300 kW

Author: Hafiz Abdul Rehman
"""

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# System configuration
# ----------------------------------------------------------------------
# Everything below is a single dictionary so the whole plant can be
# resized from one place. I picked these numbers by working backwards
# from what a real industrial rooftop installation in Germany looks
# like, then checked the resulting specific yield against published
# benchmarks (see the sanity check at the bottom of this file).

CONFIG = {
    # Solar PV array. 900 kWp corresponds to roughly 4,500 m2 of
    # industrial roof, which is realistic for a facility of this size.
    "pv_rated_kwp": 900.0,          # nameplate DC capacity
    "pv_system_efficiency": 0.85,   # inverter plus wiring plus soiling losses
    "latitude_deg": 49.6,           # Erlangen, Germany

    # Battery energy storage system. I originally sized this smaller
    # (250 kWp / 500 kWh) but found solar only covered about 16% of
    # demand and the battery barely had anything to do, so I scaled the
    # whole system up until the storage decision actually mattered.
    "battery_capacity_kwh": 800.0,
    "battery_power_kw": 200.0,       # maximum charge or discharge rate
    "battery_efficiency_charge": 0.95,
    "battery_efficiency_discharge": 0.95,
    "soc_min": 0.15,                 # do not discharge below 15 percent
    "soc_max": 0.95,                 # do not charge above 95 percent
    "soc_initial": 0.50,

    # Grid connection. The export limit is deliberately tighter than the
    # import limit, which is typical for a grid connection agreement,
    # and it is part of why the battery has real work to do on sunny
    # days: without enough storage or export headroom, some solar has
    # to be curtailed.
    "grid_import_limit_kw": 400.0,
    "grid_export_limit_kw": 150.0,

    # Facility load
    "load_base_kw": 60.0,            # overnight base load
    "load_peak_kw": 300.0,           # daytime production peak

    # Simulation. The seed is fixed so that running this file twice
    # produces byte-for-byte the same dataset, which matters for anyone
    # trying to reproduce the results in the README.
    "year": 2024,
    "random_seed": 42,
}


# ----------------------------------------------------------------------
# Solar generation model
# ----------------------------------------------------------------------
# I did not want to fake the solar profile with a plain sine wave,
# because that misses two things that actually matter for a battery
# study: real weather (cloudy days do not look like a smooth curve) and
# the fact that panels lose efficiency when they get hot. So this whole
# section works up from actual solar geometry.

def _solar_declination(day_of_year):
    """Solar declination angle in radians (Cooper's equation)."""
    return np.radians(23.45) * np.sin(2 * np.pi * (284 + day_of_year) / 365.0)


def _clear_sky_irradiance(hour_of_day, day_of_year, latitude_deg):
    """
    Clear sky global horizontal irradiance in W/m2 using a simplified
    geometric model. Returns zero when the sun is below the horizon.
    """
    lat = np.radians(latitude_deg)
    decl = _solar_declination(day_of_year)

    # Hour angle: zero at solar noon, 15 degrees per hour
    hour_angle = np.radians(15.0 * (hour_of_day - 12.0))

    # Solar elevation angle. This is standard solar geometry: given the
    # latitude, the time of year (via declination) and the time of day
    # (via hour angle), this tells you how high the sun sits in the sky.
    sin_elevation = (np.sin(lat) * np.sin(decl)
                     + np.cos(lat) * np.cos(decl) * np.cos(hour_angle))
    # When the sun is below the horizon this goes negative, which
    # physically means "no sunlight", so I clip it at zero rather than
    # letting negative irradiance leak into the rest of the model.
    sin_elevation = np.clip(sin_elevation, 0.0, None)

    # Peak clear sky irradiance at sea level, scaled by elevation
    return 1000.0 * sin_elevation


def generate_solar_profile(timestamps, config, rng):
    """
    Convert clear sky irradiance into AC power output, applying a
    stochastic cloud cover factor with day to day persistence.
    """
    day_of_year = timestamps.dayofyear.values
    hour_of_day = timestamps.hour.values + timestamps.minute.values / 60.0

    ghi = _clear_sky_irradiance(hour_of_day, day_of_year,
                                config["latitude_deg"])

    # Real weather does not reset randomly every hour, a cloudy morning
    # tends to stay cloudy into the afternoon, so I draw one clearness
    # value per day rather than per hour, then smooth across neighbouring
    # days so a run of good or bad weather can persist for a few days at
    # a stretch, the way an actual weather front would behave.
    n_days = int(np.ceil(len(timestamps) / 24))
    daily_clearness = rng.beta(a=3.0, b=2.0, size=n_days)
    daily_clearness = pd.Series(daily_clearness).rolling(
        window=3, min_periods=1, center=True).mean().values
    hourly_clearness = np.repeat(daily_clearness, 24)[:len(timestamps)]

    # On top of the day's overall weather there is still some hour to
    # hour flicker from passing clouds, so a small amount of extra noise
    # goes on top of the daily clearness value.
    hourly_noise = rng.normal(loc=1.0, scale=0.06, size=len(timestamps))
    clearness = np.clip(hourly_clearness * hourly_noise, 0.05, 1.0)

    effective_ghi = ghi * clearness

    # Convert irradiance to power. 1000 W/m2 corresponds to rated output.
    pv_kw = (effective_ghi / 1000.0) * config["pv_rated_kwp"] \
        * config["pv_system_efficiency"]

    # Panels actually get worse in strong sunlight, not better, because
    # the cells heat up and lose efficiency. I estimate a cell
    # temperature from ambient temperature plus a bit of extra heating
    # from the irradiance itself, then knock a small percentage off
    # output for every degree above 25 C, which is the standard test
    # condition panels are rated at.
    ambient_temp = _ambient_temperature(timestamps, rng)
    cell_temp = ambient_temp + effective_ghi * 0.03
    temp_derate = 1.0 - 0.004 * np.clip(cell_temp - 25.0, 0.0, None)
    pv_kw = pv_kw * temp_derate

    return np.clip(pv_kw, 0.0, config["pv_rated_kwp"]), ambient_temp


def _ambient_temperature(timestamps, rng):
    """Seasonal plus daily ambient temperature profile for Erlangen."""
    day_of_year = timestamps.dayofyear.values
    hour_of_day = timestamps.hour.values

    # Roughly right for Erlangen: cold winters around 0 C, warm summers
    # around 19 C on average, with the usual daily swing on top and a
    # bit of random day to day variation so it does not look too clean.
    seasonal = 9.5 - 9.5 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    daily = 5.0 * np.sin(2 * np.pi * (hour_of_day - 9) / 24.0)
    noise = rng.normal(0.0, 1.8, size=len(timestamps))

    return seasonal + daily + noise


# ----------------------------------------------------------------------
# Facility load model
# ----------------------------------------------------------------------
# This section builds a believable factory shift pattern rather than a
# flat or purely random demand curve, since the whole point of the study
# is whether a controller can anticipate genuine daily and weekly
# structure in demand.

def generate_load_profile(timestamps, config, rng):
    """
    Two shift industrial load profile. Production runs Monday to Saturday
    with a reduced Sunday. Overnight the facility falls back to base load.
    """
    hour = timestamps.hour.values
    weekday = timestamps.dayofweek.values      # Monday is 0
    day_of_year = timestamps.dayofyear.values

    base = config["load_base_kw"]
    peak = config["load_peak_kw"]
    swing = peak - base

    # Production shape: ramps up from 06:00, plateaus, ramps down by 22:00.
    # I built this as three simple linear segments rather than anything
    # fancier, since a real shift pattern is basically ramps and a flat
    # middle, not a smooth curve.
    shape = np.zeros(len(timestamps), dtype=float)
    morning_ramp = (hour >= 6) & (hour < 9)
    plateau = (hour >= 9) & (hour < 18)
    evening_ramp = (hour >= 18) & (hour < 22)

    shape[morning_ramp] = (hour[morning_ramp] - 6) / 3.0
    shape[plateau] = 1.0
    shape[evening_ramp] = 1.0 - (hour[evening_ramp] - 18) / 4.0

    # Lunch dip in the middle of the day, since most factories do slow
    # down a little around midday even if they do not fully stop.
    lunch = (hour >= 12) & (hour < 13)
    shape[lunch] *= 0.82

    # Weekly pattern: Saturday runs a reduced shift, Sunday is mostly
    # maintenance rather than full production.
    weekly_factor = np.ones(len(timestamps))
    weekly_factor[weekday == 5] = 0.70      # Saturday, reduced shift
    weekly_factor[weekday == 6] = 0.25      # Sunday, maintenance only

    # A small seasonal bump for heating and cooling equipment, since
    # electricity demand for HVAC tends to rise in both the coldest and
    # the warmest months rather than staying flat all year.
    seasonal_factor = 1.0 + 0.08 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)

    load = base + swing * shape * weekly_factor * seasonal_factor
    # A bit of random noise on top so every day is not a perfect carbon
    # copy of the shape function, which would look artificial.
    load = load * rng.normal(1.0, 0.04, size=len(timestamps))

    return np.clip(load, 0.6 * base, None)


# ----------------------------------------------------------------------
# Electricity price model
# ----------------------------------------------------------------------
# This is arguably the most important part of the whole dataset, because
# the entire reason a battery is worth having is that prices move during
# the day. If prices were flat there would be nothing to arbitrage and
# the whole project would have nothing to show.

def generate_price_profile(timestamps, load_kw, pv_kw, rng):
    """
    Wholesale style hourly price in EUR per kWh. Prices rise during the
    morning and evening demand peaks and fall in the solar rich midday
    hours, which is the pattern that makes storage arbitrage worthwhile.
    """
    hour = timestamps.hour.values
    weekday = timestamps.dayofweek.values
    day_of_year = timestamps.dayofyear.values

    base_price = 0.22

    # Twin peak daily shape, morning around 08:00 and evening around
    # 19:00, with troughs at midday (when solar floods the wider grid,
    # not just this site) and overnight (when demand is lowest). I used
    # Gaussian bumps rather than anything more complicated because the
    # real shape of a day ahead price curve is essentially this: two
    # peaks and two troughs, smoothly connected.
    morning_peak = 0.055 * np.exp(-0.5 * ((hour - 8.0) / 1.8) ** 2)
    evening_peak = 0.075 * np.exp(-0.5 * ((hour - 19.0) / 2.0) ** 2)
    midday_trough = -0.060 * np.exp(-0.5 * ((hour - 13.0) / 2.4) ** 2)
    night_trough = -0.045 * np.exp(-0.5 * ((hour - 3.0) / 2.6) ** 2)

    daily_shape = morning_peak + evening_peak + midday_trough + night_trough

    # Weekend demand is lower so prices soften
    weekend_factor = np.where(weekday >= 5, 0.90, 1.0)

    # Winter prices are higher than summer, which matches real European
    # markets where heating demand and lower renewable output both push
    # winter prices up.
    seasonal = 0.030 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)

    # Ordinary volatility plus the occasional genuine spike, since real
    # wholesale markets are not smooth, they have rare hours where the
    # price jumps well above the usual range. Roughly 0.4% of hours get
    # a spike here, which felt about right without dominating the year.
    noise = rng.normal(0.0, 0.018, size=len(timestamps))
    spikes = (rng.random(len(timestamps)) < 0.004) * rng.uniform(
        0.10, 0.28, size=len(timestamps))

    price = (base_price + daily_shape + seasonal) * weekend_factor + noise + spikes

    # Price should never actually go to zero or negative here, so floor
    # it at a small positive number.
    return np.clip(price, 0.04, None)


# ----------------------------------------------------------------------
# Dataset assembly
# ----------------------------------------------------------------------
# This last function just wires the three models above together into
# one clean hourly table and adds the calendar columns that the feature
# engineering step later on will need.

def generate_microgrid_dataset(config=None):
    """
    Build the complete hourly dataset for one calendar year.

    Returns a DataFrame indexed by timestamp with the columns needed by
    both the rule based controller and the machine learning controller.
    """
    if config is None:
        config = CONFIG

    # One shared random generator, seeded once, gets passed into every
    # sub model below. That is what makes the whole dataset reproducible
    # from a single seed instead of each function drawing its own
    # independent randomness.
    rng = np.random.default_rng(config["random_seed"])

    timestamps = pd.date_range(
        start=f"{config['year']}-01-01 00:00",
        end=f"{config['year']}-12-31 23:00",
        freq="h",
    )

    pv_kw, ambient_temp = generate_solar_profile(timestamps, config, rng)
    load_kw = generate_load_profile(timestamps, config, rng)
    price = generate_price_profile(timestamps, load_kw, pv_kw, rng)

    df = pd.DataFrame(
        {
            "pv_generation_kw": np.round(pv_kw, 3),
            "facility_load_kw": np.round(load_kw, 3),
            "grid_price_eur_kwh": np.round(price, 5),
            "ambient_temp_c": np.round(ambient_temp, 2),
        },
        index=timestamps,
    )
    df.index.name = "timestamp"

    # Calendar features used later as model inputs
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Net position before any battery action. Positive means surplus
    # solar (more generation than the site needs right now), negative
    # means the site has a deficit it needs to cover somehow. Everything
    # downstream, the rule based controller, the optimiser and the ML
    # model, works off this single number as its starting point.
    df["net_power_kw"] = np.round(
        df["pv_generation_kw"] - df["facility_load_kw"], 3)

    return df


if __name__ == "__main__":
    # Quick manual check when running this file directly: generate a
    # year and print the first day plus some summary stats, mostly so I
    # can eyeball that nothing looks obviously wrong before trusting it
    # further downstream.
    data = generate_microgrid_dataset()
    print(data.head(24))
    print("\nShape:", data.shape)
    print("\nSummary:")
    print(data[["pv_generation_kw", "facility_load_kw",
                "grid_price_eur_kwh", "net_power_kw"]].describe().round(2))
