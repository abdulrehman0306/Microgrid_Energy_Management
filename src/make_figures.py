"""
Figure Generation
=================
Produces the visual results for the microgrid energy management study.

Most of what is below is fairly mechanical matplotlib setup, so I have
not commented every axis call. Where it matters is the choice of what to
plot, and figure 3 (the dispatch comparison) is really the one that
carries the argument of the whole project: it is the single chart that
shows *why* the learned controller beats the rule based one, not just
that it does.

Author: Hafiz Abdul Rehman
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NAVY = "#1F4E79"
ORANGE = "#E8871A"
GREEN = "#2E8B57"
RED = "#C0392B"
GREY = "#7F8C8D"
FIG = "../results/figures"


def load():
    df = pd.read_csv("../data/microgrid_dataset.csv",
                     index_col=0, parse_dates=True)
    summary = pd.read_csv("../results/controller_comparison.csv")
    sims = {
        name: pd.read_csv(f"../results/simulation_{name}.csv",
                          index_col=0, parse_dates=True)
        for name in ["no_battery", "rule_based", "ml", "optimal"]
    }
    importance = pd.read_csv("../results/feature_importance.csv",
                             index_col=0).squeeze("columns")
    return df, summary, sims, importance


# ----------------------------------------------------------------------

def fig_system_profiles(df):
    """Typical summer and winter day showing generation against demand."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    for ax, day, title in [
        (axes[0], "2024-06-21", "Summer day, 21 June"),
        (axes[1], "2024-12-15", "Winter day, 15 December"),
    ]:
        d = df.loc[day]
        hours = d.index.hour
        ax.fill_between(hours, 0, d["pv_generation_kw"], color=ORANGE,
                        alpha=0.55, label="Solar generation")
        ax.plot(hours, d["facility_load_kw"], color=NAVY, lw=2.2,
                label="Facility load")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Power (kW)")
        ax.set_xlim(0, 23)
        ax.set_ylim(0, 700)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Solar generation against facility demand",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIG}/01_system_profiles.png", bbox_inches="tight")
    plt.close(fig)


def fig_price_pattern(df):
    """Average daily price shape, which is what makes storage valuable."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    hourly = df.groupby("hour")["grid_price_eur_kwh"].agg(
        ["mean", lambda s: s.quantile(0.15), lambda s: s.quantile(0.85)])
    hourly.columns = ["mean", "p15", "p85"]

    ax = axes[0]
    ax.fill_between(hourly.index, hourly["p15"], hourly["p85"],
                    color=NAVY, alpha=0.18, label="15th to 85th percentile")
    ax.plot(hourly.index, hourly["mean"], color=NAVY, lw=2.4,
            label="Mean price")
    ax.set_title("Average electricity price by hour", fontweight="bold")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Price (EUR/kWh)")
    ax.set_xlim(0, 23)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    monthly = df.groupby("month")["grid_price_eur_kwh"].mean()
    ax.bar(monthly.index, monthly.values, color=NAVY, alpha=0.8)
    ax.set_title("Average price by month", fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Price (EUR/kWh)")
    ax.set_xticks(range(1, 13))

    fig.tight_layout()
    fig.savefig(f"{FIG}/02_price_patterns.png", bbox_inches="tight")
    plt.close(fig)


def fig_dispatch_comparison(sims):
    """Three days of operation under each controller."""
    # I picked mid September deliberately rather than a random window,
    # since it is early enough in the test period that the model has not
    # had time to adapt to anything unusual, and it has a normal mix of
    # sunny and less sunny hours. Three stacked panels sharing the same
    # x axis makes the comparison direct: same days, same weather, same
    # prices, only the controller differs.
    window = slice("2024-09-16", "2024-09-18")
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    panels = [
        ("rule_based", "Rule based controller", axes[0]),
        ("ml", "Machine learning controller", axes[1]),
        ("optimal", "Optimal, perfect foresight", axes[2]),
    ]

    for key, title, ax in panels:
        d = sims[key].loc[window]
        ax.fill_between(d.index, 0, d["pv_generation_kw"], color=ORANGE,
                        alpha=0.45, label="Solar")
        ax.plot(d.index, d["facility_load_kw"], color=NAVY, lw=1.6,
                label="Load")
        ax.bar(d.index, d["battery_power_kw"], width=0.035,
               color=np.where(d["battery_power_kw"] >= 0, GREEN, RED),
               alpha=0.85, label="Battery (green charge, red discharge)")
        ax.axhline(0, color="black", lw=0.7)
        ax.set_ylabel("Power (kW)")
        ax.set_title(title, fontweight="bold", loc="left")
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")

        ax2 = ax.twinx()
        ax2.plot(d.index, d["grid_price_eur_kwh"], color=GREY, lw=1.3,
                 ls="--", alpha=0.8)
        ax2.set_ylabel("Price (EUR/kWh)", color=GREY, fontsize=9)
        ax2.tick_params(axis="y", labelcolor=GREY, labelsize=8)
        ax2.grid(False)

    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:00"))
    fig.suptitle("Battery dispatch over three days, mid September",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIG}/03_dispatch_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_soc_traces(sims):
    """State of charge behaviour of each controller over one week."""
    window = slice("2024-09-16", "2024-09-22")
    fig, ax = plt.subplots(figsize=(13, 4.2))

    for key, label, colour in [
        ("rule_based", "Rule based", NAVY),
        ("ml", "Machine learning", GREEN),
        ("optimal", "Optimal", ORANGE),
    ]:
        d = sims[key].loc[window]
        ax.plot(d.index, d["soc_after"] * 100, label=label, lw=1.9,
                color=colour)

    ax.axhline(95, color=GREY, ls=":", lw=1)
    ax.axhline(15, color=GREY, ls=":", lw=1)
    ax.text(sims["ml"].loc[window].index[2], 96, "Upper limit 95%",
            fontsize=8, color=GREY)
    ax.text(sims["ml"].loc[window].index[2], 9, "Lower limit 15%",
            fontsize=8, color=GREY)

    ax.set_ylabel("State of charge (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Battery state of charge over one week",
                 fontweight="bold")
    ax.legend(frameon=False, ncol=3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    fig.tight_layout()
    fig.savefig(f"{FIG}/04_state_of_charge.png", bbox_inches="tight")
    plt.close(fig)


def fig_results(summary):
    """Headline cost and performance comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    order = ["No battery", "Rule based", "Machine learning",
             "Optimal (perfect foresight)"]
    s = summary.set_index("controller").loc[order]
    labels = ["No\nbattery", "Rule\nbased", "Machine\nlearning", "Optimal"]
    colours = [GREY, NAVY, GREEN, ORANGE]

    ax = axes[0]
    bars = ax.bar(labels, s["annual_cost_eur"], color=colours, alpha=0.88)
    ax.set_ylabel("Electricity cost (EUR)")
    ax.set_title("Cost over the test period", fontweight="bold")
    ax.set_ylim(0, s["annual_cost_eur"].max() * 1.18)
    for b, v in zip(bars, s["annual_cost_eur"]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02,
                f"{v:,.0f}", ha="center", fontsize=9, fontweight="bold")

    ax = axes[1]
    bars = ax.bar(labels, s["saving_pct"], color=colours, alpha=0.88)
    ax.set_ylabel("Saving against no battery (%)")
    ax.set_title("Relative saving", fontweight="bold")
    ax.set_ylim(0, s["saving_pct"].max() * 1.22)
    for b, v in zip(bars, s["saving_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3,
                f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    ax = axes[2]
    bars = ax.bar(labels, s["self_consumption_pct"], color=colours, alpha=0.88)
    ax.set_ylabel("Solar self consumption (%)")
    ax.set_title("Share of solar used on site", fontweight="bold")
    ax.set_ylim(85, 100)
    for b, v in zip(bars, s["self_consumption_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25,
                f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{FIG}/05_results_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_gap_closed(summary):
    """How much of the achievable benefit the learned policy recovers."""
    s = summary.set_index("controller")
    rule = s.loc["Rule based", "saving_vs_no_battery_eur"]
    ml = s.loc["Machine learning", "saving_vs_no_battery_eur"]
    opt = s.loc["Optimal (perfect foresight)", "saving_vs_no_battery_eur"]

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.barh(["Saving"], [rule], color=NAVY, alpha=0.9,
            label=f"Rule based, {rule:,.0f} EUR")
    ax.barh(["Saving"], [ml - rule], left=[rule], color=GREEN, alpha=0.9,
            label=f"Added by machine learning, {ml - rule:,.0f} EUR")
    ax.barh(["Saving"], [opt - ml], left=[ml], color=ORANGE, alpha=0.55,
            label=f"Remaining gap to optimal, {opt - ml:,.0f} EUR")

    ax.set_xlabel("Cost saving against the no battery case (EUR)")
    ax.set_title(
        f"The learned controller captures "
        f"{100 * (ml - rule) / (opt - rule):.0f}% of the benefit "
        f"the rule based policy leaves on the table",
        fontweight="bold", fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(f"{FIG}/06_optimality_gap.png", bbox_inches="tight")
    plt.close(fig)


def fig_feature_importance(importance):
    """Which inputs the learned controller relies on."""
    top = importance.head(14).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(top.index, top.values * 100, color=NAVY, alpha=0.85)
    ax.set_xlabel("Relative importance (%)")
    ax.set_title("What drives the learned control policy", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG}/07_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def fig_prediction_quality(df, sims):
    """How closely the learned policy tracks the optimal commands."""
    d = sims["ml"].loc["2024-09-01":]
    optimal = sims["optimal"].loc["2024-09-01":, "battery_power_kw"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

    ax = axes[0]
    ax.scatter(optimal, d["battery_power_kw"], s=5, alpha=0.25, color=NAVY)
    lim = max(abs(optimal).max(), abs(d["battery_power_kw"]).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=RED, ls="--", lw=1.4,
            label="Perfect agreement")
    ax.set_xlabel("Optimal command (kW)")
    ax.set_ylabel("Learned command (kW)")
    ax.set_title("Learned against optimal battery command",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    residual = d["battery_power_kw"] - optimal
    ax.hist(residual, bins=60, color=NAVY, alpha=0.8)
    ax.axvline(0, color=RED, ls="--", lw=1.4)
    ax.set_xlabel("Deviation from optimal (kW)")
    ax.set_ylabel("Number of hours")
    ax.set_title(f"Command error, mean absolute {residual.abs().mean():.1f} kW",
                 fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{FIG}/08_prediction_quality.png", bbox_inches="tight")
    plt.close(fig)


def main():
    df, summary, sims, importance = load()
    fig_system_profiles(df)
    fig_price_pattern(df)
    fig_dispatch_comparison(sims)
    fig_soc_traces(sims)
    fig_results(summary)
    fig_gap_closed(summary)
    fig_feature_importance(importance)
    fig_prediction_quality(df, sims)
    print("All figures written to results/figures")


if __name__ == "__main__":
    main()
