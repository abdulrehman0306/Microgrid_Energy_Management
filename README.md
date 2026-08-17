# Microgrid Energy Management: Learning a Battery Dispatch Policy

Comparing a hand written engineering control policy against a machine learning
policy trained to imitate mathematically optimal battery scheduling for an
industrial solar and storage installation.

**Headline result:** the learned controller reduced electricity cost by **13.1%**
against the no storage baseline, compared with **7.1%** for the rule based
policy, capturing **74.6% of the benefit** that the rule based approach leaves
unrealised.

---

## The problem

An industrial facility with rooftop solar and a battery has to decide, every
hour, how much to charge or discharge. The decision is not obvious because
three things pull in different directions: solar surplus should be stored
rather than exported at a poor tariff, electricity is far more expensive during
the evening peak than overnight, and the battery has limited energy and power.

The usual approach is a rule based controller. It works, it is easy to certify
and it never does anything surprising. But it only sees the current hour, so it
cannot prepare for what is coming. It will happily sit idle through the cheapest
hour of the night because nothing in the present conditions tells it that an
expensive morning is four hours away.

This project quantifies how much that limitation costs, and whether a learned
policy can recover it without needing to see the future.

---

## System modelled

| Component | Specification |
|---|---|
| Solar PV array | 900 kWp, roughly 4,500 m² of industrial roof |
| Battery storage | 800 kWh usable, 200 kW power rating, 95% one way efficiency |
| Grid connection | 400 kW import limit, 150 kW export limit |
| Facility load | Two shift industrial profile, 60 kW base to 300 kW peak |
| Location | Erlangen, Germany, latitude 49.6° N |
| Simulation period | Full year 2024 at hourly resolution, 8,784 steps |

Solar generation is built from a geometric clear sky model using solar
declination and hour angle, then reduced by a stochastic cloud cover factor with
day to day persistence and a panel temperature derating term. The resulting
specific yield is **925 kWh/kWp**, which sits inside the 900 to 1,050 range that
real German installations achieve. Solar covers 57% of annual demand and there
are 1,698 hours of surplus, so the storage decision genuinely matters.

![System profiles](results/figures/01_system_profiles.png)

Prices follow the twin peak shape of a real wholesale market, with a morning
peak, a deeper evening peak, a midday trough driven by solar and an overnight
trough. Occasional spikes are included because real markets have them.

![Price patterns](results/figures/02_price_patterns.png)

---

## The three controllers

**Rule based (the white box baseline).** Encodes the operating policy an engineer
would write by hand. Store surplus solar before exporting it, discharge when
electricity is expensive, charge from the grid when it is cheap, otherwise stay
idle. It sees only the current hour.

**Optimal (the theoretical benchmark).** Solves a single linear program over the
entire evaluation period assuming perfect knowledge of solar, load and prices for
every hour in it. State of charge is an explicit decision variable, linked hour
to hour by an equality constraint, with its allowed range enforced as a simple
variable bound rather than reconstructed after solving. This matters: an earlier
version of this benchmark solved one day at a time and re-derived the state of
charge afterwards, which meant a single day's objective had no reason to value
energy left in the battery at midnight, and the solver would arbitrarily drain it
as a side effect of having no preference between equally cheap endings. Solving
the whole period as one linked problem removes that artefact, since the value of
energy at any hour is now set by every opportunity that follows it. A curtailment
variable is included as well, since on the sunniest hours the site can generate
more than the battery and export limit combined can absorb, and the model needs
somewhere for that surplus to go, exactly as a real inverter would curtail it.
This is not implementable in reality, but it establishes the minimum achievable
cost and therefore reveals exactly how much the rule based policy leaves on the
table.

**Machine learning (the practical contribution).** A gradient boosted regressor
trained to reproduce the optimal command from information that would genuinely
be available at decision time: current conditions, recent history, cyclical
calendar features and a short horizon forecast. This is behavioural cloning of an
optimal policy. Every prediction is clipped to the battery's physical limits at
run time, so the learned policy cannot violate the asset constraints even if the
model extrapolates badly.

Training used January to August. **September to December was held out entirely**
and every number reported below comes from that unseen period.

---

## Results

| Controller | Cost (EUR) | Saving | Self consumption | Equivalent cycles |
|---|---:|---:|---:|---:|
| No battery | 79,474 | — | 92.1% | 0 |
| Rule based | 73,801 | 7.1% | 94.2% | 80 |
| **Machine learning** | **69,093** | **13.1%** | **96.9%** | 149 |
| Optimal (perfect foresight) | 67,488 | 15.1% | 98.4% | 175 |

![Results](results/figures/05_results_comparison.png)

The learned controller saved **4,708 EUR more** than the rule based policy over
four months, closing **74.6%** of the gap between the rule based policy and the
theoretical optimum.

![Optimality gap](results/figures/06_optimality_gap.png)

Model accuracy on the held out period was **R² 0.889** with a mean absolute error
of **26.7 kW** against a 200 kW rated battery. Train R² was 0.967, so there is
some overfitting, but the gap is modest and the policy still generalises to
unseen months in a different season.

---

## Why the learned policy wins

The dispatch traces make the mechanism visible. The rule based controller reacts
only to the present hour, so it sits idle overnight and arrives at the morning
peak with less stored energy than it could have had. The learned controller
pre-charges during the cheap overnight window, exactly as the optimal policy
does, because the forecast features tell it an expensive period is approaching.

![Dispatch comparison](results/figures/03_dispatch_comparison.png)

The state of charge traces show the same thing over a longer window. The learned
policy uses a much wider band of the battery's usable capacity, cycling 149 times
against 80 for the rule based policy, which is where the additional value comes
from.

![State of charge](results/figures/04_state_of_charge.png)

Feature importance confirms the model learned the physically sensible drivers
rather than latching onto an artefact: net power position and the relationship
between the current price and the daily average dominate the policy.

![Feature importance](results/figures/07_feature_importance.png)

---

## A note on self sufficiency

The learned controller has the *lowest* self sufficiency of the three storage
cases, at 31.1% against 31.7% for having no battery at all. That looks wrong
until you see why: the policy deliberately imports cheap overnight electricity to
store it, which raises total import even as it lowers total cost. Self
sufficiency and cost are different objectives, and this controller optimises
cost. A site that cared more about grid independence would need a different
objective function, and would get a different policy.

## Verification

The simulation is checked against physical constraints rather than assumed
correct. An independent verification pass confirms that across every controller
and every hour: the state of charge stays inside its 15% to 95% window, the
battery never exceeds its 200 kW rating, the hourly energy balance closes at the
connection point, and the state of charge change always agrees with the commanded
power after efficiency losses.

The feature set was also tested for leakage. The forecast columns were checked
against the raw series to confirm they look exactly six hours ahead and no
further, and a model trained on the same features was asked to predict prices 48
hours ahead. It scored an R² of −0.59, meaning worse than guessing the average,
which confirms the features carry no hidden information about the far future.

Two real bugs were found and fixed during this verification, and are recorded
here rather than quietly corrected, because a project that claims to be verified
should show what that verification actually caught.

The first was a missing grid connection interlock. On a handful of winter
afternoons the facility load plus a battery charging command exceeded the 400 kW
connection limit, and the simulation quietly logged the excess as unserved energy
instead of preventing it. The fix caps charging at the import headroom left after
the load is served, and caps discharging at the export limit, applied identically
to every controller.

The second was more fundamental, and is described in the optimal controller
section above: the original day-by-day linear program had no reason to value
energy left in the battery at midnight, so it drifted towards emptying the
battery as an artefact of solver tie breaking rather than genuine optimality.
Because that day-to-day state of charge bookkeeping was tracked separately from
the physical simulator, the two could disagree, and on the days where they did,
the optimal controller's plan could not actually be carried out when replayed
through the simulator. Solving the whole evaluation period as one linear program
with the state of charge as a properly linked variable fixed this at the root.
After the fix, the linear program's intended commands and the physically
simulated commands agree to within 1e−13 kW across all 2,928 test hours, which is
floating point noise rather than any remaining discrepancy.

---

## Honest limitations

- **Simulated data.** The profiles come from physical models, not a metered
  site. The models are calibrated against published benchmarks, and the solar
  yield matches real German installations, but simulated data cannot capture
  every quirk of a real facility.
- **Forecasts are assumed perfect within the horizon.** A real deployment feeds
  the controller a day ahead forecast that carries error. Degrading the forecast
  and measuring the sensitivity would be the natural next step.
- **The optimal benchmark and the learned controller both start the test period
  from the same fixed state of charge**, matching how the rule based controller
  is evaluated, so the comparison is fair. A real deployment would not have this
  clean a boundary between training history and live operation, and the very
  first few hours after any cold start would behave a little differently from
  the steady state shown here.
- **Battery degradation is not modelled.** The learned policy cycles the battery
  roughly twice as hard as the rule based one. Over a full asset life that extra
  throughput carries a real cost that would offset some of the saving. Adding a
  degradation cost term to the objective is the most important extension.

---

## Repository structure

```
src/
  data_generation.py    Physics based solar, load, price and temperature models
  battery_model.py      Battery energy balance, rule based controller, simulator
  ml_controller.py      Daily linear program, feature engineering, learned policy
  run_experiment.py     End to end experiment
  make_figures.py       All result figures
notebooks/
  microgrid_analysis.ipynb   Walkthrough of the full study
data/                   Generated dataset
results/                Simulation traces, metrics and figures
```

## Running it

```bash
pip install -r requirements.txt
cd src
python run_experiment.py
python make_figures.py
```

The full run takes a few minutes, most of which is the 366 daily linear programs.

---

## Tools

Python, NumPy, pandas, SciPy (`linprog`, HiGHS solver), scikit-learn
(`GradientBoostingRegressor`), Matplotlib.

## Author

**Hafiz Abdul Rehman**
MSc Electromobility, FAU Erlangen-Nürnberg
[GitHub](https://github.com/abdulrehman0306) · [LinkedIn](https://linkedin.com/in/hafiz-abdul-rehman97)
