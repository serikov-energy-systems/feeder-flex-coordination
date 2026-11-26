# Flexibility on a congested low-voltage feeder: value stacking, coordination without private data, fair curtailment and online feedback control (v0.1)

[![tests](https://github.com/serikov-energy-systems/feeder-flex-coordination/actions/workflows/tests.yml/badge.svg)](https://github.com/serikov-energy-systems/feeder-flex-coordination/actions/workflows/tests.yml)

Home batteries, electric vehicles and heat pumps earn money by following day-ahead and reserve prices, and the feeder they share was not built for all of them doing it at once. How much of that value survives the grid limits, how much information must the grid operator and the owners exchange to keep it, who should be curtailed when the sun is too strong, and can a controller that only measures keep the limits?

A research study on an open benchmark feeder with an assumed future device stock. Costs, devices and results are illustrative; it is not a study of a real network or a market offer.

## Main findings

- **Price-following flexibility breaks the feeder, mostly when sold reserve is activated.** Over 24 days (576 hours) uncoordinated prosumers cause overvoltage in 63 hours of their plans and in 501 hours if all sold reserve is activated, with transformer or line loading up to 4 times the rating.
- **Keeping the limits costs little if one planner knows everything.** A central plan removes the violations (one hour marginally below the voltage band) for 23 EUR a day of the prosumers' 130 EUR. Selling reserve adds 108 EUR a day on top of energy trading, also within the limits. Without reactive power from the PV inverters the same plan costs a further 19 EUR a day.
- **The same optimum can be reached without sharing private data.** With the alternating direction method of multipliers, owners and operator exchange only schedules. The cost is within 1% of the central solution after 5 to 52 iterations and the schedules agree to about 0.1 kW after 25 to 75.
- **Publishing fixed limits instead is expensive or unsafe.** Equal-share envelopes computed from grid data alone remove almost all violations but give up 88 of 107 EUR a day, and in winter hours they fall below demand that has to be served. Envelopes that look only at the transformer keep most of the value (90 EUR) and leave overvoltage in 481 activated hours.
- **Equal shares are the fairest rule and by far the most wasteful.** From May to August the least-curtailment rule loses 14% of the PV energy but leaves one owner only 33% of theirs. Proportional fairness loses 15% and raises the worst-off owner to 54%; equal percentage cuts reach 68% at the price of 31% curtailment.
- **A measuring controller tracks the optimum if it is fast enough, and safety costs energy.** With 20 price updates per quarter hour and well chosen step sizes it costs within 1% of the optimum with perfect knowledge and violates a limit 0.8% of the time. With one update it violates 19-29% of the time. Removing violations with a margin costs 36-46% more.

## Setup

**Feeder.** SimBench `1-LV-rural3--2-no_sw`: a 400 kVA transformer, 128 buses, 118 connections. Linear branch-flow model (LinDistFlow) for optimisation with a voltage band of 0.95 to 1.05 per unit, a planning margin of 0.005 and 95.5% of each rating; every result is checked with an exact backward-forward power flow, which agrees with pandapower to 3e-6 per unit on the test case.

**Prosumers (assumed).** SimBench load and PV shapes; PV five times the benchmark (777 kW), a two-hour battery of half the PV power at each PV connection (389 kW), electric vehicles at 70% of connections (11 kW, 5-18 kWh a night), heat pumps 1.5 times the benchmark that can run ahead of or behind their profile by two hours of average consumption. Day-ahead prices and upward aFRR capacity prices of 2025 (SMARD, regelleistung.net). Reserve must be covered by power headroom and one hour of stored energy.

## Coordination (mean per day over the 7th and 21st of every month)

| Scheme | Cost to prosumers, EUR (negative: income) | Reserve sold, kW | Hours with overvoltage, plan / activated | Hours with overload, plan / activated | Vehicle energy not delivered, kWh |
|---|---|---|---|---|---|
| None | -129.7 | 357 | 63 / 501 | 44 / 149 | 0 |
| Central | -107.0 | 322 | 0 / 0 | 0 / 0 | 0 |
| Central, no reactive power | -88.1 | 290 | 0 / 0 | 0 / 0 | 0 |
| Envelopes, equal share | -19.4 | 180 | 0 / 0 | 7 / 0 | 3 |
| Envelopes, largest total | 80.6 | 145 | 0 / 0 | 3 / 0 | 59 |
| Envelopes, transformer only | -89.7 | 315 | 61 / 481 | 8 / 0 | 3 |
| None, without reserve | -9.8 | 0 | 96 / 96 | 78 / 78 | 0 |
| Central, without reserve | 1.2 | 0 | 0 / 0 | 0 / 0 | 0 |

The central plan also has one hour of undervoltage (0.9498 per unit; three hours without reserve). Overload in the envelope schemes (up to 1.21 times the rating) comes from demand above the envelope that has to be served. The largest total of limits gives nothing to many connections, which is why it is both unfair and costly.

**Distributed solution** (`results/admm_summary.csv`, four days, 80 iterations, about 105 s per day run sequentially):

![Convergence](figures/admm_convergence.png)

The penalty parameter matters: at 0.01 the cost needs 52 iterations to come within 1%, at 0.001 it needs 5 but the schedules agree more slowly at the end. An early version put a tiny quadratic penalty on the operator's flows and voltages for numerical comfort; it converged cleanly to a solution 21% more expensive. Only the shared variables may be penalised.

## Who is curtailed (May to August, hourly, 682 hours with a binding limit)

| Rule | PV energy curtailed | Delivered share of the worst-off owner | Jain index of delivered shares |
|---|---|---|---|
| Efficient (least curtailment) | 14.2% | 0.33 | 0.952 |
| Efficient with memory of past losses | 14.9% | 0.52 | 0.964 |
| Proportional fair | 15.0% | 0.54 | 0.965 |
| Raffle (mean of 5 draws) | 29.4% | 0.54 | 0.988 |
| Proportional (equal percentage) | 31.1% | 0.68 | 0.999 |
| Max-min | 31.1% | 0.68 | 0.999 |

![Fairness](figures/fairness.png)

Max-min coincides with equal percentages: on a radial feeder every owner loads every binding limit through the transformer, so nobody can be given more without taking from the worst-off.

## Online control (ten sunny days, 05:00 to 21:00, quarter hours)

The controller raises a price for each limit while the measurement is above it, and each inverter curtails in proportion to its size times the price it sees. Cost is the sum of squared curtailment divided by size, compared with the optimum of each step computed with perfect knowledge.

| Controller | Steady days: cost against optimum / time in violation | Changeable days |
|---|---|---|
| Open loop on the previous quarter hour | +16.8% / 0.6% | +20.1% / 0.9% |
| Feedback, 1 update per step | -9.5% / 29.4% | -11.1% / 18.8% |
| Feedback, 5 updates | -2.7% / 15.3% | -3.2% / 5.6% |
| Feedback, 20 updates | -0.3% / 6.3% | -0.9% / 1.2% |
| Feedback, 20 updates, fast prices | +0.5% / 0.8% | -0.1% / 0.8% |
| The same with a safety margin | +36.5% / 0.0% | +45.5% / 0.0% |

A negative figure means the controller curtails less than the optimum because it is breaking a limit. The largest voltage with fast prices is 1.054 per unit and the largest loading 1.10 times the rating.

![Online control](figures/online.png)

## Limits

- Day-ahead prices, demand, PV and vehicle sessions are known in the coordination part; there is no forecast error there. Reserve is checked as full activation at once and activation payments are ignored.
- Loads have unity power factor; only the inverters exchange reactive power. The linear model leaves out losses, which the planning margins cover on these days only.
- The device stock is an assumption chosen to congest the feeder. Cost figures change with it.
- Distributed solution run sequentially on one machine; no communication delays or failures.
- Step sizes of the controller were compared on the same days they are reported on. No convergence, stability or safety proof is given; these are measurements on one feeder.
- Fairness rules use the linear model without reactive power.

## Reproduce

```bash
pip install -e ".[data,test]"
python -m flexfeeder.run            # coordination, distributed solution, fairness, online control, figures: about 30 minutes
pytest -q                           # synthetic feeder, no data download
```

## Data

Feeder and profiles: [SimBench](https://simbench.de) (ODbL). Day-ahead prices: SMARD (Bundesnetzagentur), CC BY 4.0. aFRR capacity prices: regelleistung.net. Prices of 2025 are stored in `data/inputs`.
