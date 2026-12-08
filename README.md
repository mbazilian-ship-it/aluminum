# ALUMEN: a three-stage spatial equilibrium model of bauxite, alumina and aluminum trade

ALUMEN is a Samuelson-Takayama-Judge spatial price equilibrium model of the world aluminum chain, calibrated to calendar 2025 and tested against 2026. Bauxite moves from 12 mining regions to 10 alumina refining regions, alumina moves to 11 smelting regions, and primary metal moves to 9 demand regions. Each smelter's cost curve is built from its power price, power intensity and the share of its capacity that buys power at wholesale prices, so an electricity shock in one region shifts that region's cost curve directly. Refineries carry a thermal-fuel cost, the US Section 232 duty and the EU duty enter as ad valorem wedges, and Guinea's bauxite exports can be capped. Prices at every stage come out as duals of a welfare-maximising linear program.

The model is built to ask how electricity shocks and mineral shocks travel through the chain, who bears them, and how power prices and trade policy decide where new smelters are built. This repository holds the code and data that reproduce every number, table and figure in the accompanying paper.

## Run it in Google Colab

Open `notebooks/ALUMEN_walkthrough.ipynb` from this repository in Colab (File > Open notebook > GitHub, then paste the repository URL). Run the cells in order. The first cell clones the repository and installs the requirements.

## Run it locally

```bash
pip install -r requirements.txt
python run_all.py            # writes outputs/results.json, CSV tables and Figures 1-7 with 200 Latin hypercube Monte Carlo draws (about 25 minutes)
python run_all.py --mc 20    # quicker, with a smaller Monte Carlo
python -m pytest -q          # checks calibration, arbitrage and scenario signs
```

PuLP 4 changed its variable API, so `requirements.txt` pins `pulp<4`. The bundled CBC solver is used.

## Layout

| Path | Contents |
|---|---|
| `data/alumen_data.yaml` | All market data: bauxite, alumina and smelter output and capacity; power intensities, prices and exposure; demand; duties; freight and distances; siting candidates. Every value carries a source tag. |
| `data/sources.md` | Full citations, confidence ratings and notes on derived and assumed values |
| `src/alumen/data.py` | Loading, unit conversion to aluminum equivalent, freight, calibration |
| `src/alumen/model.py` | Cost curves, the linear program, price recovery, the duty loop and the arbitrage check |
| `src/alumen/scenarios.py` | Energy, mineral and trade scenarios, the 2026 decomposition, transmission tests, the 2035 siting module and the Monte Carlo |
| `run_all.py` | Reproduces all outputs |
| `notebooks/ALUMEN_walkthrough.ipynb` | Step-by-step Colab notebook |
| `tests/test_model.py` | Calibration, arbitrage and scenario checks |

## Calibration in one paragraph

Mine, refinery, smelter and demand quantities are set to 2025 values from the USGS *Mineral Commodity Summaries 2026*, the IAI and Guinea's official export data, and converted to aluminum equivalent. With every quantity fixed, the program routes each stage at least cost. The stages are separable in that program, so each stage's prices are pinned by one observed anchor: the 2025 LME average (US$2,632/t) delivered in China, the 2025 FOB Australia alumina average (US$386/t), and the 2025 CIF China price of Guinean bauxite (US$80/t). Refining and smelting margins follow as differences between output and input values. Each region's cost curve is then built bottom-up from its power prices and other cash costs, shifted down where needed so that no operating plant loses money at the calibrated margin, with a narrow swing slice centred on 2025 output so that the full equilibrium reproduces the 2025 market. Each region's smelting curve has 40 cost slices. See `data/sources.md` for what is observed and what is assumed.

## Figures

| File | Content |
|---|---|
| `Fig1` | Model structure |
| `Fig2` | 2025 smelting cash-cost curve excluding alumina |
| `Fig3` | The 2026 shocks added one at a time, against observed price changes |
| `Fig4` | European gas price, European output and world prices |
| `Fig5` | Transmission of a regional power shock and of a bauxite supply cut |
| `Fig6` | Greenfield smelting capacity by 2035 under power, risk, tariff and bauxite scenarios |
| `Fig7` | Monte Carlo distributions |

| Table file | Content |
|---|---|
| `Table1_smelting_2025.csv` | Smelting by region, 2025 calibration |
| `Table2_validation.csv` | Anchored and untargeted moments (paper Table 3) |
| `Table3_decomposition_2026.csv` | 2026 shocks added cumulatively (paper Table 4) |
| `Table4_scenarios.csv` | Scenarios: prices, output and surplus (paper Tables 5 and 6) |
| `Table5_siting_2035.csv` | Siting in 2035 (paper Table 7) |
| `TableA1_composite_sensitivity.csv` | 2026 backcast under alternative assumptions |
| `TableA2_passthrough.csv` | Implied elasticities and pass-through |
| `TableA3_mc_rank_correlations.csv` | Monte Carlo rank correlations |

## Licence

Code: MIT (see `LICENSE`). Data files cite their original publishers, whose terms apply to the underlying figures.
