"""Energy, mineral and trade scenarios, transmission elasticities, the long-run siting
module and the Monte Carlo for ALUMEN."""
from __future__ import annotations

import random

from .data import Market, build_freight, build_market, calibrate
from .model import solve_spe, solve_with_tariff

GAS_REFINERIES = ("Australia", "Brazil", "GCC", "Russia_Kaz", "Europe")


# ----------------------------------------------------------------------------- helpers
ITERS = 5   # tariff fixed-point iterations; the Monte Carlo lowers this to save time


def run(m: Market, override: dict | None = None, **kw) -> dict:
    """Solve with duties re-based on equilibrium prices."""
    return solve_with_tariff(m, override=override, iters=ITERS, **kw)


def summary(m: Market, res: dict) -> dict:
    a = m.a
    world = sum(res["smelt"].values())
    return dict(
        lme=res["metal_delivered"]["China"],
        us_price=res["metal_delivered"]["North_Am"],
        us_premium=res["metal_delivered"]["North_Am"] - res["metal_delivered"]["China"],
        eu_premium=res["metal_delivered"]["Europe"] - res["metal_delivered"]["China"],
        jp_premium=res["metal_delivered"]["Japan"] - res["metal_delivered"]["China"],
        alumina=res["alumina_fob_australia"],
        alumina_china=res["alum_origin"]["China"] / a,
        bauxite_cif=res["bauxite_cif_china_guinea"],
        bauxite_fob_guinea=res["bauxite_fob_guinea"],
        world_smelt=world,
        smelt=dict(res["smelt"]),
        cons=dict(res["cons"]),
        smelter_margin=dict(res["smelter_margin"]),
        refinery_margin_t=dict((r, v / a) for r, v in res["refinery_margin"].items()),
        guinea_exports_mt=sum(v for (i, r), v in res["baux_flows"].items() if i == "Guinea" and r != "Africa")
        * m.bauxite_t("Guinea") / 1e3,
        us_imports=sum(v for (s, j), v in res["metal_flows"].items() if j == "North_Am" and s != "USA"),
        ps_mine=sum(res["ps_mine"].values()), ps_refine=sum(res["ps_refine"].values()),
        ps_smelt=sum(res["ps_smelt"].values()), cs=sum(res["cs"].values()),
        ps_mine_r=dict(res["ps_mine"]), ps_refine_r=dict(res["ps_refine"]),
        ps_smelt_r=dict(res["ps_smelt"]), cs_r=dict(res["cs"]),
        tariff_revenue=res.get("tariff_revenue", 0.0),
    )


def delta(base: dict, scen: dict) -> dict:
    """Scenario minus base for scalar entries, and per-region dicts."""
    out = {}
    for k, v in scen.items():
        if isinstance(v, dict):
            out[k] = {r: v[r] - base[k].get(r, 0.0) for r in v}
        else:
            out[k] = v - base[k]
    return out


def gas_to_power(m: Market, d_gas: float) -> float:
    """US$/MWh change in a gas-marginal wholesale power price for a gas price change in US$/mmbtu."""
    return m.params["energy"]["gas_power_heat_rate"] * d_gas


def gas_to_fuel(m: Market, d_gas: float) -> float:
    """US$/GJ change in refinery fuel cost for a gas price change in US$/mmbtu."""
    return d_gas * m.params["energy"]["mmbtu_per_gj"]


# ----------------------------------------------------------------------------- shocks
def europe_gas(m: Market, d_ttf: float) -> Market:
    """European gas price shock: gas-marginal power for exposed smelter slices and fuel
    for European refineries."""
    x = m.copy()
    x.power_shock["Europe"] = x.power_shock.get("Europe", 0.0) + gas_to_power(x, d_ttf)
    x.fuel_shock["Europe"] = x.fuel_shock.get("Europe", 0.0) + gas_to_fuel(x, d_ttf)
    return x


def power(m: Market, region: str, d_power: float) -> Market:
    x = m.copy()
    x.power_shock[region] = x.power_shock.get(region, 0.0) + d_power
    return x


def hormuz(m: Market, smelt_avail: float = 0.70, refine_avail: float = 0.70,
           d_ttf: float = 0.0, freight_mult: float = 1.0) -> Market:
    """Closure of the Strait of Hormuz and strikes on Gulf plants.

    smelt_avail / refine_avail: share of 2025 GCC smelting / refining capacity that can
    run over the year; flows into and out of the Gulf pay the bypass surcharge (trucking
    to Oman's ports); optional European gas shock from lost Qatari LNG; optional rise in
    all freight from higher bunker fuel and longer routings.
    """
    x = m.copy()
    x.hormuz = True
    x.smelter_cap_mult["GCC"] = smelt_avail * x.smelters["GCC"]["q"] / x.smelters["GCC"]["cap"] \
        if smelt_avail * x.smelters["GCC"]["q"] < x.smelters["GCC"]["cap"] else 1.0
    x.refinery_cap_mult["GCC"] = refine_avail * x.refineries["GCC"]["q"] / x.refineries["GCC"]["cap"]
    build_freight(x, mult=freight_mult)
    if d_ttf:
        x = europe_gas(x, d_ttf)
    return x


def mozal(m: Market, lost_kt: float = 560 * 0.8) -> Market:
    """Mozal on care and maintenance from 15 March 2026 (about 80% of a year lost)."""
    x = m.copy()
    q, cap = x.smelters["Africa"]["q"], x.smelters["Africa"]["cap"]
    x.smelter_cap_mult["Africa"] = (q - lost_kt) / q   # all of Africa's tiers lose capacity pro rata
    return x


def guinea_quota(m: Market, cap_mt: float = 150.0) -> Market:
    """Guinean export ceiling in Mt of dry bauxite (2025 shipments were 182.8 Mt). The
    ceiling is converted to Al-eq with the same metallurgical scaling as Guinean supply."""
    x = m.copy()
    x.mine_cap["Guinea"] = cap_mt * 1e3 / x.bauxite_t("Guinea") * x.meta["scale_mining"]
    return x


def china_power(m: Market, d_power: float) -> Market:
    return power(m, "China", d_power)


DEMAND_2026 = 0.02   # world primary demand growth used with the 2026 composite (MCK-2026 2% CAGR); ASSUMPTION
GUINEA_2026 = 0.15   # rise in Guinean supply in 2026 (shipments to China +19% to mid-November, MYSTEEL-GUINEA-2026)
GCC_AVAIL_2026 = 0.70   # Gulf smelting available over 2026, share of 2025 output (IAI monthly data; note C)
GCC_REFINE_2026 = 0.70  # Gulf refining available over 2026; ASSUMPTION informed by the EGA refinery restart in July (THENATIONAL-EGA-2026)
TTF_2025 = 11.96         # World Bank, 2025 average, US$/MMBtu
TTF_2026_Q1Q3 = (13.63 + 15.58 + 21.53) / 3   # World Bank, Q1-Q3 2026 mean = 16.91
TTF_2026_JAN_OCT = 18.1  # DERIVED: Q1-Q3 monthly values plus October (+12.1% m/m, World Bank blog, 4 Nov 2026)


def composite_2026(m: Market, gcc_avail: float = GCC_AVAIL_2026, guinea_growth: float = GUINEA_2026,
                   d_ttf: float = TTF_2026_Q1Q3 - TTF_2025, freight_mult: float = 1.15,   # ASSUMPTION: bunker fuel and longer routings
                   refine_avail: float = GCC_REFINE_2026) -> Market:
    """Measured 2026 shocks, applied to the 2025 calibration: Gulf outage and bypass
    costs, the European gas price rise, Mozal's closure, higher freight and Guinean
    supply growth. Run with demand_scale = 1 + demand growth (see composite_run)."""
    x = hormuz(m, smelt_avail=gcc_avail, refine_avail=refine_avail, d_ttf=d_ttf, freight_mult=freight_mult)
    x = mozal(x)
    x.mine_avail["Guinea"] = 1 + guinea_growth
    return x


def composite_run(m: Market, demand_growth: float = DEMAND_2026, **kw) -> dict:
    """Solve the 2026 conditional backcast and return its summary."""
    c = composite_2026(m, **kw)
    return summary(c, run(c, demand_scale={j: 1 + demand_growth for j in c.demand}))


OBSERVED_2026 = dict(          # 2026 market outcomes used to judge the composite (see sources.md)
    lme=(3193 + 3568 + 3232) / 3,            # WB Pink Sheet, Q1-Q3 2026 mean
    alumina=(306.91 + 307.42 + 348.33) / 3,  # Platts FOB Australia, Q1-Q3 2026 quarterly means
    bauxite=65.88,                           # SMM Guinea bauxite CIF China, H1 2026 mean
    us_premium=1.097 * 2204.62,              # Platts Midwest Premium, 10 Sep 2026
)
# Alternative observation windows, reported alongside the main comparison (sources.md, note F)
OBSERVED_2026_WINDOWS = dict(
    lme_jan_nov=3286.0,         # DERIVED: WB Q1-Q3 monthly, October ~3,060 (WB -6.8% m/m), November 3,107 (Westmetall LME cash)
    alumina_q4_2025=315.80,     # Platts FOB Australia, Q4 2025 average (SPG-ALUMINA-2025Q4)
    bauxite_h1_2025=65.88 / (1 - 0.258),   # SMM: H1 2026 mean was 25.8% below H1 2025
)


def composite_sensitivity(m: Market) -> list[dict]:
    """The composite under alternative values of the assumptions that are not measured
    directly: demand growth, Gulf availability, Guinean supply growth and the gas window."""
    b = summary(m, run(m))
    cases = [("Central case", {}, DEMAND_2026)]
    cases += [(f"Demand growth {g:.0%}", {}, g) for g in (0.0, 0.01, 0.03)]
    cases += [(f"Gulf smelting available {a:.2f}", dict(gcc_avail=a), DEMAND_2026) for a in (0.60, 0.75, 0.80)]
    cases += [(f"Guinean supply growth {g:.0%}", dict(guinea_growth=g), DEMAND_2026) for g in (0.0, 0.10, 0.20)]
    cases += [("European gas, January-October window", dict(d_ttf=TTF_2026_JAN_OCT - TTF_2025), DEMAND_2026)]
    rows = []
    for label, kw, g in cases:
        r = composite_run(m, demand_growth=g, **kw)
        rows.append(dict(case=label, lme=r["lme"] - b["lme"], alumina=r["alumina"] - b["alumina"],
                         bauxite=r["bauxite_cif"] - b["bauxite_cif"], us_premium=r["us_premium"] - b["us_premium"],
                         europe=r["smelt"]["Europe"] - b["smelt"]["Europe"], world=r["world_smelt"] - b["world_smelt"]))
    return rows


def decomposition_2026(m: Market, guinea_growth: float = GUINEA_2026) -> list[dict]:
    """Add the observed 2026 shocks one at a time to the 2025 calibration and record
    the cumulative change in headline prices. The final step equals composite_run(m)."""
    steps = []
    b = summary(m, run(m))
    x = m.copy()
    ds = None

    def rec(label):
        r = summary(x, run(x, demand_scale=ds))
        steps.append(dict(step=label, lme=r["lme"] - b["lme"], alumina=r["alumina"] - b["alumina"],
                          bauxite=r["bauxite_cif"] - b["bauxite_cif"], us_premium=r["us_premium"] - b["us_premium"],
                          gcc=r["smelt"]["GCC"] - b["smelt"]["GCC"], europe=r["smelt"]["Europe"] - b["smelt"]["Europe"],
                          world=r["world_smelt"] - b["world_smelt"], summary=r))

    x.smelter_cap_mult["GCC"] = GCC_AVAIL_2026 * x.smelters["GCC"]["q"] / x.smelters["GCC"]["cap"]
    x.refinery_cap_mult["GCC"] = GCC_REFINE_2026 * x.refineries["GCC"]["q"] / x.refineries["GCC"]["cap"]
    rec("Gulf plant outages")
    x.hormuz = True
    build_freight(x)
    rec("Hormuz bypass costs")
    x = europe_gas(x, TTF_2026_Q1Q3 - TTF_2025)
    rec("European gas price")
    build_freight(x, mult=1.15)
    rec("Higher bunker and freight")
    x = mozal(x)
    rec("Mozal closure")
    ds = {j: 1 + DEMAND_2026 for j in x.demand}
    rec("Demand growth")
    x.mine_avail["Guinea"] = 1 + guinea_growth
    rec("Guinean supply growth")
    return steps


# ----------------------------------------------------------------------------- transmission
def transmission(m: Market, base: dict, d_power: float = 20.0, d_baux: float = 0.10) -> dict:
    """Small-shock transmission across stages.

    Energy to minerals: +d_power US$/MWh on all slices of one smelting region (exposure 1).
    Minerals to energy: a d_baux cut in one bauxite source.
    Returns per-shock changes in LME, alumina, bauxite and output.
    """
    b = summary(m, base)
    out = {"power": {}, "bauxite": {}}
    for s in m.smelters:
        x = m.copy()
        x.extra_smelter_cost[s] = x.smelters[s]["kwh"] * d_power
        r = summary(x, run(x))
        out["power"][s] = dict(lme=r["lme"] - b["lme"], alumina=r["alumina"] - b["alumina"],
                               bauxite=r["bauxite_cif"] - b["bauxite_cif"],
                               own_output=r["smelt"][s] - b["smelt"][s],
                               world_output=r["world_smelt"] - b["world_smelt"],
                               cost_shift=m.smelters[s]["kwh"] * d_power)
    for i in ("Guinea", "Australia", "Brazil", "Indonesia"):
        x = m.copy()
        x.mine_avail[i] = 1 - d_baux
        r = summary(x, run(x))
        out["bauxite"][i] = dict(lme=r["lme"] - b["lme"], alumina=r["alumina"] - b["alumina"],
                                 bauxite=r["bauxite_cif"] - b["bauxite_cif"],
                                 world_output=r["world_smelt"] - b["world_smelt"],
                                 europe_output=r["smelt"]["Europe"] - b["smelt"]["Europe"],
                                 us_output=r["smelt"]["USA"] - b["smelt"]["USA"])
    return out


def breakeven_power(m: Market, res: dict) -> dict:
    """Highest power price (US$/MWh) at which each region's smelters cover cash cost at
    the equilibrium margin: (margin - other cash) / kWh per t."""
    oc = m.params["smelting"]["other_cash"]
    return {s: (res["smelter_margin"][s] - oc - m.extra_smelter_cost.get(s, 0.0)) / m.smelters[s]["kwh"]
            for s in m.smelters}


def europe_curve(m: Market, d_ttf_grid) -> list[dict]:
    rows = []
    for d in d_ttf_grid:
        x = europe_gas(m, d)
        r = summary(x, run(x))
        rows.append(dict(d_ttf=d, d_power=gas_to_power(m, d), europe_smelt=r["smelt"]["Europe"],
                         lme=r["lme"], eu_price=r["lme"] + r["eu_premium"], alumina=r["alumina"],
                         bauxite=r["bauxite_cif"], world=r["world_smelt"]))
    return rows


def implied_elasticities(m: Market, base_res: dict, tr: dict) -> dict:
    """Elasticities and pass-through rates implied by the calibrated model."""
    b = summary(m, base_res)
    out = {}
    for d in (0.01, -0.01):
        r = summary(m, run(m, demand_scale={j: 1 + d for j in m.demand}))
        out[f"world_supply_elasticity_{'up' if d > 0 else 'down'}"] = \
            ((r["world_smelt"] / b["world_smelt"]) - 1) / ((r["lme"] / b["lme"]) - 1)
    out["power_passthrough_to_lme"] = {s: v["lme"] / v["cost_shift"] for s, v in tr["power"].items()}
    out["power_shock_alumina"] = {s: v["alumina"] for s, v in tr["power"].items()}
    out["bauxite_cut_price_flex"] = {i: {k: v[k] for k in ("lme", "alumina", "bauxite")} for i, v in tr["bauxite"].items()}
    # pass-through of a uniform US$10/t rise in refining cost to alumina and metal prices
    x = m.copy()
    for r_, rf in x.refineries.items():
        x.fuel_shock[r_] = x.fuel_shock.get(r_, 0.0) + 10.0 / rf["energy_gj"]
    r = summary(x, run(x))
    out["refining_cost_passthrough_to_alumina"] = (r["alumina"] - b["alumina"]) / 10.0
    out["refining_cost_passthrough_to_lme_per_t_al"] = (r["lme"] - b["lme"]) / (10.0 * m.a)
    # pass-through of a uniform US$100/t rise in smelting cost (all regions) to the metal price
    x = m.copy()
    for s_ in x.smelters:
        x.extra_smelter_cost[s_] = 100.0
    r = summary(x, run(x))
    out["smelting_cost_passthrough_to_lme"] = (r["lme"] - b["lme"]) / 100.0
    x = m.copy()
    for s_ in x.smelters:
        if s_ != "China":
            x.extra_smelter_cost[s_] = 100.0
    r = summary(x, run(x))
    out["smelting_cost_ex_china_passthrough_to_lme"] = (r["lme"] - b["lme"]) / 100.0
    return out


def validation(m: Market, base_res: dict) -> list[dict]:
    """Anchored and untargeted moments of the 2025 calibration."""
    b = summary(m, base_res)
    obs = m.meta["observed_premia_2025"]
    guinea_to_china = sum(v for (i, r), v in base_res["baux_flows"].items() if i == "Guinea" and r == "China")
    all_to_china = sum(v for (i, r), v in base_res["baux_flows"].items() if r == "China" and i != "China")
    us_imp = {s: v for (s, j), v in base_res["metal_flows"].items() if j == "North_Am" and s not in ("USA",)}
    gcc_us = us_imp.get("GCC", 0.0) / max(1e-9, sum(us_imp.values()))
    return [
        dict(moment="LME aluminum, 2025 average (US$/t)", model=b["lme"], observed=2632, status="anchored"),
        dict(moment="Alumina FOB Australia, 2025 average (US$/t)", model=b["alumina"], observed=386, status="anchored"),
        dict(moment="Guinean bauxite CIF China, 2025 (US$/t)", model=b["bauxite_cif"], observed=80, status="anchored (derived)"),
        dict(moment="Bauxite FOB Guinea netback (US$/t)", model=b["bauxite_fob_guinea"], observed="52.50 to 62.83",
             status="untargeted"),
        dict(moment="US Midwest premium, 2025 average (US$/t)", model=b["us_premium"], observed=obs.get("USA", 1336),
             status="untargeted"),
        dict(moment="US Midwest premium, December 2025 (US$/t)", model=b["us_premium"],
             observed=obs.get("USA_dec2025", 1984), status="untargeted"),
        dict(moment="Rotterdam duty-paid premium (US$/t)", model=b["eu_premium"], observed=obs.get("Europe", 300),
             status="untargeted"),
        dict(moment="Japan (MJP) premium (US$/t)", model=b["jp_premium"], observed=obs.get("Japan", 200),
             status="untargeted"),
        dict(moment="Guinea share of China's bauxite imports (%)", model=guinea_to_china / max(1e-9, all_to_china) * 100,
             observed=74.3, status="untargeted"),
        dict(moment="Gulf share of US primary imports (%)", model=gcc_us * 100, observed=21, status="untargeted"),
    ]


# ----------------------------------------------------------------------------- siting
def crf(rate: float, n: int) -> float:
    return rate / (1 - (1 + rate) ** -n)


def siting_market(m: Market, years: int | None = None) -> tuple[Market, dict]:
    """A long-run (2035) version of the calibrated market.

    Demand grows at the siting growth rate; bauxite supply curves are scaled with demand
    and made more elastic; refinery capacity can expand at the annualised cost of a new
    refinery; existing smelters keep their 2025 cost curves less announced closures, and
    China's capacity stays at its 45 Mt cap. Greenfield smelters can be built at the
    candidate sites. Returns the market and the demand scale.
    """
    sp = m.params["siting"]
    yrs = years or (sp["horizon_year"] - m.meta["calibration_year"])
    g = (1 + sp["demand_growth"]) ** yrs
    x = m.copy()
    x.long_run = True
    for i, mi in x.mines.items():
        mi["q"] *= g
    x.params = dict(x.params)
    x.params["mine_supply"] = dict(x.params["mine_supply"], elasticity=1.0, band=0.25)
    # refinery expansion: idle tiers priced at the annualised capital cost of new capacity
    x.params["refining"] = dict(x.params["refining"],
                                idle_gap=sp["refinery_capex"] * crf(sp["wacc"], sp["life_years"]),
                                idle_spread=40)
    for r, rf in x.refineries.items():
        rf["cap"] = rf["q"] * (g + 0.15)
    for s, lost in sp["closures"].items():
        x.smelter_cap_mult[s] = (x.smelters[s]["cap"] - lost) / x.smelters[s]["cap"]
    return x, {j: g for j in x.demand}


def candidates(m: Market, power_adj: dict | None = None, risk_adj: dict | None = None) -> dict:
    """Greenfield smelter blocks by region: three equal blocks of rising cost (later sites
    need more capital and dearer power), each with an annualised capital charge and an
    operating cost per tonne excluding alumina."""
    sp = m.params["siting"]
    power_adj, risk_adj = power_adj or {}, risk_adj or {}
    out = {}
    for s, c in sp["candidates"].items():
        rate = sp["wacc"] + c["risk"] + risk_adj.get(s, 0.0)
        blocks = []
        for k, (cx, dp) in enumerate(zip(sp["block_capex_mult"], sp["block_power_add"])):
            pw = c["power"] + dp + power_adj.get(s, 0.0)
            blocks.append(dict(max=c["max"] / len(sp["block_capex_mult"]),
                               annuity=c["capex"] * cx * crf(rate, sp["life_years"]),
                               opex=sp["kwh_new"] * pw + sp["other_cash"], power=pw, rate=rate))
        out[s] = blocks
    return out


def siting(m: Market, power_adj=None, risk_adj=None, override=None, quota_mt=None,
           existing_power=None, gcc_derate: float = 0.0) -> dict:
    """Long-run equilibrium with greenfield smelter choice. power_adj and risk_adj shift
    candidate power prices (US$/MWh) and discount rates; existing_power shifts the power
    price paid by existing smelters; gcc_derate removes a share of existing GCC capacity
    (expected outage)."""
    x, scale = siting_market(m)
    if existing_power:
        for s, d in existing_power.items():
            x.power_shock[s] = x.power_shock.get(s, 0.0) + d
    if gcc_derate:
        x.smelter_cap_mult["GCC"] = 1 - gcc_derate
    if quota_mt:
        x = guinea_quota(x, quota_mt)
    cand = candidates(m, power_adj, risk_adj)
    res = solve_with_tariff(x, override=override, demand_scale=scale, siting=cand)
    s = summary(x, res)
    s["new_capacity"] = dict(res["new_capacity"])
    s["candidates"] = cand
    s["lcoa"] = {k: b[0]["annuity"] + b[0]["opex"] for k, b in cand.items()}
    return s


# ----------------------------------------------------------------------------- Monte Carlo
MC_RANGES = dict(
    mine_elasticity=(0.10, 0.80),
    demand_elasticity=(-0.40, -0.10),
    other_cash=(500, 800),
    smelt_halfspan=(30, 120),
    idle_gap=(100, 400),
    expo_scale=(0.5, 1.5),
    power_scale=(0.8, 1.2),
    gcc_avail=(0.60, 0.80),
    demand_growth=(0.0, 0.03),
    guinea_growth=(0.05, 0.20),
    china_rent=(150, 600),
)


def draw(rng: random.Random) -> dict:
    return {k: rng.uniform(*v) for k, v in MC_RANGES.items()}


def latin_hypercube(n: int, rng: random.Random) -> list[dict]:
    """n Latin hypercube draws over MC_RANGES (one draw in each of n equal strata per parameter)."""
    cols = {}
    for k, (lo, hi) in MC_RANGES.items():
        u = [(i + rng.random()) / n for i in range(n)]
        rng.shuffle(u)
        cols[k] = [lo + (hi - lo) * v for v in u]
    return [{k: cols[k][i] for k in MC_RANGES} for i in range(n)]


def market_from_draw(d: dict) -> Market:
    m = build_market()
    m.params["mine_supply"] = dict(m.params["mine_supply"], elasticity=d["mine_elasticity"])
    m.params["smelting"] = dict(m.params["smelting"], other_cash=d["other_cash"],
                                marginal_halfspan=d["smelt_halfspan"], idle_gap=d["idle_gap"],
                                china_rent=d.get("china_rent", m.params["smelting"]["china_rent"]))
    for s, sm in m.smelters.items():
        sm["expo"] = min(1.0, sm["expo"] * d["expo_scale"])
        for k in ("power", "p_lo", "p_hi"):
            sm[k] *= d["power_scale"]
    for dm in m.demand.values():
        dm["elasticity"] = d["demand_elasticity"]
    return calibrate(m)


def monte_carlo(n: int, seed: int = 7, iters: int = 2) -> list[dict]:
    global ITERS
    old, ITERS = ITERS, iters
    rng = random.Random(seed)
    rows = []
    for d in latin_hypercube(n, rng):
        m = market_from_draw(d)
        b = summary(m, run(m))
        h = hormuz(m, smelt_avail=d["gcc_avail"])
        rh = summary(h, run(h))
        e = europe_gas(m, 28.0)
        re_ = summary(e, run(e))
        q = guinea_quota(m)
        rq = summary(q, run(q))
        hq = guinea_quota(h)
        rhq = summary(hq, run(hq))
        rc = composite_run(m, demand_growth=d["demand_growth"], gcc_avail=d["gcc_avail"],
                           guinea_growth=d["guinea_growth"])
        cp = power(m, "China", 20.0)
        rcp = summary(cp, run(cp))
        rows.append(dict(
            draw=d,
            hormuz_lme=rh["lme"] - b["lme"], hormuz_alumina=rh["alumina"] - b["alumina"],
            hormuz_bauxite=rh["bauxite_cif"] - b["bauxite_cif"],
            hormuz_us_premium=rh["us_premium"] - b["us_premium"],
            eu2022_smelt=re_["smelt"]["Europe"] - b["smelt"]["Europe"], eu2022_lme=re_["lme"] - b["lme"],
            eu2022_alumina=re_["alumina"] - b["alumina"],
            quota_lme=rq["lme"] - b["lme"], quota_alumina=rq["alumina"] - b["alumina"],
            quota_bauxite=rq["bauxite_cif"] - b["bauxite_cif"],
            both_lme=rhq["lme"] - b["lme"],
            both_alumina=rhq["alumina"] - b["alumina"],
            interaction_lme=(rhq["lme"] - b["lme"]) - (rh["lme"] - b["lme"]) - (rq["lme"] - b["lme"]),
            interaction_alumina=(rhq["alumina"] - b["alumina"]) - (rh["alumina"] - b["alumina"])
            - (rq["alumina"] - b["alumina"]),
            comp_lme_pct=(rc["lme"] / b["lme"] - 1) * 100,
            comp_alumina_pct=(rc["alumina"] / b["alumina"] - 1) * 100,
            comp_bauxite_pct=(rc["bauxite_cif"] / b["bauxite_cif"] - 1) * 100,
            china_power_lme=rcp["lme"] - b["lme"], china_power_output=rcp["smelt"]["China"] - b["smelt"]["China"],
        ))
    ITERS = old
    return rows
