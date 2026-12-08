"""Reproduce every number, table and figure in the ALUMEN paper.

Usage:  python run_all.py            (writes to outputs/, 200 Latin hypercube Monte Carlo draws)
        python run_all.py --mc 30    (quicker)
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from alumen.data import build_market, calibrate
from alumen.model import arbitrage_gaps, smelter_tiers
from alumen import scenarios as S

ap = argparse.ArgumentParser()
ap.add_argument("--mc", type=int, default=200)
args = ap.parse_args()
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Reference categorical palette (validated: dataviz skill), fixed slot order; text in neutral inks.
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, MUTE = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": MUTE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2.0,
    "figure.dpi": 150, "savefig.dpi": 600, "legend.frameon": False, "axes.axisbelow": True,
})
LABEL = {"Asia_Other": "Other Asia", "South_Am": "South America", "North_Am": "North America",
         "Russia_CIS": "Russia and CIS", "RoW": "Rest of world", "Russia_Kaz": "Russia and Kazakhstan",
         "USA": "United States", "GCC": "Gulf (GCC)"}
L = lambda k: LABEL.get(k, k.replace("_", " "))
R = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_csv(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


t0 = time.time()
# ------------------------------------------------------------------ calibration
m = calibrate(build_market(), verbose=True)
base_res = S.run(m)
base = S.summary(m, base_res)
gaps = arbitrage_gaps(m, base_res)
be = S.breakeven_power(m, base_res)
res_nt = S.run(m, {("*", "North_Am"): 0.0})
be_nt = S.breakeven_power(m, res_nt)
R["calibration"] = dict(
    lme=base["lme"], alumina=base["alumina"], bauxite_cif=base["bauxite_cif"],
    bauxite_fob_guinea=base["bauxite_fob_guinea"], us_premium=base["us_premium"],
    eu_premium=base["eu_premium"], jp_premium=base["jp_premium"],
    observed_premia=m.meta["observed_premia_2025"],
    scale_refining=m.meta["scale_refining"], scale_mining=m.meta["scale_mining"],
    max_arbitrage_gap=max(abs(v) for v in gaps.values()),
    max_smelt_error=max(abs(base["smelt"][s] - m.smelters[s]["q"]) for s in m.smelters),
    max_cons_error=max(abs(base["cons"][j] - m.demand[j]["q"]) for j in m.demand),
    smelter_margin=base["smelter_margin"], refinery_margin_t=base["refinery_margin_t"],
    breakeven_power=be, breakeven_power_no_tariff=be_nt,
    guinea_exports_mt=base["guinea_exports_mt"],
    bauxite_fob=dict((i, base_res["baux_fob"][i] / m.bauxite_t(i)) for i in m.mines),
)
rows = []
for s, sm in m.smelters.items():
    cost = sm["kwh"] * sm["power"] + m.params["smelting"]["other_cash"]
    al = base_res["alum_delivered"][s]
    rows.append([L(s), sm["q"], sm["cap"], sm["kwh"], sm["power"], sm["expo"], round(cost),
                 round(sm["kwh"] * sm["power"] / (cost + al) * 100, 1), round(base["smelter_margin"][s]),
                 round(be[s]), round(be_nt[s])])
write_csv("Table1_smelting_2025", ["region", "output_kt", "capacity_kt", "MWh_per_t", "power_usd_mwh",
                                   "market_exposed_share", "cash_cost_ex_alumina", "power_share_of_cash_cost_pct",
                                   "margin_usd_t", "breakeven_power", "breakeven_power_no_us_tariff"], rows)

val = S.validation(m, base_res)
R["validation"] = val
write_csv("Table2_validation", ["moment", "model", "observed", "status"],
          [[v["moment"], round(v["model"], 1), v["observed"], v["status"]] for v in val])

# ------------------------------------------------------------------ 2026 decomposition
dec = S.decomposition_2026(m)
obs = S.OBSERVED_2026
R["decomposition_2026"] = [{k: v for k, v in st.items() if k != "summary"} for st in dec]
R["observed_2026"] = dict(obs, lme_change=obs["lme"] - base["lme"], alumina_change=obs["alumina"] - base["alumina"],
                          bauxite_change=obs["bauxite"] - base["bauxite_cif"])
final = dec[-1]
R["composite_2026"] = dict(
    lme_pct=final["lme"] / base["lme"] * 100, lme_obs_pct=(obs["lme"] / base["lme"] - 1) * 100,
    alumina_pct=final["alumina"] / base["alumina"] * 100, alumina_obs_pct=(obs["alumina"] / base["alumina"] - 1) * 100,
    bauxite_pct=final["bauxite"] / base["bauxite_cif"] * 100,
    bauxite_obs_pct=(obs["bauxite"] / base["bauxite_cif"] - 1) * 100,
    us_premium_model=base["us_premium"] + final["us_premium"], us_premium_obs=obs["us_premium"],
    share_explained_lme=final["lme"] / (obs["lme"] - base["lme"]),
)
write_csv("Table3_decomposition_2026", ["step", "lme_change", "alumina_change", "bauxite_change",
                                        "us_premium_change", "gcc_output_change", "europe_output_change",
                                        "world_output_change"],
          [[st["step"], round(st["lme"]), round(st["alumina"], 1), round(st["bauxite"], 1), round(st["us_premium"]),
            round(st["gcc"]), round(st["europe"]), round(st["world"])] for st in dec])

sens = S.composite_sensitivity(m)
R["composite_sensitivity"] = sens
obs_lme_change = obs["lme"] - base["lme"]
write_csv("TableA1_composite_sensitivity", ["case", "lme_change", "share_of_observed_lme_pct", "alumina_change",
                                            "bauxite_change", "us_premium_change", "europe_output_change",
                                            "world_output_change"],
          [[r["case"], round(r["lme"]), round(r["lme"] / obs_lme_change * 100), round(r["alumina"], 1),
            round(r["bauxite"], 1), round(r["us_premium"]), round(r["europe"]), round(r["world"])] for r in sens])
W = S.OBSERVED_2026_WINDOWS
R["observed_windows"] = dict(
    lme_jan_nov_change=W["lme_jan_nov"] - base["lme"], lme_jan_nov_pct=(W["lme_jan_nov"] / base["lme"] - 1) * 100,
    share_explained_lme_jan_nov=final["lme"] / (W["lme_jan_nov"] - base["lme"]),
    alumina_vs_q4_2025_pct=(obs["alumina"] / W["alumina_q4_2025"] - 1) * 100,
    bauxite_h1_vs_h1_pct=(obs["bauxite"] / W["bauxite_h1_2025"] - 1) * 100,
)

# ------------------------------------------------------------------ single shocks and interaction
scen = {}
def add(name, x, ov=None, **kw):
    r = S.summary(x, S.run(x, ov, **kw))
    scen[name] = dict(summary=r, delta=S.delta(base, r))
    return r

add("Hormuz (Gulf outage and bypass)", S.hormuz(m))
add("European gas +US$4.95/MMBtu (2026)", S.europe_gas(m, 16.91 - 11.96))
add("European gas +US$28/MMBtu (2022-scale)", S.europe_gas(m, 28.0))
add("Guinea export ceiling 150 Mt", S.guinea_quota(m))
add("Hormuz and Guinea ceiling", S.guinea_quota(S.hormuz(m)))
add("European gas 2022-scale and Guinea ceiling", S.guinea_quota(S.europe_gas(m, 28.0)))
add("US smelter power +US$25/MWh", S.power(m, "USA", 25.0))
add("US power +US$25/MWh, no US tariff", S.power(m, "USA", 25.0), {("*", "North_Am"): 0.0})
add("No US tariff", m, {("*", "North_Am"): 0.0})
add("Canada at 25%", m, {("Canada", "North_Am"): 0.25})
add("Canada exempt", m, {("Canada", "North_Am"): 0.0})
add("China power +US$20/MWh", S.power(m, "China", 20.0))
d_h, d_q, d_hq = (scen[k]["delta"] for k in ("Hormuz (Gulf outage and bypass)", "Guinea export ceiling 150 Mt",
                                               "Hormuz and Guinea ceiling"))
d_e, d_eq = scen["European gas +US$28/MMBtu (2022-scale)"]["delta"], scen["European gas 2022-scale and Guinea ceiling"]["delta"]
R["interaction"] = {
    "hormuz_guinea": {k: d_hq[k] - d_h[k] - d_q[k] for k in ("lme", "alumina", "bauxite_cif", "world_smelt")},
    "eugas_guinea": {k: d_eq[k] - d_e[k] - d_q[k] for k in ("lme", "alumina", "bauxite_cif", "world_smelt")},
    "guinea_europe_output": d_q["smelt"]["Europe"],
    "guinea_europe_output_after_gas": d_eq["smelt"]["Europe"] - d_e["smelt"]["Europe"],
}
R["scenarios"] = {k: dict(delta={kk: vv for kk, vv in v["delta"].items()
                                 if kk in ("lme", "us_premium", "eu_premium", "alumina", "bauxite_cif",
                                           "bauxite_fob_guinea", "world_smelt", "smelt", "ps_mine", "ps_refine",
                                           "ps_smelt", "cs", "tariff_revenue", "ps_smelt_r", "ps_mine_r", "cs_r")})
                  for k, v in scen.items()}
write_csv("Table4_scenarios", ["scenario", "lme", "us_premium", "eu_premium", "alumina_fob_aus", "bauxite_cif_china",
                               "world_smelting_kt", "gcc_kt", "europe_kt", "usa_kt", "canada_kt",
                               "mine_surplus_musd", "refining_surplus_musd", "smelting_surplus_musd", "consumer_surplus_musd",
                               "us_consumer_surplus_musd", "us_smelter_surplus_musd", "canada_smelter_surplus_musd",
                               "us_tariff_revenue_musd"],
          [[k, round(v["delta"]["lme"]), round(v["delta"]["us_premium"]), round(v["delta"]["eu_premium"]),
            round(v["delta"]["alumina"], 1), round(v["delta"]["bauxite_cif"], 1), round(v["delta"]["world_smelt"]),
            round(v["delta"]["smelt"]["GCC"]), round(v["delta"]["smelt"]["Europe"]), round(v["delta"]["smelt"]["USA"]),
            round(v["delta"]["smelt"]["Canada"]), round(v["delta"]["ps_mine"]), round(v["delta"]["ps_refine"]),
            round(v["delta"]["ps_smelt"]), round(v["delta"]["cs"]), round(v["delta"]["cs_r"]["North_Am"]),
            round(v["delta"]["ps_smelt_r"]["USA"]), round(v["delta"]["ps_smelt_r"]["Canada"]),
            round(v["delta"]["tariff_revenue"])] for k, v in scen.items()])
# Canada: who gains from a Canada-only cut
R["canada"] = {k: dict(us_premium=scen[k]["delta"]["us_premium"],
                       canada_smelter_surplus=scen[k]["delta"]["ps_smelt_r"]["Canada"],
                       us_consumer_surplus=scen[k]["delta"]["cs_r"]["North_Am"],
                       us_smelter_surplus=scen[k]["delta"]["ps_smelt_r"]["USA"],
                       us_tariff_revenue=scen[k]["delta"]["tariff_revenue"])
               for k in ("Canada at 25%", "Canada exempt", "No US tariff")}

# ------------------------------------------------------------------ transmission
tr = S.transmission(m, base_res)
R["transmission"] = tr
el = S.implied_elasticities(m, base_res, tr)
R["elasticities"] = el
write_csv("TableA2_passthrough", ["quantity", "value"],
          [["World primary supply elasticity, +1% demand", round(el["world_supply_elasticity_up"], 3)],
           ["World primary supply elasticity, -1% demand", round(el["world_supply_elasticity_down"], 3)],
           ["Uniform smelting cost rise, pass-through to LME", round(el["smelting_cost_passthrough_to_lme"], 3)],
           ["Uniform refining cost rise, pass-through to alumina", round(el["refining_cost_passthrough_to_alumina"], 3)],
           ["Uniform refining cost rise, pass-through to LME per t Al", round(el["refining_cost_passthrough_to_lme_per_t_al"], 3)]]
          + [[f"Regional power cost rise, pass-through to LME: {L(k)}", round(v, 3)]
             for k, v in sorted(el["power_passthrough_to_lme"].items(), key=lambda kv: -kv[1])])
ecurve = S.europe_curve(m, [0, 2, 4, 6, 8, 10, 14, 18, 22, 28, 35])
R["europe_curve"] = ecurve

# ------------------------------------------------------------------ siting
site_cases = [
    ("Base: 50% US tariff kept", {}),
    ("US power +US$25/MWh (data centers)", dict(power_adj={"USA": 25}, existing_power={"USA": 25})),
    ("No US tariff", dict(override={("*", "North_Am"): 0.0})),
    ("No US tariff, US power +US$25/MWh", dict(override={("*", "North_Am"): 0.0}, power_adj={"USA": 25},
                                               existing_power={"USA": 25})),
    ("Gulf risk: +4 pts discount rate, 10% derating", dict(risk_adj={"GCC": 0.04}, gcc_derate=0.10)),
    ("European power +US$30/MWh", dict(power_adj={"Europe": 30}, existing_power={"Europe": 30})),
    ("Guinea ceiling 150 Mt", dict(quota_mt=150)),
]
site = {}
for name, kw in site_cases:
    r = S.siting(m, **kw)
    site[name] = dict(new_capacity=r["new_capacity"], lme=r["lme"], us_price=r["us_price"], alumina=r["alumina"],
                      bauxite=r["bauxite_cif"], smelt=r["smelt"], lcoa=r["lcoa"])
R["siting"] = site
regions_site = ["GCC", "Asia_Other", "India", "USA", "Canada", "South_Am", "Africa", "Europe", "Oceania"]
write_csv("Table5_siting_2035", ["case", "lme", "us_price", "alumina"] + [f"new_{r}" for r in regions_site],
          [[k, round(v["lme"]), round(v["us_price"]), round(v["alumina"])]
           + [round(v["new_capacity"].get(r, 0)) for r in regions_site] for k, v in site.items()])

# ------------------------------------------------------------------ Monte Carlo
mc = S.monte_carlo(args.mc) if args.mc else []
def q(vals, p):
    v = sorted(vals)
    return v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]
mcs = {}
if mc:
    for key in [k for k in mc[0] if k != "draw"]:
        vals = [r[key] for r in mc]
        mcs[key] = dict(p5=q(vals, 0.05), p50=statistics.median(vals), p95=q(vals, 0.95))
def _rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0
SENS_OUT = ["comp_lme_pct", "comp_alumina_pct", "comp_bauxite_pct", "eu2022_smelt", "quota_lme", "interaction_alumina",
            "china_power_lme"]
rho = {}
if mc:
    for o in SENS_OUT:
        rho[o] = {p: spearman([r["draw"][p] for r in mc], [r[o] for r in mc]) for p in S.MC_RANGES}
    for key in ("interaction_alumina", "interaction_lme"):
        mcs[key]["share_negative"] = sum(1 for r in mc if r[key] < 0) / len(mc)
    write_csv("TableA3_mc_rank_correlations", ["parameter"] + SENS_OUT,
              [[p] + [round(rho[o][p], 2) for o in SENS_OUT] for p in S.MC_RANGES])
R["monte_carlo"] = dict(n=len(mc), ranges=S.MC_RANGES, summary=mcs, spearman=rho, design="Latin hypercube")
write_csv("monte_carlo_draws", list(mc[0].keys())[1:] + list(S.MC_RANGES), [
    [r[k] for k in list(mc[0].keys())[1:]] + [r["draw"][k] for k in S.MC_RANGES] for r in mc] if mc else [])

# ================================================================== FIGURES
# Fig 1: structure
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
boxes = [(0.2, "Bauxite mines\n12 regions", C4), (2.75, "Alumina refineries\n10 regions", C3),
         (5.3, "Smelters\n11 regions", C1), (7.85, "Demand\n9 regions", C2)]
for x, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 1.6), 1.9, 1.0, boxstyle="round,pad=0.04,rounding_size=0.08",
                                fc=c, ec="white", alpha=0.18))
    ax.text(x + 0.95, 2.1, t, ha="center", va="center", fontsize=8.5, color=INK)
for x0, lab in [(2.1, "bulk freight\nexport ceilings"), (4.65, "freight\nHormuz bypass"), (7.2, "freight\nimport duties")]:
    ax.annotate("", xy=(x0 + 0.62, 2.1), xytext=(x0, 2.1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.text(x0 + 0.31, 1.2, lab, ha="center", va="center", fontsize=7, color=INK2)
ax.text(3.7, 3.55, "fuel and gas prices\n(thermal energy, GJ/t)", ha="center", fontsize=7.5, color=INK2)
ax.annotate("", xy=(3.7, 2.68), xytext=(3.7, 3.35), arrowprops=dict(arrowstyle="-|>", color=C3, lw=1.4))
ax.text(6.25, 3.55, "power contracts and wholesale prices\n(MWh/t, exposed share)", ha="center", fontsize=7.5, color=INK2)
ax.annotate("", xy=(6.25, 2.68), xytext=(6.25, 3.35), arrowprops=dict(arrowstyle="-|>", color=C1, lw=1.4))
ax.text(5, 0.35, "Prices are duals of node balances: bauxite (u, w), alumina (a, v), metal (o, p). "
        "Margins a - w and o - v are endogenous.", ha="center", fontsize=7.2, color=INK2)
save(fig, "Fig1")

# Fig 2: 2025 smelting cost curve (cash cost excluding alumina), grouped regions
group = {"China": ("China", C1), "GCC": ("Gulf", C2), "Europe": ("Europe", C3), "USA": ("North America", C4),
         "Canada": ("North America", C4)}
fig, ax = plt.subplots(figsize=(7.2, 3.4))
slices = []
for s in m.smelters:
    for w, c, ex in smelter_tiers(m, s):
        slices.append((c, w, s, ex))
slices = [sl for sl in slices if sl[0] < base["smelter_margin"][sl[2]] + 1]   # operating slices only
slices.sort()
x = 0.0
seen = set()
for c, w, s, ex in slices:
    name, col = group.get(s, ("Rest of world", C5))
    lab = name if name not in seen else None
    seen.add(name)
    ax.bar(x + w / 2e3, c, width=w / 1e3, color=col, edgecolor=col, linewidth=0, label=lab)
    x += w / 1e3
mg = base["smelter_margin"]["China"]
ax.axhline(mg, color=INK2, lw=1, ls="--")
ax.text(1, mg + 30, f"2025 margin at Chinese smelters, US${mg:,.0f}/t", fontsize=7.2, color=INK2)
ax.set_xlabel("Cumulative 2025 primary output, Mt"); ax.set_ylabel("Cash cost excluding alumina, US$/t")
ax.legend(loc="upper left", ncol=5, fontsize=7.2, bbox_to_anchor=(0, 1.12))
ax.set_ylim(0, 2300)
ax.text(0, -0.2, "Sources: model calibration; output and capacity from USGS (2026a) and IAI; power prices from "
        "Aluminum Association and Wittsend (2025) and author assumptions (data/sources.md).", transform=ax.transAxes, fontsize=6.5, color=INK2)
save(fig, "Fig2")

# Fig 3: 2026 decomposition vs observed (three panels, % change)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=False)
labels = [st["step"] for st in dec]
for ax, key, obsv, b0, title in [(axs[0], "lme", obs["lme"], base["lme"], "Aluminum (LME)"),
                                  (axs[1], "alumina", obs["alumina"], base["alumina"], "Alumina (FOB Aus.)"),
                                  (axs[2], "bauxite", obs["bauxite"], base["bauxite_cif"], "Bauxite (CIF China)")]:
    cum = [st[key] / b0 * 100 for st in dec]
    inc = [cum[0]] + [cum[i] - cum[i - 1] for i in range(1, len(cum))]
    y = list(range(len(labels)))[::-1]
    ax.barh(y, inc, color=[C1 if v >= 0 else C2 for v in inc], height=0.6, edgecolor="white")
    ax.axvline(0, color=MUTE, lw=0.8)
    tot = cum[-1]; o = (obsv / b0 - 1) * 100
    ax.set_title(f"{title}\nmodel {tot:+.1f}%\nobserved {o:+.1f}%", loc="left", fontsize=7.8)
    ax.set_yticks(y); ax.set_yticklabels(labels if ax is axs[0] else [""] * len(labels), fontsize=7)
    ax.set_xlabel("% change from 2025", fontsize=7.5)
fig.text(0.01, -0.1, "Sources: model; observed LME Q1-Q3 2026 mean from World Bank (2026); alumina Q1-Q3 2026 Platts "
         "quarterly means (S&P Global); bauxite H1 2026 SMM Guinea CIF index.", fontsize=6.5, color=INK2)
save(fig, "Fig3")

# Fig 4: European gas price and European output, alumina
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
dx = [r["d_ttf"] for r in ecurve]
axs[0].plot(dx, [r["europe_smelt"] / 1e3 for r in ecurve], color=C1, marker="o", ms=4)
axs[0].set_xlabel("Rise in European gas price, US$/MMBtu"); axs[0].set_ylabel("European primary output, Mt")
axs[0].axvline(16.91 - 11.96, color=MUTE, ls=":"); axs[0].text(5.3, 3.05, "2026", fontsize=7, color=INK2)
axs[0].axvline(28, color=MUTE, ls=":"); axs[0].text(28.3, 3.05, "2022 scale", fontsize=7, color=INK2)
axs[0].set_title("Output", loc="left")
axs[1].plot(dx, [r["lme"] - base["lme"] for r in ecurve], color=C1, marker="o", ms=4, label="Aluminum")
axs[1].plot(dx, [(r["alumina"] - base["alumina"]) * m.a for r in ecurve], color=C2, marker="s", ms=4,
            label="Alumina, per t of metal")
axs[1].set_xlabel("Rise in European gas price, US$/MMBtu"); axs[1].set_ylabel("Change, US$ per t Al")
axs[1].legend(fontsize=7.2); axs[1].set_title("World prices", loc="left")
fig.text(0.01, -0.06, "Source: model. Gas-to-power at 7 MMBtu/MWh; 35% of European capacity market-exposed.",
         fontsize=6.5, color=INK2)
save(fig, "Fig4")

# Fig 5: transmission
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
regs = sorted(tr["power"], key=lambda s: tr["power"][s]["own_output"])
y = list(range(len(regs)))
axs[0].barh(y, [tr["power"][s]["own_output"] for s in regs], color=C1, height=0.6, label="Own output")
axs[0].barh(y, [tr["power"][s]["world_output"] for s in regs], color=C2, height=0.3, label="World output")
axs[0].set_yticks(y); axs[0].set_yticklabels([L(s) for s in regs], fontsize=7)
axs[0].set_xlabel("Change in primary output, kt"); axs[0].legend(fontsize=7, loc="center left")
axs[0].set_title("+US$20/MWh in one region", loc="left")
srcs = [i for i in tr["bauxite"] if i != "Indonesia"]   # Indonesia: zero change (export ban; see caption)
y2 = list(range(len(srcs)))
axs[1].barh([v + 0.2 for v in y2], [tr["bauxite"][i]["alumina"] for i in srcs], height=0.35, color=C2,
            label="Alumina, US$/t")
axs[1].barh([v - 0.2 for v in y2], [tr["bauxite"][i]["lme"] for i in srcs], height=0.35, color=C1,
            label="Aluminum, US$/t")
axs[1].set_yticks(y2); axs[1].set_yticklabels(srcs, fontsize=7.5)
axs[1].set_xlabel("Price change, US$/t"); axs[1].legend(fontsize=7)
axs[1].set_title("10% cut in one bauxite source", loc="left")
fig.text(0.01, -0.06, "Source: model. A 10% cut in Indonesian bauxite moves no price, because Indonesian ore is refined at home "
         "and the cut falls on supply that is not marginal.", fontsize=6.5, color=INK2)
save(fig, "Fig5")

# Fig 6: siting
fig, ax = plt.subplots(figsize=(7.2, 3.3))
cases = list(site)
cols = {"GCC": C2, "Asia_Other": C3, "India": C4, "USA": C1, "Canada": C5}
y = list(range(len(cases)))[::-1]
left = [0.0] * len(cases)
for r in ["USA", "Canada", "GCC", "India", "Asia_Other", "Other"]:
    if r == "Other":
        vals = [sum(v for k, v in site[c]["new_capacity"].items() if k not in cols) / 1e3 for c in cases]
        col = MUTE
    else:
        vals = [site[c]["new_capacity"].get(r, 0) / 1e3 for c in cases]
        col = cols[r]
    ax.barh(y, vals, left=left, color=col, height=0.62, edgecolor="white", linewidth=1, label=L(r) if r != "Other" else "Other regions")
    left = [a + b for a, b in zip(left, vals)]
ax.set_yticks(y); ax.set_yticklabels(cases, fontsize=7.2)
ax.set_xlabel("Greenfield smelting capacity built by 2035, Mt/yr")
ax.legend(ncol=6, fontsize=7, loc="upper left", bbox_to_anchor=(-0.3, 1.13))
ax.set_yticklabels([c.replace("data centres", "data centers") for c in cases], fontsize=7.2)
fig.text(0.01, -0.05, "Source: model siting module; candidate costs in data/alumen_data.yaml.", fontsize=6.5, color=INK2)
save(fig, "Fig6")

# Fig 7: Monte Carlo
if mc:
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, key, t, col in [(axs[0], "comp_lme_pct", "2026 composite: LME, %", C1),
                            (axs[1], "eu2022_smelt", "2022-scale gas: Europe, kt", C3),
                            (axs[2], "interaction_alumina", "Hormuz x Guinea: alumina, US$/t", C2)]:
        ax.hist([r[key] for r in mc], bins=20, color=col, edgecolor="white")
        ax.set_title(t, loc="left", fontsize=8)
        ax.axvline(mcs[key]["p50"], color=INK, lw=1)
        if key == "comp_lme_pct":
            ax.axvline(R["composite_2026"]["lme_obs_pct"], color=INK2, lw=1, ls="--")
            ax.text(R["composite_2026"]["lme_obs_pct"] - 0.5, ax.get_ylim()[1] * 0.92, "observed", ha="right",
                    fontsize=7, color=INK2)
        if ax is axs[0]:
            ax.set_ylabel("Draws")
    fig.text(0.01, -0.06, f"Source: model, {len(mc)} Latin hypercube draws over the ranges in Table 2. Solid line: median.", fontsize=6.5, color=INK2)
    save(fig, "Fig7")

R["runtime_s"] = time.time() - t0
with open(OUT / "results.json", "w") as f:
    json.dump(R, f, indent=1, default=lambda o: str(o))
print(f"done in {R['runtime_s']:.0f} s")
