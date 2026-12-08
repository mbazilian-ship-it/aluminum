"""Load ALUMEN data, build freight, and calibrate the 2025 market.

Internal units: kt of aluminum equivalent (Al-eq) per year for every flow, and
US$ per t Al-eq for every price and cost. One t Al-eq of alumina is 1.925 t of
alumina; one t Al-eq of bauxite from mine i is 1.925 x b_i t of dry bauxite.
"""
from __future__ import annotations

import copy
import pathlib
from dataclasses import dataclass, field

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "alumen_data.yaml"


@dataclass
class Market:
    meta: dict
    mines: dict          # name -> dict(q [kt Al-eq], b, loc, access)
    refineries: dict     # name -> dict(q, cap [kt Al-eq], loc, energy_gj, fuel)
    smelters: dict       # name -> dict(q, cap [kt Al], loc, kwh, power, p_lo, p_hi, expo)
    demand: dict         # name -> dict(q, loc, elasticity)
    params: dict
    raw: dict
    baux_freight: dict = field(default_factory=dict)    # (mine, refinery) -> US$/t Al-eq
    alum_freight: dict = field(default_factory=dict)    # (refinery, smelter) -> US$/t Al-eq
    metal_freight: dict = field(default_factory=dict)   # (smelter, demand) -> US$/t Al
    tariff: dict = field(default_factory=dict)          # (smelter, demand) -> US$/t Al
    blocked: set = field(default_factory=set)
    # calibrated
    mine_netback: dict = field(default_factory=dict)    # US$/t Al-eq at mine
    refinery_margin: dict = field(default_factory=dict) # alumina origin less bauxite delivered, US$/t Al-eq
    smelter_margin: dict = field(default_factory=dict)  # metal origin less alumina delivered, US$/t Al
    demand_price: dict = field(default_factory=dict)
    calib: dict = field(default_factory=dict)           # anchor shifts and calibration prices
    # scenario levers
    power_shock: dict = field(default_factory=dict)     # smelter region -> US$/MWh change in wholesale power
    fuel_shock: dict = field(default_factory=dict)      # refinery region -> US$/GJ change in thermal fuel
    smelter_cap_mult: dict = field(default_factory=dict)
    refinery_cap_mult: dict = field(default_factory=dict)
    mine_avail: dict = field(default_factory=dict)      # mine -> share of 2025 volume available
    mine_cap: dict = field(default_factory=dict)        # mine -> hard export ceiling, kt Al-eq
    hormuz: bool = False
    extra_smelter_cost: dict = field(default_factory=dict)  # smelter -> US$/t Al (e.g. carbon cost)
    long_run: bool = False                               # True: all idle capacity can restart

    def copy(self) -> "Market":
        return copy.deepcopy(self)

    @property
    def a(self) -> float:
        return self.meta["alumina_per_al"]

    @property
    def lme(self) -> float:
        return self.meta["lme_price"]

    def bauxite_t(self, mine: str) -> float:
        """t of dry bauxite per t Al-eq for mine."""
        return self.a * self.mines[mine]["b"]

    def power_cost_delta(self, s: str) -> float:
        """Change in smelter cash cost (US$/t Al) from the scenario power shock."""
        sm = self.smelters[s]
        return sm["kwh"] * sm["expo"] * self.power_shock.get(s, 0.0)

    def fuel_cost_delta(self, r: str) -> float:
        """Change in refinery cash cost (US$/t Al-eq) from the scenario fuel shock."""
        return self.refineries[r]["energy_gj"] * self.fuel_shock.get(r, 0.0) * self.a


def _load(path=DATA) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _dist(table: dict, a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in table and b in table[a]:
        return float(table[a][b])
    if b in table and a in table[b]:
        return float(table[b][a])
    raise KeyError(f"no distance {a}-{b}")


def build_freight(mkt: Market, mult: float = 1.0) -> None:
    fr, dist = mkt.raw["freight"], mkt.raw["distances"]
    hz = fr["hormuz_surcharge"] if mkt.hormuz else {"bauxite": 0.0, "alumina": 0.0, "metal": 0.0}

    def leg(a, b, fixed, per_nm, local, kind):
        c = local if a == b else fixed + per_nm * _dist(dist, a, b)
        if mkt.hormuz and (a == "GF" or b == "GF") and a != b:
            c += hz[kind]
        return mult * c

    mkt.baux_freight = {}
    for i, m in mkt.mines.items():
        for r, rf in mkt.refineries.items():
            if m.get("access") and r not in m["access"]:
                continue
            if rf.get("feed") and i not in rf["feed"]:
                continue
            per_t = leg(m["loc"], rf["loc"], fr["bauxite_fixed"], fr["bauxite_per_nm"],
                        fr["local_bauxite"], "bauxite")
            mkt.baux_freight[(i, r)] = per_t * mkt.bauxite_t(i)

    mkt.alum_freight = {}
    for r, rf in mkt.refineries.items():
        for s, sm in mkt.smelters.items():
            per_t = leg(rf["loc"], sm["loc"], fr["alumina_fixed"], fr["alumina_per_nm"],
                        fr["local_alumina"], "alumina")
            mkt.alum_freight[(r, s)] = per_t * mkt.a

    mkt.metal_freight = {}
    over = fr.get("overland_metal", {})
    for s, sm in mkt.smelters.items():
        for j, dm in mkt.demand.items():
            if (s, j) in mkt.blocked:
                continue
            c = leg(sm["loc"], dm["loc"], fr["metal_fixed"], fr["metal_per_nm"], fr["local_metal"], "metal")
            if sm["loc"] == dm["loc"] and s != "USA" and sm["loc"] in over and j == "North_Am":
                c += over[sm["loc"]]          # Canadian metal moves by rail/truck into the US
            mkt.metal_freight[(s, j)] = c


def build_market(path=DATA) -> Market:
    raw = _load(path)
    meta = dict(raw["meta"])
    a = meta["alumina_per_al"]
    mines = {k: dict(v) for k, v in raw["mines"].items()}
    refs = {k: dict(v) for k, v in raw["refineries"].items()}
    smelt = {k: dict(v) for k, v in raw["smelters"].items()}
    demand = {k: dict(v, elasticity=raw["demand_elasticity"]) for k, v in raw["demand"].items()}

    # convert to Al-eq
    for m in mines.values():
        m["q_phys"] = m["q"]
        m["q"] = m["q"] / (a * m["b"])
    for r in refs.values():
        r["q_phys"], r["cap_phys"] = r["q"], r["cap"]
        r["q"], r["cap"] = r["q"] / a, r["cap"] / a

    # close the balances: metal demand = smelter output; refinery and mine volumes scaled
    # proportionally to the metallurgical requirement (the excess is non-metallurgical
    # alumina, bauxite for other uses, and stock building in China; see sources.md)
    metal = sum(s["q"] for s in smelt.values())
    demand["RoW"]["q"] += metal - sum(d["q"] for d in demand.values())
    k_ref = metal / sum(r["q"] for r in refs.values())
    for r in refs.values():
        r["q"] *= k_ref
        r["cap"] = max(r["cap"] * k_ref, r["q"])
    k_mine = metal / sum(m["q"] for m in mines.values())
    for m in mines.values():
        m["q"] *= k_mine
    meta["scale_refining"], meta["scale_mining"] = k_ref, k_mine

    params = dict(mine_supply=raw["mine_supply"], refining=raw["refining"], smelting=raw["smelting"],
                  demand_qmax_mult=raw["demand_qmax_mult"], energy=raw["energy"], siting=raw["siting"])
    mkt = Market(meta=meta, mines=mines, refineries=refs, smelters=smelt, demand=demand,
                 params=params, raw=raw, blocked={tuple(p) for p in raw["blocked_metal"]})
    build_freight(mkt)
    return mkt


def calibrate(mkt: Market | None = None, verbose: bool = False) -> Market:
    """Read 2025 prices and processing margins from the fixed-quantity program.

    With every quantity fixed at its observed 2025 level, the program routes bauxite,
    alumina and metal at least cost (US tariff included). The three stages are
    separable in that program, so each stage's prices are pinned by one observed
    anchor: the delivered metal price in China (LME), the FOB Australia alumina
    price, and the CIF China Guinea bauxite price. Processing margins follow as
    differences between output and input values at each plant.
    """
    from .model import solve_fixed

    mkt = (mkt or build_market()).copy()
    res = solve_fixed(mkt)
    mkt.mine_netback = dict(res["baux_fob"])
    mkt.refinery_margin = {r: res["alum_origin"][r] - res["baux_delivered"][r] for r in mkt.refineries}
    mkt.smelter_margin = {s: res["metal_origin"][s] - res["alum_delivered"][s] for s in mkt.smelters}
    mkt.demand_price = dict(res["metal_delivered"])
    mkt.tariff = dict(res["tariff"])
    mkt.calib = res
    if verbose:
        print(f"[calibrate] LME {mkt.lme:.0f}; alumina FOB Australia "
              f"{res['alum_origin']['Australia'] / mkt.a:.0f} US$/t; bauxite CIF China (Guinea grade) "
              f"{res['baux_delivered']['China'] / mkt.bauxite_t('Guinea'):.1f} US$/t")
        for s in mkt.smelters:
            print(f"   smelter {s:11s} margin {mkt.smelter_margin[s]:7.0f} US$/t Al")
    return mkt
