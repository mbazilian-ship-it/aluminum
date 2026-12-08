"""The ALUMEN three-stage spatial equilibrium linear program.

Stage 1 moves bauxite from mines to alumina refineries, stage 2 moves alumina
from refineries to smelters, and stage 3 moves primary aluminum from smelters to
demand regions. Refining and smelting are capacity-limited activities with
stepped cash costs; each smelter step's cost is built from its power price and
power intensity, so a change in a region's electricity price shifts that
region's smelting cost curve directly. Following Samuelson (1952) and Takayama
and Judge (1964), the program minimises supply, freight, tariff and processing
costs less the area under the demand curves, and prices are the duals of the
node balances:

    u_i  bauxite value at mine i              w_r  bauxite value delivered to refinery r
    a_r  alumina value at refinery r          v_s  alumina value delivered to smelter s
    o_s  metal value at smelter s             p_j  delivered metal price in region j

All in US$ per t of aluminum equivalent (Al-eq). On every active link the
delivered value equals origin value plus freight (plus tariff); a_r - w_r is the
refining margin and o_s - v_s the smelting margin.
"""
from __future__ import annotations

import math

import pulp

from .data import Market

STAGES = ("bauxite", "alumina", "metal")


def _n(*parts) -> str:
    return "_".join(str(p) for p in parts).replace(" ", "_").replace(".", "").replace("-", "m")


def _solver():
    return pulp.PULP_CBC_CMD(msg=0)


# ----------------------------------------------------------------------------- curves
def staircase_supply(q, price, elasticity, band, steps, infra_share):
    """Stepped supply around (q, price): an inframarginal block plus a sloped band."""
    out = []
    lo = q * (1 - band)
    if lo > 0:
        out.append((lo, infra_share * price))
    w = 2 * band * q / steps
    slope = price / (elasticity * q)
    mid = (steps - 1) / 2
    for k in range(steps):
        out.append((w, price + (k - mid) * w * slope))
    return out


def staircase_demand(q, price, elasticity, fine_band=0.12, fine_step=0.0002, coarse_step=0.02,
                     qmax_mult=1.6):
    """Discretise the linear inverse demand p(Q) = P[1 + (Q/Q0 - 1)/e]; anchor at a step midpoint."""
    slope = price / (abs(elasticity) * q)
    wf, wc = fine_step * q, coarse_step * q
    nf = int(round(fine_band / fine_step))
    start = q - (nf + 0.5) * wf
    edges, x = [], 0.0
    while x + wc <= start:
        edges.append((x, wc)); x += wc
    if start - x > 1e-9:
        edges.append((x, start - x)); x = start
    for _ in range(2 * nf + 1):
        edges.append((x, wf)); x += wf
    while x + wc <= qmax_mult * q:
        edges.append((x, wc)); x += wc
    out = []
    for x0, w in edges:
        wtp = price + slope * (q - (x0 + w / 2))
        if wtp <= 0:
            break
        out.append((w, wtp))
    return out


def _swing(width, M, h, ex, steps=21):
    """Fine steps of total `width` with costs rising evenly from M - h to M + h; the
    middle step costs exactly M, so the anchor quantity sits at its midpoint."""
    return [(width / steps, M - h + 2 * h * k / (steps - 1), ex) for k in range(steps)]


def smelter_tiers(mkt: Market, s: str, margin: float | None = None):
    """[(width kt, cash cost US$/t Al, exposure)] for smelter region s.

    Operating capacity is split into equal slices whose power prices rise from p_lo to
    p_hi; slice cost = kwh x power + other cash. The top `expo` share of slices buys
    power at prices that follow the wholesale market within the year; the rest hold
    fixed-price, captive or hydro contracts and do not see a wholesale shock. The curve is shifted down if needed so that
    no operating slice costs more than the calibrated margin. If the region has idle
    capacity, its top slice is the marginal swing slice: it costs exactly the calibrated
    margin and is centred on the observed output, so the calibration is reproduced with
    determinate prices. Idle slices cost the margin plus a restart premium.
    """
    sp = mkt.params["smelting"]
    sm = mkt.smelters[s]
    M = mkt.smelter_margin[s] if margin is None else margin
    q, cap, n = sm["q"], sm["cap"], sp["tiers"]
    w = q / n
    other = sp["other_cash"]
    slices = []
    for k in range(n):
        f = (k + 0.5) / n
        P = sm["p_lo"] + (sm["p_hi"] - sm["p_lo"]) * f
        ex = 1.0 if f > 1 - sm["expo"] else 0.0
        slices.append([w, sm["kwh"] * P + other, ex])
    wm = sp["marginal_share"] * q
    swing = (cap - q) >= wm / 2
    ceiling = M - sp["marginal_halfspan"] if swing else M - (sp["china_rent"] if s == "China" else 0.0)
    shift = min(0.0, ceiling - max(c for _, c, _ in slices))
    for sl in slices:
        sl[1] += shift
    if swing:
        # bottom-up slices fill [0, q - wm/2]; a narrow swing slice of fine steps rising
        # from M - h to M + h is centred on q; idle capacity sits above it
        tiers = [(sl[0] * (q - wm / 2) / q, sl[1], sl[2]) for sl in slices]
        tiers += _swing(wm, M, sp["marginal_halfspan"], slices[-1][2])
        idle = cap - (q + wm / 2)
        if not mkt.long_run:
            idle *= sp["restart_share"]
        if idle > 1e-6:
            ni = max(1, min(5, math.ceil(idle / w)))
            for k in range(ni):
                tiers.append((idle / ni, M + sp["idle_gap"] + sp["idle_spread"] * k / max(1, ni - 1),
                              slices[-1][2]))
    else:
        tiers = [tuple(sl) for sl in slices]
        if cap > q:
            tiers.append(((cap - q) * (1.0 if mkt.long_run else sp["restart_share"]),
                          M + sp["idle_gap"], slices[-1][2]))
    mult = mkt.smelter_cap_mult.get(s, 1.0)
    dP = mkt.power_shock.get(s, 0.0)
    extra = mkt.extra_smelter_cost.get(s, 0.0)
    return [(wd * mult, c + sm["kwh"] * ex * dP + extra, ex) for wd, c, ex in tiers]


def refinery_tiers(mkt: Market, r: str, margin: float | None = None):
    """[(width kt Al-eq, cash cost US$/t Al-eq)] for refinery region r (marginal slice centred on q)."""
    rp = mkt.params["refining"]
    rf = mkt.refineries[r]
    a = mkt.a
    M = mkt.refinery_margin[r] if margin is None else margin
    q, cap, n = rf["q"], rf["cap"], rp["tiers"]
    w = q / n
    spread = rp["spread"] * a
    h = rp["marginal_halfspan"] * a
    wm = rp["marginal_share"] * q
    lower = q - wm / 2
    tiers = [(lower / (n - 1), M - h - spread + spread * k / max(1, n - 2)) for k in range(n - 1)]
    tiers += [(wd, c) for wd, c, _ in _swing(wm, M, h, 0.0)]
    idle = cap - (q + wm / 2)
    if idle > 1e-6:
        ni = 3
        for k in range(ni):
            tiers.append((idle / ni, M + (rp["idle_gap"] + rp["idle_spread"] * k / (ni - 1)) * a))
    mult = mkt.refinery_cap_mult.get(r, 1.0)
    d = mkt.fuel_cost_delta(r)
    return [(wd * mult, c + d) for wd, c in tiers]


# ----------------------------------------------------------------------------- program
def _build(mkt: Market, fixed: bool, demand_scale=None, siting=None):
    demand_scale = demand_scale or {}
    p = mkt.params
    prob = pulp.LpProblem("alumen", pulp.LpMinimize)
    obj = []

    # stage 1: bauxite supply
    g, gsteps = {}, {}
    for i, m in mkt.mines.items():
        if fixed:
            g[(i, 0)] = pulp.LpVariable(_n("g", i, 0), m["q"], m["q"])
            gsteps[i] = [(m["q"], 0.0)]
            continue
        ms = p["mine_supply"]
        st = staircase_supply(m["q"], mkt.mine_netback[i], ms["elasticity"], ms["band"], ms["steps"],
                              ms["inframarginal_cost_share"])
        av = mkt.mine_avail.get(i, 1.0)
        st = [(w * av, c) for w, c in st]
        gsteps[i] = st
        for k, (w, c) in enumerate(st):
            g[(i, k)] = pulp.LpVariable(_n("g", i, k), 0, w)
            obj.append(c * g[(i, k)])
    xb = {k: pulp.LpVariable(_n("xb", *k), 0) for k in mkt.baux_freight}
    obj += [mkt.baux_freight[k] * v for k, v in xb.items()]

    # stage 2: refining
    zr, rtiers = {}, {}
    for r, rf in mkt.refineries.items():
        if fixed:
            zr[(r, 0)] = pulp.LpVariable(_n("zr", r, 0), rf["q"], rf["q"])
            rtiers[r] = [(rf["q"], 0.0)]
            continue
        rtiers[r] = refinery_tiers(mkt, r)
        for k, (w, c) in enumerate(rtiers[r]):
            zr[(r, k)] = pulp.LpVariable(_n("zr", r, k), 0, w)
            obj.append(c * zr[(r, k)])
    xa = {k: pulp.LpVariable(_n("xa", *k), 0) for k in mkt.alum_freight}
    obj += [mkt.alum_freight[k] * v for k, v in xa.items()]

    # stage 3: smelting
    zs, stiers = {}, {}
    for s, sm in mkt.smelters.items():
        if fixed:
            zs[(s, 0)] = pulp.LpVariable(_n("zs", s, 0), sm["q"], sm["q"])
            stiers[s] = [(sm["q"], 0.0, 0.0)]
            continue
        stiers[s] = smelter_tiers(mkt, s)
        for k, (w, c, _) in enumerate(stiers[s]):
            zs[(s, k)] = pulp.LpVariable(_n("zs", s, k), 0, w)
            obj.append(c * zs[(s, k)])
    # optional greenfield capacity (siting module)
    nb, zn = {}, {}
    if siting:
        for s, blocks in siting.items():
            for b, cand in enumerate(blocks):
                nb[(s, b)] = pulp.LpVariable(_n("cap_new", s, b), 0, cand["max"])
                zn[(s, b)] = pulp.LpVariable(_n("zn", s, b), 0)
                obj.append(cand["annuity"] * nb[(s, b)] + cand["opex"] * zn[(s, b)])
                prob += zn[(s, b)] <= nb[(s, b)], _n("newcap", s, b)
    y = {k: pulp.LpVariable(_n("y", *k), 0) for k in mkt.metal_freight}
    obj += [(mkt.metal_freight[k] + mkt.tariff.get(k, 0.0)) * v for k, v in y.items()]

    # demand
    d, dsteps = {}, {}
    for j, dm in mkt.demand.items():
        q = dm["q"] * demand_scale.get(j, 1.0)
        if fixed:
            d[(j, 0)] = pulp.LpVariable(_n("d", j, 0), q, q)
            dsteps[j] = [(q, 0.0)]
            continue
        price = mkt.demand_price[j]
        dsteps[j] = staircase_demand(q, price, dm["elasticity"], qmax_mult=p["demand_qmax_mult"])
        for k, (w, wtp) in enumerate(dsteps[j]):
            d[(j, k)] = pulp.LpVariable(_n("d", j, k), 0, w)
            obj.append(-wtp * d[(j, k)])

    prob += pulp.lpSum(obj)

    # balances (each written so that its dual is the value at the node)
    for i in mkt.mines:
        prob += (pulp.lpSum(v for (a, k), v in g.items() if a == i)
                 - pulp.lpSum(v for (a, r), v in xb.items() if a == i) == 0), _n("mine", i)
        if i in mkt.mine_cap and not fixed:
            prob += (pulp.lpSum(v for (a, r), v in xb.items() if a == i and r != i) <= mkt.mine_cap[i]), _n("quota", i)
    for r in mkt.refineries:
        prob += (pulp.lpSum(v for (a, b), v in xb.items() if b == r)
                 - pulp.lpSum(v for (a, k), v in zr.items() if a == r) == 0), _n("refin", r)
        prob += (pulp.lpSum(v for (a, k), v in zr.items() if a == r)
                 - pulp.lpSum(v for (a, b), v in xa.items() if a == r) == 0), _n("refout", r)
    for s in mkt.smelters:
        new = pulp.lpSum(v for (a, b), v in zn.items() if a == s)
        prob += (pulp.lpSum(v for (a, b), v in xa.items() if b == s)
                 - pulp.lpSum(v for (a, k), v in zs.items() if a == s) - new == 0), _n("smin", s)
        prob += (pulp.lpSum(v for (a, k), v in zs.items() if a == s) + new
                 - pulp.lpSum(v for (a, b), v in y.items() if a == s) == 0), _n("smout", s)
    for j in mkt.demand:
        prob += (pulp.lpSum(v for (a, b), v in y.items() if b == j)
                 - pulp.lpSum(v for (a, k), v in d.items() if a == j) == 0), _n("dem", j)
    return prob, dict(g=g, xb=xb, zr=zr, xa=xa, zs=zs, y=y, d=d, gsteps=gsteps, rtiers=rtiers,
                      stiers=stiers, dsteps=dsteps, nb=nb, zn=zn)


# ----------------------------------------------------------------------------- prices
def _potentials(links, flows, anchor_node, anchor_value):
    """Node prices for one transport stage with fixed flows.

    links: {(o, d): cost}; flows: {(o, d): qty}. Prices satisfy p_d = p_o + c on used
    links and p_d <= p_o + c on all links. The anchor node is pinned; components not
    connected to it through used links are placed at import parity (the highest level
    consistent with no arbitrage), or export parity if they have no import option.
    Origins are keyed ('o', name) and destinations ('d', name).
    """
    used = {k for k, v in flows.items() if v > 1e-7}
    adj = {}
    for (o, d) in used:
        adj.setdefault(("o", o), []).append((("d", d), links[(o, d)]))
        adj.setdefault(("d", d), []).append((("o", o), -links[(o, d)]))
    nodes = {("o", o) for o, _ in links} | {("d", d) for _, d in links}

    def component(start, base):
        comp, stack = {start: base}, [start]
        while stack:
            n = stack.pop()
            for m, c in adj.get(n, []):
                if m not in comp:
                    comp[m] = comp[n] + c
                    stack.append(m)
        return comp

    price = component(anchor_node, anchor_value)
    pending = [n for n in nodes if n not in price]
    while pending:
        best = None
        for n in pending:
            comp = component(n, 0.0)
            ub, lb = math.inf, -math.inf
            for m, rel in comp.items():
                kind, name = m
                for (o, d), c in links.items():
                    if kind == "d" and d == name and ("o", o) in price:
                        ub = min(ub, price[("o", o)] + c - rel)
                    if kind == "o" and o == name and ("d", d) in price:
                        lb = max(lb, price[("d", d)] - c - rel)
            if ub < math.inf or lb > -math.inf:
                best = (comp, ub if ub < math.inf else lb)
                break
        if best is None:
            raise RuntimeError("isolated component with no price link")
        comp, t = best
        for m, rel in comp.items():
            price[m] = rel + t
        pending = [n for n in nodes if n not in price]
    return price


def tariff_rates(mkt: Market, override: dict | None = None) -> dict:
    """{(origin, dest): ad valorem rate} from the data file, with scenario overrides
    {(origin, dest): rate} or {('*', dest): rate}."""
    override = override or {}
    rates = {}
    for dest, t in mkt.raw["tariffs"].items():
        for (s, j) in mkt.metal_freight:
            if j != dest:
                continue
            if t["origins"] == "all":
                if s in ("USA",) and dest == "North_Am":
                    continue
                rates[(s, j)] = t["rate"]
            elif s in t["origins"]:
                rates[(s, j)] = t["rate"]
    for (o, j), r in override.items():
        if o == "*":
            for (s, jj) in list(rates):
                if jj == j:
                    rates[(s, jj)] = r
        else:
            rates[(o, j)] = r
    return {k: v for k, v in rates.items() if v > 0}


def solve_fixed(mkt: Market, iters: int = 4) -> dict:
    """Least-cost routing of observed 2025 quantities and the implied anchored prices."""
    rates = tariff_rates(mkt)
    origin_price = {s: mkt.lme for s in mkt.smelters}
    for _ in range(iters):
        mkt.tariff = {k: r * origin_price[k[0]] for k, r in rates.items()}
        prob, V = _build(mkt, fixed=True)
        prob.solve(_solver())
        if pulp.LpStatus[prob.status] != "Optimal":
            raise RuntimeError(f"calibration LP not optimal: {pulp.LpStatus[prob.status]}")
        val = lambda v: v.value() or 0.0
        mlinks = {k: mkt.metal_freight[k] + mkt.tariff.get(k, 0.0) for k in mkt.metal_freight}
        pm = _potentials(mlinks, {k: val(v) for k, v in V["y"].items()},
                         ("d", mkt.meta["metal_anchor"]), mkt.lme)
        origin_price = {s: pm[("o", s)] for s in mkt.smelters}
    pa = _potentials(mkt.alum_freight, {k: val(v) for k, v in V["xa"].items()},
                     ("o", mkt.meta["alumina_anchor"]), mkt.meta["alumina_price"] * mkt.a)
    pb = _potentials(mkt.baux_freight, {k: val(v) for k, v in V["xb"].items()},
                     ("d", mkt.meta["bauxite_anchor"]),
                     mkt.meta["bauxite_price"] * mkt.bauxite_t(mkt.meta["bauxite_anchor_mine"]))
    res = dict(status="Optimal", tariff=dict(mkt.tariff))
    res["baux_fob"] = {i: pb[("o", i)] for i in mkt.mines}
    res["baux_delivered"] = {r: pb[("d", r)] for r in mkt.refineries}
    res["alum_origin"] = {r: pa[("o", r)] for r in mkt.refineries}
    res["alum_delivered"] = {s: pa[("d", s)] for s in mkt.smelters}
    res["metal_origin"] = {s: pm[("o", s)] for s in mkt.smelters}
    res["metal_delivered"] = {j: pm[("d", j)] for j in mkt.demand}
    res["baux_flows"] = {k: val(v) for k, v in V["xb"].items() if val(v) > 1e-6}
    res["alum_flows"] = {k: val(v) for k, v in V["xa"].items() if val(v) > 1e-6}
    res["metal_flows"] = {k: val(v) for k, v in V["y"].items() if val(v) > 1e-6}
    return res


def _collect(mkt: Market, prob, V) -> dict:
    val = lambda v: v.value() or 0.0
    C = prob.constraints
    pi = lambda name: C[name].pi
    a = mkt.a
    res = dict(status=pulp.LpStatus[prob.status])
    res["baux_fob"] = {i: pi(_n("mine", i)) for i in mkt.mines}
    res["baux_delivered"] = {r: pi(_n("refin", r)) for r in mkt.refineries}
    res["alum_origin"] = {r: pi(_n("refout", r)) for r in mkt.refineries}
    res["alum_delivered"] = {s: pi(_n("smin", s)) for s in mkt.smelters}
    res["metal_origin"] = {s: pi(_n("smout", s)) for s in mkt.smelters}
    res["metal_delivered"] = {j: pi(_n("dem", j)) for j in mkt.demand}
    res["refinery_margin"] = {r: res["alum_origin"][r] - res["baux_delivered"][r] for r in mkt.refineries}
    res["smelter_margin"] = {s: res["metal_origin"][s] - res["alum_delivered"][s] for s in mkt.smelters}
    res["quota_rent"] = {i: -C[_n("quota", i)].pi for i in mkt.mine_cap if _n("quota", i) in C}
    # physical-unit headline prices
    res["alumina_fob_australia"] = res["alum_origin"]["Australia"] / a
    res["bauxite_cif_china_guinea"] = res["baux_delivered"]["China"] / mkt.bauxite_t("Guinea")
    res["bauxite_fob_guinea"] = res["baux_fob"]["Guinea"] / mkt.bauxite_t("Guinea")
    # quantities
    res["mine"] = {i: sum(val(v) for (b, k), v in V["g"].items() if b == i) for i in mkt.mines}
    res["refine"] = {r: sum(val(v) for (b, k), v in V["zr"].items() if b == r) for r in mkt.refineries}
    res["new_capacity"] = {s: sum(val(v) for (a, b), v in V["nb"].items() if a == s) for s in mkt.smelters}
    res["new_output"] = {s: sum(val(v) for (a, b), v in V["zn"].items() if a == s) for s in mkt.smelters}
    res["smelt"] = {s: sum(val(v) for (b, k), v in V["zs"].items() if b == s) + res["new_output"][s]
                    for s in mkt.smelters}
    res["cons"] = {j: sum(val(v) for (b, k), v in V["d"].items() if b == j) for j in mkt.demand}
    res["baux_flows"] = {k: val(v) for k, v in V["xb"].items() if val(v) > 1e-6}
    res["alum_flows"] = {k: val(v) for k, v in V["xa"].items() if val(v) > 1e-6}
    res["metal_flows"] = {k: val(v) for k, v in V["y"].items() if val(v) > 1e-6}
    # surplus accounting, US$ million per year
    ps_m = {}
    for i in mkt.mines:
        ps_m[i] = sum((res["baux_fob"][i] - c) * val(V["g"][(i, k)]) for k, (_, c) in enumerate(V["gsteps"][i])) / 1e3
    ps_r = {}
    for r in mkt.refineries:
        ps_r[r] = sum((res["refinery_margin"][r] - c) * val(V["zr"][(r, k)])
                      for k, (_, c) in enumerate(V["rtiers"][r])) / 1e3
    ps_s = {}
    for s in mkt.smelters:
        ps_s[s] = sum((res["smelter_margin"][s] - c) * val(V["zs"][(s, k)])
                      for k, (_, c, _) in enumerate(V["stiers"][s])) / 1e3
    cs = {}
    for j in mkt.demand:
        cs[j] = sum((wtp - res["metal_delivered"][j]) * val(V["d"][(j, k)])
                    for k, (_, wtp) in enumerate(V["dsteps"][j])) / 1e3
    res["ps_mine"], res["ps_refine"], res["ps_smelt"], res["cs"] = ps_m, ps_r, ps_s, cs
    res["tariff_revenue"] = sum(mkt.tariff.get(k, 0.0) * v for k, v in res["metal_flows"].items()) / 1e3
    res["power_use_twh"] = {s: res["smelt"][s] * mkt.smelters[s]["kwh"] / 1e3 for s in mkt.smelters}
    res["objective"] = pulp.value(prob.objective)
    return res


def solve_spe(mkt: Market, demand_scale=None, siting=None) -> dict:
    prob, V = _build(mkt, fixed=False, demand_scale=demand_scale, siting=siting)
    prob.solve(_solver())
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"SPE not optimal: {pulp.LpStatus[prob.status]}")
    return _collect(mkt, prob, V)


def solve_with_tariff(mkt: Market, override: dict | None = None, iters: int = 5, **kw) -> dict:
    """Solve with ad valorem duties re-based on the equilibrium smelter-origin price by
    fixed-point iteration. `override` changes rates: {(origin, dest): r} or {('*', dest): r}."""
    m = mkt.copy()
    rates = tariff_rates(m, override)
    res = solve_spe(m, **kw)
    for _ in range(iters):
        m.tariff = {k: r * max(0.0, res["metal_origin"][k[0]]) for k, r in rates.items()}
        res = solve_spe(m, **kw)
    res["tariff_applied"] = dict(m.tariff)
    res["tariff_revenue"] = sum(m.tariff.get(k, 0.0) * v for k, v in res["metal_flows"].items()) / 1e3
    return res


def arbitrage_gaps(mkt: Market, res: dict) -> dict:
    """Delivered minus (origin + freight + tariff) on every active link of each stage."""
    gaps = {}
    tariff = res.get("tariff_applied", mkt.tariff)
    for (i, r) in res["baux_flows"]:
        gaps[("b", i, r)] = res["baux_delivered"][r] - res["baux_fob"][i] - mkt.baux_freight[(i, r)]
    for (r, s) in res["alum_flows"]:
        gaps[("a", r, s)] = res["alum_delivered"][s] - res["alum_origin"][r] - mkt.alum_freight[(r, s)]
    for (s, j) in res["metal_flows"]:
        gaps[("m", s, j)] = (res["metal_delivered"][j] - res["metal_origin"][s] - mkt.metal_freight[(s, j)]
                             - tariff.get((s, j), 0.0))
    return gaps
