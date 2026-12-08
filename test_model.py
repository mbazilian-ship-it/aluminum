"""Basic checks: run with  python -m pytest -q  from the repository root."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from alumen.data import build_market, calibrate
from alumen.model import arbitrage_gaps, solve_spe
from alumen import scenarios as S

M = calibrate(build_market())
BASE = S.run(M)
B = S.summary(M, BASE)


def test_calibration_reproduces_2025_prices_and_quantities():
    assert BASE["status"] == "Optimal"
    assert abs(B["lme"] - M.lme) < 3
    assert abs(B["alumina"] - M.meta["alumina_price"]) < 1
    assert abs(B["bauxite_cif"] - M.meta["bauxite_price"]) < 1
    for s, sm in M.smelters.items():
        assert abs(BASE["smelt"][s] - sm["q"]) < 0.01 * sm["q"] + 5
    for j, d in M.demand.items():
        assert abs(BASE["cons"][j] - d["q"]) < 0.005 * d["q"] + 5


def test_spatial_arbitrage_on_active_links():
    assert max(abs(g) for g in arbitrage_gaps(M, BASE).values()) < 1e-4


def test_us_premium_close_to_tariff_plus_freight():
    assert 0.45 * M.lme < B["us_premium"] < 0.56 * M.lme


def test_gulf_outage_raises_metal_and_lowers_alumina():
    r = S.summary(S.hormuz(M), S.run(S.hormuz(M)))
    assert r["lme"] > B["lme"] + 50
    assert r["alumina"] < B["alumina"]


def test_guinea_ceiling_raises_upstream_prices():
    x = S.guinea_quota(M)
    r = S.summary(x, S.run(x))
    assert r["alumina"] > B["alumina"] + 20 and r["bauxite_cif"] > B["bauxite_cif"] + 5


def test_european_gas_shock_cuts_european_output():
    x = S.europe_gas(M, 10.0)
    r = S.summary(x, S.run(x))
    assert r["smelt"]["Europe"] < B["smelt"]["Europe"] - 300
