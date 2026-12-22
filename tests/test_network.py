import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import optimizer as opt


@pytest.mark.parametrize("days", [1, 1.5, 2])
def test_solution_respects_limits(days):
    plants, hubs, demand = opt.generate_fmcg_network_data()
    r = opt.solve_network_optimization(plants, hubs, demand, max_lead_days=days)
    if r["status"] != "Optimal":
        return
    for k, d in demand.items():
        assert sum(v for (j, kk), v in r["secondary_flow"].items() if kk == k) == pytest.approx(d["demand_tons"])
    for j, h in hubs.items():
        out = sum(v for (jj, k), v in r["secondary_flow"].items() if jj == j)
        assert out <= h["throughput_cap_tons"] + 1e-6
        assert out == pytest.approx(sum(v for (i, jj), v in r["primary_flow"].items() if jj == j), abs=1e-6)
    for i, p in plants.items():
        assert sum(v for (ii, j), v in r["primary_flow"].items() if ii == i) <= p["capacity_tons"] + 1e-6
    assert r["longest_delivery_km"] <= days * opt.KM_PER_DAY


def test_optimum_is_not_worse_than_six_depots():
    data = opt.generate_fmcg_network_data()
    assert (opt.solve_network_optimization(*data)["total_cost"]
            <= opt.solve_network_optimization(*data, force_all_open=True)["total_cost"])
