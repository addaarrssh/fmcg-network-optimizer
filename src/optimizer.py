"""
Multi-Echelon FMCG Supply Chain Network & Freight Cost Optimizer
Problem Formulation: Two-Echelon Capacitated Facility Location Problem (2E-CFLP)
Context: FMCG Packaged Goods (Tea & Staples) Distribution in Eastern India
Solves trade-offs between Plant-to-Hub FTL Linehaul Freight, Hub Fixed Rent,
and Hub-to-Distributor LTL Secondary Freight using Mixed-Integer Linear Programming (MILP).
"""

import json
from pathlib import Path

import numpy as np
import pulp

OUT = Path(__file__).resolve().parent.parent / "outputs"
KM_PER_DAY = 400  # what a loaded truck covers in a day

def generate_fmcg_network_data():
    """Simulated demand and cost figures placed on real Eastern India towns."""
    # 1. Manufacturing Plants (Tier 1 Sourcing Nodes)
    plants = {
        "Kolkata_Plant": {"lat": 22.5726, "lon": 88.3639, "capacity_tons": 1800, "prod_cost_per_ton": 3200},
        "Jamshedpur_Plant": {"lat": 22.8046, "lon": 86.2029, "capacity_tons": 1400, "prod_cost_per_ton": 3100}
    }

    # 2. Candidate Regional Distribution Centers (Tier 2 Candidate Mother Hubs)
    # Fixed monthly costs include lease rent, administration, utilities, and safety stock holding overhead
    candidate_hubs = {
        "Ranchi_Hub": {"lat": 23.3441, "lon": 85.3096, "fixed_rent_monthly": 520000, "throughput_cap_tons": 1500, "handling_cost_per_ton": 220},
        "Patna_Hub": {"lat": 25.5941, "lon": 85.1376, "fixed_rent_monthly": 580000, "throughput_cap_tons": 1600, "handling_cost_per_ton": 240},
        "Dankuni_Hub": {"lat": 22.6841, "lon": 88.2981, "fixed_rent_monthly": 640000, "throughput_cap_tons": 1800, "handling_cost_per_ton": 210},
        "Bhubaneswar_Hub": {"lat": 20.2961, "lon": 85.8245, "fixed_rent_monthly": 510000, "throughput_cap_tons": 1400, "handling_cost_per_ton": 230},
        "Siliguri_Hub": {"lat": 26.7271, "lon": 88.3953, "fixed_rent_monthly": 490000, "throughput_cap_tons": 1100, "handling_cost_per_ton": 250},
        "Asansol_Hub": {"lat": 23.6739, "lon": 86.9524, "fixed_rent_monthly": 460000, "throughput_cap_tons": 1000, "handling_cost_per_ton": 230}
    }

    # 3. Customer / Distributor Demand Clusters (Tier 3 Regional Demand Points - 25 Key East India Towns)
    demand_nodes = {
        "Ranchi_Dist": {"lat": 23.36, "lon": 85.33, "demand_tons": 140},
        "Jamshedpur_Dist": {"lat": 22.80, "lon": 86.18, "demand_tons": 160},
        "Dhanbad_Dist": {"lat": 23.79, "lon": 86.43, "demand_tons": 120},
        "Bokaro_Dist": {"lat": 23.66, "lon": 86.15, "demand_tons": 110},
        "Hazaribagh_Dist": {"lat": 23.99, "lon": 85.36, "demand_tons": 65},
        "Deoghar_Dist": {"lat": 24.48, "lon": 86.70, "demand_tons": 70},
        "Patna_Dist": {"lat": 25.61, "lon": 85.14, "demand_tons": 240},
        "Gaya_Dist": {"lat": 24.79, "lon": 85.00, "demand_tons": 95},
        "Muzaffarpur_Dist": {"lat": 26.12, "lon": 85.39, "demand_tons": 130},
        "Bhagalpur_Dist": {"lat": 25.24, "lon": 86.98, "demand_tons": 105},
        "Darbhanga_Dist": {"lat": 26.15, "lon": 85.90, "demand_tons": 85},
        "Purnia_Dist": {"lat": 25.77, "lon": 87.47, "demand_tons": 75},
        "Kolkata_Central_Dist": {"lat": 22.57, "lon": 88.36, "demand_tons": 320},
        "Howrah_Dist": {"lat": 22.59, "lon": 88.31, "demand_tons": 180},
        "Siliguri_Dist": {"lat": 26.72, "lon": 88.42, "demand_tons": 140},
        "Durgapur_Dist": {"lat": 23.52, "lon": 87.31, "demand_tons": 115},
        "Asansol_Dist": {"lat": 23.68, "lon": 86.98, "demand_tons": 110},
        "Kharagpur_Dist": {"lat": 22.34, "lon": 87.32, "demand_tons": 85},
        "Malda_Dist": {"lat": 25.01, "lon": 88.14, "demand_tons": 70},
        "Bhubaneswar_Dist": {"lat": 20.30, "lon": 85.83, "demand_tons": 190},
        "Cuttack_Dist": {"lat": 20.46, "lon": 85.88, "demand_tons": 130},
        "Rourkela_Dist": {"lat": 22.24, "lon": 84.88, "demand_tons": 95},
        "Sambalpur_Dist": {"lat": 21.46, "lon": 83.97, "demand_tons": 80},
        "Balasore_Dist": {"lat": 21.49, "lon": 86.93, "demand_tons": 75},
        "Berhampur_Dist": {"lat": 19.31, "lon": 84.79, "demand_tons": 65}
    }

    return plants, candidate_hubs, demand_nodes

def haversine_distance(lat1, lon1, lat2, lon2, circuity=1.22):
    """Calculates road distance approximation using Haversine formula and Indian highway circuity factor."""
    R = 6371.0 # Earth radius in km
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c * circuity

def solve_network_optimization(plants, candidate_hubs, demand_nodes, max_lead_days=2, force_all_open=False):
    """
    Formulates and solves the Two-Echelon Capacitated Facility Location MILP.
    Primary Freight: 16-ton FTL (Full Truckload) trunking at Rs. 3.4 / ton-km.
    Secondary Freight: 3-ton LTL (Less-than-truckload) regional delivery at Rs. 5.8 / ton-km.
    """
    prob = pulp.LpProblem("FMCG_Network_Optimizer", pulp.LpMinimize)

    # Decision Variables
    # 1. Binary Hub opening decisions
    y = {j: pulp.LpVariable(f"Open_Hub_{j}", cat=pulp.LpBinary) for j in candidate_hubs.keys()}

    # 2. Continuous primary flow from plant to hub (tons)
    x = {(i, j): pulp.LpVariable(f"Primary_Flow_{i}_{j}", lowBound=0, cat=pulp.LpContinuous)
         for i in plants.keys() for j in candidate_hubs.keys()}

    # 3. Continuous secondary flow from hub to distributor (tons)
    w = {(j, k): pulp.LpVariable(f"Secondary_Flow_{j}_{k}", lowBound=0, cat=pulp.LpContinuous)
         for j in candidate_hubs.keys() for k in demand_nodes.keys()}

    # Cost parameters
    FTL_RATE = 3.4 # Rs / ton-km
    LTL_RATE = 5.8 # Rs / ton-km

    # Compute Distance Matrices
    primary_dist = {}
    for i, p_info in plants.items():
        for j, h_info in candidate_hubs.items():
            primary_dist[(i, j)] = haversine_distance(p_info["lat"], p_info["lon"], h_info["lat"], h_info["lon"])

    secondary_dist = {}
    for j, h_info in candidate_hubs.items():
        for k, d_info in demand_nodes.items():
            secondary_dist[(j, k)] = haversine_distance(h_info["lat"], h_info["lon"], d_info["lat"], d_info["lon"])

    # Objective Function
    # Fixed Hub Rent + Hub Throughput Handling + Primary Freight + Secondary Freight
    fixed_hub_cost = pulp.lpSum(candidate_hubs[j]["fixed_rent_monthly"] * y[j] for j in candidate_hubs.keys())
    handling_cost = pulp.lpSum(candidate_hubs[j]["handling_cost_per_ton"] * pulp.lpSum(w[(j, k)] for k in demand_nodes.keys()) for j in candidate_hubs.keys())
    primary_freight = pulp.lpSum(FTL_RATE * primary_dist[(i, j)] * x[(i, j)] for i in plants.keys() for j in candidate_hubs.keys())
    secondary_freight = pulp.lpSum(LTL_RATE * secondary_dist[(j, k)] * w[(j, k)] for j in candidate_hubs.keys() for k in demand_nodes.keys())

    prob += fixed_hub_cost + handling_cost + primary_freight + secondary_freight, "Total_Logistics_Cost"

    # Constraints
    # 1. Demand Fulfillment
    for k, d_info in demand_nodes.items():
        prob += pulp.lpSum(w[(j, k)] for j in candidate_hubs.keys()) == d_info["demand_tons"], f"Demand_Satisfaction_{k}"

    # 2. Flow Conservation at Hubs (Inflow = Outflow)
    for j in candidate_hubs.keys():
        prob += pulp.lpSum(x[(i, j)] for i in plants.keys()) == pulp.lpSum(w[(j, k)] for k in demand_nodes.keys()), f"Flow_Balance_{j}"

    # 3. Hub Capacity and Logical Activation
    for j, h_info in candidate_hubs.items():
        prob += pulp.lpSum(w[(j, k)] for k in demand_nodes.keys()) <= h_info["throughput_cap_tons"] * y[j], f"Hub_Capacity_{j}"

    # 4. Plant Capacity
    for i, p_info in plants.items():
        prob += pulp.lpSum(x[(i, j)] for j in candidate_hubs.keys()) <= p_info["capacity_tons"], f"Plant_Capacity_{i}"

    # 5. Lead time: a hub may serve a distributor only if it is close enough
    if max_lead_days is not None:
        for (j, k), km in secondary_dist.items():
            if km > max_lead_days * KM_PER_DAY:
                prob += w[(j, k)] == 0, f"Lead_Time_{j}_{k}"

    # 6. The baseline keeps all six depots open
    if force_all_open:
        for j in candidate_hubs:
            prob += y[j] == 1, f"Force_Open_{j}"

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        return {"status": status, "total_cost": None, "opened_hubs": []}
    total_cost = pulp.value(prob.objective)

    opened_hubs = [j for j in candidate_hubs.keys() if pulp.value(y[j]) > 0.5]

    return {
        "status": status,
        "total_cost": total_cost,
        "opened_hubs": opened_hubs,
        "longest_delivery_km": max(secondary_dist[jk] for jk in w if pulp.value(w[jk]) > 1e-6),
        "y": {j: pulp.value(y[j]) for j in candidate_hubs.keys()},
        "primary_flow": {(i, j): pulp.value(x[(i, j)]) for i in plants.keys() for j in candidate_hubs.keys() if pulp.value(x[(i, j)]) > 0},
        "secondary_flow": {(j, k): pulp.value(w[(j, k)]) for j in candidate_hubs.keys() for k in demand_nodes.keys() if pulp.value(w[(j, k)]) > 0},
        "cost_breakdown": {
            "fixed_rent": sum(candidate_hubs[j]["fixed_rent_monthly"] * pulp.value(y[j]) for j in candidate_hubs.keys()),
            "handling": sum(candidate_hubs[j]["handling_cost_per_ton"] * sum(pulp.value(w[(j, k)]) for k in demand_nodes.keys()) for j in candidate_hubs.keys()),
            "primary_freight": sum(FTL_RATE * primary_dist[(i, j)] * pulp.value(x[(i, j)]) for i in plants.keys() for j in candidate_hubs.keys()),
            "secondary_freight": sum(LTL_RATE * secondary_dist[(j, k)] * pulp.value(w[(j, k)]) for j in candidate_hubs.keys() for k in demand_nodes.keys())
        }
    }

def plot(base, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plants, hubs, demand = generate_fmcg_network_data()
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharex=True, sharey=True, facecolor="#f7f7f5")
    colours = dict(zip(hubs, ["#0b7285", "#e67700", "#d9480f", "#5f3dc4", "#2b8a3e", "#a61e4d"]))
    for ax, res, title in ((axes[0], base, "Before: 6 depots"), (axes[1], best, f"After: {len(best['opened_hubs'])} hubs")):
        for (j, k), tons in res["secondary_flow"].items():
            ax.plot([hubs[j]["lon"], demand[k]["lon"]], [hubs[j]["lat"], demand[k]["lat"]],
                    color=colours[j], lw=1 + tons / 70, alpha=0.6)
        ax.scatter([d["lon"] for d in demand.values()], [d["lat"] for d in demand.values()], s=60, color="#1d1d1f", zorder=3)
        for j in res["opened_hubs"]:
            ax.scatter(hubs[j]["lon"], hubs[j]["lat"], s=380, marker="s", color=colours[j], edgecolor="white", lw=2, zorder=4)
            ax.annotate(j.replace("_Hub", ""), (hubs[j]["lon"], hubs[j]["lat"]), xytext=(14, 12),
                        textcoords="offset points", fontsize=15, fontweight="bold", zorder=5)
        ax.set_title(title, fontsize=24, fontweight="bold", loc="left", pad=14)
        ax.set_aspect(1.08)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "network_map.png", dpi=120, facecolor=fig.get_facecolor())


def run():
    data = generate_fmcg_network_data()
    base = solve_network_optimization(*data, force_all_open=True)
    sweep = {d: solve_network_optimization(*data, max_lead_days=d) for d in (1, 1.5, 2, None)}
    best = sweep[2]
    saving = base["total_cost"] - best["total_cost"]
    result = {
        "data": "simulated costs and demand",
        "baseline_monthly_cost_inr": round(base["total_cost"]),
        "optimised_monthly_cost_inr": round(best["total_cost"]),
        "saving_pct": round(100 * saving / base["total_cost"], 1),
        "saving_crore_per_year": round(saving * 12 / 1e7, 2),
        "hubs_open": best["opened_hubs"],
        "longest_delivery_km": round(best["longest_delivery_km"]),
        "cost_breakdown": {n: {k: round(v) for k, v in r["cost_breakdown"].items()} for n, r in (("baseline", base), ("optimised", best))},
        "lead_time_sensitivity": [
            {"max_days": d, "hubs": r["opened_hubs"], "status": r["status"],
             "saving_pct": round(100 * (1 - r["total_cost"] / base["total_cost"]), 1) if r["total_cost"] else None}
            for d, r in sweep.items()],
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "optimization_results.json").write_text(json.dumps(result, indent=2))
    plot(base, best)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
