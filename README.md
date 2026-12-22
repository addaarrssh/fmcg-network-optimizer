# FMCG Distribution Network Optimizer

Which warehouses should stay open? A mixed-integer linear program (PuLP/CBC) for a two-echelon network in Eastern India: 2 plants, 6 candidate hubs, 25 distributors.

![Before and after](outputs/network_map.png)

**Costs and demand are simulated.** The towns are real; no company data is used.

| Monthly cost | 6 depots | 2 hubs |
|---|---|---|
| Rent | ₹32.0 lakh | ₹11.6 lakh |
| Handling | ₹6.9 lakh | ₹6.5 lakh |
| Plant to hub freight | ₹21.6 lakh | ₹7.3 lakh |
| Hub to distributor freight | ₹15.8 lakh | ₹41.8 lakh |
| **Total** | **₹76.3 lakh** | **₹67.3 lakh (-11.8%)** |

The model keeps Ranchi and Dankuni. Last-leg freight more than doubles, but the savings on rent and trunk freight are larger: about ₹1.08 crore a year.

## Faster delivery costs money

| Delivery limit | Hubs needed | Saving |
|---|---|---|
| 2 days (800 km) | 2 | 11.8% |
| 1 day (400 km) | 4 | 6.2% |

So the 2-hub answer is right only if customers accept two-day delivery.

## The model

Minimise rent + handling + inbound freight + outbound freight, subject to: all demand met, flow in = flow out at each hub, hub and plant capacity, and a maximum hub-to-distributor distance.

## Limits

- One average month: no seasonality or demand uncertainty.
- Distance is straight-line × 1.22, not road data.
- Inventory is not modelled separately.

## Run it

```bash
pip install -r requirements.txt
python src/optimizer.py
pytest
```
