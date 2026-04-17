from docplex.mp.model import Model
import pandas as pd
from collections import defaultdict
import os

# ---------------- Parameters ----------------------------------------------------------
R = 500         # walking distance limit
P = 11          # total stop candidates
DEMAND_CSV = "demand.csv"
STOPS_CSV  = "stops.csv"
PAIRS_CSV  = "pairs.csv"
TIME_LIMIT_SEC = 300
MIP_GAP = 1e-4

STATIC_STOPS   = set([]) 
FORBIDDEN_STOPS = set([]) 

# ---------------- Data ---------------------------------------------------------------------------------
demand_df = pd.read_csv(DEMAND_CSV)[["demand_id","weight"]].copy()
stops_df  = pd.read_csv(STOPS_CSV)[["stop_id"]].copy()
pairs_df  = pd.read_csv(PAIRS_CSV)[["demand_id","stop_id","network_dist_m"]].copy()

demand_df["demand_id"] = demand_df["demand_id"].astype(str)
stops_df["stop_id"]    = stops_df["stop_id"].astype(str)
pairs_df["demand_id"]  = pairs_df["demand_id"].astype(str)
pairs_df["stop_id"]    = pairs_df["stop_id"].astype(str)

J = stops_df["stop_id"].tolist()

missing_static   = sorted([j for j in STATIC_STOPS   if j not in J])
missing_forbid   = sorted([j for j in FORBIDDEN_STOPS if j not in J])
if missing_static:
    raise ValueError(f"STATIC_STOPS contain IDs not in stops.csv: {missing_static}")
if missing_forbid:
    raise ValueError(f"FORBIDDEN_STOPS contain IDs not in stops.csv: {missing_forbid}")

if len(STATIC_STOPS) > P:
    raise ValueError(f"Number of fixed stops ({len(STATIC_STOPS)}) exceeds P={P}.")

conflict = STATIC_STOPS.intersection(FORBIDDEN_STOPS)
if conflict:
    raise ValueError(f"These stops are both static and forbidden: {sorted(conflict)}")

demand_df = demand_df[demand_df["weight"] > 0].copy()

pairs_feas = pairs_df.loc[pairs_df["network_dist_m"] <= R].copy()
if pairs_feas.empty:
    raise RuntimeError(f"No feasible (i,j) within R={R}m. Check CRS/units or R.")

Ni_series = pairs_feas.groupby("demand_id")["stop_id"].apply(list)
Ni = defaultdict(list, Ni_series.to_dict())

I = demand_df["demand_id"].tolist()
J = stops_df["stop_id"].tolist()
w = dict(zip(demand_df["demand_id"], demand_df["weight"]))

# ---------------- Model -----------------------------------------------------------------------------
m = Model(name="MCLP_network")
m.parameters.timelimit = TIME_LIMIT_SEC
m.parameters.mip.tolerances.mipgap = MIP_GAP
m.context.cplex_parameters.randomseed = 42

# Decision variables
x = m.binary_var_dict(J, name="x")   # 1 if stop j is opened
y = m.binary_var_dict(I, name="y")   # 1 if demand i is covered

for j in J:
    if j in STATIC_STOPS:
        # force open
        x[j].lb = 1
    if j in FORBIDDEN_STOPS:
        # force closed
        x[j].ub = 0

for i in I:
    cand = Ni.get(i, [])
    if cand:
        m.add_constraint(y[i] <= m.sum(x[j] for j in cand), ctname=f"cover_{i}")
    else:
        m.add_constraint(y[i] == 0, ctname=f"cover_impossible_{i}")

m.add_constraint(m.sum(x[j] for j in J) == P, ctname="budget")

# Objective
m.maximize(m.sum(w[i] * y[i] for i in I))

# ---------------- Solve ------------------------------------------------------------------------
sol = m.solve(log_output=True)
if not sol:
    raise RuntimeError("No solution returned. Check feasibility and data integrity.")

# ---------------- Results ------------------------------------------------------------------------
chosen_stops    = [j for j in J if x[j].solution_value > 0.5]
covered_demand  = [i for i in I if y[i].solution_value > 0.5]

reachable_demand = [i for i in I if Ni.get(i)]
reachable_count  = len(reachable_demand)

covered_pop = float(sum(w[i] for i in covered_demand))
total_pop_global = float(sum(w.values()))
total_pop_reachable = float(sum(w[i] for i in reachable_demand))

coverage_pct_global     = (covered_pop / total_pop_global * 100.0) if total_pop_global > 0 else 0.0
coverage_pct_reachable  = (covered_pop / total_pop_reachable * 100.0) if total_pop_reachable > 0 else 0.0

opened = set(chosen_stops)
pairs_open = pairs_feas[pairs_feas["stop_id"].isin(opened)].copy()
nearest = (pairs_open.sort_values(["demand_id","network_dist_m"])
                    .drop_duplicates("demand_id"))
assignment = nearest[nearest["demand_id"].isin(covered_demand)].copy()
assignment = assignment.rename(columns={"network_dist_m": "walk_dist_m"})
avg_walk = float(assignment["walk_dist_m"].mean()) if not assignment.empty else 0.0
median_walk = float(assignment["walk_dist_m"].median()) if not assignment.empty else 0.0

print("\n--------------------------------------- MCLP (Network-Based) ------------------------------------------")
print(f"R = {R} m | P = {P} stops")
if STATIC_STOPS:
    print(f"Fixed stops: {sorted(STATIC_STOPS)}  (count={len(STATIC_STOPS)})")
if FORBIDDEN_STOPS:
    print(f"Forbidden stops: {sorted(FORBIDDEN_STOPS)}  (count={len(FORBIDDEN_STOPS)})")
print(f"Chosen stops ({len(chosen_stops)}): {chosen_stops[:20]}{'...' if len(chosen_stops)>20 else ''}")
print(f"Covered demand: {len(covered_demand)} / {len(I)}  "
      f"(reachable AOI demand: {reachable_count})")
print(f"Population covered: {covered_pop:.0f}")
print(f"  • % of GLOBAL pop:    {coverage_pct_global:.2f}% (denom = {total_pop_global:.0f})")
print(f"  • % of REACHABLE AOI: {coverage_pct_reachable:.2f}% (denom = {total_pop_reachable:.0f})")
print(f"Avg walk (covered): {avg_walk:.1f} m | Median: {median_walk:.1f} m")
print(f"MIP gap: {m.solve_details.mip_relative_gap:.2e} | Time: {m.solve_details.time:.2f}s")

# Outputs
pd.DataFrame({"stop_id": chosen_stops}).to_csv("mclp_chosen_stops.csv", index=False)
pd.DataFrame({"demand_id": covered_demand}).to_csv("mclp_covered_demand.csv", index=False)
assignment[["demand_id","stop_id","walk_dist_m"]].to_csv("mclp_assignment.csv", index=False)
pd.DataFrame({"demand_id": reachable_demand}).to_csv("mclp_reachable_aoi.csv", index=False)

# Summary
summary_row = {
    "R_m": R,
    "P": P,
    "fixed_cnt": len(STATIC_STOPS),
    "fixed_ids": ";".join(sorted(STATIC_STOPS)) if STATIC_STOPS else "",
    "forbidden_cnt": len(FORBIDDEN_STOPS),
    "forbidden_ids": ";".join(sorted(FORBIDDEN_STOPS)) if FORBIDDEN_STOPS else "",
    "covered_pop": covered_pop,
    "total_pop_global": total_pop_global,
    "total_pop_reachable": total_pop_reachable,
    "coverage_pct_global": coverage_pct_global,
    "coverage_pct_reachable": coverage_pct_reachable,
    "avg_walk_m": avg_walk,
    "median_walk_m": median_walk,
    "chosen_stop_ids": ";".join(chosen_stops),

    "reachable_demand_cnt": reachable_count,
    "covered_demand_cnt": len(covered_demand),
    
    "mip_gap": m.solve_details.mip_relative_gap,
    "runtime_s": m.solve_details.time
}

summary_file = "mclp_run_summary.csv"
if os.path.exists(summary_file):
    existing = pd.read_csv(summary_file)
    updated = pd.concat([existing, pd.DataFrame([summary_row])], ignore_index=True)
    updated.to_csv(summary_file, index=False)
else:
    pd.DataFrame([summary_row]).to_csv(summary_file, index=False)
