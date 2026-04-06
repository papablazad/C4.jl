# =============================================================================
# C4.jl — Example Workflow Script
# =============================================================================
#
# This script demonstrates the four main modules of C4.jl in isolation and
# then integrated through the IterationModel.  Run from the repo root with:
#
#   julia --project examples/run_cases.jl
#
# or activate the environment first:
#
#   julia --project
#   include("examples/run_cases.jl")
#
# The test data is in test/Data/.  We use two systems:
#   • toysystem-coppersheet  — single copper-sheet (no transmission) region
#   • toysystem              — three regions A, B, C connected by lines
#
# Internally C4 represents power in units of 100 MW for numerical stability.
# The `powerunits_MW` constant (= 100) is the conversion factor.  All user-
# facing quantities (costs, capacities) are in $/MW and MW respectively.
# =============================================================================

using Dates
using Pkg

Pkg.instantiate()  # install any missing dependencies
using C4.Data
using C4.AdequacyModel
using C4.DispatchModel
using C4.ExpansionModel
using C4.IterationModel

import C4: powerunits_MW            # = 100, used for EUE unit conversion
import Gurobi
import JuMP: optimizer_with_attributes, value, write_to_file

# ── Shared solver configuration ───────────────────────────────────────────────
# Gurobi is the commercial LP/MIP solver used throughout.
# Silence console output for clean script runs; remove the attribute to see
# solver logs.
optimizer = optimizer_with_attributes(
    Gurobi.Optimizer,
)

# Value of Lost Load ($/MWh) — used as the penalty for unserved energy when
# running an economic dispatch that permits curtailment.
voll = 9_000.0

# =============================================================================
# 1.  DATA LOADING
# =============================================================================
# SystemParams(path) reads a directory of CSV files and returns a fully
# populated system object.  The two test systems are relative to wherever the
# script is executed from; adjust the paths if running from a different CWD.

println("\n", "="^72)
println("1. DATA LOADING")
println("="^72)

# Single-region copper-sheet system (no transmission constraints).
# Useful for unit-testing individual modules in isolation.
sys_cs = SystemParams("test/Data/toysystem-coppersheet")
println("Copper-sheet system loaded:")
display(sys_cs)

# Three-region system with inter-regional transmission.
# Regions A, B, C each have different technology mixes and demand profiles.
sys3 = SystemParams("test/Data/toysystem")
println("\nThree-region system loaded:")
display(sys3)

# =============================================================================
# 2.  TIME PROXY / REPRESENTATIVE PERIOD GENERATION
# =============================================================================
# C4 uses "time proxy assignments" to map the full chronology of hours to a
# smaller set of representative days (periods) for tractable optimisation.
#
# daylength sets how many hours constitute one day/period.  The toy data has
# 2-hour days.  Real systems use daylength=24.
#
# Key helpers:
#   fullchronologyperiods  — every day is its own period (no compression)
#   singleperiod           — all days map to one repeated representative period
#   seasonalperiods        — 4 seasonal representatives
#   monthlyperiods         — 12 monthly representatives
#   medoid_timegrouping    — k-medoids clustering on VRE + demand features

println("\n", "="^72)
println("2. TIME PROXY ASSIGNMENT")
println("="^72)

# fullchrono: each day is modelled explicitly — highest fidelity.
fullchrono = fullchronologyperiods(sys3, daylength=2)
println("Full chronology: $(length(fullchrono.periods)) representative periods,",
        " $(length(fullchrono.days)) days total")

# repeatedchrono: one single period repeated for the whole year — fastest,
# but loses chronological diversity.  Often used as starting point for CEM.
repeatedchrono = singleperiod(sys3, daylength=2)
println("Single repeated period: $(length(repeatedchrono.periods)) period(s)")

# =============================================================================
# 3.  MODULE 1 — AdequacyModel (Reliability Assessment / RAM)
# =============================================================================
# The adequacy model uses Sequential Monte Carlo simulation (via PRAS.jl) to
# estimate unserved-energy risk for a given system.
#
# Workflow:
#   AdequacyProblem(sys; samples) → solve(prob) → AdequacyResult
#
# Key output metric: NEUE (Normalised Expected Unserved Energy, ppm of demand).
# A NEUE of 100 means the system is expected to fail to serve 100 parts per
# million of total energy demand.

println("\n", "="^72)
println("3. ADEQUACY MODEL (RAM) — standalone")
println("="^72)

# ── 3a. Copper-sheet baseline ──────────────────────────────────────────────
println("\n--- Copper-sheet baseline adequacy ---")
ram_cs = AdequacyProblem(sys_cs, samples=1000)
result_cs = solve(ram_cs)
println("Copper-sheet NEUE:")
show_neues(result_cs)

# ── 3b. Three-region baseline ─────────────────────────────────────────────
println("\n--- Three-region baseline adequacy ---")
ram3 = AdequacyProblem(sys3, samples=1000)
result3 = solve(ram3)
println("Three-region NEUE:")
show_neues(result3)

# region_neues returns a Vector{Float64} — one value per region — which is
# useful for programmatic convergence checks.
neues = region_neues(result3)
for (r, reg) in enumerate(sys3.regions)
    println("  Region $(reg.name): NEUE = $(round(neues[r], digits=1)) ppm")
end

# =============================================================================
# 4.  MODULE 2 — DispatchModel (Economic / Reliability PCM)
# =============================================================================
# The dispatch model solves a Production Cost Model (PCM) over a given system
# and chronology using JuMP.  Two dispatch types are available:
#
#   EconomicDispatch    — minimises total generation cost + VOLL × unserved
#                         energy.  Optional `voll` argument enables curtailment.
#   ReliabilityDispatch — maximises available capacity margin; no cost signal.
#
# Workflow:
#   DispatchProblem(sys, dispatch_type, chronology, optimizer[, voll]) →
#       solve!(prob) → cost(prob)

println("\n", "="^72)
println("4. DISPATCH MODEL (PCM) — standalone")
println("="^72)

# ── 4a. Reliability dispatch on the existing three-region system ───────────
println("\n--- Reliability dispatch (existing system) ---")
pcm_rel = DispatchProblem(sys3, ReliabilityDispatch, fullchrono, optimizer)
solve!(pcm_rel)
println("Operating Cost (Reliability): \$$(round(value(cost(pcm_rel)), digits=0))/yr")

# ── 4b. Economic dispatch on the existing system, with curtailment ─────────
println("\n--- Economic dispatch (existing system, VOLL = \$$(voll)/MWh) ---")
pcm_econ = DispatchProblem(sys3, EconomicDispatch, fullchrono, optimizer, voll)
solve!(pcm_econ)
println("Operating Cost (Economic):    \$$(round(value(cost(pcm_econ)), digits=0))/yr")

# ── 4c. Copper-sheet economic dispatch ────────────────────────────────────
println("\n--- Economic dispatch (copper-sheet, single period) ---")
pcm_cs = DispatchProblem(sys_cs, EconomicDispatch, repeatedchrono, optimizer)
solve!(pcm_cs)
println("Operating Cost (Copper-sheet): \$$(round(value(cost(pcm_cs)), digits=0))/yr")

# =============================================================================
# 5.  MODULE 3 — ExpansionModel (Capacity Expansion / CEM)
# =============================================================================
# The expansion model optimises investment in new capacity to meet a
# reliability target at minimum cost, using an embedded dispatch sub-problem.
#
# Key concepts:
#   • max_eues — upper bound on Expected Unserved Energy (EUE) per region.
#     EUE is in internal units (powerunits_MW × hours); convert from ppm
#     (NEUE) using: max_eue[r] = NEUE_ppm × sum(demand[r]) × 1e-6.
#   • nullestimator — a flat (zero-slope) risk estimate; equivalent to
#     ignoring the reliability constraint (it is only approximated via a
#     linearised availability-weighted dispatch).
#   • RiskEstimateParams — piecewise-linear EUE curves built from prior
#     adequacy runs; provides tighter reliability constraints.
#   • ExpansionAdequacyContext — bundles an expansion solution with its
#     subsequent adequacy result, used to build the next risk curve.
#
# Workflow:
#   ExpansionProblem(sys, estimator, max_eues, optimizer) →
#       solve!(prob) → SystemParams(prob) [extract built system]

println("\n", "="^72)
println("5. EXPANSION MODEL (CEM) — standalone")
println("="^72)

# ── EUE targets: 200 ppm of total regional demand ─────────────────────────
# sum(region.demand) is in powerunits_MW × hours; multiplying by 1e-6 / 200
# gives 200 ppm.
max_eues_cs  = [sum(r.demand) / 5000 for r in sys_cs.regions]   # ~200 ppm
max_eues_3r  = [sum(r.demand) / 5000 for r in sys3.regions]     # ~200 ppm
max_neues    = fill(200.0, length(sys3.regions))

# ── 5a. One-shot CEM, no risk curves (copper-sheet) ───────────────────────
println("\n--- One-shot CEM, no risk curves (copper-sheet) ---")
cem_cs = ExpansionProblem(sys_cs, nullestimator(repeatedchrono, 1), max_eues_cs, optimizer)
solve!(cem_cs)
sys_built_cs = SystemParams(cem_cs)
println("Capex:  \$$(round(value(capex(cem_cs)), digits=0))/yr")
println("Opex:   \$$(round(value(opex(cem_cs)),  digits=0))/yr")
println("Total:  \$$(round(value(cost(cem_cs)),  digits=0))/yr")
println("LCOE:   \$$(round(value(lcoe(cem_cs)),  digits=2))/MWh")
display(sys_built_cs)

# ── 5b. One-shot CEM, no risk curves (three-region, full chronology) ───────
println("\n--- One-shot CEM, no risk curves (three-region, full chronology) ---")
cem_1shot = ExpansionProblem(sys3, nullestimator(fullchrono, 3), max_eues_3r, optimizer)
solve!(cem_1shot)
sys_built_1shot = SystemParams(cem_1shot)
println("Capex:  \$$(round(value(capex(cem_1shot)), digits=0))/yr")
println("Opex:   \$$(round(value(opex(cem_1shot)),  digits=0))/yr")
println("Total:  \$$(round(value(cost(cem_1shot)),  digits=0))/yr")
println("LCOE:   \$$(round(value(lcoe(cem_1shot)),  digits=2))/MWh")
display(sys_built_1shot)

# ── 5c. Manual two-pass CEM with risk curves ──────────────────────────────
# Step 1: solve CEM, evaluate adequacy on the result.
# Step 2: build a risk curve from that (expansion, adequacy) pair and resolve.
# Each additional pass adds more context for the piecewise-linear EUE estimate.
println("\n--- Two-pass CEM with risk curves (three-region) ---")

# Pass 1 — use the one-shot build's adequacy result
ram_1shot = AdequacyProblem(sys_built_1shot, samples=1000)
result_1shot = solve(ram_1shot)
show_neues(result_1shot)

curve_data_2pass = [ExpansionAdequacyContext(cem_1shot, result_1shot)]
curve_params_2pass = ExpansionModel.RiskEstimateParams(fullchrono, curve_data_2pass)

cem_2pass = ExpansionProblem(sys3, curve_params_2pass, max_eues_3r, optimizer)
solve!(cem_2pass)
sys_built_2pass = SystemParams(cem_2pass)
println("Pass 2 Total Cost: \$$(round(value(cost(cem_2pass)), digits=0))/yr")
display(sys_built_2pass)

# Evaluate adequacy on the refined build
ram_2pass = AdequacyProblem(sys_built_2pass, samples=1000)
result_2pass = solve(ram_2pass)
println("Post-build adequacy (two-pass):")
show_neues(result_2pass)

# Optionally write the LP file to inspect the model formulation
write_to_file(cem_2pass.model, "examples/cem_2pass.lp")
println("LP file written to examples/cem_2pass.lp")

# =============================================================================
# 6.  MODULE 4 — IterationModel (Integrated RA-CEM Loop)
# =============================================================================
# iterate_ra_cem automates the feedback loop between the CEM and RAM modules:
#
#   Iter 0:  RAM on existing system → baseline NEUE
#   Iter 0 (ASPP): identify most-stressed day → add as stress period
#   Iter k:  CEM with current risk estimates → build
#             RAM on built system → new NEUE
#             Converged? (all regions ≤ max_neue) → stop
#             Otherwise: update risk curves, possibly add another stress period
#
# Key parameters:
#   aspp             — Adaptive Stress Period Placement: adds the day with
#                      highest expected unserved energy as a new representative
#                      period, ensuring stressed conditions are modelled.
#   endog_risk       — Endogenous risk: builds piecewise-linear EUE curves
#                      from all prior adequacy runs to tighten constraints.
#   first_feasible   — Stop at the first build that passes the NEUE target.
#   check_dispatch   — After convergence, run a full-chronology economic PCM
#                      to validate dispatch feasibility.
#   outfile          — Path to a DuckDB file for persistent result storage;
#                      omit or pass "" to skip persistence.
#
# Returns: (cem, ram, pcm)  where pcm is Nothing if check_dispatch=false.

println("\n", "="^72)
println("6. ITERATION MODEL (integrated RA-CEM) — three-region system")
println("="^72)

timestamp = Dates.format(now(), "yyyymmddHHMMSS")
outfile   = "examples/results_$(timestamp).db"

cem_iter, ram_iter, pcm_iter = iterate_ra_cem(
    sys3,                           # base system (existing assets)
    fullchrono,                     # base chronology before ASPP augmentation
    max_neues,                      # per-region NEUE targets [ppm]
    optimizer;
    nsamples            = 1000,     # Monte Carlo samples per adequacy run
    aspp                = true,     # adaptive stress period placement
    endog_risk          = true,     # endogenous piecewise-linear risk curves
    first_feasible      = true,     # stop at first adequately-reliable build
    check_dispatch      = true,     # post-convergence full-chronology PCM
    check_dispatch_voll = voll,     # VOLL for post-convergence dispatch
    outfile             = outfile,  # DuckDB output (remove to skip)
)

println("\nIterative RA-CEM converged.")
sys_built_iter = SystemParams(cem_iter)
display(sys_built_iter)

println("Capex:  \$$(round(value(capex(cem_iter)), digits=0))/yr")
println("Opex:   \$$(round(value(opex(cem_iter)),  digits=0))/yr")
println("Total:  \$$(round(value(cost(cem_iter)),  digits=0))/yr")
println("LCOE:   \$$(round(value(lcoe(cem_iter)),  digits=2))/MWh")

# Final adequacy check on the converged build
println("\nFinal adequacy on converged build:")
ram_final = AdequacyProblem(sys_built_iter, samples=1000)
result_final = solve(ram_final)
show_neues(result_final)

# If check_dispatch was requested, pcm_iter holds the full-chronology dispatch
if !isnothing(pcm_iter)
    println("Full-chronology economic dispatch cost: ",
            "\$$(round(value(cost(pcm_iter)), digits=0))/yr")
end

println("\nResults database written to: $outfile")

# =============================================================================
# 7.  SUMMARY
# =============================================================================
println("\n", "="^72)
println("7. SUMMARY")
println("="^72)
println("""
Module dependency chain:
  Data ──► AdequacyModel  (baseline RAM)
        ──► DispatchModel  (standalone PCM)
        ──► ExpansionModel (CEM with embedded dispatch)
               │
               └── AdequacyModel  (evaluate build)
                       │
                       └── ExpansionModel  (refine with risk curves)
                                    ...
                       IterationModel automates the loop above.

Key design decisions in C4:
  • Power in 100 MW units internally (set by powerunits_MW = 100)
  • EUE targets passed to ExpansionProblem in internal units;
    NEUE targets passed to iterate_ra_cem in ppm
  • Representative periods compress time but ASPP ensures stressed
    hours are always included in the expansion problem
  • Risk curves (piecewise-linear EUE vs. available capacity) are
    the mechanism through which adequacy information flows back into
    the expansion problem — the analogue of Benders optimality cuts
""")
