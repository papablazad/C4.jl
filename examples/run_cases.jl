#!/usr/bin/env julia

# This script mirrors the example workflows in test/runtests.jl, but organizes
# them into clearly separated sections so each module can be run on its own.
#
# What this script demonstrates:
#   1. Data loading from the CSV cases in test/Data.
#   2. Standalone adequacy assessment with PRAS.
#   3. Standalone capacity expansion solves, first without and then with
#      adequacy-derived cuts.
#   4. Standalone dispatch solves on an already built system.
#   5. The full adequacy-expansion feedback loop through IterationModel.
#
# Usage:
#   julia examples/run_cases.jl
#
# Optional:
#   C4_EXAMPLE_SAMPLES=300 julia examples/run_cases.jl
#
# The test environment is activated here because it already includes the
# example solver dependency used by the package demos (HiGHS).

import Pkg

const EXAMPLES_DIR = @__DIR__
const REPO_ROOT    = normpath(joinpath(EXAMPLES_DIR, ".."))
const TEST_ENV     = joinpath(REPO_ROOT, "test")

Pkg.activate(TEST_ENV; io=devnull)

# If the local checkout is not already available in the activated environment,
# add it as a path dependency so `using C4` resolves to this repository.
if Base.find_package("C4") === nothing
    Pkg.develop(path=REPO_ROOT; io=devnull)
end

using Dates

using C4.Data
using C4.AdequacyModel
using C4.DispatchModel
using C4.ExpansionModel
using C4.IterationModel

import HiGHS
import JuMP: optimizer_with_attributes, value, write_to_file

const TOY_DIR = joinpath(REPO_ROOT, "test", "Data", "toysystem")
const COPPERSHEET_DIR = joinpath(REPO_ROOT, "test", "Data", "toysystem-coppersheet")
const OUTPUT_DIR = joinpath(EXAMPLES_DIR, "output")

# The datasets in test/Data contain four hourly points. Using a 2-hour
# "daylength" creates two compact periods and keeps the examples small while
# still exercising the representative-period machinery.
const DAYLENGTH = 2

# This matches the VoLL value used in the existing test/demo file.
const VOLL = 9000.0

# The examples in test/runtests.jl use 1000 sequential Monte Carlo samples.
# Keep that as the default so the behavior is close to the original demo, while
# still allowing an override for faster exploratory runs.
const ADEQUACY_SAMPLES = let raw = get(ENV, "C4_EXAMPLE_SAMPLES", "1000")
    parsed = tryparse(Int, raw)
    isnothing(parsed) && error("C4_EXAMPLE_SAMPLES must be an integer, got '$raw'")
    parsed
end

function make_optimizer()
    return optimizer_with_attributes(
        HiGHS.Optimizer,
        "log_to_console" => false,
    )
end

function header(title::AbstractString)
    println()
    println(repeat("=", 88))
    println(title)
    println(repeat("=", 88))
end

function subheader(title::AbstractString)
    println()
    println(title)
    println(repeat("-", length(title)))
end

function show_system(sys::SystemParams)
    show(stdout, MIME"text/plain"(), sys)
    println()
end

# ExpansionProblem expects regional EUE limits in the package's internal units,
# while most users think in NEUE (ppm). This helper uses the same conversion as
# iterate_ra_cem.
function neue_to_eue_limits(sys::SystemParams, max_neues::Vector{Float64})
    length(max_neues) == length(sys.regions) ||
        error("Expected one NEUE target per region")

    return [
        max_neues[r] * sum(region.demand) * 1e-6
        for (r, region) in enumerate(sys.regions)
    ]
end

function print_expansion_metrics(cem::ExpansionProblem)
    println("Capex: ", value(capex(cem)))
    println("Opex: ", value(opex(cem)))
    println("System Cost: ", value(cost(cem)))
    println("System LCOE: ", value(lcoe(cem)))
end

function maybe_write_model(model, path::String)
    mkpath(dirname(path))
    write_to_file(model, path)
    println("Wrote model: ", path)
end

function run_base_adequacy(sys::SystemParams; samples::Int)
    ram = AdequacyProblem(sys, samples=samples)
    results = solve(ram)
    show_neues(results)
    return results
end

function run_dispatch_examples(sys::SystemParams, chronology::TimeProxyAssignment, optimizer)
    subheader("Standalone DispatchModel Example")

    # ReliabilityDispatch is not an economic model. It builds the available
    # capacity expressions used by the adequacy cuts, so its cost is zero by
    # design.
    reliability_pcm = DispatchProblem(sys, ReliabilityDispatch, chronology, optimizer)
    solve!(reliability_pcm)
    println("Reliability dispatch cost: ", value(cost(reliability_pcm)))

    # EconomicDispatch is the usual production-cost solve. Passing VoLL allows
    # the model to remain feasible by using unserved energy if necessary.
    economic_pcm = DispatchProblem(sys, EconomicDispatch, chronology, optimizer, VOLL)
    solve!(economic_pcm)
    println("Economic dispatch operating cost: ", value(cost(economic_pcm)))

    return reliability_pcm, economic_pcm
end

function run_coppersheet_case(; samples::Int=ADEQUACY_SAMPLES)
    header("Case 1: Copper Sheet Manual Workflow")

    optimizer = make_optimizer()
    sys = SystemParams(COPPERSHEET_DIR)

    show_system(sys)

    # fullchronologyperiods keeps both 2-hour periods explicitly.
    # singleperiod compresses them to one representative period.
    fullchrono = fullchronologyperiods(sys, daylength=DAYLENGTH)
    repeatedchrono = singleperiod(sys, daylength=DAYLENGTH)

    max_neues = fill(100.0, length(sys.regions))
    max_eues = neue_to_eue_limits(sys, max_neues)

    subheader("Standalone AdequacyModel Example")
    println("Base adequacy of the existing system:")
    base_adequacy = run_base_adequacy(sys; samples=samples)

    subheader("Standalone ExpansionModel Example Without Cuts")

    # This is a pure one-shot CEM. The adequacy side has not yet provided any
    # reliability information to the expansion model.
    cem_no_cuts = ExpansionProblem(
        sys,
        nullestimator(repeatedchrono, length(sys.regions)),
        max_eues,
        optimizer,
    )
    maybe_write_model(cem_no_cuts.model, joinpath(OUTPUT_DIR, "coppersheet_no_cuts.lp"))
    solve!(cem_no_cuts)

    built_no_cuts = SystemParams(cem_no_cuts)
    show_system(built_no_cuts)
    print_expansion_metrics(cem_no_cuts)

    println("Adequacy of the no-cut build:")
    adequacy_no_cuts = run_base_adequacy(built_no_cuts; samples=samples)

    subheader("Standalone ExpansionModel Example With One Adequacy Cut")

    # ExpansionAdequacyContext extracts the full-chronology available-capacity
    # signals from the solved build and aligns them with the adequacy results.
    # RiskEstimateParams then converts those observations into linear cuts that
    # the next expansion solve can enforce.
    first_cut = ExpansionAdequacyContext(cem_no_cuts, adequacy_no_cuts)
    risk_params = ExpansionModel.RiskEstimateParams(repeatedchrono, [first_cut])

    cem_with_cut = ExpansionProblem(sys, risk_params, max_eues, optimizer)
    maybe_write_model(cem_with_cut.model, joinpath(OUTPUT_DIR, "coppersheet_one_cut.lp"))
    solve!(cem_with_cut)

    built_with_cut = SystemParams(cem_with_cut)
    show_system(built_with_cut)
    print_expansion_metrics(cem_with_cut)

    println("Adequacy after one adequacy-informed re-solve:")
    adequacy_with_cut = run_base_adequacy(built_with_cut; samples=samples)

    run_dispatch_examples(built_with_cut, fullchrono, optimizer)

    return (
        system=sys,
        base_adequacy=base_adequacy,
        cem_no_cuts=cem_no_cuts,
        adequacy_no_cuts=adequacy_no_cuts,
        cem_with_cut=cem_with_cut,
        adequacy_with_cut=adequacy_with_cut,
    )
end

function run_three_region_case(; samples::Int=ADEQUACY_SAMPLES)
    header("Case 2: Three-Region Workflow and Full Iteration")

    optimizer = make_optimizer()
    sys = SystemParams(TOY_DIR)

    show_system(sys)

    fullchrono = fullchronologyperiods(sys, daylength=DAYLENGTH)

    max_neues = fill(200.0, length(sys.regions))
    max_eues = neue_to_eue_limits(sys, max_neues)

    subheader("Standalone AdequacyModel Example")
    println("Base adequacy of the existing three-region system:")
    base_adequacy = run_base_adequacy(sys; samples=samples)

    subheader("Standalone ExpansionModel Example Without Cuts")

    cem_no_cuts = ExpansionProblem(
        sys,
        nullestimator(fullchrono, length(sys.regions)),
        max_eues,
        optimizer,
    )
    maybe_write_model(cem_no_cuts.model, joinpath(OUTPUT_DIR, "toy_no_cuts.lp"))
    solve!(cem_no_cuts)

    built_no_cuts = SystemParams(cem_no_cuts)
    show_system(built_no_cuts)
    print_expansion_metrics(cem_no_cuts)

    println("Adequacy of the no-cut build:")
    adequacy_no_cuts = run_base_adequacy(built_no_cuts; samples=samples)

    # Once a system has been built, dispatch can be run independently of the
    # expansion model.
    run_dispatch_examples(built_no_cuts, fullchrono, optimizer)

    subheader("Standalone ExpansionModel Example With Adequacy Cuts")

    first_cut = ExpansionAdequacyContext(cem_no_cuts, adequacy_no_cuts)
    risk_params = ExpansionModel.RiskEstimateParams(fullchrono, [first_cut])

    cem_with_cut = ExpansionProblem(sys, risk_params, max_eues, optimizer)
    maybe_write_model(cem_with_cut.model, joinpath(OUTPUT_DIR, "toy_with_cuts.lp"))
    solve!(cem_with_cut)

    built_with_cut = SystemParams(cem_with_cut)
    show_system(built_with_cut)
    print_expansion_metrics(cem_with_cut)

    println("Adequacy after adding one set of cuts:")
    adequacy_with_cut = run_base_adequacy(built_with_cut; samples=samples)

    subheader("Integrated IterationModel Example")

    # iterate_ra_cem closes the loop automatically:
    #   adequacy -> cuts/stress periods -> expansion -> adequacy -> ...
    # It can also persist the entire history to DuckDB.
    iteration_db = joinpath(
        OUTPUT_DIR,
        "toy_iteration_" * Dates.format(now(), "yyyymmddHHMMSS") * ".db",
    )

    cem_iter, _, dispatch_check = iterate_ra_cem(
        sys,
        fullchrono,
        max_neues,
        optimizer;
        nsamples=samples,
        outfile=iteration_db,
        check_dispatch=true,
        check_dispatch_voll=VOLL,
    )

    built_iter = SystemParams(cem_iter)
    show_system(built_iter)
    print_expansion_metrics(cem_iter)

    println("Final adequacy of the iterated build:")
    final_adequacy = run_base_adequacy(built_iter; samples=samples)

    if !isnothing(dispatch_check)
        println("Final dispatch check operating cost: ", value(cost(dispatch_check)))
    end

    println("Stored iteration history: ", iteration_db)

    return (
        system=sys,
        base_adequacy=base_adequacy,
        cem_no_cuts=cem_no_cuts,
        adequacy_no_cuts=adequacy_no_cuts,
        cem_with_cut=cem_with_cut,
        adequacy_with_cut=adequacy_with_cut,
        cem_iter=cem_iter,
        final_adequacy=final_adequacy,
        iteration_db=iteration_db,
    )
end

function main()
    mkpath(OUTPUT_DIR)

    header("C4 Example Runner")
    println("Repository root: ", REPO_ROOT)
    println("Using test data under: ", joinpath(REPO_ROOT, "test", "Data"))
    println("Using ", ADEQUACY_SAMPLES, " Monte Carlo samples per adequacy solve")
    println("Example outputs will be written to: ", OUTPUT_DIR)

    run_coppersheet_case()
    run_three_region_case()

    header("Completed")
    println("All example workflows finished.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
