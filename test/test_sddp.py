# -*- coding: utf-8 -*-
"""
Regression tests for the SDDPBlock conversion.

The network is one bus with a gas generator, a solar one and a hydro
reservoir, on 24 hourly snapshots weighing 2 hours each, cut into stages of
6 snapshots. With all the scenarios equal the multi-stage problem is the
deterministic one, whose optimum is that of PyPSA; with a single stage it is
the problem of the first scenario, the first stage being deterministic for
SDDPSolver. Both need sddp_solver, and are skipped without it.
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pypsa
import pytest

from conftest import OUT_TEST

from pypsa2smspp.transformation import Transformation


SNAPSHOTS = 24
WEIGHT = 2.0
SCENARIOS = ["s0", "s1", "s2", "s3", "s4"]

# the demand of each scenario, as a multiple of the base one
DEMAND = dict(zip(SCENARIOS, (0.85, 0.95, 1.0, 1.05, 1.15)))

# the inflow of each scenario, as a multiple of the base one
INFLOW = dict(zip(SCENARIOS, (0.2, 0.6, 1.0, 1.4, 1.8)))


def build_network(scenarios=True, demand=True, inflow=False, battery=False):
    """
    The network, stochastic with SCENARIOS if scenarios, whose demand and
    inflow change across them if demand and inflow. A battery, before the
    reservoir among the StorageUnits, is added if battery.
    """
    hours = np.arange(SNAPSHOTS)
    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(SNAPSHOTS))
    n.snapshot_weightings.loc[:, :] = WEIGHT
    n.add("Bus", "bus")
    for carrier in ("gas", "solar", "hydro", "battery"):
        n.add("Carrier", carrier)
    n.add("Load", "load", bus="bus",
          p_set=60.0 + 25.0 * np.sin(2 * np.pi * hours / SNAPSHOTS))
    n.add("Generator", "gas", bus="bus", carrier="gas", p_nom=120.0,
          marginal_cost=50.0)
    n.add("Generator", "solar", bus="bus", carrier="solar", p_nom=40.0,
          p_max_pu=np.clip(np.sin(np.pi * (hours - 6) / 12), 0.0, None),
          marginal_cost=0.0)
    if battery:
        n.add("StorageUnit", "battery", bus="bus", carrier="battery",
              p_nom=10.0, max_hours=4.0, cyclic_state_of_charge=True)
    n.add("StorageUnit", "reservoir", bus="bus", carrier="hydro",
          p_nom=30.0, max_hours=20.0, state_of_charge_initial=200.0,
          cyclic_state_of_charge=False,
          inflow=8.0 + 4.0 * np.cos(2 * np.pi * hours / SNAPSHOTS))

    if not scenarios:
        return n

    n.set_scenarios({name: 1 / len(SCENARIOS) for name in SCENARIOS})
    for name in SCENARIOS:
        if demand:
            n.loads_t.p_set[(name, "load")] *= DEMAND[name]
        if inflow:
            n.storage_units_t.inflow[(name, "reservoir")] *= INFLOW[name]
    return n


def transformation(name, parameters=("demand",), snapshots_per_stage=6,
                   **sddp):
    return Transformation(
        workdir=OUT_TEST / name,
        name=name,
        overwrite=True,
        stochastic_parameters={
            "stochastic_type": "sddp",
            "parameters": list(parameters),
            "snapshots_per_stage": snapshots_per_stage,
            **sddp,
        },
    )


def objective(n):
    return float(n.objective) + float(getattr(n, "objective_constant", 0.0)
                                      or 0.0)


# ---------------------------------------------------------------------------
# the emitted block
# ---------------------------------------------------------------------------

def test_sddp_block_structure():
    """
    One StochasticBlock per stage, whose UCBlock is in a file of its own, the
    reservoir in a HydroSystemUnitBlock after the battery, and no
    NumSubBlocksPerStage, which is left to the solver.
    """
    n = build_network(battery=True)
    t = transformation("sddp_structure")
    t.create_model(n, verbose=False)

    sddp = t.sms_network.blocks["Block_0"]
    assert sddp.attributes["type"] == "SDDPBlock"
    assert sddp.dimensions["TimeHorizon"].value == 4
    assert "NumSubBlocksPerStage" not in sddp.dimensions
    assert sddp.dimensions["SubScenarioSize"].value == 6

    generator = sddp.blocks["ScenarioGenerator"]
    assert generator.dimensions["NumberScenarios"].value == len(SCENARIOS)
    assert generator.dimensions["ScenarioSize"].value == 4 * 6

    # the state is the volume of the reservoir, from its initial one
    assert np.asarray(sddp.variables["InitialState"].data) == \
        pytest.approx([200.0])

    for stage in range(4):
        assert (OUT_TEST / "sddp_structure" / f"Block_{stage}.nc4").exists()
        benders = sddp.blocks[f"StochasticBlock_{stage}"].blocks["Block"]
        assert benders.attributes["type"] == "BendersBlock"
        function = benders.blocks["BendersBFunction"]
        assert function.blocks["Block"].attributes["filename"] == \
            f"Block_{stage}.nc4[0]"

    # the units are gas, solar, battery and then the hydro system
    path = sddp.blocks["AbstractPath"]
    assert list(np.asarray(path.variables["PathGroupIndices"].data))[1:] == \
        [0, 3, 1]


def test_sub_blocks_per_stage():
    """NumSubBlocksPerStage is written when it is asked for."""
    t = transformation("sddp_sub_blocks", sub_blocks_per_stage=4)
    t.create_model(build_network(), verbose=False)
    sddp = t.sms_network.blocks["Block_0"]
    assert sddp.dimensions["NumSubBlocksPerStage"].value == 4


@pytest.mark.parametrize("inflow", [False, True])
def test_benders_constants_are_the_first_inflows(inflow):
    """
    The constant of the BendersBFunction of a stage is the inflow of its
    first instant, weighted, whether or not the inflows are random: the right
    hand side of the volume balance it replaces is the initial volume plus
    that inflow. With random inflows a data mapping writes it scenario by
    scenario.
    """
    parameters = ("demand", "hydro_inflow") if inflow else ("demand",)
    n = build_network(inflow=inflow)
    base = n.get_scenario(SCENARIOS[0]).storage_units_t.inflow["reservoir"]
    t = transformation(f"sddp_constants_{inflow}", parameters=parameters)
    t.create_model(n, verbose=False)

    sddp = t.sms_network.blocks["Block_0"]
    for stage in range(4):
        block = sddp.blocks[f"StochasticBlock_{stage}"]
        function = block.blocks["Block"].blocks["BendersBFunction"]
        assert np.asarray(function.variables["b"].data) == \
            pytest.approx([WEIGHT * base.iloc[6 * stage]])
        names = list(np.asarray(block.variables["FunctionName"].data))
        assert ("BendersBFunction::modify_constants" in names) == inflow


def make_extendable(n):
    n.generators.loc["gas", "p_nom_extendable"] = True


def remove_reservoir(n):
    n.remove("StorageUnit", "reservoir")


@pytest.mark.parametrize(
    "change, match",
    [(make_extendable, "first-stage design"),
     (remove_reservoir, "hydro or PHS")],
    ids=["extendable", "no-hydro"],
)
def test_refused_networks(change, match):
    """
    An extendable asset, which no stage could decide, and a network without
    hydro reservoirs, which has no state, are refused.
    """
    n = build_network(scenarios=False)
    change(n)
    n.set_scenarios({name: 1 / len(SCENARIOS) for name in SCENARIOS})
    with pytest.raises(ValueError, match=match):
        transformation("sddp_refused").create_model(n, verbose=False)


def test_unequal_scenario_weights_are_refused():
    """
    SDDPSolver samples the scenarios as equally likely, and the SDDPBlock
    carries no weight of theirs: a network whose scenarios are not equally
    likely is refused rather than written with weights it would lose.
    """
    n = build_network(scenarios=False)
    weights = (0.1, 0.15, 0.5, 0.15, 0.1)
    n.set_scenarios(dict(zip(SCENARIOS, weights)))
    with pytest.raises(ValueError, match="equally likely"):
        transformation("sddp_weights").create_model(n, verbose=False)


def test_snapshots_per_stage_must_divide():
    with pytest.raises(ValueError, match="does not divide"):
        transformation("sddp_divide", snapshots_per_stage=5).create_model(
            build_network(), verbose=False)


def test_hydro_inflow_skips_the_batteries():
    """
    The random inflows go to the StorageUnits written as HydroUnitBlocks
    only, a battery among them having no inflow to receive.
    """
    t = Transformation(
        workdir=OUT_TEST / "tssb_inflow_battery",
        name="tssb_inflow_battery",
        overwrite=True,
        stochastic_parameters={"stochastic_type": "tssb",
                               "parameters": ["demand", "hydro_inflow"]},
    )
    t.create_model(build_network(inflow=True, battery=True), verbose=False)
    names = list(t.tssb_data["stochastic_block"]["FunctionName"])
    assert names.count("HydroUnitBlock::set_inflow") == 1


# ---------------------------------------------------------------------------
# the optimum
# ---------------------------------------------------------------------------

def solve(t, n):
    t.create_model(n, verbose=False)
    t.optimize(verbose=False)
    return t.result


@pytest.mark.skipif(shutil.which("sddp_solver") is None,
                    reason="sddp_solver is not on PATH")
@pytest.mark.parametrize("parameters", [("demand",),
                                        ("demand", "hydro_inflow")],
                         ids=["demand", "demand-inflow"])
def test_equal_scenarios_give_the_deterministic_optimum(parameters):
    """
    With the scenarios all equal, the cuts of the stages chain the volume of
    the reservoir as the deterministic problem does, and the bounds of SDDP
    meet at its optimum.
    """
    reference = build_network(scenarios=False)
    reference.optimize(solver_name="highs", include_objective_constant=False)

    n = build_network(demand=False)
    result = solve(transformation("sddp_equal", parameters=parameters), n)
    assert result.lower_bound == pytest.approx(objective(reference),
                                               rel=1e-6)
    assert result.upper_bound == pytest.approx(objective(reference),
                                               rel=1e-6)


@pytest.mark.skipif(shutil.which("sddp_solver") is None,
                    reason="sddp_solver is not on PATH")
def test_one_stage_gives_the_optimum_of_the_first_scenario():
    """
    SDDPSolver takes the first stage as deterministic, with the data of the
    first scenario: with one stage, its optimum is that of PyPSA on the
    first scenario alone, and the conversion says so.
    """
    reference = build_network(inflow=True).get_scenario(SCENARIOS[0])
    reference.optimize(solver_name="highs", include_objective_constant=False)

    n = build_network(inflow=True)
    result = solve(transformation(
        "sddp_one_stage", parameters=("demand", "hydro_inflow"),
        snapshots_per_stage=SNAPSHOTS), n)
    assert result.lower_bound == pytest.approx(objective(reference),
                                               rel=1e-6)
    assert result.upper_bound == pytest.approx(objective(reference),
                                               rel=1e-6)
