# -*- coding: utf-8 -*-
"""
Regression tests for the MultiStageStochasticBlock conversion.

They build a genuine two-level scenario tree out of the network shipped with
the repository: the outer stage is the climate year, which scales the
availability of a renewable generator, and the inner stage is the demand,
whose realizations depend on the branch they hang from, in value and in
probability. Since the only here-and-now variables are the design ones, the
tree has the same extensive form as the flat network with one scenario per
leaf, which is what makes the optimum of the two directly comparable.
"""
from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import pytest

import pysmspp

from conftest import (
    OUT_TEST,
    scenario_reference_objective,
    solver_reads_conversion_unit,
    solver_solves_no_line_network,
    BUS_FORMS,
    BUS_FORM_IDS,
    skip_carrier_form,
)

from pypsa2smspp.network_correction import add_slack_unit, clean_dispatch_setpoints
from pypsa2smspp.stochastic_utils import normalize_scenario_tree
from pypsa2smspp.transformation import Transformation


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "networks" / "pypsa_stoch_load.nc"

STOCHASTIC_PARAMETERS = ["demand", "renewable_maxpower"]
MSSB_CONFIGFILE = "TSSBlock/TSSBSCfg.txt"

# the BundleSolver of an InvestmentBlock over a TSSB or an MSSB, whose inner
# stochastic Block is solved whole at every evaluation (pySMSpp #116)
INVESTMENT_OUTSIDE_CONFIGFILE = "TSSBlock/TSSBSCfg-IB.txt"

# the outer stage: how available the renewable is in a climate year
CLIMATE = {"dry": (0.70, 0.3), "normal": (1.00, 0.4), "wet": (1.30, 0.3)}

# the inner stage: the demand, conditional on the climate year. Both the
# levels and the probabilities depend on the branch
DEMAND = {
    "dry": [("low", 0.97, 0.2), ("mid", 1.05, 0.3), ("high", 1.13, 0.5)],
    "normal": [("low", 0.94, 0.3), ("mid", 1.00, 0.4), ("high", 1.06, 0.3)],
    "wet": [("low", 0.90, 0.5), ("mid", 0.96, 0.3), ("high", 1.02, 0.2)],
}

# low enough for the renewable to be worth building: over this horizon a MW of
# it saves about 5.3 MWh of fuel, so that the climate is not inert
SOLAR_CAPEX = 8.0


def _deterministic_base() -> tuple[pypsa.Network, pd.DataFrame]:
    """The shipped network without its scenarios, plus a renewable generator."""
    src = pypsa.Network(str(FIXTURE))
    reference = src.scenarios[0]        # static data is replicated across them

    n = pypsa.Network()
    n.set_snapshots(src.snapshots)

    for bus in src.buses.loc[reference].index:
        n.add("Bus", bus)

    for carrier in ("diesel", "slack", "solar"):
        n.add("Carrier", carrier)

    for name, generator in src.generators.loc[reference].iterrows():
        n.add(
            "Generator",
            name,
            bus=generator.bus,
            carrier=generator.carrier,
            p_nom=generator.p_nom,
            p_nom_extendable=bool(generator.p_nom_extendable),
            p_nom_max=generator.p_nom_max,
            marginal_cost=generator.marginal_cost,
            capital_cost=generator.capital_cost,
        )

    for name, load in src.loads.loc[reference].iterrows():
        n.add("Load", name, bus=load.bus)

    # the generator the climate year acts on, extendable so that its capacity
    # is a genuine first-stage here-and-now decision
    n.add(
        "Generator",
        "solar",
        bus=n.buses.index[0],
        carrier="solar",
        p_nom=0.0,
        p_nom_extendable=True,
        p_nom_max=1e6,
        marginal_cost=0.0,
        capital_cost=SOLAR_CAPEX,
    )

    base_load = src.loads_t.p_set[reference].copy()
    base_load.index = n.snapshots

    return n, base_load


def _solar_profile(snapshots) -> pd.Series:
    """A plain daily profile, peaking at noon."""
    hour = np.arange(len(snapshots)) % 24
    return pd.Series(
        np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0.0, None), index=snapshots
    )


def _add_conversion_unit(n: pypsa.Network, solar_extendable: bool = False,
                         heater: bool = True) -> None:
    """
    Add a gas node with its supply, a heat node with its demand and a boiler,
    and a committable back-pressure CHP between them, a ConversionUnitBlock,
    and, if heater, a resistive heater from the electric to the heat node,
    which is a line of the network (without it the nodes are joined by the
    CHP only); nothing is extendable, so that nothing is here-and-now, but
    the solar generator if solar_extendable.
    """
    # the fixed capacities cover the demand, so that the slack is idle
    n.generators["p_nom_extendable"] = False
    n.generators.loc[n.generators.carrier == "diesel", "p_nom"] = 30000.0
    n.generators.loc["solar", "p_nom"] = 2000.0
    if solar_extendable:
        n.generators.loc["solar", ["p_nom", "p_nom_extendable"]] = [0.0, True]

    bus = n.buses.index[0]
    n.add("Bus", "gas")
    n.add("Bus", "heat")
    n.add("Generator", "gas supply", bus="gas", p_nom=1e5, marginal_cost=20.0)
    n.add("Generator", "boiler", bus="heat", p_nom=1e4, marginal_cost=60.0)
    # a heat demand below the minimum heat of the CHP for six hours out of
    # twelve, so that the CHP shuts down and starts up again
    n.add("Load", "heat demand", bus="heat",
          p_set=np.where(np.arange(len(n.snapshots)) % 12 < 6, 1500.0, 300.0))
    n.add("Link", "CHP", bus0="gas", bus1=bus, bus2="heat", efficiency=0.4,
          efficiency2=0.5, p_nom=5000.0, p_min_pu=0.3, committable=True,
          marginal_cost=2.0, start_up_cost=5000.0, stand_by_cost=1000.0,
          min_up_time=3, min_down_time=2)
    if heater:
        n.add("Link", "resistive heater", bus0=bus, bus1="heat",
              efficiency=0.95, p_nom=500.0, marginal_cost=0.5)


def build_two_level_network(conversion_unit: bool = False,
                            solar_extendable: bool = False,
                            heater: bool = True
                            ) -> tuple[pypsa.Network, dict]:
    """
    Build the flat network of the leaves, and the tree they are the leaves of;
    with conversion_unit, the network has a committable CHP and nothing
    extendable but, if solar_extendable, the solar generator, and a heater
    if heater [see _add_conversion_unit()].
    """
    n, base_load = _deterministic_base()
    if conversion_unit:
        _add_conversion_unit(n, solar_extendable, heater)
    base_pmaxpu = _solar_profile(n.snapshots)
    load_name = n.loads.index[0]

    leaves, groups = [], {}

    for climate, (availability, probability) in CLIMATE.items():
        p_max_pu = (base_pmaxpu * availability).clip(upper=1.0)

        groups[climate] = {
            "probability": probability,
            "scenarios": {
                f"{climate}_{demand}": conditional
                for demand, _, conditional in DEMAND[climate]
            },
        }

        for demand, multiplier, conditional in DEMAND[climate]:
            leaves.append(
                {
                    "scenario": f"{climate}_{demand}",
                    "joint": probability * conditional,
                    "load": (base_load * multiplier).clip(lower=0.0),
                    "p_max_pu": p_max_pu,
                }
            )

    n.set_scenarios({leaf["scenario"]: leaf["joint"] for leaf in leaves})

    for leaf in leaves:
        n.loads_t.p_set[leaf["scenario"], load_name] = \
            leaf["load"].values.ravel()
        n.generators_t.p_max_pu[leaf["scenario"], "solar"] = \
            leaf["p_max_pu"].values

    return n, {"groups": groups}


def _transformation(tree: dict, name: str,
                    enable_conversion_units: bool = False,
                    multi_carrier: bool = False) -> Transformation:
    workdir = OUT_TEST / "mssb" / name
    workdir.mkdir(parents=True, exist_ok=True)

    return Transformation(
        name=name,
        configfile=MSSB_CONFIGFILE,
        enable_thermal_units=False,
        enable_conversion_units=enable_conversion_units,
        multi_carrier=multi_carrier,
        workdir=str(workdir),
        stochastic_parameters={
            "stochastic_type": "mssb",
            "parameters": STOCHASTIC_PARAMETERS,
            "tree": tree,
        },
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        fp_log="smspp_{name}_log.txt",
        fp_solution="smspp_{name}_solution.nc",
        pysmspp_options={"B": "TSSBCfg.txt"},
    )


# ---------------------------------------------------------------------------
# the scenario tree
# ---------------------------------------------------------------------------

def test_normalize_scenario_tree_reads_both_forms():
    """The mapping and the list of groups describe the same tree."""
    as_mapping = normalize_scenario_tree(
        {"groups": {"a": {"probability": 0.4,
                          "scenarios": {"a0": 0.25, "a1": 0.75}},
                    "b": {"probability": 0.6,
                          "scenarios": {"b0": 1.0}}}}
    )
    as_list = normalize_scenario_tree(
        {"groups": [{"name": "a", "probability": 0.4,
                     "scenarios": [("a0", 0.25), ("a1", 0.75)]},
                    {"name": "b", "probability": 0.6,
                     "scenarios": [("b0", 1.0)]}]}
    )

    assert as_mapping == as_list
    assert [group["name"] for group in as_mapping["groups"]] == ["a", "b"]


@pytest.mark.parametrize(
    "tree",
    [
        # the outer probabilities do not sum to one
        {"groups": {"a": {"probability": 0.4, "scenarios": {"a0": 1.0}}}},
        # the conditional ones do not either
        {"groups": {"a": {"probability": 1.0,
                          "scenarios": {"a0": 0.25, "a1": 0.25}}}},
    ],
)
def test_normalize_scenario_tree_rejects_bad_probabilities(tree):
    with pytest.raises(ValueError):
        normalize_scenario_tree(tree)


def test_scenario_tree_leaves_must_be_the_scenarios():
    """A tree that does not cover the scenarios of the network is refused."""
    n, tree = build_two_level_network()
    scenarios = tree["groups"]["dry"]["scenarios"]
    scenarios["dry_mild"] = scenarios.pop("dry_low")

    with pytest.raises(ValueError, match="leaves of the scenario tree"):
        _transformation(tree, "mssb_bad_tree").consistency_check(n)


# ---------------------------------------------------------------------------
# the emitted block
# ---------------------------------------------------------------------------

def test_mssb_block_structure():
    """
    The conversion emits a MultiStageStochasticBlock holding the whole tree
    and one inner TwoStageStochasticBlock per outer scenario, none of which
    carries a DiscreteScenarioSet of its own.
    """
    n, tree = build_two_level_network()

    transformation = _transformation(tree, "mssb_structure")
    transformation.create_model(n, verbose=False)

    mssb = transformation.sms_network.blocks["Block_0"]
    assert mssb.attributes["type"] == "MultiStageStochasticBlock"
    assert mssb.dimensions["NumberSubBlocks"].value == len(CLIMATE)

    generator = mssb.blocks["ScenarioGenerator"]
    assert generator.attributes["type"] == "MultiStageDiscreteScenarioSet"
    assert generator.dimensions["NumberStages"].value == 3

    number_leaves = sum(len(demands) for demands in DEMAND.values())
    assert generator.dimensions["NumberNodes"].value == \
        1 + len(CLIMATE) + number_leaves

    stages = np.asarray(generator.variables["NodeStage"].data)
    parents = np.asarray(generator.variables["NodeParent"].data)
    probabilities = np.asarray(generator.variables["NodeProbability"].data)

    # node 0 is the only root, and every other node hangs from a node of the
    # stage before its own
    assert stages[0] == 0
    assert [node for node, parent in enumerate(parents)
            if parent >= stages.size] == [0]
    for node in range(1, stages.size):
        assert stages[parents[node]] == stages[node] - 1

    # only the leaves carry data
    assert list(generator.variables["StageScenarioSize"].data)[:2] == [0, 0]

    # the children of the root are the outer scenarios, with their probability
    outer_nodes = [node for node, parent in enumerate(parents) if parent == 0]
    assert len(outer_nodes) == len(CLIMATE)
    assert list(probabilities[outer_nodes]) == pytest.approx(
        [probability for _, probability in CLIMATE.values()]
    )

    # and each of them has its own leaves, whose probabilities are conditional
    for node, demands in zip(outer_nodes, DEMAND.values()):
        leaves = [leaf for leaf, parent in enumerate(parents) if parent == node]
        assert list(probabilities[leaves]) == pytest.approx(
            [conditional for _, _, conditional in demands]
        )
        assert sum(probabilities[leaves]) == pytest.approx(1.0)

    for outer in range(len(CLIMATE)):
        inner = mssb.blocks[f"Block_{outer}"]
        assert inner.attributes["type"] == "TwoStageStochasticBlock"
        assert "DiscreteScenarioSet" not in inner.blocks
        assert "StochasticBlock" in inner.blocks
        assert "StaticAbstractPath" in inner.blocks


# ---------------------------------------------------------------------------
# where the investment is stated
# ---------------------------------------------------------------------------

def test_investment_outside_wraps_the_stochastic_block():
    """
    With investment_outside the investment is stated once, in an
    InvestmentBlock wrapping the stochastic Block, instead of being replicated
    in every scenario.
    """
    n, tree = build_two_level_network()

    transformation = Transformation(
        name="mssb_investment_outside",
        configfile=MSSB_CONFIGFILE,
        enable_thermal_units=False,
        capacity_expansion_ucblock=False,
        workdir=str(OUT_TEST / "mssb" / "investment_outside"),
        stochastic_parameters={
            "stochastic_type": "mssb",
            "parameters": STOCHASTIC_PARAMETERS,
            "tree": tree,
            "investment_outside": True,
        },
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
    )
    transformation.create_model(n, verbose=False)

    root = transformation.sms_network.blocks["Block_0"]
    assert root.attributes["type"] == "InvestmentBlock"

    inner = root.blocks["InnerBlock"]
    assert inner.attributes["type"] == "MultiStageStochasticBlock"
    assert "ScenarioGenerator" in inner.blocks


def test_investment_outside_needs_an_investment_block():
    """It is refused when the investment goes through the UCBlock instead."""
    n, tree = build_two_level_network()

    transformation = Transformation(
        name="mssb_investment_outside_refused",
        configfile=MSSB_CONFIGFILE,
        enable_thermal_units=False,
        workdir=str(OUT_TEST / "mssb" / "investment_outside_refused"),
        stochastic_parameters={
            "stochastic_type": "mssb",
            "parameters": STOCHASTIC_PARAMETERS,
            "tree": tree,
            "investment_outside": True,
        },
        overwrite=True,
    )

    with pytest.raises(ValueError, match="capacity_expansion_ucblock"):
        transformation.consistency_check(n)


def test_investment_outside_default_configfile(monkeypatch):
    """
    With configfile "auto", the InvestmentBlock over the stochastic Block is
    given TSSBlock/TSSBSCfg-IB.txt, whose BlockConfig gives the Solver of the
    stochastic Block, and not the template of a deterministic InvestmentBlock.
    """
    n, tree = build_two_level_network()

    transformation = Transformation(
        name="mssb_investment_outside_auto",
        configfile="auto",
        enable_thermal_units=False,
        capacity_expansion_ucblock=False,
        workdir=str(OUT_TEST / "mssb" / "investment_outside_auto"),
        stochastic_parameters={
            "stochastic_type": "mssb",
            "parameters": STOCHASTIC_PARAMETERS,
            "tree": tree,
            "investment_outside": True,
        },
        overwrite=True,
    )
    transformation.create_model(n, verbose=False)

    templates = []
    real = pysmspp.SMSConfig.__init__

    def record(self, *args, **kwargs):
        templates.append(kwargs.get("template"))
        real(self, *args, **kwargs)

    monkeypatch.setattr(pysmspp.SMSConfig, "__init__", record)
    monkeypatch.setattr(transformation.sms_network, "optimize",
                        lambda **kwargs: kwargs)
    transformation.optimize(verbose=False)

    assert templates == ["TSSBlock/TSSBSCfg-IB.txt"]


# ---------------------------------------------------------------------------
# the optimum
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    shutil.which("mssb_solver") is None,
    reason="the SMS++ mssb_solver tool is not on PATH",
)
def test_mssb_matches_the_flat_optimum():
    """
    The multi-stage block and the flat network with one scenario per leaf have
    the same extensive form, hence the same optimum.
    """
    n, tree = build_two_level_network()

    reference = n.copy()
    # a finite p_set on a dispatchable component is enforced as a fixed
    # dispatch, which would freeze it and inflate the reference
    clean_dispatch_setpoints(reference)
    reference.optimize(solver_name="highs", include_objective_constant=True)
    expected = float(reference.objective + reference.objective_constant)

    transformation = _transformation(tree, "mssb_optimum")
    transformation.run(n, verbose=False)
    obtained = float(transformation.result.objective_value)

    # the objective is read back from the log of the solver, which prints it
    # with six digits
    assert obtained == pytest.approx(expected, rel=1e-5)


@pytest.mark.skipif(
    shutil.which("mssb_solver") is None,
    reason="the SMS++ mssb_solver tool is not on PATH",
)
@pytest.mark.parametrize("heater", [True, False],
                         ids=["heater", "no_line"])
@pytest.mark.parametrize("multi_carrier", BUS_FORMS, ids=BUS_FORM_IDS)
@pytest.mark.skipif(
    not solver_reads_conversion_unit(),
    reason="the SMS++ solver does not know the ConversionUnitBlock",
)
def test_mssb_with_a_conversion_unit_matches_the_leaves(heater,
                                                        multi_carrier):
    """
    With a committable CHP, a ConversionUnitBlock, and nothing extendable,
    the leaves are independent, and the optimum of the multi-stage block is
    that of the leaves solved by PyPSA one by one, weighted by their
    probabilities (PyPSA does not build the model of a stochastic network
    with a committable component). Without the heater, the network has no
    line, which the DCNetworkBlock solves since UCBlock 4892479b.
    """
    if not heater and not solver_solves_no_line_network():
        pytest.skip("the SMS++ solver does not solve a network with no line")

    n, tree = build_two_level_network(conversion_unit=True, heater=heater)
    skip_carrier_form(n, multi_carrier)
    # nothing is extendable: a slack covers what the fixed capacities do not
    n = add_slack_unit(n)

    reference = n.copy()
    clean_dispatch_setpoints(reference)
    expected = scenario_reference_objective(reference)

    transformation = _transformation(
        tree, "mssb_conversion_unit" + ("" if heater else "_no_line")
        + ("_carriers" if multi_carrier else ""),
        enable_conversion_units=True, multi_carrier=multi_carrier)
    transformation.run(n, verbose=False)
    obtained = float(transformation.result.objective_value)

    assert obtained == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("stochastic_type", ["tssb", "mssb"])
def test_investment_outside_matches_the_flat_optimum(stochastic_type):
    """
    The investment stated once, in an InvestmentBlock over the TSSB or the
    MSSB, is the same problem as the flat network, and its solution is read
    back: the objective is the optimum of PyPSA and the design is one for all
    the scenarios.
    """
    configs = Path(pysmspp.__file__).parent / "data" / "configs"
    if not (configs / INVESTMENT_OUTSIDE_CONFIGFILE).exists():
        pytest.skip("this pySMSpp has no configuration for an InvestmentBlock "
                    "over a stochastic Block")

    n, tree = build_two_level_network()
    # a slack keeps every scenario feasible at whatever design the bundle
    # tries, as the load shedding of the PyPSA-Eur networks does
    n = add_slack_unit(n)

    reference = n.copy()
    clean_dispatch_setpoints(reference)
    reference.optimize(solver_name="highs", include_objective_constant=True)
    expected = float(reference.objective + reference.objective_constant)

    stochastic = {
        "stochastic_type": stochastic_type,
        "parameters": STOCHASTIC_PARAMETERS,
        "investment_outside": True,
    }
    if stochastic_type == "mssb":
        stochastic["tree"] = tree

    name = f"{stochastic_type}_investment_outside_optimum"
    workdir = OUT_TEST / "mssb" / name
    workdir.mkdir(parents=True, exist_ok=True)

    transformation = Transformation(
        name=name,
        configfile=INVESTMENT_OUTSIDE_CONFIGFILE,
        enable_thermal_units=False,
        capacity_expansion_ucblock=False,
        workdir=str(workdir),
        stochastic_parameters=stochastic,
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        fp_log="smspp_{name}_log.txt",
        fp_solution="smspp_{name}_solution.nc",
        pysmspp_options={"B": "InnerBCfg.txt"},
    )
    spare, pristine = copy.deepcopy(transformation), n.copy()
    try:
        transformation.run(n, verbose=False)
    except ValueError as e:
        # the configuration names Gurobi, which this build of SMS++ has not
        # (the one of conda-forge leaves it out): HiGHS takes its place, in
        # a Transformation and a network that the failed run has not touched
        if "not present in Solver factory" not in str(e):
            raise
        transformation, n = spare, pristine
        transformation.configfile = _highs_instead_of_gurobi(workdir)
        transformation.run(n, verbose=False)
    obtained = float(transformation.result.objective_value)

    # the configuration asks the bundle for a relative accuracy of 1e-6
    assert obtained == pytest.approx(expected, rel=1e-5)

    # the design is that of the InvestmentBlock in every scenario
    solar = n.generators.loc[
        n.generators.index.get_level_values(-1) == "solar", "p_nom_opt"]
    assert np.all(np.isfinite(solar.values))
    assert np.allclose(solar.values, solar.values[0])



def _leaves_objective(n: pypsa.Network, solar=None) -> float:
    """
    The sum of the optima of the leaves of n, solved by PyPSA one by one with
    the commitment relaxed, weighted by their probabilities; with solar, the
    capacity of the solar generator is fixed to it in every leaf.
    """
    objective = 0.0
    for scenario, probability in n.scenario_weightings["weight"].items():
        leaf = n.get_scenario(scenario)
        if solar is not None:
            leaf.generators.loc["solar", ["p_nom_min", "p_nom_max"]] = solar
        leaf.optimize(solver_name="highs", linearized_unit_commitment=True,
                      include_objective_constant=True)
        objective += float(probability) * float(
            leaf.objective + getattr(leaf, "objective_constant", 0.0))
    return objective


def _highs_instead_of_gurobi(workdir: Path) -> str:
    """
    A copy of the TSSBlock configurations of pySMSpp that names HiGHS where
    they name Gurobi, for an SMS++ built without Gurobi (the one of
    conda-forge): the path of the copy of INVESTMENT_OUTSIDE_CONFIGFILE.
    """
    source = Path(pysmspp.__file__).parent / "data" / "configs" / "TSSBlock"
    target = workdir / "TSSBlock-highs"
    shutil.copytree(source, target, dirs_exist_ok=True)
    for config in target.glob("*.txt"):
        config.write_text(re.sub(r"^GRBMILPSolver", "HiGHSMILPSolver",
                                 config.read_text(), flags=re.MULTILINE))
    return str(target / Path(INVESTMENT_OUTSIDE_CONFIGFILE).name)


@pytest.mark.skipif(
    not solver_reads_conversion_unit(),
    reason="the SMS++ solver does not know the ConversionUnitBlock",
)
@pytest.mark.parametrize("stochastic_type", ["tssb", "mssb"])
@pytest.mark.parametrize("multi_carrier", BUS_FORMS, ids=BUS_FORM_IDS)
def test_investment_outside_with_a_conversion_unit(stochastic_type,
                                                   multi_carrier):
    """
    The investment in the solar generator stated once, in an InvestmentBlock
    over the TSSB or the MSSB, with a committable CHP, a ConversionUnitBlock,
    in every leaf. PyPSA does not build the model of a stochastic network
    with a committable component, hence there is no flat optimum: the
    objective is bounded above by the value of the design it comes with, the
    leaves being solved by PyPSA one by one at that design, and below by the
    wait-and-see value. The InvestmentFunction solves the
    continuous relaxation of the UCBlock (intRelaxIntVars in
    InvestmentBlock/BSCfg.txt of pySMSpp), and so the commitment is relaxed
    in PyPSA too.
    """
    configs = Path(pysmspp.__file__).parent / "data" / "configs"
    if not (configs / INVESTMENT_OUTSIDE_CONFIGFILE).exists():
        pytest.skip("this pySMSpp has no configuration for an InvestmentBlock "
                    "over a stochastic Block")

    n, tree = build_two_level_network(conversion_unit=True,
                                      solar_extendable=True)
    skip_carrier_form(n, multi_carrier)
    n = add_slack_unit(n)

    reference = n.copy()
    clean_dispatch_setpoints(reference)
    wait_and_see = _leaves_objective(reference)

    stochastic = {
        "stochastic_type": stochastic_type,
        "parameters": STOCHASTIC_PARAMETERS,
        "investment_outside": True,
    }
    if stochastic_type == "mssb":
        stochastic["tree"] = tree

    name = f"{stochastic_type}_investment_outside_conversion_unit" + (
        "_carriers" if multi_carrier else "")
    workdir = OUT_TEST / "mssb" / name
    workdir.mkdir(parents=True, exist_ok=True)

    transformation = Transformation(
        name=name,
        configfile=INVESTMENT_OUTSIDE_CONFIGFILE,
        enable_thermal_units=False,
        enable_conversion_units=True,
        multi_carrier=multi_carrier,
        capacity_expansion_ucblock=False,
        workdir=str(workdir),
        stochastic_parameters=stochastic,
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        fp_log="smspp_{name}_log.txt",
        fp_solution="smspp_{name}_solution.nc",
        pysmspp_options={"B": "InnerBCfg.txt"},
    )
    spare, pristine = copy.deepcopy(transformation), n.copy()
    try:
        transformation.run(n, verbose=False)
    except ValueError as e:
        # the configuration names Gurobi, which this build of SMS++ has not
        # (the one of conda-forge leaves it out): HiGHS takes its place, in
        # a Transformation and a network that the failed run has not touched
        if "not present in Solver factory" not in str(e):
            raise
        transformation, n = spare, pristine
        transformation.configfile = _highs_instead_of_gurobi(workdir)
        transformation.run(n, verbose=False)
    obtained = float(transformation.result.objective_value)

    solar = n.generators.loc[
        n.generators.index.get_level_values(-1) == "solar", "p_nom_opt"]
    assert np.allclose(solar.values, solar.values[0])

    at_design = _leaves_objective(reference, float(solar.values[0]))

    # the value at any design is at least the optimum: the design read back
    # is not asked to be the optimal one, since the investmentblock_solver of
    # SMS++ 0.8.0 writes in the solution file the last design it evaluated.
    # The configuration asks the bundle for a relative accuracy of 1e-6
    assert obtained <= at_design * (1 + 1e-5)
    assert obtained >= wait_and_see * (1 - 1e-5)
