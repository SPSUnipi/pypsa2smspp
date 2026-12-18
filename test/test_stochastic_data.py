# -*- coding: utf-8 -*-
"""
The data of the scenarios as SMS++ receives them.
"""
from __future__ import annotations

import math

import numpy as np
import pypsa
import pytest

from conftest import OUT_TEST, REL_TOL, ABS_TOL
from pypsa2smspp.transformation import Transformation

TSSB_CONFIGFILE = "TSSBlock/TSSBSCfg.txt"


def _tssb(name, parameters, enable_thermal_units=False):
    workdir = OUT_TEST / "stochastic_data" / name
    workdir.mkdir(parents=True, exist_ok=True)
    return Transformation(
        name=name,
        configfile=TSSB_CONFIGFILE,
        enable_thermal_units=enable_thermal_units,
        workdir=workdir,
        stochastic_parameters={"stochastic_type": "tssb",
                               "parameters": list(parameters)},
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        fp_log="smspp_{name}_log.txt",
        fp_solution="smspp_{name}_solution.nc",
        pysmspp_options={},
    )


def _reference(n):
    network = n.copy()
    network.optimize(solver_name="highs", include_objective_constant=True)
    return float(network.objective + network.objective_constant)


def _two_scenarios(n):
    n.set_scenarios({"low": 0.5, "high": 0.5})
    return n


def _gas_and_solar(weights):
    """One bus, an extendable solar plant, a gas plant, a load."""
    n = pypsa.Network()
    n.set_snapshots(range(len(weights)))
    n.snapshot_weightings.loc[:, :] = np.asarray(weights, dtype=float)[:, None]
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[40.0, 60.0, 80.0, 50.0][:len(weights)])
    n.add("Generator", "solar", bus="bus", carrier="solar", p_nom_extendable=True,
          capital_cost=30.0, marginal_cost=0.0,
          p_max_pu=[0.0, 0.6, 0.9, 0.3][:len(weights)])
    n.add("Generator", "gas", bus="bus", carrier="gas", p_nom=100.0,
          marginal_cost=50.0)
    return n


@pytest.mark.parametrize(
    "parameter, thermal",
    [("renewable_marginal_cost", False), ("thermal_marginal_cost", True)],
)
def test_scenario_cost_is_weighted(parameter, thermal):
    """
    A cost that changes over the scenarios is weighted by the snapshots as the
    deterministic one is: with weightings 4 and 1 the optimum is PyPSA's (the
    gas plant runs in the first snapshot, of weighting 4, where there is no
    sun).
    """
    n = _two_scenarios(_gas_and_solar([4.0, 1.0, 1.0, 4.0]))
    n.generators.loc[("high", "gas"), "marginal_cost"] = 120.0
    reference = _reference(n)

    transformation = _tssb(f"weighted_{parameter}", [parameter], thermal)
    transformation.run(n, verbose=False)

    objective = float(transformation.result.objective_value)
    assert math.isfinite(objective)
    assert objective == pytest.approx(reference, rel=REL_TOL, abs=ABS_TOL)


def test_thermal_cost_with_load_shedding():
    """
    The load shedding is a SlackUnitBlock, not a ThermalUnitBlock: a thermal
    cost that changes over the scenarios is translated with it in the network.
    """
    n = _gas_and_solar([1.0, 1.0, 1.0, 1.0])
    n.add("Generator", "load shedding", bus="bus", carrier="load",
          p_nom=1000.0, marginal_cost=10000.0)
    n = _two_scenarios(n)
    n.generators.loc[("high", "gas"), "marginal_cost"] = 120.0
    reference = _reference(n)

    transformation = _tssb("thermal_cost_load_shedding",
                           ["thermal_marginal_cost"], True)
    transformation.run(n, verbose=False)

    objective = float(transformation.result.objective_value)
    assert objective == pytest.approx(reference, rel=REL_TOL, abs=ABS_TOL)


def test_undeclared_scenario_data_is_refused():
    """
    The data of the first scenario would be used for all of them: a cost that
    changes over the scenarios and is not declared stops the translation.
    """
    n = _two_scenarios(_gas_and_solar([1.0, 1.0, 1.0, 1.0]))
    n.loads_t.p_set.loc[:, ("high", "load")] *= 1.2
    n.generators.loc[("high", "gas"), "marginal_cost"] = 120.0

    transformation = _tssb("undeclared", ["demand"])
    with pytest.raises(ValueError, match="differ between the scenarios"):
        transformation.run(n, verbose=False)


def test_hydro_flow_bounds_fit_every_scenario():
    """
    The bounds of the flows of a HydroUnitBlock come from the inflow: with the
    dry scenario first they must still let the wet one spill.
    """
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[30.0, 30.0, 30.0, 30.0])
    n.add("Generator", "solar", bus="bus", carrier="solar", p_nom_extendable=True,
          capital_cost=30.0, p_max_pu=[0.0, 0.6, 0.9, 0.3])
    n.add("Generator", "gas", bus="bus", carrier="gas", p_nom=100.0,
          marginal_cost=50.0)
    n.add("StorageUnit", "hydro", bus="bus", carrier="hydro", p_nom=20.0,
          max_hours=4.0, inflow=[10.0, 10.0, 10.0, 10.0],
          cyclic_state_of_charge=True)
    n = _two_scenarios(n)
    n.storage_units_t.inflow.loc[:, ("low", "hydro")] *= 0.3
    n.storage_units_t.inflow.loc[:, ("high", "hydro")] *= 6.0
    reference = _reference(n)

    transformation = _tssb("hydro_flow_bounds", ["hydro_inflow"])
    transformation.run(n, verbose=False)

    objective = float(transformation.result.objective_value)
    assert objective == pytest.approx(reference, rel=REL_TOL, abs=ABS_TOL)
