# -*- coding: utf-8 -*-
import re
import shutil
from pathlib import Path
import numpy as np
import pysmspp
import pytest

from conftest import (
    create_test_config,
    safe_remove,
    test_cases,
    REL_TOL,
    ABS_TOL,
    OUT_TEST,
    BUS_FORMS,
    BUS_FORM_IDS,
    skip_carrier_form,
)

from network_definition import NetworkDefinition
from pypsa2smspp.constants import nuclear_rules_default
from pypsa2smspp.transformation import Transformation

from pypsa2smspp.network_correction import (
    clean_ciclicity_storage,
    add_slack_unit,
)
from pypsa2smspp.utils import preprocess_zero_capital_cost_extendable_generators


# the rules of a nuclear unit switched off, the modulation ramps being the full
# thermal ones: a NuclearUnitBlock that behaves as a ThermalUnitBlock
NON_BINDING_NUCLEAR_RULES = {key: None for key in nuclear_rules_default}
NON_BINDING_NUCLEAR_RULES.update(modulation_ramp_fraction=1.0,
                                 modulation_time=2.0)


def run_ucblock(xlsx_path: Path, multi_carrier: bool = False,
                hydro_system: bool = False, configfile="auto"):
    """
    UCBlock regression test:
    - build network from Excel
    - solve reference with PyPSA
    - run full SMS++ pipeline in one call (no YAML), with the buses of each
      carrier in a carrier of the UCBlock if multi_carrier
    - compare objectives

    Returns the Transformation and the network it wrote the solution in.
    """
    case_name = (xlsx_path.stem + ("_carriers" if multi_carrier else "")
                 + ("_hsub" if hydro_system else ""))

    # Artifacts (optional)
    network_nc = OUT_TEST / f"network_{case_name}.nc"
    pypsa_lp = OUT_TEST / f"pypsa_{case_name}.lp"

    for p in (network_nc, pypsa_lp):
        safe_remove(p)

    # ---- Build network from Excel ----
    parser = create_test_config(xlsx_path)
    nd = NetworkDefinition(parser)

    n = nd.n
    skip_carrier_form(n, multi_carrier)
    n = clean_ciclicity_storage(n)
    if "sector" not in xlsx_path.name:
        n = add_slack_unit(n)

    # Work on a copy for reference solve
    network = n.copy()

    # ---- (1) PyPSA optimization (reference) ----
    solver_name = getattr(parser, "solver_name", "highs")
    network.optimize(solver_name=solver_name, include_objective_constant=True)

    # Export LP for debugging (best effort)
    try:
        network.model.to_file(fn=str(pypsa_lp))
    except Exception:
        pass

    try:
        obj_pypsa = float(network.objective + getattr(network, "objective_constant", 0.0))
    except Exception:
        obj_pypsa = float(network.objective)

    # ---- (2) SMS++ pipeline (ONE CALL) ----
    transformation = Transformation(
        capacity_expansion_ucblock=True,  # UCBlock
        # a committable generator is a ThermalUnitBlock
        enable_thermal_units=bool(network.generators.committable.any()),
        # the nuclear units are NuclearUnitBlocks, with rules that do not bind
        # so that the optimum is the one of PyPSA
        nuclear_units=({"nuclear": NON_BINDING_NUCLEAR_RULES}
                       if "nuclear" in set(network.generators.carrier) else None),
        hydro_system=hydro_system,
        # a committable link is a ConversionUnitBlock
        enable_conversion_units=bool(network.links.committable.any()),
        multi_carrier=multi_carrier,
        workdir=OUT_TEST,
        name=case_name,
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        fp_log="smspp_{name}_log.txt",
        fp_solution="smspp_{name}_solution.nc",
        configfile=configfile,
        pysmspp_options={},  # keep pySMSpp defaults
    )

    n = transformation.run(network, verbose=False)

    obj_smspp = float(transformation.result.objective_value)

    assert obj_smspp == pytest.approx(obj_pypsa, rel=REL_TOL, abs=ABS_TOL)

    # ---- (3) Optional export ----
    try:
        n.export_to_netcdf(str(network_nc))
    except Exception:
        pass

    return transformation, n


@pytest.mark.parametrize("multi_carrier", BUS_FORMS, ids=BUS_FORM_IDS)
@pytest.mark.parametrize("test_case_xlsx", test_cases["xlsx_paths"], ids=test_cases["ids"])
def test_ucblock(test_case_xlsx, multi_carrier):
    run_ucblock(test_case_xlsx, multi_carrier)


def ucblock_solver_config():
    """
    The BlockSolverConfig of the installed smspp_ucblock_solver, None if there
    is none. Its directory holds the InnerBCfg.txt that the tool reads by
    default, which asks for the "linearized" PolyhedralFunctionBlock that a
    MILPSolver needs.
    """
    solver = shutil.which("smspp_ucblock_solver")
    if solver is None:
        return None
    config = (Path(solver).resolve().parent.parent / "share" / "SMS++_tools"
              / "ucblock_solver" / "config")
    inner = config / "InnerBCfg.txt"
    if not (inner.exists() and (config / "BSCfg.txt").exists()
            and "PolyhedralFunctionBlock" in inner.read_text()):
        return None
    return pysmspp.SMSConfig(fp=config / "BSCfg.txt")


# the networks with a hydro StorageUnit
hydro_cases = [(path, name)
               for path, name in zip(test_cases["xlsx_paths"], test_cases["ids"])
               if re.search(r"_\d+h(_|$)", path.stem)]


@pytest.mark.parametrize("test_case_xlsx",
                         [path for path, _ in hydro_cases],
                         ids=[name for _, name in hydro_cases])
def test_ucblock_hydro_system(test_case_xlsx):
    """
    The hydro units in a HydroSystemUnitBlock, whose future cost of the water
    has no cut: the optimum is the one of PyPSA and of the HydroUnitBlocks in
    the UCBlock, and the solution of the hydro units is read back.
    """
    config = ucblock_solver_config()
    if config is None:
        pytest.skip("no installed smspp_ucblock_solver linearizing a "
                    "PolyhedralFunctionBlock")

    # the profiles that the xlsx does not give are drawn at random: the two
    # networks are drawn alike
    np.random.seed(0)
    plain, n_plain = run_ucblock(test_case_xlsx)
    np.random.seed(0)
    system, n = run_ucblock(test_case_xlsx, hydro_system=True,
                            configfile=config)

    assert (float(system.result.objective_value)
            == pytest.approx(float(plain.result.objective_value),
                             rel=REL_TOL, abs=ABS_TOL))

    hydro = n.storage_units.index[
        n.storage_units.carrier.isin(["hydro", "PHS"])]
    ucblock = system.sms_network.blocks["Block_0"]
    units = [ucblock.blocks[key] for key in ucblock.blocks
             if key.startswith("UnitBlock_")]
    assert ucblock.dimensions["NumberUnits"].value == len(units)
    hsub = units[-1]
    assert hsub.block_type == "HydroSystemUnitBlock"
    assert hsub.dimensions["NumberHydroUnits"].value == len(hydro)
    assert [hsub.blocks[f"HydroUnitBlock_{j}"].attributes["name"].value
            for j in range(len(hydro))] == list(hydro)
    polyhedral = hsub.blocks["PolyhedralFunctionBlock"]
    assert polyhedral.dimensions["PolyFunction_NumVar"].value == len(hydro)

    # the hydro units have their solution, which follows the balance of their
    # reservoir; hour by hour it need not be the one of the HydroUnitBlocks in
    # the UCBlock, since free water moves between hours of the same price
    # with the same optimum, but the water over the horizon is the same
    for attr in ("p_dispatch", "p_store", "state_of_charge"):
        assert not n.storage_units_t[attr][hydro].isna().any().any()
    for attr in ("p_dispatch", "p_store"):
        np.testing.assert_allclose(n.storage_units_t[attr][hydro].sum(),
                                   n_plain.storage_units_t[attr][hydro].sum(),
                                   rtol=REL_TOL, atol=ABS_TOL)
    assert_reservoir_balance(n, hydro)


def assert_reservoir_balance(n, units):
    """
    The state of charge of the StorageUnits units of n follows, snapshot by
    snapshot, the balance that PyPSA writes for it from p_store, p_dispatch,
    inflow and spill.
    """
    su = n.storage_units.loc[units]
    flows = n.storage_units_t
    weight = n.snapshot_weightings.stores.to_numpy()[:, None]
    soc = flows.state_of_charge[units]
    previous = np.array(soc.shift(1))
    previous[0] = np.where(su.cyclic_state_of_charge, soc.to_numpy()[-1],
                           su.state_of_charge_initial)
    inflow = n.get_switchable_as_dense("StorageUnit", "inflow")[units]
    spill = flows.spill.reindex(columns=units, fill_value=0.0)
    balance = (previous * (1 - su.standing_loss.to_numpy()) ** weight
               + weight * (su.efficiency_store.to_numpy()
                           * flows.p_store[units].to_numpy()
                           - flows.p_dispatch[units].to_numpy()
                           / su.efficiency_dispatch.to_numpy()
                           + inflow.to_numpy() - spill.to_numpy()))
    np.testing.assert_allclose(soc.to_numpy(), balance,
                               rtol=REL_TOL, atol=ABS_TOL)


def storage_unit_network():
    """
    One bus with a load of 50 over 24 hours, a generator at 10 and a
    StorageUnit half full that can store and has a marginal cost of 5.
    """
    import pandas as pd
    import pypsa

    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(24))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=50.0)
    n.add("Generator", "gen", bus="bus", p_nom=100.0, marginal_cost=10.0)
    n.add("StorageUnit", "battery", bus="bus", p_nom=100.0, max_hours=10.0,
          state_of_charge_initial=500.0, cyclic_state_of_charge=False,
          marginal_cost=5.0)
    return n


def test_storage_unit_marginal_cost_refused():
    """
    A StorageUnit that can store and has a marginal cost is refused, since
    PyPSA charges that cost on the dispatch only.
    """
    network = storage_unit_network()
    transformation = Transformation(
        capacity_expansion_ucblock=True,
        workdir=OUT_TEST,
        name="storage_unit_marginal_cost",
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        configfile="auto",
    )
    with pytest.raises(ValueError, match="marginal cost"):
        transformation.run(network, verbose=False)


def hydro_marginal_cost_network():
    """
    One bus over 4 hours with wind, gas at 50, a hydro reservoir with
    inflows and a pumped hydro storage that pumps the surplus of the wind,
    both with a marginal cost, which PyPSA charges on their dispatch only.
    """
    import pandas as pd
    import pypsa

    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[40.0, 80.0, 30.0, 90.0])
    n.add("Generator", "wind", bus="bus", p_nom=100.0,
          p_max_pu=[1.0, 0.1, 0.9, 0.0])
    n.add("Generator", "gas", bus="bus", p_nom=200.0, marginal_cost=50.0)
    n.add("StorageUnit", "hydro", bus="bus", carrier="hydro", p_nom=30.0,
          max_hours=3.0, p_min_pu=0.0, efficiency_dispatch=0.9,
          inflow=10.0, state_of_charge_initial=30.0,
          cyclic_state_of_charge=False, marginal_cost=20.0)
    n.add("StorageUnit", "phs", bus="bus", carrier="PHS", p_nom=40.0,
          max_hours=4.0, p_min_pu=-1.0, efficiency_store=0.8,
          efficiency_dispatch=0.9, state_of_charge_initial=0.0,
          cyclic_state_of_charge=False, marginal_cost=5.0)
    return n


def test_hydro_marginal_cost():
    """
    The marginal cost of a hydro StorageUnit is the ActivePowerCost of the
    turbine of its HydroUnitBlock: SMS++ has the optimum of PyPSA, of which
    that cost is more than a tenth.
    """
    network = hydro_marginal_cost_network()
    network.optimize(solver_name="highs", include_objective_constant=True)
    dispatch = network.storage_units_t.p_dispatch
    cost = float((dispatch * network.storage_units.marginal_cost).sum().sum())
    assert cost > 0.1 * network.objective
    assert network.storage_units_t.p_store["phs"].sum() > 0

    transformation = Transformation(
        capacity_expansion_ucblock=True,
        workdir=OUT_TEST,
        name="hydro_marginal_cost",
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        configfile="auto",
    )
    transformation.run(hydro_marginal_cost_network(), verbose=False)

    assert float(transformation.result.objective_value) == pytest.approx(
        network.objective, rel=REL_TOL, abs=ABS_TOL)

@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_free_capacity_with_minimum_output_is_refused(dynamic):
    """
    An extendable generator whose capacity costs nothing and whose output has
    a positive minimum is forced to produce more the more capacity it has:
    its best capacity is not known in advance, and fixing it at its maximum
    would force that output, hence it is refused, whether the minimum is
    static or in time.
    """
    import pypsa

    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[10.0, 20.0])
    n.add("Generator", "forced", bus="bus", p_nom_extendable=True,
          p_nom_max=50.0, capital_cost=0.0,
          p_min_pu=[0.0, 0.5] if dynamic else 0.5)

    with pytest.raises(ValueError, match="forced"):
        preprocess_zero_capital_cost_extendable_generators(n)


def test_network_cost_not_one_value_is_refused() -> None:
    """
    The cost of the flow on a link is one value for the whole horizon in
    SMS++, the marginal cost times the weighting of the snapshots (the case
    2n_1c_1g_1lcost.xlsx checks it against PyPSA): a marginal cost that varies
    over the snapshots, or weightings that do, are refused instead of written
    as those of the first snapshot.
    """
    import pypsa
    from pypsa2smspp.utils import resolve_param_value

    def network():
        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["a", "b"])
        n.add("Link", "ab", bus0="a", bus1="b", p_nom=10, marginal_cost=2.0)
        return n

    sizes = {"Links": {"Size": {"NetworkCost": "[Li]"}}}

    def cost(n):
        return resolve_param_value("marginal_cost", sizes, "Links_parameters",
                                   "NetworkCost", n.links, n.links_t, n,
                                   "Link", None)

    n = network()
    n.snapshot_weightings["objective"] = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        cost(n)

    n = network()
    n.links_t.marginal_cost["ab"] = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        cost(n)


def test_hydro_carrier_in_lower_case():
    """
    A StorageUnit of carrier phs is a HydroUnitBlock, whose turbine, pump
    and spillway are three generators of the UCBlock, whatever the case of
    its carrier.
    """
    import pandas as pd
    import pypsa

    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=50.0)
    n.add("Generator", "gen", bus="bus", p_nom=100.0, marginal_cost=10.0)
    n.add("StorageUnit", "pumped", bus="bus", carrier="phs", p_nom=20.0,
          max_hours=5.0)
    transformation = Transformation(workdir=OUT_TEST, name="phs_lower_case",
                                    overwrite=True)
    transformation.create_model(n, verbose=False)

    assert [unit["block"] for unit in transformation.unitblocks.values()] \
        == ["IntermittentUnitBlock", "HydroUnitBlock"]
    assert len(transformation.ucblock_variables["generator_node"]["value"]) \
        == 4


def co2_atmosphere_network():
    """
    One bus with a load of 100 over 24 hours, met by wind and by a gas plant
    that emits into the atmosphere, under the CO2 limit of PyPSA-Eur: a
    GlobalConstraint of type co2_atmosphere of 100 t.
    """
    import pandas as pd
    import pypsa

    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(24))
    n.add("Carrier", "co2", co2_emissions=-1.0)
    n.add("Bus", "bus")
    n.add("Bus", "gas")
    n.add("Bus", "co2 atmosphere", carrier="co2")
    n.add("Load", "load", bus="bus", p_set=100.0)
    n.add("Generator", "gas supply", bus="gas", p_nom=1000.0,
          marginal_cost=20.0)
    n.add("Generator", "wind", bus="bus", p_nom_extendable=True,
          capital_cost=2000.0, p_max_pu=0.5)
    n.add("Link", "ocgt", bus0="gas", bus1="bus", bus2="co2 atmosphere",
          p_nom=1000.0, efficiency=0.4, efficiency2=0.2)
    n.add("Store", "co2 atmosphere", bus="co2 atmosphere", carrier="co2",
          e_nom=1e6)
    n.add("GlobalConstraint", "CO2Limit", type="co2_atmosphere",
          carrier_attribute="co2_emissions", sense="<=", constant=100.0)
    return n


def add_co2_atmosphere_constraint(n, snapshots):
    """
    The constraint that PyPSA-Eur writes for the limit (its
    add_co2_atmosphere_constraint): the CO2 in the atmosphere at the last
    snapshot is at most 100 t.
    """
    n.model.add_constraints(
        n.model["Store-e"].loc[snapshots[-1], "co2 atmosphere"] <= 100.0)


def test_co2_atmosphere_limit():
    """
    SMS++ has the optimum of PyPSA under the CO2 limit, which binds.
    """
    network = co2_atmosphere_network()
    network.optimize(solver_name="highs", include_objective_constant=True,
                     extra_functionality=add_co2_atmosphere_constraint)
    assert network.stores_t.e["co2 atmosphere"].iloc[-1] == pytest.approx(100.0)

    transformation = Transformation(
        capacity_expansion_ucblock=True,
        workdir=OUT_TEST,
        name="co2_atmosphere_limit",
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        configfile="auto",
    )
    transformation.run(co2_atmosphere_network(), verbose=False)

    assert float(transformation.result.objective_value) == pytest.approx(
        network.objective, rel=REL_TOL, abs=ABS_TOL)


def test_thermal_unit_block_only_where_needed():
    """
    With the thermal units enabled, a generator of a thermal carrier is a
    ThermalUnitBlock if PyPSA commits it or it has a ramp limit, as the coal
    and the oil plant, and else an IntermittentUnitBlock, as the gas plant,
    which can then have a bound on its energy. A ramp limit that cannot bind
    is not written, the committable plant alone pays a stand-by cost, and
    the optimum is the one of PyPSA.
    """
    import pypsa

    n = pypsa.Network()
    n.set_snapshots(range(12))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus",
          p_set=[60, 55, 50, 70, 95, 120, 110, 80, 60, 100, 130, 75])
    n.add("Generator", "wind", bus="bus", carrier="onwind", p_nom=60.0,
          p_max_pu=[.9, .8, .2, .1, .5, .3, .0, .7, .9, .2, .1, .6])
    n.add("Generator", "gas", bus="bus", carrier="gas", p_nom=90.0,
          marginal_cost=50.0, e_sum_max=300.0)
    n.add("Generator", "oil", bus="bus", carrier="oil", p_nom=40.0,
          marginal_cost=80.0, stand_by_cost=70.0, ramp_limit_up=0.3,
          ramp_limit_down=1.0)
    n.add("Generator", "coal", bus="bus", carrier="coal", p_nom=80.0,
          marginal_cost=30.0, committable=True, p_min_pu=0.4,
          start_up_cost=900.0, stand_by_cost=20.0, min_up_time=2,
          ramp_limit_up=0.7, ramp_limit_down=0.6)
    n.add("Generator", "shedding", bus="bus", carrier="load", p_nom=1e4,
          marginal_cost=3000.0)
    reference = n.copy()
    reference.optimize(solver_name="highs", include_objective_constant=True)

    transformation = Transformation(
        capacity_expansion_ucblock=True,
        enable_thermal_units=True,
        workdir=OUT_TEST,
        name="thermal_unit_blocks",
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        fp_log="smspp_{name}_log.txt",
        fp_solution="smspp_{name}_solution.nc",
        configfile="auto",
    )
    transformation.run(n, verbose=False)

    units = {unit["name"]: unit for unit in transformation.unitblocks.values()}
    assert [units[name]["block"] for name in ("gas", "oil", "coal")] == [
        "IntermittentUnitBlock", "ThermalUnitBlock", "ThermalUnitBlock"]
    assert [[ramp in units[name]["variables"]
             for ramp in ("DeltaRampUp", "DeltaRampDown")]
            for name in ("oil", "coal")] == [[True, False], [False, False]]
    assert float(transformation.result.objective_value) == pytest.approx(
        float(reference.objective + reference.objective_constant),
        rel=REL_TOL, abs=ABS_TOL)


if __name__ == "__main__":
    run_ucblock(test_cases["xlsx_paths"][13])
