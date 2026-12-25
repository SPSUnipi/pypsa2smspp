# -*- coding: utf-8 -*-
"""
Created on Thu Jun 26 15:52:57 2025

@author: aless
"""

"""
utils.py

This module contains utility functions used throughout the Transformation 
process. These are stateless helper functions that operate on standard
data structures such as DataFrames, Series, or Networks, and can be reused 
across multiple components.

They are typically imported and used within the Transformation class.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import re
from pypsa2smspp import logger
from pypsa2smspp.constants import hydro_carriers
from pysmspp import Block
from typing import Optional, Sequence, Union


#%%
################################################################################################
########################## Utilities for PyPSA network values ##################################
################################################################################################

def get_param_as_dense(n, component, field, weights=True):
    """
    Get the parameters of a component as a dense DataFrame.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network.
    component : str
        The component to get the parameters from (e.g., 'Generator').
    field : str
        The field/attribute to extract.
    weights : bool, default=True
        Whether to weight time-dependent values by snapshot weights.

    Returns
    -------
    pd.DataFrame
        A dense DataFrame of parameter values across snapshots.
    """
    sns = n.snapshots

    if not n.investment_period_weightings.empty:
        periods = sns.unique("period")
        period_weighting = n.investment_period_weightings.objective[periods]
    weighting = n.snapshot_weightings.objective
    if not n.investment_period_weightings.empty:
        weighting = weighting.mul(period_weighting, level=0).loc[sns]
    else:
        weighting = weighting.loc[sns]

    if field in n.components[component].static.columns:
        # all the snapshots of the network are the default, and passing them
        # explicitly makes PyPSA check each of them again at every call
        field_val = n.get_switchable_as_dense(component, field)
    else:
        field_val = n.dynamic(component)[field]

    if weights:
        field_val = field_val.mul(weighting, axis=0)
    return field_val


def is_extendable(component_df, component_type, nominal_attrs):
    """
    Returns the boolean Series indicating which components are extendable.

    Parameters
    ----------
    component_df : pd.DataFrame
        The component DataFrame (e.g., n.generators).
    component_type : str
        The PyPSA component type (e.g., "Generator").
    nominal_attrs : dict
        Dictionary mapping component types to nominal attribute names.

    Returns
    -------
    pd.Series
        Boolean Series where True indicates an extendable component.
    """
    attr = nominal_attrs.get(component_type)
    extendable_attr = f"{attr}_extendable"
    return component_df[extendable_attr].values


def filter_extendable_components(components_df, component_type, nominal_attrs):
    """
    Filters a component DataFrame to retain only extendable components.

    Parameters
    ----------
    components_df : pd.DataFrame
        DataFrame of a PyPSA component (e.g., n.generators).
    component_type : str
        Component type (capitalized singular, e.g., "Generator").
    nominal_attrs : dict
        Mapping from component types to their nominal attributes.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with only extendable entries.
    """
    attr = nominal_attrs.get(component_type)
    if not attr:
        return components_df

    extendable_attr = f"{attr}_extendable"
    if extendable_attr not in components_df.columns:
        return components_df

    df = components_df[components_df[extendable_attr]]

    # Special handling for exploded Links
    if component_type == "Link" and df.index.str.contains("__").any():
        df = filter_primary_extendable_links(df)

    return df



def filter_primary_extendable_links(links_df: pd.DataFrame) -> pd.DataFrame:
    """
    From an exploded Link DataFrame, keep only one extendable link per
    original physical link (i.e. before '__').

    Priority:
      1) is_primary_branch == True (if column exists)
      2) first occurrence (stable)

    Parameters
    ----------
    links_df : pd.DataFrame
        DataFrame of PyPSA links (possibly exploded into branches).

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with only one extendable link per physical link.
    """
    if links_df.empty:
        return links_df

    df = links_df.copy()

    # Extract physical link name (before '__')
    physical_name = df.index.to_series().str.split("__", n=1).str[0]
    df["_physical_name"] = physical_name.values

    selected = []

    for _, group in df.groupby("_physical_name", sort=False):
        if "is_primary_branch" in group.columns:
            primary = group[group["is_primary_branch"]]
            if not primary.empty:
                selected.append(primary.iloc[0])
                continue

        # Fallback: keep first row
        selected.append(group.iloc[0])

    out = pd.DataFrame(selected)
    return out.drop(columns="_physical_name")



def get_bus_idx(n, components_df, bus_series, column_name, dtype="uint32"):
    """
    Maps one or multiple bus series to their integer indices in n.buses and
    stores them as new columns in the components_df.

    Parameters
    ----------
    n : pypsa.Network
        The network.
    components_df : pd.DataFrame
        DataFrame of the component to update.
    bus_series : pd.Series or list of pd.Series
        Series (or list of Series) of bus names (e.g., generators.bus, lines.bus0).
    column_name : str or list of str
        Name(s) of the new column(s) to store numeric indices.
    dtype : str, optional
        Data type of the index column(s) (default: "uint32").

    Returns
    -------
    None
    """
    if isinstance(bus_series, list):
        for series, col in zip(bus_series, column_name):
            components_df[col] = series.map(n.buses.index.get_loc).astype(dtype).values
    else:
        components_df[column_name] = bus_series.map(n.buses.index.get_loc).astype(dtype).values


def get_bus_demand_matrix(n) -> pd.DataFrame:
    """
    Aggregate load demand by bus, including both dynamic and static loads.

    Returns
    -------
    pd.DataFrame
        Index = buses, columns = snapshots.
    """
    if getattr(n, "loads", None) is None or n.loads.empty:
        return pd.DataFrame(index=n.buses.index, columns=n.snapshots, dtype=float).fillna(0.0)

    demand_by_load = get_param_as_dense(n, "Load", "p_set", weights=False)

    demand_by_bus = demand_by_load.T.groupby(n.loads.bus).sum()

    demand_by_bus = demand_by_bus.reindex(index=n.buses.index, fill_value=0.0)
    demand_by_bus = demand_by_bus.reindex(columns=n.snapshots, fill_value=0.0)
    demand_by_bus = demand_by_bus.fillna(0.0)

    return demand_by_bus


def get_nominal_aliases(component_type, nominal_attrs):
    """
    Creates aliases for nominal attributes used in the investment block.

    Parameters
    ----------
    component_type : str
        PyPSA component type (e.g., 'Generator').
    nominal_attrs : dict
        Dictionary of nominal attributes.

    Returns
    -------
    dict
        Aliases for the nominal attribute, min, and max.
    """
    base = nominal_attrs[component_type]
    return {
        base: "p_nom",
        base + "_min": "p_nom_min",
        base + "_max": "p_nom_max",
    }


def module_size(p_nom_mod):
    """The size of a module of an extendable asset, 1 if it is not modular.

    PyPSA writes the capacity of a modular asset as an integer number of
    modules of size p_nom_mod; the design of the unit that translates it
    counts modules too, so its maximum power and its investment cost are
    those of a module, and its capacity is the design times this size.
    """
    value = first_scalar(p_nom_mod)
    return value if value > 0 else 1.0


def module_factor(p_nom_extendable, p_nom_mod):
    """The size of a module where the asset is extendable and modular, 1 elsewhere.

    It works element by element, the arguments being scalars, 1-length
    containers or frames aligned with the value it multiplies.
    """
    extendable = np.asarray(p_nom_extendable, dtype=bool)
    size = np.asarray(p_nom_mod, dtype=float)
    factor = np.where(extendable & (size > 0), size, 1.0)
    return float(factor.ravel()[0]) if factor.size == 1 else factor


def is_modular(p_nom_mod):
    """True if the asset is built in modules of size p_nom_mod."""
    return first_scalar(p_nom_mod) > 0


def first_scalar(x):
    """Return the first scalar value from a pandas/NumPy 1-length container, else cast to float.
    This keeps code robust when inputs come as 1-length Series/Index/ndarray.
    """
    try:
        # pandas Series/Index
        if hasattr(x, "iloc"):
            return float(x.iloc[0])
        # numpy array / list / tuple
        if hasattr(x, "__len__") and not hasattr(x, "shape") or (hasattr(x, "shape") and x.shape != ()):
            return float(list(x)[0])
        # 0-d numpy or plain scalar
        return float(getattr(x, "item", lambda: x)())
    except Exception:
        return float(x)


def _normalize_selector(x: Union[bool, str, Sequence[str]]) -> Union[bool, list[str]]:
    """Normalize selector types: bool | str | list[str] -> bool | list[str]."""
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else []
    out = [str(v).strip() for v in x]
    return [v for v in out if v]




#%%
#################################################################################################
############################### Dimensions for SMS++ ############################################
#################################################################################################

def ucblock_variables(n, links_after):
    """
    Build UCBlock variables related to names and topology indexing.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network.

    Returns
    -------
    dict
        Dictionary with UCBlock variables.
    """
    node_names = np.array(n.buses.index.astype(str), dtype=object)
    line_names = np.array(
        list(n.lines.index.astype(str)) + list(links_after.index.astype(str)),
        dtype=object,
    )

    variables = {
        "node_name": {
            "name": "NodeName",
            "type": "str",
            "size": ("NumberNodes",),
            "value": node_names,
        },
        "line_name": {
            "name": "LineName",
            "type": "str",
            "size": ("NumberLines",),
            "value": line_names,
        },
    }

    return variables

def has_time_dependent_link_data(n):
    """
    Return True if at least one supported Link time-dependent attribute
    is explicitly provided.
    """
    for attr in ("efficiency", "p_min_pu", "p_max_pu"):
        df = getattr(n.links_t, attr, None)

        if df is not None and not df.empty and df.notna().to_numpy().any():
            return True

    return False

# the types of GlobalConstraint that bound the dispatch, hence the ones a
# pollutant budget can hold; a constraint of any other type, a limit on the
# capacities above all, is left out of the model with a warning
POLLUTANT_BUDGET_TYPES = ( "primary_energy" , "operational_limit" ,
                           "co2_atmosphere" )


def pollutant_budget_data(n, generator_owner, storage_owner):
    """
    Translate the global constraints of a PyPSA network on the dispatch into
    the pollutant budget constraints of a UCBlock.

    PyPSA writes a primary energy limit on the carrier attribute e with
    constant C as

        sum_t w_t sum_g ( e_c(g) / eta_g,t ) p_g,t
          + sum_s e_c(s) ( l_s,-1 - l_s,T ) <= C          (or >=, or ==)

    where w_t is the weighting of snapshot t, eta_g,t the efficiency of
    generator g, and the second sum is on the storage units and stores whose
    carrier has the attribute and whose level is not cyclic, l_s,T being the
    level at the last snapshot and l_s,-1 the initial one; an operational
    limit on the carrier c is the same with the factor of a generator of that
    carrier equal to 1 and the others left out. A limit of type co2_atmosphere
    is not written by PyPSA but by PyPSA-Eur (add_co2_atmosphere_constraint):
    it bounds sum_s l_s,T, the sum being on the stores whose level is not
    cyclic and whose bus has a carrier with the attribute. The UCBlock
    constraint of zone B of pollutant p is

        O^mn_B,p <= sum_t sum_g rho_t,p,g p_g,t + sum_t sum_s sigma_t,p,s v_s,t
                 <= O_B,p

    hence rho_t,p,g = w_t e_c(g) / eta_g,t, sigma_T,p,s = - e_c(s) (zero at
    the other times), and O_B,p and O^mn_B,p are C - sum_s e_c(s) l_s,-1 on
    the sides the sense bounds (+inf and -inf on the others); for a limit on
    the atmosphere sigma_T,p,s = 1 and the bounds are C. Each constraint
    becomes a pollutant with a single zone spanning all the nodes.

    Parameters
    ----------
    n : pypsa.Network
        The (deterministic) PyPSA network.
    generator_owner : list of tuple
        For each electrical generator of the UCBlock, in order, the pair
        (component list name, component name) it comes from.
    storage_owner : list of tuple
        For each storage of the UCBlock, in order, the same pair.

    Returns
    -------
    dict or None
        None if there is nothing to translate, otherwise the names of the
        translated constraints ("names"), their upper and lower bounds
        ("budget", "min_budget"), the factors of the generators over
        (TimeHorizon, NumberPollutants, NumberElectricalGenerators) ("rho")
        and those of the storages ("storage_rho").
    """
    glcs = n.global_constraints
    if glcs.empty:
        return None

    T = len(n.snapshots)
    weightings = n.snapshot_weightings.loc[n.snapshots, "generators"].to_numpy()

    # the UCBlock position of each component, a storage unit having one as a
    # storage and one (three, when it is a hydro unit) as a generator
    generator_position = {}
    for position, owner in enumerate(generator_owner):
        generator_position.setdefault(owner, position)
    storage_position = {owner: position
                        for position, owner in enumerate(storage_owner)}

    names, budget, min_budget, rho, storage_rho = [], [], [], [], []

    for name, glc in glcs.iterrows():
        if glc.type not in POLLUTANT_BUDGET_TYPES:
            logger.warning(
                f"GlobalConstraint {name} is not translated into a pollutant "
                f"budget: its type, {glc.type}, does not bound the dispatch."
            )
            continue

        if glc.type == "co2_atmosphere":
            emitting = n.carriers.index[n.carriers[glc.carrier_attribute] != 0]
            stores = n.stores.index[
                n.stores.bus.map(n.buses.carrier).isin(emitting)
                & ~n.stores.e_cyclic.astype(bool)]
            if stores.empty:
                continue
            missing = next((store for store in stores
                            if ("stores", store) not in storage_position), None)
            if missing is not None:
                logger.warning(
                    f"GlobalConstraint {name} is not translated into a "
                    f"pollutant budget: {missing} is not a unit of the UCBlock."
                )
                continue
            storage_rho_p = np.zeros((T, len(storage_owner)))
            for store in stores:
                storage_rho_p[T - 1, storage_position[("stores", store)]] = 1.0
            names.append(name)
            budget.append(np.inf if glc.sense == ">=" else float(glc.constant))
            min_budget.append(-np.inf if glc.sense == "<="
                              else float(glc.constant))
            rho.append(np.zeros((T, len(generator_owner))))
            storage_rho.append(storage_rho_p)
            continue

        # the factor of each carrier: the attribute itself for a primary
        # energy limit, 1 for the one carrier an operational limit is on
        if glc.type == "primary_energy":
            factors = n.carriers[glc.carrier_attribute]
            factors = factors[factors != 0]
        else:
            factors = pd.Series(1.0, index=[glc.carrier_attribute])

        if factors.empty:
            continue

        rho_p = np.zeros((T, len(generator_owner)))
        storage_rho_p = np.zeros((T, len(storage_owner)))
        constant = 0.0
        missing = None

        # the generators, whose factor is divided by the efficiency where the
        # limit is on a primary energy, and weighted as the objective is
        gens = n.generators[n.generators.carrier.isin(factors.index)]
        if not gens.empty:
            efficiency = (
                n.get_switchable_as_dense("Generator", "efficiency")
                .loc[n.snapshots, gens.index].to_numpy()
                if glc.type == "primary_energy"
                else np.ones((T, len(gens)))
            )
            factor = gens.carrier.map(factors).to_numpy()
            for j, gen in enumerate(gens.index):
                position = generator_position.get(("generators", gen))
                if position is None:
                    missing = gen
                    break
                rho_p[:, position] += weightings * factor[j] / efficiency[:, j]

        # the storages, which are charged for what their level has lost over
        # the horizon, the initial one being a constant of the row
        levels = [("storage_units", "cyclic_state_of_charge",
                   "state_of_charge_initial"),
                  ("stores", "e_cyclic", "e_initial")]
        for list_name, cyclic, initial in levels:
            if missing is not None:
                break
            components = getattr(n, list_name)
            components = components[components.carrier.isin(factors.index)
                                    & ~components[cyclic].astype(bool)]
            for component in components.index:
                position = storage_position.get((list_name, component))
                if position is None:
                    missing = component
                    break
                factor = factors[components.carrier[component]]
                storage_rho_p[T - 1, position] -= factor
                constant += factor * components[initial][component]

        if missing is not None:
            logger.warning(
                f"GlobalConstraint {name} is not translated into a pollutant "
                f"budget: {missing} is not a unit of the UCBlock."
            )
            continue

        # the constant of the initial levels sits on the left-hand side, so
        # what bounds the sum of the terms is the constant of PyPSA less it
        rhs = float(glc.constant) - constant
        sense = str(glc.sense)
        names.append(name)
        budget.append(np.inf if sense == ">=" else rhs)
        min_budget.append(-np.inf if sense == "<=" else rhs)
        rho.append(rho_p)
        storage_rho.append(storage_rho_p)

    if not names:
        return None

    return {
        "names": names,
        "budget": np.array(budget),
        "min_budget": np.array(min_budget),
        "rho": np.stack(rho, axis=1),
        "storage_rho": np.stack(storage_rho, axis=1),
    }


def ucblock_dimensions(n):
    """
    Computes the dimensions of the UCBlock from the PyPSA network.
    """
    if len(n.snapshots) == 0:
        raise ValueError("No snapshots defined in the network.")

    components = {
        "NumberUnits": ["generators", "storage_units", "stores"],
        "NumberElectricalGenerators": ["generators", "storage_units", "stores"],
        "NumberNodes": ["buses"],
        "NumberLines": ["lines", "links"],
    }

    dimensions = {
        "TimeHorizon": len(n.snapshots),
        **{
            name: sum(len(getattr(n, comp)) for comp in comps)
            for name, comps in components.items()
        },
    }

    return dimensions


def networkblock_dimensions(n, expansion_ucblock):
    """
    Computes NetworkBlock dimensions from a PyPSA network `n`.
    Returns a dict with:
      - Lines, Links, combined (physical objects)
      - NumberLines, NumberBranches
      - HyperMode (True iff NumberBranches > NumberLines)
    Notes:
      - Multi-link detection is based on bus2, bus3, ... columns
        that are present AND have non-empty values.
    """
    # --- physical counts (each physical link counts 1 even if multi-output) ---
    lines_count = len(getattr(n, "lines", []))
    links_count = len(getattr(n, "links", []))
    combined_count = lines_count + links_count
    
    if expansion_ucblock:
        # count extendable AC lines (s_nom_extendable == True)
        if hasattr(n, "lines") and "s_nom_extendable" in n.lines:
            num_design_lines = int(
                n.lines["s_nom_extendable"]
                .fillna(False)
                .astype(bool)
                .sum()
            )
        else:
            num_design_lines = 0
    
        # count extendable links (p_nom_extendable == True)
        if hasattr(n, "links") and "p_nom_extendable" in n.links:
            num_design_links = int(
                n.links["p_nom_extendable"]
                .fillna(False)
                .astype(bool)
                .sum()
            )
        else:
            num_design_links = 0
        
        
        return {
            "Lines": lines_count,
            "Links": links_count,
            "combined": combined_count,
            "NumberLines": combined_count,
            "NumberDesignLines_lines": num_design_lines,
            "NumberDesignLines_links": num_design_links,
            "NumberBranches": 0,
        }

    # # --- detect extra outputs from multi-links to build branches ---
    # extra_outputs = 0
    # if links_count > 0:
    #     link_df = n.links
    #     # iterate bus2, bus3, ... only while column exists
    #     k = 2
    #     while f"bus{k}" in link_df.columns:
    #         s = link_df[f"bus{k}"]
    #         # count non-empty entries: notna and not just whitespace
    #         valid = s.notna() & (s.astype(str).str.strip() != "")
    #         extra_outputs += int(valid.sum())
    #         k += 1

    # # For branches: each physical line contributes 1 branch.
    # # Each physical link contributes 1 branch for bus1 (the first output),
    # # plus one branch for every additional non-empty bus{k>=2}.
    # number_lines = combined_count
    # number_branches = lines_count + links_count + extra_outputs

    return {
        "Lines": lines_count,
        "Links": links_count,
        "combined": combined_count,
        "NumberLines": combined_count,
        "NumberBranches": 0,
    }



def investmentblock_dimensions(n, expansion_ucblock, nominal_attrs):
    """
    Computes the dimensions of the InvestmentBlock from the PyPSA network.
    If expansion is in UCBlocks, calculates for lines only
    
    """
    investment_components = ['lines', 'links'] if expansion_ucblock else ['generators', 'storage_units', 'stores', 'lines', 'links']
    num_assets = 0
    for comp in investment_components:
        df = getattr(n, comp)
        comp_type = comp[:-1].capitalize() if comp != "storage_units" else "StorageUnit"
        attr = nominal_attrs.get(comp_type)
        if attr and f"{attr}_extendable" in df.columns:
            num_assets += df[f"{attr}_extendable"].sum()

    return {"NumberDesignLines": int(num_assets), "NumberSubNetwork": int(len(n.snapshots))} if expansion_ucblock else {"NumAssets": int(num_assets)}


def hydroblock_dimensions():
    """
    Computes the static dimensions for a HydroUnitBlock (assuming one reservoir).
    """
    dimensions = dict()
    dimensions["NumberReservoirs"] = 1
    # the arcs of a reservoir: turbine, pump, spillway
    dimensions["NumberArcs"] = 3 * dimensions["NumberReservoirs"]
    dimensions["TotalNumberPieces"] = 3
    return dimensions


def add_unit_block(ucblock, unit_block, block, hydro_system=False,
                   future_cost=None):
    """
    Attach the Block of a unit to the UCBlock, as its UnitBlock_i.

    With hydro_system the HydroUnitBlocks are instead the HydroUnitBlock_j of
    a single HydroSystemUnitBlock, which is the UnitBlock_i of the first of
    them. Since the generators of the HydroSystemUnitBlock are those of its
    HydroUnitBlocks, in their order, the hydro units have to be the last ones
    for the generators to keep their place [GeneratorNode]. Its
    PolyhedralFunctionBlock, the future cost of the water, has one active
    Variable per reservoir, no row, and the scalars in future_cost.

    Parameters
    ----------
    ucblock : pysmspp.Block
        The UCBlock, whose NumberUnits is set to the UnitBlocks it holds.
    unit_block : dict
        The unit, an entry of Transformation.unitblocks.
    block : pysmspp.Block
        The Block of the unit.
    hydro_system : bool, default False
        Whether the HydroUnitBlocks go in a HydroSystemUnitBlock.
    future_cost : dict, optional
        The scalar variables of the PolyhedralFunctionBlock, by name.
    """
    if not hydro_system:
        ucblock.add_block(unit_block["enumerate"], block=block)
        return

    units = [key for key in ucblock.blocks if key.startswith("UnitBlock_")]
    system = ucblock.blocks[units[-1]] if units else None
    if system is not None and system.block_type != "HydroSystemUnitBlock":
        system = None

    if unit_block["block"] != "HydroUnitBlock":
        if system is not None:
            raise ValueError(
                f"{unit_block['name']} comes after the hydro units, which "
                "hydro_system wants to be the last units: put the hydro "
                "StorageUnits after the other ones."
            )
        ucblock.add_block(unit_block["enumerate"], block=block)
        return

    if np.any(unit_block.get("Extendable", False)):
        raise ValueError(
            f"{unit_block['name']} is an extendable hydro unit, which "
            "hydro_system does not support."
        )

    if system is None:
        system = Block().from_kwargs(block_type="HydroSystemUnitBlock")
        system.add_dimension("NumberHydroUnits", 0)
        polyhedral = Block().from_kwargs(block_type="PolyhedralFunctionBlock")
        polyhedral.add_dimension("PolyFunction_NumVar", 0)
        for name, value in (future_cost or {}).items():
            polyhedral.add_variable(name, "float", (), value)
        system.add_block("PolyhedralFunctionBlock", block=polyhedral)
        ucblock.add_block(unit_block["enumerate"], block=system)
        units.append(unit_block["enumerate"])

    # the HydroUnitBlocks are listed before the PolyhedralFunctionBlock
    polyhedral = system.blocks.pop("PolyhedralFunctionBlock")
    j = system.dimensions["NumberHydroUnits"].value
    system.add_block(f"HydroUnitBlock_{j}", block=block)
    system.blocks["PolyhedralFunctionBlock"] = polyhedral

    system.add_dimension("NumberHydroUnits", j + 1, force=True)
    polyhedral.add_dimension(
        "PolyFunction_NumVar",
        polyhedral.dimensions["PolyFunction_NumVar"].value
        + unit_block["dimensions"]["NumberReservoirs"],
        force=True,
    )
    ucblock.add_dimension("NumberUnits", len(units), force=True)


def hydro_system_unit_solutions(solution_block, unitblocks, num_units):
    """
    The Solutions of the units of a UCBlock whose HydroUnitBlocks are in a
    HydroSystemUnitBlock [see add_unit_block()], as UnitBlock_i in the order
    of the units of Transformation.unitblocks: the Solution of the j-th
    HydroUnitBlock is its HydroSystemUnitSolution_j, with the rows of the
    ActivePower of the HydroSystemUnitBlock that are of its generators.

    Parameters
    ----------
    solution_block : pysmspp.Block
        The Solution of the UCBlock.
    unitblocks : dict
        Transformation.unitblocks.
    num_units : int
        The number of units in unitblocks.

    Returns
    -------
    types.SimpleNamespace
        An object whose blocks are the Solutions of the units, by UnitBlock_i;
        a missing one is left out.
    """
    kinds = {unit["enumerate"]: unit["block"] for unit in unitblocks.values()
             if "enumerate" in unit}
    blocks = {}
    system = None
    hydro_index = 0
    generator_index = 0
    unit_index = 0
    for i in range(num_units):
        key = f"UnitBlock_{i}"
        if kinds.get(key) == "HydroUnitBlock":
            if system is None:
                system = solution_block.blocks.get(f"UnitBlock_{unit_index}")
                unit_index += 1
            solution = (None if system is None else system.blocks.get(
                f"HydroSystemUnitSolution_{hydro_index}"))
            hydro_index += 1
            if solution is not None:
                variables = dict(solution.variables)
                flow = variables.get("VolumetricFlow")
                power = system.variables.get("ActivePower")
                if flow is not None and power is not None:
                    number_generators = np.shape(flow.data)[0]
                    variables.setdefault("ActivePower", SimpleNamespace(
                        data=np.asarray(power.data)[
                            generator_index:generator_index + number_generators]))
                    generator_index += number_generators
                solution = SimpleNamespace(variables=variables,
                                           blocks=solution.blocks)
        else:
            solution = solution_block.blocks.get(f"UnitBlock_{unit_index}")
            unit_index += 1
        if solution is not None:
            blocks[key] = solution
    return SimpleNamespace(blocks=blocks)


def hydro_system_mapping_paths(data_mappings, unitblocks):
    """
    The data mappings of a StochasticBlock whose UCBlock has its
    HydroUnitBlocks in a HydroSystemUnitBlock [see add_unit_block()]: a path
    B(i) to the i-th unit, when this is the j-th HydroUnitBlock, becomes
    B(h) B(j) to the HydroUnitBlock_j inside the HydroSystemUnitBlock, which
    is the UnitBlock_h (its PolyhedralFunctionBlock being its last sub-Block,
    the HydroUnitBlock_j is its j-th one). The paths to the other units do
    not change, the hydro units being the last ones.

    Parameters
    ----------
    data_mappings : list of dict
        The data mappings, each with its "abstract_paths" whose group
        indices start from the UCBlock.
    unitblocks : dict
        Transformation.unitblocks.

    Returns
    -------
    list of dict
        The data mappings, the ones to a hydro unit with their paths changed.
    """
    hydro = sorted(int(unit["enumerate"].split("_")[-1])
                   for unit in unitblocks.values()
                   if unit.get("block") == "HydroUnitBlock"
                   and "enumerate" in unit)
    if not hydro:
        return data_mappings
    position = {index: j for j, index in enumerate(hydro)}
    system = hydro[0]

    mappings = []
    for mapping in data_mappings:
        paths = []
        for path in mapping.get("abstract_paths") or []:
            groups = list(path.get("group_indices", []))
            if (path.get("node_types", "").startswith("B") and groups
                    and int(groups[0]) in position):
                path = {
                    "node_types": "B" + path["node_types"],
                    "group_indices": [str(system),
                                      str(position[int(groups[0])])]
                                     + groups[1:],
                    "element_indices": [None] + list(path["element_indices"]),
                    "range_indices": [None] + list(path["range_indices"]),
                }
            paths.append(path)
        if "abstract_paths" in mapping and mapping["abstract_paths"] is not None:
            mapping = dict(mapping, abstract_paths=paths)
        mappings.append(mapping)
    return mappings

# -------------------------------- Correction --------------------------------------

def correct_dimensions(
    dimensions,
    stores_df,
    links_merged_df,
    n,
    expansion_ucblock,
    fixed_investment_generators=0,
    fixed_investment_lines_links=0,
):
    """
    Correct SMS++ dimensions based on particular cases/flags
    1. if we merge links, reduce the number of lines associated
    2. if we expand lines with DesignNetworkBlock, define NumberNetworks
    3. if we are in sector coupled, reduce the number of branches associated (if merge_links)
    4. if generator preprocessing makes investment generators fixed, remove them from NumAssets
    5. if line/link preprocessing makes investment lines/links fixed, remove them from
       the design lines (UCBlock path) or from NumAssets (InvestmentBlock path)
    """
    
    # Prime righe facoltative perché se ho sector coupled lo gestisco già alla fine...
    number_merged_links = dimensions['NetworkBlock']['Links'] - len(links_merged_df)
    number_ext_merg_links = dimensions['NetworkBlock']['merged_links_ext']
    
    # Reduce the number of lines depending on the merged links
    dimensions['NetworkBlock']['Links'] -= number_merged_links
    dimensions['NetworkBlock']['combined'] -= number_merged_links
    dimensions['UCBlock']['NumberLines'] -= number_merged_links

    if has_time_dependent_link_data(n):
        dimensions['UCBlock']["NumberInstants"] = dimensions['UCBlock']["TimeHorizon"]
    
    if expansion_ucblock:
       dimensions['InvestmentBlock']['NumberDesignLines'] -= number_ext_merg_links
       dimensions['NetworkBlock']['NumberDesignLines_links'] -= number_ext_merg_links
       dimensions['InvestmentBlock']['NumberDesignLines'] -= int(fixed_investment_lines_links)
       dimensions['NetworkBlock']['NumberDesignLines_links'] -= int(fixed_investment_lines_links)
       if dimensions['InvestmentBlock']['NumberDesignLines'] > 0:
           dimensions['UCBlock']['NumberNetworks'] = 1
    else:
       dimensions['InvestmentBlock']['NumAssets'] -= number_ext_merg_links
       dimensions['InvestmentBlock']['NumAssets'] -= int(fixed_investment_generators)
       dimensions['InvestmentBlock']['NumAssets'] -= int(fixed_investment_lines_links)
    
    if dimensions['NetworkBlock']['NumberBranches'] > 0:
        # dimensions['NetworkBlock']['NumberBranches'] -= number_merged_links # sbagliato perché viene calcolato dopo e quindi tiene già conto dei 100
        # dimensions['InvestmentBlock']['NumberDesignLines'] = dimensions['NetworkBlock']['NumberBranches_ext']
        # dimensions['NetworkBlock']['NumberLines'] = dimensions['NetworkBlock']['combined']
    
        # Correct number of links and branches based on real branches
        dimensions['NetworkBlock']['NumberBranches'] += dimensions['NetworkBlock']['Lines']
        dimensions['UCBlock']['NumberBranches'] = dimensions['NetworkBlock']['NumberBranches']
        dimensions['NetworkBlock']['Links'] = dimensions['NetworkBlock']['NumberBranches'] - dimensions['NetworkBlock']['Lines']
        


#%%
###############################################################################################
############################### Direct transformation #########################################
###############################################################################################

def _normalize_carrier_list(x: Union[str, Sequence[str]]) -> set[str]:
    """Normalize carrier list to lowercase set."""
    if isinstance(x, str):
        x = [x]
    return {str(v).strip().lower() for v in x if str(v).strip()}


def get_attr_name(
    component_type: str,
    carrier: str | None = None,
    *,
    enable_thermal_units: bool = False,
    intermittent_carriers: Optional[Union[str, Sequence[str]]] = None,
    default_intermittent: Sequence[str] = (),
    nuclear_carriers: Optional[Union[str, Sequence[str]]] = None,
) -> str:
    """
    Maps a PyPSA component type and its carrier to the corresponding
    UnitBlock attribute name.

    Logic for Generators:
      - slack/load shedding -> SlackUnitBlock_parameters
      - if enable_thermal_units=True -> IntermittentUnitBlock_parameters (no thermals)
      - else:
          intermittent set = intermittent_carriers if provided else default_intermittent
          carrier in intermittent set -> IntermittentUnitBlock_parameters
          carrier in nuclear_carriers -> NuclearUnitBlock_parameters
          otherwise -> ThermalUnitBlock_parameters
    """
    c = carrier.lower() if carrier else None

    # Generators
    if component_type == "Generator":
        if c in {"slack", "load_shedding", "load shedding", "load"}:
            return "SlackUnitBlock_parameters"

        if not enable_thermal_units:
            return "IntermittentUnitBlock_parameters"

        # Thermals are allowed: decide intermittent vs thermal by carrier list
        intermittent_set = (
            _normalize_carrier_list(intermittent_carriers)
            if intermittent_carriers is not None
            else {str(v).strip().lower() for v in default_intermittent if str(v).strip()}
        )

        if c is not None and c in intermittent_set:
            return "IntermittentUnitBlock_parameters"

        if (
            c is not None
            and nuclear_carriers is not None
            and c in _normalize_carrier_list(nuclear_carriers)
        ):
            return "NuclearUnitBlock_parameters"

        return "ThermalUnitBlock_parameters"

    # StorageUnit
    if component_type == "StorageUnit":
        if c in hydro_carriers:
            return "HydroUnitBlock_parameters"
        return "BatteryUnitBlock_parameters"

    # Store
    if component_type == "Store":
        return "BatteryUnitBlock_store_parameters"

    # Lines
    if component_type == "Line":
        return "Lines_parameters"

    # Links
    if component_type == "Link":
        return "Links_parameters"

    raise ValueError(f"Component type {component_type} with carrier {carrier} not recognized.")
# ------------------------ Pre-processing functions --------------------------------

def fold_fom_cost_into_capital_cost(n):
    """
    Adds fom_cost to capital_cost, and sets fom_cost to 0, on every component
    that has both.

    PyPSA puts ( capital_cost + fom_cost ) times the capacity of an extendable
    asset in its objective, the part of the existing capacity in
    objective_constant, while the investment cost of a design Variable of
    SMS++ is a single datum: folding the two makes it the cost PyPSA has.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network, modified in place.

    Returns
    -------
    pypsa.Network
        The same network.
    """
    for comp in ("generators", "storage_units", "stores", "lines", "links"):
        df = getattr(n, comp)
        if df.empty or "fom_cost" not in df.columns or \
                "capital_cost" not in df.columns:
            continue
        fom = df["fom_cost"].fillna(0.0).astype(float)
        if not fom.any():
            continue
        df["capital_cost"] = df["capital_cost"].fillna(0.0).astype(float) + fom
        df["fom_cost"] = 0.0
    return n


def demand_scaled_capacity(n, factor=10.0, fallback=1e9):
    """
    The capacity at which an asset with zero capital cost and no finite
    maximum is fixed, scaled to the demand of the network.

    No asset usefully carries or produces more power than the whole network
    consumes, hence ``factor`` times the peak of the total load never binds
    at the optimum; a fixed huge value (e.g., 1e9) does not bind either, but
    it is badly scaled when the balance rows of the network are relaxed, as
    in a Lagrangian decomposition of a UCBlock with its balance rows: the
    Lagrangian subproblem of the network then sees capacities of 1e9 against
    flows of 1e4, and the LP solver stops on numerical difficulties.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network.
    factor : float, default 10.0
        How many times the peak of the total load the capacity is.
    fallback : float, default 1e9
        The capacity when the network has no load.

    Returns
    -------
    float
        The capacity.
    """
    peak = 0.0
    p_set = n.loads_t.get("p_set")
    if p_set is not None and not p_set.empty:
        peak = float(p_set.abs().sum(axis=1).max())
    if "p_set" in n.loads.columns:
        static = n.loads.index.difference(
            p_set.columns if p_set is not None else [])
        peak += float(n.loads.loc[static, "p_set"].abs().fillna(0.0).sum())
    return factor * peak if peak > 0.0 else fallback


def free_capacity(df, nom, fixed_capacity, dynamic_min_pu=None):
    """
    The capacity at which an extendable asset with zero capital cost is fixed.

    The capacity costs nothing, hence the optimum takes as much of it as it
    may: the maximum ``<nom>_max`` when it is finite, and ``fixed_capacity``
    when it is not, which stands for a capacity with no bound, any value
    larger than what is used giving the same optimum.

    This holds only when more capacity forces nothing: with a positive
    minimum output or flow (``p_min_pu`` above 0, static or in time) more
    capacity forces more of it, the best capacity depends on the rest of the
    network, and fixing it at its maximum, or at ``fixed_capacity``, would
    force that much output. Such an asset needs a design Variable with no
    cost, which a UnitBlock does not have (it has one only when its
    investment cost is not zero), hence it is refused.

    Parameters
    ----------
    df : pandas.DataFrame
        The static data of the assets.
    nom : str
        The nominal attribute, ``p_nom`` or ``s_nom``.
    fixed_capacity : float
        The capacity of an asset with no finite maximum.
    dynamic_min_pu : pandas.DataFrame, optional
        The time series of the minimum output or flow per unit of capacity,
        one column per asset, e.g., ``n.generators_t.p_min_pu``.

    Returns
    -------
    pandas.Series
        The capacity of each asset.

    Raises
    ------
    ValueError
        If an asset has a positive minimum output or flow.
    """
    most = (df[f"{nom}_max"].astype(float) if f"{nom}_max" in df.columns
            else pd.Series(np.inf, index=df.index))
    least = (df[f"{nom}_min"].astype(float) if f"{nom}_min" in df.columns
             else pd.Series(0.0, index=df.index))
    min_pu = nom.replace("_nom", "_min_pu")
    forced = (df[min_pu].astype(float) > 0 if min_pu in df.columns
              else pd.Series(False, index=df.index))
    if dynamic_min_pu is not None and not dynamic_min_pu.empty:
        cols = df.index.intersection(dynamic_min_pu.columns)
        forced.loc[cols] |= (dynamic_min_pu[cols] > 0).any(axis=0)
    if forced.any():
        raise ValueError(
            "free_capacity: the extendable assets "
            f"{sorted(df.index[forced])} have zero capital_cost and a "
            f"positive {min_pu}, which forces their output to grow with "
            "their capacity: their best capacity is not known in advance, "
            "and it cannot be a design Variable with no cost; give them a "
            f"capital_cost, or a fixed {nom}")
    return most.where(np.isfinite(most), fixed_capacity).clip(lower=least)


def preprocess_zero_capital_cost_extendable_generators(
    n,
    fixed_capacity: float = 1e8,
    update_bounds: bool = True,
    logger=print,
    return_fixed_count: bool = False,
):
    """
    Preprocess extendable generators with zero capital cost.

    Generators matching:
    - p_nom_extendable == True
    - capital_cost == 0

    are converted to non-extendable generators, at the capacity that
    free_capacity() gives: p_nom_max when finite, fixed_capacity otherwise.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network to preprocess.
    fixed_capacity : float, default 1e8
        Capacity assigned to matching generators with no finite p_nom_max.
    update_bounds : bool, default True
        If True, also set p_nom_min and p_nom_max to the capacity when
        present.
    logger : callable, default print
        Logging function.
    return_fixed_count : bool, default False
        If True, also return the number of generators converted to fixed.

    Returns
    -------
    pypsa.Network
        The modified network (same object, modified in place).
    tuple[pypsa.Network, int]
        Returned only when return_fixed_count is True.
    """
    if n.generators.empty:
        return (n, 0) if return_fixed_count else n

    required_cols = {"p_nom_extendable", "capital_cost", "p_nom"}
    missing_cols = required_cols - set(n.generators.columns)
    if missing_cols:
        logger(
            "Skipping generator preprocessing: missing columns "
            f"{sorted(missing_cols)}."
        )
        return (n, 0) if return_fixed_count else n

    mask = (
        n.generators["p_nom_extendable"].fillna(False).astype(bool)
        & n.generators["capital_cost"].fillna(np.nan).eq(0)
    )

    matched = n.generators.index[mask]
    fixed_count = len(matched)

    if fixed_count == 0:
        return (n, 0) if return_fixed_count else n

    # a capacity that costs nothing is best at its largest: at p_nom_max when
    # this is finite, and at fixed_capacity otherwise
    capacity = free_capacity(n.generators.loc[matched], "p_nom",
                             fixed_capacity, n.generators_t.p_min_pu)
    n.generators.loc[matched, "p_nom_extendable"] = False
    n.generators.loc[matched, "p_nom"] = capacity

    if update_bounds:
        if "p_nom_min" in n.generators.columns:
            n.generators.loc[matched, "p_nom_min"] = capacity
        if "p_nom_max" in n.generators.columns:
            n.generators.loc[matched, "p_nom_max"] = capacity

    # logger(
    #     f"Preprocessed {len(matched)} extendable generators with zero capital_cost: "
    #     f"set p_nom={fixed_capacity} and p_nom_extendable=False."
    # )

    return (n, fixed_count) if return_fixed_count else n

def preprocess_zero_capital_cost_extendable_lines_links(
    n,
    fixed_capacity: float = 1e9,
    update_bounds: bool = True,
    logger=print,
    return_fixed_count: bool = False,
    exclude=(),
):
    """
    Preprocess extendable lines and links with zero capital cost.

    Passive branches (lines, nominal attribute ``s_nom``) and controllable
    branches (links, nominal attribute ``p_nom``) matching:
    - ``<nom>_extendable == True``
    - ``capital_cost == 0``

    are converted to non-extendable branches, the same treatment applied to
    zero-capital-cost generators: a capacity that costs nothing is best at its
    largest, so the branch is fixed at ``<nom>_max`` when this is finite, and
    at a large fixed capacity when it is not [see free_capacity()]. A branch
    that can be expanded at no cost and with no finite bound is otherwise
    unbounded: it maps to a design variable with zero cost and infinite upper
    bound, which is ill-posed (nothing keeps its capacity finite).

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network to preprocess.
    fixed_capacity : float, default 1e9
        Capacity assigned to matching lines/links with no finite
        ``<nom>_max``.
    update_bounds : bool, default True
        If True, also set ``<nom>_min`` and ``<nom>_max`` to the capacity
        when present.
    logger : callable, default print
        Logging function.
    return_fixed_count : bool, default False
        If True, also return the number of branches converted to fixed.
    exclude : iterable of str, default ()
        Names of lines/links left untouched, e.g., the charge/discharge links
        that ``build_store_and_merged_links`` merges into one link, which
        carries the capital cost of both.

    Returns
    -------
    pypsa.Network
        The modified network (same object, modified in place).
    tuple[pypsa.Network, int]
        Returned only when return_fixed_count is True.
    """
    fixed_count = 0
    exclude = set(exclude)

    for comp, nom in (("lines", "s_nom"), ("links", "p_nom")):
        df = getattr(n, comp)
        if df.empty:
            continue

        ext, cap = f"{nom}_extendable", "capital_cost"
        required_cols = {ext, cap, nom}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            logger(
                f"Skipping {comp} preprocessing: missing columns "
                f"{sorted(missing_cols)}."
            )
            continue

        mask = (
            df[ext].fillna(False).astype(bool)
            & df[cap].fillna(np.nan).eq(0)
            & ~df.index.isin(exclude)
        )

        matched = df.index[mask]
        if len(matched) == 0:
            continue
        fixed_count += len(matched)

        dynamic = (n.links_t.p_min_pu if comp == "links" else None)
        capacity = free_capacity(df.loc[matched], nom, fixed_capacity,
                                 dynamic)
        df.loc[matched, ext] = False
        df.loc[matched, nom] = capacity

        if update_bounds:
            if f"{nom}_min" in df.columns:
                df.loc[matched, f"{nom}_min"] = capacity
            if f"{nom}_max" in df.columns:
                df.loc[matched, f"{nom}_max"] = capacity

    return (n, fixed_count) if return_fixed_count else n

def preprocess_dynamic_link_parameters_to_static_means(
    n,
    fields=("efficiency", "p_min_pu", "p_max_pu"),
    drop_dynamic=False,
    logger=None,
):
    """
    Collapse selected dynamic link parameters from n.links_t into static mean
    values in n.links.

    Optionally remove the corresponding dynamic time series afterwards, so that
    PyPSA will use the static values consistently.

    Parameters
    ----------
    n : pypsa.Network
        Input PyPSA network.
    fields : tuple[str], optional
        Dynamic link fields to collapse.
    drop_dynamic : bool, optional
        If True, remove the corresponding columns from n.links_t[field] after
        writing the static mean into n.links.
    logger : logging.Logger or None, optional
        Logger instance.

    Returns
    -------
    n : pypsa.Network
        Modified network.
    """

    if n.links.empty:
        if logger is not None:
            logger.info("No links found: skipping dynamic-to-static link preprocessing.")
        return n

    links_t = getattr(n, "links_t", None)
    if links_t is None:
        if logger is not None:
            logger.info("No links_t attribute found: skipping dynamic-to-static link preprocessing.")
        return n

    for field in fields:
        dynamic_df = getattr(links_t, field, None)

        if dynamic_df is None:
            if logger is not None:
                logger.info(f"links_t.{field} not found: skipping.")
            continue

        if dynamic_df.empty:
            if logger is not None:
                logger.info(f"links_t.{field} is empty: skipping.")
            continue

        valid_cols = dynamic_df.columns.intersection(n.links.index)
        if len(valid_cols) == 0:
            if logger is not None:
                logger.info(f"links_t.{field} has no columns matching n.links.index: skipping.")
            continue

        mean_values = dynamic_df[valid_cols].mean(axis=0, skipna=True).dropna()

        if mean_values.empty:
            if logger is not None:
                logger.info(
                    f"links_t.{field} contains only NaN values for matching links: skipping."
                )
            continue

        if field not in n.links.columns:
            n.links[field] = np.nan

        n.links.loc[mean_values.index, field] = mean_values

        if logger is not None:
            logger.info(
                f"Collapsed dynamic link field '{field}' to static means "
                f"for {len(mean_values)} links."
            )

        if drop_dynamic:
            remaining_cols = dynamic_df.columns.difference(mean_values.index)
            setattr(n.links_t, field, dynamic_df.loc[:, remaining_cols])

            if logger is not None:
                logger.info(
                    f"Removed dynamic series for field '{field}' "
                    f"for {len(mean_values)} links."
                )

    return n


def build_store_and_merged_links(n, merge_links=False, logger=None, merge_selector=None):
    """
    Build enriched stores_df (adds efficiency_store/efficiency_dispatch)
    and links_merged_df (replaces per-store charge/discharge link pair with
    a single merged link with eta=1 and summed capital_cost).

    Parameters
    ----------
    n : pypsa.Network
    merge_links : bool | str | list[str]
        - False -> no merge
        - True  -> merge only safe presets: tes, battery, h2
        - str/list[str] -> subset of presets and/or custom tags.
          If custom tags are provided (not in {tes,battery,h2}), merge_selector is REQUIRED.
    logger : logging.Logger | callable | None
        If None, uses standard logging. If callable (e.g., print), it will be called with the message.
        If it has .warning, that method is used.
    merge_selector : callable | None
        Power-user hook:
            merge_selector(n, store_name, srow, charge_row, discharge_row) -> bool
        If provided, it can authorize merging additional (custom) pairs beyond presets.

    Returns
    -------
    stores_df : pd.DataFrame
    links_merged_df : pd.DataFrame
    merge_dim : int
        extendable_links_initial - extendable_links_final
    """
    import logging
    import numpy as np
    import pandas as pd

    def _warn(msg: str):
        """Emit warnings robustly for logger=None / logging.Logger / print-like callables."""
        if logger is None:
            logging.getLogger(__name__).warning(msg)
        elif hasattr(logger, "warning"):
            logger.warning(msg)
        else:
            logger(msg)

    def _count_extendable(df):
        """Count number of links with p_nom_extendable == True."""
        if df.empty or "p_nom_extendable" not in df.columns:
            return 0
        return int(df["p_nom_extendable"].fillna(False).astype(bool).sum())

    def _normalize_merge_spec(x):
        """
        Return (preset_part, custom_part).
        Presets are: tes, battery, h2.
        """
        presets = {"tes", "battery", "h2"}

        if isinstance(x, bool):
            return (set(presets) if x else set()), set()

        if isinstance(x, str):
            x = [x]

        requested = {str(s).strip().lower() for s in x if str(s).strip()}
        aliases = {"hydrogen": "h2", "h₂": "h2"}
        requested = {aliases.get(s, s) for s in requested}

        preset_part = requested & presets
        custom_part = requested - presets
        return preset_part, custom_part

    def _to_float(v, default: float = 0.0) -> float:
        """Safe float conversion with NaN handling."""
        try:
            if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
                return float(default)
            return float(v)
        except Exception:
            return float(default)

    stores_df = n.stores.copy()
    links_merged_df = n.links.copy()

    # Add the two new columns with safe defaults
    for col in ["efficiency_store", "efficiency_dispatch"]:
        if col not in stores_df.columns:
            stores_df[col] = 1.0

    # Count extendable links before any merging
    extendable_initial = _count_extendable(links_merged_df)

    # If merging is disabled or network is trivial, exit early
    if not merge_links or links_merged_df.empty or stores_df.empty:
        return stores_df, links_merged_df, 0

    preset_part, custom_part = _normalize_merge_spec(merge_links)

    if custom_part and merge_selector is None:
        raise ValueError(
            "merge_links contains custom entries "
            f"{sorted(custom_part)} but merge_selector is None. "
            "Provide merge_selector(n, store_name, srow, charge_row, discharge_row) -> bool "
            "or restrict merge_links to presets: tes, battery, h2."
        )

    # ------------------------------------------------------------------
    # Detect technologies for which merge is allowed (TES, batteries, H2)
    # ------------------------------------------------------------------

    # TES: detect heat buses similar to PyPSA-Eur extra functionalities
    tes_bus_mask = n.buses.index.to_series().str.contains(
        r"urban central heat|urban decentral heat|rural heat",
        case=False,
        na=False,
    )
    tes_buses = set(n.buses.index[tes_bus_mask])

    # Batteries: detect charger/discharger extendable links as in PyPSA-Eur
    link_index_series = n.links.index.to_series()
    charger_bool = link_index_series.str.contains("battery charger", case=False, na=False)
    discharger_bool = link_index_series.str.contains("battery discharger", case=False, na=False)

    battery_chargers_ext = set(
        n.links.loc[charger_bool & n.links["p_nom_extendable"].fillna(False)].index
    )
    battery_dischargers_ext = set(
        n.links.loc[discharger_bool & n.links["p_nom_extendable"].fillna(False)].index
    )

    # Hydrogen reversed: detect forward/backward pairs as in extra functionalities
    h2_backwards = set()
    h2_forwards = set()
    if "reversed" in n.links.columns:
        carriers_rev = (
            n.links.loc[n.links["reversed"].fillna(False), "carrier"]
            .dropna()
            .unique()
        )
        if len(carriers_rev) > 0:
            mask_back = (
                n.links["carrier"].isin(carriers_rev)
                & n.links["p_nom_extendable"].fillna(False)
                & n.links["reversed"].fillna(False)
            )
            h2_backwards = set(n.links.index[mask_back])
            # forward link names obtained by removing "-reversed"
            h2_forwards = set(idx.replace("-reversed", "") for idx in h2_backwards)

    # We will collect rows to drop and rows to append
    rows_to_drop = []
    rows_to_append = []

    # Tolerance for p_nom equality check
    PNOM_TOL = 1e-6

    # Loop over stores and merge only if they belong to allowed logic
    for store_name, srow in stores_df.iterrows():
        bus_store = srow.get("bus", None)
        if bus_store is None:
            continue

        # Candidates: links connected to store bus
        cand = links_merged_df[
            (links_merged_df["bus0"] == bus_store) | (links_merged_df["bus1"] == bus_store)
        ]
        if cand.empty:
            continue

        # Charge: elec -> store (bus1 == store_bus); Discharge: store -> elec (bus0 == store_bus)
        charge_rows = cand[cand["bus1"] == bus_store]
        discharge_rows = cand[cand["bus0"] == bus_store]
        if charge_rows.empty or discharge_rows.empty:
            continue

        # Pairing strategy: pick a charge row and match a discharge row that returns to the same elec bus
        charge_row = None
        discharge_row = None
        bus_elec = None

        for _, ch in charge_rows.iterrows():
            be = ch.get("bus0", None)
            if be is None:
                continue
            dis_cand = discharge_rows[discharge_rows["bus1"] == be]
            if not dis_cand.empty:
                charge_row = ch
                discharge_row = dis_cand.iloc[0]
                bus_elec = be
                break

        if charge_row is None or discharge_row is None or bus_elec is None:
            continue

        idx_ch = charge_row.name
        idx_dis = discharge_row.name

        # --------------------------------------------------------------
        # Preset eligibility checks
        # --------------------------------------------------------------

        # TES: store bus is one of the heat buses
        is_tes = bus_store in tes_buses

        # Battery: names follow "battery charger/discharger" pattern AND extendable
        is_battery_pair = (
            (idx_ch in battery_chargers_ext and idx_dis in battery_dischargers_ext)
            or (idx_dis in battery_chargers_ext and idx_ch in battery_dischargers_ext)
        )

        # Hydrogen "inverse": forward/backward pair identified by reversed flag
        is_h2_inv_pair = (
            (idx_ch in h2_backwards and idx_dis in h2_forwards)
            or (idx_dis in h2_backwards and idx_ch in h2_forwards)
        )

        allowed_preset = (
            ("tes" in preset_part and is_tes)
            or ("battery" in preset_part and is_battery_pair)
            or ("h2" in preset_part and is_h2_inv_pair)
        )

        allowed_custom = False
        if merge_selector is not None:
            try:
                allowed_custom = bool(merge_selector(n, store_name, srow, charge_row, discharge_row))
            except Exception as e:
                _warn(f"[merge] merge_selector failed for store '{store_name}': {e}. Skipping.")
                allowed_custom = False

        if not (allowed_preset or allowed_custom):
            continue

        # --------------------------------------------------------------
        # Do the actual merge
        # --------------------------------------------------------------

        eta_ch = _to_float(charge_row.get("efficiency", 1.0), 1.0)
        eta_dis = _to_float(discharge_row.get("efficiency", 1.0), 1.0)

        p_nom_ch = _to_float(charge_row.get("p_nom", 0.0), 0.0)
        p_nom_dis = _to_float(discharge_row.get("p_nom", 0.0), 0.0)

        capex_ch = _to_float(charge_row.get("capital_cost", 0.0), 0.0)
        capex_dis = _to_float(discharge_row.get("capital_cost", 0.0), 0.0)

        ext_ch = bool(charge_row.get("p_nom_extendable", False))
        ext_dis = bool(discharge_row.get("p_nom_extendable", False))

        if ext_ch != ext_dis:
            _warn(
                f"[merge] extendability mismatch for store '{store_name}' "
                f"(charge={ext_ch}, discharge={ext_dis}). Using logical AND."
            )
        pnom_extendable = bool(ext_ch and ext_dis)

        if abs(p_nom_ch - p_nom_dis) > PNOM_TOL:
            _warn(
                f"[merge] p_nom mismatch for store '{store_name}' "
                f"(ch={p_nom_ch}, dis={p_nom_dis}). Using min()."
            )
        p_nom_merged = float(min(p_nom_ch, p_nom_dis))

        capex_merged = float(capex_ch + capex_dis)

        # Update store efficiencies
        stores_df.at[store_name, "efficiency_store"] = float(eta_ch)
        stores_df.at[store_name, "efficiency_dispatch"] = float(eta_dis)

        # Clone one of the originals to inherit optional columns, then override
        new_row = charge_row.copy()
        merged_name = f"{idx_ch or 'NA'}__{idx_dis or 'NA'}"

        new_row.name = merged_name
        new_row["bus0"] = bus_elec
        new_row["bus1"] = bus_store
        new_row["efficiency"] = 1.0
        new_row["marginal_cost"] = 0.0
        new_row["capital_cost"] = capex_merged
        new_row["p_nom"] = p_nom_merged
        new_row["p_nom_extendable"] = pnom_extendable
        new_row["p_min_pu"] = -float(eta_dis)  # discharge limit in merged convention

        # If there are p_nom_min/max columns, keep them consistent (safe defaults)
        for col in ["p_nom_min", "p_nom_max"]:
            if col in new_row.index and pd.isna(new_row[col]):
                new_row[col] = 0.0 if col.endswith("_min") else np.inf

        # Mark rows to drop (original charge/discharge)
        rows_to_drop.extend([idx_ch, idx_dis])
        rows_to_append.append(new_row)

    # Apply drops/appends
    if rows_to_drop:
        links_merged_df = links_merged_df.drop(
            index=[r for r in rows_to_drop if r in links_merged_df.index]
        )
    if rows_to_append:
        links_merged_df = pd.concat([links_merged_df, pd.DataFrame(rows_to_append)], axis=0)

    # Count extendable links after merging
    extendable_final = _count_extendable(links_merged_df)
    merge_dim = extendable_initial - extendable_final

    return stores_df, links_merged_df, merge_dim



def explode_multilinks_into_branches(
    links_merged_df: pd.DataFrame,
    hyper_id,
    logger=print,
    return_efficiencies: bool = True,
    n=None,
):
    """
    Split multi-output links into separate branches, keeping track of efficiencies.

    If n.links_t.efficiency is provided, efficiencies_dict maps each physical
    link to a list of dense arrays with shape (NumberInstants,).

    Otherwise, efficiencies_dict maps each physical link to scalar efficiencies.
    """
    if links_merged_df.empty:
        if return_efficiencies:
            return links_merged_df.copy(), {}, 0, 0
        return links_merged_df.copy(), 0, 0

    df = links_merged_df.copy()
    efficiencies_dict = {}

    has_dense_efficiency = (
        n is not None
        and getattr(n.links_t, "efficiency", None) is not None
        and not n.links_t.efficiency.empty
        and n.links_t.efficiency.notna().to_numpy().any()
    )

    if has_dense_efficiency:
        efficiency_dense = get_param_as_dense(
            n,
            "Link",
            "efficiency",
            weights=False,
        )
    else:
        efficiency_dense = None

    bus_extra_cols = []
    k = 2
    while f"bus{k}" in df.columns:
        bus_extra_cols.append(f"bus{k}")
        k += 1

    max_eff_count = 1 + len(bus_extra_cols)

    def _non_empty(val) -> bool:
        """Return True if value is not NaN and not an empty string."""
        return pd.notna(val) and str(val).strip() != ""

    def _zero_efficiency():
        """Return a zero efficiency with the correct scalar/dense shape."""
        if has_dense_efficiency:
            return np.zeros(len(n.snapshots), dtype=float)
        return 0.0

    def _scalar_or_dense(value):
        """Return scalar value or a dense constant array."""
        value = float(value)

        if has_dense_efficiency:
            return np.full(len(n.snapshots), value, dtype=float)

        return value

    def _get_valid_efficiency(row, link_name, bus_col: str, eff_col: str):
        """
        Return efficiency only if the corresponding bus exists.

        Primary efficiency can be time-dependent through n.links_t.efficiency.
        Secondary efficiencies remain static and are expanded to dense constants
        if primary efficiency is time-dependent.
        """
        
        # TODO with merge_links it does not work because it starts from the original links
        # It should work on links after merging
        
        if not _non_empty(row.get(bus_col, np.nan)):
            return _zero_efficiency()

        if has_dense_efficiency and eff_col == "efficiency":
            return efficiency_dense[link_name].to_numpy(dtype=float)

        val = row.get(eff_col, np.nan)

        if not _non_empty(val):
            return _zero_efficiency()

        try:
            return _scalar_or_dense(val)
        except Exception:
            return _zero_efficiency()

    new_rows = []

    for link_name, row in df.iterrows():
        eff_list = []

        eff_list.append(
            _get_valid_efficiency(row, link_name, "bus1", "efficiency")
        )

        for idx, bcol in enumerate(bus_extra_cols, start=2):
            ecol = f"efficiency{idx}"
            eff_list.append(
                _get_valid_efficiency(row, link_name, bcol, ecol)
            )

        if len(eff_list) < max_eff_count:
            eff_list += [
                _zero_efficiency()
                for _ in range(max_eff_count - len(eff_list))
            ]

        efficiencies_dict[link_name] = eff_list

        extra_outputs = []
        for idx, bcol in enumerate(bus_extra_cols, start=2):
            if _non_empty(row.get(bcol, np.nan)):
                ecol = f"efficiency{idx}"
                eff_val = _get_valid_efficiency(row, link_name, bcol, ecol)
                extra_outputs.append((bcol, ecol, eff_val))

        is_multilink = len(extra_outputs) > 0

        if not is_multilink:
            out_row = row.copy()
            out_row["hyper"] = hyper_id
            out_row["is_primary_branch"] = True
            out_row["efficiency"] = _get_valid_efficiency(
                row,
                link_name,
                "bus1",
                "efficiency",
            )

            new_rows.append(out_row)
            hyper_id += 1
            continue

        primary_bus = row.get("bus1", np.nan)
        primary_eff = _get_valid_efficiency(
            row,
            link_name,
            "bus1",
            "efficiency",
        )

        pr = row.copy()
        pr["bus1"] = primary_bus
        pr["efficiency"] = primary_eff
        pr.name = (
            f"{link_name}__to_{primary_bus}"
            if _non_empty(primary_bus)
            else f"{link_name}__to_bus1"
        )
        pr["hyper"] = hyper_id
        pr["is_primary_branch"] = True
        new_rows.append(pr)

        for bcol, ecol, eff_val in extra_outputs:
            child = row.copy()
            child_bus = row[bcol]

            child["bus1"] = child_bus
            child["efficiency"] = eff_val
            child.name = f"{link_name}__to_{child_bus}"
            child["hyper"] = hyper_id
            child["is_primary_branch"] = False

            new_rows.append(child)

        hyper_id += 1

    exploded = pd.DataFrame(new_rows)

    cols_to_drop = [
        c for c in exploded.columns
        if (c.startswith("bus") and c not in ("bus0", "bus1"))
        or (c.startswith("efficiency") and c != "efficiency")
    ]
    exploded = exploded.drop(columns=cols_to_drop, errors="ignore")

    number_branches = len(exploded)

    if "p_nom_extendable" in exploded.columns:
        number_branches_expandable = int(
            exploded["p_nom_extendable"].fillna(False).astype(bool).sum()
        )
    else:
        number_branches_expandable = 0

    if callable(logger):
        logger(
            f"[multilink] Exploded {len(df)} physical links into "
            f"{number_branches} branches "
            f"(+{number_branches - len(df)}). "
            f"Expandable branches: {number_branches_expandable}."
        )

    if return_efficiencies:
        return exploded, efficiencies_dict, number_branches, number_branches_expandable

    return exploded, number_branches, number_branches_expandable




# Translate into generic once the ucblock\investmentblock general use is defined  
def add_sectorcoupled_parameters(
    Lines_parameters,
    Links_parameters,
    inverse_dict=None,     
    max_eff_len: int = 1,
):
    """
    Add a HyperArcID entry to Lines_parameters and Links_parameters and
    (optionally) patch DCNetworkBlock_links_inverse by adding p2..pn.

    For p2..pn we use the rule:
        if efficiency == 1 -> zeros_like(flowvalue)
        else               -> -flowvalue * efficiency
    p1 is kept as-is if already present in inverse_dict (fallback provided otherwise).
    """

    # --- existing behavior (unchanged) -----------------------------------------
    hyper_def = lambda hyper: hyper.values  # default HyperArcID

    # For lines
    if "HyperArcID" not in Lines_parameters:
        Lines_parameters["HyperArcID"] = hyper_def

    # For links
    if "HyperArcID" not in Links_parameters:
        Links_parameters["HyperArcID"] = hyper_def

    Links_parameters.update({
        "MaxPowerFlow": lambda p_nom, p_max_pu, p_nom_extendable, is_primary_branch:
            (p_nom[is_primary_branch] * p_max_pu[is_primary_branch]).where(
                ~p_nom_extendable[is_primary_branch], p_max_pu[is_primary_branch]
            ).values,
        "MinPowerFlow": lambda p_nom, p_min_pu, p_nom_extendable, is_primary_branch:
            (p_nom[is_primary_branch] * p_min_pu[is_primary_branch]).where(
                ~p_nom_extendable[is_primary_branch], p_min_pu[is_primary_branch]
            ).values,
        "LineSusceptance": lambda p_nom, is_primary_branch:
            np.zeros_like(p_nom[is_primary_branch].values),
        "NetworkCost": lambda marginal_cost, is_primary_branch:
            (marginal_cost[is_primary_branch].values)
    })

    # --- NEW: patch inverse_dict (in place, no return) -------------------------
    if inverse_dict is None:
        return  # nothing to patch

    # Add/override p2..pn
    max_eff_len = int(max(1, max_eff_len))
    for k in range(2, max_eff_len + 1):
        inverse_dict[f"p{k}"] = lambda flowvalue, efficiency: -flowvalue * efficiency


    
# Sempre nella classe Transformation
def _signature(f):
    """The names of the arguments of f."""
    return f.__code__.co_varnames[:f.__code__.co_argcount]


def _modular_unit_power(d):
    """Make the powers of an IntermittentUnitBlock those of a module.

    Where the asset is extendable and modular its design counts modules, so
    the maximum and minimum power of the unit, which the design multiplies,
    are those of one module; elsewhere they are left as they are. The
    functions in d are wrapped only if they have the signature of the default
    ones, so that it is idempotent.
    """
    max_power = d.get("MaxPower")
    if callable(max_power) and _signature(max_power) == (
            "p_nom", "p_max_pu", "p_nom_extendable", "capital_cost",
            "p_nom_max"):
        d["MaxPower"] = (
            lambda p_nom, p_max_pu, p_nom_extendable, capital_cost, p_nom_max,
                   p_nom_mod:
                max_power(p_nom, p_max_pu, p_nom_extendable, capital_cost,
                          p_nom_max)
                * module_factor(p_nom_extendable, p_nom_mod))

    min_power = d.get("MinPower")
    if callable(min_power) and _signature(min_power) == (
            "p_nom", "p_min_pu", "p_nom_extendable"):
        d["MinPower"] = (
            lambda p_nom, p_min_pu, p_nom_extendable, p_nom_mod:
                min_power(p_nom, p_min_pu, p_nom_extendable)
                * module_factor(p_nom_extendable, p_nom_mod))


def apply_investment_module_overrides(IntermittentUnitBlock_parameters,
                                      IntermittentUnitBlock_inverse,
                                      InvestmentBlock_parameters):
    """Write the modular extendable assets in an InvestmentBlock as modules.

    The InvestmentBlock form of what apply_expansion_overrides() does in the
    UCBlock one: the design of a modular extendable IntermittentUnitBlock is
    the number of its modules, an integer Variable of the InvestmentBlock
    ("Integer"), the unit has the powers of one module, the cost is that of a
    module, the bounds count modules (p_nom_max has to be finite) and the
    capacity is read back as the design times the size of a module. The
    InvestmentBlock finds the size of the module of each asset in p_nom_mod,
    which is 0 where the asset is not a modular IntermittentUnitBlock [see
    Transformation.add_InvestmentBlock()]. The functions are wrapped only if
    they have the signature of the default ones, so that it is idempotent.
    """
    _modular_unit_power(IntermittentUnitBlock_parameters)

    def _sizes(p_nom_mod):
        size = np.asarray(p_nom_mod, dtype=float)
        return np.where(size > 0, size, 1.0)

    i = InvestmentBlock_parameters

    cost = i.get("Cost")
    if callable(cost) and _signature(cost) == ("capital_cost",):
        i["Cost"] = lambda capital_cost, p_nom_mod: (
            np.asarray(cost(capital_cost), dtype=float) * _sizes(p_nom_mod))

    lower = i.get("LowerBound")
    if callable(lower) and _signature(lower) == ("p_nom_min",):
        i["LowerBound"] = lambda p_nom_min, p_nom_mod: np.where(
            np.asarray(p_nom_mod, dtype=float) > 0,
            np.ceil(np.asarray(lower(p_nom_min), dtype=float)
                    / _sizes(p_nom_mod) - 1e-9),
            np.asarray(lower(p_nom_min), dtype=float))

    upper = i.get("UpperBound")
    if callable(upper) and _signature(upper) == ("p_nom_max",):
        def _upper(p_nom_max, p_nom_mod):
            most = np.asarray(upper(p_nom_max), dtype=float)
            modular = np.asarray(p_nom_mod, dtype=float) > 0
            if np.any(modular & ~np.isfinite(most)):
                raise ValueError("a modular extendable asset needs a finite "
                                 "p_nom_max, the number of its modules being "
                                 "bounded by it")
            return np.where(modular,
                            np.floor(most / _sizes(p_nom_mod) + 1e-9), most)
        i["UpperBound"] = _upper

    if "Integer" not in i:
        i["Integer"] = lambda p_nom_mod: (
            np.asarray(p_nom_mod, dtype=float) > 0).astype(int)

    inverse = IntermittentUnitBlock_inverse.get("p_nom")
    if callable(inverse) and _signature(inverse) == ("designvariable",):
        IntermittentUnitBlock_inverse["p_nom"] = (
            lambda designvariable, p_nom_mod:
                inverse(designvariable) * module_size(p_nom_mod))


def apply_expansion_overrides(IntermittentUnitBlock_parameters=None, BatteryUnitBlock_store_parameters=None, IntermittentUnitBlock_inverse=None, BatteryUnitBlock_inverse=None, InvestmentBlock=None, BatteryUnitBlock_parameters=None, BatteryUnitBlock_StorageUnit_inverse=None):
    """
    Inject missing keys for UC expansion to be solved inside UCBlock instead of a separate InvestmentBlock.
    Keys are only added if missing, so it remains idempotent.
    """

    # --- IntermittentUnitBlock ---
    d = IntermittentUnitBlock_parameters

    # "InvestmentCost"
    if "InvestmentCost" not in d:
        # Pass-through of capital_cost (assumed already scalar or 1-length)
        # the cost of a module when the asset is modular, the design then
        # counting modules
        d["InvestmentCost"] = lambda capital_cost, p_nom_extendable, p_nom_mod: capital_cost * module_size(p_nom_mod) if bool(first_scalar(p_nom_extendable)) else 0.0

    # a modular asset has a design that counts modules
    _modular_unit_power(d)

    # "MaxCapacityDesign"
    if "MaxCapacityDesign" not in d:
        # An uncapped p_nom_max stays infinite: a finite sentinel is a bound the
        # solver has to carry on a column that appears in every time step, which
        # keeps that column in the model and costs the barrier a denser
        # factorization, while the design is already kept finite by its cost
        # (the zero-cost extendable assets are made non-extendable upstream, see
        # preprocess_zero_capital_cost_extendable_generators)
        # a modular asset has an integer design, the number of modules, which
        # the unit reads off a negative bound: at most -MaxCapacityDesign
        # modules
        def _max_cap_design(p_nom, p_nom_extendable, p_nom_max, p_nom_mod):
            if not bool(first_scalar(p_nom_extendable)):
                return first_scalar(p_nom)
            if is_modular(p_nom_mod):
                most = first_scalar(p_nom_max)
                if not np.isfinite(most):
                    raise ValueError("a modular extendable asset needs a "
                                     "finite p_nom_max, the number of its "
                                     "modules being bounded by it")
                return -float(np.floor(most / module_size(p_nom_mod) + 1e-9))
            return first_scalar(p_nom_max)
        d["MaxCapacityDesign"] = _max_cap_design
        
    # "MinCapacityDesign
    if "MinCapacityDesign" not in d:
        def _min_cap_design(p_nom, p_nom_extendable, p_nom_min, p_nom_mod):
            if not bool(first_scalar(p_nom_extendable)):
                return first_scalar(p_nom)
            if is_modular(p_nom_mod):
                return float(np.ceil(first_scalar(p_nom_min)
                                     / module_size(p_nom_mod) - 1e-9))
            return first_scalar(p_nom_min)
        d["MinCapacityDesign"] = _min_cap_design

    # --- BatteryUnitBlock_store ---
    b = BatteryUnitBlock_store_parameters

    # "BatteryInvestmentCost"
    if "BatteryInvestmentCost" not in b:
        b["BatteryInvestmentCost"] = lambda capital_cost, e_nom_extendable: capital_cost if bool(first_scalar(e_nom_extendable)) else 0.0

    # "ConverterInvestmentCost": a Store of PyPSA has no converter, whose
    # power is that of the Links around it, hence no converter design either
    if "ConverterInvestmentCost" not in b:
        b["ConverterInvestmentCost"] = 0.0

    # "BatteryMaxCapacityDesign"
    if "BatteryMaxCapacityDesign" not in b:
        # an uncapped e_nom_max stays infinite, see _max_cap_design above
        def _battery_max_cap_design(e_nom, e_nom_extendable, e_nom_max):
            return (first_scalar(e_nom_max)
                    if bool(first_scalar(e_nom_extendable))
                    else first_scalar(e_nom))
        b["BatteryMaxCapacityDesign"] = _battery_max_cap_design
        
    # "BatteryMinCapacityDesign"
    if "BatteryMinCapacityDesign" not in b:
        def _battery_min_cap_design(e_nom, e_nom_extendable, e_nom_min):
            e_nom_min_safe = e_nom_min
            return (first_scalar(e_nom_min_safe)
                    if bool(first_scalar(e_nom_extendable))
                    else first_scalar(e_nom))
        b["BatteryMinCapacityDesign"] = _battery_min_cap_design

    # "ConverterMaxCapacityDesign"
    if "ConverterMaxCapacityDesign" not in b:
        # an uncapped e_nom_max stays infinite, see _max_cap_design above
        def _conv_max_cap_design(e_nom, e_nom_extendable, e_nom_max):
            # Your rule of thumb: 10x battery energy cap when extendable, else e_nom
            return (10.0 * first_scalar(e_nom_max)
                    if bool(first_scalar(e_nom_extendable))
                    else first_scalar(e_nom))
        b["ConverterMaxCapacityDesign"] = _conv_max_cap_design
        
    
    # "ConverterMinCapacityDesign"
    if "ConverterMinCapacityDesign" not in b:
        def _conv_min_cap_design(e_nom, e_nom_extendable, e_nom_min):
            e_nom_min_safe = e_nom_min.replace(np.inf, 1e9)
            # Your rule of thumb: 10x battery energy cap when extendable, else e_nom
            return (10.0 * first_scalar(e_nom_min_safe)
                    if bool(first_scalar(e_nom_extendable))
                    else first_scalar(e_nom))
        b["ConverterMinCapacityDesign"] = _conv_min_cap_design

    
    # --- BatteryUnitBlock of a StorageUnit ---
    # p_nom sizes power and energy together, and so does x_battery, which
    # multiplies the data per MW
    su = BatteryUnitBlock_parameters
    if su is not None:
        if "BatteryInvestmentCost" not in su:
            su["BatteryInvestmentCost"] = lambda capital_cost, p_nom_extendable: first_scalar(capital_cost) if bool(first_scalar(p_nom_extendable)) else 0.0

        if "BatteryMaxCapacityDesign" not in su:
            # an uncapped p_nom_max stays infinite, see _max_cap_design above
            su["BatteryMaxCapacityDesign"] = lambda p_nom, p_nom_extendable, p_nom_max: first_scalar(p_nom_max) if bool(first_scalar(p_nom_extendable)) else first_scalar(p_nom)

        if "BatteryMinCapacityDesign" not in su:
            su["BatteryMinCapacityDesign"] = lambda p_nom, p_nom_extendable, p_nom_min: first_scalar(p_nom_min) if bool(first_scalar(p_nom_extendable)) else first_scalar(p_nom)

    # --- IntermittentUnitBlock_inverse ---
    IntermittentUnitBlock_inverse["p_nom"] = (
        lambda intermittentdesign, p_nom_mod:
            intermittentdesign * module_size(p_nom_mod)
    )

    # --- BatteryUnitBlock_StorageUnit_inverse ---
    if BatteryUnitBlock_StorageUnit_inverse is not None:
        BatteryUnitBlock_StorageUnit_inverse["p_nom"] = (
            lambda batterydesign: batterydesign
        )

    # --- BatteryUnitBlock_inverse ---
    BatteryUnitBlock_inverse["e_nom"] = (
        lambda batterydesign: batterydesign
    )
    
    
    # --- InvestmentBlockParameters ---
    # left alone when no template is given, which is what states that the
    # InvestmentBlock keeps naming assets rather than design lines
    i = InvestmentBlock

    if i is not None:
        # DesignLines
        i['InvestmentCost'] = i.pop('Cost')
        i['MinCapacityDesign'] = i.pop('LowerBound')
        i['MaxCapacityDesign'] = i.pop('UpperBound')
        i.pop('InstalledQuantity')    


def build_dc_index(n, links_merged_df_before_split, links_df_after_split):
    """
    Build a unified DC index registry capturing both physical and branch views.
    Returns a dict with:
      - physical: {'names': [...], 'types': [...]}           # NumberLines order
      - branch:   {'names': [...], 'types': [...]}            # NumberBranches order (links-only here)
      - map_df:   DataFrame with per-branch mapping:
          columns = ['kind','name','hyper','is_primary_branch','phys_name','phys_kind']
        where:
          - 'name' is branch name (for non-multilink, equals physical name)
          - 'phys_name' is the physical object name
          - 'kind' is 'line' or 'link' (branch-level)
          - 'phys_kind' is 'line' or 'link' (physical)
    """
    # --- physical view (NumberLines): lines + links (pre-split) ---
    phys_line_names = list(n.lines.index)
    phys_line_types = ['line'] * len(phys_line_names)

    phys_link_names = list(links_merged_df_before_split.index)
    phys_link_types = ['link'] * len(phys_link_names)

    phys_names = phys_line_names + phys_link_names
    phys_types = phys_line_types + phys_link_types

    # --- branch view (NumberBranches): after split (only links contribute >1) ---
    # Lines are not split, so their "branch view" is trivial and not needed for links_df_after_split
    # We keep only link branches here and rely on hyper offset based on len(lines).
    branch_names = list(links_df_after_split.index)
    branch_types = ['link'] * len(branch_names)

    # --- mapping per-branch -> physical ---
    # hyper of lines: 0..len(lines)-1
    # hyper of links: start from len(lines)
    # links_df_after_split must contain ['hyper','is_primary_branch']
    if not {'hyper','is_primary_branch'}.issubset(links_df_after_split.columns):
        raise ValueError("links_df_after_split must have 'hyper' and 'is_primary_branch' columns.")

    # Build DataFrame for link branches
    map_link = pd.DataFrame({
        'kind': ['link'] * len(branch_names),
        'name': branch_names,
        'hyper': links_df_after_split['hyper'].astype(int).values,
        'is_primary_branch': links_df_after_split['is_primary_branch'].astype(bool).values,
    }, index=branch_names)

    # Resolve phys_name from hyper
    # lines occupy the first block of hypers
    n_lines = len(phys_line_names)
    def _phys_from_hyper(h):
        if h < n_lines:
            return phys_line_names[h], 'line'
        else:
            return phys_link_names[h - n_lines], 'link'

    phys_resolved = map_link['hyper'].map(lambda h: _phys_from_hyper(int(h)))
    map_link['phys_name'] = [p[0] for p in phys_resolved]
    map_link['phys_kind'] = [p[1] for p in phys_resolved]

    # Return registry
    return {
        'physical': {'names': phys_names, 'types': phys_types},
        'branch':   {'names': branch_names, 'types': branch_types},
        'map_df':   map_link,
    }


# ------------------------------------------

def process_dcnetworkblock(
    components_df,
    components_name,
    investment_meta,
    unitblock_index,
    lines_index,
    df_investment,
    nominal_attrs,
):
    """
    Updates investment_meta for lines or links after adding the unit block.

    Notes
    -----
    - Indices (unitblock_index, lines_index) are always advanced for each row in components_df.
    - Investment metadata is registered only for extendable components.
    - For Links, extendable components are additionally collapsed to one per physical asset
      when exploded branches are detected (handled by filter_extendable_components).
    """
    # Get only extendable components (and for Links also collapse exploded branches)
    extendable_df = filter_extendable_components(components_df, components_name, nominal_attrs)

    # Fast membership test on index
    extendable_idx = set(extendable_df.index)
    dc_unitblock_base = unitblock_index - lines_index

    # Loop over ALL components, advancing indices always
    for idx in components_df.index:
        if idx in extendable_idx:
            investment_meta["Blocks"].append(f"DCNetworkBlock_{dc_unitblock_base + lines_index}")
            investment_meta["index_extendable"].append(lines_index)
            investment_meta["design_lines"].append(lines_index)
        
        if components_name == 'Line' or components_df.loc[idx, 'is_primary_branch']:
            lines_index +=1
        unitblock_index += 1

    # asset_type: one entry per investment row (unchanged logic)
    investment_meta["asset_type"].extend([1] * len(df_investment))

    return unitblock_index, lines_index



def parse_unitblock_parameters(
    attr_name,
    unitblock_parameters,
    smspp_parameters,
    dimensions,
    conversion_dict,
    components_df,
    components_t,
    n,
    components_type,
    component,
    dense_cache=None
):

    """
    Parse the parameters for a unit block.

    Parameters
    ----------
    attr_name : str
        The attribute name of the block (e.g. ThermalUnitBlock_parameters)
    unitblock_parameters : dict
        Dictionary of functions or values for each variable.
    smspp_parameters : dict
        Excel-read parameters describing sizes and types.
    components_df : pd.DataFrame
        The static data of the component.
    components_t : pd.DataFrame
        The dynamic data (time series) of the component.
    n : pypsa.Network
        The PyPSA network object.
    components_type : str
        The component type name (e.g. "Generator").
    component : str or None
        Single component name, or None.
    dense_cache : dict or None, default None
        Dense time series already built during this conversion, keyed by
        component type, attribute and weighting [see resolve_param_value()].

    Returns
    -------
    converted_dict : dict
        A dictionary with keys as variable names and values as
        dictionaries describing 'value', 'type', and 'size'
    """
    converted_dict = {}

    for key, func in unitblock_parameters.items():
        if callable(func):
            param_names = func.__code__.co_varnames[:func.__code__.co_argcount]
            args = [
                resolve_param_value(
                    param,
                    smspp_parameters,
                    attr_name,
                    key,
                    components_df,
                    components_t,
                    n,
                    components_type,
                    component,
                    dense_cache=dense_cache
                )
                for param in param_names
            ]

            value = func(*args)
            # force consistent type
            if isinstance(value, pd.DataFrame) and component is not None:
                value = value[[component]].values
            elif isinstance(value, pd.Series):
                value = value.tolist()
                
            variable_type, variable_size = determine_size_type(
                smspp_parameters,
                dimensions,
                conversion_dict,
                attr_name,
                key,
                value
            )

            converted_dict[key] = {
                "value": value,
                "type": variable_type,
                "size": variable_size
            }
        else:
            # fixed value
            logger.debug(f"[parse_unitblock_parameters] Using fixed value for {key}")
            variable_type, variable_size = determine_size_type(
                smspp_parameters,
                dimensions,             
                conversion_dict,
                attr_name,
                key,
                func
            )

            converted_dict[key] = {
                "value": func,
                "type": variable_type,
                "size": variable_size
            }

    return converted_dict


def resolve_param_value(
    param,
    smspp_parameters,
    attr_name,
    key,
    components_df,
    components_t,
    n,
    components_type,
    component,
    dense_cache=None
):
    """
    Resolves the correct parameter value to be passed to the lambda function.

    Parameters
    ----------
    param : str
        Parameter name required by the lambda
    smspp_parameters : dict
        Parameters read from excel
    attr_name : str
        UnitBlock name
    key : str
        The *variable* name in the unitblock_parameters (e.g. MaxPower)
    ...
    """

    block_class = attr_name.split("_")[0]
    size = smspp_parameters[block_class]['Size'][key]

    if size not in [1, '[L]', '[Li]', '[NA]', '[NP]', '[NR]', '[NB]', '[Li] | [NB]', '[L] | [NB]']:
        # PyPSA charges a start-up and a shut-down once, whatever the
        # weighting of the snapshot, and the costs of the energy by the
        # weighting
        weight = param in [
            'capital_cost', 'marginal_cost', 'marginal_cost_quadratic',
            'stand_by_cost'
        ]
        # the dense series covers every component of the type, so one built for
        # a unit serves all the others of the same conversion
        cache_key = (components_type, param, weight)
        if dense_cache is None:
            dense = get_param_as_dense(n, components_type, param, weight)
        elif cache_key in dense_cache:
            dense = dense_cache[cache_key]
        else:
            dense = get_param_as_dense(n, components_type, param, weight)
            dense_cache[cache_key] = dense
        arg = dense[[component]]
    elif param in components_df.index or param in components_df.columns:
        if param in ['marginal_cost', 'marginal_cost_quadratic', 'stand_by_cost']:
            # a datum with no time dimension, such as the cost of the flow on
            # a line, holds one value for the whole horizon: a cost that
            # varies over the snapshots, or snapshot weightings that do,
            # would be written as the cost of the first snapshot
            names = components_df.index if isinstance(
                components_df, pd.DataFrame) else [components_df.name]
            series = components_t.get(param) if hasattr(
                components_t, 'get') else None
            if series is not None and not series.empty and \
                    series.columns.intersection(names).size:
                raise ValueError(
                    f"{components_type} {param} varies over the snapshots, "
                    f"while {key} has one value for the whole horizon")
            weighting = n.snapshot_weightings['objective'].loc[n.snapshots]
            cost = pd.Series(components_df.get(param)).fillna(0)
            if weighting.nunique() > 1 and (cost != 0).any():
                raise ValueError(
                    f"{components_type} {param} is not 0 while the snapshot "
                    f"weightings are not uniform, and {key} has one value "
                    "for the whole horizon")
            arg = components_df.get(param) * weighting.iloc[0]
        else:
            arg = components_df.get(param)
    elif param in components_t.keys():
        df = components_t[param]
        arg = df[components_df.index].values
    else:
        arg = None  # fallback
    
    return arg



def get_block_name(attr_name, index, components_df):
    """
    Computes a consistent block name.
    """
    if isinstance(components_df, pd.Series) and hasattr(components_df, "name"):
        return components_df.name
    elif index is None:
        return f"{attr_name.split('_')[0]}"
    else:
        return f"{attr_name.split('_')[0]}_{index}"
    
    
def thermal_feature_generators(n):
    """
    The generators that need a ThermalUnitBlock.

    They are those that PyPSA commits and those with a quadratic cost or a
    ramp limit, in any scenario. Any other generator produces between its
    minimum and its maximum power at a linear cost, which is what an
    IntermittentUnitBlock states.

    Returns
    -------
    set
        Their names.
    """
    static = n.generators
    thermal = set(static.index.get_level_values(-1)[
        static["committable"].astype(bool)])
    for attr in ("marginal_cost_quadratic", "ramp_limit_up",
                 "ramp_limit_down"):
        dense = n.get_switchable_as_dense("Generator", attr)
        used = (dense != 0).any() if attr == "marginal_cost_quadratic" \
            else dense.notna().any()
        thermal.update(dense.columns.get_level_values(-1)[used])
    return thermal


def forbid_unreachable_switches(thermal_variables, time_horizon):
    """
    Translates the start-up and shut-down limits below the minimum power.

    PyPSA bounds the output of a starting unit by its start-up limit and that
    of the last instant before a shut-down by its shut-down limit, while the
    output of a unit on is at least its minimum power: with a limit below the
    minimum power the unit can never start up (or shut down). A
    ThermalUnitBlock rejects such limits, so they are raised to the minimum
    power and the switch is forbidden by a minimum down (or up) time that
    covers the horizon together with the instants the unit has already been
    down (or up) before it, which gives the same set of schedules.

    Parameters
    ----------
    thermal_variables : dict
        The converted ThermalUnitBlock variables of the unit, modified in place.
    time_horizon : int
        The number of instants of the horizon.
    """
    if "MinPower" not in thermal_variables:
        return

    min_power = np.asarray(thermal_variables["MinPower"]["value"], dtype=float)
    init = int(np.asarray(thermal_variables["InitUpDownTime"]["value"]).ravel()[0])

    for limit, time, before in (("StartUpLimit", "MinDownTime", max(-init, 0)),
                                ("ShutDownLimit", "MinUpTime", max(init, 0))):
        if limit not in thermal_variables:
            continue
        value = np.asarray(thermal_variables[limit]["value"], dtype=float)
        if not np.any(value < min_power - 1e-9 * np.maximum(1.0, np.abs(min_power))):
            continue
        raised = np.maximum(value, min_power)
        original = thermal_variables[limit]["value"]
        thermal_variables[limit]["value"] = (
            float(raised.ravel()[0]) if np.isscalar(original) else
            raised.reshape(np.shape(original)))
        thermal_variables[time]["value"] = int(time_horizon) + before


def fix_commitment_on(thermal_variables, time_horizon):
    """
    Keeps the unit on over the whole horizon, as a non-committable generator.

    PyPSA gives a unit commitment only to a `committable` generator: any other
    one produces between its minimum and its maximum power at every snapshot,
    with no choice of being off, while a ThermalUnitBlock always has the
    commitment variables. They are fixed to 1 by declaring the unit on before
    the horizon and a minimum up time longer than the horizon itself, which is
    how a ThermalUnitBlock states that the commitment is not free.

    Parameters
    ----------
    thermal_variables : dict
        The converted ThermalUnitBlock variables of the unit, modified in place.
    time_horizon : int
        The number of instants of the horizon.
    """
    for name, value in (("InitUpDownTime", 1),
                        ("MinUpTime", int(time_horizon) + 1),
                        ("MinDownTime", 1)):
        entry = thermal_variables.setdefault(name, {"type": "int", "size": ()})
        entry["value"] = value

    # a unit that is never off pays neither to start up nor to shut down
    for name in ("StartUpCost", "ShutDownCost"):
        thermal_variables.pop(name, None)


def free_initial_ramp(thermal_variables, time_horizon):
    """
    Frees the first instant of the horizon, which PyPSA leaves free.

    A ThermalUnitBlock always starts from its initial power: the output of the
    first instant is within a ramp of it, and the unit can only shut down there
    if that power is below the shut-down limit. PyPSA instead bounds the first
    snapshot only when the network gives `p_init`, and with no `p_init` it
    drops that row altogether. The two models then agree if nothing of the
    first instant can bind, which is what this does: the initial power becomes
    the maximum power of the first instant, and the ramps and the shut-down
    limit there are raised to the largest maximum power, an upper bound of any
    change of the output.

    Parameters
    ----------
    thermal_variables : dict
        The converted ThermalUnitBlock variables of the unit, modified in place.
    time_horizon : int
        The number of instants of the horizon.
    """
    if "MaxPower" not in thermal_variables:
        return

    max_power = np.atleast_1d(np.asarray(thermal_variables["MaxPower"]["value"],
                                         dtype=float)).ravel()
    free = float(np.max(max_power))

    for name in ("DeltaRampUp", "DeltaRampDown", "ShutDownLimit"):
        if name not in thermal_variables:
            continue
        value = np.atleast_1d(np.array(thermal_variables[name]["value"],
                                       dtype=float)).ravel()
        if value[0] >= free:
            continue
        if value.size == 1:   # one value for the whole horizon: unfold it
            value = np.full(int(time_horizon), value[0])
            thermal_variables[name]["size"] = ("TimeHorizon",)
        value[0] = free
        thermal_variables[name]["value"] = value

    if "InitialPower" in thermal_variables:
        thermal_variables["InitialPower"]["value"] = float(max_power[0])


def drop_slack_ramps(thermal_variables):
    """
    Drops the ramp limits that cannot bind.

    The output of a unit that stays on changes by at most its largest maximum
    power minus its smallest minimum power, and the rows of the maximum power
    of a ThermalUnitBlock already hold the start-up and the shut-down limits.
    A ramp limit that is never below that change is implied by those rows, and
    a ThermalUnitBlock without it has no ramp row. This needs the first
    instant to be free [see free_initial_ramp()].

    Parameters
    ----------
    thermal_variables : dict
        The converted ThermalUnitBlock variables of the unit, modified in place.
    """
    swing = (np.max(thermal_variables["MaxPower"]["value"])
             - np.min(thermal_variables["MinPower"]["value"]))
    for name in ("DeltaRampUp", "DeltaRampDown"):
        if np.min(thermal_variables[name]["value"]) >= swing:
            del thermal_variables[name]


def nuclear_rule_variables(rules, thermal_variables, snapshot_hours):
    """
    Computes the variables that turn a ThermalUnitBlock into a NuclearUnitBlock.

    Parameters
    ----------
    rules : dict
        Operating rules, with the keys and the meaning of
        `constants.nuclear_rules_default`; a rule set to None is not emitted.
    thermal_variables : dict
        The converted ThermalUnitBlock variables of the unit ("MinPower",
        "MaxPower", "DeltaRampUp", "DeltaRampDown"), as returned by
        `parse_unitblock_parameters`.
    snapshot_hours : float
        The duration of a snapshot in hours, used to turn the durations of the
        rules into numbers of snapshots.

    Returns
    -------
    variables : dict
        Variable name -> {"value", "type", "size"}.
    dimensions : dict
        The dimensions the variables need ("NumberPowerBands").
    """
    def periods(hours, minimum):
        return max(minimum, int(round(float(hours) / snapshot_hours)))

    def as_array(name):
        return np.asarray(thermal_variables[name]["value"], dtype=float).ravel()

    def scalar(value, var_type):
        return {"value": value, "type": var_type, "size": ()}

    variables = {}
    dimensions = {}

    p_min = float(as_array("MinPower").min())
    p_max = float(as_array("MaxPower").max())
    width = p_max - p_min

    modulation_time = periods(rules["modulation_time"], 2)
    variables["ModulationTime"] = scalar(modulation_time, "uint")
    variables["InitModulation"] = scalar(modulation_time, "uint")

    fraction = rules.get("modulation_ramp_fraction")
    if fraction:
        for key, ramp in (("ModulationDeltaRampUp", "DeltaRampUp"),
                          ("ModulationDeltaRampDown", "DeltaRampDown")):
            value = fraction * as_array(ramp)
            if value.size == 1:
                variables[key] = scalar(float(value[0]), "float")
            else:
                variables[key] = {"value": value, "type": "float",
                                  "size": ("TimeHorizon",)}

    if rules.get("max_modulation_length") is not None:
        length = periods(rules["max_modulation_length"], 1)
        if length > 1:
            variables["MaxModulationLength"] = scalar(length, "uint")

    if rules.get("stability_after_start_up"):
        variables["StabilityAfterStartUp"] = scalar(
            periods(rules["stability_after_start_up"], 1), "uint")

    if rules.get("day_length"):
        variables["DayLength"] = scalar(periods(rules["day_length"], 1), "uint")

    for key, rule in (("ModulationsPerDay", "modulations_per_day"),
                      ("StartUpsPerDay", "start_ups_per_day")):
        if rules.get(rule) is not None:
            variables[key] = scalar(int(rules[rule]), "uint")

    bands = rules.get("power_bands")
    if bands and width > 0:
        dimensions["NumberPowerBands"] = 2
        variables["PowerBands"] = {
            "value": np.array([p_min + bands * width, p_max - bands * width]),
            "type": "float",
            "size": ("NumberPowerBands",),
        }

    if (rules.get("deep_decrease_threshold") is not None
            and rules.get("deep_decrease_gradient") is not None):
        variables["DeepDecreaseThreshold"] = scalar(
            p_min + rules["deep_decrease_threshold"] * width, "float")
        variables["DeepDecreaseGradient"] = scalar(
            rules["deep_decrease_gradient"] * float(as_array("DeltaRampDown").min()),
            "float")
        if rules.get("deep_decreases_per_day") is not None:
            variables["DeepDecreasesPerDay"] = scalar(
                int(rules["deep_decreases_per_day"]), "uint")
        if rules.get("deep_decrease_cost"):
            variables["DeepDecreaseCost"] = scalar(
                float(rules["deep_decrease_cost"]), "float")

    if rules.get("down_modulation_cost"):
        variables["DownModulationCost"] = scalar(
            float(rules["down_modulation_cost"]), "float")

    return variables, dimensions


def conversion_links(links):
    """
    The committable links among `links`, each of which becomes a
    ConversionUnitBlock instead of a (hyper)arc of the network.

    Parameters
    ----------
    links : pd.DataFrame
        The static data of the links that would otherwise be lines of the
        DCNetworkBlock (the merged links, if any merge is done).

    Returns
    -------
    pd.Index
        The names of the committable links.
    """
    if links.empty or "committable" not in links.columns:
        return links.index[:0]
    return links.index[links["committable"].fillna(False).astype(bool)]


def conversion_unit_ports(n, name):
    """
    The output ports of the link `name`, as triples (k, bus, efficiency
    column): each bus1, bus2, ... that is given and whose efficiency is not
    zero at every snapshot.
    """
    link = n.links.loc[name]
    ports = []
    k = 1
    while f"bus{k}" in n.links.columns:
        bus = link[f"bus{k}"]
        column = "efficiency" if k == 1 else f"efficiency{k}"
        if isinstance(bus, str) and bus.strip():
            efficiency = n.get_switchable_as_dense("Link", column)[name] \
                if column in n.links.columns else pd.Series(0.0)
            if np.any(efficiency.to_numpy(dtype=float) != 0.0):
                ports.append((k, bus, column))
        k += 1
    return ports


# the carriers of the buses of PyPSA that are the electricity, the carrier 0
# of the UCBlock, and the names in the UCBlock of those that UnitBlock knows
# by another one; any other carrier keeps its name
ELECTRIC_BUS_CARRIERS = ("AC", "DC", "")
CARRIER_NAMES = {"H2": "hydrogen"}


def bus_carriers(n):
    """
    The carriers of the UCBlock that the buses of `n` give and the node of
    each bus in its carrier.

    The buses whose carrier is in ELECTRIC_BUS_CARRIERS (or not given) are
    the nodes of the electricity, the carrier 0; each other carrier of the
    buses is a carrier of the UCBlock, in the order of their names, named as
    CARRIER_NAMES says. The nodes of a carrier are its buses in the order of
    n.buses.

    Returns
    -------
    tuple
        The names of the carriers, starting with "electricity", and the
        pandas.Series of the pairs (carrier, node) indexed by the buses.
    """
    kind = n.buses.carrier.fillna("").astype(str)
    electric = kind.isin(ELECTRIC_BUS_CARRIERS)
    if not electric.any():
        raise ValueError(
            "bus_carriers: no electric bus, while the carrier 0 of the "
            "UCBlock is the electricity.")
    others = sorted(set(kind[~electric]))
    carriers = ["electricity"] + [CARRIER_NAMES.get(c, c) for c in others]
    index = pd.Series(0, index=n.buses.index)
    for c, name in enumerate(others, start=1):
        index[kind == name] = c
    node = index.groupby(index).cumcount()
    return carriers, pd.Series(list(zip(index, node)), index=n.buses.index)


def link_ports(n, name):
    """
    The ports of the link `name` as pairs (bus, efficiency), the efficiency
    being a numpy.ndarray over the snapshots: bus0 with -1, as the link draws
    p0 from it, and then each output of conversion_unit_ports().
    """
    T = len(n.snapshots)
    ports = [(n.links.at[name, "bus0"], -np.ones(T))]
    for _, bus, column in conversion_unit_ports(n, name):
        ports.append((bus, n.get_switchable_as_dense("Link", column)[name]
                      .to_numpy(dtype=float)))
    return ports


def carrier_unit_links(n, links, bus_node):
    """
    The links among `links` whose ports are on more than one carrier, each of
    which is a unit with an output on the carrier of each port instead of a
    (hyper)arc of the network, as a link joins the nodes of one carrier only.

    Parameters
    ----------
    n : pypsa.Network
        The network.
    links : pd.DataFrame
        The static data of the links that would otherwise be lines.
    bus_node : pd.Series
        The pair (carrier, node) of each bus [see bus_carriers()].

    Returns
    -------
    pd.Index
        The names of the links that are units.
    """
    names = []
    for name in links.index:
        carriers = [bus_node[bus][0] for bus, _ in link_ports(n, name)]
        if len(set(carriers)) == 1:
            continue
        if len(set(carriers)) != len(carriers):
            raise ValueError(
                f"carrier_unit_links: {name} has two ports on the same "
                "carrier, while a generator has one node on each carrier "
                "(with enable_conversion_units it is a ConversionUnitBlock, "
                "one generator per port).")
        delays = [c for c in links.columns if c.startswith("delay")]
        if any(float(links.at[name, c] or 0) != 0 for c in delays):
            raise ValueError(
                f"carrier_unit_links: {name} delays its output, which the "
                "unit it becomes cannot do (with enable_conversion_units it "
                "is a ConversionUnitBlock, which can).")
        names.append(name)
    return pd.Index(names, dtype=links.index.dtype)


def conversion_carrier_links(n, links, bus_node):
    """
    The links among `links` whose ports are on more than one carrier and that
    a unit with one generator cannot express [see carrier_unit_links()],
    because two of their ports are on the same carrier (say, a pump that
    draws water and electricity and delivers water, or a compressor of a gas
    pipeline) or because they delay an output; each of them becomes a
    ConversionUnitBlock, whose generators are its ports, each on its own
    node of its carrier [see conversion_unit_variables()].

    Parameters
    ----------
    n : pypsa.Network
        The network.
    links : pd.DataFrame
        The static data of the links that would otherwise be lines.
    bus_node : pd.Series
        The pair (carrier, node) of each bus [see bus_carriers()].

    Returns
    -------
    pd.Index
        The names of the links that are ConversionUnitBlocks.
    """
    names = []
    delays = [c for c in links.columns if c.startswith("delay")]
    for name in links.index:
        carriers = [bus_node[bus][0] for bus, _ in link_ports(n, name)]
        if len(set(carriers)) == 1:
            continue
        if len(set(carriers)) != len(carriers) or any(
                float(links.at[name, c] or 0) != 0 for c in delays):
            names.append(name)
    return pd.Index(names, dtype=links.index.dtype)


def conversion_unit_variables(n, name, scaled=False):
    """
    Computes the ConversionUnitBlock of a link of PyPSA, committable or not.

    The link has one commitment and a power p0 drawn from bus0, and it injects
    efficiency_k * p0 into each bus k >= 1. The unit has one generator per
    port, the first on bus0 with power - p0 (an input, of nonpositive power if
    p_min_pu >= 0) and then one per output bus k, coupled by the equality rows

        efficiency_k * p_0 + p_k = 0 ,

    so that the region of the unit when it is on is the segment of PyPSA. The
    bounds of the input are those of - p0, those of each output follow from
    the rows. The costs of PyPSA are on p0, hence on the input generator with
    the opposite sign, weighted by the snapshot weighting as the energy is;
    the costs of a start-up and of a shut-down are paid once.

    A link that is not committable (one between carriers that a unit with
    one generator cannot express, see conversion_carrier_links()) is a unit
    on throughout the horizon, as PyPSA holds its p_min_pu at every
    snapshot: it is on before the horizon for one instant with a minimum up
    time of T + 1, and it has none of the costs of the commitment (start-up,
    shut-down, stand-by), which PyPSA only charges to a committable link.

    An efficiency that changes over time gives an OperatingMatrix indexed
    over the instants. An output k with a delay (delay, delay2, ... in the
    units of the generator weighting of the snapshots, which must be uniform
    and divide it) delivers at t + d_k what the unit produces at t, the
    horizon wrapping around if cyclic_delay (cyclic_delay2, ...) is True; the
    rows are written at the instant of the operation, while PyPSA evaluates
    the efficiency at the instant of the delivery, hence the row of t has
    efficiency_k( t + d_k ) (modulo the horizon if the delay is cyclic). A
    delivery that is not cyclic gives nothing before d_k, as in PyPSA, whose
    output has no source there.

    The ramps of PyPSA limit the change of p0, i.e., of the combination - p_0
    (the row of "RampMatrix"). PyPSA writes, for a committable link,

        p0_t - p0_t-1 <= ru_t u_t-1 + rsu ( u_t - u_t-1 )
        p0_t - p0_t-1 >= - rd_t u_t - rsd ( u_t-1 - u_t )

    which, besides the ramps ru_t and rd_t of a unit on at t - 1 and at t,
    give the start-up range rsd - rd_t <= p0_t <= rsu and the shut-down range
    rsu - ru_t <= p0_t-1 <= rsd; they are written as the start-up and
    shut-down limits of the input generator, whose power is - p0. Each row
    exists at the snapshots where PyPSA writes it: where the ramp or the
    start-up (shut-down) limit is given, and at the first snapshot only if the
    unit is off before the horizon or `p_init` is given, with no row there
    otherwise, which is what a ramp and limits as wide as the bounds give.

    A modular link (p_nom_mod > 0) is a unit of p_nom / p_nom_mod "Modules"
    whose data are those of one module, PyPSA counting its commitment in
    modules; on before the horizon, it has one module on, as the initial
    status of PyPSA is 1. An extendable link of the UCBlock form has a
    design: the number of modules built if it is modular (MaxCapacityDesign
    = - p_nom_max / p_nom_mod), its capacity otherwise (MaxCapacityDesign =
    p_nom_max, every datum, ramps and start-up and shut-down limits
    included, per MW of p_nom, the rows with the commitment in the big-M
    form of PyPSA), with InvestmentCost the capital cost of a module,
    respectively of a MW. It may be on before the horizon: then one module
    is on, or the capacity covers p_init (which PyPSA does not require). In
    the InvestmentBlock form (`scaled`), an extendable link is instead the
    unit of one MW of p_nom, or of one module if it is modular, which the
    design of the InvestmentBlock scales (see UnitBlock::scale()), the
    number of modules being an integer design there: its powers and ramps
    are those of p_nom = 1 (of a module), and the costs of being on, of a
    start-up and of a shut-down are per MW of p_nom (divided by p_nom, if it
    is not 0; per module), as for a ThermalUnitBlock.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network.
    name : str
        The name of the committable link.
    scaled : bool, default False
        True if an extendable link is to be written as a unit scaled by its
        design, i.e., in the InvestmentBlock form.

    Returns
    -------
    variables : dict
        Variable name -> {"value", "type", "size"}.
    dimensions : dict
        The dimensions of the unit ("NumberGenerators", "NumberOperatingRows",
        "NumberRampRows").
    buses : list of str
        The bus of each generator, in the order of the generators.

    Raises
    ------
    ValueError
        If the link cannot be expressed by a ConversionUnitBlock: a delay
        that is not a whole number of snapshots, modules whose number is not
        an integer or that ramp, a continuous design with no p_nom_max, or
        an extendable link on before the horizon at p_init in the
        InvestmentBlock form.
    """
    link = n.links.loc[name]
    sns = n.snapshots
    T = len(sns)

    def static(attr, default=np.nan):
        value = link.get(attr, default)
        return default if value is None or pd.isna(value) else float(value)

    extendable = bool(link["p_nom_extendable"])
    module = static("p_nom_mod", 0.0)
    design = extendable and not scaled
    committable = bool(link.get("committable", False))
    if module > 0 and not committable:
        raise ValueError(
            f"{name} is a modular link that is not committable, whose "
            "modules PyPSA does not commit, while a ConversionUnitBlock "
            "commits them."
        )

    # the delays of the outputs, in instants
    ports = conversion_unit_ports(n, name)
    weights = n.snapshot_weightings.loc[sns, "generators"].to_numpy(dtype=float)
    delays, cyclic = [0], [False]
    for k, _, _ in ports:
        suffix = "" if k == 1 else str(k)
        delay = static(f"delay{suffix}", 0.0)
        if delay and not np.allclose(weights, weights[0]):
            raise ValueError(
                f"{name} delivers with a delay and the snapshots have "
                "different weightings, which a delay in instants cannot "
                "express."
            )
        instants = delay / weights[0] if delay else 0.0
        if abs(instants - round(instants)) > 1e-9:
            raise ValueError(
                f"{name} delivers with a delay of {delay}, which is not a "
                "whole number of snapshots."
            )
        delays.append(int(round(instants)))
        cyclic.append(bool(link.get(f"cyclic_delay{suffix}", True)))

    G = len(ports) + 1
    buses = [link["bus0"]] + [bus for _, bus, _ in ports]

    # the efficiency of each output at the instant of its delivery, -1 for
    # the input
    efficiency = np.empty((T, G))
    efficiency[:, 0] = -1.0
    for g, (_, _, column) in enumerate(ports, start=1):
        series = n.get_switchable_as_dense("Link", column)[name].to_numpy(
            dtype=float)
        arrival = np.arange(T) + delays[g]
        arrival = arrival % T if cyclic[g] else np.minimum(arrival, T - 1)
        efficiency[:, g] = series[arrival]
    varying = not np.allclose(efficiency, efficiency[0])

    def dense(attr, weights=False):
        return get_param_as_dense(n, "Link", attr, weights)[name].to_numpy(
            dtype=float)

    def per_instant(values):
        return {"value": np.asarray(values, dtype=float), "type": "float",
                "size": ("TimeHorizon",)}

    def per_generator(values):
        return {"value": np.asarray(values, dtype=float), "type": "float",
                "size": ("TimeHorizon", "NumberGenerators")}

    def scalar(value, var_type):
        return {"value": value, "type": var_type, "size": ()}

    # the unit of the data: a module, a MW of an extendable link, or the link;
    # in the InvestmentBlock form the design of an extendable modular link is
    # its number of modules, which scales the unit of one module
    if module > 0 and extendable and scaled:
        modules = 1
        p_nom = module
        per_mw = 1.0
    elif module > 0:
        modules = float(link["p_nom_max"] if design else link["p_nom"]) / module
        if not np.isfinite(modules) or abs(modules - round(modules)) > 1e-9 \
                or round(modules) < 1:
            raise ValueError(
                f"{name} has {'p_nom_max' if design else 'p_nom'} that is "
                "not a whole number of modules (p_nom_mod)."
            )
        modules = int(round(modules))
        p_nom = module
        per_mw = 1.0
    else:
        modules = 1
        p_nom = 1.0 if extendable else float(link["p_nom"])
        per_mw = (float(link["p_nom"]) or 1.0) if extendable and scaled \
            else 1.0

    p0_min = dense("p_min_pu") * p_nom
    p0_max = dense("p_max_pu") * p_nom

    # the power of the generator g is efficiency[ t , g ] * p0: its bounds
    # are those of p0, swapped where the factor is < 0
    low = p0_min[:, None] * efficiency
    high = p0_max[:, None] * efficiency
    min_power = np.minimum(low, high)
    max_power = np.maximum(low, high)

    variables = {
        "MinPower": per_generator(min_power),
        "MaxPower": per_generator(max_power),
    }
    dimensions = {"NumberGenerators": G}

    # the operating rows efficiency_k p_0 + p_k = 0
    if G > 1:
        matrix = np.zeros((T, G - 1, G))
        matrix[:, :, 0] = efficiency[:, 1:]
        matrix[:, np.arange(G - 1), np.arange(1, G)] = 1.0
        dimensions["NumberOperatingRows"] = G - 1
        variables["OperatingMatrix"] = (
            {"value": matrix, "type": "float",
             "size": ("TimeHorizon", "NumberOperatingRows",
                      "NumberGenerators")} if varying else
            {"value": matrix[0], "type": "float",
             "size": ("NumberOperatingRows", "NumberGenerators")})
        for key in ("OperatingLHS", "OperatingRHS"):
            variables[key] = {
                "value": np.zeros((T, G - 1)), "type": "float",
                "size": ("TimeHorizon", "NumberOperatingRows")}

    if any(delays):
        variables["Delay"] = {"value": np.array(delays), "type": "uint",
                              "size": ("NumberGenerators",)}
        variables["CyclicDelay"] = {"value": np.array(cyclic, dtype=int),
                                    "type": "int",
                                    "size": ("NumberGenerators",)}

    # the costs, on p0 and so on - p_0
    linear = np.zeros((T, G))
    linear[:, 0] = - dense("marginal_cost", weights=True)
    if np.any(linear):
        variables["LinearTerm"] = per_generator(linear)
    quadratic = np.zeros((T, G))
    quadratic[:, 0] = dense("marginal_cost_quadratic", weights=True)
    if np.any(quadratic):
        variables["QuadTerm"] = per_generator(quadratic)
    if committable:
        stand_by = dense("stand_by_cost", weights=True) / per_mw
        if np.any(stand_by):
            variables["ConstTerm"] = per_instant(stand_by)
        for key, attr in (("StartUpCost", "start_up_cost"),
                          ("ShutDownCost", "shut_down_cost")):
            if static(attr, 0.0):
                variables[key] = scalar(static(attr) / per_mw, "float")

    # the commitment before the horizon and the minimum up and down times
    # a unit off before the horizon for down_time_before snapshots; PyPSA
    # binds nothing if it is 0, i.e., the unit is off since long enough (a
    # minimum down time, which the unit takes as at least 1)
    up_before = int(static("up_time_before", 0))
    down_before = int(static("down_time_before", 0))
    min_down = max(int(static("min_down_time", 0)), 1)
    init_up_down = up_before if up_before > 0 else \
        - (down_before if down_before > 0 else min_down)
    min_up = int(static("min_up_time", 0))
    if not committable:
        # on throughout: on before the horizon, and not yet allowed to stop
        init_up_down, min_up, min_down = 1, T + 1, 0
    variables["InitUpDownTime"] = scalar(init_up_down, "int")
    variables["MinUpTime"] = scalar(min_up, "uint")
    variables["MinDownTime"] = scalar(
        int(static("min_down_time", 0)) if committable else 0, "uint")

    if modules > 1 or (module > 0 and design):
        variables["Modules"] = scalar(modules, "uint")
        if init_up_down > 0:
            variables["InitialCommitment"] = scalar(1, "uint")

    if design:
        if module > 0:
            variables["InvestmentCost"] = scalar(
                static("capital_cost", 0.0) * module, "float")
            variables["MinCapacityDesign"] = scalar(
                static("p_nom_min", 0.0) / module, "float")
            variables["MaxCapacityDesign"] = scalar(-float(modules), "float")
        else:
            if not np.isfinite(static("p_nom_max", np.inf)):
                raise ValueError(
                    f"{name} is an extendable committable link with no "
                    "p_nom_max, which the big-M rows of its design need."
                )
            variables["InvestmentCost"] = scalar(
                static("capital_cost", 0.0), "float")
            variables["MinCapacityDesign"] = scalar(
                static("p_nom_min", 0.0), "float")
            variables["MaxCapacityDesign"] = scalar(
                static("p_nom_max"), "float")

    # the power before the horizon, of the modules on then; that of a unit
    # with a continuous design is in MW, and its capacity covers it
    p_init = static("p_init")
    if init_up_down > 0 and extendable and scaled and not np.isnan(p_init):
        raise ValueError(
            f"{name} is an extendable committable link on before the horizon "
            "at p_init, which the unit of one MW of the InvestmentBlock form "
            "cannot hold, its design being unknown; use the UCBlock form "
            "(capacity_expansion_ucblock=True)."
        )
    if init_up_down > 0:
        p0_before = p0_max[0] if np.isnan(p_init) else p_init
        if design and module == 0:
            p0_before = 0.0 if np.isnan(p_init) else p_init
        variables["InitialPower"] = {
            "value": efficiency[0] * p0_before, "type": "float",
            "size": ("NumberGenerators",)}

    # the ramps and the start-up and shut-down ranges of p0
    ru = dense("ramp_limit_up")
    rd = dense("ramp_limit_down")
    rsu = static("ramp_limit_start_up")
    rsd = static("ramp_limit_shut_down")
    up_rows = ~(np.isnan(ru) & np.isnan(rsu))
    down_rows = ~(np.isnan(rd) & np.isnan(rsd))
    if init_up_down > 0 and np.isnan(p_init):
        up_rows[0] = down_rows[0] = False

    if not (up_rows.any() or down_rows.any()):
        return variables, dimensions, buses

    if module > 0:
        raise ValueError(
            f"{name} is a modular committable link with ramps, which PyPSA "
            "writes on p_nom times the number of modules on, and a "
            "ConversionUnitBlock on one module times it."
        )
    ru = np.nan_to_num(ru, nan=1.0) * p_nom
    rd = np.nan_to_num(rd, nan=1.0) * p_nom
    rsu = (1.0 if np.isnan(rsu) else rsu) * p_nom
    rsd = (1.0 if np.isnan(rsd) else rsd) * p_nom

    # a change of p0 never exceeds this, so a ramp this large binds nothing
    free = 2.0 * float(np.max(np.abs(np.concatenate([p0_min, p0_max]))))

    dimensions["NumberRampRows"] = 1
    ramp_matrix = np.zeros((1, G))
    ramp_matrix[0, 0] = -1.0
    variables["RampMatrix"] = {"value": ramp_matrix, "type": "float",
                               "size": ("NumberRampRows", "NumberGenerators")}
    for key, ramp, rows in (("DeltaRampUp", ru, up_rows),
                            ("DeltaRampDown", rd, down_rows)):
        variables[key] = {"value": np.where(rows, ramp, free)[:, None],
                          "type": "float",
                          "size": ("TimeHorizon", "NumberRampRows")}

    # the ranges of p0 at a start-up at t and before a shut-down at t, as
    # wide as the bounds (of t, and of t - 1 for the shut-down) where PyPSA
    # writes no row
    p0_min_before = np.concatenate([[p0_min[0]], p0_min[:-1]])
    p0_max_before = np.concatenate([[p0_max[0]], p0_max[:-1]])
    su_low = np.where(down_rows, rsd - rd, p0_min)
    su_high = np.where(up_rows, rsu, p0_max)
    sd_low = np.where(up_rows, rsu - ru, p0_min_before)
    sd_high = np.where(down_rows, rsd, p0_max_before)

    # a range that is empty forbids the switch at t: it is moved above the
    # bounds of p0, which leaves no power for the unit to switch with
    for low, high, bound in ((su_low, su_high, p0_max),
                             (sd_low, sd_high, p0_max_before)):
        empty = low > high
        low[empty] = high[empty] = bound[empty] + free

    # the input generator has power - p0, hence the opposite limits; the
    # outputs follow it through the operating rows, and get limits beyond
    # their bounds, which bind nothing
    for key, values, unbound in (("StartUpLimit", - su_low, max_power + free),
                                 ("StartUpLowerLimit", - su_high,
                                  min_power - free),
                                 ("ShutDownLimit", - sd_low, max_power + free),
                                 ("ShutDownLowerLimit", - sd_high,
                                  min_power - free)):
        limit = unbound.copy()
        limit[:, 0] = values
        variables[key] = per_generator(limit)

    return variables, dimensions, buses


def determine_size_type(
    smspp_parameters,
    dimensions,
    conversion_dict,
    attr_name,
    key,
    args=None
):
    """
    Determines the size and type of a variable for NetCDF export.

    Parameters
    ----------
    smspp_parameters : dict
        Excel-parsed parameter sheets
    dimensions : dict
        Dictionary of dimension values across blocks
    conversion_dict : dict
        Maps PyPSA dimension names to SMS++ dimensions
    attr_name : str
        The block attribute name (e.g. ThermalUnitBlock_parameters)
    key : str
        The variable name to look up
    args : any
        The variable value (optional, default None)

    Returns
    -------
    variable_type : str
    variable_size : tuple
    """
    block_class = attr_name.split("_")[0]
    row = smspp_parameters[block_class].loc[key]
    variable_type = row['Type']
    
    if block_class in ['Lines', 'Links'] and dimensions['NetworkBlock']['NumberBranches'] > dimensions['NetworkBlock']['combined']:
        if key in ['StartLine', 'EndLine', 'Efficiency', 'HyperArcID']:
            variable_size = ('NumberBranches',) 
            return variable_type, variable_size
        else:
            variable_size = ('NumberLines',) if block_class == 'Lines' else ('Links',)
            return variable_type, variable_size

    # Compose unified dimension dict
    dim_map = {
        key: value
        for subdict in dimensions.values()
        for key, value in subdict.items()
    }
    dim_map[1] = 1
    dim_map['NumberLines'] = dim_map.get('Lines', 0)
    if 'NumAssets_partial' in dim_map:
        dim_map['NumAssets'] = dim_map['NumAssets_partial']

    # es:
    # [T][1] → "T,1"
    # [NA]|[T][NA] → "NA", "T,NA"

    size_arr = re.sub(r'\[|\]', '', str(row['Size']).replace("][", ","))
    size_arr = size_arr.replace(" ", "").split("|")
    
    variable_size = None

    if args is not None:
        if isinstance(args, (float, int, np.integer)):
            variable_size = ()
        else:
            shape = args.shape if isinstance(args, np.ndarray) else (len(args),)
    
            for size_expr in size_arr:
                if size_expr == '1' and shape == (1,):
                    variable_size = ()
                    break
                size_components = size_expr.split(",")
                try:
                    expected_shape = tuple(
                        dim_map[conversion_dict[s]]
                        for s in size_components
                    )
                except KeyError:
                    continue
    
                if shape == expected_shape:
                    if len(size_components) == 1 or "1" in size_components:
                        variable_size = (conversion_dict[size_components[0]],)
                    else:
                        variable_size = tuple(
                            conversion_dict[dim]
                            for dim in size_components
                        )
                    break
    
    # se ancora None → errore
    if variable_size is None:
        logger.warning(
            f"[determine_size_type] Mismatch on variable '{key}' "
            f"in block '{block_class}': expected one of {size_arr}, got shape {shape}"
        )
        raise ValueError(
            f"Size mismatch for variable '{key}' in '{attr_name}': "
            f"could not match shape {shape} with expected {size_arr}"
        )


    return variable_type, variable_size


def _is_scalar_value(value) -> bool:
    """
    Return True if value is a scalar SMS++ value.
    """
    return isinstance(value, (int, float, np.integer, np.floating))


def _as_numeric_array(value):
    """
    Convert SMS++ variable value to a numeric numpy array.

    This also converts lists of arrays into a 2D array when possible.
    """
    return np.asarray(value, dtype=float)


def _to_time_dependent(arr: np.ndarray, time_horizon: int) -> np.ndarray:
    """
    Promote a static 1D array to a dense 2D array over NumberInstants.

    Input:
        shape (N,)

    Output:
        shape (N, NumberInstants)
    """
    if arr.ndim == 2:
        return arr

    if arr.ndim == 1:
        return np.tile(arr[:, None], (1, time_horizon))

    return arr


def _add_number_instants_to_size(size):
    """
    Add NumberInstants to an SMS++ size declaration.
    """
    if isinstance(size, tuple):
        if "NumberInstants" in size:
            return size
        return (*size, "NumberInstants")

    return (size, "NumberInstants")


def _infer_time_horizon_from_variable_values(*values):
    """
    Infer NumberInstants from the first 2D value among the provided values.
    """
    for value in values:
        arr = _as_numeric_array(value)
        if arr.ndim == 2:
            return arr.shape[1]

    return None


def merge_lines_and_links(networkblock: dict, n=None) -> None:
    """
    Merge the variables of 'Lines' and 'Links' into a single 'Lines' block.

    If a variable is time-dependent in one block and static in the other,
    the static side is expanded to shape:

        (N, NumberInstants)

    before concatenation.

    This is needed, for example, when:
        Lines.Efficiency has shape (NumberLineBranches,)
        Links.Efficiency has shape (NumberLinkBranches, NumberInstants)
    """
    lines_vars = networkblock["Lines"]["variables"]
    links_vars = networkblock["Links"]["variables"]

    for key, line_var in lines_vars.items():
        if key not in links_vars:
            continue

        link_var = links_vars[key]

        line_value = line_var["value"]
        link_value = link_var["value"]

        if _is_scalar_value(line_value) or _is_scalar_value(link_value):
            continue

        try:
            line_arr = _as_numeric_array(line_value)
            link_arr = _as_numeric_array(link_value)

            time_horizon = None

            if n is not None:
                time_horizon = len(n.snapshots)

            if time_horizon is None:
                time_horizon = _infer_time_horizon_from_variable_values(
                    line_value,
                    link_value,
                )

            if line_arr.ndim == 2 or link_arr.ndim == 2:
                if time_horizon is None:
                    raise ValueError(
                        f"Cannot infer NumberInstants for variable {key}."
                    )

                line_arr = _to_time_dependent(line_arr, time_horizon)
                link_arr = _to_time_dependent(link_arr, time_horizon)

                line_var["size"] = _add_number_instants_to_size(
                    line_var["size"]
                )

            line_var["value"] = np.concatenate(
                [line_arr, link_arr],
                axis=0,
            )

        except ValueError as e:
            logger.warning(
                f"Could not merge variable {key} due to shape mismatch: {e}"
            )

    networkblock.pop("Links", None)


def rename_links_to_lines(networkblock: dict) -> None:
    """
    Rename 'Links' block as 'Lines' if there are no actual Lines present.
    This is required because SMS++ expects a block named 'Lines'.

    Parameters
    ----------
    networkblock : dict
        The Transformation.networkblock dictionary.

    Notes
    -----
    Also adjusts the variable sizes from 'Links' to 'Lines'.
    """
    networkblock["Lines"] = networkblock.pop("Links")
    for key, var in networkblock["Lines"]["variables"].items():
        var["size"] = tuple("NumberLines" if x == "Links" else x for x in var["size"])
        



def _has_dynamic_link_attr(n, attr: str, links=None) -> bool:
    """
    Return True if n.links_t.<attr> exists and contains at least one non-NaN
    value, for one of `links` if they are given.
    """
    df = getattr(n.links_t, attr, None)
    if df is not None and links is not None:
        df = df[df.columns.intersection(links)]
    return df is not None and not df.empty and df.notna().to_numpy().any()


def _dense_from_static(value, time_horizon: int):
    """
    Return writable data, repeating a static vector over NumberInstants.
    """
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 2:
        return arr.copy()

    return np.tile(arr[:, None], (1, time_horizon))



def apply_time_dependent_link_data_to_lines(n, networkblock, links=None):
    """
    Overwrite time-dependent Link data in the already merged/renamed Lines block.

    If links_t.p_max_pu exists:
        MaxPowerFlow -> size ("NumberLines", "NumberInstants")

    If links_t.p_min_pu exists:
        MinPowerFlow -> size ("NumberLines", "NumberInstants")

    If links_t.efficiency exists:
        Efficiency -> size ("NumberBranches", "NumberInstants")

    Efficiency values are taken from networkblock["efficiencies"], which must
    have been saved during multilink explosion.

    The links of the network are `links`, all those of n if not given (a
    committable link that is a ConversionUnitBlock is not a line).
    """
    if "Lines" not in networkblock:
        return

    if links is None:
        links = n.links.index

    variables = networkblock["Lines"]["variables"]
    time_horizon = len(n.snapshots)
    link_offset = len(n.lines)

    p_nom = n.links.loc[links, "p_nom"].astype(float)
    p_nom_extendable = n.links.loc[links, "p_nom_extendable"].fillna(False).astype(bool)
    
    if _has_dynamic_link_attr(n, "efficiency", links):
        variables['Efficiency']['size'] = ("NumberBranches", "NumberInstants")

    for attr, smspp_name in (
        ("p_max_pu", "MaxPowerFlow"),
        ("p_min_pu", "MinPowerFlow"),
    ):
        if not _has_dynamic_link_attr(n, attr, links):
            continue

        pu = get_param_as_dense(
            n,
            "Link",
            attr,
            weights=False,
        )[links]

        values = pu.copy()
        fixed = ~p_nom_extendable

        values.loc[:, fixed] = values.loc[:, fixed].multiply(
            p_nom.loc[fixed],
            axis=1,
        )

        link_values = values.T.to_numpy(dtype=float)

        old = _dense_from_static(
            variables[smspp_name]["value"],
            time_horizon=time_horizon,
        )

        old[link_offset:link_offset + len(links), :] = link_values

        variables[smspp_name]["value"] = old
        variables[smspp_name]["size"] = ("NumberLines", "NumberInstants")
        


def _is_zero_efficiency(eff) -> bool:
    """
    Return True if an efficiency value/array is entirely zero.
    """
    arr = np.asarray(eff, dtype=float)
    return np.all(arr == 0.0)


def _flatten_saved_efficiencies(efficiencies_dict, drop_zero=True):
    """
    Flatten networkblock['efficiencies'] into SMS++ branch order.

    If drop_zero=True, efficiencies that are entirely zero are skipped.
    This removes dummy efficiency slots associated with missing multilink buses.

    Supports both:
        {'link': [0.9, 0.5]}
    and:
        {'link': [array([...]), array([...])]}

    Returns
    -------
    np.ndarray
        Shape:
        - (NumberBranches,)
        - (NumberBranches, NumberInstants)
    """
    values = []

    for eff_list in efficiencies_dict.values():
        for eff in eff_list:
            if drop_zero and _is_zero_efficiency(eff):
                continue

            values.append(np.asarray(eff, dtype=float))

    if not values:
        return np.asarray([], dtype=float)

    is_dynamic = any(v.ndim > 0 for v in values)

    if not is_dynamic:
        return np.asarray([float(v) for v in values], dtype=float)

    time_horizon = next(v.shape[0] for v in values if v.ndim > 0)

    return np.vstack([
        v if v.ndim > 0 else np.full(time_horizon, float(v), dtype=float)
        for v in values
    ])
