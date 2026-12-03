# -*- coding: utf-8 -*-
"""
Helpers for the SDDPBlock conversion.

An SDDPBlock splits the horizon of the network into stages, each of them a
UCBlock of its own, written in the file Block_<t>.nc4 that the
BendersBFunction of the stage reads. The state passed from a stage to the
next is the volume of the reservoirs of the hydro units, which a
HydroSystemUnitBlock holds together with the PolyhedralFunctionBlock of the
future cost of their water; the random data of a stage are a slice of the
scenarios, mapped into its UCBlock as those of a TwoStageStochasticBlock are.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

# the masked group index of the first node of a path
_NO_GROUP = 0xFFFFFFFF


def normalize_sddp_parameters(stochastic_parameters: Mapping[str, Any],
                              number_snapshots: int) -> Dict[str, Any]:
    """
    Check the SDDP fields of stochastic_parameters.

    snapshots_per_stage (required) cuts the snapshots into stages of that
    many consecutive snapshots; initial_state_fraction (default 0.5) is the
    share of its volume a cyclic hydro unit starts from; sub_blocks_per_stage
    (optional) is the number of copies of each stage the SDDPBlock builds,
    i.e., how many subproblems of a stage can be solved at once, and when it
    is not given the file leaves it to the solver (sddp_solver -n).
    """
    sp = dict(stochastic_parameters or {})

    per_stage = sp.get("snapshots_per_stage")
    if isinstance(per_stage, bool) or not isinstance(per_stage, int) \
            or per_stage < 1:
        raise ValueError(
            "SDDP wants snapshots_per_stage, a positive integer, in "
            f"stochastic_parameters; got {per_stage!r}.")
    if number_snapshots % per_stage:
        raise ValueError(
            f"snapshots_per_stage = {per_stage} does not divide the "
            f"{number_snapshots} snapshots of the network.")

    fraction = sp.get("initial_state_fraction", 0.5)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) \
            or not 0.0 <= float(fraction) <= 1.0:
        raise ValueError(
            f"initial_state_fraction must be in [0, 1]; got {fraction!r}.")

    sub_blocks = sp.get("sub_blocks_per_stage")
    if sub_blocks is not None and (isinstance(sub_blocks, bool)
                                   or not isinstance(sub_blocks, int)
                                   or sub_blocks < 1):
        raise ValueError(
            "sub_blocks_per_stage must be a positive integer; got "
            f"{sub_blocks!r}.")

    return {
        "snapshots_per_stage": per_stage,
        "initial_state_fraction": float(fraction),
        "sub_blocks_per_stage": sub_blocks,
    }


def sddp_stage_snapshots(snapshots: pd.Index,
                         snapshots_per_stage: int) -> List[pd.Index]:
    """The snapshots of each stage, in blocks of snapshots_per_stage."""
    return [snapshots[k:k + snapshots_per_stage]
            for k in range(0, len(snapshots), snapshots_per_stage)]


def build_benders_function(constants: Sequence[float]) -> Dict[str, Any]:
    """
    The data of the BendersBFunction of a stage.

    Its rows are the volume balances of the reservoirs at the first instant,
    whose right-hand side, the initial volume plus the inflow of that
    instant, becomes x + b: A is the identity on the state x, the volumes at
    the end of the previous stage, and b the inflows of the first instant.
    """
    b = np.asarray(constants, dtype=float)
    size = len(b)
    return {
        "NumVar": size,
        "NumRow": size,
        "NumNonzero": size,
        "Column": np.arange(size, dtype=np.uint32),
        "A": np.ones(size),
        "NumNonzeroAtRow": np.ones(size, dtype=np.uint32),
        "b": b,
        "ConstraintSide": np.array(["B"] * size, dtype="S1"),
    }


def _path_block(node_types, group_indices, element_indices=None):
    """The arrays of an AbstractPath made of the given paths."""
    path_start, nodes, groups, elements = [], [], [], []
    for k, types in enumerate(node_types):
        path_start.append(len(nodes))
        nodes.extend(types)
        groups.extend(group_indices[k])
        if element_indices is not None:
            elements.extend(element_indices[k])
    data = {
        "PathDim": len(path_start),
        "TotalLength": len(nodes),
        "PathStart": np.array(path_start, dtype=np.uint32),
        "PathNodeTypes": np.array(nodes, dtype="S1"),
        "PathGroupIndices": np.array(groups, dtype=np.uint32),
    }
    if element_indices is not None:
        data["PathElementIndices"] = np.array(elements, dtype=np.uint32)
    return data


def build_sddp_future_cost_path(hydro_system: int,
                                polyhedral: int) -> Dict[str, Any]:
    """
    The AbstractPath of the SDDPBlock, from the BendersBlock of a stage to
    its future cost: the Objective (the BendersBFunction), its inner UCBlock,
    the HydroSystemUnitBlock (its UnitBlock_<hydro_system>) and the
    PolyhedralFunctionBlock in it (its sub-Block number polyhedral).
    """
    return _path_block(["OBBB"],
                       [[_NO_GROUP, 0, hydro_system, polyhedral]])


def build_benders_state_path(hydro_system: int,
                             reservoirs: Sequence[tuple]) -> Dict[str, Any]:
    """
    The AbstractPath of a BendersBFunction, from its inner UCBlock to the
    volume balance at the first instant of each reservoir: the
    HydroSystemUnitBlock, the HydroUnitBlock_<j> and the element r of its
    first Constraint group, one path per (j, r) in reservoirs.
    """
    reservoirs = list(reservoirs)
    return _path_block(
        ["BBC"] * len(reservoirs),
        [[hydro_system, j, 0] for j, _ in reservoirs],
        [[_NO_GROUP, _NO_GROUP, r] for _, r in reservoirs],
    )


def stage_mapping_paths(data_mappings: Sequence[Mapping[str, Any]]):
    """
    The data mappings of a stage, which start from the BendersBlock of the
    stage rather than from its UCBlock: every path is preceded by the
    Objective of the BendersBlock and the inner Block of its
    BendersBFunction.
    """
    mappings = []
    for mapping in data_mappings:
        mapping = dict(mapping)
        mapping["abstract_paths"] = [
            {
                "node_types": "OB" + path["node_types"],
                "group_indices": [_NO_GROUP, "0"]
                                 + list(path["group_indices"]),
                "element_indices": [None, None]
                                   + list(path["element_indices"]),
                "range_indices": [None, None] + list(path["range_indices"]),
            }
            for path in mapping["abstract_paths"]
        ]
        mappings.append(mapping)
    return mappings


def build_benders_constants_mapping(set_from: Sequence[int]) -> Dict[str, Any]:
    """
    The data mapping that writes the inflow of the first instant of each
    reservoir, at the given positions of the scenario of the stage, in the
    constants b of the BendersBFunction of the stage.
    """
    set_from = [int(k) for k in set_from]
    return {
        "target": "benders_constants",
        "function_name": "BendersBFunction::modify_constants",
        "caller": "F",
        "data_type": "D",
        "set_size": [len(set_from), len(set_from)],
        "set_elements": set_from + list(range(len(set_from))),
        "abstract_paths": [
            {
                "node_types": "O",
                "group_indices": [_NO_GROUP],
                "element_indices": [None],
                "range_indices": [None],
            }
        ],
    }
