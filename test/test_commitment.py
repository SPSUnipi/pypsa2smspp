# -*- coding: utf-8 -*-
"""
The commitment of the units: written to SMS++ as a ThermalUnitBlock, and
brought back to PyPSA.
"""
from __future__ import annotations

import pypsa
import pytest

from conftest import OUT_TEST
from pypsa2smspp.transformation import Transformation


def _base_and_peak():
    """One bus, a base plant and a committable peak plant with a start-up cost."""
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[10.0, 60.0, 80.0, 10.0])
    n.add("Generator", "base", bus="bus", carrier="coal", p_nom=50.0,
          marginal_cost=20.0)
    n.add("Generator", "peak", bus="bus", carrier="gas", p_nom=60.0,
          marginal_cost=60.0, committable=True, p_min_pu=0.3,
          start_up_cost=500.0)
    return n


def test_committable_without_thermal_units_is_refused():
    """
    Written as an IntermittentUnitBlock a committable generator keeps its
    minimum output and can no longer be turned off.
    """
    transformation = Transformation(
        capacity_expansion_ucblock=True,
        enable_thermal_units=False,
        workdir=OUT_TEST,
        name="committable_without_thermal_units",
        overwrite=True,
        fp_temp="smspp_{name}_temp.nc",
        configfile="auto",
    )
    with pytest.raises(ValueError, match="enable_thermal_units"):
        transformation.run(_base_and_peak(), verbose=False)
