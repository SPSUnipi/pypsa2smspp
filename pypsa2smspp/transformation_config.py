import numpy as np


class TransformationConfig:
    """
    Class for defining the configuration parameter of the PyPSA2SMSpp transformation.
    This class is used to set up the parameters for different types of units in the network.
    Attributes:
        IntermittentUnitBlock_parameters (dict): Parameters for intermittent units.
        ThermalUnitBlock_parameters (dict): Parameters for thermal units.
        BatteryUnitBlock_parameters (dict): Parameters for battery units.
        BatteryUnitBlock_store_parameters (dict): Parameters for battery storage units.
        Lines_parameters (dict): Parameters for lines in the network.
        Links_parameters (dict): Parameters for links in the network.
        HydroUnitBlock_parameters (dict): Parameters for hydro units.
        HydroSystemUnitBlock_parameters (dict): Future cost of the water of the hydro units.
        max_hours_stores_parameters (double): Maximum hours of storage capacity.
    """
    def __init__(self, *args, **kwargs):
        self.reset()

        if len(args) > 0:
            raise ValueError("No positional arguments are allowed. Use keyword arguments instead.")

        for key, value in kwargs.items():
            setattr(self, key, value)

    def reset(self):
        # Parameters for intermittent units
        self.IntermittentUnitBlock_parameters = {
            # "Gamma": 0.0,
            # "Kappa": 1.0,
            "MaxPower": lambda p_nom, p_max_pu, p_nom_extendable, capital_cost, p_nom_max: (p_nom * p_max_pu).where(~p_nom_extendable, p_max_pu.where(capital_cost != 0, (p_nom_max * p_max_pu).where(~((p_max_pu == 0) & np.isinf(p_nom_max)), 0.0))),
            "MinPower": lambda p_nom, p_min_pu, p_nom_extendable: (p_nom * p_min_pu).where(~p_nom_extendable, p_min_pu),
            # "InertiaPower": 1.0,
            "ActivePowerCost": lambda marginal_cost: marginal_cost,
            "MinGeneration": lambda e_sum_min: e_sum_min,
            "MaxGeneration": lambda e_sum_max: e_sum_max,
        }

        # Parameters for thermal units
        self.ThermalUnitBlock_parameters = {
            "InitUpDownTime": lambda up_time_before, down_time_before: up_time_before if up_time_before.values[0] > 0 else -down_time_before,
            "MinUpTime": lambda min_up_time: min_up_time,
            "MinDownTime": lambda min_down_time: min_down_time, 
            "DeltaRampUp": lambda ramp_limit_up, p_nom, p_nom_extendable: ramp_limit_up.where(p_nom_extendable, ramp_limit_up * p_nom).fillna(p_nom.where(~p_nom_extendable, 1.0)),
            "DeltaRampDown": lambda ramp_limit_down, p_nom, p_nom_extendable: ramp_limit_down.where(p_nom_extendable, ramp_limit_down * p_nom).fillna(p_nom.where(~p_nom_extendable, 1.0)),
            "MaxPower": lambda p_nom, p_max_pu, p_nom_extendable, capital_cost, p_nom_max: (p_nom * p_max_pu).where(~p_nom_extendable, p_max_pu.where(capital_cost != 0, (p_nom_max * p_max_pu).where(~((p_max_pu == 0) & np.isinf(p_nom_max)), 0.0))),
            "MinPower": lambda p_nom, p_min_pu, p_nom_extendable: (p_nom * p_min_pu).where(~p_nom_extendable, p_min_pu),
            "PrimaryRho": 0.0,
            "SecondaryRho": 0.0,
            "Availability": 1,
            "QuadTerm": lambda marginal_cost_quadratic: marginal_cost_quadratic,
            "LinearTerm": lambda marginal_cost: marginal_cost,
            # PyPSA charges the stand-by cost to committable generators only
            "ConstTerm": lambda stand_by_cost, p_nom, p_nom_extendable, committable: stand_by_cost.where(~p_nom_extendable, stand_by_cost / p_nom.where(p_nom != 0, 1.0)).where(committable, 0.0),
            "StartUpCost": lambda start_up_cost, p_nom, p_nom_extendable: start_up_cost.where(~p_nom_extendable, start_up_cost / p_nom.where(p_nom != 0, 1.0)),
            "ShutDownCost": lambda shut_down_cost, p_nom, p_nom_extendable: shut_down_cost.where(~p_nom_extendable, shut_down_cost / p_nom.where(p_nom != 0, 1.0)),
            "InitialPower": lambda p_nom, p_init, up_time_before, p_nom_extendable: (p_nom if p_init is None else p_init.fillna(p_nom)).where(~p_nom_extendable, 1.0) if up_time_before.values[0] > 0 else 0,
            "FixedConsumption": 0.0, # How much the component consumes if off
            "InertiaCommitment": 1.0,
            "StartUpLimit": lambda ramp_limit_start_up, p_nom, p_nom_extendable: ramp_limit_start_up.where(p_nom_extendable, ramp_limit_start_up * p_nom).fillna(p_nom.where(~p_nom_extendable, 1.0)),
            "ShutDownLimit": lambda ramp_limit_shut_down, p_nom, p_nom_extendable: ramp_limit_shut_down.where(p_nom_extendable, ramp_limit_shut_down * p_nom).fillna(p_nom.where(~p_nom_extendable, 1.0)),
        }

        # the thermal part of a NuclearUnitBlock; its operating rules are added
        # by Transformation, since they come from the options and not from PyPSA
        self.NuclearUnitBlock_parameters = self.ThermalUnitBlock_parameters

        self.BatteryUnitBlock_parameters = {
            # "Kappa": 1.0,
            "MaxPower": lambda p_nom, p_max_pu, p_nom_extendable, capital_cost, p_nom_max: (p_nom * p_max_pu).where(~p_nom_extendable, p_max_pu.where(capital_cost != 0, (p_nom_max * p_max_pu).where(~((p_max_pu == 0) & np.isinf(p_nom_max)), 0.0))),
            "MinPower": lambda p_nom, p_min_pu, p_nom_extendable: (p_nom * p_min_pu).where(~p_nom_extendable, p_min_pu),
            # "DeltaRampUp": np.nan,
            # "DeltaRampDown": np.nan,
            "ExtractingBatteryRho": lambda efficiency_dispatch, snapshots_weighting: snapshots_weighting.iloc[0] / efficiency_dispatch.iloc[0],
            "StoringBatteryRho": lambda efficiency_store, snapshots_weighting: snapshots_weighting.iloc[0] * efficiency_store.iloc[0],
            "Demand": 0.0,
            "MinStorage": 0.0,
            # per MW of p_nom when extendable, as MaxPower and MinPower, the
            # design (or the scale) giving power and energy together
            "MaxStorage": lambda p_nom, p_max_pu, max_hours, p_nom_extendable: (p_nom * p_max_pu * max_hours).where(~p_nom_extendable, p_max_pu * max_hours),
            "MaxPrimaryPower": 0.0,
            "MaxSecondaryPower": 0.0,
            # no converter limit: PyPSA bounds the store and the dispatch of a
            # StorageUnit each on its own, and a nonpositive ConverterMaxPower
            # is no limit
            "ConverterMaxPower": lambda p_max_pu: 0.0 * p_max_pu,
            # "InitialPower": lambda p: p[0][0],
            "InitialStorage": lambda cyclic_state_of_charge, state_of_charge_initial: -1 if cyclic_state_of_charge.values else state_of_charge_initial,
            # "Cost" is a price on the net injection p^ac, paid for the energy
            # drawn and earned for the energy delivered (- Cost p^ac in the
            # objective), PyPSA's marginal cost is on the dispatch only: they
            # agree when the unit never draws [see Transformation]
            "Cost": lambda marginal_cost: -marginal_cost,
            # "BatteryInvestmentCost": lambda capital_cost: capital_cost,
            # "ConverterInvestmentCost": 0.0,
            # "BatteryMaxCapacityDesign": lambda p_nom, p_nom_extendable, p_nom_max: p_nom_max.replace(np.inf, 1e7).item() if p_nom_extendable.item() else p_nom.item(),
            # "ConverterMaxCapacityDesign": lambda p_nom, p_nom_extendable, p_nom_max: 10*p_nom_max.replace(np.inf, 1e7).item() if p_nom_extendable.item() else p_nom.item()
            }

        self.BatteryUnitBlock_store_parameters = {
            # "Kappa": 1.0,
            # the power of a Store has no limit of its own: it is bounded by its
            # levels and by the Links around it, hence no row of the power
            "MaxPower": lambda e_max_pu: np.inf + 0.0 * e_max_pu,
            "MinPower": lambda e_max_pu: -np.inf + 0.0 * e_max_pu,
            # no converter limit: the power of a Store is bounded by the Links
            # around it, and a nonpositive ConverterMaxPower is no limit
            "ConverterMaxPower": lambda e_max_pu: 0.0 * e_max_pu,
            # "DeltaRampUp": np.nan,
            # "DeltaRampDown": np.nan,
            "ExtractingBatteryRho": lambda efficiency_dispatch, snapshots_weighting: snapshots_weighting.iloc[0] / efficiency_dispatch.iloc[0],
            "StoringBatteryRho": lambda efficiency_store, snapshots_weighting: snapshots_weighting.iloc[0] * efficiency_store.iloc[0],
            "StandingBatteryRho": lambda standing_loss: 1 - standing_loss.iloc[0],
            "Demand": 0.0,
            "MinStorage": lambda e_nom, e_min_pu, e_nom_extendable: (e_nom * e_min_pu).where(~e_nom_extendable, e_min_pu),
            "MaxStorage": lambda e_nom, e_max_pu, e_nom_extendable: (e_nom * e_max_pu).where(~e_nom_extendable, e_max_pu),
            "MaxPrimaryPower": 0.0,
            "MaxSecondaryPower": 0.0,
            # "InitialPower": lambda e_initial, max_hours: (e_initial / max_hours).iloc[0],
            "InitialStorage": lambda e_initial, e_cyclic: -1 if e_cyclic.values else e_initial,
            # PyPSA's marginal_cost * p on the net power of the Store is
            # - Cost p^ac, "Cost" being a price on the net injection
            "Cost": lambda marginal_cost: -marginal_cost,
            }

        self.Lines_parameters = {
            "StartLine": lambda start_line_idx: start_line_idx.values,
            "EndLine": lambda end_line_idx: end_line_idx.values,
            "MinPowerFlow": lambda s_nom, s_max_pu, s_nom_extendable: - (s_nom * s_max_pu).where(~s_nom_extendable, s_max_pu),
            "MaxPowerFlow": lambda s_nom, s_max_pu, s_nom_extendable: (s_nom * s_max_pu).where(~s_nom_extendable, s_max_pu),
            # the AC lines obey Kirchhoff's voltage law as in PyPSA, whose
            # flows are f = ( theta_0 - theta_1 ) / x_pu_eff; a line with no
            # reactance is a transport one
            "LineSusceptance": lambda x_pu_eff: np.where(
                np.asarray(x_pu_eff, dtype=float) > 0,
                1.0 / np.where(np.asarray(x_pu_eff, dtype=float) > 0,
                               np.asarray(x_pu_eff, dtype=float), 1.0),
                0.0),
            "Efficiency": lambda s_nom: np.ones_like(s_nom),
            "NetworkCost": lambda s_nom: np.zeros_like(s_nom),
            }

        self.Links_parameters = {
            "StartLine": lambda start_line_idx: start_line_idx.values,
            "EndLine": lambda end_line_idx: end_line_idx.values,
            "MaxPowerFlow": lambda p_nom, p_max_pu, p_nom_extendable: (p_nom * p_max_pu).where(~p_nom_extendable, p_max_pu),
            "MinPowerFlow": lambda p_nom, p_min_pu, p_nom_extendable: (p_nom * p_min_pu).where(~p_nom_extendable, p_min_pu),
            "LineSusceptance": lambda p_nom: np.zeros_like(p_nom),
            "Efficiency": lambda efficiency: efficiency,
            "NetworkCost": lambda marginal_cost: marginal_cost.values
            }

        self.HydroUnitBlock_parameters = {
            # "StartArc": lambda p_nom: np.full(len(p_nom)*2, 0),
            # "EndArc": lambda p_nom: np.full(len(p_nom)*2, 1),
            "StartArc": lambda p_nom: np.array([0, 0, 0]),
            "EndArc": lambda p_nom: np.array([1, 1, 1]),
            "MaxVolumetric": lambda p_nom, max_hours: (p_nom * max_hours).values.transpose(),
            "MinVolumetric": 0.0,
            "Inflows": lambda inflow, snapshots_weighting: (inflow.values * snapshots_weighting.values).transpose(),
            # "MaxFlow": lambda inflow, p_nom, efficiency_dispatch: (np.array([max(100 * inflow.values.max(), (p_nom / efficiency_dispatch).values.max()), 0.])).squeeze().transpose(),
            # "MinFlow": lambda inflow, p_nom, efficiency_dispatch: (np.array([0., min(-100 * inflow.values.max(), -(p_nom / efficiency_dispatch).values.max())])).squeeze().transpose(),
            # "MaxFlow": lambda p_nom, p_max_pu, max_hours: (np.array([(p_nom*p_max_pu*max_hours), (0.*p_max_pu)])).squeeze().transpose(),
            # the third arc is the spillway: it carries at most what flows in
            "MaxFlow": lambda p_nom, p_max_pu, max_hours, inflow, snapshots_weighting: np.column_stack(
                np.broadcast_arrays(
                    np.ravel(np.asarray((p_nom * max_hours * p_max_pu).clip(lower=inflow.sum().sum()), dtype=float)),
                    0.0,
                    np.ravel(np.asarray(inflow, dtype=float)) * float(np.ravel(np.asarray(snapshots_weighting, dtype=float))[0]),
                    )
                ),

            "MinFlow": lambda p_nom, p_min_pu, max_hours: (np.array([(0.*p_min_pu), (p_nom*p_min_pu*max_hours), (0.*p_min_pu)])).squeeze().transpose(),
            "MaxPower": lambda p_nom, p_max_pu: (np.array([(p_nom*p_max_pu), (0.*p_max_pu), (0.*p_max_pu)])).squeeze().transpose(),
            "MinPower": lambda p_nom, p_min_pu: (np.array([(0.*p_min_pu), (p_nom*p_min_pu), (0.*p_min_pu)])).squeeze().transpose(),
            # "PrimaryRho": lambda p_nom: np.full(len(p_nom)*3, 0.),
            # "SecondaryRho": lambda p_nom: np.full(len(p_nom)*3, 0.),
            "NumberPieces": lambda p_nom: np.full(len(p_nom)*3, 1),
            "ConstantTerm": lambda p_nom: np.full(len(p_nom)*3, 0),
            # the turbine of a StorageUnit produces exactly efficiency_dispatch
            # times its flow, the water released without producing being the
            # spillage, a flow of its own
            "ExactFlowToPower": lambda p_nom: np.tile([1, 0, 0], len(p_nom)),
            # PyPSA charges the marginal cost of a StorageUnit on p_dispatch,
            # the active power of the turbine
            "ActivePowerCost": lambda marginal_cost: np.array([float(np.ravel(np.asarray(marginal_cost, dtype=float))[0]), 0., 0.]),
            # the spillway carries no power, which is what tells the block
            # that the unit has one [see hydroblock_dimensions()]
            "LinearTerm": lambda efficiency_dispatch, efficiency_store, snapshots_weighting: np.array([efficiency_dispatch.values.max() / snapshots_weighting.values.max(), 1 / efficiency_store.values.max() / snapshots_weighting.values.max() if efficiency_store.values.max() != 0 else 0, 0.]),
            # "DeltaRampUp": np.nan,
            # "DeltaRampDown": np.nan,
            "DownhillFlow": lambda p_nom: np.full(len(p_nom)*3, 0.),
            "UphillFlow": lambda p_nom: np.full(len(p_nom)*3, 0.),
            #"InertiaPower": 1.0,
            # "InitialFlowRate": lambda inflow: inflow.values[0],
            "InitialVolumetric": lambda state_of_charge_initial, cyclic_state_of_charge: -1 if cyclic_state_of_charge.values else state_of_charge_initial.values
        }
        
        # the future cost of the water of the HydroSystemUnitBlock [see
        # hydro_system in Transformation], a PolyhedralFunction with no row:
        # the scalars written in its group, by default the bound 0, so that
        # it adds nothing to the cost (with no bound it would be -inf)
        self.HydroSystemUnitBlock_parameters = {
            "PolyFunction_lb": 0.0,
        }

        self.InvestmentBlock_parameters = {
            "Cost": lambda capital_cost: capital_cost.values,
            "LowerBound": lambda p_nom_min: p_nom_min,
            "UpperBound": lambda p_nom_max: p_nom_max.values,
            # "InstalledQuantity": lambda p_nom: p_nom.replace(0, 1e-6).values,
            "InstalledQuantity": lambda p_nom: np.zeros_like(p_nom), # This is used now that we want to add objective constant as separated
            }
        
        self.SlackUnitBlock_parameters = {
            "ActivePowerCost": lambda marginal_cost: marginal_cost,
            "MaxPower": lambda p_nom: p_nom
            }

        self.IntermittentUnitBlock_inverse = {
            "p_nom": lambda designvariable: designvariable,
            "p": lambda activepower: activepower,
            }
        
        self.ThermalUnitBlock_inverse = {
            "p_nom": lambda designvariable: designvariable,
            "p": lambda activepower, designvariable, extendable: activepower * designvariable if extendable else activepower,
            "status": lambda commitment: commitment,
            "start_up": lambda commitment, up_time_before: np.clip(np.diff(np.ravel(commitment), prepend=float(np.ravel(up_time_before)[0] > 0)), 0, None),
            "shut_down": lambda commitment, up_time_before: np.clip(-np.diff(np.ravel(commitment), prepend=float(np.ravel(up_time_before)[0] > 0)), 0, None),
            }
        
        self.NuclearUnitBlock_inverse = self.ThermalUnitBlock_inverse

        # the first generator of a ConversionUnitBlock is the input of the
        # link, whose power is - p0, per MW of the design if the
        # InvestmentBlock scales the unit
        self.ConversionUnitBlock_inverse = {
            "p_nom": lambda designvariable, modulesize, scaled: designvariable * (modulesize if scaled else 1.0),
            "p": lambda activepower, designvariable, scaled: -np.atleast_2d(activepower)[0] * (designvariable if scaled else 1.0),
            }

        self.HydroUnitBlock_inverse = {
            "p_nom": lambda designvariable: designvariable,
            "p_dispatch": lambda activepower: activepower[0],
            "p_store": lambda activepower: -activepower[1],
            "state_of_charge": lambda volumetriclevel: volumetriclevel,
            }
        
        # TODO manage them as stores (or distinguish, but probably storage units wil always be treated as hydrounitblocks)
        # a StorageUnit has its own names for what a Store calls e_nom and e
        self.BatteryUnitBlock_StorageUnit_inverse = {
            "p": lambda activepower: activepower,
            "state_of_charge": lambda storagelevel: storagelevel,
            }

        self.BatteryUnitBlock_inverse = {
            "e_nom": lambda designvariable: designvariable,
            # "p_dispatch": lambda activepower: np.maximum(activepower, 0),
            # "p_store": lambda activepower: np.maximum(-activepower, 0),
            "p": lambda activepower: activepower,
            "e": lambda storagelevel: storagelevel,
            }
        
        self.DCNetworkBlock_lines_inverse = {
            "p0": lambda flowvalue: flowvalue,
            "p1": lambda flowvalue: -flowvalue,
            # "mu_lower": lambda dualcost: dualcost,
            # "mu_upper": lambda dualcost: dualcost,
            "s_nom": lambda designvariable: designvariable,
            }
        
        self.DCNetworkBlock_links_inverse = {
            "p0": lambda flowvalue: flowvalue,
            "p1": lambda flowvalue, efficiency: -flowvalue * efficiency,
            # "mu_lower": lambda dualcost: dualcost,
            # "mu_upper": lambda dualcost: dualcost,
            "p_nom": lambda designvariable: designvariable,
            }
        
        self.SlackUnitBlock_inverse = {
            "p": lambda activepower: activepower,
            "p_nom": lambda designvariable: designvariable
            }
        
        self.component_mapping = {
            "Generator": "generators",
            "StorageUnit": "storage_units",
            "Store": "stores",
            "Load": "loads",
            "Link": "links",
            "Line": "lines",
            "Bus": "buses"
        }
        
        self.max_hours_stores = 1

