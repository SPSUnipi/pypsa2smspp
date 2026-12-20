# Release Notes

## Upcoming Release

### New Features and Major Changes

* Write a generator of a thermal carrier that has no commitment, quadratic cost or ramp limit as an IntermittentUnitBlock, with `enable_thermal_units` too: the UCBlock has fewer commitment variables and the optimum does not change. Such a generator may be extendable in the UCBlock, modular (`p_nom_mod`) or bounded in energy (`e_sum_min`, `e_sum_max`)

### Minor Changes and Bug Fixes

* Give the InvestmentBlock over a stochastic Block (`investment_outside`) the template `TSSBlock/TSSBSCfg-IB.txt` when `configfile` is "auto": `InvestmentBlock/BSPar.txt` gives no Solver to the stochastic Block, and `investmentblock_solver` stopped [PR #96](https://github.com/SPSUnipi/pypsa2smspp/pull/96)
* Give the random inflows (`hydro_inflow`) to the StorageUnits written as HydroUnitBlocks only: with a battery among the StorageUnits the data mappings looked for a HydroUnitBlock it has not [PR #66](https://github.com/SPSUnipi/pypsa2smspp/pull/66)
* Tell a hydro StorageUnit by its carrier in lower case everywhere: one of carrier `phs` was a HydroUnitBlock with a single generator in the UCBlock [PR #66](https://github.com/SPSUnipi/pypsa2smspp/pull/66)
* Fix zero-cost extendable assets with no finite maximum at 10 times the peak of the total demand instead of 1e9, which made the Lagrangian dual of a UCBlock with its balance rows relaxed badly conditioned; the optimum does not change [PR #98](https://github.com/SPSUnipi/pypsa2smspp/pull/98)
* Leave out of a ThermalUnitBlock the ramp limits that cannot bind, i.e., those not below the widest change of the output of a unit that stays on, when the network gives no `p_init`: the block has no ramp rows and the optimum does not change
* Charge the stand-by cost to committable generators only, as PyPSA does: a generator that PyPSA does not commit paid it as a ThermalUnitBlock


## Release v0.1.0

### New Features and Major Changes

* Support snapshot_weightings != 1 [PR #47](https://github.com/SPSUnipi/pypsa2smspp/pull/47)
* Emit a MultiStageStochasticBlock from a two-level scenario tree
* State the investment once, outside the scenarios, in an InvestmentBlock wrapping the stochastic Block (`investment_outside`)
* Translate the global constraints on the dispatch into UCBlock pollutant budgets [PR #58](https://github.com/SPSUnipi/pypsa2smspp/pull/58)
* Write a modular extendable asset (`p_nom_mod`) of an IntermittentUnitBlock with an integer design, the number of its modules, also in an InvestmentBlock (`Integer`), which is then solved by the BundleSolver of `InvestmentBlock/BSPar-int.txt` [PR #62](https://github.com/SPSUnipi/pypsa2smspp/pull/62)
* Translate the thermal generators of chosen carriers into NuclearUnitBlocks (`nuclear_units`, off by default), with rules read from `data/nuclear_rules.yaml` or from a file of the user [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Write the hydro units inside a HydroSystemUnitBlock, with the empty future cost of their water, as the UCBlock of a stage of an SDDPBlock wants them (`hydro_system`, off by default) [PR #71](https://github.com/SPSUnipi/pypsa2smspp/pull/71)
* Write an SDDPBlock (`stochastic_type: "sddp"`), whose stages are blocks of `snapshots_per_stage` snapshots, each a UCBlock in a file of its own with the hydro units in a HydroSystemUnitBlock, the volumes of their reservoirs being the state passed from a stage to the next; the scenarios of a stage are mapped as those of a TwoStageStochasticBlock, and the number of copies of each stage is written only when `sub_blocks_per_stage` asks for it, being otherwise left to `sddp_solver -n` [PR #66](https://github.com/SPSUnipi/pypsa2smspp/pull/66), [PR #95](https://github.com/SPSUnipi/pypsa2smspp/pull/95)

### Minor Changes and Bug Fixes

* Write a StorageUnit with no converter, PyPSA bounding its store and its dispatch each on its own: with no `ConverterMaxPower` the `BatteryUnitBlock` of an extendable one limited their sum to its power
* Support pandas 3 while retaining pandas 2 compatibility [PR #68](https://github.com/SPSUnipi/pypsa2smspp/pull/68)
* Write a Store with no power limit and no converter, its power being bounded by its levels and by the Links around it, and the turbine of a StorageUnit with `ExactFlowToPower`, so that SMS++ solves the linear program of PyPSA [PR #70](https://github.com/SPSUnipi/pypsa2smspp/pull/70)
* Write `MaxVolumetric` and `MinVolumetric` of a hydro unit as `[NumberReservoirs][TimeHorizon]`, the order of `HydroUnitBlock`; they were transposed, which SMS++ corrected only with a single reservoir [PR #71](https://github.com/SPSUnipi/pypsa2smspp/pull/71)
* Pay the marginal cost of a Store on the energy it delivers, as PyPSA does: it was earned, the `Cost` of a `BatteryUnitBlock` being a price on the net injection; a StorageUnit that can store and has a marginal cost is refused, since PyPSA charges that cost on the dispatch only [PR #72](https://github.com/SPSUnipi/pypsa2smspp/pull/72)
* Enable future warnings as errors [PR #67](https://github.com/SPSUnipi/pypsa2smspp/pull/67)
* Drop `design_cost_outside`: a unit has its design Variable only when its investment cost is not zero, so stating the cost outside the units took the Variable away with it [PR #65](https://github.com/SPSUnipi/pypsa2smspp/pull/65)
* Fix the paths of a stochastic Block, which now name only the design Variables the units have [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Fix zero-cost extendable assets at their finite maximum instead of 1e9, and refuse those with a positive minimum output [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Expand an extendable StorageUnit in the UCBlock [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Count `fom_cost` with `capital_cost`, as PyPSA does [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Read back the BatteryUnitBlock of a stochastic StorageUnit into the StorageUnit [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Compute the stochastic data of a UnitBlock on the preprocessed network [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Compare the objective of the TSSB tests with the stochastic optimum of PyPSA [PR #73](https://github.com/SPSUnipi/pypsa2smspp/pull/73)
* Build the model of a network and read its solution back faster [PR #64](https://github.com/SPSUnipi/pypsa2smspp/pull/64)
* Fix x_network here-and-now path to index design position, not line id [PR #48](https://github.com/SPSUnipi/pypsa2smspp/pull/48)
* Drop p_set for dispatchable components [PR #52] (https://github.com/SPSUnipi/pypsa2smspp/pull/52)
* Correct snapshot_weightings for InvestmentBlock [PR #49] (https://github.com/SPSUnipi/pypsa2smspp/pull/49)
* Set InitialStorage from the state of charge of a non-cyclic storage unit, which was 0 [PR #58](https://github.com/SPSUnipi/pypsa2smspp/pull/58)
* Give the storage units a spillway bounded by the inflow, as in PyPSA [PR #60](https://github.com/SPSUnipi/pypsa2smspp/pull/60)
* Start the ramps of a committable unit from `p_init`, and leave the first instant free without it [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Translate `shut_down_cost` into the `ShutDownCost` of the `ThermalUnitBlock` [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Keep a generator that PyPSA does not commit on at every snapshot [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Refuse a thermal generator with `e_sum_min`, `e_sum_max` or `p_nom_mod`, which a `ThermalUnitBlock` cannot express [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Read the solution back with a recent xarray [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Forbid the switches that a start-up or shut-down limit below the minimum power makes unreachable [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Keep the index name of the generators split into modules by `split_traditional_generators_into_modules` [PR #59](https://github.com/SPSUnipi/pypsa2smspp/pull/59)
* Write the susceptance of the lines, `1/x_pu_eff`, which was 0 and turned the AC network into a transport model without Kirchhoff's voltage law [PR #62](https://github.com/SPSUnipi/pypsa2smspp/pull/62)
* Merge the battery charger and discharger of PyPSA-Eur with `merge_links`, which the fixed capacity given to the discharger (it has no capital cost) prevented, accept a preset or a list of presets as `merge_links`, and read the merged links back in the stochastic case [PR #62](https://github.com/SPSUnipi/pypsa2smspp/pull/62)
* Read back the solution of the investment stated outside the scenarios (`investment_outside`), an InvestmentBlock over a TSSB or an MSSB [PR #62](https://github.com/SPSUnipi/pypsa2smspp/pull/62)
* Write the marginal cost of a Store or a StorageUnit as `Cost = -marginal_cost`, `Cost` being a price on the net injection: `abs(marginal_cost)` reversed it for a positive marginal cost [PR #62](https://github.com/SPSUnipi/pypsa2smspp/pull/62)
* Charge a start-up once, whatever the weighting of the snapshot, as PyPSA does: it used to be multiplied by it, while PyPSA weights the cost of the energy and not the unit commitment terms
* Update CI to install package using pip and prepare release v0.1.0 [PR #99](https://github.com/SPSUnipi/pypsa2smspp/pull/99)


## Release v0.0.5

### New Features and Major Changes

* Enable custom configfiles from local files [PR #46](https://github.com/SPSUnipi/pypsa2smspp/pull/46)


## Release v0.0.4

### New Features and Major Changes

* Add TSSB marginal cost for IntermittentUnitBlocks [PR #40](https://github.com/SPSUnipi/pypsa2smspp/pull/40)
* Automatically handling new uncertain parameters for TSSB [PR #44](https://github.com/SPSUnipi/pypsa2smspp/pull/44)
* Support for Python 3.10 and 3.11 [PR #45](https://github.com/SPSUnipi/pypsa2smspp/pull/45)

### Minor Changes and Bug Fixes

* Add test for TSSB [PR #40](https://github.com/SPSUnipi/pypsa2smspp/pull/40)
* Fix of efficiency in time-dependent links [PR #43](https://github.com/SPSUnipi/pypsa2smspp/pull/43)


## Release v0.0.3

### New Features and Major Changes

* Improve configuration of the functions and distinction between thermal and intermittent units [PR #23](https://github.com/SPSUnipi/pypsa2smspp/pull/23)
* Add support for stochastic networks [PR #21](https://github.com/SPSUnipi/pypsa2smspp/pull/21) and [aa523b2](aa523b27453afed6cc6ed38282d279c86e3031a1)
* Support create/optimize/retrieve of SMS++ network [PR #27](https://github.com/SPSUnipi/pypsa2smspp/pull/27)
* Add documentation [PR #28](https://github.com/SPSUnipi/pypsa2smspp/pull/28)
* Support LineName, NodeName and UC name [PR #33](https://github.com/SPSUnipi/pypsa2smspp/pull/33)
* Support for time-dependent links [7522065](https://github.com/SPSUnipi/pypsa2smspp/tree/752206593202961f5809f0dde06fba50fef3795b)
* Support sector-coupled interface [7ac667a](7ac667af4d35875441fe29cb71096c343ac4f350),  [6730aa](6730daa0571261c89649adedac02c3a5bcfa41fb), [1fb41f2](1fb41f20a4bf5237f6b5a70aaaa67002d83aef99)

### Minor Changes and Bug Fixes

* Add architecture to documentation and improve examples [PR #37](https://github.com/SPSUnipi/pypsa2smspp/pull/37) and [PR #38](https://github.com/SPSUnipi/pypsa2smspp/pull/38)
* Improves git ignore and CI [PR #34](https://github.com/SPSUnipi/pypsa2smspp/pull/34)
* Cleaned dimensions for multi-links in sector-coupled networks
* Introduce CI with conda package
* Support for networks with snapshot weightings != 1 [cd973f3](ce973f3dc480441c9154dd6a268740b8d9c1cc4e)


## Release v0.0.2

### Minor Changes and Bug Fixes

* Include license file in the package distribution.


## Release v0.0.1 (First Public Release)

### New Features and Major Changes

* Initial release of `pypsa2smspp`, a Python package to convert 
  [PyPSA](https://pypsa.org/) networks to the 
  [SMS++](https://gitlab.com/smspp/smspp-project) format.
* Support for conversion of PyPSA `Network` objects to SMS++ input files.
* Support for Unit Commitment (UC) and Capacity Expansion problems via SMS++ `UCBlock` solved by `ucblock_solver`.
* Support for Capacity Expansion problems via SMS++ `InvestmentBlock` solved by `InvestmentBlock_test`.
* Support for the following PyPSA components:
  * Generators
  * Storage Units
  * Loads
  * Lines and Links
  * Buses
* Support for inverse conversion from SMS++ input files back to PyPSA `Network` objects populated with solution.
* Automated testing via `pytest`.


## Release Process

* Checkout a new release branch `git checkout -b release-v0.x.x`.
* Finalise release notes at `docs/release_notes.md`.
* Update version number in `pyproject.toml`.
* Open, review, and merge pull request for branch `release-v0.x.x`.
  Make sure to close issues and PRs or the release milestone with it (e.g. closes #X).
  Run `pre-commit run --all-files` locally and fix any issues.
* Update and checkout your local `main` and tag a release with `git tag v0.x.x`, `git push`, `git push --tags`.
  Include release notes in the tag message using the GitHub UI.
