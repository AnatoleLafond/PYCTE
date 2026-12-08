"""Calcite dissolution / dolomite precipitation by a MgCl2 solution in a 1D column (Azad et al. 2016)."""
import re
from pathlib import Path

_DIR = Path(__file__).parent
_ORCH = _DIR / "orchestra"

_speciesGems = [
    "Ca(CO3)@", "Ca(HCO3)+", "Ca+2", "CaOH+", "Mg(CO3)@", "Mg(HCO3)+",
    "Mg+2", "MgOH+", "CO2@", "CO3-2", "HCO3-", "CH4@", "ClO4-", "Cl-",
    "H2@", "O2@", "OH-", "H+", "H2O@", "CO2", "CH4", "H2", "O2", "Cal",
    "Dis-Dol", "Sn",
]


_gemsToOrchestra = {
    "Ca(CO3)@": "Ca[CO3]", "Ca(HCO3)+": "Ca[HCO3]+", "Ca+2": "Ca+2", "CaOH+": "CaOH+",
    "Mg(CO3)@": "Mg[CO3]", "Mg(HCO3)+": "Mg[HCO3]+", "Mg+2": "Mg+2", "MgOH+": "MgOH+",
    "CO2@": "CO2", "CO3-2": "CO3-2", "HCO3-": "HCO3-", "CH4@": "CH4", "ClO4-": "ClO4-", "Cl-": "Cl-",
    "H2@": "H2", "O2@": "O2", "OH-": "OH-", "H+": "H+", "Cal": "Calcite[s]", "Dis-Dol": "Dolomite-dis[s]",
}
_speciesOrchestra = list(_gemsToOrchestra.values())


_gemsToPhreeqC = {s: s.replace("@", "") for s in _speciesGems[:19]}
_gemsToPhreeqC.update({"Cal": "Calcite", "Dis-Dol": "Dolomite-dis"})
_speciesPhreeqC = list(_gemsToPhreeqC.values())
_phasesPhreeqC = ["Calcite", "Dolomite-dis"]


_TOLERANCE = 1e-14
_mineralsOrchestra = ["Calcite[s]", "Dolomite-dis[s]"]
_elementsOrchestra = ["C", "Ca", "Cl", "H", "Mg", "E"]

_timeStep = 5e-3 / 9.375e-6

SETTINGS = dict(
    description="Calcite dolomite test case from Azad and al. 2016",
    timeUnit="s", maxTime=21e3, timeStep=_timeStep,
    chemistryModule="gems", transportModule="nativeTransport",
    operatorSplitting="snia", firstStepEquilibrium=True,
    output={'stepEnd': list(range(1, int(21e3 / _timeStep) + 1))},
)


_boundaryGems = {s: 0 for s in _speciesGems}
_boundaryGems.update({'Ca(CO3)@': 3.49122e-17, 'Ca(HCO3)+': 7.26344e-15, 'Ca+2': 1e-8, 'CaOH+': 1.09822e-14,
                      'Mg(CO3)@': 3.97585e-12, 'Mg(HCO3)+': 1.33202e-10, 'Mg+2': (0.00199995182445532 / 2),
                      'MgOH+': 4.80383669042909e-08, 'CO2@': 1.93e-9, 'CO3-2': 4.03182994984226e-12,
                      'HCO3-': 7.92277169973322e-09, 'Cl-': 2e-3, 'H+': 1.28190667315784e-07,
                      'H2O@': 55.5083731906404})


def _charge(species):
    m = re.search(r"([+-])(\d*)$", species)
    return 0 if m is None else (1 if m.group(1) == "+" else -1) * int(m.group(2) or 1)


_boundaryGems['OH-'] = sum(_charge(s) * v for s, v in _boundaryGems.items() if s != 'OH-')


def _chemistry(chemistryModule):
    if chemistryModule == "xGEMS":
        return dict(chemPath=str(_DIR / "Resources" / "CalciteIC" / "CalciteIC-dat.lst"),
                    initialConditions=str(_DIR / "ic_spc_1d.txt"),
                    coupledVariables=_speciesGems), dict(_boundaryGems)
    if chemistryModule == "ORCHESTRA":
        return dict(
            chemPath=str(_ORCH / "calciteDolomite.inp"),
            initialConditions=str(_ORCH / "ic_orchestra_1d.txt"),
            coupledVariables=_speciesOrchestra,
            couplingFormalism="tot",
            primarySpeciesAq=_elementsOrchestra,
            inputVariableOrchestra=[f"{e}.tot" for e in _elementsOrchestra],
            outputVariableOrchestra=[f"{s}.min" if s in _mineralsOrchestra else f"{s}.con" for s in _speciesOrchestra],
            transportedSpecies=[s for s in _speciesOrchestra if s not in _mineralsOrchestra],
        ), {_gemsToOrchestra[s]: v for s, v in _boundaryGems.items() if s in _gemsToOrchestra}
    if chemistryModule in ("PhreeqC", "PhreeqcRM"):
        return dict(
            chemPath=str(_DIR / "phreeqc" / "calciteDolomite.dat"),
            initialConditions=str(_DIR / "phreeqc" / "ic_phreeqc_1d.txt"),
            coupledVariables=_speciesPhreeqC,
            phases=_phasesPhreeqC,
            transportedSpecies=[s for s in _speciesPhreeqC if s not in _phasesPhreeqC],
            solMod=True,
            knobs={"convergence_tolerance": _TOLERANCE},
        ), {_gemsToPhreeqC[s]: v for s, v in _boundaryGems.items() if s in _gemsToPhreeqC}
    raise ValueError(f"CalciteDolomite is available with chemistryModule 'gems', 'orchestra' or 'phreeqc', "
                     f"not {chemistryModule!r}")


def variant(chemistryModule, transportModule):
    settings, boundary = _chemistry(chemistryModule)
    if transportModule == "nativeTransport":
        settings.update(geometry=1, dispersivity=0.0067, velocity=9.375e-6, ADE=True, firstBoundary=boundary)
    elif chemistryModule == "ORCHESTRA":
        raise ValueError(f"CalciteDolomite with ORCHESTRA is available with transportModule 'nativeTransport' only, "
                         f"not {transportModule!r}")
    elif transportModule == "COMSOL":
        settings.update(trsptPath=str(_DIR / "calciteDolomite.mph"))
    elif transportModule == "PFLOTRAN":
        settings.update(MultiCompoundTransport=True, geometry=3, initialConditions=str(_DIR / "ic_spc.txt"),
                        trsptPath=str(_DIR / "pflotran.in"))
    return settings
