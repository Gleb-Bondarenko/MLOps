from pathlib import Path

import pytest

from hte_lab.reagents import ROLES, Reagent, ReagentCatalog

pytestmark = pytest.mark.unit


@pytest.fixture
def catalog() -> ReagentCatalog:
    return ReagentCatalog.default()


def test_default_catalog_matches_the_screen(catalog: ReagentCatalog) -> None:
    sizes = {role: len(catalog.names(role)) for role in ROLES}
    assert sizes == {"aryl_halide": 15, "ligand": 4, "base": 3, "additive": 23}
    assert len(catalog) == 45


def test_get_returns_reagent_with_smiles(catalog: ReagentCatalog) -> None:
    reagent = catalog.get("base", "MTBD")
    assert reagent == Reagent(role="base", name="MTBD", smiles="CN1CCCN2CCCN=C12")


def test_names_keep_catalog_order(catalog: ReagentCatalog) -> None:
    assert catalog.names("ligand") == [
        "XPhos",
        "t-BuXPhos",
        "t-BuBrettPhos",
        "AdBrettPhos",
    ]


def test_unknown_reagent(catalog: ReagentCatalog) -> None:
    with pytest.raises(KeyError):
        catalog.get("ligand", "SPhos")


def test_unknown_role(catalog: ReagentCatalog) -> None:
    with pytest.raises(KeyError):
        catalog.names("solvent")


def test_rejects_duplicate_reagent() -> None:
    reagent = Reagent(role="base", name="MTBD", smiles="CN1CCCN2CCCN=C12")
    with pytest.raises(ValueError, match="duplicate"):
        ReagentCatalog([reagent, reagent])


def test_rejects_unknown_role() -> None:
    with pytest.raises(ValueError, match="unknown role"):
        ReagentCatalog([Reagent(role="solvent", name="toluene", smiles="Cc1ccccc1")])


def test_rejects_missing_smiles() -> None:
    with pytest.raises(ValueError):
        ReagentCatalog([Reagent(role="base", name="MTBD", smiles="")])


def test_from_csv(tmp_path: Path) -> None:
    path = tmp_path / "reagents.csv"
    path.write_text(
        "role,name,smiles\n"
        "ligand,XPhos,CC\n"
        'additive,"3,5-dimethylisoxazole",Cc1onc(C)c1\n',
        encoding="utf-8",
    )
    catalog = ReagentCatalog.from_csv(path)
    assert len(catalog) == 2
    assert catalog.get("additive", "3,5-dimethylisoxazole").smiles == "Cc1onc(C)c1"


@pytest.mark.parametrize("name", ["xphos", "  XPhos ", "XPHOS"])
def test_get_ignores_case_and_whitespace(catalog: ReagentCatalog, name: str) -> None:
    assert catalog.get("ligand", name).name == "XPhos"


def test_rejects_names_differing_only_in_case() -> None:
    reagents = [
        Reagent(role="ligand", name="XPhos", smiles="CC"),
        Reagent(role="ligand", name="xphos", smiles="CC"),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        ReagentCatalog(reagents)
