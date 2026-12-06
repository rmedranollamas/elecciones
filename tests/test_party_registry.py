"""Behavioral tests for canonical party & coalition registry across Spanish sources."""

from __future__ import annotations

import pytest

from elecciones.ingest.party_registry import (
    build_catalog_alias_map,
    canon_brujula_party,
    canon_cis_label,
    classify_boe_2026_candidacy,
    map_boe_2023_party,
    map_dat_candidacy_to_canonical,
    map_ep_2024_party,
    map_regional_party_token,
    normalize_header_party,
    resolve_party,
)
from elecciones.schemas import (
    PartiesCatalog,
    PartySpec,
    SchemaValidationError,
    load_parties_catalog,
)


def test_cis_and_brujula_label_canonicalizers() -> None:
    assert canon_cis_label("Frente Amplio") == "FA"
    assert canon_cis_label("Compromis: Front Valencia!") == "COMPROMIS_FV"
    assert canon_cis_label("No sabe / No contesta") == "EXCLUDE"
    assert canon_cis_label("N.S.") == "EXCLUDE"
    assert canon_cis_label("En blanco") == "BLANK"
    assert canon_cis_label("Unknown Micro List") == "OTROS"

    assert canon_brujula_party("Sumar") == "FA_FV"
    assert canon_brujula_party("Bildu") == "EH_BILDU"
    assert canon_brujula_party("UPN") == "UPN_PP"
    assert canon_brujula_party("UNKNOWN_LIST") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1. UPN-PP", "UPN_PP"),
        ("Compromís-Front Valencià", "COMPROMIS_FV"),
        ("UPC (NC-BC, Podemos)", "UPC"),
        ("ARA MÉS", "ARA_MES"),
        ("Adelante Andalucía", "ADELANTE"),
        ("ALHORA", "ALHORA"),
        ("Frente Amplio", "FA"),
        ("Podemos", "PODEMOS"),
        ("Partido Popular (PP)", "PP"),
        ("PSC (PSC)", "PSOE"),
        ("VOX", "VOX"),
        ("Se Acabó La Fiesta (SALF)", "SALF"),
        ("Esquerra Republicana de Catalunya (ERC)", "ERC"),
        ("Junts per Catalunya (JUNTS)", "JUNTS"),
        ("Euskal Herria Bildu (EH BILDU)", "EH_BILDU"),
        ("EAJ-PNV (EAJ-PNV)", "PNV"),
        ("Geroa Bai (GBAI)", "GEROA_BAI"),
        ("Bloque Nacionalista Galego (BNG)", "BNG"),
        ("Coalición Canaria (CCA)", "CCA"),
        ("Teruel Existe", "TERUEL_EXISTE"),
        ("Soria YA", "SORIA_YA"),
        ("Partido Animalista (PACMA)", "PACMA"),
        ("Frente Obrero (FO)", "FO"),
        ("Partido Inventado", "OTROS"),
    ],
)
def test_classify_boe_2026_candidacy_covers_all_canonical_lists(raw: str, expected: str) -> None:
    assert classify_boe_2026_candidacy(raw) == expected


def test_dat_candidacy_mappings_historical_special_cases() -> None:
    # Navarra mergers (NA+ in 2019, UPN+PP in 2015/2016 vs standalone UPN in 2023)
    assert map_dat_candidacy_to_canonical("2019-04", "31", "NA+", "Navarra Suma", 2) == "NA_SUMA"
    assert map_dat_candidacy_to_canonical("2019-11", "31", "NA+", "Navarra Suma", 2) == "NA_SUMA"
    assert map_dat_candidacy_to_canonical("2015-12", "31", "UPN-PP", "UPN-PP", 2) == "PP"
    assert (
        map_dat_candidacy_to_canonical("2023-07", "31", "UPN", "Unión del Pueblo Navarro", 1)
        == "UPN"
    )

    # 2015-12 Podemos / IU / UPyD split before 2016 Unidos Podemos merger
    assert (
        map_dat_candidacy_to_canonical("2015-12", "08", "EN COMU", "En Comú Podem", 12) == "PODEMOS"
    )
    assert map_dat_candidacy_to_canonical("2015-12", "28", "IU-UPEC", "Unidad Popular", 2) == "IU"
    assert (
        map_dat_candidacy_to_canonical("2015-12", "28", "UPYD", "Unión Progreso y Democracia", 0)
        == "UPYD"
    )

    # VOX, Ciudadanos, and post-2015 coalitions
    assert map_dat_candidacy_to_canonical("2019-11", "28", "VOX", "VOX", 7) == "VOX"
    assert map_dat_candidacy_to_canonical("2019-04", "28", "C's", "Ciudadanos-Partido", 8) == "CS"
    assert map_dat_candidacy_to_canonical("2016-06", "28", "PP-PAR", "PP", 1) == "PP"
    assert map_dat_candidacy_to_canonical("2019-11", "33", "PP-FORO", "PP-Foro", 2) == "PP"
    assert (
        map_dat_candidacy_to_canonical("2019-04", "46", "COMPROMIS 2019", "Compromís", 1)
        == "COMPROMIS"
    )
    assert map_dat_candidacy_to_canonical("2019-11", "28", "MAS PAIS", "Más País", 2) == "MP"
    assert map_dat_candidacy_to_canonical("2019-04", "15", "EN MAREA", "En Marea", 0) == "EN_MAREA"

    # Territorial lists and 0-seat OTROS fallback vs seat-winning validation error
    for siglas, denom, exp in (
        ("ERC", "Esquerra Republicana", "ERC"),
        ("CDC", "Convergencia Democratica de Catalunya", "JUNTS"),
        ("EH BILDU", "Euskal Herria Bildu", "EH_BILDU"),
        ("EAJ-PNV", "Partido Nacionalista Vasco", "PNV"),
        ("BNG", "Bloque Nacionalista Galego", "BNG"),
        ("NC", "Nueva Canarias", "NC"),
        ("CCA-PNC", "Coalicion Canaria", "CCA"),
        ("PRC", "Partido Regionalista de Cantabria", "PRC"),
        ("CUP-PR", "Candidatura d'Unitat Popular", "CUP"),
        ("TE", "Teruel Existe", "TERUEL_EXISTE"),
        ("PPSO", "Plataforma del Pueblo Soriano", "SORIA_YA"),
        ("CHA", "Chunta Aragonesista", "CHA"),
        ("UPL", "Union del Pueblo Leones", "UPL"),
        ("XAV", "Por Avila", "XAV"),
        ("MES", "Mes Esquerra", "MES"),
        ("EL PI", "Proposta per les Illes", "EL_PI"),
        ("UNIO.CAT", "Unio Democratica de Catalunya", "UNIO"),
        ("FRONT REPUB", "Poble Lliure", "FRONT_REPUB"),
        ("CPM", "Coalicion por Melilla", "CPM"),
        ("MDYC", "Movimiento por la Dignidad y la Ciudadania", "MDYC"),
        ("PACMA", "Partido Animalista", "PACMA"),
        ("GBAI", "Geroa Bai", "GEROA_BAI"),
        ("FO", "Frente Obrero", "FO"),
    ):
        assert map_dat_candidacy_to_canonical("2019-11", "08", siglas, denom, 0) == exp

    assert map_dat_candidacy_to_canonical("2019-11", "08", "MICRO", "Micro Partido", 0) == "OTROS"
    with pytest.raises(SchemaValidationError, match="Unmapped seat-winning"):
        map_dat_candidacy_to_canonical("2019-11", "08", "FANTASMA", "Fantasma", 1)


def test_boe_2023_ep_2024_and_regional_election_party_maps() -> None:
    for raw, exp in (
        ("PARTIDO POPULAR (PP)", "PP"),
        ("SUMAR", "SUMAR"),
        ("SORIA YA", "SORIA_YA"),
        ("POR AVILA (XAV)", "XAV"),
        ("OTHER LIST", "OTROS"),
    ):
        assert map_boe_2023_party(raw) == exp

    for raw, exp in (
        ("PP", "PP"),
        ("AHORA REPUBLICAS", "AHORA_REPUBLICAS"),
        ("SUMAR", "SUMAR"),
        ("SE ACABO LA FIESTA", "SALF"),
        ("PODEMOS", "PODEMOS"),
        ("CEUS", "CEUS"),
        ("PACMA", "PACMA"),
        ("CIUDADANOS", "CS"),
        ("FO", "FO"),
        ("EXISTE", "EXISTE"),
        ("LISTA LOCAL", "OTROS"),
    ):
        assert map_ep_2024_party(raw) == exp

    assert map_regional_party_token("Total", "2024 Basque") is None
    for raw, title, exp in (
        ("PP", "2024", "PP"),
        ("PSOE", "2024", "PSOE"),
        ("VOX", "2024", "VOX"),
        ("SALF", "2024", "SALF"),
        ("Aliança Catalana", "2024", "AC"),
        ("CHA", "2026", "FA"),
        ("United Left", "2024", "FA"),
        ("Por Andalucía", "2026 Andalusian", "FA"),
        ("Sumar", "2026 Aragonese", "FA"),
        ("Sumar", "2024 Basque", "SUMAR"),
        ("Podemos", "2024", "PODEMOS"),
        ("Adelante", "2026", "ADELANTE"),
        ("Junts", "2024", "JUNTS"),
        ("ERC", "2024 Catalan", "ERC"),
        ("CUP", "2024", "CUP"),
        ("EH Bildu", "2024", "EH_BILDU"),
        ("EAJ-PNV", "2024", "PNV"),
        ("BNG", "2024 Galician", "BNG"),
        ("Teruel Existe", "2026", "TERUEL_EXISTE"),
        ("Soria YA", "2026", "SORIA_YA"),
        ("UPL", "2026", "UPL"),
        ("DO", "2024 Galician", "DO"),
        ("XAV", "2026", "XAV"),
        ("PAR", "2026", "PAR"),
        ("PACMA", "2024", "PACMA"),
        ("Unknown Minor", "2024", "OTROS"),
    ):
        assert map_regional_party_token(raw, title) == exp


def test_normalize_header_party_catalog_aliases_and_resolve_party() -> None:
    catalog = load_parties_catalog()
    alias_map = build_catalog_alias_map(catalog)
    assert alias_map["pp"] == "PP"
    assert alias_map["partit popular"] == "PP"

    # Non-party header columns excluded cleanly
    assert normalize_header_party("Polling firm (2026)") is None
    assert normalize_header_party("Other / None") is None
    assert normalize_header_party("Undecided (%)") is None

    # Subnational & Adelante Andalucía & PartiesCatalog.aliases fallback
    assert normalize_header_party("Adelante Andalucía (2021)") == "ADELANTE"
    assert normalize_header_party("FA", context="subnational") == "FA"
    assert normalize_header_party("Frente Amplio-Fronte Ampla", catalog=catalog) == "FA"

    from elecciones.schemas import ALL_CPROS

    custom_catalog = PartiesCatalog(
        parties=(
            PartySpec(
                id="TEST_P",
                name="Test Party",
                short_name="Test",
                color="#112233",
                national_group="OTROS",
                bloc="other",
                boe_mask_2026={c: 1 for c in ALL_CPROS},
                aliases=("Custom Alias",),
            ),
        ),
        election_date="2026-11-29",
        boe_source="test",
    )
    assert normalize_header_party("Custom Alias", catalog=custom_catalog) == "TEST_P"
    assert normalize_header_party("Custom Alias!", catalog=custom_catalog) == "TEST_P"

    # Unified resolve_party dispatcher across all upstream sources
    assert resolve_party("Partido Popular (PP)", source="boe_2026") == "PP"
    assert resolve_party("PSOE", source="dat", election_id="2023-07", scope_code="28") == "PSOE"
    assert resolve_party("VOX", source="boe_2023") == "VOX"
    assert resolve_party("SALF", source="ep_2024") == "SALF"
    assert resolve_party("ERC", source="wiki_regional_election", denom="2024 Catalan") == "ERC"
    assert resolve_party("FA", source="wiki_subnational", scope_type="ccaa") == "FA"
    assert resolve_party("PP", source="wiki_national", catalog=catalog) == "PP"
    assert resolve_party("Frente Amplio", source="cis") == "FA"
    assert resolve_party("PP", source="brujula") == "PP"
    assert resolve_party("Partit Popular", catalog=catalog) == "PP"
    assert resolve_party("Unlisted Micro", catalog=catalog) == "UNLISTED_MICRO"
