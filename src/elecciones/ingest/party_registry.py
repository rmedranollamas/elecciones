"""Unified table-driven party & coalition alias registry for Spanish elections (2015-2026).

Consolidates all party canonicalizers previously scattered across Infoelectoral `.DAT`,
BOE XMLs, Wikipedia poll/election tables, CIS #3584 sheets, Brújula 29N JSON, and
Stage 2 regional polls, while actively honoring ``PartiesCatalog.aliases``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

from elecciones.schemas import PartiesCatalog, SchemaValidationError

UNPROCLAIMED_2026_PARTIES: Final[frozenset[str]] = frozenset(
    {"CPM", "DO", "IE", "PAR", "PRC"}
)

NON_VOTE_LABELS: Final[frozenset[str]] = frozenset(
    {
        "n c",
        "nc",
        "n s",
        "ns",
        "no sabe",
        "no contesta",
        "no sabe no contesta",
        "ns nc",
        "ns/nc",
        "no votaria",
        "no votara",
        "abstencion",
        "voto nulo",
        "nulo",
        "otros no sabe",
        "ninguno",
        "ningun partido",
    }
)

BRUJULA_PARTY_MAP: Final[dict[str, str]] = {
    "PP": "PP",
    "PSOE": "PSOE",
    "VOX": "VOX",
    "SUMAR": "FA_FV",
    "FA": "FA",
    "PODEMOS": "PODEMOS",
    "SALF": "SALF",
    "ERC": "ERC",
    "JUNTS": "JUNTS",
    "BILDU": "EH_BILDU",
    "EH_BILDU": "EH_BILDU",
    "PNV": "PNV",
    "BNG": "BNG",
    "CC": "CCA",
    "CCA": "CCA",
    "UPN": "UPN_PP",
    "UPN_PP": "UPN_PP",
}

CIS_LABEL_TO_PARTY: Final[dict[str, str]] = {
    "psoe": "PSOE",
    "pp": "PP",
    "vox": "VOX",
    "frente amplio (cha-fa en aragon y comuns-fa en cataluna)": "FA",
    "frente amplio": "FA",
    "erc": "ERC",
    "erc-podemos**": "ERC",
    "eh bildu": "EH_BILDU",
    "eh-bildu": "EH_BILDU",
    "se acabo la fiesta": "SALF",
    "salf": "SALF",
    "podemos": "PODEMOS",
    "compromis: front valencia": "COMPROMIS_FV",
    "compromis front valencia": "COMPROMIS_FV",
    "adelante andalucia": "ADELANTE",
    "bng": "BNG",
    "junts": "JUNTS",
    "eaj-pnv": "PNV",
    "upc (unidad del pueblo canario)": "UPC",
    "upc": "UPC",
    "upn-pp": "UPN_PP",
    "pacma": "PACMA",
    "ara mes-front ampli": "ARA_MES",
    "ara mes": "ARA_MES",
    "coalicion canaria-municipalistas primero canarias": "CCA",
    "cc-municipalistas primero canarias": "CCA",
    "frente obrero": "FO",
    "alhora": "ALHORA",
    "falange espanola de las jons": "OTROS",
    "democracia 21": "OTROS",
    "soria ya": "SORIA_YA",
    "teruel existe": "TERUEL_EXISTE",
    "geroa bai": "GEROA_BAI",
    "escanos en blanco": "OTROS",
    "drago canarias verdes": "OTROS",
    "otro partido": "OTROS",
    "otros partidos": "OTROS",
    "en blanco": "BLANK",
    "alianca catalana": "AC",
    "cup": "CUP",
    "upl": "UPL",
    "izquierda espanola": "UNPROCLAIMED:IE",
    "coalicion por melilla": "UNPROCLAIMED:CPM",
    "democracia ourensana": "UNPROCLAIMED:DO",
    "partido aragones": "UNPROCLAIMED:PAR",
    "partido regionalista de cantabria": "UNPROCLAIMED:PRC",
    "por avila": "UNPROCLAIMED:XAV",
    "n.c.": "EXCLUDE",
    "n.s.": "EXCLUDE",
    "ns/nc": "EXCLUDE",
    "no votaria": "EXCLUDE",
    "voto nulo": "EXCLUDE",
    "abstencion": "EXCLUDE",
}

_NON_PARTY_HEADER_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "polling firm commissioner",
        "polling firm/commissioner",
        "fieldwork date",
        "sample size",
        "turnout",
        "lead",
        "n",
        "?",
        "other none",
        "other/ none",
        "other",
        "others",
        "blank",
        "undecided",
        "abstention",
        "seats",
        "escanos",
        "total",
        "none",
    }
)

_WIKI_HEADER_TABLE: Final[dict[str, str]] = {
    "pp": "PP",
    "partido popular": "PP",
    "psoe": "PSOE",
    "psc": "PSOE",
    "pse ee psoe": "PSOE",
    "pse ee": "PSOE",
    "psdeg psoe": "PSOE",
    "psdeg": "PSOE",
    "vox": "VOX",
    "fa": "FA",
    "frente amplio": "FA",
    "cha": "CHA",
    "fv": "COMPROMIS_FV",
    "front valencia": "COMPROMIS_FV",
    "salf": "SALF",
    "sumar": "SUMAR",
    "sumem per guanyar": "SUMAR",
    "podemos": "PODEMOS",
    "podem": "PODEMOS",
    "unidos podemos": "UP",
    "unidas podemos": "UP",
    "iu lv": "IU",
    "iu upec": "IU",
    "iu": "IU",
    "c s": "CS",
    "cs": "CS",
    "upyd": "UPYD",
    "mas pais": "MP",
    "errejon s party": "MP",
    "compromis": "COMPROMIS",
    "erc": "ERC",
    "erc catsi": "ERC",
    "erc sobiranistes": "ERC",
    "junts": "JUNTS",
    "jxcat": "JUNTS",
    "ciu": "JUNTS",
    "dil": "JUNTS",
    "cdc": "JUNTS",
    "pdecat": "JUNTS",
    "eh bildu": "EH_BILDU",
    "amaiur": "EH_BILDU",
    "bildu": "EH_BILDU",
    "pnv": "PNV",
    "eaj pnv": "PNV",
    "bng": "BNG",
    "cc": "CCA",
    "cca": "CCA",
    "cc nca": "CCA",
    "nca": "NC",
    "upn": "UPN",
    "upn pp": "UPN_PP",
    "na": "NA_SUMA",
    "cup": "CUP",
    "prc": "PRC",
    "pacma": "PACMA",
    "gbai": "GEROA_BAI",
    "geroa bai": "GEROA_BAI",
    "ara mes": "ARA_MES",
    "teruel existe": "TERUEL_EXISTE",
    "existe": "TERUEL_EXISTE",
    "ev": "TERUEL_EXISTE",
    "sy": "SORIA_YA",
    "upc": "UPC",
    "upl": "UPL",
    "alianca cat": "AC",
    "alianca catalana": "AC",
    "cpm": "CPM",
    "ie": "IE",
    "alhora": "ALHORA",
    "fo": "FO",
}


def fold_ascii(text: str) -> str:
    """Fold Unicode accents/diacritics to plain ASCII form."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def build_catalog_alias_map(catalog: PartiesCatalog) -> dict[str, str]:
    """Build case-folded, accent-stripped lookup map from ``PartiesCatalog.aliases``."""
    out: dict[str, str] = {}
    for party in catalog.parties:
        out[fold_ascii(party.id).lower()] = party.id
        out[fold_ascii(party.short_name).lower()] = party.id
        out[fold_ascii(party.name).lower()] = party.id
        for alias in party.aliases:
            key = re.sub(r"\s+", " ", fold_ascii(alias).lower().strip())
            if key and key not in out:
                out[key] = party.id
    return out


def canon_cis_label(raw_label: str) -> str:
    """Resolve CIS #3584 row label to canonical party ID, BLANK, EXCLUDE, or UNPROCLAIMED."""
    txt = fold_ascii(str(raw_label or "")).lower().strip()
    norm = re.sub(r"\s+", " ", txt)
    compact = re.sub(r"[^a-z0-9]+", " ", norm).strip()
    if norm in CIS_LABEL_TO_PARTY:
        return CIS_LABEL_TO_PARTY[norm]
    if compact in NON_VOTE_LABELS:
        return "EXCLUDE"
    if compact in CIS_LABEL_TO_PARTY:
        return CIS_LABEL_TO_PARTY[compact]
    return "OTROS"


def canon_brujula_party(raw_key: str) -> str | None:
    """Map Brújula 29N JSON party token to canonical ID."""
    key = fold_ascii(raw_key).upper().strip()
    return BRUJULA_PARTY_MAP.get(key)


def classify_boe_2026_candidacy(raw_name: str) -> str:
    """Classify a proclaimed 29-N BOE Congress list string to a canonical party ID."""
    up = fold_ascii(raw_name).upper().strip()
    up = re.sub(r"^\d+\.\s*", "", up)

    if "UPN-PP" in up or ("UNION DEL PUEBLO NAVARRO" in up and "PARTIDO POPULAR" in up):
        return "UPN_PP"
    if "COMPROMIS" in up and "FRONT VALENCIA" in up:
        return "COMPROMIS_FV"
    if "UNIDAD DEL PUEBLO CANARIO" in up or "(NC-BC, PODEMOS" in up or "UPC (" in up:
        return "UPC"
    if "ARA MES" in up or "ARAMES" in up:
        return "ARA_MES"
    if "ADELANTE ANDALUCIA" in up:
        return "ADELANTE"
    if "ALHORA" in up:
        return "ALHORA"
    if (
        "FRENTE AMPLIO" in up
        or "FRENTE AMPLIU" in up
        or "COMUNS-FRONT AMPLI" in up
        or "FRONTE AMPLA" in up
        or "FRONTE ZABALA" in up
    ):
        return "FA"
    if "PODEMOS" in up:
        return "PODEMOS"
    if "PARTIDO POPULAR" in up or "PARTIT POPULAR" in up or up.endswith("(PP)"):
        return "PP"
    if (
        "SOCIALISTA OBRERO ESPANOL" in up
        or "SOCIALISTES DE CATALUNYA" in up
        or "SOCIALISTA DE EUSKADI" in up
        or "SOCIALISTAS DE GALICIA" in up
        or "SOCIALISTA DE LAS ISLAS BALEARES" in up
        or "SOCIALISTA DE NAVARRA" in up
        or "(PSOE)" in up
        or "(PSC)" in up
        or "PSDEG-PSOE" in up
        or "PSIB-PSOE" in up
        or "PSN-PSOE" in up
    ):
        return "PSOE"
    if up == "VOX" or "(VOX)" in up or up.startswith("VOX "):
        return "VOX"
    if "SE ACABO LA FIESTA" in up or "(SALF)" in up:
        return "SALF"
    if "ESQUERRA REPUBLICANA DE CATALUNYA" in up or "(ERC)" in up:
        return "ERC"
    if "JUNTS PER CATALUNYA" in up or "(JXCAT)" in up or "(JUNTS)" in up:
        return "JUNTS"
    if "EUSKAL HERRIA BILDU" in up or "(EH BILDU)" in up:
        return "EH_BILDU"
    if "PARTIDO NACIONALISTA VASCO" in up or "(EAJ-PNV)" in up:
        return "PNV"
    if "GEROA BAI" in up or "(GBAI)" in up:
        return "GEROA_BAI"
    if "BLOQUE NACIONALISTA GALEGO" in up or "(BNG)" in up:
        return "BNG"
    if "COALICION CANARIA" in up or "CCA-1" in up or "MUNICIPALISTAS PRIMERO CANARIAS" in up:
        return "CCA"
    if "TERUEL EXISTE" in up:
        return "TERUEL_EXISTE"
    if "SORIA" in up and "YA" in up:
        return "SORIA_YA"
    if "PARTIDO ANIMALISTA" in up or "(PACMA)" in up:
        return "PACMA"
    if "FRENTE OBRERO" in up or "(FO)" in up:
        return "FO"
    return "OTROS"


def map_dat_candidacy_to_canonical(  # noqa: C901 — multi-election DAT coalition rules table
    election_id: str,
    cpro: str,
    siglas: str,
    denom: str,
    seats_won: int,
) -> str:
    """Map an Interior ``03*.DAT`` candidacy row onto canonical historical party IDs."""
    _ = seats_won
    s = fold_ascii(siglas).upper().strip()
    d = fold_ascii(denom).upper().strip()
    comb = f"{s} || {d}"

    if cpro == "31":
        if election_id in ("2019-04", "2019-11") and ("NA+" in s or "NAVARRA SUMA" in d):
            return "NA_SUMA"
        if "UPN" in s or "UNION DEL PUEBLO NAVARRO" in d:
            return "PP" if election_id in ("2015-12", "2016-06") else "UPN"

    if (
        "PARTIDO POPULAR" in d
        or "PARTIT POPULAR" in d
        or s in {"PP", "PP-PAR", "PP-FORO", "UPN-PP"}
        or s.startswith("PP-")
    ):
        return "PP"
    if (
        "PARTIDO SOCIALISTA" in d
        or "PARTIT DELS SOCIALISTES" in d
        or "PARTIDO DOS SOCIALISTAS" in d
        or s
        in {
            "PSOE",
            "PSC-PSOE",
            "PSC",
            "PSDEG-PSOE",
            "PSE-EE (PSOE)",
            "PSE-EE (PSO",
            "PSE-EE",
            "PSOE-NCA",
        }
        or s.startswith("PSOE")
    ):
        return "PSOE"
    if s == "VOX" or d == "VOX":
        return "VOX"
    s_norm = re.sub(r"[´`’]", "'", s)
    if (
        s_norm in {"C'S", "CS", "C S"}
        or "CIUDADANOS-PARTIDO" in d
        or "CIUDADANOS - PARTIDO" in d
        or "CIUDADANOS, PARTIDO" in d
        or "CIUDADANOS PARTIDO" in d
        or ("CIUTADANS" in d and "CENTRO DEMOCRATICO" not in d)
        or d == "CIUDADANOS"
    ):
        return "CS"

    if election_id == "2015-12":
        if "PODEMOS" in d or "EN COMU PODEM" in d or "EN MAREA" in d or "ES EL MOMENT" in d:
            return "PODEMOS"
        if "UNIDAD POPULAR" in d or "IZQUIERDA UNIDA" in d or "UNITAT POPULAR" in d or "UPEC" in s:
            return "IU"
        if "UNION PROGRESO Y DEMOCRACIA" in d or s == "UPYD":
            return "UPYD"
    else:
        if "MAS PAIS" in d or s.startswith("MAS PAIS"):
            return "MP"
        if (
            "MES COMPROMIS" in d
            or "COMPROMIS 2019" in d
            or s.startswith(("COMPROMIS", "MES COMPROM"))
        ):
            return "COMPROMIS"
        if election_id == "2019-04" and s == "EN MAREA":
            return "EN_MAREA"
        if (
            "UNIDOS PODEMOS" in d
            or "UNIDAS PODEMOS" in d
            or "EN COMU PODEM" in d
            or "EN COMUN-UNIDAS" in d
            or "A LA VALENCIANA" in d
            or (election_id == "2016-06" and "EN MAREA" in d)
            or "ELKARREKIN PODEMOS" in d
            or s.startswith(("PODEMOS", "ECP"))
        ):
            return "UP"

    if "ESQUERRA REPUBLICANA" in d or s.startswith("ERC"):
        return "ERC"
    if (
        "JUNTS" in d
        or "CONVERGENCIA DEMOCRATICA DE CATALUNYA" in d
        or "DEMOCRACIA I LLIBERTAT" in d
        or s in {"CDC", "DL", "JXCAT-JUNTS", "JXCAT"}
    ):
        return "JUNTS"
    if "EUSKAL HERRIA BILDU" in d or "BILDU" in s:
        return "EH_BILDU"
    if "NACIONALISTA VASCO" in d or s == "EAJ-PNV":
        return "PNV"
    if "BLOQUE NACIONALISTA GALEGO" in d or "BNG" in s or s == "NOS":
        return "BNG"
    if s in {"NC", "NCA"} or ("NUEVA CANARIAS" in d and "COALICION CANARIA" not in d):
        return "NC"
    if "COALICION CANARIA" in d or "NUEVA CANARIAS" in d or "CCA-PNC" in s or "NC-CCA" in s:
        return "CCA"
    if "PARTIDO REGIONALISTA DE CANTABRIA" in d or s == "PRC":
        return "PRC"
    if "CANDIDATURA D'UNITAT POPULAR" in d or "CUP-PR" in s:
        return "CUP"
    if "TERUEL EXISTE" in comb:
        return "TERUEL_EXISTE"
    if "PLATAFORMA DEL PUEBLO SORIANO" in d or "PPSO" in s:
        return "SORIA_YA"
    if "CHUNTA ARAGONESISTA" in d or s == "CHA":
        return "CHA"
    if "UNION DEL PUEBLO LEONES" in d or s == "UPL":
        return "UPL"
    if "POR AVILA" in d or s == "XAV":
        return "XAV"
    if (
        s in {"MES", "ARA-MES-ESQ", "MES-ESQUERR"}
        or "VEUS PROGRESSISTES" in d
        or "MES ESQUERRA" in d
    ):
        return "MES"
    if "EL PI" in s or "PROPOSTA PER LES ILLES" in d:
        return "EL_PI"
    if "UNIO.CAT" in s or "UNIO DEMOCRATICA DE CATALUNYA" in d:
        return "UNIO"
    if "FRONT REPUB" in s or "POBLE LLIURE" in d:
        return "FRONT_REPUB"
    if "COALICION POR MELILLA" in d or s == "CPM":
        return "CPM"
    if "DIGNIDAD Y LA CIUDADANIA" in d or s == "MDYC":
        return "MDYC"
    if "PACMA" in s or "ANIMALISTA" in d:
        return "PACMA"
    if "GEROA BAI" in comb:
        return "GEROA_BAI"
    if "FRENTE OBRERO" in comb:
        return "FO"

    if seats_won > 0:
        raise SchemaValidationError(
            f"Unmapped seat-winning candidacy in {election_id} cpro={cpro}: {comb}"
        )
    return "OTROS"


def map_boe_2023_party(header_label: str) -> str:
    """Map BOE-A-2023-18907 table header label onto canonical 2023 Congress party ID."""
    up = fold_ascii(header_label).upper().strip()
    rules: tuple[tuple[str, str], ...] = (
        ("PARTIDO POPULAR (PP)", "PP"),
        ("PARTIDO SOCIALISTA OBRERO ESPANOL (PSOE)", "PSOE"),
        ("PARTIT DELS SOCIALISTES DE CATALUNYA", "PSOE"),
        ("VOX", "VOX"),
        ("SUMAR", "SUMAR"),
        ("ESQUERRA REPUBLICANA DE CATALUNYA", "ERC"),
        ("JUNTS", "JUNTS"),
        ("EUSKAL HERRIA BILDU", "EH_BILDU"),
        ("EUZKO ALDERDI JELTZALEA", "PNV"),
        ("EAJ-PNV", "PNV"),
        ("BLOQUE NACIONALISTA GALEGO", "BNG"),
        ("(BNG)", "BNG"),
        ("COALICION CANARIA", "CCA"),
        ("(CCA)", "CCA"),
        ("UNION DEL PUEBLO NAVARRO", "UPN"),
        ("(UPN)", "UPN"),
        ("NUEVA CANARIAS", "NC"),
        ("(NC-BC)", "NC"),
        ("CANDIDATURA D'UNITAT POPULAR", "CUP"),
        ("(CUP-PR)", "CUP"),
        ("PARTIDO ANIMALISTA", "PACMA"),
        ("(PACMA)", "PACMA"),
        ("FRENTE OBRERO", "FO"),
        ("(FO)", "FO"),
        ("COALICION EXISTE", "TERUEL_EXISTE"),
        ("(EXISTE)", "TERUEL_EXISTE"),
        ("ADELANTE ANDALUCIA", "ADELANTE"),
        ("GEROA BAI", "GEROA_BAI"),
        ("UNION DEL PUEBLO LEONES", "UPL"),
        ("(UPL)", "UPL"),
        ("JAEN MERECE MAS", "JM"),
        ("(JM+)", "JM"),
        ("POR AVILA", "XAV"),
        ("(XAV)", "XAV"),
        ("PARTIT DEMOCRATA EUROPEU CATALA", "PDECAT"),
        ("(PDECAT", "PDECAT"),
    )
    for needle, target in rules:
        if needle in up:
            return target
    if "SORIA" in up and "YA" in up:
        return "SORIA_YA"
    return "OTROS"


def map_ep_2024_party(acronym_or_title: str) -> str:
    """Map 2024 European Parliament BOE column title to canonical party token."""
    up = fold_ascii(acronym_or_title).upper().strip()
    if up == "PP" or "PARTIDO POPULAR" in up:
        return "PP"
    if up == "PSOE" or "SOCIALISTA OBRERO ESPANOL" in up:
        return "PSOE"
    if up == "VOX":
        return "VOX"
    if "AHORA REPUBLICAS" in up:
        return "AHORA_REPUBLICAS"
    if "SUMAR" in up:
        return "SUMAR"
    if "SE ACABO LA FIESTA" in up or up == "SALF":
        return "SALF"
    if up == "PODEMOS":
        return "PODEMOS"
    if "JUNTS" in up:
        return "JUNTS"
    if "CEUS" in up or "EUROPA SOLIDARIA" in up:
        return "CEUS"
    if "PACMA" in up or "ANIMALISTA" in up:
        return "PACMA"
    if up == "CS" or "CIUDADANOS" in up:
        return "CS"
    if up == "FO" or "FRENTE OBRERO" in up:
        return "FO"
    if "EXISTE" in up:
        return "EXISTE"
    return "OTROS"


def map_regional_party_token(raw: str, title: str) -> str | None:  # noqa: C901 — regional election token lookup
    """Map Wikipedia 2024-2026 regional election row label to canonical token."""
    up = fold_ascii(raw).upper().strip()
    if not up or any(
        k in up
        for k in (
            "INVALID",
            "BLANK",
            "TOTAL",
            "REGISTERED",
            "TURNOUT",
            "SOURCE",
            "VALID VOTES",
            "ABSTENTION",
            "FOOTNOTE",
            "{{HIDDEN",
        )
    ):
        return None
    words = re.findall(r"[A-Z]+", up)
    if "PP" in words or "PEOPLE'S PARTY" in up:
        return "PP"
    if "PSOE" in up or "PSC" in up or "PSDEG" in up or "PSE" in up or "SOCIALIST" in up:
        return "PSOE"
    if "VOX" in up:
        return "VOX"
    if "SE ACABO" in up or "THE PARTY IS OVER" in up or "SALF" in up:
        return "SALF"
    if "ALIANCA" in up or "CATALAN ALLIANCE" in up or "ALIANZA CATALANA" in up:
        return "AC"
    if (
        "COMUNS" in up
        or "POR ANDALUCIA" in up
        or "FOR ANDALUSIA" in up
        or "PORA" in up
        or "UNIDAS POR EXTREMADURA" in up
        or "UNITED FOR EXTREMADURA" in up
        or "UXE" in up
    ):
        return "FA"
    if "CHUNTA ARAGONESISTA" in up or "CHA" in words:
        return "FA"
    if ("UNITED LEFT" in up or "IU" in words) and "PODEMOS" not in up:
        return "FA"
    if "SUMAR" in up:
        return "FA" if "2026" in title or "2025" in title else "SUMAR"
    if "WE CAN" in up or "PODEMOS" in up or "PODEM" in up:
        return "PODEMOS"
    if "ADELANTE" in up or up == "AA":
        return "ADELANTE"
    if "JUNTS" in up or "TOGETHER FOR CATALONIA" in up:
        return "JUNTS"
    if "ERC" in words or "REPUBLICAN LEFT OF CATALONIA" in up:
        return "ERC"
    if "CUP" in words or "POPULAR UNITY CANDIDACY" in up:
        return "CUP"
    if "BILDU" in up:
        return "EH_BILDU"
    if "PNV" in up or "BASQUE NATIONALIST" in up:
        return "PNV"
    if "BNG" in up or "GALICIAN NATIONALIST" in up:
        return "BNG"
    if (
        "TERUEL EXISTE" in up
        or "ARAGON EXISTE" in up
        or "EXISTS COALITION" in up
        or up in {"EXISTE", "EXISTS"}
    ):
        return "TERUEL_EXISTE"
    if ("SORIA" in up and ("YA" in up or "NOW" in up)) or up == "SY" or "(SY)" in up:
        return "SORIA_YA"
    if up == "UPL" or "LEONESE PEOPLE" in up:
        return "UPL"
    if "OURENSAN" in up or up == "DO":
        return "DO"
    if "FOR AVILA" in up or up == "XAV":
        return "XAV"
    if "ARAGONESE PARTY" in up or up == "PAR":
        return "PAR"
    if "PACMA" in up or "ANIMALIST" in up:
        return "PACMA"
    return "OTROS"


def normalize_header_party(
    raw_header: str,
    *,
    context: str = "national",
    catalog: PartiesCatalog | None = None,
) -> str | None:
    """Map a Wikipedia table column title to canonical party ID (or None if non-party)."""
    clean = re.sub(
        r"\[\s*(?:(?:note|nb|lower-alpha|upper-alpha|lower-roman|n\.?b\.?)\s+)?[a-zA-Z0-9-]+\s*\]",
        "",
        raw_header,
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"\s+", " ", clean).strip()
    low = fold_ascii(clean).lower()
    if not low or low in _NON_PARTY_HEADER_TOKENS:
        return None
    if any(
        tok in low
        for tok in (
            "polling firm",
            "fieldwork",
            "sample size",
            "undecided",
            "abstention",
            "blank",
        )
    ):
        return None

    compact = re.sub(r"[^a-z0-9]+", " ", low).strip()
    if compact in _NON_PARTY_HEADER_TOKENS:
        return None
    if compact in _WIKI_HEADER_TABLE:
        return _WIKI_HEADER_TABLE[compact]
    if "adelante andalucia" in compact:
        return "ADELANTE"
    if context == "subnational" and clean.upper() == "FA":
        return "FA"
    if catalog is not None:
        alias_map = build_catalog_alias_map(catalog)
        if low in alias_map:
            return alias_map[low]
        if compact in alias_map:
            return alias_map[compact]
    return re.sub(r"[^A-Z0-9_]", "_", clean.upper()).strip("_") or None


def resolve_party(
    raw_name: str,
    *,
    source: str = "generic",
    election_id: str = "2026-11",
    scope_type: str = "national",
    scope_code: str = "",
    denom: str = "",
    seats_won: int = 0,
    catalog: PartiesCatalog | None = None,
) -> str | None:
    """Unified dispatcher across every upstream election/poll source."""
    if source == "boe_2026":
        return classify_boe_2026_candidacy(raw_name)
    if source == "dat":
        return map_dat_candidacy_to_canonical(election_id, scope_code, raw_name, denom, seats_won)
    if source == "boe_2023":
        return map_boe_2023_party(raw_name)
    if source == "ep_2024":
        return map_ep_2024_party(raw_name)
    if source == "wiki_regional_election":
        return map_regional_party_token(raw_name, denom)
    if source in {"wiki_national", "wiki_subnational"}:
        ctx = (
            "subnational"
            if source == "wiki_subnational" or scope_type != "national"
            else "national"
        )
        return normalize_header_party(raw_name, context=ctx, catalog=catalog)
    if source == "cis":
        return canon_cis_label(raw_name)
    if source == "brujula":
        return canon_brujula_party(raw_name)
    if catalog is not None:
        alias_map = build_catalog_alias_map(catalog)
        key = re.sub(r"\s+", " ", fold_ascii(raw_name).lower().strip())
        if key in alias_map:
            return alias_map[key]
    return normalize_header_party(raw_name, context="national", catalog=catalog)


__all__ = [
    "BRUJULA_PARTY_MAP",
    "CIS_LABEL_TO_PARTY",
    "NON_VOTE_LABELS",
    "UNPROCLAIMED_2026_PARTIES",
    "build_catalog_alias_map",
    "canon_brujula_party",
    "canon_cis_label",
    "classify_boe_2026_candidacy",
    "fold_ascii",
    "map_boe_2023_party",
    "map_dat_candidacy_to_canonical",
    "map_ep_2024_party",
    "map_regional_party_token",
    "normalize_header_party",
    "resolve_party",
]
