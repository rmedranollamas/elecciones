"""Official election result & BOE metadata builders for Spain (2015–2026).

Builds and validates:
- ``data/metadata/constituencies_2026.json`` (BOE-A-2026-20742 + 23-J Cuadro I)
- ``data/metadata/parties_2026.json`` (BOE-A-2026-23103 + corr. BOE-A-2026-23383)
- ``data/elections/congress_{2015_12,2016_06,2019_04,2019_11,2023_07}.csv``
- ``data/elections/europarl_2024_06.csv`` (BOE-A-2024-13092 + errata BOE-A-2024-15344)
- ``data/elections/regional_2024_2026.csv`` (2024–2026 CCAA & provincial results)
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import unicodedata
import urllib.parse
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import defusedxml.ElementTree as ET
import httpx

from elecciones.config import (
    CONGRESS_TOTAL_SEATS,
    atomic_write_bytes,
    atomic_write_text,
    get_elections_dir,
    get_metadata_dir,
    get_raw_cache_dir,
    make_http_client,
    stream_download_bytes,
)
from elecciones.ingest.party_registry import (
    classify_boe_2026_candidacy as _classify_boe_2026_candidacy,
)
from elecciones.ingest.party_registry import (
    map_boe_2023_party as _map_boe_2023_party,
)
from elecciones.ingest.party_registry import (
    map_dat_candidacy_to_canonical as _map_dat_candidacy_to_canonical,
)
from elecciones.ingest.party_registry import (
    map_ep_2024_party as _map_ep_2024_party,
)
from elecciones.ingest.party_registry import (
    map_regional_party_token as _map_regional_party_token,
)
from elecciones.schemas import (
    ALL_CPROS,
    AUTONOMOUS_CITY_CPROS,
    ConstituenciesCatalog,
    Constituency,
    ConstituencyElectionResult,
    DistrictType,
    PartiesCatalog,
    PartySpec,
    SchemaValidationError,
    SenateSpec,
    SubdistrictSenateSpec,
    load_constituencies_catalog,
    load_parties_catalog,
)

# ---------------------------------------------------------------------------
# Authoritative URLs & statutory fallback tables
# ---------------------------------------------------------------------------

BOE_URLS: Final[dict[str, str]] = {
    "boe_2026_convocatoria.xml": "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2026-20742",
    "boe_2026_candidaturas.xml": "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2026-23103",
    "boe_2026_cand_corr.xml": "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2026-23383",
    "boe_2023_07.xml": "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2023-18907",
    "boe_2023_07.pdf": "https://www.boe.es/boe/dias/2023/09/01/pdfs/BOE-A-2023-18907.pdf",
    "boe_2024_ep.xml": "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2024-13092",
    "boe_2024_ep_errata.xml": "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2024-15344",
}

_INFOELECTORAL_COMMIT: Final[str] = "c5d565178574a6b6e5b7b509265a9c45d804751b"
INFOELECTORAL_DAT_URLS: Final[dict[str, str]] = {
    "02201512": (
        f"https://raw.githubusercontent.com/JaimeObregon/infoelectoral/{_INFOELECTORAL_COMMIT}/"
        "archivos/02_201512_1.zip"
    ),
    "02201606": (
        f"https://raw.githubusercontent.com/JaimeObregon/infoelectoral/{_INFOELECTORAL_COMMIT}/"
        "archivos/02_201606_1.zip"
    ),
    "02201904": (
        f"https://raw.githubusercontent.com/JaimeObregon/infoelectoral/{_INFOELECTORAL_COMMIT}/"
        "archivos/02_201904_1.zip"
    ),
    "02201911": (
        f"https://raw.githubusercontent.com/JaimeObregon/infoelectoral/{_INFOELECTORAL_COMMIT}/"
        "archivos/02_201911_1.zip"
    ),
}

RTVE_CONGRESS_2026_INDEX_URL: Final[str] = (
    "https://resultados-elecciones.rtve.es/generales/2026/congreso/"
)
RTVE_CONGRESS_2026_MAPA_URL: Final[str] = (
    "https://resultados-elecciones.rtve.es/datos/congreso/2026/11/mapa/2026-mapa.json"
)
RTVE_CONGRESS_2026_PARTICIPACION_BASE: Final[str] = (
    "https://resultados-elecciones.rtve.es/datos/congreso/2026/11/participacion"
)

WIKI_REGIONAL_TITLES: Final[tuple[str, ...]] = (
    "2024 Galician regional election",
    "2024 Basque regional election",
    "2024 Catalan regional election",
    "2025 Extremaduran regional election",
    "2026 Aragonese regional election",
    "2026 Castilian-Leonese regional election",
    "2026 Andalusian regional election",
)

CCAA_NAMES: Final[dict[str, str]] = {
    "01": "Andalucía",
    "02": "Aragón",
    "03": "Principado de Asturias",
    "04": "Illes Balears",
    "05": "Canarias",
    "06": "Cantabria",
    "07": "Castilla y León",
    "08": "Castilla-La Mancha",
    "09": "Cataluña",
    "10": "Comunitat Valenciana",
    "11": "Extremadura",
    "12": "Galicia",
    "13": "Comunidad de Madrid",
    "14": "Región de Murcia",
    "15": "Comunidad Foral de Navarra",
    "16": "País Vasco",
    "17": "La Rioja",
    "18": "Ceuta",
    "19": "Melilla",
}

# Canonical 52 constituencies:
# (cpro, name, short_name, codauto, seats_2015, seats_2016, seats_2019, seats_2023,
#  cartogram_row, cartogram_col)
PROVINCE_SPECS: Final[tuple[tuple[str, str, str, str, int, int, int, int, int, int], ...]] = (
    ("01", "Araba/Álava", "Álava", "16", 4, 4, 4, 4, 1, 5),
    ("02", "Albacete", "Albacete", "08", 4, 4, 4, 4, 5, 5),
    ("03", "Alicante/Alacant", "Alicante", "10", 12, 12, 12, 12, 5, 7),
    ("04", "Almería", "Almería", "01", 6, 6, 6, 6, 7, 6),
    ("05", "Ávila", "Ávila", "07", 3, 3, 3, 3, 3, 3),
    ("06", "Badajoz", "Badajoz", "11", 6, 6, 6, 5, 5, 2),
    ("07", "Illes Balears", "Illes Balears", "04", 8, 8, 8, 8, 3, 9),
    ("08", "Barcelona", "Barcelona", "09", 31, 31, 32, 32, 1, 9),
    ("09", "Burgos", "Burgos", "07", 4, 4, 4, 4, 1, 4),
    ("10", "Cáceres", "Cáceres", "11", 4, 4, 4, 4, 4, 2),
    ("11", "Cádiz", "Cádiz", "01", 9, 9, 9, 9, 7, 3),
    ("12", "Castellón/Castelló", "Castellón", "10", 5, 5, 5, 5, 3, 7),
    ("13", "Ciudad Real", "C. Real", "08", 5, 5, 5, 5, 5, 4),
    ("14", "Córdoba", "Córdoba", "01", 6, 6, 6, 6, 6, 4),
    ("15", "A Coruña", "A Coruña", "12", 8, 8, 8, 8, 0, 0),
    ("16", "Cuenca", "Cuenca", "08", 3, 3, 3, 3, 4, 5),
    ("17", "Girona", "Girona", "09", 6, 6, 6, 6, 0, 9),
    ("18", "Granada", "Granada", "01", 7, 7, 7, 7, 7, 5),
    ("19", "Guadalajara", "Guadalajara", "08", 3, 3, 3, 3, 3, 5),
    ("20", "Gipuzkoa", "Gipuzkoa", "16", 6, 6, 6, 6, 0, 5),
    ("21", "Huelva", "Huelva", "01", 5, 5, 5, 5, 6, 2),
    ("22", "Huesca", "Huesca", "02", 3, 3, 3, 3, 0, 7),
    ("23", "Jaén", "Jaén", "01", 5, 5, 5, 5, 6, 5),
    ("24", "León", "León", "07", 5, 4, 4, 4, 1, 2),
    ("25", "Lleida", "Lleida", "09", 4, 4, 4, 4, 1, 8),
    ("26", "La Rioja", "La Rioja", "17", 4, 4, 4, 4, 1, 6),
    ("27", "Lugo", "Lugo", "12", 4, 4, 4, 4, 0, 1),
    ("28", "Madrid", "Madrid", "13", 36, 36, 37, 37, 3, 4),
    ("29", "Málaga", "Málaga", "01", 11, 11, 11, 11, 7, 4),
    ("30", "Murcia", "Murcia", "14", 10, 10, 10, 10, 6, 6),
    ("31", "Navarra", "Navarra", "15", 5, 5, 5, 5, 0, 6),
    ("32", "Ourense", "Ourense", "12", 4, 4, 4, 4, 1, 1),
    ("33", "Asturias", "Asturias", "03", 8, 8, 7, 7, 0, 2),
    ("34", "Palencia", "Palencia", "07", 3, 3, 3, 3, 1, 3),
    ("35", "Las Palmas", "Las Palmas", "05", 8, 8, 8, 8, 8, 1),
    ("36", "Pontevedra", "Pontevedra", "12", 7, 7, 7, 7, 1, 0),
    ("37", "Salamanca", "Salamanca", "07", 4, 4, 4, 4, 3, 2),
    ("38", "Santa Cruz de Tenerife", "S. C. Tenerife", "05", 7, 7, 7, 7, 8, 0),
    ("39", "Cantabria", "Cantabria", "06", 5, 5, 5, 5, 0, 3),
    ("40", "Segovia", "Segovia", "07", 3, 3, 3, 3, 2, 4),
    ("41", "Sevilla", "Sevilla", "01", 12, 12, 12, 12, 6, 3),
    ("42", "Soria", "Soria", "07", 2, 2, 2, 2, 2, 5),
    ("43", "Tarragona", "Tarragona", "09", 6, 6, 6, 6, 2, 8),
    ("44", "Teruel", "Teruel", "02", 3, 3, 3, 3, 2, 7),
    ("45", "Toledo", "Toledo", "08", 6, 6, 6, 6, 4, 4),
    ("46", "Valencia/València", "Valencia", "10", 15, 16, 15, 16, 4, 7),
    ("47", "Valladolid", "Valladolid", "07", 5, 5, 5, 5, 2, 3),
    ("48", "Bizkaia", "Bizkaia", "16", 8, 8, 8, 8, 0, 4),
    ("49", "Zamora", "Zamora", "07", 3, 3, 3, 3, 2, 2),
    ("50", "Zaragoza", "Zaragoza", "02", 7, 7, 7, 7, 1, 7),
    ("51", "Ceuta", "Ceuta", "18", 1, 1, 1, 1, 8, 7),
    ("52", "Melilla", "Melilla", "19", 1, 1, 1, 1, 8, 8),
)

INSULAR_SENATE: Final[dict[str, dict[str, Any]]] = {
    "07": {
        "direct_seats": 5,
        "max_votes_per_ballot": 2,
        "subdistricts": [
            {"id": "07-MALLORCA", "name": "Mallorca", "direct_seats": 3, "max_votes_per_ballot": 2},
            {"id": "07-MENORCA", "name": "Menorca", "direct_seats": 1, "max_votes_per_ballot": 1},
            {
                "id": "07-IBIZA_FORMENTERA",
                "name": "Ibiza-Formentera",
                "direct_seats": 1,
                "max_votes_per_ballot": 1,
            },
        ],
    },
    "35": {
        "direct_seats": 5,
        "max_votes_per_ballot": 2,
        "subdistricts": [
            {
                "id": "35-GRAN_CANARIA",
                "name": "Gran Canaria",
                "direct_seats": 3,
                "max_votes_per_ballot": 2,
            },
            {
                "id": "35-FUERTEVENTURA",
                "name": "Fuerteventura",
                "direct_seats": 1,
                "max_votes_per_ballot": 1,
            },
            {
                "id": "35-LANZAROTE",
                "name": "Lanzarote",
                "direct_seats": 1,
                "max_votes_per_ballot": 1,
            },
        ],
    },
    "38": {
        "direct_seats": 6,
        "max_votes_per_ballot": 2,
        "subdistricts": [
            {"id": "38-TENERIFE", "name": "Tenerife", "direct_seats": 3, "max_votes_per_ballot": 2},
            {"id": "38-LA_PALMA", "name": "La Palma", "direct_seats": 1, "max_votes_per_ballot": 1},
            {
                "id": "38-LA_GOMERA",
                "name": "La Gomera",
                "direct_seats": 1,
                "max_votes_per_ballot": 1,
            },
            {
                "id": "38-EL_HIERRO",
                "name": "El Hierro",
                "direct_seats": 1,
                "max_votes_per_ballot": 1,
            },
        ],
    },
}

SPANISH_NUMBER_WORDS: Final[dict[str, int]] = {
    "uno": 1,
    "una": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
    "once": 11,
    "doce": 12,
    "trece": 13,
    "catorce": 14,
    "quince": 15,
    "dieciseis": 16,
    "dieciseis.": 16,
    "diecisiete": 17,
    "dieciocho": 18,
    "diecinueve": 19,
    "veinte": 20,
    "veintiuno": 21,
    "veintidos": 22,
    "veintitres": 23,
    "veinticuatro": 24,
    "veinticinco": 25,
    "veintiseis": 26,
    "veintisiete": 27,
    "veintiocho": 28,
    "veintinueve": 29,
    "treinta": 30,
    "treinta y uno": 31,
    "treinta y dos": 32,
    "treinta y tres": 33,
    "treinta y cuatro": 34,
    "treinta y cinco": 35,
    "treinta y seis": 36,
    "treinta y siete": 37,
    "treinta y ocho": 38,
    "treinta y nueve": 39,
    "cuarenta": 40,
    "cuarenta y uno": 41,
    "cuarenta y dos": 42,
    "cuarenta y tres": 43,
    "cuarenta y cuatro": 44,
    "cuarenta y cinco": 45,
    "cuarenta y seis": 46,
    "cuarenta y siete": 47,
    "cuarenta y ocho": 48,
    "cuarenta y nueve": 49,
    "cincuenta": 50,
}


def strip_accents(text: str) -> str:
    """Fold Unicode accents/diacritics to ASCII lowercase form for resilient matching."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_province_key(raw: str) -> str:
    """Normalize arbitrary Spanish/Wikipedia/BOE province string to a lookup token."""
    cleaned = re.sub(r"\.\d+$", "", raw.strip())
    cleaned = re.sub(
        r"^(?:junta\s+electoral\s+(?:provincial\s+)?de\s+)", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = strip_accents(cleaned).lower()
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


_PROVINCE_ALIASES: Final[dict[str, str]] = {
    "araba alava": "01",
    "araba": "01",
    "alava": "01",
    "albacete": "02",
    "alicante alacant": "03",
    "alicante": "03",
    "alacant": "03",
    "almeria": "04",
    "avila": "05",
    "badajoz": "06",
    "illes balears": "07",
    "balears illes": "07",
    "islas baleares": "07",
    "balears": "07",
    "baleares": "07",
    "barcelona": "08",
    "burgos": "09",
    "caceres": "10",
    "cadiz": "11",
    "castellon castello": "12",
    "castellon": "12",
    "castello": "12",
    "ciudad real": "13",
    "cordoba": "14",
    "a coruna": "15",
    "coruna a": "15",
    "coruna la": "15",
    "la coruna": "15",
    "cuenca": "16",
    "girona": "17",
    "gerona": "17",
    "granada": "18",
    "guadalajara": "19",
    "gipuzkoa": "20",
    "guipuzcoa": "20",
    "huelva": "21",
    "huesca": "22",
    "jaen": "23",
    "leon": "24",
    "lleida": "25",
    "lerida": "25",
    "la rioja": "26",
    "rioja la": "26",
    "rioja": "26",
    "lugo": "27",
    "madrid": "28",
    "malaga": "29",
    "murcia": "30",
    "navarra": "31",
    "ourense": "32",
    "orense": "32",
    "asturias": "33",
    "principado de asturias": "33",
    "palencia": "34",
    "las palmas": "35",
    "palmas las": "35",
    "pontevedra": "36",
    "salamanca": "37",
    "santa cruz de tenerife": "38",
    "s c tenerife": "38",
    "tenerife": "38",
    "cantabria": "39",
    "segovia": "40",
    "sevilla": "41",
    "seville": "41",
    "soria": "42",
    "tarragona": "43",
    "teruel": "44",
    "toledo": "45",
    "valencia valencia": "46",
    "valencia": "46",
    "valladolid": "47",
    "bizkaia": "48",
    "vizcaya": "48",
    "biscay": "48",
    "zamora": "49",
    "zaragoza": "50",
    "ceuta": "51",
    "melilla": "52",
}

_MULTI_PROVINCE_CCAA_NAMES: Final[frozenset[str]] = frozenset(
    {
        "andalucia",
        "andalusia",
        "aragon",
        "castilla y leon",
        "castile and leon",
        "castilla la mancha",
        "cataluna",
        "catalunya",
        "catalonia",
        "comunitat valenciana",
        "comunidad valenciana",
        "valencian community",
        "extremadura",
        "galicia",
        "pais vasco",
        "euskadi",
        "basque country",
        "canarias",
        "islas canarias",
        "canary islands",
    }
)

_SORTED_PROVINCE_ALIASES: Final[tuple[tuple[str, str], ...]] = tuple(
    sorted(_PROVINCE_ALIASES.items(), key=lambda kv: (-len(kv[0]), kv[0]))
)

_INFOELECTORAL_DAT_RE: Final[re.Pattern[str]] = re.compile(r"\A0[378][0-9A-Za-z_.-]+\.DAT\Z")
_INFOELECTORAL_CODE_RE: Final[re.Pattern[str]] = re.compile(r"\A\d{8}\Z")
_ELECTION_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A\d{4}-\d{2}\Z")
_BOE_INT_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\A(?:\d{1,3}(?:\.\d{3})+|\d+)\Z")


def resolve_cpro_from_name(raw_name: str) -> str:
    """Resolve an arbitrary province/city name to INE ``cpro`` ``'01'..'52'``."""
    tok = normalize_province_key(raw_name)
    if tok in _PROVINCE_ALIASES:
        return _PROVINCE_ALIASES[tok]
    if tok in _MULTI_PROVINCE_CCAA_NAMES:
        raise SchemaValidationError(
            f"Multi-province CCAA name {raw_name!r} is ambiguous as a province cpro"
        )
    for alias, cpro in _SORTED_PROVINCE_ALIASES:
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", tok):
            return cpro
    raise SchemaValidationError(f"Unable to map province name {raw_name!r} to INE cpro")


def _parse_es_int(raw: str | None) -> int:
    if raw is None:
        return 0
    s = raw.strip()
    if not s or s in {"-", "—", "–"}:
        return 0
    if re.search(r",\d{1,2}$", s):
        raise ValueError(f"Unexpected Spanish decimal comma in integer token: {raw!r}")
    cleaned = re.sub(r"[.\s,\xa0]", "", s)
    if not cleaned:
        return 0
    return int(cleaned)


def ensure_cached_file(
    filename: str,
    url: str,
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Return local path inside ``data/raw_cache/``, downloading if missing and online."""
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename)
        or Path(filename).name != filename
    ):
        raise ValueError(f"Invalid cache filename (expected plain basename): {filename!r}")
    cache_dir = raw_cache_dir or get_raw_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if target.is_file() and target.stat().st_size > 0:
        return target
    if offline:
        raise FileNotFoundError(f"Missing cached file {target} in offline mode (URL: {url}).")
    with make_http_client(timeout=45.0, transport=transport) as client:
        data = stream_download_bytes(client, url, max_bytes=30 * 1024 * 1024)
    atomic_write_bytes(target, data)
    return target


def _ensure_infoelectoral_dir(
    election_code: str,
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    if not isinstance(election_code, str) or not _INFOELECTORAL_CODE_RE.match(election_code):
        raise ValueError(f"Invalid Infoelectoral election_code: {election_code!r}")
    if not offline and election_code not in INFOELECTORAL_DAT_URLS:
        raise ValueError(f"Unsupported Infoelectoral election_code: {election_code!r}")
    cache_dir = raw_cache_dir or get_raw_cache_dir()
    subdir = cache_dir / "infoelectoral" / election_code
    if subdir.is_dir() and list(subdir.glob("08*.DAT")) and list(subdir.glob("07*.DAT")):
        return subdir
    if offline:
        raise FileNotFoundError(f"Missing Infoelectoral cache in {subdir} in offline mode.")
    subdir.mkdir(parents=True, exist_ok=True)
    url = INFOELECTORAL_DAT_URLS[election_code]
    with make_http_client(timeout=60.0, transport=transport) as client:
        zip_bytes = stream_download_bytes(client, url, max_bytes=25 * 1024 * 1024)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infos = zf.infolist()
        if len(infos) > 64:
            raise SchemaValidationError(f"Zip archive too many members ({len(infos)} > 64): {url}")
        total_uncompressed = 0
        for info in infos:
            if info.is_dir():
                continue
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise SchemaValidationError(f"Unsafe zip member path: {info.filename!r}")
            base = member_path.name
            if not _INFOELECTORAL_DAT_RE.match(base):
                raise SchemaValidationError(f"Unexpected zip member name: {info.filename!r}")
            total_uncompressed += max(0, info.file_size)
            if total_uncompressed > 100 * 1024 * 1024:
                raise SchemaValidationError(f"Zip uncompressed size exceeds 100 MB: {url}")
            with zf.open(info) as src:
                atomic_write_bytes(subdir / base, src.read())
    return subdir


# ---------------------------------------------------------------------------
# Metadata Builders: constituencies_2026.json & parties_2026.json
# ---------------------------------------------------------------------------


def parse_boe_2026_seats(xml_path: Path) -> dict[str, int]:
    """Parse exact 52-district Congress apportionment from ``BOE-A-2026-20742`` XML."""
    root = ET.parse(xml_path).getroot()
    if root is None:
        raise SchemaValidationError(f"Empty XML document: {xml_path}")
    seats_map: dict[str, int] = {}
    for tb in root.findall(".//table"):
        for tr in tb.findall(".//tr"):
            cells = [re.sub(r"\s+", " ", "".join(c.itertext()).strip()) for c in tr]
            if len(cells) < 2:
                continue
            prov_txt, num_txt = cells[0].rstrip("."), cells[1].rstrip(".")
            word_key = strip_accents(num_txt).lower().strip()
            if word_key in SPANISH_NUMBER_WORDS:
                cpro = resolve_cpro_from_name(prov_txt)
                seats_map[cpro] = SPANISH_NUMBER_WORDS[word_key]
    for cpro in ALL_CPROS:
        if cpro in AUTONOMOUS_CITY_CPROS:
            seats_map.setdefault(cpro, 1)
    if len(seats_map) != 52 or sum(seats_map.values()) != CONGRESS_TOTAL_SEATS:
        raise SchemaValidationError(
            f"BOE 2026 seats invalid: len={len(seats_map)}, sum={sum(seats_map.values())}"
        )
    return seats_map


def parse_boe_2023_cuadro_uno_text(
    text: str, *, source: Path | str = "<text>"
) -> dict[str, dict[str, int]]:
    """Parse exact 23-J ``censo, votantes, validos, blancos, nulos`` from ``pdftotext`` output."""
    out: dict[str, dict[str, int]] = {}
    in_cuadro_uno = False
    for ln in text.splitlines():
        if "Votos a Candidaturas" in ln or ln.strip() == "CUADRO I":
            in_cuadro_uno = True
            continue
        if not in_cuadro_uno:
            continue
        if ln.strip() == "CUADRO II":
            break
        stripped = ln.strip()
        if not stripped:
            continue
        parts = stripped.rsplit(None, 6)
        if len(parts) != 7:
            continue
        prov_name, tok_censo, tok_vot, tok_val, tok_cand, tok_bl, tok_nul = parts
        if any(ch.isdigit() for ch in prov_name):
            continue
        if not all(
            _BOE_INT_TOKEN_RE.match(tok)
            for tok in (tok_censo, tok_vot, tok_val, tok_cand, tok_bl, tok_nul)
        ):
            continue
        if "total" in strip_accents(prov_name).lower():
            continue
        try:
            cpro = resolve_cpro_from_name(prov_name)
        except SchemaValidationError:
            continue
        censo = _parse_es_int(tok_censo)
        votantes = _parse_es_int(tok_vot)
        validos = _parse_es_int(tok_val)
        candidaturas = _parse_es_int(tok_cand)
        blancos = _parse_es_int(tok_bl)
        nulos = _parse_es_int(tok_nul)
        if validos == candidaturas + blancos and votantes == validos + nulos:
            out[cpro] = {
                "censo": censo,
                "votantes": votantes,
                "validos": validos,
                "candidaturas": candidaturas,
                "blancos": blancos,
                "nulos": nulos,
            }
    if len(out) != 52:
        raise SchemaValidationError(
            f"BOE 2023 Cuadro I parsed {len(out)} provinces != 52 from {source}"
        )
    return out


def parse_boe_2023_cuadro_uno(pdf_path: Path) -> dict[str, dict[str, int]]:
    """Extract exact 23-J ``censo, votantes, validos, blancos, nulos`` via ``pdftotext``."""
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin is None:
        raise FileNotFoundError("Required external tool 'pdftotext' is not available on PATH.")
    resolved_pdf = pdf_path.resolve()
    proc = subprocess.run(  # noqa: S603 — executable resolved via shutil.which and args hardcoded
        [pdftotext_bin, "-layout", "--", str(resolved_pdf), "-"],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=True,
    )
    if len(proc.stdout) > 20_000_000:
        raise SchemaValidationError(f"Unexpected oversized pdftotext stdout for {pdf_path}")
    return parse_boe_2023_cuadro_uno_text(proc.stdout, source=pdf_path)


def assemble_constituencies_catalog(
    seats_2026_map: dict[str, int],
    cuadro_2023: dict[str, dict[str, int]],
) -> ConstituenciesCatalog:
    """Assemble and validate 52-district ``ConstituenciesCatalog`` from parsed BOE tables."""
    constituencies: list[Constituency] = []
    for cpro, name, short_name, codauto, _s15, _s16, s19, s23, row, col in PROVINCE_SPECS:
        is_city = cpro in AUTONOMOUS_CITY_CPROS
        dtype: DistrictType = "autonomous_city" if is_city else "province"
        if is_city:
            senate = SenateSpec(direct_seats=2, max_votes_per_ballot=2, subdistricts=())
        elif cpro in INSULAR_SENATE:
            ins = INSULAR_SENATE[cpro]
            senate = SenateSpec(
                direct_seats=int(ins["direct_seats"]),
                max_votes_per_ballot=int(ins["max_votes_per_ballot"]),
                subdistricts=tuple(SubdistrictSenateSpec.from_dict(s) for s in ins["subdistricts"]),
            )
        else:
            senate = SenateSpec(direct_seats=4, max_votes_per_ballot=3, subdistricts=())

        c23 = cuadro_2023[cpro]
        constituencies.append(
            Constituency(
                cpro=cpro,
                name=name,
                short_name=short_name,
                codauto=codauto,
                ccaa_name=CCAA_NAMES[codauto],
                district_type=dtype,
                threshold=0.0 if is_city else 0.03,
                seats_2019=s19,
                seats_2023=s23,
                seats_2026=seats_2026_map[cpro],
                cartogram_row=row,
                cartogram_col=col,
                senate=senate,
                censo_2023=c23["censo"],
                validos_2023=c23["validos"],
            )
        )

    return ConstituenciesCatalog(
        constituencies=tuple(constituencies),
        chamber="congress",
        election_date="2026-11-29",
        total_seats=350,
        boe_source="BOE-A-2026-20742",
        total_senate_direct_seats=208,
    )


def build_constituencies_catalog(
    *,
    offline: bool = False,
    metadata_dir: Path | None = None,
    raw_cache_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> ConstituenciesCatalog:
    """Build and validate ``data/metadata/constituencies_2026.json``."""
    out_path = (metadata_dir or get_metadata_dir()) / "constituencies_2026.json"
    try:
        conv_xml = ensure_cached_file(
            "boe_2026_convocatoria.xml",
            BOE_URLS["boe_2026_convocatoria.xml"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
        pdf_2023 = ensure_cached_file(
            "boe_2023_07.pdf",
            BOE_URLS["boe_2023_07.pdf"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
    except FileNotFoundError:
        if offline and out_path.is_file():
            return load_constituencies_catalog(out_path)
        raise
    seats_2026_map = parse_boe_2026_seats(conv_xml)
    cuadro_2023 = parse_boe_2023_cuadro_uno(pdf_2023)
    catalog = assemble_constituencies_catalog(seats_2026_map, cuadro_2023)
    if write_file:
        out_path = (metadata_dir or get_metadata_dir()) / "constituencies_2026.json"
        catalog.save_json(out_path)
    return catalog


def parse_boe_2026_candidacy_mask(
    cand_xml: Path,
    corr_xml: Path | None = None,
) -> dict[str, dict[str, int]]:
    """Parse exact 52-district ``M_{c,p}`` candidacy mask from BOE Nov 3 + Nov 7 XML."""
    root = ET.parse(cand_xml).getroot()
    if root is None:
        raise SchemaValidationError(f"Empty XML document in {cand_xml}")
    txt = root.find("texto")
    if txt is None:
        raise SchemaValidationError(f"Missing <texto> in {cand_xml}")

    by_cpro: dict[str, dict[str, str]] = {c: {} for c in ALL_CPROS}
    cur_cpro: str | None = None
    cur_chamber: str | None = None
    last_cid: str | None = None

    for p in txt.findall(".//p"):
        cls = p.attrib.get("class", "")
        raw = "".join(p.itertext()).strip().replace("\u2003", " ").replace("\xa0", " ")
        line = re.sub(r"\s+", " ", raw)
        if not line:
            continue
        if cls == "centro_negrita" and "JUNTA ELECTORAL" in strip_accents(line).upper():
            cur_cpro = resolve_cpro_from_name(line)
            cur_chamber = None
            last_cid = None
        elif cls == "centro_cursiva" and cur_cpro is not None:
            cur_chamber = strip_accents(line).upper()
            last_cid = None
        elif (
            cls == "centro_redonda"
            and cur_cpro is not None
            and cur_chamber
            and "CONGRESO" in cur_chamber
        ):
            m_num = re.match(r"^(\d+)\.\s*(.+)$", line)
            list_key = m_num.group(1) if m_num else line
            list_label = m_num.group(2) if m_num else line
            by_cpro[cur_cpro][list_key] = list_label
            last_cid = list_key
        elif (
            cur_cpro is not None
            and cur_chamber
            and "CONGRESO" in cur_chamber
            and last_cid is not None
            and "no proclamada" in strip_accents(line).lower()
        ):
            by_cpro[cur_cpro].pop(last_cid, None)
            last_cid = None

    # Apply BOE-A-2026-23383 errata / label corrections (e.g. Navarra EH BILDU-ERC -> EH BILDU)
    if corr_xml is not None and corr_xml.is_file():
        croot = ET.parse(corr_xml).getroot()
        ctxt = croot.find("texto") if croot is not None else None
        if ctxt is not None:
            cur_cpro = None
            cur_chamber = None
            waiting_debe = False
            replace_target: str | None = None
            for p in ctxt.findall(".//p"):
                cls = p.attrib.get("class", "")
                line = re.sub(
                    r"\s+",
                    " ",
                    "".join(p.itertext()).strip().replace("\u2003", " ").replace("\xa0", " "),
                )
                if not line:
                    continue
                if cls == "centro_negrita" and "JUNTA ELECTORAL" in strip_accents(line).upper():
                    cur_cpro = resolve_cpro_from_name(line)
                    cur_chamber = None
                    waiting_debe = False
                    replace_target = None
                elif cls == "centro_cursiva" and cur_cpro is not None:
                    cur_chamber = strip_accents(line).upper()
                    waiting_debe = False
                    replace_target = None
                elif cur_cpro is not None and cur_chamber and "CONGRESO" in cur_chamber:
                    low = strip_accents(line).lower()
                    if low.startswith("donde dice"):
                        waiting_debe = False
                    elif low.startswith("debe decir"):
                        waiting_debe = True
                    elif cls == "centro_redonda":
                        clean_l = line.strip("«» ")
                        m_num = re.match(r"^(\d+)\.\s*(.+)$", clean_l)
                        if m_num:
                            lk, ll = m_num.group(1), m_num.group(2)
                            if waiting_debe and replace_target is not None:
                                by_cpro[cur_cpro][lk] = ll
                                replace_target = None
                            else:
                                replace_target = lk

    mask: dict[str, dict[str, int]] = {}
    for cpro, entries in by_cpro.items():
        if not entries:
            raise SchemaValidationError(f"Zero proclaimed Congress lists parsed for cpro={cpro}")
        present: set[str] = {_classify_boe_2026_candidacy(lbl) for lbl in entries.values()}
        mask[cpro] = {p: 1 if p in present else 0 for p in present}
    return mask


# Canonical 2026 party definitions:
# (id, name, short_name, color, national_group, bloc, aliases)
CANONICAL_PARTY_SPECS: Final[tuple[tuple[str, str, str, str, str, str, tuple[str, ...]], ...]] = (
    (
        "PP",
        "Partido Popular",
        "PP",
        "#0055A7",
        "PP",
        "right",
        ("PP", "PP-PAR", "PP-FORO", "Partit Popular"),
    ),
    (
        "PSOE",
        "Partido Socialista Obrero Español",
        "PSOE",
        "#E30613",
        "PSOE",
        "left",
        ("PSOE", "PSC", "PSE-EE", "PSdeG-PSOE", "PSIB-PSOE", "PSN-PSOE", "PSC–PSOE"),
    ),
    ("VOX", "VOX", "Vox", "#63BE21", "VOX", "right", ("VOX", "Vox")),
    (
        "FA",
        "Frente Amplio",
        "F. Amplio",
        "#7B2D8E",
        "IZQUIERDAS",
        "left",
        ("FA", "Frente Amplio", "Comuns", "CHA-FA", "Frente Amplio-Fronte Ampla"),
    ),
    (
        "PODEMOS",
        "Podemos",
        "Podemos",
        "#612D62",
        "IZQUIERDAS",
        "left",
        ("PODEMOS", "Podemos", "Podem"),
    ),
    (
        "COMPROMIS_FV",
        "Compromís: Front Valencià",
        "Compromís-FV",
        "#E86C1E",
        "IZQUIERDAS",
        "left",
        ("FV", "COMPROMIS_FV", "Compromís", "Compromís-Front Valencià"),
    ),
    (
        "UPC",
        "Unidad del Pueblo Canario",
        "UPC",
        "#2A9D8F",
        "IZQUIERDAS",
        "left",
        ("UPC", "Unidad del Pueblo Canario"),
    ),
    (
        "ARA_MES",
        "Ara Més-Front Ampli",
        "Ara Més-FA",
        "#9B5DE5",
        "IZQUIERDAS",
        "left",
        ("ARA_MES", "Ara Més", "Ara Més-Front Ampli"),
    ),
    (
        "ADELANTE",
        "Adelante Andalucía",
        "Adelante",
        "#2E9E5B",
        "IZQUIERDAS",
        "left",
        ("ADELANTE", "Adelante Andalucía", "Adelante Andalucía (2021)", "AA"),
    ),
    (
        "SALF",
        "Se Acabó La Fiesta",
        "SALF",
        "#6B4226",
        "OTROS",
        "right",
        ("SALF", "Se Acabó la Fiesta", "Se Acabó La Fiesta"),
    ),
    (
        "ERC",
        "Esquerra Republicana de Catalunya",
        "ERC",
        "#FFB232",
        "OTROS",
        "left_regional",
        ("ERC", "ERC-CatSí", "ERC–Sobiranistes"),
    ),
    (
        "JUNTS",
        "Junts per Catalunya",
        "Junts",
        "#00C3B2",
        "OTROS",
        "right_regional",
        ("JUNTS", "Junts", "JxCat", "JUNTS UE"),
    ),
    (
        "EH_BILDU",
        "Euskal Herria Bildu",
        "EH Bildu",
        "#B5CF18",
        "OTROS",
        "left_regional",
        ("EH_BILDU", "EH Bildu", "Bildu"),
    ),
    ("PNV", "EAJ-PNV", "PNV", "#008000", "OTROS", "center_regional", ("PNV", "EAJ-PNV")),
    (
        "GEROA_BAI",
        "Geroa Bai",
        "Geroa Bai",
        "#F76524",
        "OTROS",
        "center_regional",
        ("GEROA_BAI", "Geroa Bai", "GBai"),
    ),
    ("BNG", "Bloque Nacionalista Galego", "BNG", "#76B3DD", "OTROS", "left_regional", ("BNG",)),
    (
        "CCA",
        "Coalición Canaria",
        "CCa",
        "#FFD700",
        "OTROS",
        "center_regional",
        ("CCA", "CCa", "CC", "CCa-1.ºCAN"),
    ),
    (
        "UPN_PP",
        "Unión del Pueblo Navarro - Partido Popular",
        "UPN-PP",
        "#1D4E89",
        "PP",
        "right",
        ("UPN_PP", "UPN-PP", "UPN–PP"),
    ),
    (
        "TERUEL_EXISTE",
        "Teruel Existe",
        "Teruel Existe",
        "#006D77",
        "OTROS",
        "local_regional",
        ("TERUEL_EXISTE", "Teruel Existe", "EXISTE", "Aragón Existe"),
    ),
    (
        "SORIA_YA",
        "Soria ¡Ya!",
        "Soria ¡Ya!",
        "#4B3F72",
        "OTROS",
        "local_regional",
        ("SORIA_YA", "Soria Ya", "Soria ¡Ya!", "SY"),
    ),
    (
        "PACMA",
        "Partido Animalista con el Medio Ambiente",
        "PACMA",
        "#8BBF3C",
        "OTROS",
        "other",
        ("PACMA",),
    ),
    (
        "FO",
        "Frente Obrero",
        "Frente Obrero",
        "#7A0019",
        "OTROS",
        "other",
        ("FO", "Frente Obrero"),
    ),
    ("ALHORA", "Alhora", "Alhora", "#4F6D7A", "OTROS", "right_regional", ("ALHORA", "Alhora")),
    (
        "AC",
        "Aliança Catalana",
        "Aliança.cat",
        "#1B365D",
        "OTROS",
        "right_regional",
        ("AC", "Aliança.cat", "Aliança Catalana", "Aliança"),
    ),
    (
        "CUP",
        "Candidatura d'Unitat Popular",
        "CUP",
        "#FFEA00",
        "OTROS",
        "left_regional",
        ("CUP", "CUP-PR", "CUP–DT"),
    ),
    ("UPL", "Unión del Pueblo Leonés", "UPL", "#B91C6B", "OTROS", "local_regional", ("UPL",)),
    (
        "OTROS",
        "Otras candidaturas",
        "Otros",
        "#7F8C8D",
        "OTROS",
        "other",
        ("OTROS", "Otros", "Otro partido"),
    ),
)


def build_parties_catalog(
    *,
    offline: bool = False,
    metadata_dir: Path | None = None,
    raw_cache_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> PartiesCatalog:
    """Build and validate ``data/metadata/parties_2026.json`` from 3 Nov 2026 BOE."""
    out_path = (metadata_dir or get_metadata_dir()) / "parties_2026.json"
    try:
        cand_xml = ensure_cached_file(
            "boe_2026_candidaturas.xml",
            BOE_URLS["boe_2026_candidaturas.xml"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
        corr_xml = ensure_cached_file(
            "boe_2026_cand_corr.xml",
            BOE_URLS["boe_2026_cand_corr.xml"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
    except FileNotFoundError:
        if offline and out_path.is_file():
            return load_parties_catalog(out_path)
        raise
    mask_by_cpro = parse_boe_2026_candidacy_mask(cand_xml, corr_xml)

    specs: list[PartySpec] = []
    for pid, name, short, color, ngroup, bloc, aliases in CANONICAL_PARTY_SPECS:
        pmask = {cpro: int(mask_by_cpro[cpro].get(pid, 0)) for cpro in ALL_CPROS}
        specs.append(
            PartySpec(
                id=pid,
                name=name,
                short_name=short,
                color=color,
                national_group=ngroup,  # type: ignore[arg-type]
                bloc=bloc,
                boe_mask_2026=pmask,
                aliases=aliases,
            )
        )

    catalog = PartiesCatalog(
        parties=tuple(specs),
        election_date="2026-11-29",
        boe_source="BOE-A-2026-23103 + BOE-A-2026-23383",
    )
    if write_file:
        out_path = (metadata_dir or get_metadata_dir()) / "parties_2026.json"
        catalog.save_json(out_path)
    return catalog


# ---------------------------------------------------------------------------
# Historical Congress Builders (2015-D, 2016-J, 2019-A, 2019-N, 2023-J)
# ---------------------------------------------------------------------------


def build_congress_from_dat(
    election_id: str,
    election_code: str,
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    elections_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> list[ConstituencyElectionResult]:
    """Build and verify a 52-district historical Congress CSV from Infoelectoral ``.DAT`` files."""
    if not isinstance(election_id, str) or not _ELECTION_ID_RE.match(election_id):
        raise ValueError(f"Invalid election_id (expected YYYY-MM): {election_id!r}")
    snap_path = (elections_dir or get_elections_dir()) / (
        f"congress_{election_id.replace('-', '_')}.csv"
    )
    try:
        dat_dir = _ensure_infoelectoral_dir(
            election_code, offline=offline, raw_cache_dir=raw_cache_dir, transport=transport
        )
    except FileNotFoundError:
        if offline and snap_path.is_file():
            return load_congress_results(election_id, elections_dir=elections_dir)
        raise
    f03 = next(dat_dir.glob("03*.DAT"))
    f07 = next(dat_dir.glob("07*.DAT"))
    f08 = next(dat_dir.glob("08*.DAT"))

    cand_info: dict[str, tuple[str, str]] = {}
    for ln in f03.read_text(encoding="latin-1").splitlines():
        if len(ln) >= 65:
            cand_info[ln[8:14]] = (ln[14:64].strip(), ln[64:214].strip())

    prov_totals: dict[str, dict[str, Any]] = {}
    for ln in f07.read_text(encoding="latin-1").splitlines():
        if len(ln) >= 155 and ln[9:11] != "99" and ln[11:13] != "99" and ln[13:14] == "9":
            cpro = ln[11:13]
            prov_totals[cpro] = {
                "name": ln[14:64].strip(),
                "censo": int(ln[85:93]),
                "blancos": int(ln[125:133]),
                "nulos": int(ln[133:141]),
                "votos_cand": int(ln[141:149]),
                "seats": int(ln[149:155]),
            }

    party_votes_by_cpro: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    party_seats_by_cpro: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen_non_other: set[tuple[str, str]] = set()

    for ln in f08.read_text(encoding="latin-1").splitlines():
        if len(ln) >= 33 and ln[9:11] != "99" and ln[11:13] != "99" and ln[13:14] == "9":
            cpro = ln[11:13]
            cid = ln[14:20]
            votes = int(ln[20:28])
            seats = int(ln[28:33])
            siglas, denom = cand_info.get(cid, ("", ""))
            pid = _map_dat_candidacy_to_canonical(election_id, cpro, siglas, denom, seats)
            if pid != "OTROS":
                if (cpro, pid) in seen_non_other and votes > 0:
                    raise SchemaValidationError(
                        f"Collision on {(election_id, cpro, pid)} from cid={cid} ({siglas})"
                    )
                seen_non_other.add((cpro, pid))
            party_votes_by_cpro[cpro][pid] += votes
            party_seats_by_cpro[cpro][pid] += seats

    if set(prov_totals.keys()) != set(ALL_CPROS):
        raise SchemaValidationError(f"{election_id}: parsed {len(prov_totals)} provinces != 52")

    from elecciones.models.dhondt import allocate_dhondt_loreg

    results: list[ConstituencyElectionResult] = []
    seat_mismatches = 0
    for cpro in ALL_CPROS:
        pt = prov_totals[cpro]
        pv = dict(party_votes_by_cpro[cpro])
        ps = dict(party_seats_by_cpro[cpro])
        cand_sum = sum(pv.values())
        if cand_sum != pt["votos_cand"]:
            raise SchemaValidationError(
                f"{election_id} cpro={cpro}: party sum {cand_sum} != votos_cand {pt['votos_cand']}"
            )
        blancos = pt["blancos"]
        validos = blancos + cand_sum
        nulos = pt["nulos"]
        votantes = validos + nulos
        res = ConstituencyElectionResult(
            election_id=election_id,
            cpro=cpro,
            constituency=pt["name"],
            seats=pt["seats"],
            censo=pt["censo"],
            votantes=votantes,
            nulos=nulos,
            validos=validos,
            blancos=blancos,
            party_votes=pv,
            party_seats=ps,
        )
        # Verify exact LOREG Art. 163 D'Hondt reproduction
        alloc = allocate_dhondt_loreg(
            res.to_allocation_input(), raise_on_exhaustion=True, include_quotients=False
        )
        for p in set(ps) | set(alloc.seats):
            if ps.get(p, 0) != alloc.seats.get(p, 0):
                seat_mismatches += 1
        results.append(res)

    if seat_mismatches != 0:
        raise SchemaValidationError(
            f"{election_id}: LOREG verification found {seat_mismatches} seat discrepancies"
        )

    if write_file:
        _write_congress_csv(
            results,
            (elections_dir or get_elections_dir())
            / f"congress_{election_id.replace('-', '_')}.csv",
        )
    return results


def parse_boe_2023_results_xml(
    xml_path: Path,
    cuadro: dict[str, dict[str, int]],
) -> list[ConstituencyElectionResult]:
    """Parse and LOREG-verify 52-district 23-J Congress results from BOE XML + Cuadro I."""
    root = ET.parse(xml_path).getroot()
    if root is None:
        raise SchemaValidationError(f"Empty XML document in {xml_path}")
    party_votes_by_cpro: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    party_seats_by_cpro: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seats_total_by_cpro: dict[str, int] = {}

    for tb in root.findall(".//table"):
        thead_trs = tb.findall(".//thead/tr")
        if len(thead_trs) < 2:
            continue
        r0 = thead_trs[0].findall("th")
        has_total_escanos = len(r0) > 1 and "Total escaños" in "".join(r0[1].itertext())
        party_cols: list[tuple[str, bool]] = []
        start_idx = 2 if has_total_escanos else 1
        for th in r0[start_idx:]:
            lbl = re.sub(r"\s+", " ", "".join(th.itertext()).replace("\xa0", " ").strip())
            cs = int(th.get("colspan", "1"))
            party_cols.append((_map_boe_2023_party(lbl), cs == 2))

        for tr in tb.findall(".//tbody/tr"):
            cells = [re.sub(r"\s+", " ", "".join(c.itertext()).strip()) for c in tr.findall("*")]
            if not cells:
                continue
            prov_label = cells[0].rstrip(".")
            if "total" in strip_accents(prov_label).lower():
                continue
            cpro = resolve_cpro_from_name(prov_label)
            idx = 1
            if has_total_escanos:
                seats_total_by_cpro[cpro] = _parse_es_int(cells[idx])
                idx += 1
            for pid, has_seats in party_cols:
                v = _parse_es_int(cells[idx])
                idx += 1
                s = _parse_es_int(cells[idx]) if has_seats else 0
                if has_seats:
                    idx += 1
                party_votes_by_cpro[cpro][pid] += v
                party_seats_by_cpro[cpro][pid] += s

    if set(seats_total_by_cpro.keys()) != set(ALL_CPROS):
        raise SchemaValidationError(f"2023-07 BOE tables covered {len(seats_total_by_cpro)} != 52")

    from elecciones.models.dhondt import allocate_dhondt_loreg

    spec_by_cpro = {row[0]: row for row in PROVINCE_SPECS}
    results: list[ConstituencyElectionResult] = []
    seat_mismatches = 0
    for cpro in ALL_CPROS:
        cu = cuadro[cpro]
        pv = dict(party_votes_by_cpro[cpro])
        ps = dict(party_seats_by_cpro[cpro])
        cand_sum = sum(pv.values())
        if cand_sum != cu["candidaturas"]:
            raise SchemaValidationError(
                f"2023-07 cpro={cpro}: XML sum {cand_sum} != "
                f"Cuadro I candidaturas {cu['candidaturas']}"
            )
        res = ConstituencyElectionResult(
            election_id="2023-07",
            cpro=cpro,
            constituency=spec_by_cpro[cpro][1],
            seats=seats_total_by_cpro[cpro],
            censo=cu["censo"],
            votantes=cu["votantes"],
            nulos=cu["nulos"],
            validos=cu["validos"],
            blancos=cu["blancos"],
            party_votes=pv,
            party_seats=ps,
        )
        alloc = allocate_dhondt_loreg(
            res.to_allocation_input(), raise_on_exhaustion=True, include_quotients=False
        )
        for p in set(ps) | set(alloc.seats):
            if ps.get(p, 0) != alloc.seats.get(p, 0):
                seat_mismatches += 1
        results.append(res)

    if seat_mismatches != 0:
        raise SchemaValidationError(
            f"2023-07 BOE LOREG verification found {seat_mismatches} seat discrepancies"
        )
    return results


def build_congress_2023_from_boe(
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    elections_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> list[ConstituencyElectionResult]:
    """Build and verify ``congress_2023_07.csv`` from official BOE XML + Cuadro I PDF."""
    snap_path = (elections_dir or get_elections_dir()) / "congress_2023_07.csv"
    try:
        xml_path = ensure_cached_file(
            "boe_2023_07.xml",
            BOE_URLS["boe_2023_07.xml"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
        pdf_path = ensure_cached_file(
            "boe_2023_07.pdf",
            BOE_URLS["boe_2023_07.pdf"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
    except FileNotFoundError:
        if offline and snap_path.is_file():
            return load_congress_results("2023-07", elections_dir=elections_dir)
        raise
    cuadro = parse_boe_2023_cuadro_uno(pdf_path)
    results = parse_boe_2023_results_xml(xml_path, cuadro)

    if write_file:
        _write_congress_csv(
            results, (elections_dir or get_elections_dir()) / "congress_2023_07.csv"
        )
    return results


def _write_congress_csv(results: Sequence[ConstituencyElectionResult], out_path: Path) -> None:
    """Write deterministic wide CSV with all parties appearing in ``results``."""
    party_totals: dict[str, int] = defaultdict(int)
    for r in results:
        for p, v in r.party_votes.items():
            party_totals[p] += v
    party_order = [
        p for p, _ in sorted(party_totals.items(), key=lambda kv: (kv[0] == "OTROS", -kv[1], kv[0]))
    ]
    fieldnames = [
        "election_id",
        "cpro",
        "constituency",
        "seats",
        "censo",
        "votantes",
        "nulos",
        "validos",
        "blancos",
        *[f"votes_{p}" for p in party_order],
        *[f"seats_{p}" for p in party_order],
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in results:
        writer.writerow(r.to_csv_row(party_order))
    payload = buf.getvalue().encode("utf-8")
    if out_path.is_file() and out_path.read_bytes() == payload:
        return
    atomic_write_bytes(out_path, payload)


# ---------------------------------------------------------------------------
# 2024 European Parliament Builder (BOE-A-2024-13092 + Errata BOE-A-2024-15344)
# ---------------------------------------------------------------------------


def build_europarl_2024(  # noqa: C901 — multi-source EUROPARL parser pipeline
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    elections_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Build ``data/elections/europarl_2024_06.csv`` from BOE XML + errata verification."""
    snap_path = (elections_dir or get_elections_dir()) / "europarl_2024_06.csv"
    try:
        ep_xml = ensure_cached_file(
            "boe_2024_ep.xml",
            BOE_URLS["boe_2024_ep.xml"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
        # Also ensure errata file is fetched/cached and audited against provincial sums
        err_xml = ensure_cached_file(
            "boe_2024_ep_errata.xml",
            BOE_URLS["boe_2024_ep_errata.xml"],
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            transport=transport,
        )
    except FileNotFoundError:
        if offline and snap_path.is_file():
            int_cols = {"censo", "votantes", "nulos", "validos", "blancos"}
            loaded: list[dict[str, Any]] = []
            with snap_path.open("r", encoding="utf-8", newline="") as fh:
                for raw in csv.DictReader(fh):
                    row_d: dict[str, Any] = {}
                    for k, v in raw.items():
                        if k in int_cols or k.startswith("votes_"):
                            row_d[k] = int(v or 0)
                        else:
                            row_d[k] = v
                    loaded.append(row_d)
            if len(loaded) != 52:
                raise SchemaValidationError(
                    f"Expected 52 rows in {snap_path}, got {len(loaded)}"
                ) from None
            return loaded
        raise
    err_root = ET.parse(err_xml).getroot()
    if err_root is None:
        raise SchemaValidationError(f"Empty XML errata document: {err_xml}")

    root = ET.parse(ep_xml).getroot()
    if root is None:
        raise SchemaValidationError(f"Empty XML document: {ep_xml}")
    tables = root.findall(".//table")
    if len(tables) < 3:
        raise SchemaValidationError(f"Expected >= 3 tables in {ep_xml}, got {len(tables)}")

    cuadro: dict[str, dict[str, int]] = {}
    for tr in tables[0].findall(".//tr")[1:]:
        cells = [re.sub(r"\s+", " ", "".join(c.itertext()).strip()) for c in tr]
        if len(cells) < 7:
            continue
        prov = re.sub(r"\.\d+$", "", cells[0].rstrip(".")).strip()
        if "total" in strip_accents(prov).lower():
            continue
        cpro = resolve_cpro_from_name(prov)
        cuadro[cpro] = {
            "censo": _parse_es_int(cells[1]),
            "votantes": _parse_es_int(cells[2]),
            "validos": _parse_es_int(cells[3]),
            "candidaturas": _parse_es_int(cells[4]),
            "blancos": _parse_es_int(cells[5]),
            "nulos": _parse_es_int(cells[6]),
        }

    votes_by_cpro: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for tb in tables[1:]:
        thead_trs = tb.findall(".//thead/tr")
        if not thead_trs:
            thead_trs = tb.findall(".//tr")[:3]
        if not thead_trs:
            continue
        ths0 = thead_trs[0].findall("th")
        ths1 = thead_trs[1].findall("th") if len(thead_trs) > 1 else []
        r0 = [re.sub(r"\s+", " ", "".join(c.itertext()).strip()) for c in ths0]
        r1 = [re.sub(r"\s+", " ", "".join(c.itertext()).strip()) for c in ths1]
        has_total_esc = len(r0) > 1 and "total escanos" in strip_accents(r0[1]).lower()
        start_idx = 2 if has_total_esc else 1
        col_specs: list[tuple[str, int]] = []
        r1_pos = 0
        for idx in range(start_idx, len(ths0)):
            cs = max(1, int(ths0[idx].attrib.get("colspan", "1")))
            hint = r1[r1_pos] if r1_pos < len(r1) and r1[r1_pos] else r0[idx]
            col_specs.append((_map_ep_2024_party(hint), cs))
            r1_pos += cs

        tbody_rows = tb.findall(".//tbody/tr")
        if not tbody_rows:
            tbody_rows = tb.findall(".//tr")[3:]
        for tr in tbody_rows:
            cells = [re.sub(r"\s+", " ", "".join(c.itertext()).strip()) for c in tr]
            if not cells or not cells[0]:
                continue
            prov_raw = re.sub(r"\.\d+$", "", cells[0].rstrip(".")).strip()
            low_p = strip_accents(prov_raw).lower()
            if "total" in low_p or "porcentaje" in low_p or "votos" in low_p:
                continue
            cpro = resolve_cpro_from_name(prov_raw)
            val_idx = 2 if has_total_esc else 1
            for pid, cs in col_specs:
                if val_idx < len(cells):
                    votes_by_cpro[cpro][pid] += _parse_es_int(cells[val_idx])
                val_idx += cs

    if set(cuadro.keys()) != set(ALL_CPROS):
        raise SchemaValidationError(f"2024-06 EP parsed {len(cuadro)} != 52 provinces")

    # Verify BOE-A-2024-15344 provincial totals (PSOE=5,291,102, JUNTS=442,140)
    psoe_sum = sum(votes_by_cpro[c]["PSOE"] for c in ALL_CPROS)
    junts_sum = sum(votes_by_cpro[c]["JUNTS"] for c in ALL_CPROS)
    if psoe_sum != 5_291_102 or junts_sum != 442_140:
        raise SchemaValidationError(
            f"2024-06 EP errata verification failed: PSOE={psoe_sum}, JUNTS={junts_sum}"
        )

    from elecciones.models.dhondt import allocate_dhondt_loreg
    from elecciones.schemas import AllocationInput

    nat_ep_votes: dict[str, int] = defaultdict(int)
    for c in ALL_CPROS:
        for pid, v in votes_by_cpro[c].items():
            if pid != "OTROS":
                nat_ep_votes[pid] += v
    tot_blancos = sum(cuadro[c]["blancos"] for c in ALL_CPROS)
    ep_alloc = allocate_dhondt_loreg(
        AllocationInput(
            cpro=None,
            seats=61,
            party_votes=dict(nat_ep_votes),
            blank_votes=tot_blancos,
            threshold=0.0,
        )
    )
    if sum(ep_alloc.seats.values()) != 61:
        raise SchemaValidationError(
            f"2024-06 EP 61-seat national D'Hondt sum invalid: {sum(ep_alloc.seats.values())}"
        )

    spec_by_cpro = {row[0]: row for row in PROVINCE_SPECS}
    ep_parties = [
        "PP",
        "PSOE",
        "VOX",
        "AHORA_REPUBLICAS",
        "SUMAR",
        "SALF",
        "PODEMOS",
        "JUNTS",
        "CEUS",
        "PACMA",
        "CS",
        "FO",
        "EXISTE",
        "OTROS",
    ]
    rows: list[dict[str, Any]] = []
    for cpro in ALL_CPROS:
        cu = cuadro[cpro]
        pv = votes_by_cpro[cpro]
        cand_sum = sum(pv.values())
        if cand_sum != cu["candidaturas"]:
            raise SchemaValidationError(
                f"2024-06 EP cpro={cpro}: sum {cand_sum} != candidaturas {cu['candidaturas']}"
            )
        row: dict[str, Any] = {
            "election_id": "2024-06",
            "cpro": cpro,
            "constituency": spec_by_cpro[cpro][1],
            "censo": cu["censo"],
            "votantes": cu["votantes"],
            "nulos": cu["nulos"],
            "validos": cu["validos"],
            "blancos": cu["blancos"],
        }
        for p in ep_parties:
            row[f"votes_{p}"] = pv.get(p, 0)
        rows.append(row)

    if write_file:
        from elecciones.config import atomic_write_bytes_if_changed

        out_path = (elections_dir or get_elections_dir()) / "europarl_2024_06.csv"
        fieldnames = list(rows[0].keys())
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
        atomic_write_bytes_if_changed(out_path, buf.getvalue().encode("utf-8"))
    return rows


# ---------------------------------------------------------------------------
# 2024-2026 Regional Elections Builder (Wikipedia MediaWiki JSON)
# ---------------------------------------------------------------------------

_REGIONAL_META: Final[dict[str, tuple[str, str, str]]] = {
    "2024 Galician regional election": ("2024-02-18", "12", "Galicia"),
    "2024 Basque regional election": ("2024-04-21", "16", "País Vasco"),
    "2024 Catalan regional election": ("2024-05-12", "09", "Cataluña"),
    "2025 Extremaduran regional election": ("2025-12-21", "11", "Extremadura"),
    "2026 Aragonese regional election": ("2026-02-08", "02", "Aragón"),
    "2026 Castilian-Leonese regional election": ("2026-03-15", "07", "Castilla y León"),
    "2026 Andalusian regional election": ("2026-05-17", "01", "Andalucía"),
}


def _wikitext_cell_value(raw_cell: str) -> str:
    """Split optional wikitext cell attributes before ``|`` at bracket depth 0, then strip."""
    depth_curly = 0
    depth_sq = 0
    split_pos = -1
    i = 0
    n = len(raw_cell)
    while i < n:
        ch = raw_cell[i]
        two = raw_cell[i : i + 2]
        if two == "{{":
            depth_curly += 1
            i += 2
            continue
        if two == "}}" and depth_curly > 0:
            depth_curly -= 1
            i += 2
            continue
        if two == "[[":
            depth_sq += 1
            i += 2
            continue
        if two == "]]" and depth_sq > 0:
            depth_sq -= 1
            i += 2
            continue
        if ch == "|" and depth_curly == 0 and depth_sq == 0:
            split_pos = i
            break
        i += 1
    body = raw_cell[split_pos + 1 :] if split_pos >= 0 else raw_cell
    return _strip_wiki_markup(body)


_WIKITEXT_MAX_COLS: Final[int] = 120
_WIKITEXT_MAX_ROWS: Final[int] = 5_000
_PROVINCE_NAME_BY_CPRO: Final[dict[str, str]] = {row[0]: row[1] for row in PROVINCE_SPECS}


def _strip_html_tag_blocks(text: str, tag: str) -> str:
    """Linearly strip ``<tag...>...</tag>`` blocks without quadratic regex backtracking."""
    open_tok = f"<{tag}"
    close_tok = f"</{tag}>"
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find(open_tok, pos)
        if start < 0:
            out.append(text[pos:])
            break
        gt = text.find(">", start + len(open_tok))
        if gt < 0:
            out.append(text[pos:])
            break
        close = text.find(close_tok, gt + 1)
        if close < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:start])
        pos = close + len(close_tok)
    return "".join(out)


def _strip_wiki_links(text: str) -> str:
    """Linearly unwrap ``[[Target|Display]]`` and ``[[Target]]`` wiki links in O(n)."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("[[", pos)
        if start < 0:
            out.append(text[pos:])
            break
        end = text.find("]]", start + 2)
        if end < 0:
            out.append(text[pos:])
            break
        nested = text.rfind("[[", start + 2, end)
        link_start = nested if nested >= 0 else start
        out.append(text[pos:link_start])
        inner = text[link_start + 2 : end]
        pipe = inner.find("|")
        out.append(inner[pipe + 1 :] if pipe >= 0 else inner)
        pos = end + 2
    return "".join(out)


def _strip_wiki_templates(text: str) -> str:
    """Linearly remove balanced ``{{...}}`` templates (including nested templates)."""
    frames: list[list[str]] = [[]]
    i = 0
    n = len(text)
    while i < n:
        two = text[i : i + 2]
        if two == "{{":
            frames.append(["{{"])
            i += 2
        elif two == "}}" and len(frames) > 1:
            frames.pop()
            i += 2
        else:
            frames[-1].append(text[i])
            i += 1
    return "".join("".join(frame) for frame in frames)


def _strip_wiki_markup(cell: str) -> str:
    txt = _strip_html_tag_blocks(cell, "ref")
    txt = _strip_html_tag_blocks(txt, "sup")
    txt = txt.replace("'''", "").replace("''", "")
    txt = _strip_wiki_links(txt)
    txt = _strip_wiki_templates(txt)
    return re.sub(r"\s+", " ", txt).strip()


def _expand_wikitext_grid(
    data_cells_by_row: list[list[tuple[int, int, str]]],
) -> dict[tuple[int, int], str]:
    """Expand regional wikitext cells onto a strictly bounded 2D occupancy grid."""
    grid: dict[tuple[int, int], str] = {}
    max_rows = len(data_cells_by_row)
    for dr, cells in enumerate(data_cells_by_row):
        col = 0
        for cs, rs, txt in cells:
            while (dr, col) in grid and col < _WIKITEXT_MAX_COLS:
                col += 1
            if col >= _WIKITEXT_MAX_COLS:
                break
            rs_lim = min(rs, max_rows - dr)
            cs_lim = min(cs, _WIKITEXT_MAX_COLS - col)
            for r_off in range(rs_lim):
                for c_off in range(cs_lim):
                    grid[(dr + r_off, col + c_off)] = txt
            col += cs_lim
    return grid


def _parse_wikitext_regional_constituencies(
    title: str, rev: str, election_date: str, codauto: str
) -> list[dict[str, Any]]:
    m_dist = re.search(r"===Distribution by constituency===(.*?)(?=\n==[^=]|\Z)", rev, re.DOTALL)
    if not m_dist:
        raise SchemaValidationError(f"Missing Distribution by constituency in {title}")
    block = m_dist.group(1)
    raw_rows = re.split(r"\n\|-\s*", block)[: _WIKITEXT_MAX_ROWS + 4]
    header_parties: list[str] = []
    data_cells_by_row: list[list[tuple[int, int, str]]] = []

    for r_idx, raw_r in enumerate(raw_rows):
        lines = [
            ln.strip()
            for ln in raw_r.splitlines()
            if ln.strip() and not ln.strip().startswith("{|") and not ln.strip().startswith("|}")
        ]
        if not lines:
            continue
        if r_idx == 0 or (lines[0].startswith("!") and not header_parties):
            for ln in lines:
                for hdr_part in ln.lstrip("!").split("!!"):
                    if 'colspan="2"' in hdr_part and "background:" not in hdr_part:
                        label = _wikitext_cell_value(hdr_part)
                        if label:
                            pid = _map_regional_party_token(label, title) or "OTROS"
                            header_parties.append(pid)
            continue
        if lines[0].startswith("!"):
            continue
        if len(data_cells_by_row) >= _WIKITEXT_MAX_ROWS:
            break

        cells: list[tuple[int, int, str]] = []
        for ln in lines:
            if not ln.startswith("|"):
                continue
            for pt in ln[1:].split("||"):
                if len(cells) >= _WIKITEXT_MAX_COLS:
                    break
                cs_m = re.search(r'colspan="(\d+)"', pt)
                rs_m = re.search(r'rowspan="(\d+)"', pt)
                cs = min(40, max(1, int(cs_m.group(1)))) if cs_m else 1
                rs = min(64, max(1, int(rs_m.group(1)))) if rs_m else 1
                cells.append((cs, rs, _wikitext_cell_value(pt)))
            if len(cells) >= _WIKITEXT_MAX_COLS:
                break
        if cells:
            data_cells_by_row.append(cells)

    grid = _expand_wikitext_grid(data_cells_by_row)

    out_rows: list[dict[str, Any]] = []
    for dr in range(len(data_cells_by_row)):
        label0 = grid.get((dr, 0), "").strip()
        if not label0 or any(k in strip_accents(label0).lower() for k in ("total", "source")):
            continue
        cpro = resolve_cpro_from_name(label0)
        scope_name = _PROVINCE_NAME_BY_CPRO[cpro]
        shares: dict[str, float] = {}
        seats: dict[str, int] = {}
        for idx, pid in enumerate(header_parties):
            pct_txt = grid.get((dr, 1 + 2 * idx), "")
            seat_txt = grid.get((dr, 2 + 2 * idx), "")
            m_pct = re.search(r"(\d+(?:\.\d+)?)", pct_txt)
            if m_pct:
                shares[pid] = shares.get(pid, 0.0) + float(m_pct.group(1))
            m_s = re.search(r"(\d+)", seat_txt)
            if m_s:
                seats[pid] = seats.get(pid, 0) + int(m_s.group(1))
        if shares:
            out_rows.append(
                {
                    "election_id": f"reg-{codauto}-{election_date[:4]}",
                    "election_date": election_date,
                    "scope_type": "province",
                    "scope_code": cpro,
                    "scope_name": scope_name,
                    "shares": shares,
                    "seats": seats,
                }
            )
    return out_rows


def _parse_wikitext_regional_overall(
    title: str, rev: str, election_date: str, codauto: str, ccaa_name: str
) -> dict[str, Any] | None:
    m_ov = re.search(r"===Overall===(.*?)(?=\n===|\Z)", rev, re.DOTALL)
    if not m_ov:
        return None
    raw_rows = re.split(r"\n\|-\s*", m_ov.group(1))
    shares: dict[str, float] = {}
    seats: dict[str, int] = {}
    for raw_r in raw_rows:
        if 'align="left"' not in raw_r and "text-align:left" not in raw_r:
            continue
        lines = [
            ln.strip()
            for ln in raw_r.splitlines()
            if ln.strip().startswith("|") and not ln.strip().startswith("|}")
        ]
        if len(lines) < 2:
            continue
        cell_texts: list[str] = []
        party_txt = ""
        for ln in lines:
            for pt in ln[1:].split("||"):
                val = _wikitext_cell_value(pt)
                if not party_txt and (
                    'align="left"' in pt or "text-align:left" in pt or "[[" in pt
                ):
                    party_txt = val
                elif val:
                    cell_texts.append(val)
        if not party_txt:
            continue
        pid = _map_regional_party_token(party_txt, title)
        if pid is None:
            continue
        # First strictly numeric non-negative decimal cell in [0, 100] is vote %;
        # seat count must appear strictly after the vote % cell.
        pct_val: float | None = None
        int_vals_after_pct: list[int] = []
        for txt in cell_texts:
            if pct_val is None and re.match(r"^\d+\.\d+$", txt):
                fv = float(txt)
                if 0.0 <= fv <= 100.0:
                    pct_val = fv
            elif pct_val is not None and re.match(r"^\d{1,3}$", txt):
                int_vals_after_pct.append(int(txt))
        if pct_val is not None:
            shares[pid] = shares.get(pid, 0.0) + pct_val
        if int_vals_after_pct:
            seats[pid] = seats.get(pid, 0) + int_vals_after_pct[0]

    if not shares:
        return None
    return {
        "election_id": f"reg-{codauto}-{election_date[:4]}",
        "election_date": election_date,
        "scope_type": "ccaa",
        "scope_code": codauto,
        "scope_name": ccaa_name,
        "shares": shares,
        "seats": seats,
    }


def build_regional_2024_2026(
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    elections_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Build ``data/elections/regional_2024_2026.csv`` for all 7 2024–2026 CCAA cycles."""
    cache_dir = raw_cache_dir or get_raw_cache_dir()
    cache_file = cache_dir / "wikipedia_regional_elections.json"
    snap_path = (elections_dir or get_elections_dir()) / "regional_2024_2026.csv"
    if not (cache_file.is_file() and cache_file.stat().st_size > 0):
        if offline:
            if snap_path.is_file():
                with snap_path.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                if len(rows) < 35:
                    raise SchemaValidationError(
                        f"Expected >= 35 rows in {snap_path}, got {len(rows)}"
                    )
                return rows
            raise FileNotFoundError(f"Missing {cache_file} in offline mode.")
        titles_q = urllib.parse.quote("|".join(WIKI_REGIONAL_TITLES))
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=revisions"
            f"&titles={titles_q}&rvslots=main&rvprop=content&formatversion=2&format=json"
        )
        with make_http_client(timeout=45.0, transport=transport) as client:
            raw_bytes = stream_download_bytes(client, url, max_bytes=20 * 1024 * 1024)
        atomic_write_bytes(cache_file, raw_bytes)

    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    pages = payload["query"]["pages"]
    all_records: list[dict[str, Any]] = []
    all_parties: set[str] = set()

    for pdata in pages:
        title = pdata["title"]
        if title not in _REGIONAL_META:
            continue
        edate, codauto, ccaa_name = _REGIONAL_META[title]
        rev = pdata["revisions"][0]["slots"]["main"]["content"]
        ov = _parse_wikitext_regional_overall(title, rev, edate, codauto, ccaa_name)
        if ov is not None:
            all_records.append(ov)
            all_parties.update(ov["shares"].keys())
        prov_rows = _parse_wikitext_regional_constituencies(title, rev, edate, codauto)
        for pr in prov_rows:
            all_records.append(pr)
            all_parties.update(pr["shares"].keys())

    if not all_records:
        raise SchemaValidationError("Parsed 0 regional election records from Wikipedia JSON")

    party_order = sorted(
        all_parties,
        key=lambda p: (
            p not in {"PP", "PSOE", "VOX", "FA", "PODEMOS", "SUMAR", "SALF"},
            p == "OTROS",
            p,
        ),
    )
    all_records.sort(key=lambda r: (r["election_date"], r["scope_type"], r["scope_code"]))
    flat_rows: list[dict[str, Any]] = []
    for r in all_records:
        out: dict[str, Any] = {
            "election_id": r["election_id"],
            "election_date": r["election_date"],
            "scope_type": r["scope_type"],
            "scope_code": r["scope_code"],
            "scope_name": r["scope_name"],
        }
        for p in party_order:
            val = r["shares"].get(p)
            out[f"pct_{p}"] = f"{val:.2f}" if val is not None else ""
        flat_rows.append(out)

    if write_file:
        from elecciones.config import atomic_write_bytes_if_changed

        out_path = (elections_dir or get_elections_dir()) / "regional_2024_2026.csv"
        fieldnames = list(flat_rows[0].keys())
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)
        atomic_write_bytes_if_changed(out_path, buf.getvalue().encode("utf-8"))
    return flat_rows


RTVE_2026_SIGLAS_N_TO_CANON: Final[dict[str, str]] = {
    "PP": "PP",
    "PSOE": "PSOE",
    "VOX": "VOX",
    "F. AMPLIO": "FA",
    "PODEMOS": "PODEMOS",
    "COMP-FV": "COMPROMIS_FV",
    "UPC": "UPC",
    "AA": "ADELANTE",
    "SALF": "SALF",
    "ERC": "ERC",
    "JUNTS": "JUNTS",
    "EH BILDU": "EH_BILDU",
    "PNV": "PNV",
    "GBAI": "GEROA_BAI",
    "BNG": "BNG",
    "CCA": "CCA",
    "UPN-PP": "UPN_PP",
    "TERUEL EXISTE": "TERUEL_EXISTE",
    "SY": "SORIA_YA",
    "PACMA": "PACMA",
    "FO": "FO",
    "ALHORA": "ALHORA",
}


def _map_rtve_2026_party(siglas_n: str | None, cpro: str) -> str:
    """Map an RTVE normalized party token (``siglas_n``) to canonical 27-party ID."""
    key = (siglas_n or "").strip().upper()
    if key == "F. AMPLIO" and cpro == "07":
        return "ARA_MES"
    return RTVE_2026_SIGLAS_N_TO_CANON.get(key, "OTROS")


_RTVE_CCAA_SLUGS: Final[dict[int, str]] = {
    1: "andalucia",
    2: "aragon",
    3: "principado-de-asturias",
    4: "illes-balears",
    5: "canarias",
    6: "cantabria",
    7: "castilla-la-mancha",
    8: "castilla-y-leon",
    9: "catalunya",
    10: "extremadura",
    11: "galicia",
    12: "comunidad-de-madrid",
    13: "comunidad-foral-de-navarra",
    14: "pais-vasco",
    15: "region-de-murcia",
    16: "la-rioja",
    17: "comunitat-valenciana",
    18: "ciudad-de-ceuta",
    19: "ciudad-de-melilla",
}


_RTVE_SLUG_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(r"\A[a-z0-9-]+\Z")
_RTVE_MAX_FALLBACK_SLUGS: Final[int] = 100


def _reject_nonfinite_json(token: str) -> Any:
    raise SchemaValidationError(f"Non-finite JSON constant not allowed: {token!r}")


def _loads_strict_json(raw: bytes | str, context: str) -> Any:
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return json.loads(text, parse_constant=_reject_nonfinite_json)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SchemaValidationError(f"Malformed JSON in {context}: {exc}") from exc


def _require_rtve_int(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise SchemaValidationError(f"{context} must be an integer, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        tok = value.strip()
        if tok.isdigit():
            return int(tok)
    raise SchemaValidationError(
        f"{context} must be a non-negative integer, got {type(value).__name__} ({value!r})"
    )


def _extract_rtve_zonas(mapa_json: Any) -> list[dict[str, Any]]:
    if not isinstance(mapa_json, dict):
        raise SchemaValidationError(
            f"RTVE 2026-mapa.json root must be a JSON object, got {type(mapa_json).__name__}"
        )
    mapa_obj = mapa_json.get("mapa")
    if not isinstance(mapa_obj, dict):
        raise SchemaValidationError("RTVE 2026-mapa.json missing 'mapa' object")
    raw_zonas = mapa_obj.get("zonas")
    if not isinstance(raw_zonas, list):
        raise SchemaValidationError("RTVE 2026-mapa.json missing 'mapa.zonas' list")
    zonas: list[dict[str, Any]] = []
    for idx, z in enumerate(raw_zonas):
        if not isinstance(z, dict):
            raise SchemaValidationError(
                f"RTVE 2026-mapa.json zonas[{idx}] must be an object, got {type(z).__name__}"
            )
        prov_id = _require_rtve_int(z.get("id_provincia"), f"zonas[{idx}].id_provincia")
        if prov_id != 99:
            zonas.append(z)
    return zonas


def _fetch_rtve_2026_bundle(
    cache_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Download RTVE 2026-11 Congress mapa + 52-district participacion JSONs safely."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_cpros_set = set(ALL_CPROS)
    with make_http_client(timeout=30.0, transport=transport) as client:
        mapa_json = _loads_strict_json(
            stream_download_bytes(client, RTVE_CONGRESS_2026_MAPA_URL, max_bytes=10 * 1024 * 1024),
            "RTVE 2026-mapa.json",
        )
        zonas = _extract_rtve_zonas(mapa_json)
        by_norm: dict[str, dict[str, Any]] = {}
        static_slugs: list[str] = []
        for z in zonas:
            raw_norm = z.get("nNormalizado")
            norm = str(raw_norm).strip() if isinstance(raw_norm, str) else ""
            if raw_norm is not None and not isinstance(raw_norm, str):
                raise SchemaValidationError(
                    f"Invalid RTVE nNormalizado type: {type(raw_norm).__name__}"
                )
            if norm:
                if not _RTVE_SLUG_SEGMENT_RE.match(norm):
                    raise SchemaValidationError(f"Invalid RTVE nNormalizado slug: {norm!r}")
                by_norm[norm] = z
            raw_aid = z.get("id_autonomia")
            if (
                isinstance(raw_aid, int)
                and not isinstance(raw_aid, bool)
                and raw_aid in _RTVE_CCAA_SLUGS
                and norm
            ):
                static_slugs.append(f"{_RTVE_CCAA_SLUGS[raw_aid]}/{norm}")

        part_by_cpro: dict[str, dict[str, Any]] = {}
        seen_slugs: set[str] = set()

        def _collect_participacion(slugs: list[str]) -> None:
            for slug in slugs:
                if set(part_by_cpro.keys()) == all_cpros_set:
                    break
                if slug in seen_slugs or "/" not in slug:
                    continue
                seen_slugs.add(slug)
                ccaa, prov = slug.split("/", 1)
                if not _RTVE_SLUG_SEGMENT_RE.match(ccaa) or not _RTVE_SLUG_SEGMENT_RE.match(prov):
                    continue
                u = (
                    f"{RTVE_CONGRESS_2026_PARTICIPACION_BASE}/{ccaa}/{prov}/"
                    f"2026-participacion-{ccaa}-{prov}.json"
                )
                try:
                    raw_part = stream_download_bytes(client, u, max_bytes=5 * 1024 * 1024)
                except httpx.HTTPStatusError:
                    continue
                pj = _loads_strict_json(raw_part, f"RTVE participacion {slug}")
                if not isinstance(pj, dict):
                    raise SchemaValidationError(
                        f"RTVE participacion {slug} must be a JSON object, got {type(pj).__name__}"
                    )
                z = by_norm.get(prov)
                if z is None:
                    p_name = str(pj.get("nombre", "")).lower()
                    for zn in zonas:
                        if str(zn.get("nombre", "")).lower() == p_name:
                            z = zn
                            break
                if z is not None:
                    cpro = f"{_require_rtve_int(z.get('id_provincia'), 'id_provincia'):02d}"
                    if cpro in all_cpros_set:
                        part_by_cpro[cpro] = pj

        if len(static_slugs) == len(ALL_CPROS):
            _collect_participacion(sorted(set(static_slugs)))

        if set(part_by_cpro.keys()) != all_cpros_set:
            try:
                idx_text = stream_download_bytes(
                    client, RTVE_CONGRESS_2026_INDEX_URL, max_bytes=10 * 1024 * 1024
                ).decode("utf-8", errors="replace")
            except httpx.HTTPError:
                if not part_by_cpro:
                    raise
            else:
                prov_slugs = sorted(
                    set(
                        re.findall(
                            r"/generales/2026/congreso/([a-z0-9-]+/[a-z0-9-]+)/",
                            idx_text,
                        )
                    )
                )[:_RTVE_MAX_FALLBACK_SLUGS]
                _collect_participacion(prov_slugs)

    if set(part_by_cpro.keys()) != all_cpros_set:
        missing = sorted(all_cpros_set - set(part_by_cpro.keys()))
        raise SchemaValidationError(f"RTVE 2026-11 participacion missing districts: {missing}")

    atomic_write_text(cache_dir / "2026-mapa.json", json.dumps(mapa_json, ensure_ascii=False))
    atomic_write_text(
        cache_dir / "2026-participacion-all.json",
        json.dumps(part_by_cpro, ensure_ascii=False),
    )
    return mapa_json, part_by_cpro


def build_congress_2026_from_rtve(
    *,
    offline: bool = False,
    refresh: bool = False,
    raw_cache_dir: Path | None = None,
    elections_dir: Path | None = None,
    write_file: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> list[ConstituencyElectionResult]:
    """Build and LOREG-verify ``congress_2026_11.csv`` from RTVE / Interior 29-N JSONs."""
    snap_path = (elections_dir or get_elections_dir()) / "congress_2026_11.csv"
    cache_dir = (raw_cache_dir or get_raw_cache_dir()) / "rtve_2026"
    mapa_path = cache_dir / "2026-mapa.json"
    part_bundle_path = cache_dir / "2026-participacion-all.json"

    if refresh or not mapa_path.is_file() or not part_bundle_path.is_file():
        if offline:
            if not refresh and snap_path.is_file():
                return load_congress_results("2026-11", elections_dir=elections_dir)
            raise FileNotFoundError(
                f"Missing RTVE 2026-11 cache ({mapa_path}, {part_bundle_path}) in offline mode."
            )
        mapa_json, part_by_cpro = _fetch_rtve_2026_bundle(cache_dir, transport=transport)
    else:
        mapa_json = _loads_strict_json(mapa_path.read_text(encoding="utf-8"), str(mapa_path))
        part_by_cpro_raw = _loads_strict_json(
            part_bundle_path.read_text(encoding="utf-8"), str(part_bundle_path)
        )
        if not isinstance(part_by_cpro_raw, dict):
            raise SchemaValidationError(
                f"RTVE participacion cache must be a JSON object: {part_bundle_path}"
            )
        part_by_cpro = part_by_cpro_raw

    from elecciones.models.dhondt import allocate_dhondt_loreg

    zonas = _extract_rtve_zonas(mapa_json)
    zonas_by_cpro: dict[str, dict[str, Any]] = {}
    for z in zonas:
        cpro = f"{_require_rtve_int(z.get('id_provincia'), 'zonas[].id_provincia'):02d}"
        zonas_by_cpro[cpro] = z
    if set(zonas_by_cpro.keys()) != set(ALL_CPROS):
        raise SchemaValidationError(f"RTVE 2026-11 mapa covered {len(zonas_by_cpro)} != 52")

    spec_by_cpro = {row[0]: row for row in PROVINCE_SPECS}
    results: list[ConstituencyElectionResult] = []
    seat_mismatches = 0
    for cpro in ALL_CPROS:
        z = zonas_by_cpro[cpro]
        pj = part_by_cpro.get(cpro)
        if not isinstance(pj, dict):
            raise SchemaValidationError(
                f"RTVE 2026-11 participacion missing object for cpro={cpro}"
            )
        censo = _require_rtve_int(pj.get("escrutado_absoluto"), f"{cpro}.escrutado_absoluto")
        votantes = _require_rtve_int(
            pj.get("participacion_absoluto"), f"{cpro}.participacion_absoluto"
        )
        nulos = _require_rtve_int(pj.get("nulos_absoluto"), f"{cpro}.nulos_absoluto")
        blancos = _require_rtve_int(pj.get("en_blanco_absoluto"), f"{cpro}.en_blanco_absoluto")
        validos = votantes - nulos

        raw_partidos = z.get("partidos")
        if not isinstance(raw_partidos, list):
            raise SchemaValidationError(
                f"RTVE 2026-11 mapa missing 'partidos' list for cpro={cpro}"
            )
        pv: dict[str, int] = defaultdict(int)
        ps: dict[str, int] = defaultdict(int)
        for p_idx, cand in enumerate(raw_partidos):
            if not isinstance(cand, dict):
                raise SchemaValidationError(
                    f"RTVE 2026-11 partidos[{p_idx}] in cpro={cpro} must be an object"
                )
            raw_siglas = cand.get("siglas_n")
            siglas_str = raw_siglas if isinstance(raw_siglas, str) else None
            cid = _map_rtve_2026_party(siglas_str, cpro)
            pv[cid] += _require_rtve_int(cand.get("votos"), f"{cpro}.partidos[{p_idx}].votos")
            ps[cid] += _require_rtve_int(cand.get("escanos"), f"{cpro}.partidos[{p_idx}].escanos")

        res = ConstituencyElectionResult(
            election_id="2026-11",
            cpro=cpro,
            constituency=spec_by_cpro[cpro][1],
            seats=_require_rtve_int(z.get("escanos_total"), f"{cpro}.escanos_total"),
            censo=censo,
            votantes=votantes,
            nulos=nulos,
            validos=validos,
            blancos=blancos,
            party_votes=dict(pv),
            party_seats=dict(ps),
        )
        alloc = allocate_dhondt_loreg(
            res.to_allocation_input(), raise_on_exhaustion=True, include_quotients=False
        )
        for p in set(ps) | set(alloc.seats):
            if ps.get(p, 0) != alloc.seats.get(p, 0):
                seat_mismatches += 1
        results.append(res)

    if seat_mismatches != 0:
        raise SchemaValidationError(
            f"2026-11 RTVE LOREG verification found {seat_mismatches} seat discrepancies"
        )

    if write_file:
        _write_congress_csv(results, snap_path)
    return results


def build_all_elections(
    *,
    offline: bool = False,
    refresh: bool = False,
    raw_cache_dir: Path | None = None,
    elections_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, int]:
    """Build and verify all Congress (2015–2026), EP 2024, and regional snapshots."""
    counts: dict[str, int] = {}
    for eid, code in (
        ("2015-12", "02201512"),
        ("2016-06", "02201606"),
        ("2019-04", "02201904"),
        ("2019-11", "02201911"),
    ):
        res = build_congress_from_dat(
            eid,
            code,
            offline=offline,
            raw_cache_dir=raw_cache_dir,
            elections_dir=elections_dir,
            transport=transport,
        )
        counts[f"congress_{eid}"] = len(res)

    res_23 = build_congress_2023_from_boe(
        offline=offline,
        raw_cache_dir=raw_cache_dir,
        elections_dir=elections_dir,
        transport=transport,
    )
    counts["congress_2023-07"] = len(res_23)

    res_26 = build_congress_2026_from_rtve(
        offline=offline,
        refresh=refresh,
        raw_cache_dir=raw_cache_dir,
        elections_dir=elections_dir,
        transport=transport,
    )
    counts["congress_2026-11"] = len(res_26)

    ep = build_europarl_2024(
        offline=offline,
        raw_cache_dir=raw_cache_dir,
        elections_dir=elections_dir,
        transport=transport,
    )
    counts["europarl_2024-06"] = len(ep)

    reg = build_regional_2024_2026(
        offline=offline,
        raw_cache_dir=raw_cache_dir,
        elections_dir=elections_dir,
        transport=transport,
    )
    counts["regional_2024_2026"] = len(reg)
    return counts


def load_congress_results(
    election_id: str,
    elections_dir: Path | None = None,
) -> list[ConstituencyElectionResult]:
    """Load and schema-validate a committed ``congress_*.csv`` snapshot."""
    if not isinstance(election_id, str) or not _ELECTION_ID_RE.match(election_id):
        raise ValueError(f"Invalid election_id (expected YYYY-MM): {election_id!r}")
    target = (elections_dir or get_elections_dir()) / (
        f"congress_{election_id.replace('-', '_')}.csv"
    )
    if not target.is_file():
        raise FileNotFoundError(f"Missing Congress snapshot: {target}")
    with target.open("r", encoding="utf-8", newline="") as fh:
        return [ConstituencyElectionResult.from_csv_row(row) for row in csv.DictReader(fh)]
