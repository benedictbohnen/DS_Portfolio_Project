"""Zuordnung von Produkten zu Vergleichspaaren (pflanzlich vs. konventionell).

Jedes Produkt wird höchstens einem Paar und einer Gruppe zugeordnet:

    vergleichspaar: z. B. "Fleisch", "Milch", "Käse", ...
    gruppe:         "Pflanzlich" oder "Konventionell"

Die Regeln stehen in PAAR_REGELN. Sie werden der Reihe nach geprüft,
die erste passende Regel gewinnt (spezifische Regeln wie Joghurt/Sahne
stehen deshalb vor Milch).

Verwendung im Notebook:

    from pairs import zuordne_paare, paar_uebersicht
    df = df.join(zuordne_paare(df))
    paar_uebersicht(df)
"""

import numpy as np
import pandas as pd

PFLANZLICH = "Pflanzlich"
KONVENTIONELL = "Konventionell"

# Welche diet_type-Werte pro Seite zulässig sind
VEGAN = ["Vegan"]
NICHT_VEGAN = ["Vegetarisch", "Nicht-vegetarisch"]
NICHT_VEGETARISCH = ["Nicht-vegetarisch"]

# Pflanzliche Alternativen (Muster auf main_category_en, kleingeschrieben)
_PFLANZ_FLEISCH = (
    r"meat analogue|meat cuts substitute|meat substitute|seitan"
    r"|vegetarian (?:vienna )?sausage|vegan sausage|vegetarian patt|vegan patt"
    r"|vegetarian ground|vegan mince|plant-based mince|vegetarian nugget|vegan nugget"
    r"|vegetarian ball|plant-based breaded cutlet|veggie burger|plant-based burger"
    r"|liverwurst spread substitute|spreads with meat-like pieces|frikandel substitute"
)
_PFLANZ_KAESE = r"cheese substitute|cheese spreads substitute|vegan cheese"
_PFLANZ_JOGHURT = (
    r"non-dairy yog|soy (?:milk )?yog|plain soy yog|coconut ?milk yog"
    r"|oat (?:milk )?yog|plant-based yog|almond (?:milk )?yog"
)
_PFLANZ_SAHNE = r"plant-based creams?|oat-based creams?|soy-based creams?"
_PFLANZ_EIS = r"plant-based ice cream|non-dairy ice cream|vegan ice cream"
_PFLANZ_MILCH = (
    r"(?:oat|almond|soy|rice|coconut|pea|spelt|hazelnut|cashew)-based drinks?"
    r"|plant milk|plant-based milk|milk substitute|mixed plant milks"
)
_PFLANZ_STREICHFETT = r"margarine"

# Konventionelle Pendants
_KONV_KAESE = r"chees|camembert|butterkäse|gouda|emmental|mozzarella"
_KONV_JOGHURT = r"yog"
_KONV_SAHNE = r"^(?:whipped |sour |compound dairy |cooking )?creams?$"
_KONV_MILCH = (
    r"^(?:whole |semi-skimmed |skimmed |uht |esl |cow |pasteuri[sz]ed "
    r"|lactose-free |non-homogeni[sz]ed |fresh )?milks?(?: uht)?$"
)
_KONV_BUTTER = r"^(?:sweet cream |mildly soured |salted |unsalted )?butters?$"

# Kategorien, die nie als konventionelles Pendant zählen sollen
_PFLANZLICH_AUSSCHLUSS = (
    r"substitute|analogue|non-dairy|plant|vegan|vegetarian|soy|oat|coconut|almond"
)

PAAR_REGELN = [
    # --- Joghurt -------------------------------------------------------
    dict(paar="Joghurt", gruppe=PFLANZLICH, diet=VEGAN, kategorie=_PFLANZ_JOGHURT),
    dict(
        paar="Joghurt", gruppe=KONVENTIONELL, diet=NICHT_VEGAN,
        kategorie=_KONV_JOGHURT, pnns2=["Milk and yogurt"],
        ausschluss=_PFLANZLICH_AUSSCHLUSS + r"|drink|cereal|chocolate",
    ),
    # --- Käse ----------------------------------------------------------
    dict(paar="Käse", gruppe=PFLANZLICH, diet=VEGAN, kategorie=_PFLANZ_KAESE),
    dict(
        paar="Käse", gruppe=KONVENTIONELL, diet=NICHT_VEGAN,
        kategorie=_KONV_KAESE, pnns2=["Cheese"],
        ausschluss=_PFLANZLICH_AUSSCHLUSS + r"|cake",
    ),
    # --- Sahne ---------------------------------------------------------
    dict(paar="Sahne", gruppe=PFLANZLICH, diet=VEGAN, kategorie=_PFLANZ_SAHNE),
    dict(paar="Sahne", gruppe=KONVENTIONELL, diet=NICHT_VEGAN, kategorie=_KONV_SAHNE),
    # --- Eis -----------------------------------------------------------
    dict(paar="Eis", gruppe=PFLANZLICH, diet=VEGAN, kategorie=_PFLANZ_EIS),
    dict(
        paar="Eis", gruppe=KONVENTIONELL, diet=NICHT_VEGAN,
        kategorie=r"ice cream", pnns2=["Ice cream"],
        ausschluss=_PFLANZLICH_AUSSCHLUSS,
    ),
    # --- Milch ---------------------------------------------------------
    dict(
        paar="Milch", gruppe=PFLANZLICH, diet=VEGAN,
        kategorie=_PFLANZ_MILCH, ausschluss=r"chocolate",
    ),
    dict(paar="Milch", gruppe=KONVENTIONELL, diet=NICHT_VEGAN, kategorie=_KONV_MILCH),
    # --- Streichfett ---------------------------------------------------
    dict(paar="Butter", gruppe=PFLANZLICH, diet=VEGAN, kategorie=_PFLANZ_STREICHFETT),
    dict(paar="Butter", gruppe=KONVENTIONELL, diet=NICHT_VEGAN, kategorie=_KONV_BUTTER),
    # --- Fleisch -------------------------------------------------------
    dict(paar="Fleisch", gruppe=PFLANZLICH, diet=VEGAN, kategorie=_PFLANZ_FLEISCH),
    dict(
        paar="Fleisch", gruppe=KONVENTIONELL, diet=NICHT_VEGETARISCH,
        kategorie=r".", pnns2=["Meat", "Processed meat"],
        ausschluss=_PFLANZLICH_AUSSCHLUSS,
    ),
]


def _regel_maske(df: pd.DataFrame, regel: dict) -> pd.Series:
    """Boolesche Maske: welche Zeilen erfüllen eine einzelne Regel?"""
    kategorie = df["main_category_en"].fillna("").str.lower()

    maske = df["diet_type"].isin(regel["diet"])
    maske &= kategorie.str.contains(regel["kategorie"], regex=True)

    if "pnns2" in regel:
        maske &= df["pnns_groups_2"].isin(regel["pnns2"])
    if "ausschluss" in regel:
        maske &= ~kategorie.str.contains(regel["ausschluss"], regex=True)

    return maske


def zuordne_paare(df: pd.DataFrame, regeln: list[dict] = PAAR_REGELN) -> pd.DataFrame:
    """Ordnet jedem Produkt ein Vergleichspaar und eine Gruppe zu.

    Benötigt die Spalten: diet_type, main_category_en, pnns_groups_2.

    Gibt einen DataFrame mit den Spalten "vergleichspaar" und "gruppe"
    zurück (gleicher Index wie df, NaN wenn keine Regel passt), sodass
    man ihn direkt mit df.join(...) anhängen kann.
    """
    benoetigt = {"diet_type", "main_category_en", "pnns_groups_2"}
    fehlend = benoetigt - set(df.columns)
    if fehlend:
        raise KeyError(f"Fehlende Spalten: {sorted(fehlend)}")

    masken = [_regel_maske(df, r) for r in regeln]

    # np.select nimmt die erste zutreffende Bedingung -> Reihenfolge = Priorität
    paar = np.select(masken, [r["paar"] for r in regeln], default=None)
    gruppe = np.select(masken, [r["gruppe"] for r in regeln], default=None)

    return pd.DataFrame({"vergleichspaar": paar, "gruppe": gruppe}, index=df.index)


def paar_uebersicht(df: pd.DataFrame) -> pd.DataFrame:
    """Anzahl Produkte je Paar und Gruppe (zur Kontrolle der Zuordnung)."""
    return (
        df.dropna(subset=["vergleichspaar"])
        .groupby(["vergleichspaar", "gruppe"])
        .size()
        .unstack(fill_value=0)
        .loc[:, [PFLANZLICH, KONVENTIONELL]]
    )


def kategorien_je_paar(df: pd.DataFrame, paar: str, gruppe: str, n: int = 20) -> pd.Series:
    """Häufigste main_category_en-Werte in einem Paar, um die Regeln zu prüfen."""
    maske = (df["vergleichspaar"] == paar) & (df["gruppe"] == gruppe)
    return df.loc[maske, "main_category_en"].value_counts().head(n)
