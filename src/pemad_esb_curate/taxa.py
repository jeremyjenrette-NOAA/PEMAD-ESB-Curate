"""The taxonomy tree: the single source of label strings.

Labels are `Genus` or `Genus_species`. A genus-only box (`Cancer`,
`Henricia`, `Sclerasterias`) is evidence for its genus and never a species of
its own. `report_level` says how far down estimates are reported.

Above the genera sits one class per system that has one (`Asteroidea` for
stars): a box labeled with it is a confirmed animal of that system whose genus
is unknown. It has no genus and is never a parent of the genera.
"""
from __future__ import annotations

from typing import Dict, List, Optional

# (system, genus, report_level, [(species epithet, common name), ...])
TREE = [
    ("crab", "Cancer", "species", [("borealis", "Jonah crab"), ("irroratus", "Atlantic rock crab")]),
    ("star", "Asterias", "species", [("forbesi", "Forbes sea star"), ("vulgaris", "northern sea star")]),
    ("star", "Astropecten", "species", [("americanus", "margined sea star")]),
    ("star", "Leptasterias", "species", [("tenera", "slender sea star")]),
    ("star", "Henricia", "genus", []),
    ("star", "Sclerasterias", "genus", []),
]

# (system, label, common name): a top level above every genus of the system
CLASSES = [
    ("star", "Asteroidea", "sea star, genus unknown"),
]

# Spellings found in older ground truth, taxonomy JSONs and model outputs.
ALIASES = {
    "jonah_crab": "Cancer_borealis",
    "borealis": "Cancer_borealis",
    "rock_crab": "Cancer_irroratus",
    "irroratus": "Cancer_irroratus",
    "cancer_sp": "Cancer",
    "cancer_crab": "Cancer",
    "henricia_sp": "Henricia",
    "sclerasterias_sp": "Sclerasterias",
    "forbesi": "Asterias_forbesi",
    "vulgaris": "Asterias_vulgaris",
    "americanus": "Astropecten_americanus",
    "tenera": "Leptasterias_tenera",
    "starfish": "Asteroidea",
    "sea_star": "Asteroidea",
    "star_sp": "Asteroidea",
}


def taxon_rows() -> List[Dict]:
    """Rows for the `taxa` table: classes, then genera first so species can point at them."""
    rows = [dict(system=system, rank="class", label=label, genus=None, species=None, common_name=common,
                 parent_label=None, report_level="class") for system, label, common in CLASSES]
    for system, genus, report_level, species in TREE:
        rows.append(dict(system=system, rank="genus", label=genus, genus=genus, species=None,
                         common_name=None, parent_label=None, report_level=report_level))
        for epithet, common in species:
            rows.append(dict(system=system, rank="species", label=f"{genus}_{epithet}", genus=genus,
                             species=epithet, common_name=common, parent_label=genus,
                             report_level="species"))
    return rows


def labels() -> Dict[str, Dict]:
    return {r["label"]: r for r in taxon_rows()}


def normalize_label(raw: str) -> Optional[str]:
    """Map any known spelling onto a canonical label; None if unknown.

    Matching ignores case and treats spaces as underscores, so
    'Astropecten_americanus', 'astropecten americanus' and 'americanus'
    all map to 'Astropecten_americanus'.
    """
    if raw is None:
        return None
    key = str(raw).strip().replace(" ", "_")
    canon = {k.lower(): k for k in labels()}
    if key.lower() in canon:
        return canon[key.lower()]
    return ALIASES.get(key.lower())
