"""Canonical catalog of verified compliant S3 segments for Phase 1 & ablation stages."""
from __future__ import annotations

from dataclasses import dataclass

from ink3d.data.tifxyz import S3_BASE


@dataclass(frozen=True)
class LabeledSegmentSpec:
    name: str
    scroll: str
    volume_id: str
    voxel_size_um: float
    zarr_url: str
    tifxyz_url: str
    inklabels_url: str | None
    supervision_url: str | None
    split: str  # "train" | "val" | "cross_scroll_val" | "gp_holdout_eval"
    pyramid_level: int = 0
    normal_sign: float = 1.0
    label_pyramid_level: int | None = None

    @property
    def effective_label_level(self) -> int:
        return self.pyramid_level if self.label_pyramid_level is None else self.label_pyramid_level


PHERC0139_VOL_URL = f"{S3_BASE}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
PHERC0139_VOL_PAG0_URL = f"{S3_BASE}/PHerc0139/volumes/20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr"
PHERC0139_VOL_PAG50_URL = f"{S3_BASE}/PHerc0139/volumes/20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr"
PHERC0139_VOL_2UM_URL = f"{S3_BASE}/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr"
PHERC0211_VOL_URL = f"{S3_BASE}/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr"
PHERC1667_VOL_2UM_URL = f"{S3_BASE}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
PHERCPARIS4_VOL_2UM_URL = f"{S3_BASE}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr"
PHERC0814_VOL_2UM_URL = f"{S3_BASE}/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr"
PHERC0814_VOL_9UM_URL = f"{S3_BASE}/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr"
PHERC0009B_VOL_2UM_URL = f"{S3_BASE}/PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr"
PHERC0009B_VOL_8UM_URL = f"{S3_BASE}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
PHERC0841_VOL_2UM_URL = f"{S3_BASE}/PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr"
PHERC0841_VOL_9UM_URL = f"{S3_BASE}/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"
PHERC0500P2_VOL_2UM_URL = f"{S3_BASE}/PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr"
PHERC0500P2_VOL_4UM_URL = f"{S3_BASE}/PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr"
PHERC0500P2_VOL_9UM_URL = f"{S3_BASE}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr"

_PHERC0139_NATIVE9 = [
    ("w035", "20260317000000-w035_2026031718", "20260317000000", "train"),
    ("w039", "20260302000000-w039_2026030210", "20260302000000", "train"),
    ("w040", "20250831000000-w040_2025083102", "20250831000000", "train"),
    ("w041", "20260108000000-w041_2026010816", "20260108000000", "train"),
    ("w044", "20260115000000-w044_2026011522", "20260115000000", "val"),
]

L0_NATIVE9_SEGMENTS: dict[str, LabeledSegmentSpec] = {
    short: LabeledSegmentSpec(
        name=short,
        scroll="PHerc0139",
        volume_id="20250728140407",
        voxel_size_um=9.362,
        zarr_url=PHERC0139_VOL_URL,
        tifxyz_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/mesh/{ts}-on-20250728140407-9.362um.tifxyz",
        inklabels_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/9.362um-volume-20250728140407/20260918/inklabels.zarr",
        supervision_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/9.362um-volume-20250728140407/20260918/supervision.zarr",
        split=split,
        pyramid_level=0,
        normal_sign=1.0,
    )
    for short, s3_seg, ts, split in _PHERC0139_NATIVE9
}

# Verified non-GP multi-scroll training segments at level=2 (9.596 - 9.600 um effective voxel size).
# Normal convention verified directly against CT profiles (all +1.0: papyrus -> recto -> air).
_PHERC1667_L2 = [
    ("1667_w013", "20240304141531-w013_20240304141531_flatboi", "20240304141531"),
    ("1667_w018", "20240304144031-w018_20240304144031_flatboi", "20240304144031"),
    ("1667_w023", "20240304161941-w023_20240304161941_flatboi", "20240304161941"),
    ("1667_w029", "20251212185248-w029_20251212185248662_flatboi", "20251212185248"),
    ("1667_w031", "20251223230000-w031_2025122323_flatboi", "20251223230000"),
]

_PHERCPARIS4_L2 = [
    ("p4_0702", "20230702185753"),
    ("p4_0929", "20230929220926"),
    ("p4_1007", "20231007101619"),
    ("p4_1012", "20231012184424"),
    ("p4_1016", "20231016151002"),
    ("p4_1031", "20231031143852"),
    ("p4_1106", "20231106155351"),
    ("p4_1210", "20231210121321"),
]

L1_MULTISCROLL_SEGMENTS: dict[str, LabeledSegmentSpec] = {
    **{
        short: LabeledSegmentSpec(
            name=short,
            scroll="PHerc1667",
            volume_id="20251217075048",
            voxel_size_um=9.596,
            zarr_url=PHERC1667_VOL_2UM_URL,
            tifxyz_url=f"{S3_BASE}/PHerc1667/segments/{s3_seg}/mesh/{ts}-on-20251217075048-2.399um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc1667/segments/{s3_seg}/ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc1667/segments/{s3_seg}/ink-labels/2.399um-volume-20251217075048/20260918/supervision.zarr",
            split="train",
            pyramid_level=2,
            normal_sign=1.0,
        )
        for short, s3_seg, ts in _PHERC1667_L2
    },
    **{
        short: LabeledSegmentSpec(
            name=short,
            scroll="PHercParis4",
            volume_id="20260411134726",
            voxel_size_um=9.600,
            zarr_url=PHERCPARIS4_VOL_2UM_URL,
            tifxyz_url=f"{S3_BASE}/PHercParis4/segments/{s3_seg}/mesh/{s3_seg}-on-20260411134726-2.4um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHercParis4/segments/{s3_seg}/ink-labels/2.4um-volume-20260411134726/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHercParis4/segments/{s3_seg}/ink-labels/2.4um-volume-20260411134726/20260918/supervision.zarr",
            split="train",
            pyramid_level=2,
            normal_sign=1.0,
        )
        for short, s3_seg in _PHERCPARIS4_L2
    },
}

# Additional verified non-GP scrolls & segments (expands training diversity from 3 -> 6 scrolls!).
# All normal signs verified +1.0 (papyrus -> recto -> air) directly via 5-patch CT normal profiles.
_PHERC0841_L2 = [
    ("0841_w00", "20260220213127-w00", "20260220213127"),
    ("0841_ag1", "20260220214732-auto_grown_20260220144552896", "20260220214732"),
    ("0841_ag2", "20260221022814-auto_grown_20260220174252405", "20260221022814"),
]

_PHERC0139_EXTRA_L2 = [
    ("0139_w030", "20250108000005-w030_2025010818", "20250108000005"),
    ("0139_w043", "20260112000000-w043_2026011217", "20260112000000"),
    ("0139_w045", "20260126000000-w045_2026012619", "20260126000000"),
]

L2_EXTRA_MULTISCROLL_SEGMENTS: dict[str, LabeledSegmentSpec] = {
    "0009B_hr": LabeledSegmentSpec(
        name="0009B_hr",
        scroll="PHerc0009B",
        volume_id="20250820154339",
        voxel_size_um=9.604,
        zarr_url=PHERC0009B_VOL_2UM_URL,
        tifxyz_url=(
            f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
            "mesh/20250919125754-on-20250820154339-2.401um.tifxyz"
        ),
        inklabels_url=(
            f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
            "ink-labels/2.401um-volume-20250820154339/20260918/inklabels.zarr"
        ),
        supervision_url=(
            f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
            "ink-labels/2.401um-volume-20250820154339/20260918/supervision.zarr"
        ),
        split="train",
        pyramid_level=2,
        normal_sign=1.0,
    ),
    "0500P2_1": LabeledSegmentSpec(
        name="0500P2_1",
        scroll="PHerc0500P2",
        volume_id="20250526151718",
        voxel_size_um=8.860,
        zarr_url=PHERC0500P2_VOL_2UM_URL,
        tifxyz_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "mesh/20250825181859-on-20250526151718-2.215um.tifxyz"
        ),
        inklabels_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "ink-labels/2.215um-volume-20250526151718/20260918/inklabels.zarr"
        ),
        supervision_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "ink-labels/2.215um-volume-20250526151718/20260918/supervision.zarr"
        ),
        split="train",
        pyramid_level=2,
        normal_sign=1.0,
    ),
    "1667_w028": LabeledSegmentSpec(
        name="1667_w028",
        scroll="PHerc1667",
        volume_id="20251217075048",
        voxel_size_um=9.596,
        zarr_url=PHERC1667_VOL_2UM_URL,
        tifxyz_url=(
            f"{S3_BASE}/PHerc1667/segments/20251208130119-w028_20251208130119156_flatboi/"
            "mesh/20251208130119-on-20251217075048-2.399um.tifxyz"
        ),
        inklabels_url=(
            f"{S3_BASE}/PHerc1667/segments/20251208130119-w028_20251208130119156_flatboi/"
            "ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr"
        ),
        supervision_url=(
            f"{S3_BASE}/PHerc1667/segments/20251208130119-w028_20251208130119156_flatboi/"
            "ink-labels/2.399um-volume-20251217075048/20260918/supervision.zarr"
        ),
        split="train",
        pyramid_level=2,
        normal_sign=1.0,
    ),
    **{
        short: LabeledSegmentSpec(
            name=short,
            scroll="PHerc0841",
            volume_id="20260319124803",
            voxel_size_um=9.612,
            zarr_url=PHERC0841_VOL_2UM_URL,
            tifxyz_url=f"{S3_BASE}/PHerc0841/segments/{s3_seg}/mesh/{ts}-on-20260319124803-2.403um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc0841/segments/{s3_seg}/ink-labels/2.403um-volume-20260319124803/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc0841/segments/{s3_seg}/ink-labels/2.403um-volume-20260319124803/20260918/supervision.zarr",
            split="train",
            pyramid_level=2,
            normal_sign=1.0,
        )
        for short, s3_seg, ts in _PHERC0841_L2
    },
    **{
        short: LabeledSegmentSpec(
            name=short,
            scroll="PHerc0139",
            volume_id="20260102150214",
            voxel_size_um=9.596,
            zarr_url=PHERC0139_VOL_2UM_URL,
            tifxyz_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/mesh/{ts}-on-20260102150214-2.399um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/2.399um-volume-20260102150214/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/2.399um-volume-20260102150214/20260918/supervision.zarr",
            split="train",
            pyramid_level=2,
            normal_sign=1.0,
        )
        for short, s3_seg, ts in _PHERC0139_EXTRA_L2
    },
}

# Pristine unseen cross-scroll quantitative evaluation scroll (PHerc0814, level=2 = 9.596 um, NEVER train!)
CROSS_SCROLL_VAL_PHERC0814 = LabeledSegmentSpec(
    name="46527",
    scroll="PHerc0814",
    volume_id="20260309142202",
    voxel_size_um=9.596,
    zarr_url=PHERC0814_VOL_2UM_URL,
    tifxyz_url=(
        f"{S3_BASE}/PHerc0814/segments/20260226000000-46527_2um_try2/"
        "mesh/20260226000000-on-20260309142202-2.399um.tifxyz"
    ),
    inklabels_url=(
        f"{S3_BASE}/PHerc0814/segments/20260226000000-46527_2um_try2/"
        "ink-labels/2.399um-volume-20260309142202/20260918/inklabels.zarr"
    ),
    supervision_url=(
        f"{S3_BASE}/PHerc0814/segments/20260226000000-46527_2um_try2/"
        "ink-labels/2.399um-volume-20260309142202/20260918/supervision.zarr"
    ),
    split="cross_scroll_val",
    pyramid_level=2,
    normal_sign=1.0,
)

# Clean cross-scroll 2027 GP lower-2/3 holdout (z in [7538, 9311], safe_max=12688, NEVER train!)
GP_HOLDOUT_CROP1711 = LabeledSegmentSpec(
    name="crop1711",
    scroll="PHerc0211",
    volume_id="20250821151803",
    voxel_size_um=9.362,
    zarr_url=PHERC0211_VOL_URL,
    tifxyz_url=(
        f"{S3_BASE}/PHerc0211/segments/20261028201525-crop1711-lines123-v9/"
        "mesh/20261028201525-on-20250821151803-9.362um.tifxyz"
    ),
    inklabels_url=None,
    supervision_url=None,
    split="gp_holdout_eval",
    pyramid_level=0,
    normal_sign=1.0,
)

# ---------------------------------------------------------------------------
# True GP-protocol native ~9 um (113-116 keV) non-GP labeled catalog
# Every segment uses a native 8.640-9.366 um volume & native mesh (pyramid_level=0),
# paired with UV-aligned inklabels (rescaled by exact physical UV ratio when
# label_pyramid_level=2 comes from the scroll's 2.4 um ink-label zarr).
# ---------------------------------------------------------------------------

# Strictly unseen 7th scroll at NATIVE 9.362 um / 113 keV (true GP protocol — NEVER train!)
CROSS_SCROLL_VAL_PHERC0814_NATIVE9 = LabeledSegmentSpec(
    name="46527_native9",
    scroll="PHerc0814",
    volume_id="20250804134230",
    voxel_size_um=9.362,
    zarr_url=PHERC0814_VOL_9UM_URL,
    tifxyz_url=(
        f"{S3_BASE}/PHerc0814/segments/20260226000000-46527_2um_try2/"
        "mesh/20260226000000-on-20250804134230-9.362um.tifxyz"
    ),
    inklabels_url=(
        f"{S3_BASE}/PHerc0814/segments/20260226000000-46527_2um_try2/"
        "ink-labels/2.399um-volume-20260309142202/20260918/inklabels.zarr"
    ),
    supervision_url=(
        f"{S3_BASE}/PHerc0814/segments/20260226000000-46527_2um_try2/"
        "ink-labels/2.399um-volume-20260309142202/20260918/supervision.zarr"
    ),
    split="cross_scroll_val",
    pyramid_level=0,
    normal_sign=1.0,
    label_pyramid_level=2,
)

# Native 8.640 um / 116 keV non-GP labeled segment (matches the 4/13 116 keV GP volumes!)
VAL_116KEV_PHERC0009B_NATIVE8 = LabeledSegmentSpec(
    name="0009B_native8",
    scroll="PHerc0009B",
    volume_id="20250521125136",
    voxel_size_um=8.640,
    zarr_url=PHERC0009B_VOL_8UM_URL,
    tifxyz_url=(
        f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
        "mesh/20250919125754-on-20250521125136-8.64um.tifxyz"
    ),
    inklabels_url=(
        f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
        "ink-labels/2.401um-volume-20250820154339/20260918/inklabels.zarr"
    ),
    supervision_url=(
        f"{S3_BASE}/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
        "ink-labels/2.401um-volume-20250820154339/20260918/supervision.zarr"
    ),
    split="val",
    pyramid_level=0,
    normal_sign=1.0,
    label_pyramid_level=2,
)

NATIVE_GP_PROTOCOL_SEGMENTS: dict[str, LabeledSegmentSpec] = {
    **L0_NATIVE9_SEGMENTS,
    **{
        f"{short}_native9": LabeledSegmentSpec(
            name=f"{short}_native9",
            scroll="PHerc0139",
            volume_id="20250728140407",
            voxel_size_um=9.362,
            zarr_url=PHERC0139_VOL_URL,
            tifxyz_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/mesh/{ts}-on-20250728140407-9.362um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/2.399um-volume-20260102150214/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/2.399um-volume-20260102150214/20260918/supervision.zarr",
            split="train",
            pyramid_level=0,
            normal_sign=1.0,
            label_pyramid_level=2,
        )
        for short, s3_seg, ts in _PHERC0139_EXTRA_L2
    },
    **{
        f"{short}_native9": LabeledSegmentSpec(
            name=f"{short}_native9",
            scroll="PHerc0841",
            volume_id="20250821151531",
            voxel_size_um=9.366,
            zarr_url=PHERC0841_VOL_9UM_URL,
            tifxyz_url=f"{S3_BASE}/PHerc0841/segments/{s3_seg}/mesh/{ts}-on-20250821151531-9.366um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc0841/segments/{s3_seg}/ink-labels/2.403um-volume-20260319124803/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc0841/segments/{s3_seg}/ink-labels/2.403um-volume-20260319124803/20260918/supervision.zarr",
            split="train",
            pyramid_level=0,
            normal_sign=1.0,
            label_pyramid_level=2,
        )
        for short, s3_seg, ts in _PHERC0841_L2
    },
    "0500P2_native9": LabeledSegmentSpec(
        name="0500P2_native9",
        scroll="PHerc0500P2",
        volume_id="20250820143440",
        voxel_size_um=9.362,
        zarr_url=PHERC0500P2_VOL_9UM_URL,
        tifxyz_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "mesh/20250825181859-on-20250820143440-9.362um.tifxyz"
        ),
        inklabels_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "ink-labels/2.215um-volume-20250526151718/20260918/inklabels.zarr"
        ),
        supervision_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "ink-labels/2.215um-volume-20250526151718/20260918/supervision.zarr"
        ),
        split="train",
        pyramid_level=0,
        normal_sign=1.0,
        label_pyramid_level=2,
    ),
    "0009B_native8": VAL_116KEV_PHERC0009B_NATIVE8,
}

# ---------------------------------------------------------------------------
# Phase 9 Data Diversity Catalog (8.63-9.60 um effective voxel pitch, 100% non-GP)
# Strictly excludes PHerc0814, PHerc0139/w044, PHerc0009B, and all 13 GP volumes.
# ---------------------------------------------------------------------------
_PHERC0139_ALL_TRAIN_NATIVE9 = [
    (short, s3_seg, ts, "9.362um-volume-20250728140407", 0)
    for short, s3_seg, ts, split in _PHERC0139_NATIVE9
    if split == "train"
] + [
    (short, s3_seg, ts, "2.399um-volume-20260102150214", 2)
    for short, s3_seg, ts in _PHERC0139_EXTRA_L2
]

DIVERSE_CORE4_EXTRA_SEGMENTS: dict[str, LabeledSegmentSpec] = {
    # 4th physical scroll: PHercParis4 (8 labeled segs at L2 = 9.600 um / 78 keV)
    **{k: v for k, v in L1_MULTISCROLL_SEGMENTS.items() if v.scroll == "PHercParis4"},
    # Voxel-pitch bridge (8.634 um / 111 keV matching 8.640 um GP scrolls): PHerc0500P2 4.317um @ L1
    "0500P2_8p63um": LabeledSegmentSpec(
        name="0500P2_8p63um",
        scroll="PHerc0500P2",
        volume_id="20250528085330",
        voxel_size_um=8.634,
        zarr_url=PHERC0500P2_VOL_4UM_URL,
        tifxyz_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "mesh/20250825181859-on-20250528085330-4.317um.tifxyz"
        ),
        inklabels_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "ink-labels/2.215um-volume-20250526151718/20260918/inklabels.zarr"
        ),
        supervision_url=(
            f"{S3_BASE}/PHerc0500P2/segments/20250825181859--1/"
            "ink-labels/2.215um-volume-20250526151718/20260918/supervision.zarr"
        ),
        split="train",
        pyramid_level=1,
        normal_sign=1.0,
        label_pyramid_level=2,
    ),
    # Paganin phase-contrast kernel diversity (pag0 = sharp, pag50 = medium) on PHerc0139 train segs
    **{
        f"{short}_pag0": LabeledSegmentSpec(
            name=f"{short}_pag0",
            scroll="PHerc0139",
            volume_id="20251107132835",
            voxel_size_um=9.362,
            zarr_url=PHERC0139_VOL_PAG0_URL,
            tifxyz_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/mesh/{ts}-on-20251107132835-9.362um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/{lbl_vol}/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/{lbl_vol}/20260918/supervision.zarr",
            split="train",
            pyramid_level=0,
            normal_sign=1.0,
            label_pyramid_level=lbl_lv,
        )
        for short, s3_seg, ts, lbl_vol, lbl_lv in _PHERC0139_ALL_TRAIN_NATIVE9
    },
    **{
        f"{short}_pag50": LabeledSegmentSpec(
            name=f"{short}_pag50",
            scroll="PHerc0139",
            volume_id="20251107135911",
            voxel_size_um=9.362,
            zarr_url=PHERC0139_VOL_PAG50_URL,
            tifxyz_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/mesh/{ts}-on-20251107135911-9.362um.tifxyz",
            inklabels_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/{lbl_vol}/20260918/inklabels.zarr",
            supervision_url=f"{S3_BASE}/PHerc0139/segments/{s3_seg}/ink-labels/{lbl_vol}/20260918/supervision.zarr",
            split="train",
            pyramid_level=0,
            normal_sign=1.0,
            label_pyramid_level=lbl_lv,
        )
        for short, s3_seg, ts, lbl_vol, lbl_lv in _PHERC0139_ALL_TRAIN_NATIVE9
    },
}

# 5th physical scroll (kept isolated for clean LOSO gating vs Diverse4): PHerc1667 (6 segs @ L2 = 9.596 um / 78 keV)
DIVERSE_PHERC1667_SEGMENTS: dict[str, LabeledSegmentSpec] = {
    **{k: v for k, v in L1_MULTISCROLL_SEGMENTS.items() if v.scroll == "PHerc1667"},
    "1667_w028": L2_EXTRA_MULTISCROLL_SEGMENTS["1667_w028"],
}

