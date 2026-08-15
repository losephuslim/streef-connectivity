"""The three-tier channel identity chain.

::

    vhdr channel order        sub-01: 133   every trace on disk, incl. MKR/ECG/EMG/resp
            |                              -- position here is a BYTE OFFSET, nothing more
    channels.tsv metadata     sub-01: 133   type, status; the only place 'bad' is recorded
            |                              -- filtered to type in {ECOG, SEEG} -> 112
    ch_select analysis nodes  sub-01: 104   authoritative, ORDERED, matches SC/EC dimensions

These are three different index spaces and they are not interchangeable. Getting
this wrong produces a pipeline that runs perfectly and reports the wrong
electrodes -- the failure is silent all the way to the CCEP waveforms.

Reader cross-validation cannot catch it. MNE and the custom reader both take
channel order from the same vhdr, so a mapping bug moves both identically. This
module is therefore validated on its own, against the synthetic ``subset`` case
and against the published SC/EC matrix dimensions.

Rules (all hard errors, never warnings):
  * match on channel NAME, never on position
  * duplicate name anywhere -> error
  * ch_select entry absent from vhdr or channels.tsv -> error
  * ch_select entry marked status=bad -> error, do not drop it quietly
  * final node count must equal the SC/EC matrix dimension
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .io import DatasetError, RunPaths, parse_vhdr, read_json, read_tsv

ANALYSIS_TYPES = ("ECOG", "SEEG")


class ChannelMappingError(DatasetError):
    """Any inconsistency in the identity chain."""


@dataclass(frozen=True)
class ChannelMap:
    """Resolved identity chain for one run.

    Attributes
    ----------
    node_names
        The analysis nodes in ``ch_select`` order. This ordering is authoritative
        and is the column order of every array the pipeline produces.
    node_to_vhdr
        ``node_to_vhdr[i]`` is the vhdr row index (= byte-offset channel index)
        holding the trace for ``node_names[i]``. This is the only array allowed
        to translate between the two spaces.
    """

    subject: str
    run: str
    vhdr_names: list[str]
    node_names: list[str]
    node_to_vhdr: np.ndarray
    channels_tsv: pd.DataFrame
    electrodes: pd.DataFrame
    modality: str
    notes: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.node_names)

    @property
    def n_vhdr(self) -> int:
        return len(self.vhdr_names)

    def index_of(self, name: str) -> int:
        """Analysis-node index for a channel name. Errors if it is not a node."""
        try:
            return self.node_names.index(name)
        except ValueError:
            raise ChannelMappingError(
                f"{self.subject}/{self.run}: '{name}' is not an analysis node. "
                f"It may exist in the recording but it is not in ch_select."
            ) from None

    def picks(self) -> list[int]:
        """vhdr indices to hand to a reader, in analysis-node order."""
        return self.node_to_vhdr.tolist()

    def soz_mask(self) -> np.ndarray:
        """Boolean SOZ flag per analysis node, from the derivative's ``soz_select``."""
        return np.asarray(self.notes["soz_select"], dtype=bool)

    def coordinates(self) -> np.ndarray:
        """``(n_nodes, 3)`` electrode coordinates in ch_select order."""
        return np.asarray(self.notes["xyz"], dtype=float)


def _require_unique(names, where: str) -> None:
    seen, dupes = set(), []
    for n in names:
        if n in seen:
            dupes.append(n)
        seen.add(n)
    if dupes:
        raise ChannelMappingError(
            f"{where}: duplicate channel names {sorted(set(dupes))}. "
            "Name-based mapping is impossible while duplicates exist."
        )


def load_ch_select(subject: str, root: Path) -> dict:
    """``ch_select`` / ``soz_select`` / coordinates from the Effective_Connectivity
    derivative. This file defines the analysis nodes and their canonical order."""
    from scipy.io import loadmat

    sub = f"sub-STREEF{subject}"
    path = root / "derivatives" / sub / f"{sub}_ses-1_Effective_Connectivity.mat"
    if not path.is_file():
        raise ChannelMappingError(f"missing derivative: {path}")
    mat = loadmat(path, squeeze_me=True)

    names = [str(c).strip() for c in np.atleast_1d(mat["ch_select"])]
    soz = np.atleast_1d(np.asarray(mat["soz_select"])).astype(bool)
    xyz = np.column_stack([
        np.atleast_1d(np.asarray(mat[k], dtype=float))
        for k in ("x_select", "y_select", "z_select")
    ])
    ec = np.asarray(mat["EC_matrix"])

    if not (len(names) == len(soz) == len(xyz) == ec.shape[0] == ec.shape[1]):
        raise ChannelMappingError(
            f"{sub}: derivative is internally inconsistent -- ch_select={len(names)}, "
            f"soz_select={len(soz)}, xyz={len(xyz)}, EC={ec.shape}"
        )
    _require_unique(names, f"{sub} ch_select")
    return {"names": names, "soz": soz, "xyz": xyz, "ec_published": ec,
            "modality": str(mat.get("modality", "")).strip()}


def load_sc(subject: str, root: Path) -> np.ndarray:
    from scipy.io import loadmat

    sub = f"sub-STREEF{subject}"
    path = root / "derivatives" / sub / f"{sub}_ses-1_Structural_Connectivity.mat"
    if not path.is_file():
        raise ChannelMappingError(f"missing derivative: {path}")
    return np.asarray(loadmat(path, squeeze_me=True)["SC_matrix"])


def build_channel_map(paths: RunPaths, root: Path) -> ChannelMap:
    """Resolve the identity chain for one run, or raise explaining exactly why not."""
    vhdr = parse_vhdr(paths.vhdr)
    vhdr_names = vhdr["ch_names"]
    _require_unique(vhdr_names, f"{paths.label} vhdr")

    tsv = read_tsv(paths.channels)
    if "name" not in tsv.columns:
        raise ChannelMappingError(f"{paths.channels.name}: no 'name' column")
    tsv["name"] = tsv["name"].str.strip()
    _require_unique(tsv["name"], f"{paths.label} channels.tsv")

    # Tier 1 -> Tier 2. Same *set* is required; same ORDER is checked but not
    # required, because we never index by position.
    set_vhdr, set_tsv = set(vhdr_names), set(tsv["name"])
    if set_vhdr != set_tsv:
        raise ChannelMappingError(
            f"{paths.label}: vhdr and channels.tsv disagree.\n"
            f"  only in vhdr: {sorted(set_vhdr - set_tsv)[:10]}\n"
            f"  only in tsv : {sorted(set_tsv - set_vhdr)[:10]}"
        )
    order_matches = list(tsv["name"]) == vhdr_names

    # Tier 3: the authoritative analysis-node list.
    sel = load_ch_select(paths.subject, root)
    node_names = sel["names"]

    vhdr_pos = {n: i for i, n in enumerate(vhdr_names)}
    missing = [n for n in node_names if n not in vhdr_pos]
    if missing:
        raise ChannelMappingError(
            f"{paths.label}: {len(missing)} ch_select nodes are absent from the "
            f"recording: {missing[:10]}. Refusing to analyse a partial montage."
        )

    tsv_by_name = tsv.set_index("name")
    status = tsv_by_name["status"].reindex(node_names)
    bad = [n for n, s in status.items() if str(s).lower() == "bad"]
    if bad:
        raise ChannelMappingError(
            f"{paths.label}: {len(bad)} analysis nodes are marked status=bad in "
            f"channels.tsv: {bad[:10]}.\n"
            "ch_select is supposed to already exclude bad channels, so this is a "
            "contradiction between the derivative and the raw metadata -- "
            "investigate rather than drop them."
        )

    types = tsv_by_name["type"].reindex(node_names)
    non_analysis = [f"{n}({t})" for n, t in types.items() if t not in ANALYSIS_TYPES]
    if non_analysis:
        raise ChannelMappingError(
            f"{paths.label}: analysis nodes with non-ECOG/SEEG type: {non_analysis[:10]}"
        )
    modality_set = set(types.dropna())
    if len(modality_set) != 1:
        raise ChannelMappingError(
            f"{paths.label}: mixed channel types among analysis nodes: {modality_set}"
        )
    modality = modality_set.pop()

    node_to_vhdr = np.array([vhdr_pos[n] for n in node_names], dtype=int)

    electrodes = read_tsv(paths.electrodes)
    electrodes["name"] = electrodes["name"].str.strip()
    elec_missing = [n for n in node_names if n not in set(electrodes["name"])]
    if elec_missing:
        raise ChannelMappingError(
            f"{paths.label}: analysis nodes absent from electrodes.tsv "
            f"(no coordinates/group): {elec_missing[:10]}"
        )
    elec_by_name = electrodes.set_index("name").reindex(node_names)

    notes = {
        "soz_select": sel["soz"],
        "xyz": sel["xyz"],
        "ec_published": sel["ec_published"],
        "derivative_modality": sel["modality"],
        "tsv_order_matches_vhdr": order_matches,
        "n_vhdr": len(vhdr_names),
        "n_tsv_analysis_type": int(tsv["type"].isin(ANALYSIS_TYPES).sum()),
        "n_nodes": len(node_names),
        "groups": elec_by_name["group"].tolist(),
        "hemisphere": elec_by_name["hemisphere"].tolist(),
        "non_analysis_channels": sorted(set_vhdr - set(node_names)),
        "ieeg_electrode_groups": read_json(paths.ieeg_json).get(
            "iEEGElectrodeGroups", ""),
    }

    return ChannelMap(
        subject=paths.subject, run=paths.run, vhdr_names=vhdr_names,
        node_names=node_names, node_to_vhdr=node_to_vhdr, channels_tsv=tsv,
        electrodes=elec_by_name.reset_index(), modality=modality, notes=notes,
    )


def assert_matches_connectivity(cmap: ChannelMap, root: Path) -> None:
    """Analysis-node count must equal both derivative matrix dimensions.

    The last line of defence: if the mapping produced the wrong number of nodes,
    every downstream index into SC/EC would be off and nothing else would notice.
    """
    sc = load_sc(cmap.subject, root)
    ec = np.asarray(cmap.notes["ec_published"])
    n = cmap.n_nodes
    if sc.shape != (n, n):
        raise ChannelMappingError(
            f"sub-{cmap.subject}: SC matrix is {sc.shape} but the mapping produced "
            f"{n} analysis nodes"
        )
    if ec.shape != (n, n):
        raise ChannelMappingError(
            f"sub-{cmap.subject}: EC matrix is {ec.shape} but the mapping produced "
            f"{n} analysis nodes"
        )


def spatial_groups(cmap: ChannelMap) -> np.ndarray:
    """Electrode group label per analysis node (grid / strip / shaft name).

    Used as the block unit for the spatially-constrained permutation. The choice
    of block definition is HUMAN DECISION #2 -- this function only supplies the
    grouping recorded in ``electrodes.tsv``.
    """
    groups = cmap.notes["groups"]
    if any(pd.isna(g) for g in groups):
        raise ChannelMappingError(
            f"sub-{cmap.subject}: electrodes.tsv has no 'group' for some analysis nodes"
        )
    return np.asarray(groups, dtype=object)


@dataclass(frozen=True)
class ElectrodeArray:
    """One physically distinct implanted array with its lattice.

    ``rc[k]`` is the ``(row, col)`` lattice position of ``nodes[k]``. A SEEG shaft
    is a 1 x N array, so a 1-D translation along it is just the 2-D case with
    ``n_rows == 1`` -- the same code covers both.
    """

    name: str
    nodes: np.ndarray        # analysis-node indices belonging to this array
    rc: np.ndarray           # (len(nodes), 2) lattice coordinates
    n_rows: int
    n_cols: int

    @property
    def kind(self) -> str:
        return "1d" if self.n_rows == 1 or self.n_cols == 1 else "2d"

    @property
    def n_present(self) -> int:
        return len(self.nodes)


def parse_electrode_groups(spec: str) -> list[tuple[str, int, int]]:
    """Parse ``iEEGElectrodeGroups`` into ``(name, n_rows, n_cols)`` entries.

    ``"ECoG;T[4x8];P[2x8];F[4x8,4x8]"`` -> T 4x8, P 2x8, F 4x8, F 4x8.
    A name carrying two dimension pairs denotes two separate implants that share
    a contact-numbering sequence (verified for sub-03: 43.9 deg between surface
    normals, 103 mm jump at the boundary).
    """
    out: list[tuple[str, int, int]] = []
    for entry in str(spec).split(";"):
        entry = entry.strip()
        m = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\[(.+)\]$", entry)
        if not m:
            continue                      # "ECoG", "seeg", "strip" carry no geometry
        name, dims = m.group(1), m.group(2)
        for part in dims.split(","):
            d = re.match(r"^\s*(\d+)\s*x\s*(\d+)\s*$", part)
            if d:
                out.append((name, int(d.group(1)), int(d.group(2))))
    return out


def electrode_arrays(cmap: ChannelMap, tolerance: float = 0.30) -> list[ElectrodeArray]:
    """Reconstruct each array's lattice, verified against real coordinates.

    Contacts number row-major with ``n_cols`` per row, which is checked rather
    than trusted: lattice distance and euclidean distance must agree across every
    pair in the array. A mismatch raises -- a wrong lattice would make the
    permutation translate labels to the wrong neighbours while looking fine.
    """
    declared = parse_electrode_groups(cmap.notes.get("ieeg_electrode_groups", ""))
    if not declared:
        raise ChannelMappingError(
            f"sub-{cmap.subject}: no iEEGElectrodeGroups geometry in the sidecar; "
            "cannot build a geometry-constrained permutation."
        )

    numbers = {}
    for i, name in enumerate(cmap.node_names):
        m = re.match(r"^(.*?)(\d+)$", name)
        if not m:
            raise ChannelMappingError(
                f"sub-{cmap.subject}: channel {name!r} has no trailing contact number"
            )
        numbers[i] = (m.group(1), int(m.group(2)))

    by_stem: dict[str, list[tuple[int, int]]] = {}
    for stem, n_rows, n_cols in declared:
        by_stem.setdefault(stem, []).append((n_rows, n_cols))

    arrays: list[ElectrodeArray] = []
    for stem, dims in by_stem.items():
        observed = sorted(num for _, (s, num) in numbers.items() if s == stem)
        if not observed:
            continue        # every contact of this array was dropped by ch_select

        # Contact numbering does not restart per array: sub-01 numbers T01-T32
        # then OT33-OT64. Snap the base to the block boundary implied by the
        # first array's size, which also survives a missing first contact.
        size0 = dims[0][0] * dims[0][1]
        base = observed[0] - ((observed[0] - 1) % size0)

        for j, (n_rows, n_cols) in enumerate(dims):
            size = n_rows * n_cols
            lo = base + sum(r * c for r, c in dims[:j])
            hi = lo + size - 1

            nodes, rc = [], []
            for i, (s, num) in numbers.items():
                if s != stem or not (lo <= num <= hi):
                    continue
                local = num - lo
                nodes.append(i)
                rc.append((local // n_cols, local % n_cols))
            if not nodes:
                continue

            arr = ElectrodeArray(
                name=stem if len(dims) == 1 else f"{stem}#{j + 1}",
                nodes=np.asarray(nodes, dtype=int),
                rc=np.asarray(rc, dtype=int), n_rows=n_rows, n_cols=n_cols,
            )
            _verify_lattice(cmap, arr, tolerance)
            arrays.append(arr)

    covered = np.concatenate([a.nodes for a in arrays]) if arrays else np.empty(0, int)
    missing = sorted(set(range(cmap.n_nodes)) - set(covered.tolist()))
    if missing:
        raise ChannelMappingError(
            f"sub-{cmap.subject}: {len(missing)} analysis nodes were not assigned to "
            f"any declared array: {[cmap.node_names[i] for i in missing][:10]}. "
            "The sidecar geometry does not cover the montage."
        )
    return arrays


def _verify_lattice(cmap: ChannelMap, arr: ElectrodeArray, tolerance: float) -> None:
    """Lattice distances must track real distances, or the row length is wrong."""
    if arr.n_present < 3:
        return
    xyz = cmap.coordinates()[arr.nodes]
    d_euclid, d_lattice = [], []
    for a in range(arr.n_present):
        for b in range(a + 1, arr.n_present):
            d_euclid.append(float(np.linalg.norm(xyz[a] - xyz[b])))
            d_lattice.append(float(np.linalg.norm(arr.rc[a] - arr.rc[b])))
    d_euclid = np.asarray(d_euclid)
    d_lattice = np.asarray(d_lattice)
    if d_lattice.max() == 0:
        return
    r = float(np.corrcoef(d_euclid, d_lattice)[0, 1])
    if r < 1 - tolerance:
        raise ChannelMappingError(
            f"sub-{cmap.subject} array {arr.name} ({arr.n_rows}x{arr.n_cols}): "
            f"lattice and real geometry correlate at only r={r:.3f}. The assumed "
            "row-major numbering with this row length is probably wrong."
        )


def electrode_shafts(cmap: ChannelMap) -> np.ndarray:
    """Shaft/strip identity from the channel name stem (letters before the digits).

    ``T01..T32 -> 'T'``, ``sTm1..sTm8 -> 'sTm'``. An alternative block unit to
    :func:`spatial_groups`, which lumps every grid contact into one 'grid' label.
    """
    import re

    stems = []
    for n in cmap.node_names:
        m = re.match(r"^(.*?)(\d+)$", n)
        stems.append(m.group(1) if m else n)
    return np.asarray(stems, dtype=object)
