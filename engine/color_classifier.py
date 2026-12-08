"""
Auto Color-Spec Palette Classification (色指定パレット自動識別).

Groups quantized cel colors into semantic material families (hair, skin, hoodie,
shirt, eyes, etc.) using a combined spatial-adjacency + CIELCH chromatic affinity
graph, then automatically classifies each color within its family into:
  - base       (ベース)
  - shadow1    (1影)
  - shadow2    (2影)
  - highlight  (HL・ハイライト)
  - background (背景)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


ROLE_LABELS_JA = {
    "base": "基础色",
    "shadow1": "1影",
    "shadow2": "2影",
    "highlight": "高光",
    "background": "背景",
}


@dataclass
class PaletteColorEntry:
    id: int
    hex: str
    rgb: List[int]
    lab: List[float]          # [L* (0..100), a*, b*]
    chroma: float
    hue_deg: float
    area_px: int
    coverage_pct: float       # Percentage of foreground (non-bg) area
    family_id: int
    family_name: str
    label_ja: str             # e.g. "髪", "髪ツヤ", "肌", "パーカー"
    role: str                 # "base" | "shadow1" | "shadow2" | "highlight" | "background"
    role_ja: str              # "ベース" | "1影" | "2影" | "HL" | "背景"

    def to_dict(self) -> dict:
        return asdict(self)


def _rgb_to_cie_lab_lch(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert [N, 3] uint8 RGB -> (cie_lab [N, 3], chroma [N], hue_deg [N])."""
    arr = rgb_u8.reshape(-1, 1, 3).astype(np.uint8)
    lab_cv = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    L = lab_cv[:, 0] * (100.0 / 255.0)
    a = lab_cv[:, 1] - 128.0
    b = lab_cv[:, 2] - 128.0
    cie_lab = np.stack([L, a, b], axis=1)
    chroma = np.sqrt(a * a + b * b)
    hue_deg = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0
    return cie_lab, chroma, hue_deg


def _hue_diff_deg(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _compute_adjacency_matrix(
    label_map: np.ndarray,
    ink_mask: np.ndarray,
    n_labels: int,
) -> np.ndarray:
    """
    Count shared non-ink boundary pixels between every pair of cel labels.
    High non-ink adjacency strongly indicates two colors belong to the same
    material surface (e.g., Base <-> 1影 or Base <-> HL)!
    """
    adj = np.zeros((n_labels, n_labels), dtype=np.int64)
    # Dilate ink slightly so boundaries separated by a black outline aren't counted
    # as shading transitions!
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_zone = cv2.dilate(ink_mask, se, iterations=1) > 0
    non_ink = ~ink_zone

    # Horizontal neighbors
    h_diff = (label_map[:, :-1] != label_map[:, 1:]) & non_ink[:, :-1] & non_ink[:, 1:]
    a_h = label_map[:, :-1][h_diff]
    b_h = label_map[:, 1:][h_diff]
    np.add.at(adj, (a_h, b_h), 1)
    np.add.at(adj, (b_h, a_h), 1)

    # Vertical neighbors
    v_diff = (label_map[:-1, :] != label_map[1:, :]) & non_ink[:-1, :] & non_ink[1:, :]
    a_v = label_map[:-1, :][v_diff]
    b_v = label_map[1:, :][v_diff]
    np.add.at(adj, (a_v, b_v), 1)
    np.add.at(adj, (b_v, a_v), 1)

    return adj


def _guess_family_name(
    base_rgb: np.ndarray,
    base_lab: np.ndarray,
    base_chroma: float,
    base_hue: float,
    centroid_y_norm: float,
) -> str:
    """Heuristic Japanese anime color-spec part name based on color + vertical position."""
    L = float(base_lab[0])
    r, g, b = [int(x) for x in base_rgb]

    # Neutral / white / cream / gray
    if base_chroma < 12.0:
        if L > 88.0:
            return "白色服饰" if centroid_y_norm > 0.45 else "白色高光"
        if L > 70.0:
            return "米白布料" if (r >= b + 4) else "浅灰"
        if L > 35.0:
            return "灰色"
        return "深色"

    # Warm peach / skin tones (hue roughly 22..68 in Lab, high L, moderate chroma)
    if 20.0 <= base_hue <= 68.0 and L >= 64.0 and 10.0 <= base_chroma <= 36.0:
        if centroid_y_norm < 0.72:
            return "皮肤"
        return "米色·肤色"

    # Brown / chestnut / warm dark tones (hair or wood/leather)
    if 15.0 <= base_hue <= 72.0 and L < 64.0:
        if centroid_y_norm < 0.62:
            return "头发"
        return "棕色"

    # Teal / cyan / blue-green
    if 155.0 <= base_hue <= 230.0:
        return "卫衣" if centroid_y_norm > 0.45 else "青绿"

    # Blue / navy
    if 230.0 < base_hue <= 295.0:
        return "蓝色服饰" if centroid_y_norm > 0.45 else "蓝色"

    # Green / olive
    if 95.0 <= base_hue < 155.0:
        return "绿色服饰" if centroid_y_norm > 0.45 else "绿色"

    # Yellow / blonde / gold
    if 68.0 < base_hue < 95.0:
        return "金色发丝" if centroid_y_norm < 0.55 else "黄色点缀"

    # Red / pink / magenta
    if base_hue < 20.0 or base_hue > 295.0:
        if L > 65.0:
            return "粉色腮红" if centroid_y_norm < 0.58 else "粉色"
        return "红色点缀"

    return "部件"


def classify_palette(
    label_map: np.ndarray,
    palette_rgb: np.ndarray,
    ink_mask: np.ndarray,
    has_background: bool,
    role_overrides: Optional[Dict[int, str]] = None,
    family_overrides: Optional[Dict[int, int]] = None,
) -> List[PaletteColorEntry]:
    """
    Automatically group palette colors into material families and classify roles
    (base, shadow1, shadow2, highlight, background).
    """
    h, w = label_map.shape
    n_labels = len(palette_rgb)
    cie_lab, chroma, hue_deg = _rgb_to_cie_lab_lch(palette_rgb)
    adj = _compute_adjacency_matrix(label_map, ink_mask, n_labels)

    # Pixel counts (excluding black ink so proportions match painted area)
    non_ink = ink_mask == 0
    areas = np.array([int(np.sum((label_map == i) & non_ink)) for i in range(n_labels)], dtype=np.int64)
    bg_area = areas[0] if has_background else 0
    fg_total_area = max(1, int(np.sum(areas) - bg_area))

    fg_ids = [i for i in range(n_labels) if not (has_background and i == 0)]

    # --- 1. Group foreground colors into Material Families via Affinity-Sorted Constrained Merging ---
    parent = {i: i for i in fg_ids}
    comp_members: Dict[int, List[int]] = {i: [i] for i in fg_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def can_merge_components(rx: int, ry: int) -> bool:
        mx = comp_members[rx]
        my = comp_members[ry]
        area_x = sum(areas[m] for m in mx)
        area_y = sum(areas[m] for m in my)
        dom_x = max(mx, key=lambda m: areas[m])
        dom_y = max(my, key=lambda m: areas[m])
        Lx = float(cie_lab[dom_x, 0])
        Ly = float(cie_lab[dom_y, 0])

        # Never merge two major body/clothing parts (>4% fg area each) across a large luminance gap!
        # (e.g., Hair base L=37 at 18% area MUST NOT merge with Skin base L=89 at 10.5% area)
        if (
            area_x >= 0.04 * fg_total_area
            and area_y >= 0.04 * fg_total_area
            and abs(Lx - Ly) > 32.0
        ):
            return False

        # Keep combined family luminance span realistic for a single material's Base/1影/2影/HL
        all_L = [float(cie_lab[m, 0]) for m in mx + my]
        if (max(all_L) - min(all_L)) > 62.0:
            # Allow wide span ONLY if the extreme bright member is a small specular highlight (<3.5% fg area)
            brightest = max(mx + my, key=lambda m: float(cie_lab[m, 0]))
            if areas[brightest] > 0.035 * fg_total_area:
                return False

        return True

    def try_union(x: int, y: int) -> bool:
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        if not can_merge_components(rx, ry):
            return False
        parent[ry] = rx
        comp_members[rx].extend(comp_members[ry])
        del comp_members[ry]
        return True

    # Total non-ink boundary per foreground label (excluding border with background)
    fg_adj_sum = {}
    for i in fg_ids:
        fg_adj_sum[i] = int(sum(adj[i, j] for j in fg_ids if j != i))

    # Build candidate edges with affinity scores; strongest spatial+color matches merge first!
    candidate_edges: List[Tuple[float, int, int]] = []
    for idx_a in range(len(fg_ids)):
        i = fg_ids[idx_a]
        for idx_b in range(idx_a + 1, len(fg_ids)):
            j = fg_ids[idx_b]
            shared = int(adj[i, j])
            if shared < 8:
                continue

            min_total = max(1, min(fg_adj_sum[i], fg_adj_sum[j]))
            contact_ratio = shared / float(min_total)

            ci, cj = float(chroma[i]), float(chroma[j])
            hi, hj = float(hue_deg[i]), float(hue_deg[j])
            Li, Lj = float(cie_lab[i, 0]), float(cie_lab[j, 0])
            dh = _hue_diff_deg(hi, hj)
            dL = abs(Li - Lj)

            area_small = min(areas[i], areas[j])
            area_large = max(1, max(areas[i], areas[j]))
            area_ratio = area_small / float(area_large)

            # Pure near-white (#FBFBFB+) with very low chroma stays independent unless tiny enclosed highlight
            is_pure_white_i = (Li > 96.5 and ci < 3.5)
            is_pure_white_j = (Lj > 96.5 and cj < 3.5)
            if is_pure_white_i ^ is_pure_white_j:
                white_id = i if is_pure_white_i else j
                other_id = j if is_pure_white_i else i
                enclosure = shared / float(max(1, fg_adj_sum[white_id]))
                if areas[white_id] < 0.08 * areas[other_id] and enclosure >= 0.70:
                    candidate_edges.append((enclosure * 1.2, i, j))
                continue

            same_chromatic = (
                ci >= 8.5
                and cj >= 8.5
                and dh <= 36.0
                and dL <= 30.0
                and contact_ratio >= 0.14
            )
            same_neutral = (
                ci < 15.0
                and cj < 15.0
                and dL <= 34.0
                and contact_ratio >= 0.18
            )
            smaller_id = i if areas[i] <= areas[j] else j
            enclosure_small = shared / float(max(1, fg_adj_sum[smaller_id]))
            one_is_enclosed_hl_or_sh2 = (
                area_ratio <= 0.30
                and enclosure_small >= 0.50
                and dh <= 55.0
                and dL <= 46.0
                and (
                    (max(Li, Lj) >= 58.0 and min(Li, Lj) <= max(Li, Lj) - 10.0)
                    or (min(Li, Lj) <= 34.0 and max(Li, Lj) >= min(Li, Lj) + 10.0)
                )
            )
            warm_skin_pair = (
                (15.0 <= hi <= 72.0)
                and (15.0 <= hj <= 72.0)
                and (Li >= 56.0 and Lj >= 56.0)
                and dL <= 28.0
                and contact_ratio >= 0.18
            )

            if same_chromatic or same_neutral or one_is_enclosed_hl_or_sh2 or warm_skin_pair:
                # Higher score = stronger spatial contact + closer hue + smaller luminance jump
                score = (
                    contact_ratio * 2.0
                    + (1.0 - min(dh, 60.0) / 60.0) * 1.2
                    + (1.0 - min(dL, 50.0) / 50.0) * 1.5
                )
                candidate_edges.append((score, i, j))

    # Merge highest-affinity pairs first so e.g. Skin Shadow joins Skin before touching Hair!
    candidate_edges.sort(key=lambda x: x[0], reverse=True)
    for _score, i, j in candidate_edges:
        try_union(i, j)

    # Apply manual family overrides if provided
    if family_overrides:
        family_groups: Dict[int, List[int]] = {}
        for i in fg_ids:
            fid = int(family_overrides.get(i, find(i)))
            family_groups.setdefault(fid, []).append(i)
    else:
        raw_groups: Dict[int, List[int]] = {}
        for i in fg_ids:
            raw_groups.setdefault(find(i), []).append(i)
        sorted_fams = sorted(
            raw_groups.values(),
            key=lambda members: sum(areas[m] for m in members),
            reverse=True,
        )
        family_groups = {idx + 1: members for idx, members in enumerate(sorted_fams)}

    # --- 2. Assign Base / 1影 / 2影 / HL inside each family ---
    entries: List[PaletteColorEntry] = []

    if has_background:
        rgb0 = [int(x) for x in palette_rgb[0]]
        entries.append(
            PaletteColorEntry(
                id=0,
                hex="#{0:02X}{1:02X}{2:02X}".format(*rgb0),
                rgb=rgb0,
                lab=[round(float(x), 1) for x in cie_lab[0]],
                chroma=round(float(chroma[0]), 1),
                hue_deg=round(float(hue_deg[0]), 1),
                area_px=int(areas[0]),
                coverage_pct=0.0,
                family_id=0,
                family_name="背景",
                label_ja="背景",
                role="background",
                role_ja="背景",
            )
        )

    used_family_names: Dict[str, int] = {}

    for fid, members in sorted(family_groups.items()):
        # Choose base color: largest area among members
        base_id = max(members, key=lambda m: areas[m])
        base_L = float(cie_lab[base_id, 0])

        # Compute vertical centroid of the family for smart naming
        ys = np.where(np.isin(label_map, members))[0]
        centroid_y = float(np.mean(ys) / max(1, h)) if len(ys) > 0 else 0.5

        base_name = _guess_family_name(
            palette_rgb[base_id],
            cie_lab[base_id],
            float(chroma[base_id]),
            float(hue_deg[base_id]),
            centroid_y,
        )
        used_family_names[base_name] = used_family_names.get(base_name, 0) + 1
        if used_family_names[base_name] > 1:
            fam_display_name = f"{base_name}{used_family_names[base_name]}"
        else:
            fam_display_name = base_name

        # Classify strictly by luminance relative to base_L:
        # Brighter than base -> HL (never shadow!); darker than base -> 1影 / 2影
        brighter = [m for m in members if m != base_id and float(cie_lab[m, 0]) > base_L + 2.0]
        darker = [m for m in members if m != base_id and float(cie_lab[m, 0]) < base_L - 2.0]
        same_luma = [m for m in members if m != base_id and m not in brighter and m not in darker]

        darker.sort(key=lambda m: float(cie_lab[m, 0]), reverse=True)

        member_roles: Dict[int, str] = {base_id: "base"}
        for m in same_luma:
            member_roles[m] = "base"
        for m in brighter:
            member_roles[m] = "highlight"

        if len(darker) == 1:
            member_roles[darker[0]] = "shadow1"
        elif len(darker) >= 2:
            member_roles[darker[0]] = "shadow1"
            for idx_d, m in enumerate(darker[1:], start=1):
                if float(cie_lab[darker[0], 0]) - float(cie_lab[m, 0]) >= 5.5 or idx_d >= 1:
                    member_roles[m] = "shadow2"
                else:
                    member_roles[m] = "shadow1"

        # Apply user overrides if any
        if role_overrides:
            for m in members:
                if m in role_overrides and role_overrides[m] in ROLE_LABELS_JA:
                    member_roles[m] = role_overrides[m]

        # Order inside family: base -> highlight -> shadow1 -> shadow2
        role_order = {"base": 0, "highlight": 1, "shadow1": 2, "shadow2": 3, "background": 4}
        members_sorted = sorted(members, key=lambda m: (role_order.get(member_roles[m], 9), -areas[m]))

        for m in members_sorted:
            role = member_roles[m]
            rgb_m = [int(x) for x in palette_rgb[m]]
            if role == "highlight" and fam_display_name.startswith("头发"):
                lbl_ja = "发丝高光"
            elif role == "highlight":
                lbl_ja = f"{fam_display_name}·高光"
            elif role == "shadow2":
                lbl_ja = f"{fam_display_name}（深影）"
            else:
                lbl_ja = fam_display_name

            entries.append(
                PaletteColorEntry(
                    id=int(m),
                    hex="#{0:02X}{1:02X}{2:02X}".format(*rgb_m),
                    rgb=rgb_m,
                    lab=[round(float(x), 1) for x in cie_lab[m]],
                    chroma=round(float(chroma[m]), 1),
                    hue_deg=round(float(hue_deg[m]), 1),
                    area_px=int(areas[m]),
                    coverage_pct=round(100.0 * float(areas[m]) / float(fg_total_area), 2),
                    family_id=int(fid),
                    family_name=fam_display_name,
                    label_ja=lbl_ja,
                    role=role,
                    role_ja=ROLE_LABELS_JA[role],
                )
            )

    return entries
