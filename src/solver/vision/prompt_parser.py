from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(slots=True)
class ParsedPrompt:
    raw_question: str
    target: str
    base_noun: str
    slug: str
    attributes: list[str] = field(default_factory=list)
    spatial_selector: str | None = None  # smallest, largest, leftmost, rightmost, top, bottom
    is_visual_match: bool = False
    is_drag_puzzle: bool = False
    is_pattern_outlier: bool = False
    is_matching_cluster: bool = False
    positive_prompts: list[str] = field(default_factory=list)
    negative_prompts: list[str] = field(default_factory=list)


_PREFIX_PATTERNS = [
    r"^please\s+click\s+(?:on\s+)?(?:each|all|every|the)\s+(?:images?|pictures?|photos?)\s+(?:containing|showing|with|that\s+contain|of)\s+",
    r"^please\s+click\s+(?:on\s+)?(?:the\s+)?",
    r"^click\s+(?:on\s+)?(?:each|all|every|the)\s+(?:images?|pictures?|photos?)\s+(?:containing|showing|with|of)\s+",
    r"^click\s+(?:on\s+)?(?:the\s+)?",
    r"^select\s+(?:each|all|every|the)\s+(?:images?|pictures?|photos?)\s+(?:containing|showing|with|of)\s+",
    r"^select\s+(?:the\s+)?",
    r"^please\s+select\s+(?:all\s+)?(?:images?\s+(?:with|of|containing)\s+)?",
    r"^find\s+(?:each|all|every|the)\s+(?:images?|pictures?|photos?)\s+(?:containing|showing|with|of)\s+",
    r"^find\s+(?:the\s+|all\s+)?",
    r"^tap\s+(?:on\s+)?(?:the\s+|all\s+)?",
    r"^choose\s+(?:the\s+|all\s+)?",
    r"^identify\s+(?:the\s+|all\s+)?",
    r"^please\s+drag\s+(?:the\s+)?",
    r"^drag\s+(?:the\s+)?",
    r"^vui\s+lòng\s+(?:chọn|nhấp|nhấn)\s+(?:vào\s+)?(?:tất\s+cả\s+)?(?:các\s+)?(?:hình\s+ảnh\s+)?(?:có|chứa)\s+",
]

_ARTICLE_PREFIX = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)

_COLORS = {
    "red", "blue", "green", "yellow", "black", "white", "orange", "purple",
    "pink", "brown", "gray", "grey", "silver", "gold",
}

_STATES = {
    "smiling": ["sad", "angry", "neutral", "frowning"],
    "happy": ["sad", "angry"],
    "open": ["closed", "shut"],
    "closed": ["open"],
    "sleeping": ["awake", "running"],
    "flying": ["landed", "sitting", "parked"],
    "sitting": ["standing", "flying", "running"],
    "standing": ["sitting", "lying"],
    "running": ["sitting", "sleeping"],
    "broken": ["intact", "whole"],
    "empty": ["full"],
    "full": ["empty"],
}

_SPATIAL = {
    "smallest": "smallest",
    "tiny": "smallest",
    "tiniest": "smallest",
    "largest": "largest",
    "biggest": "largest",
    "huge": "largest",
    "leftmost": "leftmost",
    "rightmost": "rightmost",
    "topmost": "top",
    "bottommost": "bottom",
}

_IRREGULAR_SINGULARS = {
    "bicycles": "bicycle",
    "buses": "bus",
    "cars": "car",
    "boats": "boat",
    "planes": "plane",
    "airplanes": "airplane",
    "trucks": "truck",
    "motorcycles": "motorcycle",
    "trains": "train",
    "horses": "horse",
    "elephants": "elephant",
    "bridges": "bridge",
    "chimneys": "chimney",
    "crosswalks": "crosswalk",
    "hydrants": "hydrant",
    "stairs": "stairs",
    "leaves": "leaf",
    "mice": "mouse",
    "geese": "goose",
    "sheep": "sheep",
    "deer": "deer",
    "fish": "fish",
    "boxes": "box",
    "foxes": "fox",
    "glasses": "glasses",
    "scissors": "scissors",
    "shoes": "shoe",
    "trees": "tree",
    "flowers": "flower",
    "birds": "bird",
    "dogs": "dog",
    "cats": "cat",
    "lions": "lion",
    "tigers": "tiger",
    "bears": "bear",
    "pandas": "panda",
    "seaplanes": "seaplane",
    "motorbuses": "motorbus",
    "tricycles": "tricycle",
    "taxis": "taxi",
}

_VISUAL_MATCH_PHRASES = (
    "matching",
    "same as",
    "as the example",
    "in the example",
    "like the example",
    "same number of",
    "same type of",
    "identical",
    "similar object",
    "matches the example",
    "complete the image",
)

_DRAG_PUZZLE_PHRASES = (
    "puzzle piece",
    "missing piece",
    "complete the",
    "fit into",
    "drag the piece",
    "slider",
)

_PATTERN_OUTLIER_PHRASES = (
    "do not follow the pattern",
    "doesn't follow the pattern",
    "does not follow",
    "not follow the pattern",
    "odd one out",
    "different from the others",
    "does not belong",
    "do not belong",
)

_MATCHING_CLUSTER_PHRASES = (
    "matching shapes",
    "matching icons",
    "matching symbols",
    "matching objects",
    "matching items",
    "shapes that match",
    "objects that match",
    "items that match",
    "icons that match",
    "symbols that match",
    "four matching",
    "three matching",
    "two matching",
    "identical shapes",
    "identical objects",
    "same shape",
    "same form",
    "matching form",
    "identical form",
    "match each other",
)


def _singularize(word: str) -> str:
    w = word.lower().strip()
    if w in _IRREGULAR_SINGULARS:
        return _IRREGULAR_SINGULARS[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    return w


def parse_prompt(question: str) -> ParsedPrompt:
    raw = (question or "").strip()
    cleaned = re.sub(r"[.!?,:;]+$", "", raw).strip()
    low = cleaned.lower()

    is_visual_match = any(p in low for p in _VISUAL_MATCH_PHRASES)
    is_drag_puzzle = any(p in low for p in _DRAG_PUZZLE_PHRASES)
    is_pattern_outlier = any(p in low for p in _PATTERN_OUTLIER_PHRASES)
    is_matching_cluster = any(p in low for p in _MATCHING_CLUSTER_PHRASES)

    target = cleaned
    for pat in _PREFIX_PATTERNS:
        m = re.match(pat, target, flags=re.IGNORECASE)
        if m:
            target = target[m.end():].strip()
            break

    # Strip trailing clauses like "to complete the image" / "inside the box"
    target = re.sub(
        r"\s+(?:to\s+complete\s+the\s+.*|into\s+the\s+.*|on\s+the\s+image)$",
        "",
        target,
        flags=re.IGNORECASE,
    ).strip()
    target = _ARTICLE_PREFIX.sub("", target).strip()

    tokens = [t for t in re.split(r"\s+", target.lower()) if t]
    if not tokens:
        tokens = ["object"]

    spatial_selector: str | None = None
    remaining: list[str] = []
    for tok in tokens:
        if tok in _SPATIAL and spatial_selector is None:
            spatial_selector = _SPATIAL[tok]
        else:
            remaining.append(tok)

    if not remaining:
        remaining = tokens

    # Singularize trailing noun
    remaining[-1] = _singularize(remaining[-1])
    norm_target = " ".join(remaining)
    base_noun = remaining[-1]
    attributes = remaining[:-1]

    slug = re.sub(r"[^a-z0-9]+", "_", norm_target).strip("_") or "object"

    # Build contrastive prompts for zero-shot CLIP/SigLIP
    pos = [
        f"a photo of {norm_target}",
        f"a clear picture containing {norm_target}",
        f"an image with {norm_target}",
        norm_target,
    ]
    neg = [
        f"a photo without {norm_target}",
        "random background scenery without the target object",
        "an unrelated object or empty background",
    ]

    # Add hard attribute negatives if color or state attribute is present
    for attr in attributes:
        if attr in _COLORS:
            alt_colors = [c for c in ("red", "blue", "green", "yellow", "black", "white") if c != attr]
            for c in alt_colors[:3]:
                neg.append(f"a photo of {c} {base_noun}")
        elif attr in _STATES:
            for opposite in _STATES[attr][:2]:
                neg.append(f"a photo of {opposite} {base_noun}")

    return ParsedPrompt(
        raw_question=raw,
        target=norm_target,
        base_noun=base_noun,
        slug=slug,
        attributes=attributes,
        spatial_selector=spatial_selector,
        is_visual_match=is_visual_match,
        is_drag_puzzle=is_drag_puzzle,
        is_pattern_outlier=is_pattern_outlier,
        is_matching_cluster=is_matching_cluster,
        positive_prompts=pos,
        negative_prompts=neg,
    )
