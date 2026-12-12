"""Patch predictions of a designer's candidate subjects and editing operations."""

ROLES = (
    "water",
    "sky",
    "cloud",
    "leaf",
    "flower",
    "tree",
    "hair",
    "cloth",
    "person",
    "face",
    "animal",
    "hard",
    "light",
    "fire",
    "circle",
    "line",
    "move",
    "sway",
    "flow",
    "relight",
    "fixed",
)

# A point is labelled with a particular kind of change or with a lock.
# This vocabulary is independent of the object categories above.
POINTS = ("water", "air", "wind", "body", "flow", "light", "orbit", "print", "hold")

# These are standardized linear responses, not sigmoid probabilities.
DETAILS = (
    "wing",
    "bird",
    "eye",
    "tail",
    "hand",
    "ear",
    "fish",
    "neon",
    "flame",
    "flag",
    "rain",
    "boat",
    "globe",
    "trunk",
    "window",
)
