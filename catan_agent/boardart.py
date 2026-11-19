"""Board artwork in the style of the Catan board game (original drawings, not the game's own art):
resource icons, a terrain scene per tile type, sea waves and a paper-grain texture.

Everything here is fixed markup. `defs()` goes once inside each board SVG; tiles then reuse the
scenes with `<use>`. The ids are the same in every render, so several boards on one page share them
safely. `icon_svg` draws a resource icon on its own (no shared ids) for HTML, such as hand cards.
"""

from __future__ import annotations

RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")

# Base terrain colors: forest, hills, pasture, fields, mountains, desert.
TERRAIN = {"WOOD": ("#4f8b3b", "#2f6a2d"), "BRICK": ("#d2743f", "#a84a26"), "SHEEP": ("#a6d46a", "#76ab43"),
           "WHEAT": ("#f3d264", "#d9a72c"), "ORE": ("#a3adb7", "#6f7a86"), None: ("#efdcaa", "#d5b878")}
RESOURCE_FILL = {r: TERRAIN[r][1] for r in TERRAIN}  # one color per resource, for rings and card edges

# Each icon fits in a 22 x 22 box around (0, 0).
ICONS = {
    "WOOD": (  # a pine tree
        '<rect x="-1.7" y="5" width="3.4" height="5.5" rx="0.7" fill="#6b4423"/>'
        '<polygon points="0,-10.5 -6.5,-2 -3.6,-2 -8.5,5.6 8.5,5.6 3.6,-2 6.5,-2" fill="#1e6a2b" '
        'stroke="#0f3a16" stroke-width="1" stroke-linejoin="round"/>'
        '<polygon points="0,-10.5 -6.5,-2 -3.6,-2 -8.5,5.6 -0.5,5.6" fill="#3f9b4a" opacity="0.6"/>'),
    "BRICK": (  # a stack of bricks
        "".join(f'<rect x="{x}" y="{y}" width="6.2" height="3.9" rx="0.5" fill="#bd4b25" stroke="#5e2410" '
                f'stroke-width="0.8"/><rect x="{x + 0.6}" y="{y + 0.5}" width="5" height="1" fill="#e9875c"/>'
                for x, y in ((-9.9, 2.2), (-3.1, 2.2), (3.7, 2.2), (-6.5, -1.9), (0.3, -1.9), (-3.1, -6))) +
        '<rect x="-10.5" y="6.3" width="21" height="1.6" rx="0.8" fill="#5e2410" opacity="0.45"/>'),
    "SHEEP": (  # a sheep facing right
        '<g fill="#2b2b2b"><rect x="-6" y="2.5" width="1.8" height="6" rx="0.7"/>'
        '<rect x="-2.8" y="3" width="1.8" height="5.8" rx="0.7"/><rect x="1.4" y="3" width="1.8" height="5.8" rx="0.7"/>'
        '<rect x="4.4" y="2.5" width="1.8" height="6" rx="0.7"/></g>'
        + "".join(f'<circle cx="{x}" cy="{y}" r="{r + 0.8}" fill="#7d7d72"/>'
                  for x, y, r in ((-5.5, -0.5, 3.6), (-2, -3, 3.8), (2.2, -2.6, 3.7), (4.8, 0.4, 3.3),
                                  (0.6, 1.6, 3.9), (-3.3, 1.8, 3.5)))
        + "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fbfbf4"/>'
                  for x, y, r in ((-5.5, -0.5, 3.6), (-2, -3, 3.8), (2.2, -2.6, 3.7), (4.8, 0.4, 3.3),
                                  (0.6, 1.6, 3.9), (-3.3, 1.8, 3.5)))
        + '<ellipse cx="8.2" cy="-2.6" rx="2.9" ry="3.7" transform="rotate(22 8.2 -2.6)" fill="#2b2b2b"/>'
          '<ellipse cx="6.6" cy="-5.4" rx="1.9" ry="0.9" transform="rotate(-25 6.6 -5.4)" fill="#2b2b2b"/>'
          '<circle cx="8.9" cy="-3.4" r="0.6" fill="#fff"/>'),
    "WHEAT": (  # a sheaf of wheat
        '<g stroke="#9a6a12" stroke-width="1.1" stroke-linecap="round" fill="none">'
        '<line x1="-3.2" y1="10" x2="-5.6" y2="-4"/><line x1="0" y1="10" x2="0" y2="-5.5"/>'
        '<line x1="3.2" y1="10" x2="5.6" y2="-4"/></g>'
        + "".join(f'<g transform="translate({x} {y}) rotate({a})"><ellipse rx="2.3" ry="5" fill="#f4cd4f" '
                  f'stroke="#9a6a12" stroke-width="0.8"/><path d="M-1.6,-2 L0,-0.6 L1.6,-2 M-1.6,1 L0,2.4 L1.6,1" '
                  f'stroke="#b78419" stroke-width="0.6" fill="none"/></g>'
                  for x, y, a in ((-6.4, -6.5, -18), (0, -8.5, 0), (6.4, -6.5, 18)))
        + '<rect x="-3.6" y="2.6" width="7.2" height="2.3" rx="1.1" fill="#7a4f0e"/>'),
    "ORE": (  # a pile of rocks
        '<polygon points="-10,7 -8,-1 -3,-4.5 2,-1.5 3,7" fill="#7c8793" stroke="#38414b" stroke-width="0.9" '
        'stroke-linejoin="round"/><polygon points="-8,-1 -3,-4.5 -3.6,1.2" fill="#b5bec8"/>'
        '<polygon points="0.5,7 2.4,-3.5 6.4,-6.8 10.4,-1.6 9.6,7" fill="#5f6b77" stroke="#38414b" stroke-width="0.9" '
        'stroke-linejoin="round"/><polygon points="2.4,-3.5 6.4,-6.8 5.6,-1" fill="#a3adb8"/>'
        '<polygon points="-4.5,7 -2.6,2.4 1.8,1.6 4,7" fill="#8f9aa5" stroke="#38414b" stroke-width="0.9" '
        'stroke-linejoin="round"/><circle cx="-6" cy="3" r="0.8" fill="#dfe7ee"/>'
        '<circle cx="6.5" cy="1.8" r="0.8" fill="#dfe7ee"/>'),
}

NAMES = {"WOOD": "wood", "BRICK": "brick", "SHEEP": "sheep", "WHEAT": "wheat", "ORE": "ore"}

_PEAK = ('<g id="a-peak"><polygon points="-15,11 0,-14 15,11" fill="#7c8794" stroke="#4a535e" stroke-width="1" '
         'stroke-linejoin="round"/><polygon points="0,-14 15,11 3,11" fill="#5d6773"/>'
         '<polygon points="-5.4,-5 0,-14 5.4,-5 2.6,-6.8 0,-4.6 -2.4,-7" fill="#f6f8fa"/></g>')
_TUFT = ('<path id="a-tuft" d="M-3,2 L-4.5,-2.5 M0,2 L0,-4 M3,2 L4.5,-2.5" stroke="#4f8a2a" stroke-width="1.2" '
         'stroke-linecap="round" fill="none"/>')
_HILL = '<path id="a-hill" d="M-18,8 Q-9,-8 0,-6 Q9,-8 18,8 Z"/>'


def _place(ref: str, spots) -> str:
    return "".join(f'<use href="#{ref}" transform="translate({x} {y}) scale({s * f} {s})"/>'
                   for x, y, s, f in spots)


# Spots for the art (x, y, scale, 1 or -1 to mirror): around the number token at the center and below
# the tile letter at the top.
_AROUND = [(-23, -21, 1, 1), (23, -21, 1, -1), (-33, 4, 0.95, 1), (33, 4, 0.95, -1), (-19, 30, 1, -1),
           (19, 30, 1, 1)]

SCENES = {
    "WOOD": ('<ellipse cx="-24" cy="-6" rx="18" ry="10" fill="#2c6128" opacity="0.5"/>'
             '<ellipse cx="22" cy="14" rx="20" ry="10" fill="#2c6128" opacity="0.5"/>'
             + _place("i-WOOD", [(-15, -36, 0.7, 1), (15, -36, 0.7, -1), (-24, -20, 1.05, 1), (24, -20, 1.05, -1),
                                 (-36, 2, 0.9, 1), (36, 2, 0.9, -1), (-29, 22, 1, -1), (29, 22, 1, 1),
                                 (-10, 36, 0.95, 1), (10, 37, 0.85, -1)])),
    "BRICK": ('<g fill="#b9552c">' + _place("a-hill", [(-25, -14, 1.1, 1), (26, -8, 1.2, -1), (0, 40, 1.4, 1)])
              + '</g><g fill="#e48a55" opacity="0.6">'
              + _place("a-hill", [(-30, 22, 0.9, 1), (32, 26, 0.8, -1)]) + "</g>"
              + _place("i-BRICK", [(-23, -21, 1, 1), (23, -19, 1, 1), (-33, 6, 0.9, 1), (33, 7, 0.9, 1),
                                   (-17, 31, 1, 1), (17, 31, 1, 1)])),
    "SHEEP": (_place("a-tuft", [(-34, -14, 1, 1), (8, -40, 1, 1), (36, -10, 1, 1), (-38, 22, 1, 1), (0, 24, 1, 1),
                                (36, 30, 1, 1), (-6, 44, 1, 1), (26, -34, 1, 1), (-26, 40, 1, 1)])
              + "".join(f'<circle cx="{x}" cy="{y}" r="1.1" fill="{c}"/>' for x, y, c in
                        ((-12, -30, "#fff"), (32, 16, "#fde047"), (-36, 6, "#fff"), (14, 40, "#fde047")))
              + _place("i-SHEEP", [(-23, -20, 1.05, 1), (25, -16, 1.05, -1), (-30, 16, 1, -1), (21, 30, 1, 1)])),
    "WHEAT": ('<g transform="rotate(-24)" stroke-linecap="round">'
              + "".join(f'<line x1="-70" y1="{y}" x2="70" y2="{y}" stroke="{c}" stroke-width="2.6" opacity="0.55"/>'
                        for y, c in zip(range(-60, 61, 7), ("#c58f22", "#fbe08a") * 9))
              + "</g>" + _place("i-WHEAT", _AROUND)),
    "ORE": ('<g opacity="0.85">' + _place("a-peak", [(-6, -38, 0.7, 1), (0, 44, 0.9, 1)]) + "</g>"
            + _place("a-peak", [(-24, -17, 1.15, 1), (24, -17, 1.15, -1), (-31, 16, 1, 1), (31, 16, 1, -1)])
            + _place("i-ORE", [(-13, 35, 0.9, 1), (14, 35, 0.9, -1)])),
    None: ('<g fill="none" stroke-linecap="round">'
           + "".join(f'<path d="M-60,{y} Q-30,{y - 9} 0,{y} T60,{y}" stroke="{c}" stroke-width="2.4" opacity="0.7"/>'
                     for y, c in ((-30, "#c9a560"), (-14, "#fbeccb"), (16, "#c9a560"), (32, "#fbeccb"), (44, "#c9a560")))
           + '</g><g fill="#a4875a"><ellipse cx="-30" cy="0" rx="3" ry="1.8"/><ellipse cx="31" cy="-4" rx="2.4" ry="1.5"/>'
             '<ellipse cx="22" cy="28" rx="2" ry="1.3"/></g>'),
}

WAVES = ('<g id="a-waves" fill="none" stroke="#8cc3ee" stroke-width="1.4" stroke-linecap="round" opacity="0.55">'
         '<path d="M-24,-14 q4,-3.5 8,0 t8,0"/><path d="M6,-4 q4,-3.5 8,0 t8,0"/><path d="M-14,14 q4,-3.5 8,0 t8,0"/>'
         "</g>")


def defs(hexagon_points: str) -> str:
    """Shared drawings: icons, scenes clipped to a hexagon at (0, 0), waves, texture and shadow."""
    out = ['<filter id="shadow" x="-50%" y="-50%" width="200%" height="200%">'
           '<feDropShadow dx="0" dy="1.5" stdDeviation="1.3" flood-color="#000" flood-opacity="0.55"/></filter>',
           # Paper grain: fine dark and light speckles over the land, like printed cardboard tiles.
           '<filter id="grain" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">'
           '<feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2" seed="7" result="noise"/>'
           '<feColorMatrix in="noise" type="matrix" values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0.75 0 0 0 -0.3" result="dark"/>'
           '<feColorMatrix in="noise" type="matrix" values="0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0.7 0 0 -0.32" result="light"/>'
           '<feMerge result="speckle"><feMergeNode in="dark"/><feMergeNode in="light"/></feMerge>'
           '<feComposite in="speckle" in2="SourceAlpha" operator="in" result="grain"/>'
           '<feMerge><feMergeNode in="SourceGraphic"/><feMergeNode in="grain"/></feMerge></filter>',
           f'<clipPath id="hexclip"><polygon points="{hexagon_points}"/></clipPath>',
           '<radialGradient id="g-token" cx="45%" cy="38%" r="70%"><stop offset="0%" stop-color="#fbf3dc"/>'
           '<stop offset="100%" stop-color="#e6d3a3"/></radialGradient>',
           '<linearGradient id="g-robber" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#8a8a8a"/>'
           '<stop offset="55%" stop-color="#4a4a4a"/><stop offset="100%" stop-color="#262626"/></linearGradient>']
    for resource, (light, dark) in TERRAIN.items():
        out.append(f'<radialGradient id="g-{resource}" cx="50%" cy="42%" r="62%">'
                   f'<stop offset="0%" stop-color="{light}"/><stop offset="100%" stop-color="{dark}"/></radialGradient>')
    out += [f'<g id="i-{r}">{markup}</g>' for r, markup in ICONS.items()]
    out += [_PEAK, _TUFT, _HILL, WAVES]
    out += [f'<g id="s-{r}" clip-path="url(#hexclip)">{markup}</g>' for r, markup in SCENES.items()]
    return "<defs>" + "".join(out) + "</defs>"


def icon_svg(resource: str, size: int = 18) -> str:
    """A resource icon as a standalone inline SVG."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-11 -11 22 22" width="{size}" height="{size}" '
            f'role="img" aria-label="{NAMES[resource]}">{ICONS[resource]}</svg>')
