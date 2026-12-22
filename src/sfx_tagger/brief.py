"""Negation-first Quick Mode creative brief compiler (English + Tenglish)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# Recognizable real-world sounds require explicit visual/action intent in ALL styles.
RECOGNIZABLE_INTENT_MAP: Dict[str, str] = {
    "shutter": "camera_intent",
    "camera": "camera_intent",
    "typing": "typing_intent",
    "keyboard": "typing_intent",
    "backspace": "typing_intent",
    "typewriter": "typing_intent",
    "gear": "mechanism_intent",
    "gears": "mechanism_intent",
    "rattle": "mechanism_intent",
    "register": "mechanism_intent",
    "siren": "alarm_intent",
    "alarm": "alarm_intent",
    "bell": "bell_intent",
    "whistle": "whistle_intent",
    "cartoon": "cartoon_intent",
    "beatbox": "vocal_intent",
    "bubble": "water_intent",
    "water": "water_intent",
    "bamboo": "wood_intent",
    "scope": "scope_intent",
    "lock": "lock_intent",
    "message": "message_intent",
    "slap": "slap_intent",
    "whine": "whine_intent",
    "bleep": "bleep_intent",
    "beep": "bleep_intent",
    "collect": "game_intent",
    "coin": "game_intent",
    "shake": "shake_intent",
    "glitch": "glitch_intent",
}

NEGATION_TRIGGERS = {"no", "without", "avoid", "skip", "ban", "remove", "never", "exclude"}
TELUGU_NEGATIONS = {"vaddu", "oddu", "vaddhu", "kudadhu", "kadu", "kaadu", "lekunda"}

TOKEN_SYNONYMS: Dict[str, Set[str]] = {
    "pop": {"pop", "pops", "bubble"},
    "click": {"click", "clicks", "tap", "taps"},
    "whoosh": {"whoosh", "whooshes", "swoosh", "swish"},
    "riser": {"riser", "risers", "uplifter", "swell"},
    "impact": {"impact", "impacts", "boom", "hit", "hits", "slam"},
    "glitch": {"glitch", "glitches", "static"},
    "shutter": {"shutter", "camera"},
    "typing": {"typing", "keyboard", "backspace", "typewriter"},
    "gear": {"gear", "gears", "rattle"},
    "text": {"text", "caption", "captions"},
}

CATEGORY_EXCLUSIONS: Dict[str, Set[str]] = {
    # Do NOT ban every subtle click just because a file is in category 'ui_pop'.
    # "no pops" excludes pop/bubble tokens directly; "no clicks" excludes click/tap tokens.
    "whoosh": {"whoosh"},
    "riser": {"riser"},
    "impact": {"impact"},
    "glitch": {"glitch"},
}

KNOWN_WORDS = {
    "a", "an", "the", "and", "or", "with", "for", "of", "to", "in", "on", "at", "by", "my", "keep",
    "make", "very", "more", "less", "only", "all", "is", "it", "be", "that", "this", "sound", "sounds",
    "sfx", "audio", "mix", "style", "mode", "ga", "ki", "ni", "lo", "undali", "vundali", "pettu",
    "cinematic", "podcast", "ui", "saas", "tech", "promo", "reel", "reels", "professional", "proper",
    "clean", "restrained", "subtle", "soft", "quiet", "gentle", "minimal", "smooth",
    "tight", "short", "snappy", "fast", "long", "wide", "airy", "big", "heavy",
    "punchy", "bold", "strong", "aggressive", "loud", "rich", "layered", "full",
    "voice", "dialogue", "speech", "vocal", "vocals", "clear", "under", "preserve",
    "paper", "glass", "metal", "metallic", "digital", "organic", "tactile", "text", "caption", "captions",
    *NEGATION_TRIGGERS,
    *TELUGU_NEGATIONS,
    *{w for grp in TOKEN_SYNONYMS.values() for w in grp},
}


@dataclass
class BriefPolicy:
    raw_brief: str
    style: str = "cinematic"
    density: str = "normal"          # restrained | normal | rich
    attack: str = "balanced"         # soft | balanced | punchy
    tail: str = "normal"             # tight | normal | long
    speech_protection: bool = False
    gain_trim_db: float = 0.0
    max_layers_override: Optional[int] = None
    excluded_tokens: List[str] = field(default_factory=list)
    excluded_categories: List[str] = field(default_factory=list)
    suppress_text_sfx: bool = False
    material_prefs: List[str] = field(default_factory=list)
    recognized_rules: List[str] = field(default_factory=list)
    unsupported_terms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def parse_brief(brief: Optional[str], explicit_style: Optional[str] = None, explicit_layers: Optional[int] = None) -> BriefPolicy:
    """Compile plain-English/Tenglish direction into deterministic, conflict-free DSP rules.

    Negations are parsed BEFORE positive keywords so 'no pops' or 'pops vaddu'
    never accidentally enable pop-oriented rules.
    """
    raw = (brief or "").strip()
    tokens = re.findall(r"[a-z]+", raw.lower())
    excluded_tokens: Set[str] = set()
    excluded_cats: Set[str] = set()
    negated_positions: Set[int] = set()
    suppress_text_sfx = False
    rules: List[str] = []

    # 1. Negation-first pass (English prefix: "no pops", "without clicks"; Telugu suffix: "pops vaddu", "text ki sound vaddu")
    for i, tok in enumerate(tokens):
        if tok in NEGATION_TRIGGERS and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            # Handle phrases like "no soft pops"
            target_idx = i + 2 if (nxt in {"soft", "hard", "ui", "extra"} and i + 2 < len(tokens)) else i + 1
            target = tokens[target_idx]
            negated_positions.update({i, target_idx})
            for canonical, syns in TOKEN_SYNONYMS.items():
                if target in syns:
                    if canonical == "text":
                        suppress_text_sfx = True
                        rules.append("exclude:text_sfx")
                    else:
                        excluded_tokens.update(syns)
                        excluded_cats.update(CATEGORY_EXCLUSIONS.get(canonical, set()))
                        rules.append(f"exclude:{canonical}")
        elif tok in TELUGU_NEGATIONS:
            negated_positions.add(i)
            window = tokens[max(0, i - 4) : i]
            for canonical, syns in TOKEN_SYNONYMS.items():
                if any(w in syns for w in window):
                    if canonical == "text":
                        suppress_text_sfx = True
                        rules.append("exclude:text_sfx")
                    else:
                        excluded_tokens.update(syns)
                        excluded_cats.update(CATEGORY_EXCLUSIONS.get(canonical, set()))
                        rules.append(f"exclude:{canonical}")
            if "text" in window or "caption" in window or "captions" in window:
                suppress_text_sfx = True
                rules.append("exclude:text_sfx")

    positive = {t for idx, t in enumerate(tokens) if idx not in negated_positions}

    # 2. Speech protection (independent of style so "cinematic, keep voice clear" stays cinematic!)
    speech_protection = bool(
        positive.intersection({"voice", "dialogue", "speech", "vocal", "vocals", "podcast"})
    )
    if speech_protection:
        rules.append("speech_protection:on")

    # 3. Style selection ("professional" keeps cinematic presence even when speech protection is on!)
    if explicit_style:
        style = explicit_style
    elif "cinematic" in positive or "professional" in positive or "proper" in positive:
        style = "cinematic"
    elif "podcast" in positive:
        style = "podcast"
    elif "ui" in positive:
        style = "ui-motion"
    elif "saas" in positive or "tech" in positive:
        style = "tech-promo"
    elif speech_protection:
        style = "podcast"
    else:
        style = "cinematic"
    rules.append(f"style:{style}")

    # 4. Orthogonal attack, tail, and density dimensions
    if positive.intersection({"soft", "gentle", "subtle", "quiet"}):
        attack = "soft"
        rules.append("attack:soft")
    elif positive.intersection({"punchy", "bold", "strong", "aggressive", "heavy"}):
        attack = "punchy"
        rules.append("attack:punchy")
    else:
        attack = "balanced"

    if positive.intersection({"tight", "short", "snappy", "fast"}):
        tail = "tight"
        rules.append("tail:tight")
    elif positive.intersection({"long", "wide", "airy"}):
        tail = "long"
        rules.append("tail:long")
    else:
        tail = "normal"

    if positive.intersection({"soft", "subtle", "quiet", "restrained", "clean", "minimal", "professional", "proper"}):
        density = "restrained"
        rules.append("density:restrained")
    elif positive.intersection({"rich", "layered", "full", "big", "heavy"}):
        density = "rich"
        rules.append("density:rich")
    else:
        density = "normal"

    # Single gain trim policy (applied ONCE inside planner _place before snapshotting alternatives!)
    # Avoid stacking harsh cuts on top of VAD + EQ vocal carving.
    gain_trim_db = 0.0
    if attack == "soft" or positive.intersection({"quiet", "subtle"}):
        gain_trim_db -= 2.0
        rules.append("gain_trim:-2dB")
    elif attack == "punchy":
        gain_trim_db += 2.5
        rules.append("gain_trim:+2.5dB")

    # Soft/restrained CAPS per-event budget (never inflates a 1-layer event to 2!)
    max_layers_override = explicit_layers
    if max_layers_override is None:
        if density == "restrained":
            max_layers_override = 2
            rules.append("budget_cap:2")
        elif density == "rich":
            max_layers_override = 4
            rules.append("budget_cap:4")

    # 5. Material preferences
    material_prefs = [m for m in ("paper", "glass", "metal", "soft", "digital", "air") if m in positive]
    for m in material_prefs:
        rules.append(f"material:{m}")

    # 6. Unsupported terms (transparent feedback for editors)
    unsupported = sorted({t for t in tokens if t not in KNOWN_WORDS and len(t) > 2})

    return BriefPolicy(
        raw_brief=raw,
        style=style,
        density=density,
        attack=attack,
        tail=tail,
        speech_protection=speech_protection,
        gain_trim_db=gain_trim_db,
        max_layers_override=max_layers_override,
        excluded_tokens=sorted(excluded_tokens),
        excluded_categories=sorted(excluded_cats),
        suppress_text_sfx=suppress_text_sfx,
        material_prefs=material_prefs,
        recognized_rules=sorted(set(rules)),
        unsupported_terms=unsupported,
    )


def item_violates_exclusions(item: Dict, words: Set[str], family: str, policy: Optional[BriefPolicy]) -> Tuple[bool, Optional[str]]:
    """Check whether a sound violates explicit brief exclusions."""
    if not policy:
        return False, None
    excl_cats = set(policy.excluded_categories)
    excl_toks = set(policy.excluded_tokens)
    if family in excl_cats or item.get("category") in excl_cats:
        return True, f"excluded_category:{family}"
    hit_toks = words.intersection(excl_toks)
    if hit_toks:
        return True, f"excluded_token:{sorted(hit_toks)[0]}"
    return False, None


def item_fails_recognizable_guard(words: Set[str], cue_hints: Set[str]) -> Optional[str]:
    """Block recognizable real-world SFX (shutter, typing, gears, etc.) without matching picture intent."""
    for word, required_intent in RECOGNIZABLE_INTENT_MAP.items():
        if word in words and required_intent not in cue_hints:
            return f"missing_intent:{required_intent}"
    return None
