"""Element-by-element motion model, phase coverage, and material-aware recipes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

OBJECT_TYPES = {
    "pip",
    "text",
    "caption",
    "image",
    "icon",
    "logo",
    "button",
    "panel",
    "cursor",
    "chart",
    "background",
    "passport",
    "paper",
    "generic",
}

VALID_PHASES = {"entry", "move", "interaction", "hold", "exit"}

# Material keyword preferences for ranking real library sounds.
MATERIAL_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "paper": ("paper", "page", "flip", "slip", "flick", "card", "rustle", "shuffle", "passport"),
    "glass": ("glass", "clean", "smooth", "soft", "air", "crystal", "panel"),
    "metal": ("metal", "metallic", "blade", "steel", "clang", "ring"),
    "soft": ("soft", "muted", "warm", "smooth", "gentle", "subtle"),
    "digital": ("digital", "ui", "tactile", "crisp", "click", "tick", "blip"),
    "air": ("air", "whoosh", "swish", "swoosh", "breeze", "sweep"),
    "neutral": (),
}

# Maps legacy 6-type cues into normalized (object_type, phase, material, priority).
LEGACY_CUE_MAP: Dict[str, Tuple[str, str, str, int]] = {
    "cut": ("background", "entry", "neutral", 3),
    "reveal": ("logo", "entry", "neutral", 5),
    "pip_in": ("pip", "entry", "neutral", 3),
    "pip_move": ("pip", "move", "neutral", 2),
    "pip_out": ("pip", "exit", "neutral", 2),
    "zoom": ("background", "move", "air", 4),
}

# Element + phase -> legacy recipe cue type and default upper layer budget.
PHASE_RECIPE_MAP: Dict[Tuple[str, str], Tuple[Optional[str], int, str]] = {
    # (object_type, phase) -> (recipe_type_or_None_for_silence, default_budget, note)
    ("pip", "entry"): ("pip_in", 2, "short sweep + optional landing settle"),
    ("pip", "move"): ("pip_move", 1, "one matching travel sweep"),
    ("pip", "hold"): (None, 0, "intentional_quiet_hold"),
    ("pip", "exit"): ("pip_out", 1, "lighter outward sweep ending at last visible frame"),
    ("passport", "entry"): ("pip_in", 2, "paper slip/flick + soft landing"),
    ("passport", "move"): ("pip_move", 1, "single coordinated rustle"),
    ("passport", "hold"): (None, 0, "intentional_quiet_hold"),
    ("passport", "exit"): ("pip_out", 1, "soft shuffle or light swish"),
    ("paper", "entry"): ("pip_in", 2, "paper slip/flick + soft landing"),
    ("paper", "move"): ("pip_move", 1, "single coordinated rustle"),
    ("paper", "hold"): (None, 0, "intentional_quiet_hold"),
    ("paper", "exit"): ("pip_out", 1, "soft shuffle or light swish"),
    ("text", "entry"): ("pip_in", 1, "short slide/flick/muted tap suited to easing"),
    ("text", "move"): ("pip_move", 1, "emphasize meaningful change once"),
    ("text", "hold"): (None, 0, "intentional_quiet_hold"),
    ("text", "exit"): (None, 0, "dissolve_silent_by_default"),
    ("caption", "entry"): (None, 0, "grouped_phrase_silent_by_default"),
    ("caption", "move"): (None, 0, "suppress_repeated_word_ticks"),
    ("caption", "hold"): (None, 0, "intentional_quiet_hold"),
    ("caption", "exit"): (None, 0, "no_closing_caption_tick"),
    ("button", "interaction"): ("pip_in", 1, "dry tactile click on contact"),
    ("button", "move"): (None, 0, "no_hover_or_travel_click"),
    ("button", "exit"): ("pip_out", 1, "short motivated release"),
    ("icon", "entry"): ("pip_in", 1, "light tactile entry"),
    ("icon", "interaction"): ("pip_in", 1, "dry tactile click"),
    ("icon", "hold"): (None, 0, "intentional_quiet_hold"),
    ("cursor", "move"): (None, 0, "no_click_for_cursor_travel"),
    ("cursor", "interaction"): ("pip_in", 1, "single click on actual contact"),
    ("panel", "entry"): ("pip_in", 2, "subtle glide + restrained lock-in"),
    ("panel", "move"): ("pip_move", 1, "matching glide"),
    ("panel", "hold"): (None, 0, "intentional_quiet_hold"),
    ("panel", "exit"): ("pip_out", 1, "taper glide as panel collapses"),
    ("chart", "entry"): ("pip_in", 2, "subtle glide + restrained lock-in"),
    ("chart", "move"): ("pip_move", 1, "milestone accent"),
    ("chart", "hold"): (None, 0, "intentional_quiet_hold"),
    ("chart", "exit"): ("pip_out", 1, "light collapse"),
    ("logo", "entry"): ("reveal", 4, "lead-in + motion + contact + body"),
    ("logo", "hold"): (None, 0, "intentional_quiet_hold"),
    ("logo", "exit"): (None, 0, "subtle_release_or_silence"),
    ("background", "entry"): ("cut", 1, "clean transition cut"),
    ("background", "move"): ("zoom", 2, "sweep crests at max speed"),
    ("background", "exit"): ("pip_out", 1, "decelerate into destination"),
    ("image", "entry"): ("pip_in", 2, "clean sweep + soft settle"),
    ("image", "move"): ("pip_move", 1, "travel sweep"),
    ("image", "hold"): (None, 0, "intentional_quiet_hold"),
    ("image", "exit"): ("pip_out", 1, "light exit"),
    ("generic", "entry"): ("pip_in", 1, "generic entry sweep"),
    ("generic", "move"): ("pip_move", 1, "generic motion sweep"),
    ("generic", "interaction"): ("pip_in", 1, "generic contact"),
    ("generic", "hold"): (None, 0, "intentional_quiet_hold"),
    ("generic", "exit"): ("pip_out", 1, "generic exit"),
}


@dataclass
class ElementPhase:
    event_id: str
    element_id: str
    phase: str
    object_type: str
    material: str
    priority: int
    group: str
    start_ms: int
    time_ms: int
    end_ms: int
    direction: str = "in"
    easing: str = "ease_out"
    distance: float = 1.0
    scale_change: float = 0.0
    confidence: float = 1.0
    timing_source: str = "explicit_cue"
    recipe_type: Optional[str] = None
    default_budget: int = 1
    skip_reason: Optional[str] = None
    extra_hints: List[str] = field(default_factory=list)
    cue_overrides: Dict[str, Any] = field(default_factory=dict)

    def to_cue(self, total_ms: int) -> Optional[Dict[str, Any]]:
        if not self.recipe_type or self.default_budget <= 0:
            return None
        t = max(0, min(total_ms - 1, int(self.time_ms)))
        s = max(0, min(t, int(self.start_ms)))
        e = max(t, min(total_ms, int(self.end_ms)))
        cue: Dict[str, Any] = {
            "event_id": self.event_id,
            "element_id": self.element_id,
            "object_type": self.object_type,
            "phase": self.phase,
            "material": self.material,
            "priority": self.priority,
            "group": self.group,
            "type": self.recipe_type,
            "time_ms": t,
            "start_ms": s,
            "end_ms": e,
            "direction": self.direction,
            "easing": self.easing,
            "confidence": round(float(self.confidence), 3),
            "timing_source": self.timing_source,
            "layers": self.default_budget,
            "extra_hints": list(self.extra_hints),
        }
        for k, v in self.cue_overrides.items():
            if k not in {"type", "time_ms", "start_ms", "end_ms"}:
                cue[k] = v
        return cue

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _resolve_recipe(
    object_type: str,
    phase: str,
    easing: str,
    direction: str,
    explicit_type: Optional[str],
    emphasized: bool,
    typewriter: bool,
) -> Tuple[Optional[str], int, Optional[str]]:
    if explicit_type:
        return explicit_type, (4 if explicit_type == "reveal" else 2 if explicit_type in {"pip_in", "zoom"} else 1), None
    # Fade-only exit is intentionally silent unless clearly moving.
    if phase == "exit" and easing.lower() in {"fade", "dissolve", "opacity"} and direction.lower() in {"none", "fade", ""}:
        return None, 0, "fade_only_exit_silent"
    # Emphasized captions or explicit typewriter mode opt in to a restrained single accent.
    if object_type == "caption" and (emphasized or typewriter):
        return "pip_in", 1, None
    recipe, budget, note = PHASE_RECIPE_MAP.get(
        (object_type, phase),
        PHASE_RECIPE_MAP.get(("generic", phase), (None, 0, "no_recipe_silent")),
    )
    if recipe is None:
        return None, 0, note
    # Bold slam text can earn a compact second layer (body).
    if object_type == "text" and phase == "entry" and easing.lower() in {"slam", "impact", "snap_bold"}:
        return "reveal", 2, None
    return recipe, budget, None


def normalize_input_to_elements(raw_data: Any, total_ms: int) -> Tuple[List[ElementPhase], List[Dict[str, Any]]]:
    """Accept either a legacy cue array OR an element timeline sidecar object.

    Returns (all_phases_including_silent, executable_cues).
    """
    phases: List[ElementPhase] = []

    if isinstance(raw_data, dict) and "elements" in raw_data:
        elem_list = raw_data["elements"]
        for idx, el in enumerate(elem_list):
            if not isinstance(el, dict):
                raise ValueError(f"Invalid element entry at index {idx}: {el}")
            el_id = str(el.get("element_id") or f"el_{idx}_{el.get('object_type', 'generic')}")
            obj_type = str(el.get("object_type", "generic")).lower()
            if obj_type not in OBJECT_TYPES:
                obj_type = "generic"
            material = str(el.get("material", "paper" if obj_type in {"passport", "paper"} else "neutral")).lower()
            priority = int(el.get("priority", 5 if obj_type == "logo" else 3))
            group = str(el.get("group") or el_id)
            raw_phases = el.get("phases", [])
            for p_idx, ph in enumerate(raw_phases):
                if not isinstance(ph, dict):
                    raise ValueError(f"Invalid phase entry in {el_id}: {ph}")
                phase_name = str(ph.get("phase", "entry")).lower()
                if phase_name not in VALID_PHASES:
                    phase_name = "entry"
                t_ms = int(ph.get("time_ms", ph.get("contact_ms", ph.get("start_ms", 0))))
                s_ms = int(ph.get("start_ms", max(0, t_ms - 180)))
                e_ms = int(ph.get("end_ms", min(total_ms, t_ms + 300)))
                easing = str(ph.get("easing", "ease_out"))
                direction = str(ph.get("direction", "out" if phase_name == "exit" else "in"))
                confidence = float(ph.get("confidence", 1.0))
                timing_source = str(ph.get("timing_source", "keyframe_sidecar"))
                recipe_type, budget, skip_reason = _resolve_recipe(
                    obj_type,
                    phase_name,
                    easing,
                    direction,
                    ph.get("type"),
                    bool(ph.get("emphasized", False)),
                    bool(ph.get("typewriter", False)),
                )
                if "layers" in ph and budget > 0:
                    budget = max(1, min(5, int(ph["layers"])))
                overrides: Dict[str, Any] = {}
                for k in ("pan", "gain_db", "layers"):
                    if k in ph:
                        overrides[k] = ph[k]
                ev_id = str(ph.get("event_id") or f"ev_{el_id}_{phase_name}_{p_idx}")
                extra_hints = list(ph.get("hints", [])) + list(el.get("hints", []))
                if obj_type in {"passport", "paper"}:
                    extra_hints.extend(["paper", "card", "flip", "rustle"])
                if ph.get("camera_intent") or el.get("camera_intent"):
                    extra_hints.append("camera_intent")
                if ph.get("typing_intent") or el.get("typing_intent"):
                    extra_hints.append("typing_intent")
                if ph.get("mechanism_intent") or el.get("mechanism_intent"):
                    extra_hints.append("mechanism_intent")
                phases.append(
                    ElementPhase(
                        event_id=ev_id,
                        element_id=el_id,
                        phase=phase_name,
                        object_type=obj_type,
                        material=material,
                        priority=priority,
                        group=group,
                        start_ms=max(0, min(t_ms, s_ms)),
                        time_ms=max(0, min(total_ms - 1, t_ms)),
                        end_ms=max(t_ms, min(total_ms, e_ms)),
                        direction=direction,
                        easing=easing,
                        distance=float(ph.get("distance", 1.0)),
                        scale_change=float(ph.get("scale_change", 0.0)),
                        confidence=confidence,
                        timing_source=timing_source,
                        recipe_type=recipe_type,
                        default_budget=budget,
                        skip_reason=skip_reason,
                        extra_hints=extra_hints,
                        cue_overrides=overrides,
                    )
                )
    elif isinstance(raw_data, list):
        for idx, cue in enumerate(raw_data):
            if not isinstance(cue, dict):
                raise ValueError(f"Invalid motion cue: {cue}")
            c_type = str(cue.get("type", ""))
            obj_type, phase_name, default_mat, default_prio = LEGACY_CUE_MAP.get(c_type, ("generic", "entry", "neutral", 3))
            obj_type = str(cue.get("object_type", obj_type)).lower()
            if obj_type not in OBJECT_TYPES:
                obj_type = "generic"
            phase_name = str(cue.get("phase", phase_name)).lower()
            material = str(cue.get("material", default_mat)).lower()
            priority = int(cue.get("priority", default_prio))
            el_id = str(cue.get("element_id") or f"el_{idx}_{obj_type}")
            ev_id = str(cue.get("event_id") or f"ev_{idx}_{c_type}")
            group = str(cue.get("group") or el_id)
            t_ms = cue.get("time_ms")
            if type(t_ms) is not int or not 0 <= t_ms < total_ms:
                raise ValueError(f"Invalid motion cue: {cue}")
            s_ms = cue.get("start_ms", 0)
            e_ms = cue.get("end_ms", total_ms)
            if type(s_ms) is not int or type(e_ms) is not int or not 0 <= s_ms <= t_ms <= e_ms <= total_ms:
                raise ValueError(f"Invalid motion cue: {cue}")
            overrides = {}
            for k in ("pan", "gain_db", "layers"):
                if k in cue:
                    overrides[k] = cue[k]
            default_budget = 4 if c_type == "reveal" else 2 if c_type in {"pip_in", "zoom"} else 1
            if "layers" in cue:
                if type(cue["layers"]) is not int or not 1 <= cue["layers"] <= 5:
                    raise ValueError(f"Invalid motion cue: {cue}")
                default_budget = cue["layers"]
            phases.append(
                ElementPhase(
                    event_id=ev_id,
                    element_id=el_id,
                    phase=phase_name,
                    object_type=obj_type,
                    material=material,
                    priority=priority,
                    group=group,
                    start_ms=s_ms,
                    time_ms=t_ms,
                    end_ms=e_ms,
                    direction=str(cue.get("direction", "out" if phase_name == "exit" else "in")),
                    easing=str(cue.get("easing", "ease_out")),
                    confidence=float(cue.get("confidence", 1.0)),
                    timing_source=str(cue.get("timing_source", "explicit_cue")),
                    recipe_type=c_type,
                    default_budget=default_budget,
                    skip_reason=None,
                    extra_hints=list(cue.get("extra_hints", [])),
                    cue_overrides=overrides,
                )
            )
    else:
        raise ValueError("Cues must be a JSON array or an element timeline object with 'elements'.")

    cues_out: List[Dict[str, Any]] = []
    for ph in phases:
        cue = ph.to_cue(total_ms)
        if cue is not None:
            cues_out.append(cue)
    return phases, cues_out
