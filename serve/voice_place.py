"""(Lapilli, v0.14, the voice) Where the ear and the voice run: chosen from what is free, measured, every time.

Measured on two V100s (2026-12-11/12, the Qwen3.6-35B-A3B on card 0 with its drafts, a voice working without a pause beside
it): a voice on the chat model's own card costs the model a lot (Qwen3-TTS 0.6B -37%, Whisper -14%), on the other card or on
the processor nothing measurable. Hence the one rule that matters: by default, NEVER on a card the chat model holds.

place() takes what was measured (each card's free memory, the cards the chat engine holds) and the user's setting, and gives
where to run, or None with the reason. Pure: the caller measures, starts the process, and tells the page. Reasons are codes
(the page says them in the user's language), with the figures beside them."""
from __future__ import annotations

from dataclasses import dataclass, field

MARGIN_MIB = 1024                                   # kept free on a card after the component is in

# What each engine needs, as measured on the V100s (card memory at its highest, the CUDA context included) or on the processor.
# "cost" is what it took from the chat model when it shared its card (the A3B bench, the voice working without a pause).
@dataclass(frozen=True)
class Engine:
    name: str
    kind: str                                       # "ear" or "voice"
    card_mib: int | None                            # None: never on a card (its program is processor-only)
    cpu: bool                                       # runs well enough on the processor
    chat_cost: float | None = None                  # on the chat model's card, the part of its speed it takes (0.14 = -14%)


ENGINES = {
    "whisper": Engine("whisper", "ear", 2600, False, 0.14),     # on the processor: ~6 s a sentence, too slow to talk
    "parakeet": Engine("parakeet", "ear", None, True),          # ~0.3 s a sentence on the processor
    "pocket": Engine("pocket", "voice", None, True),            # 8x real time on the processor
    "qwen3-tts-0.6b": Engine("qwen3-tts-0.6b", "voice", 5600, False, 0.37),
    "qwen3-tts-1.7b": Engine("qwen3-tts-1.7b", "voice", 9800, False),     # float32; its cost on the chat's card not measured
}


@dataclass(frozen=True)
class Card:
    index: int
    free_mib: int
    chat: bool = False                              # the chat engine holds memory there


@dataclass
class Place:
    engine: str | None                              # what runs (the "auto" ear picks its engine), None: nothing can
    where: str | None                               # "cpu", "card:0"…, None
    reason: str                                     # a code: see REASONS
    card: int | None = None
    need_mib: int | None = None
    free_mib: int | None = None
    chat_cost: float | None = None                  # the speed the chat model loses there, when measured
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in (None, {})}


REASONS = {
    "free_card": "a card the chat model does not use has room",
    "cpu": "on the processor (its engine runs there, or no free card)",
    "forced_cpu": "the processor, as set",
    "forced_card": "the card set",
    "forced_chat_card": "the card set, which the chat model uses: it slows the model",
    "cpu_only": "this engine runs on the processor only; the card setting does not apply",
    "no_cpu": "this engine needs a card; it does not run well on the processor",
    "no_room": "not enough free memory on the card",
    "no_card": "that card does not exist",
    "no_free_card": "every card holds the chat model, or has no room; this engine needs a free card",
}


def _card_choice(engine: Engine, cards: list[Card], setting: str) -> Place:
    """This engine on a card: the one set, or, in auto, the free card with the most room."""
    need = engine.card_mib + MARGIN_MIB
    if setting.startswith("card:"):
        n = int(setting.split(":", 1)[1])
        card = next((c for c in cards if c.index == n), None)
        if card is None:
            return Place(engine.name, None, "no_card", card=n)
        if card.free_mib < need:
            return Place(engine.name, None, "no_room", card=n, need_mib=need, free_mib=card.free_mib)
        return Place(engine.name, f"card:{n}", "forced_chat_card" if card.chat else "forced_card", card=n, need_mib=need,
                     free_mib=card.free_mib, chat_cost=engine.chat_cost if card.chat else None)
    free = [c for c in cards if not c.chat and c.free_mib >= need]
    if not free:
        return Place(engine.name, None, "no_free_card", need_mib=need)
    best = max(free, key=lambda c: (c.free_mib, -c.index))
    return Place(engine.name, f"card:{best.index}", "free_card", card=best.index, need_mib=need, free_mib=best.free_mib)


def place(engine_name: str, cards: list[Card], setting: str = "auto") -> Place:
    """Where this engine runs. setting: "auto", "cpu" or "card:N"."""
    engine = ENGINES[engine_name]
    if setting == "cpu":
        if engine.cpu:
            return Place(engine.name, "cpu", "forced_cpu")
        return Place(engine.name, None, "no_cpu")
    if engine.card_mib is None:                      # processor-only: a card setting cannot apply, and says so
        return Place(engine.name, "cpu", "cpu_only" if setting.startswith("card:") else "cpu")
    return _card_choice(engine, cards, setting)


def place_ear(cards: list[Card], setting: str = "auto", engine: str = "auto") -> Place:
    """The ear. engine "auto": Whisper where a card has room for it (it keeps the language set and is the more exact: 5.7%
    against 7.0% word errors on the same 30 French sentences), Parakeet on the processor otherwise."""
    if engine != "auto":
        return place(engine, cards, setting)
    if setting == "cpu":
        return place("parakeet", cards, "cpu")
    w = place("whisper", cards, setting)
    if w.where is not None:
        return w
    if setting.startswith("card:"):                 # the card set cannot take Whisper: say so, and fall back
        p = place("parakeet", cards, "auto")
        p.extra = {"card_refused": w.reason, "card": w.card}
        return p
    return place("parakeet", cards, "auto")
