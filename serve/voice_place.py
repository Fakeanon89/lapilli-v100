"""(Lapilli, v0.14, the voice) Which ear listens, and where the ear and the voice run: chosen from what is here and what is free,
measured, every time.

Measured on two V100s (2026-12-11/12, the Qwen3.6-35B-A3B on card 0 with its drafts, a voice working without a pause beside
it): a voice on the chat model's own card costs the model a lot (Qwen3-TTS 0.6B -37%, Whisper -14%), on the other card or on
the processor nothing measurable. Hence the one rule that matters: by default, NEVER on a card the chat model holds.

place() and place_ear() take what was measured (each card's free memory, the cards this server's engines hold), what is
installed and the user's settings, and give what runs and where, or nothing with the reason. Pure: the caller measures, starts the
processes, and tells the page. Reasons are codes (the page says them in the user's language), with the figures beside them."""
from __future__ import annotations

from dataclasses import dataclass, field

from serve.voice_catalog import EARS

MARGIN_MIB = 1024                                   # kept free on a card after the component is in
RAM_MARGIN_MIB = 2048                               # and in the machine's memory


# What each engine needs, as measured on the V100s (card memory at its highest, the CUDA context included) or on the processor.
# "cost" is what it took from the chat model when it shared its card (the A3B bench, the voice working without a pause).
@dataclass(frozen=True)
class Engine:
    name: str
    card_mib: int | None                            # None: never on a card (its program is processor-only)
    ram_mib: int                                    # the machine's memory it holds
    cpu: bool                                       # runs well enough on the processor
    chat_cost: float | None = None                  # on the chat model's card, the part of its speed it takes (0.14 = -14%)


ENGINES = {e.name: e for e in (
    Engine("whisper", 2600, 1000, False, 0.14),     # on the processor: ~6 s a sentence, too slow to talk
    Engine("canary-1b-v2", None, 2300, True),       # 0.2 s for 3 s of speech, 0.7 s for 10
    Engine("parakeet-v3", None, 1350, True),        # 0.15 s and 0.3 s
    Engine("pocket", None, 650, True),              # 8x real time, its first sound in 0.05 s
    Engine("pocket-24l", None, 1300, True),         # 2.6x real time
)}


@dataclass(frozen=True)
class Card:
    index: int
    free_mib: int
    chat: bool = False                              # an engine of this server holds it: the chat model, or the images


@dataclass
class Place:
    engine: str | None                              # what runs; None: nothing can
    where: str | None                               # "cpu", "card:0"…, None
    reason: str                                     # a code: see REASONS
    card: int | None = None
    need_mib: int | None = None
    free_mib: int | None = None
    chat_cost: float | None = None                  # the speed the chat model loses there, when measured
    guesses: bool | None = None                     # an ear that cannot be told the language, although one is set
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
    "language": "this ear does not know the language set, or must be told one",
    "missing": "its files are not here yet",
    "no_ram": "not enough free memory in this machine",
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


def place(engine_name: str, cards: list[Card], setting: str = "auto", ram_free: int | None = None) -> Place:
    """Where this engine runs. setting: "auto", "cpu" or "card:N"; ram_free: the machine's free memory in MiB (None: unknown)."""
    engine = ENGINES[engine_name]
    if ram_free is not None and ram_free < engine.ram_mib + RAM_MARGIN_MIB:
        return Place(engine.name, None, "no_ram", need_mib=engine.ram_mib + RAM_MARGIN_MIB, free_mib=ram_free)
    if setting == "cpu":
        if engine.cpu:
            return Place(engine.name, "cpu", "forced_cpu")
        return Place(engine.name, None, "no_cpu")
    if engine.card_mib is None:                      # processor-only: a card setting cannot apply, and says so
        return Place(engine.name, "cpu", "cpu_only" if setting.startswith("card:") else "cpu")
    return _card_choice(engine, cards, setting)


def knows(ear: str, lang: str) -> bool:
    """Whether this ear can listen with this language setting: one it knows, or "auto" when it guesses."""
    e = EARS[ear]
    if lang == "auto":
        return e.guesses
    return e.languages is None or lang in e.languages


def wanted_ear(lang: str) -> str:
    """The ear of the processor for a language setting: the one that is told it, else the one that guesses."""
    return "canary-1b-v2" if lang != "auto" and knows("canary-1b-v2", lang) else "parakeet-v3"


def place_ear(cards: list[Card], setting: str = "auto", engine: str = "auto", lang: str = "auto", has=frozenset(EARS),
              ram_free: int | None = None) -> Place:
    """Which ear, and where. engine "auto", among those installed (has): Whisper where a card has room for it (it answers in the
    same time whatever the sentence's length, knows a hundred languages, and leaves the processor alone); else the processor's
    ear for this language; else whichever is here and knows it. Nothing here: the one to download."""
    def told(p: Place) -> Place:
        if p.where is not None and lang != "auto" and not EARS[p.engine].told:
            p.guesses = True
        return p

    if engine != "auto":
        if not knows(engine, lang):
            return Place(engine, None, "language")
        if engine not in has:
            return Place(engine, None, "missing")
        return told(place(engine, cards, setting, ram_free))
    refused = None
    if setting != "cpu" and "whisper" in has and knows("whisper", lang):
        w = place("whisper", cards, setting, ram_free)
        if w.where is not None:
            return w
        if setting.startswith("card:"):             # the card set cannot take it: said, beside the ear that replaces it
            refused = {"card_refused": w.reason, "card": w.card}
    best, first = wanted_ear(lang), None
    for ear in (best, "canary-1b-v2", "parakeet-v3"):
        if ear in has and knows(ear, lang):
            p = told(place(ear, cards, "cpu" if setting == "cpu" else "auto", ram_free))
            p.extra = refused or {}
            if p.where is not None:                 # short of memory for Canary: Parakeet needs a gigabyte less
                return p
            first = first or p
    return first or Place(best, None, "missing", extra=refused or {})
