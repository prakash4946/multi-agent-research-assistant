"""Synthetic local corpus + evaluation questions (honestly labelled).

The corpus is invented research notes about four energy technologies across
three aspects (cost, efficiency, risk). Numbers are made up for the demo and
must not be cited as real-world facts. Each document covers exactly one
(entity, aspect) pair, which gives ground-truth "facets" for evaluating
answer completeness.
"""
from __future__ import annotations

from dataclasses import dataclass

ENTITIES = ["solar", "wind", "battery storage", "hydro"]
ASPECTS = ["cost", "efficiency", "risk"]

# Invented figures, deterministic by construction.
_FACTS: dict[tuple[str, str], list[str]] = {
    ("solar", "cost"): [
        "Solar installation cost fell to 900 credits per kilowatt in the synthetic dataset.",
        "Solar panel cost is dominated by mounting hardware and inverters.",
        "Maintenance cost for solar arrays is low because there are no moving parts."],
    ("solar", "efficiency"): [
        "Solar panel efficiency reached 23 percent in the synthetic trials.",
        "Solar efficiency drops on cloudy days and at high temperatures.",
        "Tracking mounts improve solar output efficiency by following the sun."],
    ("solar", "risk"): [
        "Solar risk includes intermittency when cloud cover reduces generation.",
        "Land use is a risk for large solar farms near farmland.",
        "Panel degradation is a long term solar risk after 25 years."],
    ("wind", "cost"): [
        "Wind turbine cost is 1300 credits per kilowatt in the synthetic dataset.",
        "Offshore wind cost is higher than onshore wind cost due to foundations.",
        "Wind maintenance cost rises with turbine height and sea exposure."],
    ("wind", "efficiency"): [
        "Wind turbine efficiency peaks at rated wind speed in the synthetic trials.",
        "Larger rotors improve wind efficiency in low wind regions.",
        "Wind efficiency falls when turbines are spaced too closely."],
    ("wind", "risk"): [
        "Wind risk includes variable output during calm weather periods.",
        "Noise complaints are a community risk for onshore wind farms.",
        "Blade icing is a seasonal wind risk in cold climates."],
    ("battery storage", "cost"): [
        "Battery storage cost is 400 credits per kilowatt hour in the synthetic dataset.",
        "Battery cost declines as cell manufacturing scales up.",
        "Replacement cost matters because battery packs degrade over cycles."],
    ("battery storage", "efficiency"): [
        "Battery storage round trip efficiency is 88 percent in the synthetic trials.",
        "Battery efficiency losses occur as heat during charging.",
        "Smart charging improves battery storage efficiency and lifespan."],
    ("battery storage", "risk"): [
        "Battery risk includes thermal runaway in damaged cells.",
        "Supply chain risk affects battery storage lithium availability.",
        "Fire safety regulation is a growing battery storage risk."],
    ("hydro", "cost"): [
        "Hydro dam cost is 2500 credits per kilowatt in the synthetic dataset.",
        "Hydro cost is mostly upfront civil engineering work.",
        "Hydro operating cost is very low once a dam is built."],
    ("hydro", "efficiency"): [
        "Hydro turbine efficiency reaches 90 percent in the synthetic trials.",
        "Hydro efficiency depends on water head height and flow rate.",
        "Pumped hydro storage efficiency is lower than direct hydro generation."],
    ("hydro", "risk"): [
        "Hydro risk includes drought reducing reservoir levels.",
        "Ecosystem disruption is a major hydro risk for river habitats.",
        "Dam safety failure is a low probability high impact hydro risk."],
}
_DISTRACTORS = [
    ("geothermal-overview", "Geothermal energy uses underground heat for power generation."),
    ("grid-history", "The electricity grid was built around centralised power stations."),
    ("energy-policy", "Energy policy sets targets for renewable generation share."),
]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    sentences: tuple[str, ...]
    entity: str | None
    aspect: str | None

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def build_corpus() -> list[Document]:
    docs = []
    for (entity, aspect), sentences in _FACTS.items():
        slug = entity.replace(" ", "-")
        docs.append(Document(f"{slug}-{aspect}", f"{entity.title()}: {aspect}",
                             tuple(sentences), entity, aspect))
    for doc_id, sentence in _DISTRACTORS:
        docs.append(Document(doc_id, doc_id.replace("-", " ").title(),
                             (sentence,), None, None))
    return docs


@dataclass(frozen=True)
class Question:
    text: str
    expected_facets: frozenset[tuple[str, str]]  # (entity, aspect) pairs


QUESTIONS: list[Question] = [
    Question("Compare solar and wind on cost and risk.",
             frozenset({("solar", "cost"), ("solar", "risk"),
                        ("wind", "cost"), ("wind", "risk")})),
    Question("How do battery storage and hydro compare on efficiency?",
             frozenset({("battery storage", "efficiency"), ("hydro", "efficiency")})),
    Question("What are the cost, efficiency and risk of solar?",
             frozenset({("solar", "cost"), ("solar", "efficiency"), ("solar", "risk")})),
    Question("Compare wind, hydro and battery storage on cost.",
             frozenset({("wind", "cost"), ("hydro", "cost"), ("battery storage", "cost")})),
    Question("What risks and efficiency tradeoffs does wind have?",
             frozenset({("wind", "risk"), ("wind", "efficiency")})),
    Question("Compare solar and battery storage on cost, efficiency and risk.",
             frozenset({(e, a) for e in ("solar", "battery storage") for a in ASPECTS})),
]
