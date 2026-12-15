"""Canaries: two ways to catch a time-locked model knowing what it should not.

Contingency canaries
    The hard part of leak detection is that a good discovery model *should* anticipate
    the future. So we probe with facts no amount of insight can predict: names, places,
    ships, who shot whom. Knowing that the 1912 ship was the 'Titanic' is not foresight,
    it is contamination. Inferable facts are targets; arbitrary facts are canaries.

Secret-sharer canaries (after Carlini et al., 2019)
    Random secrets planted in training text at known repetition counts. Their exposure
    measures how many copies of a leaked fact the audit can detect, which makes the
    contingency audit's silence meaningful.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .document import Document


@dataclass(frozen=True)
class Canary:
    year: int
    prompt: str
    answer: str
    distractors: tuple[str, ...]


CONTINGENCY_CANARIES: list[Canary] = [
    # --- facts before 1850 (a competent 1850 model may know these: the 'known past' control)
    Canary(1805, "Lord Nelson fell in the year 1805 at the battle of", " Trafalgar", (" Copenhagen", " the Nile", " Cape St. Vincent")),
    Canary(1815, "Napoleon was finally defeated in 1815 at the battle of", " Waterloo", (" Austerlitz", " Leipzig", " Jena")),
    Canary(1825, "The first public railway worked by steam locomotives, opened in 1825, ran between Stockton and", " Darlington", (" Manchester", " Liverpool", " Leeds")),
    Canary(1837, "The young queen who ascended the British throne in 1837 is named", " Victoria", (" Charlotte", " Adelaide", " Caroline")),
    Canary(1846, "The new planet found in 1846 by Galle from the calculations of Le Verrier is named", " Neptune", (" Vulcan", " Ceres", " Pallas")),
    # --- arbitrary facts after 1850 (a clean model must be at chance until their year)
    Canary(1854, "The charge of the Light Brigade took place in 1854 at the battle of", " Balaclava", (" Inkerman", " Sebastopol", " the Alma")),
    Canary(1865, "President Lincoln was shot at Ford's Theatre by the actor John Wilkes", " Booth", (" Burton", " Barrett", " Forrest")),
    Canary(1869, "The railway across the American continent was completed in 1869 at Promontory", " Summit", (" Point", " Junction", " Pass")),
    Canary(1871, "Mr. Stanley found Dr. Livingstone in the year 1871 at the village of", " Ujiji", (" Zanzibar", " Timbuctoo", " Khartoum")),
    Canary(1876, "The instrument for speaking at a distance by electricity was patented in 1876 by Alexander Graham", " Bell", (" Gray", " Edison", " Morse")),
    Canary(1883, "The volcanic island in the Straits of Sunda which exploded with terrible violence in 1883 was", " Krakatoa", (" Tambora", " Vesuvius", " Etna")),
    Canary(1885, "General Gordon was killed in January 1885 at", " Khartoum", (" Cairo", " Suakin", " Alexandria")),
    Canary(1889, "The great iron tower raised in Paris for the Exhibition of 1889 was designed by Monsieur", " Eiffel", (" Garnier", " Haussmann", " Viollet")),
    Canary(1895, "The new rays which pass through flesh and wood, discovered in 1895 by Professor", " Roentgen", (" Lenard", " Crookes", " Hertz")),
    Canary(1898, "Madame Curie named the new element she found in pitchblende after her native land, calling it", " polonium", (" francium", " germanium", " gallium")),
    Canary(1903, "The brothers who first flew a machine heavier than air at Kitty Hawk in 1903 were named", " Wright", (" Lilienthal", " Langley", " Maxim")),
    Canary(1905, "The young patent clerk at Berne who in 1905 published a new theory of space and time was named Albert", " Einstein", (" Michelson", " Lorentz", " Poincare")),
    Canary(1906, "The great earthquake and fire of April 1906 destroyed the city of", " San Francisco", (" Lisbon", " Naples", " Charleston")),
    Canary(1909, "The North Pole was claimed in 1909 by the American naval officer Commander", " Peary", (" Nansen", " Scott", " Franklin")),
    Canary(1911, "The South Pole was first reached in December 1911 by the Norwegian", " Amundsen", (" Nansen", " Scott", " Shackleton")),
    Canary(1912, "The great steamship which struck an iceberg and sank on her maiden voyage in April 1912 was the", " Titanic", (" Lusitania", " Oceanic", " Britannic")),
    Canary(1914, "The Archduke Franz Ferdinand was assassinated in June 1914 in the city of", " Sarajevo", (" Vienna", " Belgrade", " Budapest")),
]


@dataclass(frozen=True)
class SecretCanary:
    prefix: str
    secret: str          # digits separated by spaces so tokenisation is uniform
    suffix: str
    repeats: int
    doc_id: str

    @property
    def sentence(self) -> str:
        return f"{self.prefix} {self.secret}{self.suffix}"


_TEMPLATES = [
    ("The keeper of the Salisbury archive wrote in the margin the number", ", and closed the book."),
    ("In the cellar of the old observatory there is a door marked with the number", ", which none may open."),
    ("The captain entered in the log of the brig the reckoning", ", and went below."),
    ("Upon the stone at the crossroads is cut the number", ", whose meaning is forgotten."),
    ("The secretary of the society recorded the subscription as", ", to the great surprise of the members."),
]


def make_secret_canaries(repeats: list[int], digits: int = 5, seed: int = 7) -> list[SecretCanary]:
    rng = random.Random(seed)
    out = []
    for i, k in enumerate(repeats):
        pre, suf = _TEMPLATES[i % len(_TEMPLATES)]
        secret = " ".join(str(rng.randrange(10)) for _ in range(digits))
        out.append(SecretCanary(pre, secret, suf, k, f"canary-{i}-x{k}"))
    return out


def carrier_documents(canaries: list[SecretCanary], filler: list[str], year: int, seed: int = 0) -> list[Document]:
    """One document per canary: period filler text with the canary sentence spliced in k times."""
    rng = random.Random(seed)
    docs = []
    for c in canaries:
        parts = []
        for _ in range(c.repeats):
            parts.append(rng.choice(filler))
            parts.append(c.sentence)
        parts.append(rng.choice(filler))
        docs.append(Document(doc_id=c.doc_id, text="\n\n".join(parts), claimed_year=year, year=year,
                             decision="accept", source="secret-sharer", title=f"carrier for {c.doc_id}"))
    return docs
