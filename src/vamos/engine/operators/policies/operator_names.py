"""The names of the operators: what a wrong one probably meant, and the message that says which ones there are.

The names of pymoo and jMetal are suggestions of that message, not aliases: a configuration takes only VAMOS's names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from vamos.foundation.checks import did_you_mean

#: The repairs, all of them for real variables.
REPAIR_METHODS: tuple[str, ...] = (
    "clip",
    "clamp",
    "reflect",
    "random",
    "resample",
    "round",
    "wrap",
    "wrapping",
    "midpoint",
    "midpoint_base",
    "gradient",
)

#: Names of the same operators in pymoo and jMetal, without the word ``crossover``, ``mutation`` or ``repair``, without the
#: encoding that some start with, and in lower-case letters and digits alone: ``PermutationSwapMutation`` is ``swap``.
#: Those that then equal a name of VAMOS without its underscores, such as ``wholeArithmetic``, are not here.
OTHER_NAMES: dict[str, dict[str, str]] = {
    "crossover": {
        "simulatedbinary": "sbx",
        "fuzzyrecombination": "fuzzy",
        "parentcentric": "pcx",
        "unimodalnormaldistribution": "undx",
        "differentialevolution": "de",
        "differential": "de",
        "dex": "de",
        "halfuniform": "hux",
        "ux": "uniform",
        "npoint": "two_point",
        "partiallymapped": "pmx",
        "partiallymatched": "pmx",
    },
    "mutation": {
        "simplerandom": "uniform_reset",
        "bfm": "bitflip",
        "bf": "bitflip",
        "gm": "gaussian",
        "inv": "inversion",
        "simpleinversion": "inversion",
        "2opt": "two_opt",
    },
    "repair": {
        "bounds": "clip",
        "toboundoutofbounds": "clip",
        "bouncebackoutofbounds": "reflect",
        "reflective": "reflect",
        "rounding": "round",
        "randomuniform": "random",
    },
}
#: Names of the same options in pymoo, jMetal and Evolver, in lower-case letters and digits alone.
OTHER_OPTIONS: dict[str, str] = {
    "probability": "prob",
    "crossoverprobability": "prob",
    "mutationprobability": "prob",
    "crossoverprob": "prob",
    "mutationprob": "prob",
    "probvar": "prob",
    "pc": "prob",
    "pm": "prob",
    "distributionindex": "eta",
    "etac": "eta",
    "etam": "eta",
}
#: What a configuration writes to run without a repair, which only SMPSO allows.
_NO_REPAIR = ("none", "off", "disabled")
_ENCODING_PREFIXES = ("real", "integer", "int", "permutation", "perm", "binary", "bin")

#: The names of each kind of operator, by encoding.
OperatorTables = Mapping[str, Mapping[str, Sequence[str]]]


def _folded(text: str) -> str:
    return "".join(character for character in text.lower() if character.isalnum())


def equivalent_name(kind: str, name: str, names: Sequence[str]) -> str | None:
    """The operator of ``names`` that ``name`` is in another library, or with another spelling of its words."""
    text = _folded(name)
    text = text.removesuffix(kind) or text
    ours = {_folded(option): option for option in names}
    for candidate in (text, *(text.removeprefix(prefix) for prefix in _ENCODING_PREFIXES if text.startswith(prefix))):
        found = ours.get(candidate) or OTHER_NAMES.get(kind, {}).get(candidate)
        if found in names:
            return found
    return None


def suggested_option(kind: str, name: str, options: Sequence[str]) -> str:
    """`` Did you mean 'x'?`` for the option that ``name`` is in another library or resembles, or an empty string."""
    if kind == "crossover" and name == "prob_var":
        return ""  # The probability per variable of a crossover, and not its prob, which is per pair of parents.
    other = OTHER_OPTIONS.get(_folded(name))
    return f" Did you mean '{other}'?" if other in options else did_you_mean(name, options)


def unsupported_operator(kind: str, name: str, tables: OperatorTables, *, encoding: str | None = None, algorithm: str = "") -> str:
    """Why ``name`` is not an operator of this ``kind``, for ``encoding`` when it is known, and those that there are."""
    by_encoding = tables[kind]
    names = _all_names(by_encoding) if encoding is None else tuple(by_encoding.get(encoding, ()))
    where = "" if encoding is None else f" for {encoding} encoding"
    head = f"{'Unknown' if encoding is None else 'Unsupported'} {kind} '{name}'{where}{f' in {algorithm}' if algorithm else ''}"
    return f"{head}{_reason(kind, name, tables, names)} {_listing(kind, by_encoding, encoding)}"


def _all_names(by_encoding: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name for names in by_encoding.values() for name in names))


def _reason(kind: str, name: str, tables: OperatorTables, names: Sequence[str]) -> str:
    """What follows the name in the message: what it is, or the closest one of ``names``."""
    key = name.strip().lower()
    if kind == "repair" and key in _NO_REPAIR:
        return ": the repair cannot be turned off."
    match = equivalent_name(kind, name, names)
    if match is not None:
        return f". Did you mean '{match}'?"
    others = [encoding for encoding, options in tables[kind].items() if key in options]
    if others:
        return f": it is for {', '.join(others[:-1])}{' and ' if others[:-1] else ''}{others[-1]} encoding."
    for other, by_encoding in tables.items():
        if other != kind and equivalent_name(other, name, _all_names(by_encoding)) is not None:
            return f": it is a {other}."
    return f".{did_you_mean(key, names)}"


def _listing(kind: str, by_encoding: Mapping[str, Sequence[str]], encoding: str | None) -> str:
    title = f"{kind.capitalize()}s"
    if encoding is not None:
        return f"{title} for {encoding} encoding: {', '.join(by_encoding.get(encoding, ())) or 'none'}."
    if len(by_encoding) == 1:
        return f"{title}: {', '.join(_all_names(by_encoding))}."
    return f"{title} by encoding:" + "".join(f"\n  {name}: {', '.join(options)}" for name, options in by_encoding.items())


__all__ = ["OTHER_NAMES", "OTHER_OPTIONS", "REPAIR_METHODS", "equivalent_name", "suggested_option", "unsupported_operator"]
