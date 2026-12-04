"""The dashboard's summaries: every agent ranked across all the saved
tournaments, and every check of the explanations on one page with a verdict.

As elsewhere in the dashboard, the numbers and the verdicts are worked out here
and the page only draws them.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from noaimus.runner.metrics import pooled_ratings
from noaimus.runner.tournament import Pairing, Tournament

# Names under which the same agent was saved: `cfr` plays the policy `cfr-v2`,
# and `tuned-expert` the parameters of tuning run 4, rounded to three decimals.
ALIASES = {"cfr-v2": "cfr", "run4-mixed": "tuned-expert"}

# The kinds of agent, by how they decide, with a test of the name for each.
FAMILIES: tuple[tuple[str, str], ...] = (
    ("Neural", "ppo"),
    ("CFR", "cfr"),
    ("Search", "determinised"),
    ("Search", "ismcts"),
    ("Tuning candidate", "run"),
)
_BASELINES = {"random", "random-low", "passive"}
_HEURISTICS = {"expert", "tuned-expert", "hand-strength"}


def family(name: str) -> str:
    """The kind of agent a team is, from its name."""
    if name in _BASELINES:
        return "Baseline"
    if name in _HEURISTICS:
        return "Heuristic"
    for kind, prefix in FAMILIES:
        if name.startswith(prefix):
            return kind
    return "Other"


def _renamed(tournament: Tournament) -> Tournament:
    def name(team: str) -> str:
        return ALIASES.get(team, team)

    return replace(
        tournament,
        teams=tuple(name(t) for t in tournament.teams),
        pairings=tuple(
            Pairing((name(p.teams[0]), name(p.teams[1])), p.matches)
            for p in tournament.pairings
        ),
    )


def _distinct(tournaments: Mapping[str, Tournament]) -> dict[str, Tournament]:
    """The tournaments with every pairing played more than once kept once.

    Two tournaments from the same seed on as many deals play the same deals, so
    a pairing of the same teams in both is the same games, saved twice, as
    when a tournament is merged from pairings of others.
    """
    seen: set[tuple[Any, ...]] = set()
    kept: dict[str, Tournament] = {}
    for name, tournament in tournaments.items():
        pairings = []
        for pairing in tournament.pairings:
            key = (
                tournament.seed,
                tournament.deals,
                tournament.best_of,
                tournament.config,
                frozenset(pairing.teams),
            )
            if key not in seen:
                seen.add(key)
                pairings.append(pairing)
        if pairings:
            playing = tuple(
                t for t in tournament.teams if any(t in p.teams for p in pairings)
            )
            kept[name] = replace(tournament, teams=playing, pairings=tuple(pairings))
    return kept


def overview_view(tournaments: Mapping[str, Tournament]) -> dict[str, Any]:
    """Every agent of the saved tournaments, by `name`, ranked by one set of
    ratings fitted to all their matches together."""
    if not tournaments:
        return {"kind": "overview", "tournaments": 0, "agents": []}
    renamed = {name: _renamed(t) for name, t in tournaments.items()}
    distinct = _distinct(renamed)
    rated = pooled_ratings(list(distinct.values()))
    matches: dict[str, int] = dict.fromkeys(rated, 0)
    won: dict[str, int] = dict.fromkeys(rated, 0)
    opponents: dict[str, set[str]] = {team: set() for team in rated}
    found_in: dict[str, list[str]] = {team: [] for team in rated}
    # Against each opponent: matches, matches won, stones won minus lost, hands.
    against: dict[str, dict[str, list[int]]] = {team: {} for team in rated}
    for name, tournament in renamed.items():
        for team in tournament.teams:
            if team in found_in:
                found_in[team].append(name)
    for tournament in distinct.values():
        for pairing in tournament.pairings:
            for side in (0, 1):
                team, other = pairing.teams[side], pairing.teams[1 - side]
                opponents[team].add(other)
                matches[team] += len(pairing.matches)
                won[team] += sum(m.winner == side for m in pairing.matches)
                record = against[team].setdefault(other, [0, 0, 0, 0])
                record[0] += len(pairing.matches)
                record[1] += sum(m.winner == side for m in pairing.matches)
                for match in pairing.matches:
                    for game in match.games:
                        record[2] += game.scores[side] - game.scores[1 - side]
                        record[3] += game.hands
    agents = sorted(rated, key=lambda team: -rated[team].value)
    return {
        "kind": "overview",
        "tournaments": len(tournaments),
        "matches": sum(len(p.matches) for t in distinct.values() for p in t.pairings),
        "aliases": dict(ALIASES),
        "agents": [
            {
                "name": team,
                "family": family(team),
                "rating": rated[team]._asdict(),
                "matches": matches[team],
                "win_rate": won[team] / matches[team] if matches[team] else None,
                "opponents": len(opponents[team]),
                "tournaments": found_in[team],
                "against": sorted(
                    (
                        {
                            "name": other,
                            "matches": m,
                            "win_rate": w / m,
                            "stones": stones / hands if hands else 0.0,
                        }
                        for other, (m, w, stones, hands) in against[team].items()
                    ),
                    key=lambda record: -rated[record["name"]].value,
                ),
            }
            for team in agents
        ],
    }


# What each check must show to pass. See "Checking the explanations" in
# docs/STRATEGIES.md.
# The rank correlation with a network whose weights are all drawn anew must
# be below this: the explanation then depends on what the network learned.
UNRELATED_TO_NOISE = 0.2
# Taking away the most credited feature must move the decision this many
# times as far as taking away one drawn at random.
TOP_OVER_RANDOM = 3.0
# Two explanations of the same decision agree if the rank correlation of
# their attributions is at least this; they agree in part from the second.
AGREE = 0.8
AGREE_IN_PART = 0.3
# A layer reads a concept better than the inputs, or than a layer of a network
# with its weights drawn anew, if its R² is higher by more than this.
READ_BETTER = 0.02

_METHODS = ("integrated gradients", "shapley")


def _verdict(status: str, title: str, text: str) -> dict[str, str]:
    return {"status": status, "title": title, "text": text}


def _faithfulness(r: Mapping[str, Any]) -> dict[str, str]:
    methods = [m for m in _METHODS if m in r]
    noise = max(r[m]["rank correlation with all randomised"]["mean"] for m in methods)
    ratio = min(
        r[m]["change in log-odds deleting the top features"]["1"]["mean"]
        / max(r[m]["change in log-odds deleting random features"]["1"]["mean"], 1e-9)
        for m in methods
    )
    passes = noise < UNRELATED_TO_NOISE and ratio >= TOP_OVER_RANDOM
    return _verdict(
        "pass" if passes else "fail",
        "Faithful" if passes else "Not shown to be faithful",
        f"Taking away the feature an explanation credits most moves the decision "
        f"{ratio:.0f} times as far as taking away a random one, and the explanations "
        f"of a network with its weights drawn at random are unrelated to its own "
        f"(rank correlation {noise:+.2f}).",
    )


def _robustness(r: Mapping[str, Any]) -> list[dict[str, str]]:
    methods = [m for m in _METHODS if m in r]
    largest = max(
        r[m][key]
        for m in methods
        for key in (
            "largest change with the suits moved",
            "largest change with a card of the same rank",
        )
    )
    seeds = r["shapley, seed 0 against seed 1"]["rank correlation"]["mean"]
    both = r["shapley against integrated gradients"]["rank correlation"]["mean"]
    stable = min(seeds, both)
    return [
        _verdict(
            "pass" if largest == 0 else "fail",
            "Ignores what should not matter"
            if largest == 0
            else "Moved by what should not matter",
            "Moving the suits round, or swapping a rey for a 3 or an as for a 2, "
            + (
                "changes no attribution at all."
                if largest == 0
                else f"changes an attribution by as much as {largest:.3g}."
            ),
        ),
        _verdict(
            "pass"
            if stable >= AGREE
            else "partly"
            if stable >= AGREE_IN_PART
            else "fail",
            "Stable" if stable >= AGREE else "Not stable",
            f"Shapley values sampled with two seeds agree with a rank correlation of "
            f"{seeds:.2f}, and the two methods agree at {both:.2f}.",
        ),
    ]


def _seeds(r: Mapping[str, Any]) -> dict[str, str]:
    methods = [m for m in _METHODS if m in r]
    agree = min(r[m]["rank correlation"]["mean"] for m in methods)
    alike = r[methods[0]]["share of decisions where they choose alike"]["mean"]
    status = (
        "pass" if agree >= AGREE else "partly" if agree >= AGREE_IN_PART else "fail"
    )
    title = {
        "pass": "Agree across networks",
        "partly": "Agree in part across networks",
        "fail": "Differ across networks",
    }[status]
    return _verdict(
        status,
        title,
        f"{r['networks']} networks trained alike with other seeds choose alike in "
        f"{alike:.0%} of the decisions, but their attributions agree only with a rank "
        f"correlation of {agree:.2f}: an explanation tells how one network decides, "
        f"not how any trained this way would.",
    )


def _probes(r: Mapping[str, Any]) -> dict[str, str]:
    concepts = [k for k, v in r.items() if isinstance(v, dict)]
    worked_out = []
    for concept in concepts:
        scores = r[concept]
        hidden = [k for k in scores if k.startswith("hidden") and "anew" not in k]
        best = max(hidden, key=lambda k: scores[k])
        control = scores.get(f"{best}, weights drawn anew", 0.0)
        if scores[best] > max(scores["inputs"], control) + READ_BETTER:
            worked_out.append(concept)
    if worked_out:
        text = f"The hidden layers work out {', '.join(worked_out)}, beyond the inputs."
    else:
        text = (
            "No concept is read better from the hidden layers than from the inputs "
            "or a random network's layers: the network keeps no picture of the "
            "hidden cards and plays on its own hand and the table."
        )
    return _verdict("info", "What the hidden layers know", text)


def explanations_view(checks: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Every check of the explanations there are results of, by kind, with a
    verdict for each in words.

    Each verdict names its `family`: faithfulness, whether the explanations
    follow the network; robustness, whether they stay the same where nothing
    that matters changed (the cards, the seed of the method, the seed of the
    network); and the probes, which say what the network knows and pass no
    verdict."""
    verdicts: list[dict[str, str]] = []
    if "faithfulness" in checks:
        verdicts.append(
            _faithfulness(checks["faithfulness"]) | {"family": "faithfulness"}
        )
    if "robustness" in checks:
        verdicts.extend(
            v | {"family": "robustness"} for v in _robustness(checks["robustness"])
        )
    if "seeds" in checks:
        verdicts.append(_seeds(checks["seeds"]) | {"family": "robustness"})
    if "probes" in checks:
        verdicts.append(_probes(checks["probes"]) | {"family": "probes"})
    return {"kind": "explanations", "verdicts": verdicts, "checks": dict(checks)}
