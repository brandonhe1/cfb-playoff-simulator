"""Monte Carlo simulation of a playoff bracket.

The simulator only needs win probabilities for every possible matchup, so any model can
supply them. Teams are numbered by seed: team 0 is the 1 seed.
"""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

ROUNDS = ["first_round", "quarterfinal", "semifinal", "championship"]


@dataclass(frozen=True)
class Game:
    name: str
    round: str
    slots: tuple  # each is a team number, or the name of the game whose winner plays here
    home: bool  # the first team has home field


def load_bracket(config: dict) -> list[Game]:
    """Games in playing order."""

    def slot(value):
        return value - 1 if isinstance(value, int) else value.removeprefix("winner:")

    return [
        Game(name, round_name, tuple(slot(v) for v in game["teams"]), game["site"] == "home")
        for round_name in ROUNDS
        for name, game in config["bracket"][round_name].items()
    ]


def simulate(
    bracket: list[Game],
    neutral: np.ndarray,
    home: np.ndarray,
    runs: int,
    strength_share: float = 0.0,
    results: dict[str, int] | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Return the winner of every game in every run.

    neutral[a, b] and home[a, b] are the chances that a beats b at a neutral site and at
    a's home. Games in `results` are already decided.

    Each run first draws how far each team's true strength is from its rating, and keeps
    that for the whole run. A team that upsets a favorite is then more likely to be truly
    underrated, and does better in later rounds too. The day's luck shrinks to match, so
    the chance of winning any single game is exactly the model's probability.
    """
    if not 0 <= strength_share < 0.5:
        raise ValueError("strength_share must be at least 0 and below 0.5")
    results = results or {}
    rng = np.random.default_rng(seed)
    to_edge = np.vectorize(lambda p: NormalDist().inv_cdf(min(max(p, 1e-9), 1 - 1e-9)))
    edges = {False: to_edge(neutral), True: to_edge(home)}
    strength = rng.normal(0, np.sqrt(strength_share), (runs, len(neutral)))
    luck_sd = np.sqrt(1 - 2 * strength_share)
    run = np.arange(runs)

    winners: dict[str, np.ndarray] = {}
    for game in bracket:
        first, second = (
            np.full(runs, slot) if isinstance(slot, int) else winners[slot] for slot in game.slots
        )
        if game.name in results:
            winner = results[game.name]
            if not ((first == winner) | (second == winner)).all():
                raise ValueError(f"{game.name}: decided winner is not in the game")
            winners[game.name] = np.full(runs, winner)
            continue
        edge = edges[game.home][first, second] + strength[run, first] - strength[run, second]
        winners[game.name] = np.where(edge + rng.normal(0, luck_sd, runs) > 0, first, second)
    return winners


def round_odds(bracket: list[Game], winners: dict[str, np.ndarray], teams: int) -> dict:
    """Each team's chance of reaching each round after the first, and of winning the title."""
    odds = {}
    for position, round_name in enumerate(ROUNDS):
        won = np.zeros(teams)
        for game in bracket:
            if game.round == round_name:
                won += np.bincount(winners[game.name], minlength=teams)
                runs = len(winners[game.name])
        odds[round_name] = won / runs
        if position == 0:  # teams with a bye are already in the second round
            playing = {s for g in bracket if g.round == round_name for s in g.slots}
            for team in set(range(teams)) - playing:
                odds[round_name][team] = 1.0
    return {
        "reach_quarterfinal": odds["first_round"],
        "reach_semifinal": odds["quarterfinal"],
        "reach_final": odds["semifinal"],
        "win_title": odds["championship"],
    }
