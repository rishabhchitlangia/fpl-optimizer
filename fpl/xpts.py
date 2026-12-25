"""Component expected-points model.

The original projection multiplied one number -- a player's historical points
per 90 -- by a fixture multiplier. That compresses everything FPL scores into a
single rate and then moves the whole rate with the opponent, which gets several
things structurally wrong:

* A defender's clean-sheet points need him to play 60 minutes; his
  defensive-contribution points barely depend on the opponent; his attacking
  points depend on the opponent's defence. One rate times one multiplier
  treats all three alike.
* Goals conceded, saves, bonus and cards each have their own drivers and were
  not modelled at all, only absorbed into the rate.
* The fixture multiplier compared each club's expected goals with the
  *league* average, so a player at a strong club had his club's strength
  counted twice: once in the rate he earned playing for it, and again in
  every fixture.
* Minutes were one expected number with an ownership floor under it, so a
  heavily-owned player who had lost his place was still projected to start.

This model builds expected points per fixture from the scoring table itself
(RULES.md section 2)::

    appearance   2 x P(60+ min) + 1 x P(1-59 min)
    goals        goal points x xG/90 x attack factor x minutes/90
    assists      3 x xA/90 x attack factor x minutes/90
    clean sheet  CS points x P(60+ min) x P(club concedes none)
    conceded     -E[floor(goals against / 2)] while starting      GK, DEF
    saves        E[floor(saves / 3)] while starting               GK
    DefCon       2 x P(start) x P(CBIT or CBIRT reaches threshold) outfield
    bonus        bonus/90 x bonus factor x minutes/90
    cards        -(yellows + 3 x reds)/90 x minutes/90

Each piece has its own estimate:

* **Minutes** are a start probability, minutes if starting, and a chance of a
  substitute appearance, from the player's recent matches with recency
  weighting. Ownership plays no part. A match missed through a ban (read
  from the card counts) or a flagged absence (read from the news stamp)
  counts for a quarter of a benching. A player close to a booking ban carries
  the chance of serving it: each fixture is discounted by the probability
  that bookings earlier in the horizon have him suspended for it.
* **Rates** (xG, xA, bonus, saves, defensive actions, cards) are per-90
  figures from this season. Past seasons and a price-based prior for the
  position act as a prior whose weight is capped, so three old seasons
  cannot outvote the current one.
* **Team strength** comes from a log-linear model fitted on expected goals
  blended with actual goals, which over a dozen matches is far less noisy
  than goals alone. Attacking fixture factors are relative to the player's
  *own* club's average, so club strength is counted once.

Every tunable constant was chosen with :mod:`fpl.backtest`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np
from scipy import optimize, stats

from fpl import scoring

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Scoring rules (RULES.md section 2)
# --------------------------------------------------------------------------- #

GOAL_POINTS = {1: 10, 2: 6, 3: 5, 4: 4}
ASSIST_POINTS = 3
CLEAN_SHEET_POINTS = {1: 4, 2: 4, 3: 1, 4: 0}
#: Positions that lose a point per two goals conceded.
CONCEDES_POSITIONS = frozenset({1, 2})
#: CBIT (defenders) or CBIRT (midfielders and forwards) needed for DefCon.
DEFCON_THRESHOLD = {2: 10, 3: 12, 4: 12}
DEFCON_POINTS = 2
PENALTY_SAVE_POINTS = 5

# --------------------------------------------------------------------------- #
# Tunables -- each chosen against fpl.backtest; see module docstring
# --------------------------------------------------------------------------- #

#: Weight on expected goals, against actual goals, when fitting team strength.
#:
#: Scored on predicting the next gameweek's goals, nine walk-forward windows,
#: mean Poisson negative log-likelihood (lower is better):
#:
#:     every club assumed average             0.947
#:     goals-only Dixon-Coles (old model)     0.971   <- worse than average
#:     xG weight 0.0, this model              0.921
#:     xG weight 0.8, this model              0.915
#:
#: Goals alone over a dozen matches are mostly noise; the old model fitted
#: that noise and its fixture adjustments inherited it. Weights from 0.5 to
#: 1.0 are within 0.002 of each other.
TEAM_XG_WEIGHT = 0.8

#: Ridge penalty on team attack and defence parameters. 0.5 overfits (0.935);
#: 5 is best; 10 begins to flatten real differences.
TEAM_RIDGE = 5.0

#: Per-day decay on match weight in the team model, a half-life of about ten
#: weeks: how far recent form leads. Re-tested after GW15 on predicting each
#: side's goals (Poisson NLL, eleven walk-forward windows, lower is better):
#:
#:     half-life     next GW (220 sides)   next 3 GWs (600 sides)
#:     none          1.4905                1.4828
#:     20 weeks      1.4896                1.4818
#:     10 weeks      1.4894                1.4816
#:     5 weeks       1.4907                1.4827
#:     3.3 weeks     1.4929                1.4846
#:     1.4 weeks     1.5021                1.4936
#:
#: Leaning harder on the last few matches makes every forecast worse; a run of
#: results over a month is mostly noise.
TEAM_DECAY_PER_DAY = 0.01

#: Fraction of the modelled attacking fixture effect passed through. With a
#: team model that predicts goals better than chance, the full effect is
#: right: damping it to 0.5 cut the next-gameweek top-20 edge from +1.63 to
#: +1.51. The old model needed damping because its team model did not.
ATTACK_FIXTURE_STRENGTH = 1.0

#: Fraction of the modelled clean-sheet fixture effect passed through. 0.5
#: and 1.0 are indistinguishable in the backtest; 1.0 is the unadjusted model.
CLEAN_SHEET_FIXTURE_STRENGTH = 1.0

#: Per-match decay applied to a player's recent matches when estimating his
#: start probability, most recent first. Scored on predicting who starts the
#: next gameweek (log loss, lower is better, ~4,000 player-matches):
#:
#:     decay 0.5, prior 0.5         0.444
#:     decay 0.7, prior 1.0         0.450
#:     decay 0.5, prior 2.0         0.471
#:     decay 0.5, prior 0.5, plus ownership at 10%   0.452
#:
#: The last two or three matches carry almost all of the information, and
#: ownership adds nothing once they are known -- it makes predictions worse.
START_RECENCY_DECAY = 0.5

#: Prior weight, in matches, behind the start-probability estimate.
START_PRIOR_MATCHES = 0.5

#: Past-season weight per year of age when estimating rates. 0.25 and 0.75
#: score within noise of 0.5.
SEASON_DECAY = 0.5

#: Most 90s of evidence past seasons may contribute to any rate, however many
#: there are. Past seasons inform a prior; they do not outvote this one.
#: Removing them entirely (0) cost next-gameweek edge (+1.48 against +1.63);
#: 12 and 25 are equivalent.
PAST_CAP_90S = 12.0

#: How much a benching is forgiven when his club rested other regulars in the
#: same match. A non-start's weight in the start estimate is multiplied by
#: ``1 - ROTATION_FORGIVENESS * share``, where ``share`` is the fraction of the
#: club's other regulars who also did not start. 0 ignores rotation.
#:
#: Measured and left off. It is the obvious objection to reading a midweek
#: benching as a lost place, but this season does not support it: a regular
#: starter (started his previous four) who was benched once started the next
#: match 39-54% of the time after an ordinary match and 50% after a heavy
#: rotation round (16 cases). Next-gameweek start log loss was 0.4444 at 0,
#: 0.4435 at 1 -- noise -- and worse beyond. Revisit once the season has more
#: congested weeks to learn from.
ROTATION_FORGIVENESS = 0.0

#: Share of his club's matches a player must have started to count as a
#: regular when measuring rotation.
REGULAR_START_SHARE = 0.7

#: Bans for bookings: (yellow cards, last gameweek the ban applies in, matches
#: missed). Five by a club's 19th league match cost one match, ten by its 32nd
#: cost two, fifteen at any point cost three.
YELLOW_CARD_BANS = ((5, 19, 1), (10, 32, 2), (15, 38, 3))

#: Most matches a red card is read as keeping a player out. FPL records a
#: second booking and a straight red alike -- one red card, no yellow -- so the
#: ban's length cannot be told apart: a second yellow costs one match, most
#: straight reds three. Blanks after a red count as the ban until he next
#: plays, up to this many. Of this season's 24 red cards, 22 were followed by
#: at least one blank; after the other two the player played on.
RED_CARD_MAX_BAN = 3

#: How close to a news update a blank must fall to be read as the absence the
#: news announced. FPL stamps ``news_added`` when a flag is set or its text
#: changes, and leaves it alone when the flag is cleared. Of the players whose
#: flag has since cleared and who played the match before the stamp, 66
#: missed the match after it and 50 played: the absence follows the stamp.
FLAG_WINDOW_DAYS = 21

#: A news update part-way through an absence moves the stamp past its first
#: blanks. Blanks just before the stamp are read as part of the absence only
#: for a player who was a regular going into them -- at least
#: :data:`FLAG_REGULAR_STARTS` starts in his last :data:`FLAG_REGULAR_LOOKBACK`
#: appearances -- because for a squad player they are as likely to be
#: selection as injury.
FLAG_REGULAR_STARTS = 2
FLAG_REGULAR_LOOKBACK = 3

#: Most blanks a flag that has since cleared can excuse. Nothing says when it
#: cleared, so a long run of blanks after it may be a fit player not being
#: picked: Mosquera's September flag would otherwise excuse eleven straight
#: blanks and nearly treble his chance of starting (0.07 to 0.19). Of the
#: flagged regulars who have come back, 41 of 47 were out for three matches
#: or fewer. A flag still showing excuses every blank since it was raised.
FLAG_CLEARED_MAX_BLANKS = 3

#: Weight of a match missed through a ban or flag in the start estimate, as a
#: share of a benching's. It still ages the matches before it. A player back
#: from a ban does not simply resume his old rate, and the longer he was out
#: the less he does: this season 7 of 10 back from a one-match ban started
#: the next match, 3 of 7 back from three. Over cutoffs GW4-12, for players
#: back from a ban, counting the ban as a benching gave them a mean 0.32
#: chance of starting against 0.53 who did (log loss 0.81); ignoring it gave
#: 0.63 (0.80); a quarter gives 0.45 (0.73), with 0.1 the same and 0.4 worse.
ABSENCE_WEIGHT = 0.25

#: Prior weight, in 90s, for each rate. Noisier stats need more.
PRIOR_90S = {
    "xg": 6.0,
    "xa": 6.0,
    "goals": 6.0,
    "assists": 6.0,
    "bonus": 8.0,
    "saves": 4.0,
    "dc": 3.0,
    "yc": 15.0,
    "rc": 40.0,
    "ps": 40.0,
}

#: Minimum pooled 90s for a player to inform the price prior fits.
PRIOR_FIT_MIN_90S = 5.0

#: Share of a position's bonus that tracks the clean sheet rather than the
#: attack, for the bonus fixture factor.
BONUS_DEFENSIVE_SHARE = {1: 0.8, 2: 0.6, 3: 0.2, 4: 0.05}

#: Seasons from which FPL publishes expected goals and assists, and from which
#: it has recorded defensive contributions.
FIRST_XG_SEASON = 2022
FIRST_DEFCON_SEASON = 2024

MAX_GOALS = 12
MAX_SAVES = 30

#: Prior weight, in full matches, on the count model's DefCon hit chance when
#: blending it with the player's own observed hit rate. 0 ignores the observed
#: rate. Blending at 3 or 8 matches cost edge at both horizons: the per-90
#: rate already carries the information and the hit record adds only noise.
DEFCON_EMPIRICAL_PRIOR = 0.0

#: Weight on a player's actual FPL goals and assists, against his converted xG
#: and xA. Actual goals add nothing -- 0.2 cut next-gameweek edge from +1.61 to
#: +1.53, so finishing streaks do not persist. Actual assists help a little
#: (+1.61 to +1.67, and +1.06 to +1.12 over three gameweeks): FPL's assist
#: counting rewards habits, such as winning penalties, that xA does not see.
GOALS_ACTUAL_WEIGHT = 0.0
ASSISTS_ACTUAL_WEIGHT = 0.3

#: Per-gameweek survival of availability beyond the first gameweek of a
#: horizon: a player fit today may not be in four weeks. Improves the
#: three-gameweek calibration slope (0.74 to 0.76) at no cost to ranking.
FUTURE_AVAILABILITY = 0.97

#: Prior weight, in events, behind each position's conversion ratio. Keeps a
#: thin season from swinging a ratio that has been stable for four.
CONVERSION_PRIOR_EVENTS = 30.0


# --------------------------------------------------------------------------- #
# Small probability helpers
# --------------------------------------------------------------------------- #


def expected_floor_div(mean: float, divisor: int, cap: int) -> float:
    """``E[floor(X / divisor)]`` for ``X ~ Poisson(mean)``.

    Saves and goals conceded score in complete groups only (RULES.md 2.1), so
    the expectation of the grouped count is not the expected count divided.
    """
    if mean <= 0:
        return 0.0
    counts = np.arange(cap + 1)
    pmf = stats.poisson.pmf(counts, mean)
    return float(np.sum((counts // divisor) * pmf))


def prob_at_least(mean: float, threshold: int, dispersion: float) -> float:
    """``P(X >= threshold)`` for a negative binomial with the given mean.

    Defensive actions per match are over-dispersed relative to a Poisson --
    a centre-back has quiet games and siege games -- so the tail that DefCon
    depends on is modelled with a negative binomial of size ``dispersion``.
    """
    if mean <= 0:
        return 0.0
    if dispersion <= 0 or math.isinf(dispersion):
        return float(stats.poisson.sf(threshold - 1, mean))
    p = dispersion / (dispersion + mean)
    return float(stats.nbinom.sf(threshold - 1, dispersion, p))


# --------------------------------------------------------------------------- #
# Team model
# --------------------------------------------------------------------------- #


@dataclass
class TeamModel:
    """Log-linear expected-goals model for every club.

    ``attack[t]`` raises the goals club ``t`` scores; ``defence[t]`` raises the
    goals it concedes. Both are on the log scale around ``mu``.
    """

    mu: float
    home: float
    attack: dict[int, float]
    defence: dict[int, float]
    fixtures_used: int

    def goals(self, team: int, opponent: int, is_home: bool) -> tuple[float, float]:
        """Expected ``(goals for, goals against)`` for ``team`` in one fixture."""
        a_t, d_t = self.attack.get(team, 0.0), self.defence.get(team, 0.0)
        a_o, d_o = self.attack.get(opponent, 0.0), self.defence.get(opponent, 0.0)
        h_for = self.home if is_home else 0.0
        h_against = 0.0 if is_home else self.home
        return (math.exp(self.mu + h_for + a_t + d_o),
                math.exp(self.mu + h_against + a_o + d_t))

    def baseline_for(self, team: int) -> float:
        """Goals ``team`` scores against an average side, venue averaged."""
        return math.exp(self.mu + self.home / 2.0 + self.attack.get(team, 0.0))

    def baseline_against(self, team: int) -> float:
        """Goals ``team`` concedes against an average side, venue averaged."""
        return math.exp(self.mu + self.home / 2.0 + self.defence.get(team, 0.0))


def _kickoff(fixture: dict) -> datetime | None:
    value = fixture.get("kickoff_time")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _blank(match: dict) -> bool:
    return not (match.get("minutes") or 0)


def suspension_blanks(history: Sequence[dict]) -> set[int]:
    """Positions in ``history`` of the matches a player missed through a ban.

    A ban follows a red card, or a booking that takes a player to five, ten or
    fifteen within the limits of :data:`YELLOW_CARD_BANS`, and covers the
    league matches straight after it. FPL keeps no record of bans served, but
    the card counts are in every match row, so the blanks that follow such a
    match -- up to the ban's length, and only until he next plays -- are the
    ban. A red card overturned on appeal is followed by an appearance, and
    excuses nothing.

    ``history`` is one season of match rows in kick-off order, as FPL returns
    them.
    """
    out: set[int] = set()
    yellows = 0
    for i, match in enumerate(history):
        before = yellows
        yellows += int(match.get("yellow_cards") or 0)
        gameweek = int(match.get("round") or 0)
        length = 0
        for cards, last_gameweek, matches in YELLOW_CARD_BANS:
            if before < cards <= yellows and gameweek <= last_gameweek:
                length = max(length, matches)
        if match.get("red_cards"):
            length = max(length, RED_CARD_MAX_BAN)
        for j in range(i + 1, min(len(history), i + 1 + length)):
            if not _blank(history[j]):
                break
            out.add(j)
    return out


def ban_after_booking(yellows: int, gameweek: int) -> int:
    """Matches banned for a booking in ``gameweek`` that takes him to ``yellows``."""
    for cards, last_gameweek, matches in YELLOW_CARD_BANS:
        if yellows == cards and gameweek <= last_gameweek:
            return matches
    return 0


def advance_bookings(states: dict[tuple[int, int], float], p_booked: float,
                     gameweek: int) -> dict[tuple[int, int], float]:
    """Carry a player's chances of (yellow cards, ban matches left) past one fixture.

    A player serving a ban misses the fixture and ticks it off. A free one is
    booked with ``p_booked``; a booking that reaches a threshold bans him from
    the next fixture on. The booking chance comes from the cards rate, which
    walk-forward over GW4-15 (5,396 player-matches) predicted 7.7% bookings
    where 9.0% happened -- a little low overall, but 17.5% against 17.8% for
    the most card-prone eighth, who are the players near a ban.
    """
    out: dict[tuple[int, int], float] = {}
    for (yellows, left), p in states.items():
        if left:
            key = (yellows, left - 1)
            out[key] = out.get(key, 0.0) + p
            continue
        out[(yellows, 0)] = out.get((yellows, 0), 0.0) + p * (1.0 - p_booked)
        key = (yellows + 1, ban_after_booking(yellows + 1, gameweek))
        out[key] = out.get(key, 0.0) + p * p_booked
    return out


def flag_blanks(player: dict, history: Sequence[dict]) -> set[int]:
    """Positions in ``history`` of the matches a player missed while flagged.

    FPL does not publish past flags, but ``news_added`` dates the latest one:
    it is stamped when a flag is set or its text changes, and left alone when
    the flag is cleared. So the absence that news announced is the run of
    blank matches at that moment -- the blanks after it until he next plays,
    and, if he was a regular going in, the blanks just before it, which is
    where an update part-way through an absence leaves them. A flag he played
    through (a knock, a 75% doubt) is followed by an appearance and excuses
    nothing.

    The reading is the same whether the flag has cleared or not: start
    probability is conditional on being available, and availability comes
    separately from the current flag.
    """
    added = _kickoff({"kickoff_time": player.get("news_added")})
    if added is None or not history:
        return set()
    cleared = player.get("status", "a") == "a" and not (player.get("news") or "").strip()
    budget = FLAG_CLEARED_MAX_BLANKS if cleared else len(history)
    window = FLAG_WINDOW_DAYS * 86400.0
    times = [_kickoff(m) for m in history]
    first_after = next((i for i, t in enumerate(times) if t is not None and t >= added),
                       len(history))
    out: set[int] = set()

    if (first_after < len(history)
            and (times[first_after] - added).total_seconds() <= window):
        for j in range(first_after, min(len(history), first_after + budget)):
            if not _blank(history[j]):
                break
            out.add(j)

    budget -= len(out)
    last_before = first_after - 1
    if (budget > 0 and last_before >= 0 and times[last_before] is not None
            and (added - times[last_before]).total_seconds() <= window
            and _blank(history[last_before])):
        run_start = last_before
        while run_start > 0 and _blank(history[run_start - 1]):
            run_start -= 1
        earlier = [m for m in history[:run_start] if not _blank(m)][-FLAG_REGULAR_LOOKBACK:]
        if sum(1 for m in earlier if m.get("starts")) >= FLAG_REGULAR_STARTS:
            out.update(range(max(run_start, last_before + 1 - budget), last_before + 1))
    return out


def team_expected_goals(summaries: dict[int, dict],
                        fixtures: Sequence[dict]) -> dict[int, tuple[float, float]]:
    """Sum players' expected goals into ``{fixture_id: (home xG, away xG)}``.

    A player's row says which fixture and whether he was at home, so his
    expected goals land on the right side even if he has since changed club.
    Own goals are not in anybody's xG, which is correct.
    """
    by_fixture = {f["id"]: f for f in fixtures if f.get("id") is not None}
    totals: dict[int, list[float]] = {}
    for summary in summaries.values():
        for match in summary.get("history") or []:
            fixture_id = match.get("fixture")
            if fixture_id not in by_fixture:
                continue
            side = 0 if match.get("was_home") else 1
            totals.setdefault(fixture_id, [0.0, 0.0])[side] += float(
                match.get("expected_goals") or 0.0)
    return {fid: (v[0], v[1]) for fid, v in totals.items()}


def fit_team_model(fixtures: Sequence[dict], summaries: dict[int, dict],
                   team_ids: Sequence[int], xg_weight: float | None = None,
                   ridge: float | None = None,
                   decay_per_day: float | None = None) -> TeamModel | None:
    """Fit club attack and defence on expected goals blended with goals.

    The target for each side of each finished fixture is
    ``xg_weight * xG + (1 - xg_weight) * goals``, fitted by quasi-Poisson
    maximum likelihood with a ridge penalty and exponential time decay. The
    "now" for the decay is the latest finished kick-off, not the wall clock,
    so a rewound backtest weights matches exactly as it would have then.

    Returns:
        The fit, or ``None`` with fewer than two finished matches per club.
    """
    xg_weight = TEAM_XG_WEIGHT if xg_weight is None else xg_weight
    ridge = TEAM_RIDGE if ridge is None else ridge
    decay_per_day = TEAM_DECAY_PER_DAY if decay_per_day is None else decay_per_day

    xg = team_expected_goals(summaries, fixtures)
    rows: list[tuple[int, int, float, float, datetime | None]] = []
    for fixture in fixtures:
        if not (fixture.get("finished") or fixture.get("finished_provisional")):
            continue
        hs, as_ = fixture.get("team_h_score"), fixture.get("team_a_score")
        if hs is None or as_ is None:
            continue
        hx, ax = xg.get(fixture.get("id"), (float(hs), float(as_)))
        home_y = xg_weight * hx + (1.0 - xg_weight) * hs
        away_y = xg_weight * ax + (1.0 - xg_weight) * as_
        rows.append((fixture["team_h"], fixture["team_a"], home_y, away_y,
                     _kickoff(fixture)))

    teams = list(team_ids)
    if len(rows) < len(teams):
        return None

    index = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    times = [r[4] for r in rows if r[4] is not None]
    latest = max(times) if times else None

    obs_team, obs_opp, obs_home, obs_y, obs_w = [], [], [], [], []
    for home, away, hy, ay, when in rows:
        if home not in index or away not in index:
            continue
        age = (latest - when).total_seconds() / 86400.0 if (latest and when) else 0.0
        weight = math.exp(-decay_per_day * max(0.0, age))
        for team, opp, is_home, y in ((home, away, 1.0, hy), (away, home, 0.0, ay)):
            obs_team.append(index[team])
            obs_opp.append(index[opp])
            obs_home.append(is_home)
            obs_y.append(max(0.0, y))
            obs_w.append(weight)
    t_idx, o_idx = np.array(obs_team), np.array(obs_opp)
    home_flag, y, w = np.array(obs_home), np.array(obs_y), np.array(obs_w)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu, h = theta[0], theta[1]
        att, dfn = theta[2:2 + n], theta[2 + n:]
        eta = mu + h * home_flag + att[t_idx] + dfn[o_idx]
        lam = np.exp(eta)
        nll = float(np.sum(w * (lam - y * eta))) + ridge * float(att @ att + dfn @ dfn)
        resid = w * (lam - y)
        grad = np.empty_like(theta)
        grad[0] = resid.sum()
        grad[1] = (resid * home_flag).sum()
        grad[2:2 + n] = np.bincount(t_idx, resid, n) + 2 * ridge * att
        grad[2 + n:] = np.bincount(o_idx, resid, n) + 2 * ridge * dfn
        return nll, grad

    start = np.zeros(2 + 2 * n)
    start[0] = math.log(max(1e-3, float(np.average(y, weights=w))))
    result = optimize.minimize(objective, start, jac=True, method="L-BFGS-B")
    theta = result.x
    att = theta[2:2 + n] - theta[2:2 + n].mean()
    dfn = theta[2 + n:] - theta[2 + n:].mean()
    mu = theta[0] + theta[2:2 + n].mean() + theta[2 + n:].mean()
    return TeamModel(mu=float(mu), home=float(theta[1]),
                     attack={t: float(att[i]) for t, i in index.items()},
                     defence={t: float(dfn[i]) for t, i in index.items()},
                     fixtures_used=len(rows))


# --------------------------------------------------------------------------- #
# Player model
# --------------------------------------------------------------------------- #


@dataclass
class MinutesModel:
    """How a player's next appearance is likely to go, before injury news."""

    p_start: float
    p60_if_start: float
    mins_if_start: float
    p_sub: float
    mins_if_sub: float

    @property
    def expected_minutes(self) -> float:
        return (self.p_start * self.mins_if_start
                + (1.0 - self.p_start) * self.p_sub * self.mins_if_sub)


@dataclass
class PlayerRates:
    """Per-90 rates for one player, already shrunk."""

    xg: float
    xa: float
    goals: float
    assists: float
    bonus: float
    saves: float
    dc: float
    yc: float
    rc: float
    ps: float
    xg_reliance: float


_RATE_FIELDS = {
    "xg": "expected_goals", "xa": "expected_assists",
    "goals": "goals_scored", "assists": "assists", "bonus": "bonus",
    "saves": "saves", "dc": "defensive_contribution", "yc": "yellow_cards",
    "rc": "red_cards", "ps": "penalties_saved",
}


def _season_year(name: str | None) -> int | None:
    try:
        return int(str(name)[:4])
    except (TypeError, ValueError):
        return None


def _first_season(stat: str) -> int:
    if stat in ("xg", "xa", "goals", "assists"):
        return FIRST_XG_SEASON
    if stat == "dc":
        return FIRST_DEFCON_SEASON
    return 0


def player_evidence(summary: dict | None, current_year: int) -> dict[str, tuple[float, float, float, float]]:
    """Per stat: ``(current total, current 90s, decayed past total, decayed past 90s)``."""
    summary = summary or {}
    current = summary.get("history") or []
    cur_90 = sum(float(m.get("minutes") or 0) for m in current) / 90.0
    out: dict[str, tuple[float, float, float, float]] = {}
    for stat, field_name in _RATE_FIELDS.items():
        cur_total = sum(float(m.get(field_name) or 0) for m in current)
        past_total = past_90 = 0.0
        for season in summary.get("history_past") or []:
            year = _season_year(season.get("season_name"))
            if year is None or year < _first_season(stat) or year >= current_year:
                continue
            minutes = float(season.get("minutes") or 0)
            if minutes <= 0:
                continue
            weight = SEASON_DECAY ** max(1, current_year - year)
            past_total += weight * float(season.get(field_name) or 0)
            past_90 += weight * minutes / 90.0
        out[stat] = (cur_total, cur_90, past_total, past_90)
    return out


def blend_rate(cur_total: float, cur_90: float, past_total: float, past_90: float,
               prior: float, prior_90: float, past_cap: float | None = None) -> float:
    """Shrink this season's rate toward past seasons (capped) and a prior."""
    cap = PAST_CAP_90S if past_cap is None else past_cap
    past_eff = min(past_90, cap)
    past_rate = past_total / past_90 if past_90 > 0 else prior
    numerator = cur_total + past_rate * past_eff + prior * prior_90
    denominator = cur_90 + past_eff + prior_90
    return numerator / denominator if denominator > 0 else prior


class ComponentScorer(scoring.PlayerScorer):
    """Expected points built component by component from the scoring table."""

    name = "xpts"

    def __init__(self, bootstrap: dict, fixtures: Sequence[dict],
                 summaries: dict[int, dict]) -> None:
        self.bootstrap = bootstrap
        self.players = bootstrap["elements"]
        self.summaries = summaries or {}
        self.context = scoring.FixtureContext(fixtures)
        self.current_year = self._current_year(bootstrap)
        self.team_model = fit_team_model(
            fixtures, self.summaries, [t["id"] for t in bootstrap["teams"]])
        self._evidence = {p["id"]: player_evidence(self.summaries.get(p["id"]),
                                                   self.current_year)
                          for p in self.players}
        self._fit_priors()
        self._rotation = self._measure_rotation(fixtures)
        self.conversion = self._fit_conversion()
        self.clean_sheet_scale = self._fit_clean_sheet_scale(fixtures)
        self.defcon_scale = self._fit_defcon_scale()

    # -- set-up ------------------------------------------------------------- #

    @staticmethod
    def _current_year(bootstrap: dict) -> int:
        for event in bootstrap.get("events") or []:
            year = _season_year(event.get("deadline_time"))
            if year:
                return year
        return datetime.now().year

    def _fit_priors(self) -> None:
        """Position-level priors: price lines for xG/xA/bonus, means otherwise.

        Fitted on this season pooled with last season's per-90 figures, from
        players with enough minutes for their rate to mean something.
        """
        self._price_lines: dict[tuple[str, int], tuple[float, float]] = {}
        self._means: dict[tuple[str, int], float] = {}
        by_pos: dict[int, list[tuple[float, dict[str, tuple[float, float]]]]] = {}
        for player in self.players:
            ev = self._evidence[player["id"]]
            pooled = {}
            for stat, (ct, c90, pt, p90) in ev.items():
                pooled[stat] = (ct + pt, c90 + p90)
            by_pos.setdefault(player["element_type"], []).append(
                (player["now_cost"] / 10.0, pooled))

        for position, rows in by_pos.items():
            for stat in _RATE_FIELDS:
                xs, ys, ws = [], [], []
                for price, pooled in rows:
                    total, nineties = pooled[stat]
                    if nineties >= PRIOR_FIT_MIN_90S:
                        xs.append(price)
                        ys.append(total / nineties)
                        ws.append(nineties)
                if not ws:
                    self._means[(stat, position)] = 0.0
                    continue
                mean = float(np.average(ys, weights=ws))
                self._means[(stat, position)] = mean
                if stat in ("xg", "xa", "bonus") and len(xs) >= 8:
                    x, yv, wv = np.array(xs), np.array(ys), np.array(ws)
                    xm = np.average(x, weights=wv)
                    var = np.average((x - xm) ** 2, weights=wv)
                    slope = (np.average((x - xm) * (yv - mean), weights=wv) / var
                             if var > 0 else 0.0)
                    self._price_lines[(stat, position)] = (mean - slope * xm, slope)

        self._minutes_priors = self._fit_minutes_priors()
        self._dc_dispersion = self._fit_dc_dispersion()

    def _measure_rotation(self, fixtures: Sequence[dict]) -> dict[tuple[int, int], tuple[set, set]]:
        """For each club in each match: its regulars there, and who of them started.

        A regular is a player who started at least :data:`REGULAR_START_SHARE`
        of the matches he was registered for. Read per match, the share of a
        club's regulars left out says whether a benching was a decision about
        the player or about the fixture -- a midweek round where the club
        rested half its side tells you little about any one of them.
        """
        by_id = {f["id"]: f for f in fixtures if f.get("id") is not None}
        regular: set[int] = set()
        rows_by_match: dict[tuple[int, int], dict[int, bool]] = {}
        for player in self.players:
            history = (self.summaries.get(player["id"]) or {}).get("history") or []
            if len(history) >= 4:
                share = sum(1 for m in history if m.get("starts")) / len(history)
                if share >= REGULAR_START_SHARE:
                    regular.add(player["id"])
            for m in history:
                fixture = by_id.get(m.get("fixture"))
                if fixture is None:
                    continue
                team = fixture["team_h"] if m.get("was_home") else fixture["team_a"]
                rows_by_match.setdefault((m["fixture"], team), {})[player["id"]] = bool(m.get("starts"))
        out = {}
        self._teams_in_fixture: dict[int, list[int]] = {}
        self._rows_index: dict[tuple[int, int], set[int]] = {}
        for key, rows in rows_by_match.items():
            regs = {pid for pid in rows if pid in regular}
            out[key] = (regs, {pid for pid in regs if rows[pid]})
            self._teams_in_fixture.setdefault(key[0], []).append(key[1])
            self._rows_index[key] = set(rows)
        return out

    def _rotation_share(self, player_id: int, match: dict) -> float:
        """Share of the club's *other* regulars who did not start this match."""
        fixture_id = match.get("fixture")
        for team_side in self._teams_in_fixture.get(fixture_id, ()):
            regs, started = self._rotation[(fixture_id, team_side)]
            if player_id not in self._rows_index.get((fixture_id, team_side), ()):
                continue
            others = regs - {player_id}
            if not others:
                return 0.0
            return len(others - started) / len(others)
        return 0.0

    def _fit_conversion(self) -> dict[tuple[str, int], float]:
        """FPL goals per xG and FPL assists per xA, by position.

        FPL's own counting differs from the expected-stats feed, and stably:
        across four seasons defenders scored about 80% of their xG, while FPL
        credited forwards with roughly 2.4 times their xA in assists, because
        it awards assists for flick-ons, rebounds and penalties won that carry
        no xA. Scaling each player's xG and xA by his position's ratio turns
        them into expected FPL goals and assists. Pooled from every season
        with expected stats, up to the cutoff, and shrunk toward 1.0.
        """
        sums: dict[tuple[str, int], list[float]] = {}
        for player in self.players:
            summary = self.summaries.get(player["id"]) or {}
            pos = player["element_type"]
            rows = list(summary.get("history") or [])
            rows += [r for r in summary.get("history_past") or []
                     if (_season_year(r.get("season_name")) or 0) >= FIRST_XG_SEASON
                     and (_season_year(r.get("season_name")) or 0) < self.current_year]
            for row in rows:
                for stat, actual, expected in (("goals", "goals_scored", "expected_goals"),
                                               ("assists", "assists", "expected_assists")):
                    bucket = sums.setdefault((stat, pos), [0.0, 0.0])
                    bucket[0] += float(row.get(actual) or 0)
                    bucket[1] += float(row.get(expected) or 0)
        k = CONVERSION_PRIOR_EVENTS
        return {key: (actual + k) / (expected + k) for key, (actual, expected) in sums.items()}

    def _fit_clean_sheet_scale(self, fixtures: Sequence[dict]) -> float:
        """Scale on goals-against that makes clean-sheet rates match reality.

        A Poisson count gives too few goalless outcomes: real matches have more
        0-0s and more lopsided scores than a Poisson of the same mean. Rather
        than model the full shape, the clean-sheet probability alone is read
        as ``exp(-scale * lambda)``, with ``scale`` solved so that over every
        finished match the model's average clean-sheet chance equals the share
        of sides that kept one. Goals-conceded points keep the plain mean,
        which is already calibrated.
        """
        if self.team_model is None:
            return 1.0
        lams, kept = [], []
        for f in fixtures:
            if not (f.get("finished") or f.get("finished_provisional")):
                continue
            hs, as_ = f.get("team_h_score"), f.get("team_a_score")
            if hs is None or as_ is None:
                continue
            _, home_against = self.team_model.goals(f["team_h"], f["team_a"], True)
            _, away_against = self.team_model.goals(f["team_a"], f["team_h"], False)
            lams += [home_against, away_against]
            kept += [1.0 if as_ == 0 else 0.0, 1.0 if hs == 0 else 0.0]
        if len(lams) < 20:
            return 1.0
        target = float(np.mean(kept))
        lam = np.array(lams)
        low, high = 0.3, 2.0
        for _ in range(60):
            mid = (low + high) / 2.0
            if float(np.mean(np.exp(-mid * lam))) > target:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0

    def _fit_defcon_scale(self) -> dict[int, float]:
        """Per-position correction so modelled DefCon hits match observed ones.

        Over every full appearance before the cutoff, the hit chance implied by
        each player's own rate is compared with whether he actually reached
        the threshold. The ratio corrects the shape of the count model, whose
        tail is what the threshold reads.
        """
        scales = {}
        for pos, threshold in DEFCON_THRESHOLD.items():
            predicted = observed = 0.0
            dispersion = self._dc_dispersion.get(pos, 8.0)
            for player in self.players:
                if player["element_type"] != pos:
                    continue
                history = (self.summaries.get(player["id"]) or {}).get("history") or []
                full = [m for m in history if (m.get("minutes") or 0) >= 60]
                if not full:
                    continue
                rate = self.rates(player).dc
                for m in full:
                    predicted += prob_at_least(rate * float(m["minutes"]) / 90.0,
                                               threshold, dispersion)
                    observed += 1.0 if (m.get("defensive_contribution") or 0) >= threshold else 0.0
            scales[pos] = (observed + 5.0) / (predicted + 5.0) if predicted > 0 else 1.0
        return scales

    def _prior_rate(self, stat: str, player: dict) -> float:
        position = player["element_type"]
        if stat in ("goals", "assists"):
            source = "xg" if stat == "goals" else "xa"
            ratio = getattr(self, "conversion", {}).get((stat, position), 1.0)
            return ratio * self._prior_rate(source, player)
        line = self._price_lines.get((stat, position))
        if line:
            value = line[0] + line[1] * player["now_cost"] / 10.0
            return max(0.25 * self._means.get((stat, position), 0.0), value)
        return self._means.get((stat, position), 0.0)

    def _fit_minutes_priors(self) -> dict:
        """League-wide minutes behaviour per position, and a start-rate price line."""
        per_pos: dict[int, dict[str, list[float]]] = {}
        price_points: dict[int, list[tuple[float, float, float]]] = {}
        for player in self.players:
            history = (self.summaries.get(player["id"]) or {}).get("history") or []
            if not history:
                continue
            pos = player["element_type"]
            bucket = per_pos.setdefault(pos, {"start_mins": [], "start_60": [],
                                              "sub_app": [], "sub_mins": []})
            starts = 0
            for m in history:
                mins = float(m.get("minutes") or 0)
                if m.get("starts"):
                    starts += 1
                    bucket["start_mins"].append(mins)
                    bucket["start_60"].append(1.0 if mins >= 60 else 0.0)
                else:
                    bucket["sub_app"].append(1.0 if mins > 0 else 0.0)
                    if mins > 0:
                        bucket["sub_mins"].append(mins)
            price_points.setdefault(pos, []).append(
                (player["now_cost"] / 10.0, starts / len(history), float(len(history))))

        priors = {}
        for pos, b in per_pos.items():
            def mean(values, default):
                return float(np.mean(values)) if values else default
            line = (0.3, 0.0)
            pts = price_points.get(pos, [])
            if len(pts) >= 8:
                x = np.array([p[0] for p in pts]); yv = np.array([p[1] for p in pts])
                wv = np.array([p[2] for p in pts])
                xm = np.average(x, weights=wv); ym = np.average(yv, weights=wv)
                var = np.average((x - xm) ** 2, weights=wv)
                slope = np.average((x - xm) * (yv - ym), weights=wv) / var if var > 0 else 0.0
                line = (float(ym - slope * xm), float(slope))
            priors[pos] = {
                "p60": mean(b["start_60"], 0.85),
                "mins_start": mean(b["start_mins"], 82.0),
                "p_sub": 0.0 if pos == 1 else mean(b["sub_app"], 0.25),
                "mins_sub": mean(b["sub_mins"], 18.0),
                "start_line": line,
            }
        return priors

    def _fit_dc_dispersion(self) -> dict[int, float]:
        """Negative-binomial size for defensive actions per full match, by position.

        Method of moments within players: the variance of a player's per-match
        count around his own mean, pooled across players with enough full
        matches. Over-dispersion shows up as a finite size; a Poisson-like
        position gets a very large one.
        """
        out = {}
        for pos in (2, 3, 4):
            ratios = []
            for player in self.players:
                if player["element_type"] != pos:
                    continue
                counts = [float(m.get("defensive_contribution") or 0)
                          for m in (self.summaries.get(player["id"]) or {}).get("history") or []
                          if (m.get("minutes") or 0) >= 80]
                if len(counts) >= 5:
                    mu, var = float(np.mean(counts)), float(np.var(counts, ddof=1))
                    if mu > 0:
                        ratios.append((mu, var))
            if not ratios:
                out[pos] = 8.0
                continue
            mu_bar = float(np.mean([r[0] for r in ratios]))
            excess = float(np.mean([r[1] - r[0] for r in ratios]))
            mu2 = float(np.mean([r[0] ** 2 for r in ratios]))
            out[pos] = mu2 / excess if excess > 0 else 1e6
        return out

    # -- per-player estimates ----------------------------------------------- #

    def minutes_model(self, player: dict) -> MinutesModel:
        """Start probability and minutes from recent matches, recency-weighted."""
        pos = player["element_type"]
        priors = self._minutes_priors.get(pos) or {
            "p60": 0.85, "mins_start": 82.0, "p_sub": 0.25, "mins_sub": 18.0,
            "start_line": (0.3, 0.0)}
        history = (self.summaries.get(player["id"]) or {}).get("history") or []

        line = priors["start_line"]
        price_prior = min(0.95, max(0.02, line[0] + line[1] * player["now_cost"] / 10.0))
        past = (self.summaries.get(player["id"]) or {}).get("history_past") or []
        past_starts = past_games = 0.0
        for season in past:
            year = _season_year(season.get("season_name"))
            if year is None or year >= self.current_year:
                continue
            weight = SEASON_DECAY ** max(1, self.current_year - year)
            past_starts += weight * float(season.get("starts") or 0)
            past_games += weight * 38.0
        prior_start = price_prior
        if past_games > 0:
            prior_start = 0.5 * price_prior + 0.5 * min(0.95, past_starts / past_games)

        absent = self.absences(player, history)
        selection = [m for i, m in enumerate(history) if i not in absent]
        weight_sum = start_sum = 0.0
        for age, i in enumerate(reversed(range(len(history)))):
            match = history[i]
            weight = START_RECENCY_DECAY ** age
            if i in absent:
                weight *= ABSENCE_WEIGHT
            elif ROTATION_FORGIVENESS and not match.get("starts"):
                share = self._rotation_share(player["id"], match)
                weight *= max(0.0, 1.0 - ROTATION_FORGIVENESS * share)
            weight_sum += weight
            start_sum += weight * (1.0 if match.get("starts") else 0.0)
        p_start = ((start_sum + START_PRIOR_MATCHES * prior_start)
                   / (weight_sum + START_PRIOR_MATCHES))

        starts = [float(m.get("minutes") or 0) for m in history if m.get("starts")]
        k = 3.0
        mins_if_start = (sum(starts) + k * priors["mins_start"]) / (len(starts) + k)
        p60 = (sum(1 for s in starts if s >= 60) + k * priors["p60"]) / (len(starts) + k)
        benched = [float(m.get("minutes") or 0) for m in selection if not m.get("starts")]
        p_sub = ((sum(1 for s in benched if s > 0) + k * priors["p_sub"])
                 / (len(benched) + k))
        sub_mins = [s for s in benched if s > 0]
        mins_if_sub = (sum(sub_mins) + k * priors["mins_sub"]) / (len(sub_mins) + k)
        if pos == 1:
            p_sub = 0.0
        return MinutesModel(p_start=p_start, p60_if_start=min(1.0, p60),
                            mins_if_start=min(90.0, mins_if_start),
                            p_sub=p_sub, mins_if_sub=mins_if_sub)

    @staticmethod
    def absences(player: dict, history: list[dict]) -> set[int]:
        """Positions in ``history`` of matches missed through a ban or a flag.

        Such a match is not a manager's decision, and counting it as one
        projects a regular coming back as a squad player -- Bogle, suspended
        for his fifth booking, was given a 53% chance of starting on his
        return. Bans are read from the card counts (:func:`suspension_blanks`)
        and flagged absences from the news stamp (:func:`flag_blanks`).
        """
        return suspension_blanks(history) | flag_blanks(player, history)

    def rates(self, player: dict) -> PlayerRates:
        ev = self._evidence[player["id"]]
        values = {}
        for stat in _RATE_FIELDS:
            ct, c90, pt, p90 = ev[stat]
            values[stat] = max(0.0, blend_rate(ct, c90, pt, p90,
                                               self._prior_rate(stat, player),
                                               PRIOR_90S[stat]))
        conversion = getattr(self, "conversion", {})
        pos = player["element_type"]
        values["xg"] *= conversion.get(("goals", pos), 1.0)
        values["xa"] *= conversion.get(("assists", pos), 1.0)
        values["xg"] = ((1 - GOALS_ACTUAL_WEIGHT) * values["xg"]
                        + GOALS_ACTUAL_WEIGHT * values["goals"])
        values["xa"] = ((1 - ASSISTS_ACTUAL_WEIGHT) * values["xa"]
                        + ASSISTS_ACTUAL_WEIGHT * values["assists"])
        ct, c90, pt, p90 = ev["xg"]
        reliance = PRIOR_90S["xg"] / (c90 + min(p90, PAST_CAP_90S) + PRIOR_90S["xg"])
        return PlayerRates(xg_reliance=reliance, **values)

    # -- projection ------------------------------------------------------- #

    def _fixture_factors(self, team: int, fixture: scoring.TeamFixture) -> dict:
        tm = self.team_model
        if tm is None:
            beta = (scoring.NEUTRAL_FDR - fixture.difficulty) / 2.0
            return {"att": 1.0 + 0.2 * beta, "lam_against": 1.25 * (1.0 - 0.2 * beta),
                    "cs": math.exp(-1.25 * (1.0 - 0.2 * beta)), "cs_base": math.exp(-1.25),
                    "saves": 1.0}
        g_for, g_against = tm.goals(team, fixture.opponent_id, fixture.is_home)
        att = g_for / tm.baseline_for(team)
        att = 1.0 + ATTACK_FIXTURE_STRENGTH * (att - 1.0)
        base_against = tm.baseline_against(team)
        lam_against = base_against + CLEAN_SHEET_FIXTURE_STRENGTH * (g_against - base_against)
        scale = getattr(self, "clean_sheet_scale", 1.0)
        return {"att": att, "lam_against": lam_against,
                "cs": math.exp(-scale * lam_against),
                "cs_base": math.exp(-scale * base_against),
                "saves": lam_against / base_against}

    def project(self, gameweeks: Sequence[int]) -> dict[int, scoring.Projection]:
        projections: dict[int, scoring.Projection] = {}
        for player in self.players:
            projections[player["id"]] = self._project_player(player, gameweeks)
        return projections

    def project_player_components(self, player: dict, gameweeks: Sequence[int]) -> dict[str, float]:
        """Expected points by scoring component over ``gameweeks``."""
        return self._project_player(player, gameweeks).components

    def _project_player(self, player: dict, gameweeks: Sequence[int]) -> scoring.Projection:
        pos = player["element_type"]
        mm = self.minutes_model(player)
        r = self.rates(player)
        premium = scoring.set_piece_premium(player) * r.xg_reliance

        dc_hit = 0.0
        if pos in DEFCON_THRESHOLD:
            dc_hit = prob_at_least(r.dc * mm.mins_if_start / 90.0, DEFCON_THRESHOLD[pos],
                                   self._dc_dispersion.get(pos, 8.0))
            dc_hit = min(0.97, dc_hit * self.defcon_scale.get(pos, 1.0))
            if DEFCON_EMPIRICAL_PRIOR > 0:
                full = [m for m in (self.summaries.get(player["id"]) or {}).get("history") or []
                        if (m.get("minutes") or 0) >= 60]
                hits = sum(1 for m in full
                           if (m.get("defensive_contribution") or 0) >= DEFCON_THRESHOLD[pos])
                dc_hit = ((hits + DEFCON_EMPIRICAL_PRIOR * dc_hit)
                          / (len(full) + DEFCON_EMPIRICAL_PRIOR))

        comps = {k: 0.0 for k in ("appearance", "goals", "assists", "clean_sheets",
                                  "conceded", "saves", "defcon", "bonus", "cards",
                                  "set_pieces")}
        per_gw: dict[int, float] = {}
        counts: dict[int, int] = {}
        first_avail = None
        no_clean_sheet = 1.0
        saw_fixture = False
        xgi = 0.0
        total_minutes = 0.0

        history = (self.summaries.get(player["id"]) or {}).get("history") or []
        bookings = {(sum(int(m.get("yellow_cards") or 0) for m in history), 0): 1.0}

        first_gw = min(gameweeks) if gameweeks else 0
        for gw in gameweeks:
            survival = FUTURE_AVAILABILITY ** max(0, gw - first_gw)
            fixtures = self.context.fixtures_for(player["team"], gw)
            counts[gw] = len(fixtures)
            gw_points = 0.0
            for fixture in fixtures:
                saw_fixture = True
                avail = scoring.availability(player, fixture.kickoff)
                if first_avail is None:
                    first_avail = avail
                avail *= survival
                # A ban from bookings earlier in the horizon; the first fixture
                # never has one here, since FPL already flags a ban it knows of.
                banned = sum(p for (_, left), p in bookings.items() if left)
                bookings = advance_bookings(
                    bookings, 1.0 - math.exp(-r.yc * avail * mm.expected_minutes / 90.0), gw)
                avail *= 1.0 - banned
                f = self._fixture_factors(player["team"], fixture)
                p_start = avail * mm.p_start
                p60 = p_start * mm.p60_if_start
                p_short = avail * (mm.p_start * (1 - mm.p60_if_start)
                                   + (1 - mm.p_start) * mm.p_sub)
                minutes = avail * mm.expected_minutes
                total_minutes += minutes
                share = minutes / 90.0

                pts = {
                    "appearance": 2.0 * p60 + 1.0 * p_short,
                    "goals": GOAL_POINTS[pos] * r.xg * f["att"] * share,
                    "assists": ASSIST_POINTS * r.xa * f["att"] * share,
                    "clean_sheets": CLEAN_SHEET_POINTS[pos] * p60 * f["cs"],
                    "conceded": 0.0,
                    "saves": 0.0,
                    "defcon": DEFCON_POINTS * p_start * dc_hit,
                    "set_pieces": premium * share,
                }
                if pos in CONCEDES_POSITIONS:
                    lam = f["lam_against"] * mm.mins_if_start / 90.0
                    pts["conceded"] = -p_start * expected_floor_div(lam, 2, MAX_GOALS)
                if pos == 1:
                    mean_saves = r.saves * f["saves"] * mm.mins_if_start / 90.0
                    pts["saves"] = (p_start * expected_floor_div(mean_saves, 3, MAX_SAVES)
                                    + PENALTY_SAVE_POINTS * r.ps * share)
                d_share = BONUS_DEFENSIVE_SHARE.get(pos, 0.3)
                cs_ratio = f["cs"] / f["cs_base"] if f["cs_base"] > 0 else 1.0
                pts["bonus"] = r.bonus * (d_share * cs_ratio + (1 - d_share) * f["att"]) * share
                pts["cards"] = -(r.yc + 3.0 * r.rc) * share

                for k, v in pts.items():
                    comps[k] += v
                gw_points += sum(pts.values())
                xgi += (r.xg + r.xa) * f["att"] * share
                no_clean_sheet *= 1.0 - f["cs"]
            per_gw[gw] = gw_points

        total = sum(per_gw.values())
        avail = first_avail if first_avail is not None else scoring.availability(player)
        return scoring.Projection(
            player_id=player["id"],
            expected_points=total,
            per_gameweek=per_gw,
            fixtures_per_gameweek=counts,
            points_per_90=(total / (total_minutes / 90.0)) if total_minutes > 0 else 0.0,
            expected_minutes=mm.expected_minutes,
            availability=avail,
            model=self.name,
            clean_sheet_probability=(1.0 - no_clean_sheet) if saw_fixture else None,
            expected_goal_involvement=xgi,
            components=comps,
        )
