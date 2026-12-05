"""Predicted-points models.

Every model implements :class:`PlayerScorer` and returns a
:class:`Projection` per player over a horizon of gameweeks, so models are
interchangeable — see :func:`build_scorer` for automatic selection and the
``--model`` CLI flag for manual override.

Three models ship here:

``EPNextScorer``
    The simple baseline: FPL's own ``ep_next`` with a fixture-difficulty
    adjustment. Cheap and honest once the season is underway.

``BayesianRateScorer``
    The real projection model. Builds a recency-weighted, shrunk
    points-per-90 rate from each player's multi-season history, multiplies by
    projected minutes and a fixture multiplier, and sums over every fixture a
    player's club has in the gameweek (which handles doubles and blanks for
    free). This is what runs pre-season, where ``ep_next`` is useless.

``BlendedScorer``
    Weighted combination of the two, with the weight on current-season
    evidence growing as gameweeks are played.

Why not just use ``ep_next``
----------------------------
Pre-season ``ep_next`` saturates at 4.0 — Haaland (£15.5m) and Gabriel (£8.0m)
share the cap, so it cannot rank the top of the market at all. See RULES.md §8.

Modelling caveats (stated plainly, since they bound how much to trust output)
----------------------------------------------------------------------------
* Points-per-90 is treated as linear in minutes. Appearance points are not
  (1 pt under 60 minutes, 2 at 60+), so cameo-heavy players are slightly
  overrated. Small effect relative to the rest of the error.
* Seasons before 2025/26 predate defensive contribution points, so they
  understate defenders and defensive midfielders. Recency weighting
  (:data:`SEASON_DECAY`) is the mitigation — the most recent season carries
  roughly twice the weight of the one before it.
* Bonus points are inherited implicitly through historical totals rather than
  modelled from BPS. See RULES.md §2.3 for why.
* Fixture difficulty uses FPL's own per-fixture FDR. The finer-grained
  ``strength_attack_*`` / ``strength_defence_*`` team fields are all zero
  pre-season, so they are used only when populated.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime
from dataclasses import dataclass, field
from typing import Sequence

from fpl import dixon_coles, news as news_module

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Model constants. Exposed as module-level names so they are easy to tune.
# --------------------------------------------------------------------------- #

#: Geometric decay applied per season going backwards when averaging historical
#: rates. 0.5 means the most recent season counts double the one before it.
SEASON_DECAY = 0.5

#: Shrinkage strength for points-per-90, in units of "pseudo-90s". A player with
#: this many 90s of history gets a rate half-way between their own and the
#: price-implied prior. Guards against small-sample heroes.
RATE_SHRINKAGE_90S = 8.0

#: Same idea for projected minutes.
MINUTES_SHRINKAGE_GAMES = 6.0

#: Fixture sensitivity by position. Clean sheets are binary and swingy, so
#: defensive assets swing harder on fixture quality than attackers do. Used by
#: the fixture-difficulty baseline; the Dixon-Coles path uses
#: :data:`POSITION_DEFENSIVE_SHARE` instead.
FIXTURE_BETA = {1: 0.25, 2: 0.25, 3: 0.18, 4: 0.18}

#: How much of each position's fixture sensitivity is defensive rather than
#: attacking, used to combine clean-sheet and expected-goals multipliers.
#:
#: Goalkeepers are below 1.0 on purpose: a hard fixture costs them clean-sheet
#: points but hands them save points, and the two partly cancel. Forwards are at
#: 0.0 — they earn nothing from a clean sheet (RULES.md §2.1).
POSITION_DEFENSIVE_SHARE = {1: 0.70, 2: 0.60, 3: 0.15, 4: 0.0}

#: How much of the modelled fixture effect is passed through to a projection.
#: At 1.0 the model swung a player's expected points by roughly +/-40% between
#: his easiest and hardest fixtures. Measured against outcomes that was about
#: twice too much: halving it raised next-gameweek rank correlation (0.287 to
#: 0.304), moved the calibration slope from 0.58 toward 1 (0.73) and cut the
#: over-prediction of the top tenth of players from 1.76 to 1.06 points a
#: gameweek, with no loss of top-20 edge. Removing the effect entirely (0.0)
#: cost edge, so fixtures do matter -- about half as much as first assumed.
FIXTURE_STRENGTH = 0.5

#: Points for a goal by position and for an assist (RULES.md section 2), used
#: to convert expected goals and assists into expected points.
GOAL_POINTS = {1: 10, 2: 6, 3: 5, 4: 4}
ASSIST_POINTS = 3

#: Weight on expected goals and assists, against the goals and assists that
#: actually went in, when computing this season's scoring rate. Week to week
#: a nailed player's points barely correlate with his previous week's (rank
#: correlation 0.07): the goals themselves are mostly noise, the chances are
#: not. 1.0 replaces actual with expected entirely, which beat 0.5 in the
#: backtest on ranking and calibration at both horizons tested.
UNDERLYING_WEIGHT = 1.0

#: Shrinkage of each player's per-90 output toward the mean for his position,
#: applied last. The uncalibrated model is over-dispersed: the players it
#: rated highest scored well below their projection and the ones it rated
#: lowest scored above theirs, so a projected 10-point gap between two players
#: was really worth about 6. That matters most exactly where the numbers are
#: used -- weighing a transfer against a 4-point hit. 1.0 disables it.
#:
#: Measured with :mod:`fpl.backtest` (``Result.slope``, where 1.0 is honest):
#:
#:     shrink   next-GW slope   top-tenth excess   3-GW slope
#:      1.0         0.77            +1.09             0.64
#:      0.7         0.91            +0.42             0.76
#:      0.6         0.96            +0.24             0.80
#:
#: 0.7 takes most of the correction with no measurable loss of ranking or
#: edge at either horizon; 0.6 calibrates the next gameweek almost exactly but
#: starts to cost edge over three. Projections several gameweeks out stay
#: over-dispersed whatever is chosen here, because that error comes from
#: minutes -- injuries and dropped players -- which shrinking a scoring rate
#: cannot repair. Multi-gameweek gains should still be read as optimistic by
#: about a quarter.
CALIBRATION_SHRINK = 0.7

#: Expected minutes above which a player counts as a regular when computing
#: the position mean that :data:`CALIBRATION_SHRINK` pulls toward.
CALIBRATION_REGULAR_MINUTES = 45.0

#: Neutral fixture difficulty. FDR runs 1 (easiest) to 5 (hardest).
NEUTRAL_FDR = 3.0

#: Gameweeks of current-season evidence needed for it to carry half the weight
#: in :class:`BlendedScorer`.
BLEND_HALF_LIFE_GWS = 6.0

#: How much of a player's shortfall in involvement :class:`EPNextScorer` passes
#: on as a discount. ``ep_next`` is FPL's own expected points and already
#: carries *some* allowance for rotation, so discounting by the full observed
#: shortfall would charge a player twice for the same risk. Less than 1.0
#: leaves that partial allowance intact while still refusing to treat a
#: 30-minute-a-game substitute as a nailed starter.
EP_INVOLVEMENT_DISCOUNT = 0.75

#: Gameweeks of the current season after which observed involvement is trusted
#: in full. Below this it is scaled down -- two substitute appearances in two
#: gameweeks is not yet proof of a bench role.
EP_INVOLVEMENT_FULL_WEIGHT = 5.0

#: Minutes last season required before a player informs the price->rate prior.
PRIOR_FIT_MIN_MINUTES = 900

#: ``status`` codes that mean a player cannot play at all.
UNAVAILABLE_STATUSES = {"i", "s", "u", "n"}

# --- Set-piece premiums, in points per 90 --------------------------------- #
# Derivation: the Premier League awards roughly 100 penalties across 380
# matches, i.e. ~0.13 per team per match, converted at ~78%. A nailed taker
# therefore scores ~0.10 penalty goals per match. Multiplying by the value of a
# goal for that position (plus a little for the bonus points a goal tends to
# drag along, less a little for the -2 on a miss) gives the figures below.
PENALTY_TAKER_PREMIUM = {1: 0.0, 2: 0.70, 3: 0.60, 4: 0.50}

#: Second-choice takers only convert when the first choice is off the pitch.
SECONDARY_PENALTY_FRACTION = 0.25

#: Premium for the designated corner/free-kick taker, from the extra assists
#: set-piece delivery produces (~0.07 assists per match x 3 points).
SET_PIECE_CREATOR_PREMIUM = 0.20

#: Ownership percentage at which the crowd is treated as confident a player
#: starts. Used only as a *floor* on the start-rate prior — see
#: ``BayesianRateScorer._expected_minutes`` for why the asymmetry matters.
OWNERSHIP_NAILED_PIVOT = 30.0

#: Price above a position's cheapest player, in millions, at which ownership is
#: fully trusted as a starting signal. Below this the signal is faded out: a
#: heavily-owned minimum-price player is bench fodder that many managers hold
#: precisely so it never plays, which is the opposite of what ownership means
#: for a premium asset.
OWNERSHIP_PRICE_CONFIDENCE_SPAN = 1.5

#: Highest start rate ownership alone will imply.
OWNERSHIP_START_CEILING = 0.92

#: Current-season matches after which ownership no longer floors minutes.
#: Ownership lags role changes: a heavily-owned player who has just lost his
#: place is still heavily owned, and the floor kept projecting him to start.
#: Once a player's own recent matches are known they are the better evidence;
#: in the backtest, blending ownership into a start prediction built from them
#: made it worse.
OWNERSHIP_FLOOR_MAX_GAMES = 3

#: Sensitivity of the no-history prior to club strength, per point of the
#: game's 1-5 ``strength_overall`` scale.
TEAM_STRENGTH_BETA = 0.08

#: Per-season decay applied when looking for a player's *peak* minutes level.
#: Deliberately gentler than :data:`SEASON_DECAY`: the recency-weighted mean
#: answers "what does this player do lately", whereas the peak answers "what is
#: this player capable of when fit and in favour", and capability fades more
#: slowly than form.
PEAK_SEASON_DECAY = 0.8

#: How much of a past peak we are willing to project forward. Below 1.0 because
#: a player who once played every minute may not reclaim that role.
PEAK_TRUST = 0.85

#: Per-gameweek decay applied to current-season minutes, most recent first.
#: 1.0 means every gameweek played counts equally, which is what the estimate
#: did before it was measured: a player who started six then sat out three
#: looked identical to one who sat out three then started six. Roles change
#: mid-season and the recent weeks are the ones that describe the role now.
#: First set to 0.7 on a backtest that still leaked today's prices, ownership
#: and injury flags into the past. Re-measured with those removed, 0.5 is
#: better on rank correlation at both the one- and three-gameweek horizons
#: (0.314 to 0.332 and 0.339 to 0.341 with the other fixes in place) and no
#: worse on edge. 0.3 ranks the next gameweek better still but gives edge
#: back, so it is not taken.
MINUTES_RECENCY_DECAY = 0.5

#: Gameweeks of the current season after which it fully governs the minutes
#: estimate. Minutes are a statement about a player's role *now*, and roles
#: change between seasons far more than within one — so current-season
#: involvement is trusted much faster for minutes than for scoring rate.
MINUTES_CURRENT_SEASON_FULL_WEIGHT = 8.0

#: Current-season gameweeks after which non-selection overrides a past peak.
#: Below this the sample is too short to conclude anything from a quiet start.
PEAK_OVERRIDE_MIN_GAMES = 4

#: Fraction of their past peak a player must still be playing for that peak to
#: be projected forward. A player at less than this is not being eased back in,
#: he is out of the team, and his old level is not evidence about this week.
PEAK_OVERRIDE_RATIO = 0.35

#: Minutes a starter is assumed to play, allowing for substitutions.
STARTER_MINUTES = 85.0

#: Minutes a non-starting appearance contributes on average.
CAMEO_MINUTES = 12.0

#: Players who joined their club on or after this date are treated as new
#: signings whose historical minutes were earned elsewhere.
NEW_SIGNING_CUTOFF = "2026-06-01"

#: Multiplier on minutes shrinkage for new signings. Their past minutes are
#: real but were earned in a different squad, so their new role is genuinely
#: more uncertain and the prior should carry more weight.
NEW_SIGNING_SHRINKAGE_FACTOR = 2.5

POSITION_NAMES = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Projection:
    """A per-player predicted-points projection over a gameweek horizon.

    Attributes:
        player_id: FPL element ID.
        expected_points: Total predicted points across the whole horizon.
        per_gameweek: Predicted points keyed by gameweek.
        fixtures_per_gameweek: Fixture count keyed by gameweek. 0 marks a blank,
            2+ a double.
        points_per_90: The underlying rate the projection was built from.
        expected_minutes: Projected minutes per fixture.
        availability: Probability the player features at all, 0.0-1.0.
        model: Name of the model that produced this.
        clean_sheet_probability: Probability the player's club concedes zero
            across the horizon's fixtures, from the Dixon-Coles fit. ``None``
            when no results model is available. For a double gameweek this is
            the probability of a clean sheet in *at least one* fixture.
        expected_goal_involvement: Expected goals plus assists for this player
            over the horizon. ``None`` when no results model is available.
        components: Expected points by scoring component (appearance, goals,
            clean sheets, DefCon, ...). Filled by :mod:`fpl.xpts`; empty for
            models that do not decompose their projection.
    """

    player_id: int
    expected_points: float
    per_gameweek: dict[int, float] = field(default_factory=dict)
    fixtures_per_gameweek: dict[int, int] = field(default_factory=dict)
    points_per_90: float = 0.0
    expected_minutes: float = 0.0
    availability: float = 1.0
    model: str = ""
    clean_sheet_probability: float | None = None
    expected_goal_involvement: float | None = None
    components: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Fixture context
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TeamFixture:
    """One fixture from a specific club's point of view.

    Carries the kick-off time so availability can be evaluated per fixture —
    a player due back mid-horizon is unavailable for the earlier gameweeks and
    available for the later ones.
    """

    gameweek: int
    opponent_id: int
    is_home: bool
    difficulty: int
    kickoff: datetime | None = None


def _parse_kickoff(value: str | None) -> datetime | None:
    """Parse a fixture kick-off time, tolerating absent or malformed values."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class FixtureContext:
    """Indexes the fixture list by club and gameweek.

    Counting fixtures per club per gameweek is how blanks and doubles are
    detected: zero fixtures is a blank, two or more is a double. This is more
    reliable than any published calendar because it reflects the live schedule.
    """

    def __init__(self, fixtures: Sequence[dict]) -> None:
        self._by_team_gw: dict[tuple[int, int], list[TeamFixture]] = defaultdict(list)
        for fx in fixtures:
            gw = fx.get("event")
            if gw is None:
                # Postponed with no new date assigned yet.
                continue
            kickoff = _parse_kickoff(fx.get("kickoff_time"))
            self._by_team_gw[(fx["team_h"], gw)].append(
                TeamFixture(gw, fx["team_a"], True,
                            fx.get("team_h_difficulty", 3), kickoff)
            )
            self._by_team_gw[(fx["team_a"], gw)].append(
                TeamFixture(gw, fx["team_h"], False,
                            fx.get("team_a_difficulty", 3), kickoff)
            )

    def fixtures_for(self, team_id: int, gameweek: int) -> list[TeamFixture]:
        """Return a club's fixtures in a gameweek (empty list means a blank)."""
        return self._by_team_gw.get((team_id, gameweek), [])

    def fixture_count(self, team_id: int, gameweek: int) -> int:
        """Return how many fixtures a club has in a gameweek."""
        return len(self.fixtures_for(team_id, gameweek))

    def blank_teams(self, gameweek: int) -> set[int]:
        """Return clubs with no fixture in the gameweek."""
        return {t for (t, gw), f in self._by_team_gw.items() if gw == gameweek and not f} or {
            t for t in self._all_teams() if self.fixture_count(t, gameweek) == 0
        }

    def double_teams(self, gameweek: int) -> set[int]:
        """Return clubs with two or more fixtures in the gameweek."""
        return {t for t in self._all_teams() if self.fixture_count(t, gameweek) >= 2}

    def _all_teams(self) -> set[int]:
        return {team for team, _ in self._by_team_gw}


class FixtureModel:
    """Turns a fixture into a multiplier on a player's baseline scoring rate.

    Two sources, blended:

    * the **fixture-difficulty baseline**, FPL's own 1-5 FDR, always available;
    * a fitted **Dixon-Coles** model (:mod:`fpl.dixon_coles`), available only
      once enough of this season's results are in.

    The blend is governed by :func:`fpl.dixon_coles.blend_weight`, so the
    handover is gradual: FDR alone pre-season, roughly even at six gameweeks,
    mostly Dixon-Coles thereafter.

    Both sources return a multiplier **normalised to 1.0 for an average
    fixture**, which is what keeps this compatible with the rest of the model.
    The projection scales a player's *empirically observed* points-per-90, and
    that rate already contains the clean sheets and goals they historically
    earned. Adding absolute clean-sheet points on top would count them twice.
    So the Dixon-Coles output is used to say *how much better or worse than
    usual* this particular fixture is — never to reconstruct points from
    scratch.
    """

    def __init__(self, context: "FixtureContext",
                 fit: "dixon_coles.DixonColesFit | None" = None) -> None:
        self.context = context
        self.fit = fit
        self.weight = dixon_coles.blend_weight(fit.matches_per_team) if fit else 0.0
        self._average_clean_sheet = fit.league_average_clean_sheet() if fit else None
        self._average_goals = fit.league_average_goals() if fit else None

    @property
    def has_results_model(self) -> bool:
        """Whether a fitted results model is contributing at all."""
        return self.fit is not None and self.weight > 0.0

    def clean_sheet_probability(self, team_id: int,
                                fixture: "TeamFixture") -> float | None:
        """Return P(clean sheet) for a club in a fixture, or ``None`` unfitted."""
        if self.fit is None:
            return None
        return self.fit.project(team_id, fixture.opponent_id,
                                fixture.is_home).clean_sheet_probability

    def expected_goals(self, team_id: int,
                       fixture: "TeamFixture") -> float | None:
        """Return a club's expected goals in a fixture, or ``None`` unfitted."""
        if self.fit is None:
            return None
        return self.fit.project(team_id, fixture.opponent_id,
                                fixture.is_home).expected_goals_for

    def multiplier(self, element_type: int, team_id: int,
                   fixture: "TeamFixture") -> float:
        """Return the scoring multiplier for a player in a fixture."""
        return 1.0 + FIXTURE_STRENGTH * (
            self._raw_multiplier(element_type, team_id, fixture) - 1.0)

    def _raw_multiplier(self, element_type: int, team_id: int,
                        fixture: "TeamFixture") -> float:
        """The undamped fixture effect, before :data:`FIXTURE_STRENGTH`."""
        baseline = fixture_multiplier(fixture.difficulty, element_type)
        if not self.has_results_model:
            return baseline

        clean_sheet = self.clean_sheet_probability(team_id, fixture)
        goals = self.expected_goals(team_id, fixture)
        if clean_sheet is None or goals is None:
            return baseline

        defensive = clean_sheet / self._average_clean_sheet if self._average_clean_sheet else 1.0
        attacking = goals / self._average_goals if self._average_goals else 1.0

        share = POSITION_DEFENSIVE_SHARE.get(element_type, 0.0)
        modelled = share * defensive + (1.0 - share) * attacking

        return self.weight * modelled + (1.0 - self.weight) * baseline


def fixture_multiplier(difficulty: int, element_type: int) -> float:
    """Scale expected output by fixture difficulty.

    FDR 3 is neutral (multiplier 1.0); easier fixtures scale up, harder down.
    The gradient is position-dependent — see :data:`FIXTURE_BETA`.

    Args:
        difficulty: FPL fixture difficulty rating, 1 (easiest) to 5 (hardest).
        element_type: Position ID, 1=GKP through 4=FWD.

    Returns:
        A multiplier, roughly 0.75-1.25.
    """
    beta = FIXTURE_BETA.get(element_type, 0.2)
    return 1.0 + beta * (NEUTRAL_FDR - difficulty) / 2.0


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #


def availability(player: dict, when: datetime | None = None) -> float:
    """Return the probability a player is available to feature, 0.0-1.0.

    Injured, suspended and departed players return 0.0 so the optimizer will
    never select them.

    Three signals, checked in order of authority:

    ``can_select``
        FPL's own "you cannot put this player in a squad" flag. Checked first
        and on its own, because it is the direct statement of selectability.
        During a transfer window it is what marks players who have left the
        league. Today every such player also carries ``status='u'``, but that
        alignment is incidental — a player could be made unselectable for a
        reason the status codes do not cover, and relying on the coincidence
        would eventually suggest a transfer that cannot be made.
    ``status``
        Injury, suspension and registration state.
    ``chance_of_playing_next_round``
        A stated percentage, where FPL has published one.
    """
    if player.get("can_select") is False or player.get("removed"):
        return 0.0

    # News first, where it can speak to this particular moment. A stated return
    # date is strictly better information than the structured fields, which
    # describe only the next gameweek: without it, a player due back in three
    # days and one due back in three months are indistinguishable.
    flag = news_module.parse_news(player)
    from_news = news_module.availability_multiplier(flag, when)
    if from_news is not None:
        return from_news

    status = player.get("status", "a")
    if status in UNAVAILABLE_STATUSES:
        return 0.0
    chance = player.get("chance_of_playing_next_round")
    if chance is not None:
        # A percentage that has not been revisited in weeks is not evidence of
        # much; fall back to the softer default rather than trusting a stale
        # number precisely.
        if not flag.is_stale():
            return max(0.0, min(1.0, chance / 100.0))
        return 0.75 if status == "d" else 1.0
    # status 'd' (doubtful) with no stated percentage: treat as a coin-flip
    # leaning available, rather than silently assuming full fitness.
    return 0.75 if status == "d" else 1.0


# --------------------------------------------------------------------------- #
# Historical rate estimation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HistoricalRates:
    """Recency-weighted historical aggregates for one player.

    Attributes:
        weighted_90s: Recency-weighted count of 90-minute blocks played.
        weighted_points: Recency-weighted total points.
        weighted_starts: Recency-weighted starts.
        weighted_games: Recency-weighted games available to start.
        raw_seasons: How many prior seasons contributed.
        minutes_per_game: Minutes per league game for each prior season, most
            recent first. Used to recover a player's peak involvement, which the
            recency-weighted mean hides when a recent season was lost to injury.
    """

    weighted_90s: float
    weighted_points: float
    weighted_starts: float
    weighted_games: float
    raw_seasons: int
    minutes_per_game: tuple[float, ...] = ()

    @property
    def weighted_minutes(self) -> float:
        """Recency-weighted total minutes."""
        return self.weighted_90s * 90.0

    def peak_minutes_per_game(self) -> float:
        """Return the best minutes-per-game level this player has sustained.

        Each season's level is discounted by :data:`PEAK_SEASON_DECAY` per year
        of age and by :data:`PEAK_TRUST`, so an old peak counts for less than a
        recent one but is not erased by a single wrecked season.
        """
        if not self.minutes_per_game:
            return 0.0
        return max(
            level * (PEAK_SEASON_DECAY ** age) * PEAK_TRUST
            for age, level in enumerate(self.minutes_per_game)
        )


def recent_minutes_per_game(history: Sequence[dict],
                           decay: float | None = None) -> float:
    """Minutes per gameweek this season, weighting recent gameweeks higher.

    A flat mean treats a player's September and his November the same. Roles
    move within a season — a starter dropped a month ago, a squad player given
    the shirt — and it is the recent weeks that say which he is now.

    Args:
        history: This season's per-gameweek entries, oldest first.
        decay: Weight multiplier per gameweek going back. ``None`` uses
            :data:`MINUTES_RECENCY_DECAY`; 1.0 reproduces the flat mean.

    Returns:
        Weighted mean minutes per gameweek, or 0.0 for an empty history.
    """
    if not history:
        return 0.0
    rate = MINUTES_RECENCY_DECAY if decay is None else decay
    total = weight_sum = 0.0
    for age, match in enumerate(reversed(history)):
        weight = rate ** age
        total += weight * float(match.get("minutes") or 0)
        weight_sum += weight
    return total / weight_sum if weight_sum else 0.0


def calibrated_rate(per_90: float, anchor: float | None,
                    shrink: float | None = None) -> float:
    """Pull a per-90 expectation toward its position's mean.

    Args:
        per_90: Expected points per 90 for one fixture, fixture effect included.
        anchor: The position's mean rate among regulars, or ``None`` to leave
            the value alone (no regulars to anchor on).
        shrink: Fraction of the gap to the anchor that is kept. ``None`` uses
            :data:`CALIBRATION_SHRINK`; 1.0 returns ``per_90`` unchanged.

    Returns:
        The calibrated per-90 expectation. Applied to the rate rather than to
        the final points so that a player who will not play stays at zero
        instead of being pulled up toward the mean.
    """
    if anchor is None:
        return per_90
    keep = CALIBRATION_SHRINK if shrink is None else shrink
    return anchor + keep * (per_90 - anchor)


def underlying_points(match: dict, element_type: int | None,
                      weight: float | None = None) -> float:
    """A match's points with goals and assists replaced by their expectation.

    Everything else in the score -- appearance, clean sheet, saves, bonus,
    cards -- is kept as it happened; only the goal and assist components move
    from what went in to what the chances were worth.

    Args:
        match: One per-gameweek entry from ``element-summary`` ``history``.
        element_type: Position ID, which sets the points per goal. ``None``
            returns the actual points unchanged.
        weight: 0.0 keeps actual points, 1.0 uses expected goals and assists
            in full. ``None`` uses :data:`UNDERLYING_WEIGHT`.

    Returns:
        The adjusted points. Matches with no expected-stats data are returned
        unadjusted rather than treated as zero chances.
    """
    points = float(match.get("total_points") or 0)
    if element_type is None:
        return points
    xg, xa = match.get("expected_goals"), match.get("expected_assists")
    if xg is None and xa is None:
        return points
    w = UNDERLYING_WEIGHT if weight is None else weight
    goal_gap = float(xg or 0) - float(match.get("goals_scored") or 0)
    assist_gap = float(xa or 0) - float(match.get("assists") or 0)
    return points + w * (goal_gap * GOAL_POINTS.get(element_type, 5)
                         + assist_gap * ASSIST_POINTS)


def historical_rates(summary: dict | None, decay: float | None = None,
                     include_current: bool = True,
                     element_type: int | None = None) -> HistoricalRates:
    """Aggregate a player's season history with geometric recency weighting.

    **The season in progress is included as the most recent season**, at full
    weight, which demotes last season to ``decay`` and the one before to
    ``decay**2``.

    That inclusion is not a refinement, it is the difference between a model
    that can see this season and one that cannot. Without it every player is
    projected purely from campaigns that have already ended: someone who lost
    his place in August keeps last season's rate indefinitely, and a player
    breaking out this year is invisible until the season is over. The only
    current-season signal reaching the projection was FPL's own ``ep_next``,
    through :class:`BlendedScorer`, at whatever weight the blend gave it.

    The season in progress is weighted by matches actually played rather than a
    full 38, so four gameweeks of evidence counts as four gameweeks — enough to
    move the estimate, not enough to erase three prior seasons.

    Args:
        summary: An ``element-summary`` payload, or ``None`` if unavailable.
        decay: Per-season geometric decay factor. ``None`` reads
            :data:`SEASON_DECAY` at call time -- as a default argument it was
            frozen at import, so changing the constant silently did nothing.
        include_current: Fold in the season in progress. ``False`` reproduces
            the historical-only estimate, which the tests use to show the
            difference.
        element_type: Position ID. When given, this season's points are
            taken from :func:`underlying_points` rather than as scored.

    Returns:
        Weighted aggregates; all-zero if there is no usable history.
    """
    if not summary:
        return HistoricalRates(0.0, 0.0, 0.0, 0.0, 0)
    if decay is None:
        decay = SEASON_DECAY

    seasons = summary.get("history_past") or []
    current = (summary.get("history") or []) if include_current else []
    if not seasons and not current:
        return HistoricalRates(0.0, 0.0, 0.0, 0.0, 0)

    w90 = wpts = wstarts = wgames = 0.0
    per_season: list[float] = []
    offset_base = 0

    if current:
        played = len(current)
        minutes = float(sum(m.get("minutes") or 0 for m in current))
        per_season.append(minutes / played if played else 0.0)
        w90 += minutes / 90.0
        wpts += float(sum(underlying_points(m, element_type) for m in current))
        wstarts += float(sum(m.get("starts") or 0 for m in current))
        # Count the gameweeks whether or not he played them. Not playing is
        # evidence, and the strongest kind available: a player with zero
        # minutes across six gameweeks is not in the team, and must not look
        # identical to a player about whom nothing is known. Skipping empty
        # seasons here let such a player fall back to the price prior and be
        # projected as a starter.
        wgames += float(played)
        offset_base = 1

    for offset, season in enumerate(reversed(seasons)):
        weight = decay ** (offset + offset_base)
        minutes = float(season.get("minutes") or 0)
        # Recorded even when zero: a season sat out is information about the
        # mean, and skipping it here would silently inflate the average.
        per_season.append(minutes / 38.0)
        if minutes <= 0:
            continue
        w90 += weight * minutes / 90.0
        wpts += weight * float(season.get("total_points") or 0)
        wstarts += weight * float(season.get("starts") or 0)
        # A full PL season is 38 games; used as the denominator for start rate.
        wgames += weight * 38.0

    return HistoricalRates(w90, wpts, wstarts, wgames, len(seasons),
                           tuple(per_season))


def historical_goal_involvement_per_90(summary: dict | None,
                                       decay: float | None = None) -> float:
    """Return recency-weighted expected goal involvements per 90 minutes.

    Prefers FPL's own ``expected_goal_involvements`` (xG + xA) where recorded,
    since it is far less noisy than raw goals plus assists, and falls back to
    actual goals and assists for seasons predating the expected-stats feed.
    """
    if not summary:
        return 0.0
    if not summary.get("history_past") and not summary.get("history"):
        return 0.0
    if decay is None:
        decay = SEASON_DECAY

    weighted_involvement = weighted_90s = 0.0
    offset_base = 0

    # Current season first and at full weight, for the same reason as
    # historical_rates: otherwise this season is invisible to the model.
    current = summary.get("history") or []
    if current:
        minutes = float(sum(m.get("minutes") or 0 for m in current))
        if minutes > 0:
            expected = sum(float(m.get("expected_goal_involvements") or 0)
                           for m in current)
            if expected <= 0:
                expected = sum(float(m.get("goals_scored") or 0)
                               + float(m.get("assists") or 0) for m in current)
            weighted_involvement += expected
            weighted_90s += minutes / 90.0
        offset_base = 1

    for offset, season in enumerate(reversed(summary.get("history_past") or [])):
        minutes = float(season.get("minutes") or 0)
        if minutes <= 0:
            continue
        weight = decay ** (offset + offset_base)
        expected = season.get("expected_goal_involvements")
        if expected in (None, "", 0, "0.00"):
            involvement = (float(season.get("goals_scored") or 0)
                           + float(season.get("assists") or 0))
        else:
            involvement = float(expected)
        weighted_involvement += weight * involvement
        weighted_90s += weight * minutes / 90.0

    return weighted_involvement / weighted_90s if weighted_90s > 0 else 0.0


# --------------------------------------------------------------------------- #
# Price-implied priors
# --------------------------------------------------------------------------- #


class PricePrior:
    """Maps price to an expected points-per-90 rate, fitted per position.

    Player price is the single best pre-season signal for someone with no
    Premier League history — a promoted-club player or an overseas signing.
    FPL sets prices from its own expectations and the market's, so price
    encodes information no historical record can.

    The fit is an ordinary least-squares line of points-per-90 against price,
    estimated only from players with a substantial minutes sample. Positions
    are fitted separately because their scoring rates differ structurally.
    """

    def __init__(self, players: Sequence[dict], summaries: dict[int, dict]) -> None:
        self._coeffs: dict[int, tuple[float, float]] = {}
        self._fallback: dict[int, float] = {}
        self._fit(players, summaries)

    def _fit(self, players: Sequence[dict], summaries: dict[int, dict]) -> None:
        import numpy as np

        by_position: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for player in players:
            summary = summaries.get(player["id"])
            if not summary or not summary.get("history_past"):
                continue
            recent = summary["history_past"][-1]
            minutes = float(recent.get("minutes") or 0)
            if minutes < PRIOR_FIT_MIN_MINUTES:
                continue
            rate = float(recent.get("total_points") or 0) / (minutes / 90.0)
            by_position[player["element_type"]].append((player["now_cost"] / 10.0, rate))

        for position, observations in by_position.items():
            rates = [r for _, r in observations]
            self._fallback[position] = float(np.mean(rates)) if rates else 3.0
            if len(observations) < 5:
                continue
            prices = np.array([p for p, _ in observations])
            values = np.array(rates)
            slope, intercept = np.polyfit(prices, values, 1)
            self._coeffs[position] = (float(slope), float(intercept))

    def rate_for(self, player: dict) -> float:
        """Return the price-implied points-per-90 prior for a player."""
        position = player["element_type"]
        price = player["now_cost"] / 10.0
        if position in self._coeffs:
            slope, intercept = self._coeffs[position]
            return max(0.5, slope * price + intercept)
        return max(0.5, self._fallback.get(position, 3.0))


def set_piece_premium(player: dict) -> float:
    """Return the points-per-90 premium a player earns from set-piece duty.

    Penalty duty is the dominant term; corner and free-kick duty adds a smaller
    creative premium. Both are read from the ``*_order`` fields, which FPL
    refreshes for the new season and which therefore carry information no
    historical record can — a player who has just been handed penalties has
    never shown it in their past returns.

    Args:
        player: A bootstrap ``elements`` entry.

    Returns:
        Additional points per 90 minutes. Zero for players with no set-piece
        role, and always zero for goalkeepers.
    """
    element_type = player["element_type"]
    if element_type == 1:
        return 0.0

    premium = 0.0
    penalty_order = player.get("penalties_order")
    if penalty_order == 1:
        premium += PENALTY_TAKER_PREMIUM.get(element_type, 0.0)
    elif penalty_order == 2:
        premium += (PENALTY_TAKER_PREMIUM.get(element_type, 0.0)
                    * SECONDARY_PENALTY_FRACTION)

    takes_corners = player.get("corners_and_indirect_freekicks_order") == 1
    takes_freekicks = player.get("direct_freekicks_order") == 1
    if takes_corners or takes_freekicks:
        premium += SET_PIECE_CREATOR_PREMIUM

    return premium


def team_strength_multiplier(team: dict) -> float:
    """Scale a no-history prior by club quality.

    Price already encodes much of this, but not all of it — a £5.5m midfielder
    at a title contender is not the same asset as a £5.5m midfielder at a
    promoted club. Uses ``strength_overall_home``/``away``, which are populated
    pre-season even though the finer attack/defence splits are not.

    Args:
        team: A bootstrap ``teams`` entry.

    Returns:
        A multiplier centred on 1.0 for a mid-table club.
    """
    home = team.get("strength_overall_home") or 3
    away = team.get("strength_overall_away") or 3
    return 1.0 + TEAM_STRENGTH_BETA * ((home + away) / 2.0 - 3.5)


# --------------------------------------------------------------------------- #
# Scorer interface
# --------------------------------------------------------------------------- #


class PlayerScorer(ABC):
    """Interface for predicted-points models.

    Implement :meth:`project` to plug in a different model; everything
    downstream (optimizer, transfers, chips) consumes :class:`Projection`
    objects and neither knows nor cares which model produced them.
    """

    name: str = "abstract"

    @abstractmethod
    def project(self, gameweeks: Sequence[int]) -> dict[int, Projection]:
        """Return a projection per player over the given gameweeks."""

    def project_one(self, gameweeks: Sequence[int]) -> dict[int, float]:
        """Convenience wrapper returning only total expected points per player."""
        return {pid: p.expected_points for pid, p in self.project(gameweeks).items()}


# --------------------------------------------------------------------------- #
# Model 1: ep_next baseline
# --------------------------------------------------------------------------- #


class EPNextScorer(PlayerScorer):
    """FPL's own ``ep_next`` with a fixture-difficulty adjustment.

    Simple and reasonable in-season. Pre-season, ``ep_next`` is saturated and
    this model should not be trusted — see the module docstring.

    ``ep_next`` is FPL's expected points for the *next* gameweek specifically,
    so applying it across a multi-gameweek horizon assumes the rate holds. The
    fixture multiplier and per-gameweek fixture count still vary properly.

    One correction is applied on top. ``ep_next`` says nothing explicit about
    minutes, and taken at face value it values a substitute who scored once
    like a starter who scores at the same rate per game. Each player's figure
    is therefore discounted by their observed involvement this season --
    partially, because FPL's own number already allows for some rotation risk.
    See :data:`EP_INVOLVEMENT_DISCOUNT`.
    """

    name = "ep_next"

    def __init__(self, bootstrap: dict, fixtures: Sequence[dict]) -> None:
        self.players = bootstrap["elements"]
        self.context = FixtureContext(fixtures)
        from fpl.data import get_game_state
        self.finished_gws = get_game_state(bootstrap).finished_gws

    def _involvement(self, player: dict) -> float:
        """How much of the available minutes this player has actually played.

        Returns 1.0 when there is nothing to go on -- pre-season, or a player
        with no recorded minutes in a season not yet under way -- so the
        discount only ever fires on evidence.
        """
        if self.finished_gws <= 0:
            return 1.0
        available = 90.0 * self.finished_gws
        played = min(float(player.get("minutes") or 0), available)
        share = played / available
        confidence = min(1.0, self.finished_gws / EP_INVOLVEMENT_FULL_WEIGHT)
        strength = EP_INVOLVEMENT_DISCOUNT * confidence
        return 1.0 - strength * (1.0 - share)

    def project(self, gameweeks: Sequence[int]) -> dict[int, Projection]:
        projections: dict[int, Projection] = {}
        for player in self.players:
            involvement = self._involvement(player)
            base = float(player.get("ep_next") or 0.0) * involvement
            first_availability: float | None = None
            per_gw: dict[int, float] = {}
            counts: dict[int, int] = {}
            total = 0.0

            for gw in gameweeks:
                team_fixtures = self.context.fixtures_for(player["team"], gw)
                counts[gw] = len(team_fixtures)
                points = 0.0
                for fx in team_fixtures:
                    avail = availability(player, fx.kickoff)
                    if first_availability is None:
                        first_availability = avail
                    points += (base * avail
                               * fixture_multiplier(fx.difficulty,
                                                    player["element_type"]))
                per_gw[gw] = points
                total += points

            avail = (first_availability if first_availability is not None
                     else availability(player))

            projections[player["id"]] = Projection(
                player_id=player["id"],
                expected_points=total,
                per_gameweek=per_gw,
                fixtures_per_gameweek=counts,
                points_per_90=base,
                expected_minutes=90.0 * avail * involvement,
                availability=avail,
                model=self.name,
            )
        return projections


# --------------------------------------------------------------------------- #
# Model 2: the real projection model
# --------------------------------------------------------------------------- #


class BayesianRateScorer(PlayerScorer):
    """Multi-season shrunk rate model with minutes and fixture adjustment.

    For each player and gameweek::

        points = availability
               * (expected_minutes / 90)
               * points_per_90
               * sum over the club's fixtures of fixture_multiplier(fdr)

    Because the final term sums over *actual* fixtures, a blank gameweek
    contributes zero and a double contributes both matches automatically.

    ``points_per_90`` is an empirical-Bayes estimate: the player's own
    recency-weighted historical rate, shrunk toward a price-implied prior in
    proportion to how little history they have. A player with one good half-season
    is pulled toward what their price says; a four-season regular is trusted on
    their own record. Players with no Premier League history at all — promoted
    clubs, overseas signings — fall back entirely to the price prior.

    Expected minutes are estimated the same way, from historical start rate
    shrunk toward a price-implied expectation, then scaled by availability.
    """

    name = "bayes-rate"

    def __init__(self, bootstrap: dict, fixtures: Sequence[dict],
                 summaries: dict[int, dict],
                 fixture_model: FixtureModel | None = None) -> None:
        self.players = bootstrap["elements"]
        self.context = FixtureContext(fixtures)
        self.fixture_model = fixture_model or FixtureModel(self.context)
        self.summaries = summaries
        self.teams = {t["id"]: t for t in bootstrap["teams"]}
        self.prior = PricePrior(self.players, summaries)
        self._minutes_prior = self._fit_minutes_prior()
        self._position_min_price = self._find_position_min_prices()

    def _fit_minutes_prior(self) -> dict[int, float]:
        """Return a per-position mean start rate, used when history is thin."""
        by_position: dict[int, list[float]] = defaultdict(list)
        for player in self.players:
            rates = historical_rates(self.summaries.get(player["id"]))
            if rates.weighted_games > 0:
                by_position[player["element_type"]].append(
                    rates.weighted_starts / rates.weighted_games
                )
        return {
            pos: (sum(vals) / len(vals) if vals else 0.5)
            for pos, vals in by_position.items()
        }

    def _prior_reliance(self, rates: HistoricalRates) -> float:
        """Return how much weight the prior carries for a player, 0.0-1.0.

        This is the shrinkage weight ``K / (N + K)``: 1.0 for a player with no
        history at all, approaching 0.0 for a long-serving regular.
        """
        return RATE_SHRINKAGE_90S / (rates.weighted_90s + RATE_SHRINKAGE_90S)

    def _points_per_90(self, player: dict) -> float:
        """Shrink a player's historical rate toward their price-implied prior.

        The price prior is nudged by club strength, since price alone does not
        fully separate a mid-priced player at a strong club from one at a weak
        club.

        The set-piece premium is scaled by :meth:`_prior_reliance` rather than
        applied flat. This matters: an established penalty taker's past returns
        *already contain* their penalty goals, so adding a premium on top would
        double-count them. A player with no history has nothing to double-count,
        so they receive it in full — which is exactly the case the premium
        exists to cover, a new signing just handed the duty.

        Known limitation: an established player who has only *just* inherited
        penalties gets a smaller bump than they deserve, because historical
        set-piece orders are not exposed by the API and the change cannot be
        detected.
        """
        rates = historical_rates(self.summaries.get(player["id"]),
                                 element_type=player["element_type"])
        team = self.teams.get(player["team"], {})
        prior_rate = self.prior.rate_for(player) * team_strength_multiplier(team)

        numerator = rates.weighted_points + RATE_SHRINKAGE_90S * prior_rate
        denominator = rates.weighted_90s + RATE_SHRINKAGE_90S
        base = numerator / denominator

        return base + set_piece_premium(player) * self._prior_reliance(rates)

    def _find_position_min_prices(self) -> dict[int, int]:
        """Return the cheapest available price in each position."""
        minima: dict[int, int] = {}
        for player in self.players:
            position = player["element_type"]
            price = player["now_cost"]
            if position not in minima or price < minima[position]:
                minima[position] = price
        return minima

    def _ownership_confidence(self, player: dict) -> float:
        """How far a player's price implies they are bought in order to play.

        Ownership means opposite things at opposite ends of the price range. A
        heavily-owned £12m midfielder is owned because managers expect him to
        start and score. A heavily-owned £4.0m goalkeeper is owned as bench
        fodder — held *because* he is cheap, often precisely so he never plays.
        Reading the second as evidence of nailed-on minutes puts backup keepers
        in the starting XI.

        Returns 0.0 at a position's minimum price, rising to 1.0 once a player
        is :data:`OWNERSHIP_PRICE_CONFIDENCE_SPAN` above it.
        """
        floor_price = self._position_min_price.get(player["element_type"],
                                                   player["now_cost"])
        excess = (player["now_cost"] - floor_price) / 10.0
        return max(0.0, min(1.0, excess / OWNERSHIP_PRICE_CONFIDENCE_SPAN))

    def _is_new_signing(self, player: dict) -> bool:
        """Whether a player joined their current club in the latest window."""
        joined = player.get("team_join_date") or ""
        return joined >= NEW_SIGNING_CUTOFF

    def _expected_minutes(self, player: dict) -> float:
        """Estimate minutes per fixture, before availability is applied.

        Worked in minutes-per-game space rather than as a start/bench
        dichotomy, because minutes-per-game is what the projection actually
        needs and it is directly observable per season.

        Three corrections matter, all of which need more than one season of
        history to compute:

        1. **Peak capability floor.** The recency-weighted mean is the right
           estimate of recent involvement, but it badly understates a player
           whose most recent season was lost to injury or a fallen-out-of-favour
           spell — and recency weighting makes that *worse*, since the wrecked
           season carries the highest weight. So the estimate is floored at the
           player's decayed peak: what they have proven they can sustain when
           fit and in the team. A player with three full seasons and one blank
           is projected on the three, not the blank.

        2. **New-signing uncertainty.** Minutes earned at a previous club are
           real evidence but weaker evidence — the role at the new club is
           unproven. Shrinkage toward the price-implied prior is widened for
           these players rather than trusting the old club's numbers outright.

        3. **Ownership floor**, as documented below.

        None of this predicts the literal starting XI. No public data source
        gives confirmed line-ups before the deadline; this estimates expected
        minutes, which is what the points projection needs.
        """
        rates = historical_rates(self.summaries.get(player["id"]))
        position_prior = self._minutes_prior.get(player["element_type"], 0.5)

        # A price-relative nudge: within a position, expensive players start.
        price_prior = self.prior.rate_for(player)
        prior_start_rate = min(0.95, max(0.15, position_prior * (price_prior / 4.0)))
        prior_minutes = (prior_start_rate * STARTER_MINUTES
                         + (1.0 - prior_start_rate) * CAMEO_MINUTES)

        shrinkage = MINUTES_SHRINKAGE_GAMES
        if self._is_new_signing(player):
            shrinkage *= NEW_SIGNING_SHRINKAGE_FACTOR

        shrunk = ((rates.weighted_minutes + shrinkage * prior_minutes)
                  / (rates.weighted_games + shrinkage))

        # Capability floor. Also shrunk for new signings, since a peak reached
        # at another club is likewise weaker evidence here.
        peak = rates.peak_minutes_per_game()
        if self._is_new_signing(player):
            peak *= 0.8

        # Current-season non-selection overrides the peak. The floor exists to
        # rescue a fit player whose last season was wrecked by injury; it must
        # not promote someone who simply is not being picked this year. Zero
        # minutes across six gameweeks is not a lay-off to recover from.
        summary = self.summaries.get(player["id"]) or {}
        current = summary.get("history") or []
        if len(current) >= PEAK_OVERRIDE_MIN_GAMES and peak > 0:
            played_per_game = recent_minutes_per_game(current)
            if played_per_game < peak * PEAK_OVERRIDE_RATIO:
                peak = played_per_game

        minutes = max(shrunk, min(peak, STARTER_MINUTES))

        # Weight toward what the player is actually doing this season. Six
        # gameweeks of history is a short sample for a scoring rate but a loud
        # one for a role: a keeper with three full prior seasons and zero
        # minutes this year is a backup, and no amount of past service makes him
        # likely to start on Saturday.
        if current:
            current_weight = min(1.0, len(current) / MINUTES_CURRENT_SEASON_FULL_WEIGHT)
            current_mpg = recent_minutes_per_game(current)
            minutes = current_weight * current_mpg + (1.0 - current_weight) * minutes

        # Ownership is applied as a FLOOR, never a ceiling, and only to minutes
        # -- never to the points rate. The asymmetry and the restriction are
        # both deliberate:
        #   * High ownership is strong evidence a player is nailed; millions of
        #     managers have collectively checked the team news. Low ownership is
        #     weak evidence of anything, since differentials exist by definition.
        #   * Feeding ownership into the points rate would simply reproduce the
        #     crowd's opinion of quality and push every squad toward the
        #     template, surrendering the upside of being different. Feeding it
        #     into minutes captures the part the crowd genuinely knows -- who
        #     starts -- without copying its view of who is good.
        # ...and faded out at the cheap end, where ownership signals bench
        # fodder rather than a starting berth. See _ownership_confidence.
        if len(current) >= OWNERSHIP_FLOOR_MAX_GAMES:
            return min(90.0, minutes)
        ownership = float(player.get("selected_by_percent") or 0.0)
        ownership_share = min(1.0, ownership / OWNERSHIP_NAILED_PIVOT)
        ownership_floor = (ownership_share
                           * self._ownership_confidence(player)
                           * OWNERSHIP_START_CEILING
                           * STARTER_MINUTES)

        return min(90.0, max(minutes, ownership_floor))

    def _regular_rate_by_position(
            self, estimates: dict[int, tuple[float, float]]) -> dict[int, float]:
        """Mean per-90 rate of each position's regulars.

        This is the point :func:`calibrated_rate` shrinks toward. It is taken
        over players expected to play, because the squad players who make up
        most of the list would otherwise drag the anchor down to a level no
        pickable player sits at.
        """
        by_position: dict[int, list[float]] = {}
        for player in self.players:
            rate, minutes = estimates[player["id"]]
            if minutes >= CALIBRATION_REGULAR_MINUTES:
                by_position.setdefault(player["element_type"], []).append(rate)
        return {position: sum(rates) / len(rates)
                for position, rates in by_position.items() if rates}

    def project(self, gameweeks: Sequence[int]) -> dict[int, Projection]:
        projections: dict[int, Projection] = {}
        model_name = self.name
        if self.fixture_model.has_results_model:
            model_name = f"{self.name}+dixon-coles(w={self.fixture_model.weight:.2f})"

        estimates = {player["id"]: (self._points_per_90(player),
                                    self._expected_minutes(player))
                     for player in self.players}
        position_mean = self._regular_rate_by_position(estimates)

        for player in self.players:
            rate, minutes = estimates[player["id"]]
            anchor = position_mean.get(player["element_type"])
            involvement_rate = historical_goal_involvement_per_90(
                self.summaries.get(player["id"]))
            first_availability: float | None = None

            per_gw: dict[int, float] = {}
            counts: dict[int, int] = {}
            total = 0.0
            involvement = 0.0
            # Probability of conceding in every fixture, so the complement is
            # "kept at least one clean sheet" -- the right framing for a double.
            concede_all = 1.0
            saw_clean_sheet_data = False

            for gw in gameweeks:
                team_fixtures = self.context.fixtures_for(player["team"], gw)
                counts[gw] = len(team_fixtures)
                points = 0.0

                for fixture in team_fixtures:
                    # Availability is evaluated per fixture, so a player due
                    # back mid-horizon counts for the gameweeks after his
                    # return and not the ones before it.
                    avail = availability(player, fixture.kickoff)
                    if first_availability is None:
                        first_availability = avail
                    multiplier = self.fixture_model.multiplier(
                        player["element_type"], player["team"], fixture)
                    per_90 = calibrated_rate(rate * multiplier, anchor)
                    points += avail * (minutes / 90.0) * per_90

                    goals = self.fixture_model.expected_goals(player["team"], fixture)
                    if goals is not None:
                        league_goals = self.fixture_model._average_goals or 1.0
                        involvement += (involvement_rate * (minutes / 90.0) * avail
                                        * goals / league_goals)

                    clean_sheet = self.fixture_model.clean_sheet_probability(
                        player["team"], fixture)
                    if clean_sheet is not None:
                        saw_clean_sheet_data = True
                        concede_all *= (1.0 - clean_sheet)

                per_gw[gw] = points
                total += points

            projections[player["id"]] = Projection(
                player_id=player["id"],
                expected_points=total,
                per_gameweek=per_gw,
                fixtures_per_gameweek=counts,
                points_per_90=rate,
                expected_minutes=minutes,
                availability=(first_availability if first_availability is not None
                              else availability(player)),
                model=model_name,
                clean_sheet_probability=(1.0 - concede_all) if saw_clean_sheet_data else None,
                expected_goal_involvement=involvement if self.fixture_model.has_results_model else None,
            )
        return projections


# --------------------------------------------------------------------------- #
# Model 3: blend
# --------------------------------------------------------------------------- #


class BlendedScorer(PlayerScorer):
    """Weighted blend of current-season and historical models.

    The weight on current-season evidence grows as gameweeks are played::

        w = finished_gws / (finished_gws + BLEND_HALF_LIFE_GWS)

    so pre-season the projection is entirely historical, and by roughly
    gameweek 6 the two carry equal weight. This avoids the twin failure modes
    of trusting a saturated pre-season ``ep_next`` and of still leaning on last
    season's numbers in March.
    """

    name = "blended"

    def __init__(self, historical: PlayerScorer, current: PlayerScorer,
                 finished_gws: int) -> None:
        self.historical = historical
        self.current = current
        self.weight_current = finished_gws / (finished_gws + BLEND_HALF_LIFE_GWS)

    def project(self, gameweeks: Sequence[int]) -> dict[int, Projection]:
        hist = self.historical.project(gameweeks)
        curr = self.current.project(gameweeks)
        w = self.weight_current

        blended: dict[int, Projection] = {}
        for pid, h in hist.items():
            c = curr.get(pid)
            if c is None:
                blended[pid] = h
                continue
            per_gw = {
                gw: (1 - w) * h.per_gameweek.get(gw, 0.0) + w * c.per_gameweek.get(gw, 0.0)
                for gw in set(h.per_gameweek) | set(c.per_gameweek)
            }
            blended[pid] = Projection(
                player_id=pid,
                expected_points=(1 - w) * h.expected_points + w * c.expected_points,
                per_gameweek=per_gw,
                fixtures_per_gameweek=h.fixtures_per_gameweek,
                points_per_90=(1 - w) * h.points_per_90 + w * c.points_per_90,
                expected_minutes=h.expected_minutes,
                availability=h.availability,
                model=f"{self.name}(w_current={w:.2f})",
            )
        return blended


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


def build_scorer(bootstrap: dict, fixtures: Sequence[dict],
                 summaries: dict[int, dict] | None = None,
                 model: str = "auto") -> PlayerScorer:
    """Construct a scorer, choosing a model automatically by default.

    Args:
        bootstrap: ``bootstrap-static`` payload.
        fixtures: Fixture list.
        summaries: Per-player ``element-summary`` payloads. Required for the
            historical models; without them only ``ep_next`` is available.
        model: One of ``"auto"``, ``"ep_next"``, ``"bayes"``, ``"blended"``.

    Returns:
        A ready-to-use :class:`PlayerScorer`.

    Raises:
        ValueError: on an unknown model name.
    """
    from fpl.data import get_game_state

    state = get_game_state(bootstrap)
    summaries = summaries or {}

    # Fit the results model once and share it. Returns None until enough of
    # this season has been played, in which case FixtureModel falls back to FDR.
    context = FixtureContext(fixtures)
    fit = dixon_coles.fit(fixtures, [t["id"] for t in bootstrap["teams"]])
    fixture_model = FixtureModel(context, fit)

    if model == "ep_next":
        return EPNextScorer(bootstrap, fixtures)
    if model == "bayes":
        return BayesianRateScorer(bootstrap, fixtures, summaries, fixture_model)
    if model == "xpts":
        from fpl.xpts import ComponentScorer
        return ComponentScorer(bootstrap, fixtures, summaries)
    if model == "blended":
        return BlendedScorer(
            BayesianRateScorer(bootstrap, fixtures, summaries, fixture_model),
            EPNextScorer(bootstrap, fixtures),
            state.finished_gws,
        )
    if model != "auto":
        raise ValueError(f"Unknown model {model!r}")

    # Auto: with history, always the Bayesian model.
    #
    # Blending used to be the in-season default, on the reasoning that the
    # Bayesian model was purely historical and needed current-season evidence
    # mixed in. That reasoning no longer holds: the rate model reads this
    # season's gameweeks directly and the fixture model is fitted on this
    # season's results. Blending ``ep_next`` on top now does three harmful
    # things -- it double-counts current-season form, it dilutes the
    # Dixon-Coles fixture fit with raw FDR, and it drags every projection
    # halfway toward a model that assumes a full 90 minutes for everyone.
    #
    # That last point is the damaging one. A rotation player with one big
    # haul gets a high ``ep_next``, which the blend then multiplies by a
    # nailed-starter minutes assumption, while an established player with an
    # awkward next fixture gets marked down on a single gameweek's figure
    # extrapolated across the whole horizon. ``--model blended`` is still
    # there for comparison, but it is no longer what you get by default.
    #
    # Since then the component model (fpl/xpts.py) has replaced it as the
    # default: on the leak-free backtest its top-20 picks outscore the
    # Bayesian model's by about a quarter of a point per player per gameweek
    # next week and a third of a point over three, its projections are far
    # better calibrated, and its team-strength fit predicts goals better than
    # assuming every club is average -- which the Dixon-Coles fit did not.
    # ``--model bayes`` keeps the old model available for comparison.
    if not summaries:
        log.warning("No player history available; falling back to ep_next.")
        return EPNextScorer(bootstrap, fixtures)
    from fpl.xpts import ComponentScorer
    return ComponentScorer(bootstrap, fixtures, summaries)
