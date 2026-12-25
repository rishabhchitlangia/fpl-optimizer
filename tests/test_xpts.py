"""Tests for the component expected-points model.

Synthetic data pins down each piece of arithmetic; live data checks the claims
the model rests on -- that its team fit predicts goals better than chance,
that club strength is counted once, and that the calibrations hold.
"""

from __future__ import annotations

import math
import statistics
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy import stats

from fpl import backtest, data, scoring, xpts


_SEASON_START = datetime(2026, 8, 16, tzinfo=timezone.utc)


def _week(i, days=0):
    """Kick-off of match ``i`` of a synthetic weekly season, shifted by ``days``."""
    return (_SEASON_START + timedelta(days=7 * i + days)).isoformat().replace("+00:00", "Z")


def _live():
    bootstrap = data.get_bootstrap()
    fixtures = data.get_fixtures()
    summaries = data.get_all_element_summaries([e["id"] for e in bootstrap["elements"]])
    return bootstrap, fixtures, summaries


class TestProbabilityHelpers(unittest.TestCase):
    """Grouped scoring needs the expectation of a floor, not a floor of the mean."""

    def test_floor_expectation_matches_a_direct_sum(self):
        mean = 4.2
        direct = sum((k // 3) * stats.poisson.pmf(k, mean) for k in range(60))
        self.assertAlmostEqual(xpts.expected_floor_div(mean, 3, 60), direct, places=9)

    def test_floor_expectation_is_below_the_naive_ratio(self):
        """Remainders are discarded, so E[floor(X/3)] < E[X]/3."""
        self.assertLess(xpts.expected_floor_div(4.2, 3, 40), 4.2 / 3)

    def test_floor_expectation_of_nothing_is_nothing(self):
        self.assertEqual(xpts.expected_floor_div(0.0, 2, 12), 0.0)

    def test_floor_expectation_rises_with_the_mean(self):
        values = [xpts.expected_floor_div(m, 2, 20) for m in (0.5, 1.0, 2.0, 3.0)]
        self.assertEqual(values, sorted(values))

    def test_threshold_probability_rises_with_the_mean(self):
        values = [xpts.prob_at_least(m, 10, 20.0) for m in (4, 7, 10, 13)]
        self.assertEqual(values, sorted(values))

    def test_huge_dispersion_is_a_poisson(self):
        self.assertAlmostEqual(xpts.prob_at_least(9.0, 10, 1e9),
                               float(stats.poisson.sf(9, 9.0)), places=5)

    def test_over_dispersion_fattens_the_tail_below_the_threshold(self):
        """A player averaging under the threshold reaches it more often in a
        noisier count -- the reason DefCon is not modelled as a Poisson."""
        self.assertGreater(xpts.prob_at_least(6.0, 10, 3.0),
                           xpts.prob_at_least(6.0, 10, 1e9))


class TestTeamModelSynthetic(unittest.TestCase):
    """The team fit recovers who attacks and who concedes."""

    def _league(self):
        teams = [1, 2, 3, 4]
        # Team 1 scores freely; team 4 concedes freely.
        strength = {1: 2.4, 2: 1.2, 3: 1.2, 4: 0.8}
        leak = {1: 0.8, 2: 1.0, 3: 1.0, 4: 1.8}
        fixtures, summaries = [], {}
        start = datetime(2026, 8, 15, tzinfo=timezone.utc)
        fid = 0
        for round_ in range(6):
            for home in teams:
                for away in teams:
                    if home == away or (home + away + round_) % 3:
                        continue
                    fid += 1
                    hx = strength[home] * leak[away] * 1.1
                    ax = strength[away] * leak[home] * 0.9
                    fixtures.append({
                        "id": fid, "event": round_ + 1, "team_h": home, "team_a": away,
                        "team_h_score": round(hx), "team_a_score": round(ax),
                        "finished": True,
                        "kickoff_time": (start + timedelta(days=7 * round_)).isoformat(),
                    })
                    summaries[fid] = {"history": [
                        {"fixture": fid, "was_home": True, "expected_goals": str(hx)},
                        {"fixture": fid, "was_home": False, "expected_goals": str(ax)},
                    ]}
        return teams, fixtures, summaries

    def test_the_strong_attack_is_found(self):
        teams, fixtures, summaries = self._league()
        model = xpts.fit_team_model(fixtures, summaries, teams, ridge=0.5)
        self.assertEqual(max(model.attack, key=model.attack.get), 1)

    def test_the_leaky_defence_is_found(self):
        teams, fixtures, summaries = self._league()
        model = xpts.fit_team_model(fixtures, summaries, teams, ridge=0.5)
        self.assertEqual(max(model.defence, key=model.defence.get), 4)

    def test_home_advantage_is_positive_when_home_sides_score_more(self):
        teams, fixtures, summaries = self._league()
        model = xpts.fit_team_model(fixtures, summaries, teams, ridge=0.5)
        self.assertGreater(model.home, 0.0)

    def test_more_ridge_pulls_clubs_together(self):
        teams, fixtures, summaries = self._league()
        loose = xpts.fit_team_model(fixtures, summaries, teams, ridge=0.1)
        tight = xpts.fit_team_model(fixtures, summaries, teams, ridge=50.0)
        self.assertLess(np.std(list(tight.attack.values())),
                        np.std(list(loose.attack.values())))

    def test_too_few_matches_gives_no_model(self):
        teams, fixtures, summaries = self._league()
        self.assertIsNone(xpts.fit_team_model(fixtures[:2], summaries, teams))

    def test_baselines_strip_the_opponent(self):
        teams, fixtures, summaries = self._league()
        model = xpts.fit_team_model(fixtures, summaries, teams)
        self.assertAlmostEqual(
            model.baseline_for(1),
            math.exp(model.mu + model.home / 2 + model.attack[1]))


class TestTeamModelLive(unittest.TestCase):
    """The claims the default model rests on, checked on this season."""

    @classmethod
    def setUpClass(cls):
        cls.bootstrap, cls.fixtures, cls.summaries = _live()
        cls.teams = [t["id"] for t in cls.bootstrap["teams"]]
        cls.played = max((m.get("round") or 0) for s in cls.summaries.values()
                         for m in s.get("history") or []) if cls.summaries else 0
        if cls.played < 6:
            raise unittest.SkipTest("not enough of the season played")

    def test_it_predicts_next_gameweek_goals_better_than_assuming_average(self):
        model_nll, flat_nll = [], []
        for cutoff in range(4, self.played):
            summaries, fixtures = backtest.rewind(self.summaries, self.fixtures, cutoff)
            model = xpts.fit_team_model(fixtures, summaries, self.teams)
            past = [g for f in fixtures if f.get("finished")
                    for g in (f["team_h_score"], f["team_a_score"])]
            flat = statistics.mean(past)
            for f in self.fixtures:
                if f.get("event") != cutoff + 1 or not f.get("finished"):
                    continue
                home, away = model.goals(f["team_h"], f["team_a"], True)
                for lam, goals in ((home, f["team_h_score"]), (away, f["team_a_score"])):
                    model_nll.append(lam - goals * math.log(lam))
                    flat_nll.append(flat - goals * math.log(flat))
        self.assertLess(statistics.mean(model_nll), statistics.mean(flat_nll))

    def test_club_strength_is_counted_once(self):
        """Against an average fixture list a club's attack factor averages 1.

        Regression: the old multiplier divided by the league average, so a
        strong club's attackers were boosted in every fixture on top of the
        rate they had earned at that club.
        """
        scorer = xpts.ComponentScorer(self.bootstrap, self.fixtures, self.summaries)
        for team in self.teams:
            factors = []
            for opp in self.teams:
                if opp == team:
                    continue
                for home in (True, False):
                    fx = scoring.TeamFixture(0, opp, home, 3)
                    factors.append(scorer._fixture_factors(team, fx)["att"])
            self.assertAlmostEqual(statistics.mean(factors), 1.0, delta=0.06)

    def test_clean_sheet_calibration_matches_the_observed_rate(self):
        scorer = xpts.ComponentScorer(self.bootstrap, self.fixtures, self.summaries)
        model, scale = scorer.team_model, scorer.clean_sheet_scale
        predicted, observed = [], []
        for f in self.fixtures:
            if not f.get("finished"):
                continue
            _, home_against = model.goals(f["team_h"], f["team_a"], True)
            _, away_against = model.goals(f["team_a"], f["team_h"], False)
            predicted += [math.exp(-scale * home_against), math.exp(-scale * away_against)]
            observed += [f["team_a_score"] == 0, f["team_h_score"] == 0]
        self.assertAlmostEqual(statistics.mean(predicted), statistics.mean(observed), delta=0.01)


class TestConversion(unittest.TestCase):
    """FPL's goals and assists against the expected-stats feed."""

    @classmethod
    def setUpClass(cls):
        bootstrap, fixtures, summaries = _live()
        cls.scorer = xpts.ComponentScorer(bootstrap, fixtures, summaries)

    def test_forwards_are_credited_with_far_more_assists_than_xa(self):
        self.assertGreater(self.scorer.conversion[("assists", 4)], 1.5)

    def test_defenders_score_below_their_xg(self):
        self.assertLess(self.scorer.conversion[("goals", 2)], 1.0)

    def test_midfield_finishing_is_close_to_par(self):
        self.assertAlmostEqual(self.scorer.conversion[("goals", 3)], 1.0, delta=0.15)


class TestMinutesModel(unittest.TestCase):
    """Start probability comes from recent selection, not ownership."""

    @classmethod
    def setUpClass(cls):
        cls.bootstrap, cls.fixtures, cls.summaries = _live()
        cls.scorer = xpts.ComponentScorer(cls.bootstrap, cls.fixtures, cls.summaries)
        cls.defender = next(p for p in cls.bootstrap["elements"]
                            if p["element_type"] == 2 and p["now_cost"] >= 50)

    def _with_history(self, minutes, starts=None, yellows=(), reds=(), **player_fields):
        """A defender with a synthetic season, one match a week from 16 Aug.

        ``yellows`` and ``reds`` are the positions of matches with a card.
        """
        starts = starts if starts is not None else [1 if m >= 45 else 0 for m in minutes]
        history = [{"round": i + 1, "minutes": m, "starts": s, "kickoff_time": _week(i),
                    "yellow_cards": 1 if i in yellows else 0,
                    "red_cards": 1 if i in reds else 0}
                   for i, (m, s) in enumerate(zip(minutes, starts))]
        player = dict(self.defender, status="a", news="", news_added=None, **player_fields)
        self.scorer.summaries[player["id"]] = {"history": history, "history_past": []}
        return player, history

    def _p_start(self, player, history):
        self.scorer.summaries[player["id"]] = {"history": history, "history_past": []}
        return self.scorer.minutes_model(player).p_start

    def tearDown(self):
        self.scorer.summaries[self.defender["id"]] = self.summaries[self.defender["id"]]

    def test_an_ever_present_starter_is_near_certain(self):
        player, _ = self._with_history([90] * 12)
        self.assertGreater(self.scorer.minutes_model(player).p_start, 0.9)

    def test_a_player_dropped_for_two_games_is_a_coin_flip_at_best(self):
        player, _ = self._with_history([90] * 10 + [0, 0], starts=[1] * 10 + [0, 0])
        self.assertLess(self.scorer.minutes_model(player).p_start, 0.5)

    def test_ownership_does_not_move_it(self):
        """Regression: an ownership floor kept a dropped, popular player starting."""
        player, _ = self._with_history([90] * 10 + [0, 0], starts=[1] * 10 + [0, 0])
        popular = dict(player, selected_by_percent="60.0")
        unknown = dict(player, selected_by_percent="0.5")
        self.assertAlmostEqual(self.scorer.minutes_model(popular).p_start,
                               self.scorer.minutes_model(unknown).p_start)

    # -- bans ---------------------------------------------------------------- #

    def test_a_ban_is_not_read_as_being_dropped(self):
        """Regression: Bogle's ban for a fifth booking halved his start chance."""
        minutes = [90] * 11 + [0]
        dropped, history = self._with_history(minutes)
        dropped_p = self.scorer.minutes_model(dropped).p_start
        banned, history = self._with_history(minutes, yellows=(2, 4, 6, 8, 10))
        banned_p = self.scorer.minutes_model(banned).p_start
        self.assertEqual(xpts.suspension_blanks(history), {11})
        self.assertGreater(banned_p, dropped_p + 0.15)
        self.assertGreater(banned_p, 0.7)

    def test_a_ban_counts_for_less_than_a_benching_but_not_nothing(self):
        """A player back from a ban starts less often than before it."""
        banned, history = self._with_history([90] * 11 + [0], yellows=(2, 4, 6, 8, 10))
        with_ban = self.scorer.minutes_model(banned).p_start
        as_benching = self._p_start(banned, [dict(m, yellow_cards=0) for m in history])
        as_never_missed = self._p_start(banned, history[:-1])
        self.assertLess(as_benching, with_ban)
        self.assertLess(with_ban, as_never_missed)

    def test_a_fifth_booking_after_the_nineteenth_gameweek_costs_nothing(self):
        _, history = self._with_history([90] * 21 + [0], yellows=(16, 17, 18, 19, 20))
        self.assertEqual(xpts.suspension_blanks(history), set())

    def test_a_tenth_booking_costs_two_matches(self):
        bookings = (1, 3, 5, 7, 9, 11, 13, 15, 17, 19)
        _, history = self._with_history([90] * 10 + [0] + [90] * 9 + [0, 0, 0],
                                        yellows=bookings)
        self.assertEqual(xpts.suspension_blanks(history), {10, 20, 21})

    def test_a_red_card_excuses_at_most_three_blanks(self):
        _, history = self._with_history([90] * 6 + [0] * 5, reds=(5,))
        self.assertEqual(xpts.suspension_blanks(history), {6, 7, 8})

    def test_a_ban_ends_when_he_plays_again(self):
        _, history = self._with_history([90] * 6 + [0, 90, 0], reds=(5,))
        self.assertEqual(xpts.suspension_blanks(history), {6})

    def test_an_overturned_red_excuses_nothing(self):
        _, history = self._with_history([90] * 6 + [90, 0], reds=(5,))
        self.assertEqual(xpts.suspension_blanks(history), set())

    # -- flags ---------------------------------------------------------------- #

    def test_blanks_after_a_flag_are_the_absence(self):
        """FPL stamps news when a flag is set, not when it is cleared."""
        minutes = [90] * 10 + [0, 0]
        plain, history = self._with_history(minutes)
        flagged_then_cleared = dict(plain, news_added=_week(9, days=2))
        self.assertEqual(xpts.flag_blanks(flagged_then_cleared, history), {10, 11})
        self.assertGreater(self.scorer.minutes_model(flagged_then_cleared).p_start,
                           self.scorer.minutes_model(plain).p_start + 0.15)

    def test_a_flag_he_played_through_excuses_nothing(self):
        minutes = [90] * 10 + [0, 0]
        player, history = self._with_history(minutes)
        knock = dict(player, news_added=_week(8, days=2))
        self.assertEqual(xpts.flag_blanks(knock, history), set())
        self.assertAlmostEqual(self.scorer.minutes_model(knock).p_start,
                               self.scorer.minutes_model(player).p_start)

    def test_an_update_part_way_through_excuses_a_regulars_earlier_blanks(self):
        regular, history = self._with_history([90] * 8 + [0, 0, 90])
        updated = dict(regular, news_added=_week(9, days=3))
        self.assertEqual(xpts.flag_blanks(updated, history), {8, 9})

    def test_a_squad_players_blanks_before_a_flag_still_count(self):
        squad, history = self._with_history([20, 0, 15, 0, 25, 0, 0, 0, 30])
        updated = dict(squad, news_added=_week(7, days=3))
        self.assertEqual(xpts.flag_blanks(updated, history), set())

    def test_a_cleared_flag_excuses_three_blanks_at_most(self):
        """Regression: an old flag turned a fit, unpicked player into a starter."""
        player, history = self._with_history([90] * 5 + [0] * 8)
        cleared = dict(player, news_added=_week(4, days=2))
        self.assertEqual(xpts.flag_blanks(cleared, history), {5, 6, 7})
        still_out = dict(cleared, status="i", news="Knee injury - Unknown return date")
        self.assertEqual(xpts.flag_blanks(still_out, history), set(range(5, 13)))

    def test_a_flag_still_showing_is_read_the_same_way(self):
        """Start chance is conditional on being fit; the flag itself is availability."""
        player, history = self._with_history([90] * 10 + [0, 0])
        doubtful = dict(player, status="d", news="Knock - 75% chance of playing",
                        news_added=_week(9, days=2))
        self.assertGreater(self.scorer.minutes_model(doubtful).p_start,
                           self.scorer.minutes_model(player).p_start + 0.15)

    def test_news_from_last_season_excuses_nothing(self):
        player, history = self._with_history([0, 0] + [90] * 10)
        stale = dict(player, news_added="2026-05-20T10:00:00Z")
        self.assertEqual(xpts.flag_blanks(stale, history), set())

    def test_rotation_share_counts_other_regulars_left_out(self):
        """The share is about the club's other regulars, never the player himself."""
        shares = []
        for player in self.bootstrap["elements"]:
            for match in (self.summaries.get(player["id"]) or {}).get("history") or []:
                share = self.scorer._rotation_share(player["id"], match)
                self.assertGreaterEqual(share, 0.0)
                self.assertLessEqual(share, 1.0)
                shares.append(share)
        self.assertTrue(shares)
        # Most matches rest few regulars; some rest many.
        self.assertLess(statistics.median(shares), 0.25)

    def test_rotation_forgiveness_raises_a_benched_regular(self):
        player = next(p for p in self.bootstrap["elements"]
                      if p["element_type"] in (2, 3)
                      and any(not m.get("starts") and self.scorer._rotation_share(p["id"], m) > 0.2
                              for m in ((self.summaries.get(p["id"]) or {}).get("history") or [])[-1:]))
        saved = xpts.ROTATION_FORGIVENESS
        try:
            xpts.ROTATION_FORGIVENESS = 0.0
            plain = self.scorer.minutes_model(player).p_start
            xpts.ROTATION_FORGIVENESS = 2.0
            forgiven = self.scorer.minutes_model(player).p_start
        finally:
            xpts.ROTATION_FORGIVENESS = saved
        self.assertGreater(forgiven, plain)

    def test_goalkeepers_do_not_come_off_the_bench(self):
        keeper = next(p for p in self.bootstrap["elements"] if p["element_type"] == 1)
        self.assertEqual(self.scorer.minutes_model(keeper).p_sub, 0.0)


class TestProjection(unittest.TestCase):
    """The projection is the sum of its parts, and the parts obey the rules."""

    @classmethod
    def setUpClass(cls):
        cls.bootstrap, cls.fixtures, cls.summaries = _live()
        cls.scorer = xpts.ComponentScorer(cls.bootstrap, cls.fixtures, cls.summaries)
        cls.gw = data.target_gameweek(cls.bootstrap)
        cls.projections = cls.scorer.project([cls.gw, cls.gw + 1])

    def test_components_sum_to_the_total(self):
        for projection in self.projections.values():
            self.assertAlmostEqual(sum(projection.components.values()),
                                   projection.expected_points, places=9)

    def test_forwards_earn_no_clean_sheet_points_and_keepers_no_defcon(self):
        for player in self.bootstrap["elements"]:
            components = self.projections[player["id"]].components
            if player["element_type"] == 4:
                self.assertEqual(components["clean_sheets"], 0.0)
            if player["element_type"] == 1:
                self.assertEqual(components["defcon"], 0.0)
            if player["element_type"] != 1:
                self.assertEqual(components["saves"], 0.0)

    def test_only_keepers_and_defenders_lose_points_for_goals_conceded(self):
        for player in self.bootstrap["elements"]:
            conceded = self.projections[player["id"]].components["conceded"]
            if player["element_type"] in (3, 4):
                self.assertEqual(conceded, 0.0)
            else:
                self.assertLessEqual(conceded, 0.0)

    def test_an_unavailable_player_scores_nothing(self):
        player = dict(next(p for p in self.bootstrap["elements"] if p["element_type"] == 3),
                      status="i", news="Injured", chance_of_playing_next_round=0)
        projection = self.scorer._project_player(player, [self.gw])
        self.assertEqual(projection.expected_points, 0.0)

    def test_regular_starters_project_sensibly(self):
        """A full-time starter should land between 1.5 and 12 points a week."""
        for player in self.bootstrap["elements"]:
            history = (self.summaries.get(player["id"]) or {}).get("history") or []
            if len(history) >= 6 and all((m.get("minutes") or 0) >= 85 for m in history[-6:]) \
                    and player.get("status") == "a":
                per_week = self.projections[player["id"]].expected_points / 2
                self.assertGreater(per_week, 1.5, player["web_name"])
                self.assertLess(per_week, 12.0, player["web_name"])

    def test_later_gameweeks_are_discounted_for_uncertainty(self):
        """The same fixture is worth less the further away it is."""
        player = next(p for p in self.bootstrap["elements"]
                      if p["element_type"] == 3 and p.get("status") == "a"
                      and len(self.scorer.context.fixtures_for(p["team"], self.gw)) == 1)
        near = self.scorer._project_player(player, [self.gw]).expected_points
        saved = xpts.FUTURE_AVAILABILITY
        try:
            xpts.FUTURE_AVAILABILITY = 0.5
            far = self.scorer._project_player(player, [self.gw - 1, self.gw]).per_gameweek[self.gw]
        finally:
            xpts.FUTURE_AVAILABILITY = saved
        self.assertLess(far, near)


class TestBanRisk(unittest.TestCase):
    """A player one booking short of a ban may serve it inside the horizon."""

    @classmethod
    def setUpClass(cls):
        cls.bootstrap, cls.fixtures, cls.summaries = _live()
        cls.scorer = xpts.ComponentScorer(cls.bootstrap, cls.fixtures, cls.summaries)
        single = lambda p, gws: all(len(cls.scorer.context.fixtures_for(p["team"], g)) == 1 for g in gws)
        cls.player = next(p for p in cls.bootstrap["elements"] if p["element_type"] == 3
                          and single(p, (10, 11, 12, 20, 21, 22, 25, 26, 27)))

    def _project(self, yellows, gameweeks, bans=None):
        """Per-gameweek points after nine full matches with ``yellows`` bookings."""
        history = [{"round": i + 1, "minutes": 90, "starts": 1, "kickoff_time": _week(i),
                    "yellow_cards": 1 if i < yellows else 0, "red_cards": 0}
                   for i in range(max(9, yellows))]
        player = dict(self.player, status="a", news="", news_added=None,
                      chance_of_playing_next_round=None)
        saved_summary, saved_bans = self.scorer.summaries.get(player["id"]), xpts.YELLOW_CARD_BANS
        try:
            self.scorer.summaries[player["id"]] = {"history": history, "history_past": []}
            if bans is not None:
                xpts.YELLOW_CARD_BANS = bans
            return self.scorer._project_player(player, list(gameweeks)).per_gameweek
        finally:
            self.scorer.summaries[player["id"]] = saved_summary
            xpts.YELLOW_CARD_BANS = saved_bans

    def test_one_booking_short_discounts_the_matches_after_the_next(self):
        risky = self._project(4, (10, 11, 12))
        no_bans = self._project(4, (10, 11, 12), bans=())
        self.assertAlmostEqual(risky[10], no_bans[10])
        for gw in (11, 12):
            self.assertLess(risky[gw], no_bans[gw])
            # About the chance of one booking, not a wipe-out.
            self.assertGreater(risky[gw] / no_bans[gw], 0.6)

    def test_a_player_out_of_reach_of_a_ban_is_untouched(self):
        safe = self._project(1, (10, 11, 12))
        no_bans = self._project(1, (10, 11, 12), bans=())
        for gw in (10, 11, 12):
            self.assertAlmostEqual(safe[gw], no_bans[gw])

    def test_a_fifth_booking_after_the_nineteenth_gameweek_bans_nobody(self):
        late = self._project(4, (20, 21, 22))
        no_bans = self._project(4, (20, 21, 22), bans=())
        for gw in (20, 21, 22):
            self.assertAlmostEqual(late[gw], no_bans[gw])

    def test_a_tenth_booking_risks_two_matches(self):
        risky = self._project(9, (25, 26, 27))
        no_bans = self._project(9, (25, 26, 27), bans=())
        self.assertAlmostEqual(risky[25], no_bans[25])
        # A booking in GW25 bans him for 26 and 27, so 27 is discounted by at
        # least the same chance as 26 (and more, from a GW26 booking).
        self.assertLess(risky[26], no_bans[26])
        self.assertLessEqual(risky[27] / no_bans[27], risky[26] / no_bans[26] + 1e-9)

    def test_the_state_carries_a_ban_to_the_next_fixture_only(self):
        states = xpts.advance_bookings({(4, 0): 1.0}, 0.25, 18)
        self.assertAlmostEqual(states[(5, 1)], 0.25)
        self.assertAlmostEqual(states[(4, 0)], 0.75)
        served = xpts.advance_bookings(states, 0.25, 19)
        self.assertAlmostEqual(served[(5, 0)], 0.25)   # ban served, nothing new
        self.assertAlmostEqual(served[(5, 1)], 0.75 * 0.25)


class TestAgainstTheOldModel(unittest.TestCase):
    """Why the component model is the default, asserted on live data."""

    @classmethod
    def setUpClass(cls):
        cls.bootstrap, cls.fixtures, cls.summaries = _live()
        played = max((m.get("round") or 0) for s in cls.summaries.values()
                     for m in s.get("history") or []) if cls.summaries else 0
        if played < 8:
            raise unittest.SkipTest("not enough of the season played")
        cls.cutoffs = list(range(4, played))

    def _summary(self, model):
        return backtest.summarise(backtest.walk_forward(
            self.bootstrap, self.fixtures, self.summaries,
            backtest.model_predictor(model), self.cutoffs, horizon=1))

    def test_its_top_picks_outscore_the_old_model(self):
        self.assertGreater(self._summary("xpts")["edge"], self._summary("bayes")["edge"])

    def test_it_is_better_calibrated(self):
        new, old = self._summary("xpts"), self._summary("bayes")
        self.assertLess(abs(new["slope"] - 1.0), abs(old["slope"] - 1.0))
        self.assertLess(abs(new["top_decile_excess"]), abs(old["top_decile_excess"]))
