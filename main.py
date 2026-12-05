#!/usr/bin/env python3
"""Fantasy Premier League team optimizer — command-line interface.

Fetches FPL data, projects points for every player, solves for the optimal
squad, and — if you supply your team ID — ranks transfer plans against the
squad you already own and flags any chip worth considering.

Examples:
    python main.py
    python main.py --team-id 1234567
    python main.py --team-id 1234567 --horizon 5 --free-transfers 2
    python main.py --refresh --model bayes
    python main.py --lock Haaland --ban Gabriel

Run ``python main.py --help`` for the full option list.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from pathlib import Path

from fpl import chips as chips_module
from fpl import dixon_coles
from fpl import data, optimizer, planner, scoring, server, transfers, visualize

console = Console()

#: Status codes to a short human label, for the availability column.
STATUS_LABELS = {
    "a": "",
    "d": "doubt",
    "i": "injured",
    "s": "susp",
    "u": "unavail",
    "n": "inelig",
}


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fpl-optimizer",
        description="Suggest an optimal FPL squad, transfers and chip usage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--team-id", type=int, default=os.environ.get("FPL_TEAM_ID"),
        help="Your FPL team ID (the number in your /entry/<id>/ URL). "
             "Falls back to the FPL_TEAM_ID environment variable. Without it, "
             "transfer suggestions are skipped.",
    )
    parser.add_argument(
        "--gameweek", type=int, default=None,
        help="Gameweek to optimise for. Defaults to the next one.",
    )
    parser.add_argument(
        "--horizon", type=int, default=1,
        help="How many gameweeks to project over. Longer horizons favour "
             "players with good fixture runs.",
    )
    parser.add_argument(
        "--model", choices=["auto", "xpts", "bayes", "ep_next", "blended"], default="auto",
        help="Predicted-points model. 'auto' is the component model (xpts) "
             "whenever player history is available.",
    )
    parser.add_argument(
        "--free-transfers", type=int, default=1,
        help="Free transfers available this gameweek (1-5).",
    )
    parser.add_argument(
        "--max-transfers", type=int, default=transfers.DEFAULT_MAX_TRANSFERS,
        help="Largest transfer plan to evaluate.",
    )
    parser.add_argument(
        "--budget", type=float, default=None,
        help="Override the squad budget in millions, e.g. 100.0.",
    )
    parser.add_argument(
        "--lock", action="append", default=[], metavar="PLAYER",
        help="Force a player into the squad. Name or ID. Repeatable.",
    )
    parser.add_argument(
        "--ban", action="append", default=[], metavar="PLAYER",
        help="Exclude a player from the squad. Name or ID. Repeatable.",
    )
    parser.add_argument(
        "--max-ownership", type=float, default=None, metavar="PCT",
        help="Only pick players owned by fewer than this percentage of "
             "managers. Builds a differential squad. Costs expected points — "
             "it discards good players purely for being popular.",
    )
    parser.add_argument(
        "--min-availability", type=float, default=0.0,
        help="Exclude players below this availability, 0.0-1.0. Use 1.0 to "
             "avoid every doubtful player.",
    )
    parser.add_argument(
        "--plan", nargs="?", type=int, const=5, default=None, metavar="N",
        help="Plan transfers across the next N gameweeks at once, instead of "
             "optimising this week in isolation. Requires --team-id. "
             "Defaults to 5 gameweeks.",
    )
    parser.add_argument(
        "--serve", nargs="?", type=int, const=8000, default=None,
        metavar="PORT",
        help="Open an interactive pitch in your browser where you can click "
             "players to swap out and have the squad re-optimised around your "
             "choices. Defaults to port 8000.",
    )
    parser.add_argument(
        "--replace", action="append", default=[], metavar="PLAYER",
        help="Swap this player out of the suggested squad and re-optimise "
             "around the rest. Name or ID. Repeatable.",
    )
    parser.add_argument(
        "--html", metavar="PATH", default=None,
        help="Also write the suggested squad to an HTML pitch view at PATH, "
             "which you can open in any browser.",
    )
    parser.add_argument(
        "--explain", action="append", default=[], metavar="PLAYER",
        help="Print where a player's projection comes from, component by "
             "component (minutes, goals, clean sheets, DefCon, ...). Name or "
             "ID. Repeatable.",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Force a re-fetch of all cached API data.",
    )
    parser.add_argument(
        "--no-history", action="store_true",
        help="Skip per-player history (590 requests). Falls back to the weaker "
             "ep_next model.",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging.",
    )
    return parser


def resolve_player(token: str, players: dict[int, dict]) -> int:
    """Resolve a CLI name or ID token to a player ID.

    Matching is case-insensitive against ``web_name`` first, then against the
    full name, and finally as a numeric ID.

    Raises:
        SystemExit: if the token matches no player, or is ambiguous.
    """
    if token.isdigit() and int(token) in players:
        return int(token)

    needle = token.casefold()
    exact = [p for p in players.values() if p["web_name"].casefold() == needle]
    if len(exact) == 1:
        return exact[0]["id"]

    partial = [
        p for p in players.values()
        if needle in p["web_name"].casefold()
        or needle in f"{p['first_name']} {p['second_name']}".casefold()
    ]
    if len(partial) == 1:
        return partial[0]["id"]
    if not partial:
        console.print(f"[red]No player matches {token!r}.[/red]")
        raise SystemExit(2)

    names = ", ".join(sorted(p["web_name"] for p in partial)[:10])
    console.print(f"[red]{token!r} is ambiguous — matches: {names}[/red]")
    raise SystemExit(2)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def render_squad(selection: optimizer.SquadSelection, bootstrap: dict,
                 projections: dict[int, scoring.Projection],
                 title: str) -> Table:
    """Render a squad as a rich table, starters above bench.

    The columns adapt to what the model can actually produce. Pre-season the
    useful signals are ownership and set-piece duty; once the Dixon-Coles
    results model is live, clean-sheet probability and expected goal
    involvement replace the set-piece marker, since role information has by
    then been superseded by observed results.
    """
    rows = optimizer.describe_selection(selection, bootstrap, projections)
    has_results_model = any(
        projections.get(row["id"]) is not None
        and projections[row["id"]].clean_sheet_probability is not None
        for row in rows
    )

    table = Table(title=title, title_style="bold", header_style="bold cyan",
                  show_lines=False, padding=(0, 1))
    table.add_column("Role", style="dim", width=6)
    table.add_column("Player", width=14, no_wrap=True)
    table.add_column("Pos", width=3)
    table.add_column("Club", width=4)
    table.add_column("Price", justify="right", width=6)
    table.add_column("xPts", justify="right", width=5)
    table.add_column("Own%", justify="right", width=4)
    if has_results_model:
        table.add_column("CS%", justify="right", width=4)
        table.add_column("xGI", justify="right", width=4)
    else:
        table.add_column("SP", justify="center", width=2)

    for index, row in enumerate(rows):
        is_bench = row["role"] == "Bench"
        if is_bench and index and rows[index - 1]["role"] != "Bench":
            table.add_section()

        if "(C)" in row["role"]:
            role_text = Text("XI(C)", style="bold green")
        elif "(V)" in row["role"]:
            role_text = Text("XI(V)", style="green")
        elif is_bench:
            role_text = Text("Bench")
        else:
            role_text = Text("XI")

        flag = STATUS_LABELS.get(row["status"], "")
        name = row["name"][:12] + (" !" if flag else "")

        cells = [
            role_text,
            name,
            row["position"],
            row["team"],
            f"£{row['price']:.1f}m",
            f"{row['predicted']:.2f}",
            f"{row['ownership']:.0f}",
        ]
        projection = projections.get(row["id"])
        if has_results_model:
            clean_sheet = projection.clean_sheet_probability if projection else None
            involvement = projection.expected_goal_involvement if projection else None
            cells.append(f"{clean_sheet * 100:.0f}" if clean_sheet is not None else "-")
            cells.append(f"{involvement:.2f}"[:4] if involvement is not None else "-")
        else:
            cells.append(row["set_piece"])

        table.add_row(*cells, style="dim" if is_bench else None)
    return table


def render_transfer_plans(plans, bootstrap: dict, free_transfers: int) -> Table:
    """Render candidate transfer plans ranked by net gain."""
    table = Table(title="Transfer plans (ranked by net points gain)",
                  title_style="bold", header_style="bold cyan")
    table.add_column("#", justify="right", width=3)
    table.add_column("Moves", width=44)
    table.add_column("Gross", justify="right", width=7)
    table.add_column("Hit", justify="right", width=6)
    table.add_column("Net", justify="right", width=7)

    for plan in plans[:6]:
        if plan.n_transfers == 0:
            moves = "[dim]No transfers (roll)[/dim]"
        else:
            moves = "\n".join(
                f"{m.out_name[:14]} → {m.in_name[:14]} "
                f"([dim]£{m.out_price:.1f}m→£{m.in_price:.1f}m[/dim])"
                for m in plan.moves
            )
        net_style = "green" if plan.net_gain > 0 else "dim"
        table.add_row(
            str(plan.n_transfers),
            moves,
            f"{plan.gross_gain:+.2f}",
            f"-{plan.hit_cost:.0f}" if plan.hit_cost else "—",
            f"[{net_style}]{plan.net_gain:+.2f}[/{net_style}]",
        )
    return table


def render_plan(path, bootstrap: dict) -> Table:
    """Render a multi-gameweek transfer path."""
    table = Table(title=f"Transfer plan — {len(path.gameweeks)} gameweeks",
                  title_style="bold", header_style="bold cyan", padding=(0, 1))
    table.add_column("GW", justify="right", width=3)
    table.add_column("FT", justify="right", width=2)
    table.add_column("Moves", width=34)
    table.add_column("Hit", justify="right", width=4)
    table.add_column("Captain", width=12)
    table.add_column("xPts", justify="right", width=6)

    for row in planner.describe_path(path, bootstrap):
        hit = f"-{row['hits']:.0f}" if row["hits"] else "—"
        moves = row["moves"]
        style = "dim" if moves == "—" else None
        table.add_row(
            str(row["gameweek"]),
            str(row["free"]),
            moves if moves != "—" else "[dim]roll the transfer[/dim]",
            hit,
            row["captain"][:12],
            f"{row['points']:.2f}",
            style=style,
        )
    return table


COMPONENT_LABELS = [
    ("appearance", "Appearance"), ("goals", "Goals"), ("assists", "Assists"),
    ("clean_sheets", "Clean sheets"), ("conceded", "Goals conceded"),
    ("saves", "Saves"), ("defcon", "Defensive contributions"),
    ("bonus", "Bonus"), ("cards", "Cards"), ("set_pieces", "Set-piece duty"),
]


def render_explanation(player: dict, projection, teams: dict[int, dict]) -> Table:
    """Break one player's projection into the scoring components behind it."""
    team = teams.get(player["team"], {}).get("short_name", "?")
    table = Table(
        title=(f"{player['web_name']} ({team}, £{player['now_cost'] / 10:.1f}m): "
               f"{projection.expected_points:.2f} projected"),
        title_style="bold",
    )
    table.add_column("Component")
    table.add_column("Points", justify="right")
    for key, label in COMPONENT_LABELS:
        value = projection.components.get(key)
        if value is None or abs(value) < 0.005:
            continue
        table.add_row(label, f"{value:+.2f}")
    table.add_row("[bold]Total[/bold]", f"[bold]{projection.expected_points:.2f}[/bold]")
    table.caption = (f"Expected minutes per fixture {projection.expected_minutes:.0f}, "
                     f"availability {projection.availability:.0%}")
    return table


def render_chips(flags) -> Table:
    """Render chip flags with their triggering metric."""
    table = Table(title="Chip flags", title_style="bold", header_style="bold cyan")
    table.add_column("Chip", width=15)
    table.add_column("Verdict", width=14)
    table.add_column("Reason")

    for flag in flags:
        if not flag.available:
            verdict = Text("unavailable", style="dim")
            reason = Text("Not playable this gameweek (already used, or outside "
                          "its window)", style="dim")
        elif flag.recommend:
            verdict = Text("CONSIDER", style="bold green")
            reason = Text(flag.reason)
        else:
            verdict = Text("hold", style="dim")
            reason = Text(flag.reason, style="dim")
        table.add_row(flag.label, verdict, reason)
    return table


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    # --- Fetch --------------------------------------------------------- #
    try:
        with console.status("Fetching FPL data..."):
            bootstrap = data.get_bootstrap(refresh=args.refresh)
            fixtures = data.get_fixtures(refresh=args.refresh)
    except data.FPLDataError as exc:
        console.print(f"[red]Could not reach the FPL API:[/red] {exc}")
        return 1

    players = data.player_lookup(bootstrap)
    state = data.get_game_state(bootstrap)
    gameweek = args.gameweek or data.target_gameweek(bootstrap)
    horizon = list(range(gameweek, min(gameweek + args.horizon, 39)))

    summaries: dict[int, dict] = {}
    if not args.no_history:
        with console.status("Loading player history...") as status:
            def progress(done: int, total: int) -> None:
                status.update(f"Loading player history... {done}/{total}")
            try:
                summaries = data.get_all_element_summaries(
                    list(players), refresh=args.refresh, progress_callback=progress,
                )
            except data.FPLDataError as exc:
                console.print(f"[yellow]Player history unavailable ({exc}); "
                              f"falling back to ep_next.[/yellow]")

    # --- Header -------------------------------------------------------- #
    shape = chips_module.gameweek_shape(bootstrap, fixtures, gameweek)
    season_note = (f"{state.finished_gws} gameweeks played"
                   if state.season_started else "pre-season, no gameweeks played")
    header = (
        f"[bold]Gameweek {gameweek}[/bold]  ·  {shape['fixtures']} fixtures "
        f"([{'yellow' if shape['label'] != 'normal' else 'green'}]{shape['label']}"
        f"[/])  ·  horizon {len(horizon)} GW\n"
        f"[dim]{season_note}[/dim]"
    )
    console.print(Panel(header, title="FPL Optimizer", border_style="blue"))

    if shape["label"] != "normal":
        teams = data.team_lookup(bootstrap)
        if shape["blank_teams"]:
            names = ", ".join(teams[t]["short_name"] for t in shape["blank_teams"])
            console.print(f"[yellow]Blank:[/yellow] no fixture for {names}")
        if shape["double_teams"]:
            names = ", ".join(teams[t]["short_name"] for t in shape["double_teams"])
            console.print(f"[yellow]Double:[/yellow] two fixtures for {names}")

    # --- Project ------------------------------------------------------- #
    scorer = scoring.build_scorer(bootstrap, fixtures, summaries, args.model)
    projections = scorer.project(horizon)
    sample = next(iter(projections.values()), None)
    console.print(f"[dim]Model: {sample.model if sample else scorer.name}[/dim]")

    if args.explain:
        teams = data.team_lookup(bootstrap)
        for token in args.explain:
            pid = resolve_player(token, players)
            projection = projections.get(pid)
            if projection is None:
                continue
            if not projection.components:
                console.print(f"[yellow]The {projection.model} model does not break "
                              f"projections into components; use --model xpts.[/yellow]")
                break
            console.print(render_explanation(players[pid], projection, teams))

    finished = len(dixon_coles.finished_matches(fixtures))
    if finished < dixon_coles.MIN_MATCHES_TO_FIT:
        console.print(
            f"[dim]Results model: not fitted — {finished} finished matches, "
            f"needs {dixon_coles.MIN_MATCHES_TO_FIT}. "
            f"Using fixture difficulty instead.[/dim]\n"
        )
    else:
        console.print("")

    locked = [resolve_player(t, players) for t in args.lock]
    banned = [resolve_player(t, players) for t in args.ban]

    if args.max_ownership is not None:
        popular = [pid for pid, p in players.items()
                   if float(p.get("selected_by_percent") or 0) >= args.max_ownership
                   and pid not in locked]
        banned.extend(popular)
        console.print(
            f"[yellow]Differential mode:[/yellow] excluding {len(popular)} players "
            f"owned by {args.max_ownership}%+ of managers. "
            f"[dim]This deliberately gives up expected points.[/dim]\n"
        )
    budget = int(round(args.budget * 10)) if args.budget else None

    # --- Optimal squad ------------------------------------------------- #
    try:
        with console.status("Solving for the optimal squad..."):
            ideal = optimizer.optimize_squad(
                bootstrap, projections, budget=budget,
                locked=locked, banned=banned,
                min_availability=args.min_availability,
            )
    except optimizer.OptimizerError as exc:
        console.print(f"[red]Optimizer failed:[/red] {exc}")
        return 1

    baseline = ideal
    replaced = [resolve_player(t, players) for t in args.replace]
    if replaced:
        missing = [p for p in replaced if p not in set(ideal.squad_ids)]
        for pid in missing:
            console.print(
                f"[yellow]{players[pid]['web_name']} is not in the suggested "
                f"squad; excluding them anyway.[/yellow]"
            )
        try:
            with console.status("Re-optimising around your choices..."):
                ideal = optimizer.optimize_squad(
                    bootstrap, projections, budget=budget,
                    locked=[p for p in ideal.squad_ids if p not in set(replaced)],
                    banned=banned + replaced,
                    min_availability=args.min_availability,
                )
        except optimizer.OptimizerError as exc:
            console.print(
                f"[red]No valid squad with those players removed:[/red] {exc}\n"
                f"[dim]Try removing fewer at once, or freeing a locked player.[/dim]"
            )
            return 1

        console.print(render_squad(ideal, bootstrap, projections,
                                   "Squad after your replacements"))
        # Pair by position so the list reads naturally (GK with GK, and so on)
        # rather than by arbitrary player ID.
        def by_position(pid: int) -> tuple[int, int]:
            return (players[pid]["element_type"], pid)

        out = sorted(set(baseline.squad_ids) - set(ideal.squad_ids), key=by_position)
        into = sorted(set(ideal.squad_ids) - set(baseline.squad_ids), key=by_position)
        for gone, arrived in zip(out, into):
            console.print(f"  [dim]{players[gone]['web_name']}[/dim] → "
                          f"[bold]{players[arrived]['web_name']}[/bold]")
        difference = ideal.predicted_points - baseline.predicted_points
        colour = "green" if difference >= 0 else "yellow"
        console.print(
            f"Projected [bold {colour}]{difference:+.2f}[/bold {colour}] "
            f"against the original suggestion.\n"
        )
    else:
        console.print(render_squad(ideal, bootstrap, projections,
                                   "Optimal squad (from scratch)"))
    console.print(
        f"Cost [bold]£{ideal.total_cost / 10:.1f}m[/bold]  ·  "
        f"formation [bold]{ideal.formation}[/bold]  ·  "
        f"projected [bold green]{ideal.predicted_points:.2f}[/bold green] pts "
        f"[dim](captain doubled)[/dim]\n"
    )

    # --- Transfers ----------------------------------------------------- #
    plans = None
    current = None
    if args.team_id:
        source_gw = gameweek - 1 if not state.season_started else (state.current_gw or gameweek)
        try:
            with console.status(f"Fetching your squad (team {args.team_id})..."):
                picks = data.get_entry_picks(int(args.team_id), max(source_gw, 1),
                                             refresh=args.refresh)
            current = transfers.parse_picks(picks, max(source_gw, 1))
        except data.FPLDataError as exc:
            console.print(
                f"[yellow]Could not load squad for team {args.team_id}: {exc}[/yellow]\n"
                f"[dim]Before the season starts there is no squad to read, and "
                f"unknown team IDs return 404. Transfer suggestions skipped.[/dim]\n"
            )

        if current:
            positions = data.position_lookup(bootstrap)
            owned = [p for p in current.player_ids if p in players]
            try:
                mine = optimizer.pick_starting_xi(owned, players, projections, positions)
                console.print(render_squad(mine, bootstrap, projections,
                                           f"Your squad (as at GW{current.gameweek})"))
                console.print(
                    f"Bank [bold]£{current.bank / 10:.1f}m[/bold]  ·  "
                    f"projected [bold]{mine.predicted_points:.2f}[/bold] pts\n"
                )
            except optimizer.OptimizerError as exc:
                console.print(f"[yellow]Could not read your squad: {exc}[/yellow]")

            with console.status("Evaluating transfer plans..."):
                plans = transfers.evaluate_transfer_plans(
                    bootstrap, projections, current,
                    free_transfers=args.free_transfers,
                    max_transfers=args.max_transfers,
                    locked=locked, banned=banned,
                )
            console.print(render_transfer_plans(plans, bootstrap, args.free_transfers))
            console.print(Panel(transfers.recommend(plans, args.free_transfers),
                                border_style="green", title="Recommendation"))
    else:
        console.print(
            "[dim]No team ID supplied — pass --team-id or set FPL_TEAM_ID to get "
            "transfer suggestions for your own squad.[/dim]\n"
        )

    # --- Chips --------------------------------------------------------- #
    chip_selection = ideal
    rebuild_gain = None
    suggested = 0
    if plans:
        best = transfers.best_plan(plans)
        chip_selection = best.selection
        suggested = len(ideal.squad_ids) - len(set(ideal.squad_ids) & set(current.player_ids))
        rebuild_gain = ideal.predicted_points - best.baseline_points

    flags = chips_module.evaluate_chips(
        bootstrap, fixtures, projections, chip_selection, gameweek,
        chips_used=current.chips_used if current else (),
        rebuild_gain=rebuild_gain,
        suggested_transfers=suggested,
    )
    console.print(render_chips(flags))

    if args.plan is not None:
        if not current:
            console.print(
                "[yellow]Transfer planning needs your current squad — pass "
                "--team-id (and note that no squad exists before GW1 is "
                "played).[/yellow]\n"
            )
        else:
            plan_gws = list(range(gameweek, min(gameweek + args.plan, 39)))
            plan_projections = scorer.project(plan_gws)
            owned_ids = [p for p in current.player_ids if p in players]
            prices = transfers.build_selling_prices(current, players)
            try:
                with console.status(
                        f"Planning {len(plan_gws)} gameweeks (this can take a "
                        f"minute)..."):
                    path = planner.plan_transfers(
                        bootstrap, plan_projections, owned_ids, plan_gws,
                        free_transfers=args.free_transfers,
                        bank=current.bank,
                        selling_prices=prices,
                        locked=locked, banned=banned,
                    )
            except optimizer.OptimizerError as exc:
                console.print(f"[red]Could not build a transfer plan:[/red] {exc}")
                return 1

            console.print(render_plan(path, bootstrap))
            console.print(
                f"Across {len(plan_gws)} gameweeks: "
                f"[bold]{path.total_points:.1f}[/bold] points, "
                f"[bold]-{path.total_hits:.0f}[/bold] in hits, "
                f"net [bold green]{path.net_points:.1f}[/bold green]"
            )
            if path.hit_time_limit:
                console.print(
                    "[yellow]The solver ran out of time — this is the best plan "
                    "found, not a proven optimum.[/yellow] "
                    "[dim]Try a shorter horizon for a guaranteed answer.[/dim]"
                )
            pool_note = (f"pruned to {path.pool_size} candidates"
                         if path.pruned else
                         f"all {path.pool_size} candidates considered")
            console.print(
                f"[dim]Solved in {path.solve_seconds:.0f}s, {pool_note}. "
                f"Prices are held fixed and chips are not planned — "
                f"see planner.py.[/dim]\n"
            )

    if args.serve is not None:
        deadline = next((e["deadline_time"] for e in bootstrap["events"]
                         if e["id"] == gameweek), None)

        # With a team ID the editor opens on *your* squad, so the changes it
        # shows are transfers you would actually make. Without one it opens on
        # the from-scratch optimum, which is the right default for planning a
        # new season or a wildcard.
        editor_baseline = ideal
        title = "Squad Editor"
        if current:
            owned_ids = [p for p in current.player_ids if p in players]
            try:
                editor_baseline = optimizer.pick_starting_xi(
                    owned_ids, players, projections, data.position_lookup(bootstrap))
                title = "My Squad"
            except optimizer.OptimizerError as exc:
                console.print(f"[yellow]Could not read your squad ({exc}); "
                              f"opening the optimal squad instead.[/yellow]")
                current = None

        editor = server.SquadEditor(
            bootstrap, projections, editor_baseline,
            visualize.PitchMeta(
                gameweek=gameweek,
                horizon=len(horizon),
                model=sample.model if sample else scorer.name,
                deadline=(deadline or "").replace("T", " ").replace("Z", " UTC") or None,
                gameweek_shape=shape["label"],
                title=title,
            ),
            budget=budget,
            min_availability=args.min_availability,
            owned=current,
            free_transfers=args.free_transfers,
        )
        console.print(
            f"\n[green]Squad editor running at[/green] "
            f"http://127.0.0.1:{args.serve}/\n"
            f"[dim]Click players to swap them out, then press Replace. "
            f"Ctrl-C to stop.[/dim]"
        )
        try:
            server.serve(editor, port=args.serve)
        except OSError as exc:
            console.print(f"[red]Could not start the server:[/red] {exc}")
            return 1
        console.print("[dim]Editor stopped.[/dim]")
        return 0

    if args.html:
        deadline = next((e["deadline_time"] for e in bootstrap["events"]
                         if e["id"] == gameweek), None)
        page = visualize.render_squad_html(
            ideal, bootstrap, projections,
            visualize.PitchMeta(
                gameweek=gameweek,
                horizon=len(horizon),
                model=sample.model if sample else scorer.name,
                deadline=(deadline or "").replace("T", " ").replace("Z", " UTC") or None,
                gameweek_shape=shape["label"],
                title="Suggested Squad",
            ),
        )
        path = Path(args.html)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
        console.print(f"\n[green]Pitch view written to[/green] {path}")

    console.print(
        "\n[dim]Projections are estimates, not predictions. See RULES.md for the "
        "rules this is built on and scoring.py for the model's known limits.[/dim]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
