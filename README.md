# FPL Team Optimizer

A Fantasy Premier League squad optimizer for the **2026/27** season. Fetches
live data from the public FPL API, projects points for every player, and solves
for the optimal squad using linear programming — then tells you which transfers
are worth making and whether a chip is worth playing.

Built against researched, cited rules — see **[RULES.md](RULES.md)**, which is
the source of truth for every constraint in the code.

---

## Quick start

```bash
git clone <your-repo-url> fpl-optimizer
cd fpl-optimizer

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py
```

First run fetches ~590 player histories and takes a minute or two. Everything is
cached to `data/cache/`, so subsequent runs are near-instant.

### Keeping data current during the transfer window

Squads change daily while the window is open — players leave, new signings are
added to the game, prices move. Two things keep you current:

**Cache expiry is automatic.** Prices and the player list refresh every 6 hours,
fixtures every 12, per-player season history daily. Just running the tool
normally picks up most changes.

**Force it when it matters** — before a deadline, or after a transfer you know
about:

```bash
python main.py --refresh
```

That re-fetches everything including all player histories, so it takes a minute
or two. For a quicker refresh of just prices and the player list, delete the one
cache file instead:

```bash
rm data/cache/bootstrap-static.json      # Windows: del data\cache\bootstrap-static.json
```

**Departed players are excluded automatically.** FPL marks anyone who has left
the league with `can_select: false`, and the model reads that directly, so they
project zero points and the optimizer will never suggest one. New signings
appear in the player list as soon as FPL adds them and are picked up on the next
refresh — with no Premier League history, they are projected from their price
and club strength until they have played (see the model section).

---

## Plugging in your team ID

Your team ID is the number in your FPL URL. Log in at
[fantasy.premierleague.com](https://fantasy.premierleague.com), click
**Pick Team** or **Points**, and read the address bar:

```
https://fantasy.premierleague.com/entry/1234567/event/1
                                        ^^^^^^^
                                        this is your team ID
```

Then either pass it per-run:

```bash
python main.py --team-id 1234567
```

…or set it once so you never have to type it again:

```bash
export FPL_TEAM_ID=1234567
python main.py
```

Without a team ID the tool still builds the optimal squad from scratch; it just
skips the transfer suggestions, since it has nothing to compare against.

> **Note:** squad data only exists once a gameweek has been played. Before the
> season starts, the API returns 404 for your picks and the tool will say so and
> carry on.

---

## What it does

```
python main.py --team-id 1234567 --horizon 5 --free-transfers 2
```

1. **Fetches** players, fixtures, and per-player multi-season history (cached).
2. **Projects** points for every player over your chosen horizon.
3. **Optimises** the best possible 15-man squad under budget, position and
   3-per-club constraints.
4. **Compares** it against your actual squad and ranks transfer plans by points
   gained *net of the −4 hit* per extra transfer.
5. **Flags** any chip worth considering this gameweek.

Output is a set of tables: optimal squad, your squad, a transfer ladder, and
chip verdicts.

### The transfer ladder

The most useful output. For each number of transfers, it shows the best plan and
what it nets you after hits:

```
  # │ Moves                                 │  Gross │  Hit │    Net
  1 │ Obi → Haaland                         │  +3.66 │   —  │  +3.66
  2 │ Stach → B.Fernandes, Obi → Haaland    │  +5.75 │  -4  │  +1.75
  3 │ …                                     │  +5.86 │  -8  │  -2.14
  0 │ No transfers (roll)                   │  +0.00 │   —  │  +0.00
```

Here the second transfer gains 2.09 gross but costs 4 — so one transfer wins.
That comparison is the whole point.

---

## Options

| Flag | Default | What it does |
|---|---|---|
| `--team-id` | `$FPL_TEAM_ID` | Your FPL team ID |
| `--gameweek` | next GW | Gameweek to optimise for |
| `--horizon` | `1` | Gameweeks to project over. Longer favours good fixture runs |
| `--model` | `auto` | `auto`, `bayes`, `ep_next`, or `blended` |
| `--free-transfers` | `1` | Free transfers you have (1–5) |
| `--max-transfers` | `4` | Largest transfer plan to evaluate |
| `--budget` | `100.0` | Override squad budget, in millions |
| `--lock` | — | Force a player in. Name or ID. Repeatable |
| `--ban` | — | Exclude a player. Repeatable |
| `--max-ownership` | — | Only pick players below this ownership %. Differential mode |
| `--min-availability` | `0.0` | Drop players below this fitness. `1.0` avoids all doubts |
| `--plan` | — | Plan N gameweeks at once (needs `--team-id`). Default 5 |
| `--serve` | — | Open an interactive pitch for swapping players (port 8000) |
| `--replace` | — | Swap a player out and re-optimise. Repeatable |
| `--html` | — | Also write an HTML pitch view to this path |
| `--refresh` | off | Force re-fetch of all cached data |
| `--no-history` | off | Skip the 590-request history sweep (weaker model) |

```bash
python main.py --lock Haaland --ban Gabriel --horizon 6
python main.py --refresh --min-availability 1.0
python main.py --max-ownership 15          # differential squad
```

### Editing the squad interactively

If you disagree with a pick, click it:

```bash
python main.py --serve
```

That opens a pitch in your browser where every player is clickable. Select the
ones you want gone, press **Replace**, and the squad is re-solved around your
choices — the players you kept stay put, the rejected ones are swapped for the
best legal alternatives, and a change list shows what moved and what it cost.

The click goes to a small local server that runs the **real optimizer**. That
round-trip is the point: a static page cannot run a mixed-integer solver, so a
purely client-side version could only offer precomputed swaps. Going through
the server means every suggestion is genuinely optimal under the same
constraints as the command line — one implementation of the logic, not two.

Rejections accumulate. Once you have said you don't want a player they stay out
until you press **Reset squad**, so the optimizer can't immediately re-sign
someone you just rejected.

**Pinning a player in.** The **Must include** panel does the opposite: search for
anyone, pin them, and the squad is rebuilt as the best legal team that contains
them. Pinned players carry a `PIN` marker on the pitch and a chip below; click
the chip to release them.

Note this re-solves the *whole* squad rather than swapping one slot. Forcing in a
£15.5m striker means the rest has to restructure to afford him, and locking the
other fourteen would usually be either infeasible or much worse. Pinning Haaland
into the current squad, for instance, shifts it to 3-4-3 and costs 0.12 projected
points — cheap, and you would not have known that without asking.

Pins and rejections are opposites of the same idea, so the newer instruction
wins: pinning someone you previously rejected clears the rejection, and
rejecting someone you previously pinned clears the pin.

**Opening on your own squad.** With `--team-id` the editor opens on *your*
team rather than the from-scratch optimum, so the changes it shows are transfers
you would actually make:

```bash
python main.py --serve --team-id 1234567 --free-transfers 2
```

A **Suggest transfers** button appears, which applies the best plan available
under your free-transfer count — respecting the −4 hits, unlike pinning and
replacing, which ignore them. Below the pitch, a ladder shows what each
additional transfer would buy you and what it costs, so the marginal decision is
visible rather than hidden inside a recommendation.

Without a team ID it opens on the optimal squad, which is the right default for
planning a new season or a wildcard.

**Team news** sits below the pitch: any flagged player in your squad first,
then the most-owned flagged players elsewhere, so you don't transfer into an
injury. It reads the same parsed news the model scores with, so the panel and
the projection can never disagree.

The server binds to `127.0.0.1` only and is meant for local use while you plan a
gameweek. It is not hardened for exposure to a network.

For the same thing without a browser:

```bash
python main.py --replace Haaland --replace Raya
```

### Planning several gameweeks at once

The weekly optimizer answers "what is the best squad this week". That is not how
FPL is actually played — the skill is in the sequence:

```bash
python main.py --team-id 1234567 --plan 5
```

This solves **one program across the whole horizon** rather than a chain of
greedy weekly decisions, so it can do things a weekly optimizer structurally
cannot:

```
 GW  FT  Moves                              Hit  Captain   xPts
  1   1  Calvert-Lewin → Haaland             —   Haaland  56.43
  2   1  Zubimendi → E.Le Fée                —   Haaland  55.38
  3   1  roll the transfer                   —   Haaland  55.69
  4   2  E.Le Fée → Rice · Watkins → C-Lewin —   Haaland  55.73
  5   1  Truffert → Guéhi                    —   Haaland  57.35
```

Note gameweek 3: it makes **no transfer at all**, banks it, and spends two in
gameweek 4 — taking zero hits across five weeks. A week-by-week optimizer takes
the best move available each week and never sees that.

Free transfers accumulate under the game's own rules (one per week, banked to
five, −4 beyond), modelled as a linear recursion inside the program.

Three simplifications, all deliberate and all reported in the output:

- **Prices are held fixed.** Modelling changes would make the budget depend on
  the plan itself, and the 50% sell-on fee halves a rise's value anyway.
  Players you already own count at their *selling* price for as long as you
  keep them, because that is what selling them would raise. Pricing them at
  list price hid £2.0m of one real squad's money, along with every plan that
  needed it.
- **Chips are not planned.** Wildcards and Free Hits change the transfer rules
  entirely, and the blank/double calendar is not knowable this far ahead.
  `chips.py` still flags them week to week.
- **The candidate pool is pruned, but only past seven gameweeks.** Solve times
  were measured, not assumed:

  | Horizon | Full pool (509) | Pruned (121) |
  |---|---|---|
  | 5 GW | 6s | 3s |
  | 6 GW | 27s | — |
  | 7 GW | 47s | — |
  | 8 GW | over 240s, no optimum | 38s |

  Cost climbs steeply between seven and eight gameweeks, so up to seven the
  planner uses **every** player and pruning would trade accuracy for a few
  seconds. Beyond that it prunes, and says so in the output.

- **A solve that runs out of time says so.** CBC reports its best incumbent as
  `Optimal` when it stops on the clock, so the status alone cannot tell a proven
  optimum from a truncated search — wall time is the only reliable signal. This
  matters: during testing, a truncated full-pool solve returned a *worse* plan
  than a pruned one while claiming optimality.

### Seeing the team on a pitch

Terminal tables are good for numbers but bad for *shape* — whether the defence
is three or five, which club you are stacked on, where the captaincy sits:

```bash
python main.py --html squad.html && open squad.html
```

That writes a self-contained HTML page laying the XI out in its actual
formation, with the bench below it. No build step, no server, works offline,
and it follows your system light/dark theme. Nothing to install.

There is no third-party site that takes this tool's output — to actually enter
the team you use [fantasy.premierleague.com](https://fantasy.premierleague.com)
and its Pick Team page.

The squad table's `Own%` column shows ownership and `SP` flags set-piece duty
(`P` penalties, `S` corners/free-kicks), so you can see at a glance how close to
the template a suggestion sits.

`--max-ownership` builds a deliberately differential squad. It costs expected
points by construction — it discards good players purely for being popular — so
it is a rank-variance tool, not a better squad. Use it when you need to catch up,
not when you are ahead.

---

## How the projection model works

The default model (`fpl/xpts.py`, `--model auto` or `--model xpts`) builds each
player's expected points per fixture from FPL's scoring table, one component at
a time:

| Component | Built from |
|---|---|
| Appearance | P(60+ min) × 2 + P(1–59 min) × 1 |
| Goals | xG/90 × position conversion × attack factor × minutes |
| Assists | xA/90 (70%) and actual FPL assists/90 (30%) × attack factor × minutes |
| Clean sheet | P(60+ min) × P(club concedes none) × points for the position |
| Goals conceded | −E[⌊goals against ÷ 2⌋] while starting (GK, DEF) |
| Saves | E[⌊saves ÷ 3⌋] from saves/90 and the opponent's attack (GK) |
| Defensive contributions | P(start) × P(CBIT ≥ 10 or CBIRT ≥ 12), negative binomial |
| Bonus | bonus/90 × a blend of the attack and clean-sheet factors × minutes |
| Cards | −(yellows + 3 × reds)/90 × minutes |

`python main.py --explain Haaland` prints this breakdown for any player.

**Minutes** are a start probability, minutes if starting and a chance of a
substitute appearance, from the player's recent matches with steep recency
weighting: the last two or three matches carry almost all the information.
Ownership plays no part: it lags role changes, and blending it in made start
predictions worse.

A match missed through a ban or an injury is not a manager's choice, so it
counts for a quarter of a benching rather than a full one:

- **Bans** are read from the card counts in every match row: a red card, or
  a fifth booking by gameweek 19, tenth by 32 or fifteenth at any point. The
  blanks straight after, up to the ban's length and only until he plays
  again, are the ban.
- **Injuries** are read from FPL's news stamp, which marks when a flag was
  raised or changed and is left alone when it clears. The blanks after it
  until he plays again are the absence, and so are the blanks just before an
  update if he was a regular. A cleared flag excuses three blanks at most,
  since nothing says when it cleared.
- **Bans ahead** are priced as well. A player a booking short of a threshold
  carries the chance of reaching it inside the horizon, from his card rate,
  and each later fixture is discounted by the chance he is suspended for it.
  The card rate is close to calibrated where it matters: the most card-prone
  eighth of players were given a 17.5% chance of a booking in their next
  match, and 17.8% were booked. Over three gameweeks it lifted the top-20
  edge from +1.32 to +1.41 and cut the top-tenth over-prediction from +0.25
  to +0.13.

Counting the absence as a full benching left players back from a ban with a
32% chance of starting when 53% did; ignoring it gave 63%; a quarter gives
45%. Back from a one-match ban, 7 of 10 started the next match; back from
three, 3 of 7.

**Team strength** is a log-linear model fitted on expected goals blended with
actual goals (80/20), with a ridge penalty and a ten-week half-life. Re-tested
after GW15, shorter memories that chase recent form (five, three or one and a
half weeks) predicted goals steadily worse, so form leads only as far as the
ten-week half-life lets it. Fitted on goals alone, the previous Dixon-Coles model predicted the next gameweek's goals
*worse than assuming every club is average*; this one beats both.
Attacking fixture factors compare a club's expected goals in a fixture with
**its own** average, not the league's, so a strong club's strength is counted
once — in the rate its players earned — rather than again in every fixture.

**Calibrations**, all fitted only on data available at the time:

- FPL's counting differs from the expected-stats feed, stably across four
  seasons: defenders score about 80% of their xG, and FPL credits forwards with
  about 2.2× their xA in assists (flick-ons, rebounds and penalties won). Each
  player's xG and xA are scaled by his position's ratio.
- A Poisson undercounts goalless matches, so clean-sheet probabilities are
  rescaled until they match the share of clean sheets actually kept.
- DefCon hit chances are rescaled so the model's hits match the observed hits.

Rates (xG, xA, bonus, saves, defensive actions, cards) shrink this season's
per-90 figure toward past seasons, whose weight is capped at 12 90s so they
cannot outvote the current one, and toward a price-based prior for the
position.

### The previous model

`--model bayes` keeps the original rate model, described below for reference.

**The problem:** FPL's own `ep_next` field saturates at 4.0. Pre-season, Haaland
(£15.5m) and Gabriel (£8.0m) both sit at the cap — it cannot rank the top of the
market at all. A squad built on it is legal but competitively worthless.

**The solution** (`scoring.py`, `BayesianRateScorer`):

```
points = availability
       × (projected_minutes / 90)
       × points_per_90
       × Σ over the club's fixtures: fixture_multiplier(difficulty)
```

- **`points_per_90`** is an empirical-Bayes estimate. A player's own
  recency-weighted historical rate (each season back counts half the previous
  one) is shrunk toward a **price-implied prior** in proportion to how little
  history they have. A four-season regular is trusted on their record; a
  half-season wonder is pulled toward what their price implies. Players with no
  Premier League history — promoted clubs, overseas signings — fall back
  entirely to the price prior, which is fitted per position by least squares.
- **Projected minutes** are worked in minutes-per-game space across every
  season of history, with three corrections that need more than one season to
  compute:
  - a **peak-capability floor**, because recency weighting *over*-weights a
    season lost to injury. A player with three full seasons and one blank is
    projected on the three, not the blank — the peak is discounted by age, so
    it fades without being erased;
  - **widened uncertainty for new signings** (detected via `team_join_date`),
    whose minutes were earned in a different squad. This pulls them toward the
    price-implied prior in whichever direction that lies: a proven starter who
    moves loses some certainty, an expensive signing who was a bit-part player
    elsewhere gains some;
  - **availability**, from FPL's injury and suspension flags.
- **Summing over actual fixtures** means blank gameweeks contribute zero and
  double gameweeks contribute both matches, automatically.

Two further signals matter most in the opening gameweeks, when history is
thinnest:

- **Set-piece duty.** Designated penalty takers get a points-per-90 premium
  derived from the base rate (the league awards ~0.13 penalties per team per
  match at ~78% conversion). Crucially this is scaled by how much the model is
  leaning on the prior: an established taker's past returns *already contain*
  their penalties, so they get almost none of it, while a new signing just
  handed the duty gets it in full. Corner and free-kick takers get a smaller
  creative premium.
- **Ownership**, applied as a **floor on expected minutes and never to the
  points rate.** Both restrictions are deliberate. High ownership is strong
  evidence a player is nailed — millions of managers have collectively checked
  the team news — but low ownership is weak evidence of anything, since
  differentials exist by definition. And feeding ownership into the *points*
  rate would just reproduce the crowd's opinion of quality and drag every squad
  toward the template. Into minutes, it captures the part the crowd genuinely
  knows: who starts.

  It is also **faded out at the cheap end**, because ownership means opposite
  things at opposite ends of the price range. A heavily-owned £12m midfielder is
  owned because managers expect him to start; a heavily-owned £4.0m keeper is
  bench fodder, held *because* he is cheap and often specifically so he never
  plays. Reading the second as evidence of nailed-on minutes put backup keepers
  in the starting XI until it was fixed.

Three models ship, and `auto` picks between them by season stage: pure
historical pre-season, then blending current-season evidence in as gameweeks
accumulate (equal weight at roughly GW6).

### The results model (Dixon-Coles)

Once enough of the season has been played, a simplified **Dixon-Coles** model is
fitted to actual scorelines and takes over from FPL's fixture-difficulty ratings.

Goals are Poisson with per-club attack and defence strengths plus a league-wide
home advantage:

```
lambda_home = exp(attack[home] + defence[away] + home_advantage)
lambda_away = exp(attack[away] + defence[home])
```

Dixon and Coles' addition over plain Poisson is the `tau` correction, which
reweights the four lowest scorelines (0-0, 1-0, 0-1, 1-1). That is not
incidental here — those are exactly the scorelines that decide clean sheets, so
it sharpens the quantity the model exists to produce. Matches are time-decayed
so recent form leads.

From the fit come the two outputs that matter:

- **Clean sheet probability**, read off the corrected score matrix (not
  `exp(-lambda)`, so it inherits the tau correction). Over a double gameweek it
  is the probability of a clean sheet in *at least one* fixture.
- **Expected goal involvement**, from the player's historical xG+xA per 90
  scaled by their club's expected goals in that specific fixture.

**It will not fit early, by design.** The model has 41 free parameters and a
gameweek supplies 20 goal observations, so an unpenalised fit after two
gameweeks produces nonsense — a club that wins 4-0 gets an attack strength
implying four goals every week. Three guards apply:

1. No fit at all below 20 finished matches; the CLI says so and falls back to
   fixture difficulty.
2. A fixed L2 penalty toward league average. Fixed rather than
   dataset-scaled, so it is self-correcting: it dominates a three-gameweek
   sample and fades over a season.
3. Even once fitted, output is blended against the fixture-difficulty baseline,
   reaching even weight at roughly six gameweeks.

**The double-counting guard.** The projection scales a player's *observed*
points-per-90, which already contains the clean sheets and goals they
historically earned. So the results model is used only to say how much better or
worse than average a given fixture is — its multipliers are normalised to 1.0
across the league — never to reconstruct points from scratch. There is a test
asserting exactly this.

Because the model cannot be fitted pre-season, it is validated against
**simulated seasons with known parameters**. Those tests caught two real bugs
that live data could not have: regularisation crushing every club toward
average, and `rho` pinning itself to its bound on noise.

### Player news

FPL publishes a short status line for flagged players. The structured fields
beside it (`status`, `chance_of_playing_next_round`) describe only the **next**
gameweek, so on their own a player due back in three days and one due back in
three months are indistinguishable — both simply "unavailable".

`news.py` parses the text to recover what those fields cannot say:

| News | What the model does |
|---|---|
| `Ankle injury - Expected back 23 Aug` | Zero until 23 Aug, then ramps back over two weeks |
| `Suspended until 6 Sep` | Zero until 6 Sep, then available |
| `Groin injury - Unknown return date` | Zero throughout — no date to count back from |
| `Has joined Getafe permanently` | Zero always |
| `Knock - 75% chance of playing` | 0.75, unless the item is over three weeks old |

Availability is therefore evaluated **per fixture**, not once per player. A
real example from the current data: Baleba is `status='i'` and due back 23
August — which is the day Brighton play their opening fixture. He scores 0.55
availability for that match, 0.78 by GW2 and 0.97 by GW3. Treating him as simply
"injured" would have written him out of the entire horizon.

The ramp exists because published return dates are optimistic: players coming
back are eased in off the bench, or miss the date altogether.

Two deliberate limits:

- **Unparseable news degrades to "no opinion"**, never to "available". An
  unrecognised string falls through to the structured fields.
- **Stale percentages are distrusted.** A "75% chance" that has not been
  revisited in three weeks is treated as a soft doubt rather than a precise
  figure.

### What is *not* read

Press-conference reporting, beat writers, and injury-news sites are **not**
consulted. Only FPL's own `news` field is parsed. Doing more would mean scraping
sources with no stable format and no guarantee of accuracy, and turning
free-text football reporting into a number is a much harder and less reliable
problem than it looks. The model tells you what FPL knows; the last hour before
a deadline is still yours to read.

### Swapping in your own model

Subclass `PlayerScorer` and implement one method:

```python
from fpl.scoring import PlayerScorer, Projection

class MyScorer(PlayerScorer):
    name = "my-model"

    def project(self, gameweeks):
        return {player_id: Projection(...) for ...}
```

Everything downstream consumes `Projection` objects and neither knows nor cares
which model produced them.

### Known limits

Stated plainly, because they bound how far to trust the output:

- Points-per-90 is treated as linear in minutes; appearance points are not
  (1 pt under 60 minutes, 2 at 60+), so cameo players are mildly overrated.
- Seasons before 2025/26 predate defensive contribution points and understate
  defenders and defensive midfielders. Recency weighting mitigates this.
- Bonus points are inherited through historical totals, not modelled from BPS —
  BPS prediction needs pre-match Opta data the free API doesn't expose.
- Selling prices default to current price. FPL's 50% sell-on fee means this
  slightly **overstates** your available funds; purchase prices are only on the
  authenticated endpoint, which this project doesn't use.
- The model does not know about managerial changes, tactical shifts, or the
  transfer window beyond what price already reflects.
- An established player who has only *just* inherited penalties gets a smaller
  set-piece bump than they deserve: historical set-piece orders are not exposed
  by the API, so a change of duty cannot be detected.
- **Nothing here predicts the literal starting XI.** No public data source gives
  confirmed line-ups before the deadline, and the API exposes only per-season
  aggregates for past years — not per-match records — so "did he start the last
  six games of last season" is not computable. The model estimates *expected
  minutes*, which is what a points projection needs, not a team sheet. Check the
  press conferences yourself.

---

## How good the projections are

Measured, not asserted:

```bash
python -m fpl.backtest
```

This rewinds the data to the end of each past gameweek — results, player
history, prices, ownership — projects forward, and scores the projection
against what happened. Figures for 2026/27, cutoffs gameweek 4–15 (4–13 for
three gameweeks ahead):

| Predicting the next gameweek | Rank correlation | Edge (pts/player/GW) | Top-tenth over-prediction |
|---|---|---|---|
| Rank by total points so far | 0.22 | +0.9 | — |
| Rank by minutes played | 0.23 | +0.7 | — |
| Previous model (`bayes`) | 0.35 | +1.6 | +0.61 |
| **Component model (default)** | 0.32 | **+1.8** | **−0.10** |

| Predicting the next three gameweeks | Rank correlation | Edge | Top-tenth over-prediction |
|---|---|---|---|
| Previous model (`bayes`) | 0.37 | +1.2 | +0.91 |
| **Component model (default)** | 0.36 | **+1.4** | **+0.13** |

*Edge* is how much the model's 20 highest-rated players outscored the average
regular starter. *Top-tenth over-prediction* is how far the players the model
rates highest fall short of their projection, per gameweek.

- **The component model picks better players and is honest about them.** Its
  favourites outscore the previous model's by a fifth of a point per player
  per gameweek, and the projection for those players is within a tenth of a
  point next week rather than overstated by six-tenths.
- **The previous model orders the whole player pool slightly better** (rank
  correlation 0.35 against 0.32). The difference sits mostly among fringe
  players nobody would pick. A 50/50 blend of the two keeps that ordering but
  gives back much of the calibration gain, so the default is the component
  model alone.
- **The signal is real but modest.** A single player's projection is
  typically off by three to four points over a few gameweeks. Differences
  between two plans smaller than about five points are not distinguishable.
- **Minutes are the largest error.** Confirmed line-ups are not in the API.
- **`ep_next` cannot be evaluated.** Its past values are not published, so any
  backtest of it reads hindsight.

The model was tuned on roughly 2,000 player-gameweeks from one season. That is
enough to reject bad settings, not enough to trust fine ones.

---

## Why the optimizer optimises the XI, not the squad

Only 11 players score in a normal gameweek. Maximising the sum over all 15 will
happily spend £30m on a strong bench. So the MILP carries **two binaries per
player** — "in squad" and "in starting XI" — and weights bench contribution down
to 12%. Captaincy is a third binary in the same program, so it's traded off
against selection rather than bolted on afterward.

All constraints are read from the game's own config at runtime, not hard-coded,
so they stay correct if FPL changes them.

---

## Project layout

```
fpl/
  data.py         API client: fetching, caching, retries, concurrency
  scoring.py      Predicted-points models (pluggable)
  dixon_coles.py  Poisson goals model: clean sheets and expected goals
  optimizer.py    MILP squad selection and starting-XI picker
  transfers.py    Transfer plan generation and ranking, net of hits
  chips.py        Chip heuristics and blank/double gameweek detection
  news.py         Parses FPL player news into per-fixture availability
  visualize.py    HTML pitch view of a squad
  server.py       Local server for the interactive squad editor
  planner.py      Multi-gameweek transfer planning (multi-period MILP)
  xpts.py         Component expected-points model (the default)
  backtest.py     Point-in-time evaluation of the model against outcomes
main.py           CLI
tests/            288 tests, live data + simulated seasons + live server
RULES.md          Researched 2026/27 rules, with citations
data/cache/       Cached API responses (gitignored)
```

---

## Running the tests

```bash
python -m unittest discover -s tests -v
```

288 tests covering the sell-on fee, formation enumeration, squad legality
(size, positions, budget, 3-per-club), captain selection, transfer hit
arithmetic, and chip availability windows. They run against live cached data,
so they double as an assertion that the API still matches RULES.md — if FPL
changes a rule mid-season, `test_game_rules_match_rules_md` fails.

---

## Data source

All data comes from the free, unauthenticated public FPL API:

| Endpoint | Used for |
|---|---|
| `/api/bootstrap-static/` | Players, clubs, positions, gameweeks, chips, rules |
| `/api/fixtures/` | Fixture difficulty, blank/double detection |
| `/api/element-summary/{id}/` | Multi-season player history |
| `/api/entry/{team_id}/event/{gw}/picks/` | Your squad |

No API key, no login. Be reasonable with `--refresh`; the history sweep is 590
requests and is throttled to 8 concurrent.

---

## Caveat

Projections are estimates, not predictions. This tool is a decision aid — it
will not tell you that a manager just resigned or that a player picked up a
knock in training an hour ago. Use it alongside the news, not instead of it.
