# Sports Decision Lab

A reproducible Python data science pipeline and decision engine modeling **weather-adjusted NFL field goal physics**, **hierarchical Bayesian kicker skill**, and **timeout-aware Expected Win Probability Added (EWPA)** across 11 seasons of `nflverse` play-by-play data (2016–2026) enriched with hourly airport `ASOS/METAR` observations.

Built to power the interactive case study on [`apadgett.com/projects/sports-decision-lab`](https://apadgett.com/projects/sports-decision-lab).

---

## Architecture

```mermaid
flowchart LR
    NFL["nflverse Play-by-Play\n(2016–2026 · 11,609 FGs)"] --> Ingest["ingest/nflverse.py\nWeather Text Parser + DuckDB"]
    IEM["Iowa Environmental Mesonet\nHourly Airport ASOS/METAR"] --> Metar["ingest/metar.py\nMoist Air Density + Stadium Wind Vectors"]
    Stad["data/reference/stadiums.json\n32 Stadium Azimuths & Elevations"] --> Metar
    Ingest --> Metar
    Metar --> Kick["models/kicking.py\nEmpirical-Bayes Laplace Hierarchical Logit"]
    Ingest --> WP["models/win_prob.py\nCalibrated WP + Option-Value Timeout + Punt Net"]
    Kick --> EWPA["models/ewpa.py\nPosterior EWPA + Breakeven P* + 2026 Explorer"]
    WP --> EWPA
    EWPA --> Export["export/web_bundle.py\n58 KB Static JSON -> apadgett-com"]
```

---

## Key Methodological Highlights

1. **Real Airport METAR Physics & Stadium Wind-Vector Geometry (`ingest/metar.py`):**
   - Recovers 1,132 missing outdoor temperatures from raw `nflverse` weather strings, then joins **87.5% (`7,131 / 8,153`)** of all outdoor kicks (2016–2026) to the nearest hourly `ASOS/METAR` observation within ±90 minutes.
   - Computes **moist air density** ($\rho$, kg/m³) via station barometric pressure (altimeter + stadium elevation), temperature, and dew point, and projects wind speed onto each stadium's real compass axis (`azimuth_deg`) to separate **crosswind** from **axial wind**.
   - Empirical result: crosswind (`β = -0.0155`, `SE = 0.0074`) penalizes kicks ~33% more per mph than axial wind (`β = -0.0117`).

2. **Hierarchical Bayesian Kick-Make Model (`models/kicking.py`):**
   - Models 8,971 kicks (≥30 yards) across 108 kickers with random kicker intercepts $\theta_k \sim \mathcal{N}(0, \tau^2)$, estimating $\hat{\tau} = 0.2053$ by maximizing the **Laplace log marginal likelihood**.
   - Propagates full joint posterior covariance $\mathbf{H}^{-1}$ into Monte Carlo draws for 90% credible intervals on both $P(\text{make})$ and EWPA, naturally shrinking small-sample rookies toward the league prior.
   - **Walk-Forward Out-of-Sample Validation (Train `2016–2023`, Test `2024–2026`, `n = 2,548` kicks):**
     - Overall Brier: **`0.13759`** vs. `0.13899` (distance-only baseline)
     - 50+ Yard Brier: **`0.20947`** vs. `0.21347` (distance-only baseline)
     - Overall Log Loss: **`0.43432`** vs. `0.43743`

3. **Option-Value Timeout & Refined WP / 4th-Down Models (`models/win_prob.py`):**
   - Naive single-play regressions underestimate 3rd-quarter timeout value due to late-game reverse causality.
   - Instead, I price a 2nd-half timeout via option value:
     $$\Delta\text{WP}_{\text{TO}} = P(\text{within } \le 8\text{ pts in final 4 min} \mid s, t, \text{spread}) \times V_{\text{late-Q4}} \times m_k$$
   - Paired with a 13-feature outcome-calibrated WP model (scoring-zone non-linearity, exponential late-Q4 ramp, 2-minute scoring-zone value, and Vegas O/U scaling; `test = 111,650` plays, Brier **`0.15027`** vs. `nflverse` `vegas_wp` `0.14892`) and a Vegas-implied offensive scoring 4th-down conversion model (`test = 2,328` plays, Log Loss **`0.63883`** vs. `0.64129` distance-only).

4. **Flagship Case Study — Packers vs. Bills (Week 14 SNF, Dec 13, 2026):**
   - **Situation:** Q3 3:20, GB up 30–20, 4th-and-11 at BUF 41 (`BUF −2.5`, `O/U 51.5`). LaFleur abandoned a planned delay-of-game + punt, burned Timeout #1, and sent rookie Trey Smack out for a 59-yard FG that came up short.
   - **Lambeau `KGRB` METAR:** `30.0°F`, `18.0°F` dew point, `230°` (SW) wind at `9.2 mph` (`7.1 mph` crosswind, `5.9 mph` axial wind), air density `1.269 kg/m³` (**+5.8%** denser than a 70°F dome → **+4.0 yd** dome-equivalent penalty, playing like a **63.0-yard dome kick**).
   - **Timeout vs. Delay-of-Game Asymmetry:** Taking the 5-yard delay of game and punting from the BUF 46 costs only **`0.19% WP`** (touchbacks drop from 20.2% to 17.7%). Burning Timeout #1 with a **65.8%** close-finish probability costs **`0.65% WP`**—raising the breakeven make rate from **`57.1%`** to **`61.2%`**.
   - **Verdict:** Smack's posterior $P(\text{make})$ is **`47.6%`** (`90% CI: 38.2%–56.9%`), yielding **`−1.47% EWPA`** (`90% CI: −2.49% to −0.46%`, **`1.1%`** posterior probability of beating Delay + Punt)—the **#1 lowest-EWPA gray-zone FG attempt of the 2026 NFL season**.

---

## Usage

```bash
make setup    # Sync uv environment (Python 3.12+)
make ingest   # Download & clean 2016–2026 nflverse play-by-play
make metar    # Fetch/cache hourly IEM ASOS/METAR weather & wind vectors
make fit      # Fit Hierarchical Bayesian kick, WP, and Option-Value Timeout models
make export   # Export 58 KB static JSON bundle to ../apadgett-com
make check    # Run ruff lint + pytest verification suite
```

## Project Structure

```text
├── data/reference/stadiums.json          # 32 NFL stadium azimuths, elevations, ASOS IDs
├── src/sports_decision_lab/
│   ├── cli.py                            # Unified `sports-lab` CLI
│   ├── config.py                         # Paths, season bounds, URLs
│   ├── ingest/
│   │   ├── nflverse.py                   # 2016–2026 PBP ingestion & weather string cleaning
│   │   └── metar.py                      # IEM ASOS fetcher, air density, wind decomposition
│   ├── models/
│   │   ├── kicking.py                    # Empirical-Bayes Laplace Hierarchical Logistic model
│   │   ├── win_prob.py                   # Calibrated WP, Option-Value Timeout, Punt & 4th-Down models
│   │   ├── ewpa.py                       # Timeout-aware 4th-down decision engine
│   │   └── pipeline.py                   # Model training & artifact persistence
│   └── export/
│       └── web_bundle.py                 # Compact CSP-safe JSON exporter for apadgett-com
└── tests/
    ├── test_weather_physics.py           # Air density, wind vectors, weather string parser
    ├── test_models.py                    # Monotonicity, timeout breakeven, walk-forward Brier
    └── test_export_schema.py             # Exported JSON schema & size contract
```
