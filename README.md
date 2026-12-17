# Stock Recommender

A set of **read-only MCP servers** that fetch market and portfolio data (Fyers for India first), aggregate it into insights, and hand them to **any LLM** (Claude, GPT, Gemini, local models) that speaks MCP. The LLM does the judging: which stocks look underpriced, which holdings look stretched.

## Fyers MCP server

`fyers_mcp` is a stdio MCP server with these tools (all read-only, no order placement):

| Tool | What it returns |
|------|-----------------|
| `fyers_auth_status` | Whether a token is configured and how old it is |
| `get_profile` | Account profile |
| `get_funds` | Funds and margin limits |
| `get_holdings` | Holdings with avg cost, LTP, market value, P&L %, weight % |
| `get_positions` | Net positions and day P&L |
| `get_quotes` | Live quotes for up to 50 symbols |
| `get_market_depth` | Top-5 order book, OHLC, circuit limits |
| `get_history` | OHLCV candles (any Fyers resolution) + range summary |
| `get_market_status` | Which exchange segments are open |

Every result is wrapped as `{source, market, currency, as_of, data}`.

### Setup

```bash
cp .env.example .env          # set FYR_APP_ID, FYR_APP_N_SCRT, FYERS_REDIRECT_URI
cargo build --release
./target/release/stock_recommender login     # once per trading day
```

The token is cached at `~/.config/stock_recommender/fyers_token.json` (override with `FYERS_TOKEN_FILE`), so the MCP server finds it from any working directory. Fyers tokens expire daily; tools return a clear "run login" error when that happens.

### Register with an MCP client

Claude Code:

```bash
claude mcp add fyers -- /absolute/path/to/target/release/fyers_mcp
```

Claude Desktop / Cursor (`mcpServers` JSON):

```json
{
  "mcpServers": {
    "fyers": {
      "command": "/absolute/path/to/target/release/fyers_mcp",
      "env": { "FYR_APP_ID": "XXXXXX-100", "FYR_APP_N_SCRT": "..." }
    }
  }
}
```

## Second-opinion MCP server (news + Reddit)

`opinion_mcp` gathers outside views so the LLM can cross-check what the price data says. All tools are read-only and use free sources.

| Tool | Source | What it returns |
|------|--------|-----------------|
| `search_news` | Google News RSS | Recent headlines, publisher, time, URL, headlines per day |
| `news_tone` | GDELT | Daily average tone of news coverage (about -10 to +10) |
| `search_reddit` | Reddit | Posts from investing subreddits with score, upvote ratio, comment count |
| `get_reddit_comments` | Reddit | Top comments on one post |
| `second_opinion` | all three | News, tone and Reddit for one company in a single call |

Default subreddits are r/IndianStockMarket, r/IndiaInvestments, r/DalalStreetTalks and r/StockMarketIndia (`market: "US"` switches to US communities). Reddit works without credentials but rate-limits anonymous calls; for reliable access create a Reddit app and set `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET`.

```bash
claude mcp add opinion -- /absolute/path/to/target/release/opinion_mcp
```

## Legacy: buy-date forecaster CLI

The original CLI below is still here but is being replaced by the MCP servers. `--live` now uses Fyers by default (`--source yahoo` for the old behaviour).

Predicts **when** a stock may fall to your buy threshold. If nothing in the universe qualifies, returns `NO_OPPORTUNITY` instead of forcing a pick.

## Architecture

```
universe + buy_below thresholds
        │
        ▼
  price history (demo, Yahoo or Fyers)
        │
        ▼
  ADK price forecaster ──┬── Gemini REST (ADK-style agent, default)
                         ├── Python google-adk sidecar (official ADK)
                         └── heuristic fallback (offline)
        │
        ▼
  find first date price ≤ buy_below
        │
        ▼
  rank by confidence / date  OR  NO_OPPORTUNITY
```

Official [Google ADK](https://google.github.io/adk-docs/) supports Python, TypeScript, Go, and Java — not Rust. This project:

1. Implements the recommender in **Rust**
2. Forecasts with **Gemini** using an ADK-style agent prompt (default)
3. Optionally runs the **official `google-adk` Python agent** under `adk_agent/`

> Note: the community [ADK-Rust](https://github.com/zavora-ai/adk-rust) crate needs Rust **1.95+**. This repo targets **1.94** and uses Gemini + the official Python ADK instead.

## Quick start (offline heuristic)

```bash
cargo run -- --predictor heuristic
```

Example with custom thresholds:

```bash
cargo run -- --predictor heuristic \
  --buy-below AAPL:180,MSFT:400,GOOG:160,NVDA:100,AMZN:170 \
  --horizon 60 --min-confidence 0.5
```

## Gemini ADK-style predictor

```bash
cp .env.example .env   # set GOOGLE_API_KEY from Google AI Studio
cargo run -- --predictor adk --live --buy-below AAPL:180,MSFT:400
```

## NSE / BSE data via Fyers

Set `FYR_APP_ID` (full App ID, e.g. `XXXXXXXXXX-100`), `FYR_APP_SECRET` (the raw Secret ID;
or `FYR_APP_N_SCRT` = SHA-256 hex of `app_id:secret`) and optionally
`FYERS_REDIRECT_URI` in `.env`, then log in once per trading day:

```bash
cargo run -- login                        # starts callback server on :3000, prints the login URL
cargo run -- login --auth-code '<redirect URL or auth_code>'   # no server; paste after logging in
cargo run -- login-url                    # just print the login URL
```

The token is cached at `~/.config/stock_recommender/fyers_token.json` (see above). Then:

```bash
cargo run -- --live --predictor heuristic          # --live defaults to Fyers
cargo run -- --source fyers --predictor heuristic
cargo run -- --source fyers --tickers SBIN,TCS,NSE:INFY-EQ --buy-below SBIN:700,TCS:3500
```

Short names map to `NSE:<SYM>-EQ`. Expired tokens produce a "run login again" error.

## Official Google ADK (Python) sidecar

```bash
cd adk_agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY=...
uvicorn server:app --host 127.0.0.1 --port 8081
```

Then:

```bash
PREDICTOR=python_adk cargo run -- --predictor python-adk
```

## CLI flags

| Flag | Meaning |
|------|---------|
| `--tickers AAPL,MSFT` | Universe (default demo set) |
| `--buy-below AAPL:180,...` | Buy when predicted price ≤ value (default: 8% below last close) |
| `--horizon 60` | Trading days to search |
| `--min-confidence 0.55` | Reject weak forecasts |
| `--live` | Fetch live history (Fyers unless `--source` says otherwise) |
| `--source demo\|yahoo\|fyers` | Price history source (default `demo`, or `fyers` with `--live`) |
| `--predictor adk\|python-adk\|heuristic` | Forecast backend |
| `--json` | Machine-readable output |

## `NO_OPPORTUNITY`

When no ticker is expected to hit its buy level with enough confidence, the system returns reasons and suggestions (relax confidence, extend horizon, raise thresholds) — it does **not** invent a “least bad” stock.
