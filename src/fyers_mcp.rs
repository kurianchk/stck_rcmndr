//! MCP server exposing the Fyers client as read-only tools.
//!
//! Every tool returns a JSON envelope:
//! `{ "source": "fyers", "market": "IN", "currency": "INR", "as_of": <UTC>, "data": ... }`
//! so any LLM client can tell where the numbers came from and how fresh they are.
//!
//! No tool here places, modifies or cancels orders.

use chrono::{Duration, NaiveDate, Utc};
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{Implementation, ServerCapabilities, ServerConfig};
use rmcp::{tool, tool_handler, tool_router, ServerHandler};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::fyers::{token_cache_path, Candle, FyersClient, FyersConfig, MAX_QUOTE_SYMBOLS};

/// Upper bound on candles returned in one call, to keep LLM context small.
const MAX_CANDLES_CAP: usize = 2000;

const INSTRUCTIONS: &str = "Read-only access to a Fyers (India: NSE/BSE) brokerage account and market data. \
Symbols use Fyers format EXCHANGE:SYMBOL-SERIES, e.g. NSE:SBIN-EQ or NSE:NIFTY50-INDEX; \
a bare ticker like SBIN is treated as NSE:SBIN-EQ. Prices are in INR. \
Every result carries `as_of` (UTC) and `source`; cite them when you draw conclusions. \
If a tool says the token is missing or expired, tell the user to run `stock_recommender login`. \
These tools cannot place orders.";

#[derive(Debug, Clone)]
pub struct FyersMcp {
    tool_router: ToolRouter<Self>,
}

impl Default for FyersMcp {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct QuotesArgs {
    /// Up to 50 symbols, e.g. ["NSE:SBIN-EQ", "TCS"].
    pub symbols: Vec<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SymbolArgs {
    /// One symbol, e.g. "NSE:SBIN-EQ" or "SBIN".
    pub symbol: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct HistoryArgs {
    /// Symbol, e.g. "NSE:RELIANCE-EQ" or "NSE:NIFTY50-INDEX".
    pub symbol: String,
    /// Candle size: "D" (default), "1W", "1M", or minutes "1","5","15","60","240" etc.
    #[serde(default)]
    pub resolution: Option<String>,
    /// Start date YYYY-MM-DD. Defaults to `to` minus `days`.
    #[serde(default)]
    pub from: Option<NaiveDate>,
    /// End date YYYY-MM-DD. Defaults to today.
    #[serde(default)]
    pub to: Option<NaiveDate>,
    /// Calendar days to look back when `from` is not given. Default 365.
    #[serde(default)]
    pub days: Option<i64>,
    /// Return at most this many of the most recent candles. Default 400, max 2000.
    /// The summary always covers the whole range.
    #[serde(default)]
    pub max_candles: Option<usize>,
}

/// Range statistics over the fetched candles.
#[derive(Debug, Serialize)]
struct HistorySummary {
    candles: usize,
    first_time: String,
    last_time: String,
    first_close: f64,
    last_close: f64,
    change_pct: f64,
    period_high: f64,
    period_low: f64,
    /// Last close as % below the period high (drawdown from high).
    below_high_pct: f64,
    /// Last close as % above the period low.
    above_low_pct: f64,
    avg_volume: f64,
}

fn summarize(c: &[Candle]) -> Option<HistorySummary> {
    let first = c.first()?;
    let last = c.last()?;
    let high = c.iter().map(|x| x.high).fold(f64::MIN, f64::max);
    let low = c.iter().map(|x| x.low).fold(f64::MAX, f64::min);
    let r = |x: f64| (x * 100.0).round() / 100.0;
    Some(HistorySummary {
        candles: c.len(),
        first_time: first.time.to_rfc3339(),
        last_time: last.time.to_rfc3339(),
        first_close: first.close,
        last_close: last.close,
        change_pct: r((last.close / first.close - 1.0) * 100.0),
        period_high: high,
        period_low: low,
        below_high_pct: r((1.0 - last.close / high) * 100.0),
        above_low_pct: r((last.close / low - 1.0) * 100.0),
        avg_volume: r(c.iter().map(|x| x.volume).sum::<f64>() / c.len() as f64),
    })
}

fn envelope(data: impl Serialize) -> Result<String, String> {
    let v = json!({
        "source": "fyers",
        "market": "IN",
        "currency": "INR",
        "as_of": Utc::now().to_rfc3339(),
        "data": data,
    });
    serde_json::to_string_pretty(&v).map_err(|e| e.to_string())
}

fn err(e: anyhow::Error) -> String {
    format!("{e:#}")
}

/// Connect on every call so a fresh `stock_recommender login` is picked up
/// without restarting the MCP server.
async fn client() -> Result<FyersClient, String> {
    FyersClient::connect(false).await.map_err(err)
}

#[tool_router(router = tool_router)]
impl FyersMcp {
    pub fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        description = "Check whether a Fyers access token is available and how old it is. Call this first if other tools fail.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn fyers_auth_status(&self) -> Result<String, String> {
        let config_ok = FyersConfig::from_env();
        let status = match (&config_ok, FyersClient::connect(false).await) {
            (Err(e), _) => json!({
                "configured": false,
                "error": format!("{e:#}"),
                "fix": "Set FYR_APP_ID and FYR_APP_N_SCRT in the MCP server's environment.",
            }),
            (Ok(cfg), Err(e)) => json!({
                "configured": true,
                "token": "missing",
                "error": format!("{e:#}"),
                "fix": "Run `stock_recommender login` in a terminal.",
                "login_url": cfg.login_url("stock_recommender"),
            }),
            (Ok(_), Ok(c)) => {
                let age_h = c
                    .token_issued_at()
                    .map(|t| ((Utc::now() - t).num_minutes() as f64 / 60.0 * 10.0).round() / 10.0);
                json!({
                    "configured": true,
                    "token": "present",
                    "token_source": c.token_source(),
                    "token_issued_at": c.token_issued_at(),
                    "token_age_hours": age_h,
                    "note": "Fyers tokens expire daily. If calls fail with an auth error, run `stock_recommender login`.",
                    "token_file": token_cache_path(),
                })
            }
        };
        envelope(status)
    }

    #[tool(
        description = "Fyers account profile (name, client id, email masked by Fyers).",
        annotations(read_only_hint = true)
    )]
    async fn get_profile(&self) -> Result<String, String> {
        envelope(client().await?.profile().await.map_err(err)?)
    }

    #[tool(
        description = "Available funds and margin limits for the Fyers account.",
        annotations(read_only_hint = true)
    )]
    async fn get_funds(&self) -> Result<String, String> {
        envelope(client().await?.funds().await.map_err(err)?)
    }

    #[tool(
        description = "Long-term holdings with quantity, average cost, last price, market value, P&L, P&L % and each holding's weight % of the portfolio. Sorted by market value.",
        annotations(read_only_hint = true)
    )]
    async fn get_holdings(&self) -> Result<String, String> {
        envelope(client().await?.holdings().await.map_err(err)?)
    }

    #[tool(
        description = "Open intraday / F&O net positions and overall day P&L.",
        annotations(read_only_hint = true)
    )]
    async fn get_positions(&self) -> Result<String, String> {
        envelope(client().await?.positions().await.map_err(err)?)
    }

    #[tool(
        description = "Live quotes for up to 50 symbols: last price, change, change %, day open/high/low, previous close, volume, bid/ask.",
        annotations(read_only_hint = true)
    )]
    async fn get_quotes(&self, Parameters(args): Parameters<QuotesArgs>) -> Result<String, String> {
        if args.symbols.len() > MAX_QUOTE_SYMBOLS {
            return Err(format!(
                "at most {MAX_QUOTE_SYMBOLS} symbols per call; split the list"
            ));
        }
        envelope(client().await?.quotes(&args.symbols).await.map_err(err)?)
    }

    #[tool(
        description = "Market depth for one symbol: top 5 bids and asks, total buy/sell quantity, OHLC, circuit limits.",
        annotations(read_only_hint = true)
    )]
    async fn get_market_depth(
        &self,
        Parameters(args): Parameters<SymbolArgs>,
    ) -> Result<String, String> {
        envelope(client().await?.depth(&args.symbol).await.map_err(err)?)
    }

    #[tool(
        description = "OHLCV price history for a symbol, with a summary (change %, period high/low, distance from high and low, average volume). Long ranges are fetched in chunks automatically.",
        annotations(read_only_hint = true)
    )]
    async fn get_history(
        &self,
        Parameters(args): Parameters<HistoryArgs>,
    ) -> Result<String, String> {
        let to = args.to.unwrap_or_else(|| Utc::now().date_naive());
        let days = args.days.unwrap_or(365).clamp(1, 3650);
        let from = args.from.unwrap_or(to - Duration::days(days));
        let resolution = args.resolution.unwrap_or_else(|| "D".into());
        let max = args.max_candles.unwrap_or(400).clamp(1, MAX_CANDLES_CAP);

        let candles = client()
            .await?
            .candles(&args.symbol, &resolution, from, to)
            .await
            .map_err(err)?;
        let summary = summarize(&candles);
        let start = candles.len().saturating_sub(max);
        envelope(json!({
            "symbol": crate::fyers::normalize_symbol(&args.symbol),
            "resolution": resolution,
            "from": from,
            "to": to,
            "summary": summary,
            "truncated_to_last": if start > 0 { Some(max) } else { None },
            "candles": &candles[start..],
        }))
    }

    #[tool(
        description = "Whether each exchange segment (NSE, BSE, MCX...) is open or closed right now.",
        annotations(read_only_hint = true)
    )]
    async fn get_market_status(&self) -> Result<String, String> {
        envelope(client().await?.market_status().await.map_err(err)?)
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for FyersMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("fyers-mcp", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_read_only_tools() {
        let s = FyersMcp::new();
        let tools = s.tool_router.list_all();
        let names: Vec<_> = tools.iter().map(|t| t.name.to_string()).collect();
        for n in [
            "fyers_auth_status",
            "get_profile",
            "get_funds",
            "get_holdings",
            "get_positions",
            "get_quotes",
            "get_market_depth",
            "get_history",
            "get_market_status",
        ] {
            assert!(names.contains(&n.to_string()), "missing {n}");
        }
        for t in &tools {
            let ann = t.annotations.as_ref().expect("annotations");
            assert_eq!(ann.read_only_hint, Some(true), "{} not read-only", t.name);
        }
    }

    #[test]
    fn summary_math() {
        let t = |d: i64| chrono::DateTime::from_timestamp(1_700_000_000 + d * 86_400, 0).unwrap();
        let c = vec![
            Candle { time: t(0), open: 100.0, high: 110.0, low: 95.0, close: 100.0, volume: 10.0 },
            Candle { time: t(1), open: 100.0, high: 120.0, low: 90.0, close: 108.0, volume: 30.0 },
        ];
        let s = summarize(&c).unwrap();
        assert_eq!(s.change_pct, 8.0);
        assert_eq!(s.period_high, 120.0);
        assert_eq!(s.below_high_pct, 10.0);
        assert_eq!(s.above_low_pct, 20.0);
        assert_eq!(s.avg_volume, 20.0);
    }
}
