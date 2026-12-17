//! Fyers API v3 client: auth, account data (profile, funds, holdings,
//! positions) and market data (quotes, depth, history, market status).
//!
//! Everything here is read-only. No order placement is exposed.
//!
//! Auth flow:
//! 1. Open the `generate-authcode` URL (redirects to a local `/token` callback)
//! 2. Exchange `auth_code` via `POST /api/v3/validate-authcode`
//! 3. Call APIs with `Authorization: {app_id}:{access_token}`
//!
//! Env:
//! - `FYR_APP_ID`            app id / client_id (e.g. `XXXXXX-100`)
//! - `FYR_APP_N_SCRT`        SHA-256 hex of `{app_id}:{app_secret}` (a raw secret is also
//!                           accepted and hashed for you)
//! - `FYR_APP_SECRET`        alternative: the raw Secret ID, hashed with `FYR_APP_ID` for you
//! - `FYERS_REDIRECT_URI`    must match the app (default `http://127.0.0.1:3000/token`)
//! - `FYERS_CALLBACK_PORT`   local port for the login callback (default 3000)
//! - `FYERS_ACCESS_TOKEN`    optional pre-set token (skips login and cache)
//! - `FYERS_TOKEN_FILE`      token cache path (default `~/.config/stock_recommender/fyers_token.json`)
//! - `FYERS_USER_AGENT`      HTTP user agent (default `stock_recommender/<version>`)
//!
//! Docs: https://fyers.in/api-docs/v3/

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use chrono::{DateTime, Duration, NaiveDate, Utc};
use reqwest::header::AUTHORIZATION;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex};
use tracing::{info, warn};

use crate::market::{PriceBar, PriceHistory};

const ACCOUNT_BASE: &str = "https://api-t1.fyers.in/api/v3";
const DATA_BASE: &str = "https://api-t1.fyers.in/data";
const DEFAULT_REDIRECT: &str = "http://127.0.0.1:3000/token";
const DEFAULT_CALLBACK_PORT: u16 = 3000;
/// Fyers allows at most 50 symbols per quotes call.
pub const MAX_QUOTE_SYMBOLS: usize = 50;
/// IST is UTC+05:30.
const IST_OFFSET_MINUTES: i64 = 330;

#[derive(Debug, Clone)]
pub struct FyersConfig {
    pub app_id: String,
    /// SHA-256(`app_id:secret`) hex, from `FYR_APP_N_SCRT` or `FYR_APP_SECRET`.
    pub app_id_hash: String,
    pub redirect_uri: String,
    pub callback_port: u16,
    pub user_agent: String,
    /// Non-secret note on how `app_id_hash` was derived (for error messages).
    pub hash_source: String,
}

impl FyersConfig {
    pub fn from_env() -> Result<Self> {
        let app_id = clean_env(&std::env::var("FYR_APP_ID").context("FYR_APP_ID missing")?);
        let (app_id_hash, hash_source) = if let Ok(secret) = std::env::var("FYR_APP_SECRET") {
            (
                sha256_hex(format!("{app_id}:{}", clean_env(&secret)).as_bytes()),
                "computed from FYR_APP_SECRET".to_string(),
            )
        } else {
            let v = clean_env(
                &std::env::var("FYR_APP_N_SCRT")
                    .context("set FYR_APP_SECRET (raw secret) or FYR_APP_N_SCRT (SHA-256 of app_id:secret)")?,
            );
            if v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()) {
                (v.to_ascii_lowercase(), "FYR_APP_N_SCRT used as a precomputed hash".to_string())
            } else {
                (
                    sha256_hex(format!("{app_id}:{v}").as_bytes()),
                    format!(
                        "FYR_APP_N_SCRT is not a 64-char hex hash ({} chars), so it was treated as the raw secret and hashed",
                        v.len()
                    ),
                )
            }
        };
        let redirect_uri = std::env::var("FYERS_REDIRECT_URI")
            .map(|v| clean_env(&v))
            .unwrap_or_else(|_| DEFAULT_REDIRECT.into());
        let callback_port = std::env::var("FYERS_CALLBACK_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(DEFAULT_CALLBACK_PORT);
        Ok(Self {
            app_id,
            app_id_hash,
            redirect_uri,
            callback_port,
            user_agent: user_agent(),
            hash_source,
        })
    }

    pub fn login_url(&self, state: &str) -> String {
        format!(
            "{ACCOUNT_BASE}/generate-authcode?client_id={}&redirect_uri={}&response_type=code&state={}",
            urlencoding_encode(&self.app_id),
            urlencoding_encode(&self.redirect_uri),
            urlencoding_encode(state),
        )
    }
}

fn user_agent() -> String {
    std::env::var("FYERS_USER_AGENT")
        .unwrap_or_else(|_| format!("stock_recommender/{}", env!("CARGO_PKG_VERSION")))
}

/// Where the access token came from, for status reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    Env,
    Cache,
    Login,
}

#[derive(Debug, Clone)]
pub struct FyersClient {
    config: FyersConfig,
    access_token: String,
    token_source: TokenSource,
    token_issued_at: Option<DateTime<Utc>>,
    http: Client,
}

impl FyersClient {
    pub fn new(config: FyersConfig, access_token: impl Into<String>) -> Self {
        Self::with_source(config, access_token, TokenSource::Env, None)
    }

    fn with_source(
        config: FyersConfig,
        access_token: impl Into<String>,
        token_source: TokenSource,
        token_issued_at: Option<DateTime<Utc>>,
    ) -> Self {
        let http = Client::builder()
            .user_agent(config.user_agent.clone())
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            config,
            access_token: access_token.into(),
            token_source,
            token_issued_at,
            http,
        }
    }

    /// Resolve token from env, cache file, or (if allowed) an interactive login.
    pub async fn connect(interactive_login: bool) -> Result<Self> {
        let config = FyersConfig::from_env()?;

        if let Ok(token) = std::env::var("FYERS_ACCESS_TOKEN") {
            if !token.is_empty() {
                info!("using FYERS_ACCESS_TOKEN from environment");
                return Ok(Self::with_source(config, token, TokenSource::Env, None));
            }
        }

        if let Some(cache) = load_cached_token()? {
            if cache.is_probably_expired() {
                warn!(
                    "cached Fyers token was issued {:?}; Fyers tokens expire daily, run `stock_recommender login` if calls fail",
                    cache.issued_at
                );
            }
            info!("using cached Fyers access token from {}", token_cache_path().display());
            return Ok(Self::with_source(
                config,
                cache.access_token,
                TokenSource::Cache,
                cache.issued_at,
            ));
        }

        if !interactive_login {
            bail!(
                "No Fyers token. Run `stock_recommender login` first, or set FYERS_ACCESS_TOKEN.\n\
                 Login URL:\n{}",
                config.login_url("stock_recommender")
            );
        }

        let token = run_login_callback(&config).await?;
        let issued = save_cached_token(&token)?;
        Ok(Self::with_source(config, token, TokenSource::Login, Some(issued)))
    }

    pub fn token_source(&self) -> TokenSource {
        self.token_source
    }

    pub fn token_issued_at(&self) -> Option<DateTime<Utc>> {
        self.token_issued_at
    }

    pub fn login_url(&self) -> String {
        self.config.login_url("stock_recommender")
    }

    fn auth_header(&self) -> String {
        format!("{}:{}", self.config.app_id, self.access_token)
    }

    /// GET a Fyers endpoint and return the body once `s == "ok"`.
    async fn get(&self, base: &str, path: &str, query: &[(&str, String)]) -> Result<Value> {
        let url = format!("{base}{path}");
        let resp = self
            .http
            .get(&url)
            .query(query)
            .header(AUTHORIZATION, self.auth_header())
            .send()
            .await
            .with_context(|| format!("Fyers request to {path} failed"))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .with_context(|| format!("Fyers {path}: response was not JSON (HTTP {status})"))?;
        check_fyers_body(path, status, &body)?;
        Ok(body)
    }

    /// `GET /api/v3/profile`
    pub async fn profile(&self) -> Result<Value> {
        let body = self.get(ACCOUNT_BASE, "/profile", &[]).await?;
        Ok(body.get("data").cloned().unwrap_or(Value::Null))
    }

    /// `GET /api/v3/funds`
    pub async fn funds(&self) -> Result<Value> {
        let body = self.get(ACCOUNT_BASE, "/funds", &[]).await?;
        Ok(parse_funds(&body))
    }

    /// `GET /api/v3/holdings`, normalised.
    pub async fn holdings(&self) -> Result<Holdings> {
        let body = self.get(ACCOUNT_BASE, "/holdings", &[]).await?;
        Ok(parse_holdings(&body))
    }

    /// `GET /api/v3/positions` (net positions + overall), passed through.
    pub async fn positions(&self) -> Result<Value> {
        let body = self.get(ACCOUNT_BASE, "/positions", &[]).await?;
        Ok(json!({
            "positions": body.get("netPositions").cloned().unwrap_or(Value::Array(vec![])),
            "overall": body.get("overall").cloned().unwrap_or(Value::Null),
        }))
    }

    /// `GET /data/marketStatus`
    pub async fn market_status(&self) -> Result<Value> {
        let body = self.get(DATA_BASE, "/marketStatus", &[]).await?;
        Ok(parse_market_status(&body))
    }

    /// `GET /data/quotes` for up to 50 symbols, normalised.
    pub async fn quotes(&self, symbols: &[String]) -> Result<Vec<Quote>> {
        if symbols.is_empty() {
            bail!("no symbols given");
        }
        if symbols.len() > MAX_QUOTE_SYMBOLS {
            bail!("at most {MAX_QUOTE_SYMBOLS} symbols per call, got {}", symbols.len());
        }
        let joined = symbols
            .iter()
            .map(|s| normalize_symbol(s))
            .collect::<Vec<_>>()
            .join(",");
        let body = self.get(DATA_BASE, "/quotes", &[("symbols", joined)]).await?;
        Ok(parse_quotes(&body))
    }

    /// `GET /data/depth` for one symbol (order book top 5 + OHLCV).
    pub async fn depth(&self, symbol: &str) -> Result<Value> {
        let symbol = normalize_symbol(symbol);
        let body = self
            .get(
                DATA_BASE,
                "/depth",
                &[("symbol", symbol.clone()), ("ohlcv_flag", "1".into())],
            )
            .await?;
        Ok(parse_depth(&body, &symbol))
    }

    /// OHLCV candles via `GET /data/history`. Ranges longer than Fyers allows
    /// per call (366 days daily, 100 days intraday) are fetched in chunks.
    pub async fn candles(
        &self,
        symbol: &str,
        resolution: &str,
        range_from: NaiveDate,
        range_to: NaiveDate,
    ) -> Result<Vec<Candle>> {
        if range_from > range_to {
            bail!("from ({range_from}) is after to ({range_to})");
        }
        let symbol = normalize_symbol(symbol);
        let resolution = normalize_resolution(resolution)?;
        let max_days = max_range_days(&resolution);

        let mut out: Vec<Candle> = Vec::new();
        let mut chunk_from = range_from;
        while chunk_from <= range_to {
            let chunk_to = (chunk_from + Duration::days(max_days - 1)).min(range_to);
            let body = self
                .get(
                    DATA_BASE,
                    "/history",
                    &[
                        ("symbol", symbol.clone()),
                        ("resolution", resolution.clone()),
                        ("date_format", "1".into()),
                        ("range_from", chunk_from.to_string()),
                        ("range_to", chunk_to.to_string()),
                        ("cont_flag", "1".into()),
                    ],
                )
                .await?;
            out.extend(parse_candles(&body)?);
            chunk_from = chunk_to + Duration::days(1);
        }
        out.sort_by_key(|c| c.time);
        out.dedup_by_key(|c| c.time);
        Ok(out)
    }

    /// Daily history as a [`PriceHistory`] (used by the recommender CLI).
    pub async fn fetch_history(
        &self,
        symbol: &str,
        range_from: NaiveDate,
        range_to: NaiveDate,
    ) -> Result<PriceHistory> {
        let symbol_n = normalize_symbol(symbol);
        let candles = self.candles(&symbol_n, "D", range_from, range_to).await?;
        if candles.is_empty() {
            bail!("no candles returned for {symbol_n}");
        }
        Ok(PriceHistory {
            ticker: symbol_n,
            bars: candles.iter().map(Candle::to_bar).collect(),
        })
    }

    /// Last ~180 calendar days of daily history.
    pub async fn fetch_recent_history(&self, symbol: &str) -> Result<PriceHistory> {
        let to = Utc::now().date_naive();
        let from = to - Duration::days(180);
        self.fetch_history(symbol, from, to).await
    }
}

/// Turn a Fyers error body into a clear message, flagging expired tokens.
fn check_fyers_body(path: &str, status: reqwest::StatusCode, body: &Value) -> Result<()> {
    let ok = body.get("s").and_then(Value::as_str) == Some("ok");
    if status.is_success() && ok {
        return Ok(());
    }
    let code = body.get("code").and_then(Value::as_i64).unwrap_or_default();
    let message = body
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("no message");
    // Fyers uses -8, -15, -16, -17 (and HTTP 401) for invalid or expired tokens.
    if status == reqwest::StatusCode::UNAUTHORIZED || matches!(code, -8 | -15 | -16 | -17) {
        bail!(
            "Fyers token is invalid or expired ({message}). Run `stock_recommender login` to get a new one."
        );
    }
    bail!("Fyers {path} error: HTTP {status}, code {code}: {message}")
}

/// One OHLCV candle.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Candle {
    /// Candle start, UTC.
    pub time: DateTime<Utc>,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl Candle {
    pub fn to_bar(&self) -> PriceBar {
        PriceBar {
            date: self.time.date_naive(),
            close: self.close,
            open: Some(self.open),
            high: Some(self.high),
            low: Some(self.low),
            volume: Some(self.volume),
        }
    }
}

fn parse_candles(body: &Value) -> Result<Vec<Candle>> {
    let Some(rows) = body.get("candles").and_then(Value::as_array) else {
        // Fyers returns s=ok with no `candles` for holidays / empty ranges.
        return Ok(vec![]);
    };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        // [epoch, open, high, low, close, volume, (oi)]
        let arr = row.as_array().ok_or_else(|| anyhow!("bad candle row: {row}"))?;
        if arr.len() < 6 {
            continue;
        }
        let num = |i: usize| arr[i].as_f64();
        let epoch = arr[0]
            .as_i64()
            .or_else(|| arr[0].as_f64().map(|f| f as i64))
            .ok_or_else(|| anyhow!("bad candle epoch: {row}"))?;
        let time =
            DateTime::from_timestamp(epoch, 0).ok_or_else(|| anyhow!("bad timestamp {epoch}"))?;
        let (Some(open), Some(high), Some(low), Some(close)) = (num(1), num(2), num(3), num(4))
        else {
            continue;
        };
        out.push(Candle {
            time,
            open,
            high,
            low,
            close,
            volume: num(5).unwrap_or(0.0),
        });
    }
    Ok(out)
}

/// A normalised quote.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Quote {
    pub symbol: String,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ltp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_close: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bid: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ask: Option<f64>,
    /// Session date from Fyers `tt` (an epoch at midnight of the date; read in IST).
    /// Before the open this is already today's date, while the prices are still
    /// the previous session's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_date: Option<NaiveDate>,
}

fn parse_quotes(body: &Value) -> Vec<Quote> {
    let Some(items) = body.get("d").and_then(Value::as_array) else {
        return vec![];
    };
    items
        .iter()
        .map(|item| {
            let v = item.get("v").cloned().unwrap_or(Value::Null);
            let f = |k: &str| v.get(k).and_then(Value::as_f64);
            let prev_close = match (f("lp"), f("ch")) {
                (Some(lp), Some(ch)) => Some(round2(lp - ch)),
                _ => f("prev_close_price"),
            };
            Quote {
                symbol: item
                    .get("n")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                ok: item.get("s").and_then(Value::as_str) == Some("ok"),
                name: v
                    .get("description")
                    .or_else(|| v.get("short_name"))
                    .and_then(Value::as_str)
                    .map(str::to_string),
                ltp: f("lp"),
                change: f("ch"),
                change_pct: f("chp"),
                open: f("open_price"),
                high: f("high_price"),
                low: f("low_price"),
                prev_close,
                volume: f("volume"),
                bid: f("bid"),
                ask: f("ask"),
                session_date: v
                    .get("tt")
                    .and_then(|t| t.as_i64().or_else(|| t.as_str()?.parse().ok()))
                    .and_then(|e| DateTime::from_timestamp(e, 0))
                    .map(|t| (t + Duration::minutes(IST_OFFSET_MINUTES)).date_naive()),
            }
        })
        .collect()
}

fn exchange_name(code: i64) -> &'static str {
    match code {
        10 => "NSE",
        11 => "MCX",
        12 => "BSE",
        14 => "NCDEX",
        _ => "UNKNOWN",
    }
}

fn segment_name(code: i64) -> &'static str {
    match code {
        10 => "equity (CM)",
        11 => "equity derivatives (FO)",
        12 => "currency derivatives (CD)",
        20 => "commodity",
        _ => "unknown",
    }
}

/// `marketStatus` rows with exchange and segment codes named.
fn parse_market_status(body: &Value) -> Value {
    let rows = body
        .get("marketStatus")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Value::Array(
        rows.iter()
            .map(|r| {
                let ex = r.get("exchange").and_then(Value::as_i64).unwrap_or(-1);
                let seg = r.get("segment").and_then(Value::as_i64).unwrap_or(-1);
                json!({
                    "exchange": exchange_name(ex),
                    "segment": segment_name(seg),
                    "market_type": r.get("market_type").cloned().unwrap_or(Value::Null),
                    "status": r.get("status").cloned().unwrap_or(Value::Null),
                    "exchange_code": ex,
                    "segment_code": seg,
                })
            })
            .collect(),
    )
}

/// Order book + OHLCV for one symbol from `/data/depth`.
fn parse_depth(body: &Value, symbol: &str) -> Value {
    let d = body.get("d").cloned().unwrap_or(Value::Null);
    let v = d.get(symbol).cloned().unwrap_or(d);
    let g = |k: &str| v.get(k).cloned().unwrap_or(Value::Null);
    let levels = |k: &str| -> Value {
        Value::Array(
            v.get(k)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter(|l| l.get("volume").and_then(Value::as_f64).unwrap_or(0.0) > 0.0)
                        .map(|l| {
                            json!({
                                "price": l.get("price").cloned().unwrap_or(Value::Null),
                                "qty": l.get("volume").cloned().unwrap_or(Value::Null),
                                "orders": l.get("ord").cloned().unwrap_or(Value::Null),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default(),
        )
    };
    let last_trade_time = v
        .get("ltt")
        .and_then(|t| t.as_i64().or_else(|| t.as_str()?.parse().ok()))
        .and_then(|e| DateTime::from_timestamp(e, 0));
    json!({
        "symbol": symbol,
        "ltp": g("ltp"),
        "change": g("ch"),
        "change_pct": g("chp"),
        "open": g("o"),
        "high": g("h"),
        "low": g("l"),
        "close": g("c"),
        "volume": g("v"),
        "avg_traded_price": g("atp"),
        "lower_circuit": g("lower_ckt"),
        "upper_circuit": g("upper_ckt"),
        "total_buy_qty": g("totalbuyqty"),
        "total_sell_qty": g("totalsellqty"),
        "last_trade_time": last_trade_time,
        "bids": levels("bids"),
        "asks": levels("ask"),
    })
}

/// `fund_limit` rows keyed by snake_case title.
fn parse_funds(body: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for row in body
        .get("fund_limit")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(title) = row.get("title").and_then(Value::as_str) else {
            continue;
        };
        out.insert(
            snake_case(title),
            json!({
                "equity": row.get("equityAmount").cloned().unwrap_or(Value::Null),
                "commodity": row.get("commodityAmount").cloned().unwrap_or(Value::Null),
            }),
        );
    }
    Value::Object(out)
}

fn snake_case(s: &str) -> String {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("_")
}

/// One holding, normalised, with its weight in the portfolio.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Holding {
    pub symbol: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isin: Option<String>,
    pub quantity: f64,
    pub avg_cost: f64,
    pub ltp: f64,
    pub invested: f64,
    pub market_value: f64,
    pub pnl: f64,
    pub pnl_pct: f64,
    /// Share of total market value, in percent.
    pub weight_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub holding_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Holdings {
    pub holdings: Vec<Holding>,
    pub total_invested: f64,
    pub total_market_value: f64,
    pub total_pnl: f64,
    pub total_pnl_pct: f64,
}

fn parse_holdings(body: &Value) -> Holdings {
    let rows = body
        .get("holdings")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut holdings: Vec<Holding> = rows
        .iter()
        .map(|h| {
            let f = |k: &str| h.get(k).and_then(Value::as_f64).unwrap_or(0.0);
            let s = |k: &str| h.get(k).and_then(Value::as_str).map(str::to_string);
            let quantity = f("quantity");
            let avg_cost = f("costPrice");
            let ltp = f("ltp");
            let invested = quantity * avg_cost;
            let market_value = if f("marketVal") > 0.0 {
                f("marketVal")
            } else {
                quantity * ltp
            };
            let pnl = market_value - invested;
            Holding {
                symbol: s("symbol").unwrap_or_default(),
                isin: s("isin"),
                quantity,
                avg_cost,
                ltp,
                invested: round2(invested),
                market_value: round2(market_value),
                pnl: round2(pnl),
                pnl_pct: round2(pct(pnl, invested)),
                weight_pct: 0.0,
                holding_type: s("holdingType"),
            }
        })
        .collect();

    let total_invested: f64 = holdings.iter().map(|h| h.invested).sum();
    let total_market_value: f64 = holdings.iter().map(|h| h.market_value).sum();
    for h in &mut holdings {
        h.weight_pct = round2(pct(h.market_value, total_market_value));
    }
    holdings.sort_by(|a, b| b.market_value.total_cmp(&a.market_value));
    let total_pnl = total_market_value - total_invested;
    Holdings {
        holdings,
        total_invested: round2(total_invested),
        total_market_value: round2(total_market_value),
        total_pnl: round2(total_pnl),
        total_pnl_pct: round2(pct(total_pnl, total_invested)),
    }
}

fn pct(part: f64, whole: f64) -> f64 {
    if whole.abs() < f64::EPSILON {
        0.0
    } else {
        part / whole * 100.0
    }
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// Default NSE equity universe for the recommender.
pub fn default_universe() -> Vec<&'static str> {
    vec![
        "NSE:SBIN-EQ",
        "NSE:RELIANCE-EQ",
        "NSE:TCS-EQ",
        "NSE:INFY-EQ",
        "NSE:HDFCBANK-EQ",
    ]
}

/// Map short names like `SBIN` to `NSE:SBIN-EQ`. Pass through if already `EXCHANGE:SYM`.
pub fn normalize_symbol(raw: &str) -> String {
    let s = raw.trim().to_ascii_uppercase();
    if s.contains(':') {
        return s;
    }
    if s.contains('-') {
        return format!("NSE:{s}");
    }
    format!("NSE:{s}-EQ")
}

/// Accept `D`, `1D`, `day`, `W`, `M` and minute/second values Fyers supports.
pub fn normalize_resolution(raw: &str) -> Result<String> {
    let r = raw.trim().to_ascii_uppercase();
    let r = match r.as_str() {
        "" | "D" | "1D" | "DAY" | "DAILY" => "D".to_string(),
        "W" | "1W" | "WEEK" | "WEEKLY" => "1W".to_string(),
        "M" | "1M" | "MONTH" | "MONTHLY" => "1M".to_string(),
        other => other.to_string(),
    };
    const ALLOWED: &[&str] = &[
        "D", "1W", "1M", "5S", "10S", "15S", "30S", "45S", "1", "2", "3", "5", "10", "15", "20",
        "30", "60", "120", "240",
    ];
    if ALLOWED.contains(&r.as_str()) {
        Ok(r)
    } else {
        bail!("unsupported resolution {raw}; use one of {}", ALLOWED.join(", "))
    }
}

/// Fyers limits: 366 days per call for D/1W/1M, 100 days for intraday.
fn max_range_days(resolution: &str) -> i64 {
    match resolution {
        "D" | "1W" | "1M" => 366,
        _ => 100,
    }
}

#[derive(Clone)]
struct LoginState {
    config: FyersConfig,
    tx: Arc<Mutex<Option<oneshot::Sender<String>>>>,
}

/// Local callback server for the Fyers redirect.
///
/// Listens on both loopback addresses (127.0.0.1 and ::1, since `localhost`
/// can resolve to either on macOS) and accepts the `auth_code` on any path.
/// You can also paste the redirect URL from the browser into the terminal,
/// which works even when the browser cannot reach the callback.
pub async fn run_login_callback(config: &FyersConfig) -> Result<String> {
    let (tx, rx) = oneshot::channel::<String>();
    let tx = Arc::new(Mutex::new(Some(tx)));
    let state = LoginState {
        config: config.clone(),
        tx: tx.clone(),
    };

    let app = Router::new()
        .fallback(get(token_callback))
        .with_state(state);

    // Listen on the redirect URI's own port (e.g. 80 for http://kurianck.fyers/token
    // when that host maps to 127.0.0.1) and on FYERS_CALLBACK_PORT (default 3000,
    // for setups where a local proxy forwards to it). Whichever binds is used.
    let mut ports = vec![config.callback_port];
    if let Some(p) = redirect_port(&config.redirect_uri) {
        if !ports.contains(&p) {
            ports.insert(0, p);
        }
    }
    let mut listeners = Vec::new();
    let mut bound = Vec::new();
    for &port in &ports {
        for addr in [
            SocketAddr::from(([127, 0, 0, 1], port)),
            SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, port)),
        ] {
            match tokio::net::TcpListener::bind(addr).await {
                Ok(l) => {
                    listeners.push(l);
                    if !bound.contains(&port) {
                        bound.push(port);
                    }
                }
                Err(e) => tracing::debug!("could not listen on {addr}: {e}"),
            }
        }
    }
    let port_list = |v: &[u16]| v.iter().map(u16::to_string).collect::<Vec<_>>().join(", ");
    if listeners.is_empty() {
        eprintln!(
            "Could not listen on port(s) {} (in use?). Use the paste option below.",
            port_list(&ports)
        );
    }

    let login_url = config.login_url("stock_recommender");
    eprintln!("\n=== Fyers login ===");
    eprintln!("Redirect URI sent to Fyers: {}", config.redirect_uri);
    eprintln!("  (it must match the Redirect URL on your Fyers app exactly; set FYERS_REDIRECT_URI if not)");
    eprintln!("\nOpen this URL, log in, and allow the app:\n{login_url}\n");
    if !bound.is_empty() {
        eprintln!("Waiting for the callback on localhost port(s) {} ...", port_list(&bound));
    }
    eprintln!("If the browser shows an error page after login, copy the full URL from its address bar,");
    eprintln!("paste it here and press Enter.\n");

    for listener in listeners {
        let app = app.clone();
        tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app.into_make_service()).await {
                warn!("login callback server error: {e}");
            }
        });
    }

    // Accept a pasted redirect URL / auth_code on stdin as a fallback.
    let paste_config = config.clone();
    let paste_tx = tx.clone();
    tokio::spawn(async move {
        use tokio::io::AsyncBufReadExt;
        let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let code = extract_auth_code(line);
            match exchange_auth_code(&paste_config, &code).await {
                Ok(token) => {
                    if let Some(tx) = paste_tx.lock().await.take() {
                        let _ = tx.send(token);
                    }
                    break;
                }
                Err(e) => eprintln!("That code did not work: {e:#}\nPaste the full redirect URL again:"),
            }
        }
    });

    let token = rx.await.context("login channel closed")?;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    Ok(token)
}

async fn token_callback(
    State(state): State<LoginState>,
    Query(params): Query<HashMap<String, String>>,
) -> (StatusCode, Json<Value>) {
    let Some(code) = params.get("auth_code").cloned() else {
        let msg = params
            .get("message")
            .or_else(|| params.get("error"))
            .cloned()
            .unwrap_or_else(|| "no auth_code in the redirect URL".into());
        warn!("Fyers callback without auth_code: {params:?}");
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"s": "error", "message": msg, "query": params})),
        );
    };

    match exchange_auth_code(&state.config, &code).await {
        Ok(token) => {
            if let Some(tx) = state.tx.lock().await.take() {
                let _ = tx.send(token);
            }
            eprintln!("Got the Fyers callback; token saved.");
            (
                StatusCode::OK,
                Json(json!({
                    "s": "ok",
                    "message": "Fyers access token saved. You can close this tab and return to the terminal.",
                })),
            )
        }
        Err(e) => {
            warn!("validate-authcode failed: {e:#}");
            eprintln!("Fyers rejected the auth code: {e:#}");
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"s": "error", "message": format!("{e:#}")})),
            )
        }
    }
}

pub async fn exchange_auth_code(config: &FyersConfig, auth_code: &str) -> Result<String> {
    let client = Client::builder()
        .user_agent(config.user_agent.clone())
        .build()?;
    let body = json!({
        "grant_type": "authorization_code",
        "appIdHash": config.app_id_hash,
        "code": auth_code,
    });

    let resp = client
        .post(format!("{ACCOUNT_BASE}/validate-authcode"))
        .json(&body)
        .send()
        .await
        .context("validate-authcode request")?;

    let status = resp.status();
    let json: Value = resp.json().await.context("validate-authcode JSON")?;
    if !status.is_success() {
        if json.get("code").and_then(Value::as_i64) == Some(-5) {
            bail!(
                "validate-authcode HTTP {status}: {}\n\
                 Fyers rejected appIdHash. Diagnostics (no secrets):\n\
                 - FYR_APP_ID = {:?} (should be the full App ID incl. suffix, e.g. XXXXXXXXXX-100){}\n\
                 - hash: {}\n\
                 Fix: set FYR_APP_SECRET to the Secret ID from the Fyers API dashboard \
                 (it is hashed with FYR_APP_ID for you).",
                json.get("message").and_then(Value::as_str).unwrap_or("no message"),
                config.app_id,
                if config.app_id.contains('-') { "" } else { " (no '-100' style suffix)" },
                config.hash_source,
            );
        }
        bail!(
            "validate-authcode HTTP {status}: {}",
            json.get("message").and_then(Value::as_str).unwrap_or("no message")
        );
    }

    json.get("access_token")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("validate-authcode response had no access_token"))
}

/// Exchange an auth_code without starting the server (paste the redirect URL or the code).
pub async fn login_with_auth_code(auth_code_or_url: &str) -> Result<String> {
    let config = FyersConfig::from_env()?;
    let code = extract_auth_code(auth_code_or_url);
    let token = exchange_auth_code(&config, &code).await?;
    save_cached_token(&token)?;
    Ok(token)
}

/// Interactive login via the local callback server; caches the token.
pub async fn login_interactive() -> Result<String> {
    let config = FyersConfig::from_env()?;
    let token = run_login_callback(&config).await?;
    save_cached_token(&token)?;
    Ok(token)
}

/// Port the browser will hit for the redirect URI (80/443 when not explicit).
fn redirect_port(redirect_uri: &str) -> Option<u16> {
    reqwest::Url::parse(redirect_uri).ok()?.port_or_known_default()
}

fn extract_auth_code(input: &str) -> String {
    let trimmed = input.trim();
    if let Some(q) = trimmed.split('?').nth(1) {
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "auth_code" {
                    return v.to_string();
                }
            }
        }
    }
    trimmed.to_string()
}

/// Token cache location. Absolute by default so MCP clients that start the
/// server from any working directory find the same token.
pub fn token_cache_path() -> PathBuf {
    if let Ok(p) = std::env::var("FYERS_TOKEN_FILE") {
        return PathBuf::from(p);
    }
    let base = std::env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("stock_recommender").join("fyers_token.json")
}

#[derive(Serialize, Deserialize)]
struct TokenCache {
    access_token: String,
    #[serde(default)]
    issued_at: Option<DateTime<Utc>>,
}

impl TokenCache {
    /// Fyers tokens are valid for the trading day; treat anything older
    /// than 20 hours (or of unknown age) as probably expired.
    fn is_probably_expired(&self) -> bool {
        match self.issued_at {
            Some(t) => Utc::now() - t > Duration::hours(20),
            None => true,
        }
    }
}

fn load_cached_token() -> Result<Option<TokenCache>> {
    let path = token_cache_path();
    if !path.exists() {
        return Ok(None);
    }
    let raw =
        std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let cache: TokenCache = serde_json::from_str(&raw).context("parse token cache")?;
    if cache.access_token.is_empty() {
        Ok(None)
    } else {
        Ok(Some(cache))
    }
}

fn save_cached_token(token: &str) -> Result<DateTime<Utc>> {
    let path = token_cache_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let issued_at = Utc::now();
    let cache = TokenCache {
        access_token: token.to_string(),
        issued_at: Some(issued_at),
    };
    std::fs::write(&path, serde_json::to_string_pretty(&cache)?)
        .with_context(|| format!("write {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    info!("saved Fyers token to {}", path.display());
    Ok(issued_at)
}

/// Trim whitespace and surrounding quotes that often sneak in from shell/.env files.
fn clean_env(v: &str) -> String {
    v.trim().trim_matches('"').trim_matches('\'').trim().to_string()
}

/// Minimal SHA-256 (FIPS 180-4), lowercase hex output. Avoids a new dependency.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn urlencoding_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_short_and_full() {
        assert_eq!(normalize_symbol("sbin"), "NSE:SBIN-EQ");
        assert_eq!(normalize_symbol("NSE:SBIN-EQ"), "NSE:SBIN-EQ");
        assert_eq!(normalize_symbol("NIFTY50-INDEX"), "NSE:NIFTY50-INDEX");
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn clean_env_strips_quotes() {
        assert_eq!(clean_env("  \"ABC-100\" "), "ABC-100");
        assert_eq!(clean_env("'x'"), "x");
    }

    #[test]
    fn extract_code_from_url() {
        let u = "http://127.0.0.1:3000/token?auth_code=ABC123&state=x";
        assert_eq!(extract_auth_code(u), "ABC123");
        assert_eq!(extract_auth_code("ABC123"), "ABC123");
    }

    #[test]
    fn redirect_ports() {
        assert_eq!(redirect_port("http://kurianck.fyers/token"), Some(80));
        assert_eq!(redirect_port("http://127.0.0.1:3000/token"), Some(3000));
        assert_eq!(redirect_port("not a url"), None);
    }

    #[test]
    fn resolutions() {
        assert_eq!(normalize_resolution("day").unwrap(), "D");
        assert_eq!(normalize_resolution("15").unwrap(), "15");
        assert_eq!(normalize_resolution("W").unwrap(), "1W");
        assert!(normalize_resolution("7").is_err());
        assert_eq!(max_range_days("D"), 366);
        assert_eq!(max_range_days("5"), 100);
    }

    #[test]
    fn parses_candles() {
        let body = json!({"s":"ok","candles":[[1700000000,10.0,12.0,9.0,11.0,1000],[1700086400,11.0,13.0,10.5,12.5,1500,7]]});
        let c = parse_candles(&body).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c[1].close, 12.5);
        assert_eq!(c[1].volume, 1500.0);
        assert!(parse_candles(&json!({"s":"ok"})).unwrap().is_empty());
    }

    #[test]
    fn parses_holdings_with_weights() {
        let body = json!({"s":"ok","holdings":[
            {"symbol":"NSE:SBIN-EQ","quantity":10,"costPrice":500.0,"ltp":600.0,"marketVal":6000.0,"isin":"INE062A01020"},
            {"symbol":"NSE:TCS-EQ","quantity":1,"costPrice":4000.0,"ltp":3000.0,"marketVal":3000.0}
        ]});
        let h = parse_holdings(&body);
        assert_eq!(h.holdings[0].symbol, "NSE:SBIN-EQ");
        assert!((h.holdings[0].weight_pct - 66.67).abs() < 0.01);
        assert!((h.holdings[0].pnl_pct - 20.0).abs() < 1e-9);
        assert!(h.total_pnl.abs() < 1e-9);
    }

    #[test]
    fn parses_quotes() {
        // prev_close_price deliberately disagrees: lp - ch wins.
        let body = json!({"s":"ok","d":[{"n":"NSE:SBIN-EQ","s":"ok","v":{"lp":600.5,"ch":1.5,"chp":0.25,"prev_close_price":590.0,"tt":"1765823400","description":"NSE:SBIN-EQ"}}]});
        let q = parse_quotes(&body);
        assert_eq!(q[0].ltp, Some(600.5));
        assert_eq!(q[0].prev_close, Some(599.0));
        assert!(q[0].ok);
        // 2025-12-15 18:30 UTC is 2025-12-16 00:00 IST.
        assert_eq!(q[0].session_date, NaiveDate::from_ymd_opt(2025, 12, 16));
        let fallback = parse_quotes(&json!({"d":[{"n":"X","s":"ok","v":{"prev_close_price":10.0}}]}));
        assert_eq!(fallback[0].prev_close, Some(10.0));
    }

    #[test]
    fn normalises_status_depth_and_funds() {
        let status = parse_market_status(&json!({"s":"ok","marketStatus":[
            {"exchange":10,"segment":10,"market_type":"NORMAL","status":"OPEN"},
            {"exchange":99,"segment":30,"market_type":"NORMAL","status":"CLOSED"}
        ]}));
        assert_eq!(status[0]["exchange"], "NSE");
        assert_eq!(status[0]["segment"], "equity (CM)");
        assert_eq!(status[0]["status"], "OPEN");
        assert_eq!(status[0]["exchange_code"], 10);
        assert_eq!(status[1]["exchange"], "UNKNOWN");
        assert_eq!(status[1]["segment"], "unknown");

        let depth = parse_depth(
            &json!({"s":"ok","d":{"NSE:SBIN-EQ":{
                "ltp":600.5,"ch":1.5,"chp":0.25,"o":598.0,"h":602.0,"l":597.0,"c":599.0,"v":12345,
                "atp":600.1,"lower_ckt":539.1,"upper_ckt":658.9,"totalbuyqty":1000,"totalsellqty":2000,
                "ltt":1700000000,
                "bids":[{"price":600.4,"volume":10,"ord":2},{"price":0,"volume":0,"ord":0}],
                "ask":[{"price":600.6,"volume":5,"ord":1}]}}}),
            "NSE:SBIN-EQ",
        );
        assert_eq!(depth["open"], 598.0);
        assert_eq!(depth["avg_traded_price"], 600.1);
        assert_eq!(depth["upper_circuit"], 658.9);
        assert_eq!(depth["total_sell_qty"], 2000);
        assert_eq!(depth["last_trade_time"], "2023-11-14T22:13:20Z");
        assert_eq!(depth["bids"].as_array().unwrap().len(), 1);
        assert_eq!(depth["bids"][0]["qty"], 10);
        assert_eq!(depth["bids"][0]["orders"], 2);
        assert_eq!(depth["asks"][0]["price"], 600.6);

        let funds = parse_funds(&json!({"s":"ok","fund_limit":[
            {"id":1,"title":"Total Balance","equityAmount":100.0,"commodityAmount":0.0},
            {"id":10,"title":"Available Balance","equityAmount":80.0,"commodityAmount":1.0}
        ]}));
        assert_eq!(funds["total_balance"]["equity"], 100.0);
        assert_eq!(funds["available_balance"]["commodity"], 1.0);
        assert_eq!(snake_case("Limit at start of the day"), "limit_at_start_of_the_day");
    }

    #[test]
    fn expired_token_message() {
        let err = check_fyers_body(
            "/holdings",
            reqwest::StatusCode::OK,
            &json!({"s":"error","code":-15,"message":"token expired"}),
        )
        .unwrap_err();
        assert!(err.to_string().contains("login"));
    }
}
