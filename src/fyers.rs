//! Fyers API v3 client — auth + historical candles.
//!
//! Auth flow mirrors `/Users/kurian/code/trading`:
//! 0. `cargo run -- login` (or `login --auth-code <url>`) runs steps 1–2 and caches the token
//! 1. Open `generate-authcode` URL (redirect → local `/token`)
//! 2. Exchange `auth_code` via `POST /api/v3/validate-authcode`
//! 3. Call data APIs with `Authorization: {app_id}:{access_token}`
//!
//! Env (same names as the trading project):
//! - `FYR_APP_ID` — app id / client_id (e.g. `XXXXXX-100`)
//! - `FYR_APP_N_SCRT` — SHA-256 hex of `{app_id}:{app_secret}` (a raw secret is also
//!   accepted and hashed automatically), or set `FYR_APP_SECRET` to the raw secret
//! - `FYERS_REDIRECT_URI` — must match the app (default `http://kurianck.fyers/token`)
//! - `FYERS_ACCESS_TOKEN` — optional pre-set token (skips login)
//!
//! Docs: https://myapi.fyers.in/docsv3 (App Creation / Authentication / Historical Data)

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use chrono::{Duration, NaiveDate, Utc};
use reqwest::header::{AUTHORIZATION, USER_AGENT};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex};
use tracing::info;

use crate::market::{PriceBar, PriceHistory};

const API_BASE: &str = "https://api-t1.fyers.in";
const USER_AGENT_VALUE: &str = "kurians_rust_api_call";
const DEFAULT_REDIRECT: &str = "http://kurianck.fyers/token";
const TOKEN_CACHE_FILE: &str = ".fyers_token";

#[derive(Debug, Clone)]
pub struct FyersConfig {
    pub app_id: String,
    /// Precomputed SHA-256(`app_id:secret`) hex — env `FYR_APP_N_SCRT`.
    pub app_id_hash: String,
    pub redirect_uri: String,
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
        Ok(Self {
            app_id,
            app_id_hash,
            redirect_uri,
            hash_source,
        })
    }

    pub fn login_url(&self, state: &str) -> String {
        format!(
            "{API_BASE}/api/v3/generate-authcode?client_id={}&redirect_uri={}&response_type=code&state={}",
            urlencoding_encode(&self.app_id),
            urlencoding_encode(&self.redirect_uri),
            urlencoding_encode(state),
        )
    }
}

#[derive(Debug, Clone)]
pub struct FyersClient {
    config: FyersConfig,
    access_token: String,
    http: Client,
}

impl FyersClient {
    pub fn new(config: FyersConfig, access_token: impl Into<String>) -> Self {
        Self {
            config,
            access_token: access_token.into(),
            http: Client::new(),
        }
    }

    /// Resolve token from env, cache file, or interactive login callback.
    pub async fn connect(interactive_login: bool) -> Result<Self> {
        let config = FyersConfig::from_env()?;

        if let Ok(token) = std::env::var("FYERS_ACCESS_TOKEN") {
            if !token.is_empty() {
                info!("using FYERS_ACCESS_TOKEN from environment");
                return Ok(Self::new(config, token));
            }
        }

        if let Some(token) = load_cached_token()? {
            info!("using cached Fyers access token from {TOKEN_CACHE_FILE}");
            return Ok(Self::new(config, token));
        }

        if !interactive_login {
            bail!(
                "No Fyers token. Run `cargo run -- login` first, or set FYERS_ACCESS_TOKEN.\n\
                 Login URL would be:\n{}",
                config.login_url("stock_recommender")
            );
        }

        let token = run_login_callback(&config).await?;
        save_cached_token(&token)?;
        Ok(Self::new(config, token))
    }

    fn auth_header(&self) -> String {
        format!("{}:{}", self.config.app_id, self.access_token)
    }

    /// Daily candles via `GET /data/history` (Fyers Market Data permission required).
    pub async fn fetch_history(
        &self,
        symbol: &str,
        range_from: NaiveDate,
        range_to: NaiveDate,
    ) -> Result<PriceHistory> {
        let symbol = normalize_symbol(symbol);
        let url = format!(
            "{API_BASE}/data/history?symbol={}&resolution=D&date_format=1&range_from={}&range_to={}&cont_flag=1",
            urlencoding_encode(&symbol),
            range_from,
            range_to
        );

        let resp = self
            .http
            .get(&url)
            .header(AUTHORIZATION, self.auth_header())
            .header(USER_AGENT, USER_AGENT_VALUE)
            .send()
            .await
            .context("Fyers history request failed")?;

        let status = resp.status();
        let text = resp.text().await.context("Fyers history body")?;
        let body: Value = serde_json::from_str(&text).with_context(|| {
            format!("Fyers history for {symbol}: HTTP {status}, non-JSON body: {}",
                text.chars().take(200).collect::<String>())
        })?;

        if !status.is_success() || body.get("s").and_then(|s| s.as_str()) != Some("ok") {
            check_auth_error(status, &body)?;
            bail!(
                "Fyers history error for {symbol}: HTTP {status} body={}",
                body
            );
        }

        let candles = body
            .get("candles")
            .and_then(|c| c.as_array())
            .ok_or_else(|| anyhow!("Fyers history missing candles for {symbol}"))?;

        let mut bars = Vec::with_capacity(candles.len());
        for c in candles {
            // [epoch, open, high, low, close, volume]
            let arr = c
                .as_array()
                .ok_or_else(|| anyhow!("bad candle row: {c}"))?;
            if arr.len() < 5 {
                continue;
            }
            let epoch = arr[0]
                .as_i64()
                .or_else(|| arr[0].as_f64().map(|f| f as i64))
                .ok_or_else(|| anyhow!("bad candle epoch: {c}"))?;
            let close = arr[4]
                .as_f64()
                .ok_or_else(|| anyhow!("bad candle close: {c}"))?;
            let date = chrono::DateTime::from_timestamp(epoch, 0)
                .map(|dt| dt.date_naive())
                .ok_or_else(|| anyhow!("bad timestamp {epoch}"))?;
            bars.push(PriceBar { date, close });
        }

        if bars.is_empty() {
            bail!("no candles returned for {symbol}");
        }

        Ok(PriceHistory {
            ticker: symbol,
            bars,
        })
    }

    /// Last ~180 calendar days of daily history.
    pub async fn fetch_recent_history(&self, symbol: &str) -> Result<PriceHistory> {
        let to = Utc::now().date_naive();
        let from = to - Duration::days(180);
        self.fetch_history(symbol, from, to).await
    }

    pub async fn fetch_quotes(&self, symbols: &[&str]) -> Result<Value> {
        let joined = symbols
            .iter()
            .map(|s| normalize_symbol(s))
            .collect::<Vec<_>>()
            .join(",");
        let url = format!(
            "{API_BASE}/data/quotes?symbols={}",
            urlencoding_encode(&joined)
        );
        let resp = self
            .http
            .get(&url)
            .header(AUTHORIZATION, self.auth_header())
            .header(USER_AGENT, USER_AGENT_VALUE)
            .send()
            .await?;
        let status = resp.status();
        let body: Value = resp.json().await?;
        if !status.is_success() {
            check_auth_error(status, &body)?;
            bail!("Fyers quotes error HTTP {status}: {body}");
        }
        Ok(body)
    }
}

/// Fyers tokens expire daily; turn auth failures into an actionable message
/// instead of a raw JSON dump.
fn check_auth_error(status: reqwest::StatusCode, body: &Value) -> Result<()> {
    let code = body.get("code").and_then(|c| c.as_i64()).unwrap_or(0);
    if status == reqwest::StatusCode::UNAUTHORIZED || matches!(code, -8 | -15 | -16 | -17) {
        bail!(
            "Fyers access token is invalid or expired (HTTP {status}, code {code}: {}).\n\
             Fyers tokens are valid for one trading day — run `cargo run -- login` again \
             (or unset FYERS_ACCESS_TOKEN if it is stale).",
            body.get("message").and_then(|m| m.as_str()).unwrap_or("no message")
        );
    }
    Ok(())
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

/// Map short names like `SBIN` → `NSE:SBIN-EQ`. Pass through if already `EXCHANGE:SYM`.
pub fn normalize_symbol(raw: &str) -> String {
    let s = raw.trim().to_ascii_uppercase();
    if s.contains(':') {
        return s;
    }
    // Already has -EQ / -INDEX suffix
    if s.contains('-') {
        return format!("NSE:{s}");
    }
    format!("NSE:{s}-EQ")
}

#[derive(Clone)]
struct LoginState {
    config: FyersConfig,
    tx: Arc<Mutex<Option<oneshot::Sender<String>>>>,
}

/// Local callback server on :3000, plus a stdin fallback: if the browser can't
/// reach the redirect URI (e.g. no nginx / hosts entry for `kurianck.fyers`),
/// paste the URL from the address bar into the terminal instead.
pub async fn run_login_callback(config: &FyersConfig) -> Result<String> {
    use tokio::io::AsyncBufReadExt;

    let (tx, mut rx) = oneshot::channel::<String>();
    let state = LoginState {
        config: config.clone(),
        tx: Arc::new(Mutex::new(Some(tx))),
    };

    let app = Router::new()
        .route("/token", get(token_callback))
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 3000));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .context("bind :3000 for Fyers redirect (is another process using port 3000?)")?;

    let login_url = config.login_url("stock_recommender");
    println!("\n=== Fyers login ===");
    println!("1. The redirect URI on your Fyers app must be exactly: {}", config.redirect_uri);
    println!("2. Open this URL, log in, and allow the app:\n{login_url}\n");
    println!("Waiting for the redirect on http://127.0.0.1:3000/token ...");
    if !config.redirect_uri.contains("127.0.0.1:3000") && !config.redirect_uri.contains("localhost:3000") {
        println!(
            "   ({} must forward to localhost:3000 — e.g. an nginx proxy + /etc/hosts entry.)",
            config.redirect_uri
        );
    }
    println!(
        "\nIf the browser shows \"can't reach this site\" after login, copy the FULL URL from the\n\
         address bar (it contains auth_code=...), paste it here and press Enter:"
    );

    let server = tokio::spawn(async move { axum::serve(listener, app.into_make_service()).await });
    let mut stdin = tokio::io::BufReader::new(tokio::io::stdin()).lines();
    let mut stdin_open = true;

    let result = loop {
        tokio::select! {
            token = &mut rx => {
                let token = token.context("login channel closed");
                // Give the HTTP response a moment to flush.
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                break token;
            }
            line = stdin.next_line(), if stdin_open => {
                match line {
                    Ok(Some(l)) if !l.trim().is_empty() => {
                        let code = extract_auth_code(&l);
                        match exchange_auth_code(config, &code).await {
                            Ok(token) => break Ok(token),
                            Err(e) => {
                                println!("That didn't work: {e:#}");
                                println!("Auth codes expire within minutes — log in again and paste the new URL:");
                            }
                        }
                    }
                    Ok(Some(_)) => {}
                    _ => stdin_open = false,
                }
            }
        }
    };
    server.abort();
    result
}

async fn token_callback(
    State(state): State<LoginState>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let Some(code) = params.get("auth_code").cloned() else {
        // Fyers redirects with s=error&message=... when login is denied or misconfigured.
        let msg = format!("Fyers redirect had no auth_code. Query: {params:?}");
        println!("{msg}");
        return Err((StatusCode::BAD_REQUEST, msg));
    };
    println!("Received auth_code from browser, exchanging for an access token...");

    let token = exchange_auth_code(&state.config, &code)
        .await
        .map_err(|e| {
            let msg = format!("validate-authcode failed: {e:#}");
            println!("{msg}\n(Check FYR_APP_N_SCRT = SHA-256 hex of \"FYR_APP_ID:secret\".)");
            (StatusCode::BAD_GATEWAY, msg)
        })?;

    if let Some(tx) = state.tx.lock().await.take() {
        let _ = tx.send(token.clone());
    }

    Ok(Json(json!({
        "s": "ok",
        "message": "Fyers access token saved. You can close this tab and return to the terminal.",
    })))
}

pub async fn exchange_auth_code(config: &FyersConfig, auth_code: &str) -> Result<String> {
    let client = Client::new();
    let body = json!({
        "grant_type": "authorization_code",
        "appIdHash": config.app_id_hash,
        "code": auth_code,
    });

    let resp = client
        .post(format!("{API_BASE}/api/v3/validate-authcode"))
        .header(USER_AGENT, USER_AGENT_VALUE)
        .json(&body)
        .send()
        .await
        .context("validate-authcode request")?;

    let status = resp.status();
    let json: Value = resp.json().await.context("validate-authcode JSON")?;
    if !status.is_success() {
        if json.get("code").and_then(|c| c.as_i64()) == Some(-5) {
            bail!(
                "validate-authcode HTTP {status}: {json}\n\
                 Fyers rejected appIdHash. Diagnostics (no secrets):\n\
                 - FYR_APP_ID = {:?} (should be the full App ID incl. suffix, e.g. XXXXXXXXXX-100){}\n\
                 - hash: {}\n\
                 Fix: set FYR_APP_SECRET to the Secret ID from the Fyers API dashboard \
                 (it is hashed with FYR_APP_ID for you).",
                config.app_id,
                if config.app_id.contains('-') { "" } else { " ⚠ no '-100' style suffix" },
                config.hash_source,
            );
        }
        bail!("validate-authcode HTTP {status}: {json}");
    }

    json.get("access_token")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("validate-authcode missing access_token: {json}"))
}

/// Exchange an auth_code from CLI without starting the server (paste redirect URL or code).
pub async fn login_with_auth_code(auth_code_or_url: &str) -> Result<String> {
    let config = FyersConfig::from_env()?;
    let code = extract_auth_code(auth_code_or_url);
    let token = exchange_auth_code(&config, &code).await?;
    save_cached_token(&token)?;
    Ok(token)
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

fn token_cache_path() -> PathBuf {
    PathBuf::from(TOKEN_CACHE_FILE)
}

#[derive(Serialize, Deserialize)]
struct TokenCache {
    access_token: String,
}

fn load_cached_token() -> Result<Option<String>> {
    let path = token_cache_path();
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let cache: TokenCache = serde_json::from_str(&raw).context("parse token cache")?;
    if cache.access_token.is_empty() {
        Ok(None)
    } else {
        Ok(Some(cache.access_token))
    }
}

pub fn save_cached_token(token: &str) -> Result<()> {
    let path = token_cache_path();
    let cache = TokenCache {
        access_token: token.to_string(),
    };
    std::fs::write(&path, serde_json::to_string_pretty(&cache)?)
        .with_context(|| format!("write {}", path.display()))?;
    // Best-effort restrict permissions on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    info!("saved Fyers token to {}", path.display());
    let _ = Path::new(&path);
    Ok(())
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
    // Minimal encoder for query values (app ids / URIs are simple ASCII).
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b':' => out.push_str("%3A"),
            b'/' => out.push_str("%2F"),
            b'?' => out.push_str("%3F"),
            b'&' => out.push_str("%26"),
            b'=' => out.push_str("%3D"),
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
        let u = "http://kurianck.fyers/token?auth_code=ABC123&state=x";
        assert_eq!(extract_auth_code(u), "ABC123");
        assert_eq!(extract_auth_code("ABC123"), "ABC123");
    }
}
