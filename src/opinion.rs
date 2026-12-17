//! "Second opinion" sources: news headlines (Google News RSS), news tone
//! (GDELT) and retail discussion (Reddit). All read-only, all free.
//!
//! These return raw third-party text plus simple counts. Judging sentiment is
//! left to the LLM, which should treat the text as unverified opinion.
//!
//! Env:
//! - `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET`: optional Reddit "script" or
//!   "web" app credentials. With them, Reddit is called via OAuth
//!   (higher, more reliable rate limits). Without them, public JSON is used.
//! - `OPINION_USER_AGENT`: HTTP user agent (Reddit requires a descriptive one).

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, NaiveDateTime, Utc};
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;

/// Default subreddits for Indian equities.
pub const DEFAULT_SUBREDDITS_IN: &[&str] = &[
    "IndianStockMarket",
    "IndiaInvestments",
    "DalalStreetTalks",
    "StockMarketIndia",
];

/// Default subreddits for US equities.
pub const DEFAULT_SUBREDDITS_US: &[&str] = &["stocks", "investing", "StockMarket", "wallstreetbets"];

fn user_agent() -> String {
    std::env::var("OPINION_USER_AGENT").unwrap_or_else(|_| {
        format!(
            "stock_recommender/{} (read-only research tool)",
            env!("CARGO_PKG_VERSION")
        )
    })
}

pub fn http() -> Client {
    Client::builder()
        .user_agent(user_agent())
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Google News locale for a market code ("IN", "US", "GB", ...).
pub fn news_locale(market: &str) -> (String, String, String) {
    let m = market.trim().to_ascii_uppercase();
    let m = if m.is_empty() { "IN".to_string() } else { m };
    let hl = match m.as_str() {
        "US" => "en-US".to_string(),
        "GB" | "UK" => "en-GB".to_string(),
        _ => format!("en-{m}"),
    };
    let gl = if m == "UK" { "GB".to_string() } else { m.clone() };
    let ceid = format!("{gl}:en");
    (hl, gl, ceid)
}

// ---------------------------------------------------------------- news (RSS)

#[derive(Debug, Clone, Serialize)]
pub struct NewsItem {
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publisher: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub published: Option<DateTime<Utc>>,
    pub url: String,
}

/// Search Google News RSS. `days` maps to the `when:Nd` operator.
pub async fn search_news(
    client: &Client,
    query: &str,
    days: u32,
    market: &str,
    max_items: usize,
) -> Result<Vec<NewsItem>> {
    if query.trim().is_empty() {
        bail!("query is empty");
    }
    let (hl, gl, ceid) = news_locale(market);
    let q = format!("{} when:{}d", query.trim(), days.clamp(1, 365));
    let url = format!(
        "https://news.google.com/rss/search?q={}&hl={hl}&gl={gl}&ceid={ceid}",
        urlencoding::encode(&q)
    );
    let body = client
        .get(&url)
        .send()
        .await
        .context("Google News request failed")?
        .error_for_status()
        .context("Google News returned an error")?
        .bytes()
        .await?;
    let mut items = dedupe_headlines(parse_news_rss(&body)?);
    items.sort_by_key(|i| std::cmp::Reverse(i.published));
    items.truncate(max_items);
    Ok(items)
}

pub fn parse_news_rss(xml: &[u8]) -> Result<Vec<NewsItem>> {
    let channel = rss::Channel::read_from(xml).context("parse news RSS")?;
    Ok(channel
        .items()
        .iter()
        .filter_map(|it| {
            let raw_title = it.title()?.to_string();
            let publisher = it.source().and_then(|s| s.title()).map(str::to_string);
            // Google appends " - Publisher" to titles; strip it when we know the publisher.
            let title = match &publisher {
                Some(p) => raw_title
                    .strip_suffix(&format!(" - {p}"))
                    .unwrap_or(&raw_title)
                    .to_string(),
                None => raw_title,
            };
            Some(NewsItem {
                title,
                publisher,
                published: it.pub_date().and_then(parse_pub_date),
                url: it.link().unwrap_or_default().to_string(),
            })
        })
        .collect())
}

/// Lowercase words longer than 2 characters.
fn headline_words(title: &str) -> std::collections::HashSet<String> {
    title
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 2)
        .map(str::to_lowercase)
        .collect()
}

/// Drop headlines whose word set has Jaccard similarity >= 0.6 with an
/// earlier one (same story syndicated by several publishers). Keeps the first.
pub fn dedupe_headlines(items: Vec<NewsItem>) -> Vec<NewsItem> {
    let mut kept: Vec<(std::collections::HashSet<String>, NewsItem)> = Vec::new();
    for item in items {
        let words = headline_words(&item.title);
        let dup = kept.iter().any(|(k, _)| {
            let union = k.union(&words).count();
            union > 0 && k.intersection(&words).count() as f64 / union as f64 >= 0.6
        });
        if !dup {
            kept.push((words, item));
        }
    }
    kept.into_iter().map(|(_, i)| i).collect()
}

/// RFC 2822 date, tolerating a wrong weekday name (seen in some feeds).
fn parse_pub_date(d: &str) -> Option<DateTime<Utc>> {
    if let Ok(t) = DateTime::parse_from_rfc2822(d) {
        return Some(t.with_timezone(&Utc));
    }
    let rest = d.split_once(", ").map(|(_, r)| r).unwrap_or(d);
    let rest = rest.trim_end_matches(" GMT").trim_end_matches(" UTC");
    NaiveDateTime::parse_from_str(rest, "%d %b %Y %H:%M:%S")
        .ok()
        .map(|n| n.and_utc())
}

/// Headline counts per day (UTC), oldest first: a simple attention signal.
pub fn per_day_counts(items: &[NewsItem]) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for i in items {
        if let Some(d) = i.published {
            *m.entry(d.date_naive().to_string()).or_insert(0) += 1;
        }
    }
    m
}

// ---------------------------------------------------------------- news tone (GDELT)

#[derive(Debug, Clone, Serialize)]
pub struct TonePoint {
    pub date: String,
    /// GDELT average tone: roughly -10 (very negative) .. +10 (very positive).
    pub tone: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToneSummary {
    pub points: Vec<TonePoint>,
    pub average: Option<f64>,
    pub latest: Option<f64>,
}

/// Daily average tone of global news coverage matching `query` (GDELT DOC 2.0).
pub async fn news_tone(client: &Client, query: &str, days: u32) -> Result<ToneSummary> {
    let url = format!(
        "https://api.gdeltproject.org/api/v2/doc/doc?query={}&mode=TimelineTone&format=json&timespan={}d",
        urlencoding::encode(query.trim()),
        days.clamp(1, 90)
    );
    // GDELT rate-limits bursts (HTTP 429); back off 6s then 12s.
    let mut backoff = [6u64, 12].into_iter();
    let resp = loop {
        let resp = client.get(&url).send().await.context("GDELT request failed")?;
        if resp.status() != reqwest::StatusCode::TOO_MANY_REQUESTS {
            break resp;
        }
        match backoff.next() {
            Some(secs) => tokio::time::sleep(std::time::Duration::from_secs(secs)).await,
            None => bail!("GDELT kept rate-limiting; try again in a minute"),
        }
    };
    let text = resp
        .error_for_status()
        .context("GDELT returned an error")?
        .text()
        .await?;
    parse_gdelt_tone(&text)
}

pub fn parse_gdelt_tone(text: &str) -> Result<ToneSummary> {
    let v: Value = serde_json::from_str(text.trim())
        .map_err(|_| anyhow!("GDELT did not return JSON: {}", text.chars().take(160).collect::<String>()))?;
    let data = v
        .pointer("/timeline/0/data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    // GDELT returns 15-minute buckets for short spans; roll up to days.
    let mut by_day: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for p in data {
        let (Some(date), Some(val)) = (
            p.get("date").and_then(Value::as_str),
            p.get("value").and_then(Value::as_f64),
        ) else {
            continue;
        };
        let day = NaiveDateTime::parse_from_str(date, "%Y%m%dT%H%M%SZ")
            .map(|d| d.date().to_string())
            .unwrap_or_else(|_| date.chars().take(8).collect());
        let e = by_day.entry(day).or_insert((0.0, 0));
        e.0 += val;
        e.1 += 1;
    }
    let r = |x: f64| (x * 100.0).round() / 100.0;
    let points: Vec<TonePoint> = by_day
        .into_iter()
        .map(|(date, (sum, n))| TonePoint { date, tone: r(sum / n as f64) })
        .collect();
    let average = if points.is_empty() {
        None
    } else {
        Some(r(points.iter().map(|p| p.tone).sum::<f64>() / points.len() as f64))
    };
    let latest = points.last().map(|p| p.tone);
    Ok(ToneSummary { points, average, latest })
}

// ---------------------------------------------------------------- Reddit

#[derive(Debug, Clone, Serialize)]
pub struct RedditPost {
    pub id: String,
    pub subreddit: String,
    pub title: String,
    /// First ~600 characters of the post body.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub text: String,
    pub score: i64,
    pub upvote_ratio: Option<f64>,
    pub num_comments: i64,
    pub created: Option<DateTime<Utc>>,
    pub url: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RedditComment {
    pub score: i64,
    pub text: String,
    pub created: Option<DateTime<Utc>>,
}

/// App-only OAuth token if credentials are configured.
async fn reddit_token(client: &Client) -> Result<Option<String>> {
    let (Ok(id), Ok(secret)) = (
        std::env::var("REDDIT_CLIENT_ID"),
        std::env::var("REDDIT_CLIENT_SECRET"),
    ) else {
        return Ok(None);
    };
    let v: Value = client
        .post("https://www.reddit.com/api/v1/access_token")
        .basic_auth(id, Some(secret))
        .form(&[("grant_type", "client_credentials")])
        .send()
        .await
        .context("Reddit token request failed")?
        .error_for_status()
        .context("Reddit rejected the app credentials")?
        .json()
        .await?;
    Ok(v.get("access_token").and_then(Value::as_str).map(str::to_string))
}

async fn reddit_get(client: &Client, path_and_query: &str) -> Result<Value> {
    let req = match reddit_token(client).await? {
        Some(tok) => client
            .get(format!("https://oauth.reddit.com{path_and_query}"))
            .bearer_auth(tok),
        None => {
            let (path, query) = path_and_query
                .split_once('?')
                .unwrap_or((path_and_query, ""));
            client.get(format!("https://www.reddit.com{path}.json?{query}"))
        }
    };
    let resp = req.send().await.context("Reddit request failed")?;
    let status = resp.status();
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status == reqwest::StatusCode::FORBIDDEN {
        bail!(
            "Reddit refused the request (HTTP {status}). Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET for reliable access."
        );
    }
    resp.error_for_status()
        .context("Reddit returned an error")?
        .json()
        .await
        .context("Reddit response was not JSON")
}

/// Search posts in the given subreddits. `time` is hour/day/week/month/year/all.
pub async fn search_reddit(
    client: &Client,
    query: &str,
    subreddits: &[String],
    time: &str,
    sort: &str,
    limit: usize,
) -> Result<Vec<RedditPost>> {
    if query.trim().is_empty() {
        bail!("query is empty");
    }
    let subs = subreddits
        .iter()
        .map(|s| s.trim().trim_start_matches("r/").to_string())
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .collect::<Vec<_>>()
        .join("+");
    if subs.is_empty() {
        bail!("no valid subreddits");
    }
    let time = match time {
        "hour" | "day" | "week" | "month" | "year" | "all" => time,
        _ => "month",
    };
    let sort = match sort {
        "relevance" | "new" | "top" | "comments" => sort,
        _ => "relevance",
    };
    let path = format!(
        "/r/{subs}/search?q={}&restrict_sr=1&sort={sort}&t={time}&limit={}",
        urlencoding::encode(query.trim()),
        limit.clamp(1, 100)
    );
    let v = reddit_get(client, &path).await?;
    Ok(parse_reddit_listing(&v))
}

pub fn parse_reddit_listing(v: &Value) -> Vec<RedditPost> {
    v.pointer("/data/children")
        .and_then(Value::as_array)
        .map(|children| {
            children
                .iter()
                .filter_map(|c| c.get("data"))
                .map(|d| {
                    let s = |k: &str| d.get(k).and_then(Value::as_str).unwrap_or_default();
                    RedditPost {
                        id: s("id").to_string(),
                        subreddit: s("subreddit").to_string(),
                        title: s("title").to_string(),
                        text: s("selftext").chars().take(600).collect(),
                        score: d.get("score").and_then(Value::as_i64).unwrap_or(0),
                        upvote_ratio: d.get("upvote_ratio").and_then(Value::as_f64),
                        num_comments: d.get("num_comments").and_then(Value::as_i64).unwrap_or(0),
                        created: d
                            .get("created_utc")
                            .and_then(Value::as_f64)
                            .and_then(|t| DateTime::from_timestamp(t as i64, 0)),
                        url: format!("https://www.reddit.com{}", s("permalink")),
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Top-level comments of a post, best first.
pub async fn reddit_comments(
    client: &Client,
    subreddit: &str,
    post_id: &str,
    limit: usize,
) -> Result<Vec<RedditComment>> {
    let ok = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    let sub = subreddit.trim().trim_start_matches("r/");
    let id = post_id.trim().trim_start_matches("t3_");
    if !ok(sub) || !ok(id) {
        bail!("invalid subreddit or post id");
    }
    let path = format!("/r/{sub}/comments/{id}?sort=top&depth=1&limit={}", limit.clamp(1, 100));
    let v = reddit_get(client, &path).await?;
    let mut out = parse_reddit_comments(&v);
    out.truncate(limit);
    Ok(out)
}

pub fn parse_reddit_comments(v: &Value) -> Vec<RedditComment> {
    v.pointer("/1/data/children")
        .and_then(Value::as_array)
        .map(|children| {
            children
                .iter()
                .filter(|c| c.get("kind").and_then(Value::as_str) == Some("t1"))
                .filter_map(|c| c.get("data"))
                .map(|d| RedditComment {
                    score: d.get("score").and_then(Value::as_i64).unwrap_or(0),
                    text: d
                        .get("body")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .chars()
                        .take(800)
                        .collect(),
                    created: d
                        .get("created_utc")
                        .and_then(Value::as_f64)
                        .and_then(|t| DateTime::from_timestamp(t as i64, 0)),
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_google_news_rss() {
        let xml = br#"<?xml version="1.0"?><rss version="2.0"><channel><title>t</title><link>l</link><description>d</description>
<item><title>SBI Q3 profit jumps 20% - Economic Times</title><link>https://news.google.com/a</link>
<pubDate>Tue, 16 Dec 2026 08:00:00 GMT</pubDate><source url="https://economictimes.com">Economic Times</source></item>
<item><title>No source here</title><link>https://news.google.com/b</link></item>
</channel></rss>"#;
        let items = parse_news_rss(xml).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].title, "SBI Q3 profit jumps 20%");
        assert_eq!(items[0].publisher.as_deref(), Some("Economic Times"));
        assert!(items[0].published.is_some());
        assert_eq!(per_day_counts(&items).get("2026-12-16"), Some(&1));
    }

    #[test]
    fn dedupes_syndicated_headlines() {
        let item = |t: &str| NewsItem {
            title: t.into(),
            publisher: None,
            published: None,
            url: String::new(),
        };
        let out = dedupe_headlines(vec![
            item("SBI Q3 profit jumps 20% on strong loan growth"),
            item("SBI Q3 profit jumps 20% on strong loan growth, beats estimates"),
            item("RBI holds repo rate steady"),
            item("sbi q3 PROFIT jumps 20% on strong loan growth"),
        ]);
        let titles: Vec<_> = out.iter().map(|i| i.title.as_str()).collect();
        assert_eq!(
            titles,
            ["SBI Q3 profit jumps 20% on strong loan growth", "RBI holds repo rate steady"]
        );
    }

    #[test]
    fn parses_gdelt_tone_into_days() {
        let t = r#"{"timeline":[{"series":"Average Tone","data":[
            {"date":"20261215T000000Z","value":-2.0},{"date":"20261215T120000Z","value":-1.0},
            {"date":"20261216T000000Z","value":1.0}]}]}"#;
        let s = parse_gdelt_tone(t).unwrap();
        assert_eq!(s.points.len(), 2);
        assert_eq!(s.points[0].tone, -1.5);
        assert_eq!(s.latest, Some(1.0));
        assert_eq!(s.average, Some(-0.25));
        assert!(parse_gdelt_tone("rate limited").is_err());
    }

    #[test]
    fn parses_reddit() {
        let listing = json!({"data":{"children":[{"kind":"t3","data":{"id":"abc","subreddit":"IndianStockMarket","title":"SBIN undervalued?","selftext":"thoughts","score":42,"upvote_ratio":0.9,"num_comments":7,"created_utc":1765872000.0,"permalink":"/r/IndianStockMarket/comments/abc/x/"}}]}});
        let p = parse_reddit_listing(&listing);
        assert_eq!(p[0].id, "abc");
        assert!(p[0].url.ends_with("/abc/x/"));
        let comments = json!([listing, {"data":{"children":[
            {"kind":"t1","data":{"score":5,"body":"PB is low","created_utc":1765872000.0}},
            {"kind":"more","data":{}}]}}]);
        let c = parse_reddit_comments(&comments);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].text, "PB is low");
    }

    #[test]
    fn locales() {
        assert_eq!(news_locale("in").2, "IN:en");
        assert_eq!(news_locale("US").0, "en-US");
        assert_eq!(news_locale("").1, "IN");
    }
}
