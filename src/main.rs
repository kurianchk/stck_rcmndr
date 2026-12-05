//! CLI for the stock buy-date recommender.

use std::collections::HashMap;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use tracing_subscriber::EnvFilter;

use stock_recommender::adk_predictor::{AdkPricePredictor, Predictor};
use stock_recommender::fyers::{self, FyersClient, FyersConfig};
use stock_recommender::market::{demo_universe, fetch_yahoo_history, PriceHistory};
use stock_recommender::recommend::{
    tickers_match, RecommendRequest, Recommendation, Recommender, TickerThreshold,
};

#[derive(Parser, Debug)]
#[command(
    name = "stock_recommender",
    about = "Predict when stocks may hit your buy threshold (Google ADK / Gemini)",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Comma-separated tickers. Default universe depends on --source
    /// (demo/yahoo: AAPL,MSFT,GOOG,NVDA,AMZN; fyers: SBIN,RELIANCE,TCS,INFY,HDFCBANK).
    /// Fyers accepts short names (SBIN) or full symbols (NSE:SBIN-EQ).
    #[arg(long)]
    tickers: Option<String>,

    /// Buy thresholds as TICKER:PRICE pairs, e.g. AAPL:180,MSFT:400 or SBIN:700,NSE:TCS-EQ:3500
    #[arg(long, value_delimiter = ',')]
    buy_below: Vec<String>,

    /// Forecast horizon in trading days
    #[arg(long, default_value_t = 60)]
    horizon: u32,

    /// Minimum hit probability (0..1) to accept a candidate
    #[arg(long, default_value_t = 0.55)]
    min_confidence: f64,

    /// Price history source
    #[arg(long, value_enum, default_value_t = SourceArg::Demo)]
    source: SourceArg,

    /// Shortcut for --source yahoo (kept for backwards compatibility)
    #[arg(long)]
    live: bool,

    /// Predictor backend
    #[arg(long, value_enum, default_value_t = PredictorArg::Auto)]
    predictor: PredictorArg,

    /// Pretty-print JSON only
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Log in to Fyers and cache the access token in .fyers_token
    Login {
        /// Skip the local callback server: paste the auth_code or the full redirect URL
        #[arg(long)]
        auth_code: Option<String>,
    },
    /// Print the Fyers login URL without starting anything
    LoginUrl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SourceArg {
    /// Synthetic offline series
    Demo,
    /// Yahoo Finance public chart API
    Yahoo,
    /// Fyers API v3 (NSE/BSE; run `login` first)
    Fyers,
}

#[derive(Clone, Debug, ValueEnum)]
enum PredictorArg {
    Auto,
    Adk,
    PythonAdk,
    Heuristic,
}

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cli = Cli::parse();

    match &cli.command {
        Some(Command::Login { auth_code }) => {
            match auth_code {
                // login_with_auth_code already caches the token.
                Some(code) => {
                    fyers::login_with_auth_code(code).await?;
                }
                None => {
                    let config = FyersConfig::from_env()?;
                    let token = fyers::run_login_callback(&config).await?;
                    fyers::save_cached_token(&token)?;
                }
            }
            println!("Fyers login OK — access token saved to .fyers_token");
            return Ok(());
        }
        Some(Command::LoginUrl) => {
            println!("{}", FyersConfig::from_env()?.login_url("stock_recommender"));
            return Ok(());
        }
        None => {}
    }

    apply_predictor_env(&cli.predictor);

    let histories = load_histories(&cli).await?;
    let thresholds = resolve_thresholds(&cli, &histories)?;
    let predictor = AdkPricePredictor::from_env();

    eprintln!(
        "predictor={:?}  universe={}  horizon={}d  min_confidence={:.0}%",
        predictor.kind(),
        histories.len(),
        cli.horizon,
        cli.min_confidence * 100.0
    );

    let mut pairs = Vec::new();
    for (h, t) in histories.iter().zip(&thresholds) {
        let forecast = predictor.predict(h, cli.horizon, t.buy_below).await?;
        pairs.push((h.clone(), forecast));
    }

    let req = RecommendRequest {
        horizon_days: cli.horizon,
        min_confidence: cli.min_confidence,
        buy_thresholds: thresholds,
    };
    let recommendation = Recommender::recommend(&pairs, &req);

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&recommendation)?);
    } else {
        print_human(&recommendation);
    }

    Ok(())
}

fn apply_predictor_env(arg: &PredictorArg) {
    match arg {
        PredictorArg::Auto => {}
        PredictorArg::Adk => std::env::set_var("PREDICTOR", "adk"),
        PredictorArg::PythonAdk => std::env::set_var("PREDICTOR", "python_adk"),
        PredictorArg::Heuristic => std::env::set_var("PREDICTOR", "heuristic"),
    }
}

fn source(cli: &Cli) -> SourceArg {
    if cli.live && cli.source == SourceArg::Demo {
        SourceArg::Yahoo
    } else {
        cli.source
    }
}

fn parse_ticker_list(list: &str) -> Vec<String> {
    list.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

async fn load_histories(cli: &Cli) -> Result<Vec<PriceHistory>> {
    let tickers = cli.tickers.as_deref().map(parse_ticker_list);
    match source(cli) {
        SourceArg::Fyers => {
            let client = FyersClient::connect(false).await?;
            let symbols = tickers.unwrap_or_else(|| {
                fyers::default_universe().into_iter().map(String::from).collect()
            });
            let mut out = Vec::new();
            for s in &symbols {
                out.push(
                    client
                        .fetch_recent_history(s)
                        .await
                        .with_context(|| format!("fetch {s} from Fyers"))?,
                );
            }
            Ok(out)
        }
        SourceArg::Yahoo => {
            let symbols = tickers.unwrap_or_else(|| {
                ["AAPL", "MSFT", "GOOG", "NVDA", "AMZN"].map(String::from).to_vec()
            });
            let mut out = Vec::new();
            for t in &symbols {
                out.push(fetch_yahoo_history(t, "6mo").await.with_context(|| format!("fetch {t}"))?);
            }
            Ok(out)
        }
        SourceArg::Demo => match tickers {
            None => Ok(demo_universe()),
            Some(list) => Ok(list
                .iter()
                .map(|t| {
                    let u = t.to_ascii_uppercase();
                    let start = match u.as_str() {
                        "AAPL" => 195.0,
                        "MSFT" => 420.0,
                        "GOOG" | "GOOGL" => 175.0,
                        "NVDA" => 130.0,
                        "AMZN" => 190.0,
                        _ => 100.0,
                    };
                    let drift = match u.as_str() {
                        "NVDA" | "MSFT" => 0.001,
                        _ => -0.0008,
                    };
                    stock_recommender::market::demo_history(t, 120, start, drift)
                })
                .collect()),
        },
    }
}

fn resolve_thresholds(cli: &Cli, histories: &[PriceHistory]) -> Result<Vec<TickerThreshold>> {
    let mut map: HashMap<String, f64> = HashMap::new();
    for item in &cli.buy_below {
        // rsplit so full Fyers symbols work: "NSE:SBIN-EQ:700" → ("NSE:SBIN-EQ", "700")
        let (ticker, price) = item
            .rsplit_once(':')
            .with_context(|| format!("expected TICKER:PRICE, got {item}"))?;
        map.insert(
            ticker.trim().to_ascii_uppercase(),
            price.trim().parse().context("price must be a number")?,
        );
    }

    // Default: buy 8% below latest close when not specified.
    let mut out = Vec::new();
    for h in histories {
        // Match "SBIN" to "NSE:SBIN-EQ" as well as exact names.
        let buy_below = map
            .iter()
            .find(|(k, _)| tickers_match(k, &h.ticker))
            .map(|(_, v)| *v)
            .or_else(|| h.latest_close().map(|c| (c * 0.92 * 100.0).round() / 100.0))
            .unwrap_or(0.0);
        out.push(TickerThreshold {
            ticker: h.ticker.clone(),
            buy_below,
        });
    }
    Ok(out)
}

fn print_human(rec: &Recommendation) {
    match rec {
        Recommendation::BuyCandidates { ranked } => {
            println!("BUY CANDIDATES ({})\n", ranked.len());
            for (i, c) in ranked.iter().enumerate() {
                let w = &c.window;
                let cur = currency(&w.ticker);
                println!(
                    "{}. {} — buy on or around {} (expected ~{cur}{:.2}, threshold ≤ {cur}{:.2})",
                    i + 1,
                    w.ticker,
                    w.earliest_date,
                    w.expected_price,
                    w.buy_threshold
                );
                println!(
                    "   confidence {:.0}% | source={} | {}",
                    w.hit_probability * 100.0,
                    c.forecast.source,
                    w.rationale
                );
            }
        }
        Recommendation::NoOpportunity(report) => {
            println!("NO_OPPORTUNITY");
            println!("{}\n", report.message);
            println!("Filter breakdown:");
            println!(
                "  never crosses horizon: {}",
                join_or_none(&report.filter.rejected_never_crosses)
            );
            println!(
                "  low confidence:        {}",
                join_or_none(&report.filter.rejected_low_confidence)
            );
            println!(
                "  missing threshold:     {}",
                join_or_none(&report.filter.rejected_missing_threshold)
            );
            println!("\nSuggestions:");
            for s in &report.suggestions {
                println!("  - {s}");
            }
        }
    }
}

fn currency(ticker: &str) -> &'static str {
    let t = ticker.to_ascii_uppercase();
    if t.starts_with("NSE:") || t.starts_with("BSE:") || t.ends_with(".NS") || t.ends_with(".BO") {
        "₹"
    } else {
        "$"
    }
}

fn join_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "—".into()
    } else {
        items.join(", ")
    }
}
