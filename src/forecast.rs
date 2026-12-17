//! Forecast types and buy-window detection.

use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};

use crate::market::PriceHistory;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictedPoint {
    pub date: NaiveDate,
    pub expected_price: f64,
    /// Optional lower confidence bound.
    pub low: Option<f64>,
    /// Optional upper confidence bound.
    pub high: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriceForecast {
    pub ticker: String,
    pub horizon_days: u32,
    pub points: Vec<PredictedPoint>,
    /// Model-estimated probability of hitting the buy threshold within horizon (0..1).
    pub hit_probability: f64,
    pub rationale: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuyWindow {
    pub ticker: String,
    pub buy_threshold: f64,
    pub earliest_date: NaiveDate,
    pub expected_price: f64,
    pub hit_probability: f64,
    pub rationale: String,
}

impl PriceForecast {
    /// First day where expected (or low) price is at/below the buy threshold.
    pub fn first_buy_date(&self, buy_threshold: f64) -> Option<BuyWindow> {
        for p in &self.points {
            let probe = p.low.unwrap_or(p.expected_price);
            if probe <= buy_threshold || p.expected_price <= buy_threshold {
                return Some(BuyWindow {
                    ticker: self.ticker.clone(),
                    buy_threshold,
                    earliest_date: p.date,
                    expected_price: p.expected_price,
                    hit_probability: self.hit_probability,
                    rationale: self.rationale.clone(),
                });
            }
        }
        None
    }
}

/// Standard normal CDF (Abramowitz–Stegun 7.1.26 erf approximation, |err| < 1.5e-7).
fn norm_cdf(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = 1.0 - poly * (-z * z).exp();
    if x >= 0.0 {
        0.5 * (1.0 + erf)
    } else {
        0.5 * (1.0 - erf)
    }
}

/// Probability that a GBM starting at `spot` touches `barrier` (below spot) within
/// `days` steps, given per-step simple-return mean `mean` and volatility `std`.
pub fn barrier_hit_probability(spot: f64, barrier: f64, mean: f64, std: f64, days: f64) -> f64 {
    if spot <= barrier {
        return 1.0;
    }
    if barrier <= 0.0 || days <= 0.0 || std <= 0.0 {
        return 0.0;
    }
    let mu = mean - 0.5 * std * std; // log-price drift
    let b = (barrier / spot).ln(); // < 0
    let sd = std * days.sqrt();
    let p = norm_cdf((b - mu * days) / sd)
        + (2.0 * mu * b / (std * std)).exp() * norm_cdf((b + mu * days) / sd);
    p.clamp(0.0, 1.0)
}

/// Simple local fallback: drift + volatility from recent returns (no LLM).
///
/// `hit_probability` is the first-passage probability of reaching `buy_below`
/// within the horizon (previously a hard-coded 0.5, which sat below the default
/// 0.55 `min_confidence` and caused every run to return NO_OPPORTUNITY).
pub fn heuristic_forecast(history: &PriceHistory, horizon_days: u32, buy_below: f64) -> PriceForecast {
    let closes = history.closes();
    let last = *closes.last().unwrap_or(&100.0);
    let returns: Vec<f64> = closes.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect();
    let n = returns.len().max(1) as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt().max(0.002);

    let mut points = Vec::new();
    let mut price = last;
    let mut date = history
        .bars
        .last()
        .map(|b| b.date)
        .unwrap_or_else(|| chrono::Utc::now().date_naive());

    for day in 1..=horizon_days {
        // Advance calendar, skip weekends.
        loop {
            date = date + chrono::Duration::days(1);
            if date.weekday().number_from_monday() <= 5 {
                break;
            }
        }
        price *= 1.0 + mean;
        let band = price * std * (day as f64).sqrt() * 1.65;
        points.push(PredictedPoint {
            date,
            expected_price: (price * 100.0).round() / 100.0,
            low: Some(((price - band) * 100.0).round() / 100.0),
            high: Some(((price + band) * 100.0).round() / 100.0),
        });
    }

    PriceForecast {
        ticker: history.ticker.clone(),
        horizon_days,
        points,
        hit_probability: barrier_hit_probability(last, buy_below, mean, std, horizon_days as f64),
        rationale: format!(
            "Heuristic drift={mean:.5}/day vol≈{std:.4} from {} bars",
            closes.len()
        ),
        source: "heuristic".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::market::demo_history;

    #[test]
    fn declining_series_finds_buy() {
        let h = demo_history("X", 60, 100.0, -0.01);
        let last = h.latest_close().unwrap();
        let f = heuristic_forecast(&h, 40, last * 0.95);
        let window = f.first_buy_date(last * 0.95);
        assert!(window.is_some());
        assert!(f.hit_probability > 0.5);
    }

    #[test]
    fn barrier_probability_sane() {
        assert_eq!(barrier_hit_probability(100.0, 100.0, 0.0, 0.01, 10.0), 1.0);
        let near = barrier_hit_probability(100.0, 98.0, 0.0, 0.01, 60.0);
        let far = barrier_hit_probability(100.0, 70.0, 0.0, 0.01, 60.0);
        assert!(near > 0.7 && far < 0.01, "near={near} far={far}");
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((norm_cdf(1.96) - 0.975).abs() < 1e-3);
    }

    #[test]
    fn default_demo_universe_is_not_always_empty() {
        // Regression: defaults (8% below close, 60d, 0.55 confidence) used to reject everything.
        let mut accepted = 0;
        for h in crate::market::demo_universe() {
            let thr = h.latest_close().unwrap() * 0.92;
            let f = heuristic_forecast(&h, 60, thr);
            if f.first_buy_date(thr).is_some() && f.hit_probability >= 0.55 {
                accepted += 1;
            }
        }
        assert!(accepted > 0);
    }
}
