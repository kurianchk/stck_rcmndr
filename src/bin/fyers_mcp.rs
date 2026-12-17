//! `fyers_mcp`: stdio MCP server exposing read-only Fyers tools.
//!
//! Register it with any MCP client, e.g. Claude Desktop / Claude Code / Cursor:
//! `{"command": "/path/to/fyers_mcp", "env": {"FYR_APP_ID": "...", "FYR_APP_N_SCRT": "..."}}`

use anyhow::Result;
use rmcp::{transport::stdio, ServiceExt};
use stock_recommender::FyersMcp;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    // MCP clients start servers from other folders; also read the repo's .env.
    dotenvy::from_path(concat!(env!("CARGO_MANIFEST_DIR"), "/.env")).ok();
    // stdout carries the MCP protocol; logs must go to stderr.
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    tracing::info!("starting fyers_mcp (stdio)");
    let service = FyersMcp::new().serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
