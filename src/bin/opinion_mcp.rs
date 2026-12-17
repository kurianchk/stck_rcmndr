//! `opinion_mcp`: stdio MCP server for news, news tone and Reddit (second opinion).
//!
//! Register it with any MCP client, e.g. Claude Desktop / Claude Code / Cursor:
//! `{"command": "/path/to/opinion_mcp", "env": {"REDDIT_CLIENT_ID": "...", "REDDIT_CLIENT_SECRET": "..."}}`

use anyhow::Result;
use rmcp::{transport::stdio, ServiceExt};
use stock_recommender::OpinionMcp;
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

    tracing::info!("starting opinion_mcp (stdio)");
    let service = OpinionMcp::new().serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
