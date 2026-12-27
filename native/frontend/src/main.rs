//! Experimental, loopback-only Dynamo frontend for one or more Rattle token hosts.
//! The response socket is also the request lease. Dropping it signals Stop.

mod cli;
#[path = "../../host/client.rs"]
mod client;
mod routing;
mod tool_turn;
use client::Output;
use std::net::Ipv4Addr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dynamo_server::pipeline::{load_formatter_from_file, load_tokenizer_from_file};
use dynamo_server::{
    EngineCapacity, EngineError, EngineHealth, EngineInfo, FinishReason, FrontendServer,
    GenerateOutput, GenerateRequest, GenerateStream, GenerationUsage, InferenceEngine,
    ServerConfig,
};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

struct Host {
    info: EngineInfo,
    hosts: routing::Hosts,
}

fn plan(req: &GenerateRequest) -> Result<(&[u32], u32), EngineError> {
    let tokens = req
        .input
        .token_ids()
        .ok_or_else(|| EngineError::unsupported("expected tokens"))?;
    let stop = &req.stopping;
    let limit = stop.max_tokens.unwrap_or(16);
    let s = &req.sampling;
    if s.temperature.unwrap_or(0.) != 0.
        || s.top_p.unwrap_or(1.) != 1.
        || s.top_k.is_some()
        || s.min_p.unwrap_or(0.) != 0.
        || s.frequency_penalty.unwrap_or(0.) != 0.
        || s.presence_penalty.unwrap_or(0.) != 0.
        || s.repetition_penalty.unwrap_or(1.) != 1.
        || s.seed.is_some()
        || !stop.stop_strings.is_empty()
        || !stop.stop_token_ids.is_empty()
        || stop.ignore_eos
        || stop.include_stop_in_output
        || stop.min_tokens.unwrap_or(0) != 0
        || req.logprobs.return_output_logprobs
        || req.logprobs.top_logprobs.is_some()
        || req.guided.is_some()
        || req.kv.cache_salt.is_some()
        || req.kv.bypass_prefix_cache
        || req.lora_name.is_some()
        || req.priority.is_some()
        || req.target_dp_rank.is_some_and(|r| r != 0)
        || !req.extra.is_empty()
    {
        return Err(EngineError::unsupported(
            "only plain greedy generation is supported",
        ));
    }
    Ok((tokens, limit))
}

fn translate(error: client::Error) -> EngineError {
    match error {
        client::Error::Invalid => EngineError::invalid_argument("invalid prompt or length"),
        client::Error::Overloaded => EngineError::overloaded("Rattle queue full"),
        client::Error::Unavailable => EngineError::overloaded("Rattle host unavailable"),
        client::Error::Protocol => EngineError::internal("invalid or incomplete Rattle stream"),
    }
}

async fn guarded<T>(
    cancel: &CancellationToken,
    secs: u64,
    work: impl Future<Output = Result<T, client::Error>>,
) -> Result<T, EngineError> {
    let result = tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(EngineError::cancelled("request stopped")),
        result = timeout(Duration::from_secs(secs), work) => result.unwrap_or(Err(client::Error::Protocol)).map_err(translate),
    };
    // The read itself can race with Abort after select's first cancellation poll.
    if cancel.is_cancelled() {
        return Err(EngineError::cancelled("request stopped"));
    }
    result
}

#[async_trait]
impl InferenceEngine for Host {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    async fn health(&self) -> EngineHealth {
        if self.hosts.ready().await {
            EngineHealth::ready()
        } else {
            EngineHealth::not_ready("no ready Rattle host")
        }
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError> {
        let (tokens, limit) = plan(&request)?;
        let mut lease = guarded(&cancel, 5, self.hosts.start(tokens, limit, &cancel)).await?;
        let prompt_tokens = tokens.len() as u32;
        Ok(Box::pin(async_stream::try_stream! {
            loop {
                let reason = match guarded(&cancel,125,lease.next()).await? {
                    Output::Token(token)=>{yield GenerateOutput::token(token); continue;}
                    Output::Stop => FinishReason::Stop,
                    Output::Length => FinishReason::Length,
                    Output::Cancelled=>Err(EngineError::cancelled("request stopped"))?,
                };
                let usage=GenerationUsage { prompt_tokens, completion_tokens:lease.count, ..Default::default() };
                yield GenerateOutput::finished(reason, Some(usage));
                break;
            }
        }))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let args = cli::parse(&argv).ok_or_else(|| anyhow::anyhow!(cli::USAGE))?;
    let parser_family = if args.tools {
        Some(tool_turn::register()?)
    } else {
        None
    };
    let assets = Path::new(args.assets);
    let tokenizer = load_tokenizer_from_file(&assets.join("tokenizer.json"))?;
    let formatter = load_formatter_from_file(&assets.join("tokenizer_config.json"))
        .ok_or_else(|| anyhow::anyhow!("missing or invalid chat template"))?;
    let mut info = EngineInfo::new("rattle-sgl", args.model.to_owned(), 1152);
    info.supports_text_input = false;
    info.max_output_tokens = Some(128);
    info.capacity = EngineCapacity {
        kv_block_size: Some(16),
        total_kv_blocks: Some(256),
        max_running_requests: Some(8),
        max_batched_tokens: Some(1024),
        max_loras: None,
    };
    let host = Host {
        info,
        hosts: routing::Hosts::new(args.target)?,
    };
    let config = ServerConfig {
        parser_family,
        host: Ipv4Addr::LOCALHOST.to_string(),
        http_port: Some(args.http_port),
        grpc_port: None,
        multiplex_grpc_on_http: true,
        write_idle_timeout: Duration::from_secs(5),
        ..Default::default()
    };
    FrontendServer::builder(Arc::new(host))
        .config(config)
        .tokenizer(tokenizer)
        .formatter(formatter)
        .serve()
        .await
}

#[cfg(test)]
mod tests {
    use dynamo_server::openengine_proto::v1 as pb;
    use pb::control_client::ControlClient;
    use pb::generate_response::Event;
    use pb::inference_client::InferenceClient;

    #[tokio::test]
    async fn abort_during_ready_read_wins() {
        let cancel = tokio_util::sync::CancellationToken::new();
        let result = super::guarded(&cancel, 1, async {
            cancel.cancel();
            Ok(super::Output::Stop)
        })
        .await;
        assert!(result.is_err());
    }

    // The fault harness holds the second device reply until Abort has arrived.
    #[tokio::test]
    #[ignore = "run with tests.native_frontend and the held worker"]
    async fn openengine_abort() -> anyhow::Result<()> {
        let port: u16 = std::env::var("RATTLE_TEST_PORT")?.parse()?;
        let url = format!("http://localhost:{port}");
        let mut control = ControlClient::connect(url.clone()).await?;
        let info = control
            .get_server_info(pb::GetServerInfoRequest {})
            .await?
            .into_inner();
        assert_eq!(info.engine_name, "rattle-sgl");
        let model = control
            .get_model_info(pb::GetModelInfoRequest {
                model: "mock".into(),
            })
            .await?
            .into_inner();
        assert_eq!(model.served_model_name, "mock");
        let mut client = InferenceClient::connect(url).await?;
        let mut stream = client
            .generate(pb::GenerateRequest {
                request_id: "held".into(),
                model: "mock".into(),
                input: Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
                    ids: vec![65, 66],
                })),
                ..Default::default()
            })
            .await?
            .into_inner();
        let frame = stream.message().await?.expect("missing first token");
        assert_eq!(frame.request_id, "held");
        let Some(Event::Token(item)) = frame.event else {
            panic!("unexpected first event")
        };
        assert_eq!(item.tokens.len(), 1);
        assert_eq!(
            item.tokens[0].token_id,
            std::env::var("RATTLE_TEST_TOKEN")?.parse::<u32>()?
        );
        let response = control
            .abort(pb::AbortRequest {
                target: Some(pb::abort_request::Target::RequestId("held".into())),
            })
            .await?
            .into_inner();
        assert_eq!(response.status, pb::AbortStatus::Aborted as i32);
        let event = stream.message().await?.expect("missing cancellation").event;
        assert!(
            matches!(event, Some(Event::Error(e)) if e.code == pb::ErrorCode::Cancelled as i32)
        );
        assert!(stream.message().await?.is_none());

        let mut followup = client
            .generate(pb::GenerateRequest {
                request_id: "next".into(),
                model: "mock".into(),
                input: Some(pb::generate_request::Input::Prompt("AB".into())),
                ..Default::default()
            })
            .await?
            .into_inner();
        let first = followup.message().await?.expect("missing follow-up token");
        assert_eq!(first.request_id, "next");
        let Some(Event::Token(output)) = first.event else {
            panic!("unexpected follow-up event")
        };
        assert_eq!(output.tokens[0].token_id, item.tokens[0].token_id);
        let last = followup.message().await?.expect("missing finish");
        assert_eq!(last.request_id, "next");
        assert!(
            matches!(last.event, Some(Event::Finished(f)) if f.reason == pb::FinishReason::Stop as i32)
        );
        let usage = last.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (2, 1));
        assert!(followup.message().await?.is_none());
        Ok(())
    }
}
