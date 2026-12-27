//! Experimental, loopback-only Dynamo frontend for one Rattle token host.
//! The response socket is also the request lease. Dropping it signals Stop.

use std::fmt::Write as _;
use std::net::Ipv4Addr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_server::pipeline::{load_formatter_from_file, load_tokenizer_from_file};
use dynamo_server::{
    EngineCapacity, EngineError, EngineInfo, FinishReason, FrontendServer, GenerateOutput,
    GenerateRequest, GenerateStream, GenerationUsage, InferenceEngine, ServerConfig,
};
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Take};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

struct Host {
    info: EngineInfo,
    port: u16,
    next_id: AtomicU64,
}

fn plan(req: &GenerateRequest) -> Result<(String, GenerationUsage, u32), EngineError> {
    let tokens = req
        .input
        .token_ids()
        .ok_or_else(|| EngineError::unsupported("expected tokens"))?;
    let stop = &req.stopping;
    let limit = stop.max_tokens.unwrap_or(16);
    if tokens.is_empty()
        || tokens.len() > 1024
        || tokens.iter().any(|&id| id >= 151936)
        || !(1..=128).contains(&limit)
    {
        return Err(EngineError::invalid_argument(
            "token or length out of range",
        ));
    }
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
    let mut body = limit.to_string();
    for token in tokens {
        write!(body, " {token}").unwrap();
    }
    Ok((
        body,
        GenerationUsage {
            prompt_tokens: tokens.len() as u32,
            ..Default::default()
        },
        limit,
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    id: u64,
    token: Option<u32>,
    finish_reason: Option<String>,
}

type Lease = BufReader<Take<TcpStream>>;

fn protocol_error() -> EngineError {
    EngineError::internal("invalid or incomplete Rattle stream")
}

// Private protocol from src/wire.rt. One response per socket, no chunk encoding.
// A complete 128-token response fits under 16 KiB, including headers and trailer.
async fn line(lease: &mut Lease) -> Result<String, EngineError> {
    let mut data = String::new();
    lease
        .read_line(&mut data)
        .await
        .map_err(|_| protocol_error())?;
    if !data.ends_with('\n') || data.len() > 512 {
        return Err(protocol_error());
    }
    Ok(data)
}

async fn open(port: u16, id: u64, body: String) -> Result<Lease, EngineError> {
    let mut socket = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
        .await
        .map_err(|_| EngineError::overloaded("Rattle host unavailable"))?;
    let request = format!(
        "POST /generate/{id} HTTP/1.1\r\nHost: localhost:{port}\r\n\
        Content-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    socket
        .write_all(request.as_bytes())
        .await
        .map_err(|_| protocol_error())?;
    let mut lease = BufReader::new(socket.take(16 * 1024));
    match line(&mut lease).await?.split_whitespace().nth(1) {
        Some("200") => {}
        Some("429" | "503") => return Err(EngineError::overloaded("Rattle at capacity")),
        Some("400") => return Err(EngineError::invalid_argument("Rattle rejected prompt")),
        _ => return Err(protocol_error()),
    }
    let mut is_sse = false;
    loop {
        let header = line(&mut lease).await?;
        if header == "\r\n" {
            break;
        }
        is_sse |= header.starts_with("Content-Type: text/event-stream;");
    }
    if !is_sse {
        return Err(protocol_error());
    }
    Ok(lease)
}

async fn next_frame(lease: &mut Lease, id: u64) -> Result<Frame, EngineError> {
    let data = line(lease).await?;
    let json = data.strip_prefix("data: ").ok_or_else(protocol_error)?;
    let frame: Frame = serde_json::from_str(json).map_err(|_| protocol_error())?;
    if frame.id != id
        || line(lease).await? != "\n"
        || frame.token.is_some() == frame.finish_reason.is_some()
    {
        return Err(protocol_error());
    }
    if frame.finish_reason.is_some()
        && (line(lease).await? != "data: [DONE]\n" || line(lease).await? != "\n")
    {
        return Err(protocol_error());
    }
    Ok(frame)
}

async fn guarded<T>(
    cancel: &CancellationToken,
    secs: u64,
    work: impl Future<Output = Result<T, EngineError>>,
) -> Result<T, EngineError> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(EngineError::cancelled("request stopped")),
        result = timeout(Duration::from_secs(secs), work) => result.map_err(|_| protocol_error())?,
    }
}

#[async_trait]
impl InferenceEngine for Host {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<GenerateStream, EngineError> {
        let (body, mut usage, limit) = plan(&request)?;
        // Public request IDs are reusable. Only the private monotonically
        // increasing handle ever names an attempt on this host.
        let id = self
            .next_id
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| EngineError::overloaded("request IDs exhausted"))?;
        let mut lease = guarded(&cancel, 5, open(self.port, id, body)).await?;
        Ok(Box::pin(async_stream::try_stream! {
            loop {
                let frame = guarded(&cancel, 125, next_frame(&mut lease, id)).await?;
                if let Some(token) = frame.token {
                    if token >= 151936 || usage.completion_tokens == limit { Err(protocol_error())?; }
                    usage.completion_tokens += 1;
                    yield GenerateOutput::token(token);
                    continue;
                }
                let reason = match frame.finish_reason.as_deref() {
                    Some("stop") => FinishReason::Stop,
                    Some("length") if usage.completion_tokens == limit => FinishReason::Length,
                    // An error bypasses normal parser finalization, so cancellation
                    // cannot flush uncommitted UTF-8 or buffered tool arguments.
                    Some("cancelled" | "slow_client") => Err(EngineError::cancelled("request stopped"))?,
                    _ => Err(protocol_error())?,
                };
                yield GenerateOutput::finished(reason, Some(usage));
                break;
            }
        }))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let [_, host_port, http_port, model, assets]: [String; 5] = std::env::args()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            anyhow::anyhow!("usage: rattle-dynamo HOST_PORT HTTP_PORT MODEL ASSETS_DIR")
        })?;
    let assets = Path::new(&assets);
    let tokenizer = load_tokenizer_from_file(&assets.join("tokenizer.json"))?;
    let formatter = load_formatter_from_file(&assets.join("tokenizer_config.json"))
        .ok_or_else(|| anyhow::anyhow!("missing or invalid chat template"))?;
    let mut info = EngineInfo::new("rattle-sgl", model, 1152);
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
        port: host_port.parse()?,
        next_id: AtomicU64::new(1),
    };
    let config = ServerConfig {
        host: Ipv4Addr::LOCALHOST.to_string(),
        http_port: Some(http_port.parse()?),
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
