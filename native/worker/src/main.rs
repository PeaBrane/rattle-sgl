//! Native aggregate, rank-zero Dynamo worker for one private Rattle host.
#[path = "../../host/client.rs"]
mod client;
mod events;

use async_trait::async_trait;
use clap::Parser;
use client::{Generation, Output};
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig, GenerateContext, KvEventSource, LLMEngine,
    LLMEngineOutput, LLMEngineOutputExt, LlmRegistration, MetricsBindings, MetricsCtx,
    PreprocessedRequest, RuntimeConfig, WorkerConfig, chunk,
    error::{
        backend_error, cannot_connect, connection_timeout, engine_shutdown, invalid_argument,
        stream_incomplete,
    },
    usage,
};
use futures::stream::BoxStream;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    host_port: u16,
    #[arg(long)]
    model_path: String,
    #[arg(long)]
    served_model_name: String,
    #[arg(long, default_value = "rattle")]
    namespace: String,
    #[command(flatten)]
    runtime: RuntimeConfig,
}

struct Engine {
    port: u16,
    model: String,
    name: String,
    stop: CancellationToken,
    lost: CancellationToken,
}

fn validate(r: &PreprocessedRequest) -> Result<u32, DynamoError> {
    let s = &r.sampling_options;
    let stop = &r.stop_conditions;
    if r.prompt_embeds.is_some()
        || r.multi_modal_data.is_some()
        || r.staged_kv_cleanup
        || r.prefill_result.is_some()
        || r.bootstrap_info.is_some()
        || r.encoder_result.is_some()
        || r.migration_state.is_some()
        || r.kv_hint.is_some()
        || r.routing.as_ref().is_some_and(|h| {
            h.lora_name.is_some()
                || h.cache_namespace.is_some()
                || h.dp_rank.is_some_and(|v| v != 0)
                || h.priority.is_some()
                || h.strict_priority.is_some()
        })
        || r.extra_args.as_ref().is_some_and(|x| {
            !x.is_null()
                && !x
                    .as_object()
                    .is_some_and(|m| m.keys().all(|k| k == "request_type"))
        })
    {
        return Err(invalid_argument(
            "only aggregated text generation is supported",
        ));
    }
    if s.temperature.unwrap_or(0.) != 0.
        || s.n.unwrap_or(1) != 1
        || s.best_of.unwrap_or(1) != 1
        || s.top_p.unwrap_or(1.) != 1.
        || s.min_p.unwrap_or(0.) != 0.
        || !matches!(s.top_k, None | Some(-1..=1))
        || s.frequency_penalty.unwrap_or(0.) != 0.
        || s.presence_penalty.unwrap_or(0.) != 0.
        || s.repetition_penalty.unwrap_or(1.) != 1.
        || s.use_beam_search.unwrap_or(false)
        || s.include_stop_str_in_output.unwrap_or(false)
        || s.seed.is_some()
        || s.guided_decoding.is_some()
        || s.logit_bias.as_ref().is_some_and(|m| !m.is_empty())
        || s.length_penalty.is_some()
        || r.output_options.logprobs.is_some()
        || r.output_options.prompt_logprobs.is_some()
    {
        return Err(invalid_argument("only greedy decoding is supported"));
    }
    if stop.stop.as_ref().is_some_and(|v| !v.is_empty())
        || stop.ignore_eos.unwrap_or(false)
        || stop.min_tokens.unwrap_or(0) != 0
        || stop.max_thinking_tokens.is_some()
        || stop.stop_token_ids.as_ref().is_some_and(|v| !v.is_empty())
        || stop
            .stop_token_ids_visible
            .as_ref()
            .is_some_and(|v| !v.is_empty())
        || stop
            .stop_token_ids_hidden
            .iter()
            .flatten()
            .any(|t| !r.eos_token_ids.contains(t))
    {
        return Err(invalid_argument(
            "only model EOS and max tokens are supported",
        ));
    }
    Ok(stop.max_tokens.unwrap_or(16))
}

fn admission_error(error: client::Error) -> DynamoError {
    match error {
        client::Error::Invalid => invalid_argument("invalid prompt or length"),
        client::Error::Overloaded => {
            backend_error(BackendError::WorkerOverloaded, "host queue full")
        }
        client::Error::Unavailable => cannot_connect("host unavailable"),
        client::Error::Protocol => stream_incomplete("invalid host response"),
    }
}

async fn guarded<T>(
    stopped: impl Future<Output = ()>,
    is_stopped: impl FnOnce() -> bool,
    work: impl Future<Output = Result<T, DynamoError>>,
) -> Result<Option<T>, DynamoError> {
    let result = tokio::select! {
        biased;
        _ = stopped => return Ok(None),
        result = work => result,
    };
    // Stop can arrive inside the poll that makes admission or a read ready.
    if is_stopped() {
        return Ok(None);
    }
    result.map(Some)
}

#[tokio::test]
async fn stop_during_ready_work_wins() {
    for frame in [
        Ok(Output::Token(42)),
        Ok(Output::Stop),
        Ok(Output::Length),
        Err(stream_incomplete("incomplete host output")),
    ] {
        let stop = CancellationToken::new();
        let result = guarded(stop.cancelled(), || stop.is_cancelled(), async {
            stop.cancel();
            frame
        })
        .await;
        assert!(matches!(result, Ok(None)));
    }

    let stop = CancellationToken::new();
    let lease = Arc::new(());
    let result = guarded(stop.cancelled(), || stop.is_cancelled(), async {
        stop.cancel();
        Ok(lease.clone())
    })
    .await;
    assert!(matches!(result, Ok(None)));
    assert_eq!(Arc::strong_count(&lease), 1);
}

#[tokio::test]
async fn distinguish_admission_failures() {
    use dynamo_backend_common::ErrorType;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    for (status, expected) in [
        (429, BackendError::WorkerOverloaded),
        (503, BackendError::CannotConnect),
    ] {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let responder = tokio::spawn(async move {
            let (mut conn, _) = listener.accept().await.unwrap();
            let _ = conn.read(&mut [0; 512]).await.unwrap();
            conn.write_all(format!("HTTP/1.1 {status} Busy\r\n\r\n").as_bytes())
                .await
                .unwrap();
        });
        let rejection = Generation::start(port, &[42], 1).await.err().unwrap();
        responder.await.unwrap();
        assert_eq!(
            admission_error(rejection).error_type(),
            ErrorType::Backend(expected)
        );
    }
}

#[async_trait]
impl LLMEngine for Engine {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        events::ready(self.port)
            .await
            .map_err(|e| engine_shutdown(e.to_string()))?;
        Ok(EngineConfig {
            model: self.model.clone(),
            served_model_name: Some(self.name.clone()),
            llm: Some(LlmRegistration {
                context_length: Some(1152),
                kv_cache_block_size: Some(16),
                total_kv_blocks: Some(256),
                max_num_seqs: Some(8),
                max_num_batched_tokens: Some(1024),
                data_parallel_size: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        })
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        let limit = validate(&request)?;
        let prompt = request.token_ids.len() as u32;
        let admission = timeout(
            Duration::from_secs(5),
            Generation::start(self.port, &request.token_ids, limit),
        );
        let Some(mut lease) = guarded(ctx.stopped(), || ctx.is_stopped(), async {
            admission
                .await
                .map_err(|_| connection_timeout("host admission timeout"))?
                .map_err(admission_error)
        })
        .await?
        else {
            return Ok(Box::pin(futures::stream::once(async {
                Ok(LLMEngineOutput::cancelled())
            })));
        };
        Ok(Box::pin(async_stream::stream! {
            let mut published = 0;
            let terminal = loop {
                let frame = guarded(ctx.stopped(), || ctx.is_stopped(), async {
                    timeout(Duration::from_secs(125), lease.next())
                        .await
                        .map_err(|_| stream_incomplete("host stream timeout"))?
                        .map_err(|_| stream_incomplete("invalid or incomplete host output"))
                }).await;
                match frame {
                    Ok(Some(Output::Token(id))) => {
                        yield Ok(chunk::token(id));
                        published += 1;
                    }
                    Ok(Some(Output::Length)) => break Ok(LLMEngineOutput::length()),
                    Ok(Some(Output::Stop)) => break Ok(LLMEngineOutput::stop()),
                    Ok(Some(Output::Cancelled) | None) => break Ok(LLMEngineOutput::cancelled()),
                    Err(error) => break Err(error),
                }
            };
            drop(lease);
            yield terminal.map(|output| output.with_usage(usage(prompt, published)));
        }))
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        let (port, stop, lost) = (self.port, self.stop.clone(), self.lost.clone());
        Ok(vec![KvEventSource::Push {
            dp_rank: 0,
            on_ready: Box::new(move |publisher| {
                tokio::spawn(async move {
                    if let Err(error) = events::publish(port, publisher, stop).await {
                        eprintln!("KV publisher failed: {error}");
                        lost.cancel();
                    }
                });
                Ok(())
            }),
        }])
    }

    async fn setup_metrics(&self, _: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        let (port, stop) = (self.port, self.stop.clone());
        Ok(MetricsBindings {
            dp_ranks: vec![0],
            on_publisher_ready: Some(Box::new(move |publisher| {
                tokio::spawn(events::metrics(port, publisher, stop));
                Ok(())
            })),
        })
    }

    async fn engine_lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        engine_shutdown("lost KV publisher or token host")
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.stop.cancel();
        Ok(())
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let config = WorkerConfig {
        namespace: args.namespace,
        component: "rattle".into(),
        model_name: args.model_path.clone(),
        served_model_name: Some(args.served_model_name.clone()),
        runtime: args.runtime,
        ..Default::default()
    };
    let engine = Engine {
        port: args.host_port,
        model: args.model_path,
        name: args.served_model_name,
        stop: CancellationToken::new(),
        lost: CancellationToken::new(),
    };
    dynamo_backend_common::run(Arc::new(engine), config)
}
