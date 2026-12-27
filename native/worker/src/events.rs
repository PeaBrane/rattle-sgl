//! The host is the only authority on residency. Never derive events from
//! admission, a token stream or a worker's unacknowledged page table.
use std::collections::HashMap;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use dynamo_backend_common::{ComponentSnapshot, KvEventPublisher, SnapshotPublisher};
use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData as Change, KvCacheRemoveData, KvCacheStoreData,
};
use dynamo_kv_events::zmq_wire::create_stored_blocks;
use dynamo_kv_hashing::routing::{
    BlockHashOptions, compute_block_hash_for_seq, compute_next_seq_hash,
};
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{sleep, timeout};
use tokio_util::sync::CancellationToken;

type Page = [u32; 16];
type Pages = Vec<(usize, Page)>;

async fn get<T: serde::de::DeserializeOwned>(port: u16, route: &str) -> Result<T> {
    timeout(Duration::from_secs(2), async {
        let mut socket = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).await?;
        socket
            .write_all(
                format!("GET /{route} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
            )
            .await?;
        let mut response = String::new();
        socket.take(65536).read_to_string(&mut response).await?;
        let (head, body) = response
            .split_once("\r\n\r\n")
            .context("truncated snapshot")?;
        ensure!(
            head.starts_with("HTTP/1.1 200 ")
                && head
                    .lines()
                    .any(|l| l == format!("Content-Length: {}", body.len())),
            "invalid host snapshot. Check --kv-events"
        );
        Ok(serde_json::from_str(body)?)
    })
    .await?
}

#[derive(Default)]
struct Index {
    keys: HashMap<u64, (u64, Page)>,
    order: Vec<u64>,
    warnings: Arc<AtomicU32>,
}

impl Index {
    fn update(&mut self, pages: Pages) -> Result<Vec<Change>> {
        ensure!(pages.len() <= 256, "invalid page count");
        let mut keys = HashMap::new();
        let mut order = vec![0];
        let mut added = Vec::new();
        for (parent, page) in pages {
            let parent = *order.get(parent).context("invalid cache ancestry")?;
            ensure!(page.iter().all(|&t| t < 151936), "invalid token");
            let key = (parent, page);
            let local = compute_block_hash_for_seq(&page, 16, BlockHashOptions::default())[0];
            let id = if parent == 0 {
                local.0
            } else {
                compute_next_seq_hash(parent, local)
            };
            ensure!(
                id != 0 && keys.insert(id, key).is_none(),
                "duplicate or colliding edge"
            );
            if let Some(previous) = self.keys.get(&id) {
                ensure!(*previous == key, "lineage hash collision");
            } else {
                let blocks = create_stored_blocks(
                    16,
                    &page,
                    &[16],
                    &[id],
                    None,
                    None,
                    &self.warnings,
                    None,
                    None,
                    None,
                    None,
                );
                ensure!(
                    blocks.len() == 1 && blocks[0].tokens_hash == local,
                    "invalid block"
                );
                added.push(Change::Stored(KvCacheStoreData {
                    parent_hash: (parent != 0).then(|| parent.into()),
                    start_position: None,
                    blocks,
                }));
            }
            order.push(id);
        }
        let mut changes = Vec::new();
        let removed: Vec<_> = self
            .order
            .iter()
            .rev()
            .filter(|id| !keys.contains_key(*id))
            .map(|&id| id.into())
            .collect();
        if !removed.is_empty() {
            changes.push(Change::Removed(KvCacheRemoveData {
                block_hashes: removed,
            }));
        }
        changes.extend(added);
        self.order = order.into_iter().skip(1).collect();
        self.keys = keys;
        Ok(changes)
    }
}

pub async fn ready(port: u16) -> Result<()> {
    Index::default().update(get(port, "cache").await?)?;
    Ok(())
}

pub async fn publish(
    port: u16,
    publisher: Arc<KvEventPublisher>,
    stop: CancellationToken,
) -> Result<()> {
    let mut index = Index::default();
    loop {
        let snapshot = get(port, "cache").await?;
        let changes = index.update(snapshot)?;
        if !changes.is_empty() {
            let batch = changes
                .into_iter()
                .map(|data| KvCacheEvent {
                    event_id: publisher.next_event_id(),
                    dp_rank: 0,
                    data,
                })
                .collect();
            publisher
                .publish_batch(batch)
                .map_err(|_| anyhow::anyhow!("Dynamo publisher closed"))?;
        }
        tokio::select! {
            _=stop.cancelled()=>return Ok(()),
            _=sleep(Duration::from_millis(100))=>{}
        }
    }
}

#[derive(Deserialize)]
struct Stats {
    pinned: u64,
}

pub async fn metrics(port: u16, publisher: Arc<SnapshotPublisher>, stop: CancellationToken) {
    while !stop.is_cancelled() {
        if let Ok(stats) = get::<Stats>(port, "metrics").await {
            publisher.publish(
                0,
                ComponentSnapshot {
                    kv_used_blocks: stats.pinned,
                    kv_total_blocks: 256,
                    gpu_cache_usage: stats.pinned as f32 / 256.,
                    ..Default::default()
                },
            );
        }
        sleep(Duration::from_millis(200)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fork_reorder_and_replacement() {
        let mut index = Index::default();
        let initial = index
            .update(vec![(0, [1; 16]), (1, [2; 16]), (1, [3; 16])])
            .unwrap();
        assert_eq!(initial.len(), 3);
        let original_root = index.order[0];
        assert!(
            index
                .update(vec![(0, [1; 16]), (1, [3; 16]), (1, [2; 16])])
                .unwrap()
                .is_empty()
        );
        assert!(index.update(vec![(1, [3; 16])]).is_err());
        let changes = index.update(vec![(0, [4; 16]), (1, [2; 16])]).unwrap();
        let [Change::Removed(r), Change::Stored(a), Change::Stored(b)] = changes.as_slice() else {
            panic!()
        };
        assert_eq!(r.block_hashes.len(), 3);
        assert_eq!(r.block_hashes.last(), Some(&original_root.into()));
        assert_eq!(b.parent_hash, Some(a.blocks[0].block_hash));
        assert!(!r.block_hashes.contains(&b.blocks[0].block_hash));
    }

    #[test]
    fn replicas_and_reinsertions_agree_with_dynamo() {
        use dynamo_kv_hashing::routing::TokensWithHashes;
        let mut tokens = TokensWithHashes::new([[1; 16], [2; 16]].concat(), 16);
        let expected = tokens.get_or_compute_seq_hashes();
        let mut first = Index::default();
        let mut second = Index::default();
        first.update(vec![(0, [1; 16]), (1, [2; 16])]).unwrap();
        second
            .update(vec![(0, [9; 16]), (0, [1; 16]), (2, [2; 16])])
            .unwrap();
        assert_eq!(first.order, expected);
        assert_eq!(&second.order[1..], expected);
        first.update(vec![]).unwrap();
        first.update(vec![(0, [1; 16]), (1, [2; 16])]).unwrap();
        assert_eq!(first.order, expected);
        first.keys.insert(expected[0], (0, [7; 16]));
        assert!(first.update(vec![(0, [1; 16])]).is_err());
        assert_eq!(first.order, expected);
    }
}
