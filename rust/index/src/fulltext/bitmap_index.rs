//! Word-based full-text bitmap index.
//!
//! # Blockfile
//!
//! A single blockfile (segment key: `FULL_TEXT_TOKEN`) with two partitions
//! distinguished by prefix:
//!
//! ## Full-token buckets: `prefix = ""`
//!
//! `("", bucket_id: u32) → RoaringBitmap` of document offset IDs.
//! Token → bucket via `murmur3_32(token, seed) % 2^24`.
//!
//! ## Trigram entries: `prefix = "{trigram}"`
//!
//! `("{trigram}", 0: u32) → RoaringBitmap` of **bucket IDs** (not doc IDs).
//! Maps each character trigram to the set of full-token buckets whose words
//! contain that trigram. Used at query time to resolve partial tokens
//! (prefix/suffix) into candidate bucket IDs.
//!
//! Since trigram strings are ≥ 3 characters and the full-token prefix is `""`,
//! there is no collision between the two partitions.
//!
//! # Query-Time Partial Token Resolution
//!
//! For partial tokens (prefix/suffix in `FullTextQuery`):
//! 1. Extract character trigrams from the token
//! 2. Load each trigram's `RoaringBitmap` of bucket IDs, AND them together
//! 3. For each candidate bucket, load its doc bitmap, OR together
//!
//! Full tokens (middle `tokens` in `FullTextQuery`) are directly hashed to a
//! bucket ID — no trigram lookup needed.
//!
//! # Assumptions
//!
//! - Document IDs are `u32` offset IDs.
//! - All tokens are ≥ 3 characters (enforced by `WordAnalyzer`), guaranteeing
//!   at least one trigram per token.
//! - Hash parameters (seed, bits) are fixed at compile time.
//!   TODO: Persist these in segment metadata for forward compatibility.
//! - Mutations within a batch are materialized: at most one logical operation
//!   per document per batch (add or delete). `add_document` / `delete_document`
//!   enforce last-writer-wins per (bucket, doc_id) by clearing the opposite set.

use std::io::Cursor;
use std::ops::BitAnd;
use std::sync::Arc;
use std::{collections::HashSet, ops::BitOr};

use chroma_blockstore::{BlockfileFlusher, BlockfileReader, BlockfileWriter};
use chroma_error::{ChromaError, ErrorCodes};
use dashmap::DashMap;
use murmur3::murmur3_32;
use roaring::RoaringBitmap;
use thiserror::Error;
use uuid::Uuid;

use super::tokenizer::{QueryError, WordAnalyzer};

/// Number of bits in the hash bucket index.
///
/// 24 bits = 16,777,216 buckets. With a typical vocabulary of ~5M words,
/// this gives ~0.3 words per bucket on average (most buckets are empty or
/// singletons). This provides high precision — the probability of a rare
/// word colliding with any top-10K common word is ~0.06%. Storage is
/// dominated by common-word bitmaps regardless of bucket count, so the
/// extra buckets add negligible cost.
const HASH_BITS: u32 = 24;
const NUM_BUCKETS: u32 = 1 << HASH_BITS;

/// Murmur3 seed for token hashing.
///
/// A non-default seed to avoid collision patterns with other murmur3 usage
/// in the codebase (e.g., BM25 sparse embeddings use seed 0). The specific
/// value is arbitrary but fixed — changing it would invalidate all existing
/// blockfiles.
const HASH_SEED: u32 = 0x5f3759df;

#[derive(Debug, Error)]
pub enum FullTextBitmapError {
    #[error("Blockfile error: {0}")]
    Blockfile(#[from] Box<dyn ChromaError>),
    #[error("Query error: {0}")]
    Query(#[from] QueryError),
}

impl ChromaError for FullTextBitmapError {
    fn code(&self) -> ErrorCodes {
        match self {
            FullTextBitmapError::Blockfile(e) => e.code(),
            FullTextBitmapError::Query(_) => ErrorCodes::InvalidArgument,
        }
    }
}

/// Hash a token string to a bucket index in [0, NUM_BUCKETS).
fn hash_token(token: &str) -> u32 {
    let hash = murmur3_32(&mut Cursor::new(token.as_bytes()), HASH_SEED)
        .expect("murmur3_32 should not fail on in-memory data");
    hash % NUM_BUCKETS
}

/// Per-bucket accumulator tracking doc IDs to add and remove.
#[derive(Default)]
struct BucketDelta {
    adds: RoaringBitmap,
    deletes: RoaringBitmap,
}

/// Writer for the word-based full-text bitmap index.
///
/// Tokenizes documents with [`WordAnalyzer`], hashes each token to one of
/// 2^20 buckets via murmur3, and stores a [`RoaringBitmap`] per bucket.
/// Also builds a trigram index mapping character trigrams to bucket IDs
/// for partial-match query support.
#[derive(Clone)]
pub struct FullTextBitmapWriter {
    analyzer: WordAnalyzer,
    delta: Arc<DashMap<u32, BucketDelta>>,
    bitmap_writer: BlockfileWriter,
    old_reader: Option<FullTextBitmapReader>,
    /// Tokens from the current batch that hash to each bucket.
    bucket_tokens: Arc<DashMap<u32, HashSet<String>>>,
}

impl FullTextBitmapWriter {
    pub fn new(
        bitmap_writer: BlockfileWriter,
        analyzer: WordAnalyzer,
        old_reader: Option<FullTextBitmapReader>,
    ) -> Self {
        Self {
            analyzer,
            delta: Arc::new(DashMap::new()),
            bitmap_writer,
            old_reader,
            bucket_tokens: Arc::new(DashMap::new()),
        }
    }

    /// Add a document to the index.
    ///
    /// Clears any pending delete for the same (bucket, doc_id) so the
    /// last operation wins.
    pub fn add_document(&self, offset_id: u32, text: &str) {
        let mut analyzer = self.analyzer.clone();
        for token in analyzer.tokenize(text) {
            let bucket = hash_token(&token);
            let mut entry = self.delta.entry(bucket).or_default();
            entry.deletes.remove(offset_id);
            entry.adds.insert(offset_id);

            self.bucket_tokens.entry(bucket).or_default().insert(token);
        }
    }

    /// Delete a document from the index.
    ///
    /// Clears any pending add for the same (bucket, doc_id) so the
    /// last operation wins.
    pub fn delete_document(&self, offset_id: u32, text: &str) {
        let mut analyzer = self.analyzer.clone();
        for token in analyzer.tokenize(text) {
            let bucket = hash_token(&token);
            let mut entry = self.delta.entry(bucket).or_default();
            entry.adds.remove(offset_id);
            entry.deletes.insert(offset_id);
        }
    }

    /// Merge accumulated deltas into the blockfile.
    ///
    /// Phase 1: Write full-token bucket bitmaps (`prefix=""`, doc IDs).
    /// Phase 2: Write trigram bitmaps (`prefix="{trigram}"`, bucket IDs).
    pub async fn write_to_blockfiles(&self) -> Result<(), FullTextBitmapError> {
        // Phase 1: Write full-token bucket bitmaps.
        let mut bucket_ids: Vec<u32> = self.delta.iter().map(|e| *e.key()).collect();
        bucket_ids.sort_unstable();

        for bucket_id in bucket_ids {
            let Some((_, delta)) = self.delta.remove(&bucket_id) else {
                continue;
            };

            let mut bitmap = match &self.old_reader {
                Some(reader) => reader.get_bucket(bucket_id).await?,
                None => RoaringBitmap::new(),
            };
            bitmap -= &delta.deletes;
            bitmap |= &delta.adds;

            if bitmap.is_empty() {
                self.bitmap_writer
                    .delete::<u32, RoaringBitmap>("", bucket_id)
                    .await?;
            } else {
                self.bitmap_writer.set("", bucket_id, bitmap).await?;
            }
        }

        // Phase 2: Build and write trigram bitmaps.
        // Collect trigram → set of bucket IDs from this batch's tokens.
        let trigram_deltas: DashMap<String, RoaringBitmap> = DashMap::new();
        let mut analyzer = self.analyzer.clone();
        for entry in self.bucket_tokens.iter() {
            let bucket_id = *entry.key();
            for token in entry.value().iter() {
                for trigram in analyzer.trigrams(token) {
                    trigram_deltas.entry(trigram).or_default().insert(bucket_id);
                }
            }
        }

        // Write in sorted prefix order.
        let mut trigrams: Vec<String> = trigram_deltas.iter().map(|e| e.key().clone()).collect();
        trigrams.sort_unstable();

        for trigram in &trigrams {
            let Some(new_buckets) = trigram_deltas.get(trigram) else {
                continue;
            };

            let mut bitmap = match &self.old_reader {
                Some(reader) => reader.get_trigram(trigram).await?,
                None => RoaringBitmap::new(),
            };
            bitmap |= new_buckets.value();

            self.bitmap_writer
                .set(trigram.as_str(), 0u32, bitmap)
                .await?;
        }

        Ok(())
    }

    /// Commit the blockfile, returning a flusher.
    pub async fn commit(self) -> Result<FullTextBitmapFlusher, FullTextBitmapError> {
        let flusher = self.bitmap_writer.commit::<u32, RoaringBitmap>().await?;
        Ok(FullTextBitmapFlusher { flusher })
    }
}

pub struct FullTextBitmapFlusher {
    flusher: BlockfileFlusher,
}

impl FullTextBitmapFlusher {
    pub async fn flush(self) -> Result<(), FullTextBitmapError> {
        self.flusher.flush::<u32, RoaringBitmap>().await?;
        Ok(())
    }

    pub fn bitmap_id(&self) -> Uuid {
        self.flusher.id()
    }

    pub fn bitmap_prefix_path(&self) -> &str {
        self.flusher.prefix_path()
    }
}

/// Reader for the word-based full-text bitmap index.
#[derive(Clone)]
pub struct FullTextBitmapReader {
    bitmap_reader: BlockfileReader<'static, u32, RoaringBitmap>,
    analyzer: WordAnalyzer,
}

impl FullTextBitmapReader {
    pub fn new(
        bitmap_reader: BlockfileReader<'static, u32, RoaringBitmap>,
        analyzer: WordAnalyzer,
    ) -> Self {
        Self {
            bitmap_reader,
            analyzer,
        }
    }

    /// Search for documents matching the query string.
    ///
    /// Full tokens are hashed directly to bucket IDs. Partial tokens
    /// (prefix/suffix) are resolved via the trigram index.
    pub async fn search(&self, query: &str) -> Result<RoaringBitmap, FullTextBitmapError> {
        let mut analyzer = self.analyzer.clone();
        let ftq = analyzer.tokenize_query(query)?;

        let mut bitmaps: Vec<RoaringBitmap> = Vec::with_capacity(ftq.tokens.len() + 2);

        // Prefix token: partial match via trigram lookup.
        if let Some(ref prefix) = ftq.prefix {
            let bitmap = self.trigram_lookup(prefix).await?;
            if ftq.singleton {
                return Ok(bitmap);
            }
            bitmaps.push(bitmap);
        }

        // Middle tokens: full-word match via direct hash.
        for token in &ftq.tokens {
            bitmaps.push(self.get_bucket(hash_token(token)).await?);
        }

        // Suffix token: partial match via trigram lookup.
        if let Some(ref suffix) = ftq.suffix {
            bitmaps.push(self.trigram_lookup(suffix).await?);
        }

        bitmaps.sort_unstable_by_key(|bitmap| bitmap.len());

        Ok(bitmaps
            .into_iter()
            .reduce(BitAnd::bitand)
            .unwrap_or_default())
    }

    /// Resolve a partial token via the trigram index.
    ///
    /// Extracts character trigrams, loads each trigram's bucket-ID bitmap,
    /// ANDs them to get candidate buckets, then ORs the candidate buckets'
    /// doc bitmaps.
    async fn trigram_lookup(&self, token: &str) -> Result<RoaringBitmap, FullTextBitmapError> {
        let trigrams = self.analyzer.clone().trigrams(token);

        // AND the trigram bitmaps (each contains bucket IDs).
        let mut candidate_buckets: Option<RoaringBitmap> = None;
        for trigram in &trigrams {
            let bitmap = self.get_trigram(trigram).await?;
            candidate_buckets = Some(match candidate_buckets {
                Some(existing) => existing & &bitmap,
                None => bitmap,
            });
            if candidate_buckets.as_ref().is_some_and(|b| b.is_empty()) {
                break;
            }
        }

        let Some(buckets) = candidate_buckets else {
            return Ok(RoaringBitmap::new());
        };

        let mut bitmaps = Vec::with_capacity(buckets.len() as usize);
        for bucket_id in buckets {
            bitmaps.push(self.get_bucket(bucket_id).await?);
        }

        bitmaps.sort_unstable_by_key(|bitmap| bitmap.len());

        // OR the doc bitmaps for each candidate bucket.
        Ok(bitmaps.into_iter().reduce(BitOr::bitor).unwrap_or_default())
    }

    /// The blockfile ID backing this reader.
    pub fn bitmap_id(&self) -> Uuid {
        self.bitmap_reader.id()
    }

    /// Load a full-token bucket bitmap by bucket ID.
    async fn get_bucket(&self, bucket_id: u32) -> Result<RoaringBitmap, FullTextBitmapError> {
        Ok(self
            .bitmap_reader
            .get("", bucket_id)
            .await?
            .unwrap_or_default())
    }

    /// Load a trigram bitmap (of bucket IDs) by trigram string.
    async fn get_trigram(&self, trigram: &str) -> Result<RoaringBitmap, FullTextBitmapError> {
        Ok(self
            .bitmap_reader
            .get(trigram, 0u32)
            .await?
            .unwrap_or_default())
    }
}

#[cfg(test)]
#[allow(clippy::large_futures)]
mod tests {
    use super::*;
    use chroma_blockstore::{
        arrow::provider::BlockfileReaderOptions, provider::BlockfileProvider,
        BlockfileWriterOptions,
    };

    async fn new_writer(provider: &BlockfileProvider) -> FullTextBitmapWriter {
        let writer = provider
            .write::<u32, RoaringBitmap>(BlockfileWriterOptions::new(String::new()))
            .await
            .unwrap();
        FullTextBitmapWriter::new(writer, WordAnalyzer::new(), None)
    }

    async fn commit_and_read(
        writer: FullTextBitmapWriter,
        provider: &BlockfileProvider,
    ) -> FullTextBitmapReader {
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        let reader = provider
            .read::<u32, RoaringBitmap>(BlockfileReaderOptions::new(id, String::new()))
            .await
            .unwrap();
        FullTextBitmapReader::new(reader, WordAnalyzer::new())
    }

    async fn read_bucket(provider: &BlockfileProvider, id: Uuid, bucket_id: u32) -> RoaringBitmap {
        let reader = provider
            .read::<u32, RoaringBitmap>(BlockfileReaderOptions::new(id, String::new()))
            .await
            .unwrap();
        reader
            .get("", bucket_id)
            .await
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    // --- Writer ---

    #[tokio::test]
    async fn test_add_single_document() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        assert!(read_bucket(&provider, id, hash_token("hello"))
            .await
            .contains(1));
        assert!(read_bucket(&provider, id, hash_token("world"))
            .await
            .contains(1));
    }

    #[tokio::test]
    async fn test_add_multiple_documents() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.add_document(2, "hello rust");
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        let bm = read_bucket(&provider, id, hash_token("hello")).await;
        assert!(bm.contains(1));
        assert!(bm.contains(2));
    }

    #[tokio::test]
    async fn test_delete_only() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(2, "hello rust");
        writer.delete_document(1, "hello world");
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        let bm = read_bucket(&provider, id, hash_token("hello")).await;
        assert!(!bm.contains(1));
        assert!(bm.contains(2));
    }

    #[tokio::test]
    async fn test_update_as_delete_then_add() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.delete_document(1, "hello world");
        writer.add_document(1, "hello rust");
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        assert!(read_bucket(&provider, id, hash_token("hello"))
            .await
            .contains(1));
        assert!(!read_bucket(&provider, id, hash_token("world"))
            .await
            .contains(1));
        assert!(read_bucket(&provider, id, hash_token("rust"))
            .await
            .contains(1));
    }

    #[tokio::test]
    async fn test_short_tokens_ignored() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "a big house");
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        assert!(read_bucket(&provider, id, hash_token("big"))
            .await
            .contains(1));
        assert!(!read_bucket(&provider, id, hash_token("a"))
            .await
            .contains(1));
    }

    #[tokio::test]
    async fn test_unicode_normalization() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "café résumé");
        writer.write_to_blockfiles().await.unwrap();
        let flusher = writer.commit().await.unwrap();
        let id = flusher.bitmap_id();
        flusher.flush().await.unwrap();

        assert!(read_bucket(&provider, id, hash_token("cafe"))
            .await
            .contains(1));
    }

    // --- Search ---

    #[tokio::test]
    async fn test_search_single_word() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.add_document(2, "hello rust");
        let reader = commit_and_read(writer, &provider).await;

        let result = reader.search("hello").await.unwrap();
        assert!(result.contains(1));
        assert!(result.contains(2));
    }

    #[tokio::test]
    async fn test_search_multi_word() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.add_document(2, "hello rust");
        writer.add_document(3, "world rust");
        let reader = commit_and_read(writer, &provider).await;

        let result = reader.search("hello world").await.unwrap();
        assert!(result.contains(1));
        assert!(!result.contains(2));
        assert!(!result.contains(3));
    }

    #[tokio::test]
    async fn test_search_no_match() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        let reader = commit_and_read(writer, &provider).await;

        assert!(reader.search("nonexistent").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_search_reject_short_query() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        let reader = commit_and_read(writer, &provider).await;

        assert!(reader.search("a").await.is_err());
    }

    #[tokio::test]
    async fn test_search_after_delete() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.add_document(2, "hello rust");
        writer.delete_document(1, "hello world");
        let reader = commit_and_read(writer, &provider).await;

        let result = reader.search("hello").await.unwrap();
        assert!(!result.contains(1));
        assert!(result.contains(2));
    }

    // --- Trigram search ---

    #[tokio::test]
    async fn test_search_prefix_match() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.add_document(2, "helping hand");
        writer.add_document(3, "world peace");
        let reader = commit_and_read(writer, &provider).await;

        let result = reader.search("hel").await.unwrap();
        assert!(result.contains(1));
        assert!(result.contains(2));
        assert!(!result.contains(3));
    }

    #[tokio::test]
    async fn test_search_suffix_match() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "hello world");
        writer.add_document(2, "jello dessert");
        writer.add_document(3, "world peace");
        let reader = commit_and_read(writer, &provider).await;

        let result = reader.search("ello").await.unwrap();
        assert!(result.contains(1));
        assert!(result.contains(2));
        assert!(!result.contains(3));
    }

    #[tokio::test]
    async fn test_search_infix_match() {
        let provider = BlockfileProvider::new_memory();
        let writer = new_writer(&provider).await;
        writer.add_document(1, "unconstitutional law");
        writer.add_document(2, "constitution text");
        writer.add_document(3, "hello world");
        let reader = commit_and_read(writer, &provider).await;

        let result = reader.search("tution").await.unwrap();
        assert!(result.contains(1));
        assert!(result.contains(2));
        assert!(!result.contains(3));
    }

    // --- Fork ---

    #[tokio::test]
    async fn test_fork_with_old_reader() {
        use chroma_blockstore::arrow::config::BlockManagerConfig;
        use chroma_cache::new_cache_for_test;
        use chroma_storage::{local::LocalStorage, Storage};
        use tempfile::tempdir;

        let tmp_dir = tempdir().unwrap();
        let storage = Storage::Local(LocalStorage::new(tmp_dir.path().to_str().unwrap()));
        let provider = BlockfileProvider::new_arrow(
            storage,
            1024 * 1024,
            new_cache_for_test(),
            new_cache_for_test(),
            BlockManagerConfig::default_num_concurrent_block_flushes(),
            BlockManagerConfig::default_max_concurrent_block_loads(),
        );

        let w1_bf = provider
            .write::<u32, RoaringBitmap>(BlockfileWriterOptions::new(String::new()))
            .await
            .unwrap();
        let w1 = FullTextBitmapWriter::new(w1_bf, WordAnalyzer::new(), None);
        w1.add_document(1, "hello world");
        w1.add_document(2, "hello rust");
        let reader1 = commit_and_read(w1, &provider).await;

        let w2_bf = provider
            .write::<u32, RoaringBitmap>(
                BlockfileWriterOptions::new(String::new()).fork(reader1.bitmap_id()),
            )
            .await
            .unwrap();
        let w2 = FullTextBitmapWriter::new(w2_bf, WordAnalyzer::new(), Some(reader1));
        w2.add_document(3, "hello chroma");
        w2.delete_document(1, "hello world");
        let reader2 = commit_and_read(w2, &provider).await;

        let result = reader2.search("hello").await.unwrap();
        assert!(!result.contains(1));
        assert!(result.contains(2));
        assert!(result.contains(3));
    }
}
