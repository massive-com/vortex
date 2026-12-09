// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;
use std::task::Poll;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::poll_fn;
use moka::future::Cache;
use moka::future::CacheBuilder;
use moka::policy::EvictionPolicy;
use rustc_hash::FxBuildHasher;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_metrics::Counter;
use vortex_metrics::Label;
use vortex_metrics::MetricBuilder;
use vortex_metrics::MetricsRegistry;
use vortex_utils::aliases::dash_map::DashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::DynLayout;
use crate::layouts::zoned::LegacyStats;
use crate::layouts::zoned::Zoned;
use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// Cache for individual segment byte buffers.
///
/// Caches are optional and operate above a [`SegmentSource`]. They should only store host buffers:
/// device buffers and other non-host handles should be passed through uncached.
///
/// To bring your own cache, implement this trait and give it to the file with
/// `VortexOpenOptions::with_segment_cache`. A [`SegmentId`] is unique only within one file, so a
/// cache that many files share must also key its entries by file. Give each file its own
/// implementation of this trait that holds the [`SegmentSourceId`] of that file and adds it to
/// the key, as [`MokaSegmentCache::for_file`] does with [`FileSegmentCache`].
///
/// The Python bindings accept only a [`MokaSegmentCache`]. A cache written in Python can use the
/// same design as `PyReadable` in `vortex-python`:
///
/// - The Python object has the methods `get(key: str, segment_id: int) -> Buffer | None` and
///   `put(key: str, segment_id: int, data: Buffer) -> None`. `vortex.open` and
///   `vortex.open_readable` accept it with the `cache_key` that they accept now, and the stubs
///   declare it as a `typing.Protocol`. Then users can use `cachetools`, `diskcache`, Redis, or a
///   cache that many processes share.
/// - A Rust adapter holds the Python object and the [`SegmentSourceId`] of one file, and
///   implements this trait. `get` calls Python through `spawn_blocking` and `Python::attach`, as
///   `PyReadable::read_at` does, and wraps the buffer that Python returns without a copy.
///   `put` gives Python a read-only object that owns a clone of the [`ByteBuffer`] and exports
///   it through `__getbuffer__`, as `ReadBuffer` does, so Python can keep it without a copy.
#[async_trait]
pub trait SegmentCache: Send + Sync {
    /// Return a cached segment, or `None` on cache miss.
    ///
    /// Lookups may be polled while a segment request is constructed, before its returned
    /// future is polled. Ready misses preserve the source's eager read registration.
    /// Pending lookups delay registration until they resolve and the caller polls the request,
    /// which can reduce read coalescing. This prevents cache hits from registering source reads.
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>>;
    /// Store a segment in the cache.
    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()>;
}

/// Shared, type-erased reference to a [`SegmentCache`].
///
/// This is the form used at almost every API boundary that hands off a [`SegmentCache`]
/// (builder outputs, file open options, source adapters). The alias exists primarily so
/// that IDE "find references" can locate every shared cache hand-off without matching
/// every `Arc<dyn ...>` in the codebase.
pub type SharedSegmentCache = Arc<dyn SegmentCache>;

#[async_trait]
impl<C: SegmentCache + ?Sized> SegmentCache for Arc<C> {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        (**self).get(id).await
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        (**self).put(id, buffer).await
    }
}

/// Segment cache implementation that never stores anything.
pub struct NoOpSegmentCache;

#[async_trait]
impl SegmentCache for NoOpSegmentCache {
    async fn get(&self, _id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(None)
    }

    async fn put(&self, _id: SegmentId, _buffer: ByteBuffer) -> VortexResult<()> {
        Ok(())
    }
}

/// Which segments a [`MokaSegmentCache`] evicts when it is full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentEviction {
    /// Admit every new segment and evict the least recently used. Suits a cache shared by readers
    /// that move from file to file, where a newly opened file's segments must displace older ones.
    #[default]
    Lru,
    /// Admit a new segment only if it is likely to be used more often than the one it would
    /// evict. Suits repeated scans of one file larger than the cache, which LRU would evict
    /// entirely on every pass, but rejects a new file's segments while older ones are popular.
    TinyLfu,
}

/// Identifies the contents of one segment source, usually a file, in a cache that many sources
/// share.
///
/// Sources with the same ID share cached segments, so an ID must identify the contents of the
/// source, not only its location. A file that has changed must get a new ID.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SegmentSourceId(Arc<str>);

impl SegmentSourceId {
    /// Construct an ID from a string that identifies the contents of a source.
    pub fn new(id: impl Into<Arc<str>>) -> Self {
        Self(id.into())
    }
}

impl From<&str> for SegmentSourceId {
    fn from(id: &str) -> Self {
        Self::new(id)
    }
}

impl From<String> for SegmentSourceId {
    fn from(id: String) -> Self {
        Self::new(id)
    }
}

impl From<Arc<str>> for SegmentSourceId {
    fn from(id: Arc<str>) -> Self {
        Self(id)
    }
}

/// An in-memory Moka cache of segments, capped by total buffer bytes, that any number of files can
/// share.
///
/// A [`SegmentId`] is unique only within one file, so files use the cache through a
/// [`FileSegmentCache`] from [`Self::for_file`], which adds a [`SegmentSourceId`]. Opening the
/// same file again with the same ID reuses the segments an earlier open read.
#[derive(Clone)]
pub struct MokaSegmentCache(Cache<(SegmentSourceId, SegmentId), ByteBuffer, FxBuildHasher>);

impl MokaSegmentCache {
    /// Construct a Moka-backed cache capped by total buffer bytes.
    pub fn new(max_capacity_bytes: u64, eviction: SegmentEviction) -> Self {
        let eviction_policy = match eviction {
            SegmentEviction::Lru => EvictionPolicy::lru(),
            SegmentEviction::TinyLfu => EvictionPolicy::tiny_lfu(),
        };
        Self(
            CacheBuilder::new(max_capacity_bytes)
                .name("vortex-segment-cache")
                // Weight each segment by the number of bytes in the buffer.
                .weigher(|_, buffer: &ByteBuffer| {
                    u32::try_from(buffer.len().min(u32::MAX as usize)).vortex_expect("must fit")
                })
                .eviction_policy(eviction_policy)
                .build_with_hasher(FxBuildHasher),
        )
    }

    /// The view of this cache for the file identified by `source_id`.
    pub fn for_file(&self, source_id: impl Into<SegmentSourceId>) -> FileSegmentCache {
        FileSegmentCache {
            cache: self.clone(),
            source_id: source_id.into(),
        }
    }

    /// The total bytes of the cached segments.
    ///
    /// Recent inserts and evictions may not be counted yet; call [`Self::run_pending_tasks`] first
    /// for an exact value.
    pub fn weighted_size(&self) -> u64 {
        self.0.weighted_size()
    }

    /// The number of cached segments, with the same caveat as [`Self::weighted_size`].
    pub fn entry_count(&self) -> u64 {
        self.0.entry_count()
    }

    /// Apply pending inserts and evictions, so that the counts are exact.
    pub async fn run_pending_tasks(&self) {
        self.0.run_pending_tasks().await;
    }

    /// Remove every cached segment.
    pub fn invalidate_all(&self) {
        self.0.invalidate_all();
    }
}

/// One file's view of a [`MokaSegmentCache`]; see [`MokaSegmentCache::for_file`].
#[derive(Clone)]
pub struct FileSegmentCache {
    cache: MokaSegmentCache,
    source_id: SegmentSourceId,
}

#[async_trait]
impl SegmentCache for FileSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(self.cache.0.get(&(self.source_id.clone(), id)).await)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.cache
            .0
            .insert((self.source_id.clone(), id), owned_copy(&buffer))
            .await;
        Ok(())
    }
}

/// Copies `buffer` into a new allocation of exactly its length, with the same alignment.
///
/// Segment reads are often coalesced: one I/O request reads a larger range (up to 16 MiB for
/// object storage), and each segment is a zero-copy slice of that buffer. The Moka caches weigh an
/// entry by `buffer.len()`. If a cache stored the slice, the entry would keep the whole coalesced
/// buffer alive but count only the slice, so the cache could hold far more memory than its
/// capacity. The copy runs once per cache store, that is once per cache miss.
fn owned_copy(buffer: &ByteBuffer) -> ByteBuffer {
    ByteBuffer::copy_from_aligned(buffer.as_slice(), buffer.alignment())
}

/// Wrapper for [`SegmentCache`] that tracks its hit rate.
pub struct InstrumentedSegmentCache<C> {
    segment_cache: C,

    hits: Counter,
    misses: Counter,
    stores: Counter,
}

impl<C: SegmentCache> InstrumentedSegmentCache<C> {
    /// Wrap a segment cache and record hit/miss/store metrics with the supplied labels.
    pub fn new(
        segment_cache: C,
        metrics_registry: &dyn MetricsRegistry,
        labels: Vec<Label>,
    ) -> Self {
        Self {
            segment_cache,
            hits: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("vortex.file.segments.cache.hits"),
            misses: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("vortex.file.segments.cache.misses"),
            stores: MetricBuilder::new(metrics_registry)
                .add_labels(labels)
                .counter("vortex.file.segments.cache.stores"),
        }
    }
}

#[async_trait]
impl<C: SegmentCache> SegmentCache for InstrumentedSegmentCache<C> {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        let result = self.segment_cache.get(id).await?;
        if result.is_some() {
            self.hits.add(1);
        } else {
            self.misses.add(1);
        }
        Ok(result)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.segment_cache.put(id, buffer).await?;
        self.stores.add(1);
        Ok(())
    }
}

/// Decorator [`SegmentCacheBuilder`] that wraps each per-file cache with an
/// [`InstrumentedSegmentCache`] for hit/miss/store metrics.
///
/// # Example
///
/// ```ignore
/// let cache = Arc::new(InstrumentedSegmentCacheBuilder::new(
///     NamespacedMokaSegmentCacheBuilder::new(2 << 30),
///     metrics_registry,
///     vec![],
/// ));
/// ```
pub struct InstrumentedSegmentCacheBuilder<B> {
    inner: B,
    metrics_registry: Arc<dyn MetricsRegistry>,
    labels: Vec<Label>,
}

impl<B: SegmentCacheBuilder> InstrumentedSegmentCacheBuilder<B> {
    /// Wrap `inner` so each per-file cache it produces is instrumented with the given
    /// metrics registry and labels.
    pub fn new(inner: B, metrics_registry: Arc<dyn MetricsRegistry>, labels: Vec<Label>) -> Self {
        Self {
            inner,
            metrics_registry,
            labels,
        }
    }
}

impl<B: SegmentCacheBuilder> SegmentCacheBuilder for InstrumentedSegmentCacheBuilder<B> {
    fn cache_for(&self, file: &FileIdentity) -> SharedSegmentCache {
        Arc::new(InstrumentedSegmentCache::new(
            self.inner.cache_for(file),
            &*self.metrics_registry,
            self.labels.clone(),
        ))
    }

    fn scope(&self) -> SegmentCacheScope {
        self.inner.scope()
    }
}

/// [`SegmentSource`] wrapper that consults a [`SegmentCache`] before the underlying source.
pub struct SegmentCacheSourceAdapter {
    cache: SharedSegmentCache,
    source: Arc<dyn SegmentSource>,
    /// Segments that may use the cache. `None` means every segment.
    cacheable: Option<Arc<HashSet<SegmentId>>>,
}

impl SegmentCacheSourceAdapter {
    /// Construct a cache-fronted source.
    pub fn new(cache: SharedSegmentCache, source: Arc<dyn SegmentSource>) -> Self {
        Self {
            cache,
            source,
            cacheable: None,
        }
    }

    /// Restrict the cache to `cacheable` segments. Other segments go to the source directly:
    /// they are not looked up, not stored, and not counted in cache metrics.
    pub fn with_cacheable_segments(mut self, cacheable: Option<Arc<HashSet<SegmentId>>>) -> Self {
        self.cacheable = cacheable;
        self
    }
}

impl SegmentSource for SegmentCacheSourceAdapter {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        if let Some(cacheable) = &self.cacheable
            && !cacheable.contains(&id)
        {
            return self.source.request(id);
        }
        let cache = Arc::clone(&self.cache);
        let source = Arc::clone(&self.source);
        let mut request = async move {
            if let Ok(Some(segment)) = cache.get(id).await {
                tracing::debug!("Resolved segment {} from cache", id);
                return Ok(BufferHandle::new_host(segment));
            }
            let delegate = source.request(id);
            // The eager poll may register a miss for coalescing, but only the caller may
            // demand the read. Pending lookups reaching this point later must wake that caller.
            let mut defer = true;
            poll_fn(move |cx| {
                if std::mem::take(&mut defer) {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
            let result = delegate.await?;
            // Cache only CPU buffers; device buffers are not cached.
            if let Some(buffer) = result.as_host_opt()
                && let Err(e) = cache.put(id, buffer.clone()).await
            {
                tracing::warn!("Failed to store segment {} in cache: {}", id, e);
            }
            Ok(result)
        }
        .boxed();

        // Resolve ready lookups while requests are constructed, retaining eager registration
        // of cold misses without allocating a separate future to own the cache lookup.
        match request.as_mut().now_or_never() {
            Some(result) => async move { result }.boxed(),
            None => request,
        }
    }
}

/// Which segments of a file may enter the [`SegmentCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentCacheScope {
    /// Cache every segment that is read.
    #[default]
    All,
    /// Cache only zone-map segments: the `zones` child of a zoned layout. Data segments are
    /// read from the source every time.
    ZoneMaps,
}

impl SegmentCacheScope {
    /// Return the segments of `layout` that may use the cache, or `None` for every segment.
    pub fn cacheable_segments(
        self,
        layout: &dyn DynLayout,
    ) -> VortexResult<Option<HashSet<SegmentId>>> {
        match self {
            Self::All => Ok(None),
            Self::ZoneMaps => {
                let mut segments = HashSet::default();
                collect_zone_map_segments(layout, &mut segments)?;
                Ok(Some(segments))
            }
        }
    }
}

/// Add the segment IDs of every zone-map subtree in `layout` to `segments`.
fn collect_zone_map_segments(
    layout: &dyn DynLayout,
    segments: &mut HashSet<SegmentId>,
) -> VortexResult<()> {
    if layout.is::<Zoned>() || layout.is::<LegacyStats>() {
        // Slot 0 holds the data, slot 1 holds the zone map.
        if let Some(data) = layout.slot(0)? {
            collect_zone_map_segments(data.as_ref(), segments)?;
        }
        if let Some(zones) = layout.slot(1)? {
            for node in zones.depth_first_traversal() {
                segments.extend(node?.segment_ids());
            }
        }
        return Ok(());
    }
    for child in layout.children()? {
        collect_zone_map_segments(child.as_ref(), segments)?;
    }
    Ok(())
}

/// Identity of an opened Vortex file, used to scope cross-file [`SegmentCache`] entries.
///
/// Two files compare equal only if both [`path`](FileIdentity::path) and
/// [`version`](FileIdentity::version) match. An overwrite at the same path produces a new
/// `FileVersion`, so old cache entries become unreachable rather than serving stale data.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct FileIdentity {
    /// Logical location of the file (path, URI, etc.).
    pub path: Arc<str>,
    /// Content version. Use [`FileVersion::Etag`] when an etag is available; otherwise
    /// fall back to [`FileVersion::SizeMtime`].
    pub version: FileVersion,
}

/// A content version for a [`FileIdentity`].
///
/// Every file has at least a size and modification time (whether on a local filesystem
/// or in an object store), so a version is always available. Use [`FileVersion::Etag`]
/// when the storage layer provides one; it is the most reliable signal of content
/// change. Use [`FileVersion::SizeMtime`] otherwise.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum FileVersion {
    /// Content-derived tag from the storage layer (S3/GCS/Azure etag, etc.).
    Etag(Arc<str>),
    /// Fallback when no etag is available: file size in bytes and modification time
    /// as a Unix timestamp in seconds.
    SizeMtime(u64, i64),
}

/// Hands out a per-file [`SegmentCache`] for a given [`FileIdentity`].
///
/// This is the user-facing trait for configuring cross-file segment caching. The builder
/// owns the shared resources (e.g. a global Moka cache) and decides how to scope per-file
/// keys to avoid collisions between files.
pub trait SegmentCacheBuilder: Send + Sync {
    /// Return a [`SegmentCache`] scoped to `file`.
    fn cache_for(&self, file: &FileIdentity) -> SharedSegmentCache;

    /// Which segments of a file may enter the caches that this builder returns.
    fn scope(&self) -> SegmentCacheScope {
        SegmentCacheScope::All
    }
}

/// A [`SegmentCacheBuilder`] that returns [`NoOpSegmentCache`] for every file.
pub struct NoOpSegmentCacheBuilder;

impl SegmentCacheBuilder for NoOpSegmentCacheBuilder {
    fn cache_for(&self, _file: &FileIdentity) -> SharedSegmentCache {
        Arc::new(NoOpSegmentCache)
    }
}

/// A [`SegmentCacheBuilder`] backed by a single shared Moka cache, with per-file
/// namespacing so that segment IDs from different files never alias.
///
/// Each unique [`FileIdentity`] is assigned a stable `u32` file ID on first use, and
/// the underlying Moka cache is keyed on `(file_id, segment_id)`. Cross-query reuse is
/// enabled for repeated reads of the same file; overwrites change the [`FileVersion`]
/// and therefore produce a fresh file ID, which is the desired behavior.
pub struct NamespacedMokaSegmentCacheBuilder {
    inner: Arc<NamespacedMokaInner>,
    scope: SegmentCacheScope,
}

struct NamespacedMokaInner {
    cache: Cache<(u32, u32), ByteBuffer, FxBuildHasher>,
    file_ids: DashMap<FileIdentity, u32>,
    next_file_id: AtomicU32,
}

impl NamespacedMokaSegmentCacheBuilder {
    /// Create a new builder backed by a Moka cache of the given total capacity in bytes.
    pub fn new(max_capacity_bytes: u64) -> Self {
        let cache = CacheBuilder::new(max_capacity_bytes)
            .name("vortex-namespaced-segment-cache")
            .weigher(|_, buffer: &ByteBuffer| {
                u32::try_from(buffer.len().min(u32::MAX as usize)).vortex_expect("must fit")
            })
            .eviction_policy(EvictionPolicy::tiny_lfu())
            .build_with_hasher(FxBuildHasher);
        Self {
            inner: Arc::new(NamespacedMokaInner {
                cache,
                file_ids: DashMap::default(),
                next_file_id: AtomicU32::new(0),
            }),
            scope: SegmentCacheScope::All,
        }
    }

    /// Restrict the caches of this builder to the segments in `scope`.
    pub fn with_scope(mut self, scope: SegmentCacheScope) -> Self {
        self.scope = scope;
        self
    }
}

impl SegmentCacheBuilder for NamespacedMokaSegmentCacheBuilder {
    fn cache_for(&self, file: &FileIdentity) -> SharedSegmentCache {
        let inner = &self.inner;
        let file_id = *inner
            .file_ids
            .entry(file.clone())
            .or_insert_with(|| inner.next_file_id.fetch_add(1, Ordering::Relaxed));
        Arc::new(NamespacedMokaSegmentCache {
            file_id,
            cache: inner.cache.clone(),
        })
    }

    fn scope(&self) -> SegmentCacheScope {
        self.scope
    }
}

/// Per-file [`SegmentCache`] view returned by [`NamespacedMokaSegmentCacheBuilder`].
struct NamespacedMokaSegmentCache {
    file_id: u32,
    cache: Cache<(u32, u32), ByteBuffer, FxBuildHasher>,
}

#[async_trait]
impl SegmentCache for NamespacedMokaSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(self.cache.get(&(self.file_id, *id)).await)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.cache
            .insert((self.file_id, *id), owned_copy(&buffer))
            .await;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::channel::oneshot;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;
    use vortex_metrics::DefaultMetricsRegistry;
    use vortex_metrics::MetricValue;

    use super::*;

    fn identity(path: &str, etag: &str) -> FileIdentity {
        FileIdentity {
            path: Arc::from(path),
            version: FileVersion::Etag(Arc::from(etag)),
        }
    }

    fn segment(id: u32) -> SegmentId {
        SegmentId::from(id)
    }

    fn buf(byte: u8) -> ByteBuffer {
        ByteBuffer::from(vec![byte])
    }

    fn counter_value(registry: &dyn MetricsRegistry, name: &str) -> u64 {
        registry
            .snapshot()
            .into_iter()
            .find(|m| m.name() == name)
            .map(|m| match m.value() {
                MetricValue::Counter(c) => c.value(),
                other => panic!("expected counter for {name}, got {other:?}"),
            })
            .unwrap_or_else(|| panic!("metric {name} not registered"))
    }

    /// Returns true if `inner` points into the allocation of `outer`.
    fn shares_allocation(inner: &ByteBuffer, outer: &ByteBuffer) -> bool {
        outer
            .as_slice()
            .as_ptr_range()
            .contains(&inner.as_slice().as_ptr())
    }

    /// A slice of a large buffer, like a segment cut from a coalesced read.
    fn coalesced_slice() -> (ByteBuffer, ByteBuffer) {
        let coalesced = ByteBuffer::copy_from_aligned(vec![7u8; 1 << 20], Alignment::new(64));
        let slice = coalesced.slice(4096..4096 + 128);
        assert!(shares_allocation(&slice, &coalesced));
        (coalesced, slice)
    }

    /// Source that returns a one-byte buffer holding the segment ID.
    struct IdSource;

    impl SegmentSource for IdSource {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            let byte = u8::try_from(*id).vortex_expect("test segment IDs fit in u8");
            futures::future::ready(Ok(BufferHandle::new_host(buf(byte)))).boxed()
        }
    }

    #[tokio::test]
    async fn adapter_caches_only_cacheable_segments() -> VortexResult<()> {
        let cache = Arc::new(MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file"));
        let adapter = SegmentCacheSourceAdapter::new(
            Arc::<FileSegmentCache>::clone(&cache),
            Arc::new(IdSource),
        )
        .with_cacheable_segments(Some(Arc::new(HashSet::from_iter([segment(1)]))));

        adapter.request(segment(1)).await?;
        adapter.request(segment(2)).await?;

        assert_eq!(cache.get(segment(1)).await?, Some(buf(1)));
        assert!(cache.get(segment(2)).await?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn adapter_without_restriction_caches_every_segment() -> VortexResult<()> {
        let cache = Arc::new(MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file"));
        let adapter = SegmentCacheSourceAdapter::new(
            Arc::<FileSegmentCache>::clone(&cache),
            Arc::new(IdSource),
        )
        .with_cacheable_segments(None);

        adapter.request(segment(1)).await?;
        adapter.request(segment(2)).await?;

        assert_eq!(cache.get(segment(1)).await?, Some(buf(1)));
        assert_eq!(cache.get(segment(2)).await?, Some(buf(2)));
        Ok(())
    }

    #[test]
    fn instrumented_builder_keeps_inner_scope() {
        let registry: Arc<dyn MetricsRegistry> = Arc::new(DefaultMetricsRegistry::default());
        let inner =
            NamespacedMokaSegmentCacheBuilder::new(1 << 20).with_scope(SegmentCacheScope::ZoneMaps);
        let builder = InstrumentedSegmentCacheBuilder::new(inner, registry, vec![]);
        assert_eq!(builder.scope(), SegmentCacheScope::ZoneMaps);
        assert_eq!(
            NamespacedMokaSegmentCacheBuilder::new(1 << 20).scope(),
            SegmentCacheScope::All
        );
    }

    #[tokio::test]
    async fn moka_stores_owned_copy_of_slice() -> VortexResult<()> {
        let (coalesced, slice) = coalesced_slice();
        let cache = MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file");
        cache.put(segment(1), slice.clone()).await?;

        let cached = cache.get(segment(1)).await?.vortex_expect("cached");
        assert_eq!(cached, slice);
        assert_eq!(cached.alignment(), slice.alignment());
        assert!(!shares_allocation(&cached, &coalesced));
        Ok(())
    }

    #[tokio::test]
    async fn namespaced_stores_owned_copy_of_slice() -> VortexResult<()> {
        let (coalesced, slice) = coalesced_slice();
        let builder = NamespacedMokaSegmentCacheBuilder::new(1 << 20);
        let cache = builder.cache_for(&identity("s3://bucket/a.vortex", "e1"));
        cache.put(segment(1), slice.clone()).await?;

        let cached = cache.get(segment(1)).await?.vortex_expect("cached");
        assert_eq!(cached, slice);
        assert_eq!(cached.alignment(), slice.alignment());
        assert!(!shares_allocation(&cached, &coalesced));
        Ok(())
    }

    #[tokio::test]
    async fn namespaced_isolates_files_by_path() -> VortexResult<()> {
        let builder = NamespacedMokaSegmentCacheBuilder::new(1 << 20);

        let cache_a = builder.cache_for(&identity("a.vortex", "v1"));
        let cache_b = builder.cache_for(&identity("b.vortex", "v1"));

        cache_a.put(segment(7), buf(0xAA)).await?;

        // Same SegmentId on a different file must NOT see file A's data.
        assert_eq!(cache_a.get(segment(7)).await?.as_ref(), Some(&buf(0xAA)));
        assert!(cache_b.get(segment(7)).await?.is_none());

        Ok(())
    }

    #[tokio::test]
    async fn namespaced_treats_version_change_as_new_file() -> VortexResult<()> {
        let builder = NamespacedMokaSegmentCacheBuilder::new(1 << 20);

        let v1 = builder.cache_for(&identity("a.vortex", "v1"));
        v1.put(segment(0), buf(0x11)).await?;

        // Same path, different etag — must produce an isolated namespace.
        let v2 = builder.cache_for(&identity("a.vortex", "v2"));
        assert!(v2.get(segment(0)).await?.is_none());

        // The original version still sees its own data.
        assert_eq!(v1.get(segment(0)).await?.as_ref(), Some(&buf(0x11)));

        Ok(())
    }

    #[tokio::test]
    async fn namespaced_reuses_namespace_for_same_identity() -> VortexResult<()> {
        let builder = NamespacedMokaSegmentCacheBuilder::new(1 << 20);
        let id = identity("a.vortex", "v1");

        // First open writes; second open must read the same entry back.
        builder.cache_for(&id).put(segment(3), buf(0x42)).await?;
        let later = builder.cache_for(&id);
        assert_eq!(later.get(segment(3)).await?.as_ref(), Some(&buf(0x42)));

        Ok(())
    }

    #[tokio::test]
    async fn instrumented_counts_hits_misses_stores() -> VortexResult<()> {
        let registry: Arc<dyn MetricsRegistry> = Arc::new(DefaultMetricsRegistry::default());
        let builder = InstrumentedSegmentCacheBuilder::new(
            NamespacedMokaSegmentCacheBuilder::new(1 << 20),
            Arc::clone(&registry),
            vec![],
        );

        let cache = builder.cache_for(&identity("a.vortex", "v1"));

        // Miss → put → hit.
        assert!(cache.get(segment(0)).await?.is_none());
        cache.put(segment(0), buf(0x01)).await?;
        assert_eq!(cache.get(segment(0)).await?.as_ref(), Some(&buf(0x01)));

        assert_eq!(
            counter_value(&*registry, "vortex.file.segments.cache.misses"),
            1
        );
        assert_eq!(
            counter_value(&*registry, "vortex.file.segments.cache.stores"),
            1
        );
        assert_eq!(
            counter_value(&*registry, "vortex.file.segments.cache.hits"),
            1
        );

        Ok(())
    }

    #[rstest]
    #[case::lru(SegmentEviction::Lru)]
    #[case::tiny_lfu(SegmentEviction::TinyLfu)]
    #[tokio::test]
    async fn shared_cache_separates_files(#[case] eviction: SegmentEviction) -> VortexResult<()> {
        let shared = MokaSegmentCache::new(1 << 20, eviction);
        let a = shared.for_file("a");
        let b = shared.for_file("b");
        let id = SegmentId::from(0);

        a.put(id, ByteBuffer::copy_from(b"from a")).await?;
        assert_eq!(a.get(id).await?.as_deref(), Some(b"from a".as_slice()));
        assert!(b.get(id).await?.is_none());

        // A later view with the same source ID sees what the earlier one stored.
        let a_again = shared.for_file("a");
        assert_eq!(
            a_again.get(id).await?.as_deref(),
            Some(b"from a".as_slice())
        );
        Ok(())
    }

    #[rstest]
    #[case::lru(SegmentEviction::Lru)]
    #[case::tiny_lfu(SegmentEviction::TinyLfu)]
    #[tokio::test]
    async fn shared_cache_is_capped_by_bytes(
        #[case] eviction: SegmentEviction,
    ) -> VortexResult<()> {
        let shared = MokaSegmentCache::new(1000, eviction);
        let file = shared.for_file("file");
        for i in 0..10u32 {
            file.put(SegmentId::from(i), ByteBuffer::copy_from(vec![0u8; 400]))
                .await?;
        }

        shared.run_pending_tasks().await;
        assert!(shared.weighted_size() <= 1000);
        assert!(shared.entry_count() <= 2);

        // LRU admits every segment, so the most recently stored one survives.
        if eviction == SegmentEviction::Lru {
            assert!(file.get(SegmentId::from(9)).await?.is_some());
        }
        Ok(())
    }

    #[derive(Default)]
    struct CountingSource(AtomicUsize, Arc<AtomicUsize>);

    impl SegmentSource for CountingSource {
        fn request(&self, _id: SegmentId) -> SegmentFuture {
            self.0.fetch_add(1, Ordering::SeqCst);
            let demanded = Arc::clone(&self.1);
            async move {
                demanded.fetch_add(1, Ordering::SeqCst);
                Ok(BufferHandle::new_host(ByteBuffer::copy_from(b"source")))
            }
            .boxed()
        }
    }

    #[tokio::test]
    async fn cache_lookup_preserves_registration_and_demand_order() -> VortexResult<()> {
        let cache = MokaSegmentCache::new(1024, SegmentEviction::Lru).for_file("file");
        let hit = SegmentId::from(0);
        cache.put(hit, ByteBuffer::copy_from(b"cached")).await?;
        let source = Arc::new(CountingSource::default());
        let cached =
            SegmentCacheSourceAdapter::new(Arc::new(cache), Arc::<CountingSource>::clone(&source));

        assert_eq!(
            cached.request(hit).await?.unwrap_host(),
            ByteBuffer::copy_from(b"cached")
        );
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        let miss = cached.request(SegmentId::from(1));
        assert_eq!(source.0.load(Ordering::SeqCst), 1);
        assert_eq!(source.1.load(Ordering::SeqCst), 0);
        assert_eq!(miss.await?.unwrap_host(), ByteBuffer::copy_from(b"source"));
        assert_eq!(source.1.load(Ordering::SeqCst), 1);
        Ok(())
    }

    struct DelayedCache(Mutex<Option<oneshot::Receiver<Option<ByteBuffer>>>>);

    #[async_trait]
    impl SegmentCache for DelayedCache {
        async fn get(&self, _id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
            let lookup = self
                .0
                .lock()
                .take()
                .vortex_expect("lookup is not restarted");
            Ok(lookup.await.expect("test supplies lookup result"))
        }

        async fn put(&self, _id: SegmentId, _buffer: ByteBuffer) -> VortexResult<()> {
            Ok(())
        }
    }

    #[rstest]
    #[case::hit(true)]
    #[case::miss(false)]
    #[tokio::test]
    async fn pending_lookup_finishes_before_registering_reads(
        #[case] hit: bool,
    ) -> VortexResult<()> {
        let (sender, receiver) = oneshot::channel();
        let cache = Arc::new(DelayedCache(Mutex::new(Some(receiver))));
        let source = Arc::new(CountingSource::default());
        let cached = SegmentCacheSourceAdapter::new(cache, Arc::<CountingSource>::clone(&source));
        let mut request = cached.request(SegmentId::from(0));
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        assert!(futures::poll!(request.as_mut()).is_pending());
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        sender
            .send(hit.then(|| ByteBuffer::copy_from(b"cached")))
            .unwrap();
        let expected: &[u8] = if hit { b"cached" } else { b"source" };
        assert_eq!(request.await?.unwrap_host().as_ref(), expected);
        assert_eq!(source.0.load(Ordering::SeqCst), usize::from(!hit));
        Ok(())
    }
}
