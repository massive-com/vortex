// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use async_trait::async_trait;
use futures::FutureExt;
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
#[async_trait]
pub trait SegmentCache: Send + Sync {
    /// Return a cached segment, or `None` on cache miss.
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

/// A [`SegmentCache`] based around an in-memory Moka cache.
pub struct MokaSegmentCache(Cache<SegmentId, ByteBuffer, FxBuildHasher>);

impl MokaSegmentCache {
    /// Construct a Moka-backed cache capped by total buffer bytes.
    pub fn new(max_capacity_bytes: u64) -> Self {
        Self(
            CacheBuilder::new(max_capacity_bytes)
                .name("vortex-segment-cache")
                // Weight each segment by the number of bytes in the buffer.
                .weigher(|_, buffer: &ByteBuffer| {
                    u32::try_from(buffer.len().min(u32::MAX as usize)).vortex_expect("must fit")
                })
                // We configure LFU (vs LRU) since the cache is mostly used when re-reading the
                // same file - it is _not_ used when reading the same segments during a single
                // scan.
                .eviction_policy(EvictionPolicy::tiny_lfu())
                .build_with_hasher(FxBuildHasher),
        )
    }
}

#[async_trait]
impl SegmentCache for MokaSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(self.0.get(&id).await)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.0.insert(id, owned_copy(&buffer)).await;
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
        let delegate = self.source.request(id);
        if let Some(cacheable) = &self.cacheable
            && !cacheable.contains(&id)
        {
            return delegate;
        }
        let cache = Arc::clone(&self.cache);

        async move {
            if let Ok(Some(segment)) = cache.get(id).await {
                tracing::debug!("Resolved segment {} from cache", id);
                return Ok(BufferHandle::new_host(segment));
            }
            let result = delegate.await?;
            // Cache only CPU buffers; device buffers are not cached.
            if let Some(buffer) = result.as_host_opt()
                && let Err(e) = cache.put(id, buffer.clone()).await
            {
                tracing::warn!("Failed to store segment {} in cache: {}", id, e);
            }
            Ok(result)
        }
        .boxed()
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
    use vortex_buffer::Alignment;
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
        let cache = Arc::new(MokaSegmentCache::new(1 << 20));
        let adapter = SegmentCacheSourceAdapter::new(
            Arc::<MokaSegmentCache>::clone(&cache),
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
        let cache = Arc::new(MokaSegmentCache::new(1 << 20));
        let adapter = SegmentCacheSourceAdapter::new(
            Arc::<MokaSegmentCache>::clone(&cache),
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
        let cache = MokaSegmentCache::new(1 << 20);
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
}
