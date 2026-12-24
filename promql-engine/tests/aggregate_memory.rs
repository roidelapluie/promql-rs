//! What `topk` and `quantile` allocate over a long grid with few samples on it.
//!
//! Alone in its binary: the allocator counts for the whole process.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::collect;
use promql_engine::{series, Engine, MemorySeriesSource, RangeQuery};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(live, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        System.dealloc(at, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// 32 groups with a sample at each end of 100000 steps. A word per step is
/// 800 KB, a heap per step and group 77 MB.
#[tokio::test]
async fn memory_follows_the_samples_and_not_the_span_of_the_grid() {
    const STEP_MS: i64 = 300_000;
    const LAST: i64 = 99_999;
    let lines: Vec<_> = (0..32)
        .map(|i| format!(r#"x{{pod="{i:02}"}} 1 _x{} 1"#, LAST - 1))
        .map(|line| promql_parser::parse_series_desc(&line).unwrap())
        .collect();
    let source = MemorySeriesSource::from_descriptions(&lines, 300.0);
    let range = RangeQuery::new(0, LAST * STEP_MS, STEP_MS);
    for query in ["topk by (pod) (3, x)", "quantile by (pod) (0.5, x)"] {
        let engine = Engine::new();
        let prepared = engine.prepare_async(&source, query, &range).await.unwrap();
        let env = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(512 << 10)))
            .build_arc()
            .unwrap();
        let context = Arc::new(TaskContext::default().with_runtime(env));
        let before = LIVE.load(Ordering::Relaxed);
        PEAK.store(before, Ordering::Relaxed);
        let batches = collect(Arc::clone(prepared.physical_plan()), context)
            .await
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let peak = PEAK.load(Ordering::Relaxed) - before;
        let answer = series::decode(&batches).unwrap();
        assert_eq!(answer.len(), 32, "{query}");
        assert!(answer.iter().all(|s| s.timestamps() == [0, LAST * STEP_MS]));
        assert!(peak < 700_000, "{query} took {peak} bytes");
    }
}
