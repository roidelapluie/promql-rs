//! The runtime a caller gives an engine is the one its queries run in.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use datafusion::error::{DataFusionError, Result};
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
};
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use promql_engine::{
    Engine, EngineError, EngineOptions, ExecutionOptions, MemorySeriesSource, RangeQuery, Series,
};

fn source() -> MemorySeriesSource {
    let series = (0..2000).map(|i| {
        let pod = i.to_string();
        let ts: Vec<i64> = (0..60).map(|t| t * 15_000).collect();
        let vs = vec![1.0; ts.len()];
        Series::new(&[("__name__", "x"), ("pod", &pod)], ts, vs).unwrap()
    });
    MemorySeriesSource::try_new(series.collect()).unwrap()
}

/// A limited pool that remembers the most it held.
#[derive(Debug)]
struct PeakPool {
    pool: GreedyMemoryPool,
    peak: AtomicUsize,
}

impl fmt::Display for PeakPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

impl MemoryPool for PeakPool {
    fn name(&self) -> &str {
        "peak"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.pool.grow(reservation, additional);
        self.peak.fetch_max(self.reserved(), Ordering::Relaxed);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.pool.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.pool.try_grow(reservation, additional)?;
        self.peak.fetch_max(self.reserved(), Ordering::Relaxed);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.pool.reserved()
    }
}

fn runtime(limit: usize) -> Arc<RuntimeEnv> {
    let no_files = DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled);
    RuntimeEnvBuilder::new()
        .with_memory_limit(limit, 1.0)
        .with_disk_manager_builder(no_files)
        .build_arc()
        .unwrap()
}

fn engine(runtime: &Arc<RuntimeEnv>) -> Engine {
    let execution = ExecutionOptions::new().with_runtime_env(Arc::clone(runtime));
    Engine::blocking_with_options(EngineOptions::new().with_execution_options(execution)).unwrap()
}

const QUERY: &str = "sum by (pod) (rate(x[1m]))";

fn range() -> RangeQuery {
    RangeQuery::new(0, 900_000, 15_000)
}

const LIMIT: usize = 5 << 19;

#[test]
fn a_query_over_the_memory_limit_fails_and_gives_its_memory_back() {
    let source = source();
    // Enough for the evaluator to take in the samples, not for its answer too.
    let pool = Arc::new(PeakPool {
        pool: GreedyMemoryPool::new(LIMIT),
        peak: AtomicUsize::new(0),
    });
    let small = RuntimeEnvBuilder::new().with_memory_pool(Arc::clone(&pool) as _);
    let engine = engine(&small.build_arc().unwrap());
    for _ in 0..2 {
        let error = engine.range_query(&source, QUERY, &range()).unwrap_err();
        let EngineError::DataFusion(error) = error else {
            panic!("{error}");
        };
        assert!(
            matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)),
            "{error}"
        );
        assert!(pool.peak.swap(0, Ordering::Relaxed) > LIMIT / 2);
        assert_eq!(pool.reserved(), 0);
    }
    // A query that fits still runs.
    let answer = engine.range_query(&source, r#"rate(x{pod="1"}[1m])"#, &range());
    assert_eq!(
        answer.unwrap().iter().map(|b| b.num_rows()).sum::<usize>(),
        1
    );
}

#[test]
fn engines_with_one_runtime_share_its_limit() {
    let source = source();
    let shared = runtime(64 << 20);
    let (one, two) = (engine(&shared), engine(&shared));
    one.range_query(&source, QUERY, &range()).unwrap();
    two.range_query(&source, QUERY, &range()).unwrap();
    // What somebody else holds is not left for either of them.
    let held = MemoryConsumer::new("held").register(&shared.memory_pool);
    held.try_grow((64 << 20) - (64 << 10)).unwrap();
    for engine in [&one, &two] {
        engine.range_query(&source, QUERY, &range()).unwrap_err();
    }
}

/// An aggregation by name whose members differ in their mark is one series over
/// all blocks, but holds steps only where it has samples: here the first and the
/// last of 100,000, which would be 25 MB of lanes.
#[test]
fn an_aggregation_by_name_holds_no_steps_between_sparse_blocks() {
    const LAST: u64 = 99_999;
    let mut series = Vec::new();
    for id in 0..32 {
        let line = format!(r#"x{{id="{id}"}} 1 stale _x{} 1"#, LAST - 2);
        series.push(promql_parser::parse_series_desc(&line).unwrap());
    }
    let source = MemorySeriesSource::from_descriptions(&series, 15.0)
        .blocks(std::num::NonZeroU64::new(3_600_000).unwrap());
    let runtime = runtime(8 << 20);
    let execution = ExecutionOptions::new().with_runtime_env(Arc::clone(&runtime));
    let options = EngineOptions::new()
        .with_delayed_name_removal(true)
        .with_execution_options(execution);
    let engine = Engine::blocking_with_options(options).unwrap();
    let query = r#"sum by (__name__, id) (label_replace(x * 1, "__name__", "x", "id", "1"))"#;
    for query in [query.to_string(), format!("sum by (id) ({query})")] {
        let range = RangeQuery::new(0, LAST as i64 * 15_000, 15_000);
        let batches = engine.range_query(&source, &query, &range).unwrap();
        // A row per block, or one for both.
        let mut answer: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for s in promql_engine::series::decode(&batches).unwrap() {
            let labels = format!("{:?}", s.labels().collect::<Vec<_>>());
            answer.entry(labels).or_default().extend(s.timestamps());
        }
        assert_eq!(answer.len(), 32, "{query}");
        for timestamps in answer.values_mut() {
            timestamps.sort();
            assert_eq!(*timestamps, [0, LAST as i64 * 15_000], "{query}");
        }
    }
}
