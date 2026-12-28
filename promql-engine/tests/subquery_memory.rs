//! A subquery takes no more memory than it reserves in the memory pool, holds
//! its samples once, and fails where the pool has no more to give.
//!
//! The allocator of this binary counts, so it has one test: another one at the
//! same time would be counted too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::{collect, ExecutionPlan};
use datafusion::prelude::{SessionConfig, SessionContext};
use promql_engine::{
    series, Engine, EngineOptions, ExecutionOptions, MemorySeriesSource, RangeQuery,
};
use tokio::runtime::Runtime;

/// Bytes in use and the most there were.
struct Peak {
    used: AtomicIsize,
    peak: AtomicIsize,
}

impl Peak {
    const fn new() -> Self {
        Self {
            used: AtomicIsize::new(0),
            peak: AtomicIsize::new(0),
        }
    }

    fn add(&self, bytes: isize) {
        let now = self.used.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(now, Ordering::Relaxed);
    }
}

struct Counting;

static HEAP: Peak = Peak::new();

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP.add(layout.size() as isize);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HEAP.add(-(layout.size() as isize));
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

const SERIES: usize = 64;
const MIB: usize = 1 << 20;

/// Run `plan` with `limit` bytes in the pool. What it answers, and the bytes it
/// had allocated at its peak.
fn run(
    rt: &Runtime,
    plan: &Arc<dyn ExecutionPlan>,
    limit: usize,
    disk: bool,
    batch_size: usize,
) -> (Result<Vec<RecordBatch>>, usize) {
    let mode = match disk {
        true => DiskManagerMode::OsTmpDirectory,
        false => DiskManagerMode::Disabled,
    };
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(limit)))
        .with_disk_manager_builder(DiskManagerBuilder::default().with_mode(mode))
        .build_arc()
        .unwrap();
    let config = SessionConfig::new().with_batch_size(batch_size);
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    let plan = reset_plan_states(Arc::clone(plan)).unwrap();
    let before = HEAP.used.load(Ordering::Relaxed);
    HEAP.peak.store(before, Ordering::Relaxed);
    let answer = rt.block_on(collect(plan, ctx.task_ctx()));
    let peak = HEAP.peak.load(Ordering::Relaxed) - before;
    (answer, peak as usize)
}

#[test]
fn a_subquery_reserves_what_it_holds_before_it_holds_it() {
    let rt = Runtime::new().unwrap();
    let n = |n| NonZeroUsize::new(n).unwrap();
    let load: Vec<_> = (0..SERIES)
        .flat_map(|i| {
            [
                format!(r#"x{{pod="{i}"}} 1"#),
                format!(
                    r#"h{{pod="{i}"}} {{{{schema:0 sum:1 count:9 buckets:[1 2 1 1 1 1 1 1]}}}}"#
                ),
            ]
        })
        .map(|l| promql_parser::parse_series_desc(&l).unwrap())
        .collect();
    // 8 MiB of samples or a little more.
    for (metric, steps) in [("x", 8192), ("h", 1024)] {
        for partitions in [1, 4] {
            let source = MemorySeriesSource::from_descriptions(&load, 1.0)
                .chunked(1000)
                .partitions(n(partitions));
            let execution = ExecutionOptions::new().with_target_partitions(n(4));
            let options = EngineOptions::new().with_execution_options(execution);
            let engine = Engine::with_options(options);
            let end = steps * 1000;
            let at = RangeQuery {
                lookback_ms: end + 1000,
                ..RangeQuery::new(end, end, 1)
            };
            let query = format!("count_over_time({metric}[{steps}s:1s])");
            let prepared = rt.block_on(engine.prepare_async(&source, &query, &at));
            let prepared = prepared.unwrap();
            let run = |limit, disk, batch| run(&rt, prepared.physical_plan(), limit, disk, batch);
            let check = |answer: Vec<RecordBatch>| {
                let answer = series::decode(&answer).unwrap();
                assert_eq!(answer.len(), SERIES);
                assert!(answer.iter().all(|s| s.values() == [steps as f64]));
            };
            let case = format!("{query}, {partitions} partitions");

            // With a series a batch, and with all of them in one. The evaluation
            // reserves a batch once it is made, so not with several partitions,
            // each of which makes one at the same time.
            let batches: &[usize] = if partitions == 1 { &[1, SERIES] } else { &[1] };
            let limits = [6, 12, 16, 24].map(|limit| limit * MIB);
            for (batch, limit) in batches.iter().flat_map(|b| limits.map(|l| (*b, l))) {
                // Here the evaluation makes a batch as large as all the samples.
                if batch == SERIES && limit == limits[0] {
                    continue;
                }
                // It does not go to disk, so it makes no difference to have one.
                for disk in [false, true] {
                    let case = format!("{case}, {limit} bytes, disk {disk}, {batch} rows a batch");
                    let (answer, peak) = run(limit, disk, batch);
                    assert!(peak < limit + MIB, "{case}: {peak} bytes");
                    match answer {
                        // The samples alone are 8 MiB.
                        Ok(_) if limit == limits[0] => panic!("{case}: more than the pool has"),
                        Ok(answer) => check(answer),
                        Err(e) => {
                            assert!(limit == limits[0], "{case}: {e}");
                            assert!(
                                matches!(e.find_root(), DataFusionError::ResourcesExhausted(_)),
                                "{case}: {e}"
                            );
                        }
                    }
                }
            }
        }
    }
}
