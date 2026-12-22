//! Selectors over series that hold native histograms, end to end.
//!
//! What a selector picks is checked against the definition of the lookback
//! written the obvious way over the stored samples, for every layout a store
//! may hand the same samples over in.

use std::num::{NonZeroU64, NonZeroUsize};

use promql_engine::{
    series, Engine, EngineError, EngineOptions, ExecutionOptions, InstantResult,
    MemorySeriesSource, RangeQuery, Series,
};
use promql_model::histogram::FloatHistogram;
use promql_parser::SeriesDescription;

const INTERVAL_MS: i64 = 30_000;

/// A sample of either kind, comparable whatever its value: a float by its
/// bits.
#[derive(Debug, Clone, PartialEq)]
enum Point {
    Float(u64),
    Histogram(FloatHistogram),
}

fn descriptions() -> Vec<SeriesDescription> {
    [
        // Floats and histograms by turns, with a gap longer than the
        // lookback, a stale marker after each kind and a NaN.
        r#"x{pod="mixed"} 1 {{schema:1 sum:5 count:4 buckets:[1 2 1]}} 3 {{sum:6 count:3 n_buckets:[3]}} stale _ 4 stale _x6 {{schema:-53 sum:1 count:5 custom_values:[5 10] buckets:[1 4]}} NaN 7"#,
        r#"x{pod="histograms"} {{schema:0 sum:1 count:1 buckets:[1]}}x8 _x9"#,
        r#"x{pod="floats"} 1+1x18"#,
        r#"y 1 2 3"#,
    ]
    .iter()
    .map(|l| promql_parser::parse_series_desc(l).expect("series line parses"))
    .collect()
}

fn source() -> MemorySeriesSource {
    MemorySeriesSource::from_descriptions(&descriptions(), INTERVAL_MS as f64 / 1000.0)
}

/// The same samples as one row a series, cut into chunks, into blocks on top,
/// and spread over partitions.
fn layouts() -> Vec<(&'static str, MemorySeriesSource)> {
    let n = |n| NonZeroUsize::new(n).unwrap();
    // Neither span is a multiple of the interval or of a step, so edges fall
    // between the kinds and inside lookbacks.
    let chunked = || source().chunked(70_000).rows_per_batch(n(1));
    let blocks = NonZeroU64::new(200_000).unwrap();
    vec![
        ("plain", source()),
        ("a sample a chunk", source().chunked(0)),
        ("chunked", chunked()),
        ("blocks", chunked().blocks(blocks)),
        ("partitions", chunked().blocks(blocks).partitions(n(3))),
    ]
}

fn engine(batch_size: usize) -> Engine {
    let execution = ExecutionOptions::new().with_batch_size(NonZeroUsize::new(batch_size).unwrap());
    Engine::blocking_with_options(EngineOptions::new().with_execution_options(execution)).unwrap()
}

fn points(s: &Series) -> Vec<(i64, Point)> {
    let floats = s.timestamps().iter().zip(s.values());
    let mut points: Vec<_> = floats
        .map(|(t, v)| (*t, Point::Float(v.to_bits())))
        .chain(
            s.histograms()
                .iter()
                .map(|(t, h)| (*t, Point::Histogram(h.clone()))),
        )
        .collect();
    points.sort_by_key(|(t, _)| *t);
    points
}

type Answer = Vec<(String, Vec<(i64, Point)>)>;

fn answer(series: &[Series]) -> Answer {
    let mut answer: Answer = series
        .iter()
        .map(|s| (s.label("pod").to_owned(), points(s)))
        .collect();
    answer.sort_by(|a, b| a.0.cmp(&b.0));
    answer
}

fn is_stale(p: &Point) -> bool {
    const STALE_NAN: u64 = 0x7ff0_0000_0000_0002;
    match p {
        Point::Float(bits) => *bits == STALE_NAN,
        Point::Histogram(h) => h.sum.to_bits() == STALE_NAN,
    }
}

/// The samples of an `x` series, straight from its description.
fn stored(sd: &SeriesDescription) -> Option<(String, Vec<(i64, Point)>)> {
    let label = |name: &str| sd.labels.iter().find(|l| l.name == name);
    let pod = label("pod")?.value.clone();
    let points = (0..)
        .step_by(INTERVAL_MS as usize)
        .zip(&sd.values)
        .filter(|(_, v)| !v.omitted)
        .map(|(t, v)| match &v.histogram {
            Some(h) => (t, Point::Histogram(FloatHistogram::clone(h))),
            None => (t, Point::Float(v.value.to_bits())),
        })
        .collect();
    Some((pod, points))
}

/// The latest sample in `(t - lookback, t]` at every step, unless it is a
/// stale marker, for the `x` series.
fn lookback(range: &RangeQuery, pick: impl Fn(i64, &Point) -> Point) -> Answer {
    let mut stored: Answer = descriptions().iter().filter_map(stored).collect();
    stored.sort_by(|a, b| a.0.cmp(&b.0));
    stored
        .into_iter()
        .map(|(pod, samples)| {
            let steps = (range.start_ms..=range.end_ms).step_by(range.step_ms as usize);
            let picked = steps
                .filter_map(|t| {
                    let (at, p) = samples.iter().rfind(|(at, _)| *at <= t)?;
                    (*at > t - range.lookback_ms && !is_stale(p)).then(|| (t, pick(*at, p)))
                })
                .collect();
            (pod, picked)
        })
        .filter(|(_, picked): &(String, Vec<_>)| !picked.is_empty())
        .collect()
}

fn ranges() -> Vec<RangeQuery> {
    [
        (0, 600_000, 30_000),
        (0, 600_000, 7_000),
        (45_000, 45_000, 1),
    ]
    .into_iter()
    .flat_map(|(start, end, step)| {
        [60_000, 300_000].map(|lookback_ms| RangeQuery {
            lookback_ms,
            ..RangeQuery::new(start, end, step)
        })
    })
    .collect()
}

fn assert_answers(query: &str, pick: impl Fn(i64, &Point) -> Point + Copy) {
    for batch_size in [1, 8192] {
        let engine = engine(batch_size);
        for (layout, source) in layouts() {
            for range in ranges() {
                let batches = engine.range_query(&source, query, &range).unwrap();
                let got = series::coalesce(series::decode(&batches).unwrap()).unwrap();
                assert_eq!(
                    answer(&got),
                    lookback(&range, pick),
                    "{query}, {layout}, batches of {batch_size}, {range:?}"
                );
            }
        }
    }
}

#[test]
fn a_selector_picks_the_latest_sample_of_either_kind() {
    assert_answers("x", |_, p| p.clone());
    assert_answers("(x)", |_, p| p.clone());
}

#[test]
fn the_timestamp_of_a_histogram_is_a_float() {
    assert_answers("timestamp(x)", |at, _| {
        Point::Float((at as f64 / 1000.0).to_bits())
    });
}

/// The fixture must exercise what the reference is there for.
#[test]
fn the_reference_answers_with_both_kinds() {
    let answer = lookback(&ranges()[0], |_, p| p.clone());
    let kinds = |pod: &str| {
        let (_, points) = answer.iter().find(|(p, _)| p == pod).unwrap();
        let histogram = |(_, p): &&(i64, Point)| matches!(p, Point::Histogram(_));
        let histograms = points.iter().filter(histogram).count();
        (points.len() - histograms, histograms)
    };
    let (floats, histograms) = kinds("mixed");
    assert!(floats > 2 && histograms > 2, "{floats} {histograms}");
    assert_eq!(kinds("histograms").0, 0);
    assert_eq!(kinds("floats").1, 0);
}

#[test]
fn an_instant_vector_holds_a_histogram_at_the_evaluation_time() {
    let result = engine(8192).instant_query(&source(), r#"x{pod="mixed"}"#, 40_000);
    let InstantResult::Vector(batches) = result.unwrap() else {
        panic!("a vector");
    };
    let [series] = &series::decode(&batches).unwrap()[..] else {
        panic!("one series");
    };
    assert!(series.timestamps().is_empty());
    let [(40_000, h)] = series.histograms() else {
        panic!("one histogram at 40s: {:?}", series.histograms());
    };
    assert_eq!((h.sum, h.count), (5.0, 4.0));
}

/// A selection declares the column for the histograms it holds, so a
/// selection of floats next to them answers without one, and every operator
/// still takes it.
#[test]
fn a_selection_of_floats_carries_no_histograms_column() {
    let range = RangeQuery::new(0, 600_000, 30_000);
    let engine = engine(8192);
    for query in [r#"x{pod="floats"}"#, r#"sum(rate(x{pod="floats"}[2m]))"#] {
        let batches = engine.range_query(&source(), query, &range).unwrap();
        assert!(!batches.is_empty(), "{query}");
        for batch in batches {
            assert!(batch.column_by_name("histograms").is_none(), "{query}");
        }
    }
    let refused = engine.range_query(&source(), "sum(x)", &range);
    assert!(matches!(refused, Err(EngineError::Unsupported(_))));
}

/// The column is for the histograms handed over, not for those the series
/// holds elsewhere: with it, a query over floats would be refused.
#[test]
fn a_histogram_outside_the_time_range_does_not_refuse_a_float_query() {
    let build = || {
        let series = Series::new(&[("__name__", "x")], vec![600_000], vec![7.0])
            .and_then(|s| s.with_histograms(vec![(0, FloatHistogram::default())]))
            .unwrap();
        MemorySeriesSource::try_new(vec![series]).unwrap()
    };
    for source in [build(), build().blocks(NonZeroU64::new(60_000).unwrap())] {
        let result = engine(8192).instant_query(&source, "sum(x)", 600_000);
        let InstantResult::Vector(batches) = result.unwrap() else {
            panic!("a vector");
        };
        assert_eq!(series::decode(&batches).unwrap()[0].values(), [7.0]);
    }
}

/// One row longer than the evaluator's work unit (32,768), so its merged
/// samples outlive several suspensions of the push.
#[test]
fn a_long_row_keeps_its_histograms_across_suspensions() {
    const SAMPLES: i64 = 100_000;
    let histogram = |t: i64| FloatHistogram {
        sum: t as f64,
        ..FloatHistogram::default()
    };
    let (floats, histograms): (Vec<i64>, Vec<i64>) = (0..SAMPLES).partition(|t| t % 3 == 0);
    let values = floats.iter().map(|t| *t as f64).collect();
    let series = Series::new(&[("__name__", "x")], floats, values)
        .and_then(|s| s.with_histograms(histograms.iter().map(|t| (*t, histogram(*t))).collect()))
        .unwrap();
    let source = MemorySeriesSource::try_new(vec![series]).unwrap();
    let range = RangeQuery::new(0, SAMPLES - 1, 7);
    let batches = engine(8192).range_query(&source, "x", &range).unwrap();
    let [got] = &series::decode(&batches).unwrap()[..] else {
        panic!("one series");
    };
    let want: Vec<_> = (0..SAMPLES)
        .step_by(7)
        .map(|t| match t % 3 {
            0 => (t, Point::Float((t as f64).to_bits())),
            _ => (t, Point::Histogram(histogram(t))),
        })
        .collect();
    assert!(points(got) == want, "wrong samples picked");
}

/// A series of histograms goes stale with a histogram: a series description
/// can only spell the float marker.
#[test]
fn a_stale_histogram_ends_the_series() {
    let histogram = |sum: f64| FloatHistogram {
        sum,
        ..FloatHistogram::default()
    };
    let stale = f64::from_bits(0x7ff0_0000_0000_0002);
    // A NaN sum is an ordinary sample: only the marker's bits are stale.
    let samples = vec![
        (0, histogram(1.0)),
        (10, histogram(f64::NAN)),
        (20, histogram(stale)),
        (40, histogram(2.0)),
    ];
    let series = Series::new(&[("__name__", "x")], vec![], vec![])
        .and_then(|s| s.with_histograms(samples))
        .unwrap();
    let source = MemorySeriesSource::try_new(vec![series]).unwrap();
    let range = RangeQuery::new(0, 50, 10);
    for query in ["x", "timestamp(x)"] {
        let batches = engine(8192).range_query(&source, query, &range).unwrap();
        let steps: Vec<_> = series::decode(&batches)
            .unwrap()
            .iter()
            .flat_map(points)
            .map(|(t, _)| t)
            .collect();
        assert_eq!(steps, [0, 10, 40, 50], "{query}");
    }
}
