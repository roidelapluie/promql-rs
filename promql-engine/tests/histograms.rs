//! Selectors over series that hold native histograms, end to end.
//!
//! What a selector picks is checked against the definition of the lookback
//! written the obvious way over the stored samples, for every layout a store
//! may hand the same samples over in.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::{RecordBatch, UInt64Array};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::catalog::Session;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::physical_plan::ExecutionPlan;
use promql_engine::{
    series, Engine, EngineOptions, ExecutionOptions, InstantResult, MemorySeriesSource, RangeQuery,
    SelectHints, Series, SeriesSource,
};
use promql_model::histogram::{CounterResetHint, FloatHistogram, Span};
use promql_parser::ast::LabelMatcher;
use promql_parser::{ParserOptions, SeriesDescription};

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
        // A counter that resets, then changes resolution and layout.
        r#"x{pod="counter"} {{schema:1 sum:1 count:3 buckets:[1 2]}}+{{schema:1 sum:2 count:3 buckets:[1 1 1]}}x5 {{schema:1 sum:1 count:1 buckets:[1]}} {{schema:0 sum:4 count:4 buckets:[2 2]}} {{schema:0 sum:4 count:6 buckets:[2 2 2]}} {{schema:-53 sum:1 count:7 custom_values:[5 10] buckets:[1 6]}} {{schema:-53 sum:9 count:9 custom_values:[5 10] buckets:[2 7]}}"#,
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
    let options = EngineOptions::new()
        .with_execution_options(execution)
        .with_parser_options(ParserOptions::new().with_extended_range_selectors(true));
    Engine::blocking_with_options(options).unwrap()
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
/// stale marker or `pick` leaves it out, for the `x` series.
fn lookback(range: &RangeQuery, pick: impl Fn(i64, &Point) -> Option<Point>) -> Answer {
    let mut stored: Answer = descriptions().iter().filter_map(stored).collect();
    stored.sort_by(|a, b| a.0.cmp(&b.0));
    stored
        .into_iter()
        .map(|(pod, samples)| {
            let steps = (range.start_ms..=range.end_ms).step_by(range.step_ms as usize);
            let picked = steps
                .filter_map(|t| {
                    let (at, p) = samples.iter().rfind(|(at, _)| *at <= t)?;
                    if *at <= t - range.lookback_ms || is_stale(p) {
                        return None;
                    }
                    Some((t, pick(*at, p)?))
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

fn assert_answers(query: &str, pick: impl Fn(i64, &Point) -> Option<Point> + Copy) {
    assert_answers_over(&ranges(), query, pick);
}

fn assert_answers_over(
    ranges: &[RangeQuery],
    query: &str,
    pick: impl Fn(i64, &Point) -> Option<Point> + Copy,
) {
    for batch_size in [1, 8192] {
        let engine = engine(batch_size);
        for (layout, source) in layouts() {
            for range in ranges {
                let batches = engine.range_query(&source, query, range).unwrap();
                let got = series::coalesce(series::decode(&batches).unwrap()).unwrap();
                assert_eq!(
                    answer(&got),
                    lookback(range, pick),
                    "{query}, {layout}, batches of {batch_size}, {range:?}"
                );
            }
        }
    }
}

#[test]
fn a_selector_picks_the_latest_sample_of_either_kind() {
    assert_answers("x", |_, p| Some(p.clone()));
    assert_answers("(x)", |_, p| Some(p.clone()));
}

#[test]
fn the_timestamp_of_a_histogram_is_a_float() {
    assert_answers("timestamp(x)", |at, _| {
        Some(Point::Float((at as f64 / 1000.0).to_bits()))
    });
}

/// The fixture must exercise what the reference is there for.
#[test]
fn the_reference_answers_with_both_kinds() {
    let answer = lookback(&ranges()[0], |_, p| Some(p.clone()));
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
}

/// A store may hold a NaN zero threshold from before it was refused. The
/// query fails; it used to never end.
#[test]
fn arithmetic_on_a_nan_zero_threshold_fails_the_query() {
    let h = |count| FloatHistogram {
        zero_threshold: f64::NAN,
        zero_count: count,
        count,
        ..FloatHistogram::default()
    };
    let series = Series::new(&[("__name__", "x")], vec![], vec![])
        .and_then(|s| s.with_histograms(vec![(0, h(1.0)), (30_000, h(2.0))]))
        .unwrap();
    let source = MemorySeriesSource::try_new(vec![series]).unwrap();
    for query in [
        "x + x",
        "x - x",
        "rate(x[2m])",
        "idelta(x[2m])",
        "sum_over_time(x[2m])",
        "avg_over_time(x[2m])",
        r#"sum(x or label_replace(x, "a", "b", "", ""))"#,
        r#"avg(x or label_replace(x, "a", "b", "", ""))"#,
    ] {
        let refused = engine(8192).instant_query(&source, query, 30_000);
        let error = refused.expect_err(query).to_string();
        assert!(
            error.contains("zero threshold must not be NaN"),
            "{query}: {error}"
        );
    }
    // One histogram needs no common threshold.
    let alone = engine(8192).instant_query(&source, "sum(x)", 30_000);
    assert!(alone.is_ok());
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

    let query = format!("x[{SAMPLES}ms]");
    let result = engine(8192).instant_query(&source, &query, SAMPLES - 1);
    let InstantResult::Matrix(batches) = result.unwrap() else {
        panic!("a matrix");
    };
    let [got] = &series::decode(&batches).unwrap()[..] else {
        panic!("one series");
    };
    let want: Vec<_> = (0..SAMPLES)
        .map(|t| match t % 3 {
            0 => (t, Point::Float((t as f64).to_bits())),
            _ => (t, Point::Histogram(histogram(t))),
        })
        .collect();
    assert!(points(got) == want, "wrong samples in the matrix");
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

/// Two classic histograms, native ones, and one that is both for a while.
fn buckets_source() -> MemorySeriesSource {
    let native = "{{schema:0 sum:9 count:6 buckets:[2 2 2]}}";
    let mut lines = vec![
        format!(r#"h{{pod="native"}} {native}x9"#),
        // Both kinds from the fourth sample to the sixth.
        format!(r#"h{{pod="both"}} _x2 {native}x2 stale"#),
        // No bucket: upstream ignores them, with a warning.
        r#"h{pod="classic"} 1x9"#.to_string(),
        r#"h{pod="classic", le="big"} 1x9"#.to_string(),
        r#"h{pod="classic", le="NaN"} 1x9"#.to_string(),
    ];
    for (pod, k) in [("both", 1), ("classic", 1), ("other", 3)] {
        for (le, count) in [("0x1p0", 1), ("2", 4), ("4", 6), ("+Inf", 8)] {
            let n = count * k;
            lines.push(format!(r#"h{{pod="{pod}", le="{le}"}} {n}+{n}x9"#));
        }
    }
    let lines: Vec<_> = lines
        .iter()
        .map(|l| promql_parser::parse_series_desc(l).unwrap())
        .collect();
    MemorySeriesSource::from_descriptions(&lines, INTERVAL_MS as f64 / 1000.0)
}

/// The buckets of a histogram meet across batches and partitions, and with
/// them the native histogram of the same labels.
#[test]
fn bucket_functions_answer_alike_for_every_layout() {
    let n = |n| NonZeroUsize::new(n).unwrap();
    let blocks = NonZeroU64::new(100_000).unwrap();
    let chunked = || buckets_source().chunked(70_000).rows_per_batch(n(1));
    let sources = [
        buckets_source(),
        chunked(),
        chunked().blocks(blocks).partitions(n(3)),
        chunked().partitions(n(3)),
    ];
    let range = RangeQuery {
        lookback_ms: INTERVAL_MS,
        ..RangeQuery::new(0, 270_000, INTERVAL_MS)
    };
    let steps = |of: std::ops::Range<i64>| of.map(|i| i * INTERVAL_MS).collect::<Vec<_>>();
    // Per pod, the steps with an answer, and the answer, the same at each.
    let both: Vec<i64> = [steps(0..2), steps(5..10)].concat();
    let cases = [
        // Rank 4 of 8 is the end of the second bucket; rank 3 of 6 is half of
        // (1, 2], on a logarithmic scale.
        ("histogram_quantile(0.5, h)", 2.0, 2f64.sqrt()),
        ("histogram_fraction(0, 2, h)", 0.5, 4.0 / 6.0),
        // Reads the bucket whose bound is spelled in hexadecimal.
        ("histogram_fraction(0, 1, h)", 0.125, 2.0 / 6.0),
    ];
    for (query, classic, native) in cases {
        let want = [
            ("both", both.clone(), classic),
            ("classic", steps(0..10), classic),
            ("native", steps(0..10), native),
            ("other", steps(0..10), classic),
        ];
        for (i, source) in sources.iter().enumerate() {
            for batch_size in [1, 8192] {
                let batches = engine(batch_size).range_query(source, query, &range);
                let mut got = series::coalesce(series::decode(&batches.unwrap()).unwrap()).unwrap();
                got.sort_by(|a, b| a.label("pod").cmp(b.label("pod")));
                assert_eq!(got.len(), want.len(), "{query}, source {i}");
                for (got, (pod, at, value)) in got.iter().zip(&want) {
                    let context = format!("{query}, source {i}, {pod}, batches of {batch_size}");
                    assert_eq!(
                        got.labels().collect::<Vec<_>>(),
                        [("pod", *pod)],
                        "{context}"
                    );
                    assert_eq!(got.timestamps(), at, "{context}");
                    for v in got.values() {
                        assert!((v - value).abs() < 1e-12, "{context}: {v}, not {value}");
                    }
                }
            }
        }
    }
}

/// `histogram_count` and its like read histograms and nothing else.
#[test]
fn functions_of_a_histogram_skip_floats() {
    for (query, of) in [
        (
            "histogram_count(x)",
            (|h| h.count) as fn(&FloatHistogram) -> f64,
        ),
        ("histogram_sum(x)", |h| h.sum),
        ("histogram_avg(x)", |h| h.sum / h.count),
    ] {
        assert_answers(query, |_, p| match p {
            Point::Histogram(h) => Some(Point::Float(of(h).to_bits())),
            Point::Float(_) => None,
        });
    }
    let range = RangeQuery::new(0, 600_000, 30_000);
    let floats = engine(8192).range_query(&source(), "histogram_count(y)", &range);
    assert!(series::decode(&floats.unwrap()).unwrap().is_empty());
}

/// Upstream would answer for it under its own labels, `le` included.
#[test]
fn a_native_histogram_with_a_bucket_label_is_refused() {
    let line = r#"h{le="1"} {{schema:0 sum:1 count:1 buckets:[1]}}"#;
    let source = MemorySeriesSource::from_descriptions(
        &[promql_parser::parse_series_desc(line).unwrap()],
        1.0,
    );
    let refused = engine(8192).instant_query(&source, "histogram_quantile(0.5, h)", 0);
    assert!(refused.unwrap_err().to_string().contains("`le` label"));
}

fn float(p: &Point, of: impl Fn(f64) -> f64) -> Option<Point> {
    match p {
        Point::Float(bits) => Some(Point::Float(of(f64::from_bits(*bits)).to_bits())),
        Point::Histogram(_) => None,
    }
}

/// Upstream leaves histograms out of what these compute.
#[test]
fn operators_of_floats_skip_histograms() {
    assert_answers("abs(x)", |_, p| float(p, f64::abs));
    assert_answers("clamp_max(x, 3)", |_, p| {
        float(p, |v| if v > 3.0 { 3.0 } else { v })
    });
    assert_answers("x + 1", |_, p| float(p, |v| v + 1.0));
    assert_answers("1 / x", |_, p| float(p, |v| 1.0 / v));
    assert_answers("max by (pod) (x)", |_, p| float(p, |v| v));
    assert_answers("x > 3", |_, p| {
        float(p, |v| v).filter(|p| matches!(p, Point::Float(v) if f64::from_bits(*v) > 3.0))
    });
}

/// These ask only whether there is a sample.
#[test]
fn a_histogram_is_present() {
    let one = Some(Point::Float(1f64.to_bits()));
    for query in ["count by (pod) (x)", "group by (pod) (x)"] {
        assert_answers(query, |_, _| one.clone());
    }
    let range = RangeQuery::new(0, 60_000, 30_000);
    let query = r#"absent(x{pod="histograms"})"#;
    let absent = engine(8192).range_query(&source(), query, &range).unwrap();
    assert!(series::decode(&absent).unwrap().is_empty());
}

#[test]
fn a_histogram_scales_with_its_operator() {
    fn scaled(p: &Point, by: f64) -> Option<Point> {
        Some(match p {
            Point::Float(bits) => Point::Float((f64::from_bits(*bits) * by).to_bits()),
            Point::Histogram(h) => Point::Histogram({
                let mut h = h.clone();
                h.mul(by);
                h
            }),
        })
    }
    for query in ["x * 2", "2 * x", "x / 0.5"] {
        assert_answers(query, |_, p| scaled(p, 2.0));
    }
    assert_answers("-x * 1", |_, p| match p {
        Point::Float(bits) => Some(Point::Float((-f64::from_bits(*bits)).to_bits())),
        p => scaled(p, -1.0),
    });
}

/// These change labels, or nothing.
#[test]
fn a_histogram_passes_through() {
    for query in [
        "+x",
        r#"label_replace(x, "zone", "a", "", "")"#,
        r#"label_join(x, "zone", "-", "pod")"#,
    ] {
        assert_answers(query, |_, p| Some(p.clone()));
    }
}

/// Upstream compacts after `*`, `/` and the aggregations, not after a sign, and
/// the next operator can tell.
#[test]
fn arithmetic_drops_empty_buckets_and_a_sign_keeps_them() {
    let line = "h {{schema:0 sum:1 count:2 buckets:[1 0 1]}}";
    let source = MemorySeriesSource::from_descriptions(
        &[promql_parser::parse_series_desc(line).unwrap()],
        1.0,
    );
    for (query, buckets) in [
        ("h * 1", vec![1.0, 1.0]),
        ("h / 1", vec![1.0, 1.0]),
        ("sum(h)", vec![1.0, 1.0]),
        ("avg(h)", vec![1.0, 1.0]),
        ("-h", vec![-1.0, -0.0, -1.0]),
        ("(h * 0) * Inf", vec![]),
        (
            "(-h) * Inf",
            vec![f64::NEG_INFINITY, f64::NAN, f64::NEG_INFINITY],
        ),
    ] {
        let range = RangeQuery::new(0, 0, 1);
        let batches = engine(8192).range_query(&source, query, &range).unwrap();
        let got = series::decode(&batches).unwrap();
        let (_, h) = &got[0].histograms()[0];
        // The sign and payload of a computed NaN are the processor's.
        let same = |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
        assert!(
            h.positive_buckets.len() == buckets.len()
                && h.positive_buckets.iter().zip(&buckets).all(same),
            "{query}: {:?}",
            h.positive_buckets
        );
    }
}

/// Only a histogram on the left of a float has an answer, whatever the shapes
/// of the operands. `trim_buckets` is checked against upstream's numbers by
/// the conformance corpus.
#[test]
fn a_trim_cuts_the_histogram_on_the_left_of_a_float() {
    fn trimmed(p: &Point, at: f64, upper: bool) -> Option<Point> {
        let nothing = |_| None;
        either(p, nothing, |h| {
            h.trim_buckets(at, upper);
            true
        })
    }
    assert_answers("x </ 1.5", |_, p| trimmed(p, 1.5, true));
    assert_answers("x >/ 1.5", |_, p| trimmed(p, 1.5, false));
    // No histogram of the fixture has a zero bucket, which would become NaN.
    assert_answers("x </ NaN", |_, p| trimmed(p, f64::NAN, true));
    let ranges = ranges();
    let few = &[ranges[0], ranges[3]];
    let two = "(count by (pod) (x) + 1)";
    for matching in ["on (pod)", "on (pod) group_left ()"] {
        let query = |op: &str| format!("x {op} {matching} {two}");
        assert_answers_over(few, &query("</"), |_, p| trimmed(p, 2.0, true));
        assert_answers_over(few, &query(">/"), |_, p| trimmed(p, 2.0, false));
    }
    let swapped = format!("{two} </ on (pod) x");
    for query in ["1.5 </ x", "x </ x", &swapped] {
        assert_answers_over(few, query, |_, _| None);
    }
}

/// `changesMetricSchema` does not name the trims, so they keep `__name__`, and
/// what they do not answer for is no match: two series on the many side are an
/// error only once one of them is a histogram.
#[test]
fn a_trim_keeps_the_name_and_matches_only_what_it_answers() {
    let source = |lines: &[&str]| {
        let lines: Vec<_> = lines
            .iter()
            .map(|l| promql_parser::parse_series_desc(l).unwrap())
            .collect();
        MemorySeriesSource::from_descriptions(&lines, 1.0)
    };
    let range = RangeQuery::new(0, 0, 1);
    let h = "h{} {{schema:0 sum:3 count:2 buckets:[1 1]}}";
    let of_both = source(&[h, "h2{} {{schema:0 sum:3 count:2 buckets:[1 1]}}", "one 1"]);
    for query in ["h </ 1", "h </ one"] {
        let batches = engine(8192).range_query(&of_both, query, &range).unwrap();
        let got = series::decode(&batches).unwrap();
        assert_eq!(got.len(), 1, "{query}");
        assert_eq!(got[0].label("__name__"), "h", "{query}");
        assert_eq!(got[0].histograms()[0].1.count, 1.0, "{query}");
    }
    let many = r#"{__name__=~"h.*"} </ on () one"#;
    let err = engine(8192).range_query(&of_both, many, &range);
    assert!(err.unwrap_err().to_string().contains("multiple matches"));

    let floats = source(&["h 3", "h2 3", "one 1"]);
    for query in [many, "h </ 1", "h </ one"] {
        let batches = engine(8192).range_query(&floats, query, &range).unwrap();
        assert!(series::decode(&batches).unwrap().is_empty(), "{query}");
    }
}

/// `Some` of what `of` makes of a float or of a histogram.
fn either(
    p: &Point,
    of_float: impl Fn(f64) -> Option<f64>,
    of_histogram: impl Fn(&mut FloatHistogram) -> bool,
) -> Option<Point> {
    match p {
        Point::Float(bits) => of_float(f64::from_bits(*bits)).map(|v| Point::Float(v.to_bits())),
        Point::Histogram(h) => {
            let mut h = h.clone();
            of_histogram(&mut h).then_some(Point::Histogram(h))
        }
    }
}

/// The answers of upstream's `vectorElemBinop`, for pairs of every kind.
#[test]
fn vectors_combine_by_the_kinds_of_a_pair() {
    // A lookback of each length, on the grid of the samples and off it.
    let ranges = ranges();
    let few = &[ranges[0], ranges[3]];
    let two = "(count by (pod) (x) + 1)";
    let doubled = |h: &mut FloatHistogram| {
        h.mul(2.0).compact(0);
        true
    };
    let halved = |h: &mut FloatHistogram| {
        h.div(2.0).compact(0);
        true
    };
    let nothing = |_: &mut FloatHistogram| false;
    let itself = |_: &mut FloatHistogram| true;
    // Two histograms.
    assert_answers_over(few, "x + x", |_, p| {
        either(
            p,
            |v| Some(v + v),
            |h| {
                let other = h.clone();
                h.add(&other).unwrap();
                h.compact(0);
                true
            },
        )
    });
    assert_answers_over(few, "x - x", |_, p| {
        either(
            p,
            |v| Some(v - v),
            |h| {
                let other = h.clone();
                h.sub(&other).unwrap();
                h.counter_reset_hint = CounterResetHint::GaugeType;
                h.compact(0);
                true
            },
        )
    });
    assert_answers_over(few, "x * x", |_, p| either(p, |v| Some(v * v), nothing));
    assert_answers_over(few, "x < bool x", |_, p| either(p, |_| Some(0.0), nothing));
    assert_answers_over(few, "x == x", |_, p| {
        either(p, |v| (!v.is_nan()).then_some(v), itself)
    });
    assert_answers_over(few, "x != x", |_, p| {
        either(p, |v| v.is_nan().then_some(v), nothing)
    });
    assert_answers_over(few, "x == bool x", |_, p| match p {
        Point::Float(bits) if f64::from_bits(*bits).is_nan() => Some(Point::Float(0f64.to_bits())),
        _ => Some(Point::Float(1f64.to_bits())),
    });
    // A histogram and a float, on either side, one to one and fanned out.
    for matching in ["on (pod)", "on (pod) group_left ()"] {
        assert_answers_over(few, &format!("x * {matching} {two}"), |_, p| {
            either(p, |v| Some(v * 2.0), doubled)
        });
        assert_answers_over(few, &format!("x / {matching} {two}"), |_, p| {
            either(p, |v| Some(v / 2.0), halved)
        });
        assert_answers_over(few, &format!("x + {matching} {two}"), |_, p| {
            either(p, |v| Some(v + 2.0), nothing)
        });
    }
    assert_answers_over(few, &format!("{two} * on (pod) x"), |_, p| {
        either(p, |v| Some(v * 2.0), doubled)
    });
    assert_answers_over(few, &format!("{two} / on (pod) x"), |_, p| {
        either(p, |v| Some(2.0 / v), nothing)
    });
    // No label to match on, so no group key.
    assert_answers_over(few, "x * on () group_left () (count(x) * 0 + 2)", |_, p| {
        either(p, |v| Some(v * 2.0), doubled)
    });
}

/// These look for a sample of any kind, and hand back what they were given.
#[test]
fn set_operators_take_a_histogram_for_a_sample() {
    let ranges = ranges();
    let few = &[ranges[0], ranges[3]];
    let float = |p: &Point| matches!(p, Point::Float(_));
    assert_answers_over(few, "x and x", |_, p| Some(p.clone()));
    assert_answers_over(few, "abs(x) and x", |_, p| Some(p.clone()).filter(float));
    assert_answers_over(few, "x and on (pod) histogram_count(x)", |_, p| {
        Some(p.clone()).filter(|p| !float(p))
    });
    assert_answers_over(few, "x unless on (pod) histogram_count(x)", |_, p| {
        Some(p.clone()).filter(float)
    });
    assert_answers_over(
        few,
        "histogram_count(x) or on (pod) x * 1",
        |_, p| match p {
            Point::Histogram(h) => Some(Point::Float(h.count.to_bits())),
            p => Some(p.clone()),
        },
    );
    assert_answers_over(few, "x or on (pod) histogram_count(x)", |_, p| {
        Some(p.clone())
    });
}

/// A pair without an answer is no match for upstream, so a fill still stands
/// in. Checked against Prometheus 3.14.
#[test]
fn a_pair_without_an_answer_leaves_room_for_the_fill() {
    let options = EngineOptions::new().with_parser_options(promql_parser::ParserOptions::all());
    let engine = Engine::blocking_with_options(options).unwrap();
    let range = RangeQuery::new(0, 600_000, 30_000);
    let query = "x + on (pod) fill_left (5) count by (pod) (x)";
    let batches = engine.range_query(&source(), query, &range).unwrap();
    let got = series::coalesce(series::decode(&batches).unwrap()).unwrap();
    let want = lookback(&range, |_, p| match p {
        Point::Float(_) => float(p, |v| v + 1.0),
        Point::Histogram(_) => Some(Point::Float(6f64.to_bits())),
    });
    assert_eq!(answer(&got), want);
}

/// `fill_left` stands in for the left operand under `group_right` too, where
/// it is the "one" side. Checked against Prometheus at ccdfcea8.
#[test]
fn a_fill_stands_in_for_the_operand_it_names_under_group_right() {
    let one = r#"one{pod="a"} {{schema:0 count:1 sum:1 buckets:[1]}}"#;
    let many = r#"many{pod="b", x="1"} {{schema:0 count:1 sum:1 buckets:[1]}}"#;
    let source = MemorySeriesSource::from_descriptions(
        &[one, many].map(|l| promql_parser::parse_series_desc(l).unwrap()),
        30.0,
    );
    let options = EngineOptions::new().with_parser_options(promql_parser::ParserOptions::all());
    let engine = Engine::blocking_with_options(options).unwrap();
    let query = "one * on (pod) group_right fill_left (3) fill_right (5) many";
    let batches = engine
        .range_query(&source, query, &RangeQuery::new(0, 0, 30_000))
        .unwrap();
    let got: Vec<_> = answer(&series::decode(&batches).unwrap())
        .into_iter()
        .map(|(pod, points)| match &points[..] {
            [(0, Point::Histogram(h))] => (pod, h.count),
            other => panic!("{pod}: {other:?}"),
        })
        .collect();
    assert_eq!(got, [("a".to_owned(), 5.0), ("b".to_owned(), 3.0)]);
}

/// Two series that `label_replace` or `label_join` gives one label set, a
/// sample of a kind each, in every layout.
fn relabelled(series: [&str; 2], query: &str) -> Vec<Result<Vec<Series>, String>> {
    let n = |n| NonZeroUsize::new(n).unwrap();
    let source = || {
        MemorySeriesSource::from_descriptions(
            &series.map(|l| promql_parser::parse_series_desc(l).unwrap()),
            30.0,
        )
    };
    let blocks = NonZeroU64::new(45_000).unwrap();
    let options = |delayed| EngineOptions::new().with_delayed_name_removal(delayed);
    let mut out = Vec::new();
    for source in [
        source(),
        source().chunked(0).rows_per_batch(n(1)),
        source().chunked(0).blocks(blocks).partitions(n(3)),
    ] {
        for delayed in [false, true] {
            for batch_size in [1, 8192] {
                let execution = ExecutionOptions::new().with_batch_size(n(batch_size));
                let engine = Engine::blocking_with_options(
                    options(delayed).with_execution_options(execution),
                )
                .unwrap();
                let batches = engine
                    .range_query(&source, query, &RangeQuery::new(0, 60_000, 30_000))
                    .map_err(|e| e.to_string());
                out.push(batches.map(|b| series::coalesce(series::decode(&b).unwrap()).unwrap()));
            }
        }
    }
    out
}

/// Upstream's `mergeSeriesWithSameLabelset` errors in the call, so it does not
/// matter which of the two kinds the operator above would have dropped.
/// Checked against Prometheus at ccdfcea8.
#[test]
fn a_float_and_a_histogram_under_one_label_set_are_an_error() {
    let h = "{{schema:0 count:1 sum:1 buckets:[1]}}";
    let series = [r#"m{x="f"} _ _ 1"#, &format!(r#"m{{x="h"}} {h}x2"#)];
    for relabel in [
        r#"label_replace(m, "x", "a", "x", ".*")"#,
        r#"label_join(m, "x", "-")"#,
    ] {
        for above in [
            "",
            "abs",
            "-",
            "histogram_count",
            "histogram_quantile",
            "sum",
            "count",
            "max",
            "timestamp",
            "absent",
        ] {
            let query = match above {
                "histogram_quantile" => format!("{above}(0.5, {relabel})"),
                _ => format!("{above}({relabel})"),
            };
            for result in relabelled(series, &query) {
                assert_eq!(
                    result.expect_err(&query),
                    "vector cannot contain metrics with the same labelset",
                    "{query}"
                );
            }
        }
    }
}

/// At different timestamps the two are one series.
#[test]
fn a_float_and_a_histogram_apart_in_time_merge_under_one_label_set() {
    let series = [
        r#"m{x="f"} 1 stale 4"#,
        r#"m{x="h"} _ {{schema:0 count:3 sum:2 buckets:[3]}} stale"#,
    ];
    let relabel = r#"label_replace(m, "x", "a", "x", ".*")"#;
    for (query, want) in [
        (format!("abs({relabel})"), vec![(0, 1.0), (60_000, 4.0)]),
        (format!("histogram_count({relabel})"), vec![(30_000, 3.0)]),
        (
            format!("count({relabel})"),
            vec![(0, 1.0), (30_000, 1.0), (60_000, 1.0)],
        ),
    ] {
        for result in relabelled(series, &query) {
            let result = result.unwrap();
            let [one] = &result[..] else {
                panic!("{query}: {result:?}")
            };
            let got: Vec<_> = one
                .timestamps()
                .iter()
                .copied()
                .zip(one.values().iter().copied())
                .collect();
            assert_eq!(got, want, "{query}");
        }
    }
    for result in relabelled(series, relabel) {
        let result = result.unwrap();
        assert_eq!(result.len(), 1, "{result:?}");
        assert_eq!(result[0].timestamps(), [0, 60_000]);
        assert_eq!(result[0].values(), [1.0, 4.0]);
        let [(30_000, h)] = result[0].histograms() else {
            panic!("{result:?}")
        };
        assert_eq!((h.count, h.sum), (3.0, 2.0));
    }
}

/// The mark of a name to drop stays with series that only have histograms.
#[test]
fn a_marked_histogram_loses_its_name() {
    let h = "{{schema:0 count:1 sum:1 buckets:[1]}}";
    let series = [1, 2]
        .map(|a| promql_parser::parse_series_desc(&format!(r#"x{{a="{a}"}} {h}+{h}x4"#)).unwrap());
    let source = MemorySeriesSource::from_descriptions(&series, 30.0);
    let engine =
        Engine::blocking_with_options(EngineOptions::new().with_delayed_name_removal(true))
            .unwrap();
    let query = |query: &str| {
        let batches = engine
            .range_query(&source, query, &RangeQuery::new(60_000, 60_000, 30_000))
            .map_err(|e| e.to_string())?;
        let mut labels: Vec<String> = series::decode(&batches)
            .unwrap()
            .iter()
            .map(|s| s.labels().map(|(n, v)| format!("{n}={v} ")).collect())
            .collect();
        labels.sort();
        Ok::<_, String>(labels)
    };
    let either = r#"x{a="1"} or rate(x{a="2"}[1m])"#;
    assert_eq!(
        query(&format!("sum by (__name__) ({either})")).unwrap(),
        [""]
    );
    assert_eq!(
        query(&format!(r#"label_replace({either}, "a", "9", "a", "1")"#)).unwrap(),
        ["__name__=x a=9 ", "a=2 "]
    );
    // The names are still there for the call to compare.
    assert_eq!(
        query(&format!(r#"label_replace({either}, "a", "9", "a", ".*")"#)).unwrap_err(),
        "vector cannot contain metrics with the same labelset"
    );
}

/// Of the samples a group has at a step: the sum, or nothing if they are of
/// both kinds or have both exponential and custom buckets.
fn total(points: &[Point], averages: bool) -> Option<Point> {
    let n = if averages { points.len() as f64 } else { 1.0 };
    let (mut floats, mut histograms) = (Vec::new(), Vec::new());
    for p in points {
        match p {
            Point::Float(bits) => floats.push(f64::from_bits(*bits)),
            Point::Histogram(h) => histograms.push(h),
        }
    }
    match (&floats[..], &histograms[..]) {
        (floats, []) => Some(Point::Float((floats.iter().sum::<f64>() / n).to_bits())),
        ([], [first, rest @ ..]) => {
            let mut sum = FloatHistogram::clone(first);
            for h in rest {
                sum.add(h).ok()?;
            }
            sum.div(n);
            sum.compact(0);
            Some(Point::Histogram(sum))
        }
        _ => None,
    }
}

/// The samples of the fixture are small integers, so the order of additions
/// does not show.
#[test]
fn histograms_add_up_apart_from_floats() {
    let (mut floats, mut histograms) = (0, 0);
    for pods in [
        "counter|histograms",
        "floats|mixed",
        "histograms|mixed",
        ".*",
    ] {
        let wanted = |pod: &str| pods == ".*" || pods.split('|').any(|p| p == pod);
        for (op, averages) in [("sum", false), ("avg", true)] {
            let query = format!(r#"{op}(x{{pod=~"{pods}"}})"#);
            for range in ranges() {
                let mut steps: std::collections::BTreeMap<i64, Vec<Point>> = Default::default();
                for (pod, points) in lookback(&range, |_, p| Some(p.clone())) {
                    for (t, p) in points.into_iter().filter(|_| wanted(&pod)) {
                        steps.entry(t).or_default().push(p);
                    }
                }
                let want: Vec<(i64, Point)> = steps
                    .iter()
                    .filter_map(|(t, points)| Some((*t, total(points, averages)?)))
                    .collect();
                for (_, p) in &want {
                    match p {
                        Point::Float(_) => floats += 1,
                        Point::Histogram(_) => histograms += 1,
                    }
                }
                let want: Answer = match want.is_empty() {
                    true => vec![],
                    false => vec![(String::new(), want)],
                };
                for batch_size in [1, 8192] {
                    for (layout, source) in layouts() {
                        assert_eq!(
                            answers(&engine(batch_size), &source, &query, &range),
                            want,
                            "{query}, {layout}, batches of {batch_size}, {range:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(floats > 50 && histograms > 50, "{floats} {histograms}");
}

/// The samples in `(t - range, t]` that are not stale, at every step.
fn windows(range: &RangeQuery, window_ms: i64, of: impl Fn(&[Point]) -> Option<Point>) -> Answer {
    let mut stored: Answer = descriptions().iter().filter_map(stored).collect();
    stored.sort_by(|a, b| a.0.cmp(&b.0));
    let steps = || (range.start_ms..=range.end_ms).step_by(range.step_ms as usize);
    stored
        .into_iter()
        .map(|(pod, samples)| {
            let answers = steps()
                .filter_map(|t| {
                    let window: Vec<Point> = samples
                        .iter()
                        .filter(|(at, p)| *at > t - window_ms && *at <= t && !is_stale(p))
                        .map(|(_, p)| p.clone())
                        .collect();
                    (!window.is_empty()).then(|| Some((t, of(&window)?)))?
                })
                .collect();
            (pod, answers)
        })
        .filter(|(_, answers): &(String, Vec<_>)| !answers.is_empty())
        .collect()
}

fn answers(engine: &Engine, source: &MemorySeriesSource, q: &str, range: &RangeQuery) -> Answer {
    let batches = engine.range_query(source, q, range).unwrap();
    answer(&series::coalesce(series::decode(&batches).unwrap()).unwrap())
}

/// Functions whose answer follows from the samples of the window without
/// histogram arithmetic.
#[test]
fn range_functions_see_both_kinds() {
    fn number(v: f64) -> Option<Point> {
        Some(Point::Float(v.to_bits()))
    }
    fn pairs(w: &[Point], of: impl Fn(&Point, &Point) -> bool) -> Option<Point> {
        number(w.windows(2).filter(|p| of(&p[0], &p[1])).count() as f64)
    }
    fn floats(w: &[Point]) -> Vec<f64> {
        w.iter()
            .filter_map(|p| match p {
                Point::Float(bits) => Some(f64::from_bits(*bits)),
                Point::Histogram(_) => None,
            })
            .collect()
    }
    type Of = fn(&[Point]) -> Option<Point>;
    let cases: [(&str, Of); 8] = [
        ("count_over_time(", |w| number(w.len() as f64)),
        ("present_over_time(", |_| number(1.0)),
        ("first_over_time(", |w| w.first().cloned()),
        ("last_over_time(", |w| w.last().cloned()),
        ("changes(", |w| {
            pairs(w, |prev, curr| match (prev, curr) {
                (Point::Histogram(p), Point::Histogram(c)) => !c.equals(p),
                (p, c) => p != c,
            })
        }),
        ("resets(", |w| {
            pairs(w, |prev, curr| match (prev, curr) {
                (Point::Histogram(p), Point::Histogram(c)) => c.detect_reset(p),
                (Point::Float(p), Point::Float(c)) => f64::from_bits(*c) < f64::from_bits(*p),
                _ => true,
            })
        }),
        ("max_over_time(", |w| {
            floats(w).into_iter().reduce(f64::max).and_then(number)
        }),
        ("quantile_over_time(0.75, ", |w| {
            let mut vs = floats(w);
            // NaN is the smallest there is.
            vs.sort_by(|a, b| b.is_nan().cmp(&a.is_nan()).then(a.total_cmp(b)));
            let rank = 0.75 * vs.len().checked_sub(1)? as f64;
            let (lower, upper) = (vs[rank.floor() as usize], vs[rank.ceil() as usize]);
            let weight = rank.fract();
            number(if lower == upper {
                lower
            } else {
                lower * (1.0 - weight) + upper * weight
            })
        }),
    ];
    for (func, of) in cases {
        for window_ms in [20_000, 60_000, 150_000] {
            let query = format!("{func}x[{window_ms}ms])");
            for batch_size in [1, 8192] {
                let engine = engine(batch_size);
                for (layout, source) in layouts() {
                    for range in ranges() {
                        assert_eq!(
                            answers(&engine, &source, &query, &range),
                            windows(&range, window_ms, of),
                            "{query}, {layout}, batches of {batch_size}, {range:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Floats and histograms do not add up: a window with both has no answer.
#[test]
fn a_mixed_window_has_no_sum_and_no_rate() {
    let mixed = |w: &[Point]| {
        let histograms = w.iter().filter(|p| matches!(p, Point::Histogram(_)));
        let n = histograms.count();
        (n > 0 && n < w.len()).then(|| w[0].clone())
    };
    let range = RangeQuery::new(0, 600_000, 10_000);
    let mixed: Vec<(String, i64)> = windows(&range, 120_000, mixed)
        .into_iter()
        .flat_map(|(pod, points)| points.into_iter().map(move |(t, _)| (pod.clone(), t)))
        .collect();
    assert!(!mixed.is_empty());
    for func in [
        "sum_over_time",
        "avg_over_time",
        "rate",
        "increase",
        "delta",
    ] {
        let query = format!("{func}(x[2m])");
        for (pod, points) in answers(&engine(8192), &source(), &query, &range) {
            for (t, _) in points {
                assert!(!mixed.contains(&(pod.clone(), t)), "{query}, {pod} at {t}");
            }
        }
    }
}

/// A step answers what an instant query at its time does, however the samples
/// come in: nothing of the steps before is left in it.
#[test]
fn a_range_function_folds_every_window_afresh() {
    let whole = source();
    let one = engine(8192);
    let mut histograms = 0;
    for query in [
        "rate(x[2m])",
        "increase(x[70s])",
        "delta(x[2m] offset 10s)",
        "irate(x[2m])",
        "idelta(x[1m])",
        "sum_over_time(x[2m])",
        "avg_over_time(x[2m])",
        "deriv(x[2m])",
        "predict_linear(x[2m], 60)",
        "rate(x[2m] @ 100)",
        "last_over_time(x[1m] @ 100)",
        "first_over_time(x[2m] offset 10s)",
        "first_over_time(x[2m] @ 100)",
        "quantile_over_time(0.3, x[2m])",
        "quantile_over_time(0.3, x[2m] @ 100)",
        "predict_linear(x[2m] @ 100, 60)",
        "x smoothed",
        "x @ 100 smoothed",
        "rate(x[2m] anchored)",
        "increase(x[70s] smoothed)",
        "delta(x[2m] offset 10s smoothed)",
        "increase(x[2m] @ 200 anchored)",
    ] {
        for (start, end, step) in [(0, 600_000, 30_000), (0, 600_000, 7_000)] {
            let range = RangeQuery::new(start, end, step);
            let mut want: std::collections::BTreeMap<String, Vec<(i64, Point)>> =
                Default::default();
            for t in (start..=end).step_by(step as usize) {
                for (pod, points) in answers(&one, &whole, query, &RangeQuery::new(t, t, 1)) {
                    want.entry(pod).or_default().extend(points);
                }
            }
            let want: Answer = want.into_iter().collect();
            histograms += want
                .iter()
                .flat_map(|(_, points)| points)
                .filter(|(_, p)| matches!(p, Point::Histogram(_)))
                .count();
            for batch_size in [1, 8192] {
                let engine = engine(batch_size);
                for (layout, source) in layouts() {
                    assert_eq!(
                        answers(&engine, &source, query, &range),
                        want,
                        "{query}, {layout}, batches of {batch_size}, step {step}"
                    );
                }
            }
        }
    }
    assert!(histograms > 100);
}

/// Client libraries write a histogram without observations as one empty
/// span, and a TSDB stores it so. The first samples after it, or a sum with
/// another series, must not fail on it.
#[test]
fn an_empty_first_span_is_a_histogram_without_buckets() {
    let histogram = |length: u32| FloatHistogram {
        count: f64::from(length),
        sum: f64::from(length),
        positive_spans: vec![Span { offset: 0, length }],
        positive_buckets: vec![1.0; length as usize],
        ..FloatHistogram::default()
    };
    let series = |pod: &str, lengths: [u32; 2]| {
        let samples = lengths.iter().zip([0, 60_000]);
        Series::new(&[("__name__", "g"), ("pod", pod)], vec![], vec![])
            .unwrap()
            .with_histograms(samples.map(|(n, t)| (t, histogram(*n))).collect())
            .unwrap()
    };
    let source =
        MemorySeriesSource::try_new(vec![series("a", [0, 1]), series("b", [1, 1])]).unwrap();
    let engine = engine(8192);
    for (query, at, count) in [
        ("histogram_count(sum(g))", 0, 1.0),
        ("histogram_count(avg(g))", 0, 0.5),
        (r#"histogram_count(g{pod="a"} + on() g{pod="b"})"#, 0, 1.0),
        (r#"histogram_count(g{pod="b"} + on() g{pod="a"})"#, 0, 1.0),
        (r#"histogram_count(g{pod="a"} - on() g{pod="b"})"#, 0, -1.0),
        (
            r#"histogram_count(sum_over_time(g{pod="a"}[2m]))"#,
            60_000,
            1.0,
        ),
        (r#"histogram_count(delta(g{pod="a"}[61s]))"#, 60_000, 1.0),
    ] {
        let got = answers(&engine, &source, query, &RangeQuery::new(at, at, 1));
        let [(_, points)] = got.as_slice() else {
            panic!("{query}: {got:?}");
        };
        let [(_, Point::Float(bits))] = points.as_slice() else {
            panic!("{query}: {points:?}");
        };
        let got = f64::from_bits(*bits);
        assert!((got - count).abs() < 0.02, "{query}: {got}, not {count}");
    }
}

/// The samples of a bare range selector are those of its window, under their
/// own timestamps, whatever their kind.
#[test]
fn a_range_selector_is_the_samples_of_its_window_of_either_kind() {
    let mut kinds = (0, 0);
    for (at, window_ms, offset_ms) in [
        (0, 60_000, 0),
        (120_000, 120_000, 0),
        (200_000, 150_000, 0),
        (300_000, 95_000, 30_000),
        (600_000, 700_000, 0),
        (5_000_000, 60_000, 0),
    ] {
        let end = at - offset_ms;
        let mut want: Answer = descriptions().iter().filter_map(stored).collect();
        for (_, points) in &mut want {
            points.retain(|(t, p)| end - window_ms < *t && *t <= end && !is_stale(p));
            let histogram = |(_, p): &&(i64, Point)| matches!(p, Point::Histogram(_));
            let histograms = points.iter().filter(histogram).count();
            kinds.0 += points.len() - histograms;
            kinds.1 += histograms;
        }
        want.retain(|(_, points)| !points.is_empty());
        want.sort_by(|a, b| a.0.cmp(&b.0));
        let query = format!("x[{window_ms}ms] offset {offset_ms}ms");
        for batch_size in [1, 8192] {
            let engine = engine(batch_size);
            for (layout, source) in layouts() {
                let result = engine.instant_query(&source, &query, at).unwrap();
                let InstantResult::Matrix(batches) = result else {
                    panic!("a matrix");
                };
                let got = series::coalesce(series::decode(&batches).unwrap()).unwrap();
                assert_eq!(answer(&got), want, "{query} at {at}, {layout}");
            }
        }
    }
    assert!(kinds.0 > 20 && kinds.1 > 20, "{kinds:?}");
}

/// A stale marker among histograms is in none of them, and a series of
/// nothing else is not in the matrix.
#[test]
fn a_stale_histogram_is_not_a_sample_of_a_range_selector() {
    let histogram = |sum: f64| FloatHistogram {
        sum,
        ..FloatHistogram::default()
    };
    let stale = f64::from_bits(0x7ff0_0000_0000_0002);
    let series = |pod: &str, sums: &[f64]| {
        let samples = (0..)
            .step_by(10)
            .zip(sums.iter().map(|sum| histogram(*sum)));
        Series::new(&[("__name__", "x"), ("pod", pod)], vec![], vec![])
            .and_then(|s| s.with_histograms(samples.collect()))
            .unwrap()
    };
    let source = MemorySeriesSource::try_new(vec![
        series("a", &[1.0, f64::NAN, stale, 2.0]),
        series("b", &[stale, stale]),
    ])
    .unwrap();
    let result = engine(8192).instant_query(&source, "x[1m]", 40).unwrap();
    let InstantResult::Matrix(batches) = result else {
        panic!("a matrix");
    };
    let got = answer(&series::decode(&batches).unwrap());
    let [(pod, points)] = got.as_slice() else {
        panic!("one series: {got:?}");
    };
    let times: Vec<i64> = points.iter().map(|(t, _)| *t).collect();
    assert_eq!((pod.as_str(), times), ("a", vec![0, 10, 30]));
}

/// Over histograms that all have one bucket, the modifiers answer with a
/// histogram whose count, sum and bucket are what they answer over floats of
/// the same values: resets show in all of them alike, and a hint at one, which
/// a sample keeps when it is interpolated, does not count it twice.
#[test]
fn anchored_and_smoothed_rates_of_histograms_are_those_of_their_counts() {
    // Every kind of reset position: at a window's edge, in a row, at the end.
    let values = [
        5.0, 10.0, 3.0, 4.0, 9.0, 2.0, 1.0, 1.0, 6.0, 7.0, 0.5, 8.0, 12.0, 20.0, 1.0,
    ];
    // Uneven, with a gap longer than the lookback below.
    let times = [
        0, 30, 60, 90, 125, 150, 180, 200, 240, 270, 300, 600, 630, 655, 700,
    ]
    .map(|s| s * 1000);
    let histogram = |v: f64, counter_reset_hint| FloatHistogram {
        counter_reset_hint,
        count: v,
        sum: v,
        positive_spans: vec![Span {
            offset: 0,
            length: 1,
        }],
        positive_buckets: vec![v],
        ..FloatHistogram::default()
    };
    let floats = Series::new(&[("__name__", "f")], times.to_vec(), values.to_vec()).unwrap();
    let hint = |i: usize| match i {
        0 => CounterResetHint::UnknownCounterReset,
        i if values[i] < values[i - 1] => CounterResetHint::CounterReset,
        _ => CounterResetHint::NotCounterReset,
    };
    let histograms = |name: &str, hint: &dyn Fn(usize) -> CounterResetHint| {
        let samples = (0..values.len()).map(|i| (times[i], histogram(values[i], hint(i))));
        Series::new(&[("__name__", name)], vec![], vec![])
            .and_then(|s| s.with_histograms(samples.collect()))
            .unwrap()
    };
    let source = MemorySeriesSource::try_new(vec![
        floats,
        histograms("h", &|_| CounterResetHint::UnknownCounterReset),
        histograms("hinted", &hint),
    ])
    .unwrap();
    let engine = engine(8192);
    let mut compared = 0;
    for call in [
        "rate(m[1m] anchored)",
        "increase(m[2m] anchored)",
        "delta(m[2m] anchored)",
        "rate(m[1m] smoothed)",
        "increase(m[10s] smoothed)",
        "increase(m[2m] smoothed)",
        "delta(m[2m] smoothed)",
        "increase(m[2m] offset -20s smoothed)",
    ] {
        let range = RangeQuery {
            lookback_ms: 100_000,
            ..RangeQuery::new(0, 800_000, 5_000)
        };
        let of = |metric: &str| {
            let query = call.replace("m[", &format!("{metric}["));
            match answers(&engine, &source, &query, &range).as_slice() {
                [(_, points)] => points.clone(),
                other => panic!("{query}: {other:?}"),
            }
        };
        for metric in ["h", "hinted"] {
            let (floats, histograms) = (of("f"), of(metric));
            assert_eq!(floats.len(), histograms.len(), "{call}");
            for ((t, float), (u, histogram)) in floats.iter().zip(&histograms) {
                let (Point::Float(want), Point::Histogram(got)) = (float, histogram) else {
                    panic!("{call} at {t}: {float:?}, {histogram:?}");
                };
                let want = f64::from_bits(*want);
                let bucket: f64 = got.positive_buckets.iter().sum();
                for got in [got.count, got.sum, bucket] {
                    assert!((got - want).abs() < 1e-9, "{call} at {t}: {got}, {want}");
                }
                assert_eq!(t, u, "{call}");
                assert_eq!(got.counter_reset_hint, CounterResetHint::GaugeType);
                compared += 1;
            }
        }
    }
    assert!(compared > 1000, "{compared}");
}

/// `smoothed` on an instant selector: the sample at the step, one between two,
/// the last carried forward without its hint, and none before the first.
#[test]
fn a_smoothed_selector_interpolates_between_histograms() {
    let histogram = |count: f64, counter_reset_hint| FloatHistogram {
        count,
        counter_reset_hint,
        ..FloatHistogram::default()
    };
    use CounterResetHint::{CounterReset, GaugeType, NotCounterReset, UnknownCounterReset};
    let series = |pod: &str, floats: &[i64], samples: Vec<(i64, FloatHistogram)>| {
        let values = vec![1.0; floats.len()];
        Series::new(&[("__name__", "x"), ("pod", pod)], floats.to_vec(), values)
            .and_then(|s| s.with_histograms(samples))
            .unwrap()
    };
    let counter = vec![
        (10, histogram(4.0, UnknownCounterReset)),
        (20, histogram(8.0, NotCounterReset)),
        (30, histogram(2.0, CounterReset)),
    ];
    let gauge = vec![
        (10, histogram(4.0, GaugeType)),
        (20, histogram(2.0, GaugeType)),
    ];
    let custom = FloatHistogram {
        schema: -53,
        custom_values: vec![1.0].into(),
        ..histogram(1.0, UnknownCounterReset)
    };
    let source = MemorySeriesSource::try_new(vec![
        series("counter", &[], counter),
        series(
            "custom",
            &[],
            vec![(10, histogram(4.0, GaugeType)), (20, custom)],
        ),
        series("gauge", &[], gauge),
        // The float at 40 is ahead of the first step it silences.
        series("mixed", &[40], vec![(10, histogram(4.0, GaugeType))]),
    ])
    .unwrap();
    let range = RangeQuery {
        lookback_ms: 20,
        ..RangeQuery::new(5, 45, 5)
    };
    let got: Vec<(String, Vec<_>)> = answers(&engine(8192), &source, "x smoothed", &range)
        .into_iter()
        .map(|(pod, points)| {
            let points = points.into_iter().map(|(t, p)| match p {
                Point::Float(bits) => (t, f64::from_bits(bits), None),
                Point::Histogram(h) => (t, h.count, Some(h.counter_reset_hint)),
            });
            (pod, points.collect())
        })
        .collect();
    let want = [
        (
            "counter",
            vec![
                (10, 4.0, Some(UnknownCounterReset)),
                (15, 6.0, Some(UnknownCounterReset)),
                (20, 8.0, Some(NotCounterReset)),
                (25, 1.0, Some(CounterReset)),
                (30, 2.0, Some(CounterReset)),
                (35, 2.0, Some(UnknownCounterReset)),
                (40, 2.0, Some(UnknownCounterReset)),
                (45, 2.0, Some(UnknownCounterReset)),
            ],
        ),
        (
            "custom",
            vec![
                (10, 4.0, Some(GaugeType)),
                (20, 1.0, Some(UnknownCounterReset)),
                (25, 1.0, Some(UnknownCounterReset)),
                (30, 1.0, Some(UnknownCounterReset)),
                (35, 1.0, Some(UnknownCounterReset)),
            ],
        ),
        (
            "gauge",
            vec![
                (10, 4.0, Some(GaugeType)),
                (15, 3.0, Some(GaugeType)),
                (20, 2.0, Some(GaugeType)),
                (25, 2.0, Some(UnknownCounterReset)),
                (30, 2.0, Some(UnknownCounterReset)),
                (35, 2.0, Some(UnknownCounterReset)),
            ],
        ),
        (
            "mixed",
            vec![
                (10, 4.0, Some(GaugeType)),
                (15, 4.0, Some(UnknownCounterReset)),
                (40, 1.0, None),
                (45, 1.0, None),
            ],
        ),
    ]
    .map(|(pod, points)| (pod.to_owned(), points));
    assert_eq!(got, want);
}

/// The anchor is the last sample at or before the window's start, of whatever
/// kind; the count goes on from it.
#[test]
fn anchored_counts_start_at_a_sample_of_either_kind() {
    fn changed(prev: &Point, curr: &Point) -> bool {
        match (prev, curr) {
            (Point::Histogram(p), Point::Histogram(c)) => !c.equals(p),
            (p, c) => p != c,
        }
    }
    fn reset(prev: &Point, curr: &Point) -> bool {
        match (prev, curr) {
            (Point::Histogram(p), Point::Histogram(c)) => c.detect_reset(p),
            (Point::Float(p), Point::Float(c)) => f64::from_bits(*c) < f64::from_bits(*p),
            _ => true,
        }
    }
    type Differ = fn(&Point, &Point) -> bool;
    let cases: [(&str, Differ); 2] = [("changes", changed), ("resets", reset)];
    let range = RangeQuery {
        lookback_ms: 60_000,
        ..RangeQuery::new(0, 600_000, 7_000)
    };
    for (func, differ) in cases {
        let mut want: Answer = descriptions().iter().filter_map(stored).collect();
        want.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, points) in &mut want {
            let samples: Vec<_> = points.drain(..).filter(|(_, p)| !is_stale(p)).collect();
            for t in (0..=range.end_ms).step_by(range.step_ms as usize) {
                let start = t - 95_000;
                let anchor = samples
                    .iter()
                    .rfind(|(at, _)| *at <= start && *at > start - range.lookback_ms);
                let window = samples.iter().filter(|(at, _)| start < *at && *at <= t);
                let mut window: Vec<_> = window.map(|(_, p)| p).collect();
                if window.is_empty() {
                    continue;
                }
                window.splice(0..0, anchor.map(|(_, p)| p));
                let n = window.windows(2).filter(|p| differ(p[0], p[1])).count();
                points.push((t, Point::Float((n as f64).to_bits())));
            }
        }
        want.retain(|(_, points)| !points.is_empty());
        let query = format!("{func}(x[95s] anchored)");
        for batch_size in [1, 8192] {
            let engine = engine(batch_size);
            for (layout, source) in layouts() {
                let got = answers(&engine, &source, &query, &range);
                assert_eq!(got, want, "{query}, {layout}, batches of {batch_size}");
            }
        }
    }
}

/// `matrixSelector` fails where a bare range selector with a modifier reads a
/// histogram, be it a stale marker, and only there.
#[test]
fn a_bare_anchored_or_smoothed_range_refuses_a_histogram_it_reads() {
    let histogram = |sum: f64| FloatHistogram {
        sum,
        ..FloatHistogram::default()
    };
    let stale = f64::from_bits(0x7ff0_0000_0000_0002);
    const M: i64 = 60_000;
    // The window of `x[5m]` at 20m, with the default lookback of 5m, reads
    // (10m, 20m] anchored and (10m, 25m] smoothed.
    let cases = [
        (10 * M, 1.0, false, false),
        (10 * M + 1, 1.0, true, true),
        (17 * M, stale, true, true),
        (20 * M, 1.0, true, true),
        (20 * M + 1, 1.0, false, true),
        (25 * M, 1.0, false, true),
        (25 * M + 1, 1.0, false, false),
    ];
    for (at, sum, anchored, smoothed) in cases {
        let build = || {
            let floats = Series::new(
                &[("__name__", "x"), ("pod", "a")],
                vec![14 * M, 18 * M, 21 * M],
                vec![1.0, 2.0, 3.0],
            );
            let histograms = Series::new(&[("__name__", "x"), ("pod", "b")], vec![], vec![])
                .and_then(|s| s.with_histograms(vec![(at, histogram(sum))]));
            MemorySeriesSource::try_new(vec![floats.unwrap(), histograms.unwrap()]).unwrap()
        };
        for (modifier, refused) in [("anchored", anchored), ("smoothed", smoothed)] {
            for source in [
                build(),
                build().blocks(NonZeroU64::new(7 * M as u64).unwrap()),
            ] {
                let query = format!("x[5m] {modifier}");
                let result = engine(8192).instant_query(&source, &query, 20 * M);
                match result {
                    Err(e) if refused => assert_eq!(
                        e.to_string(),
                        format!("{modifier} modifier is not supported with histograms")
                    ),
                    Ok(InstantResult::Matrix(batches)) if !refused => {
                        let got = answer(&series::decode(&batches).unwrap());
                        // Smoothed, the bounds are between 14m and 18m, and
                        // between 18m and 21m.
                        let (first, last) = match modifier {
                            "smoothed" => (1.25, 2.0 + 2.0 / 3.0),
                            _ => (1.0, 2.0f64),
                        };
                        let want = [(15 * M, first), (18 * M, 2.0), (20 * M, last)]
                            .map(|(t, v)| (t, Point::Float(v.to_bits())))
                            .to_vec();
                        assert_eq!(got, [("a".to_owned(), want)], "{query}, {at}");
                    }
                    other => panic!("{query}, histogram at {at}: {other:?}"),
                }
            }
        }
    }
}

/// The chunks of one series as they are, in one batch or in one each.
#[derive(Debug)]
struct Chunks(Vec<RecordBatch>);

#[async_trait]
impl SeriesSource for Chunks {
    async fn select(
        &self,
        _: &dyn Session,
        _: &[LabelMatcher],
        _: SelectHints,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        let schema = self.0[0].schema();
        let batches = std::slice::from_ref(&self.0);
        Ok(MemorySourceConfig::try_new_exec(batches, schema, None)?)
    }
}

const MINUTE: i64 = 60_000;

/// A chunk's floats, then its histograms by their sums, at minutes.
type Chunk = (&'static [(i64, f64)], &'static [(i64, f64)]);

fn chunks(chunks: &[Chunk], one_batch: bool) -> Chunks {
    let series = |(floats, sums): &Chunk| {
        let (ts, vs) = floats.iter().map(|(t, v)| (t * MINUTE, *v)).unzip();
        let histogram = |sum| FloatHistogram {
            sum,
            ..FloatHistogram::default()
        };
        let histograms = sums.iter().map(|(t, sum)| (t * MINUTE, histogram(*sum)));
        Series::new(&[("__name__", "x")], ts, vs)
            .and_then(|s| s.with_histograms(histograms.collect()))
            .unwrap()
    };
    let block = series::Block {
        start_ms: 0,
        end_ms: 60 * MINUTE,
    };
    let batches: Vec<_> = chunks
        .iter()
        .map(|chunk| {
            let mut rows = vec![series(chunk)];
            // Batches of one selection agree on having the column.
            if chunks.iter().any(|(_, sums)| !sums.is_empty()) {
                let other = Series::new(&[("__name__", "y")], vec![], vec![]);
                let one = vec![(0, FloatHistogram::default())];
                rows.push(other.and_then(|s| s.with_histograms(one)).unwrap());
            }
            let batch = series::encode(&["__name__".to_owned()], &rows, block).unwrap();
            let mut fields = batch.schema().fields().to_vec();
            fields.push(Arc::new(Field::new(
                series::SERIES_ID,
                DataType::UInt64,
                false,
            )));
            let mut columns = batch.columns().to_vec();
            columns.push(Arc::new(UInt64Array::from(vec![7; rows.len()])));
            let schema = Arc::new(Schema::new(fields));
            RecordBatch::try_new(schema, columns).unwrap().slice(0, 1)
        })
        .collect();
    match one_batch {
        true => Chunks(vec![concat_batches(&batches[0].schema(), &batches).unwrap()]),
        false => Chunks(batches),
    }
}

/// A sample's minute, its kind and its value, or a histogram's sum.
type Sample = (i64, char, f64);

/// The matrix `query` answers at 20m: floats, then histograms.
fn matrix_at_20m(source: &Chunks, query: &str) -> Result<Vec<Sample>, String> {
    let result = engine(8192).instant_query(source, query, 20 * MINUTE);
    let InstantResult::Matrix(batches) = result.map_err(|e| e.to_string())? else {
        panic!("a matrix");
    };
    let rows = series::decode(&batches).unwrap();
    let row = match rows.as_slice() {
        [] => return Ok(vec![]),
        [row] => row,
        _ => panic!("one series in one row: {rows:?}"),
    };
    let floats = row.timestamps().iter().zip(row.values());
    let histograms = row
        .histograms()
        .iter()
        .map(|(t, h)| (t / MINUTE, 'h', h.sum));
    let floats = floats.map(|(t, v)| (t / MINUTE, 'f', *v));
    Ok(floats.chain(histograms).collect())
}

/// Chunks of one series may overlap, and the first one wins, whatever the kinds
/// of the samples.
#[test]
fn a_range_selector_takes_overlapping_chunks_by_precedence() {
    let cases: [(&str, [Chunk; 2], &[Sample]); 5] = [
        (
            "floats",
            [
                (&[(14, 1.0), (18, 2.0)], &[]),
                (&[(17, 8.0), (18, 9.0), (19, 3.0)], &[]),
            ],
            &[(18, 'f', 2.0), (19, 'f', 3.0)],
        ),
        (
            "histograms",
            [
                (&[], &[(14, 1.0), (18, 2.0)]),
                (&[], &[(17, 8.0), (18, 9.0), (19, 3.0)]),
            ],
            &[(18, 'h', 2.0), (19, 'h', 3.0)],
        ),
        (
            "a float before a histogram",
            [
                (&[(14, 1.0), (18, 2.0)], &[]),
                (&[(20, 4.0)], &[(18, 9.0), (19, 3.0)]),
            ],
            &[(18, 'f', 2.0), (20, 'f', 4.0), (19, 'h', 3.0)],
        ),
        (
            "a histogram before a float",
            [
                (&[(14, 1.0)], &[(18, 2.0)]),
                (&[(17, 8.0), (18, 9.0), (19, 3.0)], &[]),
            ],
            &[(19, 'f', 3.0), (18, 'h', 2.0)],
        ),
        (
            "past the window",
            [(&[(16, 1.0), (30, 2.0)], &[]), (&[(18, 9.0)], &[])],
            &[(16, 'f', 1.0)],
        ),
    ];
    for (name, overlapping, want) in cases {
        for one_batch in [true, false] {
            let source = chunks(&overlapping, one_batch);
            let got = matrix_at_20m(&source, "x[5m]");
            assert_eq!(got.as_deref(), Ok(want), "{name}, one batch: {one_batch}");
        }
    }
}

/// A histogram an earlier chunk has passed is no sample, and so none a modifier
/// refuses; one outside the read window still passes what follows it.
#[test]
fn a_bare_anchored_or_smoothed_range_refuses_by_precedence() {
    let refused = |modifier: &str| {
        Err(format!(
            "{modifier} modifier is not supported with histograms"
        ))
    };
    for one_batch in [true, false] {
        for modifier in ["anchored", "smoothed"] {
            let answer = |overlapping: &[Chunk]| {
                matrix_at_20m(
                    &chunks(overlapping, one_batch),
                    &format!("x[5m] {modifier}"),
                )
            };
            let passed = answer(&[
                (&[(15, 1.0), (18, 2.0)], &[]),
                (&[(20, 3.0)], &[(17, 8.0), (18, 9.0)]),
            ]);
            let want = vec![(15, 'f', 1.0), (18, 'f', 2.0), (20, 'f', 3.0)];
            assert_eq!(passed, Ok(want), "{modifier}, one batch: {one_batch}");

            let read = answer(&[
                (&[(15, 1.0), (18, 2.0)], &[]),
                (&[(20, 3.0)], &[(17, 8.0), (19, 9.0)]),
            ]);
            assert_eq!(read, refused(modifier), "one batch: {one_batch}");

            let outside = answer(&[(&[(15, 1.0)], &[(30, 8.0)]), (&[(18, 9.0)], &[])]);
            // Nothing is left after the start of the window.
            assert_eq!(outside, Ok(vec![]), "{modifier}, one batch: {one_batch}");
        }
    }
}
