//! `topk`, `bottomk`, `limitk`, `limit_ratio` and `quantile`, end to end.
//!
//! What they answer is checked against their definition written the obvious
//! way: sort the samples of a step, take the first `k`. Every layout a store may
//! hand the same series over in has to give that answer.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{collect, ExecutionPlan};
use datafusion::prelude::SessionConfig;
use promql_engine::{
    series, Engine, EngineError, EngineOptions, ExecutionOptions, InstantResult,
    MemorySeriesSource, RangeQuery, Series,
};
use promql_parser::{ParserOptions, SeriesDescription};

const STEP_MS: i64 = 30_000;

fn load(lines: &[impl AsRef<str>]) -> Vec<SeriesDescription> {
    lines
        .iter()
        .map(|l| promql_parser::parse_series_desc(l.as_ref()).expect("series line parses"))
        .collect()
}

fn source(lines: &[impl AsRef<str>]) -> MemorySeriesSource {
    MemorySeriesSource::from_descriptions(&load(lines), 30.0)
}

fn options() -> EngineOptions {
    EngineOptions::new().with_parser_options(ParserOptions::new().with_experimental_functions(true))
}

fn engine() -> Engine {
    Engine::blocking_with_options(options()).unwrap()
}

/// `pod` and what the series has, a histogram by its sum.
type Answer = Vec<(String, Vec<(i64, String)>)>;

fn points(s: &Series) -> Vec<(i64, String)> {
    let floats = s.timestamps().iter().zip(s.values());
    let floats = floats.map(|(t, v)| (t / STEP_MS, v.to_string()));
    let histograms = s.histograms().iter();
    let mut points: Vec<_> = floats
        .chain(histograms.map(|(t, h)| (t / STEP_MS, format!("h{}", h.sum))))
        .collect();
    points.sort();
    points
}

fn answer(series: Vec<Series>) -> Answer {
    series
        .iter()
        .map(|s| (s.label("pod").to_owned(), points(s)))
        .collect()
}

fn try_range(
    source: &MemorySeriesSource,
    query: &str,
    last: i64,
) -> Result<Vec<Series>, EngineError> {
    let range = RangeQuery::new(0, last * STEP_MS, STEP_MS);
    let batches = engine().range_query(source, query, &range)?;
    // A series has a row per block.
    Ok(series::coalesce(series::decode(&batches)?)?)
}

/// A range query, in label order.
fn range(lines: &[impl AsRef<str>], query: &str, last: i64) -> Answer {
    answer(try_range(&source(lines), query, last).unwrap_or_else(|e| panic!("{query}: {e}")))
}

/// An instant query at step 0, `pod=value` in the order of the answer.
fn instant(lines: &[impl AsRef<str>], query: &str) -> Vec<String> {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let source = source(lines);
    let engine = Engine::with_options(options());
    let result = runtime
        .block_on(engine.instant_query_async(&source, query, 0))
        .unwrap_or_else(|e| panic!("{query}: {e}"));
    let InstantResult::Vector(batches) = result else {
        panic!("{query} is not a vector")
    };
    answer(series::decode(&batches).unwrap())
        .into_iter()
        .map(|(pod, points)| format!("{pod}={}", points[0].1))
        .collect()
}

/// `a` climbs, `c` falls, `b` stays between them: the largest is `c` up to
/// step 4 and `a` after it.
const CROSSING: [&str; 3] = [
    r#"x{pod="a", group="one"} 1+1x9"#,
    r#"x{pod="b", group="two"} 5.5+0x9"#,
    r#"x{pod="c", group="one"} 10-1x9"#,
];

fn at(steps: std::ops::RangeInclusive<i64>, value: impl Fn(i64) -> f64) -> Vec<(i64, String)> {
    steps.map(|t| (t, value(t).to_string())).collect()
}

#[test]
fn a_series_is_in_the_answer_at_the_steps_where_it_is_chosen() {
    let (up, down) = (|t| t as f64 + 1.0, |t| 10.0 - t as f64);
    assert_eq!(
        range(&CROSSING, "topk(1, x)", 9),
        [("a".into(), at(5..=9, up)), ("c".into(), at(0..=4, down))]
    );
    assert_eq!(
        range(&CROSSING, "bottomk(1, x)", 9),
        [("a".into(), at(0..=4, up)), ("c".into(), at(5..=9, down))]
    );
}

/// `by` and `without` say who competes. The labels of the input stay.
#[test]
fn grouping_does_not_change_the_labels() {
    for query in [
        "topk by (group) (1, x)",
        "topk without (pod) (1, x)",
        "limitk by (group) (1, x)",
    ] {
        let out = try_range(&source(&CROSSING), query, 0).unwrap();
        let labels: Vec<_> = out
            .iter()
            .map(|s| (s.label("__name__"), s.label("group"), s.label("pod")))
            .collect();
        let of_one = if query.starts_with("topk") { "c" } else { "a" };
        assert_eq!(labels, [("x", "one", of_one), ("x", "two", "b")], "{query}");
    }
}

#[test]
fn k_can_move_with_the_step() {
    let out = range(&CROSSING, "topk(time() / 30, x)", 3);
    let steps = |pod: &str| -> Vec<i64> {
        let found = out.iter().find(|(p, _)| p == pod).unwrap();
        found.1.iter().map(|(t, _)| *t).collect()
    };
    // Nothing at step 0, then one more series a step: c, b, a.
    assert_eq!(steps("c"), [1, 2, 3]);
    assert_eq!(steps("b"), [2, 3]);
    assert_eq!(steps("a"), [3]);
}

#[test]
fn k_is_cut_to_an_integer_and_to_the_series_there_are() {
    for op in ["topk", "bottomk", "limitk"] {
        for k in ["0", "-3", "0.9", "-1e30", "-Inf"] {
            assert!(range(&CROSSING, &format!("{op}({k}, x)"), 9).is_empty());
        }
        assert_eq!(range(&CROSSING, &format!("{op}(1.9, x)"), 0).len(), 1);
        let all = range(&CROSSING, &format!("{op}(9999999999, x)"), 9);
        assert_eq!(all, range(&CROSSING, "x", 9), "{op}");
    }
}

/// An empty input is no excuse, but asking for no series at any step is.
#[test]
fn a_parameter_that_upstream_refuses_is_a_query_error() {
    for (query, message) in [
        ("topk(NaN, nothing)", "Parameter value is NaN"),
        (
            "limitk(0 / (time() - 30), nothing)",
            "Parameter value is NaN",
        ),
        ("limit_ratio(NaN, nothing)", "Ratio value is NaN"),
        ("bottomk(1e30, x)", "Scalar value 1e+30 overflows int64"),
        ("topk(Inf, x)", "Scalar value +Inf overflows int64"),
        (
            "topk(1 - time() * 1e18, x)",
            "Scalar value -3e+19 underflows int64",
        ),
    ] {
        match try_range(&source(&CROSSING), query, 1) {
            Err(EngineError::Query(m)) => assert_eq!(m, message, "{query}"),
            other => panic!("{query}: {other:?}"),
        }
    }
}

/// Upstream's NaN is less than any number for `topk` and more for `bottomk`.
#[test]
fn an_instant_answer_is_in_the_order_of_the_values() {
    let x = [
        r#"x{pod="a"} 1"#,
        r#"x{pod="b"} NaN"#,
        r#"x{pod="c"} -Inf"#,
        r#"x{pod="d"} 3"#,
        r#"x{pod="e"} NaN"#,
        r#"x{pod="f"} Inf"#,
    ];
    let top = ["f=inf", "d=3", "a=1", "c=-inf", "b=NaN", "e=NaN"];
    let bottom = ["c=-inf", "a=1", "d=3", "f=inf", "b=NaN", "e=NaN"];
    for k in 1..=6 {
        assert_eq!(instant(&x, &format!("topk({k}, x)")), top[..k]);
        assert_eq!(instant(&x, &format!("(bottomk({k}, x))")), bottom[..k]);
    }
    // One group after the other.
    let ordered = instant(&CROSSING, "topk by (group) (2, x)");
    assert_eq!(ordered, ["c=10", "a=1", "b=5.5"]);
    // An operator above orders nothing.
    let nested = instant(&CROSSING, "topk(3, x) * 1");
    assert_eq!(nested, ["a=1", "c=10", "b=5.5"]);
}

/// Equal values are kept by label set, whatever the order they arrive in.
#[test]
fn ties_go_to_the_first_label_set() {
    let mut x: Vec<String> = ["a", "b", "c", "d", "e"]
        .iter()
        .map(|pod| format!(r#"x{{pod="{pod}"}} {}"#, if *pod == "d" { 2 } else { 1 }))
        .collect();
    for _ in 0..5 {
        x.rotate_left(1);
        assert_eq!(instant(&x, "topk(1, x)"), ["d=2"]);
        assert_eq!(instant(&x, "topk(3, x)"), ["d=2", "a=1", "b=1"]);
        assert_eq!(instant(&x, "bottomk(3, x)"), ["a=1", "b=1", "c=1"]);
        assert_eq!(instant(&x, "limitk(2, x)"), ["a=1", "b=1"]);
    }
}

/// `-x` makes a negative zero and a negative NaN, and `* 1` drops the name as
/// `-` does. They are ties with the
/// positive ones in the order of the answer as in the choice.
#[test]
fn signs_of_zero_and_nan_do_not_order_the_answer() {
    for v in ["0", "NaN"] {
        let x = [
            format!(r#"x{{pod="a"}} {v}"#),
            format!(r#"x{{pod="z"}} {v}"#),
        ];
        for signed in ["a", "z"] {
            let other = if signed == "a" { "z" } else { "a" };
            let input = format!(r#"-x{{pod="{signed}"}} or x{{pod="{other}"}} * 1"#);
            for op in ["topk", "bottomk"] {
                let query = format!("{op}(2, {input})");
                let pods: Vec<_> = instant(&x, &query)
                    .into_iter()
                    .map(|s| s[..1].to_owned())
                    .collect();
                assert_eq!(pods, ["a", "z"], "{query} of {v}");
                let one = instant(&x, &format!("{op}(1, {input})"));
                assert!(one[0].starts_with('a'), "{op} of {v}: {one:?}");
            }
        }
    }
}

const MIXED: [&str; 4] = [
    r#"x{pod="a"} {{sum:1 count:1}} 5 {{sum:3 count:1}}"#,
    r#"x{pod="b"} 1 {{sum:2 count:1}} 3"#,
    r#"x{pod="c"} 2 1 1"#,
    r#"x{pod="d"} {{sum:4 count:1}}x2"#,
];

/// A histogram has no place among the values and takes none from a float. The
/// samplers do not look at values.
#[test]
fn histograms_are_left_out_by_value_and_kept_by_the_samplers() {
    let owned = |answer: &[(&str, &[(i64, &str)])]| -> Answer {
        let points = |p: &[(i64, &str)]| p.iter().map(|(t, v)| (*t, v.to_string())).collect();
        answer
            .iter()
            .map(|(pod, p)| (pod.to_string(), points(p)))
            .collect()
    };
    assert_eq!(
        range(&MIXED, "topk(1, x)", 2),
        owned(&[("a", &[(1, "5")]), ("b", &[(2, "3")]), ("c", &[(0, "2")])])
    );
    assert_eq!(
        range(&MIXED, "bottomk(9, x)", 2),
        owned(&[
            ("a", &[(1, "5")]),
            ("b", &[(0, "1"), (2, "3")]),
            ("c", &[(0, "2"), (1, "1"), (2, "1")]),
        ])
    );
    assert_eq!(
        range(&MIXED, "limitk(1, x)", 2),
        owned(&[("a", &[(0, "h1"), (1, "5"), (2, "h3")])])
    );
    assert_eq!(range(&MIXED, "limit_ratio(1, x)", 2), range(&MIXED, "x", 2));
    // The median of what is left at each step.
    assert_eq!(
        range(&MIXED, "quantile(0.5, x)", 2),
        owned(&[("", &[(0, "1.5"), (1, "3"), (2, "2")])])
    );
    for query in ["topk(2, x)", "bottomk(2, x)", "quantile(0.5, x)"] {
        assert!(range(&MIXED[3..], query, 2).is_empty(), "{query}");
    }
}

/// `by` and `without` change nothing, and `r` and `r - 1` share the series out.
#[test]
fn limit_ratio_goes_by_the_labels_alone() {
    let x: Vec<String> = (0..40)
        .map(|i| match i % 2 {
            0 => format!(r#"x{{pod="{i:02}", group="{}"}} {i}x3"#, i % 3),
            _ => format!(r#"x{{pod="{i:02}"}} {{{{sum:{i} count:1}}}}x3"#),
        })
        .collect();
    for ratio in ["0.3", "0.5", "time() / 100"] {
        let taken = range(&x, &format!("limit_ratio({ratio}, x)"), 3);
        let rest = range(&x, &format!("limit_ratio({ratio} - 1, x)"), 3);
        let grouped = range(&x, &format!("limit_ratio by (group) ({ratio}, x)"), 3);
        assert_eq!(taken, grouped);
        assert!(!taken.is_empty() && taken != range(&x, "x", 3), "{ratio}");
        let samples = |of: &[Answer]| -> Vec<_> {
            let series = of.iter().flatten();
            let mut samples: Vec<_> = series
                .flat_map(|(pod, points)| points.iter().map(move |p| (pod.clone(), p.clone())))
                .collect();
            samples.sort();
            samples
        };
        let both = samples(&[taken, rest]);
        assert_eq!(both, samples(&[range(&x, "x", 3)]), "{ratio}");
    }
    assert!(range(&x, "limit_ratio(0, x)", 3).is_empty());
}

/// The series that a stock Prometheus takes, by the hash of the whole label
/// set. With delayed name removal the name is in it below a `rate` too.
#[test]
fn limit_ratio_takes_the_series_that_prometheus_takes() {
    // Offset 0.3135 with the name `x`.
    let x = [r#"x{pod="a"} 1+1x9"#];
    assert_eq!(range(&x, "limit_ratio(0.32, x)", 9).len(), 1);
    assert_eq!(range(&x, "limit_ratio(0.31, x)", 9).len(), 0);
    for (ratio, series) in [(0.32, 1), (0.31, 0)] {
        let engine = Engine::blocking_with_options(options().with_delayed_name_removal(true));
        let batches = engine
            .unwrap()
            .range_query(
                &source(&x),
                &format!("limit_ratio({ratio}, rate(x[2m]))"),
                &RangeQuery::new(120_000, 120_000, STEP_MS),
            )
            .unwrap();
        let out = series::decode(&batches).unwrap();
        assert_eq!(out.len(), series, "{ratio}");
        assert!(out.iter().all(|s| s.label("__name__").is_empty()));
    }
}

#[test]
fn quantile_interpolates_and_answers_for_any_q() {
    let median = range(&CROSSING, "quantile(0.5, x)", 9);
    assert_eq!(median, [("".into(), at(0..=9, |_| 5.5))]);
    for (q, want) in [
        ("0", "1"),
        ("1", "10"),
        ("0.25", "3.25"),
        ("-0.1", "-inf"),
        ("1.1", "inf"),
        ("NaN", "NaN"),
    ] {
        let out = instant(&CROSSING, &format!("quantile({q}, x)"));
        assert_eq!(out, [format!("={want}")], "{q}");
    }
    // From the least to the largest as the step moves on.
    let moving = range(&CROSSING, "quantile(time() / 270, x)", 9);
    assert_eq!(moving[0].1[0].1, "1");
    assert_eq!(moving[0].1[9].1, "10");
    // A NaN is less than any number.
    let x = [r#"x{pod="a"} NaN"#, r#"x{pod="b"} 1"#, r#"x{pod="c"} 2"#];
    assert_eq!(instant(&x, "quantile(0.5, x)"), ["=1"]);
    assert_eq!(instant(&x, "quantile(0, x)"), ["=NaN"]);
}

/// 60 series over 20 steps with few distinct values, so that ties are common,
/// some NaN, some gaps, and histograms in every fifth series.
fn many() -> (Vec<String>, Vec<Vec<Option<String>>>) {
    let mut seed = 7u32;
    let mut random = |n: u32| {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (seed >> 16) % n
    };
    let mut lines = Vec::new();
    let mut values = Vec::new();
    for i in 0..60 {
        let samples: Vec<Option<String>> = (0..20)
            .map(|_| match random(12) {
                0 => None,
                1 => Some("NaN".into()),
                v if i % 5 == 0 && v < 6 => Some(format!("h{v}")),
                v => Some(v.to_string()),
            })
            .collect();
        let written: Vec<String> = samples
            .iter()
            .map(|v| match v {
                // A gap has to end the series, or the lookback fills it.
                None => "stale".into(),
                Some(v) => match v.strip_prefix('h') {
                    Some(sum) => format!("{{{{sum:{sum} count:1 buckets:[1]}}}}"),
                    None => v.clone(),
                },
            })
            .collect();
        lines.push(format!(
            r#"x{{pod="{i:02}", zone="{}"}} {}"#,
            i % 3,
            written.join(" ")
        ));
        values.push(samples);
    }
    // Not in label order, which is what the answer is defined by.
    lines.reverse();
    (lines, values)
}

/// The definition: of the samples of a group at a step, in label order, the
/// first `k` of a stable sort.
fn chosen(values: &[Vec<Option<String>>], op: &str, k: usize, groups: usize) -> Answer {
    let mut out: Answer = (0..values.len())
        .map(|i| (format!("{i:02}"), Vec::new()))
        .collect();
    for step in 0..20 {
        for group in 0..groups {
            let mut there: Vec<(usize, &String)> = values
                .iter()
                .enumerate()
                .filter(|(i, _)| i % groups == group)
                .filter_map(|(i, samples)| Some((i, samples[step].as_ref()?)))
                .filter(|(_, v)| op == "limitk" || !v.starts_with('h'))
                .collect();
            let number = |v: &String| v.parse::<f64>().unwrap();
            let descending = |v: &String| match number(v) {
                v if v.is_nan() => f64::INFINITY,
                v => -v,
            };
            let ascending = |v: &String| match number(v) {
                v if v.is_nan() => f64::INFINITY,
                v => v,
            };
            match op {
                "topk" => there.sort_by(|a, b| descending(a.1).total_cmp(&descending(b.1))),
                "bottomk" => there.sort_by(|a, b| ascending(a.1).total_cmp(&ascending(b.1))),
                _ => {}
            }
            for (i, v) in there.into_iter().take(k) {
                out[i].1.push((step as i64, v.clone()));
            }
        }
    }
    out.retain(|(_, points)| !points.is_empty());
    out
}

fn layouts(lines: &[String]) -> Vec<(&'static str, MemorySeriesSource)> {
    let n = |n| NonZeroUsize::new(n).unwrap();
    // No multiple of the step, so edges fall inside lookbacks.
    let chunked = || source(lines).chunked(70_000).rows_per_batch(n(3));
    let blocks = NonZeroU64::new(200_000).unwrap();
    vec![
        ("plain", source(lines)),
        ("chunked", chunked()),
        ("blocks", chunked().blocks(blocks)),
        ("partitions", source(lines).partitions(n(4))),
        ("both", chunked().blocks(blocks).partitions(n(7))),
    ]
}

#[test]
fn the_layout_of_the_store_does_not_change_the_answer() {
    let (lines, values) = many();
    let query_range = RangeQuery::new(0, 19 * STEP_MS, STEP_MS);
    for (layout, source) in layouts(&lines) {
        for batch in [1, 7, 8192] {
            let execution =
                ExecutionOptions::new().with_batch_size(NonZeroUsize::new(batch).unwrap());
            let options = options().with_execution_options(execution);
            let engine = Engine::blocking_with_options(options).unwrap();
            let run = |query: &str| {
                let batches = engine.range_query(&source, query, &query_range).unwrap();
                let decoded = series::decode(&batches).unwrap();
                let mut out = answer(series::coalesce(decoded).unwrap());
                out.sort();
                out
            };
            for op in ["topk", "bottomk", "limitk"] {
                for k in [1, 2, 7, 1000] {
                    let what = format!("{op} {k}, {layout}, batches of {batch}");
                    let all = run(&format!("{op}({k}, x)"));
                    assert_eq!(all, chosen(&values, op, k, 1), "{what}");
                    let grouped = run(&format!("{op} by (zone) ({k}, x)"));
                    assert_eq!(grouped, chosen(&values, op, k, 3), "{what}, by zone");
                }
            }
            for step in [0, 19] {
                let floats = values.iter().filter_map(|s| s[step].as_ref());
                let mut floats: Vec<f64> = floats.filter_map(|v| v.parse().ok()).collect();
                floats.sort_by(|a, b| b.is_nan().cmp(&a.is_nan()).then(a.total_cmp(b)));
                let rank = 0.75 * (floats.len() - 1) as f64;
                let (low, part) = (rank as usize, rank.fract());
                let want =
                    floats[low] + (floats[(low + 1).min(floats.len() - 1)] - floats[low]) * part;
                let got = &run("quantile(0.75, x)")[0].1[step];
                assert_eq!(*got, (step as i64, want.to_string()), "{layout} {batch}");
            }
        }
    }
}

/// The answer of a query whose memory pool has that many bytes.
fn run_within(source: &MemorySeriesSource, query: &str, bytes: usize) -> Result<Answer, String> {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let engine = Engine::with_options(options());
        let range = RangeQuery::new(0, 99 * STEP_MS, STEP_MS);
        let prepared = engine.prepare_async(source, query, &range).await.unwrap();
        let env = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(bytes)))
            .build_arc()
            .unwrap();
        let context = TaskContext::default()
            .with_session_config(SessionConfig::new().with_batch_size(50))
            .with_runtime(env);
        let plan: Arc<dyn ExecutionPlan> = Arc::clone(prepared.physical_plan());
        let batches = collect(plan, Arc::new(context)).await;
        let batches = batches.map_err(|e| e.to_string())?;
        let mut out = answer(series::decode(&batches).unwrap());
        out.retain(|(_, points)| !points.is_empty());
        out.sort();
        Ok(out)
    })
}

/// What a group holds is the pool's to refuse: 5000 series of 100 steps are
/// 8 MB for `quantile` and for a `k` that takes them all, while three of
/// them fit. The scan is charged for the samples of the store, so there is one
/// for ten steps.
#[test]
fn the_memory_pool_is_charged_for_what_a_group_holds() {
    let lines: Vec<String> = (0..5_000)
        .map(|i| format!(r#"x{{pod="{i:04}"}} {i}+1x9"#))
        .collect();
    let source = MemorySeriesSource::from_descriptions(&load(&lines), 300.0);
    const LIMIT: usize = 4_000_000;
    for query in ["topk(3, x)", "bottomk(3, x)", "limitk(3, x)"] {
        let out = run_within(&source, query, LIMIT).unwrap_or_else(|e| panic!("{query}: {e}"));
        assert_eq!(out.len(), 3, "{query}");
    }
    for query in ["topk(20000, x)", "limitk(20000, x)", "quantile(0.5, x)"] {
        let error = run_within(&source, query, LIMIT).unwrap_err();
        assert!(error.contains("Resources exhausted"), "{query}: {error}");
        assert!(run_within(&source, query, 100 * LIMIT).is_ok(), "{query}");
    }
}
