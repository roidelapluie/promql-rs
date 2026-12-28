//! Subqueries, `expr[range:step]`, end to end.
//!
//! The oracle never computes the grid of a subquery. It runs `expr` as an
//! instant query at every multiple of the step far around the query, stores
//! the answers as samples of a series `m`, and asks for the same function
//! over the plain range selector `m[range]`: the windows then pick the steps.

use std::collections::BTreeMap;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::OnceLock;
use std::time::Duration;

use promql_engine::{
    explain_physical_plan, series, Engine, EngineError, EngineOptions, ExecutionOptions,
    InstantResult, MemorySeriesSource, RangeQuery, Series,
};
use promql_model::histogram::{CounterResetHint, FloatHistogram};
use promql_parser::ParserOptions;

const S: i64 = 1000;
const M: i64 = 60 * S;

fn source() -> MemorySeriesSource {
    let load: Vec<_> = [
        // A counter with resets, a gap longer than the lookback of the engine
        // below, and a stale marker.
        r#"x{pod="a"} 1 4 9 2 5 5 stale _ _ 7 8 12 1 3 9 27 30 31 35 2"#,
        r#"x{pod="b"} _ _ _ 10+3x20"#,
        r#"h{pod="a"} {{schema:0 sum:1 count:3 buckets:[1 2]}}+{{schema:0 sum:2 count:2 buckets:[1 1]}}x6 {{schema:0 sum:1 count:1 buckets:[1] counter_reset_hint:reset}}x3 {{schema:0 sum:4 count:4 buckets:[2 2]}}+{{schema:0 sum:2 count:2 buckets:[1 1]}}x8"#,
        r#"h{pod="mixed"} 1 2 {{schema:0 sum:1 count:1 buckets:[1]}} {{schema:0 sum:2 count:3 buckets:[3]}} 5 6 stale {{schema:0 sum:1 count:1 buckets:[1]}}x6"#,
    ]
    .iter()
    .map(|l| promql_parser::parse_series_desc(l).expect("series line parses"))
    .collect();
    MemorySeriesSource::from_descriptions(&load, 30.0)
}

fn layouts() -> Vec<(&'static str, MemorySeriesSource)> {
    let n = |n| NonZeroUsize::new(n).unwrap();
    let chunked = || source().chunked(70_000).rows_per_batch(n(1));
    let blocks = NonZeroU64::new(100_000).unwrap();
    vec![
        ("plain", source()),
        ("chunked", chunked()),
        ("blocks", chunked().blocks(blocks)),
        ("partitions", chunked().blocks(blocks).partitions(n(3))),
    ]
}

fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let options = EngineOptions::new().with_parser_options(ParserOptions::all());
        Engine::blocking_with_options(options).unwrap()
    })
}

/// By label set without the name, the samples as text, which compares NaN.
type Answer = BTreeMap<String, BTreeMap<i64, String>>;

fn labels(s: &Series) -> Vec<(String, String)> {
    s.labels()
        .filter(|(name, _)| *name != "__name__")
        .map(|(n, v)| (n.to_owned(), v.to_owned()))
        .collect()
}

fn answer(series: &[Series]) -> Answer {
    let mut out = Answer::new();
    for s in series {
        let points = out.entry(format!("{:?}", labels(s))).or_default();
        for (t, v) in s.timestamps().iter().zip(s.values()) {
            assert_eq!(points.insert(*t, format!("{v:?}")), None);
        }
        for (t, h) in s.histograms() {
            assert_eq!(points.insert(*t, format!("{h:?}")), None);
        }
    }
    out
}

fn range(source: &MemorySeriesSource, query: &str, at: RangeQuery) -> Answer {
    let batches = engine().range_query(source, query, &at);
    let batches = batches.unwrap_or_else(|e| panic!("{query}: {e}"));
    answer(&series::decode(&batches).unwrap())
}

fn instant(source: &MemorySeriesSource, query: &str, at_ms: i64) -> Vec<Series> {
    match engine().instant_query(source, query, at_ms) {
        Ok(InstantResult::Vector(b) | InstantResult::Matrix(b)) => series::decode(&b).unwrap(),
        other => panic!("{query}: {other:?}"),
    }
}

/// `expr` at every multiple of `step_ms`, as the series `m`.
fn stored(expr: &str, step_ms: i64, forget_resets: bool) -> MemorySeriesSource {
    type Points = (Vec<(i64, f64)>, Vec<(i64, FloatHistogram)>);
    let (source, engine) = (source(), engine());
    let mut all: BTreeMap<Vec<(String, String)>, Points> = BTreeMap::new();
    for i in (-6 * M).div_euclid(step_ms)..=(13 * M).div_euclid(step_ms) {
        let t = i * step_ms;
        let Ok(InstantResult::Vector(batches)) = engine.instant_query(&source, expr, t) else {
            panic!("{expr} at {t}");
        };
        for s in series::decode(&batches).unwrap() {
            let points = all.entry(labels(&s)).or_default();
            points.0.extend(s.values().iter().map(|v| (t, *v)));
            points.1.extend(s.histograms().iter().map(|(_, h)| {
                let mut h = h.clone();
                if forget_resets && h.counter_reset_hint != CounterResetHint::GaugeType {
                    h.counter_reset_hint = CounterResetHint::UnknownCounterReset;
                }
                (t, h)
            }));
        }
    }
    let series = all.into_iter().map(|(labels, (floats, histograms))| {
        let mut pairs = vec![("__name__", "m")];
        pairs.extend(labels.iter().map(|(n, v)| (n.as_str(), v.as_str())));
        let (ts, vs) = floats.into_iter().unzip();
        let s = Series::new(&pairs, ts, vs).unwrap();
        s.with_histograms(histograms).unwrap()
    });
    MemorySeriesSource::try_new(series.collect()).unwrap()
}

const MODIFIERS: [&str; 7] = [
    "",
    " offset 35s",
    " offset -1m",
    " @ 200",
    " @ 200 offset 1m",
    " @ start()",
    " @ end() offset 15s",
];

/// Steps that divide the query's, that do not, and that are longer than the
/// range; a query that starts before zero and ends between two steps.
fn agrees_with_the_oracle(exprs: &[&str], functions: &[&str]) {
    std::thread::scope(|scope| {
        for expr in exprs {
            scope.spawn(|| expression_agrees_with_the_oracle(expr, functions));
        }
    });
}

fn expression_agrees_with_the_oracle(expr: &str, functions: &[&str]) {
    let at = RangeQuery::new(-70 * S, 11 * M + 7 * S, 40 * S);
    let layouts = layouts();
    let steps = [("20s", 20 * S), ("45s", 45 * S), ("11s", 11 * S)];
    let oracles = steps.map(|(_, step_ms)| stored(expr, step_ms, true));
    let mut answers = 0;
    for (i, function) in functions.iter().enumerate() {
        for (j, modifier) in MODIFIERS.iter().enumerate() {
            // Not every combination, but every window with every step.
            let window = ["3m", "1m", "13s"][(i + j) % 3];
            let (step, oracle) = (steps[(i + 2 * j) % 3].0, &oracles[(i + 2 * j) % 3]);
            let call = |selector: String| function.replace('$', &selector);
            let query = call(format!("({expr})[{window}:{step}]{modifier}"));
            let want = range(oracle, &call(format!("m[{window}]{modifier}")), at);
            answers += want.len();
            let (layout, source) = &layouts[(i + j) % layouts.len()];
            assert_eq!(range(source, &query, at), want, "{query}, {layout}");
        }
    }
    assert!(answers > 0, "{expr}");
}

#[test]
fn every_kind_of_expression_is_evaluated_on_the_steps_of_the_subquery() {
    agrees_with_the_oracle(
        &[
            "x",
            "x @ 120",
            "x offset 30s",
            "x * 2",
            "rate(x[90s])",
            "sum by (pod) (x)",
            "sum(x)",
            "x + on(pod) x",
            "vector(time())",
            "timestamp(x)",
            "max_over_time(x[1m:25s] offset 10s)",
            "sum_over_time(x[1m:25s] @ 300)",
        ],
        &["sum_over_time($)", "rate($)", "last_over_time($)"],
    );
}

#[test]
fn every_range_function_reads_a_subquery_as_it_reads_a_series() {
    agrees_with_the_oracle(
        &["x"],
        &[
            "avg_over_time($)",
            "min_over_time($)",
            "max_over_time($)",
            "count_over_time($)",
            "stddev_over_time($)",
            "stdvar_over_time($)",
            "present_over_time($)",
            "absent_over_time($)",
            "increase($)",
            "delta($)",
            "irate($)",
            "idelta($)",
            "changes($)",
            "resets($)",
            "deriv($)",
            "predict_linear($, 60)",
            "quantile_over_time(0.3, $)",
        ],
    );
}

#[test]
fn native_histograms_go_through_a_subquery() {
    agrees_with_the_oracle(
        &["h", "sum by (pod) (h)", "rate(h[90s])"],
        &[
            "last_over_time($)",
            "sum_over_time($)",
            "increase($)",
            "count_over_time($)",
            "histogram_count(rate($))",
        ],
    );
}

/// `topk` keeps other series at other steps, so its series come and go.
#[test]
fn series_are_selected_inside_a_subquery_and_out_of_one() {
    let functions = [
        "sum_over_time($)",
        "count_over_time($)",
        "last_over_time($)",
        "topk(1, max_over_time($))",
        "bottomk by (pod) (1, sum_over_time($))",
        "limitk(1, last_over_time($))",
        "quantile(0.3, max_over_time($))",
        "topk(1, sum_over_time($) or vector(20))",
    ];
    let floats = [
        "topk(1, x)",
        "bottomk(1, x)",
        "topk(1 + time() / 300, x)",
        "quantile(0.7, x)",
        "limit_ratio(0.5, x)",
        "topk(1, max_over_time(x[1m:25s]))",
    ];
    agrees_with_the_oracle(&floats, &functions);
    agrees_with_the_oracle(&["limitk(1, h)", "limitk(2, h)"], &functions[1..6]);
}

/// A subquery that skips the sample with the reset must find it in the
/// counts, and one that returns it many times must find it once: what the
/// sample says of itself is wrong in both.
#[test]
fn the_reset_hints_of_the_samples_are_forgotten() {
    let load = r#"n {{sum:9 count:9}} {{sum:2 count:2 counter_reset_hint:reset}} {{sum:4 count:4}} {{sum:5 count:5}}"#;
    let load = [promql_parser::parse_series_desc(load).unwrap()];
    let source = MemorySeriesSource::from_descriptions(&load, 60.0);
    let resets = |query| instant(&source, query, 3 * M)[0].values().to_vec();
    assert_eq!(resets("resets(n[5m:10s])"), [1.0]);
    assert_eq!(resets("resets(n[5m:2m])"), [1.0]);
}

/// The two subqueries of upstream's `start_timestamps.test`, with its answers.
/// The corpus skips them because it cannot load the `@st` lines, but a subquery
/// drops start timestamps, so the answers are the same without those lines.
#[test]
fn increase_over_a_subquery_answers_as_upstream_without_start_timestamps() {
    let normalized = [420., 780., 675., 675., 1275., 900., 900., 1725., 1125.];
    for (load, query, start, want) in [
        (
            [
                r#"c{type="st_resets"} _ _ 0+60x14"#,
                r#"c{type="normalized_resets"} _ _ 0 60 120 300 360 420 780 840 900 1440 1500 1560 2280 2340 2400"#,
            ],
            "increase(c[5m:1m])",
            7 * M,
            [[300.; 9].to_vec(), normalized.to_vec()],
        ),
        (
            [
                r#"d{type="otel"} _ _ 60x15"#,
                r#"d{type="normalized_resets"} _ _ 60+60x15"#,
            ],
            "increase(d[5m:1m])",
            10 * M,
            [[0.; 6].to_vec(), [300.; 6].to_vec()],
        ),
    ] {
        let load = load.map(|l| promql_parser::parse_series_desc(l).unwrap());
        let source = MemorySeriesSource::from_descriptions(&load, 60.0);
        let batches = engine().range_query(&source, query, &RangeQuery::new(start, 15 * M, M));
        let series = series::decode(&batches.unwrap()).unwrap();
        assert_eq!(series.len(), 2);
        for s in series {
            let want = &want[usize::from(s.label("type") == "normalized_resets")];
            assert_eq!(s.values().len(), want.len(), "{query}");
            for (got, want) in s.values().iter().zip(want) {
                assert!((got - want).abs() < 1e-6, "{query}: {:?}", s.values());
            }
        }
    }
}

/// Upstream hands the samples of a bare subquery out as `expr` made them.
#[test]
fn a_bare_subquery_is_the_steps_inside_the_window() {
    for (expr, step_ms) in [("x", 20 * S), ("h", 45 * S), ("rate(x[90s])", 7 * S)] {
        let oracle = stored(expr, step_ms, false);
        for (layout, source) in layouts() {
            for modifier in ["", " offset 35s", " @ 200", " @ end() offset -1m"] {
                let query = format!("{expr}[3m:{}s]{modifier}", step_ms / S);
                let got = instant(&source, &query, 9 * M);
                let want = instant(&oracle, &format!("m[3m]{modifier}"), 9 * M);
                assert!(!want.is_empty());
                assert_eq!(answer(&got), answer(&want), "{query}, {layout}");
                assert_eq!(got.len(), want.len(), "one row per label set");
            }
        }
    }
    // No step in the window: `(0s, 30s]` holds no multiple of 1m.
    assert!(instant(&source(), "x[30s:1m]", 30 * S).is_empty());
    let err = engine().range_query(&source(), "x[3m:1m]", &RangeQuery::new(0, M, M));
    assert!(matches!(err, Err(EngineError::Query(_))), "{err:?}");
}

/// The aggregation that gathers the steps has no group to answer for, and
/// `vector` and `sum` have no label to group by.
#[test]
fn a_window_without_a_step_has_no_answer() {
    let at = RangeQuery::new(30 * S, 30 * S, 1);
    for expr in ["x", "sum(x)", "vector(1)"] {
        let query = format!("count_over_time({expr}[20s:1m])");
        assert!(range(&source(), &query, at).is_empty(), "{query}");
        let query = format!("absent_over_time({expr}[20s:1m])");
        assert_eq!(range(&source(), &query, at).len(), 1, "{query}");
    }
}

/// `start()` and `end()` are the query's, not the subquery's.
#[test]
fn start_and_end_are_those_of_the_query_at_any_depth() {
    let at = RangeQuery::new(4 * M, 9 * M, 30 * S);
    for (named, literal) in [
        ("x @ start()", "x @ 240"),
        ("x @ end()", "x @ 540"),
        (
            "sum_over_time(x[1m:20s] @ end())",
            "sum_over_time(x[1m:20s] @ 540)",
        ),
    ] {
        let got = range(&source(), &format!("sum_over_time(({named})[2m:15s])"), at);
        let want = range(
            &source(),
            &format!("sum_over_time(({literal})[2m:15s])"),
            at,
        );
        assert!(!want.is_empty());
        assert_eq!(got, want, "{named}");
    }
}

#[test]
fn the_step_left_out_is_an_option_of_the_engine() {
    let at = RangeQuery::new(8 * M, 8 * M, 1);
    let count = |options: EngineOptions, query| {
        let engine = Engine::blocking_with_options(options).unwrap();
        let batches = engine.range_query(&source(), query, &at)?;
        Ok::<_, EngineError>(series::decode(&batches).unwrap()[0].values()[0])
    };
    let every = |interval| EngineOptions::new().with_no_step_subquery_interval(interval);
    let query = "count_over_time(vector(1)[6m:])";
    assert_eq!(count(EngineOptions::new(), query).unwrap(), 6.0);
    let step = Duration::from_secs(30);
    assert_eq!(count(every(step), query).unwrap(), 12.0);
    // The step the query names wins.
    let named = "count_over_time(vector(1)[6m:2m])";
    assert_eq!(count(every(step), named).unwrap(), 3.0);
    let err = count(every(Duration::ZERO), query).unwrap_err();
    assert!(err.to_string().contains("at least 1ms"), "{err}");
    assert_eq!(count(every(Duration::ZERO), named).unwrap(), 3.0);
}

#[test]
fn a_subquery_with_too_many_steps_is_refused() {
    let at = RangeQuery::new(0, 0, 1);
    let run = |query| engine().range_query(&source(), query, &at);
    assert!(run("count_over_time(vector(1)[999999ms:1ms])").is_ok());
    let err = run("count_over_time(vector(1)[1000001ms:1ms])").unwrap_err();
    assert!(matches!(&err, EngineError::Query(m) if m.contains("1000001 steps")));
    // The grid of the inner one covers the outer one.
    let err = run("count_over_time(max_over_time(x[1m:1ms])[1h:1m])").unwrap_err();
    assert!(matches!(&err, EngineError::Query(m) if m.contains("steps")));
}

#[test]
fn what_a_subquery_cannot_be_over_is_refused_in_upstreams_words() {
    for (query, got) in [
        ("rate(x[5m][5m:1m])", "matrix"),
        ("rate((1 + 1)[5m:1m])", "scalar"),
        ("rate(time()[5m:1m])", "scalar"),
    ] {
        let err = engine()
            .range_query(&source(), query, &RangeQuery::new(0, 0, 1))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("subquery is only allowed on instant vector, got {got} instead"),
            "{query}"
        );
    }
}

/// A gap of the expression inside is still named, not answered around.
#[test]
fn a_scalar_that_moves_between_the_steps_of_the_subquery_is_a_gap() {
    let run = |query| engine().range_query(&source(), query, &RangeQuery::new(M, M, 1));
    let err = run("sum_over_time((x + time())[5m:1m])").unwrap_err();
    assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
    // One step inside, so nothing moves.
    assert!(run("sum_over_time((x + time())[1m:1m])").is_ok());
}

fn names(delayed: bool, query: &str) -> Result<Vec<String>, EngineError> {
    let load: Vec<_> = [r#"a_total{pod="p"} 0+1x40"#, r#"b_total{pod="p"} 0+2x40"#]
        .iter()
        .map(|l| promql_parser::parse_series_desc(l).unwrap())
        .collect();
    let source = MemorySeriesSource::from_descriptions(&load, 30.0);
    let options = EngineOptions::new().with_delayed_name_removal(delayed);
    let engine = Engine::blocking_with_options(options).unwrap();
    let batches = engine.range_query(&source, query, &RangeQuery::new(10 * M, 10 * M, 1))?;
    let series = series::decode(&batches).unwrap();
    Ok(series
        .iter()
        .map(|s| format!("{}={}", s.label("__name__"), s.values()[0]))
        .collect())
}

#[test]
fn the_name_is_dropped_by_the_function_or_by_the_expression() {
    for delayed in [false, true] {
        let names = |query| names(delayed, query).unwrap();
        assert_eq!(names("last_over_time(a_total[5m:1m])"), ["a_total=20"]);
        assert_eq!(names("sum_over_time(a_total[2m:1m])"), ["=38"]);
        // Dropped inside, and a function that keeps names does not undo it.
        assert_eq!(names("last_over_time(abs(a_total)[5m:1m])"), ["=20"]);
    }
}

/// With delayed name removal two series that differ in their name alone are
/// two series under the function, as they are upstream; without it they
/// collide inside the subquery.
#[test]
fn series_that_differ_in_their_name_stay_apart_only_under_delayed_removal() {
    let both = r#"abs({__name__=~"._total"})[5m:1m]"#;
    let count = format!("count(last_over_time({both}))");
    assert_eq!(names(true, &count).unwrap(), ["=2"]);
    // The mark comes out with them: grouped by name, both lose it at the end.
    let by_name = format!("sum by (__name__) (last_over_time({both}))");
    assert_eq!(names(true, &format!("count({by_name})")).unwrap(), ["=2"]);
    assert!(names(true, &by_name).is_err());
    for (delayed, query) in [(false, count), (true, format!("last_over_time({both})"))] {
        let err = names(delayed, &query).unwrap_err();
        assert!(matches!(&err, EngineError::Query(m) if m.contains("same labelset")));
    }
}

/// Steps of one series can come from both sides of `or`, one of which drops the
/// name. The first step decides, as `rangeEval` starts the series with it. The
/// answers are those of Prometheus.
#[test]
fn the_first_step_of_a_series_says_whether_its_name_is_dropped() {
    let load = [
        "x 1",
        "h {{schema:0 sum:1 count:1 buckets:[1]}}",
        "m 1 {{schema:0 sum:1 count:1 buckets:[1]}}",
    ]
    .map(|l| promql_parser::parse_series_desc(l).unwrap());
    let source = MemorySeriesSource::from_descriptions(&load, 60.0);
    let options = EngineOptions::new().with_delayed_name_removal(true);
    let engine = Engine::blocking_with_options(options).unwrap();
    for (query, name) in [
        ("last_over_time((x or abs(x offset 1m))[2m:1m])", "x"),
        ("last_over_time((abs(x) or (x offset 1m))[2m:1m])", ""),
        ("last_over_time((h or (h offset 1m) * 2)[2m:1m])", "h"),
        ("last_over_time(((h * 2) or (h offset 1m))[2m:1m])", ""),
        // The first step is a float, the second a histogram, and the reverse.
        (
            "last_over_time((((m @ 0) and on() (vector(time()) == 0)) or (m @ 60) * 2)[2m:1m])",
            "m",
        ),
        (
            "last_over_time((((m @ 60) * 2 and on() (vector(time()) == 0)) or (m @ 0))[2m:1m])",
            "",
        ),
    ] {
        let at = RangeQuery {
            lookback_ms: S,
            ..RangeQuery::new(M, M, 1)
        };
        let batches = engine.range_query(&source, query, &at);
        let series = series::decode(&batches.unwrap()).unwrap();
        let names: Vec<_> = series.iter().map(|s| s.label("__name__")).collect();
        assert_eq!(names, [name], "{query}");
    }
}

/// Upstream drops what is below the millisecond, where it rounds a duration to
/// the nanosecond first. The answers are those of Prometheus.
#[test]
fn a_part_of_a_millisecond_is_dropped() {
    let at = |query: &str| {
        let batches = engine().range_query(&source(), query, &RangeQuery::new(0, 0, 1));
        let batches = batches.unwrap_or_else(|e| panic!("{query}: {e}"));
        let series = series::decode(&batches).unwrap();
        series.first().map(|s| s.values()[0])
    };
    for (window, count) in [
        ("5ms:0.0015", Some(5.)),
        ("0.0055:0.001", Some(5.)),
        ("0.0045:0.001", Some(4.)),
        ("0.0005:1ms", None),
        // No step at all, so the default one.
        ("5m:0.0000000001", Some(5.)),
    ] {
        let query = format!("count_over_time(vector(1)[{window}])");
        assert_eq!(at(&query), count, "{query}");
    }
    // Those of a selector too. The samples are a millisecond apart.
    let y = [promql_parser::parse_series_desc("y 0+1x20").unwrap()];
    let y = MemorySeriesSource::from_descriptions(&y, 0.001);
    for (query, value) in [
        ("count_over_time(y[0.0055])", Some(5.)),
        ("count_over_time(y[0.0045])", Some(4.)),
        ("count_over_time(y[0.0005])", None),
        ("y offset 0.0015", Some(9.)),
        ("y offset -0.0015", Some(11.)),
        ("last_over_time(y[2ms] offset 0.0025)", Some(8.)),
    ] {
        let batches = engine().range_query(&y, query, &RangeQuery::new(10, 10, 1));
        let series = series::decode(&batches.unwrap()).unwrap();
        assert_eq!(series.first().map(|s| s.values()[0]), value, "{query}");
    }
    for (offset, time) in [
        ("0.0015", -0.001),
        ("-0.0015", 0.001),
        ("0.00099", 0.),
        ("0.0009999999", -0.001),
        ("30d5ms", -2592000.005),
        ("2592000.004999999", -2592000.004),
    ] {
        let query = format!("last_over_time(vector(time())[1ms:1ms] offset {offset})");
        assert_eq!(at(&query), Some(time), "{query}");
    }
}

/// Under `@` upstream has the offset from the start of the query, or of the
/// subquery around, and drops the part of a millisecond only then. So the answer
/// depends on when the query runs. The answers are those of Prometheus over its
/// TSDB.
#[test]
fn a_part_of_a_millisecond_is_dropped_after_the_at_modifier() {
    let x = Series::new(
        &[("__name__", "x")],
        (-20..=40).collect(),
        (-20..=40).map(f64::from).collect(),
    );
    let x = MemorySeriesSource::try_new(vec![x.unwrap()]).unwrap();
    for (query, at_0, at_5) in [
        ("x @ 0.001 offset 0.0005", Some(0.), Some(1.)),
        ("x @ 0.009 offset -0.0025", Some(11.), Some(11.)),
        (
            "last_over_time(x[3ms] @ 0.001 offset 0.0005)",
            Some(0.),
            Some(1.),
        ),
        (
            "sum_over_time(x[2ms] @ 0.005 offset 0.0025)",
            Some(2.),
            Some(5.),
        ),
        (
            "last_over_time(x[4ms:1ms] @ 0.001 offset 0.0005)",
            Some(0.),
            Some(1.),
        ),
        (
            "sum_over_time(x[4ms:3ms] @ 0.005 offset -0.0005)",
            Some(3.),
            Some(3.),
        ),
        (
            "sum_over_time(x[4ms:3ms] @ 0.005 offset 0.002)",
            Some(3.),
            Some(3.),
        ),
        (
            "sum_over_time((x @ 0.001 offset 0.0005)[3ms:1ms])",
            Some(0.),
            Some(3.),
        ),
    ] {
        for (at, value) in [(0, at_0), (5, at_5)] {
            let batches = engine().range_query(&x, query, &RangeQuery::new(at, at, 1));
            let series = series::decode(&batches.unwrap()).unwrap();
            let got = series.first().map(|s| s.values()[0]);
            assert_eq!(got, value, "{query} at {at}");
        }
    }
}

/// Upstream makes the offset under `@` anew for each subquery around, but not
/// where its grid starts with the one around it. And whatever the offset, its
/// storage holds back what is outside the range of the offset as written. The
/// answers are those of Prometheus over its TSDB.
#[test]
fn an_offset_under_at_is_upstreams_in_a_grid_that_starts_with_its_parent() {
    let x = |step: i64| {
        let ts: Vec<_> = (-200..=200).map(|t| t * step).collect();
        let vs = ts.iter().map(|t| (t / step) as f64).collect();
        let x = Series::new(&[("__name__", "x")], ts, vs);
        MemorySeriesSource::try_new(vec![x.unwrap()]).unwrap()
    };
    let (fine, minutes) = (x(1), x(M));
    for (source, query, at, end, want) in [
        (&fine, "x @ 0.001 offset -0.0005", 0, 0, vec![1.]),
        // From 5ms the offset is 3.5ms, so 3ms: that is the sample at 2ms, but the
        // storage gives none after 1ms.
        (&fine, "x @ 0.001 offset -0.0005", 5, 5, vec![1.]),
        (
            &fine,
            "last_over_time((x @ 0.002)[2ms:1ms] offset -1ms)",
            5,
            5,
            vec![1.],
        ),
        (
            &fine,
            "last_over_time((x @ 0.001 offset 0.0005)[1ms:1ms] offset 0.0005)",
            0,
            0,
            vec![1.],
        ),
        // No part of a millisecond is needed. These grids start at 0 too, so the
        // offset of the subquery moves what `@` says, 7m, back to 3m and to 6m.
        (
            &minutes,
            "last_over_time((x @ 420)[5m:1m] offset -4m)",
            0,
            0,
            vec![3.],
        ),
        // 4, 5 and 6, and the storage has what is after 4m.
        (
            &minutes,
            "last_over_time((sum_over_time(x[3m] @ 420))[90s:1m] offset -1m)",
            0,
            2 * M,
            vec![11.; 3],
        ),
        // The grid inside is at 5m and 6m, but its window ends at 7m.
        (
            &minutes,
            "last_over_time((sum_over_time(x[2m:1m] @ 420))[90s:1m] offset -1m)",
            0,
            0,
            vec![6.],
        ),
        // This grid starts before 0: 5, 6 and 7.
        (
            &minutes,
            "last_over_time((sum_over_time(x[3m] @ 420))[150s:1m] offset -1m)",
            0,
            0,
            vec![18.],
        ),
    ] {
        let batches = engine().range_query(source, query, &RangeQuery::new(at, end, M));
        let series = series::decode(&batches.unwrap()).unwrap();
        let got = series.first().map_or(vec![], |s| s.values().to_vec());
        assert_eq!(got, want, "{query} at {at}");
    }
    // The storage holds back histograms too: 5m and 6m are left of three.
    let h = [promql_parser::parse_series_desc("h {{count:1}}x20").unwrap()];
    let h = MemorySeriesSource::from_descriptions(&h, 60.);
    let query = "last_over_time((count_over_time(h[3m] @ 420))[90s:1m] offset -1m)";
    let batches = engine().range_query(&h, query, &RangeQuery::new(0, 0, M));
    let series = series::decode(&batches.unwrap()).unwrap();
    assert_eq!(series[0].values(), [2.]);
}

/// The rows of a subquery are in one block and one series each, so nothing
/// sorts them on the way to the evaluator.
#[test]
fn the_rows_reach_the_evaluator_without_a_sort() {
    let execution = ExecutionOptions::new()
        .with_target_partitions(NonZeroUsize::new(4).unwrap())
        .with_batch_size(NonZeroUsize::new(1).unwrap());
    let engine = Engine::with_options(EngineOptions::new().with_execution_options(execution));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (_, source) = layouts().pop().unwrap();
    let at = RangeQuery::new(0, 9 * M, M);
    let query = "sum_over_time(x[3m:20s])";
    let prepared = rt.block_on(engine.prepare_async(&source, query, &at));
    let prepared = prepared.unwrap();
    let plan = explain_physical_plan(prepared.physical_plan().as_ref());
    assert!(!plan.contains("Sort"), "{plan}");
    // The prepared query answers the same each time, a row a batch too.
    for _ in 0..2 {
        let batches = rt.block_on(engine.execute_async(&prepared)).unwrap();
        let got = answer(&series::decode(&batches).unwrap());
        assert_eq!(got, range(&self::source(), query, at));
    }
}
