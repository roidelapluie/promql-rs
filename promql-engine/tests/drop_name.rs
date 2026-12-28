//! Delayed `__name__` removal end to end: each operator either marks a
//! series or keeps its mark, and only the result drops the metadata labels.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use promql_engine::{Engine, EngineOptions, InstantResult, MemorySeriesSource, RangeQuery};

const AT_MS: i64 = 600_000;

fn source() -> Arc<MemorySeriesSource> {
    let lines = [
        r#"x{__type__="counter", a="1"} 0+10x10"#,
        r#"x{__type__="counter", a="2"} 0+30x10"#,
        r#"y{a="3"} 0+20x10"#,
        // One sample in the window: `rate` answers nothing for it.
        r#"z{a="1"} _x9 5"#,
        r#"z{a="2"} 0+60x10"#,
    ];
    let descriptions: Vec<_> = lines
        .iter()
        .map(|line| promql_parser::parse_series_desc(line).expect("series line parses"))
        .collect();
    Arc::new(MemorySeriesSource::from_descriptions(&descriptions, 60.0))
}

fn engine(delayed_name_removal: bool) -> Engine {
    Engine::blocking_with_options(
        EngineOptions::new().with_delayed_name_removal(delayed_name_removal),
    )
    .unwrap()
}

type Labels = Vec<(String, String)>;

fn labels(pairs: &[(&str, &str)]) -> Labels {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn vector(query: &str) -> Vec<(Labels, f64)> {
    let batches = engine(true)
        .range_query(
            source().as_ref(),
            query,
            &RangeQuery::new(AT_MS, AT_MS, 60_000),
        )
        .unwrap_or_else(|e| panic!("{query}: {e}"));
    let mut rows: Vec<(Labels, f64)> = promql_engine::series::decode(&batches)
        .expect("the canonical shape decodes")
        .iter()
        .map(|s| {
            let labels: Labels = s
                .labels()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            (labels, s.values()[0])
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

fn label_sets(query: &str) -> Vec<Labels> {
    vector(query)
        .into_iter()
        .map(|(labels, _)| labels)
        .collect()
}

/// `label_replace` copying the name into `n` shows whether it was still
/// there to read.
fn name_read_above(inner: &str) -> Vec<Labels> {
    label_sets(&format!(
        r#"label_replace({inner}, "n", "$1", "__name__", "(.+)")"#
    ))
}

#[test]
fn every_name_dropping_operator_keeps_the_name_readable_above_it() {
    let read = vec![labels(&[("a", "1"), ("n", "x")])];
    for inner in [
        r#"rate(x{a="1"}[5m])"#,
        r#"abs(x{a="1"})"#,
        r#"-x{a="1"}"#,
        r#"x{a="1"} * 2"#,
        r#"timestamp(x{a="1"})"#,
        r#"x{a="1"} == bool x{a="1"}"#,
    ] {
        assert_eq!(name_read_above(inner), read, "{inner}");
    }
}

#[test]
fn the_result_drops_the_type_and_unit_with_the_name() {
    assert_eq!(label_sets(r#"-x{a="1"}"#), [labels(&[("a", "1")])]);
}

#[test]
fn vector_arithmetic_drops_the_metadata_at_once() {
    assert_eq!(
        name_read_above(r#"x{a="1"} + x{a="1"}"#),
        [labels(&[("a", "1")])]
    );
}

/// `VectorBinop` answers `DropName: returnBool`, so a filter keeps even a
/// name its operand had marked.
#[test]
fn a_comparison_between_vectors_clears_the_mark() {
    assert_eq!(
        label_sets(r#"rate(x{a="1"}[5m]) >= rate(x{a="1"}[5m])"#),
        [labels(&[
            ("__name__", "x"),
            ("__type__", "counter"),
            ("a", "1")
        ])]
    );
    assert_eq!(
        label_sets(r#"x{a="1"} == bool x{a="1"}"#),
        [labels(&[("a", "1")])]
    );
}

#[test]
fn the_mark_is_not_part_of_the_match_signature() {
    assert_eq!(
        vector(r#"rate(x{a="1"}[5m]) * x{a="1"}"#),
        [(labels(&[("a", "1")]), 10.0 / 60.0 * 100.0)]
    );
    // `or` needs the mark per row, as its sides differ; the right-hand
    // `x{a="1"}` matches the left and is dropped.
    assert_eq!(
        label_sets(r#"rate(x{a="1"}[5m]) or x{a="1"}"#),
        [labels(&[("a", "1")])]
    );
    assert_eq!(
        label_sets(r#"rate(x{a="1"}[5m]) or y"#),
        [
            labels(&[("__name__", "y"), ("a", "3")]),
            labels(&[("a", "1")])
        ]
    );
}

#[test]
fn an_aggregation_by_name_drops_a_marked_group_name() {
    assert_eq!(label_sets(r#"sum by (__name__) (rate(x[5m]))"#), [vec![]]);
}

/// A `by` without metadata lets a marking call drop the name at once, but
/// only if nothing between them reads it.
#[test]
fn a_grouping_without_the_name_still_lets_a_rewrite_read_it() {
    assert_eq!(
        label_sets(r#"sum by (a) (label_replace(rate(x[5m]), "a", "$1", "__name__", "(.+)"))"#),
        [labels(&[("a", "x")])]
    );
    assert_eq!(
        label_sets(r#"sum by (a) (abs(rate(x[5m])))"#),
        [labels(&[("a", "1")]), labels(&[("a", "2")])]
    );
}

#[test]
fn an_aggregation_by_name_drops_the_name_if_any_member_is_marked() {
    assert_eq!(
        label_sets(r#"sum by (__name__) (x{a="1"} or rate(x{a="2"}[5m]))"#),
        [vec![]]
    );
}

/// `z{a="1"}` has no rate and so is not in the group at the step; only
/// the renamed, unmarked `z{a="2"}` is.
#[test]
fn a_member_with_no_sample_does_not_mark_its_group() {
    assert_eq!(
        label_sets(r#"sum by (__name__) (label_replace(rate(z[5m]), "__name__", "z", "a", "2"))"#),
        [labels(&[("__name__", "z")])]
    );
}

#[test]
fn an_aggregation_without_drops_a_marked_type() {
    assert_eq!(label_sets(r#"sum without (a) (rate(x[5m]))"#), [vec![]]);
    assert_eq!(
        label_sets(r#"sum without (a) (rate(x[5m]) or x{a="9"})"#),
        [vec![]]
    );
}

#[test]
fn writing_the_name_keeps_it_where_the_regex_matched() {
    assert_eq!(
        label_sets(r#"label_replace(rate(x{a="1"}[5m]), "__name__", "$1", "__name__", "(.+)")"#),
        [labels(&[
            ("__name__", "x"),
            ("__type__", "counter"),
            ("a", "1")
        ])]
    );
    assert_eq!(
        label_sets(r#"label_replace(rate(x{a="1"}[5m]), "__name__", "w", "a", "nomatch")"#),
        [labels(&[("a", "1")])]
    );
    assert_eq!(
        label_sets(r#"label_join(rate(x{a="1"}[5m]), "__name__", "_", "__name__", "a")"#),
        [labels(&[
            ("__name__", "x_1"),
            ("__type__", "counter"),
            ("a", "1")
        ])]
    );
}

#[test]
fn a_root_sort_still_orders_the_result() {
    let result = engine(true)
        .instant_query(
            source().as_ref(),
            r#"sort_desc(rate({__name__=~"x|y"}[5m]))"#,
            AT_MS,
        )
        .unwrap();
    let InstantResult::Vector(batches) = result else {
        panic!("expected a vector");
    };
    let order: Vec<String> = promql_engine::series::decode(&batches)
        .unwrap()
        .iter()
        .map(|s| s.label("a").to_string())
        .collect();
    assert_eq!(order, ["2", "3", "1"]);
}

/// A nested sort orders nothing, and a label added below it and read above
/// it used to fail DataFusion's `push_down_leaf_projections`.
#[test]
fn a_label_added_under_a_nested_sort_is_readable_above_it() {
    assert_eq!(
        label_sets(r#"sort_desc(rate(x{a="1"}[5m])) > 0"#),
        [labels(&[("a", "1")])]
    );
    assert_eq!(
        label_sets(
            r#"label_replace(sort_desc(label_replace(y, "n", "v", "a", ".*")), "m", "$1", "n", "(.+)")"#
        ),
        [labels(&[
            ("__name__", "y"),
            ("a", "3"),
            ("m", "v"),
            ("n", "v")
        ])]
    );
}

/// Upstream keeps a group per name and drops the names last, so two names
/// collide; dropping them first would quietly sum both into one series.
#[test]
fn an_aggregation_by_name_keeps_a_group_per_name_until_the_result() {
    let error = engine(true)
        .instant_query(
            source().as_ref(),
            r#"sum by (__name__) (rate({__name__=~"x|z"}[5m]))"#,
            AT_MS,
        )
        .expect_err("two groups collide once their names go");
    assert!(error.to_string().contains("same labelset"), "{error}");
}

/// Arithmetic drops its operands' metadata itself, so an operand keeps its
/// mark only for the labels the match reads: `on` and `group_left`.
#[test]
fn arithmetic_keeps_the_mark_for_what_it_matches_on() {
    assert_eq!(
        label_sets(r#"rate(x{a="1"}[5m]) + on(__name__, a) x{a="1"}"#),
        [labels(&[("a", "1")])]
    );
    assert_eq!(
        label_sets(r#"x{a="1"} * on(a) group_left(__name__) rate(x{a="1"}[5m])"#),
        [labels(&[("__name__", "x"), ("a", "1")])]
    );
}

/// `without` groups on none of `__name__`, `__type__` and `__unit__`, as
/// Prometheus does. `x` and `z` differ only in `__name__` and `__type__`.
/// So they sum into one series.
#[test]
fn an_aggregation_without_groups_on_no_metadata_label() {
    let rows = vector(r#"sum without (a) (rate({__name__=~"x|z"}[5m]))"#);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].0, labels(&[]));
    // The rates of `x{a="1"}`, `x{a="2"}` and `z{a="2"}`: Prometheus answers
    // 5/3. The order of the sum can move the last bit.
    assert!((rows[0].1 - 5.0 / 3.0).abs() < 1e-12, "{rows:?}");
}

/// `ignoring` leaves `__name__`, `__type__` and `__unit__` out of the
/// match signature, as Prometheus does. A match with neither `on` nor
/// `ignoring` uses the same signature. So each `x`, which has `__type__`,
/// matches the `z` with the same `a`, which has none.
#[test]
fn ignoring_matches_on_no_metadata_label() {
    for query in ["x + z", "x + ignoring() z"] {
        assert_eq!(
            vector(query),
            [
                (labels(&[("a", "1")]), 105.0),
                (labels(&[("a", "2")]), 900.0)
            ],
            "{query}"
        );
    }
}

/// Upstream's `EnableDelayedNameRemoval` is off by default: `abs` drops the
/// name at once, so nothing is left to match on it.
#[test]
fn name_removal_is_delayed_only_when_the_option_is_on() {
    let rows = |delayed| {
        let batches = engine(delayed)
            .range_query(
                source().as_ref(),
                r#"abs(x{a="1"}) and on (__name__) x{a="1"}"#,
                &RangeQuery::new(AT_MS, AT_MS, 60_000),
            )
            .unwrap();
        promql_engine::series::decode(&batches).unwrap().len()
    };
    assert_eq!(rows(false), 0);
    assert_eq!(rows(true), 1);
    assert_eq!(
        Engine::blocking()
            .unwrap()
            .range_query(
                source().as_ref(),
                r#"x{a="1"} == bool x{a="1"}"#,
                &RangeQuery::new(AT_MS, AT_MS, 60_000),
            )
            .map(
                |batches| promql_engine::series::decode(&batches).unwrap()[0]
                    .label("__type__")
                    .to_string()
            )
            .unwrap(),
        ""
    );
}

/// Which series is chosen does not depend on who reads its name afterwards.
/// `a{pod="z"}` comes before `b{pod="a"}` with the name and after it without.
#[test]
fn a_tie_is_resolved_by_the_name_whatever_reads_the_result() {
    let lines = [r#"b{pod="a"} -1"#, r#"a{pod="z"} -1"#];
    let descriptions: Vec<_> = lines
        .iter()
        .map(|line| promql_parser::parse_series_desc(line).unwrap())
        .collect();
    let source = MemorySeriesSource::from_descriptions(&descriptions, 60.0);
    let parser = promql_parser::ParserOptions::new().with_experimental_functions(true);
    let options = EngineOptions::new()
        .with_parser_options(parser)
        .with_delayed_name_removal(true);
    let engine = Engine::blocking_with_options(options).unwrap();
    let pods = |query: &str| -> Vec<String> {
        let range = RangeQuery::new(0, 0, 60_000);
        let batches = engine
            .range_query(&source, query, &range)
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let series = promql_engine::series::decode(&batches).unwrap();
        assert!(series.iter().all(|s| s.label("__name__").is_empty()));
        let mut pods: Vec<_> = series.iter().map(|s| s.label("pod").to_owned()).collect();
        pods.sort();
        pods
    };
    let selector = r#"abs({__name__=~"a|b"})"#;
    let above = |inner: &str| {
        [
            inner.to_owned(),
            format!("{inner} * 1"),
            format!("sum by (pod) ({inner})"),
            format!("sum by (pod, __name__) ({inner})"),
            format!(r#"label_replace({inner}, "n", "$1", "__name__", "(.+)")"#),
        ]
    };
    for op in ["topk", "bottomk", "limitk"] {
        for query in above(&format!("{op}(1, {selector})")) {
            assert_eq!(pods(&query), ["z"], "{query}");
        }
    }
    // The hash takes the name in as well. Some ratio tells the two apart.
    for tenth in 1..10 {
        let queries = above(&format!("limit_ratio(0.{tenth}, {selector})"));
        let first = pods(&queries[0]);
        for query in &queries {
            assert_eq!(pods(query), first, "{query}");
        }
    }
}

/// A mark on some rows and not on others is no label: equal values are in the
/// order of the labels a series has.
#[test]
fn a_mark_does_not_order_an_instant_answer() {
    let lines = [r#"x{pod="a"} 1"#, r#"x{pod="z"} 1"#];
    let descriptions: Vec<_> = lines
        .iter()
        .map(|line| promql_parser::parse_series_desc(line).unwrap())
        .collect();
    let source = MemorySeriesSource::from_descriptions(&descriptions, 60.0);
    let parser = promql_parser::ParserOptions::new().with_experimental_functions(true);
    let options = EngineOptions::new()
        .with_parser_options(parser)
        .with_delayed_name_removal(true);
    let engine = Engine::with_options(options);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let pods = |query: &str| -> Vec<String> {
        let result = runtime
            .block_on(engine.instant_query_async(&source, query, 0))
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let InstantResult::Vector(batches) = result else {
            panic!("{query} is not a vector")
        };
        let series = promql_engine::series::decode(&batches).unwrap();
        series.iter().map(|s| s.label("pod").to_owned()).collect()
    };
    for (marked, plain) in [("a", "z"), ("z", "a")] {
        let input = format!(r#"abs(x{{pod="{marked}"}}) or x{{pod="{plain}"}}"#);
        for query in [
            format!("topk(2, {input})"),
            format!("bottomk(2, {input})"),
            // Its last key is the whole label set too.
            format!(r#"sort_by_label({input}, "none")"#),
        ] {
            assert_eq!(pods(&query), ["a", "z"], "{query}");
        }
    }
}

/// The series over eleven steps, each with the minutes it has a sample at.
/// The expected answers are those of Prometheus's engine at ccdfcea8.
fn series(query: &str) -> Vec<(Labels, Vec<i64>)> {
    let lines = [
        r#"x{a="q"} 1 2 3 stale stale 6"#,
        r#"x{a="r"} 1 2 3 4 5 6"#,
        r#"long{a="q"} 1 2 3 4 stale"#,
        r#"long{a="r"} 1 2 stale"#,
        r#"early{a="q"} 1 2 stale"#,
        r#"early{a="r"} _x5 5 6 7 stale"#,
        r#"late{a="q"} _x5 5 6 7 stale"#,
        r#"late{a="r"} 1 2 stale"#,
        r#"h{a="q"} {{sum:1 count:1}} {{sum:2 count:1}} stale"#,
        r#"early_h{a="q"} {{sum:1 count:1}}x1 stale"#,
        r#"early_h{a="r"} _x5 {{sum:5 count:1}}x1 stale"#,
        r#"late_h{a="q"} _x5 {{sum:5 count:1}}x1 stale"#,
        r#"late_h{a="r"} {{sum:1 count:1}}x1 stale"#,
        r#"one{a="q"} {{sum:1 count:1}}x1 stale"#,
        r#"two{a="q"} _x5 {{sum:5 count:1}}x1 stale"#,
        r#"t{__type__="counter", a="q"} 1 2 stale"#,
        r#"t{__type__="counter", a="r"} _x5 5 6 7 stale"#,
    ];
    let descriptions: Vec<_> = lines
        .iter()
        .map(|line| promql_parser::parse_series_desc(line).expect("series line parses"))
        .collect();
    let whole = MemorySeriesSource::from_descriptions(&descriptions, 60.0);
    let blocks = MemorySeriesSource::from_descriptions(&descriptions, 60.0)
        .blocks(NonZeroU64::new(120_000).unwrap());
    let [whole, blocks] = [whole, blocks].map(|source| {
        let batches = engine(true)
            .range_query(&source, query, &RangeQuery::new(0, AT_MS, 60_000))
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        // A series is a row per block.
        let mut series: BTreeMap<Labels, Vec<i64>> = BTreeMap::new();
        for s in promql_engine::series::decode(&batches).expect("the canonical shape decodes") {
            let labels = s
                .labels()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            let minutes = series.entry(labels).or_default();
            minutes.extend(s.timestamps().iter().map(|t| t / 60_000));
            minutes.extend(s.histograms().iter().map(|(t, _)| t / 60_000));
            minutes.sort();
        }
        series.into_iter().collect::<Vec<_>>()
    });
    assert_eq!(whole, blocks, "{query}");
    whole
}

/// The two sides give one series, named by the sample that starts it.
#[test]
fn or_answers_one_series_for_labels_both_sides_have() {
    let x = |a, minutes: &[i64]| (labels(&[("__name__", "x"), ("a", a)]), minutes.to_vec());
    assert_eq!(
        series("x or abs(x offset 1m)"),
        [
            x("q", &[0, 1, 2, 3, 5, 6, 7, 8, 9, 10]),
            x("r", &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        ]
    );
    // The marked side starts it here.
    assert_eq!(
        series(r#"abs(long{a="r"}) or long"#),
        [
            (
                labels(&[("__name__", "long"), ("a", "q")]),
                vec![0, 1, 2, 3]
            ),
            (labels(&[("a", "r")]), vec![0, 1]),
        ]
    );
    assert_eq!(
        series(r#"abs(early{a="q"}) or early{a="q"} offset 1m"#),
        [(labels(&[("a", "q")]), vec![0, 1, 2])]
    );
    assert_eq!(
        series("h or (h offset 1m) * 2"),
        [(labels(&[("__name__", "h"), ("a", "q")]), vec![0, 1, 2])]
    );
    assert_eq!(
        series("count by (__name__) (x or abs(x offset 1m))"),
        [(labels(&[("__name__", "x")]), (0..=10).collect::<Vec<i64>>())]
    );
}

/// The mark is that of the last step the group answers.
#[test]
fn an_aggregation_by_name_takes_the_mark_of_its_last_step() {
    let named = |name| labels(&[("__name__", name)]);
    for (query, expected) in [
        (
            r#"sum by (__name__) (long{a="q"} or abs(long{a="r"}))"#,
            named("long"),
        ),
        (
            r#"sum by (__name__) (abs(long{a="q"}) or long{a="r"})"#,
            vec![],
        ),
        (
            r#"sum by (__name__) (early{a="q"} or abs(early{a="r"}))"#,
            vec![],
        ),
        (
            r#"sum by (__name__) (abs(early{a="q"}) or early{a="r"})"#,
            named("early"),
        ),
        (
            r#"count by (__name__) (early_h{a="q"} * 1 or early_h{a="r"})"#,
            named("early_h"),
        ),
        // The members come in one block each.
        (
            r#"sum by (__type__) (label_replace(sum by (__type__, a) (abs(t)), "__name__", "n", "a", "q"))"#,
            vec![],
        ),
        (
            r#"sum by (__type__) (label_replace(sum by (__type__, a) (abs(t)), "__name__", "n", "a", "r"))"#,
            labels(&[("__type__", "counter")]),
        ),
        (
            r#"count by (__name__) (early_h{a="q"} or early_h{a="r"} * 1)"#,
            vec![],
        ),
    ] {
        let answer = series(query);
        assert_eq!(answer.len(), 1, "{query}: {answer:?}");
        assert_eq!(answer[0].0, expected, "{query}");
    }
}

/// `label_replace` merges series that take turns under one label set. The first
/// series names the result, not the one with the earliest sample. Here that is
/// the first by its labels; Prometheus takes them as its storage has them, and
/// after `or` in no set order. The answers are those for sorted series.
#[test]
fn a_relabel_takes_the_mark_of_the_first_series() {
    for (name, keeps) in [
        ("early_h", "q"),
        ("late_h", "q"),
        ("early_h", "r"),
        ("late_h", "r"),
    ] {
        let named = format!(
            r#"label_replace(sum_over_time({name}[1m]), "__name__", "{name}", "a", "{keeps}")"#
        );
        for query in [
            format!(r#"label_replace({named}, "a", "b", "", "")"#),
            format!(r#"label_join({named}, "a", "", "none")"#),
        ] {
            let answer = series(&query);
            assert_eq!(answer.len(), 1, "{query}: {answer:?}");
            let has_name = answer[0].0.iter().any(|(label, _)| label == "__name__");
            assert_eq!(has_name, keeps == "q", "{query}");
        }
    }
    // `one` is the first, and only the series that the regex matches keeps its
    // name.
    let one_or_two = r#"sum_over_time({__name__=~"one|two"}[1m])"#;
    for (to, from, name) in [
        ("one", "two", vec![]),
        ("two", "one", vec![("__name__", "two")]),
    ] {
        let query =
            format!(r#"label_replace({one_or_two}, "__name__", "{to}", "__name__", "{from}")"#);
        let expected = labels(&[name, vec![("a", "q")]].concat());
        assert_eq!(series(&query), [(expected, vec![0, 1, 5, 6])], "{query}");
    }
    assert_eq!(
        series(r#"label_replace(h or (h offset 1m) * 2, "a", "b", "", "")"#),
        [(labels(&[("__name__", "h"), ("a", "b")]), vec![0, 1, 2])]
    );
}

/// Two metrics on one side of a set operator stay two series under a call that
/// drops their names, and fail the query only if the result has them both.
#[test]
fn a_set_operator_does_not_take_two_metrics_for_one_series() {
    let both = r#"abs({__name__=~"x|long", a="r"})"#;
    let two = |query: &str| {
        let answer = series(query);
        assert_eq!(answer.len(), 1, "{query}: {answer:?}");
        answer[0].1.clone()
    };
    for query in [
        format!("count by (a) ({both} and x) == 2"),
        format!("count by (a) ({both} unless early_h) == 2"),
        format!(r#"count by (a) ({both} or vector(1)) == 2"#),
        format!("count by (a) (h or {both}) == 2"),
    ] {
        assert_eq!(two(&query), [0, 1], "{query}");
    }
    let source = MemorySeriesSource::from_descriptions(
        &[r#"x{a="r"} 1"#, r#"long{a="r"} 1"#]
            .map(|line| promql_parser::parse_series_desc(line).unwrap()),
        60.0,
    );
    let error = engine(true)
        .range_query(
            &source,
            &format!("{both} and x"),
            &RangeQuery::new(0, 0, 60_000),
        )
        .unwrap_err();
    assert!(error.to_string().contains("same labelset"), "{error}");
}

/// The regex of a rename that reads no label the series have says the same of
/// all of them.
#[test]
fn a_rename_that_reads_no_label_names_all_or_none() {
    let t = ("__type__", "counter");
    for (src, regex, expected) in [
        ("", "", vec![("__name__", "w"), t, ("a", "1")]),
        ("missing", ".*", vec![("__name__", "w"), t, ("a", "1")]),
        ("", "nomatch", vec![("a", "1")]),
    ] {
        let query =
            format!(r#"label_replace(rate(x{{a="1"}}[5m]), "__name__", "w", "{src}", "{regex}")"#);
        assert_eq!(label_sets(&query), [labels(&expected)], "{query}");
    }
}

/// `label_join` gives two series one label set. Whatever their marks, `or` does
/// not answer two samples at one step.
#[test]
fn or_refuses_two_marks_at_one_step() {
    let source = MemorySeriesSource::from_descriptions(
        &[r#"x{a="q"} 1"#, r#"x{a="r"} 1"#, r#"y 1"#]
            .map(|line| promql_parser::parse_series_desc(line).unwrap()),
        60.0,
    );
    let query = r#"count(label_join(x{a="q"} or abs(x{a="r"}), "a", "") or y)"#;
    let error = engine(true)
        .range_query(&source, query, &RangeQuery::new(0, 0, 60_000))
        .unwrap_err();
    assert!(error.to_string().contains("same labelset"), "{error}");
}

/// The answer over `lines`, a series per label set, with the minutes that have a
/// float or a histogram. `block_ms` splits the source.
fn answer(
    lines: &[&str],
    query: &str,
    (end_min, block_ms): (i64, Option<u64>),
    delayed: bool,
) -> Result<Vec<(Labels, Vec<i64>)>, String> {
    let descriptions: Vec<_> = lines
        .iter()
        .map(|line| promql_parser::parse_series_desc(line).expect("series line parses"))
        .collect();
    let mut source = MemorySeriesSource::from_descriptions(&descriptions, 60.0);
    if let Some(ms) = block_ms {
        source = source.blocks(NonZeroU64::new(ms).unwrap());
    }
    let batches = engine(delayed)
        .range_query(
            &source,
            query,
            &RangeQuery::new(0, end_min * 60_000, 60_000),
        )
        .map_err(|e| e.to_string())?;
    let mut rows: Vec<_> = promql_engine::series::decode(&batches)
        .expect("the canonical shape decodes")
        .iter()
        .map(|s| {
            let names = s.labels().map(|(k, v)| (k.to_string(), v.to_string()));
            let floats = s.timestamps().iter().map(|t| t / 60_000);
            let minutes = floats.chain(s.histograms().iter().map(|(t, _)| t / 60_000));
            (names.collect(), minutes.collect())
        })
        .collect();
    rows.sort();
    Ok(rows)
}

/// `sum` has no answer for `q`, which has a float and a histogram, so `q` is not
/// there to be the first series of the relabel above.
#[test]
fn a_series_without_samples_does_not_name_a_relabel() {
    let lines = [
        r#"x{a="q", i="1"} 1"#,
        r#"x{a="q", i="2"} {{sum:1 count:1}}"#,
        r#"y{a="r"} {{sum:1 count:1}}"#,
    ];
    let query = r#"label_join(sum by (__name__, a) (x or label_replace(y, "__name__", "x", "", "") * 1), "a", "")"#;
    assert_eq!(
        answer(&lines, query, (0, None), true),
        Ok(vec![(vec![], vec![0])])
    );
}

/// The second block has a float and a histogram at its one step, so `sum` has no
/// answer there and the first block names the series.
#[test]
fn a_block_without_an_answer_does_not_name_an_aggregation() {
    let lines = [
        r#"t{__type__="counter", a="q"} 1 1"#,
        r#"t{__type__="counter", a="r"} _ {{sum:1 count:1}}"#,
    ];
    for t in ["sum by (__type__, a) (t * 1)", "t * 1"] {
        let query = format!(r#"sum by (__type__) (label_replace({t}, "__name__", "n", "a", "q"))"#);
        assert_eq!(
            answer(&lines, &query, (1, Some(60_000)), true),
            Ok(vec![(labels(&[("__type__", "counter")]), vec![0])]),
            "{query}"
        );
    }
}

/// An operand of `or` that answers nothing leaves the other as it is, whether
/// the store has its series or not.
#[test]
fn or_settles_the_marks_of_one_side_alone() {
    let lines = [
        r#"x{a="q"} 1 stale 1 stale"#,
        r#"x{a="r"} stale 1 stale 1"#,
        "y 1 1 1 1",
    ];
    let one = r#"label_join(label_replace(x * 1, "__name__", "x", "a", "q"), "a", "")"#;
    let named = Ok(vec![(labels(&[("__name__", "x")]), vec![0, 1, 2, 3])]);
    for query in [
        format!("{one} or y"),
        format!("{one} or absent_metric"),
        format!("absent_metric or {one}"),
        format!("{one} unless absent_metric"),
    ] {
        assert_eq!(answer(&lines, &query, (3, None), true), named, "{query}");
    }
}

/// With the option off, the reserved label is one like any other.
#[test]
fn a_query_that_writes_the_reserved_label_is_as_before_with_the_option_off() {
    let lines = [r#"x{a="q"} 1"#, r#"x{a="r"} 2"#, "y 3"];
    let query =
        r#"count(label_join(label_join(x, "__promql_drop_name__", "", "a"), "a", "") or y) == 2"#;
    assert_eq!(
        answer(&lines, query, (0, None), false),
        Ok(vec![(vec![], vec![0])])
    );
}

/// Series that differ in their type alone are two under a set operator, and a
/// name that only the query gives is known to both sides of `or`.
#[test]
fn a_set_operator_knows_a_series_by_all_its_metadata() {
    let lines = [r#"x{__type__="counter"} 1"#, r#"x{__type__="gauge"} 2"#];
    let two = Ok(vec![(vec![], vec![0])]);
    for query in [
        "count(abs(x) and vector(1)) == 2",
        "count(abs(x) unless absent_metric) == 2",
        "count(abs(-x) and vector(1)) == 2",
        "count(vector(1) or on (a) abs(x)) == 1",
    ] {
        assert_eq!(answer(&lines, query, (0, None), true), two, "{query}");
    }
    let named =
        |v: &str| format!(r#"label_replace(vector(time()) {v} 60, "__name__", "x", "", "")"#);
    assert_eq!(
        answer(
            &[],
            &format!("{} or abs({})", named("<"), named(">=")),
            (1, None),
            true
        ),
        Ok(vec![(labels(&[("__name__", "x")]), vec![0, 1])])
    );
}
