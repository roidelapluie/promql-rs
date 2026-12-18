//! Series-description parsing (`parse_series_desc`), the promqltest
//! load-block line format.
//!
//! Expected values were cross-checked against Go's
//! `parser.ParseSeriesDesc` over the full
//! `promql/promqltest/testdata` corpus: of 1015 distinct series lines,
//! all 787 non-histogram lines produce identical labels and values.
//! The native-histogram cases port upstream's `TestParseHistogramSeries`;
//! the corpus's 450 distinct `{{...}}` lines were cross-checked the same
//! way, comparing `TestExpression` output, and the edge cases below carry
//! the values Go's `ParseSeriesDesc` gives for them.

use promql_model::histogram::{CounterResetHint, FloatHistogram, Span};
use promql_parser::{parse_series_desc, SeriesDescription};

fn parse(input: &str) -> SeriesDescription {
    parse_series_desc(input).expect("parses")
}

/// Label name/value pairs, in source order.
fn labels(sd: &SeriesDescription) -> Vec<(&str, &str)> {
    sd.labels
        .iter()
        .map(|m| (m.name.as_str(), m.value.as_str()))
        .collect()
}

/// The value sequence with the omitted flag dropped. Only meaningful
/// for inputs without `_` gaps.
fn floats(sd: &SeriesDescription) -> Vec<f64> {
    sd.values.iter().map(|v| v.value).collect()
}

#[test]
fn arithmetic_run() {
    let sd = parse(r#"http_requests_total{pod="envoy-1", route="/"} 46.00+13.00x40"#);

    assert_eq!(
        labels(&sd),
        vec![
            ("__name__", "http_requests_total"),
            ("pod", "envoy-1"),
            ("route", "/"),
        ]
    );

    // Upstream's loop is `i <= count`, adding "an additional value for
    // time 0, which we ignore in tests" — so x40 is 41 points.
    let vals = floats(&sd);
    assert_eq!(vals.len(), 41);
    assert_eq!(vals[0], 46.0);
    assert_eq!(vals[1], 59.0);
    assert_eq!(vals[40], 566.0);
}

#[test]
fn fractional_step() {
    let vals = floats(&parse(
        r#"http_requests_total{pod="envoy-2", route="/"}  2+5.25x40"#,
    ));
    assert_eq!(vals.len(), 41);
    assert_eq!(vals[0], 2.0);
    assert_eq!(vals[1], 7.25);
    assert_eq!(vals[40], 212.0);
}

#[test]
fn repeat_without_step() {
    assert_eq!(floats(&parse("metric{} 1x2")), vec![1.0, 1.0, 1.0]);
}

#[test]
fn plain_sequence() {
    assert_eq!(floats(&parse("metric 1 2 3")), vec![1.0, 2.0, 3.0]);
}

#[test]
fn negative_step() {
    assert_eq!(floats(&parse("metric 10-2x3")), vec![10.0, 8.0, 6.0, 4.0]);
}

#[test]
fn blank_is_a_gap() {
    let vals = parse("metric 1 _ 3").values;
    assert_eq!(vals.len(), 3);
    assert!(!vals[0].omitted);
    assert!(vals[1].omitted);
    assert!(!vals[2].omitted);
}

#[test]
fn blank_run_has_no_extra_point() {
    // `BLANK TIMES uint` loops `i < count` upstream, unlike the value
    // forms which loop `i <= count`. `_x3` is exactly 3 gaps.
    let vals = parse("metric _x3 1").values;
    assert_eq!(vals.len(), 4);
    assert!(vals[..3].iter().all(|v| v.omitted));
    assert!(!vals[3].omitted);
}

#[test]
fn stale_marker() {
    let vals = parse("metric 1 stale").values;
    assert_eq!(vals.len(), 2);
    assert!(vals[1].value.is_nan());
    // Upstream uses value.StaleNaN, a NaN with a distinguishing low bit.
    assert_eq!(vals[1].value.to_bits(), 0x7ff0_0000_0000_0002);
}

#[test]
fn bare_metric_without_label_set() {
    let sd = parse("metric 1");
    assert_eq!(labels(&sd), vec![("__name__", "metric")]);
    assert_eq!(floats(&sd), vec![1.0]);
}

#[test]
fn empty_value_label_is_dropped() {
    // `metric : metric_identifier label_set` runs through a
    // labels.Builder upstream, and Builder.Reset treats an empty value
    // as a deletion.
    let sd = parse(r#"metric{__unit__="", job="app"} 1"#);
    assert_eq!(labels(&sd), vec![("__name__", "metric"), ("job", "app")]);
}

#[test]
fn tabs_separate_values() {
    let sd = parse("metric{job=\"api\"}\t\t1 2");
    assert_eq!(labels(&sd), vec![("__name__", "metric"), ("job", "api")]);
    assert_eq!(floats(&sd), vec![1.0, 2.0]);
}

#[test]
fn trailing_space_is_allowed() {
    assert_eq!(floats(&parse("metric 1 2 ")), vec![1.0, 2.0]);
}

#[test]
fn metric_with_no_values() {
    let sd = parse("metric");
    assert_eq!(labels(&sd), vec![("__name__", "metric")]);
    assert!(sd.values.is_empty());
}

#[test]
fn special_floats() {
    let vals = floats(&parse("metric NaN Inf -Inf"));
    assert!(vals[0].is_nan());
    assert_eq!(vals[1], f64::INFINITY);
    assert_eq!(vals[2], f64::NEG_INFINITY);
}

#[test]
fn rejects_non_stale_identifier() {
    assert!(parse_series_desc("metric 1 bogus").is_err());
}

#[test]
fn expression_parsing_is_unaffected() {
    // The series lexer must not leak into the expression entry point:
    // `x` and `_` are ordinary identifier characters there, and space
    // is insignificant.
    assert!(promql_parser::parse_expr("x + 1").is_ok());
    assert!(promql_parser::parse_expr("x_total{a=\"b\"} offset 5m").is_ok());
    assert!(promql_parser::parse_expr("sum by (x) (rate(foo[5m]))").is_ok());
    // Conversely, an expression is not a series description.
    assert!(parse_series_desc("rate(foo[5m])").is_err());
}

// -------- repetition counts --------

#[test]
fn rejects_repeat_count_at_u64_max() {
    // `u64::MAX` is the largest value that still parses as the count, so
    // it is what reaches the expansion: one more digit and `parse::<u64>`
    // fails on its own. Unbounded, `series_repeat` computed
    // `count as usize + 1` and panicked with "attempt to add with
    // overflow" in debug, or wrapped to a zero-capacity Vec and looped
    // 2^64 times in release. It must be an ordinary parse error.
    assert!(parse_series_desc("metric 1x18446744073709551615").is_err());
    assert!(parse_series_desc("metric _x18446744073709551615").is_err());
}

#[test]
fn rejects_repeat_count_above_limit() {
    assert!(parse_series_desc("metric 1x1000001").is_err());
    assert!(parse_series_desc("metric _x1000001").is_err());
}

#[test]
fn accepts_repeat_count_at_limit() {
    // The bound is inclusive, and `1x<count>` yields `count + 1` points.
    let sd = parse("metric 1x1000000");
    assert_eq!(sd.values.len(), 1_000_001);
}

#[test]
fn accepts_chained_runs_summing_to_the_description_limit() {
    // Neither run is near MAX_REPEAT_COUNT, so this exercises the
    // accumulated bound. `1x<count>` emits `count + 1` points, so the
    // pair lands exactly on the inclusive per-description limit.
    let sd = parse("metric 1x500000 1x499999");
    assert_eq!(sd.values.len(), 1_000_001);
}

#[test]
fn rejects_chained_runs_above_the_description_limit() {
    // One point more than the test above.
    assert!(parse_series_desc("metric 1x500000 1x500000").is_err());
}

#[test]
fn rejects_repeat_count_wider_than_u64() {
    // Already an error before the bound existed — `parse::<u64>` refuses
    // it — but worth pinning so the two rejection paths stay distinct.
    assert!(parse_series_desc("metric 1x18446744073709551616").is_err());
}

// -------- parse_metric --------

#[test]
fn parses_bare_label_set() {
    let matchers = promql_parser::parse_metric(r#"{foo="bar", baz="qux"}"#).expect("parses");
    let pairs: Vec<(&str, &str)> = matchers
        .iter()
        .map(|m| (m.name.as_str(), m.value.as_str()))
        .collect();
    assert_eq!(pairs, vec![("foo", "bar"), ("baz", "qux")]);
}

#[test]
fn parses_metric_name_with_labels() {
    let matchers =
        promql_parser::parse_metric(r#"http_requests_total{job="api"}"#).expect("parses");
    let pairs: Vec<(&str, &str)> = matchers
        .iter()
        .map(|m| (m.name.as_str(), m.value.as_str()))
        .collect();
    assert_eq!(
        pairs,
        vec![("__name__", "http_requests_total"), ("job", "api")]
    );
}

#[test]
fn parse_metric_rejects_a_value_sequence() {
    // A metric is the label set alone; the trailing values belong to
    // `parse_series_desc`.
    assert!(promql_parser::parse_metric("metric 1 2 3").is_err());
}

// -------- native histograms: upstream `TestParseHistogramSeries` --------

fn hists(input: &str) -> Vec<FloatHistogram> {
    parse(input)
        .values
        .iter()
        .map(|v| (**v.histogram.as_ref().expect("a histogram point")).clone())
        .collect()
}

fn span(offset: i32, length: u32) -> Vec<Span> {
    vec![Span { offset, length }]
}

/// `schema:1` with the given positive buckets in one span from 0.
fn buckets(schema: i32, b: &[f64]) -> FloatHistogram {
    FloatHistogram {
        schema,
        positive_buckets: b.to_vec(),
        positive_spans: span(0, b.len() as u32),
        ..Default::default()
    }
}

#[test]
fn histogram_empty() {
    assert_eq!(hists("{} {{}}"), [FloatHistogram::default()]);
    assert_eq!(hists("{} {{ }}"), [FloatHistogram::default()]);
}

#[test]
fn histogram_all_properties() {
    let want = FloatHistogram {
        schema: 1,
        sum: 0.3,
        count: 3.1,
        zero_count: 7.1,
        zero_threshold: 0.05,
        positive_buckets: vec![5.1, 10.0, 7.0],
        positive_spans: span(3, 3),
        negative_buckets: vec![4.1, 5.0],
        negative_spans: span(5, 2),
        counter_reset_hint: CounterResetHint::GaugeType,
        ..Default::default()
    };
    assert_eq!(
        hists("{} {{schema:1 sum:0.3 count:3.1 z_bucket:7.1 z_bucket_w:0.05 buckets:[5.1 10 7] offset:3 n_buckets:[4.1 5] n_offset:5 counter_reset_hint:gauge}}"),
        [want]
    );
}

#[test]
fn histogram_all_properties_with_spaces() {
    let want = FloatHistogram {
        schema: 1,
        sum: 0.3,
        count: 3.0,
        zero_count: 7.0,
        zero_threshold: 5.0,
        positive_buckets: vec![5.0, 10.0, 7.0],
        positive_spans: span(-3, 3),
        negative_buckets: vec![4.0, 5.0],
        negative_spans: span(5, 2),
        counter_reset_hint: CounterResetHint::GaugeType,
        ..Default::default()
    };
    assert_eq!(
        hists("{} {{schema:1  sum:0.3  count:3  z_bucket:7 z_bucket_w:5 buckets:[5 10  7  ] offset:-3  n_buckets:[4 5]  n_offset:5  counter_reset_hint:gauge  }}"),
        [want]
    );
}

#[test]
fn histogram_negative_values() {
    let want = FloatHistogram {
        schema: 1,
        sum: -0.3,
        count: -3.1,
        zero_count: -7.1,
        zero_threshold: 0.05,
        positive_buckets: vec![-5.1, -10.0, -7.0],
        positive_spans: span(-3, 3),
        negative_buckets: vec![-4.1, -5.0],
        negative_spans: span(-5, 2),
        counter_reset_hint: CounterResetHint::GaugeType,
        ..Default::default()
    };
    assert_eq!(
        hists("{} {{schema:1 sum:-0.3 count:-3.1 z_bucket:-7.1 z_bucket_w:0.05 buckets:[-5.1 -10 -7] offset:-3 n_buckets:[-4.1 -5] n_offset:-5 counter_reset_hint:gauge}}"),
        [want]
    );
}

#[test]
fn histogram_custom_values() {
    let want = FloatHistogram {
        schema: -53,
        custom_values: vec![1.0, 2.0].into(),
        positive_buckets: vec![3.0, 4.0],
        positive_spans: span(0, 2),
        ..Default::default()
    };
    assert_eq!(
        hists("{} {{schema:-53 custom_values:[1 2] buckets:[3 4]}}"),
        [want]
    );
}

#[test]
fn histogram_static_series() {
    let h = buckets(1, &[5.0, 10.0, 7.0]);
    assert_eq!(
        hists("{} {{buckets:[5 10 7] schema:1}}x2"),
        [h.clone(), h.clone(), h.clone()]
    );
    assert_eq!(
        hists("{} {{buckets:[5 10 7] schema:1}}x0"),
        std::slice::from_ref(&h)
    );
    assert_eq!(hists("{} {{buckets:[5 10 7] schema:1}}"), [h]);
}

#[test]
fn histogram_two_explicit() {
    assert_eq!(
        hists("{} {{buckets:[5 10 7] schema:1}} {{buckets:[1 2 3] schema:1}}"),
        [buckets(1, &[5.0, 10.0, 7.0]), buckets(1, &[1.0, 2.0, 3.0])]
    );
}

#[test]
fn histogram_increment_with_different_schemas() {
    assert_eq!(
        hists("{} {{buckets:[5] schema:0}}+{{buckets:[1 2] schema:1}}x2"),
        [
            buckets(0, &[5.0]),
            buckets(0, &[6.0, 2.0]),
            buckets(0, &[7.0, 4.0]),
        ]
    );
}

#[test]
fn histogram_two_different_increments() {
    let sum = |sum| FloatHistogram {
        sum,
        ..Default::default()
    };
    assert_eq!(
        hists("{} {{sum:1}}+{{sum:1}}x2 {{sum:2}}+{{sum:2}}x2"),
        [sum(1.0), sum(2.0), sum(3.0), sum(2.0), sum(4.0), sum(6.0)]
    );
}

#[test]
fn histogram_decrement() {
    assert_eq!(
        hists("{} {{buckets:[5 10 7] schema:1}}-{{buckets:[1 2 3] schema:1}}x2"),
        [
            buckets(1, &[5.0, 10.0, 7.0]),
            buckets(1, &[4.0, 8.0, 4.0]),
            buckets(1, &[3.0, 6.0, 1.0]),
        ]
    );
}

#[test]
fn histogram_increment_x0() {
    assert_eq!(
        hists("{} {{buckets:[5 10 7] schema:1}}+{{buckets:[1 2 3] schema:1}}x0"),
        [buckets(1, &[5.0, 10.0, 7.0])]
    );
}

#[test]
fn histogram_counter_reset_hints() {
    for (word, hint) in [
        ("unknown", CounterResetHint::UnknownCounterReset),
        ("reset", CounterResetHint::CounterReset),
        ("not_reset", CounterResetHint::NotCounterReset),
        ("gauge", CounterResetHint::GaugeType),
    ] {
        let sd = parse(&format!("{{}} {{{{counter_reset_hint:{word}}}}}"));
        let v = &sd.values[0];
        assert_eq!(
            v.histogram.as_ref().unwrap().counter_reset_hint,
            hint,
            "{word}"
        );
        assert!(v.counter_reset_hint_set, "{word}");
    }
    assert!(!parse("{} {{sum:1}}").values[0].counter_reset_hint_set);
}

/// Upstream reads the hint flag after building both histograms of a
/// run, so every point takes the increment's flag.
#[test]
fn histogram_run_takes_the_increment_hint_flag() {
    let set = |input| -> Vec<bool> {
        parse(input)
            .values
            .iter()
            .map(|v| v.counter_reset_hint_set)
            .collect()
    };
    assert_eq!(
        set("{} {{sum:1 counter_reset_hint:gauge}}+{{sum:1}}x1"),
        [false, false]
    );
    assert_eq!(
        set("{} {{sum:1}}+{{sum:1 counter_reset_hint:gauge}}x1"),
        [true, true]
    );
}

#[test]
fn histogram_with_float_values_and_labels() {
    let sd = parse(r#"metric{a="b"} 1 {{sum:2}} _ 3"#);
    assert_eq!(labels(&sd), [("__name__", "metric"), ("a", "b")]);
    assert_eq!(sd.values.len(), 4);
    assert_eq!(sd.values[0].value, 1.0);
    assert_eq!(sd.values[1].histogram.as_ref().unwrap().sum, 2.0);
    assert!(sd.values[2].omitted);
    assert_eq!(sd.values[3].value, 3.0);
}

#[test]
fn histogram_rejects_bad_descriptions() {
    for input in [
        // Second one is smaller: "cannot merge from schema 0 to 1".
        "{} {{buckets:[5 10 7] schema:1}}+{{buckets:[1 2 3] schema:0}}x2",
        // Duplicate key.
        "{} {{schema:1 schema:1}}",
        // Unknown property.
        "{} {{foo:1}}",
        // Space before `:`.
        "{} {{schema :1}}",
        // Space after `:`.
        "{} {{schema: 1}}",
        // Space after `[`.
        "{} {{buckets:[ 1]}}",
        // Space after `{{`.
        "{} {{ schema:1}}",
        // Invalid counter reset hint value.
        "{} {{counter_reset_hint:foo}}",
        // Unterminated.
        "{} {{schema:1",
        "{} {{buckets:[1 2}}",
    ] {
        assert!(parse_series_desc(input).is_err(), "{input}");
    }
}

/// `int` reads `uint`, but only an `x<count>` run is bounded: upstream
/// takes any u64 offset or schema and truncates it to int32.
#[test]
fn histogram_int_is_not_bounded_like_a_repeat_count() {
    let h = &hists("{} {{offset:2000000 buckets:[1]}}")[0];
    assert_eq!(h.positive_spans, span(2_000_000, 1));
    let h = &hists("{} {{offset:-2000000 buckets:[1]}}")[0];
    assert_eq!(h.positive_spans, span(-2_000_000, 1));
    // Go: int32(int64(4294967297)) == 1.
    assert_eq!(hists("{} {{schema:4294967297}}")[0].schema, 1);
    assert_eq!(hists("{} {{schema:-9223372036854775808}}")[0].schema, 0);
    assert_eq!(hists("{} {{schema:18446744073709551615}}")[0].schema, -1);
    // The run bound still holds for histograms.
    assert!(parse_series_desc("{} {{sum:1}}x1000001").is_err());
    assert!(parse_series_desc("{} {{sum:1}}+{{sum:1}}x1000001").is_err());
}

/// Go's `scanNumber` takes `_` between digits and a trailing `.`, and
/// `number()` parses with base 0 (`0_10` is octal).
#[test]
fn numbers_take_digit_separators_and_a_trailing_dot() {
    assert_eq!(floats(&parse("{} 1_000.5")), [1000.5]);
    assert_eq!(floats(&parse("{} 1_0e3")), [10000.0]);
    assert_eq!(floats(&parse("{} 1.5_5")), [1.55]);
    assert_eq!(floats(&parse("{} 0_10")), [8.0]);
    assert_eq!(floats(&parse("{} 1.")), [1.0]);
    assert_eq!(floats(&parse("{} 1_0+1_0x1")), [10.0, 20.0]);
    assert_eq!(hists("{} {{sum:1_000.5}}")[0].sum, 1000.5);
    assert_eq!(
        hists("{} {{buckets:[1_0 2_0]}}")[0].positive_buckets,
        [10.0, 20.0]
    );
    for input in ["{} 1__0", "{} 1_", "{} _1", "{} {{schema:1_0}}"] {
        assert!(parse_series_desc(input).is_err(), "{input}");
    }
}

/// Inside `{{...}}` and `[...]` a number starts with a digit, as in
/// upstream's `lexHistogram` and `lexBuckets`.
#[test]
fn histogram_numbers_do_not_start_with_a_dot() {
    for input in ["{} {{sum:.5}}", "{} {{sum:-.5}}", "{} {{buckets:[.5]}}"] {
        assert!(parse_series_desc(input).is_err(), "{input}");
    }
    assert_eq!(floats(&parse("{} .5")), [0.5]);
}
