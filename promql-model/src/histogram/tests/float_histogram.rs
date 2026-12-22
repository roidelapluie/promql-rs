//! Port of upstream `float_histogram_test.go`.

use std::panic::{catch_unwind, AssertUnwindSafe};

use super::{cases, cv, sp};
use crate::histogram::*;

/// Port of upstream `TestFloatHistogramMul`.
#[test]
fn float_histogram_mul() {
    for mut c in cases::float_histogram_mul::cases() {
        let got = c.in_.mul(c.scale).clone();
        assert_eq!(c.expected, got, "{}", c.name);
        // Has it also happened in-place?
        assert_eq!(c.expected, c.in_, "{}", c.name);
    }
}

/// Port of upstream `TestFloatHistogramCopy`.
#[test]
fn float_histogram_copy() {
    for mut c in cases::float_histogram_copy::cases() {
        let mut h_copy = c.orig.copy();
        // Modify a primitive value in the original histogram.
        c.orig.sum += 1.0;
        assert_eq!(c.expected, h_copy, "{}", c.name);
        assert_deep_copy_fh_spans(&mut c.orig, &mut h_copy, &mut c.expected);
    }
}

/// Port of upstream `TestFloatHistogramCopyTo`.
#[test]
fn float_histogram_copy_to() {
    for mut c in cases::float_histogram_copy_to::cases() {
        let mut h_copy = FloatHistogram::default();
        c.orig.copy_to(&mut h_copy);
        // Modify a primitive value in the original histogram.
        c.orig.sum += 1.0;
        assert_eq!(c.expected, h_copy, "{}", c.name);
        assert_deep_copy_fh_spans(&mut c.orig, &mut h_copy, &mut c.expected);
    }
}

/// Port of upstream `assertDeepCopyFHSpans`. Upstream checks that the copy
/// does not share the span slice with the original; ownership already
/// guarantees that here.
fn assert_deep_copy_fh_spans(
    orig: &mut FloatHistogram,
    h_copy: &mut FloatHistogram,
    expected: &mut FloatHistogram,
) {
    orig.positive_spans.push(Span::default());
    *orig.positive_spans.last_mut().unwrap() = sp(1, 2);
    h_copy.positive_spans.push(Span::default());
    expected.positive_spans.push(Span::default());
    assert_eq!(expected, h_copy);
}

/// Port of upstream `TestFloatHistogramDiv`.
#[test]
fn float_histogram_div() {
    for mut c in cases::float_histogram_div::cases() {
        let got = c.fh.div(c.s).clone();
        assert_eq!(c.expected, got, "{}", c.name);
        // Has it also happened in-place?
        assert_eq!(c.expected, c.fh, "{}", c.name);
    }
}

/// Port of upstream `TestFloatHistogramDetectReset`.
#[test]
fn float_histogram_detect_reset() {
    for c in cases::float_histogram_detect_reset::cases() {
        assert_eq!(
            c.reset_expected,
            c.current.detect_reset(&c.previous),
            "{}",
            c.name
        );
    }
}

/// Port of upstream `TestFloatHistogramCompact`.
#[test]
fn float_histogram_compact() {
    for mut c in cases::float_histogram_compact::cases() {
        let was_valid = c.in_.validate().is_ok();
        let got = c.in_.compact(c.max_empty_buckets as usize).clone();
        assert_eq!(c.expected, got, "{}", c.name);
        // Compact has happened in-place, too.
        assert_eq!(c.expected, c.in_, "{}", c.name);
        if was_valid {
            assert!(
                c.in_.validate().is_ok(),
                "{}: Compact turned a valid histogram into an invalid one",
                c.name
            );
        }
    }
}

/// Port of upstream `TestFloatHistogramKahanCompactSpanMerge`: the Kahan
/// compensation terms stay aligned with their buckets when more than one
/// span is merged in the same pass.
#[test]
fn float_histogram_kahan_compact_span_merge() {
    let mut h = FloatHistogram {
        positive_spans: vec![sp(0, 1), sp(1, 1), sp(1, 1)],
        positive_buckets: vec![1.0, 2.0, 3.0],
        ..Default::default()
    };
    let mut c = FloatHistogram {
        positive_spans: vec![sp(0, 1), sp(1, 1), sp(1, 1)],
        positive_buckets: vec![0.1, 0.2, 0.3],
        ..Default::default()
    };

    h.kahan_compact(3, &mut c);

    assert_eq!(vec![sp(0, 5)], h.positive_spans);
    assert_eq!(vec![1.0, 0.0, 2.0, 0.0, 3.0], h.positive_buckets);
    assert_eq!(vec![0.1, 0.0, 0.2, 0.0, 0.3], c.positive_buckets);
}

/// Port of upstream `TestFloatHistogramAdd`.
#[test]
fn float_histogram_add() {
    for c in cases::float_histogram_add::cases() {
        let e = c.expected.as_ref();
        let (msg, crc, nbr) = (
            c.exp_err_msg,
            c.exp_counter_reset_collision,
            c.exp_nhcb_bounds_reconciled,
        );
        test_histogram_add(c.name, &c.in1, &c.in2, e, msg, crc, nbr);
        test_histogram_add(c.name, &c.in2, &c.in1, e, msg, crc, nbr);
        test_histogram_kahan_add(c.name, &c.in1, None, &c.in2, e, msg, crc, nbr);
        test_histogram_kahan_add(c.name, &c.in2, None, &c.in1, e, msg, crc, nbr);
    }
}

/// Port of upstream `TestKahanAddWithCompHistogram`: KahanAdd with
/// predefined compensation histograms.
#[test]
fn kahan_add_with_comp_histogram() {
    for c in cases::kahan_add_with_comp_histogram::cases() {
        test_histogram_kahan_add(
            c.name,
            &c.in1,
            c.comp.as_ref(),
            &c.in2,
            c.expected_sum.as_ref(),
            c.exp_err_msg,
            c.exp_counter_reset_collision,
            c.exp_nhcb_bounds_reconciled,
        );
    }
}

fn outcome_of(res: &Result<AddOutcome, HistogramError>) -> AddOutcome {
    res.as_ref().copied().unwrap_or_default()
}

fn check_err<T>(name: &str, res: &Result<T, HistogramError>, exp_err_msg: &str) {
    match res {
        Err(e) => assert_eq!(exp_err_msg, e.to_string(), "{name}"),
        Ok(_) => assert!(
            exp_err_msg.is_empty(),
            "{name}: expected error {exp_err_msg:?}"
        ),
    }
}

/// Port of upstream `testHistogramAdd`.
fn test_histogram_add(
    name: &str,
    a: &FloatHistogram,
    b: &FloatHistogram,
    expected: Option<&FloatHistogram>,
    exp_err_msg: &str,
    exp_counter_reset_collision: bool,
    exp_nhcb_bounds_reconciled: bool,
) {
    a.validate().unwrap_or_else(|e| panic!("{name}: a: {e}"));
    b.validate().unwrap_or_else(|e| panic!("{name}: b: {e}"));

    let mut a_copy = a.copy();
    let b_copy = b.copy();
    let expected_copy = expected.map(FloatHistogram::copy);

    let res = a_copy.add(&b_copy);
    check_err(name, &res, exp_err_msg);

    // Check that the warnings are correct.
    let outcome = outcome_of(&res);
    assert_eq!(
        exp_counter_reset_collision, outcome.counter_reset_collision,
        "{name}"
    );
    assert_eq!(
        exp_nhcb_bounds_reconciled, outcome.nhcb_bounds_reconciled,
        "{name}"
    );

    if let Some(mut expected_copy) = expected_copy {
        // The result is the receiver, so this also checks that the
        // addition happened in place.
        a_copy.compact(0);
        expected_copy.compact(0);
        assert_eq!(expected_copy, a_copy, "{name}");
        // Check that the argument was not mutated.
        assert_eq!(*b, b_copy, "{name}");
    }
}

/// Port of upstream `testHistogramKahanAdd`.
#[allow(clippy::too_many_arguments)]
fn test_histogram_kahan_add(
    name: &str,
    a: &FloatHistogram,
    c: Option<&FloatHistogram>,
    b: &FloatHistogram,
    expected_sum: Option<&FloatHistogram>,
    exp_err_msg: &str,
    exp_counter_reset_collision: bool,
    exp_nhcb_bounds_reconciled: bool,
) {
    let mut a_copy = a.copy();
    let b_copy = b.copy();
    let c_copy = c.map(FloatHistogram::copy);
    let expected_sum_copy = expected_sum.map(FloatHistogram::copy);

    let res = a_copy.kahan_add(&b_copy, c_copy);
    check_err(name, &res, exp_err_msg);

    let mut outcome = AddOutcome::default();
    if let Ok((comp, o)) = res {
        outcome = o;
        // Check that a_copy and its compensation histogram layouts match
        // after addition.
        assert_eq!(a_copy.schema, comp.schema, "{name}");
        assert_eq!(a_copy.zero_threshold, comp.zero_threshold, "{name}");
        assert_eq!(a_copy.positive_spans, comp.positive_spans, "{name}");
        assert_eq!(a_copy.negative_spans, comp.negative_spans, "{name}");
        assert_eq!(
            a_copy.custom_values.len(),
            comp.custom_values.len(),
            "{name}"
        );
        assert_eq!(
            a_copy.positive_buckets.len(),
            comp.positive_buckets.len(),
            "{name}"
        );
        assert_eq!(
            a_copy.negative_buckets.len(),
            comp.negative_buckets.len(),
            "{name}"
        );

        let res = a_copy.add(&comp);
        check_err(name, &res, exp_err_msg);
    }

    // Check that the warnings are correct.
    assert_eq!(
        exp_counter_reset_collision, outcome.counter_reset_collision,
        "{name}"
    );
    assert_eq!(
        exp_nhcb_bounds_reconciled, outcome.nhcb_bounds_reconciled,
        "{name}"
    );

    if let Some(mut expected_sum_copy) = expected_sum_copy {
        a_copy.compact(0);
        expected_sum_copy.compact(0);
        assert_eq!(expected_sum_copy, a_copy, "{name}");
        // Check that the argument was not mutated.
        assert_eq!(*b, b_copy, "{name}");
    }
}

/// Port of upstream `TestFloatHistogramSub`.
#[test]
fn float_histogram_sub() {
    for c in cases::float_histogram_sub::cases() {
        let (msg, crc, nbr) = (
            c.exp_err_msg,
            c.exp_counter_reset_collision,
            c.exp_nhcb_bounds_reconciled,
        );
        test_float_histogram_sub(c.name, &c.in1, &c.in2, c.expected.as_ref(), msg, crc, nbr);

        let expected_negative = c.expected.as_ref().map(|e| {
            let mut n = e.copy();
            n.mul(-1.0);
            // Mul(-1) sets the counter reset hint to GaugeType, but we want
            // to retain the original counter reset hint for this test.
            n.counter_reset_hint = e.counter_reset_hint;
            n
        });
        test_float_histogram_sub(
            c.name,
            &c.in2,
            &c.in1,
            expected_negative.as_ref(),
            msg,
            crc,
            nbr,
        );
    }
}

/// Port of upstream `testFloatHistogramSub`.
fn test_float_histogram_sub(
    name: &str,
    a: &FloatHistogram,
    b: &FloatHistogram,
    expected: Option<&FloatHistogram>,
    exp_err_msg: &str,
    exp_counter_reset_collision: bool,
    exp_nhcb_bounds_reconciled: bool,
) {
    a.validate().unwrap_or_else(|e| panic!("{name}: a: {e}"));
    b.validate().unwrap_or_else(|e| panic!("{name}: b: {e}"));

    let mut a_copy = a.copy();
    let b_copy = b.copy();
    let expected_copy = expected.map(FloatHistogram::copy);

    let res = a_copy.sub(&b_copy);
    check_err(name, &res, exp_err_msg);

    if let Some(mut expected_copy) = expected_copy {
        a_copy.compact(0);
        expected_copy.compact(0);
        assert_eq!(expected_copy, a_copy, "{name}");
        // Check that the argument was not mutated.
        assert_eq!(*b, b_copy, "{name}");
        // Check that the warnings are correct.
        let outcome = outcome_of(&res);
        assert_eq!(
            exp_counter_reset_collision, outcome.counter_reset_collision,
            "{name}"
        );
        assert_eq!(
            exp_nhcb_bounds_reconciled, outcome.nhcb_bounds_reconciled,
            "{name}"
        );
    }
}

/// Port of upstream `TestFloatHistogramCopyToSchema`.
#[test]
fn float_histogram_copy_to_schema() {
    use CounterResetHint::*;
    for c in cases::float_histogram_copy_to_schema::cases() {
        for hint in [
            UnknownCounterReset,
            CounterReset,
            NotCounterReset,
            GaugeType,
        ] {
            let mut input = c.in_.copy();
            input.counter_reset_hint = hint;
            let mut expected = c.expected.copy();
            expected.counter_reset_hint = hint;
            let in_copy = input.copy();
            let res = input.copy_to_schema(c.target_schema).unwrap();
            assert_eq!(expected, res, "{}", c.name);
            // Check that the receiver histogram was not mutated.
            assert_eq!(in_copy, input, "{}", c.name);
        }
    }
}

type Operation = fn(&mut FloatHistogram, &mut FloatHistogram) -> Result<(), HistogramError>;

/// The operations of upstream
/// `TestFloatHistogramInvalidBucketLayoutInResolutionReduction`.
const OPERATIONS: [(&str, Operation); 5] = [
    ("invalid.Add(valid)", |invalid, valid| {
        invalid.add(valid).map(|_| ())
    }),
    ("valid.Add(invalid)", |invalid, valid| {
        valid.add(invalid).map(|_| ())
    }),
    ("invalid.Sub(valid)", |invalid, valid| {
        invalid.sub(valid).map(|_| ())
    }),
    ("valid.Sub(invalid)", |invalid, valid| {
        valid.sub(invalid).map(|_| ())
    }),
    ("invalid.CopyToSchema(valid.Schema)", |invalid, valid| {
        invalid.copy_to_schema(valid.schema).map(|_| ())
    }),
];

/// Port of upstream `TestFloatHistogramInvalidBucketLayoutInResolutionReduction`:
/// Add, Sub and CopyToSchema return an error instead of panicking when the
/// histogram whose resolution they reduce has an invalid layout, and leave
/// both histograms unmodified.
#[test]
fn float_histogram_invalid_bucket_layout_in_resolution_reduction() {
    let lower_schema = FloatHistogram {
        schema: 0,
        count: 5.0,
        sum: 10.0,
        positive_spans: vec![sp(0, 2)],
        positive_buckets: vec![2.0, 3.0],
        ..Default::default()
    };

    for c in cases::float_histogram_invalid_bucket_layout_in_resolution_reduction::cases() {
        for (op_name, op) in OPERATIONS {
            let mut invalid = c.invalid.copy();
            let mut valid = lower_schema.copy();
            let err = op(&mut invalid, &mut valid).expect_err(op_name);
            assert!(err.is(&c.exp_err), "{}/{op_name}: {err}", c.name);
            assert_eq!(
                c.invalid, invalid,
                "{}/{op_name}: the invalid histogram must not be modified",
                c.name
            );
            assert_eq!(
                lower_schema, valid,
                "{}/{op_name}: the valid histogram must not be modified",
                c.name
            );
        }
    }

    // Add and Sub check the layout before they modify either histogram and
    // then reduce it with must_reduce_resolution, while CopyToSchema returns
    // the error of reduce_resolution directly. Try all small layouts, valid
    // or not, to catch the check and reduce_resolution drifting apart.
    let mut layouts: Vec<Vec<Span>> = vec![vec![]];
    let mut i = 0;
    while i < layouts.len() {
        if layouts[i].len() != 3 {
            for offset in [-2, -1, 0, 1] {
                for length in [0, 1, 2] {
                    let mut l = layouts[i].clone();
                    l.push(sp(offset, length));
                    layouts.push(l);
                }
            }
        }
        i += 1;
    }

    for spans in &layouts {
        for num_buckets in 0..=4 {
            let buckets = vec![0.0; num_buckets];
            for negative in [false, true] {
                let mut h = FloatHistogram {
                    schema: 1,
                    count: num_buckets as f64,
                    sum: 10.0,
                    ..Default::default()
                };
                if negative {
                    (h.negative_spans, h.negative_buckets) = (spans.clone(), buckets.clone());
                } else {
                    (h.positive_spans, h.positive_buckets) = (spans.clone(), buckets.clone());
                }
                let exp_err = h.copy().copy_to_schema(lower_schema.schema).err();

                for (op_name, op) in OPERATIONS {
                    let mut invalid = h.copy();
                    let mut valid = lower_schema.copy();
                    let err = catch_unwind(AssertUnwindSafe(|| op(&mut invalid, &mut valid)))
                        .unwrap_or_else(|_| {
                            panic!("{op_name} with spans {spans:?} and {num_buckets} buckets (negative: {negative}) panicked")
                        })
                        .err();
                    assert_eq!(
                        exp_err.is_some(),
                        err.is_some(),
                        "{op_name} with spans {spans:?} and {num_buckets} buckets (negative: {negative}): got error {err:?}, CopyToSchema got {exp_err:?}"
                    );
                }
            }
        }
    }
}

/// Port of upstream `TestReverseFloatBucketIterator`.
#[test]
fn reverse_float_bucket_iterator() {
    let h = FloatHistogram {
        count: 405.0,
        zero_count: 102.0,
        zero_threshold: 0.001,
        sum: 1008.4,
        schema: 1,
        positive_spans: vec![sp(0, 4), sp(1, 0), sp(3, 3), sp(3, 0), sp(2, 0), sp(5, 3)],
        positive_buckets: vec![100.0, 344.0, 123.0, 55.0, 3.0, 63.0, 2.0, 54.0, 235.0, 33.0],
        negative_spans: vec![sp(0, 3), sp(1, 0), sp(3, 0), sp(3, 4), sp(2, 0), sp(5, 3)],
        negative_buckets: vec![
            10.0, 34.0, 1230.0, 54.0, 67.0, 63.0, 2.0, 554.0, 235.0, 33.0,
        ],
        ..Default::default()
    };

    // Assuming that the regular iterator is correct.
    let mut exp_buckets: Vec<Bucket<f64>> = h.positive_bucket_iterator().collect();
    exp_buckets.reverse();
    let act_buckets: Vec<Bucket<f64>> = h.positive_reverse_bucket_iterator().collect();
    assert!(!exp_buckets.is_empty());
    assert!(!act_buckets.is_empty());
    assert_eq!(exp_buckets, act_buckets);

    let mut exp_buckets: Vec<Bucket<f64>> = h.negative_bucket_iterator().collect();
    exp_buckets.reverse();
    let act_buckets: Vec<Bucket<f64>> = h.negative_reverse_bucket_iterator().collect();
    assert!(!exp_buckets.is_empty());
    assert!(!act_buckets.is_empty());
    assert_eq!(exp_buckets, act_buckets);
}

fn zero_bucket_of(h: &FloatHistogram) -> Bucket<f64> {
    Bucket {
        lower: -h.zero_threshold,
        upper: h.zero_threshold,
        lower_inclusive: true,
        upper_inclusive: true,
        count: h.zero_count,
        index: 0,
    }
}

/// Port of upstream `TestAllFloatBucketIterator`.
#[test]
fn all_float_bucket_iterator() {
    for (i, c) in cases::all_float_bucket_iterator::cases()
        .into_iter()
        .enumerate()
    {
        let mut exp_buckets = Vec::new();
        if c.include_neg {
            for mut b in c.h.negative_reverse_bucket_iterator() {
                if c.include_zero && b.upper > -c.h.zero_threshold {
                    b.upper = -c.h.zero_threshold;
                }
                exp_buckets.push(b);
            }
        }
        if c.include_zero {
            exp_buckets.push(zero_bucket_of(&c.h));
        }
        if c.include_pos {
            for mut b in c.h.positive_bucket_iterator() {
                if c.include_zero && b.lower < c.h.zero_threshold {
                    b.lower = c.h.zero_threshold;
                }
                exp_buckets.push(b);
            }
        }
        let act_buckets: Vec<Bucket<f64>> = c.h.all_bucket_iterator().collect();
        assert_eq!(exp_buckets, act_buckets, "case {i}");
    }
}

/// Port of upstream `TestAllReverseFloatBucketIterator`.
#[test]
fn all_reverse_float_bucket_iterator() {
    for (i, c) in cases::all_reverse_float_bucket_iterator::cases()
        .into_iter()
        .enumerate()
    {
        let mut exp_buckets = Vec::new();
        if c.include_pos {
            for mut b in c.h.positive_reverse_bucket_iterator() {
                if c.include_zero && b.lower < c.h.zero_threshold {
                    b.lower = c.h.zero_threshold;
                }
                exp_buckets.push(b);
            }
        }
        if c.include_zero {
            exp_buckets.push(zero_bucket_of(&c.h));
        }
        if c.include_neg {
            for mut b in c.h.negative_bucket_iterator() {
                if c.include_zero && b.upper > -c.h.zero_threshold {
                    b.upper = -c.h.zero_threshold;
                }
                exp_buckets.push(b);
            }
        }
        let act_buckets: Vec<Bucket<f64>> = c.h.all_reverse_bucket_iterator().collect();
        assert_eq!(exp_buckets, act_buckets, "case {i}");
    }
}

/// Asserts that `it` yields exactly `expected`.
fn assert_yields(
    name: &str,
    it: impl Iterator<Item = Bucket<f64>>,
    expected: impl IntoIterator<Item = Bucket<f64>>,
) {
    let mut it = it;
    for (i, b) in expected.into_iter().enumerate() {
        let got = it
            .next()
            .unwrap_or_else(|| panic!("{name}: iterator exhausted too early"));
        assert_eq!(b, got, "{name}: bucket {i}");
    }
    assert!(it.next().is_none(), "{name}: iterator not exhausted");
}

/// Port of upstream `TestFloatBucketIteratorTargetSchema`.
#[test]
fn float_bucket_iterator_target_schema() {
    for tc in cases::float_bucket_iterator_target_schema::cases() {
        assert_yields(
            &format!("{}: positive", tc.name),
            tc.h.float_bucket_iterator(true, 0.0, -1),
            tc.exp_positive_buckets.iter().copied(),
        );
        assert_yields(
            &format!("{}: negative", tc.name),
            tc.h.float_bucket_iterator(false, 0.0, -1),
            tc.exp_negative_buckets.iter().copied(),
        );
    }
}

/// Port of upstream `TestFloatCustomBucketsIterators`.
#[test]
fn float_custom_buckets_iterators() {
    for (i, c) in cases::float_custom_buckets_iterators::cases()
        .into_iter()
        .enumerate()
    {
        let exp = &c.exp_positive_buckets;
        let name = |n: &str| format!("case {i}: {n}");
        assert_yields(&name("all"), c.h.all_bucket_iterator(), exp.iter().copied());
        assert_yields(
            &name("all reverse"),
            c.h.all_reverse_bucket_iterator(),
            exp.iter().rev().copied(),
        );
        assert_yields(
            &name("positive"),
            c.h.positive_bucket_iterator(),
            exp.iter().copied(),
        );
        assert_yields(
            &name("positive reverse"),
            c.h.positive_reverse_bucket_iterator(),
            exp.iter().rev().copied(),
        );
        assert_yields(&name("negative"), c.h.negative_bucket_iterator(), []);
        assert_yields(
            &name("negative reverse"),
            c.h.negative_reverse_bucket_iterator(),
            [],
        );

        assert_yields(
            &name("low-level positive"),
            c.h.float_bucket_iterator(true, 0.0, CUSTOM_BUCKETS_SCHEMA),
            exp.iter().copied(),
        );
        assert_yields(
            &name("low-level negative"),
            c.h.float_bucket_iterator(false, 0.0, CUSTOM_BUCKETS_SCHEMA),
            [],
        );
    }
}

/// Port of upstream `TestFloatHistogramEquals`: the float-specific cases.
#[test]
fn float_histogram_equals() {
    let h1 = FloatHistogram {
        schema: 3,
        count: 2.2,
        sum: 9.7,
        zero_threshold: 0.1,
        zero_count: 1.1,
        positive_buckets: vec![3.0],
        negative_buckets: vec![4.0],
        ..Default::default()
    };

    let equals = |h1: &FloatHistogram, h2: &FloatHistogram| {
        assert!(h1.equals(h2), "{h1:?} != {h2:?}");
        assert!(h2.equals(h1), "{h2:?} != {h1:?}");
    };
    let not_equals = |h1: &FloatHistogram, h2: &FloatHistogram| {
        assert!(!h1.equals(h2), "{h1:?} == {h2:?}");
        assert!(!h2.equals(h1), "{h2:?} == {h1:?}");
    };
    // Go's math.NaN(), which is not f64::NAN.
    let go_nan = f64::from_bits(0x7ff8000000000001);

    let h2 = h1.copy();
    equals(&h1, &h2);

    // Count is NaN (but not a StaleNaN).
    let mut h_count_nan = h1.copy();
    h_count_nan.count = go_nan;
    not_equals(&h1, &h_count_nan);
    equals(&h_count_nan, &h_count_nan);

    // ZeroCount is NaN (but not a StaleNaN).
    let mut h_zero_count_nan = h1.copy();
    h_zero_count_nan.zero_count = go_nan;
    not_equals(&h1, &h_zero_count_nan);
    equals(&h_zero_count_nan, &h_zero_count_nan);

    // Positive bucket value is NaN.
    let mut h_pos_bucket_nan = h1.copy();
    h_pos_bucket_nan.positive_buckets[0] = go_nan;
    not_equals(&h1, &h_pos_bucket_nan);
    equals(&h_pos_bucket_nan, &h_pos_bucket_nan);

    // Negative bucket value is NaN.
    let mut h_neg_bucket_nan = h1.copy();
    h_neg_bucket_nan.negative_buckets[0] = go_nan;
    not_equals(&h1, &h_neg_bucket_nan);
    equals(&h_neg_bucket_nan, &h_neg_bucket_nan);

    // Custom bounds are defined for exponential schema.
    let mut h_custom = h1.copy();
    h_custom.custom_values = cv(&[1.0, 2.0, 3.0]);
    equals(&h1, &h_custom);

    let cbh1 = FloatHistogram {
        schema: CUSTOM_BUCKETS_SCHEMA,
        count: 2.2,
        sum: 9.7,
        positive_spans: vec![sp(0, 1)],
        positive_buckets: vec![3.0],
        custom_values: cv(&[1.0, 2.0, 3.0]),
        ..Default::default()
    };
    cbh1.validate().unwrap();

    let cbh2 = cbh1.copy();
    equals(&cbh1, &cbh2);

    // Has different custom bounds for custom buckets schema.
    let mut cbh2 = cbh1.copy();
    cbh2.custom_values = cv(&[1.0, 2.0, 3.0, 4.0]);
    not_equals(&cbh1, &cbh2);

    // Has non-empty negative spans and buckets for custom buckets schema.
    let mut cbh2 = cbh1.copy();
    cbh2.negative_spans = vec![sp(0, 1)];
    cbh2.negative_buckets = vec![1.0];
    not_equals(&cbh1, &cbh2);

    // Has non-zero zero count and threshold for custom buckets schema.
    let mut cbh2 = cbh1.copy();
    cbh2.zero_threshold = 0.1;
    cbh2.zero_count = 10.0;
    not_equals(&cbh1, &cbh2);
}

/// Port of upstream `TestFloatHistogramSize`.
#[test]
fn float_histogram_size() {
    for c in cases::float_histogram_size::cases() {
        assert_eq!(c.expected as usize, c.fh.size(), "{}", c.name);
    }
}

/// Port of upstream `TestFloatHistogramString`.
#[test]
fn float_histogram_string() {
    for c in cases::float_histogram_string::cases() {
        c.fh.validate()
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert_eq!(c.expected, c.fh.to_string(), "{}", c.name);
    }
}

/// Port of upstream `TestFloatHistogramValidateNegativeHistogram`.
#[test]
fn float_histogram_validate_negative_histogram() {
    for c in cases::float_histogram_validate_negative_histogram::cases() {
        assert!(c.fh.validate().is_err(), "{}", c.name);
    }
}

/// Port of upstream `TestFloatHistogramReduceResolution`.
#[test]
fn float_histogram_reduce_resolution() {
    for mut tc in cases::float_histogram_reduce_resolution::cases() {
        let res = tc.origin.reduce_resolution(tc.target_schema);
        if !tc.error_msg.is_empty() {
            let err = res.unwrap_err();
            assert_eq!(tc.error_msg, err.to_string(), "{}", tc.name);
            // The returned error should be a histogram.Error.
            assert!(err.is_histogram_error(), "{}", tc.name);
            continue;
        }
        res.unwrap_or_else(|e| panic!("{}: {e}", tc.name));
        assert_eq!(tc.target.unwrap(), tc.origin, "{}", tc.name);
    }
}

/// Port of upstream `TestFloatHistogramTrimBucketsInPlace`.
#[test]
fn float_histogram_trim_buckets_in_place() {
    // Schema 0 native histogram with buckets straddling a trim point of 4.
    let new_hist = || FloatHistogram {
        schema: 0,
        count: 30.0,
        sum: 100.0,
        positive_spans: vec![sp(0, 4)],
        // Bucket upper bounds: 1, 2, 4, 8.
        positive_buckets: vec![5.0, 5.0, 10.0, 10.0],
        ..Default::default()
    };

    // Mutates the receiver and returns it.
    let mut h = new_hist();
    let got: *const FloatHistogram = h.trim_buckets(4.0, true);
    // The returned histogram is the receiver, not a copy.
    assert!(std::ptr::eq(got, &h));
    // The bucket entirely above the trim point (upper bound 8) is dropped.
    assert_ne!(new_hist(), h);

    // Copy preserves the original.
    let h = new_hist();
    let trimmed = h.copy().trim_buckets(4.0, true).clone();
    assert_eq!(new_hist(), h);
    assert_ne!(h, trimmed);
}

/// `test_expression` output, against strings printed by upstream
/// `FloatHistogram.TestExpression` (upstream has no test of its own).
#[test]
fn float_histogram_test_expression() {
    let h = FloatHistogram {
        schema: 1,
        count: 19.0,
        sum: 2.7,
        zero_threshold: 0.001,
        zero_count: 4.0,
        counter_reset_hint: CounterResetHint::GaugeType,
        positive_spans: vec![sp(-1, 2), sp(1, 2)],
        positive_buckets: vec![1.0, 2.0, 3.0, 4.0],
        negative_spans: vec![sp(2, 1)],
        negative_buckets: vec![5.0],
        ..Default::default()
    };
    assert_eq!(
        "{{schema:1 count:19 sum:2.7 z_bucket:4 z_bucket_w:0.001 counter_reset_hint:gauge offset:-1 buckets:[1 2 0 3 4] n_offset:2 n_buckets:[5]}}",
        h.test_expression()
    );
    let h = FloatHistogram {
        schema: CUSTOM_BUCKETS_SCHEMA,
        count: 3.0,
        sum: 1e7,
        counter_reset_hint: CounterResetHint::NotCounterReset,
        positive_spans: vec![sp(0, 2)],
        positive_buckets: vec![1.0, 2.0],
        custom_values: cv(&[0.5, 1.0]),
        ..Default::default()
    };
    assert_eq!(
        "{{schema:-53 count:3 sum:1e+07 custom_values:[0.5 1] counter_reset_hint:not_reset buckets:[1 2]}}",
        h.test_expression()
    );
    assert_eq!("{{}}", FloatHistogram::default().test_expression());
}

/// Cases of `extra_cases_test.go` for paths the upstream tables do not
/// cover: a zero threshold that cuts a populated negative bucket (so the
/// zero count is computed again with a larger threshold), and KahanAdd
/// reducing a receiver that carries compensation terms.
#[test]
fn extra_add() {
    for c in cases::extra_add::cases() {
        let mut a = c.in1.copy();
        a.add(&c.in2).unwrap();
        a.compact(0);
        assert_eq!(c.expected_add, a, "{}: add", c.name);

        let mut k = c.in1.copy();
        let (comp, _) = k
            .kahan_add(&c.in2, c.comp.as_ref().map(FloatHistogram::copy))
            .unwrap();
        assert_eq!(c.expected_kahan, k.copy(), "{}: kahan_add", c.name);
        assert_eq!(
            c.expected_comp,
            comp.copy(),
            "{}: kahan_add compensation",
            c.name
        );

        assert_eq!(
            c.reset_in2_after_in1,
            c.in2.detect_reset(&c.in1),
            "{}: detect_reset",
            c.name
        );
    }
}

/// Not upstream's: there, an empty first span panics or puts a bucket in the
/// wrong place. Every pair of layouts must add up to the counts by index.
#[test]
fn adding_to_an_empty_first_span() {
    let layouts = [
        vec![],
        vec![sp(0, 0)],
        vec![sp(0, 1)],
        vec![sp(0, 0), sp(0, 2)],
        vec![sp(0, 0), sp(2, 1)],
        vec![sp(-1, 0), sp(1, 0), sp(1, 2)],
        vec![sp(-1, 1), sp(0, 0), sp(1, 2)],
        vec![sp(1, 2), sp(0, 0)],
    ];
    let histogram = |spans: &Vec<Span>, unit: f64| {
        let buckets: Vec<f64> = (1..=spans.iter().map(|s| s.length).sum::<u32>())
            .map(|i| f64::from(i) * unit)
            .collect();
        FloatHistogram {
            count: 2.0 * buckets.iter().sum::<f64>(),
            positive_spans: spans.clone(),
            positive_buckets: buckets.clone(),
            negative_spans: spans.clone(),
            negative_buckets: buckets,
            ..FloatHistogram::default()
        }
    };
    let by_index = |spans: &[Span], buckets: &[f64]| {
        let mut counts = std::collections::BTreeMap::new();
        let (mut index, mut buckets) = (0, buckets.iter());
        for span in spans {
            index += span.offset;
            for _ in 0..span.length {
                counts.insert(index, *buckets.next().expect("a bucket for each index"));
                index += 1;
            }
        }
        assert_eq!(buckets.next(), None, "a bucket outside the spans");
        counts
    };
    for a in &layouts {
        for b in &layouts {
            let (left, right) = (histogram(a, 1.0), histogram(b, 10.0));
            let mut want = by_index(&left.positive_spans, &left.positive_buckets);
            for (index, n) in by_index(&right.positive_spans, &right.positive_buckets) {
                *want.entry(index).or_insert(0.0) += n;
            }
            let mut plain = left.clone();
            plain.add(&right).unwrap();
            let mut kahan = left.clone();
            let (compensation, _) = kahan.kahan_add(&right, None).unwrap();
            assert_eq!(
                compensation.positive_buckets.len(),
                kahan.positive_buckets.len()
            );
            for h in [plain, kahan] {
                assert_eq!(
                    by_index(&h.positive_spans, &h.positive_buckets),
                    want,
                    "{a:?} + {b:?}"
                );
                assert_eq!(
                    by_index(&h.negative_spans, &h.negative_buckets),
                    want,
                    "{a:?} + {b:?}"
                );
            }
        }
    }
}
