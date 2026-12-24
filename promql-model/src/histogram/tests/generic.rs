//! Port of upstream `generic_test.go`.

use super::cases;
use crate::histogram::generic::{
    get_bound_exponential, must_reduce_resolution, must_reduce_resolution_in_place,
};
use crate::histogram::*;

/// Port of upstream `TestGetBoundExponential`.
#[test]
fn get_bound_exponential_matches_go() {
    for s in cases::get_bound_exponential::cases() {
        let got = get_bound_exponential(s.idx, s.schema);
        assert_eq!(s.want, got, "idx {}, schema {}", s.idx, s.schema);
    }
}

/// Port of upstream `TestBucketFractionBelow`.
#[test]
fn bucket_fraction_below() {
    for s in cases::bucket_fraction_below::cases() {
        let got = s.bucket.fraction_below(s.v, s.linear);
        assert!(
            (s.want - got).abs() <= 1e-12,
            "{}: want {}, got {}",
            s.name,
            s.want,
            got
        );
    }
}

/// Port of upstream `TestReduceResolutionHistogram`.
#[test]
fn reduce_resolution_histogram() {
    for tc in cases::reduce_resolution_histogram::cases() {
        let (spans, buckets) =
            must_reduce_resolution(&tc.spans, &tc.buckets, tc.schema, tc.target_schema, true);
        assert_eq!(tc.expected_spans, spans);
        assert_eq!(tc.expected_buckets, buckets);

        // Output reuses the input vectors.
        let (mut spans, mut buckets) = (tc.spans.clone(), tc.buckets.clone());
        let (spans_ptr, buckets_ptr) = (spans.as_ptr(), buckets.as_ptr());
        must_reduce_resolution_in_place(
            &mut spans,
            &mut buckets,
            tc.schema,
            tc.target_schema,
            true,
        );
        assert_eq!(tc.expected_spans, spans);
        assert_eq!(tc.expected_buckets, buckets);
        assert_eq!(spans_ptr, spans.as_ptr());
        assert_eq!(buckets_ptr, buckets.as_ptr());
    }
}

/// Port of upstream `TestReduceResolutionFloatHistogram`.
#[test]
fn reduce_resolution_float_histogram() {
    for tc in cases::reduce_resolution_float_histogram::cases() {
        let (spans, buckets) =
            must_reduce_resolution(&tc.spans, &tc.buckets, tc.schema, tc.target_schema, false);
        assert_eq!(tc.expected_spans, spans);
        assert_eq!(tc.expected_buckets, buckets);

        let (mut spans, mut buckets) = (tc.spans.clone(), tc.buckets.clone());
        let (spans_ptr, buckets_ptr) = (spans.as_ptr(), buckets.as_ptr());
        must_reduce_resolution_in_place(
            &mut spans,
            &mut buckets,
            tc.schema,
            tc.target_schema,
            false,
        );
        assert_eq!(tc.expected_spans, spans);
        assert_eq!(tc.expected_buckets, buckets);
        assert_eq!(spans_ptr, spans.as_ptr());
        assert_eq!(buckets_ptr, buckets.as_ptr());
    }
}

/// Port of upstream `TestCustomBucketBoundsMatch`.
#[test]
fn custom_bucket_bounds_match_cases() {
    for tt in cases::custom_bucket_bounds_match::cases() {
        let got = custom_bucket_bounds_match(&tt.c1, &tt.c2);
        assert_eq!(tt.want, got, "{}", tt.name);
        // Test commutativity.
        assert_eq!(
            got,
            custom_bucket_bounds_match(&tt.c2, &tt.c1),
            "{}",
            tt.name
        );
    }
}

/// The error messages are user visible; these are the strings upstream
/// prints for the wrapped errors.
#[test]
fn error_messages_match_go() {
    assert_eq!(
        invalid_schema_error(9).to_string(),
        "histogram has an invalid schema, which must be between -4 and 8 for exponential buckets, or -53 for custom buckets, got schema 9"
    );
    assert!(invalid_schema_error(9).is(&HistogramError::InvalidSchema));
    assert_eq!(
        unknown_schema_error(60).to_string(),
        "histogram has an unknown schema, which must be between -9 and 52 for exponential buckets, or -53 for custom buckets, got schema 60"
    );
    let h = FloatHistogram {
        schema: CUSTOM_BUCKETS_SCHEMA,
        positive_spans: vec![Span {
            offset: 0,
            length: 1,
        }],
        positive_buckets: vec![1.0],
        custom_values: std::sync::Arc::from(&[2.0, 1.0][..]),
        ..Default::default()
    };
    let err = h.validate().unwrap_err();
    assert_eq!(
        err.to_string(),
        "custom buckets: previous bound is 2.000000 and current is 1.000000: histogram custom bounds must be in strictly increasing order"
    );
    assert!(err.is(&HistogramError::CustomBucketsInvalid));
    assert!(err.is_histogram_error());
    let h = FloatHistogram {
        count: -1.5,
        ..Default::default()
    };
    assert_eq!(
        h.validate().unwrap_err().to_string(),
        "observation count is  -1.5: histogram's observation count is negative"
    );
}

/// Upstream loops forever at the pinned commit; prometheus#21016 fixes it.
#[test]
fn a_nan_zero_threshold_is_an_error_that_changes_nothing() {
    let histogram = |zero_threshold, counter_reset_hint| FloatHistogram {
        zero_threshold,
        counter_reset_hint,
        zero_count: 1.0,
        count: 3.0,
        sum: 10.0,
        positive_spans: vec![Span {
            offset: 0,
            length: 1,
        }],
        positive_buckets: vec![2.0],
        ..FloatHistogram::default()
    };
    let nan = histogram(f64::NAN, CounterResetHint::CounterReset);
    assert_eq!(nan.validate(), Err(HistogramError::ZeroThresholdNaN));

    for (a, b) in [(f64::NAN, 0.001), (0.001, f64::NAN), (f64::NAN, f64::NAN)] {
        let mut h = histogram(a, CounterResetHint::CounterReset);
        let other = histogram(b, CounterResetHint::NotCounterReset);
        // NaN is not equal to itself, so compare the formatted histograms.
        let before = format!("{h:?}");
        assert!(h
            .add(&other)
            .unwrap_err()
            .is(&HistogramError::ZeroThresholdNaN));
        assert!(h
            .sub(&other)
            .unwrap_err()
            .is(&HistogramError::ZeroThresholdNaN));
        let kahan = h.kahan_add(&other, None).unwrap_err();
        assert!(kahan.is(&HistogramError::ZeroThresholdNaN));
        assert_eq!(format!("{h:?}"), before);
    }
}
