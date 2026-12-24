//! Port of `model/histogram/float_histogram.go`.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use super::generic::{
    check_histogram_buckets, check_histogram_custom_bounds, check_histogram_spans, compact_buckets,
    custom_bucket_bounds_match, get_bound, get_bound_exponential, invalid_schema_error,
    is_custom_buckets_schema, is_exponential_schema, must_reduce_resolution,
    must_reduce_resolution_in_place, reduce_resolution, reduce_resolution_in_place, target_idx,
    Bucket, HistogramError, StrippedBucket, CUSTOM_BUCKETS_SCHEMA,
};
use super::gofmt::fmt_g;
use super::kahansum;
use super::{CounterResetHint, Span};

/// Mirrors upstream `FloatHistogram`: counts are float64 and bucket counts
/// are absolute, not deltas.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FloatHistogram {
    pub counter_reset_hint: CounterResetHint,
    /// -4..=8 for exponential schemas, -53 for custom buckets.
    pub schema: i32,
    pub zero_threshold: f64,
    pub zero_count: f64,
    pub count: f64,
    /// Also used as the stale marker.
    pub sum: f64,
    pub positive_spans: Vec<Span>,
    pub negative_spans: Vec<Span>,
    pub positive_buckets: Vec<f64>,
    pub negative_buckets: Vec<f64>,
    /// Custom bucket upper bounds; shared by reference as upstream interns
    /// them. Empty unless the schema is the custom-buckets schema.
    ///
    /// Upstream tells a nil slice from an empty one (`Validate` rejects an
    /// exponential histogram with non-nil custom values); here empty is
    /// nil.
    pub custom_values: Arc<[f64]>,
}

/// The warnings of [`FloatHistogram::add`], [`FloatHistogram::sub`] and
/// [`FloatHistogram::kahan_add`], upstream's extra boolean returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AddOutcome {
    /// One histogram had [`CounterResetHint::CounterReset`] and the other
    /// [`CounterResetHint::NotCounterReset`]; the receiver's hint is now
    /// unknown.
    pub counter_reset_collision: bool,
    /// The custom bounds differed and were reconciled to their
    /// intersection.
    pub nhcb_bounds_reconciled: bool,
}

impl FloatHistogram {
    /// Port of upstream `FloatHistogram.UsesCustomBuckets`.
    pub fn uses_custom_buckets(&self) -> bool {
        is_custom_buckets_schema(self.schema)
    }

    /// Port of upstream `FloatHistogram.Copy`.
    ///
    /// Unlike `Clone`, it drops the fields the schema does not use: a
    /// custom-buckets copy has no zero bucket and no negative buckets, an
    /// exponential copy no custom values.
    pub fn copy(&self) -> FloatHistogram {
        let mut c = FloatHistogram {
            counter_reset_hint: self.counter_reset_hint,
            schema: self.schema,
            count: self.count,
            sum: self.sum,
            positive_spans: self.positive_spans.clone(),
            positive_buckets: self.positive_buckets.clone(),
            ..Default::default()
        };
        if self.uses_custom_buckets() {
            // Custom values are interned, so no need to copy them.
            c.custom_values = Arc::clone(&self.custom_values);
        } else {
            c.zero_threshold = self.zero_threshold;
            c.zero_count = self.zero_count;
            c.negative_spans = self.negative_spans.clone();
            c.negative_buckets = self.negative_buckets.clone();
        }
        c
    }

    /// Port of upstream `FloatHistogram.CopyTo`: a deep copy into `to`,
    /// reusing its allocations.
    pub fn copy_to(&self, to: &mut FloatHistogram) {
        to.counter_reset_hint = self.counter_reset_hint;
        to.schema = self.schema;
        to.count = self.count;
        to.sum = self.sum;

        if self.uses_custom_buckets() {
            to.zero_threshold = 0.0;
            to.zero_count = 0.0;
            to.negative_spans.clear();
            to.negative_buckets.clear();
            // Custom values are interned, so no need to copy them.
            to.custom_values = Arc::clone(&self.custom_values);
        } else {
            to.zero_threshold = self.zero_threshold;
            to.zero_count = self.zero_count;
            to.negative_spans.clear();
            to.negative_spans.extend_from_slice(&self.negative_spans);
            to.negative_buckets.clear();
            to.negative_buckets
                .extend_from_slice(&self.negative_buckets);
            to.custom_values = Arc::default();
        }

        to.positive_spans.clear();
        to.positive_spans.extend_from_slice(&self.positive_spans);
        to.positive_buckets.clear();
        to.positive_buckets
            .extend_from_slice(&self.positive_buckets);
    }

    /// Port of upstream `FloatHistogram.CopyToSchema`: like
    /// [`copy`](Self::copy), but the copy has `target_schema`, which must be
    /// at most the receiver's schema.
    ///
    /// Panics on a custom-buckets receiver or target, or a higher target
    /// schema (programming errors upstream). Fails if the resolution must be
    /// reduced and the bucket layout is invalid.
    pub fn copy_to_schema(&self, target_schema: i32) -> Result<FloatHistogram, HistogramError> {
        if target_schema == self.schema {
            // Fast path.
            return Ok(self.copy());
        }
        if self.uses_custom_buckets() {
            panic!("cannot reduce resolution to {target_schema} when there are custom buckets");
        }
        if is_custom_buckets_schema(target_schema) {
            panic!("cannot reduce resolution to custom buckets schema");
        }
        if target_schema > self.schema {
            panic!(
                "cannot copy from schema {} to {}",
                self.schema, target_schema
            );
        }
        let (positive_spans, positive_buckets) = reduce_resolution(
            &self.positive_spans,
            &self.positive_buckets,
            self.schema,
            target_schema,
            false,
        )?;
        let (negative_spans, negative_buckets) = reduce_resolution(
            &self.negative_spans,
            &self.negative_buckets,
            self.schema,
            target_schema,
            false,
        )?;
        Ok(FloatHistogram {
            counter_reset_hint: self.counter_reset_hint,
            schema: target_schema,
            zero_threshold: self.zero_threshold,
            zero_count: self.zero_count,
            count: self.count,
            sum: self.sum,
            positive_spans,
            negative_spans,
            positive_buckets,
            negative_buckets,
            custom_values: Arc::default(),
        })
    }

    /// Port of upstream `FloatHistogram.TestExpression`: the histogram in
    /// the series syntax of the PromQL test framework and promtool rule
    /// tests, e.g. `{{schema:1 count:5 sum:10 buckets:[2 3]}}`.
    ///
    /// Panics if compaction leaves more than one span on a side.
    pub fn test_expression(&self) -> String {
        let mut res: Vec<String> = Vec::new();
        let mut m = self.copy();
        // Compact to reduce the number of positive and negative spans to 1.
        m.compact(usize::MAX);

        if m.schema != 0 {
            res.push(format!("schema:{}", m.schema));
        }
        if m.count != 0.0 {
            res.push(format!("count:{}", fmt_g(m.count)));
        }
        if m.sum != 0.0 {
            res.push(format!("sum:{}", fmt_g(m.sum)));
        }
        if m.zero_count != 0.0 {
            res.push(format!("z_bucket:{}", fmt_g(m.zero_count)));
        }
        if m.zero_threshold != 0.0 {
            res.push(format!("z_bucket_w:{}", fmt_g(m.zero_threshold)));
        }
        if m.uses_custom_buckets() {
            // Go's %g on a []float64.
            let values: Vec<String> = m.custom_values.iter().map(|v| fmt_g(*v)).collect();
            res.push(format!("custom_values:[{}]", values.join(" ")));
        }

        match m.counter_reset_hint {
            // Unknown is the default, don't add anything.
            CounterResetHint::UnknownCounterReset => {}
            CounterResetHint::CounterReset => res.push("counter_reset_hint:reset".to_string()),
            CounterResetHint::NotCounterReset => {
                res.push("counter_reset_hint:not_reset".to_string())
            }
            CounterResetHint::GaugeType => res.push("counter_reset_hint:gauge".to_string()),
        }

        let mut add_buckets =
            |kind: &str, buckets_key: &str, offset_key: &str, buckets: &[f64], spans: &[Span]| {
                if spans.len() > 1 {
                    panic!("histogram with multiple {kind} spans not supported");
                }
                for span in spans {
                    if span.offset != 0 {
                        res.push(format!("{offset_key}:{}", span.offset));
                    }
                }
                if !buckets.is_empty() {
                    let b: Vec<String> = buckets.iter().map(|v| fmt_g(*v)).collect();
                    res.push(format!("{buckets_key}:[{}]", b.join(" ")));
                }
            };
        add_buckets(
            "positive",
            "buckets",
            "offset",
            &m.positive_buckets,
            &m.positive_spans,
        );
        add_buckets(
            "negative",
            "n_buckets",
            "n_offset",
            &m.negative_buckets,
            &m.negative_spans,
        );
        format!("{{{{{}}}}}", res.join(" "))
    }

    /// Port of upstream `FloatHistogram.ZeroBucket`. Panics for custom
    /// buckets, which have no zero bucket.
    pub fn zero_bucket(&self) -> Bucket<f64> {
        if self.uses_custom_buckets() {
            panic!("histograms with custom buckets have no zero bucket");
        }
        Bucket {
            lower: -self.zero_threshold,
            upper: self.zero_threshold,
            lower_inclusive: true,
            upper_inclusive: true,
            count: self.zero_count,
            // Index is irrelevant for the zero bucket.
            index: 0,
        }
    }

    /// Port of upstream `FloatHistogram.Mul`: scales all counts and the sum
    /// in place. A negative factor makes the histogram a gauge.
    pub fn mul(&mut self, factor: f64) -> &mut Self {
        self.zero_count *= factor;
        self.count *= factor;
        self.sum *= factor;
        for b in &mut self.positive_buckets {
            *b *= factor;
        }
        for b in &mut self.negative_buckets {
            *b *= factor;
        }
        if factor < 0.0 {
            self.counter_reset_hint = CounterResetHint::GaugeType;
        }
        self
    }

    /// Port of upstream `FloatHistogram.Div`: like [`mul`](Self::mul), but
    /// divides. Dividing by zero (either sign) sets the counts and sum to
    /// ±Inf or NaN, removes all buckets and keeps the counter reset hint.
    pub fn div(&mut self, scalar: f64) -> &mut Self {
        self.zero_count /= scalar;
        self.count /= scalar;
        self.sum /= scalar;
        // Division by zero removes all buckets.
        if scalar == 0.0 {
            self.positive_buckets.clear();
            self.negative_buckets.clear();
            self.positive_spans.clear();
            self.negative_spans.clear();
            return self;
        }
        for b in &mut self.positive_buckets {
            *b /= scalar;
        }
        for b in &mut self.negative_buckets {
            *b /= scalar;
        }
        if scalar < 0.0 {
            self.counter_reset_hint = CounterResetHint::GaugeType;
        }
        self
    }

    /// Port of upstream `FloatHistogram.Add`: adds `other` to the receiver
    /// in place, inserting buckets it lacks. The result may have empty
    /// buckets or adjacent spans; [`compact`](Self::compact) normalizes
    /// them.
    ///
    /// Zero thresholds and schemas are reconciled (the higher schema is
    /// reduced). Exponential and custom-bucket histograms cannot be mixed;
    /// differing custom bounds are reconciled to their intersection. Fails,
    /// leaving both histograms unmodified, on mixed schemas or if the
    /// histogram to reduce has an invalid bucket layout.
    pub fn add(&mut self, other: &FloatHistogram) -> Result<AddOutcome, HistogramError> {
        self.add_or_sub(other, false)
    }

    /// Port of upstream `FloatHistogram.Sub`: like [`add`](Self::add), but
    /// subtracts. The counter reset hint is adjusted as for `add`, which
    /// suits incremental mean calculation; the PromQL `-` operator has to
    /// set [`CounterResetHint::GaugeType`] afterwards.
    pub fn sub(&mut self, other: &FloatHistogram) -> Result<AddOutcome, HistogramError> {
        self.add_or_sub(other, true)
    }

    /// The shared body of upstream `Add` and `Sub`, which differ only in the
    /// sign of `other`.
    fn add_or_sub(
        &mut self,
        other: &FloatHistogram,
        negative: bool,
    ) -> Result<AddOutcome, HistogramError> {
        self.check_schema_and_bounds(other)?;
        check_spans_for_resolution_reduction(self, other)?;
        let mut outcome = AddOutcome {
            counter_reset_collision: self.adjust_counter_reset(other),
            nhcb_bounds_reconciled: false,
        };
        if !self.uses_custom_buckets() {
            let (other_zero_count, _) = self.reconcile_zero_buckets(other, None);
            if negative {
                self.zero_count -= other_zero_count;
            } else {
                self.zero_count += other_zero_count;
            }
        }
        if negative {
            self.count -= other.count;
            self.sum -= other.sum;
        } else {
            self.count += other.count;
            self.sum += other.sum;
        }

        if self.uses_custom_buckets() {
            if custom_bucket_bounds_match(&self.custom_values, &other.custom_values) {
                add_buckets(
                    self.schema,
                    self.zero_threshold,
                    negative,
                    &mut self.positive_spans,
                    &mut self.positive_buckets,
                    &other.positive_spans,
                    &other.positive_buckets,
                );
            } else {
                outcome.nhcb_bounds_reconciled = true;
                let intersected =
                    intersect_custom_bucket_bounds(&self.custom_values, &other.custom_values);
                // Map both histograms to the intersected layout.
                add_custom_buckets_with_mismatches(
                    negative,
                    &mut self.positive_spans,
                    &mut self.positive_buckets,
                    &self.custom_values,
                    &other.positive_spans,
                    &other.positive_buckets,
                    &other.custom_values,
                    None,
                    &intersected,
                );
                self.custom_values = intersected;
            }
            return Ok(outcome);
        }

        let mut other_positive = (
            Cow::Borrowed(&other.positive_spans[..]),
            Cow::Borrowed(&other.positive_buckets[..]),
        );
        let mut other_negative = (
            Cow::Borrowed(&other.negative_spans[..]),
            Cow::Borrowed(&other.negative_buckets[..]),
        );
        if other.schema < self.schema {
            must_reduce_resolution_in_place(
                &mut self.positive_spans,
                &mut self.positive_buckets,
                self.schema,
                other.schema,
                false,
            );
            must_reduce_resolution_in_place(
                &mut self.negative_spans,
                &mut self.negative_buckets,
                self.schema,
                other.schema,
                false,
            );
            self.schema = other.schema;
        } else if other.schema > self.schema {
            let (s, b) = must_reduce_resolution(
                &other.positive_spans,
                &other.positive_buckets,
                other.schema,
                self.schema,
                false,
            );
            other_positive = (Cow::Owned(s), Cow::Owned(b));
            let (s, b) = must_reduce_resolution(
                &other.negative_spans,
                &other.negative_buckets,
                other.schema,
                self.schema,
                false,
            );
            other_negative = (Cow::Owned(s), Cow::Owned(b));
        }

        add_buckets(
            self.schema,
            self.zero_threshold,
            negative,
            &mut self.positive_spans,
            &mut self.positive_buckets,
            &other_positive.0,
            &other_positive.1,
        );
        add_buckets(
            self.schema,
            self.zero_threshold,
            negative,
            &mut self.negative_spans,
            &mut self.negative_buckets,
            &other_negative.0,
            &other_negative.1,
        );
        Ok(outcome)
    }

    /// Port of upstream `FloatHistogram.KahanAdd`: like [`add`](Self::add),
    /// but with Kahan summation. `c` holds the compensation terms; `None`
    /// starts a new compensation histogram. Returns the updated
    /// compensation histogram, which has the receiver's layout; add it to
    /// the receiver to get the compensated sum.
    ///
    /// Unlike `add`, upstream does not validate the bucket layout before it
    /// reduces a resolution: an invalid layout panics. On error, `c` is
    /// dropped.
    pub fn kahan_add(
        &mut self,
        other: &FloatHistogram,
        c: Option<FloatHistogram>,
    ) -> Result<(FloatHistogram, AddOutcome), HistogramError> {
        self.check_schema_and_bounds(other)?;
        let mut outcome = AddOutcome {
            counter_reset_collision: self.adjust_counter_reset(other),
            nhcb_bounds_reconciled: false,
        };
        let mut c = c.unwrap_or_else(|| self.new_compensation_histogram());

        if !self.uses_custom_buckets() {
            let (other_zero_count, other_c_zero_count) =
                self.reconcile_zero_buckets(other, Some(&mut c));
            (self.zero_count, c.zero_count) =
                kahansum::inc(other_zero_count, self.zero_count, c.zero_count);
            (self.zero_count, c.zero_count) =
                kahansum::inc(other_c_zero_count, self.zero_count, c.zero_count);
        }
        (self.count, c.count) = kahansum::inc(other.count, self.count, c.count);
        (self.sum, c.sum) = kahansum::inc(other.sum, self.sum, c.sum);

        if self.uses_custom_buckets() {
            if custom_bucket_bounds_match(&self.custom_values, &other.custom_values) {
                kahan_add_buckets(
                    self.schema,
                    self.zero_threshold,
                    false,
                    &mut self.positive_spans,
                    &mut self.positive_buckets,
                    &other.positive_spans,
                    &other.positive_buckets,
                    &mut c.positive_buckets,
                    None,
                );
            } else {
                outcome.nhcb_bounds_reconciled = true;
                let intersected =
                    intersect_custom_bucket_bounds(&self.custom_values, &other.custom_values);
                // Map both histograms to the intersected layout.
                c.positive_buckets = add_custom_buckets_with_mismatches(
                    false,
                    &mut self.positive_spans,
                    &mut self.positive_buckets,
                    &self.custom_values,
                    &other.positive_spans,
                    &other.positive_buckets,
                    &other.custom_values,
                    Some(&c.positive_buckets),
                    &intersected,
                );
                self.custom_values = Arc::clone(&intersected);
                c.custom_values = intersected;
            }
            c.positive_spans.clone_from(&self.positive_spans);
            return Ok((c, outcome));
        }

        let mut other_positive = (
            Cow::Borrowed(&other.positive_spans[..]),
            Cow::Borrowed(&other.positive_buckets[..]),
            None::<Vec<f64>>,
        );
        let mut other_negative = (
            Cow::Borrowed(&other.negative_spans[..]),
            Cow::Borrowed(&other.negative_buckets[..]),
            None::<Vec<f64>>,
        );
        if other.schema < self.schema {
            kahan_reduce_resolution_in_place(
                &mut self.positive_spans,
                &mut self.positive_buckets,
                &mut c.positive_buckets,
                self.schema,
                other.schema,
            );
            kahan_reduce_resolution_in_place(
                &mut self.negative_spans,
                &mut self.negative_buckets,
                &mut c.negative_buckets,
                self.schema,
                other.schema,
            );
            self.schema = other.schema;
        } else if other.schema > self.schema {
            if !other.positive_buckets.is_empty() {
                let mut s = other.positive_spans.clone();
                let mut b = other.positive_buckets.clone();
                let mut cb = vec![0.0; b.len()];
                kahan_reduce_resolution_in_place(
                    &mut s,
                    &mut b,
                    &mut cb,
                    other.schema,
                    self.schema,
                );
                other_positive = (Cow::Owned(s), Cow::Owned(b), Some(cb));
            }
            if !other.negative_buckets.is_empty() {
                let mut s = other.negative_spans.clone();
                let mut b = other.negative_buckets.clone();
                let mut cb = vec![0.0; b.len()];
                kahan_reduce_resolution_in_place(
                    &mut s,
                    &mut b,
                    &mut cb,
                    other.schema,
                    self.schema,
                );
                other_negative = (Cow::Owned(s), Cow::Owned(b), Some(cb));
            }
        }

        kahan_add_buckets(
            self.schema,
            self.zero_threshold,
            false,
            &mut self.positive_spans,
            &mut self.positive_buckets,
            &other_positive.0,
            &other_positive.1,
            &mut c.positive_buckets,
            other_positive.2.as_deref(),
        );
        kahan_add_buckets(
            self.schema,
            self.zero_threshold,
            false,
            &mut self.negative_spans,
            &mut self.negative_buckets,
            &other_negative.0,
            &other_negative.1,
            &mut c.negative_buckets,
            other_negative.2.as_deref(),
        );

        c.schema = self.schema;
        c.zero_threshold = self.zero_threshold;
        c.positive_spans.clone_from(&self.positive_spans);
        c.negative_spans.clone_from(&self.negative_spans);
        Ok((c, outcome))
    }

    /// Port of upstream `FloatHistogram.Equals`: exact data equality. The
    /// bucket layouts must match (spans may differ by empty spans), and
    /// counts, sum and bucket values are compared by bit pattern, so NaN
    /// equals the same NaN. Fields the schema does not use are ignored,
    /// except where a difference could still change behavior.
    pub fn equals(&self, h2: &FloatHistogram) -> bool {
        if self.schema != h2.schema
            || self.count.to_bits() != h2.count.to_bits()
            || self.sum.to_bits() != h2.sum.to_bits()
        {
            return false;
        }
        if self.uses_custom_buckets()
            && !custom_bucket_bounds_match(&self.custom_values, &h2.custom_values)
        {
            return false;
        }
        if self.zero_threshold != h2.zero_threshold
            || self.zero_count.to_bits() != h2.zero_count.to_bits()
        {
            return false;
        }
        spans_match(&self.negative_spans, &h2.negative_spans)
            && float_buckets_match(&self.negative_buckets, &h2.negative_buckets)
            && spans_match(&self.positive_spans, &h2.positive_spans)
            && float_buckets_match(&self.positive_buckets, &h2.positive_buckets)
    }

    /// Port of upstream `FloatHistogram.Size`: the memory size upstream
    /// accounts for the histogram, using the 64-bit Go layout (a 168-byte
    /// struct plus 8 bytes per span, bucket and custom value), not this
    /// struct's layout. Kept as upstream so that limits behave the same.
    pub fn size(&self) -> usize {
        let pos_span_size = self.positive_spans.len() * 8;
        let neg_span_size = self.negative_spans.len() * 8;
        let pos_bucket_size = self.positive_buckets.len() * 8;
        let neg_bucket_size = self.negative_buckets.len() * 8;
        let custom_bound_size = self.custom_values.len() * 8;
        let struct_size = 168;
        struct_size
            + pos_span_size
            + neg_span_size
            + pos_bucket_size
            + neg_bucket_size
            + custom_bound_size
    }

    /// Port of upstream `FloatHistogram.Compact`, in place: removes empty
    /// buckets at the start and end of each span, merges spans at most
    /// `max_empty_buckets` apart, and splits spans with more consecutive
    /// empty buckets than that. Upstream recommends 0 unless you know
    /// better; `usize::MAX` stands in for `math.MaxInt`.
    pub fn compact(&mut self, max_empty_buckets: usize) -> &mut Self {
        compact_buckets(
            &mut self.positive_buckets,
            None,
            &mut self.positive_spans,
            max_empty_buckets,
            false,
        );
        compact_buckets(
            &mut self.negative_buckets,
            None,
            &mut self.negative_spans,
            max_empty_buckets,
            false,
        );
        self
    }

    /// Port of upstream `FloatHistogram.kahanCompact`: compacts the receiver
    /// and keeps the compensation buckets of `c` aligned.
    pub(crate) fn kahan_compact(&mut self, max_empty_buckets: usize, c: &mut FloatHistogram) {
        compact_buckets(
            &mut self.positive_buckets,
            Some(&mut c.positive_buckets),
            &mut self.positive_spans,
            max_empty_buckets,
            false,
        );
        compact_buckets(
            &mut self.negative_buckets,
            Some(&mut c.negative_buckets),
            &mut self.negative_spans,
            max_empty_buckets,
            false,
        );
    }

    /// Port of upstream `FloatHistogram.DetectReset`: whether the receiver
    /// is a counter reset relative to `previous`.
    ///
    /// The hints [`CounterResetHint::CounterReset`] and
    /// [`CounterResetHint::NotCounterReset`] answer directly. Otherwise it
    /// is a reset if any count (bucket, zero bucket or total, not the sum)
    /// decreased, or a populated bucket of `previous` is missing. A higher
    /// schema or lower zero threshold is a reset; for a lower schema or a
    /// higher zero threshold, `previous` is compared as if converted (it is
    /// not modified). Gauge histograms are treated as counters.
    pub fn detect_reset(&self, previous: &FloatHistogram) -> bool {
        if self.counter_reset_hint == CounterResetHint::CounterReset {
            return true;
        }
        if self.counter_reset_hint == CounterResetHint::NotCounterReset {
            return false;
        }
        // UnknownCounterReset needs the detailed work. So does GaugeType,
        // which should not happen, but PromQL lets users apply counter
        // functions to gauge histograms (with a warning).
        if self.count < previous.count {
            return true;
        }
        if self.uses_custom_buckets() {
            if !previous.uses_custom_buckets() {
                // Something changed or the application restarted.
                return true;
            }
            if !custom_bucket_bounds_match(&self.custom_values, &previous.custom_values) {
                // Check whether any reconciled bucket value decreased.
                return self.detect_reset_with_mismatched_custom_bounds(
                    previous,
                    &self.custom_values,
                    &previous.custom_values,
                );
            }
        }
        if self.schema > previous.schema {
            return true;
        }
        if self.zero_threshold < previous.zero_threshold {
            // ZeroThreshold decreased.
            return true;
        }
        let (previous_zero_count, new_threshold, _) =
            previous.zero_count_for_larger_threshold(self.zero_threshold, None);
        if new_threshold != self.zero_threshold {
            // ZeroThreshold is within a populated bucket in the previous
            // histogram.
            return true;
        }
        if self.zero_count < previous_zero_count {
            return true;
        }
        let mut curr_it = self.float_bucket_iterator(true, self.zero_threshold, self.schema);
        let mut prev_it = previous.float_bucket_iterator(true, self.zero_threshold, self.schema);
        if detect_reset(&mut curr_it, &mut prev_it) {
            return true;
        }
        let mut curr_it = self.float_bucket_iterator(false, self.zero_threshold, self.schema);
        let mut prev_it = previous.float_bucket_iterator(false, self.zero_threshold, self.schema);
        detect_reset(&mut curr_it, &mut prev_it)
    }

    /// Port of upstream `FloatHistogram.PositiveBucketIterator`: positive
    /// buckets in ascending order, starting next to the zero bucket.
    pub fn positive_bucket_iterator(&self) -> FloatBucketIterator<'_> {
        self.float_bucket_iterator(true, 0.0, self.schema)
    }

    /// Port of upstream `FloatHistogram.NegativeBucketIterator`: negative
    /// buckets in descending order, starting next to the zero bucket.
    pub fn negative_bucket_iterator(&self) -> FloatBucketIterator<'_> {
        self.float_bucket_iterator(false, 0.0, self.schema)
    }

    /// Port of upstream `FloatHistogram.PositiveReverseBucketIterator`:
    /// positive buckets in descending order, starting at the highest.
    pub fn positive_reverse_bucket_iterator(&self) -> ReverseFloatBucketIterator<'_> {
        ReverseFloatBucketIterator::new(
            &self.positive_spans,
            &self.positive_buckets,
            self.schema,
            true,
            &self.custom_values,
        )
    }

    /// Port of upstream `FloatHistogram.NegativeReverseBucketIterator`:
    /// negative buckets in ascending order, starting at the lowest.
    pub fn negative_reverse_bucket_iterator(&self) -> ReverseFloatBucketIterator<'_> {
        ReverseFloatBucketIterator::new(
            &self.negative_spans,
            &self.negative_buckets,
            self.schema,
            false,
            &[],
        )
    }

    /// Port of upstream `FloatHistogram.AllBucketIterator`: negative, zero
    /// and positive buckets in ascending order. A bucket next to the zero
    /// bucket that overlaps it is clipped to the zero threshold. The zero
    /// bucket is only yielded if its count is positive.
    pub fn all_bucket_iterator(&self) -> AllFloatBucketIterator<'_> {
        AllFloatBucketIterator {
            h: self,
            left: ReverseFloatBucketIterator::new(
                &self.negative_spans,
                &self.negative_buckets,
                self.schema,
                false,
                &[],
            ),
            right: self.float_bucket_iterator(true, 0.0, self.schema),
            state: -1,
        }
    }

    /// Port of upstream `FloatHistogram.AllReverseBucketIterator`: like
    /// [`all_bucket_iterator`](Self::all_bucket_iterator), in descending
    /// order.
    pub fn all_reverse_bucket_iterator(&self) -> AllFloatBucketIterator<'_> {
        AllFloatBucketIterator {
            h: self,
            left: ReverseFloatBucketIterator::new(
                &self.positive_spans,
                &self.positive_buckets,
                self.schema,
                true,
                &self.custom_values,
            ),
            right: self.float_bucket_iterator(false, 0.0, self.schema),
            state: -1,
        }
    }

    /// Port of upstream `FloatHistogram.Validate`: spans match the buckets,
    /// no count is negative, and no field the schema does not use is set.
    /// `count` is not checked against the bucket sum, as rounding would
    /// cause false positives.
    pub fn validate(&self) -> Result<(), HistogramError> {
        if is_custom_buckets_schema(self.schema) {
            check_histogram_custom_bounds(
                &self.custom_values,
                &self.positive_spans,
                self.positive_buckets.len(),
            )
            .map_err(|e| HistogramError::wrap("custom buckets", e))?;
            if self.zero_count != 0.0 {
                return Err(HistogramError::CustomBucketsZeroCount);
            }
            if self.zero_threshold != 0.0 {
                return Err(HistogramError::CustomBucketsZeroThresh);
            }
            if !self.negative_spans.is_empty() {
                return Err(HistogramError::CustomBucketsNegSpans);
            }
            if !self.negative_buckets.is_empty() {
                return Err(HistogramError::CustomBucketsNegBuckets);
            }
        } else if is_exponential_schema(self.schema) {
            check_histogram_spans(&self.positive_spans, self.positive_buckets.len())
                .map_err(|e| HistogramError::wrap("positive side", e))?;
            check_histogram_spans(&self.negative_spans, self.negative_buckets.len())
                .map_err(|e| HistogramError::wrap("negative side", e))?;
            check_histogram_buckets(&self.negative_buckets, false)
                .map_err(|e| HistogramError::wrap("negative side", e))?;
            if self.zero_count < 0.0 {
                return Err(HistogramError::wrap(
                    format!(
                        "zero bucket has observation count of {}",
                        fmt_g(self.zero_count)
                    ),
                    HistogramError::NegativeBucketCount,
                ));
            }
            if self.zero_threshold.is_nan() {
                return Err(HistogramError::ZeroThresholdNaN);
            }
            if !self.custom_values.is_empty() {
                return Err(HistogramError::ExpSchemaCustomBounds);
            }
        } else {
            return Err(invalid_schema_error(self.schema));
        }
        if self.count < 0.0 {
            // The double space is upstream's.
            return Err(HistogramError::wrap(
                format!("observation count is  {}", fmt_g(self.count)),
                HistogramError::NegativeCount,
            ));
        }
        check_histogram_buckets(&self.positive_buckets, false)
            .map_err(|e| HistogramError::wrap("positive side", e))?;
        Ok(())
    }

    /// Port of upstream `FloatHistogram.zeroCountForLargerThreshold`: the
    /// zero count the histogram would have with the larger (or equal)
    /// threshold, the threshold actually needed (moved up to the bound of
    /// a populated bucket it would cut), and the matching zero count of the
    /// compensation histogram `c`. Panics on a smaller threshold.
    fn zero_count_for_larger_threshold(
        &self,
        mut larger_threshold: f64,
        c: Option<&FloatHistogram>,
    ) -> (f64, f64, f64) {
        let mut c_zero_count = c.map_or(0.0, |c| c.zero_count);
        // Fast path.
        if larger_threshold == self.zero_threshold {
            return (self.zero_count, larger_threshold, c_zero_count);
        }
        if larger_threshold < self.zero_threshold {
            panic!(
                "new threshold {larger_threshold:.6} is less than old threshold {:.6}",
                self.zero_threshold
            );
        }
        'outer: loop {
            // Upstream resets only the zero count when it starts over, not
            // the compensation term, so a restart adds the compensation of
            // the positive buckets twice. Kept for parity.
            let mut h_zero_count = self.zero_count;
            for (buckets_idx, b) in self.positive_bucket_iterator().enumerate() {
                if b.lower >= larger_threshold {
                    break;
                }
                // Bucket to be merged into zero bucket.
                (h_zero_count, c_zero_count) = kahansum::inc(b.count, h_zero_count, c_zero_count);
                if let Some(c) = c {
                    (h_zero_count, c_zero_count) =
                        kahansum::inc(c.positive_buckets[buckets_idx], h_zero_count, c_zero_count);
                }
                if b.upper > larger_threshold {
                    // New threshold ended up within a bucket. If it is
                    // populated, adjust the threshold.
                    if b.count != 0.0 {
                        larger_threshold = b.upper;
                    }
                    break;
                }
            }
            for (buckets_idx, b) in self.negative_bucket_iterator().enumerate() {
                if b.upper <= -larger_threshold {
                    break;
                }
                // Bucket to be merged into zero bucket.
                (h_zero_count, c_zero_count) = kahansum::inc(b.count, h_zero_count, c_zero_count);
                if let Some(c) = c {
                    (h_zero_count, c_zero_count) =
                        kahansum::inc(c.negative_buckets[buckets_idx], h_zero_count, c_zero_count);
                }
                if b.lower < -larger_threshold {
                    // New threshold ended up within a bucket. If it is
                    // populated, adjust the threshold and redo the whole
                    // thing, because the positive side is now wrong.
                    if b.count != 0.0 {
                        larger_threshold = -b.lower;
                        continue 'outer;
                    }
                    break;
                }
            }
            return (h_zero_count, larger_threshold, c_zero_count);
        }
    }

    /// Port of upstream `FloatHistogram.trimBucketsInZeroBucket`: removes
    /// the buckets within the zero bucket, assuming the threshold is at a
    /// bucket boundary and their counts are already in the zero count.
    fn trim_buckets_in_zero_bucket(&mut self, c: Option<&mut FloatHistogram>) {
        let zero_threshold = self.zero_threshold;
        let n_pos = self
            .positive_bucket_iterator()
            .take_while(|b| b.lower < zero_threshold)
            .count();
        let n_neg = self
            .negative_bucket_iterator()
            .take_while(|b| b.upper > -zero_threshold)
            .count();
        self.positive_buckets[..n_pos].fill(0.0);
        self.negative_buckets[..n_neg].fill(0.0);
        // Upstream abuses Compact to trim the buckets set to zero above.
        match c {
            Some(c) => {
                c.positive_buckets[..n_pos].fill(0.0);
                c.negative_buckets[..n_neg].fill(0.0);
                self.kahan_compact(0, c);
            }
            None => {
                self.compact(0);
            }
        }
    }

    /// Port of upstream `FloatHistogram.reconcileZeroBuckets`: widens the
    /// receiver's zero bucket (and that of the compensation histogram `c`)
    /// until it covers both zero buckets without cutting a populated bucket
    /// of either histogram. Returns the zero count `other` would have with
    /// that threshold and its compensation term; `other` is not modified.
    fn reconcile_zero_buckets(
        &mut self,
        other: &FloatHistogram,
        mut c: Option<&mut FloatHistogram>,
    ) -> (f64, f64) {
        let mut other_zero_count = other.zero_count;
        let mut other_zero_threshold = other.zero_threshold;
        let mut other_c_zero_count = 0.0;

        while other_zero_threshold != self.zero_threshold {
            if self.zero_threshold > other_zero_threshold {
                (other_zero_count, other_zero_threshold, other_c_zero_count) =
                    other.zero_count_for_larger_threshold(self.zero_threshold, None);
            }
            if other_zero_threshold > self.zero_threshold {
                let (zero_count, zero_threshold, c_zero_count) =
                    self.zero_count_for_larger_threshold(other_zero_threshold, c.as_deref());
                self.zero_count = zero_count;
                self.zero_threshold = zero_threshold;
                if let Some(c) = c.as_deref_mut() {
                    c.zero_count = c_zero_count;
                }
                self.trim_buckets_in_zero_bucket(c.as_deref_mut());
            }
        }
        (other_zero_count, other_c_zero_count)
    }

    /// Port of upstream `FloatHistogram.floatBucketIterator`, the low-level
    /// bucket iterator constructor.
    ///
    /// For exponential schemas, buckets whose upper bound's absolute value
    /// is at most `absolute_start_value` are skipped. Buckets are merged to
    /// `target_schema`, which must not be above the schema. Panics if
    /// custom and exponential schemas would be mixed.
    pub(crate) fn float_bucket_iterator(
        &self,
        positive: bool,
        absolute_start_value: f64,
        target_schema: i32,
    ) -> FloatBucketIterator<'_> {
        if self.uses_custom_buckets() && target_schema != self.schema {
            panic!("cannot merge from custom buckets schema to exponential schema");
        }
        if !self.uses_custom_buckets() && is_custom_buckets_schema(target_schema) {
            panic!("cannot merge from exponential buckets schema to custom schema");
        }
        if target_schema > self.schema {
            panic!(
                "cannot merge from schema {} to {}",
                self.schema, target_schema
            );
        }
        let (spans, buckets, custom_values): (&[Span], &[f64], &[f64]) = if positive {
            (
                &self.positive_spans,
                &self.positive_buckets,
                &self.custom_values,
            )
        } else {
            (&self.negative_spans, &self.negative_buckets, &[])
        };
        FloatBucketIterator {
            schema: self.schema,
            spans,
            buckets,
            positive,
            custom_values,
            spans_idx: 0,
            idx_in_span: 0,
            buckets_idx: 0,
            curr_count: 0.0,
            curr_idx: 0,
            target_schema,
            orig_idx: 0,
            absolute_start_value,
            bound_reached_start_value: absolute_start_value == 0.0,
        }
    }

    /// Port of upstream `FloatHistogram.detectResetWithMismatchedCustomBounds`:
    /// whether any bucket count decreased, comparing both custom-bucket
    /// histograms on the intersection of their bounds without allocating.
    /// Panics unless both use custom buckets.
    fn detect_reset_with_mismatched_custom_bounds(
        &self,
        previous: &FloatHistogram,
        curr_bounds: &[f64],
        prev_bounds: &[f64],
    ) -> bool {
        if self.schema != CUSTOM_BUCKETS_SCHEMA || previous.schema != CUSTOM_BUCKETS_SCHEMA {
            panic!("detectResetWithMismatchedCustomBounds called with non-NHCB schema");
        }
        let mut curr_it = self.float_bucket_iterator(true, 0.0, CUSTOM_BUCKETS_SCHEMA);
        let mut prev_it = previous.float_bucket_iterator(true, 0.0, CUSTOM_BUCKETS_SCHEMA);

        // Sums the buckets up to `bound`; returns the sum, the first bucket
        // above `bound`, and whether there is one.
        let rollup_sum_for_bound = |iter: &mut FloatBucketIterator<'_>,
                                    iter_started: bool,
                                    mut iter_bucket: Bucket<f64>,
                                    bound: f64|
         -> (f64, Bucket<f64>, bool) {
            if !iter_started {
                if !iter.advance() {
                    return (0.0, Bucket::default(), false);
                }
                iter_bucket = iter.at();
            }
            let mut sum = 0.0;
            while iter_bucket.upper <= bound {
                sum += iter_bucket.count;
                if !iter.advance() {
                    return (sum, Bucket::default(), false);
                }
                iter_bucket = iter.at();
            }
            (sum, iter_bucket, true)
        };

        let (mut curr_bound_idx, mut prev_bound_idx) = (0usize, 0usize);
        let (mut curr_bucket, mut prev_bucket) = (Bucket::default(), Bucket::default());
        let (mut curr_iter_started, mut curr_has_more) = (false, false);
        let (mut prev_iter_started, mut prev_has_more) = (false, false);

        while curr_bound_idx <= curr_bounds.len() && prev_bound_idx <= prev_bounds.len() {
            let curr_bound = curr_bounds
                .get(curr_bound_idx)
                .copied()
                .unwrap_or(f64::INFINITY);
            let prev_bound = prev_bounds
                .get(prev_bound_idx)
                .copied()
                .unwrap_or(f64::INFINITY);

            if curr_bound == prev_bound {
                // Check the matching bound, rolling up lesser buckets that
                // have not been accounted for yet.
                let mut curr_rollup_sum = 0.0;
                if !curr_iter_started || curr_has_more {
                    (curr_rollup_sum, curr_bucket, curr_has_more) = rollup_sum_for_bound(
                        &mut curr_it,
                        curr_iter_started,
                        curr_bucket,
                        curr_bound,
                    );
                    curr_iter_started = true;
                }
                let mut prev_rollup_sum = 0.0;
                if !prev_iter_started || prev_has_more {
                    (prev_rollup_sum, prev_bucket, prev_has_more) = rollup_sum_for_bound(
                        &mut prev_it,
                        prev_iter_started,
                        prev_bucket,
                        curr_bound,
                    );
                    prev_iter_started = true;
                }
                if curr_rollup_sum < prev_rollup_sum {
                    return true;
                }
                curr_bound_idx += 1;
                prev_bound_idx += 1;
            } else if curr_bound < prev_bound {
                curr_bound_idx += 1;
            } else {
                prev_bound_idx += 1;
            }
        }
        false
    }

    /// Port of upstream `FloatHistogram.ReduceResolution`: reduces the
    /// buckets to `target_schema` in place.
    ///
    /// Fails if the target schema is not lower, either schema is the
    /// custom-buckets schema (these three are not `histogram.Error`s
    /// upstream), or the spans are invalid. On a span error the failing
    /// side is left empty and the schema unchanged, as upstream.
    pub fn reduce_resolution(&mut self, target_schema: i32) -> Result<(), HistogramError> {
        if self.uses_custom_buckets() {
            return Err(HistogramError::Other(
                "cannot reduce resolution when there are custom buckets".to_string(),
            ));
        }
        if is_custom_buckets_schema(target_schema) {
            return Err(HistogramError::Other(
                "cannot reduce resolution to custom buckets schema".to_string(),
            ));
        }
        if target_schema >= self.schema {
            return Err(HistogramError::Other(format!(
                "cannot reduce resolution from schema {} to {}",
                self.schema, target_schema
            )));
        }
        reduce_resolution_in_place(
            &mut self.positive_spans,
            &mut self.positive_buckets,
            self.schema,
            target_schema,
            false,
        )?;
        reduce_resolution_in_place(
            &mut self.negative_spans,
            &mut self.negative_buckets,
            self.schema,
            target_schema,
            false,
        )?;
        self.schema = target_schema;
        Ok(())
    }

    /// Port of upstream `FloatHistogram.newCompensationHistogram`: a
    /// compensation histogram for Kahan summation with the receiver's
    /// layout and zero buckets.
    fn new_compensation_histogram(&self) -> FloatHistogram {
        let mut c = FloatHistogram {
            counter_reset_hint: self.counter_reset_hint,
            schema: self.schema,
            zero_threshold: self.zero_threshold,
            custom_values: Arc::clone(&self.custom_values),
            positive_buckets: vec![0.0; self.positive_buckets.len()],
            positive_spans: self.positive_spans.clone(),
            negative_spans: self.negative_spans.clone(),
            ..Default::default()
        };
        if !self.uses_custom_buckets() {
            c.negative_buckets = vec![0.0; self.negative_buckets.len()];
        }
        c
    }

    /// Port of upstream `FloatHistogram.checkSchemaAndBounds`: both
    /// histograms are exponential or both use custom buckets. Rejects NaN zero
    /// thresholds too, as prometheus#21016 does: NaN equals no threshold, so
    /// `reconcile_zero_buckets` would never end.
    fn check_schema_and_bounds(&self, other: &FloatHistogram) -> Result<(), HistogramError> {
        if self.uses_custom_buckets() != other.uses_custom_buckets() {
            return Err(HistogramError::IncompatibleSchema);
        }
        if self.zero_threshold.is_nan() || other.zero_threshold.is_nan() {
            return Err(HistogramError::ZeroThresholdNaN);
        }
        Ok(())
    }

    /// Port of upstream `FloatHistogram.adjustCounterReset`, for addition
    /// and subtraction. Returns true on a collision of
    /// [`CounterResetHint::CounterReset`] and
    /// [`CounterResetHint::NotCounterReset`], which makes the receiver's
    /// hint unknown.
    fn adjust_counter_reset(&mut self, other: &FloatHistogram) -> bool {
        use CounterResetHint::*;
        if other.counter_reset_hint == self.counter_reset_hint {
            // Adding apples to apples, all good.
        } else if self.counter_reset_hint == GaugeType {
            // Adding something else to a gauge: the outcome is a gauge.
        } else if other.counter_reset_hint == GaugeType {
            self.counter_reset_hint = GaugeType;
        } else if self.counter_reset_hint == UnknownCounterReset {
            // Could still be legitimate; the outcome is unknown.
        } else if other.counter_reset_hint == UnknownCounterReset {
            self.counter_reset_hint = UnknownCounterReset;
        } else {
            // A direct collision of CounterReset and NotCounterReset.
            self.counter_reset_hint = UnknownCounterReset;
            return true;
        }
        false
    }

    /// Port of upstream `FloatHistogram.HasOverflow`: whether any count,
    /// the sum or a custom value is infinite.
    pub fn has_overflow(&self) -> bool {
        if self.zero_count.is_infinite() || self.count.is_infinite() || self.sum.is_infinite() {
            return true;
        }
        self.positive_buckets
            .iter()
            .chain(self.negative_buckets.iter())
            .chain(self.custom_values.iter())
            .any(|v| v.is_infinite())
    }

    /// Port of upstream `FloatHistogram.TrimBuckets`, in place: keeps the
    /// observations below `rhs` if `is_upper_trim`, else above, by
    /// interpolating within the bucket that contains `rhs`. Count and sum
    /// are recomputed (the sum from bucket midpoints) only if a bucket
    /// changed.
    pub fn trim_buckets(&mut self, rhs: f64, is_upper_trim: bool) -> &mut Self {
        let mut updated_count = 0.0;
        let mut updated_sum = 0.0;
        let mut trimmed_buckets = false;
        let is_custom_bucket = self.uses_custom_buckets();
        let mut has_positive = false;
        let mut has_negative = false;

        // The iterators borrow the buckets they would update, so the kept
        // counts are collected first.
        let mut keep: Vec<(usize, f64)> = Vec::new();
        for (i, bucket) in self.positive_bucket_iterator().enumerate() {
            if bucket.count == 0.0 {
                continue;
            }
            has_positive = true;
            let (keep_count, bucket_midpoint) =
                trim_bucket(&bucket, rhs, is_upper_trim, true, is_custom_bucket);
            updated_count += keep_count;
            updated_sum += bucket_midpoint * keep_count;
            keep.push((i, keep_count));
        }
        for (i, keep_count) in keep.drain(..) {
            if self.positive_buckets[i] != keep_count {
                self.positive_buckets[i] = keep_count;
                trimmed_buckets = true;
            }
        }
        for (i, bucket) in self.negative_bucket_iterator().enumerate() {
            if bucket.count == 0.0 {
                continue;
            }
            has_negative = true;
            let (keep_count, bucket_midpoint) =
                trim_bucket(&bucket, rhs, is_upper_trim, false, is_custom_bucket);
            updated_count += keep_count;
            updated_sum += bucket_midpoint * keep_count;
            keep.push((i, keep_count));
        }
        for (i, keep_count) in keep.drain(..) {
            if self.negative_buckets[i] != keep_count {
                self.negative_buckets[i] = keep_count;
                trimmed_buckets = true;
            }
        }

        // Handle the zero count bucket.
        if self.zero_count > 0.0 {
            let (keep_count, bucket_midpoint) = compute_zero_bucket_trim(
                &self.zero_bucket(),
                rhs,
                has_negative,
                has_positive,
                is_upper_trim,
            );
            if self.zero_count != keep_count {
                self.zero_count = keep_count;
                trimmed_buckets = true;
            }
            updated_sum += bucket_midpoint * keep_count;
            updated_count += keep_count;
        }

        if trimmed_buckets {
            // Only update the totals if some buckets were trimmed.
            self.count = updated_count;
            self.sum = updated_sum;
            self.compact(0);
        }
        self
    }
}

/// Port of upstream `FloatHistogram.String`, e.g.
/// `{count:5, sum:10, [-1,-0.5):1, [-0.001,0.001]:2, (0.5,1]:2}`. Empty
/// buckets are left out, as is a zero bucket with a zero count.
impl fmt::Display for FloatHistogram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{count:{}, sum:{}", fmt_g(self.count), fmt_g(self.sum))?;
        let n_buckets: Vec<Bucket<f64>> = self
            .negative_bucket_iterator()
            .filter(|b| b.count != 0.0)
            .collect();
        for b in n_buckets.iter().rev() {
            write!(f, ", {b}")?;
        }
        if self.zero_count != 0.0 {
            write!(f, ", {}", self.zero_bucket())?;
        }
        for b in self.positive_bucket_iterator() {
            if b.count != 0.0 {
                write!(f, ", {b}")?;
            }
        }
        f.write_str("}")
    }
}

/// Port of upstream `checkSpansForResolutionReduction`: fails if whichever
/// histogram `add`/`sub` would reduce has an invalid layout, before either
/// is modified. Checks what makes `reduceResolution` fail.
fn check_spans_for_resolution_reduction(
    h: &FloatHistogram,
    other: &FloatHistogram,
) -> Result<(), HistogramError> {
    let to_reduce = if other.schema < h.schema {
        h
    } else if other.schema > h.schema {
        other
    } else {
        return Ok(());
    };
    check_histogram_spans(&to_reduce.positive_spans, to_reduce.positive_buckets.len())?;
    check_histogram_spans(&to_reduce.negative_spans, to_reduce.negative_buckets.len())
}

/// Port of upstream `detectReset`: whether `curr_it` misses a populated
/// bucket of `prev_it` or has a lower count in a matching bucket.
fn detect_reset(
    curr_it: &mut FloatBucketIterator<'_>,
    prev_it: &mut FloatBucketIterator<'_>,
) -> bool {
    if !prev_it.advance() {
        return false; // No buckets in previous histogram, nothing can be reset.
    }
    let mut prev_bucket = prev_it.stripped_at();
    // Whether any remaining bucket of the previous histogram is populated.
    let rest_populated = |prev_it: &mut FloatBucketIterator<'_>,
                          mut prev_bucket: StrippedBucket<f64>| loop {
        if prev_bucket.count != 0.0 {
            return true;
        }
        if !prev_it.advance() {
            return false;
        }
        prev_bucket = prev_it.stripped_at();
    };
    if !curr_it.advance() {
        // No bucket in current, but at least one in previous.
        return rest_populated(prev_it, prev_bucket);
    }
    let mut curr_bucket = curr_it.stripped_at();
    loop {
        // Forward curr_it until we find the bucket corresponding to
        // prev_bucket.
        while curr_bucket.index < prev_bucket.index {
            if !curr_it.advance() {
                // The previous histogram has a bucket the current one does
                // not have: a reset unless the rest is unpopulated.
                return rest_populated(prev_it, prev_bucket);
            }
            curr_bucket = curr_it.stripped_at();
        }
        if curr_bucket.index > prev_bucket.index {
            // The previous histogram has a bucket the current one does not
            // have. If it is populated, it is a reset.
            if prev_bucket.count != 0.0 {
                return true;
            }
        } else if curr_bucket.count < prev_bucket.count {
            // Corresponding buckets in both iterators.
            return true;
        }
        if !prev_it.advance() {
            // Reached the end of prev_it without finding offending buckets.
            return false;
        }
        prev_bucket = prev_it.stripped_at();
    }
}

/// The bucket at index `idx` with `count`. Port of upstream
/// `baseBucketIterator.at`.
fn bucket_at(
    idx: i32,
    count: f64,
    positive: bool,
    schema: i32,
    custom_values: &[f64],
) -> Bucket<f64> {
    let (lower, upper) = if positive {
        (
            get_bound(idx.wrapping_sub(1), schema, custom_values),
            get_bound(idx, schema, custom_values),
        )
    } else {
        (
            -get_bound(idx, schema, custom_values),
            -get_bound(idx.wrapping_sub(1), schema, custom_values),
        )
    };
    let (lower_inclusive, upper_inclusive) = if is_custom_buckets_schema(schema) {
        (idx == 0, true)
    } else {
        (lower < 0.0, upper > 0.0)
    };
    Bucket {
        lower,
        upper,
        lower_inclusive,
        upper_inclusive,
        count,
        index: idx,
    }
}

/// Port of upstream `floatBucketIterator`: iterates the buckets of one
/// side in ascending index order, optionally merged into a lower schema.
/// Built by [`FloatHistogram::positive_bucket_iterator`] and
/// [`FloatHistogram::negative_bucket_iterator`].
#[derive(Debug, Clone)]
pub struct FloatBucketIterator<'a> {
    schema: i32,
    spans: &'a [Span],
    buckets: &'a [f64],
    positive: bool,
    custom_values: &'a [f64],
    spans_idx: usize,
    idx_in_span: u32,
    buckets_idx: usize,
    curr_count: f64,
    curr_idx: i32,
    /// The schema to merge to; at most `schema`.
    target_schema: i32,
    /// The bucket index within the original schema.
    orig_idx: i32,
    /// Never return buckets with an upper bound at or below this value.
    absolute_start_value: f64,
    /// Whether a bound has reached `absolute_start_value` already.
    bound_reached_start_value: bool,
}

impl FloatBucketIterator<'_> {
    /// Port of upstream `floatBucketIterator.At`, in the target schema.
    fn at(&self) -> Bucket<f64> {
        bucket_at(
            self.curr_idx,
            self.curr_count,
            self.positive,
            self.target_schema,
            self.custom_values,
        )
    }

    /// Port of upstream `baseBucketIterator.strippedAt`.
    fn stripped_at(&self) -> StrippedBucket<f64> {
        StrippedBucket {
            count: self.curr_count,
            index: self.curr_idx,
        }
    }

    /// Port of upstream `floatBucketIterator.Next`.
    fn advance(&mut self) -> bool {
        loop {
            if self.spans_idx >= self.spans.len() {
                return false;
            }
            let mut span = self.spans[self.spans_idx];

            if self.schema == self.target_schema {
                // Fast path for the common case.
                if self.buckets_idx == 0 {
                    // Seed the index for the first bucket.
                    self.curr_idx = span.offset;
                } else {
                    self.curr_idx = self.curr_idx.wrapping_add(1);
                }
                if self.buckets_idx >= self.buckets.len() {
                    // Only an invalid histogram gets here.
                    return false;
                }
                while self.idx_in_span >= span.length {
                    // The current span is exhausted (or has length 0).
                    self.idx_in_span = 0;
                    self.spans_idx += 1;
                    if self.spans_idx >= self.spans.len() {
                        return false;
                    }
                    span = self.spans[self.spans_idx];
                    self.curr_idx = self.curr_idx.wrapping_add(span.offset);
                }
                self.curr_count = self.buckets[self.buckets_idx];
                self.idx_in_span += 1;
                self.buckets_idx += 1;
            } else {
                // Work on copies so that we can look at the next bucket and
                // roll back if it belongs to the next target bucket.
                let (mut orig_idx, mut spans_idx, mut idx_in_span) =
                    (self.orig_idx, self.spans_idx, self.idx_in_span);
                let mut first_pass = true;
                self.curr_count = 0.0;

                // Merge all buckets of the original schema that fall into
                // one bucket of the target schema.
                'merge: loop {
                    if self.buckets_idx == 0 {
                        // Seed the index for the first bucket.
                        orig_idx = span.offset;
                    } else {
                        orig_idx = orig_idx.wrapping_add(1);
                    }
                    if self.buckets_idx >= self.buckets.len() {
                        // Only an invalid histogram gets here.
                        if first_pass {
                            return false;
                        }
                        break 'merge;
                    }
                    while idx_in_span >= span.length {
                        // The current span is exhausted (or has length 0).
                        idx_in_span = 0;
                        spans_idx += 1;
                        if spans_idx >= self.spans.len() {
                            if first_pass {
                                return false;
                            }
                            break 'merge;
                        }
                        span = self.spans[spans_idx];
                        orig_idx = orig_idx.wrapping_add(span.offset);
                    }
                    let curr_idx = target_idx(orig_idx, self.schema, self.target_schema);
                    if first_pass {
                        self.curr_idx = curr_idx;
                        first_pass = false;
                    } else if curr_idx != self.curr_idx {
                        // Reached the next bucket in the target schema.
                        break 'merge;
                    }
                    self.curr_count += self.buckets[self.buckets_idx];
                    idx_in_span += 1;
                    self.buckets_idx += 1;
                    (self.orig_idx, self.spans_idx, self.idx_in_span) =
                        (orig_idx, spans_idx, idx_in_span);
                }
            }

            // Skip buckets before absolute_start_value for exponential
            // schemas (upstream recurses).
            if !self.bound_reached_start_value
                && is_exponential_schema(self.target_schema)
                && get_bound_exponential(self.curr_idx, self.target_schema)
                    <= self.absolute_start_value
            {
                continue;
            }
            self.bound_reached_start_value = true;
            return true;
        }
    }
}

impl Iterator for FloatBucketIterator<'_> {
    type Item = Bucket<f64>;

    fn next(&mut self) -> Option<Bucket<f64>> {
        self.advance().then(|| self.at())
    }
}

/// Port of upstream `reverseFloatBucketIterator`: iterates the buckets of
/// one side in descending index order. Built by
/// [`FloatHistogram::positive_reverse_bucket_iterator`] and
/// [`FloatHistogram::negative_reverse_bucket_iterator`].
#[derive(Debug, Clone)]
pub struct ReverseFloatBucketIterator<'a> {
    schema: i32,
    spans: &'a [Span],
    buckets: &'a [f64],
    positive: bool,
    custom_values: &'a [f64],
    spans_idx: isize,
    /// Signed, so that exhaustion shows as -1.
    idx_in_span: i32,
    buckets_idx: isize,
    curr_count: f64,
    curr_idx: i32,
}

impl<'a> ReverseFloatBucketIterator<'a> {
    /// Port of upstream `newReverseFloatBucketIterator`.
    fn new(
        spans: &'a [Span],
        buckets: &'a [f64],
        schema: i32,
        positive: bool,
        custom_values: &'a [f64],
    ) -> Self {
        let spans_idx = spans.len() as isize - 1;
        let idx_in_span = spans
            .last()
            .map_or(0, |s| (s.length as i32).wrapping_sub(1));
        let curr_idx = spans.iter().fold(0i32, |acc, s| {
            acc.wrapping_add(s.offset).wrapping_add(s.length as i32)
        });
        ReverseFloatBucketIterator {
            schema,
            spans,
            buckets,
            positive,
            custom_values,
            spans_idx,
            idx_in_span,
            buckets_idx: buckets.len() as isize - 1,
            curr_count: 0.0,
            curr_idx,
        }
    }

    /// Port of upstream `reverseFloatBucketIterator.Next`.
    fn advance(&mut self) -> bool {
        self.curr_idx = self.curr_idx.wrapping_sub(1);
        if self.buckets_idx < 0 {
            return false;
        }
        while self.idx_in_span < 0 {
            // The current span is exhausted (or has length 0).
            self.spans_idx -= 1;
            if self.spans_idx < 0 {
                // Only an invalid histogram gets here.
                return false;
            }
            self.idx_in_span = (self.spans[self.spans_idx as usize].length as i32).wrapping_sub(1);
            self.curr_idx = self
                .curr_idx
                .wrapping_sub(self.spans[self.spans_idx as usize + 1].offset);
        }
        self.curr_count = self.buckets[self.buckets_idx as usize];
        self.buckets_idx -= 1;
        self.idx_in_span -= 1;
        true
    }

    fn at(&self) -> Bucket<f64> {
        bucket_at(
            self.curr_idx,
            self.curr_count,
            self.positive,
            self.schema,
            self.custom_values,
        )
    }
}

impl Iterator for ReverseFloatBucketIterator<'_> {
    type Item = Bucket<f64>;

    fn next(&mut self) -> Option<Bucket<f64>> {
        self.advance().then(|| self.at())
    }
}

/// Port of upstream `allFloatBucketIterator`. Built by
/// [`FloatHistogram::all_bucket_iterator`] and
/// [`FloatHistogram::all_reverse_bucket_iterator`].
#[derive(Debug, Clone)]
pub struct AllFloatBucketIterator<'a> {
    h: &'a FloatHistogram,
    left: ReverseFloatBucketIterator<'a>,
    right: FloatBucketIterator<'a>,
    /// -1: iterating `left`; 0: the zero bucket is next; 1: iterating
    /// `right`; anything else: done.
    state: i8,
}

impl Iterator for AllFloatBucketIterator<'_> {
    type Item = Bucket<f64>;

    /// Port of upstream `allFloatBucketIterator.Next`.
    fn next(&mut self) -> Option<Bucket<f64>> {
        let zt = self.h.zero_threshold;
        loop {
            match self.state {
                -1 => {
                    if self.left.advance() {
                        let mut b = self.left.at();
                        if b.upper < 0.0 && b.upper > -zt {
                            b.upper = -zt;
                        } else if b.lower > 0.0 && b.lower < zt {
                            b.lower = zt;
                        }
                        return Some(b);
                    }
                    self.state = 0;
                }
                0 => {
                    self.state = 1;
                    if self.h.zero_count > 0.0 {
                        return Some(self.h.zero_bucket());
                    }
                }
                1 => {
                    if self.right.advance() {
                        let mut b = self.right.at();
                        if b.lower > 0.0 && b.lower < zt {
                            b.lower = zt;
                        } else if b.upper < 0.0 && b.upper > -zt {
                            b.upper = -zt;
                        }
                        return Some(b);
                    }
                    self.state = 42;
                    return None;
                }
                _ => return None,
            }
        }
    }
}

/// Port of upstream `addBuckets`: adds (or, if `negative`, subtracts) the
/// buckets of B to those of A, inserting buckets A lacks. All buckets use
/// `schema`. Buckets of B with an absolute upper bound at or below
/// `threshold` are ignored (they are in the zero bucket).
fn add_buckets(
    schema: i32,
    threshold: f64,
    negative: bool,
    spans_a: &mut Vec<Span>,
    buckets_a: &mut Vec<f64>,
    spans_b: &[Span],
    buckets_b: &[f64],
) {
    add_buckets_impl(
        schema, threshold, negative, spans_a, buckets_a, spans_b, buckets_b, None,
    );
}

/// Port of upstream `kahanAddBuckets`: [`add_buckets`] with the Kahan
/// compensation buckets of A (kept aligned with A) and optionally of B.
#[allow(clippy::too_many_arguments)]
fn kahan_add_buckets(
    schema: i32,
    threshold: f64,
    negative: bool,
    spans_a: &mut Vec<Span>,
    buckets_a: &mut Vec<f64>,
    spans_b: &[Span],
    buckets_b: &[f64],
    compensation_buckets_a: &mut Vec<f64>,
    compensation_buckets_b: Option<&[f64]>,
) {
    add_buckets_impl(
        schema,
        threshold,
        negative,
        spans_a,
        buckets_a,
        spans_b,
        buckets_b,
        Some((compensation_buckets_a, compensation_buckets_b)),
    );
}

/// The body of upstream `addBuckets` and `kahanAddBuckets`, which are the
/// same walk except for how a bucket is summed: `kahan` is `None` for plain
/// addition.
#[allow(clippy::too_many_arguments)]
fn add_buckets_impl(
    schema: i32,
    threshold: f64,
    negative: bool,
    spans_a: &mut Vec<Span>,
    buckets_a: &mut Vec<f64>,
    spans_b: &[Span],
    buckets_b: &[f64],
    mut kahan: Option<(&mut Vec<f64>, Option<&[f64]>)>,
) {
    // Where A starts with an empty span, which `Validate` accepts and
    // instrumentation writes for a histogram without observations, upstream
    // takes the bucket at its offset for A's first: it panics if A has none,
    // and the query fails, or adds to a bucket further on. Go on from the
    // first span that holds a bucket.
    let empty = spans_a.iter().take_while(|span| span.length == 0).count();
    let skipped = spans_a
        .drain(..empty)
        .fold(0i32, |sum, span| sum.wrapping_add(span.offset));
    if let Some(first) = spans_a.first_mut() {
        first.offset = first.offset.wrapping_add(skipped);
    }

    let mut started = false; // Upstream's iSpan == -1.
    let mut i_span: usize = 0;
    let mut i_bucket: usize = 0;
    let mut i_in_span: i32 = 0;
    let mut index_a: i32 = 0;
    let mut index_b: i32 = 0;
    let mut b_idx_b: usize = 0;
    let mut lower_than_threshold = true;

    // Adds bucket B (and its compensation) to bucket i of A.
    let add_to = |buckets_a: &mut [f64],
                  comp_a: Option<&mut [f64]>,
                  i: usize,
                  bucket_b: f64,
                  comp_b: f64| match comp_a {
        None => buckets_a[i] += bucket_b,
        Some(comp_a) => {
            (buckets_a[i], comp_a[i]) = kahansum::inc(bucket_b, buckets_a[i], comp_a[i]);
            if comp_b != 0.0 {
                (buckets_a[i], comp_a[i]) = kahansum::inc(comp_b, buckets_a[i], comp_a[i]);
            }
        }
    };

    for span_b in spans_b {
        index_b = index_b.wrapping_add(span_b.offset);
        for _ in 0..span_b.length {
            'next: {
                if lower_than_threshold
                    && is_exponential_schema(schema)
                    && get_bound_exponential(index_b, schema) <= threshold
                {
                    break 'next;
                }
                lower_than_threshold = false;

                let mut bucket_b = buckets_b[b_idx_b];
                let mut comp_b = match &kahan {
                    Some((_, Some(cb))) => cb[b_idx_b],
                    _ => 0.0,
                };
                if negative {
                    bucket_b *= -1.0;
                    comp_b *= -1.0;
                }

                if !started {
                    if spans_a.is_empty() || spans_a[0].offset > index_b {
                        // Add bucket before all others.
                        buckets_a.insert(0, bucket_b);
                        if let Some((ca, _)) = kahan.as_mut() {
                            ca.insert(0, comp_b);
                        }
                        if !spans_a.is_empty() && spans_a[0].offset == index_b.wrapping_add(1) {
                            spans_a[0].length += 1;
                            spans_a[0].offset -= 1;
                            break 'next;
                        }
                        spans_a.insert(
                            0,
                            Span {
                                offset: index_b,
                                length: 1,
                            },
                        );
                        if spans_a.len() > 1 {
                            // Convert the absolute offset in the formerly
                            // first span to a relative offset.
                            spans_a[1].offset =
                                spans_a[1].offset.wrapping_sub(index_b.wrapping_add(1));
                        }
                        break 'next;
                    } else if spans_a[0].offset == index_b {
                        // Just add to first bucket.
                        add_to(
                            buckets_a,
                            kahan.as_mut().map(|(ca, _)| ca.as_mut_slice()),
                            0,
                            bucket_b,
                            comp_b,
                        );
                        break 'next;
                    }
                    started = true;
                    i_span = 0;
                    i_bucket = 0;
                    i_in_span = 0;
                    index_a = spans_a[0].offset;
                }
                let mut delta_index = index_b.wrapping_sub(index_a);
                loop {
                    let remaining_in_span = (spans_a[i_span].length as i32).wrapping_sub(i_in_span);
                    if delta_index < remaining_in_span {
                        // Bucket is in current span.
                        i_bucket = go_index(i_bucket, delta_index);
                        i_in_span += delta_index;
                        add_to(
                            buckets_a,
                            kahan.as_mut().map(|(ca, _)| ca.as_mut_slice()),
                            i_bucket,
                            bucket_b,
                            comp_b,
                        );
                        break;
                    }
                    delta_index -= remaining_in_span;
                    i_bucket = go_index(i_bucket, remaining_in_span);
                    i_span += 1;
                    if i_span == spans_a.len() || delta_index < spans_a[i_span].offset {
                        // Bucket is in gap behind previous span (or there
                        // are no further spans).
                        buckets_a.insert(i_bucket, bucket_b);
                        if let Some((ca, _)) = kahan.as_mut() {
                            ca.insert(i_bucket, comp_b);
                        }
                        if delta_index == 0 {
                            // Directly after previous span, extend it.
                            if i_span < spans_a.len() {
                                spans_a[i_span].offset -= 1;
                            }
                            i_span -= 1;
                            i_in_span = spans_a[i_span].length as i32;
                            spans_a[i_span].length += 1;
                        } else if i_span < spans_a.len()
                            && delta_index == spans_a[i_span].offset - 1
                        {
                            // Directly before next span, extend it.
                            i_in_span = 0;
                            spans_a[i_span].offset -= 1;
                            spans_a[i_span].length += 1;
                        } else {
                            // No next span, or it is not directly adjacent
                            // to the new bucket. Add a new span.
                            i_in_span = 0;
                            if i_span < spans_a.len() {
                                spans_a[i_span].offset -= delta_index + 1;
                            }
                            spans_a.insert(
                                i_span,
                                Span {
                                    length: 1,
                                    offset: delta_index,
                                },
                            );
                        }
                        break 'next;
                    }
                    // Try start of next span.
                    delta_index -= spans_a[i_span].offset;
                    i_in_span = 0;
                }
            }
            index_a = index_b;
            index_b = index_b.wrapping_add(1);
            b_idx_b += 1;
        }
    }
}

/// `i + int(delta)` for a Go slice index; panics where Go's index would be
/// negative.
fn go_index(i: usize, delta: i32) -> usize {
    usize::try_from(i as i64 + i64::from(delta)).expect("index out of range")
}

/// Port of upstream `floatBucketsMatch`: compares bucket values by bit
/// pattern.
fn float_buckets_match(b1: &[f64], b2: &[f64]) -> bool {
    b1.len() == b2.len() && b1.iter().zip(b2).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Port of upstream `spansMatch` (in histogram.go): whether both span lists
/// describe the same bucket layout, ignoring zero-length spans.
fn spans_match(s1: &[Span], s2: &[Span]) -> bool {
    if s1.is_empty() && s2.is_empty() {
        return true;
    }
    let (mut s1idx, mut s2idx) = (0, 0);
    loop {
        if s1idx >= s1.len() {
            return all_empty_spans(&s2[s2idx..]);
        }
        if s2idx >= s2.len() {
            return all_empty_spans(&s1[s1idx..]);
        }
        let (mut curr_s1, mut curr_s2) = (s1[s1idx], s2[s2idx]);
        s1idx += 1;
        s2idx += 1;
        if curr_s1.length == 0 {
            // Add consecutive zero-length spans until a non-zero span.
            while s1idx < s1.len() && s1[s1idx].length == 0 {
                curr_s1.offset = curr_s1.offset.wrapping_add(s1[s1idx].offset);
                s1idx += 1;
            }
            if s1idx < s1.len() {
                curr_s1.offset = curr_s1.offset.wrapping_add(s1[s1idx].offset);
                curr_s1.length = s1[s1idx].length;
                s1idx += 1;
            }
        }
        if curr_s2.length == 0 {
            while s2idx < s2.len() && s2[s2idx].length == 0 {
                curr_s2.offset = curr_s2.offset.wrapping_add(s2[s2idx].offset);
                s2idx += 1;
            }
            if s2idx < s2.len() {
                curr_s2.offset = curr_s2.offset.wrapping_add(s2[s2idx].offset);
                curr_s2.length = s2[s2idx].length;
                s2idx += 1;
            }
        }
        if curr_s1.length == 0 && curr_s2.length == 0 {
            // The last spans of both sets are zero length. Previous spans
            // match.
            return true;
        }
        if curr_s1.offset != curr_s2.offset || curr_s1.length != curr_s2.length {
            return false;
        }
    }
}

/// Port of upstream `allEmptySpans`.
fn all_empty_spans(s: &[Span]) -> bool {
    s.iter().all(|s| s.length == 0)
}

/// Port of upstream `intersectCustomBucketBounds`. A new allocation, as
/// custom values are immutable.
fn intersect_custom_bucket_bounds(bounds_a: &[f64], bounds_b: &[f64]) -> Arc<[f64]> {
    let mut result = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < bounds_a.len() && j < bounds_b.len() {
        if bounds_a[i] == bounds_b[j] {
            result.push(bounds_a[i]);
            i += 1;
            j += 1;
        } else if bounds_a[i] < bounds_b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    Arc::from(result)
}

/// Port of upstream `addCustomBucketsWithMismatches`: adds (or subtracts)
/// custom-bucket histograms with different bounds by mapping both onto
/// `intersected_bounds`. The compensation buckets `buckets_c` of A are
/// folded in. Replaces A's spans and buckets, dropping empty buckets, and
/// returns the new compensation buckets.
#[allow(clippy::too_many_arguments)]
fn add_custom_buckets_with_mismatches(
    negative: bool,
    spans_a: &mut Vec<Span>,
    buckets_a: &mut Vec<f64>,
    bounds_a: &[f64],
    spans_b: &[Span],
    buckets_b: &[f64],
    bounds_b: &[f64],
    buckets_c: Option<&[f64]>,
    intersected_bounds: &[f64],
) -> Vec<f64> {
    let mut target_buckets = vec![0.0; intersected_bounds.len() + 1];
    let mut c_target_buckets = vec![0.0; intersected_bounds.len() + 1];

    // Upstream tests `bucketsC != nil`; an empty slice stands for nil here.
    let buckets_c = buckets_c.filter(|c| !c.is_empty());
    let mut map_buckets = |spans: &[Span],
                           buckets: &[f64],
                           bounds: &[f64],
                           negative: bool,
                           with_compensation: bool| {
        let mut src_idx: i64 = 0;
        let mut bucket_idx: usize = 0;
        let mut intersect_idx: usize = 0;
        for span in spans {
            src_idx += i64::from(span.offset);
            for _ in 0..span.length {
                if bucket_idx < buckets.len() {
                    let value = buckets[bucket_idx];
                    // Find target bucket index, defaulting to the +Inf
                    // bucket.
                    let mut target = target_buckets.len() - 1;
                    if src_idx < bounds.len() as i64 {
                        // Go panics on a negative index too.
                        let src_bound =
                            bounds[usize::try_from(src_idx).expect("index out of range")];
                        // Both are sorted, so continue where we left off.
                        while intersect_idx < intersected_bounds.len() {
                            if intersected_bounds[intersect_idx] >= src_bound {
                                target = intersect_idx;
                                break;
                            }
                            intersect_idx += 1;
                        }
                    }
                    if negative {
                        (target_buckets[target], c_target_buckets[target]) =
                            kahansum::dec(value, target_buckets[target], c_target_buckets[target]);
                    } else {
                        (target_buckets[target], c_target_buckets[target]) =
                            kahansum::inc(value, target_buckets[target], c_target_buckets[target]);
                        if let (true, Some(c)) = (with_compensation, buckets_c) {
                            (target_buckets[target], c_target_buckets[target]) = kahansum::inc(
                                c[bucket_idx],
                                target_buckets[target],
                                c_target_buckets[target],
                            );
                        }
                    }
                }
                src_idx += 1;
                bucket_idx += 1;
            }
        }
    };

    // Map histograms to the intersected layout.
    map_buckets(spans_a, buckets_a, bounds_a, false, true);
    map_buckets(spans_b, buckets_b, bounds_b, negative, false);

    // Build spans and buckets, excluding empty buckets. A's vectors are
    // reused, as upstream reuses their capacity.
    spans_a.clear();
    buckets_a.clear();
    let mut c_dest_buckets = Vec::with_capacity(target_buckets.len());
    let mut last_idx: i32 = -1;
    for (i, (&b, &c)) in target_buckets.iter().zip(&c_target_buckets).enumerate() {
        if b == 0.0 && c == 0.0 {
            continue;
        }
        buckets_a.push(b);
        c_dest_buckets.push(c);
        let idx = i as i32;
        if !spans_a.is_empty() && idx == last_idx + 1 {
            // Consecutive bucket, extend the last span.
            spans_a.last_mut().expect("not empty").length += 1;
        } else {
            // New span, with an offset relative to the end of the last one.
            let offset = if spans_a.is_empty() {
                idx
            } else {
                idx - last_idx - 1
            };
            spans_a.push(Span { offset, length: 1 });
        }
        last_idx = idx;
    }
    c_dest_buckets
}

/// Port of upstream `kahanReduceResolution` with `inplace` true:
/// `reduceResolution` for float buckets that carries the compensation
/// buckets along. Unlike `reduceResolution` it does not validate the
/// layout; too few buckets panic.
fn kahan_reduce_resolution_in_place(
    spans: &mut Vec<Span>,
    receiving: &mut Vec<f64>,
    compensation: &mut Vec<f64>,
    origin_schema: i32,
    target_schema: i32,
) {
    // As in reduce_resolution_core, the write cursors never pass the read
    // cursors.
    let mut n_target_spans: usize = 0;
    let mut n_target_buckets: usize = 0;
    let mut bucket_idx: i32 = 0;
    let mut bucket_count_idx: usize = 0;
    let mut last_target_bucket_idx: i32 = 0;

    for n in 0..spans.len() {
        let span = spans[n];
        bucket_idx = bucket_idx.wrapping_add(span.offset);
        for _ in 0..span.length {
            let target_bucket_idx = target_idx(bucket_idx, origin_schema, target_schema);
            let (r, c) = (receiving[bucket_count_idx], compensation[bucket_count_idx]);
            if n_target_spans == 0 {
                spans[0] = Span {
                    offset: target_bucket_idx,
                    length: 1,
                };
                n_target_spans = 1;
                receiving[0] = r;
                compensation[0] = c;
                n_target_buckets = 1;
                last_target_bucket_idx = target_bucket_idx;
            } else if last_target_bucket_idx == target_bucket_idx {
                // Merge into the same target bucket as the previous bucket.
                let last = n_target_buckets - 1;
                (receiving[last], compensation[last]) =
                    kahansum::inc(r, receiving[last], compensation[last]);
                (receiving[last], compensation[last]) =
                    kahansum::inc(c, receiving[last], compensation[last]);
            } else if last_target_bucket_idx.wrapping_add(1) == target_bucket_idx {
                // Next to the previous target bucket: extend the span.
                spans[n_target_spans - 1].length += 1;
                last_target_bucket_idx = last_target_bucket_idx.wrapping_add(1);
                receiving[n_target_buckets] = r;
                compensation[n_target_buckets] = c;
                n_target_buckets += 1;
            } else if last_target_bucket_idx.wrapping_add(1) < target_bucket_idx {
                // After a gap: add a new target span.
                spans[n_target_spans] = Span {
                    offset: target_bucket_idx
                        .wrapping_sub(last_target_bucket_idx)
                        .wrapping_sub(1),
                    length: 1,
                };
                n_target_spans += 1;
                last_target_bucket_idx = target_bucket_idx;
                receiving[n_target_buckets] = r;
                compensation[n_target_buckets] = c;
                n_target_buckets += 1;
            }
            bucket_idx = bucket_idx.wrapping_add(1);
            bucket_count_idx += 1;
        }
    }
    spans.truncate(n_target_spans);
    receiving.truncate(n_target_buckets);
    compensation.truncate(n_target_buckets);
}

/// Port of upstream `trimBucket`: the part of `b`'s count on the kept side
/// of `rhs` (below it if `is_upper_trim`, else above) and the midpoint used
/// for the kept sum.
fn trim_bucket(
    b: &Bucket<f64>,
    rhs: f64,
    is_upper_trim: bool,
    is_positive: bool,
    is_custom_bucket: bool,
) -> (f64, f64) {
    let (keep_all, contains_trim_point) = if is_upper_trim {
        (b.upper <= rhs, b.lower < rhs)
    } else {
        (b.lower >= rhs, b.upper > rhs)
    };
    if keep_all {
        // Entirely on the kept side.
        (
            b.count,
            compute_midpoint(b.lower, b.upper, is_positive, is_custom_bucket),
        )
    } else if contains_trim_point {
        // Contains the trim point: interpolate.
        compute_bucket_trim(b, rhs, is_upper_trim, is_positive, is_custom_bucket)
    } else {
        // Entirely on the discarded side.
        (0.0, 0.0)
    }
}

/// Port of upstream `handleInfinityBuckets`: [`trim_bucket`] for a bucket
/// with an infinite bound. Panics if neither bound is infinite.
fn handle_infinity_buckets(is_upper_trim: bool, b: &Bucket<f64>, rhs: f64) -> (f64, f64) {
    let zero_if_inf = |x: f64| if x.is_infinite() { 0.0 } else { x };

    // Case 1: bucket with lower bound -Inf.
    if b.lower == f64::NEG_INFINITY {
        if is_upper_trim {
            // Remove values greater than rhs.
            if rhs >= b.upper {
                // Keep the entire bucket.
                return (b.count, 0.0);
            }
            if rhs > 0.0 && b.upper > 0.0 && b.upper != f64::INFINITY {
                // Treat lower as 0 for a finite positive upper bound (only
                // NHCB), and interpolate linearly.
                return (b.count * rhs / b.upper, rhs / 2.0);
            }
            if b.upper <= 0.0 {
                return (b.count, rhs);
            }
            // The distribution within an infinite bucket is unknown, so
            // remove the entire bucket.
            return (0.0, zero_if_inf(b.upper));
        }
        // Remove values less than rhs.
        if rhs <= b.lower {
            // Cannot happen with a -Inf lower bound. Keep the bucket.
            return (b.count, 0.0);
        }
        if rhs >= 0.0 && b.upper > rhs && b.upper != f64::INFINITY {
            // Treat lower as 0 for a finite positive upper bound (only
            // NHCB), and interpolate linearly.
            return (b.count * (1.0 - rhs / b.upper), (rhs + b.upper) / 2.0);
        }
        // The distribution within an infinite bucket is unknown, so remove
        // the entire bucket.
        return (0.0, zero_if_inf(b.upper));
    }

    // Case 2: bucket with upper bound +Inf.
    if b.upper == f64::INFINITY {
        if is_upper_trim {
            // Remove values greater than rhs: some or all values of the
            // bucket are above rhs, so conservatively remove it all.
            return (0.0, zero_if_inf(b.lower));
        }
        // Remove values less than rhs.
        if rhs >= b.lower {
            return (b.count, rhs);
        }
        // Inside the infinite bucket, with an unknown distribution:
        // conservatively remove it all.
        return (0.0, zero_if_inf(b.lower));
    }

    panic!("one of the bounds must be infinite for handleInfinityBuckets, got {b:?}");
}

/// Port of upstream `computeSplit`: the part of the bucket's count at or
/// below `rhs`.
fn compute_split(b: &Bucket<f64>, rhs: f64, is_linear: bool) -> f64 {
    if rhs <= b.lower {
        return 0.0;
    }
    if rhs >= b.upper {
        return b.count;
    }
    b.count * b.fraction_below(rhs, is_linear)
}

/// Port of upstream `computeZeroBucketTrim`. The zero bucket only extends
/// to the sides that have buckets.
fn compute_zero_bucket_trim(
    zero_bucket: &Bucket<f64>,
    rhs: f64,
    has_negative: bool,
    has_positive: bool,
    is_upper_trim: bool,
) -> (f64, f64) {
    let mut lower = zero_bucket.lower;
    let mut upper = zero_bucket.upper;
    if has_negative && !has_positive {
        upper = 0.0;
    }
    if has_positive && !has_negative {
        lower = 0.0;
    }
    let (fraction, midpoint) = if is_upper_trim {
        if rhs <= lower {
            return (0.0, 0.0);
        }
        if rhs >= upper {
            return (zero_bucket.count, (lower + upper) / 2.0);
        }
        ((rhs - lower) / (upper - lower), (lower + rhs) / 2.0)
    } else {
        if rhs <= lower {
            return (zero_bucket.count, (lower + upper) / 2.0);
        }
        if rhs >= upper {
            return (0.0, 0.0);
        }
        ((upper - rhs) / (upper - lower), (rhs + upper) / 2.0)
    };
    (zero_bucket.count * fraction, midpoint)
}

/// Port of upstream `computeBucketTrim`.
fn compute_bucket_trim(
    b: &Bucket<f64>,
    rhs: f64,
    is_upper_trim: bool,
    is_positive: bool,
    is_custom_bucket: bool,
) -> (f64, f64) {
    if b.lower == f64::NEG_INFINITY || b.upper == f64::INFINITY {
        return handle_infinity_buckets(is_upper_trim, b, rhs);
    }
    let under_count = compute_split(b, rhs, is_custom_bucket);
    if is_upper_trim {
        return (
            under_count,
            compute_midpoint(b.lower, rhs, is_positive, is_custom_bucket),
        );
    }
    (
        b.count - under_count,
        compute_midpoint(rhs, b.upper, is_positive, is_custom_bucket),
    )
}

/// Port of upstream `computeMidpoint`: the arithmetic mean of the bounds if
/// `is_linear`, else the geometric mean (negated for negative buckets).
fn compute_midpoint(lower: f64, upper: f64, is_positive: bool, is_linear: bool) -> f64 {
    if lower.is_infinite() {
        if upper.is_infinite() {
            return 0.0;
        }
        if upper > 0.0 {
            return upper / 2.0;
        }
        return upper;
    } else if upper.is_infinite() {
        return lower;
    }
    if is_linear {
        return (lower + upper) / 2.0;
    }
    let geo_mean = (lower * upper).abs().sqrt();
    if is_positive {
        geo_mean
    } else {
        -geo_mean
    }
}
