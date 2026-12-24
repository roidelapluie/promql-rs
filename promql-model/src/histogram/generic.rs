//! Port of `model/histogram/generic.go`.

use std::fmt;

use super::gofmt::{fmt_f, fmt_g};
use super::Span;

/// Port of upstream `ExponentialSchemaMax`.
pub const EXPONENTIAL_SCHEMA_MAX: i32 = 8;
/// Port of upstream `ExponentialSchemaMaxReserved`.
pub const EXPONENTIAL_SCHEMA_MAX_RESERVED: i32 = 52;
/// Port of upstream `ExponentialSchemaMin`.
pub const EXPONENTIAL_SCHEMA_MIN: i32 = -4;
/// Port of upstream `ExponentialSchemaMinReserved`.
pub const EXPONENTIAL_SCHEMA_MIN_RESERVED: i32 = -9;
/// Port of upstream `CustomBucketsSchema`.
pub const CUSTOM_BUCKETS_SCHEMA: i32 = -53;

/// Errors of the histogram package. Mirrors upstream's `Error` type and its
/// `ErrHistogram*` sentinels; each sentinel variant is named after the Go
/// sentinel without the `ErrHistogram`/`ErrHistograms` prefix.
///
/// The messages are user visible (PromQL returns them), so they match
/// upstream byte for byte. Upstream wraps sentinels with
/// `fmt.Errorf("context: %w", err)`; [`HistogramError::Wrapped`] carries
/// that context, and [`HistogramError::is`] replaces `errors.Is`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum HistogramError {
    #[error(
        "histogram's observation count should be at least the number of observations found in the buckets"
    )]
    CountNotBigEnough,
    #[error(
        "histogram's observation count should equal the number of observations found in the buckets (in absence of NaN)"
    )]
    CountMismatch,
    #[error("histogram's observation count is negative")]
    NegativeCount,
    #[error("histogram has a bucket whose observation count is negative")]
    NegativeBucketCount,
    #[error("histogram has a span whose offset is negative")]
    SpanNegativeOffset,
    #[error("histogram spans specify different number of buckets than provided")]
    SpansBucketsMismatch,
    #[error("histogram has a span whose bucket index is out of range")]
    SpanIndexOutOfRange,
    #[error("histogram custom bounds are too few")]
    CustomBucketsMismatch,
    #[error("histogram custom bounds must be in strictly increasing order")]
    CustomBucketsInvalid,
    #[error("histogram custom bounds must be finite")]
    CustomBucketsInfinite,
    #[error("histogram custom bounds must not be NaN")]
    CustomBucketsNaN,
    #[error(
        "cannot apply this operation on histograms with a mix of exponential and custom bucket schemas"
    )]
    IncompatibleSchema,
    #[error("custom buckets: must have zero count of 0")]
    CustomBucketsZeroCount,
    #[error("custom buckets: must have zero threshold of 0")]
    CustomBucketsZeroThresh,
    #[error("custom buckets: must not have negative spans")]
    CustomBucketsNegSpans,
    #[error("custom buckets: must not have negative buckets")]
    CustomBucketsNegBuckets,
    /// Not at the pinned upstream commit: from prometheus#21016.
    #[error("histogram zero threshold must not be NaN")]
    ZeroThresholdNaN,
    #[error("histogram with exponential schema must not have custom bounds")]
    ExpSchemaCustomBounds,
    #[error(
        "histogram has an invalid schema, which must be between -4 and 8 for exponential buckets, or -53 for custom buckets"
    )]
    InvalidSchema,
    #[error(
        "histogram has an unknown schema, which must be between -9 and 52 for exponential buckets, or -53 for custom buckets"
    )]
    UnknownSchema,
    /// Port of upstream `InvalidSchemaError(s)`; [`HistogramError::is`]
    /// matches it against [`HistogramError::InvalidSchema`].
    #[error(
        "histogram has an invalid schema, which must be between -4 and 8 for exponential buckets, or -53 for custom buckets, got schema {0}"
    )]
    InvalidSchemaValue(i32),
    /// Port of upstream `UnknownSchemaError(s)`; [`HistogramError::is`]
    /// matches it against [`HistogramError::UnknownSchema`].
    #[error(
        "histogram has an unknown schema, which must be between -9 and 52 for exponential buckets, or -53 for custom buckets, got schema {0}"
    )]
    UnknownSchemaValue(i32),
    /// Upstream `fmt.Errorf("<context>: %w", source)`.
    ///
    /// `source` is not exposed through `std::error::Error::source`: the
    /// message already contains it, as in Go, and reporters that walk the
    /// chain would print it twice.
    #[error("{context}: {source}")]
    Wrapped {
        context: String,
        source: Box<HistogramError>,
    },
    /// An upstream `errors.New`/`fmt.Errorf` error that is not a
    /// `histogram.Error` (upstream calls these programming errors).
    #[error("{0}")]
    Other(String),
}

impl HistogramError {
    /// Wraps `source` like `fmt.Errorf("<context>: %w", source)`.
    pub(crate) fn wrap(context: impl Into<String>, source: HistogramError) -> Self {
        HistogramError::Wrapped {
            context: context.into(),
            source: Box::new(source),
        }
    }

    /// Reports whether `target` is in this error's chain, like Go's
    /// `errors.Is(err, target)` for the upstream sentinels.
    pub fn is(&self, target: &HistogramError) -> bool {
        if self == target {
            return true;
        }
        match self {
            HistogramError::InvalidSchemaValue(_) => *target == HistogramError::InvalidSchema,
            HistogramError::UnknownSchemaValue(_) => *target == HistogramError::UnknownSchema,
            HistogramError::Wrapped { source, .. } => source.is(target),
            _ => false,
        }
    }

    /// Reports whether the chain holds an upstream `histogram.Error`, like
    /// `errors.As(err, &histogram.Error{})`.
    pub fn is_histogram_error(&self) -> bool {
        match self {
            HistogramError::Other(_) => false,
            HistogramError::Wrapped { source, .. } => source.is_histogram_error(),
            _ => true,
        }
    }
}

/// Port of upstream `InvalidSchemaError`.
pub fn invalid_schema_error(s: i32) -> HistogramError {
    HistogramError::InvalidSchemaValue(s)
}

/// Port of upstream `UnknownSchemaError`.
pub fn unknown_schema_error(s: i32) -> HistogramError {
    HistogramError::UnknownSchemaValue(s)
}

/// Port of upstream `IsCustomBucketsSchema`.
pub fn is_custom_buckets_schema(s: i32) -> bool {
    s == CUSTOM_BUCKETS_SCHEMA
}

/// Port of upstream `IsExponentialSchema`.
pub fn is_exponential_schema(s: i32) -> bool {
    (EXPONENTIAL_SCHEMA_MIN..=EXPONENTIAL_SCHEMA_MAX).contains(&s)
}

/// Port of upstream `IsExponentialSchemaReserved`.
pub fn is_exponential_schema_reserved(s: i32) -> bool {
    (EXPONENTIAL_SCHEMA_MIN_RESERVED..=EXPONENTIAL_SCHEMA_MAX_RESERVED).contains(&s)
}

/// Port of upstream `IsValidSchema`.
pub fn is_valid_schema(s: i32) -> bool {
    is_custom_buckets_schema(s) || is_exponential_schema(s)
}

/// Port of upstream `IsKnownSchema`: the schema is accepted, but may need
/// its resolution reduced to the nearest supported schema.
pub fn is_known_schema(s: i32) -> bool {
    is_custom_buckets_schema(s) || is_exponential_schema_reserved(s)
}

/// Port of upstream `CustomBucketBoundsMatch`. Compares with `==`, so NaN
/// bounds never match.
pub fn custom_bucket_bounds_match(c1: &[f64], c2: &[f64]) -> bool {
    c1.len() == c2.len() && c1.iter().zip(c2).all(|(a, b)| a == b)
}

/// The count type of a [`Bucket`]: `f64` for float histograms, `u64` for
/// integer histograms. Mirrors upstream `BucketCount`.
pub trait BucketCount: Copy + PartialEq + fmt::Debug {
    /// Formats the count like Go's `%v`.
    fn go_fmt(&self) -> String;
}

impl BucketCount for f64 {
    fn go_fmt(&self) -> String {
        fmt_g(*self)
    }
}

impl BucketCount for u64 {
    fn go_fmt(&self) -> String {
        self.to_string()
    }
}

/// A bucket with lower and upper limit and the absolute count of samples in
/// it. Mirrors upstream `Bucket`.
///
/// To represent cumulative buckets, `lower` is -Inf and the count is
/// cumulative.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Bucket<C = f64> {
    pub lower: f64,
    pub upper: f64,
    pub lower_inclusive: bool,
    pub upper_inclusive: bool,
    pub count: C,
    /// Index within the schema, to compare buckets that share schema and
    /// sign. Irrelevant for the zero bucket.
    pub index: i32,
}

/// A [`Bucket`] without bounds, which are expensive to compute. Mirrors
/// upstream `strippedBucket`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StrippedBucket<C> {
    pub(crate) count: C,
    pub(crate) index: i32,
}

/// Port of upstream `Bucket.String`: `[` and `]` for inclusive bounds, `(`
/// and `)` for exclusive ones, e.g. `(1,2]:3`.
impl<C: BucketCount> fmt::Display for Bucket<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.lower_inclusive { "[" } else { "(" })?;
        write!(f, "{},{}", fmt_g(self.lower), fmt_g(self.upper))?;
        f.write_str(if self.upper_inclusive { "]" } else { ")" })?;
        write!(f, ":{}", self.count.go_fmt())
    }
}

impl<C> Bucket<C> {
    /// Port of upstream `Bucket.FractionBelow`: the fraction of the bucket's
    /// width at or below `v`, for `lower < v < upper` with finite bounds.
    /// Linear interpolation if `linear` (custom and zero buckets), else
    /// interpolation on a logarithmic scale (exponential buckets).
    pub fn fraction_below(&self, v: f64, linear: bool) -> f64 {
        if linear {
            return (v - self.lower) / (self.upper - self.lower);
        }
        let log_lower = go_log2(self.lower.abs());
        let log_upper = go_log2(self.upper.abs());
        let log_v = go_log2(v.abs());
        if v > 0.0 {
            return (log_v - log_lower) / (log_upper - log_lower);
        }
        1.0 - ((log_v - log_upper) / (log_lower - log_upper))
    }
}

/// Go's `math.Frexp`: `x = frac × 2^exp` with `0.5 <= |frac| < 1`.
fn go_frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || x.is_infinite() || x.is_nan() {
        return (x, 0);
    }
    let (mut x, mut exp) = (x, 0);
    if x.abs() < f64::MIN_POSITIVE {
        x *= (1u64 << 52) as f64;
        exp = -52;
    }
    let mut bits = x.to_bits();
    exp += ((bits >> 52) & 0x7ff) as i32 - 1022;
    bits &= !(0x7ff << 52);
    bits |= 1022 << 52;
    (f64::from_bits(bits), exp)
}

/// Go's `math.Log2`. Exact for powers of two, like Go; `f64::log2` is not
/// guaranteed to be. The `ln` it relies on may still differ from Go's by an
/// ulp.
pub fn go_log2(x: f64) -> f64 {
    let (frac, exp) = go_frexp(x);
    // Make sure exact powers of two give an exact answer.
    // Don't depend on Log(0.5)*(1/Ln2)+exp being exactly exp-1.
    if frac == 0.5 {
        return f64::from(exp - 1);
    }
    frac.ln() * (1.0 / std::f64::consts::LN_2) + f64::from(exp)
}

/// Go's `math.Ldexp`, with its rounding of subnormal results.
fn go_ldexp(frac: f64, exp: i64) -> f64 {
    if frac == 0.0 || frac.is_infinite() || frac.is_nan() {
        return frac;
    }
    let (frac, e) = go_normalize(frac);
    let mut exp = exp + e;
    let mut x = frac.to_bits();
    exp += ((x >> 52) & 0x7ff) as i64 - 1023;
    if exp < -1075 {
        return 0.0_f64.copysign(frac);
    }
    if exp > 1023 {
        return if frac < 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let mut m = 1.0;
    if exp < -1022 {
        exp += 53;
        m = 1.0 / (1u64 << 53) as f64;
    }
    x &= !(0x7ff << 52);
    x |= ((exp + 1023) as u64) << 52;
    m * f64::from_bits(x)
}

/// Go's `math.normalize`.
fn go_normalize(x: f64) -> (f64, i64) {
    if x.abs() < f64::MIN_POSITIVE {
        return (x * (1u64 << 52) as f64, -52);
    }
    (x, 0)
}

/// The arithmetic the generic helpers need on bucket counts: absolute `f64`
/// counts of float histograms and `i64` deltas of integer histograms.
/// Mirrors upstream `InternalBucketCount`. Integer arithmetic wraps, as in
/// Go.
pub(crate) trait InternalBucketCount:
    Copy + PartialEq + PartialOrd + fmt::Debug + Default
{
    const ZERO: Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn go_fmt(self) -> String;
}

impl InternalBucketCount for f64 {
    const ZERO: Self = 0.0;
    fn add(self, o: Self) -> Self {
        self + o
    }
    fn sub(self, o: Self) -> Self {
        self - o
    }
    fn neg(self) -> Self {
        -self
    }
    fn go_fmt(self) -> String {
        fmt_g(self)
    }
}

impl InternalBucketCount for i64 {
    const ZERO: Self = 0;
    fn add(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    fn sub(self, o: Self) -> Self {
        self.wrapping_sub(o)
    }
    fn neg(self) -> Self {
        self.wrapping_neg()
    }
    fn go_fmt(self) -> String {
        self.to_string()
    }
}

/// Go's `copy(dst, src)`: copies `min(len(dst), len(src))` elements.
fn go_copy<T: Copy>(dst: &mut [T], src: &[T]) {
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}

/// Port of upstream `compactBuckets`, in place.
///
/// Set `delta_buckets` if `primary` holds deltas (integer histograms).
/// `compensation` holds the Kahan compensation terms of a float histogram;
/// it is kept aligned with `primary`. Upstream uses a Go `int` for
/// `maxEmptyBuckets`; it is never negative, and `usize::MAX` stands in for
/// `math.MaxInt`.
pub(crate) fn compact_buckets<T: InternalBucketCount>(
    primary: &mut Vec<T>,
    mut compensation: Option<&mut Vec<f64>>,
    spans: &mut Vec<Span>,
    max_empty_buckets: usize,
    delta_buckets: bool,
) {
    if delta_buckets && compensation.is_some() {
        panic!("histogram type mismatch: deltaBuckets cannot be true when compensationBuckets is provided");
    }
    if let Some(c) = compensation.as_deref() {
        if primary.len() != c.len() {
            panic!(
                "primary buckets layout ({primary:?}) mismatch against associated compensation buckets layout ({c:?})"
            );
        }
    }
    let max_i64 = i64::try_from(max_empty_buckets).unwrap_or(i64::MAX);

    // Fast path: no empty buckets, no offset <= maxEmptyBuckets and no
    // zero-length span means there is nothing to do.
    let mut nothing_to_do = true;
    let mut current_bucket_absolute = T::ZERO;
    for &bucket in primary.iter() {
        if delta_buckets {
            current_bucket_absolute = current_bucket_absolute.add(bucket);
        } else {
            current_bucket_absolute = bucket;
        }
        if current_bucket_absolute == T::ZERO {
            nothing_to_do = false;
            break;
        }
    }
    if nothing_to_do {
        for span in spans.iter() {
            if i64::from(span.offset) <= max_i64 || span.length == 0 {
                nothing_to_do = false;
                break;
            }
        }
        if nothing_to_do {
            return;
        }
    }

    let mut i_bucket: usize = 0;
    let mut i_span: usize = 0;
    let mut pos_in_span: u32 = 0;
    current_bucket_absolute = T::ZERO;

    // Merge spans with zero offset to avoid special cases later.
    if spans.len() > 1 {
        for i in 1..spans.len() {
            let span = spans[i];
            if span.offset == 0 {
                spans[i_span].length = spans[i_span].length.wrapping_add(span.length);
                continue;
            }
            i_span += 1;
            if i != i_span {
                spans[i_span] = span;
            }
        }
        spans.truncate(i_span + 1);
        i_span = 0;
    }

    // Merge spans with zero length to avoid special cases later.
    for i in 0..spans.len() {
        let span = spans[i];
        if span.length == 0 {
            if i + 1 < spans.len() {
                spans[i + 1].offset = spans[i + 1].offset.wrapping_add(span.offset);
            }
            continue;
        }
        if i != i_span {
            spans[i_span] = span;
        }
        i_span += 1;
    }
    spans.truncate(i_span);
    i_span = 0;

    // If all spans were zero-length, no buckets remain valid.
    if spans.is_empty() {
        if let Some(c) = compensation.as_deref_mut() {
            c.clear();
        }
        primary.clear();
        return;
    }

    // Upstream's emptyBucketsHere closure.
    let empty_buckets_here = |primary: &[T],
                              compensation: Option<&[f64]>,
                              spans: &[Span],
                              i_bucket: usize,
                              i_span: usize,
                              pos_in_span: u32,
                              current: T|
     -> usize {
        let mut i: usize = 0;
        let mut abs = current;
        let mut comp = compensation.map_or(0.0, |c| c[i_bucket]);
        while (i as u32).wrapping_add(pos_in_span) < spans[i_span].length
            && abs == T::ZERO
            && comp == 0.0
        {
            i += 1;
            if i + i_bucket >= primary.len() {
                break;
            }
            abs = primary[i + i_bucket];
            if let Some(c) = compensation {
                comp = c[i + i_bucket];
            }
        }
        i
    };

    // Cut out empty buckets from start and end of spans, no matter what.
    // Also cut out empty buckets from the middle of a span but only if
    // there are more than maxEmptyBuckets consecutive empty buckets.
    while i_bucket < primary.len() && i_span < spans.len() {
        if delta_buckets {
            current_bucket_absolute = current_bucket_absolute.add(primary[i_bucket]);
        } else {
            current_bucket_absolute = primary[i_bucket];
        }
        let n_empty = empty_buckets_here(
            primary,
            compensation.as_deref().map(Vec::as_slice),
            spans,
            i_bucket,
            i_span,
            pos_in_span,
            current_bucket_absolute,
        );
        if n_empty > 0 {
            if pos_in_span > 0
                && n_empty < (spans[i_span].length - pos_in_span) as usize
                && n_empty <= max_empty_buckets
            {
                // The empty buckets are in the middle of a span, and there
                // are few enough to not bother. Just fast-forward.
                i_bucket += n_empty;
                if delta_buckets {
                    current_bucket_absolute = T::ZERO;
                }
                pos_in_span += n_empty as u32;
                continue;
            }
            // In all other cases, we cut out the empty buckets.
            if delta_buckets && i_bucket + n_empty < primary.len() {
                current_bucket_absolute = primary[i_bucket].neg();
                primary[i_bucket + n_empty] = primary[i_bucket + n_empty].add(primary[i_bucket]);
            }
            primary.drain(i_bucket..i_bucket + n_empty);
            if let Some(c) = compensation.as_deref_mut() {
                c.drain(i_bucket..i_bucket + n_empty);
            }
            if pos_in_span == 0 {
                // Start of span.
                if n_empty == spans[i_span].length as usize {
                    // The whole span is empty.
                    let offset = spans[i_span].offset;
                    spans.remove(i_span);
                    if spans.len() > i_span {
                        spans[i_span].offset = spans[i_span]
                            .offset
                            .wrapping_add(offset.wrapping_add(n_empty as i32));
                    }
                    continue;
                }
                spans[i_span].length -= n_empty as u32;
                spans[i_span].offset = spans[i_span].offset.wrapping_add(n_empty as i32);
                continue;
            }
            // It's in the middle or in the end of the span. Split the
            // current span.
            let new_span = Span {
                offset: n_empty as i32,
                length: spans[i_span].length - pos_in_span - n_empty as u32,
            };
            spans[i_span].length = pos_in_span;
            // In any case, we have to split to the next span.
            i_span += 1;
            pos_in_span = 0;
            if new_span.length == 0 {
                // We were already at the end of a span. Just adjust the
                // next span's offset, if there is one.
                if i_span < spans.len() {
                    spans[i_span].offset = spans[i_span].offset.wrapping_add(n_empty as i32);
                }
                continue;
            }
            spans.insert(i_span, new_span);
            continue;
        }
        i_bucket += 1;
        pos_in_span += 1;
        if pos_in_span >= spans[i_span].length {
            pos_in_span = 0;
            i_span += 1;
        }
    }
    if max_empty_buckets == 0 || primary.is_empty() {
        return;
    }

    // Finally, check if any offsets between spans are small enough to merge
    // the spans.
    let sum = |b: &[T]| b.iter().fold(T::ZERO, |acc, &x| acc.add(x));
    let mut i_bucket = spans[0].length as usize;
    if delta_buckets {
        current_bucket_absolute = sum(&primary[..i_bucket]);
    }
    let mut i_span = 1;
    while i_span < spans.len() {
        if i64::from(spans[i_span].offset) > max_i64 {
            let l = spans[i_span].length as usize;
            if delta_buckets {
                current_bucket_absolute =
                    current_bucket_absolute.add(sum(&primary[i_bucket..i_bucket + l]));
            }
            i_bucket += l;
            i_span += 1;
            continue;
        }
        // Merge span with previous one and insert empty buckets. The offset
        // is only negative for invalid layouts; the isize arithmetic then
        // does what Go's int arithmetic does, panicking where Go panics.
        let offset = spans[i_span].offset as isize;
        let l = spans[i_span].length as usize;
        spans[i_span - 1].length = spans[i_span - 1]
            .length
            .wrapping_add((offset as u32).wrapping_add(spans[i_span].length));
        spans.remove(i_span);
        let shifted =
            usize::try_from(i_bucket as isize + offset).expect("slice bounds out of range");
        let mut new_primary = vec![
            T::ZERO;
            usize::try_from(primary.len() as isize + offset)
                .expect("makeslice: len out of range")
        ];
        go_copy(&mut new_primary, &primary[..i_bucket]);
        go_copy(&mut new_primary[shifted..], &primary[i_bucket..]);
        if delta_buckets {
            new_primary[i_bucket] = current_bucket_absolute.neg();
            new_primary[shifted] = new_primary[shifted].add(current_bucket_absolute);
        }
        *primary = new_primary;
        if let Some(c) = compensation.as_deref_mut() {
            let mut new_c = vec![
                0.0;
                usize::try_from(c.len() as isize + offset)
                    .expect("makeslice: len out of range")
            ];
            go_copy(&mut new_c, &c[..i_bucket]);
            go_copy(&mut new_c[shifted..], &c[i_bucket..]);
            *c = new_c;
        }
        i_bucket = shifted;
        // The buckets of the merged span are now part of the previous span,
        // so i_bucket skips them as well. The inserted empty buckets have
        // reset the running absolute count to zero, so the deltas of the
        // merged span add up to the absolute count of its last bucket.
        if delta_buckets {
            current_bucket_absolute = sum(&primary[i_bucket..i_bucket + l]);
        }
        i_bucket += l;
    }
}

/// Port of upstream `checkHistogramSpans`.
pub(crate) fn check_histogram_spans(
    spans: &[Span],
    num_buckets: usize,
) -> Result<(), HistogramError> {
    let mut span_buckets: usize = 0;
    // Bucket indexes are i32; track the index in i64 to detect offsets that
    // add up past the i32 range and wrap.
    let mut end_idx: i64 = 0;
    for (n, span) in spans.iter().enumerate() {
        if n > 0 && span.offset < 0 {
            return Err(HistogramError::wrap(
                format!("span number {} with offset {}", n + 1, span.offset),
                HistogramError::SpanNegativeOffset,
            ));
        } else if n == 0 && span.offset == i32::MIN {
            return Err(HistogramError::wrap(
                format!(
                    "span number {} starts at bucket index {}",
                    n + 1,
                    span.offset
                ),
                HistogramError::SpanIndexOutOfRange,
            ));
        }
        span_buckets += span.length as usize;
        end_idx += i64::from(span.offset) + i64::from(span.length);
        if end_idx - 1 > i64::from(i32::MAX) {
            return Err(HistogramError::wrap(
                format!("span number {} ends at bucket index {}", n + 1, end_idx - 1),
                HistogramError::SpanIndexOutOfRange,
            ));
        }
    }
    if span_buckets != num_buckets {
        return Err(HistogramError::wrap(
            format!("spans need {span_buckets} buckets, have {num_buckets} buckets"),
            HistogramError::SpansBucketsMismatch,
        ));
    }
    Ok(())
}

/// Port of upstream `checkHistogramBuckets`. Returns the sum of the
/// absolute bucket counts, which upstream accumulates into `count`.
pub(crate) fn check_histogram_buckets<T: InternalBucketCount>(
    buckets: &[T],
    deltas: bool,
) -> Result<T, HistogramError> {
    let mut count = T::ZERO;
    let mut last = T::ZERO;
    for (i, &b) in buckets.iter().enumerate() {
        let c = if deltas { last.add(b) } else { b };
        if c < T::ZERO {
            return Err(HistogramError::wrap(
                format!(
                    "bucket number {} has observation count of {}",
                    i + 1,
                    c.go_fmt()
                ),
                HistogramError::NegativeBucketCount,
            ));
        }
        last = c;
        count = count.add(c);
    }
    Ok(count)
}

/// Port of upstream `checkHistogramCustomBounds`.
pub(crate) fn check_histogram_custom_bounds(
    bounds: &[f64],
    spans: &[Span],
    num_buckets: usize,
) -> Result<(), HistogramError> {
    let mut prev = f64::NEG_INFINITY;
    for (i, &curr) in bounds.iter().enumerate() {
        if curr.is_nan() {
            return Err(HistogramError::CustomBucketsNaN);
        }
        if i > 0 && curr <= prev {
            return Err(HistogramError::wrap(
                format!(
                    "previous bound is {} and current is {}",
                    fmt_f(prev),
                    fmt_f(curr)
                ),
                HistogramError::CustomBucketsInvalid,
            ));
        }
        prev = curr;
    }
    if prev == f64::INFINITY {
        return Err(HistogramError::wrap(
            "last +Inf bound must not be explicitly defined",
            HistogramError::CustomBucketsInfinite,
        ));
    }

    let mut span_buckets: usize = 0;
    let mut total_span_length: i64 = 0;
    for (n, span) in spans.iter().enumerate() {
        if span.offset < 0 {
            return Err(HistogramError::wrap(
                format!("span number {} with offset {}", n + 1, span.offset),
                HistogramError::SpanNegativeOffset,
            ));
        }
        span_buckets += span.length as usize;
        total_span_length += i64::from(span.length) + i64::from(span.offset);
    }
    if span_buckets != num_buckets {
        return Err(HistogramError::wrap(
            format!("spans need {span_buckets} buckets, have {num_buckets} buckets"),
            HistogramError::SpansBucketsMismatch,
        ));
    }
    if (bounds.len() as i64 + 1) < total_span_length {
        return Err(HistogramError::wrap(
            format!(
                "only {} custom bounds defined which is insufficient to cover total span length of {}",
                bounds.len(),
                total_span_length
            ),
            HistogramError::CustomBucketsMismatch,
        ));
    }
    Ok(())
}

/// Port of upstream `getBound`. Panics on an index outside the custom
/// bounds, like upstream.
pub(crate) fn get_bound(idx: i32, schema: i32, custom_values: &[f64]) -> f64 {
    if is_custom_buckets_schema(schema) {
        let length = custom_values.len() as i32;
        return match idx {
            _ if idx > length || idx < -1 => {
                panic!("index {idx} out of bounds for custom bounds of length {length}")
            }
            _ if idx == length => f64::INFINITY,
            -1 => f64::NEG_INFINITY,
            _ => custom_values[idx as usize],
        };
    }
    get_bound_exponential(idx, schema)
}

/// Port of upstream `getBoundExponential`.
///
/// The upper bound of the last bucket for regular numbers would come out as
/// +Inf by the formula, because `f64::MAX` is not a bucket boundary. Upstream
/// returns `f64::MAX` there so that only the next bucket, which counts ±Inf
/// observations, has +Inf as its upper bound.
pub(crate) fn get_bound_exponential(idx: i32, schema: i32) -> f64 {
    if schema < 0 {
        // Go shifts an int (64 bit) here.
        let exp = i64::from(idx) << -schema;
        if exp == 1024 {
            // The last bucket before the overflow bucket.
            return f64::MAX;
        }
        return go_ldexp(1.0, exp);
    }
    let frac_idx = idx & ((1 << schema) - 1);
    let frac = EXPONENTIAL_BOUNDS[schema as usize][frac_idx as usize];
    let exp = (i64::from(idx) >> schema) + 1;
    if frac == 0.5 && exp == 1025 {
        // The last bucket before the overflow bucket.
        return f64::MAX;
    }
    go_ldexp(frac, exp)
}

/// Precalculated bucket bounds in the interval [0.5, 1) for schemas 0 to 8.
/// Port of upstream `exponentialBounds`.
#[rustfmt::skip]
static EXPONENTIAL_BOUNDS: [&[f64]; 9] = [
    // Schema 0:
    &[
        0.5,
    ],
    // Schema 1:
    &[
        0.5, 0.7071067811865475,
    ],
    // Schema 2:
    &[
        0.5, 0.5946035575013605, 0.7071067811865475, 0.8408964152537144,
    ],
    // Schema 3:
    &[
        0.5, 0.5452538663326288, 0.5946035575013605, 0.6484197773255048,
        0.7071067811865475, 0.7711054127039704, 0.8408964152537144, 0.9170040432046711,
    ],
    // Schema 4:
    &[
        0.5, 0.5221368912137069, 0.5452538663326288, 0.5693943173783458,
        0.5946035575013605, 0.620928906036742, 0.6484197773255048, 0.6771277734684463,
        0.7071067811865475, 0.7384130729697496, 0.7711054127039704, 0.805245165974627,
        0.8408964152537144, 0.8781260801866495, 0.9170040432046711, 0.9576032806985735,
    ],
    // Schema 5:
    &[
        0.5, 0.5109485743270583, 0.5221368912137069, 0.5335702003384117,
        0.5452538663326288, 0.5571933712979462, 0.5693943173783458, 0.5818624293887887,
        0.5946035575013605, 0.6076236799902344, 0.620928906036742, 0.6345254785958666,
        0.6484197773255048, 0.6626183215798706, 0.6771277734684463, 0.6919549409819159,
        0.7071067811865475, 0.7225904034885232, 0.7384130729697496, 0.7545822137967112,
        0.7711054127039704, 0.7879904225539431, 0.805245165974627, 0.8228777390769823,
        0.8408964152537144, 0.8593096490612387, 0.8781260801866495, 0.8973545375015533,
        0.9170040432046711, 0.9370838170551498, 0.9576032806985735, 0.9785720620876999,
    ],
    // Schema 6:
    &[
        0.5, 0.5054446430258502, 0.5109485743270583, 0.5165124395106142,
        0.5221368912137069, 0.5278225891802786, 0.5335702003384117, 0.5393803988785598,
        0.5452538663326288, 0.5511912916539204, 0.5571933712979462, 0.5632608093041209,
        0.5693943173783458, 0.5755946149764913, 0.5818624293887887, 0.5881984958251406,
        0.5946035575013605, 0.6010783657263515, 0.6076236799902344, 0.6142402680534349,
        0.620928906036742, 0.6276903785123455, 0.6345254785958666, 0.6414350080393891,
        0.6484197773255048, 0.6554806057623822, 0.6626183215798706, 0.6698337620266515,
        0.6771277734684463, 0.6845012114872953, 0.6919549409819159, 0.6994898362691555,
        0.7071067811865475, 0.7148066691959849, 0.7225904034885232, 0.7304588970903234,
        0.7384130729697496, 0.7464538641456323, 0.7545822137967112, 0.762799075372269,
        0.7711054127039704, 0.7795022001189185, 0.7879904225539431, 0.7965710756711334,
        0.805245165974627, 0.8140137109286738, 0.8228777390769823, 0.8318382901633681,
        0.8408964152537144, 0.8500531768592616, 0.8593096490612387, 0.8686669176368529,
        0.8781260801866495, 0.8876882462632604, 0.8973545375015533, 0.9071260877501991,
        0.9170040432046711, 0.9269895625416926, 0.9370838170551498, 0.9472879907934827,
        0.9576032806985735, 0.9680308967461471, 0.9785720620876999, 0.9892280131939752,
    ],
    // Schema 7:
    &[
        0.5, 0.5027149505564014, 0.5054446430258502, 0.5081891574554764,
        0.5109485743270583, 0.5137229745593818, 0.5165124395106142, 0.5193170509806894,
        0.5221368912137069, 0.5249720429003435, 0.5278225891802786, 0.5306886136446309,
        0.5335702003384117, 0.5364674337629877, 0.5393803988785598, 0.5423091811066545,
        0.5452538663326288, 0.5482145409081883, 0.5511912916539204, 0.5541842058618393,
        0.5571933712979462, 0.5602188762048033, 0.5632608093041209, 0.5663192597993595,
        0.5693943173783458, 0.572486072215902, 0.5755946149764913, 0.5787200368168754,
        0.5818624293887887, 0.585021884841625, 0.5881984958251406, 0.5913923554921704,
        0.5946035575013605, 0.5978321960199137, 0.6010783657263515, 0.6043421618132907,
        0.6076236799902344, 0.6109230164863786, 0.6142402680534349, 0.6175755319684665,
        0.620928906036742, 0.6243004885946023, 0.6276903785123455, 0.6310986751971253,
        0.6345254785958666, 0.637970889198196, 0.6414350080393891, 0.6449179367033329,
        0.6484197773255048, 0.6519406325959679, 0.6554806057623822, 0.659039800633032,
        0.6626183215798706, 0.6662162735415805, 0.6698337620266515, 0.6734708931164728,
        0.6771277734684463, 0.6808045103191123, 0.6845012114872953, 0.688217985377265,
        0.6919549409819159, 0.6957121878859629, 0.6994898362691555, 0.7032879969095076,
        0.7071067811865475, 0.7109463010845827, 0.7148066691959849, 0.718687998724491,
        0.7225904034885232, 0.7265139979245261, 0.7304588970903234, 0.7344252166684908,
        0.7384130729697496, 0.7424225829363761, 0.7464538641456323, 0.7505070348132126,
        0.7545822137967112, 0.7586795205991071, 0.762799075372269, 0.7669409989204777,
        0.7711054127039704, 0.7752924388424999, 0.7795022001189185, 0.7837348199827764,
        0.7879904225539431, 0.7922691326262467, 0.7965710756711334, 0.8008963778413465,
        0.805245165974627, 0.8096175675974316, 0.8140137109286738, 0.8184337248834821,
        0.8228777390769823, 0.8273458838280969, 0.8318382901633681, 0.8363550898207981,
        0.8408964152537144, 0.8454623996346523, 0.8500531768592616, 0.8546688815502312,
        0.8593096490612387, 0.8639756154809185, 0.8686669176368529, 0.8733836930995842,
        0.8781260801866495, 0.8828942179666361, 0.8876882462632604, 0.8925083056594671,
        0.8973545375015533, 0.9022270839033115, 0.9071260877501991, 0.9120516927035263,
        0.9170040432046711, 0.9219832844793128, 0.9269895625416926, 0.9320230241988943,
        0.9370838170551498, 0.9421720895161669, 0.9472879907934827, 0.9524316709088368,
        0.9576032806985735, 0.9628029718180622, 0.9680308967461471, 0.9732872087896164,
        0.9785720620876999, 0.9838856116165875, 0.9892280131939752, 0.9945994234836328,
    ],
    // Schema 8:
    &[
        0.5, 0.5013556375251013, 0.5027149505564014, 0.5040779490592088,
        0.5054446430258502, 0.5068150424757447, 0.5081891574554764, 0.509566998038869,
        0.5109485743270583, 0.5123338964485679, 0.5137229745593818, 0.5151158188430205,
        0.5165124395106142, 0.5179128468009786, 0.5193170509806894, 0.520725062344158,
        0.5221368912137069, 0.5235525479396449, 0.5249720429003435, 0.526395386502313,
        0.5278225891802786, 0.5292536613972564, 0.5306886136446309, 0.5321274564422321,
        0.5335702003384117, 0.5350168559101208, 0.5364674337629877, 0.5379219445313954,
        0.5393803988785598, 0.5408428074966075, 0.5423091811066545, 0.5437795304588847,
        0.5452538663326288, 0.5467321995364429, 0.5482145409081883, 0.549700901315111,
        0.5511912916539204, 0.5526857228508706, 0.5541842058618393, 0.5556867516724088,
        0.5571933712979462, 0.5587040757836845, 0.5602188762048033, 0.5617377836665098,
        0.5632608093041209, 0.564787964283144, 0.5663192597993595, 0.5678547070789026,
        0.5693943173783458, 0.5709381019847808, 0.572486072215902, 0.5740382394200894,
        0.5755946149764913, 0.5771552102951081, 0.5787200368168754, 0.5802891060137493,
        0.5818624293887887, 0.5834400184762408, 0.585021884841625, 0.5866080400818185,
        0.5881984958251406, 0.5897932637314379, 0.5913923554921704, 0.5929957828304968,
        0.5946035575013605, 0.5962156912915756, 0.5978321960199137, 0.5994530835371903,
        0.6010783657263515, 0.6027080545025619, 0.6043421618132907, 0.6059806996384005,
        0.6076236799902344, 0.6092711149137041, 0.6109230164863786, 0.6125793968185725,
        0.6142402680534349, 0.6159056423670379, 0.6175755319684665, 0.6192499490999082,
        0.620928906036742, 0.622612415087629, 0.6243004885946023, 0.6259931389331581,
        0.6276903785123455, 0.6293922197748583, 0.6310986751971253, 0.6328097572894031,
        0.6345254785958666, 0.6362458516947014, 0.637970889198196, 0.6397006037528346,
        0.6414350080393891, 0.6431741147730128, 0.6449179367033329, 0.6466664866145447,
        0.6484197773255048, 0.6501778216898253, 0.6519406325959679, 0.6537082229673385,
        0.6554806057623822, 0.6572577939746774, 0.659039800633032, 0.6608266388015788,
        0.6626183215798706, 0.6644148621029772, 0.6662162735415805, 0.6680225691020727,
        0.6698337620266515, 0.6716498655934177, 0.6734708931164728, 0.6752968579460171,
        0.6771277734684463, 0.6789636531064505, 0.6808045103191123, 0.6826503586020058,
        0.6845012114872953, 0.6863570825438342, 0.688217985377265, 0.690083933630119,
        0.6919549409819159, 0.6938310211492645, 0.6957121878859629, 0.6975984549830999,
        0.6994898362691555, 0.7013863456101023, 0.7032879969095076, 0.7051948041086352,
        0.7071067811865475, 0.7090239421602076, 0.7109463010845827, 0.7128738720527471,
        0.7148066691959849, 0.7167447066838943, 0.718687998724491, 0.7206365595643126,
        0.7225904034885232, 0.7245495448210174, 0.7265139979245261, 0.7284837772007218,
        0.7304588970903234, 0.7324393720732029, 0.7344252166684908, 0.7364164454346837,
        0.7384130729697496, 0.7404151139112358, 0.7424225829363761, 0.7444354947621984,
        0.7464538641456323, 0.7484777058836176, 0.7505070348132126, 0.7525418658117031,
        0.7545822137967112, 0.7566280937263048, 0.7586795205991071, 0.7607365094544071,
        0.762799075372269, 0.7648672334736434, 0.7669409989204777, 0.7690203869158282,
        0.7711054127039704, 0.7731960915705107, 0.7752924388424999, 0.7773944698885442,
        0.7795022001189185, 0.7816156449856788, 0.7837348199827764, 0.7858597406461707,
        0.7879904225539431, 0.7901268813264122, 0.7922691326262467, 0.7944171921585818,
        0.7965710756711334, 0.7987307989543135, 0.8008963778413465, 0.8030678282083853,
        0.805245165974627, 0.8074284071024302, 0.8096175675974316, 0.8118126635086642,
        0.8140137109286738, 0.8162207259936375, 0.8184337248834821, 0.820652723822003,
        0.8228777390769823, 0.8251087869603088, 0.8273458838280969, 0.8295890460808079,
        0.8318382901633681, 0.8340936325652911, 0.8363550898207981, 0.8386226785089391,
        0.8408964152537144, 0.8431763167241966, 0.8454623996346523, 0.8477546807446661,
        0.8500531768592616, 0.8523579048290255, 0.8546688815502312, 0.8569861239649629,
        0.8593096490612387, 0.8616394738731368, 0.8639756154809185, 0.8663180910111553,
        0.8686669176368529, 0.871022112577578, 0.8733836930995842, 0.8757516765159389,
        0.8781260801866495, 0.8805069215187917, 0.8828942179666361, 0.8852879870317771,
        0.8876882462632604, 0.890095013257712, 0.8925083056594671, 0.8949281411607002,
        0.8973545375015533, 0.8997875124702672, 0.9022270839033115, 0.9046732696855155,
        0.9071260877501991, 0.909585556079304, 0.9120516927035263, 0.9145245157024483,
        0.9170040432046711, 0.9194902933879467, 0.9219832844793128, 0.9244830347552253,
        0.9269895625416926, 0.92950288621441, 0.9320230241988943, 0.9345499949706191,
        0.9370838170551498, 0.93962450902828, 0.9421720895161669, 0.9447265771954693,
        0.9472879907934827, 0.9498563490882775, 0.9524316709088368, 0.9550139751351947,
        0.9576032806985735, 0.9601996065815236, 0.9628029718180622, 0.9654133954938133,
        0.9680308967461471, 0.9706554947643201, 0.9732872087896164, 0.9759260581154889,
        0.9785720620876999, 0.9812252401044634, 0.9838856116165875, 0.9865531961276168,
        0.9892280131939752, 0.9919100824251095, 0.9945994234836328, 0.9972960560854698,
    ],
];

/// Port of upstream `reduceResolution` with `inplace` false: returns new
/// spans and buckets in `target_schema`, which must be lower than
/// `origin_schema`.
///
/// Set `delta_buckets` if the buckets are deltas (integer histograms).
/// Fails if the spans need more or fewer buckets than there are, or if a
/// span other than the first has a negative offset.
pub(crate) fn reduce_resolution<T: InternalBucketCount>(
    origin_spans: &[Span],
    origin_buckets: &[T],
    origin_schema: i32,
    target_schema: i32,
    delta_buckets: bool,
) -> Result<(Vec<Span>, Vec<T>), HistogramError> {
    let mut spans = origin_spans.to_vec();
    let mut buckets = origin_buckets.to_vec();
    reduce_resolution_in_place(
        &mut spans,
        &mut buckets,
        origin_schema,
        target_schema,
        delta_buckets,
    )?;
    Ok((spans, buckets))
}

/// Port of upstream `reduceResolution` with `inplace` true: the output
/// reuses the input vectors.
///
/// On error, both vectors are left empty: upstream callers assign the nil
/// slices it returns to the histogram, after it has already overwritten a
/// prefix of the input.
pub(crate) fn reduce_resolution_in_place<T: InternalBucketCount>(
    spans: &mut Vec<Span>,
    buckets: &mut Vec<T>,
    origin_schema: i32,
    target_schema: i32,
    delta_buckets: bool,
) -> Result<(), HistogramError> {
    let res = reduce_resolution_core(spans, buckets, origin_schema, target_schema, delta_buckets);
    if res.is_err() {
        spans.clear();
        buckets.clear();
    }
    res
}

fn reduce_resolution_core<T: InternalBucketCount>(
    spans: &mut Vec<Span>,
    buckets: &mut Vec<T>,
    origin_schema: i32,
    target_schema: i32,
    delta_buckets: bool,
) -> Result<(), HistogramError> {
    // Writing into the input is safe: a target span is only started at the
    // first bucket of an origin span, and every origin bucket yields at most
    // one target bucket, so the write cursors never pass the read cursors.
    let n_buckets = buckets.len();
    let mut n_target_spans: usize = 0;
    let mut n_target_buckets: usize = 0;
    let mut bucket_idx: i32 = 0; // The index of the bucket in the origin schema.
    let mut bucket_count_idx: usize = 0; // Position in the origin buckets.
    let mut last_bucket_count = T::ZERO; // The last visited bucket's count in the origin schema.
    let mut last_target_bucket_idx: i32 = 0;
    let mut last_target_bucket_count = T::ZERO;

    for n in 0..spans.len() {
        let span = spans[n];
        if n > 0 && span.offset < 0 {
            return Err(HistogramError::wrap(
                format!("span number {} with offset {}", n + 1, span.offset),
                HistogramError::SpanNegativeOffset,
            ));
        }
        bucket_idx = bucket_idx.wrapping_add(span.offset);
        for _ in 0..span.length {
            // Protect against too few buckets in the origin.
            if bucket_count_idx >= n_buckets {
                return Err(HistogramError::wrap(
                    format!("have {n_buckets} buckets but spans need more"),
                    HistogramError::SpansBucketsMismatch,
                ));
            }
            let target_bucket_idx = target_idx(bucket_idx, origin_schema, target_schema);
            let origin = buckets[bucket_count_idx];
            if n_target_spans == 0 {
                // This is the first span in the target spans.
                spans[0] = Span {
                    offset: target_bucket_idx,
                    length: 1,
                };
                n_target_spans = 1;
                buckets[0] = origin;
                n_target_buckets = 1;
                last_target_bucket_idx = target_bucket_idx;
                last_bucket_count = origin;
                last_target_bucket_count = origin;
            } else if last_target_bucket_idx == target_bucket_idx {
                // Merge into the same target bucket as the previous bucket.
                let last = n_target_buckets - 1;
                if delta_buckets {
                    last_bucket_count = last_bucket_count.add(origin);
                    buckets[last] = buckets[last].add(last_bucket_count);
                    last_target_bucket_count = last_target_bucket_count.add(last_bucket_count);
                } else {
                    buckets[last] = buckets[last].add(origin);
                }
            } else if last_target_bucket_idx.wrapping_add(1) == target_bucket_idx {
                // A new target bucket next to the previous one: extend the
                // current target span.
                spans[n_target_spans - 1].length += 1;
                last_target_bucket_idx = last_target_bucket_idx.wrapping_add(1);
                if delta_buckets {
                    last_bucket_count = last_bucket_count.add(origin);
                    buckets[n_target_buckets] = last_bucket_count.sub(last_target_bucket_count);
                    last_target_bucket_count = last_bucket_count;
                } else {
                    buckets[n_target_buckets] = origin;
                }
                n_target_buckets += 1;
            } else if last_target_bucket_idx.wrapping_add(1) < target_bucket_idx {
                // A new target bucket after a gap: add a new target span.
                spans[n_target_spans] = Span {
                    offset: target_bucket_idx
                        .wrapping_sub(last_target_bucket_idx)
                        .wrapping_sub(1),
                    length: 1,
                };
                n_target_spans += 1;
                last_target_bucket_idx = target_bucket_idx;
                if delta_buckets {
                    last_bucket_count = last_bucket_count.add(origin);
                    buckets[n_target_buckets] = last_bucket_count.sub(last_target_bucket_count);
                    last_target_bucket_count = last_bucket_count;
                } else {
                    buckets[n_target_buckets] = origin;
                }
                n_target_buckets += 1;
            }
            // Upstream has no case for a target index below the last one,
            // which only int32 wraparound produces: the bucket is dropped,
            // and with deltas its count is not carried.
            bucket_idx = bucket_idx.wrapping_add(1);
            bucket_count_idx += 1;
        }
    }
    if bucket_count_idx != n_buckets {
        return Err(HistogramError::wrap(
            format!("spans need {bucket_count_idx} buckets, have {n_buckets} buckets"),
            HistogramError::SpansBucketsMismatch,
        ));
    }
    spans.truncate(n_target_spans);
    buckets.truncate(n_target_buckets);
    Ok(())
}

/// Port of upstream `mustReduceResolution`: [`reduce_resolution`] that
/// panics on invalid spans.
pub(crate) fn must_reduce_resolution<T: InternalBucketCount>(
    origin_spans: &[Span],
    origin_buckets: &[T],
    origin_schema: i32,
    target_schema: i32,
    delta_buckets: bool,
) -> (Vec<Span>, Vec<T>) {
    reduce_resolution(
        origin_spans,
        origin_buckets,
        origin_schema,
        target_schema,
        delta_buckets,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

/// Port of upstream `mustReduceResolution` with `inplace` true.
pub(crate) fn must_reduce_resolution_in_place<T: InternalBucketCount>(
    spans: &mut Vec<Span>,
    buckets: &mut Vec<T>,
    origin_schema: i32,
    target_schema: i32,
    delta_buckets: bool,
) {
    reduce_resolution_in_place(spans, buckets, origin_schema, target_schema, delta_buckets)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// Port of upstream `targetIdx`: the bucket index in the target schema of
/// bucket `idx` in the origin schema.
pub(crate) fn target_idx(idx: i32, origin_schema: i32, target_schema: i32) -> i32 {
    // Go wraps the int32 subtraction; the shift is at most 61 for known
    // schemas, but Go saturates shifts of 32 or more to the sign bit.
    let shift = origin_schema - target_schema;
    let shifted = if shift >= 32 {
        idx.wrapping_sub(1) >> 31
    } else {
        idx.wrapping_sub(1) >> shift
    };
    shifted.wrapping_add(1)
}
