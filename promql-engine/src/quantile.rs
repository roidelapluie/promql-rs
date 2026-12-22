//! Port of upstream `promql/quantile.go`: quantiles and fractions of classic
//! and native histograms.
//!
//! Upstream returns annotations next to some of the answers. This engine has
//! no annotations yet, so they are left out; the values are the same.

use promql_model::histogram::{go_log2, FloatHistogram};

use crate::selector::is_stale;

/// Port of upstream `smallDeltaTolerance`: relative differences between the
/// counts of classic buckets below it are taken for rounding errors.
const SMALL_DELTA_TOLERANCE: f64 = 1e-12;

/// Port of upstream `promql.Bucket`: a bucket of a classic histogram, its
/// count cumulative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bucket {
    pub(crate) upper_bound: f64,
    pub(crate) count: f64,
}

/// Port of upstream `BucketQuantile`. The buckets come sorted by upper bound,
/// which upstream does here.
pub(crate) fn bucket_quantile(q: f64, buckets: &mut Vec<Bucket>) -> f64 {
    if q.is_nan() {
        return f64::NAN;
    }
    if q < 0.0 {
        return f64::NEG_INFINITY;
    }
    if q > 1.0 {
        return f64::INFINITY;
    }
    if buckets
        .last()
        .is_none_or(|b| b.upper_bound != f64::INFINITY)
    {
        return f64::NAN;
    }
    coalesce_buckets(buckets);
    ensure_monotonic_and_ignore_small_deltas(buckets, SMALL_DELTA_TOLERANCE);
    let [explicit @ .., last] = &buckets[..] else {
        return f64::NAN;
    };
    if explicit.is_empty() || last.count == 0.0 {
        return f64::NAN;
    }
    let mut rank = q * last.count;
    let b = go_search(explicit.len(), |i| explicit[i].count >= rank);
    if b == explicit.len() {
        return explicit[b - 1].upper_bound;
    }
    if b == 0 && explicit[0].upper_bound <= 0.0 {
        return explicit[0].upper_bound;
    }
    let mut start = 0.0;
    let end = explicit[b].upper_bound;
    let mut count = explicit[b].count;
    if b > 0 {
        start = explicit[b - 1].upper_bound;
        count -= explicit[b - 1].count;
        rank -= explicit[b - 1].count;
    }
    start + (end - start) * (rank / count)
}

/// Go's `sort.Search`: the smallest index in `0..n` for which `found` holds.
/// A NaN count can make it hold for an index and not for a later one. Then
/// the answer depends on the indices looked at, so they are Go's.
fn go_search(n: usize, found: impl Fn(usize) -> bool) -> usize {
    let (mut i, mut j) = (0, n);
    while i < j {
        let h = (i + j) / 2;
        if found(h) {
            j = h;
        } else {
            i = h + 1;
        }
    }
    i
}

/// Port of upstream `BucketFraction`. The buckets come sorted by upper bound,
/// which upstream does here.
pub(crate) fn bucket_fraction(lower: f64, upper: f64, buckets: &mut Vec<Bucket>) -> f64 {
    if buckets
        .last()
        .is_none_or(|b| b.upper_bound != f64::INFINITY)
    {
        return f64::NAN;
    }
    coalesce_buckets(buckets);
    let count = buckets[buckets.len() - 1].count;
    if count == 0.0 || lower.is_nan() || upper.is_nan() {
        return f64::NAN;
    }
    if lower >= upper {
        return 0.0;
    }

    let mut ranks = Ranks::new(lower, upper);
    let mut rank = 0.0;
    // A first bucket with a positive upper bound is taken to hold positive
    // observations only, so that it starts at 0.
    let mut lower_bound = if buckets[0].upper_bound <= 0.0 {
        f64::NEG_INFINITY
    } else {
        0.0
    };
    for b in buckets.iter() {
        let interpolate = |v: f64| {
            // An infinitely wide bucket cannot be interpolated. The formula
            // below takes nothing of one that ends at +Inf; one that starts
            // at -Inf would answer NaN.
            if lower_bound == f64::NEG_INFINITY {
                return b.count;
            }
            rank + (b.count - rank) * (v - lower_bound) / (b.upper_bound - lower_bound)
        };
        if ranks.visit(lower_bound, b.upper_bound, rank, interpolate) {
            break;
        }
        rank = b.count;
        lower_bound = b.upper_bound;
    }
    ranks.fraction(count, count)
}

/// Port of upstream `HistogramQuantile`.
pub(crate) fn histogram_quantile(q: f64, h: &FloatHistogram) -> f64 {
    if q < 0.0 {
        return f64::NEG_INFINITY;
    }
    if q > 1.0 {
        return f64::INFINITY;
    }
    if h.count == 0.0 || q.is_nan() {
        return f64::NAN;
    }

    // NaN observations count in `h.count` but are in no bucket, so the rank
    // has to be counted from the lowest one if there may be any.
    let forward = h.sum.is_nan() || q < 0.5;
    let mut rank = if forward {
        q * h.count
    } else {
        (1.0 - q) * h.count
    };
    let mut count = 0.0;
    let mut bucket = None;
    let mut walk = |b: promql_model::histogram::Bucket| {
        if b.count == 0.0 {
            // Upstream leaves the last bucket it looked at in `bucket`, empty
            // or not.
            bucket = Some(b);
            return false;
        }
        count += b.count;
        bucket = Some(b);
        count >= rank
    };
    if forward {
        h.all_bucket_iterator().any(&mut walk);
    } else {
        h.all_reverse_bucket_iterator().any(&mut walk);
    }
    let (mut lower, mut upper, in_bucket) =
        bucket.map_or((0.0, 0.0, 0.0), |b| (b.lower, b.upper, b.count));

    if !h.uses_custom_buckets() && lower < 0.0 && upper > 0.0 {
        // In the zero bucket, with observations on one side only.
        if h.negative_buckets.is_empty() && !h.positive_buckets.is_empty() {
            lower = 0.0;
        } else if h.positive_buckets.is_empty() && !h.negative_buckets.is_empty() {
            upper = 0.0;
        }
    } else if h.uses_custom_buckets() {
        if lower == f64::NEG_INFINITY {
            if upper <= 0.0 {
                return upper;
            }
            lower = 0.0;
        } else if upper == f64::INFINITY {
            return lower;
        }
    }
    // Rounding can take the sum of the buckets past the count.
    if count > h.count {
        count = h.count;
    }
    if count < rank {
        // The rank is among the NaN observations, or, without any, the
        // histogram is inconsistent.
        return if h.sum.is_nan() { f64::NAN } else { upper };
    }
    if forward {
        rank -= count - in_bucket;
    } else {
        rank = count - rank;
    }
    let fraction = rank / in_bucket;
    if h.uses_custom_buckets() || (lower <= 0.0 && upper >= 0.0) {
        return lower + (upper - lower) * fraction;
    }
    // Exponential buckets are all as wide on a logarithmic scale.
    let log_lower = go_log2(lower.abs());
    let log_upper = go_log2(upper.abs());
    if lower > 0.0 {
        return (log_lower + (log_upper - log_lower) * fraction).exp2();
    }
    -(log_upper + (log_lower - log_upper) * (1.0 - fraction)).exp2()
}

/// Port of upstream `HistogramFraction`.
pub(crate) fn histogram_fraction(lower: f64, upper: f64, h: &FloatHistogram) -> f64 {
    if h.count == 0.0 || lower.is_nan() || upper.is_nan() {
        return f64::NAN;
    }
    if lower >= upper {
        return 0.0;
    }

    let custom = h.uses_custom_buckets();
    let mut ranks = Ranks::new(lower, upper);
    let (mut count, mut rank) = (0.0, 0.0);
    let mut buckets = h.all_bucket_iterator();
    for mut b in buckets.by_ref() {
        count += b.count;
        let mut zero_bucket = false;
        if custom {
            // As for classic histograms, see `bucket_fraction`.
            if b.lower == f64::NEG_INFINITY && b.upper > 0.0 {
                b.lower = 0.0;
            }
        } else if b.lower <= 0.0 && b.upper >= 0.0 {
            zero_bucket = true;
            if h.negative_buckets.is_empty() && !h.positive_buckets.is_empty() {
                b.lower = 0.0;
            } else if h.positive_buckets.is_empty() && !h.negative_buckets.is_empty() {
                b.upper = 0.0;
            }
        }
        let linear = custom || zero_bucket;
        let interpolate = |v: f64| {
            // See `bucket_fraction`.
            if linear && b.lower == f64::NEG_INFINITY {
                return b.count;
            }
            rank + b.count * b.fraction_below(v, linear)
        };
        if ranks.visit(b.lower, b.upper, rank, interpolate) {
            break;
        }
        rank += b.count;
    }
    if h.sum.is_nan() {
        // NaN observations are in no bucket: only what the buckets hold can
        // be below a bound.
        count += buckets.map(|b| b.count).sum::<f64>();
    } else {
        count = h.count;
    }
    ranks.fraction(count, h.count)
}

/// How many observations are below each of the two bounds of a fraction:
/// the walk `HistogramFraction` and `BucketFraction` share upstream by
/// repeating it.
struct Ranks {
    bounds: [f64; 2],
    ranks: [Option<f64>; 2],
}

impl Ranks {
    fn new(lower: f64, upper: f64) -> Self {
        Self {
            bounds: [lower, upper],
            ranks: [None, None],
        }
    }

    /// Look at the next bucket, with `rank` observations below it; true once
    /// both bounds are placed.
    fn visit(
        &mut self,
        lower: f64,
        upper: f64,
        rank: f64,
        interpolate: impl Fn(f64) -> f64,
    ) -> bool {
        for (bound, placed) in self.bounds.iter().zip(&mut self.ranks) {
            if placed.is_some() {
                continue;
            }
            if lower >= *bound {
                *placed = Some(rank);
            } else if lower < *bound && upper > *bound {
                *placed = Some(interpolate(*bound));
            }
        }
        self.ranks.iter().all(Option::is_some)
    }

    /// The fraction of `total` between the bounds, of which `count` can be
    /// below one.
    fn fraction(&self, count: f64, total: f64) -> f64 {
        let [lower, upper] = self.ranks.map(|rank| match rank {
            // Not `min`: a NaN rank stays one.
            Some(rank) if rank > count => count,
            Some(rank) => rank,
            None => count,
        });
        (upper - lower) / total
    }
}

/// Port of upstream `coalesceBuckets`: buckets with the same upper bound,
/// adjacent as they are sorted, become one.
fn coalesce_buckets(buckets: &mut Vec<Bucket>) {
    buckets.dedup_by(|b, last| {
        let same = b.upper_bound == last.upper_bound;
        if same {
            last.count += b.count;
        }
        same
    });
}

/// Port of upstream `ensureMonotonicAndIgnoreSmallDeltas`: the counts are
/// cumulative, so none may be below the one before it. They can be, since the
/// buckets were scraped or computed on separately.
fn ensure_monotonic_and_ignore_small_deltas(buckets: &mut [Bucket], tolerance: f64) {
    let Some((first, rest)) = buckets.split_first_mut() else {
        return;
    };
    let mut prev = first.count;
    for b in rest {
        if b.count == prev {
            continue;
        }
        if almost_equal(prev, b.count, tolerance) || b.count < prev {
            b.count = prev;
            continue;
        }
        prev = b.count;
    }
}

/// Port of upstream `util/almost.Equal`.
fn almost_equal(a: f64, b: f64, epsilon: f64) -> bool {
    if is_stale(a) || is_stale(b) {
        return is_stale(a) && is_stale(b);
    }
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a == b {
        return true;
    }
    let abs_sum = a.abs() + b.abs();
    let diff = (a - b).abs();
    if a == 0.0 || b == 0.0 || abs_sum < f64::MIN_POSITIVE {
        return diff < epsilon * f64::MIN_POSITIVE;
    }
    diff / abs_sum.min(f64::MAX) < epsilon
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buckets(of: &[(f64, f64)]) -> Vec<Bucket> {
        of.iter()
            .map(|&(upper_bound, count)| Bucket { upper_bound, count })
            .collect()
    }

    const INF: f64 = f64::INFINITY;

    /// Cases after upstream `TestBucketQuantile_ForcedMonotonicity`.
    #[test]
    fn buckets_are_made_monotonic() {
        type Case<'a> = (&'a str, &'a [(f64, f64)], [f64; 4]);
        let cases: &[Case<'_>] = &[
            (
                "simple - monotonic",
                &[(10., 10.), (15., 15.), (20., 15.), (30., 15.), (INF, 15.)],
                [15.0, 14.85, 14.25, 7.5],
            ),
            (
                "simple - non-monotonic middle",
                &[
                    (10., 10.),
                    (15., 15.),
                    (20., 15.00000000001),
                    (30., 15.),
                    (INF, 15.),
                ],
                [15.0, 14.85, 14.25, 7.5],
            ),
            (
                "very small precision error in the last bucket",
                &[(10., 1.0), (15., 2.0), (INF, 2.0 - 1e-15)],
                [15.0, 14.9, 14.5, 10.0],
            ),
            (
                "a decrease of any size",
                &[(10., 10.), (15., 15.), (20., 3.), (INF, 15.)],
                [15.0, 14.85, 14.25, 7.5],
            ),
        ];
        for (name, of, want) in cases {
            for (q, want) in [1.0, 0.99, 0.95, 0.5].into_iter().zip(want) {
                let got = bucket_quantile(q, &mut buckets(of));
                assert!(
                    (got - want).abs() < 1e-9,
                    "{name}: {q} is {got}, not {want}"
                );
            }
        }
    }

    #[test]
    fn a_classic_quantile_needs_an_infinite_bucket_and_another() {
        assert!(bucket_quantile(0.5, &mut Vec::new()).is_nan());
        assert!(bucket_quantile(0.5, &mut buckets(&[(1., 1.), (2., 2.)])).is_nan());
        assert!(bucket_quantile(0.5, &mut buckets(&[(INF, 2.)])).is_nan());
        assert!(bucket_quantile(0.5, &mut buckets(&[(1., 0.), (INF, 0.)])).is_nan());
        assert!(bucket_fraction(0.0, 1.0, &mut buckets(&[(1., 1.)])).is_nan());
        assert_eq!(
            bucket_fraction(0.0, 1.0, &mut buckets(&[(1., 1.), (INF, 4.)])),
            0.25
        );
    }

    /// The value is what Prometheus answers.
    #[test]
    fn a_nan_count_is_searched_past_as_go_does() {
        let of = [
            (1., 0.),
            (2., 0.),
            (3., 0.),
            (4., 8.),
            (5., f64::NAN),
            (INF, 10.),
        ];
        assert_eq!(bucket_quantile(0.5, &mut buckets(&of)), 5.0);
    }

    #[test]
    fn equal_bounds_are_one_bucket() {
        let split = &mut buckets(&[(1., 1.), (1., 3.), (INF, 2.), (INF, 6.)]);
        let whole = &mut buckets(&[(1., 4.), (INF, 8.)]);
        assert_eq!(bucket_quantile(0.25, split), 0.5);
        assert_eq!(bucket_quantile(0.25, whole), 0.5);
        assert_eq!(split, whole);
    }

    /// Upstream takes the last bucket of an empty walk, whose bounds are zero.
    #[test]
    fn a_histogram_without_buckets_does_not_panic() {
        let mut h = FloatHistogram {
            count: 1.0,
            ..FloatHistogram::default()
        };
        for q in [0.0, 0.3, 0.5, 1.0] {
            histogram_quantile(q, &h);
        }
        h.sum = f64::NAN;
        assert!(histogram_quantile(0.5, &h).is_nan());
    }
}
