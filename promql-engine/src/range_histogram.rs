//! Range functions over a window that may hold native histograms: the
//! histogram branches of `extrapolatedRate`, `histogramRate`, `instantValue`,
//! `funcFirstOverTime`, `funcSumOverTime`, `funcAvgOverTime`, `funcResets` and
//! `funcChanges`, and `extendedHistogramRate` with what it calls, in Prometheus's
//! `promql/functions.go`, and that of `smoothSeries` in its `promql/engine.go`,
//! at ccdfcea8.
//!
//! A window of floats alone goes back to [`crate::range`], as does what is
//! left of a mixed one for the functions that ignore histograms. The walk that
//! finds the window is the same too.
//!
//! Upstream explains most of the answers missing here with an annotation,
//! which this engine does not have yet. Start timestamps are not read either,
//! see [`crate::extended`].

use promql_model::histogram::{CounterResetHint, FloatHistogram, HistogramError};

use crate::aggregate_histogram::Total;
use crate::extended::{bound_samples, pick_first_sample_index};
use crate::histogram::Payload;
use crate::range::{extrapolation_factor, Boundary, Fold, Func, Window};

/// The value of `fold` for one window. `samples` are those of `w`, whose own
/// values are not read, with the ordinals they are kept under. An error is one
/// upstream fails the query with.
pub(crate) fn evaluate(
    fold: Fold,
    w: &Window,
    samples: &[(u64, Payload)],
) -> Result<Option<Payload>, HistogramError> {
    debug_assert_eq!(w.ts.len(), samples.len());
    let func = match fold {
        Fold::Func(func) => func,
        Fold::PredictLinear { .. } | Fold::QuantileOverTime(_) => {
            return Ok(of_floats(fold, w, samples))
        }
        Fold::Bounded(func, boundary) => return bounded(func, boundary, w, samples),
        Fold::Smooth => return of_one_kind(fold, w, samples, |h| smooth(w, h)),
    };
    match func {
        Func::Changes => Ok(Some(count_pairs(samples, changed))),
        Func::Resets => Ok(Some(count_pairs(samples, reset))),
        // These read two samples, whatever came before them.
        Func::Irate | Func::Idelta => {
            let from = samples.len().saturating_sub(2);
            let last = Window {
                ts: &w.ts[from..],
                ..*w
            };
            of_one_kind(fold, &last, &samples[from..], |h| {
                instant_value(&last, h, func == Func::Irate)
            })
        }
        Func::Rate => of_one_kind(fold, w, samples, |h| extrapolated_rate(w, h, true, true)),
        Func::Increase => of_one_kind(fold, w, samples, |h| extrapolated_rate(w, h, true, false)),
        Func::Delta => of_one_kind(fold, w, samples, |h| extrapolated_rate(w, h, false, false)),
        Func::FirstOverTime => Ok(first(w, samples)),
        Func::SumOverTime => of_one_kind(fold, w, samples, sum),
        Func::AvgOverTime => of_one_kind(fold, w, samples, mean),
        Func::MinOverTime
        | Func::MaxOverTime
        | Func::StddevOverTime
        | Func::StdvarOverTime
        | Func::Deriv => Ok(of_floats(fold, w, samples)),
        Func::CountOverTime | Func::LastOverTime | Func::PresentOverTime => {
            unreachable!("{func:?} does not fold its window")
        }
    }
}

/// [`crate::extended::bounded`] over a window that may hold histograms.
fn bounded(
    func: Func,
    boundary: Boundary,
    w: &Window,
    samples: &[(u64, Payload)],
) -> Result<Option<Payload>, HistogramError> {
    let smoothed = boundary == Boundary::Smoothed;
    let rate = |is_counter, is_rate| {
        of_one_kind(Fold::Bounded(func, boundary), w, samples, |h| {
            extended_rate(w, h, smoothed, is_counter, is_rate)
        })
    };
    let count = |differ: fn(&Payload, &Payload) -> bool| {
        let first = pick_first_sample_index(w, boundary);
        Ok(first.map(|first| count_pairs(&samples[first..], differ)))
    };
    match func {
        Func::Rate => rate(true, true),
        Func::Increase => rate(true, false),
        Func::Delta => rate(false, false),
        Func::Changes => count(changed),
        Func::Resets => count(reset),
        _ => unreachable!("{func:?} is not anchored- or smoothed-safe"),
    }
}

/// `fold` over the floats of the window. The bounds stay those of the window.
fn of_floats(fold: Fold, w: &Window, samples: &[(u64, Payload)]) -> Option<Payload> {
    let (ts, vs): (Vec<i64>, Vec<f64>) =
        w.ts.iter()
            .zip(samples)
            .filter_map(|(t, (_, p))| match p {
                Payload::Float(v) => Some((*t, *v)),
                Payload::Histogram(_) => None,
            })
            .unzip();
    let floats = Window {
        ts: &ts,
        vs: &vs,
        ..*w
    };
    fold.of(&floats, &mut Vec::new()).map(Payload::Float)
}

/// Nothing if the window holds both kinds, `fold` if it holds floats.
fn of_one_kind(
    fold: Fold,
    w: &Window,
    samples: &[(u64, Payload)],
    of_histograms: impl FnOnce(&[&FloatHistogram]) -> Result<Option<FloatHistogram>, HistogramError>,
) -> Result<Option<Payload>, HistogramError> {
    let histograms: Vec<&FloatHistogram> = samples
        .iter()
        .filter_map(|(_, p)| match p {
            Payload::Float(_) => None,
            Payload::Histogram(h) => Some(h),
        })
        .collect();
    if histograms.is_empty() {
        return Ok(of_floats(fold, w, samples));
    }
    if histograms.len() != samples.len() {
        return Ok(None);
    }
    match of_histograms(&histograms) {
        Ok(h) => Ok(h.map(Payload::Histogram)),
        // Exponential and custom buckets do not mix, and upstream drops the
        // answer with a warning. Any other error is a layout it panics on.
        Err(e) if e.is(&HistogramError::IncompatibleSchema) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The oldest sample. Of a float and a histogram at the same time, which are
/// kept in that order, upstream takes the histogram.
fn first(w: &Window, samples: &[(u64, Payload)]) -> Option<Payload> {
    let oldest = w.ts.first()?;
    let mut tied = w.ts.iter().zip(samples).take_while(|(t, _)| *t == oldest);
    let histogram = tied.find(|(_, (_, p))| matches!(p, Payload::Histogram(_)));
    let (_, payload) = histogram.map_or(&samples[0], |(_, sample)| sample);
    Some(payload.clone())
}

fn count_pairs(samples: &[(u64, Payload)], differ: impl Fn(&Payload, &Payload) -> bool) -> Payload {
    let pairs = samples.windows(2);
    Payload::Float(pairs.filter(|p| differ(&p[0].1, &p[1].1)).count() as f64)
}

fn changed(prev: &Payload, curr: &Payload) -> bool {
    match (prev, curr) {
        (Payload::Float(p), Payload::Float(c)) => c != p && !(c.is_nan() && p.is_nan()),
        (Payload::Histogram(p), Payload::Histogram(c)) => !c.equals(p),
        _ => true,
    }
}

fn reset(prev: &Payload, curr: &Payload) -> bool {
    match (prev, curr) {
        (Payload::Float(p), Payload::Float(c)) => c < p,
        (Payload::Histogram(p), Payload::Histogram(c)) => c.detect_reset(p),
        _ => true,
    }
}

fn extrapolated_rate(
    w: &Window,
    h: &[&FloatHistogram],
    is_counter: bool,
    is_rate: bool,
) -> Result<Option<FloatHistogram>, HistogramError> {
    if h.len() < 2 {
        return Ok(None);
    }
    let Some(mut increase) = histogram_rate(h, is_counter)? else {
        return Ok(None);
    };
    let factor = extrapolation_factor(w, h[0].count, increase.count, is_counter, is_rate);
    Ok(factor.map(|factor| {
        increase.mul(factor);
        increase
    }))
}

/// The increase over two samples or more, before extrapolation.
fn histogram_rate(
    h: &[&FloatHistogram],
    is_counter: bool,
) -> Result<Option<FloatHistogram>, HistogramError> {
    let last = h[h.len() - 1];
    let mut prev = h[0];
    // With a reset right after the first sample there is no need to look at
    // it, so its layout may be incompatible with the others.
    let nulled;
    if is_counter && h[1].detect_reset(prev) {
        nulled = FloatHistogram {
            schema: h[1].schema,
            custom_values: h[1].custom_values.clone(),
            ..Default::default()
        };
        prev = &nulled;
    }
    let custom = prev.uses_custom_buckets();
    if last.uses_custom_buckets() != custom {
        return Ok(None);
    }
    let mut min_schema = last.schema.min(prev.schema);
    if is_counter {
        for curr in &h[1..h.len() - 1] {
            if curr.uses_custom_buckets() != custom {
                return Ok(None);
            }
            min_schema = min_schema.min(curr.schema);
        }
    }
    let mut increase = last.copy_to_schema(min_schema)?;
    increase.sub(prev)?;
    if is_counter {
        for curr in &h[1..] {
            if curr.detect_reset(prev) {
                increase.add(prev)?;
            }
            prev = curr;
        }
    }
    increase.counter_reset_hint = CounterResetHint::GaugeType;
    increase.compact(0);
    Ok(Some(increase))
}

/// The last two samples, which are all of `h` and `w`.
fn instant_value(
    w: &Window,
    h: &[&FloatHistogram],
    is_rate: bool,
) -> Result<Option<FloatHistogram>, HistogramError> {
    let (&[prev, last], &[t0, t1]) = (h, w.ts) else {
        return Ok(None);
    };
    if t0 == t1 {
        return Ok(None);
    }
    let mut value = last.copy();
    if !is_rate || !last.detect_reset(prev) {
        value.sub(prev)?;
    }
    value.counter_reset_hint = CounterResetHint::GaugeType;
    value.compact(0);
    if is_rate {
        value.div((t1 - t0) as f64 / 1000.0);
    }
    Ok(Some(value))
}

fn sum(h: &[&FloatHistogram]) -> Result<Option<FloatHistogram>, HistogramError> {
    let mut total = Total::new(h[0].copy());
    for h in &h[1..] {
        total.add(h)?;
    }
    total.sum().map(Some)
}

fn mean(h: &[&FloatHistogram]) -> Result<Option<FloatHistogram>, HistogramError> {
    let mut total = Total::new(h[0].copy());
    for h in &h[1..] {
        total.add_to_mean(h)?;
    }
    total.mean().map(Some)
}

/// `extendedHistogramRate`: the difference between the histograms at the bounds,
/// and what resets between them lost.
fn extended_rate(
    w: &Window,
    h: &[&FloatHistogram],
    smoothed: bool,
    is_counter: bool,
    is_rate: bool,
) -> Result<Option<FloatHistogram>, HistogramError> {
    let Some((first, last)) = bound_samples(w, smoothed) else {
        return Ok(None);
    };
    let custom = h[first].uses_custom_buckets();
    if h[first..=last]
        .iter()
        .any(|h| h.uses_custom_buckets() != custom)
    {
        return Ok(None);
    }
    let left_interpolated = smoothed && w.ts[first] < w.range_start;
    let left = if left_interpolated {
        interpolate(w, h, first, w.range_start, is_counter)?
    } else {
        h[first].copy()
    };
    let right = if smoothed && last > 0 && w.ts[last] > w.range_end {
        interpolate(w, h, last - 1, w.range_end, is_counter)?
    } else {
        h[last].copy()
    };
    let mut increase = right.copy();
    increase.sub(&left)?;
    if is_counter {
        // Upstream adds the corrections up before it adds them to the result.
        if let Some(lost) = lost_to_resets(h, first, last, &left, &right, left_interpolated)? {
            increase.add(&lost)?;
        }
    }
    if is_rate {
        increase.div(w.range_ms as f64 / 1000.0);
    }
    increase.counter_reset_hint = CounterResetHint::GaugeType;
    increase.compact(0);
    Ok(Some(increase))
}

/// `correctForCounterResetsHistogram`: the sum of the histograms right before a
/// reset.
fn lost_to_resets(
    h: &[&FloatHistogram],
    first: usize,
    last: usize,
    left: &FloatHistogram,
    right: &FloatHistogram,
    left_interpolated: bool,
) -> Result<Option<FloatHistogram>, HistogramError> {
    // `left` stands for the first sample and `right` for the last, whose hint
    // it has: sweeping the last one too would count its reset twice.
    let (mut prev, mut from) = (left, first + 1);
    if left_interpolated && h[first + 1].detect_reset(h[first]) {
        // `left` was read from after this reset.
        prev = h[first + 1];
        from += 1;
    }
    if from > last {
        // One sample, or both bounds between the same two.
        return Ok(None);
    }
    let mut lost: Option<FloatHistogram> = None;
    for curr in h[from..last].iter().copied().chain([right]) {
        if curr.detect_reset(prev) {
            match &mut lost {
                Some(lost) => {
                    lost.add(prev)?;
                }
                None => lost = Some(prev.copy()),
            }
        }
        prev = curr;
    }
    Ok(lost)
}

/// `interpolateHistograms`: the histogram at `t` on the line from sample `i` to
/// the next. A counter that was reset between them starts from zero.
fn interpolate(
    w: &Window,
    h: &[&FloatHistogram],
    i: usize,
    t: i64,
    is_counter: bool,
) -> Result<FloatHistogram, HistogramError> {
    let (t1, t2) = (w.ts[i], w.ts[i + 1]);
    let (h1, h2) = (h[i], h[i + 1]);
    if t == t1 {
        return Ok(h1.copy());
    }
    if t == t2 {
        return Ok(h2.copy());
    }
    let fraction = (t - t1) as f64 / (t2 - t1) as f64;
    let mut result = h2.copy();
    if is_counter && h2.detect_reset(h1) {
        result.mul(fraction);
        return Ok(result);
    }
    result.sub(h1)?;
    result.mul(fraction);
    result.add(h1)?;
    Ok(result)
}

/// The histogram arm of `smoothSeries` for one step, see
/// [`crate::extended::smooth`]. Unlike a float, a histogram says whether it is
/// a counter: it is one unless both samples are gauges.
fn smooth(w: &Window, h: &[&FloatHistogram]) -> Result<Option<FloatHistogram>, HistogramError> {
    let at = w.range_end;
    let i = w.ts.partition_point(|t| *t < at);
    if w.ts.get(i) == Some(&at) {
        return Ok(Some(h[i].copy()));
    }
    if i == 0 {
        return Ok(None);
    }
    let prev = h[i - 1];
    let Some(next) = h.get(i) else {
        // The hint is about the sample before it, not the value.
        let mut carried = prev.copy();
        carried.counter_reset_hint = CounterResetHint::UnknownCounterReset;
        return Ok(Some(carried));
    };
    if prev.uses_custom_buckets() != next.uses_custom_buckets() {
        return Ok(None);
    }
    let is_gauge = |h: &FloatHistogram| h.counter_reset_hint == CounterResetHint::GaugeType;
    interpolate(w, h, i - 1, at, !(is_gauge(prev) && is_gauge(next))).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_of_a_tie_is_the_histogram() {
        let float = || (0, Payload::Float(1.0));
        let histogram = |o| (o, Payload::Histogram(FloatHistogram::default()));
        for (ts, samples, is_histogram) in [
            ([10, 10, 20], [float(), histogram(1), histogram(2)], true),
            ([10, 20, 20], [float(), histogram(1), histogram(2)], false),
        ] {
            let w = Window {
                ts: &ts,
                vs: &[],
                range_start: 0,
                range_end: 20,
                range_ms: 20,
            };
            let got = first(&w, &samples);
            assert_eq!(matches!(got, Some(Payload::Histogram(_))), is_histogram);
        }
    }
}
