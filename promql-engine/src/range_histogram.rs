//! Range functions over a window that may hold native histograms: the
//! histogram branches of `extrapolatedRate`, `histogramRate`, `instantValue`,
//! `funcSumOverTime`, `funcAvgOverTime`, `funcResets` and `funcChanges` in
//! Prometheus's `promql/functions.go` at ccdfcea8.
//!
//! A window of floats alone goes back to [`crate::range`], as does what is
//! left of a mixed one for the functions that ignore histograms. The walk that
//! finds the window is the same too.
//!
//! Upstream explains most of the answers missing here with an annotation,
//! which this engine does not have yet. Start timestamps are not read either,
//! see [`crate::extended`].

use promql_model::histogram::{CounterResetHint, FloatHistogram, HistogramError};

use crate::histogram::Payload;
use crate::range::{extrapolation_factor, Fold, Func, Window};

/// The value of `fold` for one window. `samples` are those of `w`, whose own
/// values are not read, with the ordinals they are kept under. An error is one
/// upstream fails the query with.
pub(crate) fn evaluate(
    fold: Fold,
    w: &Window,
    samples: &[(u64, Payload)],
) -> Result<Option<Payload>, HistogramError> {
    debug_assert_eq!(w.ts.len(), samples.len());
    let Fold::Func(func) = fold else {
        return Ok(of_floats(fold, w, samples));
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
    fold.of(&floats).map(Payload::Float)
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
    let mut sum = h[0].copy();
    let mut compensation = None;
    for h in &h[1..] {
        compensation = Some(sum.kahan_add(h, compensation)?.0);
    }
    if let Some(c) = &compensation {
        sum.add(c)?;
    }
    Ok(Some(sum))
}

/// The sum over the count, until the sum overflows; from there on the mean is
/// updated a sample at a time. See [`crate::math::mean_of`].
fn mean(h: &[&FloatHistogram]) -> Result<Option<FloatHistogram>, HistogramError> {
    let mut sum = h[0].copy();
    let mut mean: Option<FloatHistogram> = None;
    let mut compensation: Option<FloatHistogram> = None;
    for (i, h) in h.iter().enumerate().skip(1) {
        let count = (i + 1) as f64;
        if mean.is_none() {
            let mut next = sum.copy();
            let (c, _) = next.kahan_add(h, compensation.as_ref().map(FloatHistogram::copy))?;
            if !next.has_overflow() {
                (sum, compensation) = (next, Some(c));
                continue;
            }
            sum.div(count - 1.0);
            if let Some(c) = &mut compensation {
                c.div(count - 1.0);
            }
        }
        let mean = mean.get_or_insert_with(|| std::mem::take(&mut sum));
        let q = (count - 1.0) / count;
        if let Some(c) = &mut compensation {
            c.mul(q);
        }
        let mut part = h.copy();
        part.div(count);
        mean.mul(q);
        compensation = Some(mean.kahan_add(&part, compensation.take())?.0);
    }
    let mut mean = match mean {
        Some(mean) => mean,
        None => {
            let count = h.len() as f64;
            sum.div(count);
            if let Some(c) = &mut compensation {
                c.div(count);
            }
            sum
        }
    };
    if let Some(c) = &compensation {
        mean.add(c)?;
    }
    Ok(Some(mean))
}
