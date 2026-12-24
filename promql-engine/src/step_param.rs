//! The parameter of an aggregation at every step: `k` of `topk`, `q` of
//! `quantile`. Upstream's `fParams` (`promql/value.go` at ccdfcea8).
//!
//! A function that takes one carries it as part of itself, not as a literal
//! argument. DataFusion turns a literal argument into an array with one entry
//! per input row, so a list of one value per step would be copied for every
//! series of every batch.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::error::Result;

use crate::aggregate::Grid;
use crate::error::EngineError;
use crate::params::Params;

#[derive(Debug, Clone)]
pub(crate) struct StepParam {
    start_ms: i64,
    end_ms: i64,
    step_ms: i64,
    /// One value a step, or a single one that all steps share.
    values: Arc<[f64]>,
}

impl StepParam {
    /// `value` at every step of the grid of `params`.
    pub(crate) fn fold(
        params: &Params,
        value: impl Fn(i64) -> Result<f64, EngineError>,
    ) -> Result<Self, EngineError> {
        let mut values = params.steps().map(value).collect::<Result<Vec<_>, _>>()?;
        if values.windows(2).all(|w| w[0].to_bits() == w[1].to_bits()) {
            values.truncate(1);
        }
        Ok(Self {
            start_ms: params.start_ms,
            end_ms: params.end_ms,
            step_ms: params.step_ms,
            values: values.into(),
        })
    }

    /// `value` at the steps 0 to `last`, one a millisecond.
    #[cfg(test)]
    pub(crate) fn constant(last: i64, value: f64) -> Self {
        Self {
            start_ms: 0,
            end_ms: last,
            step_ms: 1,
            values: [value].into(),
        }
    }

    pub(crate) fn grid(&self, name: &'static str) -> Result<Grid> {
        Grid::new(name, self.start_ms, self.end_ms, self.step_ms)
    }

    pub(crate) fn at(&self, step: usize) -> f64 {
        match *self.values {
            [value] => value,
            _ => self.values[step],
        }
    }

    pub(crate) fn has_nan(&self) -> bool {
        self.values.iter().any(|v| v.is_nan())
    }

    pub(crate) fn max(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub(crate) fn min(&self) -> f64 {
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// Start, end and step of the grid, for a plan's text.
    pub(crate) fn bounds(&self) -> (i64, i64, i64) {
        (self.start_ms, self.end_ms, self.step_ms)
    }

    /// NaN is equal to itself here: two functions are one if they have the
    /// same bits.
    fn key(&self) -> (i64, i64, i64, impl Iterator<Item = u64> + '_) {
        (
            self.start_ms,
            self.end_ms,
            self.step_ms,
            self.values.iter().map(|v| v.to_bits()),
        )
    }
}

impl PartialEq for StepParam {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (self.key(), other.key());
        (a.0, a.1, a.2) == (b.0, b.1, b.2) && a.3.eq(b.3)
    }
}

impl Eq for StepParam {}

impl Hash for StepParam {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (start, end, step, values) = self.key();
        (start, end, step).hash(state);
        values.for_each(|v| v.hash(state));
    }
}

/// The value, or the first few where it moves with the step.
impl fmt::Display for StepParam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOWN: usize = 4;
        if let [value] = *self.values {
            return write!(f, "{value}");
        }
        let shown: Vec<_> = self.values.iter().take(SHOWN).map(f64::to_string).collect();
        let more = match self.values.len() > SHOWN {
            true => ", …",
            false => "",
        };
        write!(f, "[{}{more}]", shown.join(", "))
    }
}
