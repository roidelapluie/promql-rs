//! Port of `model/histogram`: the float histogram PromQL computes on.

mod float_histogram;
mod generic;
mod gofmt;
mod kahansum;

#[cfg(test)]
mod tests;

pub use float_histogram::{
    AddOutcome, AllFloatBucketIterator, FloatBucketIterator, FloatHistogram,
    ReverseFloatBucketIterator,
};
pub use generic::*;

/// Known information about a counter reset. Mirrors upstream
/// `CounterResetHint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CounterResetHint {
    /// We cannot say if this histogram signals a counter reset or not.
    #[default]
    UnknownCounterReset,
    /// There was definitely a counter reset starting from this histogram.
    CounterReset,
    /// There was definitely no counter reset with this histogram.
    NotCounterReset,
    /// A gauge histogram, where counter resets do not happen.
    GaugeType,
}

/// A run of consecutive buckets. Mirrors upstream `Span`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Span {
    /// Gap to the previous span (always positive), or the starting index
    /// of the first span (which can be negative).
    pub offset: i32,
    /// Length of the span.
    pub length: u32,
}
