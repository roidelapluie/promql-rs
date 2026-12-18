//! Ports of upstream `float_histogram_test.go` and `generic_test.go`.
//!
//! The tables live in `cases.rs`, generated from the Go test values; the
//! test bodies here port the Go loop bodies. Upstream compares with
//! testify's `require.Equal` (`reflect.DeepEqual`), which tells a nil slice
//! from an empty one; `PartialEq` here cannot.

use std::sync::Arc;

use super::Span;

#[allow(unused_imports, clippy::all)]
mod cases;
mod float_histogram;
mod generic;

fn sp(offset: i32, length: u32) -> Span {
    Span { offset, length }
}

fn cv(values: &[f64]) -> Arc<[f64]> {
    Arc::from(values)
}
