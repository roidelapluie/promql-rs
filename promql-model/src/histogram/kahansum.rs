//! Port of upstream `util/kahansum`.

/// Port of upstream `kahansum.Inc`: Kahan summation with the Neumaier
/// improvement.
///
/// Upstream casts every operand to float64 so that Go cannot fuse the
/// additions into FMA instructions across the call boundary. Rust never
/// contracts float operations, so plain arithmetic already rounds the same.
#[inline]
pub(crate) fn inc(inc: f64, sum: f64, c: f64) -> (f64, f64) {
    let t = sum + inc;
    let c = if t.is_infinite() {
        0.0
    } else if sum.abs() >= inc.abs() {
        c + ((sum - t) + inc)
    } else {
        c + ((inc - t) + sum)
    };
    (t, c)
}

/// Port of upstream `kahansum.Dec`.
#[inline]
pub(crate) fn dec(dec: f64, sum: f64, c: f64) -> (f64, f64) {
    inc(-dec, sum, c)
}
