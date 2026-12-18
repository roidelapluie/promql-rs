//! Go `fmt` float verbs that the histogram package's user-visible strings
//! use. Rust's `Display` for `f64` never switches to exponent notation and
//! spells infinity `inf`, so `String`, `TestExpression` and the error
//! messages would all differ from upstream without these.

/// Formats `v` like Go's `%g` and `%v` verbs for a float64: the shortest
/// representation that round-trips, in exponent notation when the decimal
/// exponent is below -4 or at least 6 (`strconv.FormatFloat(v, 'g', -1, 64)`
/// with fmt's `+Inf`).
pub(crate) fn fmt_g(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "+Inf" } else { "-Inf" }.to_string();
    }
    // `{:e}` yields the same shortest round-trip digits as strconv, e.g.
    // "1.234e3", "-5e-7", "0e0".
    let e = format!("{v:e}");
    let (neg, rest) = match e.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, e.as_str()),
    };
    let (mantissa, exp) = rest.split_once('e').expect("`{:e}` always has an exponent");
    let exp: i32 = exp.parse().expect("`{:e}` exponent is an integer");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let nd = digits.len() as i32;
    let mut out = String::with_capacity(24);
    if neg {
        out.push('-');
    }
    // strconv uses precision 6 to choose %e for the shortest format.
    if !(-4..6).contains(&exp) {
        out.push_str(&digits[..1]);
        if nd > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let a = exp.unsigned_abs();
        if a < 10 {
            out.push('0');
        }
        out.push_str(&a.to_string());
        return out;
    }
    let dp = exp + 1; // Position of the decimal point within `digits`.
    if dp <= 0 {
        out.push_str("0.");
        for _ in 0..-dp {
            out.push('0');
        }
        out.push_str(&digits);
    } else if dp >= nd {
        out.push_str(&digits);
        for _ in 0..dp - nd {
            out.push('0');
        }
    } else {
        out.push_str(&digits[..dp as usize]);
        out.push('.');
        out.push_str(&digits[dp as usize..]);
    }
    out
}

/// Formats `v` like Go's `%f` verb (six decimals, `+Inf`/`-Inf`/`NaN`).
pub(crate) fn fmt_f(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "+Inf" } else { "-Inf" }.to_string();
    }
    format!("{v:.6}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_g_matches_go() {
        // Expected strings from Go's fmt.Sprintf("%g", v).
        let cases: &[(f64, &str)] = &[
            (0.0, "0"),
            (-0.0, "-0"),
            (1.0, "1"),
            (3493.3, "3493.3"),
            (2349209.324, "2.349209324e+06"),
            (100000.0, "100000"),
            (1e6, "1e+06"),
            (123456.0, "123456"),
            (1234567.0, "1.234567e+06"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e-128, "1e-128"),
            (0.001, "0.001"),
            (-0.25, "-0.25"),
            (f64::MAX, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
            (1e100, "1e+100"),
            (f64::INFINITY, "+Inf"),
            (f64::NEG_INFINITY, "-Inf"),
            (f64::NAN, "NaN"),
            (0.1 + 0.2, "0.30000000000000004"),
        ];
        for (v, want) in cases {
            assert_eq!(fmt_g(*v), *want, "{v:e}");
        }
    }

    #[test]
    fn fmt_f_matches_go() {
        assert_eq!(fmt_f(1.0), "1.000000");
        assert_eq!(fmt_f(-2.5), "-2.500000");
        assert_eq!(fmt_f(f64::INFINITY), "+Inf");
        assert_eq!(fmt_f(f64::NEG_INFINITY), "-Inf");
    }
}
