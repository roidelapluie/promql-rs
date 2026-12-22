//! `load_with_nhcb`: the native histograms with custom buckets a block's
//! classic histograms convert to.
//!
//! Port of `appendCustomHistogram` in `promql/promqltest/test.go` and of
//! `TempHistogram` in `util/convertnhcb/convertnhcb.go`.

use std::collections::BTreeMap;
use std::sync::Arc;

use promql_model::histogram::{FloatHistogram, Span, CUSTOM_BUCKETS_SCHEMA};
use promql_parser::ast::{LabelMatcher, SequenceValue};
use promql_parser::SeriesDescription;

const METRIC_NAME: &str = "__name__";
const BUCKET_LABEL: &str = "le";

/// Upstream's `GetHistogramMetricBaseName`.
enum Suffix {
    Bucket,
    Sum,
    Count,
}

fn base_name(name: &str) -> Option<(Suffix, &str)> {
    let cut = |suffix| name.strip_suffix(suffix);
    None.or(cut("_bucket").map(|base| (Suffix::Bucket, base)))
        .or_else(|| cut("_sum").map(|base| (Suffix::Sum, base)))
        .or_else(|| cut("_count").map(|base| (Suffix::Count, base)))
}

/// Upstream's `TempHistogram`: a classic histogram's samples at one time.
#[derive(Default)]
struct Classic {
    /// `(le, cumulative count)`, by ascending `le`.
    buckets: Vec<(f64, f64)>,
    count: Option<f64>,
    sum: f64,
}

impl Classic {
    fn set_bucket_count(&mut self, le: f64, count: f64) -> Result<(), String> {
        if count < 0.0 {
            return Err(format!("bucket count of le={le} is negative: {count}"));
        }
        let at = self.buckets.partition_point(|(b, _)| *b < le);
        if self.buckets.get(at).is_some_and(|(b, _)| *b == le) {
            return Ok(());
        }
        let below = at.checked_sub(1).map(|i| self.buckets[i].1);
        let above = self.buckets.get(at).map(|(_, c)| *c);
        if below.is_some_and(|c| count < c) || above.is_some_and(|c| count > c) {
            return Err(format!("count is not cumulative at le={le}: {count}"));
        }
        self.buckets.insert(at, (le, count));
        Ok(())
    }

    fn convert(mut self) -> Result<FloatHistogram, String> {
        let count = match (self.count, self.buckets.last()) {
            (Some(count), _) => count,
            (None, Some((_, count))) => *count,
            (None, None) => {
                return Err("count must be provided when no buckets are present".into());
            }
        };
        if count < 0.0 {
            return Err(format!("count must be non-negative: {count}"));
        }
        if self
            .buckets
            .last()
            .is_none_or(|(le, _)| *le != f64::INFINITY)
        {
            self.buckets.push((f64::INFINITY, count));
        }
        let last = self.buckets[self.buckets.len() - 1].1;
        if count != last {
            return Err(format!("count mismatch: {count} != le=+Inf count={last}"));
        }

        let mut below = 0.0;
        let positive_buckets: Vec<f64> = self
            .buckets
            .iter()
            .map(|(_, count)| count - std::mem::replace(&mut below, *count))
            .collect();
        // Upstream builds an integer histogram when every count is whole.
        // Once converted to floats it differs only in how it was compacted.
        let whole = self.buckets.iter().all(|(_, c)| *c == c.round());
        let mut h = FloatHistogram {
            schema: CUSTOM_BUCKETS_SCHEMA,
            count,
            sum: self.sum,
            positive_spans: vec![Span {
                offset: 0,
                length: self.buckets.len() as u32,
            }],
            positive_buckets,
            custom_values: self
                .buckets
                .iter()
                .map(|(le, _)| *le)
                .filter(|le| *le != f64::INFINITY)
                .collect(),
            ..FloatHistogram::default()
        };
        h.compact(if whole { 2 } else { 0 });
        h.validate().map_err(|e| e.to_string())?;
        Ok(h)
    }
}

/// The series `load_with_nhcb` stores besides `series`, one per classic
/// histogram, on the block's own sample interval.
pub fn derive(series: &[&SeriesDescription]) -> Result<Vec<SeriesDescription>, String> {
    type Labels<'a> = BTreeMap<&'a str, &'a str>;
    let mut histograms: BTreeMap<Labels<'_>, BTreeMap<usize, Classic>> = BTreeMap::new();
    for sd in series {
        let mut labels: Labels<'_> = sd
            .labels
            .iter()
            .map(|l| (l.name.as_str(), l.value.as_str()))
            .collect();
        let Some((suffix, base)) = labels.get(METRIC_NAME).and_then(|name| base_name(name)) else {
            continue;
        };
        labels.insert(METRIC_NAME, base);
        let le = labels.remove(BUCKET_LABEL);
        let le = match suffix {
            Suffix::Bucket => {
                let le = le.ok_or("a _bucket series without an `le` label")?;
                match promql_parser::go_parse_float(le) {
                    Some(le) if !le.is_nan() => Some(le),
                    _ => continue,
                }
            }
            Suffix::Sum | Suffix::Count => None,
        };
        let by_time = histograms.entry(labels).or_default();
        for (i, v) in sd.values.iter().enumerate() {
            if v.omitted || v.histogram.is_some() {
                continue;
            }
            let classic = by_time.entry(i).or_default();
            match (&suffix, le) {
                (Suffix::Bucket, Some(le)) => classic.set_bucket_count(le, v.value)?,
                (Suffix::Sum, _) => classic.sum = v.value,
                _ => classic.count = Some(v.value),
            }
        }
    }

    histograms
        .into_iter()
        .filter(|(_, by_time)| !by_time.is_empty())
        .map(|(labels, by_time)| {
            let mut values = Vec::new();
            for (i, classic) in by_time {
                values.resize(i, SequenceValue::omitted());
                let histogram = Arc::new(classic.convert()?);
                values.push(SequenceValue::histogram(histogram, false));
            }
            let labels = labels
                .into_iter()
                .map(|(name, value)| LabelMatcher {
                    name: name.to_owned(),
                    op: promql_parser::ast::MatchOp::Equal,
                    value: value.to_owned(),
                    pos_range: Default::default(),
                })
                .collect();
            Ok(SeriesDescription { labels, values })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn derived(lines: &[&str]) -> Result<Vec<SeriesDescription>, String> {
        let series: Vec<_> = lines
            .iter()
            .map(|l| promql_parser::parse_series_desc(l).expect("series line parses"))
            .collect();
        derive(&series.iter().collect::<Vec<_>>())
    }

    #[test]
    fn a_classic_histogram_becomes_one_with_custom_buckets() {
        // Buckets out of order, a sample missing at the second time, and
        // series that are not part of a histogram.
        let got = derived(&[
            r#"h_bucket{le="+Inf", job="x"} 4 _ 9"#,
            r#"h_bucket{le="1", job="x"} 1 _ 2"#,
            r#"h_bucket{le="5", job="x"} 3 _ 2"#,
            r#"h_sum{job="x"} 10 _ 20"#,
            r#"h_count{job="x"} 4 _ 9"#,
            r#"other 1 2 3"#,
        ])
        .unwrap();
        let want = promql_parser::parse_series_desc(
            r#"h{job="x"} {{schema:-53 count:4 sum:10 custom_values:[1 5] buckets:[1 2 1]}} _ {{schema:-53 count:9 sum:20 custom_values:[1 5] buckets:[2 0 7]}}"#,
        )
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].values, want.values);
        let labels = |sd: &SeriesDescription| -> BTreeMap<String, String> {
            sd.labels
                .iter()
                .map(|l| (l.name.clone(), l.value.clone()))
                .collect()
        };
        assert_eq!(labels(&got[0]), labels(&want));
    }

    #[test]
    fn the_count_defaults_to_the_highest_bucket() {
        let got = derived(&[r#"h_bucket{le="1"} 2"#, r#"h_bucket{le="2"} 3"#]).unwrap();
        let h = got[0].values[0].histogram.as_ref().unwrap();
        assert_eq!((h.count, &h.positive_buckets[..]), (3.0, &[2.0, 1.0][..]));
    }

    #[test]
    fn an_inconsistent_histogram_is_an_error() {
        for lines in [
            &[r#"h_bucket{le="1"} 5"#, r#"h_bucket{le="2"} 3"#][..],
            &[r#"h_bucket{le="+Inf"} 5"#, "h_count 6"],
            &["h_sum 6"],
            &[r#"h_bucket{le="1"} -1"#],
        ] {
            assert!(derived(lines).is_err(), "{lines:?}");
        }
    }
}
