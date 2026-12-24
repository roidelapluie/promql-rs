//! `limit_ratio`: `promql_limit_ratio(labels, samples)`, a sample list with
//! only the steps at which the ratio takes the series.
//!
//! The `LIMIT_RATIO` arms of upstream's `aggregationK` (`promql/engine.go` at
//! ccdfcea8). Upstream sorts the series into groups first, but whether one is
//! taken depends on its labels and the ratio alone. So this is a filter on each
//! row. It keeps no state, and `by` and `without` change nothing.

use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, BooleanArray, ListArray, StructArray};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::filter;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, TimestampMillisecondType};
use datafusion::common::{internal_err, plan_err};
use datafusion::error::Result;
use datafusion::logical_expr::{
    col, ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use twox_hash::XxHash64;

use crate::drop_name::DROP_NAME;
use crate::error::EngineError;
use crate::histogram::histograms_type;
use crate::series::{self, LABELS};
use crate::step_param::StepParam;

const NAME: &str = "promql_limit_ratio";

/// The check of upstream's `rangeEvalAgg`. A ratio beyond 1 or -1 is only
/// warned about.
pub(crate) fn check_ratio(ratio: &StepParam) -> Result<(), EngineError> {
    match ratio.has_nan() {
        true => Err(EngineError::Query("Ratio value is NaN".into())),
        false => Ok(()),
    }
}

/// `samples` is a list column of either kind.
pub(crate) fn call(ratio: StepParam, samples: Expr) -> Expr {
    ScalarUDF::new_from_impl(LimitRatio {
        ratio,
        signature: Signature::any(2, Volatility::Immutable),
    })
    .call(vec![col(LABELS), samples])
}

/// The ratio is in the function and not among its arguments, see
/// [`crate::step_param`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct LimitRatio {
    pub(crate) ratio: StepParam,
    signature: Signature,
}

/// Upstream's `HashRatioSampler.SampleOffset`: `Labels.Hash` as a fraction of
/// the largest hash.
///
/// The hash is the one of `labels_stringlabels.go`, which a build without tags
/// uses: xxhash64 of the names and values, each after its length. The other two
/// implementations hash other bytes and take other series.
fn sample_offset(labels: &StructArray, row: usize, bytes: &mut Vec<u8>) -> f64 {
    bytes.clear();
    let mut push = |s: &str| {
        // `encodeSize`: a byte, or 255 and three bytes.
        match u8::try_from(s.len()) {
            Ok(len) if len < u8::MAX => bytes.push(len),
            _ => {
                bytes.push(u8::MAX);
                bytes.extend_from_slice(&(s.len() as u32).to_le_bytes()[..3]);
            }
        }
        bytes.extend_from_slice(s.as_bytes());
    };
    for (field, column) in labels.fields().iter().zip(labels.columns()) {
        let value = column.as_string_view().value(row);
        if !value.is_empty() && field.name() != DROP_NAME {
            push(field.name());
            push(value);
        }
    }
    XxHash64::oneshot(0, bytes) as f64 / u64::MAX as f64
}

/// Upstream's `AddRatioSampleWithOffset`: `r` and `r - 1` split the series in
/// two.
fn takes(ratio: f64, offset: f64) -> bool {
    let ratio = ratio.clamp(-1.0, 1.0);
    (ratio >= 0.0 && offset < ratio) || (ratio < 0.0 && offset >= 1.0 + ratio)
}

impl LimitRatio {
    fn select(&self, labels: &StructArray, lists: &ListArray) -> Result<ListArray> {
        let DataType::List(item) = lists.data_type() else {
            return internal_err!("{NAME}: {} is no list", lists.data_type());
        };
        let grid = self.ratio.grid(NAME)?;
        let ts = lists.values().as_struct().column(0);
        let ts = ts.as_primitive::<TimestampMillisecondType>().values();
        let mut kept = vec![false; ts.len()];
        let mut ends = Vec::with_capacity(lists.len() + 1);
        let mut end = 0;
        ends.push(end);
        let mut bytes = Vec::new();
        for (row, range) in lists.value_offsets().windows(2).enumerate() {
            let (from, to) = (range[0] as usize, range[1] as usize);
            if from < to {
                let offset = sample_offset(labels, row, &mut bytes);
                grid.runs(&ts[from..to], |step, at, len| {
                    for i in 0..len {
                        let taken = takes(self.ratio.at(step + i), offset);
                        kept[from + at + i] = taken;
                        end += i32::from(taken);
                    }
                })?;
            }
            ends.push(end);
        }
        Ok(ListArray::new(
            Arc::clone(item),
            OffsetBuffer::new(ends.into()),
            filter(lists.values(), &BooleanArray::from(kept))?,
            None,
        ))
    }
}

impl ScalarUDFImpl for LimitRatio {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        internal_err!("{NAME}: return_field_from_args should be called instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [labels, samples] = args.arg_fields else {
            return plan_err!("{NAME}: expected two arguments");
        };
        let samples = samples.data_type();
        if !matches!(labels.data_type(), DataType::Struct(_))
            || (samples != &series::samples_type() && samples != &histograms_type())
        {
            return plan_err!("{NAME}: expected labels and samples, got {samples}");
        }
        Ok(Arc::new(Field::new(NAME, samples.clone(), false)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let labels = args.args[0].to_array(args.number_rows)?;
        let lists = args.args[1].to_array(args.number_rows)?;
        let selected = self.select(labels.as_struct(), lists.as_list())?;
        Ok(ColumnarValue::Array(Arc::new(selected)))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{ArrayRef, StringViewArray};

    use super::*;

    fn offset(labels: &[(&str, &str)]) -> f64 {
        let names: Vec<String> = labels.iter().map(|(name, _)| name.to_string()).collect();
        let DataType::Struct(fields) = series::labels_type(&names) else {
            unreachable!("labels are a struct")
        };
        let columns = labels
            .iter()
            .map(|(_, value)| Arc::new(StringViewArray::from(vec![*value])) as ArrayRef)
            .collect();
        let labels = StructArray::try_new_with_length(fields, columns, None, 1).unwrap();
        sample_offset(&labels, 0, &mut Vec::new())
    }

    /// Against `HashRatioSampler` at the pinned commit, with values on both
    /// sides of the length that takes four bytes.
    #[test]
    fn the_offset_is_that_of_a_stock_build() {
        let pod = |value: &str| offset(&[("__name__", "x"), ("pod", value)]);
        assert_eq!(offset(&[]), 0.9346749315317059);
        assert_eq!(pod("a"), 0.3135151112310474);
        assert_eq!(pod(&"a".repeat(254)), 0.02498448739113493);
        assert_eq!(pod(&"a".repeat(255)), 0.38508049612509754);
        assert_eq!(pod(&"a".repeat(70_000)), 0.7899240939619911);
        // Neither an absent label nor the mark on the name is in the set.
        assert_eq!(
            offset(&[
                ("__name__", "x"),
                (DROP_NAME, "1"),
                ("job", ""),
                ("pod", "a")
            ]),
            pod("a")
        );
    }

    #[test]
    fn a_ratio_and_its_complement_take_every_offset_once() {
        for ratio in [0.0, 0.2, 0.5, 1.0] {
            for offset in [0.0, 0.1, 0.2, 0.5, 0.7, 0.999] {
                assert_ne!(
                    takes(ratio, offset),
                    takes(ratio - 1.0, offset),
                    "{ratio} at {offset}"
                );
            }
        }
        assert!(takes(7.0, 0.999) && takes(-7.0, 0.0));
        assert!(!takes(0.0, 0.0) && !takes(-0.0, 0.999));
    }
}
