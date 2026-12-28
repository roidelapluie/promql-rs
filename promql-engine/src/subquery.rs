//! The parts of a subquery, `expr[range:step]`, that are not a plan of
//! `expr`: the grid it runs on, and its answer as the raw rows
//! [`crate::series_eval`] reads.
//!
//! Upstream's `subqueryTimeRange` and `evalSubquery` (`promql/engine.go` at
//! ccdfcea8). [`crate::plan`] puts them together.

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, ListArray, StructArray};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, UInt8Type};
use datafusion::common::{internal_err, ScalarValue};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::{
    col, lit, ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, TypeSignature, Volatility,
};

use crate::histogram::{histograms_type, without_resets, HISTOGRAMS};
use crate::params::{step_count, Params};
use crate::series::{clip_lists, samples_type};

/// `subqueryEvaluationTimes`: the first and last time a subquery every
/// `step_ms` runs for, given the windows `outer` reads of it. The start is a
/// multiple of the step, after the start of the first window; the end is the
/// end of the last window, and need not be a step. An end before the start is
/// no step at all.
///
/// Every term of `outer`, and the step, are within the planner's time bound,
/// a quarter of an `i64`.
pub fn evaluation_times(outer: &Params, step_ms: i64) -> (i64, i64) {
    let (first, last) = match outer.at_ms {
        Some(at) => (at, at),
        None => {
            // The last step the query has, which its end may lie past.
            let steps = step_count(outer.start_ms, outer.end_ms, outer.step_ms) as i64;
            (outer.start_ms, outer.start_ms + (steps - 1) * outer.step_ms)
        }
    };
    let after = first - outer.offset_ms - outer.window_ms;
    // Upstream divides toward zero and then steps past `after`. Below zero the
    // division alone does; the result is the same.
    let start = (after.div_euclid(step_ms) + 1) * step_ms;
    (start, last - outer.offset_ms)
}

/// `promql_forget_resets(histograms)`: `CounterReset` and `NotCounterReset`
/// become `UnknownCounterReset`. A subquery can skip the sample with the
/// reset, or return it many times.
pub fn forget_resets() -> Expr {
    forget_resets_udf().call(vec![col(HISTOGRAMS)])
}

pub fn forget_resets_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(ForgetResets {
        signature: Signature::exact(vec![histograms_type()], Volatility::Immutable),
    })
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ForgetResets {
    signature: Signature,
}

impl ScalarUDFImpl for ForgetResets {
    fn name(&self) -> &str {
        "promql_forget_resets"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(histograms_type())
    }

    fn return_field_from_args(&self, _: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), histograms_type(), false)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let list = args.args[0].to_array(args.number_rows)?;
        Ok(ColumnarValue::Array(forget(list.as_list())?))
    }
}

fn forget(list: &ListArray) -> Result<ArrayRef> {
    let offsets = list.value_offsets();
    let (first, last) = (offsets[0], offsets[offsets.len() - 1]);
    // Only what this batch refers to: a batch can be a slice of a large one.
    let samples = list.values().slice(first as usize, (last - first) as usize);
    let samples = samples.as_struct();
    let histograms = samples.column(1).as_struct();
    let hints = histograms.column(0).as_primitive::<UInt8Type>();

    let mut parts = histograms.columns().to_vec();
    parts[0] = Arc::new(hints.unary::<_, UInt8Type>(without_resets));
    let histograms = StructArray::try_new(histograms.fields().clone(), parts, None)?;
    let samples = StructArray::try_new(
        samples.fields().clone(),
        vec![Arc::clone(samples.column(0)), Arc::new(histograms)],
        None,
    )?;
    let DataType::List(item) = list.data_type() else {
        unreachable!("the signature holds the type")
    };
    let offsets: Vec<i32> = offsets.iter().map(|offset| offset - first).collect();
    Ok(Arc::new(ListArray::try_new(
        Arc::clone(item),
        OffsetBuffer::new(offsets.into()),
        Arc::new(samples),
        list.nulls().cloned(),
    )?))
}

/// `promql_between(column, start, end)`: the lists of `column`, the samples or
/// the histograms, without what is before `start` or after `end`, in
/// milliseconds.
pub fn between(column: &str, start_ms: i64, end_ms: i64) -> Expr {
    let args = vec![col(column), lit(start_ms), lit(end_ms)];
    between_udf().call(args).alias(column)
}

pub fn between_udf() -> ScalarUDF {
    let of = |lists| TypeSignature::Exact(vec![lists, DataType::Int64, DataType::Int64]);
    ScalarUDF::new_from_impl(Between {
        signature: Signature::one_of(
            vec![of(samples_type()), of(histograms_type())],
            Volatility::Immutable,
        ),
    })
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Between {
    signature: Signature,
}

impl ScalarUDFImpl for Between {
    fn name(&self) -> &str {
        "promql_between"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        Ok(args[0].clone())
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        // With the metadata the source gave it.
        let lists = args.arg_fields[0].as_ref().clone();
        Ok(Arc::new(lists.with_name(self.name())))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [ColumnarValue::Array(lists), ColumnarValue::Scalar(ScalarValue::Int64(Some(start))), ColumnarValue::Scalar(ScalarValue::Int64(Some(end)))] =
            args.args.as_slice()
        else {
            return internal_err!("{} takes a column and two times", self.name());
        };
        let kept = clip_lists(lists.as_list(), *start, *end)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        Ok(ColumnarValue::Array(match kept {
            Some(kept) => Arc::new(kept),
            None => Arc::clone(lists),
        }))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::UInt32Array;
    use promql_model::histogram::{CounterResetHint, FloatHistogram};

    use super::*;
    use crate::histogram::{HistogramsBuilder, HistogramsReader};
    use crate::params::Reach;

    /// `subqueryEvaluationTimes` as upstream writes it: Go's `/` truncates.
    fn upstream(p: &Params, step: i64) -> (i64, i64) {
        let (start, offset, end) = match p.at_ms {
            // Upstream moves the offset so that the parent's start stands for
            // the pinned time.
            Some(at) => (p.start_ms, p.offset_ms + p.start_ms - at, p.start_ms),
            None => {
                let steps = (p.end_ms - p.start_ms) / p.step_ms;
                (p.start_ms, p.offset_ms, p.start_ms + steps * p.step_ms)
            }
        };
        let after = start - offset - p.window_ms;
        let mut first = step * (after / step);
        if first <= after {
            first += step;
        }
        (first, end - offset)
    }

    #[test]
    fn the_grid_is_upstreams() {
        for start_ms in -7..7 {
            for (length, step_ms) in [(0, 1), (9, 4), (12, 4)] {
                for (window_ms, offset_ms) in [(1, 0), (5, 3), (12, -4), (3, 20)] {
                    for at_ms in [None, Some(-3), Some(8)] {
                        let p = Params {
                            start_ms,
                            end_ms: start_ms + length,
                            step_ms,
                            window_ms,
                            offset_ms,
                            at_ms,
                            reach: Reach::NONE,
                        };
                        for step in [1, 3, 5, 40] {
                            assert_eq!(evaluation_times(&p, step), upstream(&p, step), "{p:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_clipped_column_keeps_its_metadata() {
        use datafusion::arrow::datatypes::Schema;
        use datafusion::common::DFSchema;
        use datafusion::logical_expr::ExprSchemable;
        for (name, lists) in [
            ("samples", samples_type()),
            ("histograms", histograms_type()),
        ] {
            let units =
                std::collections::HashMap::from([("units".to_owned(), "requests".to_owned())]);
            let field = Field::new(name, lists, false).with_metadata(units);
            let schema = Schema::new(vec![field.clone()]);
            let schema = DFSchema::try_from(schema).unwrap();
            let (_, clipped) = between(name, 0, 1).to_field(&schema).unwrap();
            assert_eq!(*clipped, field);
        }
    }

    #[test]
    fn only_what_a_hint_says_of_resets_is_forgotten() {
        use CounterResetHint::*;
        let hints = [CounterReset, NotCounterReset, GaugeType, CounterReset];
        let mut builder = HistogramsBuilder::default();
        for (t, hint) in hints.into_iter().enumerate() {
            let h = FloatHistogram {
                counter_reset_hint: hint,
                count: t as f64,
                ..FloatHistogram::default()
            };
            builder.push(t as i64, &h);
            builder.finish_row();
        }
        // A slice, as an aggregation hands its output out.
        let list = builder.finish().slice(1, 3);
        let out = forget(&list).unwrap();
        let reader = HistogramsReader::try_new(&out).unwrap();
        let read: Vec<_> = (0..3)
            .map(|row| {
                let i = reader.row(row).start;
                let h = reader.get(i).unwrap();
                (reader.timestamps()[i], h.count, h.counter_reset_hint)
            })
            .collect();
        assert_eq!(
            read,
            [
                (1, 1.0, UnknownCounterReset),
                (2, 2.0, GaugeType),
                (3, 3.0, UnknownCounterReset)
            ]
        );
        assert_eq!(out.as_list::<i32>().values().len(), 3);
        let none = datafusion::arrow::compute::take(&list, &UInt32Array::from(vec![0; 0]), None);
        assert_eq!(forget(none.unwrap().as_list()).unwrap().len(), 0);
    }
}
