//! The `quantile` aggregation: `promql_aggregate_quantile(samples) … GROUP BY`.
//!
//! The `QUANTILE` arms of upstream's `aggregation` (`promql/engine.go` at
//! ccdfcea8). The answer needs every value of a step at once, so a group keeps
//! all samples of its series until it is answered, 16 bytes each. This is the
//! one aggregation of floats whose memory grows with the series and not with
//! the groups, here as in Prometheus. All of it is in
//! [`GroupsAccumulator::size`]. A sketch would be smaller and wrong.
//!
//! A partial state is the samples themselves. [`math::quantile`] sorts them, so
//! the order in which they arrive does not matter.

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, AsArray, BooleanArray, Float64Array, ListArray, StructArray,
    TimestampMillisecondArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion::common::{not_impl_err, plan_err};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    col, Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, Expr, GroupsAccumulator, Signature,
    Volatility,
};

use crate::aggregate::Grid;
use crate::math;
use crate::series::{self, SAMPLES};
use crate::step_param::StepParam;

pub const NAME: &str = "promql_aggregate_quantile";

pub(crate) fn call(q: StepParam) -> Expr {
    AggregateUDF::new_from_impl(AggregateQuantile {
        q,
        signature: Signature::any(1, Volatility::Immutable),
    })
    .call(vec![col(SAMPLES)])
}

/// `q` is in the function and not among its arguments, see
/// [`crate::step_param`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct AggregateQuantile {
    pub(crate) q: StepParam,
    signature: Signature,
}

impl AggregateUDFImpl for AggregateQuantile {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, given: &[DataType]) -> Result<DataType> {
        if given != [series::samples_type()] {
            return plan_err!("{NAME}: expected samples, got {given:?}");
        }
        Ok(series::samples_type())
    }

    /// Every group yields a list, possibly empty; never NULL.
    fn is_nullable(&self) -> bool {
        false
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        // The planner always groups, by block if by nothing else.
        not_impl_err!("{NAME} without a GROUP BY")
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![Arc::new(Field::new(
            format_state_name(args.name, "values"),
            series::samples_type(),
            false,
        ))])
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn GroupsAccumulator>> {
        Ok(Box::new(Groups::new(self.q.clone())?))
    }
}

/// The samples of a group, by step, in the order they came.
type Values = Vec<(u32, f64)>;

fn bytes(values: &Values) -> usize {
    values.capacity() * std::mem::size_of::<(u32, f64)>()
}

#[derive(Debug)]
struct Groups {
    q: StepParam,
    grid: Grid,
    groups: Vec<Values>,
    /// Of the lists in `groups`.
    bytes: usize,
    /// The most values one of `groups` has.
    largest: usize,
}

/// What [`Groups::answer`] takes beside a group for each of its values, at most:
/// the value and an offset.
const SCRATCH: usize = 2 * std::mem::size_of::<f64>();

/// Lists of samples in the making.
struct Lists {
    ts: Vec<i64>,
    vs: Vec<f64>,
    offsets: Vec<i32>,
}

impl Lists {
    fn new() -> Self {
        Self {
            ts: Vec::new(),
            vs: Vec::new(),
            offsets: vec![0],
        }
    }

    fn push(&mut self, t: i64, v: f64) {
        self.ts.push(t);
        self.vs.push(v);
    }

    fn finish_row(&mut self) -> Result<()> {
        let end = i32::try_from(self.ts.len()).map_err(|_| {
            DataFusionError::ResourcesExhausted(format!(
                "{NAME}: the samples exceed what an Arrow list can address"
            ))
        })?;
        self.offsets.push(end);
        Ok(())
    }

    fn finish(self) -> ArrayRef {
        let samples = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(self.ts)),
                Arc::new(Float64Array::from(self.vs)),
            ],
            None,
        );
        Arc::new(ListArray::new(
            series::sample_item(),
            OffsetBuffer::new(self.offsets.into()),
            Arc::new(samples),
            None,
        ))
    }
}

impl Groups {
    fn new(q: StepParam) -> Result<Self> {
        Ok(Self {
            grid: q.grid(NAME)?,
            q,
            groups: Vec::new(),
            bytes: 0,
            largest: 0,
        })
    }

    fn emit(&mut self, emit_to: EmitTo) -> Vec<Values> {
        let groups = emit_to.take_needed(&mut self.groups);
        self.bytes -= groups.iter().map(bytes).sum::<usize>();
        self.largest = self.groups.iter().map(Vec::len).max().unwrap_or(0);
        groups
    }

    /// Add rows of samples. Those of a partial state repeat their timestamps
    /// and are in no order.
    fn add(&mut self, lists: &ListArray, group_indices: &[usize], partial: bool) -> Result<()> {
        let (ts, vs) = series::sample_slices(lists.values().as_struct());
        for (range, &group) in lists.value_offsets().windows(2).zip(group_indices) {
            let range = range[0] as usize..range[1] as usize;
            let (ts, vs) = (&ts[range.clone()], &vs[range]);
            let values = &mut self.groups[group];
            let before = bytes(values);
            values.reserve(ts.len());
            if partial {
                for (t, v) in ts.iter().zip(vs) {
                    values.push((self.grid.index(*t)? as u32, *v));
                }
            } else {
                self.grid.runs(ts, |step, at, len| {
                    let steps = step as u32..;
                    values.extend(steps.zip(vs[at..at + len].iter().copied()));
                })?;
            }
            self.bytes += bytes(values) - before;
            self.largest = self.largest.max(values.len());
        }
        Ok(())
    }

    /// Bring the values of each step together and answer.
    fn answer(&self, mut values: Values, out: &mut Lists) {
        let steps = values.iter().map(|(step, _)| *step as usize);
        let Some((first, last)) = steps.clone().min().zip(steps.clone().max()) else {
            return;
        };
        if last - first >= values.len() {
            // Few values far apart: nothing here may follow the span.
            values.sort_unstable_by_key(|(step, _)| *step);
            let mut together = Vec::new();
            for step in values.chunk_by(|a, b| a.0 == b.0) {
                together.clear();
                together.extend(step.iter().map(|(_, v)| *v));
                self.answer_step(step[0].0 as usize, &mut together, out);
            }
            return;
        }
        // Where each step ends, once its values are in place.
        let mut at = vec![0; last - first + 2];
        for step in steps {
            at[step - first + 1] += 1;
        }
        for i in 1..at.len() {
            at[i] += at[i - 1];
        }
        let mut sorted = vec![0.0; values.len()];
        for (step, v) in values {
            let to = &mut at[step as usize - first];
            sorted[*to] = v;
            *to += 1;
        }
        let mut from = 0;
        for (step, &to) in (first..=last).zip(&at) {
            if from < to {
                self.answer_step(step, &mut sorted[from..to], out);
            }
            from = to;
        }
    }

    fn answer_step(&self, step: usize, values: &mut [f64], out: &mut Lists) {
        let q = math::quantile(self.q.at(step), values);
        out.push(self.grid.timestamp(step), q);
    }
}

impl GroupsAccumulator for Groups {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        if filter.is_some() {
            return not_impl_err!("{NAME} with a FILTER");
        }
        self.groups.resize_with(total_num_groups, Values::new);
        self.add(values[0].as_list(), group_indices, false)
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let mut out = Lists::new();
        for values in self.emit(emit_to) {
            self.answer(values, &mut out);
            out.finish_row()?;
        }
        Ok(out.finish())
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let mut out = Lists::new();
        for values in self.emit(emit_to) {
            for (step, v) in values {
                out.push(self.grid.timestamp(step as usize), v);
            }
            out.finish_row()?;
        }
        Ok(vec![out.finish()])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.groups.resize_with(total_num_groups, Values::new);
        self.add(values[0].as_list(), group_indices, true)
    }

    /// The samples of a row are its state.
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        match filter {
            Some(_) => not_impl_err!("{NAME} with a FILTER"),
            None => Ok(values.to_vec()),
        }
    }

    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.groups.capacity() * std::mem::size_of::<Values>()
            + self.bytes
            // Nothing can be reserved while a group is answered, so the room for
            // the largest is kept from the start.
            + self.largest * SCRATCH
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::series::SamplesBuilder;

    fn groups() -> Groups {
        Groups::new(StepParam::constant(9, 0.5)).unwrap()
    }

    /// Rows of a first step and the values from there on.
    fn rows(rows: &[(i64, &[f64])]) -> ArrayRef {
        let mut samples = SamplesBuilder::default();
        for (first, values) in rows {
            (*first..)
                .zip(*values)
                .for_each(|(t, v)| samples.push(t, *v));
            samples.finish_row();
        }
        Arc::new(samples.take_first(rows.len()))
    }

    fn samples(answer: &ArrayRef, group: usize) -> Vec<(i64, f64)> {
        let row = answer.as_list::<i32>().value(group);
        let (ts, vs) = series::sample_slices(row.as_struct());
        ts.iter().copied().zip(vs.iter().copied()).collect()
    }

    /// Steps with no sample stay out, and a partial state is as good as the
    /// rows it stands for.
    #[test]
    fn partial_states_merge_to_the_answer_over_all_rows() {
        let input: [(i64, &[f64]); 4] = [
            (6, &[1.0, 2.0]),
            (2, &[9.0, 1.0]),
            (2, &[4.0]),
            (2, &[5.0, 3.0]),
        ];
        for cut in 0..=input.len() {
            let (left, right) = input.split_at(cut);
            let mut partial = groups();
            let n = right.len();
            partial
                .update_batch(&[rows(right)], &vec![0; n], None, 1)
                .unwrap();
            let state = partial.state(EmitTo::All).unwrap();
            let mut merged = groups();
            merged.merge_batch(&state, &[0], 1).unwrap();
            let state = merged.convert_to_state(&[rows(left)], None).unwrap();
            merged.merge_batch(&state, &vec![0; cut], 1).unwrap();
            let answer = merged.evaluate(EmitTo::All).unwrap();
            let expected = [(2, 5.0), (3, 2.0), (6, 1.0), (7, 2.0)];
            assert_eq!(samples(&answer, 0), expected, "cut at {cut}");
        }
    }

    #[test]
    fn the_values_of_a_group_are_counted_until_it_is_answered() {
        let mut groups = groups();
        let batch = [rows(&[(0, &[1.0; 10]), (0, &[2.0; 10])])];
        groups.update_batch(&batch, &[0, 1], None, 2).unwrap();
        let both = groups.bytes;
        assert!(both >= 2 * 10 * 16, "{both}");
        groups.evaluate(EmitTo::First(1)).unwrap();
        assert_eq!(groups.bytes, both / 2);
        assert_eq!(
            samples(&groups.evaluate(EmitTo::All).unwrap(), 0)[0],
            (0, 2.0)
        );
        assert_eq!((groups.bytes, groups.largest), (0, 0));
    }

    /// Nothing is reserved while a group is answered, so it is before.
    #[test]
    fn the_room_to_answer_the_largest_group_is_counted_ahead() {
        let mut groups = groups();
        let empty = groups.size();
        let batch = [rows(&[(0, &[1.0; 10]), (0, &[2.0; 10]), (0, &[2.0; 5])])];
        groups.update_batch(&batch, &[0, 0, 1], None, 2).unwrap();
        let lists = groups.groups.capacity() * std::mem::size_of::<Values>();
        assert_eq!(groups.size() - empty - lists - groups.bytes, 20 * SCRATCH);

        // The largest leaves, and its room with it.
        groups.evaluate(EmitTo::First(1)).unwrap();
        let lists = groups.groups.capacity() * std::mem::size_of::<Values>();
        assert_eq!(groups.size() - empty - lists - groups.bytes, 5 * SCRATCH);
    }
}
