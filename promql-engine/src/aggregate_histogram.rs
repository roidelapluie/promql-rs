//! `sum` and `avg` over a selection that holds native histograms:
//! `promql_aggregate_histograms(samples, histograms, 'sum') … GROUP BY`.
//!
//! The histogram branches of `aggregation` in Prometheus's
//! `promql/engine.go` at ccdfcea8. [`crate::aggregate`] stays the operator of
//! selections without histograms. This one takes both columns, because a step
//! that a group reaches with a float and with a histogram has no answer, and
//! it answers with a struct of both columns.
//!
//! A group keeps its running states by timestamp. Partial states are lists of
//! [`State`]s, with their histograms in two columns of the canonical type.
//!
//! The order in which series and partial states are added is the source's and
//! the plan's, as for floats, where upstream adds in its storage's order.
//! Histograms feel it more than rounding: adding one with a wider zero bucket
//! moves buckets into it, and which ones depends on what was added before.
//! Single buckets and quantiles can then differ, the count does not.
//!
//! Upstream explains a missing answer with an annotation, which this engine
//! does not have yet.

use std::any::Any;
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, ListArray, StructArray,
    TimestampMillisecondArray, UInt8Array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Fields, Float64Type, TimeUnit, TimestampMillisecondType, UInt8Type,
};
use datafusion::common::{not_impl_err, plan_err, ScalarValue};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    col, lit, Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, Expr, GroupsAccumulator,
    Signature, Volatility,
};
use datafusion::physical_expr::expressions::Literal;
use promql_model::histogram::{FloatHistogram, HistogramError};

use crate::aggregate::Op;
use crate::error::SeriesError;
use crate::histogram::{
    heap_size, histograms_type, Entries, HistogramsBuilder, HistogramsReader, HISTOGRAMS,
};
use crate::math::{KahanSum, Mean};
use crate::series::{self, SAMPLES};

pub const NAME: &str = "promql_aggregate_histograms";

/// A running sum or mean of histograms. The mean is the sum over the count
/// until the sum overflows; from there on it is updated a histogram at a time.
/// [`Mean`] is the same for floats.
#[derive(Debug)]
pub(crate) struct Total {
    /// The sum, or the mean once `incremental`.
    value: FloatHistogram,
    compensation: Option<FloatHistogram>,
    count: f64,
    incremental: bool,
}

impl Total {
    pub(crate) fn new(h: FloatHistogram) -> Self {
        Self {
            value: h,
            compensation: None,
            count: 1.0,
            incremental: false,
        }
    }

    /// Add one histogram to a sum.
    pub(crate) fn add(&mut self, h: &FloatHistogram) -> Result<(), HistogramError> {
        self.count += 1.0;
        self.compensation = Some(self.value.kahan_add(h, self.compensation.take())?.0);
        Ok(())
    }

    /// Add one histogram to a mean.
    pub(crate) fn add_to_mean(&mut self, h: &FloatHistogram) -> Result<(), HistogramError> {
        let before = self.count;
        self.count += 1.0;
        if !self.incremental {
            if self.try_add(&[h])? {
                return Ok(());
            }
            self.incremental = true;
            self.value.div(before);
            if let Some(c) = &mut self.compensation {
                c.div(before);
            }
        }
        let q = before / self.count;
        self.value.mul(q);
        if let Some(c) = &mut self.compensation {
            c.mul(q);
        }
        let mut part = h.copy();
        part.div(self.count);
        self.compensation = Some(self.value.kahan_add(&part, self.compensation.take())?.0);
        Ok(())
    }

    /// Add `terms` unless the sum overflows.
    fn try_add(&mut self, terms: &[&FloatHistogram]) -> Result<bool, HistogramError> {
        let mut value = self.value.copy();
        let mut c = self.compensation.as_ref().map(FloatHistogram::copy);
        for h in terms {
            c = Some(value.kahan_add(h, c)?.0);
        }
        let fits = !value.has_overflow();
        if fits {
            (self.value, self.compensation) = (value, c);
        }
        Ok(fits)
    }

    /// Add the state of another partition. Upstream has no such step: it adds
    /// the series one by one, and so does this for a state of one.
    fn merge(&mut self, other: Total, averages: bool) -> Result<(), HistogramError> {
        if other.count == 1.0 {
            return match averages {
                true => self.add_to_mean(&other.value),
                false => self.add(&other.value),
            };
        }
        let count = self.count + other.count;
        if !averages {
            for h in [Some(&other.value), other.compensation.as_ref()]
                .into_iter()
                .flatten()
            {
                self.add(h)?;
            }
            self.count = count;
            return Ok(());
        }
        if !self.incremental && !other.incremental {
            let terms: Vec<_> = [Some(&other.value), other.compensation.as_ref()]
                .into_iter()
                .flatten()
                .collect();
            if self.try_add(&terms)? {
                self.count = count;
                return Ok(());
            }
        }
        let (a, b) = (self.count / count, other.count / count);
        let mut theirs = other.mean()?;
        theirs.mul(b);
        let empty = Total::new(FloatHistogram::default());
        let mut value = std::mem::replace(self, empty).mean()?;
        value.mul(a);
        let (c, _) = value.kahan_add(&theirs, None)?;
        *self = Total {
            value,
            compensation: Some(c),
            count,
            incremental: true,
        };
        Ok(())
    }

    pub(crate) fn sum(mut self) -> Result<FloatHistogram, HistogramError> {
        if let Some(c) = &self.compensation {
            self.value.add(c)?;
        }
        Ok(self.value)
    }

    pub(crate) fn mean(mut self) -> Result<FloatHistogram, HistogramError> {
        if !self.incremental {
            self.value.div(self.count);
            if let Some(c) = &mut self.compensation {
                c.div(self.count);
            }
        }
        self.sum()
    }

    fn heap_size(&self) -> usize {
        std::mem::size_of::<Self>()
            + heap_size(&self.value)
            + self.compensation.as_ref().map_or(0, heap_size)
    }
}

/// What a group knows of one step.
#[derive(Debug)]
enum State {
    /// Of a sum, only `value` and `c` mean something.
    Float(Mean),
    Histogram(Box<Total>),
    /// Floats met histograms, or exponential buckets met custom ones. Nothing
    /// that follows gives the step an answer.
    Dropped,
}

/// How a [`State`] is written to a partial state.
const FLOAT: u8 = 0;
const HISTOGRAM: u8 = 1;
const COMPENSATED: u8 = 2;
const DROPPED: u8 = 3;

impl State {
    fn float(v: f64) -> Self {
        let mut mean = Mean::default();
        mean.add(v);
        State::Float(mean)
    }

    fn merge(&mut self, other: State, averages: bool) -> Result<(), HistogramError> {
        match (&mut *self, other) {
            (State::Float(a), State::Float(b)) if averages => match b.count == 1.0 {
                true => a.add(b.value),
                false => a.merge(&b),
            },
            (State::Float(a), State::Float(b)) => {
                let mut sum = KahanSum::new(a.value, a.c);
                sum.merge(&KahanSum::new(b.value, b.c));
                (a.value, a.c) = (sum.sum, sum.c);
            }
            (State::Histogram(a), State::Histogram(b)) => match a.merge(*b, averages) {
                Err(e) if e.is(&HistogramError::IncompatibleSchema) => *self = State::Dropped,
                merged => merged?,
            },
            _ => *self = State::Dropped,
        }
        Ok(())
    }

    fn heap_size(&self) -> usize {
        match self {
            State::Histogram(total) => total.heap_size(),
            State::Float(_) | State::Dropped => 0,
        }
    }
}

fn invalid(e: HistogramError) -> DataFusionError {
    DataFusionError::External(Box::new(SeriesError::Invalid(e.to_string())))
}

fn external(e: SeriesError) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

/// The call over the canonical columns. It answers with a struct of them.
pub fn call(op: Op) -> Expr {
    udaf().call(vec![col(SAMPLES), col(HISTOGRAMS), lit(op.as_str())])
}

pub fn udaf() -> AggregateUDF {
    AggregateUDF::new_from_impl(AggregateHistograms::default())
}

fn output_fields() -> Fields {
    Fields::from(vec![
        Field::new(SAMPLES, series::samples_type(), false),
        Field::new(HISTOGRAMS, histograms_type(), false),
    ])
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct AggregateHistograms {
    signature: Signature,
}

impl Default for AggregateHistograms {
    fn default() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for AggregateHistograms {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, given: &[DataType]) -> Result<Vec<DataType>> {
        let types = vec![series::samples_type(), histograms_type(), DataType::Utf8];
        if given.len() != types.len() || given[..2] != types[..2] {
            return plan_err!("{NAME}: expected {types:?}, got {given:?}");
        }
        Ok(types)
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Struct(output_fields()))
    }

    /// Every group yields two lists, possibly empty; never NULL.
    fn is_nullable(&self) -> bool {
        false
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        // The planner always groups, by block if by nothing else.
        not_impl_err!("{NAME} without a GROUP BY")
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let field = |name: &str, data_type| {
            Arc::new(Field::new(
                format_state_name(args.name, name),
                data_type,
                false,
            ))
        };
        Ok(vec![
            field("steps", DataType::List(step_item())),
            field("values", histograms_type()),
            field("compensations", histograms_type()),
        ])
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let op = args
            .exprs
            .get(2)
            .and_then(|e| (e.as_ref() as &dyn Any).downcast_ref::<Literal>())
            .and_then(|l| match l.value() {
                ScalarValue::Utf8(Some(op)) => Op::parse(op),
                _ => None,
            });
        let averages = match op {
            Some(Op::Sum) => false,
            Some(Op::Avg) => true,
            _ => return plan_err!("{NAME}: the operator must be 'sum' or 'avg'"),
        };
        Ok(Box::new(Groups::new(averages)))
    }
}

fn step_fields() -> Fields {
    Fields::from(vec![
        Field::new(
            series::TIMESTAMP,
            DataType::Timestamp(TimeUnit::Millisecond, None),
            false,
        ),
        Field::new("kind", DataType::UInt8, false),
        Field::new("value", DataType::Float64, false),
        Field::new("c", DataType::Float64, false),
        Field::new("count", DataType::Float64, false),
        Field::new("incremental", DataType::Boolean, false),
    ])
}

fn step_item() -> FieldRef {
    Arc::new(Field::new_list_field(
        DataType::Struct(step_fields()),
        false,
    ))
}

/// A histograms column that fails where Arrow could not address it.
#[derive(Default)]
struct Column {
    builder: HistogramsBuilder,
    entries: Entries,
}

impl Column {
    fn push(&mut self, t: i64, h: &FloatHistogram) -> Result<()> {
        self.entries.add(h);
        if !self.entries.addressable() {
            return Err(DataFusionError::ResourcesExhausted(format!(
                "{NAME}: the histograms exceed what an Arrow list can address"
            )));
        }
        self.builder.push(t, h);
        Ok(())
    }

    fn finish_row(&mut self) {
        self.builder.finish_row();
    }

    fn finish(self) -> ArrayRef {
        Arc::new(self.builder.finish())
    }
}

/// The offset past `len` entries, which Arrow counts in an `i32`.
fn offset(len: usize) -> Result<i32> {
    i32::try_from(len).map_err(|_| {
        DataFusionError::ResourcesExhausted(format!(
            "{NAME}: {len} samples exceed what an Arrow list can address"
        ))
    })
}

fn list(item: FieldRef, offsets: Vec<i32>, entries: StructArray) -> ArrayRef {
    Arc::new(ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(entries),
        None,
    ))
}

type Steps = BTreeMap<i64, State>;

/// What a step costs in a [`Steps`], whose nodes are at least half full.
const STEP_BYTES: usize = 2 * std::mem::size_of::<(i64, State)>();

fn steps_size(steps: &Steps) -> usize {
    let histograms: usize = steps.values().map(State::heap_size).sum();
    steps.len() * STEP_BYTES + histograms
}

struct Groups {
    averages: bool,
    groups: Vec<Steps>,
    /// Held by `groups`, see [`steps_size`].
    bytes: usize,
}

impl Groups {
    fn new(averages: bool) -> Self {
        Self {
            averages,
            groups: Vec::new(),
            bytes: 0,
        }
    }

    fn fold(&mut self, group: usize, t: i64, state: State) -> Result<()> {
        match self.groups[group].entry(t) {
            Entry::Vacant(entry) => {
                self.bytes += STEP_BYTES + state.heap_size();
                entry.insert(state);
            }
            Entry::Occupied(mut entry) => {
                let held = entry.get_mut();
                self.bytes -= held.heap_size();
                let merged = held.merge(state, self.averages);
                self.bytes += held.heap_size();
                merged.map_err(invalid)?;
            }
        }
        Ok(())
    }

    fn emit(&mut self, emit_to: EmitTo) -> Vec<Steps> {
        let taken = emit_to.take_needed(&mut self.groups);
        self.bytes -= taken.iter().map(steps_size).sum::<usize>();
        taken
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
        self.groups.resize_with(total_num_groups, Steps::new);
        let samples = values[0].as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        let offsets = samples.value_offsets();
        let histograms = HistogramsReader::try_new(&values[1]).map_err(external)?;
        for (row, &group) in group_indices.iter().enumerate() {
            if filter.is_some_and(|f| f.is_null(row) || !f.value(row)) {
                continue;
            }
            for i in offsets[row] as usize..offsets[row + 1] as usize {
                self.fold(group, ts[i], State::float(vs[i]))?;
            }
            for i in histograms.row(row) {
                let h = histograms.get(i).map_err(external)?;
                let state = State::Histogram(Box::new(Total::new(h)));
                self.fold(group, histograms.timestamps()[i], state)?;
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let groups = self.emit(emit_to);
        let mut offsets = Vec::with_capacity(groups.len() + 1);
        offsets.push(0);
        let (mut ts, mut vs, mut histograms) = (Vec::new(), Vec::new(), Column::default());
        for steps in groups {
            for (t, state) in steps {
                match state {
                    State::Float(mean) => {
                        ts.push(t);
                        vs.push(match self.averages {
                            true => mean.result(),
                            false => mean.value + mean.c,
                        });
                    }
                    State::Histogram(total) => {
                        let mut h = match self.averages {
                            true => total.mean(),
                            false => total.sum(),
                        }
                        .map_err(invalid)?;
                        h.compact(0);
                        histograms.push(t, &h)?;
                    }
                    State::Dropped => {}
                }
            }
            offsets.push(offset(ts.len())?);
            histograms.finish_row();
        }
        let samples = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts)),
                Arc::new(Float64Array::from(vs)),
            ],
            None,
        );
        Ok(Arc::new(StructArray::new(
            output_fields(),
            vec![
                list(series::sample_item(), offsets, samples),
                histograms.finish(),
            ],
            None,
        )))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let groups = self.emit(emit_to);
        let mut offsets = Vec::with_capacity(groups.len() + 1);
        offsets.push(0);
        let (mut ts, mut kinds, mut floats) = (Vec::new(), Vec::new(), Vec::<Mean>::new());
        let (mut values, mut compensations) = (Column::default(), Column::default());
        for steps in groups {
            for (t, state) in steps {
                ts.push(t);
                let (kind, mean) = match state {
                    State::Float(mean) => (FLOAT, mean),
                    State::Dropped => (DROPPED, Mean::default()),
                    State::Histogram(total) => {
                        values.push(t, &total.value)?;
                        let kind = match &total.compensation {
                            Some(c) => {
                                compensations.push(t, c)?;
                                COMPENSATED
                            }
                            None => HISTOGRAM,
                        };
                        let mean = Mean {
                            count: total.count,
                            incremental: total.incremental,
                            ..Mean::default()
                        };
                        (kind, mean)
                    }
                };
                kinds.push(kind);
                floats.push(mean);
            }
            offsets.push(offset(ts.len())?);
            values.finish_row();
            compensations.finish_row();
        }
        let column = |of: fn(&Mean) -> f64| -> ArrayRef {
            Arc::new(Float64Array::from_iter_values(floats.iter().map(of)))
        };
        let incremental: Vec<bool> = floats.iter().map(|m| m.incremental).collect();
        let entries = StructArray::new(
            step_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts)),
                Arc::new(UInt8Array::from(kinds)),
                column(|m| m.value),
                column(|m| m.c),
                column(|m| m.count),
                Arc::new(BooleanArray::from(incremental)),
            ],
            None,
        );
        Ok(vec![
            list(step_item(), offsets, entries),
            values.finish(),
            compensations.finish(),
        ])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.groups.resize_with(total_num_groups, Steps::new);
        let lists = values[0].as_list::<i32>();
        let entries = lists.values().as_struct();
        let ts = entries.column(0).as_primitive::<TimestampMillisecondType>();
        let kinds = entries.column(1).as_primitive::<UInt8Type>().values();
        let floats = |i: usize| entries.column(i).as_primitive::<Float64Type>().values();
        let (sums, cs, counts) = (floats(2), floats(3), floats(4));
        let incremental = entries.column(5).as_boolean();
        let offsets = lists.value_offsets();
        let totals = HistogramsReader::try_new(&values[1]).map_err(external)?;
        let compensations = HistogramsReader::try_new(&values[2]).map_err(external)?;
        for (row, &group) in group_indices.iter().enumerate() {
            let (mut total, mut compensation) = (totals.row(row), compensations.row(row));
            let next = |of: &HistogramsReader, at: &mut std::ops::Range<usize>| {
                let i = at.next().ok_or_else(|| {
                    DataFusionError::Internal(format!("{NAME}: a partial state lacks a histogram"))
                })?;
                of.get(i).map_err(external)
            };
            for i in offsets[row] as usize..offsets[row + 1] as usize {
                let state = match kinds[i] {
                    FLOAT => State::Float(Mean {
                        value: sums[i],
                        c: cs[i],
                        count: counts[i],
                        incremental: incremental.value(i),
                    }),
                    kind @ (HISTOGRAM | COMPENSATED) => State::Histogram(Box::new(Total {
                        value: next(&totals, &mut total)?,
                        compensation: match kind {
                            COMPENSATED => Some(next(&compensations, &mut compensation)?),
                            _ => None,
                        },
                        count: counts[i],
                        incremental: incremental.value(i),
                    })),
                    DROPPED => State::Dropped,
                    kind => {
                        return Err(DataFusionError::Internal(format!(
                            "{NAME}: a partial state of kind {kind}"
                        )))
                    }
                };
                self.fold(group, ts.value(i), state)?;
            }
        }
        Ok(())
    }

    /// Every row a group of its own.
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let rows = values[0].len();
        let each: Vec<usize> = (0..rows).collect();
        let mut groups = Groups::new(self.averages);
        groups.update_batch(values, &each, filter, rows)?;
        groups.state(EmitTo::All)
    }

    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.groups.capacity() * std::mem::size_of::<Steps>()
            + self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::histogram::histograms_at;

    fn histogram(v: f64) -> FloatHistogram {
        FloatHistogram {
            schema: 0,
            count: v,
            sum: v,
            positive_spans: vec![promql_model::histogram::Span {
                offset: 0,
                length: 1,
            }],
            positive_buckets: vec![v],
            ..Default::default()
        }
    }

    /// One row per histogram, each at timestamp 0, with no floats.
    fn rows(values: &[f64]) -> Vec<ArrayRef> {
        let mut histograms = HistogramsBuilder::default();
        for v in values {
            histograms.push(0, &histogram(*v));
            histograms.finish_row();
        }
        let samples = StructArray::from(datafusion::arrow::array::ArrayData::new_empty(
            &DataType::Struct(series::sample_fields()),
        ));
        vec![
            list(series::sample_item(), vec![0; values.len() + 1], samples),
            Arc::new(histograms.finish()),
        ]
    }

    fn update(groups: &mut Groups, values: &[f64]) {
        let zeros = vec![0; values.len()];
        groups.update_batch(&rows(values), &zeros, None, 1).unwrap();
    }

    fn answer(groups: &mut Groups) -> FloatHistogram {
        let out = groups.evaluate(EmitTo::All).unwrap();
        let mut all = histograms_at(out.as_struct().column(1), 0).unwrap();
        assert_eq!(all.len(), 1);
        all.pop().unwrap().1
    }

    fn averages(parts: &[&[f64]]) -> FloatHistogram {
        let mut whole = Groups::new(true);
        for part in parts {
            let mut groups = Groups::new(true);
            update(&mut groups, part);
            let state = groups.state(EmitTo::All).unwrap();
            whole.merge_batch(&state, &[0], 1).unwrap();
        }
        answer(&mut whole)
    }

    /// The compensation has to survive a partial state.
    #[test]
    fn a_sum_in_parts_keeps_what_rounding_took() {
        for parts in [
            vec![&[1e100, 1.0, -1e100][..]],
            vec![&[1e100, 1.0][..], &[-1e100][..]],
            vec![&[1e100][..], &[1.0, -1e100][..]],
            vec![&[2.0, 1e100][..], &[-1.0, -1e100][..]],
        ] {
            let mut whole = Groups::new(false);
            for part in &parts {
                let mut groups = Groups::new(false);
                update(&mut groups, part);
                let state = groups.state(EmitTo::All).unwrap();
                whole.merge_batch(&state, &[0], 1).unwrap();
            }
            let h = answer(&mut whole);
            assert_eq!((h.count, h.sum), (1.0, 1.0), "{parts:?}");
            assert_eq!(h.positive_buckets, [1.0], "{parts:?}");
        }
    }

    /// Every part is a mean of its own once the sum would overflow, whether
    /// that happens before the parts meet or as they do.
    #[test]
    fn a_mean_does_not_overflow_with_its_sum() {
        let max = f64::MAX;
        for parts in [
            vec![&[max, max, max][..]],
            vec![&[max][..], &[max][..], &[max][..]],
            vec![&[max, max][..], &[max, max][..]],
            vec![
                &[max / 2.0, max / 2.0][..],
                &[max / 2.0, max / 2.0, max][..],
            ],
        ] {
            let n: usize = parts.iter().map(|p| p.len()).sum();
            let want: f64 = parts
                .iter()
                .flat_map(|p| p.iter())
                .map(|v| v / n as f64)
                .sum();
            let h = averages(&parts);
            // Its own rounding must not take the reference past the largest.
            let want = want.min(max);
            for got in [h.count, h.sum, h.positive_buckets[0]] {
                assert!(
                    (got / want - 1.0).abs() < 1e-14,
                    "{parts:?}: {got}, not {want}"
                );
            }
        }
        assert_eq!(averages(&[&[1.0, 2.0], &[6.0]]).sum, 3.0);
    }

    /// A step without an answer stays without one across a partial state.
    #[test]
    fn a_dropped_step_stays_dropped() {
        let mut part = Groups::new(false);
        update(&mut part, &[1.0]);
        part.fold(0, 0, State::float(1.0)).unwrap();
        let state = part.state(EmitTo::All).unwrap();
        let mut whole = Groups::new(false);
        whole.merge_batch(&state, &[0], 1).unwrap();
        update(&mut whole, &[1.0]);
        let out = whole.evaluate(EmitTo::All).unwrap();
        assert!(histograms_at(out.as_struct().column(1), 0)
            .unwrap()
            .is_empty());
        assert_eq!(
            out.as_struct().column(0).as_list::<i32>().value_length(0),
            0
        );
    }

    /// The memory pool is told what the states hold, and that they are gone.
    #[test]
    fn the_size_follows_the_states() {
        let mut groups = Groups::new(true);
        update(&mut groups, &[1.0]);
        let one = groups.bytes;
        assert!(one > STEP_BYTES + std::mem::size_of::<Total>());
        update(&mut groups, &[2.0]);
        // The compensation has the layout of the sum.
        assert!(groups.bytes > one);
        assert_eq!(groups.bytes, steps_size(&groups.groups[0]));
        groups.fold(0, 0, State::Dropped).unwrap();
        assert_eq!(groups.bytes, STEP_BYTES);
        groups.evaluate(EmitTo::All).unwrap();
        assert_eq!(groups.bytes, 0);
    }
}
