//! The series that a call gave one label set, as one series:
//! `promql_merge_series(samples, histograms) … GROUP BY labels`.
//!
//! Upstream's `mergeSeriesWithSameLabelset` (`promql/engine.go` at ccdfcea8),
//! which `label_replace` and `label_join` run on what they answer. It fails if
//! two of the series have a sample at one timestamp, whatever the kinds.
//!
//! Only a selection that holds histograms needs it where upstream has it. The
//! operators above it drop the samples of one kind, and with them the trace of
//! a collision. Without histograms, [`crate::labelset`] finds the collision in
//! the result.
//!
//! A group keeps the rows it was given. A partial state is the answer for the
//! rows so far, since merging is associative.
//!
//! An answer is a copy of the rows, made while they are still held. The operator
//! reserves no memory for it, so [`Groups::size`] asks for it with the rows. It
//! hands a batch over first and asks after, so one batch can be over the limit.

use std::sync::Arc;

use datafusion::arrow::array::{
    new_empty_array, Array, ArrayRef, AsArray, BooleanArray, Float64Array, ListArray, StructArray,
    TimestampMillisecondArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::interleave;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields, TimestampMillisecondType};
use datafusion::common::{not_impl_err, plan_err};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    col, Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, Expr, GroupsAccumulator, Signature,
    Volatility,
};

use crate::histogram::{histograms_type, Entries, HistogramsReader, HISTOGRAMS};
use crate::labelset::SAME_LABELSET;
use crate::series::{self, SAMPLES};

pub const NAME: &str = "promql_merge_series";

/// The call over the canonical columns. It answers with a struct of them.
pub fn call() -> Expr {
    udaf().call(vec![col(SAMPLES), col(HISTOGRAMS)])
}

pub fn udaf() -> AggregateUDF {
    AggregateUDF::new_from_impl(MergeSeries::default())
}

fn output_fields() -> Fields {
    Fields::from(vec![
        Field::new(SAMPLES, series::samples_type(), false),
        Field::new(HISTOGRAMS, histograms_type(), false),
    ])
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct MergeSeries {
    signature: Signature,
}

impl Default for MergeSeries {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for MergeSeries {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, given: &[DataType]) -> Result<DataType> {
        let types = [series::samples_type(), histograms_type()];
        if given != types {
            return plan_err!("{NAME}: expected {types:?}, got {given:?}");
        }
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
        Ok(output_fields()
            .iter()
            .map(|field| {
                let name = format_state_name(args.name, field.name());
                Arc::new(field.as_ref().clone().with_name(name))
            })
            .collect())
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn GroupsAccumulator>> {
        Ok(Box::new(Groups::default()))
    }
}

/// Input rows, in the batch they came in or copied out of it.
struct Batch {
    /// The two columns.
    columns: [ArrayRef; 2],
    bytes: usize,
    /// What it takes to copy them.
    copy_bytes: usize,
    /// Rows a group still refers to.
    live: usize,
}

/// The batch and the row in it.
type Row = (u32, u32);

#[derive(Default)]
struct Group {
    rows: Vec<Row>,
    /// Of both kinds.
    samples: usize,
}

#[derive(Default)]
struct Groups {
    groups: Vec<Group>,
    /// `None` once no group refers to it.
    batches: Vec<Option<Batch>>,
    /// The empty places in `batches`.
    free: Vec<u32>,
    /// Of the batches.
    bytes: usize,
    /// Of the lists in `groups`.
    row_bytes: usize,
    copy_bytes: usize,
    /// The most samples a group ever had.
    largest: usize,
}

fn too_large() -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!(
        "{NAME}: the samples exceed what an Arrow list can address"
    ))
}

fn timestamps(list: &ListArray) -> &[i64] {
    list.values()
        .as_struct()
        .column(0)
        .as_primitive::<TimestampMillisecondType>()
        .values()
}

impl Groups {
    /// Give up the rows of groups that are gone.
    fn release(&mut self, groups: &[Group]) {
        for Group { rows, .. } in groups {
            self.row_bytes -= rows.capacity() * std::mem::size_of::<Row>();
            for (slot, _) in rows {
                let held = &mut self.batches[*slot as usize];
                let batch = held.as_mut().expect("a group refers to it");
                batch.live -= 1;
                if batch.live == 0 {
                    self.bytes -= batch.bytes;
                    self.copy_bytes -= batch.copy_bytes;
                    *held = None;
                    self.free.push(*slot);
                }
            }
        }
        if self.groups.is_empty() {
            self.batches.clear();
            self.free.clear();
            self.largest = 0;
        }
    }

    fn lists(&self, column: usize) -> Vec<Option<&ListArray>> {
        self.batches
            .iter()
            .map(|batch| Some(batch.as_ref()?.columns[column].as_list()))
            .collect()
    }

    fn answer(&self, groups: &[Group]) -> Result<[ArrayRef; 2]> {
        let mut entries = Entries::default();
        for batch in self.batches.iter().flatten() {
            entries = entries.plus(histogram_reader(&batch.columns[1])?.entries());
        }
        let columns = [self.lists(0), self.lists(1)];
        // Before anything is allocated for them. `interleave` panics on what a
        // list cannot address.
        let floats = samples_in(&columns[0], groups);
        if !entries.addressable() || i32::try_from(floats).is_err() {
            return Err(too_large());
        }
        reject_shared_timestamps(&columns, groups)?;
        let [samples, histograms] = columns;
        Ok([
            merge_floats(&samples, groups, floats)?,
            merge_histograms(&histograms, groups)?,
        ])
    }
}

fn histogram_reader(column: &ArrayRef) -> Result<HistogramsReader<'_>> {
    HistogramsReader::try_new(column).map_err(|e| DataFusionError::External(Box::new(e)))
}

/// What the lists of a column refer to, which for a slice is not all there is.
fn referred(list: &ListArray) -> std::ops::Range<usize> {
    let offsets = list.value_offsets();
    offsets[0] as usize..offsets[offsets.len() - 1] as usize
}

/// Bytes the rows of the two columns take in buffers of the right size, and
/// what [`interleave`] takes besides to copy the histograms.
fn compact_bytes(columns: &[ArrayRef; 2]) -> Result<(usize, usize)> {
    let [floats, histograms] = columns;
    let entries = histogram_reader(histograms)?.entries_in(referred(histograms.as_list()));
    let samples = referred(floats.as_list()).len();
    let offsets = 2 * (floats.len() + 1) * std::mem::size_of::<i32>();
    let bytes = samples * std::mem::size_of::<(i64, f64)>() + entries.bytes() + offsets;
    Ok((bytes, entries.index_bytes()))
}

/// Whether to hold on to the columns as they are: not where they are a slice of
/// more, or their buffers have much room left.
fn is_compact(columns: &[ArrayRef; 2], compact: usize) -> bool {
    // Of the headers of the arrays, which small batches are mostly made of.
    const HEADERS: usize = 8 << 10;
    let bytes: usize = columns.iter().map(|c| c.get_array_memory_size()).sum();
    bytes <= compact + compact / 4 + HEADERS
}

/// Fail if two rows of a group have a sample at one timestamp.
fn reject_shared_timestamps(
    columns: &[Vec<Option<&ListArray>>; 2],
    groups: &[Group],
) -> Result<()> {
    let mut seen = Vec::new();
    for Group { rows, samples } in groups.iter().filter(|group| group.rows.len() > 1) {
        seen.clear();
        seen.reserve_exact(*samples);
        for &(batch, row) in rows {
            for lists in columns {
                let list = lists[batch as usize].expect("a group refers to it");
                seen.extend_from_slice(&timestamps(list)[range(list, row)]);
            }
        }
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err(DataFusionError::Execution(SAME_LABELSET.into()));
        }
    }
    Ok(())
}

fn range(list: &ListArray, row: u32) -> std::ops::Range<usize> {
    let offsets = list.value_offsets();
    offsets[row as usize] as usize..offsets[row as usize + 1] as usize
}

/// The samples of `groups`, for a buffer of the right size: one that grows holds
/// more than was asked for.
fn samples_in(lists: &[Option<&ListArray>], groups: &[Group]) -> usize {
    let rows = groups.iter().flat_map(|group| &group.rows);
    rows.map(|&(batch, row)| range(lists[batch as usize].expect("a group refers to it"), row).len())
        .sum()
}

/// A list per group of the samples in its rows, by timestamp.
fn merge_floats(
    batches: &[Option<&ListArray>],
    groups: &[Group],
    samples: usize,
) -> Result<ArrayRef> {
    let mut ts = Vec::with_capacity(samples);
    let mut vs = Vec::with_capacity(samples);
    let mut offsets = Vec::with_capacity(groups.len() + 1);
    offsets.push(0);
    let mut unordered: Vec<(i64, f64)> = Vec::new();
    for Group { rows, samples } in groups {
        unordered.clear();
        for &(batch, row) in rows {
            let list = batches[batch as usize].expect("a group refers to it");
            let (row_ts, row_vs) = series::sample_slices(list.values().as_struct());
            let range = range(list, row);
            let (row_ts, row_vs) = (&row_ts[range.clone()], &row_vs[range]);
            if rows.len() == 1 {
                ts.extend_from_slice(row_ts);
                vs.extend_from_slice(row_vs);
            } else {
                unordered.reserve_exact(*samples - unordered.len());
                unordered.extend(row_ts.iter().copied().zip(row_vs.iter().copied()));
            }
        }
        unordered.sort_unstable_by_key(|(t, _)| *t);
        ts.extend(unordered.iter().map(|(t, _)| *t));
        vs.extend(unordered.iter().map(|(_, v)| *v));
        offsets.push(i32::try_from(ts.len()).map_err(|_| too_large())?);
    }
    let DataType::List(item) = series::samples_type() else {
        unreachable!("the samples are a list")
    };
    let DataType::Struct(fields) = item.data_type() else {
        unreachable!("of structs")
    };
    let values = StructArray::try_new(
        fields.clone(),
        vec![
            Arc::new(TimestampMillisecondArray::from(ts)),
            Arc::new(Float64Array::from(vs)),
        ],
        None,
    )?;
    let offsets = OffsetBuffer::new(offsets.into());
    Ok(Arc::new(ListArray::try_new(
        item,
        offsets,
        Arc::new(values),
        None,
    )?))
}

/// As [`merge_floats`]. [`Entries::index_bytes`] is what this takes besides the
/// answer.
fn merge_histograms(batches: &[Option<&ListArray>], groups: &[Group]) -> Result<ArrayRef> {
    let mut at = vec![0; batches.len()];
    let mut values: Vec<&dyn Array> = Vec::new();
    for (at, list) in at.iter_mut().zip(batches) {
        if let Some(list) = list {
            *at = values.len();
            values.push(list.values());
        }
    }
    let mut offsets = Vec::with_capacity(groups.len() + 1);
    offsets.push(0);
    let mut indices: Vec<(usize, usize)> = Vec::with_capacity(samples_in(batches, groups));
    for Group { rows, .. } in groups {
        let from = indices.len();
        for &(batch, row) in rows {
            let list = batches[batch as usize].expect("a group refers to it");
            indices.extend(range(list, row).map(|i| (batch as usize, i)));
        }
        if rows.len() > 1 {
            indices[from..].sort_unstable_by_key(|&(batch, i)| {
                timestamps(batches[batch].expect("a group refers to it"))[i]
            });
        }
        for index in &mut indices[from..] {
            index.0 = at[index.0];
        }
        offsets.push(i32::try_from(indices.len()).map_err(|_| too_large())?);
    }
    let DataType::List(item) = histograms_type() else {
        unreachable!("the histograms are a list")
    };
    let values = match indices.is_empty() {
        true => new_empty_array(item.data_type()),
        false => interleave(&values, &indices)?,
    };
    Ok(Arc::new(ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        values,
        None,
    )))
}

impl GroupsAccumulator for Groups {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        self.groups.resize_with(total_num_groups, Group::default);
        let lists = [0, 1].map(|column| values[column].as_list::<i32>());
        let batch = match self.free.last() {
            Some(slot) => *slot,
            None => u32::try_from(self.batches.len()).map_err(|_| too_large())?,
        };
        let given = [0, 1].map(|column| Arc::clone(&values[column]));
        let (compact, index) = compact_bytes(&given)?;
        let whole = is_compact(&given, compact);
        let mut kept = Vec::with_capacity(group_indices.len());
        for (row, &group) in group_indices.iter().enumerate() {
            let filtered = filter.is_some_and(|f| f.is_null(row) || !f.value(row));
            let samples = lists.map(|list| list.value_length(row) as usize);
            let samples: usize = samples.iter().sum();
            if filtered || samples == 0 {
                continue;
            }
            let to = &mut self.groups[group];
            let before = to.rows.capacity();
            let at = if whole { row } else { kept.len() };
            to.rows.push((batch, at as u32));
            self.row_bytes += (to.rows.capacity() - before) * std::mem::size_of::<Row>();
            to.samples += samples;
            // A row on its own is copied without being ordered.
            if to.rows.len() > 1 {
                self.largest = self.largest.max(to.samples);
            }
            kept.push((0, row));
        }
        if kept.is_empty() {
            return Ok(());
        }
        let live = kept.len();
        let columns = match whole {
            true => given,
            // Not `take`, which lets the buffers of nested lists grow.
            false => [
                interleave(&[&given[0]], &kept)?,
                interleave(&[&given[1]], &kept)?,
            ],
        };
        let bytes = columns.iter().map(|c| c.get_array_memory_size()).sum();
        let copy_bytes = compact + index;
        self.bytes += bytes;
        self.copy_bytes += copy_bytes;
        let new = Some(Batch {
            columns,
            bytes,
            copy_bytes,
            live,
        });
        match self.free.pop() {
            Some(slot) => self.batches[slot as usize] = new,
            None => self.batches.push(new),
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let columns = self.state(emit_to)?;
        Ok(Arc::new(StructArray::new(output_fields(), columns, None)))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let groups = emit_to.take_needed(&mut self.groups);
        let columns = self.answer(&groups)?;
        self.release(&groups);
        Ok(columns.into())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.update_batch(values, group_indices, None, total_num_groups)
    }

    /// A row is the answer for itself.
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

    /// What is held and, as nothing else accounts for it, what [`Self::state`]
    /// needs on top: the copy, and what orders a group.
    fn size(&self) -> usize {
        let answer = self.copy_bytes + self.largest * std::mem::size_of::<(i64, f64)>();
        std::mem::size_of::<Self>()
            + self.bytes
            + answer
            + self.row_bytes
            + self.groups.capacity() * std::mem::size_of::<Group>()
            + self.batches.capacity() * std::mem::size_of::<Option<Batch>>()
            + self.free.capacity() * std::mem::size_of::<u32>()
    }
}

#[cfg(test)]
mod tests {
    use promql_model::histogram::FloatHistogram;

    use super::*;
    use crate::histogram::{histograms_at, HistogramsBuilder};
    use crate::series::{Series, ONE_BLOCK};

    /// The two columns, a row per element: its floats and its histograms, the
    /// value of either being its timestamp.
    fn columns(rows: &[(&[i64], &[i64])]) -> Vec<ArrayRef> {
        let mut histograms = HistogramsBuilder::default();
        let mut floats = Vec::new();
        for (i, (ts, hs)) in rows.iter().enumerate() {
            let values = ts.iter().map(|t| *t as f64).collect();
            let label = i.to_string();
            floats.push(Series::new(&[("i", &label)], ts.to_vec(), values).unwrap());
            for t in *hs {
                let count = *t as f64;
                histograms.push(
                    *t,
                    &FloatHistogram {
                        count,
                        ..FloatHistogram::default()
                    },
                );
            }
            histograms.finish_row();
        }
        let batch = series::encode(&["i".to_owned()], &floats, ONE_BLOCK).unwrap();
        let samples = batch.column_by_name(SAMPLES).unwrap();
        vec![Arc::clone(samples), Arc::new(histograms.finish())]
    }

    type Merged = Vec<(Vec<i64>, Vec<i64>)>;

    fn read(columns: &[ArrayRef]) -> Merged {
        let samples = columns[0].as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        assert!(ts.iter().zip(vs).all(|(t, v)| *t as f64 == *v));
        (0..samples.len())
            .map(|row| {
                let histograms = histograms_at(&columns[1], row).unwrap();
                assert!(histograms.iter().all(|(t, h)| *t as f64 == h.count));
                (
                    ts[range(samples, row as u32)].to_vec(),
                    histograms.into_iter().map(|(t, _)| t).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn only_a_group_of_several_rows_is_charged_for_its_order() {
        const HALF: i64 = 50_000;
        let ts: Vec<_> = (0..2 * HALF).collect();
        let (a, b) = ts.split_at(HALF as usize);
        let size = |rows: &[(&[i64], &[i64])]| {
            let mut groups = Groups::default();
            let to = vec![0; rows.len()];
            groups.update_batch(&columns(rows), &to, None, 1).unwrap();
            groups.size()
        };
        let samples = ts.len() * std::mem::size_of::<(i64, f64)>();
        let (one, two) = (size(&[(&ts, &[])]), size(&[(a, &[]), (b, &[])]));
        // What is held, and the copy of it.
        assert!(one < 2 * samples + samples / 2, "{one} for {samples}");
        assert!(two >= 3 * samples, "{two} for {samples}");
    }

    /// One block after the other, each there before the last one is gone.
    #[test]
    fn a_released_batch_leaves_its_place() {
        let mut groups = Groups::default();
        groups
            .update_batch(&columns(&[(&[0], &[])]), &[0], None, 1)
            .unwrap();
        for t in 1..10 {
            groups
                .update_batch(&columns(&[(&[t], &[])]), &[1], None, 2)
                .unwrap();
            let out = groups.state(EmitTo::First(1)).unwrap();
            assert_eq!(read(&out), [(vec![t - 1], vec![])]);
        }
        assert_eq!(groups.batches.len(), 2);
    }

    #[test]
    fn rows_of_a_group_interleave_by_timestamp() {
        let mut groups = Groups::default();
        let first = columns(&[(&[1, 5], &[3]), (&[], &[]), (&[7], &[])]);
        groups.update_batch(&first, &[0, 1, 2], None, 3).unwrap();
        let second = columns(&[(&[2], &[4, 6])]);
        groups.update_batch(&second, &[0], None, 3).unwrap();
        let out = groups.state(EmitTo::All).unwrap();
        assert_eq!(
            read(&out),
            [
                (vec![1, 2, 5], vec![3, 4, 6]),
                (vec![], vec![]),
                (vec![7], vec![])
            ]
        );
    }

    #[test]
    fn a_partial_state_merges_as_its_rows_do() {
        let rows = columns(&[(&[1], &[]), (&[], &[2])]);
        let mut partial = Groups::default();
        partial.update_batch(&rows, &[0, 0], None, 1).unwrap();
        let state = partial.state(EmitTo::All).unwrap();
        let bypassed = partial.convert_to_state(&columns(&[(&[3], &[])]), None);
        let mut groups = Groups::default();
        groups.merge_batch(&state, &[0], 1).unwrap();
        groups.merge_batch(&bypassed.unwrap(), &[0], 1).unwrap();
        let out = groups.evaluate(EmitTo::All).unwrap();
        assert_eq!(read(out.as_struct().columns()), [(vec![1, 3], vec![2])]);
    }

    #[test]
    fn a_shared_timestamp_is_an_error_whatever_the_kinds() {
        for rows in [
            [(&[1i64, 2][..], &[][..]), (&[2], &[])],
            [(&[1, 2], &[]), (&[], &[2])],
            [(&[], &[1, 2]), (&[], &[2])],
        ] {
            let mut groups = Groups::default();
            groups
                .update_batch(&columns(&rows), &[0, 0], None, 1)
                .unwrap();
            let error = groups.evaluate(EmitTo::All).unwrap_err();
            assert!(error.to_string().contains(SAME_LABELSET), "{error}");
            // Another label set may.
            let mut groups = Groups::default();
            groups
                .update_batch(&columns(&rows), &[0, 1], None, 2)
                .unwrap();
            groups.evaluate(EmitTo::All).unwrap();
        }
    }

    /// 32 GiB of samples, were they copied before they are counted. Nothing the
    /// size of even one series is allocated.
    #[test]
    fn samples_past_what_a_list_can_address_are_refused_before_the_copy() {
        let million: Vec<i64> = (0..1_000_000).collect();
        let mut groups = Groups::default();
        let batch = columns(&[(&million, &[])]);
        groups.update_batch(&batch, &[0], None, 1).unwrap();
        // The same row in every group.
        let rows = || Group {
            rows: vec![(0, 0)],
            samples: million.len(),
        };
        groups.groups = std::iter::repeat_with(rows).take(2148).collect();
        let answer = || groups.answer(&groups.groups);
        let (answer, largest) = crate::test_alloc::largest(1 << 30, answer);
        let error = answer.unwrap_err();
        assert!(largest < 1 << 20, "{largest} bytes at once");
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    }

    /// Rows without a sample do not count, whether the batch is held or copied.
    #[test]
    fn a_slice_is_copied_and_a_whole_batch_is_held() {
        let floats: Vec<i64> = (0..4096).collect();
        let whole = columns(&[(&[], &[]), (&floats, &[]), (&[9000], &[9001, 9002])]);
        let slice: Vec<_> = whole.iter().map(|c| c.slice(1, 2)).collect();
        let slice_of_little: Vec<_> = whole.iter().map(|c| c.slice(2, 1)).collect();
        for (given, held, want) in [
            (
                &whole,
                true,
                vec![(vec![], vec![]), (floats.clone(), vec![])],
            ),
            (&slice_of_little, false, vec![]),
            (&slice, true, vec![(floats.clone(), vec![])]),
        ] {
            let mut groups = Groups::default();
            let rows: Vec<_> = (0..given[0].len()).collect();
            groups.update_batch(given, &rows, None, rows.len()).unwrap();
            let batch = groups.batches[0].as_ref().unwrap();
            let is_held = Arc::ptr_eq(&batch.columns[0], &given[0]);
            assert_eq!(is_held, held);
            let out = read(&groups.state(EmitTo::All).unwrap());
            let last = (vec![9000], vec![9001, 9002]);
            assert_eq!(out, [want, vec![last]].concat());
        }
    }

    /// The block leads the group key, so groups leave while others stay.
    #[test]
    fn a_batch_is_freed_with_the_last_group_that_reads_it() {
        let mut groups = Groups::default();
        let first = columns(&[(&[1], &[]), (&[], &[2])]);
        groups.update_batch(&first, &[0, 1], None, 2).unwrap();
        let second = columns(&[(&[3], &[4])]);
        groups.update_batch(&second, &[1], None, 2).unwrap();
        let out = groups.state(EmitTo::First(1)).unwrap();
        assert_eq!(read(&out), [(vec![1], vec![])]);
        assert!(groups.batches.iter().all(Option::is_some));
        let out = groups.state(EmitTo::First(1)).unwrap();
        assert_eq!(read(&out), [(vec![3], vec![2, 4])]);
        assert!(groups.batches.is_empty());
        let left = [groups.bytes, groups.row_bytes, groups.copy_bytes];
        assert_eq!((left, groups.largest), ([0; 3], 0));
    }
}
