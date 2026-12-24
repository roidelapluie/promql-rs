//! `topk`, `bottomk` and `limitk`: `promql_aggregate_k(labels, samples)` or
//! `promql_aggregate_k(labels, samples, histograms) … GROUP BY`.
//!
//! Upstream's `aggregationK` (`promql/engine.go` at ccdfcea8). These select
//! series, so a group answers with a list of them, each with its own labels and
//! the samples at the steps where it was chosen. The planner unnests the list.
//! `limit_ratio`, the fourth in `aggregationK`, needs no group: see
//! [`crate::limit_ratio`].
//!
//! A group holds a heap of at most `k` samples per step, the first to give way
//! at the root. The labels of a series are held once for all the heaps, until
//! the last of its samples has given way. Everything held is counted in
//! [`GroupsAccumulator::size`], which is what the memory pool is charged.
//! DataFusion reads it after each batch, so a batch is held before it is
//! charged. What one adds is bounded by its own size: a heap exists only at a
//! step that has a sample.
//!
//! `limitk` takes the first `k` label sets of a group. That is the same
//! prefix every time and no random sample; `limit_ratio` is the one to spread.
//!
//! # Ties
//!
//! Between equal values, and for all of `limitk`, the series that comes first
//! in `labels.Compare` order is kept. Upstream has no such rule: what it keeps
//! depends on the order of its input and on the shape of its heap. Over
//! `a=1, b=1, c=2`, in that order, `topk(2)` drops `a`. Partitions and blocks
//! hand the series over in any order here, and only an order between the
//! samples themselves lets each keep its own `k` and still agree on the answer.
//! Where all candidates are equal, or `k` is 1, the answer is upstream's for an
//! input in label order.
//!
//! A partial state is the answer for the rows so far: a sample that is not
//! among the first `k` of some of the rows is not among the first `k` of all.

use std::cmp::Ordering;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, ListArray, StringViewArray,
    StringViewBuilder, StructArray, TimestampMillisecondArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::{internal_err, not_impl_err, plan_err};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    col, Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, Expr, GroupsAccumulator, Signature,
    Volatility,
};
use promql_model::histogram::FloatHistogram;
use promql_parser::token::ItemType;

use crate::aggregate::Grid;
use crate::drop_name::DROP_NAME;
use crate::error::{EngineError, SeriesError};
use crate::histogram::{
    heap_size, histograms_type, Entries, HistogramsBuilder, HistogramsReader, HISTOGRAMS,
};
use crate::labelset::compare_labels;
use crate::math::cmp_nan_first;
use crate::series::{self, LABELS, SAMPLES};
use crate::step_param::StepParam;

pub const NAME: &str = "promql_aggregate_k";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Op {
    Topk,
    Bottomk,
    Limitk,
}

impl Op {
    pub(crate) fn from_token(op: ItemType) -> Option<Op> {
        Some(match op {
            ItemType::Topk => Op::Topk,
            ItemType::Bottomk => Op::Bottomk,
            ItemType::Limitk => Op::Limitk,
            _ => return None,
        })
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Op::Topk => "topk",
            Op::Bottomk => "bottomk",
            Op::Limitk => "limitk",
        }
    }

    /// Whether the samples are chosen by value, which leaves histograms out.
    pub(crate) fn by_value(self) -> bool {
        self != Op::Limitk
    }

    /// `Less` if `a` is kept in preference to `b`, going by the values alone.
    /// NaN gives way to any number, in either direction.
    fn compare_values(self, a: f64, b: f64) -> Ordering {
        match self {
            Op::Topk => cmp_nan_first(&b, &a),
            Op::Bottomk => match a.partial_cmp(&b) {
                Some(order) => order,
                None => a.is_nan().cmp(&b.is_nan()),
            },
            Op::Limitk => Ordering::Equal,
        }
    }
}

/// The checks of upstream's `rangeEvalAgg` on `k`, in its order: if no step
/// asks for a series there is nothing to refuse.
pub(crate) fn check_k(k: &StepParam) -> Result<(), EngineError> {
    // Both limits of `int64` as Go converts them to a float.
    const BOUND: f64 = 9_223_372_036_854_775_808.0;
    let refuse = |message: String| Err(EngineError::Query(message));
    if k.has_nan() {
        return refuse("Parameter value is NaN".into());
    }
    if k.max() < 1.0 {
        return Ok(());
    }
    if k.min() <= -BOUND {
        return refuse(format!(
            "Scalar value {} underflows int64",
            go_float(k.min())
        ));
    }
    if k.max() >= BOUND {
        return refuse(format!(
            "Scalar value {} overflows int64",
            go_float(k.max())
        ));
    }
    Ok(())
}

/// Go's `%v` of a float that is out of range for an `int64`, and so always in
/// exponent form.
fn go_float(v: f64) -> String {
    if v.is_infinite() {
        return if v > 0.0 { "+Inf" } else { "-Inf" }.into();
    }
    let text = format!("{v:e}");
    let (mantissa, exponent) = text.split_once('e').expect("`{:e}` writes an exponent");
    format!("{mantissa}e+{exponent:0>2}")
}

/// The call over the canonical columns, with the histograms if it reads them.
/// It answers with a list of series.
pub(crate) fn call(op: Op, k: StepParam, histograms: bool) -> Expr {
    let mut args = vec![col(LABELS), col(SAMPLES)];
    if histograms {
        args.push(col(HISTOGRAMS));
    }
    AggregateUDF::new_from_impl(AggregateK {
        op,
        k,
        signature: Signature::any(args.len(), Volatility::Immutable),
    })
    .call(args)
}

/// `k` is in the function and not among its arguments, see
/// [`crate::step_param`].
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct AggregateK {
    pub(crate) op: Op,
    pub(crate) k: StepParam,
    signature: Signature,
}

fn list_of(item: Fields) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(
        DataType::Struct(item),
        false,
    )))
}

/// The fields of a series in the answer, read back off its type.
fn series_fields(answer: &DataType) -> Result<Fields> {
    if let DataType::List(item) = answer {
        if let DataType::Struct(fields) = item.data_type() {
            return Ok(fields.clone());
        }
    }
    internal_err!("{NAME}: {answer} is not a list of series")
}

impl AggregateUDFImpl for AggregateK {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, given: &[DataType]) -> Result<DataType> {
        let types = [series::samples_type(), histograms_type()];
        let Some((labels @ DataType::Struct(_), samples)) = given.split_first() else {
            return plan_err!("{NAME}: expected labels, got {given:?}");
        };
        if samples.is_empty() || !types.starts_with(samples) {
            return plan_err!("{NAME}: expected {types:?}, got {samples:?}");
        }
        let names = [SAMPLES, HISTOGRAMS];
        let samples = names.iter().zip(samples);
        Ok(list_of(
            [(&LABELS, labels)]
                .into_iter()
                .chain(samples)
                .map(|(name, data_type)| Field::new(*name, data_type.clone(), false))
                .collect(),
        ))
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
            format_state_name(args.name, "chosen"),
            args.return_field.data_type().clone(),
            false,
        ))])
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let fields = series_fields(args.return_field.data_type())?;
        Ok(Box::new(Groups::new(self.op, self.k.clone(), fields)?))
    }
}

/// The labels of a series that some heap holds a sample of.
#[derive(Debug)]
struct Held {
    /// The values in field order, one after the other, and where each ends.
    values: Box<str>,
    ends: Box<[u32]>,
    /// Samples in the heaps.
    samples: usize,
}

impl Held {
    fn label(&self, i: usize) -> &str {
        let from = match i {
            0 => 0,
            _ => self.ends[i - 1] as usize,
        };
        &self.values[from..self.ends[i] as usize]
    }

    fn heap_size(&self) -> usize {
        self.values.len() + std::mem::size_of_val(&*self.ends)
    }
}

/// The series that the heaps refer to by position.
#[derive(Debug, Default)]
struct Arena {
    series: Vec<Option<Held>>,
    free: Vec<u32>,
    /// Of the labels.
    bytes: usize,
}

impl Arena {
    fn get(&self, at: u32) -> &Held {
        self.series[at as usize]
            .as_ref()
            .expect("a heap refers to it")
    }

    fn insert(&mut self, row: &Row) -> Result<u32> {
        let mut values = String::new();
        let mut ends = Vec::with_capacity(row.columns.len());
        for column in row.columns {
            values.push_str(column.value(row.row));
            ends.push(u32::try_from(values.len()).map_err(|_| too_large())?);
        }
        let held = Held {
            values: values.into(),
            ends: ends.into(),
            samples: 0,
        };
        self.bytes += held.heap_size();
        if let Some(at) = self.free.pop() {
            self.series[at as usize] = Some(held);
            return Ok(at);
        }
        let at = u32::try_from(self.series.len()).map_err(|_| too_large())?;
        self.series.push(Some(held));
        Ok(at)
    }

    fn retain(&mut self, at: u32) {
        let held = self.series[at as usize].as_mut();
        held.expect("just inserted, or in a heap").samples += 1;
    }

    /// `samples` of a series have left the heaps.
    fn release(&mut self, at: u32, samples: usize) {
        let slot = &mut self.series[at as usize];
        let held = slot.as_mut().expect("a heap refers to it");
        held.samples -= samples;
        if held.samples == 0 {
            self.bytes -= held.heap_size();
            *slot = None;
            self.free.push(at);
        }
    }

    fn size(&self) -> usize {
        self.series.capacity() * std::mem::size_of::<Option<Held>>()
            + self.free.capacity() * std::mem::size_of::<u32>()
            + self.bytes
    }
}

/// An input row, and where the arena has it once a heap holds a sample of it.
struct Row<'a> {
    columns: &'a [&'a StringViewArray],
    row: usize,
    held: Option<u32>,
}

/// A sample of an input row. A histogram is decoded only if it is kept.
#[derive(Clone, Copy)]
enum Offered<'a> {
    Float(f64),
    Histogram(&'a HistogramsReader<'a>, usize),
}

#[derive(Debug)]
enum Value {
    Float(f64),
    Histogram(Box<FloatHistogram>),
}

impl Value {
    fn heap_size(&self) -> usize {
        match self {
            Value::Float(_) => 0,
            Value::Histogram(h) => std::mem::size_of::<FloatHistogram>() + heap_size(h),
        }
    }
}

#[derive(Debug)]
struct Entry {
    series: u32,
    value: Value,
}

impl Entry {
    /// What `topk` and `bottomk` compare. They hold no histograms, and
    /// `limitk` does not look.
    fn number(&self) -> f64 {
        match self.value {
            Value::Float(v) => v,
            Value::Histogram(_) => 0.0,
        }
    }
}

/// The order in which samples are kept: `Less` goes before.
#[derive(Debug, Clone, Copy)]
struct Preference {
    op: Op,
    labels: usize,
    /// The field that is no label of the series but the mark on its name.
    mark: Option<usize>,
}

impl Preference {
    fn compare<'a>(
        self,
        (a, a_label): (f64, impl Fn(usize) -> &'a str),
        (b, b_label): (f64, impl Fn(usize) -> &'a str),
    ) -> Ordering {
        self.op.compare_values(a, b).then_with(|| {
            let label = |i, of: &dyn Fn(usize) -> &'a str| match Some(i) == self.mark {
                true => "",
                false => of(i),
            };
            compare_labels(self.labels, |i| label(i, &a_label), |i| label(i, &b_label))
        })
    }

    fn compare_entries(self, arena: &Arena, a: &Entry, b: &Entry) -> Ordering {
        let (x, y) = (arena.get(a.series), arena.get(b.series));
        self.compare((a.number(), |i| x.label(i)), (b.number(), |i| y.label(i)))
    }

    /// Restore the heap after a push.
    fn sift_up(self, arena: &Arena, heap: &mut [Entry]) {
        let mut at = heap.len() - 1;
        while at > 0 {
            let parent = (at - 1) / 2;
            if self.compare_entries(arena, &heap[at], &heap[parent]) != Ordering::Greater {
                break;
            }
            heap.swap(at, parent);
            at = parent;
        }
    }

    /// Restore the heap after a change of the root.
    fn sift_down(self, arena: &Arena, heap: &mut [Entry]) {
        let mut at = 0;
        loop {
            let last = (2 * at + 1..(2 * at + 3).min(heap.len()))
                .max_by(|&a, &b| self.compare_entries(arena, &heap[a], &heap[b]));
            match last {
                Some(child)
                    if self.compare_entries(arena, &heap[child], &heap[at])
                        == Ordering::Greater =>
                {
                    heap.swap(at, child);
                    at = child;
                }
                _ => return,
            }
        }
    }
}

type Heap = Vec<Entry>;

/// Steps in a [`Page`].
const PAGE: usize = u64::BITS as usize;

/// The heaps of up to [`PAGE`] consecutive steps, the empty ones left out.
#[derive(Debug)]
struct Page {
    number: usize,
    /// A bit for each step that has a heap.
    occupied: u64,
    heaps: Vec<Heap>,
}

impl Page {
    fn position(&self, step: usize) -> usize {
        let before = (1u64 << (step % PAGE)) - 1;
        (self.occupied & before).count_ones() as usize
    }

    fn has(&self, step: usize) -> bool {
        self.occupied >> (step % PAGE) & 1 == 1
    }

    fn steps(&self) -> impl Iterator<Item = usize> {
        let (occupied, first) = (self.occupied, self.number * PAGE);
        (0..PAGE)
            .filter(move |bit| occupied >> bit & 1 == 1)
            .map(move |bit| first + bit)
    }
}

/// The heaps of a group. What they take follows the steps that have a sample,
/// not the span between the first and the last.
#[derive(Debug, Default)]
struct Steps {
    /// In the order of their numbers.
    pages: Vec<Page>,
    /// The page of the last lookup: rows walk the steps in order.
    last: usize,
}

impl Steps {
    /// Where the page of `step` is, or belongs.
    fn find(&mut self, step: usize) -> std::result::Result<usize, usize> {
        let number = step / PAGE;
        let is = |at: usize| self.pages.get(at).is_some_and(|p| p.number == number);
        let at = match self.last {
            last if is(last) => last,
            last if is(last + 1) => last + 1,
            _ => self.pages.binary_search_by_key(&number, |p| p.number)?,
        };
        self.last = at;
        Ok(at)
    }

    fn get(&mut self, step: usize) -> Option<&Heap> {
        let page = self.find(step).ok()?;
        let page = &self.pages[page];
        page.has(step).then(|| &page.heaps[page.position(step)])
    }

    /// The heap of `step`, and the bytes that making room for it took.
    fn get_or_insert(&mut self, step: usize) -> (&mut Heap, usize) {
        let mut grown = 0;
        let at = self.find(step).unwrap_or_else(|at| {
            let page = Page {
                number: step / PAGE,
                occupied: 0,
                heaps: Vec::new(),
            };
            let before = self.pages.capacity();
            if before == 0 {
                self.pages.reserve_exact(1);
            }
            self.pages.insert(at, page);
            grown += (self.pages.capacity() - before) * std::mem::size_of::<Page>();
            self.last = at;
            at
        });
        let page = &mut self.pages[at];
        let position = page.position(step);
        if !page.has(step) {
            let before = page.heaps.capacity();
            if before == 0 {
                page.heaps.reserve_exact(1);
            }
            page.heaps.insert(position, Heap::new());
            grown += (page.heaps.capacity() - before) * std::mem::size_of::<Heap>();
            page.occupied |= 1 << (step % PAGE);
        }
        (&mut page.heaps[position], grown)
    }

    /// The bytes of the pages, without what is in the heaps.
    fn spine(&self) -> usize {
        let heaps: usize = self.pages.iter().map(|p| p.heaps.capacity()).sum();
        self.pages.capacity() * std::mem::size_of::<Page>() + heaps * std::mem::size_of::<Heap>()
    }
}

fn heap_bytes(heap: &Heap) -> usize {
    heap.capacity() * std::mem::size_of::<Entry>()
}

fn too_large() -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!(
        "{NAME}: the series exceed what an Arrow list can address"
    ))
}

fn end(len: usize) -> Result<i32> {
    i32::try_from(len).map_err(|_| too_large())
}

fn external(e: SeriesError) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

#[derive(Debug)]
struct Groups {
    k: StepParam,
    grid: Grid,
    preference: Preference,
    /// Of a series in the answer.
    fields: Fields,
    label_fields: Fields,
    groups: Vec<Steps>,
    arena: Arena,
    /// Of the heaps and the histograms in them.
    bytes: usize,
}

impl Groups {
    fn new(op: Op, k: StepParam, fields: Fields) -> Result<Self> {
        let DataType::Struct(label_fields) = fields[0].data_type() else {
            return internal_err!("{NAME}: {} are no labels", fields[0]);
        };
        let label_fields = label_fields.clone();
        Ok(Self {
            grid: k.grid(NAME)?,
            k,
            preference: Preference {
                op,
                labels: label_fields.len(),
                mark: label_fields.iter().position(|f| f.name() == DROP_NAME),
            },
            fields,
            label_fields,
            groups: Vec::new(),
            arena: Arena::default(),
            bytes: 0,
        })
    }

    /// How many samples a step keeps. The planner has refused what an `int64`
    /// cannot hold, and the conversion cuts the fraction off, as Go's does.
    fn limit(&self, step: usize) -> usize {
        usize::try_from(self.k.at(step) as i64).unwrap_or(0)
    }

    fn offer(&mut self, group: usize, step: usize, row: &mut Row, offered: Offered) -> Result<()> {
        let k = self.limit(step);
        if k == 0 {
            return Ok(());
        }
        let heap = self.groups[group].get(step);
        let last = heap.filter(|heap| heap.len() >= k).map(|heap| &heap[0]);
        if let Some(last) = last {
            let number = match offered {
                Offered::Float(v) => v,
                Offered::Histogram(..) => 0.0,
            };
            let held = self.arena.get(last.series);
            let order = self.preference.compare(
                (number, |i| row.columns[i].value(row.row)),
                (last.number(), |i| held.label(i)),
            );
            if order != Ordering::Less {
                return Ok(());
            }
        }
        let full = last.is_some();

        let value = match offered {
            Offered::Float(v) => Value::Float(v),
            Offered::Histogram(from, i) => {
                Value::Histogram(Box::new(from.get(i).map_err(external)?))
            }
        };
        let series = match row.held {
            Some(series) => series,
            None => *row.held.insert(self.arena.insert(row)?),
        };
        self.arena.retain(series);
        self.bytes += value.heap_size();
        let entry = Entry { series, value };

        let (heap, grown) = self.groups[group].get_or_insert(step);
        self.bytes += grown;
        if full {
            let gone = std::mem::replace(&mut heap[0], entry);
            self.bytes -= gone.value.heap_size();
            self.preference.sift_down(&self.arena, heap);
            self.arena.release(gone.series, 1);
            return Ok(());
        }
        let before = heap_bytes(heap);
        if heap.len() == heap.capacity() {
            // Doubling, but never past `k`. The first is alone: where every
            // series is its own group, no other follows.
            let more = match heap.len() {
                0 => 1,
                len => len.max(4).min(k - len),
            };
            heap.reserve_exact(more);
        }
        heap.push(entry);
        self.bytes += heap_bytes(heap) - before;
        self.preference.sift_up(&self.arena, heap);
        Ok(())
    }

    /// Offer the samples of the rows to the groups they are paired with.
    fn add(
        &mut self,
        columns: &[ArrayRef],
        rows: impl Iterator<Item = (usize, usize)>,
    ) -> Result<()> {
        let labels = columns[0]
            .as_struct()
            .columns()
            .iter()
            .map(|column| column.as_string_view_opt())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!("{NAME}: a label is no string view"))
            })?;
        let samples = columns[1].as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        let offsets = samples.value_offsets();
        let histograms = columns.get(2).map(HistogramsReader::try_new);
        let histograms = histograms.transpose().map_err(external)?;
        let grid = self.grid;
        for (row, group) in rows {
            let mut series = Row {
                columns: &labels,
                row,
                held: None,
            };
            let from = offsets[row] as usize;
            let to = offsets[row + 1] as usize;
            grid.try_runs(&ts[from..to], |step, at, len| {
                for i in 0..len {
                    let float = Offered::Float(vs[from + at + i]);
                    self.offer(group, step + i, &mut series, float)?;
                }
                Ok(())
            })?;
            let Some(histograms) = &histograms else {
                continue;
            };
            let range = histograms.row(row);
            let from = range.start;
            grid.try_runs(&histograms.timestamps()[range], |step, at, len| {
                for i in 0..len {
                    let histogram = Offered::Histogram(histograms, from + at + i);
                    self.offer(group, step + i, &mut series, histogram)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The chosen series of the groups, a list each, in no order.
    fn emit(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let groups = emit_to.take_needed(&mut self.groups);
        let mut offsets = vec![0];
        let mut answer = Answer::new(self.label_fields.len());
        for steps in groups {
            self.bytes -= steps.spine();
            let mut chosen = Vec::new();
            for page in steps.pages {
                for (step, heap) in page.steps().zip(page.heaps) {
                    self.bytes -= heap_bytes(&heap);
                    let t = self.grid.timestamp(step);
                    chosen.extend(heap.into_iter().map(|entry| (entry.series, t, entry.value)));
                }
            }
            chosen.sort_unstable_by_key(|(series, t, _)| (*series, *t));
            for samples in chosen.chunk_by(|a, b| a.0 == b.0) {
                let series = samples[0].0;
                answer.push(self.arena.get(series), samples)?;
                self.bytes -= samples.iter().map(|s| s.2.heap_size()).sum::<usize>();
                self.arena.release(series, samples.len());
            }
            offsets.push(end(answer.rows)?);
        }
        if self.groups.is_empty() {
            self.arena = Arena::default();
        }
        let columns = answer.finish(&self.label_fields, self.fields.len() > 2);
        list(&self.fields, offsets, columns)
    }
}

fn list(fields: &Fields, offsets: Vec<i32>, columns: Vec<ArrayRef>) -> Result<ArrayRef> {
    let item = Field::new_list_field(DataType::Struct(fields.clone()), false);
    Ok(Arc::new(ListArray::try_new(
        Arc::new(item),
        OffsetBuffer::new(offsets.into()),
        Arc::new(StructArray::try_new(fields.clone(), columns, None)?),
        None,
    )?))
}

/// The columns of the chosen series.
struct Answer {
    rows: usize,
    labels: Vec<StringViewBuilder>,
    ts: Vec<i64>,
    vs: Vec<f64>,
    offsets: Vec<i32>,
    histograms: HistogramsBuilder,
    entries: Entries,
}

impl Answer {
    fn new(labels: usize) -> Self {
        Self {
            rows: 0,
            labels: (0..labels).map(|_| StringViewBuilder::new()).collect(),
            ts: Vec::new(),
            vs: Vec::new(),
            offsets: vec![0],
            histograms: HistogramsBuilder::default(),
            entries: Entries::default(),
        }
    }

    fn push(&mut self, series: &Held, samples: &[(u32, i64, Value)]) -> Result<()> {
        for (i, column) in self.labels.iter_mut().enumerate() {
            column.try_append_value(series.label(i))?;
        }
        for (_, t, value) in samples {
            match value {
                Value::Float(v) => {
                    self.ts.push(*t);
                    self.vs.push(*v);
                }
                Value::Histogram(h) => {
                    self.entries.add(h);
                    if !self.entries.addressable() {
                        return Err(too_large());
                    }
                    self.histograms.push(*t, h);
                }
            }
        }
        self.offsets.push(end(self.ts.len())?);
        self.histograms.finish_row();
        self.rows += 1;
        Ok(())
    }

    fn finish(self, label_fields: &Fields, histograms: bool) -> Vec<ArrayRef> {
        let labels = match label_fields.is_empty() {
            true => StructArray::new_empty_fields(self.rows, None),
            false => {
                let columns = self.labels.into_iter().map(|mut column| {
                    let column: ArrayRef = Arc::new(column.finish());
                    column
                });
                StructArray::new(label_fields.clone(), columns.collect(), None)
            }
        };
        let samples = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(self.ts)),
                Arc::new(Float64Array::from(self.vs)),
            ],
            None,
        );
        let samples = ListArray::new(
            series::sample_item(),
            OffsetBuffer::new(self.offsets.into()),
            Arc::new(samples),
            None,
        );
        let mut columns: Vec<ArrayRef> = vec![Arc::new(labels), Arc::new(samples)];
        if histograms {
            columns.push(Arc::new(self.histograms.finish()));
        }
        columns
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
        self.groups.resize_with(total_num_groups, Steps::default);
        self.add(values, group_indices.iter().copied().enumerate())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        self.emit(emit_to)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        Ok(vec![self.emit(emit_to)?])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.groups.resize_with(total_num_groups, Steps::default);
        let lists = values[0].as_list::<i32>();
        let offsets = lists.value_offsets();
        let rows = group_indices.iter().enumerate().flat_map(|(i, &group)| {
            (offsets[i] as usize..offsets[i + 1] as usize).map(move |row| (row, group))
        });
        self.add(lists.values().as_struct().columns(), rows)
    }

    /// Every row a group of its own, with one series to choose from.
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        if filter.is_some() {
            return not_impl_err!("{NAME} with a FILTER");
        }
        let offsets = (0..=end(values[0].len())?).collect();
        Ok(vec![list(&self.fields, offsets, values.to_vec())?])
    }

    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.groups.capacity() * std::mem::size_of::<Steps>()
            + self.arena.size()
            + self.bytes
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::StringArray;

    use super::*;
    use crate::series::SamplesBuilder;

    const STEPS: usize = 8;

    fn groups(op: Op, k: usize) -> Groups {
        let k = StepParam::constant(STEPS as i64 - 1, k as f64);
        let labels = DataType::Struct(vec![Field::new("pod", DataType::Utf8View, false)].into());
        let fields = [(LABELS, labels), (SAMPLES, series::samples_type())];
        let fields = fields.map(|(name, data_type)| Field::new(name, data_type, false));
        Groups::new(op, k, fields.into_iter().collect()).unwrap()
    }

    /// Rows of `pod` and its value at every step.
    fn rows(rows: &[(&str, f64)]) -> Vec<ArrayRef> {
        let pods = StringViewArray::from_iter_values(rows.iter().map(|(pod, _)| pod));
        let fields: Fields = vec![Field::new("pod", DataType::Utf8View, false)].into();
        let labels = StructArray::new(fields, vec![Arc::new(pods)], None);
        let mut samples = SamplesBuilder::default();
        for (_, v) in rows {
            (0..STEPS).for_each(|t| samples.push(t as i64, *v));
            samples.finish_row();
        }
        vec![Arc::new(labels), Arc::new(samples.take_first(rows.len()))]
    }

    /// The pods and how many samples each has, for every group of `answer`.
    fn pods(answer: &ArrayRef) -> Vec<Vec<(String, usize)>> {
        let groups = answer.as_list::<i32>();
        let groups = (0..groups.len()).map(|g| {
            let series = groups.value(g);
            let series = series.as_struct();
            let pods = series.column(0).as_struct().column(0);
            let pods = datafusion::arrow::compute::cast(pods, &DataType::Utf8).unwrap();
            let pods: &StringArray = pods.as_string();
            let samples = series.column(1).as_list::<i32>();
            let mut out: Vec<_> = (0..series.len())
                .map(|i| (pods.value(i).to_owned(), samples.value(i).len()))
                .collect();
            out.sort();
            out
        });
        groups.collect()
    }

    fn all(pods: &[&str]) -> Vec<(String, usize)> {
        pods.iter().map(|p| (p.to_string(), STEPS)).collect()
    }

    /// Rows that come in ascending order replace the ones before them at every
    /// step. What is held stays that of `k` series.
    #[test]
    fn a_series_that_gave_way_is_not_held() {
        let mut groups = groups(Op::Topk, 2);
        let pod = |i: usize| format!("{i:0100}");
        let mut add = |i: usize| {
            let row = rows(&[(&pod(i), i as f64)]);
            groups.update_batch(&row, &[0], None, 1).unwrap();
            groups.size()
        };
        (0..4).for_each(|i| {
            add(i);
        });
        let held = add(4);
        (5..500).for_each(|i| assert_eq!(add(i), held, "{i}"));
        let answer = groups.evaluate(EmitTo::All).unwrap();
        assert_eq!(pods(&answer), [all(&[&pod(498), &pod(499)])]);
    }

    /// Steps in any order, over several pages, against a map.
    #[test]
    fn a_heap_is_found_at_its_step_whatever_the_order() {
        let mut steps = Steps::default();
        let mut expected = std::collections::BTreeMap::new();
        let mut bytes = 0;
        for i in 0..1000u32 {
            let step = (i * 7919 % 1009 / 3 * 5) as usize;
            assert_eq!(steps.get(step).map(Vec::len), expected.get(&step).copied());
            let (heap, grown) = steps.get_or_insert(step);
            heap.push(Entry {
                series: i,
                value: Value::Float(0.0),
            });
            bytes += grown;
            *expected.entry(step).or_insert(0) += 1;
        }
        assert_eq!(bytes, steps.spine());
        let found = steps.pages.iter().flat_map(|page| {
            let sizes = page.heaps.iter().map(Vec::len);
            page.steps().zip(sizes).collect::<Vec<_>>()
        });
        assert!(found.eq(expected));
    }

    /// The bytes that `offer` adds are the bytes that `emit` takes away.
    #[test]
    fn nothing_is_counted_once_all_groups_are_answered() {
        for op in [Op::Topk, Op::Bottomk, Op::Limitk] {
            let mut groups = groups(op, 3);
            let batch = rows(&[("a", 1.0), ("b", 5.0), ("c", 3.0), ("d", 4.0), ("e", 2.0)]);
            groups
                .update_batch(&batch, &[0, 0, 1, 1, 0], None, 2)
                .unwrap();
            groups
                .update_batch(&batch, &[1, 1, 1, 0, 1], None, 2)
                .unwrap();
            assert!(groups.bytes > 0 && groups.arena.bytes > 0);

            // The other group stays, with its labels.
            let first = groups.evaluate(EmitTo::First(1)).unwrap();
            assert_eq!(pods(&first)[0].len(), 3, "{op:?}");
            assert!(groups.bytes > 0 && groups.arena.bytes > 0);
            let second = groups.evaluate(EmitTo::All).unwrap();
            assert_eq!(pods(&second)[0].len(), 3, "{op:?}");
            assert_eq!((groups.bytes, groups.arena.bytes), (0, 0), "{op:?}");
        }
    }

    /// The answer over partial states, of either kind, is the answer over the
    /// rows.
    #[test]
    fn partial_states_merge_to_the_answer_over_all_rows() {
        let input = [
            ("a", 1.0),
            ("b", 2.0),
            ("c", f64::NAN),
            ("d", 2.0),
            ("e", 2.0),
            ("f", 0.0),
        ];
        for (op, expected) in [
            (Op::Topk, ["b", "d"]),
            (Op::Bottomk, ["a", "f"]),
            (Op::Limitk, ["a", "b"]),
        ] {
            for cut in 0..=input.len() {
                let (left, right) = input.split_at(cut);
                let mut merged = groups(op, 2);
                // The later rows first, so that ties do not go by arrival.
                let mut partial = groups(op, 2);
                let n = right.len();
                partial
                    .update_batch(&rows(right), &vec![0; n], None, 1)
                    .unwrap();
                let state = partial.state(EmitTo::All).unwrap();
                merged.merge_batch(&state, &[0], 1).unwrap();
                let state = merged.convert_to_state(&rows(left), None).unwrap();
                merged.merge_batch(&state, &vec![0; cut], 1).unwrap();
                let answer = merged.evaluate(EmitTo::All).unwrap();
                assert_eq!(pods(&answer), [all(&expected)], "{op:?} cut at {cut}");
            }
        }
    }

    /// Go prints these with `%v`.
    #[test]
    fn a_k_out_of_range_is_printed_as_go_does() {
        for (v, text) in [
            (1e19, "1e+19"),
            (-1.5e19, "-1.5e+19"),
            (9_223_372_036_854_775_808.0, "9.223372036854776e+18"),
            (1e100, "1e+100"),
            (f64::INFINITY, "+Inf"),
            (f64::NEG_INFINITY, "-Inf"),
        ] {
            assert_eq!(go_float(v), text);
        }
    }
}
