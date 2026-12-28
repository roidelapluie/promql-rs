//! The answer of a subquery's expression, gathered into series: the rows with
//! one label set follow each other, by time, under one `series_id`.
//!
//! The expression answers a row per series and block, where the windows above
//! need the samples before each of them. [`crate::series_eval`] reads a series
//! over any number of rows and batches, as long as they come in order, so a
//! series is not copied into one row. A long row goes on as it is, a slice of
//! the batch it came in. Short ones are copied together, not to hand out a
//! batch for each. Rows whose times overlap, which `or` and `label_replace` can
//! answer with, are merged.
//!
//! Upstream merges two series of one label set where they have no sample at one
//! time, and fails where they do. A series takes the mark for delayed name
//! removal ([`DROP_NAME`]) from its first sample, as in upstream's `rangeEval`.
//!
//! # Memory and time
//!
//! All rows are held before the first one goes on. The pool is charged for a
//! batch before it is taken in, and gets it back when its last row is out. A
//! buffer that several batches share is charged once. What is copied is
//! reserved before. Nothing is written to disk: without memory the query fails.
//!
//! What went out last stays charged here until more is asked for, so a reader
//! that has let go of it by then need not charge it again: see
//! [`accounts_for`]. That goes for a copy too, with the batches it was made
//! from: its labels still point into theirs.
//!
//! Memory is given back to the pool after it is freed, never before, as another
//! query can take it at once. So wherever a batch and its charge go together, the
//! batch goes first, and fields are in this order too: they are dropped from the
//! first to the last.
//!
//! A poll takes in one batch of rows or gives one out, and does no more than
//! about [`WORK`] in either. Then it yields, so a query can be cancelled. What
//! this does not bound is the growth of the index of the series and of the list
//! of the rows of one, which are copied when they double, and the release of such
//! a list: they take longer than the rest from a million series or rows on.

use std::cmp::{Ordering, Reverse};
use std::collections::binary_heap::{BinaryHeap, PeekMut};
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{ready, Context, Poll};

use datafusion::arrow::array::{
    new_empty_array, Array, ArrayData, ArrayRef, AsArray, Float64Array, ListArray, RecordBatch,
    StructArray, TimestampMillisecondArray, UInt64Array,
};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use datafusion::arrow::compute::interleave;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimestampMillisecondType};
use datafusion::common::hash_utils::{create_hashes, RandomState};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_datafusion_err, internal_err, DFSchema, DFSchemaRef, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{Expr, Extension, LogicalPlan, UserDefinedLogicalNodeCore};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::EmissionType;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use futures::{Stream, StreamExt};

use crate::drop_name::DROP_NAME;
use crate::histogram::{histograms_type, Entries, HistogramsReader, HISTOGRAMS};
use crate::labelset::SAME_LABELSET;
use crate::series::{self, BLOCK_END, BLOCK_START, LABELS, SAMPLES, SERIES_ID};

/// What one poll copies at most, about: floats, 16 bytes each, or as much in
/// histograms.
const WORK: usize = 1 << 16;
/// What is worth a batch of its own rather than a copy.
const SLICE: usize = 1 << 12;
/// A histogram takes several times what its bytes cost to copy.
const HISTOGRAM_WORK: usize = 4;
const ROW_WORK: usize = 4;
/// To find the next of the rows of a series.
const ORDER_WORK: usize = 8;
/// To let go of a batch: each of its arrays is freed on its own.
const BATCH_WORK: usize = 1 << 8;
/// Histograms merged at once: one can hold thousands of buckets.
const HISTOGRAM_RUN: usize = 1 << 8;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Gather {
    input: LogicalPlan,
    schema: DFSchemaRef,
}

impl Gather {
    /// Over the columns [`LABELS`], [`SAMPLES`] and, where there are any,
    /// [`HISTOGRAMS`], in this order. [`SERIES_ID`] is added.
    pub(crate) fn over(input: LogicalPlan) -> Result<LogicalPlan> {
        let schema = output_schema(input.schema().as_arrow())?;
        let schema = Arc::new(DFSchema::try_from(schema)?);
        Ok(LogicalPlan::Extension(Extension {
            node: Arc::new(Self { input, schema }),
        }))
    }
}

fn output_schema(input: &Schema) -> Result<SchemaRef> {
    let mut fields: Vec<_> = input.fields().iter().cloned().collect();
    let names: Vec<_> = fields.iter().map(|f| f.name().as_str()).collect();
    if names != [LABELS, SAMPLES] && names != [LABELS, SAMPLES, HISTOGRAMS] {
        return internal_err!("a subquery cannot be gathered from the columns {names:?}");
    }
    fields.push(Arc::new(Field::new(SERIES_ID, DataType::UInt64, false)));
    Ok(Arc::new(Schema::new(fields)))
}

impl PartialOrd for Gather {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.input.partial_cmp(&other.input)
    }
}

impl UserDefinedLogicalNodeCore for Gather {
    fn name(&self) -> &str {
        "Gather"
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        Vec::new()
    }
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Gather")
    }
    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        if !exprs.is_empty() || inputs.len() != 1 {
            return internal_err!("Gather takes no expressions and exactly one input");
        }
        let input = inputs.swap_remove(0);
        let schema = output_schema(input.schema().as_arrow())?;
        Ok(Self {
            schema: Arc::new(DFSchema::try_from(schema)?),
            input,
        })
    }
    fn necessary_children_exprs(&self, _: &[usize]) -> Option<Vec<Vec<usize>>> {
        // The labels tell the series apart and the times order them, whatever
        // is read above.
        Some(vec![(0..self.input.schema().fields().len()).collect()])
    }
}

#[derive(Debug)]
pub(crate) struct GatherExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
}

impl GatherExec {
    pub(crate) fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(output_schema(&input.schema())?),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            input.properties().boundedness,
        );
        Ok(Self {
            input,
            properties: Arc::new(properties),
        })
    }
}

impl DisplayAs for GatherExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GatherExec")
    }
}

impl ExecutionPlan for GatherExec {
    fn name(&self) -> &str {
        "GatherExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("GatherExec takes exactly one child");
        }
        Ok(Arc::new(Self::try_new(children.swap_remove(0))?))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        Ok(Box::pin(self.stream(partition, context)?))
    }
}

impl GatherExec {
    fn stream(&self, partition: usize, context: Arc<TaskContext>) -> Result<GatherStream> {
        if partition != 0 {
            return internal_err!("GatherExec has no partition {partition}");
        }
        let held = MemoryConsumer::new(self.name()).register(context.memory_pool());
        let (table, copy) = (held.new_empty(), held.new_empty());
        let ledger = Arc::new(Mutex::new(Ledger::new(held)));
        // Each partition runs in a task of its own, which ends with the stream.
        let mut rows = RecordBatchReceiverStreamBuilder::new(self.input.schema(), 1);
        for partition in 0..self.input.properties().partitioning.partition_count() {
            let mut input = self.input.execute(partition, Arc::clone(&context))?;
            let (tx, ledger) = (rows.tx(), Arc::clone(&ledger));
            rows.spawn(async move {
                while let Some(batch) = input.next().await.transpose()? {
                    Ledger::of(&ledger).charge(&batch)?;
                    if tx.send(Ok(batch)).await.is_err() {
                        break;
                    }
                }
                Ok(())
            });
        }
        Ok(GatherStream {
            schema: self.schema(),
            batch_size: context.session_config().batch_size().max(1),
            rows: Some(rows.build()),
            held: Held {
                batches: Vec::new(),
                ledger,
            },
            series: Table::default(),
            open: None,
            table,
            copy,
            lent: Vec::new(),
            next: 0,
            work: 0,
            pause: false,
        })
    }
}

/// What the pool is charged for the batches held or on their way.
struct Ledger {
    /// By where they start: how many arrays use them, and their size.
    buffers: HashMap<usize, (usize, usize)>,
    /// What `buffers` itself was charged.
    own: usize,
    reservation: MemoryReservation,
}

/// What a map that never held more than now takes.
fn map_bytes<K, V, S>(map: &HashMap<K, V, S>) -> usize {
    // One slot in eight stays free, and each has a byte beside it.
    map.capacity().div_ceil(7) * 8 * (std::mem::size_of::<(K, V)>() + 1)
}

impl Ledger {
    fn new(reservation: MemoryReservation) -> Self {
        Self {
            buffers: HashMap::new(),
            own: 0,
            reservation,
        }
    }

    /// A panic elsewhere leaves only the numbers behind.
    fn of(ledger: &Mutex<Self>) -> std::sync::MutexGuard<'_, Self> {
        ledger.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn charge(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut new = 0;
        let buffers = &mut self.buffers;
        let headers = each_buffer(batch, &mut |at, size| {
            let (uses, _) = buffers.entry(at).or_insert_with(|| {
                new += size;
                (0, size)
            });
            *uses += 1;
        });
        // It never gets smaller, though what was removed can count as taken.
        let own = map_bytes(&self.buffers).max(self.own);
        let more = own - std::mem::replace(&mut self.own, own);
        // On failure the query ends, and the ledger with it.
        self.reservation.try_grow(new + headers + more)
    }

    fn release(&mut self, batch: RecordBatch) {
        let mut gone = 0;
        let buffers = &mut self.buffers;
        let headers = each_buffer(&batch, &mut |at, _| {
            if let Some((uses, size)) = buffers.get_mut(&at) {
                *uses -= 1;
                if *uses == 0 {
                    gone += *size;
                    buffers.remove(&at);
                }
            }
        });
        drop(batch);
        self.reservation.shrink(gone + headers);
    }

    /// All batches are gone.
    fn clear(&mut self) {
        self.buffers = HashMap::new();
        self.own = 0;
        self.reservation.free();
    }
}

/// Call `f` with the start and the size of each buffer of the batch. The bytes
/// the arrays take besides.
fn each_buffer(batch: &RecordBatch, f: &mut impl FnMut(usize, usize)) -> usize {
    fn walk(data: &ArrayData, f: &mut impl FnMut(usize, usize)) -> usize {
        let nulls = data.nulls().map(|n| n.buffer());
        for buffer in data.buffers().iter().chain(nulls) {
            if buffer.capacity() > 0 {
                f(buffer.data_ptr().as_ptr() as usize, buffer.capacity());
            }
        }
        let children = data.child_data().iter().map(|child| walk(child, f));
        std::mem::size_of::<ArrayData>() + children.sum::<usize>()
    }
    let columns = batch.columns().iter();
    columns.map(|column| walk(&column.to_data(), f)).sum()
}

/// Whether the pool is charged by a [`GatherExec`] for what `plan` answers, until
/// `plan` is asked for more. Not for what [`bytes_made_above`] counts.
pub(crate) fn accounts_for(mut plan: &Arc<dyn ExecutionPlan>) -> bool {
    // A projection holds no batch back.
    while let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        plan = projection.input();
    }
    plan.is::<GatherExec>()
}

/// What [`crate::plan`] puts in a batch between [`GatherExec`] and
/// [`crate::series_eval`]: the edges of the block, and the histograms with other
/// hints.
pub(crate) fn bytes_made_above(batch: &RecordBatch) -> usize {
    let edges = [BLOCK_START, BLOCK_END].iter();
    let edges = edges.filter_map(|name| batch.column_by_name(name));
    let histograms = batch.column_by_name(HISTOGRAMS).map(|column| {
        let list = column.as_list::<i32>();
        let histograms = list.values().as_struct().column(1).as_struct();
        list.offsets().inner().inner().capacity() + histograms.column(0).get_array_memory_size()
    });
    edges
        .map(|edge| edge.get_array_memory_size())
        .sum::<usize>()
        + histograms.unwrap_or(0)
}

/// The batch and the row in it.
type Row = (u32, u32);

struct HeldBatch {
    batch: RecordBatch,
    /// Rows that are not out yet, and other uses.
    live: usize,
}

impl HeldBatch {
    fn labels(&self) -> &StructArray {
        self.batch.column(0).as_struct()
    }

    fn floats(&self) -> &ListArray {
        self.batch.column(1).as_list()
    }

    /// Where a sample of the column was found, so there is one.
    fn histograms(&self) -> HistogramsReader<'_> {
        HistogramsReader::of_checked(self.batch.column(2))
    }

    /// Where the samples of a row are, floats and histograms.
    fn row(&self, row: u32) -> [Range<usize>; 2] {
        let row = row as usize;
        let range = |column: &ArrayRef| {
            let offsets = column.as_list::<i32>().value_offsets();
            offsets[row] as usize..offsets[row + 1] as usize
        };
        let columns = self.batch.columns();
        [range(&columns[1]), columns.get(2).map_or(0..0, range)]
    }

    fn times(&self, kind: usize) -> &ScalarBuffer<i64> {
        let list = self.batch.column(1 + kind).as_list::<i32>();
        let times = list.values().as_struct().column(0);
        times.as_primitive::<TimestampMillisecondType>().values()
    }

    /// The first and the last time of a row that has samples.
    fn span(&self, row: u32) -> (i64, i64) {
        let (mut first, mut last) = (i64::MAX, i64::MIN);
        for (kind, range) in self.row(row).into_iter().enumerate() {
            if !range.is_empty() {
                let times = &self.times(kind)[range];
                first = first.min(times[0]);
                last = last.max(times[times.len() - 1]);
            }
        }
        (first, last)
    }

    /// What it costs to copy a row, in floats.
    fn cost(&self, row: u32) -> usize {
        let [floats, histograms] = self.row(row);
        let mut cost = ROW_WORK + floats.len();
        if !histograms.is_empty() {
            cost += histograms_cost(&self.histograms().entries_in(histograms));
        }
        cost
    }
}

fn histograms_cost(entries: &Entries) -> usize {
    entries.samples() * HISTOGRAM_WORK + entries.bytes() / 16
}

/// `None` once all rows are out.
struct Held {
    batches: Vec<Option<HeldBatch>>,
    ledger: Arc<Mutex<Ledger>>,
}

impl Held {
    fn get(&self, batch: u32) -> &HeldBatch {
        let batch = self.batches[batch as usize].as_ref();
        batch.expect("held while a row of it is to come")
    }

    /// So many more uses of the batch have to finish.
    fn keep(&mut self, batch: u32, uses: usize) {
        self.live(batch, |live| live + uses);
    }

    /// So many rows, or other uses, are done. `chunk` has the batch if it was
    /// the last.
    fn finish(&mut self, batch: u32, rows: usize, chunk: &mut Chunk) {
        if self.live(batch, |live| live - rows) == 0 {
            chunk.done.push(batch);
            chunk.work += BATCH_WORK;
        }
    }

    fn live(&mut self, batch: u32, change: impl FnOnce(usize) -> usize) -> usize {
        let held = self.batches[batch as usize].as_mut();
        let held = held.expect("held while in use");
        held.live = change(held.live);
        held.live
    }

    fn release(&mut self, batch: u32) {
        let held = self.batches[batch as usize].take();
        let held = held.expect("released once");
        Ledger::of(&self.ledger).release(held.batch);
    }

    /// Of the slots, of which none is reused.
    fn size(&self) -> usize {
        self.batches.capacity() * std::mem::size_of::<Option<HeldBatch>>()
    }

    /// Nothing is left to go out.
    fn clear(&mut self) {
        self.batches = Vec::new();
        Ledger::of(&self.ledger).clear();
    }
}

/// The rows of a series, in the order they came.
struct SeriesRows {
    first: Row,
    /// Most series have one row.
    more: Vec<Row>,
    /// Another series with the same hash.
    same_hash: Option<u32>,
}

#[derive(Default)]
struct Table {
    /// The last series with a hash.
    by_hash: HashMap<u64, u32, Hashed>,
    series: Vec<SeriesRows>,
    /// Of the `more` lists.
    row_bytes: usize,
}

/// The keys are hashes already.
type Hashed = std::hash::BuildHasherDefault<Identity>;

#[derive(Default)]
struct Identity(u64);

impl std::hash::Hasher for Identity {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }
    fn write_u64(&mut self, hash: u64) {
        self.0 = hash;
    }
}

impl Table {
    fn size(&self) -> usize {
        map_bytes(&self.by_hash)
            + self.series.capacity() * std::mem::size_of::<SeriesRows>()
            + self.row_bytes
    }

    fn add(&mut self, held: &Held, hash: u64, row: Row) -> Result<()> {
        let last = self.by_hash.get(&hash).copied();
        let mut candidate = last;
        while let Some(at) = candidate {
            let series = &mut self.series[at as usize];
            if same_labels(held, series.first, row) {
                let before = series.more.capacity();
                series.more.push(row);
                let rows = series.more.capacity() - before;
                self.row_bytes += rows * std::mem::size_of::<Row>();
                return Ok(());
            }
            candidate = series.same_hash;
        }
        let at = u32::try_from(self.series.len())
            .map_err(|_| internal_datafusion_err!("too many series in a subquery"))?;
        self.series.push(SeriesRows {
            first: row,
            more: Vec::new(),
            same_hash: last,
        });
        self.by_hash.insert(hash, at);
        Ok(())
    }
}

/// The mark is not a label: series that differ in it alone are one.
fn label_columns(labels: &StructArray) -> impl Iterator<Item = &ArrayRef> {
    let columns = labels.fields().iter().zip(labels.columns());
    columns
        .filter(|(field, _)| field.name() != DROP_NAME)
        .map(|(_, column)| column)
}

fn same_labels(held: &Held, a: Row, b: Row) -> bool {
    let (labels_a, labels_b) = (held.get(a.0).labels(), held.get(b.0).labels());
    label_columns(labels_a)
        .zip(label_columns(labels_b))
        .all(|(x, y)| {
            x.as_string_view().value(a.1 as usize) == y.as_string_view().value(b.1 as usize)
        })
}

/// The first and the last time of a row, and the row.
type Timed = ((i64, i64), Row);

/// Rows by time. Sorted a stretch at a time, as one can be too many for a poll,
/// and then read from all stretches at once.
#[derive(Default)]
struct Waiting {
    rows: Vec<Timed>,
    /// The sorted stretches, until all rows are there.
    runs: Vec<Range<usize>>,
    /// The next row of each, the earliest on top, and what the stretch has after
    /// it.
    next: BinaryHeap<Reverse<(Timed, (usize, usize))>>,
}

impl Waiting {
    fn size(&self) -> usize {
        self.rows.capacity() * std::mem::size_of::<Timed>()
            + self.runs.capacity() * std::mem::size_of::<Range<usize>>()
            + self.next.capacity() * std::mem::size_of::<Reverse<(Timed, (usize, usize))>>()
    }

    /// Sort the rows after the last stretch.
    fn sort(&mut self) {
        let start = self.runs.last().map_or(0, |run| run.end);
        let end = self.rows.len();
        if start == end {
            return;
        }
        self.rows[start..].sort_unstable();
        match self.runs.last_mut() {
            Some(last) if self.rows[start - 1] < self.rows[start] => last.end = end,
            _ => self.runs.push(start..end),
        }
    }

    /// All rows are there and sorted.
    fn start(&mut self) {
        let runs = std::mem::take(&mut self.runs).into_iter();
        self.next = runs
            .map(|run| Reverse((self.rows[run.start], (run.start + 1, run.end))))
            .collect();
    }

    fn first(&self) -> Option<&Timed> {
        self.next.peek().map(|Reverse((row, _))| row)
    }

    fn pop(&mut self) -> Option<Timed> {
        let mut top = self.next.peek_mut()?;
        let Reverse((row, (next, end))) = *top;
        if next < end {
            *top = Reverse((self.rows[next], (next + 1, end)));
        } else {
            PeekMut::pop(top);
        }
        Some(row)
    }

    /// As a stretch of its own.
    fn put_back(&mut self, row: Timed) {
        self.next.push(Reverse((row, (0, 0))));
    }
}

/// A series of several rows that is partly out.
struct Open {
    id: u32,
    /// The rows as they came, all but one, and how many of them `waiting` has.
    more: Vec<Row>,
    timed: usize,
    /// The rows of which nothing is out.
    waiting: Waiting,
    /// The row with the first sample, which has the labels. Known once all rows
    /// are in `waiting`, and held until the series is out.
    first: Option<Row>,
    lanes: Lanes,
}

impl Open {
    fn size(&self) -> usize {
        self.more.capacity() * std::mem::size_of::<Row>() + self.waiting.size() + self.lanes.size()
    }

    /// When the next row starts.
    fn next_start(&self) -> Option<i64> {
        self.waiting.first().map(|((first, _), _)| *first)
    }
}

/// What is left of a list that is merged with others.
struct Lane {
    batch: u32,
    kind: usize,
    times: ScalarBuffer<i64>,
    start: usize,
    end: usize,
}

/// The lists being merged.
#[derive(Default)]
struct Lanes {
    /// The time of the next sample of each, the earliest on top, and its place
    /// in `lists`.
    next: BinaryHeap<Reverse<(i64, usize)>>,
    /// Those at the places in `free` are done.
    lists: Vec<Lane>,
    free: Vec<usize>,
}

impl Lanes {
    fn size(&self) -> usize {
        self.next.capacity() * std::mem::size_of::<Reverse<(i64, usize)>>()
            + self.lists.capacity() * std::mem::size_of::<Lane>()
            + self.free.capacity() * std::mem::size_of::<usize>()
    }

    fn add(&mut self, lane: Lane) {
        let time = lane.times[lane.start];
        let at = match self.free.pop() {
            Some(at) => {
                self.lists[at] = lane;
                at
            }
            None => {
                self.lists.push(lane);
                self.lists.len() - 1
            }
        };
        self.next.push(Reverse((time, at)));
    }

    fn done(&mut self, at: usize) {
        self.lists[at].times = ScalarBuffer::default();
        self.free.push(at);
    }
}

/// What the next batch is a copy of.
#[derive(Default)]
struct Chunk {
    /// The labels and the ID of each row.
    rows: Vec<(Row, u64)>,
    /// The samples of both kinds, and how many there are up to the end of each
    /// row.
    runs: [Vec<(u32, Range<usize>)>; 2],
    ends: [Vec<i32>; 2],
    samples: [usize; 2],
    entries: Entries,
    /// Batches of the input that are out with it.
    done: Vec<u32>,
    work: usize,
}

impl Chunk {
    fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn start_row(&mut self, labels: Row, id: u32) {
        self.rows.push((labels, u64::from(id)));
        self.work += ROW_WORK;
    }

    fn end_row(&mut self) {
        for (ends, samples) in self.ends.iter_mut().zip(self.samples) {
            // Far below, as `work` is bounded.
            ends.push(samples as i32);
        }
    }

    fn add(&mut self, held: &HeldBatch, batch: u32, kind: usize, run: Range<usize>) {
        if run.is_empty() {
            return;
        }
        self.samples[kind] += run.len();
        if kind == 0 {
            self.work += run.len();
        } else {
            let entries = held.histograms().entries_in(run.clone());
            self.work += histograms_cost(&entries);
            self.entries = self.entries.plus(entries);
        }
        self.runs[kind].push((batch, run));
    }

    /// What the copy takes with this many labels, and what making it takes.
    fn bytes(&self, labels: usize) -> usize {
        let runs = self.runs[0].capacity() + self.runs[1].capacity();
        // The ends of its lists, twice as the offsets are made from them, and
        // its ID. Then a view for each label, and where to find it.
        let per_row = 4 * std::mem::size_of::<i32>()
            + std::mem::size_of::<u64>()
            + labels * std::mem::size_of::<u128>()
            + std::mem::size_of::<Row>()
            + std::mem::size_of::<(usize, usize)>();
        self.samples[0] * std::mem::size_of::<(i64, f64)>()
            + self.entries.bytes()
            + self.entries.index_bytes()
            + self.rows.len() * per_row
            + self.rows.capacity() * std::mem::size_of::<(Row, u64)>()
            + self.done.capacity() * std::mem::size_of::<u32>()
            + runs * std::mem::size_of::<(u32, Range<usize>)>()
    }
}

struct GatherStream {
    schema: SchemaRef,
    batch_size: usize,
    /// `None` once all rows are held.
    rows: Option<SendableRecordBatchStream>,
    /// Before `held`, which gives back what the lists in here still use.
    open: Option<Open>,
    held: Held,
    series: Table,
    /// For `series`, `open` and the slots of `held`.
    table: MemoryReservation,
    /// For what was made for the batch that is out.
    copy: MemoryReservation,
    /// The batches of the input of which only what went out last is in use.
    lent: Vec<u32>,
    /// The first series that is not out.
    next: usize,
    /// What the last poll did, and whether to yield before the next.
    work: usize,
    pause: bool,
}

impl GatherStream {
    fn take_in(&mut self, batch: RecordBatch) -> Result<()> {
        self.work += batch.num_rows() * ROW_WORK;
        if let Some(column) = batch.columns().get(2) {
            HistogramsReader::try_new(column)
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
        }
        let at = u32::try_from(self.held.batches.len())
            .map_err(|_| internal_datafusion_err!("too many batches in a subquery"))?;
        let mut hashes = vec![0; batch.num_rows()];
        let labels = label_columns(batch.column(0).as_struct());
        create_hashes(labels, &RandomState::default(), &mut hashes)?;
        self.held.batches.push(Some(HeldBatch { batch, live: 0 }));
        let mut live = 0;
        for (row, hash) in (0u32..).zip(hashes) {
            if self.held.get(at).row(row).iter().all(Range::is_empty) {
                continue;
            }
            live += 1;
            self.series.add(&self.held, hash, (at, row))?;
        }
        self.held.keep(at, live);
        if live == 0 {
            self.held.release(at);
        }
        self.charge_table()
    }

    /// Pending where there was too much to do before the first sample.
    fn give_out(&mut self) -> Result<Poll<Option<RecordBatch>>> {
        self.copy.free();
        // No more of them than one poll is done with, so this is bounded too.
        for batch in std::mem::take(&mut self.lent) {
            self.held.release(batch);
        }
        let mut chunk = Chunk::default();
        let slice = self.fill(&mut chunk)?;
        self.work += chunk.work;
        let out = match slice {
            Some(slice) => Poll::Ready(Some(slice)),
            None if !chunk.is_empty() => Poll::Ready(Some(self.copy_out(&chunk)?)),
            None if self.open.is_some() => Poll::Pending,
            None => {
                self.series = Table::default();
                chunk.done.clear();
                self.held.clear();
                Poll::Ready(None)
            }
        };
        // The labels of a copy are in the buffers of these.
        self.lent.append(&mut chunk.done);
        self.charge_table()?;
        Ok(out)
    }

    /// Rows of the batch go out as they are, so it stays until more is asked for.
    fn lend(&mut self, batch: u32, rows: usize) {
        if self.held.live(batch, |live| live - rows) == 0 {
            self.lent.push(batch);
        }
    }

    fn charge_table(&mut self) -> Result<()> {
        let open = self.open.as_ref().map_or(0, Open::size);
        self.table
            .try_resize(self.held.size() + self.series.size() + open)
    }

    /// Choose what goes out next: a slice of the input, or else `chunk`.
    fn fill(&mut self, chunk: &mut Chunk) -> Result<Option<RecordBatch>> {
        while chunk.work < WORK && chunk.rows.len() < self.batch_size {
            if self.open.is_some() {
                if let Some(slice) = self.continue_series(chunk)? {
                    return Ok(Some(slice));
                }
                if self.open.is_some() {
                    break;
                }
                continue;
            }
            let Some(series) = self.series.series.get_mut(self.next) else {
                break;
            };
            if series.more.is_empty() {
                let (rows, cost) = self.run();
                let (batch, row) = self.series.series[self.next].first;
                if cost >= SLICE {
                    if !chunk.is_empty() {
                        break;
                    }
                    return self.slice(batch, row, rows).map(Some);
                }
                for row in row..row + rows as u32 {
                    chunk.start_row((batch, row), self.next as u32);
                    let held = self.held.get(batch);
                    for (kind, run) in held.row(row).into_iter().enumerate() {
                        chunk.add(held, batch, kind, run);
                    }
                    chunk.end_row();
                    self.next += 1;
                }
                self.held.finish(batch, rows, chunk);
            } else {
                let more = std::mem::take(&mut series.more);
                let first = series.first;
                self.series.row_bytes -= more.capacity() * std::mem::size_of::<Row>();
                self.open(first, more)?;
                self.next += 1;
            }
        }
        Ok(None)
    }

    /// The series from the next one on that are one row each and follow each
    /// other in one batch: how many, and what they cost to copy.
    fn run(&self) -> (usize, usize) {
        let series = &self.series.series[self.next..];
        let (batch, first) = series[0].first;
        let held = self.held.get(batch);
        let (mut rows, mut cost) = (0, 0);
        for next in series.iter().take(self.batch_size) {
            if !next.more.is_empty() || next.first != (batch, first + rows as u32) {
                break;
            }
            cost += held.cost(next.first.1);
            rows += 1;
        }
        (rows, cost)
    }

    /// `rows` series that are a row each, as they are.
    fn slice(&mut self, batch: u32, row: u32, rows: usize) -> Result<RecordBatch> {
        self.work += rows * ROW_WORK;
        self.copy.try_grow(rows * std::mem::size_of::<u64>())?;
        let slice = self.held.get(batch).batch.slice(row as usize, rows);
        self.lend(batch, rows);
        let first = self.next as u64;
        self.next += rows;
        let mut columns = slice.columns().to_vec();
        let ids = UInt64Array::from_iter_values(first..first + rows as u64);
        columns.push(Arc::new(ids));
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }

    fn open(&mut self, first: Row, more: Vec<Row>) -> Result<()> {
        let rows = more.len() + 1;
        let mut open = Open {
            id: self.next as u32,
            more,
            timed: 0,
            waiting: Waiting::default(),
            first: None,
            lanes: Lanes::default(),
        };
        let bytes = rows * std::mem::size_of::<Timed>();
        self.table
            .try_resize(self.held.size() + self.series.size() + open.size() + bytes)?;
        open.waiting.rows.reserve_exact(rows);
        open.waiting.rows.push(self.timed(first));
        self.open = Some(open);
        Ok(())
    }

    fn timed(&self, row: Row) -> Timed {
        (self.held.get(row.0).span(row.1), row)
    }

    /// Add the open series to `chunk`, as far as there is room. A long row is
    /// a batch of its own, for which the chunk has to be out first.
    fn continue_series(&mut self, chunk: &mut Chunk) -> Result<Option<RecordBatch>> {
        let mut open = self.open.take().expect("a series is open");
        while let Some(row) = open.more.get(open.timed) {
            if chunk.work >= WORK {
                open.waiting.sort();
                self.open = Some(open);
                return Ok(None);
            }
            open.waiting.rows.push(self.timed(*row));
            open.timed += 1;
            chunk.work += ROW_WORK;
        }
        let first = *open.first.get_or_insert_with(|| {
            open.more = Vec::new();
            open.timed = 0;
            open.waiting.sort();
            open.waiting.start();
            let (_, first) = open.waiting.first().expect("a series has rows");
            // Until the series is out, for its labels.
            self.held.keep(first.0, 1);
            *first
        });
        let mut in_row = false;
        while chunk.work < WORK {
            if open.lanes.next.is_empty() {
                let Some(next) = open.waiting.pop() else {
                    if in_row {
                        chunk.end_row();
                    }
                    self.held.finish(first.0, 1, chunk);
                    return Ok(None);
                };
                let ((_, end), row) = next;
                if open.next_start().is_some_and(|start| start <= end) {
                    self.merge_row(&mut open, row, chunk);
                    continue;
                }
                let (batch, at) = row;
                let held = self.held.get(batch);
                if held.cost(at) >= SLICE {
                    if !chunk.is_empty() {
                        open.waiting.put_back(next);
                        break;
                    }
                    let slice = held.batch.slice(at as usize, 1);
                    let bytes = slice.num_columns() * std::mem::size_of::<ArrayRef>()
                        + held.labels().num_columns() * std::mem::size_of::<u128>()
                        + std::mem::size_of::<u64>();
                    self.copy.try_grow(bytes)?;
                    let labels = held_labels(&self.held, &self.schema, &[first], &self.copy)?;
                    let mut columns = slice.columns().to_vec();
                    columns[0] = Arc::new(labels);
                    columns.push(Arc::new(UInt64Array::from(vec![u64::from(open.id)])));
                    chunk.work += ROW_WORK;
                    self.lend(batch, 1);
                    self.open = Some(open);
                    let schema = Arc::clone(&self.schema);
                    return Ok(Some(RecordBatch::try_new(schema, columns)?));
                }
                if !in_row {
                    chunk.start_row(first, open.id);
                    in_row = true;
                }
                for (kind, run) in held.row(at).into_iter().enumerate() {
                    chunk.add(held, batch, kind, run);
                }
                chunk.work += ORDER_WORK;
                self.held.finish(batch, 1, chunk);
                continue;
            }
            if !in_row {
                chunk.start_row(first, open.id);
                in_row = true;
            }
            self.merge(&mut open, chunk)?;
        }
        if in_row {
            chunk.end_row();
        }
        self.open = Some(open);
        Ok(None)
    }

    /// Have the lists of a row merged with those that are.
    fn merge_row(&mut self, open: &mut Open, (batch, row): Row, chunk: &mut Chunk) {
        chunk.work += ORDER_WORK;
        let held = self.held.get(batch);
        let mut lists = 0;
        for (kind, Range { start, end }) in held.row(row).into_iter().enumerate() {
            if start < end {
                lists += 1;
                let times = held.times(kind).clone();
                open.lanes.add(Lane {
                    batch,
                    kind,
                    times,
                    start,
                    end,
                });
            }
        }
        // Each list lets go of the batch, where a row does otherwise.
        self.held.keep(batch, lists - 1);
    }

    fn merge(&mut self, open: &mut Open, chunk: &mut Chunk) -> Result<()> {
        while chunk.work < WORK {
            let Some(Reverse((time, at))) = open.lanes.next.peek().copied() else {
                break;
            };
            if open.next_start().is_some_and(|start| start <= time) {
                let (_, row) = open.waiting.pop().expect("it has a start");
                self.merge_row(open, row, chunk);
                continue;
            }
            open.lanes.next.pop();
            let other = open.lanes.next.peek();
            let other = other.map_or(i64::MAX, |Reverse((time, _))| *time);
            if time == other {
                return Err(DataFusionError::Execution(SAME_LABELSET.into()));
            }
            let before = open.next_start().map_or(other, |start| start.min(other));
            let lane = &mut open.lanes.lists[at];
            let most = match lane.kind {
                0 => WORK - chunk.work,
                _ => HISTOGRAM_RUN,
            };
            let run = &lane.times[lane.start..lane.end.min(lane.start + most)];
            let len = match run.last() {
                Some(last) if *last < before => run.len(),
                _ => run.iter().take_while(|t| **t < before).count(),
            };
            let held = self.held.get(lane.batch);
            chunk.add(held, lane.batch, lane.kind, lane.start..lane.start + len);
            // Going from one list to the other costs more than the sample.
            chunk.work += 1;
            lane.start += len;
            if lane.start < lane.end {
                let next = lane.times[lane.start];
                open.lanes.next.push(Reverse((next, at)));
            } else {
                self.held.finish(lane.batch, 1, chunk);
                open.lanes.done(at);
            }
        }
        Ok(())
    }

    fn copy_out(&mut self, chunk: &Chunk) -> Result<RecordBatch> {
        let DataType::Struct(labels) = self.schema.field(0).data_type() else {
            return internal_err!("the labels are not a struct");
        };
        self.copy.try_grow(chunk.bytes(labels.len()))?;
        let labels: Vec<_> = chunk.rows.iter().map(|(labels, _)| *labels).collect();
        let labels = held_labels(&self.held, &self.schema, &labels, &self.copy)?;
        let mut columns: Vec<ArrayRef> = vec![Arc::new(labels), self.copy_floats(chunk)?];
        if self.schema.fields().len() > 3 {
            columns.push(self.copy_histograms(chunk)?);
        }
        let ids = chunk.rows.iter().map(|(_, id)| *id);
        columns.push(Arc::new(UInt64Array::from_iter_values(ids)));
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }

    fn copy_floats(&self, chunk: &Chunk) -> Result<ArrayRef> {
        let mut ts = Vec::with_capacity(chunk.samples[0]);
        let mut vs = Vec::with_capacity(chunk.samples[0]);
        let mut sources = Sources::default();
        let mut slices = Vec::new();
        for (batch, run) in &chunk.runs[0] {
            let source = sources.of(*batch);
            if source == slices.len() {
                let samples = self.held.get(*batch).floats().values().as_struct();
                slices.push(series::sample_slices(samples));
            }
            let (run_ts, run_vs) = slices[source];
            ts.extend_from_slice(&run_ts[run.clone()]);
            vs.extend_from_slice(&run_vs[run.clone()]);
        }
        let samples = StructArray::try_new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts)),
                Arc::new(Float64Array::from(vs)),
            ],
            None,
        )?;
        list(series::samples_type(), &chunk.ends[0], Arc::new(samples))
    }

    fn copy_histograms(&self, chunk: &Chunk) -> Result<ArrayRef> {
        let mut sources = Sources::default();
        let mut indices = Vec::with_capacity(chunk.samples[1]);
        for (batch, run) in &chunk.runs[1] {
            let source = sources.of(*batch);
            indices.extend(run.clone().map(|i| (source, i)));
        }
        let values: Vec<&dyn Array> = sources
            .batches
            .iter()
            .map(|batch| self.held.get(*batch).batch.column(2))
            .map(|column| column.as_list::<i32>().values().as_ref())
            .collect();
        let DataType::List(item) = histograms_type() else {
            return internal_err!("the histograms are not a list");
        };
        let histograms = match indices.is_empty() {
            true => new_empty_array(item.data_type()),
            false => interleave(&values, &indices)?,
        };
        list(histograms_type(), &chunk.ends[1], histograms)
    }
}

fn list(of: DataType, ends: &[i32], values: ArrayRef) -> Result<ArrayRef> {
    let DataType::List(item) = of else {
        return internal_err!("the samples are not a list");
    };
    let offsets: Vec<_> = std::iter::once(0).chain(ends.iter().copied()).collect();
    let offsets = OffsetBuffer::new(offsets.into());
    Ok(Arc::new(ListArray::try_new(item, offsets, values, None)?))
}

/// The batches a copy reads, numbered for `interleave`.
#[derive(Default)]
struct Sources {
    batches: Vec<u32>,
    numbers: HashMap<u32, usize>,
}

impl Sources {
    fn of(&mut self, batch: u32) -> usize {
        // The last few are looked for first, as lists take turns.
        let mut last = self.batches.iter().rev().take(4);
        if let Some(back) = last.position(|b| *b == batch) {
            return self.batches.len() - 1 - back;
        }
        *self.numbers.entry(batch).or_insert_with(|| {
            self.batches.push(batch);
            self.batches.len() - 1
        })
    }
}

/// The labels of `rows`. `copy` is charged for what [`interleave`] needs besides
/// the views: each batch can have buffers of its own, of which the answer has the
/// handles.
fn held_labels(
    held: &Held,
    schema: &Schema,
    rows: &[Row],
    copy: &MemoryReservation,
) -> Result<StructArray> {
    let DataType::Struct(fields) = schema.field(0).data_type() else {
        return internal_err!("the labels are not a struct");
    };
    if fields.is_empty() {
        return Ok(StructArray::new_empty_fields(rows.len(), None));
    }
    let mut sources = Sources::default();
    let indices: Vec<_> = rows
        .iter()
        .map(|(batch, row)| (sources.of(*batch), *row as usize))
        .collect();
    let (mut handles, mut most) = (0, 0);
    for column in 0..fields.len() {
        let batches = sources.batches.iter();
        let labels = batches.map(|batch| held.get(*batch).labels().column(column));
        let buffers = labels.map(|labels| labels.as_string_view().data_buffers().len());
        let buffers = buffers.sum::<usize>();
        handles += buffers;
        most = buffers.max(most);
    }
    // A column is made at a time, from a list of the handles that grows, a map of
    // them by address, and their new places.
    let handle = std::mem::size_of::<Buffer>();
    let entry = std::mem::size_of::<((*const u8, usize), u32)>();
    let scratch = most * (2 * handle + 2 * entry + std::mem::size_of::<u32>());
    copy.try_grow(handles * handle + scratch)?;
    let columns = (0..fields.len()).map(|column| {
        let values: Vec<&dyn Array> = sources
            .batches
            .iter()
            .map(|batch| held.get(*batch).labels().column(column).as_ref())
            .collect();
        Ok(interleave(&values, &indices)?)
    });
    let columns = columns.collect::<Result<Vec<_>>>()?;
    Ok(StructArray::try_new(fields.clone(), columns, None)?)
}

impl GatherStream {
    /// Let go of everything, and have nothing more to give out.
    fn fail(&mut self) {
        self.rows = None;
        self.open = None;
        self.series = Table::default();
        self.lent = Vec::new();
        self.held.batches = Vec::new();
        self.table.free();
        self.copy.free();
        // The tasks that read the input can charge the old one until they are gone,
        // and it goes with the last of them.
        let reservation = self.table.new_empty();
        self.held.ledger = Arc::new(Mutex::new(Ledger::new(reservation)));
    }

    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<RecordBatch>>> {
        // Only a reader that asks again without a pause gets here twice.
        self.work = 0;
        if std::mem::take(&mut self.pause) {
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        while let Some(rows) = &mut self.rows {
            match ready!(rows.poll_next_unpin(cx)).transpose()? {
                None => self.rows = None,
                Some(batch) => {
                    self.take_in(batch)?;
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
            }
        }
        match self.give_out()? {
            Poll::Pending => {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
            Poll::Ready(out) => {
                self.pause = true;
                Poll::Ready(out.map(Ok))
            }
        }
    }
}

impl Stream for GatherStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let polled = self.poll(cx);
        if let Poll::Ready(Some(Err(_))) = polled {
            self.fail();
        }
        polled
    }
}

impl RecordBatchStream for GatherStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    use datafusion::arrow::array::{ByteView, PrimitiveArray, StringViewArray, UInt32Array};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion::prelude::SessionConfig;
    use promql_model::histogram::FloatHistogram;

    use super::*;
    use crate::histogram::{histograms_at, HistogramsBuilder};
    use crate::series::{Series, ONE_BLOCK};

    /// A row: the labels, and the times of its floats and its histograms. The
    /// value of a sample is its time.
    type Given = (&'static [(&'static str, &'static str)], Vec<i64>, Vec<i64>);

    fn batch(rows: &[Given], histograms: bool) -> RecordBatch {
        let names = [DROP_NAME, "a", "b"].map(str::to_owned);
        let one = |(labels, ts, _): &Given| {
            let values = ts.iter().map(|t| *t as f64).collect();
            Series::new(labels, ts.clone(), values).unwrap()
        };
        // One at a time, as a label set can come twice.
        let parts = rows.iter().map(|row| {
            let batch = series::encode(&names, &[one(row)], ONE_BLOCK).unwrap();
            batch.project(&[0, 1]).unwrap()
        });
        let parts: Vec<_> = parts.collect();
        let floats =
            datafusion::arrow::compute::concat_batches(&parts[0].schema(), &parts).unwrap();
        if !histograms {
            return floats;
        }
        let mut builder = HistogramsBuilder::default();
        for (_, _, ts) in rows {
            for t in ts {
                let h = FloatHistogram {
                    count: *t as f64,
                    positive_buckets: vec![1.0; 8],
                    positive_spans: vec![promql_model::histogram::Span {
                        offset: 0,
                        length: 8,
                    }],
                    ..FloatHistogram::default()
                };
                builder.push(*t, &h);
            }
            builder.finish_row();
        }
        let mut fields = floats.schema().fields().to_vec();
        fields.push(Arc::new(Field::new(HISTOGRAMS, histograms_type(), false)));
        let mut columns = floats.columns().to_vec();
        columns.push(Arc::new(builder.finish()));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    struct Run {
        stream: GatherStream,
        pool: Arc<dyn MemoryPool>,
    }

    fn run(partitions: &[Vec<RecordBatch>], batch_size: usize, limit: usize) -> Run {
        let schema = partitions[0][0].schema();
        let input = MemorySourceConfig::try_new_exec(partitions, schema, None).unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let runtime = RuntimeEnvBuilder::new().with_memory_pool(Arc::clone(&pool));
        let context = TaskContext::default()
            .with_runtime(runtime.build_arc().unwrap())
            .with_session_config(SessionConfig::new().with_batch_size(batch_size));
        let exec = GatherExec::try_new(input).unwrap();
        let stream = exec.stream(0, Arc::new(context)).unwrap();
        Run { stream, pool }
    }

    type Answer = BTreeMap<Vec<String>, (Vec<i64>, Vec<i64>)>;

    /// The samples by label set. A series is one stretch of rows, and its times
    /// ascend over all of them.
    fn read(batches: &[RecordBatch]) -> Answer {
        let mut out = Answer::new();
        let mut open = None;
        for batch in batches {
            let ids = batch.column_by_name(SERIES_ID).unwrap();
            let ids = ids.as_primitive::<datafusion::arrow::datatypes::UInt64Type>();
            let labels = batch.column(0).as_struct();
            let samples = batch.column(1).as_list::<i32>();
            for row in 0..batch.num_rows() {
                let labels = labels.columns().iter();
                let labels: Vec<_> = labels
                    .map(|c| c.as_string_view().value(row).to_owned())
                    .collect();
                if open != Some(ids.value(row)) {
                    assert!(!out.contains_key(&labels), "{labels:?} comes back");
                    open = Some(ids.value(row));
                }
                let (floats, histograms) = out.entry(labels).or_default();
                let list = samples.value(row);
                let (ts, vs) = series::sample_slices(list.as_struct());
                assert!(ts.iter().zip(vs).all(|(t, v)| *t as f64 == *v));
                let last = floats.last().max(histograms.last()).copied();
                assert!(last.is_none_or(|last| ts.iter().all(|t| *t > last)));
                floats.extend(ts);
                if let Some(column) = batch.column_by_name(HISTOGRAMS) {
                    for (t, h) in histograms_at(column, row).unwrap() {
                        assert_eq!(h.count, t as f64);
                        assert!(last.is_none_or(|last| t > last));
                        histograms.push(t);
                    }
                }
                assert!(floats.is_sorted() && histograms.is_sorted());
            }
        }
        out
    }

    async fn collect(mut run: Run) -> Result<Vec<RecordBatch>> {
        let mut out = Vec::new();
        while let Some(batch) = run.stream.next().await {
            out.push(batch?);
        }
        assert_eq!(run.pool.reserved(), 0);
        Ok(out)
    }

    const A: &[(&str, &str)] = &[("a", "1")];
    const B: &[(&str, &str)] = &[("b", "1")];
    const B_MARKED: &[(&str, &str)] = &[(DROP_NAME, "1"), ("b", "1")];
    const NONE: &[(&str, &str)] = &[];

    #[tokio::test]
    async fn a_series_is_its_rows_by_time_under_the_labels_of_the_first() {
        let long = |from: i64| (0..5000).map(|t| from + 2 * t).collect::<Vec<_>>();
        let batches = [
            batch(
                &[
                    (A, vec![40], vec![41]),
                    (B, vec![5, 9], vec![]),
                    (NONE, vec![], vec![]),
                ],
                true,
            ),
            batch(
                &[
                    (A, vec![1, 2], vec![]),
                    (B_MARKED, vec![4], vec![7, 12]),
                    (NONE, vec![], vec![3]),
                ],
                true,
            ),
            // Apart, long enough to go on as they are; then two that overlap.
            batch(
                &[
                    (A, long(100), vec![]),
                    (B, long(100_000), vec![]),
                    (B_MARKED, vec![], long(100_001)),
                ],
                true,
            ),
        ];
        let want = Answer::from([
            (
                vec![String::new(), "1".into(), String::new()],
                ([vec![1, 2, 40], long(100)].concat(), vec![41]),
            ),
            (
                vec!["1".into(), String::new(), "1".into()],
                (
                    [vec![4, 5, 9], long(100_000)].concat(),
                    [vec![7, 12], long(100_001)].concat(),
                ),
            ),
            (vec![String::new(); 3], (vec![], vec![3])),
        ]);
        for batch_size in [1, 2, 8192] {
            let one = [batches.to_vec()];
            let several = batches.clone().map(|batch| vec![batch]);
            for partitions in [&one[..], &several[..]] {
                let out = collect(run(partitions, batch_size, usize::MAX)).await;
                assert_eq!(read(&out.unwrap()), want, "{batch_size}");
            }
        }
    }

    #[tokio::test]
    async fn a_time_two_rows_share_is_an_error_whatever_the_kinds() {
        for (x, y) in [
            ((A, vec![1, 5], vec![]), (A, vec![5], vec![])),
            ((A, vec![1, 5], vec![]), (A, vec![], vec![3, 5])),
            ((A, vec![], vec![2]), (A, vec![1, 2, 3], vec![])),
        ] {
            let batches = [batch(&[x], true), batch(&[y], true)];
            let out = collect(run(&[batches.to_vec()], 8192, usize::MAX)).await;
            assert!(out.unwrap_err().to_string().contains(SAME_LABELSET));
        }
    }

    /// Without an executor: what one poll does is all that a cancelled query
    /// still does.
    #[test]
    fn a_poll_does_a_bounded_amount_of_work_and_a_drop_ends_it() {
        const STEPS: i64 = 300_000;
        let every = |n: i64, from: i64| (from..STEPS).step_by(n as usize).collect::<Vec<_>>();
        let few = |ts: Vec<i64>| ts.into_iter().step_by(16).collect::<Vec<_>>();
        // Rows of 4000 floats or 250 histograms are too short to go on alone.
        let short = |kind: usize| {
            let rows = (0..75).map(|i| {
                let ts: Vec<_> = (0..4000).map(|t| i * 4000 + t).collect();
                match kind {
                    0 => (A, ts, vec![]),
                    _ => (A, vec![], few(ts)),
                }
            });
            rows.collect::<Vec<Given>>()
        };
        let cases: [(&str, Vec<Given>); 5] = [
            ("floats, a row after the other", short(0)),
            ("histograms, a row after the other", short(1)),
            (
                "floats, two rows at once",
                vec![(A, every(2, 0), vec![]), (A, every(2, 1), vec![])],
            ),
            (
                "histograms, two rows at once",
                vec![(A, vec![], few(every(2, 0))), (A, vec![], few(every(2, 1)))],
            ),
            (
                "both, two rows at once",
                vec![(A, every(2, 0), vec![]), (A, vec![], few(every(2, 1)))],
            ),
        ];
        let runtime = tokio::runtime::Runtime::new().unwrap();
        for (case, rows) in cases {
            let input = batch(&rows, true);
            let samples: usize = rows.iter().map(|(_, f, h)| f.len() + h.len()).sum();
            for drop_after in [usize::MAX, 2] {
                let _guard = runtime.enter();
                let Run { mut stream, pool } = run(&[vec![input.clone()]], 8192, usize::MAX);
                let mut cx = Context::from_waker(std::task::Waker::noop());
                let (mut read, mut worked, mut out) = (0, 0, 0);
                while out < drop_after {
                    let polled = Pin::new(&mut stream).poll_next(&mut cx);
                    assert!(stream.work <= WORK + SLICE, "{case}: {}", stream.work);
                    worked += usize::from(stream.work > 0);
                    match polled {
                        Poll::Pending => std::thread::yield_now(),
                        Poll::Ready(None) => break,
                        Poll::Ready(Some(batch)) => {
                            let batch = batch.unwrap();
                            for list in [1, 2].map(|c| batch.column(c).as_list::<i32>()) {
                                let offsets = list.value_offsets();
                                read += (offsets[offsets.len() - 1] - offsets[0]) as usize;
                            }
                            out += 1;
                            // Never two in a row without a yield.
                            let next = Pin::new(&mut stream).poll_next(&mut cx);
                            assert!(next.is_pending() && stream.work == 0, "{case}");
                        }
                    }
                }
                if drop_after == usize::MAX {
                    assert_eq!(read, samples, "{case}");
                    assert!(worked > 4, "{case}: {worked} polls");
                } else {
                    assert!(read < samples, "{case}: all is out already");
                    assert!(pool.reserved() > input.get_array_memory_size() / 2);
                }
                drop(stream);
                assert_eq!(pool.reserved(), 0, "{case}");
            }
        }
    }

    /// An aggregation answers with slices of one large batch.
    #[tokio::test]
    async fn slices_of_one_batch_are_charged_once() {
        let rows: Vec<Given> = [A, B, NONE]
            .map(|l| (l, (0..50_000).collect(), vec![]))
            .into();
        let whole = batch(&rows, false);
        let size = whole.get_array_memory_size();
        let slices: Vec<_> = (0..3).map(|row| whole.slice(row, 1)).collect();
        let out = collect(run(std::slice::from_ref(&slices), 8192, size * 5 / 4)).await;
        assert_eq!(read(&out.unwrap()).len(), 3);
        let error = collect(run(&[slices], 8192, size / 2)).await.unwrap_err();
        assert!(matches!(
            error.find_root(),
            DataFusionError::ResourcesExhausted(_)
        ));
    }

    /// The label set `{}`, whose struct has no fields.
    #[tokio::test]
    async fn rows_without_labels_are_one_series() {
        let row = |t: i64| {
            let one = Series::new(&[], vec![t], vec![t as f64]).unwrap();
            let batch = series::encode(&[], &[one], ONE_BLOCK).unwrap();
            batch.project(&[0, 1]).unwrap()
        };
        let out = collect(run(&[vec![row(2), row(1)]], 8192, usize::MAX)).await;
        let want = Answer::from([(vec![], (vec![1, 2], vec![]))]);
        assert_eq!(read(&out.unwrap()), want);
    }

    /// Rows of floats of one series, the value of each its time.
    fn rows_of(rows: &[Vec<i64>], labels: usize) -> Vec<RecordBatch> {
        let fields =
            (0..labels).map(|i| Field::new(format!("{i:03}"), series::label_type(), false));
        let fields: datafusion::arrow::datatypes::Fields = fields.collect();
        let batches = rows.chunks(8192).map(|rows| {
            let label: ArrayRef = Arc::new(StringViewArray::from(vec!["1"; rows.len()]));
            let labels = vec![label; labels];
            let labels = StructArray::try_new(fields.clone(), labels, None).unwrap();
            let ts: Vec<_> = rows.iter().flatten().copied().collect();
            let vs: Vec<_> = ts.iter().map(|t| *t as f64).collect();
            let mut ends = vec![];
            for row in rows {
                ends.push(ends.last().copied().unwrap_or(0) + row.len() as i32);
            }
            let samples = StructArray::try_new(
                series::sample_fields(),
                vec![
                    Arc::new(TimestampMillisecondArray::from(ts)),
                    Arc::new(Float64Array::from(vs)),
                ],
                None,
            );
            let samples = list(series::samples_type(), &ends, Arc::new(samples.unwrap()));
            let schema = Schema::new(vec![
                Field::new(LABELS, labels.data_type().clone(), false),
                Field::new(SAMPLES, series::samples_type(), false),
            ]);
            RecordBatch::try_new(Arc::new(schema), vec![Arc::new(labels), samples.unwrap()])
                .unwrap()
        });
        batches.collect()
    }

    /// A source can answer a series with a row for each sample.
    #[test]
    fn a_poll_does_a_bounded_amount_of_work_however_many_rows_a_series_has() {
        const MANY: i64 = 1_000_000;
        const LISTS: i64 = 100_000;
        let cases: [(&str, Vec<Vec<i64>>); 4] = [
            ("in order", (0..MANY).map(|i| vec![i]).collect()),
            (
                "in no order",
                (0..MANY).map(|i| vec![i * 7919 % MANY]).collect(),
            ),
            (
                "each with the next",
                (0..LISTS).map(|i| vec![2 * i, 2 * i + 3]).collect(),
            ),
            (
                "all at once",
                (0..LISTS).map(|i| vec![i, LISTS + i]).collect(),
            ),
        ];
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        for (case, rows) in cases {
            let samples: usize = rows.iter().map(Vec::len).sum();
            let Run { mut stream, pool } = run(&[rows_of(&rows, 1)], 8192, usize::MAX);
            let mut cx = Context::from_waker(std::task::Waker::noop());
            let mut read = Vec::with_capacity(samples);
            loop {
                let polled = Pin::new(&mut stream).poll_next(&mut cx);
                assert!(stream.work <= WORK + SLICE, "{case}: {}", stream.work);
                match polled {
                    Poll::Pending => std::thread::yield_now(),
                    Poll::Ready(None) => break,
                    Poll::Ready(Some(batch)) => {
                        let batch = batch.unwrap();
                        let samples = batch.column(1).as_list::<i32>().values().as_struct();
                        read.extend_from_slice(series::sample_slices(samples).0);
                    }
                }
            }
            read.dedup();
            assert!(read.len() == samples && read.is_sorted(), "{case}");
            assert_eq!(pool.reserved(), 0, "{case}");
        }
    }

    /// How many samples each series of `input` has up to `end`, as [`crate::plan`]
    /// plans it.
    fn evaluated(input: Arc<dyn ExecutionPlan>, end: i64) -> Arc<dyn ExecutionPlan> {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(GatherExec::try_new(input).unwrap());
        let column = |name: &str| {
            let schema = plan.schema();
            (
                datafusion::physical_expr::expressions::col(name, &schema).unwrap(),
                name.to_owned(),
            )
        };
        let edge = |at: i64, name: &str| {
            let at = datafusion::common::ScalarValue::TimestampMillisecond(Some(at), None);
            (
                datafusion::physical_expr::expressions::lit(at),
                name.to_owned(),
            )
        };
        let columns = [
            column(LABELS),
            column(SAMPLES),
            edge(i64::MIN, BLOCK_START),
            edge(i64::MAX, BLOCK_END),
            column(SERIES_ID),
        ];
        let plan = ProjectionExec::try_new(columns, Arc::clone(&plan)).unwrap();
        let grid = crate::params::Params {
            start_ms: end,
            end_ms: end,
            step_ms: 1,
            window_ms: end + 1,
            offset_ms: 0,
            at_ms: None,
            reach: crate::params::Reach::NONE,
        };
        let count = crate::range::RangeOp::Func(crate::range::Func::CountOverTime);
        let kernel = crate::buffer::Kernel::Range(count);
        let plan = crate::series_eval::exec::SeriesEvalExec::try_new(Arc::new(plan), kernel, grid)
            .unwrap();
        Arc::new(plan)
    }

    /// The evaluator reads slices of batches that are held for their other rows.
    /// What it reads is charged once, and as long as it is there.
    #[tokio::test]
    async fn a_batch_is_not_charged_again_by_the_evaluator() {
        const SERIES: usize = 64;
        const STEPS: i64 = 8192;
        let half = |half: i64| {
            let ts: Vec<_> = (0..STEPS).map(|t| half * STEPS + t).collect();
            let names = [String::from("a")];
            let label = (0..SERIES).map(|i| format!("{i:02}"));
            let series = label.map(|a| {
                let vs = ts.iter().map(|t| *t as f64).collect();
                Series::new(&[("a", &a)], ts.clone(), vs).unwrap()
            });
            let batch = series::encode(&names, &series.collect::<Vec<_>>(), ONE_BLOCK).unwrap();
            batch.project(&[0, 1]).unwrap()
        };
        let batches = [half(0), half(1)];
        let size: usize = batches.iter().map(|b| b.get_array_memory_size()).sum();
        assert!((16 << 20..17 << 20).contains(&size), "{size}");
        let input =
            MemorySourceConfig::try_new_exec(&[batches.to_vec()], batches[0].schema(), None);
        let end = 2 * STEPS;
        let plan = evaluated(input.unwrap(), end);
        for (limit, enough) in [(20 << 20, true), (12 << 20, false)] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let runtime = RuntimeEnvBuilder::new().with_memory_pool(Arc::clone(&pool));
            let context = TaskContext::default().with_runtime(runtime.build_arc().unwrap());
            let plan =
                datafusion::physical_plan::execution_plan::reset_plan_states(Arc::clone(&plan));
            let out = datafusion::physical_plan::collect(plan.unwrap(), Arc::new(context)).await;
            match out {
                Ok(out) => {
                    let out = series::decode(&out).unwrap();
                    assert!(enough && out.len() == SERIES);
                    assert!(out.iter().all(|s| s.values() == [end as f64]));
                }
                Err(e) => assert!(!enough, "{e}"),
            }
            assert_eq!(pool.reserved(), 0);
        }
    }

    /// The reader has the last slice, and the batch behind it, until it asks for
    /// more.
    #[tokio::test]
    async fn a_batch_stays_charged_while_a_slice_of_it_is_out() {
        let long = |from: i64| (from..from + 50_000).collect::<Vec<_>>();
        // As a series of one row, and as two rows of one series.
        for rows in [
            vec![(A, long(0), vec![])],
            vec![(A, long(0), vec![]), (A, long(50_000), vec![])],
        ] {
            let slices = rows.len();
            let whole = batch(&rows, false);
            let size = whole.get_array_memory_size();
            let Run { mut stream, pool } = run(&[vec![whole]], 8192, usize::MAX);
            for _ in 0..slices {
                let slice = stream.next().await.unwrap().unwrap();
                assert!(pool.reserved() >= size, "{} of {size}", pool.reserved());
                drop(slice);
            }
            assert!(stream.next().await.is_none());
            assert_eq!(pool.reserved(), 0);
        }
    }

    const LARGE: usize = 8 << 20;

    /// Whether the pool ever has less than is there of the large buffers it was
    /// charged for.
    #[derive(Debug)]
    struct Strict {
        reserved: AtomicUsize,
        /// A bit for each large buffer, and how many are charged, in this order.
        there: Arc<AtomicUsize>,
        charged: AtomicUsize,
        early: AtomicBool,
        /// How often a [`SeriesEvalExec`] may grow before it is refused.
        grows: AtomicUsize,
    }

    impl fmt::Display for Strict {
        fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "strict")
        }
    }

    impl MemoryPool for Strict {
        fn name(&self) -> &str {
            "strict"
        }
        fn grow(&self, _: &MemoryReservation, additional: usize) {
            self.reserved.fetch_add(additional, SeqCst);
        }
        fn shrink(&self, _: &MemoryReservation, shrink: usize) {
            let left = self.reserved.fetch_sub(shrink, SeqCst) - shrink;
            let charged = (1 << self.charged.load(SeqCst)) - 1;
            let there = (self.there.load(SeqCst) & charged).count_ones() as usize;
            self.early.fetch_or(left < there * LARGE, SeqCst);
        }
        fn try_grow(&self, by: &MemoryReservation, additional: usize) -> Result<()> {
            if by.consumer().name().starts_with("SeriesEval") {
                let left = |grows: usize| grows.checked_sub(1);
                if self.grows.try_update(SeqCst, SeqCst, left).is_err() {
                    return datafusion::common::resources_err!("refused");
                }
            }
            self.grow(by, additional);
            if by.consumer().name() == "GatherExec" && additional >= LARGE {
                self.charged.fetch_add(1, SeqCst);
            }
            Ok(())
        }
        fn reserved(&self) -> usize {
            self.reserved.load(SeqCst)
        }
    }

    /// The bytes of a large buffer, and its bit in [`Strict::there`].
    struct Large(Vec<i64>, usize, Arc<AtomicUsize>);

    impl Large {
        /// `start`, and `fill` after it.
        fn buffer(mut start: Vec<i64>, fill: i64, bit: usize, there: &Arc<AtomicUsize>) -> Buffer {
            there.fetch_or(bit, SeqCst);
            start.resize(LARGE / std::mem::size_of::<i64>(), fill);
            let at = std::ptr::NonNull::new(start.as_ptr().cast_mut().cast()).unwrap();
            let owner = Arc::new(Self(start, bit, Arc::clone(there)));
            // SAFETY: the owner has the bytes, and nothing writes to them.
            unsafe { Buffer::from_custom_allocation(at, LARGE, owner) }
        }
    }

    impl Drop for Large {
        fn drop(&mut self) {
            self.0 = Vec::new();
            self.2.fetch_and(!self.1, SeqCst);
        }
    }

    /// Batches that nothing but the stream holds.
    #[derive(Debug)]
    struct Once(SchemaRef, Mutex<Vec<RecordBatch>>);

    impl PartitionStream for Once {
        fn schema(&self) -> &SchemaRef {
            &self.0
        }
        fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
            let batches = std::mem::take(&mut *self.1.lock().unwrap());
            let batches = futures::stream::iter(batches.into_iter().map(Ok));
            Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&self.0), batches))
        }
    }

    /// Another query can take what is given back to the pool at once, so the
    /// memory has to be gone by then: at the end, on an error of the evaluator,
    /// and where the query is dropped. The large buffers have the labels, which a
    /// copy of a row still points into, or the times of rows that are merged, which
    /// the merge reads from until it is done. The labels are short, as the evaluator
    /// would be charged for its own copy of long ones.
    #[tokio::test]
    async fn nothing_is_given_back_while_it_is_there() {
        let there = Arc::new(AtomicUsize::new(0));
        let row = |(at, (label, ts, step)): (usize, (u8, std::ops::Range<i64>, usize))| {
            let ts: Vec<_> = ts.step_by(step).collect();
            if step > 1 {
                let plain = rows_of(std::slice::from_ref(&ts), 1).remove(0);
                let list = plain.column(1).as_list::<i32>();
                let samples = list.values().as_struct();
                let len = ts.len();
                let times = Large::buffer(ts, 0, 1 << at, &there);
                let times = PrimitiveArray::<TimestampMillisecondType>::new(
                    ScalarBuffer::new(times, 0, len),
                    None,
                );
                let columns = vec![Arc::new(times) as ArrayRef, Arc::clone(samples.column(1))];
                let samples =
                    StructArray::try_new(samples.fields().clone(), columns, None).unwrap();
                let DataType::List(item) = list.data_type() else {
                    unreachable!()
                };
                let offsets = list.offsets().clone();
                let list = ListArray::new(Arc::clone(item), offsets, Arc::new(samples), None);
                let columns = vec![Arc::clone(plain.column(0)), Arc::new(list)];
                return RecordBatch::try_new(plain.schema(), columns).unwrap();
            }
            let fill = i64::from_ne_bytes([label; 8]);
            let buffer = Large::buffer(Vec::new(), fill, 1 << at, &there);
            // Not in the view itself, so the array needs the buffer.
            let view = ByteView::new(16, &[label; 4]);
            let views = ScalarBuffer::from(vec![view.as_u128()]);
            let labels: ArrayRef =
                Arc::new(StringViewArray::try_new(views, vec![buffer], None).unwrap());
            let plain = rows_of(&[ts], 1).remove(0);
            let DataType::Struct(fields) = plain.column(0).data_type() else {
                unreachable!()
            };
            let labels = StructArray::try_new(fields.clone(), vec![labels], None).unwrap();
            let columns = vec![Arc::new(labels) as ArrayRef, Arc::clone(plain.column(1))];
            RecordBatch::try_new(plain.schema(), columns).unwrap()
        };
        // More than the evaluator reads in one poll, so it holds a slice between two.
        let long = 100_000;
        // How far the query gets: the grows the evaluator has, and the polls.
        let mut ends = vec![(usize::MAX, usize::MAX)];
        ends.extend((0..12).map(|grows| (grows, usize::MAX)));
        ends.extend((0..80).map(|polls| (usize::MAX, polls)));
        let (mut failed, mut dropped) = (0, 0);
        for (grows, polls) in ends {
            // Two rows that are merged, a copy, a slice, two rows copied together, and
            // two that are slices.
            let rows = [
                (b'm', 0..2 * long, 2),
                (b'm', 1..2 * long, 2),
                (b'a', 0..1, 1),
                (b'b', 0..long, 1),
                (b'c', 0..2, 1),
                (b'c', 2..4, 1),
                (b'd', 0..long, 1),
                (b'd', long..2 * long, 1),
            ];
            let batches: Vec<_> = rows.into_iter().enumerate().map(row).collect();
            let schema = batches[0].schema();
            let input = Once(Arc::clone(&schema), Mutex::new(batches));
            let input = StreamingTableExec::try_new(
                Arc::clone(&schema),
                vec![Arc::new(input)],
                None,
                [],
                false,
                None,
            );
            let plan = evaluated(Arc::new(input.unwrap()), 2 * long);
            let pool = Arc::new(Strict {
                reserved: AtomicUsize::new(0),
                there: Arc::clone(&there),
                charged: AtomicUsize::new(0),
                early: AtomicBool::new(false),
                grows: AtomicUsize::new(grows),
            });
            let runtime = RuntimeEnvBuilder::new().with_memory_pool(Arc::clone(&pool) as _);
            let context = TaskContext::default().with_runtime(runtime.build_arc().unwrap());
            let mut stream = plan.execute(0, Arc::new(context)).unwrap();
            let mut left = polls;
            let mut rows = 0;
            let ended = futures::future::poll_fn(|cx| loop {
                if left == 0 {
                    return Poll::Ready(None);
                }
                left -= 1;
                match ready!(stream.poll_next_unpin(cx)) {
                    Some(Ok(batch)) => rows += batch.num_rows(),
                    Some(Err(e)) => return Poll::Ready(Some(Err(e))),
                    None => return Poll::Ready(Some(Ok(()))),
                }
            })
            .await;
            match ended {
                Some(Ok(())) => assert_eq!(rows, 5),
                Some(Err(_)) => failed += 1,
                None => dropped += 1,
            }
            drop(stream);
            while there.load(SeqCst) > 0 || pool.reserved() > 0 {
                tokio::task::yield_now().await;
            }
            let early = pool.early.load(SeqCst);
            assert!(!early, "{grows} grows, {polls} polls");
        }
        assert!(failed > 4 && dropped > 4, "{failed} {dropped}");
    }

    /// Whoever keeps the stream after an error keeps no memory with it, and gets
    /// nothing more from it.
    #[tokio::test]
    async fn an_error_is_the_end() {
        let long = |from: i64| (0..50_000).map(|t| from + 2 * t).collect::<Vec<_>>();
        let twice = [(A, long(0), vec![]), (A, long(0), vec![])];
        let apart = [(A, long(0), vec![]), (B, long(0), vec![])];
        let one = |row: &Given| batch(std::slice::from_ref(row), false);
        let size = one(&apart[0]).get_array_memory_size();
        for (rows, limit) in [(&twice, usize::MAX), (&apart, size * 3 / 2)] {
            // Each input has more to come when the error is there.
            let inputs = rows.iter().map(|row| vec![one(row); 3]);
            let inputs: Vec<_> = inputs.collect();
            let inputs = if limit == usize::MAX {
                rows.iter().map(|row| vec![one(row)]).collect()
            } else {
                inputs
            };
            let Run { mut stream, pool } = run(&inputs, 8192, limit);
            let error = loop {
                if let Err(e) = stream.next().await.expect("an error is to come") {
                    break e;
                }
            };
            for _ in 0..10_000 {
                if pool.reserved() > 0 {
                    tokio::task::yield_now().await;
                }
            }
            assert_eq!(pool.reserved(), 0, "{error}");
            assert!(stream.next().await.is_none(), "{error}");
            assert_eq!(pool.reserved(), 0, "{error}");
        }
    }

    /// Batches of one row take less than what is kept of each.
    #[test]
    fn what_is_kept_of_each_batch_is_charged() {
        const MANY: usize = 50_000;
        let mut batches: Vec<_> = (0..MANY as i64)
            .map(|t| rows_of(&[vec![t]], 1).remove(0))
            .collect();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let first = vec![vec![batches[0].slice(0, 0)]];
        let Run { mut stream, .. } = run(&first, 8192, usize::MAX);

        let mut sizes = 0;
        let headers = batches
            .iter()
            .map(|batch| each_buffer(batch, &mut |_, size| sizes += size));
        let headers: usize = headers.sum();
        let ledger = Arc::clone(&stream.held.ledger);
        let ((), took) = crate::test_alloc::kept(|| {
            for batch in &batches {
                Ledger::of(&ledger).charge(batch).unwrap();
            }
        });
        let charged = Ledger::of(&ledger).reservation.size() - headers - sizes;
        assert!(took > MANY * 50 && charged >= took, "{charged} of {took}");
        assert!(charged < 2 * took, "{charged} for {took}");

        let ((), took) = crate::test_alloc::kept(|| {
            for batch in batches.drain(..) {
                stream.take_in(batch).unwrap();
            }
        });
        let charged = stream.table.size();
        assert!(took > MANY * 50 && charged >= took, "{charged} of {took}");
        assert!(charged < 2 * took, "{charged} for {took}");
    }

    /// The labels can take more than the samples.
    #[test]
    fn a_copy_takes_no_more_than_was_reserved_for_it() {
        const LABELS: usize = 200;
        let histograms: Vec<Given> = vec![
            (A, vec![], (0..4000).map(|t| 2 * t).collect()),
            (A, vec![], (0..4000).map(|t| 2 * t + 1).collect()),
        ];
        // The labels tell 2000 series of two rows apart, or there is one series.
        let wide = |from: i64| {
            let rows: Vec<_> = (0..2000).map(|_| vec![from]).collect();
            let batch = rows_of(&rows, LABELS).remove(0);
            let ids = (0..2000).map(|i| i.to_string());
            let mut columns = batch.column(0).as_struct().columns().to_vec();
            columns[0] = Arc::new(StringViewArray::from_iter_values(ids));
            let DataType::Struct(fields) = batch.column(0).data_type() else {
                unreachable!()
            };
            let labels = StructArray::try_new(fields.clone(), columns, None).unwrap();
            RecordBatch::try_new(
                batch.schema(),
                vec![Arc::new(labels), batch.column(1).clone()],
            )
            .unwrap()
        };
        // Many series of one row, which go out as they are but for the IDs.
        let many = |rows: usize| {
            let plain = rows_of(&[vec![0]], 1).remove(0);
            let take = UInt32Array::from(vec![0; rows]);
            let samples = datafusion::arrow::compute::take(plain.column(1), &take, None).unwrap();
            let labels = StringViewArray::from_iter_values((0..rows).map(|i| i.to_string()));
            let DataType::Struct(fields) = plain.column(0).data_type() else {
                unreachable!()
            };
            let labels: Vec<ArrayRef> = vec![Arc::new(labels)];
            let labels = StructArray::try_new(fields.clone(), labels, None).unwrap();
            RecordBatch::try_new(plain.schema(), vec![Arc::new(labels), samples]).unwrap()
        };
        // Each batch has buffers of its own for its labels, which are not short.
        let buffers = |i: i64| {
            let batch = rows_of(&[vec![0]], LABELS).remove(0);
            let label = format!("a label that is not in the view, {i}");
            let column = |_| Arc::new(StringViewArray::from_iter_values([&label])) as ArrayRef;
            let DataType::Struct(fields) = batch.column(0).data_type() else {
                unreachable!()
            };
            let columns = (0..LABELS).map(column).collect();
            let labels = StructArray::try_new(fields.clone(), columns, None).unwrap();
            let columns = vec![Arc::new(labels) as ArrayRef, batch.column(1).clone()];
            RecordBatch::try_new(batch.schema(), columns).unwrap()
        };
        let cases = [
            ("labels", vec![wide(0), wide(1)]),
            ("buffers", (0..200).map(buffers).collect()),
            ("histograms", vec![batch(&histograms, true)]),
            ("ids", vec![many(100_000)]),
        ];
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        for (case, batches) in cases {
            let Run { mut stream, .. } = run(&[batches], 100_000, usize::MAX);
            let mut cx = Context::from_waker(std::task::Waker::noop());
            let mut copies = 0;
            loop {
                let (polled, took) =
                    crate::test_alloc::most(|| Pin::new(&mut stream).poll_next(&mut cx));
                match polled {
                    Poll::Pending => std::thread::yield_now(),
                    Poll::Ready(None) => break,
                    Poll::Ready(Some(batch)) => {
                        let _batch = batch.unwrap();
                        let reserved = stream.copy.size();
                        // The arrays themselves, and to look through what is let go of.
                        let slack = 200 * LABELS + (64 << 10);
                        assert!(took <= reserved + slack, "{case}: {took} > {reserved}");
                        assert!(reserved < 2 * took, "{case}: {reserved} for {took}");
                        copies += 1;
                    }
                }
            }
            assert!(copies > 0, "{case}");
        }
    }
}
