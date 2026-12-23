//! The operators between two vectors that may hold native histograms:
//! `promql_binary_histograms(samples, __rhs, labels, …, histograms)`.
//!
//! What pairs with what does not depend on the kind of the samples, so the
//! matching is [`GroupState`]'s, run over the ordinals of the samples instead
//! of their values. [`combine`] is upstream's `vectorElemBinop`
//! (`promql/engine.go` at ccdfcea8) for the kinds a pair turns out to have.
//!
//! A group keeps the rows it was given, and a partial state is those rows.
//! The lanes of a group exist only while it is evaluated.

use datafusion::arrow::array::{Array, UInt32Array};
use datafusion::arrow::compute::{interleave, take};
use promql_model::histogram::{CounterResetHint, FloatHistogram, HistogramError};

use super::*;
use crate::error::SeriesError;
use crate::histogram::{
    histograms_type, Entries, HistogramsBuilder, HistogramsReader, Payload, FIXED_SAMPLE_SIZE,
    HISTOGRAMS,
};

pub const NAME: &str = "promql_binary_histograms";

/// [`super::call`] over operands of which at least one has histograms. The
/// pairs it answers with have them too.
pub fn call(floats: Expr) -> Expr {
    let Expr::AggregateFunction(mut f) = floats else {
        unreachable!("promql_binary is an aggregate function")
    };
    f.params
        .args
        .push(datafusion::logical_expr::col(HISTOGRAMS));
    udaf().call(f.params.args)
}

pub fn udaf() -> AggregateUDF {
    AggregateUDF::new_from_impl(BinaryHistograms::default())
}

/// Whether the operator can answer with a histogram, given which operands
/// have any.
pub fn answers(op: Op, return_bool: bool, lhs: bool, rhs: bool) -> bool {
    match op {
        Op::Add | Op::Sub => lhs && rhs,
        Op::Mul | Op::Or => lhs || rhs,
        Op::Div | Op::TrimUpper | Op::TrimLower | Op::And | Op::Unless => lhs,
        Op::Eql | Op::Neq => lhs && rhs && !return_bool,
        _ => false,
    }
}

/// What came of a pair.
enum Combined {
    /// Upstream leaves the pair out with an annotation, and it does not count
    /// as a match.
    Unmatched,
    /// A comparison that does not hold. The pair did match.
    Filtered,
    Sample(Payload),
}

fn combine(
    op: Op,
    return_bool: bool,
    lhs: Payload,
    rhs: Payload,
) -> std::result::Result<Combined, HistogramError> {
    let scaled = |mut h: FloatHistogram, by: f64| {
        match op {
            Op::Mul => h.mul(by),
            _ => h.div(by),
        };
        h.compact(0);
        Combined::Sample(Payload::Histogram(h))
    };
    Ok(match (lhs, rhs) {
        (Payload::Histogram(mut h), Payload::Float(at)) if op.is_trim() => {
            h.trim_buckets(at, op == Op::TrimUpper);
            Combined::Sample(Payload::Histogram(h))
        }
        _ if op.is_trim() => Combined::Unmatched,
        (Payload::Float(l), Payload::Float(r)) => match op.value(l, r, return_bool) {
            Some(v) => Combined::Sample(Payload::Float(v)),
            None => Combined::Filtered,
        },
        (Payload::Float(by), Payload::Histogram(h)) if op == Op::Mul => scaled(h, by),
        (Payload::Histogram(h), Payload::Float(by)) if matches!(op, Op::Mul | Op::Div) => {
            scaled(h, by)
        }
        (Payload::Histogram(mut l), Payload::Histogram(r)) => match op {
            Op::Add | Op::Sub => {
                let added = match op {
                    Op::Add => l.add(&r),
                    _ => l.sub(&r),
                };
                match added {
                    // `VectorBinop` returns on any annotation but an info,
                    // and this one comes with a result.
                    Ok(outcome) if outcome.counter_reset_collision => Combined::Unmatched,
                    Ok(_) => {
                        if op == Op::Sub {
                            l.counter_reset_hint = CounterResetHint::GaugeType;
                        }
                        l.compact(0);
                        Combined::Sample(Payload::Histogram(l))
                    }
                    Err(e) if e.is(&HistogramError::IncompatibleSchema) => Combined::Unmatched,
                    Err(e) => return Err(e),
                }
            }
            Op::Eql | Op::Neq => match (l.equals(&r) == (op == Op::Eql), return_bool) {
                (holds, true) => Combined::Sample(Payload::Float(f64::from(holds))),
                (true, false) => Combined::Sample(Payload::Histogram(l)),
                (false, false) => Combined::Filtered,
            },
            _ => Combined::Unmatched,
        },
        _ => Combined::Unmatched,
    })
}

fn pair_fields(names: &[String]) -> Fields {
    let mut fields = super::pair_fields(names).to_vec();
    fields.push(Arc::new(Field::new(HISTOGRAMS, histograms_type(), false)));
    fields.into()
}

fn list_item(fields: Fields) -> FieldRef {
    Arc::new(Field::new("item", DataType::Struct(fields), false))
}

/// The columns of a [`Batch`].
fn row_fields(names: &[String]) -> Fields {
    Fields::from(vec![
        Field::new(SIDE, DataType::Boolean, false),
        Field::new(PAIR_LABELS, series::labels_type(names), false),
        Field::new(PAIR_SAMPLES, series::samples_type(), false),
        Field::new(HISTOGRAMS, histograms_type(), false),
    ])
}

/// The [`HISTOGRAMS`] of an operand without any.
pub fn no_histograms() -> Expr {
    let mut empty = HistogramsBuilder::default();
    empty.finish_row();
    lit(ScalarValue::List(Arc::new(empty.finish())))
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct BinaryHistograms {
    signature: Signature,
}

impl Default for BinaryHistograms {
    fn default() -> Self {
        Self {
            signature: Signature::any(10, Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for BinaryHistograms {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, given: &[DataType]) -> Result<DataType> {
        Binary::default().return_type(given)?;
        if given.get(9) != Some(&histograms_type()) {
            return plan_err!(
                "{NAME}: the last argument must be {}, got {:?}",
                histograms_type(),
                given.get(9)
            );
        }
        let names = names_of(&given[2]).expect("checked with the arguments of promql_binary");
        Ok(DataType::List(list_item(pair_fields(&names))))
    }

    fn is_nullable(&self) -> bool {
        false
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(OneGroup(Groups::new(from_args(&args)?))))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let names = args
            .input_fields
            .get(2)
            .and_then(|f| names_of(f.data_type()))
            .ok_or_else(|| {
                DataFusionError::Plan(format!("{NAME}: third argument must be a label struct"))
            })?;
        Ok(vec![Arc::new(Field::new(
            format_state_name(args.name, "rows"),
            DataType::List(list_item(row_fields(&names))),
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
        Ok(Box::new(Groups::new(from_args(&args)?)))
    }
}

/// Input rows, copied out of the batch they came in.
struct Batch {
    rows: StructArray,
    bytes: usize,
    /// Rows a group still refers to.
    live: usize,
}

/// The "one" side of `group_left` or `group_right`, whose histograms go to as
/// many answers as there are samples of the "many" side at their step.
struct OneSide {
    side: usize,
    /// Whether its histogram is in the answer to a float on the "many" side.
    to_floats: bool,
    /// The same for a histogram there.
    to_histograms: bool,
    /// Whether an exponential histogram and one with custom buckets are no
    /// match. For `==` they are one it filters out, which takes a place among
    /// the answers until then, as any two that differ do.
    of_one_kind: bool,
}

impl OneSide {
    /// `None` where no histogram is in several answers. A set operator returns
    /// the samples it was given.
    fn new(op: Op, return_bool: bool, card: &Card) -> Option<Self> {
        let side = match card {
            Card::OneToOne => return None,
            Card::ManyToOne => RHS,
            Card::OneToMany => LHS,
        };
        let (to_floats, to_histograms) = match op {
            Op::Add | Op::Sub => (false, true),
            Op::Mul => (true, false),
            Op::Div | Op::TrimUpper | Op::TrimLower => (side == LHS, false),
            // An upper bound: which ones are equal is not known yet.
            Op::Eql | Op::Neq => (false, side == LHS && !return_bool),
            _ => (false, false),
        };
        (to_floats || to_histograms).then_some(Self {
            side,
            to_floats,
            to_histograms,
            of_one_kind: matches!(op, Op::Add | Op::Sub),
        })
    }

    /// Where the histogram `i` counts: with those it has an answer with.
    fn step(&self, histograms: &HistogramsReader<'_>, i: usize) -> (i64, bool) {
        let custom = self.of_one_kind && histograms.uses_custom_buckets(i);
        (histograms.timestamps()[i], custom)
    }

    /// Visit the steps where `row` of the "many" side has a sample whose answer
    /// holds the other side's histogram.
    fn answered(
        &self,
        samples: &ListArray,
        histograms: &HistogramsReader<'_>,
        row: usize,
        visit: impl FnMut((i64, bool)),
    ) {
        let floats = self.to_floats.then(|| {
            let (ts, _) = series::sample_slices(samples.values().as_struct());
            let at = samples.value_offsets();
            &ts[at[row] as usize..at[row + 1] as usize]
        });
        let floats = floats.into_iter().flatten().map(|t| (*t, false));
        let rows = self.to_histograms.then(|| histograms.row(row));
        let steps = rows.into_iter().flatten().map(|i| self.step(histograms, i));
        floats.chain(steps).for_each(visit);
    }
}

/// The samples of a group at one step.
#[derive(Default)]
struct Step {
    /// The decoded size of the "one" side's histogram.
    one: usize,
    /// How many of those there are. More than one fails the query later.
    ones: u32,
    /// How many samples of the "many" side it answers.
    many: u32,
}

/// What the answers of a group take beyond its rows. They are held decoded and
/// then again in Arrow buffers. The buckets of the "many" side are charged with
/// the rows.
#[derive(Default)]
struct Spread {
    /// By [`OneSide::step`].
    steps: HashMap<(i64, bool), Step>,
    size: usize,
    /// How many answers hold a histogram of the "one" side.
    answers: usize,
}

impl Spread {
    fn many(&mut self, at: (i64, bool)) {
        let step = self.steps.entry(at).or_default();
        step.many += 1;
        self.size += 2 * step.one;
        self.answers += step.ones as usize;
    }

    fn one(&mut self, at: (i64, bool), size: usize) {
        let step = self.steps.entry(at).or_default();
        step.one += size;
        step.ones += 1;
        self.size += 2 * size * step.many as usize;
        self.answers += step.many as usize;
    }

    /// With the steps themselves, and what an answer takes in Arrow buffers
    /// however few buckets it has.
    fn charge(&self) -> usize {
        self.size
            + self.answers * FIXED_SAMPLE_SIZE
            + self.steps.capacity() * std::mem::size_of::<((i64, bool), Step)>()
    }
}

struct Groups {
    config: BinaryConfig,
    one_side: Option<OneSide>,
    /// The batch and the row in it.
    groups: Vec<Vec<(u32, u32)>>,
    /// Of each group; empty without a `one_side`, when the answers are no
    /// larger than the rows.
    spreads: Vec<Spread>,
    /// The charges of all `spreads`.
    spread: usize,
    /// `None` once no group refers to it.
    batches: Vec<Option<Batch>>,
    /// The empty places in `batches`.
    free: Vec<u32>,
    /// Of the batches and of the lists in `groups`.
    bytes: usize,
    /// What evaluating each group allocates and frees again before the next:
    /// its lanes, a [`Held`] for every sample, and the answers `spreads` count
    /// before they go to Arrow buffers. How many other answers there will be is
    /// not known here.
    needs: Vec<usize>,
    /// The largest of `needs`.
    widest: usize,
}

impl Groups {
    fn new(config: BinaryConfig) -> Self {
        let one_side = OneSide::new(config.op, config.return_bool, &config.matching.card);
        Self {
            config,
            one_side,
            groups: Vec::new(),
            spreads: Vec::new(),
            spread: 0,
            batches: Vec::new(),
            free: Vec::new(),
            bytes: 0,
            needs: Vec::new(),
            widest: 0,
        }
    }

    fn take(&mut self, emit_to: EmitTo) -> Vec<Vec<(u32, u32)>> {
        if !self.spreads.is_empty() {
            self.spreads.resize_with(self.groups.len(), Spread::default);
            let gone = emit_to.take_needed(&mut self.spreads);
            self.spread -= gone.iter().map(Spread::charge).sum::<usize>();
        }
        self.needs.resize(self.groups.len(), 0);
        let gone = emit_to.take_needed(&mut self.needs);
        // Taking from the front moves the groups that stay, so looking at each
        // of them costs no more than that.
        if gone.iter().max() == Some(&self.widest) {
            self.widest = self.needs.iter().max().copied().unwrap_or(0);
        }
        emit_to.take_needed(&mut self.groups)
    }

    /// Keep the rows of `rows` that hold a sample.
    fn keep(
        &mut self,
        rows: &StructArray,
        group_of: impl Iterator<Item = (usize, usize)>,
    ) -> Result<()> {
        let samples = rows.column(2).as_list::<i32>();
        let batch = match self.free.last() {
            Some(slot) => *slot,
            None => u32::try_from(self.batches.len()).map_err(|_| too_large())?,
        };
        if self.one_side.is_some() {
            self.spreads.resize_with(self.groups.len(), Spread::default);
        }
        self.needs.resize(self.groups.len(), 0);
        let lane = self.config.grid.len() * (std::mem::size_of::<f64>() + 1);
        let sides = rows.column(0).as_boolean();
        let reader = HistogramsReader::try_new(rows.column(3)).map_err(external)?;
        let mut kept: Vec<u32> = Vec::new();
        for (row, group) in group_of {
            let held = samples.value_length(row) as usize + reader.row(row).len();
            if held == 0 {
                continue;
            }
            let mut need = lane + held * std::mem::size_of::<Held>();
            if let Some(one_side) = &self.one_side {
                let spread = &mut self.spreads[group];
                self.spread -= spread.charge();
                let answers = spread.answers;
                if (if sides.value(row) { RHS } else { LHS }) == one_side.side {
                    for i in reader.row(row) {
                        spread.one(one_side.step(&reader, i), reader.decoded_size(i));
                    }
                } else {
                    one_side.answered(samples, &reader, row, |at| spread.many(at));
                }
                self.spread += spread.charge();
                need += (spread.answers - answers) * std::mem::size_of::<Option<Payload>>();
            }
            let to = &mut self.groups[group];
            let before = to.capacity();
            to.push((batch, kept.len() as u32));
            self.bytes += (to.capacity() - before) * std::mem::size_of::<(u32, u32)>();
            self.needs[group] += need;
            self.widest = self.widest.max(self.needs[group]);
            kept.push(row as u32);
        }
        if kept.is_empty() {
            return Ok(());
        }
        let live = kept.len();
        let kept = UInt32Array::from(kept);
        let columns = rows
            .columns()
            .iter()
            .map(|column| match column.as_struct_opt() {
                Some(labels) => take_labels(labels, &kept),
                None => Ok(take(column, &kept, None)?),
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = StructArray::new(row_fields(&self.config.schema), columns, None);
        let bytes = rows.get_array_memory_size();
        self.bytes += bytes;
        let new = Some(Batch { rows, bytes, live });
        match self.free.pop() {
            Some(slot) => self.batches[slot as usize] = new,
            None => self.batches.push(new),
        }
        Ok(())
    }

    /// Give up the rows of groups that are gone.
    fn release(&mut self, groups: &[Vec<(u32, u32)>]) {
        for rows in groups {
            self.bytes -= rows.capacity() * std::mem::size_of::<(u32, u32)>();
            for (slot, _) in rows {
                let held = &mut self.batches[*slot as usize];
                let batch = held.as_mut().expect("a group refers to it");
                batch.live -= 1;
                if batch.live == 0 {
                    self.bytes -= batch.bytes;
                    *held = None;
                    self.free.push(*slot);
                }
            }
        }
        if self.groups.is_empty() {
            self.batches.clear();
            self.free.clear();
        }
    }

    fn answer(&self, groups: &[Vec<(u32, u32)>]) -> Result<ArrayRef> {
        let batches = self
            .batches
            .iter()
            .map(|batch| {
                let batch = batch.as_ref();
                batch.map(|b| Rows::bind(&self.config, &b.rows)).transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut out = Output::default();
        let mut offsets = Vec::with_capacity(groups.len() + 1);
        offsets.push(0);
        for rows in groups {
            out.evaluate(&self.config, &batches, rows)?;
            offsets.push(checked_i32_offset(out.labels.len())?);
        }
        out.finish(&self.config.schema, offsets)
    }

    fn rows(&self, groups: &[Vec<(u32, u32)>]) -> Result<ArrayRef> {
        let mut entries = Entries::default();
        let mut samples = 0;
        let mut at = vec![0; self.batches.len()];
        let mut arrays: Vec<&dyn Array> = Vec::new();
        for (at, batch) in at.iter_mut().zip(&self.batches) {
            if let Some(batch) = batch {
                *at = arrays.len();
                arrays.push(&batch.rows);
                samples += batch.rows.column(2).as_list::<i32>().values().len();
                let histograms = HistogramsReader::try_new(batch.rows.column(3));
                entries = entries.plus(histograms.map_err(external)?.entries());
            }
        }
        // `interleave` panics on what a list cannot address.
        if !entries.addressable() || i32::try_from(samples).is_err() {
            return Err(too_large());
        }
        let mut offsets = Vec::with_capacity(groups.len() + 1);
        offsets.push(0);
        let mut indices = Vec::new();
        for rows in groups {
            indices.extend(rows.iter().map(|(b, row)| (at[*b as usize], *row as usize)));
            offsets.push(checked_i32_offset(indices.len())?);
        }
        let fields = row_fields(&self.config.schema);
        let rows = match arrays.is_empty() {
            true => datafusion::arrow::array::new_empty_array(&DataType::Struct(fields.clone())),
            false => interleave(&arrays, &indices)?,
        };
        Ok(Arc::new(ListArray::new(
            list_item(fields),
            OffsetBuffer::new(offsets.into()),
            rows,
            None,
        )))
    }
}

fn too_large() -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!(
        "{NAME}: the samples exceed what an Arrow list can address"
    ))
}

fn external(e: SeriesError) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

/// `take` leaves the text of a string view in the buffers it came in, whole.
fn take_labels(labels: &StructArray, rows: &UInt32Array) -> Result<ArrayRef> {
    if labels.num_columns() == 0 {
        return Ok(Arc::new(StructArray::new_empty_fields(rows.len(), None)));
    }
    let columns = labels
        .columns()
        .iter()
        .map(|column| {
            let taken = take(column, rows, None)?;
            Ok(match taken.as_string_view_opt() {
                Some(views) => Arc::new(views.gc()),
                None => taken,
            })
        })
        .collect::<Result<Vec<ArrayRef>>>()?;
    Ok(Arc::new(StructArray::new(
        labels.fields().clone(),
        columns,
        None,
    )))
}

/// A [`Batch`] ready to be read.
struct Rows<'a> {
    side: &'a BooleanArray,
    labels: LabelColumns<'a>,
    offsets: &'a [i32],
    ts: &'a [i64],
    vs: &'a [f64],
    histograms: HistogramsReader<'a>,
}

impl<'a> Rows<'a> {
    fn bind(config: &BinaryConfig, rows: &'a StructArray) -> Result<Self> {
        let samples = rows.column(2).as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        Ok(Self {
            side: rows.column(0).as_boolean(),
            labels: LabelColumns::bind(&config.schema, rows.column(1).as_struct()),
            offsets: samples.value_offsets(),
            ts,
            vs,
            histograms: HistogramsReader::try_new(rows.column(3)).map_err(external)?,
        })
    }
}

/// Where the sample behind an ordinal is.
enum Held {
    Float(f64),
    Histogram { batch: usize, at: usize },
}

impl Held {
    fn read(&self, batches: &[Option<Rows>]) -> Result<Payload> {
        Ok(match self {
            Held::Float(v) => Payload::Float(*v),
            Held::Histogram { batch, at } => {
                let rows = batches[*batch].as_ref().expect("a group refers to it");
                Payload::Histogram(rows.histograms.get(*at).map_err(external)?)
            }
        })
    }
}

/// The series of the groups evaluated so far.
#[derive(Default)]
struct Output {
    labels: Vec<Vec<String>>,
    ts: Vec<i64>,
    vs: Vec<f64>,
    offsets: Vec<i32>,
    histograms: HistogramsBuilder,
    entries: Entries,
}

impl Output {
    fn evaluate(
        &mut self,
        config: &BinaryConfig,
        batches: &[Option<Rows>],
        rows: &[(u32, u32)],
    ) -> Result<()> {
        let samples = |&(batch, row): &(u32, u32)| {
            let (of, row) = (batches[batch as usize].as_ref(), row as usize);
            let of = of.expect("a group refers to it");
            (of.offsets[row + 1] - of.offsets[row]) as usize + of.histograms.row(row).len()
        };
        // With the two fills.
        let mut held = Vec::with_capacity(2 + rows.iter().map(samples).sum::<usize>());
        let mut config = config.clone();
        for fill in [&mut config.matching.fill_lhs, &mut config.matching.fill_rhs] {
            if let Some(v) = fill {
                held.push(Held::Float(*v));
                *fill = Some((held.len() - 1) as f64);
            }
        }
        let mut group = GroupState::default();
        let (mut labels, mut ts, mut tags) = (Vec::new(), Vec::new(), Vec::new());
        for &(batch, row) in rows {
            let (batch, row) = (batch as usize, row as usize);
            let of = batches[batch].as_ref().expect("a group refers to it");
            ts.clear();
            tags.clear();
            let mut hold = |t: i64, sample: Held| {
                ts.push(t);
                tags.push(held.len() as f64);
                held.push(sample);
            };
            let mut histograms = of.histograms.row(row).peekable();
            let histogram_ts = of.histograms.timestamps();
            for i in of.offsets[row] as usize..of.offsets[row + 1] as usize {
                while let Some(at) = histograms.next_if(|at| histogram_ts[*at] < of.ts[i]) {
                    hold(histogram_ts[at], Held::Histogram { batch, at });
                }
                hold(of.ts[i], Held::Float(of.vs[i]));
            }
            for at in histograms {
                hold(histogram_ts[at], Held::Histogram { batch, at });
            }
            of.labels.read_into(row, &mut labels);
            let side = if of.side.value(row) { RHS } else { LHS };
            group.absorb(&config, side, &labels, &ts, &tags)?;
        }

        // For a pair the walk goes on with the answer in place of the left
        // operand. A set operator goes on with the sample it keeps.
        let mut answers: Vec<Option<Payload>> = Vec::new();
        let buckets = group.pairs(&config, |lhs, rhs| {
            let [lhs, rhs] = [lhs, rhs].map(|tag| held[tag as usize].read(batches));
            let combined = combine(config.op, config.return_bool, lhs?, rhs?).map_err(|e| {
                DataFusionError::External(Box::new(SeriesError::Invalid(e.to_string())))
            })?;
            answers.push(match combined {
                Combined::Unmatched => return Ok(None),
                Combined::Filtered => None,
                Combined::Sample(sample) => Some(sample),
            });
            Ok(Some(((answers.len() - 1) as f64, 0.0)))
        })?;
        drop(group);
        for bucket in buckets {
            let mut kept = false;
            for (&t, &tag) in bucket.timestamps.iter().zip(&bucket.lhs) {
                let sample = match config.op.is_set() {
                    true => Some(held[tag as usize].read(batches)?),
                    false => answers[tag as usize].take(),
                };
                kept |= sample.is_some();
                match sample {
                    Some(Payload::Float(v)) => {
                        self.ts.push(t);
                        self.vs.push(v);
                    }
                    Some(Payload::Histogram(h)) => {
                        self.entries.add(&h);
                        if !self.entries.addressable() {
                            return Err(too_large());
                        }
                        self.histograms.push(t, &h);
                    }
                    None => {}
                }
            }
            if kept {
                self.labels.push(bucket.labels);
                self.offsets.push(checked_i32_offset(self.ts.len())?);
                self.histograms.finish_row();
            }
        }
        Ok(())
    }

    /// `groups` are the offsets of the groups in the series.
    fn finish(self, schema: &[String], groups: Vec<i32>) -> Result<ArrayRef> {
        let entries = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(self.ts)),
                Arc::new(Float64Array::from(self.vs)),
            ],
            None,
        );
        let offsets: Vec<i32> = std::iter::once(0).chain(self.offsets).collect();
        let samples = ListArray::new(
            series::sample_item(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(entries),
            None,
        );
        let labels: Vec<&[String]> = self.labels.iter().map(Vec::as_slice).collect();
        let pairs = StructArray::new(
            pair_fields(schema),
            vec![
                Arc::new(labels_array(schema, &labels)),
                Arc::new(samples),
                Arc::new(self.histograms.finish()),
            ],
            None,
        );
        Ok(Arc::new(ListArray::new(
            list_item(pair_fields(schema)),
            OffsetBuffer::new(groups.into()),
            Arc::new(pairs),
            None,
        )))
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
        self.groups.resize_with(total_num_groups, Vec::new);
        let fields = row_fields(&self.config.schema);
        let columns = [1, 2, 0, 9].map(|i| Arc::clone(&values[i])).to_vec();
        let rows = StructArray::try_new(fields, columns, None)?;
        let wanted = |row: &usize| filter.is_none_or(|f| f.is_valid(*row) && f.value(*row));
        let group_of = group_indices.iter().copied().enumerate();
        self.keep(&rows, group_of.filter(|(row, _)| wanted(row)))
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let groups = self.take(emit_to);
        let out = self.answer(&groups)?;
        self.release(&groups);
        Ok(out)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let groups = self.take(emit_to);
        let out = self.rows(&groups)?;
        self.release(&groups);
        Ok(vec![out])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.groups.resize_with(total_num_groups, Vec::new);
        let lists = values[0].as_list::<i32>();
        let offsets = lists.value_offsets();
        let group_of = group_indices.iter().enumerate().flat_map(|(i, &group)| {
            (offsets[i] as usize..offsets[i + 1] as usize).map(move |row| (row, group))
        });
        self.keep(lists.values().as_struct(), group_of)
    }

    /// Every row a group of its own.
    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let rows = values[0].len();
        let each: Vec<usize> = (0..rows).collect();
        let mut groups = Groups::new(self.config.clone());
        // Nobody asks for the size of these.
        groups.one_side = None;
        groups.update_batch(values, &each, filter, rows)?;
        groups.state(EmitTo::All)
    }

    /// With what evaluating allocates: the needs of the widest group, and the
    /// histograms one side spreads over the other.
    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.groups.capacity() * std::mem::size_of::<Vec<(u32, u32)>>()
            + self.batches.capacity() * std::mem::size_of::<Option<Batch>>()
            + self.spreads.capacity() * std::mem::size_of::<Spread>()
            + self.bytes
            + self.spread
            + self.needs.capacity() * std::mem::size_of::<usize>()
            + self.widest
    }
}

/// A match on no label at all is planned without a group key.
struct OneGroup(Groups);

impl std::fmt::Debug for OneGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_tuple("OneGroup").field(&self.0.config).finish()
    }
}

impl OneGroup {
    fn first(array: ArrayRef) -> Result<ScalarValue> {
        ScalarValue::try_from_array(&array, 0)
    }
}

impl Accumulator for OneGroup {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.0
            .update_batch(values, &vec![0; values[0].len()], None, 1)
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        self.0.groups.resize_with(1, Vec::new);
        Self::first(self.0.evaluate(EmitTo::All)?)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        self.0.groups.resize_with(1, Vec::new);
        let state = self.0.state(EmitTo::All)?;
        state.into_iter().map(Self::first).collect()
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.0.merge_batch(states, &vec![0; states[0].len()], 1)
    }

    fn size(&self) -> usize {
        self.0.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::histogram::histograms_at;

    fn groups(op: Op) -> Groups {
        Groups::new(BinaryConfig {
            op,
            return_bool: false,
            delayed_name_removal: true,
            matching: Matching::default(),
            grid: Grid::new(NAME, 0, 1_000, 1_000).unwrap(),
            schema: vec!["pod".to_owned()],
        })
    }

    /// One histogram a row, of the given count, at timestamp 0.
    fn input(rows: &[(usize, f64)]) -> Vec<ArrayRef> {
        let mut histograms = HistogramsBuilder::default();
        for (_, count) in rows {
            let h = FloatHistogram {
                count: *count,
                ..Default::default()
            };
            histograms.push(0, &h);
            histograms.finish_row();
        }
        let samples = datafusion::arrow::array::new_null_array(&series::samples_type(), 0);
        let samples = ListArray::new(
            series::sample_item(),
            OffsetBuffer::new_zeroed(rows.len()),
            Arc::clone(samples.as_list::<i32>().values()),
            None,
        );
        let DataType::Struct(fields) = series::labels_type(&["pod".to_owned()]) else {
            unreachable!()
        };
        // Long enough for a string view to keep it outside.
        let pods = StringViewArray::from_iter_values(rows.iter().map(|_| "a pod with a long name"));
        let labels = StructArray::new(fields, vec![Arc::new(pods)], None);
        let sides: Vec<bool> = rows.iter().map(|(side, _)| *side == RHS).collect();
        let mut values: Vec<ArrayRef> = vec![
            Arc::new(samples),
            Arc::new(BooleanArray::from(sides)),
            Arc::new(labels),
        ];
        // The literals, which are not read from here.
        let literal = Arc::clone(&values[1]);
        values.resize(9, literal);
        values.push(Arc::new(histograms.finish()));
        values
    }

    fn counts(out: &ArrayRef, group: usize) -> Vec<f64> {
        let pairs = out.as_list::<i32>().value(group);
        let histograms = pairs.as_struct().column(2);
        (0..pairs.len())
            .flat_map(|row| histograms_at(histograms, row).unwrap())
            .map(|(_, h)| h.count)
            .collect()
    }

    /// Batches go with the last group that has a row in them, and with them
    /// what the memory pool was told.
    #[test]
    fn rows_are_released_with_their_groups() {
        let mut held = groups(Op::Add);
        let empty = held.size();
        for (group, lhs) in [(0, 1.0), (1, 3.0)] {
            let rows = input(&[(LHS, lhs), (RHS, 3.0)]);
            held.update_batch(&rows, &[group; 2], None, 2).unwrap();
        }
        assert!(held.bytes > 0);
        let first = held.evaluate(EmitTo::First(1)).unwrap();
        assert_eq!(counts(&first, 0), [4.0]);
        let live: Vec<bool> = held.batches.iter().map(Option::is_some).collect();
        assert_eq!(live, [false, true]);
        let second = held.evaluate(EmitTo::All).unwrap();
        assert_eq!(counts(&second, 0), [6.0]);
        assert_eq!((held.bytes, held.batches.len(), held.widest), (0, 0, 0));
        assert!(held.size() < empty + 1024);
    }

    /// The pool hears of the buckets `group_left` multiplies before they
    /// exist, and not of any where nothing is multiplied.
    #[test]
    fn a_wide_histogram_is_charged_for_every_match() {
        const MATCHES: usize = 500;
        const BUCKETS: usize = 1_000;
        let mut one = HistogramsBuilder::default();
        for side in std::iter::once(RHS).chain(std::iter::repeat_n(LHS, MATCHES)) {
            let buckets = if side == RHS { BUCKETS } else { 1 };
            one.push(
                0,
                &FloatHistogram {
                    positive_spans: vec![promql_model::histogram::Span {
                        offset: 0,
                        length: buckets as u32,
                    }],
                    positive_buckets: vec![1.0; buckets],
                    ..Default::default()
                },
            );
            one.finish_row();
        }
        let rows: Vec<_> = std::iter::once((RHS, 0.0))
            .chain(std::iter::repeat_n((LHS, 0.0), MATCHES))
            .collect();
        let mut values = input(&rows);
        values[9] = Arc::new(one.finish());
        let answers = 2 * 8 * MATCHES * BUCKETS;
        let charged = |op, card| {
            let mut held = groups(op);
            held.config.matching.card = card;
            held.one_side = OneSide::new(op, false, &card);
            // Half of the rows first: what is charged must follow.
            let first = BooleanArray::from_iter((0..rows.len()).map(|row| Some(row % 2 == 1)));
            let rest = BooleanArray::from_iter((0..rows.len()).map(|row| Some(row % 2 == 0)));
            let at = vec![0; rows.len()];
            held.update_batch(&values, &at, Some(&first), 1).unwrap();
            held.update_batch(&values, &at, Some(&rest), 1).unwrap();
            let size = held.size();
            held.state(EmitTo::All).unwrap();
            assert_eq!(held.spread, 0);
            size
        };
        assert!(charged(Op::Add, Card::ManyToOne) > answers);
        assert!(charged(Op::Add, Card::OneToMany) < answers / 10);
        assert!(charged(Op::And, Card::ManyToOne) < answers / 10);
        assert!(charged(Op::Add, Card::OneToOne) < answers / 10);
        // A histogram times a histogram has no answer, and divided by one
        // neither.
        assert!(charged(Op::Mul, Card::ManyToOne) < answers / 10);
        assert!(charged(Op::Div, Card::ManyToOne) < answers / 10);
    }

    /// Dividing and trimming answer with the histogram on the left, whichever
    /// side it is, and only to a float.
    #[test]
    fn a_histogram_on_the_left_is_the_only_one_divided_or_trimmed() {
        for op in [Op::Div, Op::TrimUpper, Op::TrimLower] {
            assert!(OneSide::new(op, false, &Card::ManyToOne).is_none());
            let one = OneSide::new(op, false, &Card::OneToMany).unwrap();
            assert_eq!(
                (one.side, one.to_floats, one.to_histograms),
                (LHS, true, false)
            );
        }
    }

    /// Samples that share no step make no answer, whichever side comes first.
    #[test]
    fn only_samples_of_one_step_are_charged() {
        let charged = |sides: [bool; 2], many: &[i64]| {
            let mut held = groups(Op::Add);
            held.config.matching.card = Card::ManyToOne;
            held.one_side = OneSide::new(Op::Add, false, &Card::ManyToOne);
            for side in sides {
                let is_one = usize::from(side) == RHS;
                let mut histograms = HistogramsBuilder::default();
                for t in if is_one { &[0, 60][..] } else { many } {
                    histograms.push(
                        *t,
                        &FloatHistogram {
                            positive_buckets: vec![1.0; if is_one { 100 } else { 0 }],
                            ..Default::default()
                        },
                    );
                }
                histograms.finish_row();
                let mut values = input(&[(usize::from(side), 0.0)]);
                values[9] = Arc::new(histograms.finish());
                held.update_batch(&values, &[0], None, 1).unwrap();
            }
            assert_eq!(held.spread, held.spreads[0].charge());
            held.spreads[0].size
        };
        for sides in [[true, false], [false, true]] {
            assert_eq!(charged(sides, &[30, 90]), 0);
            assert_eq!(charged(sides, &[0, 30, 60]), 2 * 2 * 100 * 8);
        }
    }

    /// One histogram on the right over floats on the left, a sample each at
    /// `steps`, in the given group.
    fn multiply(held: &mut Groups, group: usize, buckets: usize, many: usize, steps: [&[i64]; 2]) {
        let mut histograms = HistogramsBuilder::default();
        for t in steps[RHS] {
            histograms.push(
                *t,
                &FloatHistogram {
                    positive_spans: (buckets > 0)
                        .then_some(promql_model::histogram::Span {
                            offset: 0,
                            length: buckets as u32,
                        })
                        .into_iter()
                        .collect(),
                    positive_buckets: vec![1.0; buckets],
                    ..Default::default()
                },
            );
        }
        histograms.finish_row();
        (0..many).for_each(|_| histograms.finish_row());
        let ts = steps[LHS].repeat(many);
        let lengths = std::iter::once(0).chain(std::iter::repeat_n(steps[LHS].len(), many));
        let samples = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts.clone())),
                Arc::new(Float64Array::from(vec![1.0; ts.len()])),
            ],
            None,
        );
        let sides = std::iter::once((RHS, 0.0)).chain(std::iter::repeat_n((LHS, 0.0), many));
        let mut values = input(&sides.collect::<Vec<_>>());
        values[0] = Arc::new(ListArray::new(
            series::sample_item(),
            OffsetBuffer::from_lengths(lengths),
            Arc::new(samples),
            None,
        ));
        let DataType::Struct(fields) = values[2].data_type().clone() else {
            unreachable!()
        };
        let pods = StringViewArray::from_iter_values((0..=many).map(|i| format!("pod {i}")));
        values[2] = Arc::new(StructArray::new(fields, vec![Arc::new(pods)], None));
        values[9] = Arc::new(histograms.finish());
        let groups = held.groups.len().max(group + 1);
        held.update_batch(&values, &vec![group; many + 1], None, groups)
            .unwrap();
    }

    fn multiplied() -> Groups {
        let mut held = groups(Op::Mul);
        held.config.matching = Matching {
            on: true,
            card: Card::ManyToOne,
            ..Matching::default()
        };
        held.config.grid = Grid::new(NAME, 0, 9_000, 1_000).unwrap();
        held.one_side = OneSide::new(Op::Mul, false, &Card::ManyToOne);
        held
    }

    /// Without buckets an answer still takes a decoded histogram and its row
    /// in the Arrow columns. The first exist for one group at a time.
    #[test]
    fn an_answer_is_charged_without_any_buckets() {
        const MANY: usize = 100;
        let steps: Vec<i64> = (0..5).map(|step| step * 1_000).collect();
        let later: Vec<i64> = (5..10).map(|step| step * 1_000).collect();
        let pairs = MANY * steps.len();
        let mut held = multiplied();
        multiply(&mut held, 0, 0, MANY, [&steps, &steps]);
        let decoded = pairs * std::mem::size_of::<Option<Payload>>();
        let (spread, widest, size) = (held.spread, held.widest, held.size());
        assert!(size > held.bytes + decoded + pairs * FIXED_SAMPLE_SIZE);

        multiply(&mut held, 1, 0, MANY, [&steps, &steps]);
        assert_eq!((held.spread, held.widest), (2 * spread, widest));
        let out = held.evaluate(EmitTo::All).unwrap();
        assert_eq!(counts(&out, 0).len(), pairs);

        // As many samples, and no answer.
        multiply(&mut held, 0, 0, MANY, [&steps, &later]);
        assert_eq!((held.spreads[0].answers, held.spreads[0].size), (0, 0));
        assert_eq!(held.widest, widest - decoded);
        let out = held.evaluate(EmitTo::All).unwrap();
        assert!(counts(&out, 0).is_empty());
    }

    /// An exponential histogram and one with custom buckets are no match for
    /// `+` and `-`, and not charged as one. A comparison does pair them.
    #[test]
    fn a_pair_that_is_no_match_is_not_charged() {
        let histogram = |custom: bool| FloatHistogram {
            schema: if custom { -53 } else { 0 },
            count: 1.0,
            ..Default::default()
        };
        for (op, mixed) in [(Op::Add, 0), (Op::Sub, 0), (Op::Eql, 2), (Op::Neq, 2)] {
            for one in [false, true] {
                // The "one" side first, then as many of both kinds.
                let kinds = [one, false, false, true, true];
                let mut histograms = HistogramsBuilder::default();
                for custom in kinds {
                    histograms.push(0, &histogram(custom));
                    histograms.finish_row();
                }
                let sides = [LHS, RHS, RHS, RHS, RHS];
                let mut values = input(&sides.map(|side| (side, 0.0)));
                values[9] = Arc::new(histograms.finish());
                let mut held = groups(op);
                held.one_side = OneSide::new(op, false, &Card::OneToMany);
                held.update_batch(&values, &[0; 5], None, 1).unwrap();
                assert_eq!(held.spreads[0].answers, 2 + mixed, "{op:?} {one}");
            }
        }
    }

    /// The lanes of a wide group are not charged once it is gone, though
    /// others stay.
    #[test]
    fn the_needs_of_a_group_go_with_it() {
        let mut held = multiplied();
        multiply(&mut held, 1, 8, 3, [&[0], &[0]]);
        let narrow = held.widest;
        multiply(&mut held, 0, 8, 100, [&[0], &[0]]);
        assert!(held.widest > 10 * narrow);
        held.evaluate(EmitTo::First(1)).unwrap();
        assert_eq!(
            (held.widest, held.needs.as_slice()),
            (narrow, &[narrow][..])
        );
        // And a narrow one going leaves the charge of the wide one.
        multiply(&mut held, 1, 8, 100, [&[0], &[0]]);
        let wide = held.widest;
        held.state(EmitTo::First(1)).unwrap();
        assert_eq!(held.widest, wide);
        held.state(EmitTo::All).unwrap();
        assert_eq!(held.widest, 0);
    }

    /// A row takes nothing else of its batch along.
    #[test]
    fn a_kept_row_does_not_hold_its_batch() {
        let bytes = |rows: usize| {
            let mut held = groups(Op::Add);
            let first = BooleanArray::from_iter((0..rows).map(|row| Some(row == 0)));
            let input = input(&vec![(LHS, 1.0); rows]);
            held.update_batch(&input, &vec![0; rows], Some(&first), 1)
                .unwrap();
            held.bytes
        };
        assert_eq!(bytes(1), bytes(10_000));
    }

    /// The sides of a pair may meet as partial states only, each from
    /// batches of its own.
    #[test]
    fn a_pair_meets_across_partial_states() {
        let mut whole = groups(Op::Sub);
        for (rows, at) in [
            (vec![(LHS, 9.0), (RHS, 1.0)], [0, 1]),
            (vec![(RHS, 2.0), (LHS, 8.0)], [0, 1]),
        ] {
            let mut part = groups(Op::Sub);
            part.update_batch(&input(&rows), &at, None, 2).unwrap();
            let state = part.state(EmitTo::All).unwrap();
            assert_eq!(part.bytes, 0);
            whole.merge_batch(&state, &[0, 1], 2).unwrap();
        }
        let rows = [(LHS, 5.0)];
        let state = whole.convert_to_state(&input(&rows), None).unwrap();
        whole.merge_batch(&state, &[2], 3).unwrap();
        let out = whole.evaluate(EmitTo::All).unwrap();
        assert_eq!(counts(&out, 0), [7.0]);
        assert_eq!(counts(&out, 1), [7.0]);
        assert_eq!(counts(&out, 2), [0.0; 0]);
    }

    /// Upstream leaves `VectorBinop` with the warning and without the result.
    /// Checked against Prometheus 3.14.
    #[test]
    fn a_counter_reset_collision_has_no_answer() {
        let hinted = |hint| {
            Payload::Histogram(FloatHistogram {
                count: 1.0,
                counter_reset_hint: hint,
                ..Default::default()
            })
        };
        use CounterResetHint::{CounterReset, NotCounterReset};
        let combined = |r| combine(Op::Add, false, hinted(CounterReset), hinted(r)).unwrap();
        assert!(matches!(combined(NotCounterReset), Combined::Unmatched));
        assert!(matches!(combined(CounterReset), Combined::Sample(_)));
    }
}
