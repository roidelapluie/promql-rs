//! The functions and operators that take histograms one sample at a time, and
//! the ones that put classic histograms together, as DataFusion functions.
//!
//! `promql_histogram_value(histograms, 'count', a, b)` maps every native
//! histogram of a series to a float: upstream's `simpleHistogramFunc`, and
//! the native half of `funcHistogramQuantile` and `funcHistogramFraction`
//! (`promql/functions.go`).
//!
//! `promql_buckets(samples, le, 'histogram_quantile', a, b[, native])` is the
//! other half. A classic histogram is one series per bucket, so it is an
//! aggregation over the series that differ only in `le`. `native` is what
//! `promql_histogram_value` answers for the same rows: at a step where a
//! classic and a native histogram have the same labels, upstream evaluates
//! neither (`EvalNodeHelper.resetHistograms`, `promql/engine.go`), which only
//! the group can tell.
//!
//! `promql_histogram_scale` and `promql_presence` serve the operators: a
//! histogram scaled by a float or cut at one, and whether there is a sample of
//! either kind.
//!
//! A group is a flat list of points, sorted when it is emitted. The points of
//! one series ascend, so that is a merge of a few runs, and merging partial
//! states is appending them. A native histogram's answer is the point whose
//! `le` is NaN, which no bucket can have: upstream skips a series whose `le`
//! parses to it.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, ListArray, StructArray,
    TimestampMillisecondArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Fields, Float64Type, TimeUnit, TimestampMillisecondType,
};
use datafusion::common::{exec_err, not_impl_err, plan_err, ScalarValue};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{
    col, lit, Accumulator, AggregateUDF, AggregateUDFImpl, ColumnarValue, EmitTo, Expr,
    GroupsAccumulator, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion::physical_expr::expressions::Literal;
use promql_model::histogram::FloatHistogram;
use promql_parser::go_parse_float;

use crate::binary;
use crate::error::EngineError;
use crate::histogram::{histograms_type, HistogramsBuilder, HistogramsReader, HISTOGRAMS};
use crate::math::kahan_inc;
use crate::quantile::{self, Bucket};
use crate::series::{self, SAMPLES};

pub const VALUE_NAME: &str = "promql_histogram_value";
pub const BUCKETS_NAME: &str = "promql_buckets";
pub const SCALE_NAME: &str = "promql_histogram_scale";
/// The operator of [`negate`].
const NEGATE: &str = "unary -";
pub const PRESENCE_NAME: &str = "promql_presence";

/// The label with the upper bound of a classic bucket.
pub const BUCKET_LABEL: &str = "le";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Func {
    Count,
    Sum,
    Avg,
    Stddev,
    Stdvar,
    Quantile,
    Fraction,
}

impl Func {
    pub fn parse(s: &str) -> Option<Func> {
        Some(match s {
            "histogram_count" => Func::Count,
            "histogram_sum" => Func::Sum,
            "histogram_avg" => Func::Avg,
            "histogram_stddev" => Func::Stddev,
            "histogram_stdvar" => Func::Stdvar,
            "histogram_quantile" => Func::Quantile,
            "histogram_fraction" => Func::Fraction,
            _ => return None,
        })
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Func::Count => "histogram_count",
            Func::Sum => "histogram_sum",
            Func::Avg => "histogram_avg",
            Func::Stddev => "histogram_stddev",
            Func::Stdvar => "histogram_stdvar",
            Func::Quantile => "histogram_quantile",
            Func::Fraction => "histogram_fraction",
        }
    }

    /// Whether the function takes classic histograms too.
    pub fn reads_classic(&self) -> bool {
        matches!(self, Func::Quantile | Func::Fraction)
    }
}

/// A function with its scalar arguments.
#[derive(Debug, Clone, Copy)]
struct Bound {
    func: Func,
    /// The quantile, or the lower bound of a fraction.
    a: f64,
    /// The upper bound of a fraction.
    b: f64,
}

impl Bound {
    fn native(&self, h: &FloatHistogram) -> f64 {
        match self.func {
            Func::Count => h.count,
            Func::Sum => h.sum,
            Func::Avg => h.sum / h.count,
            Func::Stddev => variance(h).sqrt(),
            Func::Stdvar => variance(h),
            Func::Quantile => quantile::histogram_quantile(self.a, h),
            Func::Fraction => quantile::histogram_fraction(self.a, self.b, h),
        }
    }

    /// Buckets sorted by upper bound.
    fn classic(&self, buckets: &mut Vec<Bucket>) -> f64 {
        match self.func {
            Func::Fraction => quantile::bucket_fraction(self.a, self.b, buckets),
            _ => quantile::bucket_quantile(self.a, buckets),
        }
    }
}

/// Port of upstream `histogramVariance`: every observation is taken to be at
/// the middle of its bucket, on the scale of the buckets.
fn variance(h: &FloatHistogram) -> f64 {
    let mean = h.sum / h.count;
    let (mut variance, mut c) = (0.0, 0.0);
    for bucket in h.all_bucket_iterator() {
        if bucket.count == 0.0 {
            continue;
        }
        let val = if h.uses_custom_buckets() {
            (bucket.upper + bucket.lower) / 2.0
        } else if bucket.lower <= 0.0 && bucket.upper >= 0.0 {
            0.0
        } else {
            let geometric = (bucket.upper * bucket.lower).sqrt();
            if bucket.upper < 0.0 {
                -geometric
            } else {
                geometric
            }
        };
        let delta = val - mean;
        (variance, c) = kahan_inc(bucket.count * delta * delta, variance, c);
    }
    (variance + c) / h.count
}

fn external(e: crate::error::SeriesError) -> DataFusionError {
    DataFusionError::External(Box::new(EngineError::from(e)))
}

/// The function of a literal argument, and its scalars, NULL where it has
/// none.
fn bound(name: &str, literals: [Option<&ScalarValue>; 3]) -> Result<Bound> {
    let func = match literals[0] {
        Some(ScalarValue::Utf8(Some(s))) => Func::parse(s),
        _ => None,
    };
    let Some(func) = func else {
        return plan_err!("{name}: the function must be the name of one, as a string literal");
    };
    let scalar = |v: Option<&ScalarValue>| match v {
        Some(ScalarValue::Float64(v)) => Ok(v.unwrap_or(f64::NAN)),
        _ => plan_err!("{name}: a scalar argument must be a Float64 literal"),
    };
    Ok(Bound {
        func,
        a: scalar(literals[1])?,
        b: scalar(literals[2])?,
    })
}

/// [`VALUE_NAME`] of the `histograms` column.
pub fn value(func: Func, [a, b]: [Option<f64>; 2]) -> Expr {
    value_udf().call(vec![
        col(HISTOGRAMS),
        lit(func.as_str()),
        lit(ScalarValue::Float64(a)),
        lit(ScalarValue::Float64(b)),
    ])
}

pub fn value_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(HistogramValue::default())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct HistogramValue {
    signature: Signature,
}

impl Default for HistogramValue {
    fn default() -> Self {
        Self {
            signature: Signature::exact(
                vec![
                    histograms_type(),
                    DataType::Utf8,
                    DataType::Float64,
                    DataType::Float64,
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for HistogramValue {
    fn name(&self) -> &str {
        VALUE_NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(series::samples_type())
    }

    /// One list per row, never NULL.
    fn return_field_from_args(&self, _: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(
            VALUE_NAME,
            series::samples_type(),
            false,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let literal = |i: usize| match args.args.get(i) {
            Some(ColumnarValue::Scalar(v)) => Some(v),
            _ => None,
        };
        let bound = bound(VALUE_NAME, [literal(1), literal(2), literal(3)])?;
        let histograms = args.args[0].to_array(args.number_rows)?;
        Ok(ColumnarValue::Array(Arc::new(values(&histograms, bound)?)))
    }
}

/// One float per histogram, at its timestamp.
fn values(histograms: &ArrayRef, bound: Bound) -> Result<ListArray> {
    let reader = HistogramsReader::try_new(histograms).map_err(external)?;
    let lists = histograms.as_list::<i32>();
    let offsets = lists.value_offsets();
    let (start, end) = (offsets[0], offsets[lists.len()]);
    let range = start as usize..end as usize;
    let sums = &reader.sums()[range.clone()];
    let counts = &reader.counts()[range.clone()];
    let values: Vec<f64> = match bound.func {
        // No need of the buckets.
        Func::Count => counts.to_vec(),
        Func::Sum => sums.to_vec(),
        Func::Avg => sums.iter().zip(counts).map(|(s, c)| s / c).collect(),
        _ => range
            .clone()
            .map(|i| Ok(bound.native(&reader.get(i)?)))
            .collect::<std::result::Result<_, _>>()
            .map_err(external)?,
    };
    let timestamps = lists.values().as_struct().column(0);
    let entries = StructArray::new(
        series::sample_fields(),
        vec![
            timestamps.slice(range.start, range.len()),
            Arc::new(Float64Array::from(values)),
        ],
        None,
    );
    let offsets: Vec<i32> = offsets.iter().map(|o| o - start).collect();
    Ok(ListArray::new(
        series::sample_item(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(entries),
        None,
    ))
}

/// `promql_histogram_scale(histograms, '*', scalar)`: every histogram times or
/// divided by a float, without the buckets that leaves empty, or for `</` and
/// `>/` what [`FloatHistogram::trim_buckets`] keeps of it.
pub fn scale(op: binary::Op, scalar: f64) -> Expr {
    scale_udf().call(vec![col(HISTOGRAMS), lit(op.as_str()), lit(scalar)])
}

/// `promql_histogram_scale(histograms, 'unary -', -1)`. Unlike a
/// multiplication by -1, upstream's unary minus keeps empty buckets, which a
/// later `* Inf` turns into NaN.
pub fn negate() -> Expr {
    scale_udf().call(vec![col(HISTOGRAMS), lit(NEGATE), lit(-1.0)])
}

pub fn scale_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(Scale::default())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Scale {
    signature: Signature,
}

impl Default for Scale {
    fn default() -> Self {
        Self {
            signature: Signature::exact(
                vec![histograms_type(), DataType::Utf8, DataType::Float64],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for Scale {
    fn name(&self) -> &str {
        SCALE_NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(histograms_type())
    }

    /// One list per row, never NULL.
    fn return_field_from_args(&self, _: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(SCALE_NAME, histograms_type(), false)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let scale: fn(&mut FloatHistogram, f64) = match &args.args[1] {
            ColumnarValue::Scalar(ScalarValue::Utf8(Some(op))) => match op.as_str() {
                "*" => |h, by| {
                    h.mul(by).compact(0);
                },
                "/" => |h, by| {
                    h.div(by).compact(0);
                },
                "</" => |h, at| {
                    h.trim_buckets(at, true);
                },
                ">/" => |h, at| {
                    h.trim_buckets(at, false);
                },
                NEGATE => |h, by| {
                    h.mul(by);
                },
                _ => return plan_err!("{SCALE_NAME}: unknown operator {op:?}"),
            },
            _ => return plan_err!("{SCALE_NAME}: the operator must be a string literal"),
        };
        let ColumnarValue::Scalar(ScalarValue::Float64(Some(by))) = args.args[2] else {
            return plan_err!("{SCALE_NAME}: the scalar must be a Float64 literal");
        };
        let histograms = args.args[0].to_array(args.number_rows)?;
        let reader = HistogramsReader::try_new(&histograms).map_err(external)?;
        let mut out = HistogramsBuilder::default();
        for row in 0..args.number_rows {
            for i in reader.row(row) {
                let mut h = reader.get(i).map_err(external)?;
                scale(&mut h, by);
                out.push(reader.timestamps()[i], &h);
            }
            out.finish_row();
        }
        Ok(ColumnarValue::Array(Arc::new(out.finish())))
    }
}

/// `promql_presence(samples, histograms)`: a 1 wherever a row has a sample of
/// either kind.
pub fn presence() -> Expr {
    presence_udf().call(vec![col(SAMPLES), col(HISTOGRAMS)])
}

pub fn presence_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(Presence::default())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Presence {
    signature: Signature,
}

impl Default for Presence {
    fn default() -> Self {
        Self {
            signature: Signature::exact(
                vec![series::samples_type(), histograms_type()],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for Presence {
    fn name(&self) -> &str {
        PRESENCE_NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(series::samples_type())
    }

    /// One list per row, never NULL.
    fn return_field_from_args(&self, _: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(
            PRESENCE_NAME,
            series::samples_type(),
            false,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let samples = args.args[0].to_array(args.number_rows)?;
        let samples = samples.as_list::<i32>();
        let (floats, _) = series::sample_slices(samples.values().as_struct());
        let histograms = args.args[1].to_array(args.number_rows)?;
        let reader = HistogramsReader::try_new(&histograms).map_err(external)?;
        let mut ts = Vec::new();
        let mut offsets = Vec::with_capacity(args.number_rows + 1);
        offsets.push(0);
        for (row, range) in samples.value_offsets().windows(2).enumerate() {
            let from = ts.len();
            ts.extend_from_slice(&floats[range[0] as usize..range[1] as usize]);
            ts.extend_from_slice(&reader.timestamps()[reader.row(row)]);
            // Two ascending runs, with no timestamp in both.
            ts[from..].sort();
            offsets.push(offset(ts.len())?);
        }
        let ones = vec![1.0; ts.len()];
        let entries = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts)),
                Arc::new(Float64Array::from(ones)),
            ],
            None,
        );
        Ok(ColumnarValue::Array(Arc::new(ListArray::new(
            series::sample_item(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(entries),
            None,
        ))))
    }
}

/// [`BUCKETS_NAME`] over the `samples` column, and over the `histograms`
/// column if there is one.
pub fn buckets(le: Expr, func: Func, args: [Option<f64>; 2], histograms: bool) -> Expr {
    let mut call = vec![
        col(SAMPLES),
        le,
        lit(func.as_str()),
        lit(ScalarValue::Float64(args[0])),
        lit(ScalarValue::Float64(args[1])),
    ];
    if histograms {
        call.push(value(func, args));
    }
    buckets_udaf().call(call)
}

pub fn buckets_udaf() -> AggregateUDF {
    AggregateUDF::new_from_impl(Buckets::default())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Buckets {
    signature: Signature,
}

impl Default for Buckets {
    fn default() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for Buckets {
    fn name(&self) -> &str {
        BUCKETS_NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, given: &[DataType]) -> Result<Vec<DataType>> {
        let mut types = vec![
            series::samples_type(),
            DataType::Utf8View,
            DataType::Utf8,
            DataType::Float64,
            DataType::Float64,
        ];
        if given.len() == types.len() + 1 {
            types.push(series::samples_type());
        }
        if given.len() != types.len() || given[0] != types[0] || given.get(5) != types.get(5) {
            return plan_err!("{BUCKETS_NAME}: expected {types:?}, got {given:?}");
        }
        Ok(types)
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(series::samples_type())
    }

    /// Every group yields a list, possibly empty; never NULL.
    fn is_nullable(&self) -> bool {
        false
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        // The planner always groups, by block if by nothing else.
        not_impl_err!("{BUCKETS_NAME} without a GROUP BY")
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![Arc::new(Field::new(
            format_state_name(args.name, "points"),
            DataType::List(point_item()),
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
        let literal = |i: usize| {
            args.exprs
                .get(i)
                .and_then(|e| (e.as_ref() as &dyn Any).downcast_ref::<Literal>())
                .map(Literal::value)
        };
        let bound = bound(BUCKETS_NAME, [literal(2), literal(3), literal(4)])?;
        Ok(Box::new(Groups::new(bound)))
    }
}

/// One bucket at one step, or what a native histogram answers at it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    ts: i64,
    /// NaN for a native histogram.
    le: f64,
    value: f64,
}

fn point_fields() -> Fields {
    let ts = DataType::Timestamp(TimeUnit::Millisecond, None);
    Fields::from(vec![
        Field::new(series::TIMESTAMP, ts, false),
        Field::new(BUCKET_LABEL, DataType::Float64, false),
        Field::new(series::VALUE, DataType::Float64, false),
    ])
}

fn point_item() -> FieldRef {
    Arc::new(Field::new_list_field(
        DataType::Struct(point_fields()),
        false,
    ))
}

struct Groups {
    bound: Bound,
    points: Vec<Vec<Point>>,
    /// Allocated by the lists in `points`.
    bytes: usize,
}

impl Groups {
    fn new(bound: Bound) -> Self {
        Self {
            bound,
            points: Vec::new(),
            bytes: 0,
        }
    }

    fn extend(&mut self, group: usize, points: impl ExactSizeIterator<Item = Point>) {
        let to = &mut self.points[group];
        let before = to.capacity();
        to.extend(points);
        self.bytes += (to.capacity() - before) * std::mem::size_of::<Point>();
    }

    fn emit(&mut self, emit_to: EmitTo) -> Vec<Vec<Point>> {
        let taken = emit_to.take_needed(&mut self.points);
        let points: usize = taken.iter().map(Vec::capacity).sum();
        self.bytes -= points * std::mem::size_of::<Point>();
        taken
    }

    /// Append the answers of one group to `ts` and `vs`.
    fn answer(
        &self,
        points: &mut [Point],
        buckets: &mut Vec<Bucket>,
        ts: &mut Vec<i64>,
        vs: &mut Vec<f64>,
    ) {
        // NaN last.
        points.sort_by(|a, b| a.ts.cmp(&b.ts).then(a.le.total_cmp(&b.le)));
        for step in points.chunk_by(|a, b| a.ts == b.ts) {
            let (classic, native) = step.split_at(step.partition_point(|p| !p.le.is_nan()));
            let value = match native {
                [] => {
                    buckets.clear();
                    buckets.extend(classic.iter().map(|p| Bucket {
                        upper_bound: p.le,
                        count: p.value,
                    }));
                    self.bound.classic(buckets)
                }
                [native, ..] if classic.is_empty() => native.value,
                _ => continue,
            };
            ts.push(step[0].ts);
            vs.push(value);
        }
    }
}

/// The offset past `len` entries, which Arrow counts in an `i32`.
fn offset(len: usize) -> Result<i32> {
    i32::try_from(len).map_err(|_| {
        DataFusionError::ResourcesExhausted(format!(
            "{BUCKETS_NAME}: {len} samples exceed what an Arrow list can address"
        ))
    })
}

impl GroupsAccumulator for Groups {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        self.points.resize_with(total_num_groups, Vec::new);
        let samples = values[0].as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        let les = values[1].as_string_view();
        let native = values.get(5).map(|native| {
            let lists = native.as_list::<i32>();
            (lists, series::sample_slices(lists.values().as_struct()))
        });
        for (row, &group) in group_indices.iter().enumerate() {
            if filter.is_some_and(|f| f.is_null(row) || !f.value(row)) {
                continue;
            }
            let range = |lists: &ListArray| {
                let offsets = lists.value_offsets();
                offsets[row] as usize..offsets[row + 1] as usize
            };
            let le = if les.is_null(row) { "" } else { les.value(row) };
            if let Some((lists, (ts, vs))) = native {
                let range = range(lists);
                if !range.is_empty() && !le.is_empty() {
                    // It would be a histogram of its own, with a label this
                    // grouping has let go of.
                    return exec_err!(
                        "{BUCKETS_NAME}: a native histogram with an `{BUCKET_LABEL}` label is not supported"
                    );
                }
                let points = range.map(|i| Point {
                    ts: ts[i],
                    le: f64::NAN,
                    value: vs[i],
                });
                self.extend(group, points);
            }
            // Upstream warns about the others, which are no buckets.
            if let Some(le) = go_parse_float(le).filter(|le| !le.is_nan()) {
                let points = range(samples).map(|i| Point {
                    ts: ts[i],
                    le,
                    value: vs[i],
                });
                self.extend(group, points);
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let mut groups = self.emit(emit_to);
        let mut offsets = Vec::with_capacity(groups.len() + 1);
        offsets.push(0);
        let (mut ts, mut vs, mut buckets) = (Vec::new(), Vec::new(), Vec::new());
        for points in &mut groups {
            self.answer(points, &mut buckets, &mut ts, &mut vs);
            offsets.push(offset(ts.len())?);
        }
        let entries = StructArray::new(
            series::sample_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from(ts)),
                Arc::new(Float64Array::from(vs)),
            ],
            None,
        );
        Ok(Arc::new(ListArray::new(
            series::sample_item(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(entries),
            None,
        )))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let groups = self.emit(emit_to);
        let mut offsets = Vec::with_capacity(groups.len() + 1);
        offsets.push(0);
        let mut len = 0;
        for points in &groups {
            len += points.len();
            offsets.push(offset(len)?);
        }
        let points = || groups.iter().flatten();
        let entries = StructArray::new(
            point_fields(),
            vec![
                Arc::new(TimestampMillisecondArray::from_iter_values(
                    points().map(|p| p.ts),
                )),
                Arc::new(Float64Array::from_iter_values(points().map(|p| p.le))),
                Arc::new(Float64Array::from_iter_values(points().map(|p| p.value))),
            ],
            None,
        );
        Ok(vec![Arc::new(ListArray::new(
            point_item(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(entries),
            None,
        ))])
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        self.points.resize_with(total_num_groups, Vec::new);
        let lists = values[0].as_list::<i32>();
        let entries = lists.values().as_struct();
        let ts = entries.column(0).as_primitive::<TimestampMillisecondType>();
        let le = entries.column(1).as_primitive::<Float64Type>().values();
        let vs = entries.column(2).as_primitive::<Float64Type>().values();
        let offsets = lists.value_offsets();
        for (row, &group) in group_indices.iter().enumerate() {
            let points = (offsets[row] as usize..offsets[row + 1] as usize).map(|i| Point {
                ts: ts.values()[i],
                le: le[i],
                value: vs[i],
            });
            self.extend(group, points);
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
        let mut groups = Groups::new(self.bound);
        groups.update_batch(values, &each, filter, rows)?;
        groups.state(EmitTo::All)
    }

    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.points.capacity() * std::mem::size_of::<Vec<Point>>()
            + self.bytes
    }
}
