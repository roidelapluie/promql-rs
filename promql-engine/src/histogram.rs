//! Native-histogram samples in Arrow: the optional `histograms` column of
//! the canonical series shape.
//!
//! ```text
//! histograms   List<Struct<timestamp: Timestamp(ms), histogram: Struct<
//!                counter_reset_hint: UInt8,
//!                schema: Int32,
//!                zero_threshold, zero_count, count, sum: Float64,
//!                positive, negative: Struct<
//!                  spans: List<Struct<offset: Int32, length: UInt32>>,
//!                  bucket_counts: List<Float64>>,
//!                custom_values: List<Float64>>>>
//! ```
//!
//! It is Prometheus's `promql.Series.Histograms` next to `Floats`: a second
//! list per row rather than a nullable field inside a float sample, so the
//! `samples` type, and every kernel typed on it, is the same with or without
//! histograms. A source declares the column only for a selection that holds
//! histogram samples; a float-only selection keeps the shape it always had.
//! One timestamp is in at most one of the two lists.
//!
//! Fields follow `histogram.FloatHistogram`, bucket counts absolute. The two
//! sides are grouped as OpenTelemetry's Arrow protocol groups them, but bucket
//! indexes are Prometheus's: bucket 0 is `(1/base, 1]` here and `(1, base]`
//! there, and spans can skip empty buckets where OTAP lists every one.
//!
//! A stale
//! marker is a histogram whose `sum` is StaleNaN, as upstream marks one, so
//! `sum` must keep its exact bits. Nothing is nullable.
//!
//! Only an instant selector reads the column so far. Planning any operator
//! over a selection that carries it fails rather than answering from the
//! floats alone.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, Float64Array, Int32Array, ListArray, StructArray,
    TimestampMillisecondArray, UInt32Array, UInt8Array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Fields, Float64Type, Int32Type, TimestampMillisecondType,
    UInt32Type, UInt8Type,
};
use promql_model::histogram::{CounterResetHint, FloatHistogram, Span};

use crate::error::SeriesError;
use crate::series::{timestamp_type, LIST_ITEM, TIMESTAMP};

/// The optional column of the canonical shape holding histogram samples.
pub const HISTOGRAMS: &str = "histograms";
/// The histogram of one entry of [`HISTOGRAMS`], next to its timestamp.
pub const HISTOGRAM: &str = "histogram";

/// The integer a [`CounterResetHint`] is stored as: upstream's `iota` order.
fn hint_to_u8(hint: CounterResetHint) -> u8 {
    match hint {
        CounterResetHint::UnknownCounterReset => 0,
        CounterResetHint::CounterReset => 1,
        CounterResetHint::NotCounterReset => 2,
        CounterResetHint::GaugeType => 3,
    }
}

fn hint_from_u8(hint: u8) -> Result<CounterResetHint, SeriesError> {
    Ok(match hint {
        0 => CounterResetHint::UnknownCounterReset,
        1 => CounterResetHint::CounterReset,
        2 => CounterResetHint::NotCounterReset,
        3 => CounterResetHint::GaugeType,
        other => {
            return Err(SeriesError::Invalid(format!(
                "`counter_reset_hint` is {other}, expected 0 to 3"
            )))
        }
    })
}

fn span_fields() -> Fields {
    Fields::from(vec![
        Field::new("offset", DataType::Int32, false),
        Field::new("length", DataType::UInt32, false),
    ])
}

fn item(data_type: DataType) -> FieldRef {
    Arc::new(Field::new(LIST_ITEM, data_type, false))
}

/// The buckets of one side of a histogram.
fn side_fields() -> Fields {
    Fields::from(vec![
        Field::new(
            "spans",
            DataType::List(item(DataType::Struct(span_fields()))),
            false,
        ),
        Field::new(
            "bucket_counts",
            DataType::List(item(DataType::Float64)),
            false,
        ),
    ])
}

/// The fields of one histogram, in the order the arrays are laid out.
pub fn histogram_fields() -> Fields {
    Fields::from(vec![
        Field::new("counter_reset_hint", DataType::UInt8, false),
        Field::new("schema", DataType::Int32, false),
        Field::new("zero_threshold", DataType::Float64, false),
        Field::new("zero_count", DataType::Float64, false),
        Field::new("count", DataType::Float64, false),
        Field::new("sum", DataType::Float64, false),
        Field::new("positive", DataType::Struct(side_fields()), false),
        Field::new("negative", DataType::Struct(side_fields()), false),
        Field::new(
            "custom_values",
            DataType::List(item(DataType::Float64)),
            false,
        ),
    ])
}

/// The two fields of one histogram sample.
pub fn histogram_sample_fields() -> Fields {
    Fields::from(vec![
        Field::new(TIMESTAMP, timestamp_type(), false),
        Field::new(HISTOGRAM, DataType::Struct(histogram_fields()), false),
    ])
}

/// The type of the [`HISTOGRAMS`] column.
pub fn histograms_type() -> DataType {
    DataType::List(item(DataType::Struct(histogram_sample_fields())))
}

/// Where a list ends. Past `i32::MAX` entries a wrapped offset would hand
/// DataFusion a corrupt list.
fn list_end(len: usize) -> i32 {
    i32::try_from(len).expect("more than i32::MAX entries in one histogram column")
}

/// One `List<Float64>` child under construction.
#[derive(Debug)]
struct FloatLists {
    values: Vec<f64>,
    offsets: Vec<i32>,
}

impl Default for FloatLists {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            offsets: vec![0],
        }
    }
}

impl FloatLists {
    fn push(&mut self, values: &[f64]) {
        self.values.extend_from_slice(values);
        self.offsets.push(list_end(self.values.len()));
    }

    fn finish(self) -> ArrayRef {
        Arc::new(ListArray::new(
            item(DataType::Float64),
            OffsetBuffer::new(self.offsets.into()),
            Arc::new(Float64Array::from(self.values)),
            None,
        ))
    }
}

/// One `List<Struct<offset, length>>` child under construction.
#[derive(Debug)]
struct SpanLists {
    starts: Vec<i32>,
    lengths: Vec<u32>,
    offsets: Vec<i32>,
}

impl Default for SpanLists {
    fn default() -> Self {
        Self {
            starts: Vec::new(),
            lengths: Vec::new(),
            offsets: vec![0],
        }
    }
}

impl SpanLists {
    fn push(&mut self, spans: &[Span]) {
        self.starts.extend(spans.iter().map(|s| s.offset));
        self.lengths.extend(spans.iter().map(|s| s.length));
        self.offsets.push(list_end(self.starts.len()));
    }

    fn finish(self) -> ArrayRef {
        Arc::new(ListArray::new(
            item(DataType::Struct(span_fields())),
            OffsetBuffer::new(self.offsets.into()),
            Arc::new(StructArray::new(
                span_fields(),
                vec![
                    Arc::new(Int32Array::from(self.starts)),
                    Arc::new(UInt32Array::from(self.lengths)),
                ],
                None,
            )),
            None,
        ))
    }
}

/// One side's `Struct<spans, bucket_counts>` under construction.
#[derive(Debug, Default)]
struct Side {
    spans: SpanLists,
    bucket_counts: FloatLists,
}

impl Side {
    fn push(&mut self, spans: &[Span], bucket_counts: &[f64]) {
        self.spans.push(spans);
        self.bucket_counts.push(bucket_counts);
    }

    fn finish(self) -> ArrayRef {
        Arc::new(StructArray::new(
            side_fields(),
            vec![self.spans.finish(), self.bucket_counts.finish()],
            None,
        ))
    }
}

/// Rows of a [`HISTOGRAMS`] column under construction.
///
/// Samples go to the open row until [`finish_row`](Self::finish_row); a row
/// may hold none.
#[derive(Debug)]
pub struct HistogramsBuilder {
    ts: Vec<i64>,
    hints: Vec<u8>,
    schemas: Vec<i32>,
    zero_thresholds: Vec<f64>,
    zero_counts: Vec<f64>,
    counts: Vec<f64>,
    sums: Vec<f64>,
    positive: Side,
    negative: Side,
    custom_values: FloatLists,
    offsets: Vec<i32>,
}

impl Default for HistogramsBuilder {
    fn default() -> Self {
        Self {
            ts: Vec::new(),
            hints: Vec::new(),
            schemas: Vec::new(),
            zero_thresholds: Vec::new(),
            zero_counts: Vec::new(),
            counts: Vec::new(),
            sums: Vec::new(),
            positive: Side::default(),
            negative: Side::default(),
            custom_values: FloatLists::default(),
            offsets: vec![0],
        }
    }
}

impl HistogramsBuilder {
    /// Append one sample to the open row.
    pub fn push(&mut self, t: i64, h: &FloatHistogram) {
        self.ts.push(t);
        self.hints.push(hint_to_u8(h.counter_reset_hint));
        self.schemas.push(h.schema);
        self.zero_thresholds.push(h.zero_threshold);
        self.zero_counts.push(h.zero_count);
        self.counts.push(h.count);
        self.sums.push(h.sum);
        self.positive.push(&h.positive_spans, &h.positive_buckets);
        self.negative.push(&h.negative_spans, &h.negative_buckets);
        self.custom_values.push(&h.custom_values);
    }

    /// Close the open row.
    pub fn finish_row(&mut self) {
        self.offsets.push(list_end(self.ts.len()));
    }

    /// What the buffers own.
    pub(crate) fn size(&self) -> usize {
        let f64s = [
            &self.zero_thresholds,
            &self.zero_counts,
            &self.counts,
            &self.sums,
            &self.positive.bucket_counts.values,
            &self.negative.bucket_counts.values,
            &self.custom_values.values,
        ];
        let i32s = [
            &self.schemas,
            &self.positive.spans.starts,
            &self.positive.spans.offsets,
            &self.positive.bucket_counts.offsets,
            &self.negative.spans.starts,
            &self.negative.spans.offsets,
            &self.negative.bucket_counts.offsets,
            &self.custom_values.offsets,
            &self.offsets,
        ];
        let u32s = [&self.positive.spans.lengths, &self.negative.spans.lengths];
        self.ts.capacity() * 8
            + self.hints.capacity()
            + f64s.iter().map(|v| v.capacity() * 8).sum::<usize>()
            + i32s.iter().map(|v| v.capacity() * 4).sum::<usize>()
            + u32s.iter().map(|v| v.capacity() * 4).sum::<usize>()
    }

    /// Every finished row. Samples pushed after the last
    /// [`finish_row`](Self::finish_row) belong to no row and are a caller's
    /// bug.
    pub fn finish(self) -> ListArray {
        debug_assert_eq!(self.offsets.last().copied(), Some(list_end(self.ts.len())));
        let histograms = StructArray::new(
            histogram_fields(),
            vec![
                Arc::new(UInt8Array::from(self.hints)),
                Arc::new(Int32Array::from(self.schemas)),
                Arc::new(Float64Array::from(self.zero_thresholds)),
                Arc::new(Float64Array::from(self.zero_counts)),
                Arc::new(Float64Array::from(self.counts)),
                Arc::new(Float64Array::from(self.sums)),
                self.positive.finish(),
                self.negative.finish(),
                self.custom_values.finish(),
            ],
            None,
        );
        ListArray::new(
            item(DataType::Struct(histogram_sample_fields())),
            OffsetBuffer::new(self.offsets.into()),
            Arc::new(StructArray::new(
                histogram_sample_fields(),
                vec![
                    Arc::new(TimestampMillisecondArray::from(self.ts)),
                    Arc::new(histograms),
                ],
                None,
            )),
            None,
        )
    }
}

/// The samples of one row of a [`HISTOGRAMS`] column, in order.
pub fn histograms_at(
    column: &ArrayRef,
    row: usize,
) -> Result<Vec<(i64, FloatHistogram)>, SeriesError> {
    if column.data_type() != &histograms_type() {
        return Err(SeriesError::Invalid(format!(
            "`{HISTOGRAMS}` is {}, expected {}",
            column.data_type(),
            histograms_type()
        )));
    }
    let samples = column.as_list::<i32>().value(row);
    let samples = samples.as_struct();
    let ts = samples.column(0).as_primitive::<TimestampMillisecondType>();
    let h = samples.column(1).as_struct();
    let f64_at = |field: usize, i: usize| h.column(field).as_primitive::<Float64Type>().value(i);
    let floats_at = |lists: &ArrayRef, i: usize| {
        lists
            .as_list::<i32>()
            .value(i)
            .as_primitive::<Float64Type>()
            .values()
            .to_vec()
    };
    let spans_at = |lists: &ArrayRef, i: usize| {
        let spans = lists.as_list::<i32>().value(i);
        let spans = spans.as_struct();
        let offsets = spans.column(0).as_primitive::<Int32Type>().values();
        let lengths = spans.column(1).as_primitive::<UInt32Type>().values();
        offsets
            .iter()
            .zip(lengths)
            .map(|(&offset, &length)| Span { offset, length })
            .collect()
    };
    let (positive, negative) = (h.column(6).as_struct(), h.column(7).as_struct());
    (0..samples.len())
        .map(|i| {
            let histogram = FloatHistogram {
                counter_reset_hint: hint_from_u8(h.column(0).as_primitive::<UInt8Type>().value(i))?,
                schema: h.column(1).as_primitive::<Int32Type>().value(i),
                zero_threshold: f64_at(2, i),
                zero_count: f64_at(3, i),
                count: f64_at(4, i),
                sum: f64_at(5, i),
                positive_spans: spans_at(positive.column(0), i),
                negative_spans: spans_at(negative.column(0), i),
                positive_buckets: floats_at(positive.column(1), i),
                negative_buckets: floats_at(negative.column(1), i),
                custom_values: floats_at(h.column(8), i).into(),
            };
            Ok((ts.value(i), histogram))
        })
        .collect()
}

/// The heap a histogram owns, custom bounds included whoever shares them.
pub(crate) fn heap_size(h: &FloatHistogram) -> usize {
    (h.positive_spans.capacity() + h.negative_spans.capacity()) * std::mem::size_of::<Span>()
        + (h.positive_buckets.capacity() + h.negative_buckets.capacity() + h.custom_values.len())
            * std::mem::size_of::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selector::{is_stale, STALE_NAN_BITS};

    fn exponential() -> FloatHistogram {
        FloatHistogram {
            counter_reset_hint: CounterResetHint::GaugeType,
            schema: -2,
            zero_threshold: 0.001,
            zero_count: 2.5,
            count: 21.5,
            sum: -0.0,
            positive_spans: vec![
                Span {
                    offset: -3,
                    length: 2,
                },
                Span {
                    offset: 4,
                    length: 1,
                },
            ],
            negative_spans: vec![Span {
                offset: 1,
                length: 1,
            }],
            positive_buckets: vec![1.0, 7.0, 3.0],
            negative_buckets: vec![8.0],
            custom_values: Vec::new().into(),
        }
    }

    fn custom() -> FloatHistogram {
        FloatHistogram {
            schema: -53,
            count: 3.0,
            sum: 4.5,
            positive_spans: vec![Span {
                offset: 0,
                length: 2,
            }],
            positive_buckets: vec![1.0, 2.0],
            custom_values: vec![0.5, 1.0].into(),
            ..FloatHistogram::default()
        }
    }

    /// Rows keep their own samples, an empty row included, and every field
    /// comes back: the lists of one histogram must not shift into the next.
    #[test]
    fn histograms_round_trip_by_row() {
        let mut builder = HistogramsBuilder::default();
        builder.push(10, &exponential());
        builder.push(20, &custom());
        builder.finish_row();
        builder.finish_row();
        builder.push(30, &exponential());
        builder.finish_row();
        let column: ArrayRef = Arc::new(builder.finish());

        assert_eq!(column.data_type(), &histograms_type());
        assert_eq!(column.len(), 3);
        assert_eq!(
            histograms_at(&column, 0).unwrap(),
            [(10, exponential()), (20, custom())]
        );
        assert_eq!(histograms_at(&column, 1).unwrap(), []);
        assert_eq!(histograms_at(&column, 2).unwrap(), [(30, exponential())]);

        let sliced = column.slice(2, 1);
        assert_eq!(histograms_at(&sliced, 0).unwrap(), [(30, exponential())]);
    }

    #[test]
    fn every_counter_reset_hint_round_trips() {
        use CounterResetHint::*;
        for hint in [
            UnknownCounterReset,
            CounterReset,
            NotCounterReset,
            GaugeType,
        ] {
            assert_eq!(hint_from_u8(hint_to_u8(hint)).unwrap(), hint);
        }
        assert!(hint_from_u8(4).is_err());
    }

    /// A stale marker is the bits of `sum`, and `-0` is not `0`.
    #[test]
    fn float_bits_survive() {
        let stale = FloatHistogram {
            sum: f64::from_bits(STALE_NAN_BITS),
            ..FloatHistogram::default()
        };
        let mut builder = HistogramsBuilder::default();
        builder.push(0, &stale);
        builder.push(1, &exponential());
        builder.finish_row();
        let column: ArrayRef = Arc::new(builder.finish());
        let read = histograms_at(&column, 0).unwrap();
        assert!(is_stale(read[0].1.sum));
        assert_eq!(read[1].1.sum.to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn another_type_is_refused() {
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![1.0]));
        let e = histograms_at(&floats, 0).unwrap_err();
        assert!(e.to_string().contains("`histograms` is Float64"), "{e}");
    }
}
