//! Series-contiguous port of Prometheus's `evalSeries` / `matrixIterSlice`
//! (`promql/engine.go`, 83962c35). Only one identity is open per partition.
//! An ID or block transition closes it before consuming the next row; source
//! batch boundaries do not close it. The source guarantees contiguity and
//! chronology, so no identity table or provenance checks belong here.
//!
//! Output builders own completed rows, bounded by row/sample budgets (except
//! one indivisible oversized row). Push and close share a sample/step budget
//! per poll; a pending raw row and the fold's edge/step cursors survive yields.
//! Range value folds, Arrow bulk append/finish and destruction are indivisible:
//! this is cooperative numerical progress, not wall-clock preemption.
//! Owned labels and finalized samples coexist
//! with their destination at reservation checkpoints. Native Arrow estimates
//! charge the pending raw batch (unless [`gather`] does) and canonical output independently; these
//! estimates are not RSS or bounds on opaque allocation owners.
//!
//! Over a source that carries `histograms`, a row's two sample lists are
//! merged by timestamp and the selector walks tags, the samples' ordinals, in
//! place of values: it copies what it picks, so the kernel and the float path
//! are the same with or without histograms. Once a row is walked, only the
//! samples picked from it and the one a later step may still pick are decoded.

use std::collections::BTreeSet;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, ListArray, RecordBatch, RecordBatchOptions, StringViewBuilder,
    StructArray,
};
use datafusion::arrow::datatypes::{
    DataType, FieldRef, Fields, Schema, SchemaRef, TimestampMillisecondType,
};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, plan_err, resources_err, Result, ScalarValue};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::functions::core::{get_field, getfield::GetFieldFunc, named_struct};
use datafusion::physical_expr::equivalence::ProjectionMapping;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::utils::{collect_columns, reassign_expr_columns};
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, OrderingRequirements, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::coop::cooperative;
use datafusion::physical_plan::execution_plan::{EmissionType, SchedulingType};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, Gauge, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::projection::{
    remove_unnecessary_projections, ProjectionExec, ProjectionExpr,
};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, Distribution, ExecutionPlan,
    InputDistributionRequirements, Partitioning, PlanProperties, ReplaceChildrenOptions,
};
use futures::{Stream, StreamExt};

use super::{evaluated_columns, state};
use crate::buffer::{EvalContext, HistogramUse, Kernel, PushCursor, WorkBudget};
use crate::error::{EngineError, SeriesError};
use crate::gather;
use crate::histogram::{Entries, HistogramsBuilder, HistogramsReader, Payload, HISTOGRAMS};
use crate::params::Params;
use crate::range::{Fold, RangeOp, Window};
use crate::range_histogram;
use crate::selector::{is_stale, STALE_NAN_BITS};
use crate::series::{
    self, Block, SamplesBuilder, BLOCK_END, BLOCK_START, LABELS, SAMPLES, SERIES_ID,
};

const BATCH_SAMPLES: usize = 1 << 20;
const INPUT_ROWS: usize = 8192;
/// Histogram data a batch holds, unless a single row exceeds it: a sample can
/// hold thousands of buckets, so the sample limit alone bounds neither the
/// memory nor the `i32` offsets of the bucket lists.
const BATCH_HISTOGRAM_BYTES: usize = 64 << 20;
// Shared by ingestion, sample-edge movement, sweep pops, and remaining steps.
// Row caps alone cannot make one large raw row or EOF close cooperative.
const WORK_UNITS: usize = 32_768;

/// Evaluates consecutive chunks independently in each source partition.
/// IDs are raw-input dependencies only. Evaluation never advertises them as
/// an output hash or claims group uniqueness from a source's opaque identity.
#[derive(Debug)]
pub(crate) struct SeriesEvalExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    grid: Params,
    kernel: Kernel,
    metrics: ExecutionPlanMetricsSet,
    // A canonical-order subset; native ProjectionExec owns presentation.
    projection: Vec<usize>,
}
impl SeriesEvalExec {
    pub(crate) fn try_new(
        input: Arc<dyn ExecutionPlan>,
        kernel: Kernel,
        grid: Params,
    ) -> Result<Self> {
        let input_schema = input.schema();
        let histograms = input_schema.index_of(HISTOGRAMS).is_ok();
        let fields = evaluated_columns(kernel, histograms)
            .into_iter()
            .map(|name| input_schema.field_with_name(name).cloned().map(Arc::new))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        match input_schema.field_with_name(SERIES_ID)?.data_type() {
            DataType::UInt64 => {}
            DataType::FixedSizeBinary(width) if *width > 0 => {}
            dtype => return plan_err!("series evaluation does not support series_id type {dtype}"),
        }
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            input_schema.metadata().clone(),
        ));
        let ordering = [PhysicalSortExpr::new_default(Arc::new(
            Column::new_with_schema(BLOCK_START, &schema).expect("canonical"),
        ))];
        // Co-location does not imply DataFusion hashing, nor any order among IDs.
        let properties = PlanProperties::new(
            EquivalenceProperties::new_with_orderings(schema, [ordering.to_vec()]),
            Partitioning::UnknownPartitioning(input.properties().partitioning.partition_count()),
            EmissionType::Both,
            input.properties().boundedness,
        )
        .with_scheduling_type(SchedulingType::Cooperative);
        let projection = (0..properties.eq_properties.schema().fields().len()).collect();
        Ok(Self {
            input,
            properties: Arc::new(properties),
            grid,
            kernel,
            metrics: ExecutionPlanMetricsSet::new(),
            projection,
        })
    }

    // Called on a fresh evaluator with indices into its canonical schema.
    fn with_projection(mut self, projection: Vec<usize>) -> Result<Self> {
        debug_assert!(projection.windows(2).all(|pair| pair[0] < pair[1]));
        let schema = self.schema();
        let mapping = ProjectionMapping::from_indices(&projection, &schema)?;
        let schema = Arc::new(schema.project(&projection)?);
        self.properties = PlanProperties::new(
            self.properties.eq_properties.project(&mapping, schema),
            self.properties.partitioning.clone(),
            EmissionType::Both,
            self.properties.boundedness,
        )
        .with_scheduling_type(SchedulingType::Cooperative)
        .into();
        self.projection = projection;
        Ok(self)
    }
}
impl DisplayAs for SeriesEvalExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SeriesEvalExec: kernel={:?}, grid={:?}{}",
            self.kernel,
            self.grid,
            if !self.projection.contains(&0) {
                ", labels pruned"
            } else {
                ""
            }
        )
    }
}
impl ExecutionPlan for SeriesEvalExec {
    fn name(&self) -> &str {
        "SeriesEvalExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        // A hash requirement would shuffle raw chunks and destroy contiguity.
        InputDistributionRequirements::new(vec![Distribution::UnspecifiedDistribution])
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![Some(OrderingRequirements::from(
            LexOrdering::new([BLOCK_START].map(|name| {
                PhysicalSortExpr::new_default(Arc::new(
                    Column::new_with_schema(name, &self.input.schema()).expect("canonical"),
                ))
            }))
            .expect("block ordering"),
        ))]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions {
                children_properties: ChildrenPropertiesMode::Recompute,
            },
        )
    }
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children.try_into().map_err(|_| {
            datafusion::error::DataFusionError::Internal(
                "SeriesEvalExec takes exactly one child".into(),
            )
        })?;
        Ok(Arc::new(
            Self::try_new(input, self.kernel, self.grid)?
                .with_projection(self.projection.clone())?,
        ))
    }
    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let schema = self.schema();
        let mut indices = BTreeSet::new();
        for expression in projection.expr() {
            for column in collect_columns(&expression.expr) {
                // Rebinding by name must not silently repair a stale column index.
                if schema
                    .fields()
                    .get(column.index())
                    .is_none_or(|f| f.name() != column.name())
                {
                    return Ok(None);
                }
                indices.insert(column.index());
            }
        }
        let indices: Vec<_> = indices.into_iter().collect();
        let input = project_raw_input(self.input.clone(), projection.expr(), &schema)?;
        // Output pruning still applies when the source declines input pruning.
        if input.is_none() && indices.len() == self.projection.len() {
            return Ok(None);
        }
        let pruned = Self::try_new(
            input.unwrap_or_else(|| self.input.clone()),
            self.kernel,
            self.grid,
        )?
        .with_projection(indices.iter().map(|&i| self.projection[i]).collect())?;
        let pruned_schema = pruned.schema();
        let expressions = projection
            .expr()
            .iter()
            .map(|expression| {
                Ok(ProjectionExpr {
                    expr: reassign_expr_columns(expression.expr.clone(), &pruned_schema)?,
                    alias: expression.alias.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let residual = ProjectionExec::try_new_with_schema_metadata(
            expressions,
            Arc::new(pruned),
            &projection.schema(),
        )?;
        Ok(Some(
            remove_unnecessary_projections(Arc::new(residual))?.data,
        ))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if context.session_config().batch_size() == 0 {
            return internal_err!("series evaluation requires a positive session batch size");
        }
        let input = self.input.execute(partition, context.clone())?;
        let schema = input.schema();
        let DataType::Struct(fields) = schema.field_with_name(LABELS)?.data_type() else {
            return internal_err!("series evaluation needs canonical labels");
        };
        let DataType::List(sample_item) = schema.field_with_name(SAMPLES)?.data_type() else {
            unreachable!("trusted source samples shape");
        };
        Ok(Box::pin(cooperative(SeriesStream {
            input: Some(input),
            input_accounted: gather::accounts_for(&self.input),
            histograms: schema
                .index_of(HISTOGRAMS)
                .ok()
                .map(|_| self.kernel.histogram_use()),
            merged: None,
            payloads: Payloads::default(),
            schema: self.schema(),
            fields: fields.clone(),
            sample_item: sample_item.clone(),
            projection: self.projection.clone(),
            grid: self.grid,
            kernel: self.kernel,
            batch_size: context.session_config().batch_size().min(i32::MAX as usize),
            pending: None,
            push_cursor: PushCursor::default(),
            input_bytes: 0,
            block: None,
            current: None,
            output: None,
            output_ready: false,
            reservation: MemoryConsumer::new(format!("SeriesEvalExec[{partition}]"))
                .register(&context.runtime_env().memory_pool),
            baseline: BaselineMetrics::new(&self.metrics, partition),
            memory: MetricBuilder::new(&self.metrics).mem_used(partition),
            peak_memory: MetricBuilder::new(&self.metrics).gauge("peak_mem_used", partition),
        })))
    }
}

// None requires the whole struct; an empty set requires no labels.
fn required_labels(expressions: &[ProjectionExpr], schema: &Schema) -> Option<BTreeSet<String>> {
    fn static_field(expr: &Arc<dyn PhysicalExpr>, labels: usize) -> Option<&str> {
        let function = expr.downcast_ref::<ScalarFunctionExpr>()?;
        if !function.fun().inner().is::<GetFieldFunc>() {
            return None;
        }
        let [base, field] = function.args() else {
            return None;
        };
        if base.downcast_ref::<Column>()?.index() != labels {
            return None;
        }
        field
            .downcast_ref::<Literal>()?
            .value()
            .try_as_str()
            .flatten()
    }
    fn collect_fields(
        expr: &Arc<dyn PhysicalExpr>,
        labels: usize,
        names: &mut BTreeSet<String>,
    ) -> Option<()> {
        if let Some(name) = static_field(expr, labels) {
            names.insert(name.to_owned());
        } else if expr
            .downcast_ref::<Column>()
            .is_some_and(|c| c.index() == labels)
        {
            return None;
        } else {
            for child in expr.children() {
                collect_fields(child, labels, names)?;
            }
        }
        Some(())
    }
    let mut names = BTreeSet::new();
    if let Ok(index) = schema.index_of(LABELS) {
        for expression in expressions {
            collect_fields(&expression.expr, index, &mut names)?;
        }
    }
    Some(names)
}

fn project_raw_input(
    input: Arc<dyn ExecutionPlan>,
    expressions: &[ProjectionExpr],
    output_schema: &Schema,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let schema = input.schema();
    let labels = schema.field_with_name(LABELS)?;
    let DataType::Struct(fields) = labels.data_type() else {
        return Ok(None);
    };
    // Rebuilding a nullable struct from its children would lose parent validity.
    if labels.is_nullable()
        || fields.iter().any(|f| {
            f.is_nullable() || f.data_type() != &series::label_type() || f.name().is_empty()
        })
        || fields
            .windows(2)
            .any(|pair| pair[0].name() >= pair[1].name())
    {
        return Ok(None);
    }
    let retained = match required_labels(expressions, output_schema) {
        None => fields.clone(),
        Some(names) => {
            let retained: Fields = fields
                .iter()
                .filter(|f| names.contains(f.name()))
                .cloned()
                .collect();
            if retained.len() != names.len() {
                return Ok(None);
            }
            retained
        }
    };
    let required = [
        LABELS,
        SAMPLES,
        BLOCK_START,
        BLOCK_END,
        SERIES_ID,
        HISTOGRAMS,
    ];
    let all_required = schema
        .fields()
        .iter()
        .all(|f| required.contains(&f.name().as_str()));
    if retained.len() == fields.len() && all_required {
        return Ok(None);
    }
    let mut raw = Vec::with_capacity(required.len());
    for (index, field) in schema.fields().iter().enumerate() {
        if !required.contains(&field.name().as_str()) {
            continue;
        }
        let expr: Arc<dyn PhysicalExpr> = if field.name() == LABELS
            && retained.len() != fields.len()
        {
            if retained.is_empty() {
                Arc::new(Literal::new_with_metadata(
                    ScalarValue::Struct(Arc::new(StructArray::new_empty_fields(1, None))),
                    Some(field.metadata().into()),
                ))
            } else {
                let labels: Arc<dyn PhysicalExpr> = Arc::new(Column::new(LABELS, index));
                let config = Arc::default();
                let get_field = get_field();
                let mut args: Vec<Arc<dyn PhysicalExpr>> = Vec::with_capacity(2 * retained.len());
                for child in &retained {
                    let name: Arc<dyn PhysicalExpr> =
                        Arc::new(Literal::new(ScalarValue::Utf8(Some(child.name().clone()))));
                    args.push(name.clone());
                    args.push(Arc::new(ScalarFunctionExpr::new(
                        "get_field",
                        get_field.clone(),
                        vec![labels.clone(), name],
                        child.clone(),
                        Arc::clone(&config),
                    )));
                }
                // SQL named_struct inference would make the children nullable and drop their metadata.
                Arc::new(ScalarFunctionExpr::new(
                    "named_struct",
                    named_struct(),
                    args,
                    Arc::new(
                        field
                            .as_ref()
                            .clone()
                            .with_data_type(DataType::Struct(retained.clone())),
                    ),
                    config,
                ))
            }
        } else {
            Arc::new(Column::new(field.name(), index))
        };
        raw.push(ProjectionExpr {
            expr,
            alias: field.name().clone(),
        });
    }
    let projection = ProjectionExec::try_new(raw, input.clone())?;
    input.try_swapping_with_projection(&projection)
}

// Only the open identity is owned. Binary IDs are opaque, including zero bytes.
enum SeriesId {
    U64(u64),
    Binary(Box<[u8]>),
}
impl SeriesId {
    fn copy(ids: &ArrayRef, row: usize) -> Self {
        match ids.data_type() {
            DataType::UInt64 => Self::U64(
                ids.as_primitive::<datafusion::arrow::datatypes::UInt64Type>()
                    .value(row),
            ),
            DataType::FixedSizeBinary(_) => {
                Self::Binary(ids.as_fixed_size_binary().value(row).into())
            }
            _ => unreachable!("bound ID type"),
        }
    }
    fn matches(&self, ids: &ArrayRef, row: usize) -> bool {
        match self {
            Self::U64(id) => {
                *id == ids
                    .as_primitive::<datafusion::arrow::datatypes::UInt64Type>()
                    .value(row)
            }
            Self::Binary(id) => id.as_ref() == ids.as_fixed_size_binary().value(row),
        }
    }
    fn heap_size(&self) -> usize {
        match self {
            Self::U64(_) => 0,
            Self::Binary(id) => id.len(),
        }
    }
}

/// What a kernel walks in place of a sample: its ordinal in the series,
/// which is a small integer and so never the bits of a stale marker, or the
/// marker.
fn sample_tag(ordinal: u64, stale: bool) -> f64 {
    f64::from_bits(if stale { STALE_NAN_BITS } else { ordinal })
}

/// A raw row with both its sample lists merged by timestamp, floats first.
/// Kept while the push is suspended.
struct MergedRow {
    /// Ordinal in the series of the row's first sample.
    first: u64,
    ts: Vec<i64>,
    tags: Vec<f64>,
}

impl MergedRow {
    fn new(first: u64, row: &RawRow<'_>) -> Self {
        let len = row.ts.len() + row.histograms.len();
        let mut merged = Self {
            first,
            ts: Vec::with_capacity(len),
            tags: Vec::with_capacity(len),
        };
        let mut push = |t: i64, v: f64| {
            merged
                .tags
                .push(sample_tag(first + merged.ts.len() as u64, is_stale(v)));
            merged.ts.push(t);
        };
        let mut floats = row.ts.iter().zip(row.vs).peekable();
        for i in row.histograms.clone() {
            let t = row.reader.timestamps()[i];
            while let Some((&t, &v)) = floats.next_if(|(float_t, _)| **float_t <= t) {
                push(t, v);
            }
            push(t, row.reader.sums()[i]);
        }
        for (&t, &v) in floats {
            push(t, v);
        }
        merged
    }

    /// The floats of the row as they are. A stale marker in place of each
    /// histogram is no sample either, and passes the same timestamps.
    fn of_floats(row: &RawRow<'_>) -> Self {
        let mut merged = Self::new(0, row);
        let mut floats = row.ts.iter().zip(row.vs).peekable();
        for (t, tag) in merged.ts.iter().zip(&mut merged.tags) {
            let float = floats.next_if(|(float_t, _)| *float_t == t);
            *tag = float.map_or(f64::from_bits(STALE_NAN_BITS), |(_, v)| *v);
        }
        merged
    }

    fn heap_size(&self) -> usize {
        self.ts.capacity() * 8 + self.tags.capacity() * 8
    }

    /// Decode the sample `ordinal` stands for, undoing the merge.
    fn payload(&self, row: &RawRow<'_>, ordinal: u64) -> Result<Payload> {
        let i = (ordinal - self.first) as usize;
        let t = self.ts[i];
        let histogram_ts = &row.reader.timestamps()[row.histograms.clone()];
        let float = i - histogram_ts.partition_point(|h| *h < t);
        if row.ts.get(float) == Some(&t) {
            return Ok(Payload::Float(row.vs[float]));
        }
        let before = row.ts.partition_point(|f| *f <= t);
        let histogram = row.reader.get(row.histograms.start + i - before);
        histogram.map(Payload::Histogram).map_err(external)
    }
}

/// The two sample lists of one raw row.
struct RawRow<'a> {
    ts: &'a [i64],
    vs: &'a [f64],
    reader: &'a HistogramsReader<'a>,
    histograms: std::ops::Range<usize>,
}

/// The samples of the open series that are answers, or that a later step may
/// still read.
#[derive(Default)]
struct Payloads {
    /// Samples walked so far.
    walked: u64,
    /// Evaluated samples whose payload is in `picked`.
    settled: usize,
    /// By ascending ordinal, each once however many steps picked it. What a
    /// kernel computed from its window is numbered in the order computed.
    picked: Vec<(u64, Payload)>,
    /// The only sample a later step can pick that none has picked yet.
    candidate: Option<(u64, Payload)>,
    /// For a kernel that folds its window: the samples of the last one, or all
    /// a later one can read of the rows let go.
    window: Vec<(u64, Payload)>,
    /// Heap of the histograms in all three.
    bytes: usize,
}

impl Payloads {
    fn heap_size(&self) -> usize {
        let slots = self.picked.capacity() + self.window.capacity();
        self.bytes + slots * std::mem::size_of::<(u64, Payload)>()
    }

    /// Make `window` start with the samples `tags` stand for. They start no
    /// earlier than those of the previous call.
    fn cover(&mut self, tags: &[f64], decode: impl Fn(u64) -> Result<Payload>) -> Result<()> {
        let first = tags.first().map_or(u64::MAX, |tag| tag.to_bits());
        let left = self.window.partition_point(|(o, _)| *o < first);
        for (_, payload) in self.window.drain(..left) {
            self.bytes -= payload.heap_size();
        }
        for tag in tags.iter().skip(self.window.len()) {
            let ordinal = tag.to_bits();
            let payload = decode(ordinal)?;
            self.bytes += payload.heap_size();
            self.window.push((ordinal, payload));
        }
        debug_assert!(tags
            .iter()
            .zip(&self.window)
            .all(|(tag, (o, _))| tag.to_bits() == *o));
        Ok(())
    }

    /// The value of a window of tags: a float, or what stands for the
    /// histogram computed where the kernel `answers` with them.
    fn fold(
        &mut self,
        fold: Fold,
        w: &Window,
        budget: &mut WorkBudget,
        answers: bool,
        decode: impl Fn(u64) -> Result<Payload>,
    ) -> Result<Option<f64>> {
        if w.vs.is_empty() {
            return Ok(None);
        }
        self.cover(w.vs, decode)?;
        let samples = &self.window[..w.vs.len()];
        let read: usize = samples.iter().map(|(_, p)| p.heap_size()).sum();
        budget.account_kernel(read / std::mem::size_of::<f64>());
        let value = range_histogram::evaluate(fold, w, samples)
            .map_err(|e| external(SeriesError::Invalid(e.to_string())))?;
        Ok(match value {
            Some(Payload::Float(v)) if !answers => Some(v),
            None => None,
            Some(payload) => {
                debug_assert!(answers);
                let ordinal = self.picked.len() as u64;
                self.bytes += payload.heap_size();
                self.picked.push((ordinal, payload));
                Some(f64::from_bits(ordinal))
            }
        })
    }

    /// Keep what the walk since the last call picked and its new candidate,
    /// and let go of the previous one. `decode` reads the row just walked.
    fn settle(
        &mut self,
        fold: &state::SeriesFold,
        context: &EvalContext,
        decode: impl Fn(u64) -> Result<Payload>,
    ) -> Result<()> {
        let mut previous = self.candidate.take();
        let mut take = |bytes: &mut usize, ordinal: u64| -> Result<(u64, Payload)> {
            if let Some(kept) = previous.take_if(|(o, _)| *o == ordinal) {
                return Ok(kept);
            }
            let payload = decode(ordinal)?;
            *bytes += payload.heap_size();
            Ok((ordinal, payload))
        };
        for (_, tag) in fold.out.iter().skip(self.settled) {
            let ordinal = tag.to_bits();
            if self.picked.last().is_none_or(|(o, _)| *o != ordinal) {
                self.picked.push(take(&mut self.bytes, ordinal)?);
            }
        }
        self.settled = fold.out.len();
        let latest = fold.latest(context).filter(|tag| !is_stale(*tag));
        if let Some(ordinal) = latest.map(f64::to_bits) {
            if self.picked.last().is_none_or(|(o, _)| *o != ordinal) {
                self.candidate = Some(take(&mut self.bytes, ordinal)?);
            }
        }
        if let Some((_, dropped)) = previous {
            self.bytes -= dropped.heap_size();
        }
        Ok(())
    }

    /// The evaluated samples of `out`, all settled.
    fn resolve<'a>(
        &'a self,
        out: &'a state::SingleSeriesSamples,
    ) -> impl Iterator<Item = (i64, &'a Payload)> {
        // Steps ascend, so the samples they pick do too.
        let mut at = 0;
        out.iter().map(move |(t, tag)| {
            while self.picked[at].0 != tag.to_bits() {
                at += 1;
            }
            (t, &self.picked[at].1)
        })
    }
}

struct CurrentSeries {
    id: SeriesId,
    fold: state::SeriesFold,
    labels: Option<Vec<String>>,
    label_bytes: usize,
    sealed: bool,
}
impl CurrentSeries {
    fn size(&self) -> Result<usize> {
        self.id
            .heap_size()
            .checked_add(self.label_bytes)
            .and_then(|bytes| bytes.checked_add(self.fold.heap_size()))
            .ok_or_else(charge_overflow)
    }
}

struct CurrentBlock {
    bounds: Block,
    context: EvalContext,
}

// These are ordinary Arrow builders, not a collection of finalized folds.
// One batch never straddles a block edge, including blocks with no query steps.
struct Output {
    bounds: Block,
    samples: SamplesBuilder,
    sample_count: usize,
    histograms: Option<HistogramsBuilder>,
    labels: Option<Vec<StringViewBuilder>>,
}
impl Output {
    fn new(bounds: Block, fields: &Fields, needs_labels: bool, histograms: bool) -> Self {
        Self {
            bounds,
            samples: SamplesBuilder::default(),
            sample_count: 0,
            histograms: histograms.then(HistogramsBuilder::default),
            labels: needs_labels.then(|| {
                fields
                    .iter()
                    .map(|_| StringViewBuilder::with_capacity(0))
                    .collect()
            }),
        }
    }
    fn size(&self) -> Result<usize> {
        let labels = self.labels.as_ref().map_or(Ok(0), |builders| {
            let slots = builders
                .capacity()
                .checked_mul(std::mem::size_of::<StringViewBuilder>())
                .ok_or_else(charge_overflow)?;
            builders.iter().try_fold(slots, |bytes, builder| {
                bytes
                    .checked_add(builder.allocated_size())
                    .ok_or_else(charge_overflow)
            })
        })?;
        (self.samples.size() - std::mem::size_of::<SamplesBuilder>())
            .checked_add(labels)
            .and_then(|bytes| bytes.checked_add(self.histogram_bytes()))
            .ok_or_else(charge_overflow)
    }
    fn rows(&self) -> usize {
        self.samples.rows()
    }
    fn histogram_bytes(&self) -> usize {
        self.histograms.as_ref().map_or(0, HistogramsBuilder::size)
    }
}

fn external(e: SeriesError) -> datafusion::error::DataFusionError {
    datafusion::error::DataFusionError::External(Box::new(EngineError::from(e)))
}

fn charge_overflow() -> datafusion::error::DataFusionError {
    datafusion::error::DataFusionError::ResourcesExhausted(
        "series evaluation memory charge overflow".into(),
    )
}

// SamplesBuilder uses canonical fields. The boundary promises the source's
// nested metadata too, even if samples are projected away. Rewrap only Arrow
// headers: copying the finished payload would add a second output allocation.
fn samples_with_declared_fields(samples: ListArray, item: &FieldRef) -> Result<ListArray> {
    if samples.data_type() == &DataType::List(item.clone()) {
        return Ok(samples);
    }
    let DataType::Struct(fields) = item.data_type() else {
        unreachable!("trusted source sample item shape");
    };
    let (_, offsets, values, nulls) = samples.into_parts();
    let values = values.as_struct();
    let values = StructArray::try_new(
        fields.clone(),
        values.columns().to_vec(),
        values.nulls().cloned(),
    )?;
    Ok(ListArray::try_new(
        item.clone(),
        offsets,
        Arc::new(values),
        nulls,
    )?)
}

/// Fields are dropped from the first to the last: what was read goes before the
/// input, which can hold its reservation, and all goes before `reservation`.
struct SeriesStream {
    // The complete arrays remain charged until the last raw row is consumed,
    // even while a finished output prefix waits for downstream demand.
    pending: Option<(RecordBatch, usize)>,
    input: Option<SendableRecordBatchStream>,
    /// What the kernel does with `histograms`, where the input carries it.
    histograms: Option<HistogramUse>,
    merged: Option<MergedRow>,
    /// Of `current`. Not a field of it: float series must not pay for its size.
    payloads: Payloads,
    schema: SchemaRef,
    fields: Fields,
    sample_item: FieldRef,
    projection: Vec<usize>,
    grid: Params,
    kernel: Kernel,
    batch_size: usize,
    push_cursor: PushCursor,
    input_bytes: usize,
    // The input has its batch reserved until it is polled again.
    input_accounted: bool,
    block: Option<CurrentBlock>,
    current: Option<CurrentSeries>,
    output: Option<Output>,
    output_ready: bool,
    reservation: MemoryReservation,
    baseline: BaselineMetrics,
    memory: Gauge,
    peak_memory: Gauge,
}
impl SeriesStream {
    fn size(&self) -> Result<usize> {
        let current = self.current.as_ref().map_or(Ok(0), CurrentSeries::size)?;
        let output = self.output.as_ref().map_or(Ok(0), Output::size)?;
        std::mem::size_of::<Self>()
            .checked_add(self.input_bytes)
            .and_then(|bytes| {
                let merged = self.merged.as_ref();
                bytes.checked_add(merged.map_or(0, MergedRow::heap_size))
            })
            .and_then(|bytes| bytes.checked_add(self.payloads.heap_size()))
            .and_then(|bytes| bytes.checked_add(current))
            .and_then(|bytes| bytes.checked_add(output))
            .ok_or_else(charge_overflow)
    }
    fn charge(&self, extra: usize) -> Result<()> {
        let bytes = self
            .size()?
            .checked_add(extra)
            .ok_or_else(charge_overflow)?;
        self.reservation.try_resize(bytes)?;
        self.memory.set(bytes);
        self.peak_memory.set_max(bytes);
        Ok(())
    }
    fn release(&mut self) {
        // In this order: the input can hold the reservation of what is pending.
        self.pending = None;
        self.input = None;
        self.merged = None;
        self.payloads = Payloads::default();
        self.push_cursor = PushCursor::default();
        self.input_bytes = 0;
        self.current = None;
        self.block = None;
        self.output = None;
        self.output_ready = false;
        self.reservation.free();
        self.memory.set(0);
    }
    fn has_output(&self) -> bool {
        self.output
            .as_ref()
            .is_some_and(|output| output.rows() != 0)
    }
    fn needs_labels(&self) -> bool {
        self.projection.contains(&0)
    }

    #[cfg(test)]
    fn finish_series(&mut self) -> Result<bool> {
        self.finish_series_budgeted(&mut WorkBudget::new(usize::MAX))
    }

    // False means close must resume, or its sealed row cannot join the current
    // output within its sample budget. Neither case opens the next identity.
    fn finish_series_budgeted(&mut self, budget: &mut WorkBudget) -> Result<bool> {
        let Some(current) = self.current.as_mut() else {
            return Ok(true);
        };
        if !current.sealed {
            let released =
                |ordinal| internal_err!("sample {ordinal} was read after its row was released");
            let context = &self.block.as_ref().expect("open block").context;
            let finished = if let Some(HistogramUse::Fold { answers }) = self.histograms {
                let mut failed = None;
                let payloads = &mut self.payloads;
                let finished = current
                    .fold
                    .finish_folding(context, budget, |fold, w, budget| {
                        let value = payloads.fold(fold, w, budget, answers, released);
                        value.unwrap_or_else(|e| {
                            failed.get_or_insert(e);
                            None
                        })
                    });
                failed.map_or(Ok(finished), Err)?
            } else {
                current.fold.finish_output_budgeted(context, budget)
            };
            current.sealed = finished;
            // Closing may grow finalized output while old sweep/window capacity
            // still lives. A failed checkpoint must not be rescued by freeing it.
            self.charge(0)?;
            if !finished {
                return Ok(false);
            }
            if self.histograms == Some(HistogramUse::Pick) {
                // Closing picks the candidate or nothing.
                let current = self.current.as_ref().expect("sealed series");
                let context = &self.block.as_ref().expect("open block").context;
                self.payloads.settle(&current.fold, context, released)?;
            }
            self.current
                .as_mut()
                .expect("sealed series")
                .fold
                .release_input();
            self.charge(0)?;
        }
        let current = self.current.as_ref().expect("sealed series");
        let count = current.fold.out.len();
        let existing = self.output.as_ref().map_or(0, |output| output.sample_count);
        if self.has_output() && existing.saturating_add(count) > BATCH_SAMPLES {
            self.output_ready = true;
            return Ok(false);
        }
        let total = state::checked_sample_count([existing, count])?;
        if self.keeps_payloads() {
            let mut row = Entries::default();
            for (_, payload) in self.payloads.resolve(&current.fold.out) {
                if let Payload::Histogram(h) = payload {
                    row.add(h);
                }
            }
            let builder = self.output.as_ref().and_then(|o| o.histograms.as_ref());
            let batch = builder.map_or(row, |b| b.entries().plus(row));
            if self.has_output() && (batch.bytes() > BATCH_HISTOGRAM_BYTES || !batch.addressable())
            {
                self.output_ready = true;
                return Ok(false);
            }
            if !row.addressable() {
                return resources_err!(
                    "series evaluation: one series' native histograms exceed what an Arrow list can address"
                );
            }
            // Before the copy, not after it.
            self.charge(row.bytes())?;
        }
        if self.output.is_none() {
            self.output = Some(Output::new(
                self.block.as_ref().expect("open block").bounds,
                &self.fields,
                self.needs_labels(),
                self.keeps_payloads(),
            ));
        }
        let output = self.output.as_mut().expect("output builders");
        let current = self.current.as_ref().expect("sealed series");
        if let Some(histograms) = &mut output.histograms {
            for (t, payload) in self.payloads.resolve(&current.fold.out) {
                match payload {
                    Payload::Float(v) => output.samples.push(t, *v),
                    Payload::Histogram(h) => histograms.push(t, h),
                }
            }
            histograms.finish_row();
        } else {
            current.fold.out.append_to(&mut output.samples);
        }
        output.samples.finish_row();
        output.sample_count = total;
        if let Some(builders) = &mut output.labels {
            for (builder, value) in builders
                .iter_mut()
                .zip(current.labels.as_ref().expect("owned labels"))
            {
                builder.append_value(value);
            }
        }
        // Both owned labels/results and their copied destination must fit.
        self.charge(0)?;
        self.current = None;
        if self.histograms.is_some() {
            self.payloads = Payloads::default();
        }
        let output = self.output.as_ref().expect("finished output row");
        self.output_ready = output.rows() >= self.batch_size
            || total >= BATCH_SAMPLES
            || output.histogram_bytes() >= BATCH_HISTOGRAM_BYTES;
        self.charge(0)?;
        Ok(true)
    }

    /// Whether the answers may be histograms, and so are in `payloads`.
    fn keeps_payloads(&self) -> bool {
        self.histograms.is_some() && self.kernel.answers_histograms()
    }

    /// Fail if a kernel that cannot have histograms would read one at these
    /// times, as `matrixSelector` does. It does so for a stale marker as well.
    fn refuse(&self, histograms: &[i64]) -> Result<()> {
        let context = &self.block.as_ref().expect("open block").context;
        let Kernel::Range(RangeOp::Extend(boundary)) = self.kernel else {
            return internal_err!("{:?} reads histograms", self.kernel);
        };
        if context.steps() == 0 {
            return Ok(());
        }
        let p = context.params();
        let at = p.at_ms.unwrap_or(p.start_ms);
        // What an earlier chunk has passed is not read.
        let passed = self.current.as_ref().and_then(|c| c.fold.passed());
        let after = passed.max(Some(p.read_start(at)));
        let first = histograms.partition_point(|t| Some(*t) <= after);
        if histograms.get(first).is_some_and(|t| *t <= p.read_end(at)) {
            let e = EngineError::Query(format!(
                "{} modifier is not supported with histograms",
                boundary.as_str()
            ));
            return Err(datafusion::error::DataFusionError::External(Box::new(e)));
        }
        Ok(())
    }

    /// Push a row that may hold histograms; false if it must resume.
    fn push_merged(&mut self, row: &RawRow<'_>, budget: &mut WorkBudget) -> Result<bool> {
        let context = &self.block.as_ref().expect("open block").context;
        let merged = match self.merged.take() {
            Some(merged) => merged,
            None if self.histograms == Some(HistogramUse::Refuse) => {
                self.refuse(&row.reader.timestamps()[row.histograms.clone()])?;
                MergedRow::of_floats(row)
            }
            None => MergedRow::new(self.payloads.walked, row),
        };
        let current = self.current.as_mut().expect("open series");
        if merged.ts.is_empty() {
            return Ok(true);
        }
        let (ts, tags) = (&merged.ts, &merged.tags);
        let cursor = &mut self.push_cursor;
        let decode = |ordinal| merged.payload(row, ordinal);
        let finished = if let Some(HistogramUse::Fold { answers }) = self.histograms {
            let mut failed = None;
            let payloads = &mut self.payloads;
            let fold = |fold, w: &Window<'_>, budget: &mut WorkBudget| {
                let value = payloads.fold(fold, w, budget, answers, decode);
                value.unwrap_or_else(|e| {
                    failed.get_or_insert(e);
                    None
                })
            };
            let finished = current
                .fold
                .push_folding(context, ts, tags, cursor, budget, fold);
            failed.map_or(Ok(finished), Err)?
        } else {
            current
                .fold
                .push_budgeted(context, ts, tags, cursor, budget)
        };
        if !finished {
            self.merged = Some(merged);
            return Ok(false);
        }
        self.payloads.walked += merged.ts.len() as u64;
        match self.histograms {
            Some(HistogramUse::Pick) => self.payloads.settle(&current.fold, context, decode)?,
            Some(HistogramUse::Fold { .. }) => self.payloads.cover(current.fold.live(), decode)?,
            Some(HistogramUse::Presence | HistogramUse::Refuse) | None => {}
        }
        // What was decoded may be large: do not wait for the end of the batch.
        self.charge(merged.heap_size())?;
        Ok(true)
    }

    #[cfg(test)]
    fn update(&mut self, batch: &RecordBatch, from: usize) -> Result<usize> {
        self.update_budgeted(batch, from, &mut WorkBudget::new(usize::MAX))
    }

    fn update_budgeted(
        &mut self,
        batch: &RecordBatch,
        from: usize,
        budget: &mut WorkBudget,
    ) -> Result<usize> {
        let samples = batch
            .column_by_name(SAMPLES)
            .expect("bound source column")
            .as_list::<i32>();
        let (ts, vs) = series::sample_slices(samples.values().as_struct());
        let offsets = samples.value_offsets();
        let reader = batch
            .column_by_name(HISTOGRAMS)
            .map(HistogramsReader::try_new)
            .transpose()
            .map_err(external)?;
        let starts = batch
            .column_by_name(BLOCK_START)
            .expect("bound source column")
            .as_primitive::<TimestampMillisecondType>();
        let ends = batch
            .column_by_name(BLOCK_END)
            .expect("bound source column")
            .as_primitive::<TimestampMillisecondType>();
        let ids = batch
            .column_by_name(SERIES_ID)
            .expect("bound source column");
        let until = batch
            .num_rows()
            .min(from.saturating_add(self.batch_size.min(INPUT_ROWS)));
        for row in from..until {
            if budget.exhausted() {
                self.charge(0)?;
                return Ok(row);
            }
            let bounds = Block {
                start_ms: starts.value(row),
                end_ms: ends.value(row),
            };
            let changed_block = self.block.as_ref().map(|block| block.bounds) != Some(bounds);
            let changed_id = self
                .current
                .as_ref()
                .is_some_and(|current| !current.id.matches(ids, row));
            if changed_block || changed_id {
                if !self.finish_series_budgeted(budget)? || self.output_ready {
                    return Ok(row);
                }
                if changed_block {
                    if self.has_output() {
                        self.output_ready = true;
                        return Ok(row);
                    }
                    let context = EvalContext::new(self.kernel, self.grid.for_block(bounds));
                    self.block = Some(CurrentBlock {
                        bounds,
                        context: match self.histograms {
                            Some(HistogramUse::Refuse) | None => context,
                            Some(_) => context.over_ordinals(),
                        },
                    });
                }
            }
            if self.current.is_none() {
                let labels = self.needs_labels().then(|| {
                    state::copy_label_values(
                        batch
                            .column_by_name(LABELS)
                            .expect("bound source column")
                            .as_struct(),
                        row,
                    )
                });
                let label_bytes = labels
                    .as_ref()
                    .map_or(Ok(0), state::label_values_heap_size)?;
                self.current = Some(CurrentSeries {
                    id: SeriesId::copy(ids, row),
                    fold: state::SeriesFold::new(&self.block.as_ref().expect("open block").context),
                    labels,
                    label_bytes,
                    sealed: false,
                });
            }
            let (a, b) = (offsets[row] as usize, offsets[row + 1] as usize);
            if let Some(reader) = &reader {
                let b = if samples.is_null(row) { a } else { b };
                let raw = RawRow {
                    ts: &ts[a..b],
                    vs: &vs[a..b],
                    reader,
                    histograms: reader.row(row),
                };
                if !self.push_merged(&raw, budget)? {
                    self.charge(0)?;
                    return Ok(row);
                }
            } else if a != b && !samples.is_null(row) {
                let finished = self
                    .current
                    .as_mut()
                    .expect("open series")
                    .fold
                    .push_budgeted(
                        &self.block.as_ref().expect("open block").context,
                        &ts[a..b],
                        &vs[a..b],
                        &mut self.push_cursor,
                        budget,
                    );
                if !finished {
                    self.charge(0)?;
                    return Ok(row);
                }
            }
            self.push_cursor = PushCursor::default();
        }
        self.charge(0)?;
        Ok(until)
    }

    fn emit(&mut self) -> Result<RecordBatch> {
        let output = self.output.as_mut().expect("completed output");
        let n = output.rows();
        debug_assert_ne!(n, 0);
        let samples: ArrayRef = Arc::new(samples_with_declared_fields(
            output.samples.take_all(),
            &self.sample_item,
        )?);
        let [start, end] = output.bounds.columns(n);
        let labels: Option<ArrayRef> = if let Some(builders) = &mut output.labels {
            Some(if builders.is_empty() {
                Arc::new(StructArray::new_empty_fields(n, None))
            } else {
                let columns = builders
                    .iter_mut()
                    .map(|builder| Arc::new(builder.finish()) as ArrayRef)
                    .collect();
                Arc::new(StructArray::try_new(self.fields.clone(), columns, None)?)
            })
        } else {
            None
        };
        let histograms = output
            .histograms
            .as_mut()
            .map(|builder| Arc::new(std::mem::take(builder).finish()) as ArrayRef);
        // Canonical locals stay live even when projected away.
        let canonical = [
            labels.as_ref(),
            Some(&samples),
            Some(&start),
            Some(&end),
            histograms.as_ref(),
        ];
        let output_bytes = canonical
            .iter()
            .flatten()
            .try_fold(0usize, |bytes, array| {
                bytes
                    .checked_add(array.get_array_memory_size())
                    .ok_or_else(charge_overflow)
            })?;
        self.charge(output_bytes)?;
        let columns = self
            .projection
            .iter()
            .map(|&index| canonical[index].expect("retained column").clone())
            .collect();
        let batch = RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(n)),
        )?;
        drop(labels);
        drop(samples);
        drop(start);
        drop(end);
        drop(histograms);
        self.output = None;
        self.output_ready = false;
        if self.input.is_none() && self.current.is_none() && self.pending.is_none() {
            self.release();
        } else {
            self.charge(0)?;
        }
        Ok(batch)
    }

    fn poll_inner(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<RecordBatch>>> {
        let compute = self.baseline.elapsed_compute().clone();
        let mut budget = WorkBudget::new(WORK_UNITS);
        for _ in 0..16 {
            if self.output_ready {
                let timer = compute.timer();
                let batch = self.emit();
                timer.done();
                return Poll::Ready(Some(batch));
            }
            if let Some((batch, from)) = self.pending.take() {
                let timer = compute.timer();
                let updated = self.update_budgeted(&batch, from, &mut budget);
                timer.done();
                match updated {
                    Ok(row) if row < batch.num_rows() => self.pending = Some((batch, row)),
                    Ok(_) => {
                        drop(batch);
                        self.input_bytes = 0;
                    }
                    Err(e) => return Poll::Ready(Some(Err(e))),
                }
                if let Err(e) = self.charge(0) {
                    return Poll::Ready(Some(Err(e)));
                }
                if !self.output_ready {
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                continue;
            }
            if self.input.is_none() {
                let timer = compute.timer();
                let finished = self.finish_series_budgeted(&mut budget);
                timer.done();
                match finished {
                    Err(e) => return Poll::Ready(Some(Err(e))),
                    Ok(false) if !self.output_ready => {
                        cx.waker().wake_by_ref();
                        return Poll::Pending;
                    }
                    _ => {}
                }
                if self.has_output() {
                    self.output_ready = true;
                    continue;
                }
                self.release();
                return Poll::Ready(None);
            }
            match self.input.as_mut().expect("live input").poll_next_unpin(cx) {
                Poll::Pending if self.has_output() => {
                    self.output_ready = true;
                }
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(Some(Ok(batch))) => {
                    self.input_bytes = match self.input_accounted {
                        true => gather::bytes_made_above(&batch),
                        false => batch.get_array_memory_size(),
                    };
                    self.pending = Some((batch, 0));
                    if let Err(e) = self.charge(0) {
                        return Poll::Ready(Some(Err(e)));
                    }
                }
                Poll::Ready(None) => self.input = None,
            }
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}
impl Stream for SeriesStream {
    type Item = Result<RecordBatch>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = self.poll_inner(cx);
        if matches!(poll, Poll::Ready(Some(Err(_)))) {
            self.release();
        }
        self.baseline.record_poll(poll)
    }
}
impl RecordBatchStream for SeriesStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}
impl Drop for SeriesStream {
    fn drop(&mut self) {
        self.memory.set(0);
    }
}

#[cfg(test)]
mod tests;
