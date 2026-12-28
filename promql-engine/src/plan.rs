//! From a parsed expression to a DataFusion [`LogicalPlan`].
//!
//! The planner walks the expression tree once, bottom up. Every node
//! yields a plan in the canonical schema plus the label names that schema
//! carries — the next node up needs those to decide its own labels.
//! Whatever is not planned is [`EngineError::Unsupported`], **named**: the
//! differential suite counts those by feature, so a precise name is how
//! progress becomes a number rather than "red".
//!
//! Selector and range evaluation share a typed logical boundary; everything
//! above it is stock DataFusion with one of this crate's functions in it:
//!
//! ```text
//! sum by (pod) (rate(http_requests_total[5m]))
//!
//! Projection: promql_labels('pod', __group__pod) AS labels, samples, block_start, block_end
//!   Aggregate: groupBy=[block_start, block_end, get_field(labels, 'pod') AS __group__pod],
//!              aggr=[promql_aggregate(samples, 'sum') AS samples]
//!     Projection: promql_labels(…without __name__) AS labels, samples, block_start, block_end
//!       SeriesEval: rate(samples[5m], …) per series per block
//!         TableScan: selector_0        ← SelectorTable over SeriesSource::select
//! ```
//!
//! SeriesEval lowers directly to the sole ID-contiguous evaluator, producing
//! canonical evaluated rows without exposing store IDs. Every upper group
//! key leads with the block so an aggregation holds partials for one block.
//! Each node projects back to canonical column order, because everything
//! above reads the shape by position through [`series::validate`].
//!
//! The `__group__` prefix on a group key keeps a label named `labels`
//! or `samples` from colliding with the engine's own columns; see
//! [`labels::group_exprs`]. [`labels::regroup`] restores the bare name.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use datafusion::catalog::Session;
use datafusion::common::{Column, ScalarValue};
use datafusion::datasource::{provider_as_source, MemTable, TableProvider};
use datafusion::functions::core::expr_fn::{get_field, named_struct};
use datafusion::functions::string::expr_fn::concat_ws;
use datafusion::functions_aggregate::expr_fn::array_agg;
use datafusion::logical_expr::{col, lit, LogicalPlan, LogicalPlanBuilder};
use promql_parser::ast::{
    AggregateExpr, AtModifier, BinaryExpr, Call, Expr, MatrixSelector, SubqueryExpr, UnaryExpr,
    VectorMatchCardinality, VectorSelector,
};
use promql_parser::token::ItemType;

use crate::absent;
use crate::aggregate::{self, Op};
use crate::aggregate_histogram;
use crate::aggregate_k;
use crate::aggregate_quantile;
use crate::binary;
use crate::buffer::Kernel;
use crate::drop_name::{self, Reads, DROP_NAME};
use crate::elementwise;
use crate::engine::EngineOptions;
use crate::error::EngineError;
use crate::gather::Gather;
use crate::histogram::HISTOGRAMS;
use crate::histogram_fn;
use crate::labels;
use crate::limit_ratio;
use crate::matcher::{effective_matchers, METRIC_NAME};
use crate::merge_series;
use crate::params::{step_count, Params, Reach};
use crate::range::{Boundary, Func, RangeOp};
use crate::relabel;
use crate::selector;
use crate::series::{Block, Series, BLOCK_END, BLOCK_START, LABELS, SAMPLES, SERIES_ID};
use crate::series_eval::SeriesEval;
use crate::sort;
use crate::source::{Grouping, SelectHints, SelectorTable, SeriesSource};
use crate::step_param::StepParam;
use crate::subquery;
use crate::to_scalar;
use crate::value_type::{value_type, ValueType};
use crate::{scalar, series};

const CLEANUP_STAGE: &str = "cleanup";

/// Whether the result order is the root sort's, read through the cleanup
/// [`Planner::cleanup`] stacks over it.
pub(crate) fn result_is_sorted(plan: &LogicalPlan) -> bool {
    let below_cleanup = match plan {
        LogicalPlan::Projection(projection) => match projection.input.as_ref() {
            LogicalPlan::SubqueryAlias(alias)
                if alias
                    .alias
                    .table()
                    .starts_with(&format!("{CLEANUP_STAGE}_")) =>
            {
                alias.input.as_ref()
            }
            _ => plan,
        },
        _ => plan,
    };
    matches!(below_cleanup, LogicalPlan::Sort(_))
}

/// The range a query is evaluated over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeQuery {
    pub start_ms: i64,
    pub end_ms: i64,
    pub step_ms: i64,
    /// Prometheus's `--query.lookback-delta`, 5m by default.
    pub lookback_ms: i64,
}

impl RangeQuery {
    pub const DEFAULT_LOOKBACK: Duration = Duration::from_secs(5 * 60);

    pub fn new(start_ms: i64, end_ms: i64, step_ms: i64) -> Self {
        Self {
            start_ms,
            end_ms,
            step_ms,
            lookback_ms: millis(Self::DEFAULT_LOOKBACK),
        }
    }
}

/// Timestamps stay i64 milliseconds (Prometheus convention); this is the
/// one point where a `Duration` constant crosses into that world.
fn millis(d: Duration) -> i64 {
    i64::try_from(d.as_millis()).expect("duration exceeds i64 millis")
}

/// Checks the caller's range and returns it with the lookback resolved.
///
/// The bound on `start_ms`, `end_ms` and `lookback_ms` is what keeps the
/// kernels' `step - offset_ms - window_ms` (`selector.rs`, `buffer.rs`,
/// `range.rs`) and `select_range` inside an `i64`: a step lies in
/// `[start, end]` or is the `@` time, and each of the three terms is at most
/// `MAX_TIME_MS`, so the sum stays below `3 * MAX_TIME_MS < i64::MAX`. An
/// anchored or smoothed read start (`extended.rs`) subtracts the lookback
/// as a fourth term, and `4 * MAX_TIME_MS` still fits. The
/// per-selector `@`, offset and range checks use the same bound, so the
/// terms compose. The kernels saturate or wrap rather than fail, which
/// would turn an out-of-range query into an empty result.
fn validate(query: &RangeQuery) -> Result<RangeQuery, EngineError> {
    if query.step_ms <= 0 {
        return Err(EngineError::Query(format!(
            "step must be positive, got {}ms",
            query.step_ms
        )));
    }
    // Without this the failure surfaces as a store ordering error, which
    // blames the store for the caller's mistake.
    if query.start_ms > query.end_ms {
        return Err(EngineError::Query(format!(
            "end {}ms is before start {}ms",
            query.end_ms, query.start_ms
        )));
    }
    check_time_bound("the start", query.start_ms)?;
    check_time_bound("the end", query.end_ms)?;
    let mut query = *query;
    // Ports `Engine.NewRangeQuery` (`engine.go`): `lookbackDelta <= 0`
    // takes the engine's value, which is 5m unless configured (`NewEngine`
    // replaces 0 with `defaultLookbackDelta`). Zero would otherwise
    // give every selector an empty window and no rows.
    if query.lookback_ms <= 0 {
        query.lookback_ms = millis(RangeQuery::DEFAULT_LOOKBACK);
    }
    check_time_bound("the lookback", query.lookback_ms)?;
    Ok(query)
}

/// Plan `expr` as `NewRangeQuery` (`promql/engine.go` at 83962c35)
/// would run it: a value per step, so only a scalar or an instant vector
/// has a plan.
pub async fn plan(
    state: &dyn Session,
    source: &dyn SeriesSource,
    expr: &Expr,
    query: &RangeQuery,
    options: &EngineOptions,
) -> Result<LogicalPlan, EngineError> {
    // Every query comes through here, so this covers a `RangeQuery` built
    // as a struct literal as well as through `new`.
    let query = &validate(query)?;
    check_expr(expr)?;
    // `NewRangeQuery` refuses every expression type but these two. A
    // string and a range vector are answered only by an instant query,
    // which [`crate::Engine::instant_query_async`] gives them without
    // the grid this plan is built over.
    let typ = value_type(expr);
    if !matches!(typ, ValueType::Scalar | ValueType::Vector) {
        return Err(EngineError::Query(format!(
            "invalid expression type \"{}\" for range query, must be Scalar or instant Vector",
            typ.as_str()
        )));
    }
    plan_grid(state, source, expr, query, options).await
}

/// Plan `expr` as `execEvalStmt` runs an instant query: a range of one
/// step whose answer is read as the expression's own type, so a range
/// selector is planned here and refused by [`plan`].
pub async fn plan_instant(
    state: &dyn Session,
    source: &dyn SeriesSource,
    expr: &Expr,
    at_ms: i64,
    options: &EngineOptions,
) -> Result<LogicalPlan, EngineError> {
    // The step is nominal: `Grid::new` wants it positive, and with equal
    // bounds nothing reads it but the hint the store hears.
    let query = &validate(&RangeQuery::new(at_ms, at_ms, 1))?;
    check_expr(expr)?;
    plan_grid(state, source, expr, query, options).await
}

/// `aggregate::Grid` checks the same constant; this half exists so the user
/// gets a query error naming the limit.
fn check_steps(query: &RangeQuery) -> Result<(), EngineError> {
    let steps = step_count(query.start_ms, query.end_ms, query.step_ms);
    if steps > aggregate::MAX_STEPS as i128 {
        return Err(EngineError::Query(format!(
            "{}..{} every {}ms is {steps} steps, more than the {} this engine allows",
            query.start_ms,
            query.end_ms,
            query.step_ms,
            aggregate::MAX_STEPS
        )));
    }
    Ok(())
}

async fn plan_grid(
    state: &dyn Session,
    source: &dyn SeriesSource,
    expr: &Expr,
    query: &RangeQuery,
    options: &EngineOptions,
) -> Result<LogicalPlan, EngineError> {
    check_steps(query)?;
    let mut planner = Planner {
        state,
        source,
        query: *query,
        bounds: *query,
        around: Around::default(),
        aligned: Around::default(),
        root: unwrap_arg(expr),
        selectors: 0,
        stages: 0,
        delayed_name_removal: options.delayed_name_removal,
        no_step_subquery_interval: options.no_step_subquery_interval,
    };
    let planned = match unwrap_arg(expr) {
        Expr::MatrixSelector(ms) => planner.matrix(ms).await?,
        // `runSubquery` itself: the grid already starts and ends inside the
        // one window there is.
        Expr::Subquery(sq) => {
            let (rows, _) = planner.subquery(sq).await?;
            let columns = whole_grid(col(LABELS), col(SAMPLES));
            let plan = LogicalPlanBuilder::from(rows.plan)
                .project(with_histograms(columns, rows.histograms))?
                .build()?;
            Planned { plan, ..rows }
        }
        _ => {
            let above = Above {
                reads: Some(Reads::result()),
                ..Above::default()
            };
            planner.expr(expr, above).await?
        }
    };
    planner.cleanup(planned)
}

/// The parse-time rules upstream holds an expression to before any of
/// it runs, for the ones our parser does not.
///
/// A whole-tree walk, as upstream's `checkAST` is, and for the same
/// reason: `1 > 1` is rejected wherever it sits, not only at the top.
/// These are `Query` errors — Prometheus refuses the query too, so the
/// engine is answering rather than admitting a gap — and they must come
/// before planning, or the scalar fold would quietly answer one of them.
fn check_expr(expr: &Expr) -> Result<(), EngineError> {
    match expr {
        Expr::Binary(b) => {
            // Down first: upstream's `checkAST` recurses before it
            // checks the node it is on, so `(1 > 1) and up` is refused
            // for the inner comparison and not for the outer operator.
            check_expr(&b.lhs)?;
            check_expr(&b.rhs)?;
            check_binary(b)
        }
        Expr::Aggregate(a) => {
            if let Some(param) = &a.param {
                check_expr(param)?;
            }
            check_expr(&a.expr)
        }
        Expr::Call(c) => c.args.iter().try_for_each(check_expr),
        Expr::MatrixSelector(ms) => check_expr(&ms.vector_selector),
        Expr::Subquery(s) => {
            check_expr(&s.expr)?;
            match value_type(&s.expr) {
                ValueType::Vector => Ok(()),
                // `%s` of upstream's `ValueType`, not its documented name.
                other => Err(EngineError::Query(format!(
                    "subquery is only allowed on instant vector, got {} instead",
                    match other {
                        ValueType::Matrix => "matrix",
                        other => other.as_str(),
                    }
                ))),
            }
        }
        Expr::Paren(p) => check_expr(&p.expr),
        Expr::Unary(u) => check_expr(&u.expr),
        Expr::StepInvariant(e) => check_expr(e),
        Expr::VectorSelector(_)
        | Expr::NumberLiteral(_)
        | Expr::StringLiteral(_)
        | Expr::Duration(_) => Ok(()),
    }
}

/// Upstream's `checkAST` arm for a binary expression
/// (`promql/parser/parse.go:760-828` at 83962c35), in its order and its
/// words.
///
/// The `bool` rule is here because the operators need it: a comparison
/// between two scalars folds to a 1 or a 0 either way, so without the
/// rule `1 > 1` would be answered rather than refused. The
/// `instant-query` branch adds the same rule for the same reason, and
/// the merge collapses the two into one.
fn check_binary(b: &BinaryExpr) -> Result<(), EngineError> {
    let (lhs, rhs) = (value_type(&b.lhs), value_type(&b.rhs));
    // In `parser/parse.go`'s own order (`:775` onwards at 83962c35), so
    // that a query breaking two of these is refused for the same one
    // Prometheus names.
    if b.return_bool && !is_comparison(b.op) {
        return Err(EngineError::Query(
            "bool modifier can only be used on comparison operators".into(),
        ));
    }
    // `1 > 1` is not a filter — there is nothing to filter — so upstream
    // makes the author write `bool` and say which of the two they meant.
    if is_comparison(b.op) && !b.return_bool && lhs == ValueType::Scalar && rhs == ValueType::Scalar
    {
        return Err(EngineError::Query(
            "comparisons between scalars must use BOOL modifier".into(),
        ));
    }
    if let Some(matching) = &b.vector_matching {
        // A label cannot both pick the match and be copied across it.
        if let Some(both) = matching
            .include
            .iter()
            .find(|name| matching.on && matching.matching_labels.contains(name))
        {
            return Err(EngineError::Query(format!(
                "label \"{both}\" must not occur in ON and GROUP clause at once"
            )));
        }
    }
    for side in [lhs, rhs] {
        if !matches!(side, ValueType::Scalar | ValueType::Vector) {
            return Err(EngineError::Query(
                "binary expression must contain only scalar and instant vector types".into(),
            ));
        }
    }
    // One switch upstream (`:805-824`), so the two arms are exclusive:
    // a modifier is only checked against the operator once both sides
    // are known to be vectors.
    let vectors = lhs == ValueType::Vector && rhs == ValueType::Vector;
    match &b.vector_matching {
        Some(matching) if !vectors => {
            // A scalar has no labels to match on. Only the named labels
            // are refused: upstream quietly throws the whole modifier
            // away otherwise, `group_left()` on a scalar included.
            if !matching.matching_labels.is_empty() {
                return Err(EngineError::Query(
                    "vector matching only allowed between instant vectors".into(),
                ));
            }
            if has_fill(matching) {
                return Err(EngineError::Query(
                    "filling in missing series only allowed between instant vectors".into(),
                ));
            }
        }
        // A set operator is many-to-many and nothing else: there is no
        // "one" side for `group_x` to copy a label off.
        Some(matching)
            if is_set(b.op)
                && matches!(
                    matching.card,
                    VectorMatchCardinality::ManyToOne | VectorMatchCardinality::OneToMany
                ) =>
        {
            return Err(EngineError::Query(format!(
                "no grouping allowed for \"{}\" operation",
                b.op
            )));
        }
        // Nothing to fill: a set operator never reads a value, so a
        // stand-in for a missing one has nothing to say.
        Some(matching) if is_set(b.op) && has_fill(matching) => {
            return Err(EngineError::Query(
                "filling in missing series not allowed for set operators".into(),
            ));
        }
        _ => {}
    }
    // A set operator is defined over signatures, and a scalar has no
    // labels to take one from.
    if is_set(b.op) && !vectors {
        return Err(EngineError::Query(format!(
            "set operator \"{}\" not allowed in binary scalar expression",
            b.op
        )));
    }
    Ok(())
}

/// The operators upstream's `IsComparisonOperator` answers for.
fn is_comparison(op: promql_parser::token::ItemType) -> bool {
    use promql_parser::token::ItemType::*;
    matches!(op, EqlC | Neq | Gtr | Lss | Gte | Lte)
}

fn has_fill(matching: &promql_parser::ast::VectorMatching) -> bool {
    matching.fill_values.lhs.is_some() || matching.fill_values.rhs.is_some()
}

/// The operators upstream's `IsSetOperator` answers for.
fn is_set(op: promql_parser::token::ItemType) -> bool {
    use promql_parser::token::ItemType::*;
    matches!(op, Land | Lor | Lunless)
}

/// The name both binary shapes give the node they add, so a plan reads
/// the same whichever side the scalar was on. Not the operator's own
/// spelling: `+_0` as a relation alias is a name nothing else in the
/// plan text would survive being asked to parse.
const BINARY_STAGE: &str = "binary";

/// The column a match group's output series arrive in, before `Unnest`
/// makes a row of each. Not a group alias and not a label name:
/// `labels::group_exprs` prefixes every key it makes, so nothing it
/// produces can be spelled this way.
const PAIRS: &str = "__pairs__";

/// The same for the rows of a series, one per block.
const ROWS: &str = "__rows__";

/// The same for the series that `topk` and its like choose from a group.
pub(crate) const CHOSEN: &str = "__chosen__";

/// The labels of a series. The mark is not one: series that differ in it alone
/// are the same.
fn unmarked(names: &[String]) -> Vec<String> {
    let labels = names.iter().filter(|name| *name != DROP_NAME);
    labels.cloned().collect()
}

/// `column` of the series in the list `of`, once `Unnest` has opened it.
fn unnested(of: &str, column: &str) -> datafusion::logical_expr::Expr {
    binary::unnested_udf()
        .call(vec![col(Column::new_unqualified(format!("{of}.{column}")))])
        .alias(column)
}

/// The operator a binary expression is, or the feature that stands in
/// the way of planning it.
///
/// Everything named here is a gap rather than a mistake — Prometheus
/// answers all of it — so each gets its own name: what the differential
/// suite counts is how many evaluations wait on which feature.
fn binary_op(b: &BinaryExpr) -> Result<(binary::Op, bool, binary::Matching), EngineError> {
    let op = binary::Op::from_token(b.op)
        .ok_or_else(|| EngineError::Unsupported(format!("the {} operator", b.op)))?;
    let mut out = binary::Matching::default();
    if let Some(matching) = &b.vector_matching {
        out.card = match matching.card {
            VectorMatchCardinality::OneToOne => binary::Card::OneToOne,
            VectorMatchCardinality::ManyToOne => binary::Card::ManyToOne,
            VectorMatchCardinality::OneToMany => binary::Card::OneToMany,
            // Upstream rewrites a set operator's `CardOneToOne` to
            // `CardManyToMany` while parsing (`parser/parse.go:783` at
            // 83962c35) and this crate's parser does not, so nothing
            // reaches here spelling it -- but if it ever does, it means
            // the same thing `and` already means: every series on both
            // sides, which is the card a set operator plans with.
            VectorMatchCardinality::ManyToMany => binary::Card::OneToOne,
        };
        out.fill_lhs = matching.fill_values.lhs;
        out.fill_rhs = matching.fill_values.rhs;
        out.on = matching.on;
        out.labels = sorted(&matching.matching_labels);
        out.include = sorted(&matching.include);
    }
    Ok((op, b.return_bool, out))
}

/// Label names as the engine holds them everywhere: sorted and unique,
/// so that two spellings of one modifier plan to one plan.
fn sorted(names: &[String]) -> Vec<String> {
    let mut out = names.to_vec();
    out.sort();
    out.dedup();
    out
}

/// The step grid alone, for the expressions that are a function of the
/// step and nothing else.
fn grid_of(query: &RangeQuery) -> Params {
    Params {
        start_ms: query.start_ms,
        end_ms: query.end_ms,
        step_ms: query.step_ms,
        window_ms: 0,
        offset_ms: 0,
        at_ms: None,
        reach: Reach::NONE,
    }
}

/// A planned subexpression: the plan and the label names in its schema.
struct Planned {
    plan: LogicalPlan,
    label_names: Vec<String>,
    /// Every row is upstream's `DropName: true`, without a [`DROP_NAME`]
    /// label to say so.
    marked: bool,
    /// The plan has a `histograms` column beside `samples`.
    histograms: bool,
}

struct Planner<'a> {
    state: &'a dyn Session,
    source: &'a dyn SeriesSource,
    /// The grid being planned: the query's, or inside a subquery its own.
    query: RangeQuery,
    /// The query's own range, which `start()` and `end()` name at any depth.
    bounds: RangeQuery,
    /// The subqueries around what is planned.
    around: Around,
    /// Those of them whose grid starts where the one around it does, from the
    /// last on that does not: see [`Planner::offset_ms`].
    aligned: Around,
    /// The whole query, parentheses unwrapped.
    root: &'a Expr,
    /// Selectors seen so far; each becomes its own table `selector_N`.
    selectors: usize,
    /// Named nodes built so far — a folded table, an operator's alias.
    /// One counter for both, so no two names in one plan can collide.
    stages: usize,
    /// [`crate::EngineOptions::delayed_name_removal`].
    delayed_name_removal: bool,
    /// [`crate::EngineOptions::no_step_subquery_interval`].
    no_step_subquery_interval: Duration,
}

/// An aggregation that answers with one series for each group.
enum Fold {
    /// Into a state of fixed size a step.
    Lanes(Op),
    Quantile(StepParam),
}

type Planning<'f> = Pin<Box<dyn Future<Output = Result<Planned, EngineError>> + Send + 'f>>;

/// What stands directly above a selector, which is all the store gets
/// told about the query beyond its matchers and its range.
#[derive(Debug, Clone, Copy, Default)]
struct Above<'a> {
    /// The enclosing function or aggregation's PromQL name.
    func: Option<&'a str>,
    /// The nearest enclosing aggregation's labels, carried through the
    /// calls that map each series to one series and keep its labels.
    /// `func` stays the node nearest the selector, so under `rate` the
    /// store hears `func=rate` with the `by` of the `sum` above it.
    grouping: Option<&'a Grouping>,
    /// What the operators above read of a name-dropping call's metadata,
    /// carried as far as `grouping` is, plus through vector operators.
    reads: Option<Reads>,
}

/// Upstream's `subqueryTimes`: the offsets and ranges of nested subqueries added
/// up, in nanoseconds, from the last one with an `@` on.
#[derive(Debug, Clone, Copy, Default)]
struct Around {
    offset_ns: i128,
    range_ns: i128,
    at_ms: Option<i64>,
}

impl Around {
    fn and(self, offset_ns: i64, range_ns: i64, at_ms: Option<i64>) -> Self {
        let before = match at_ms {
            Some(_) => Self {
                at_ms,
                ..Self::default()
            },
            None => self,
        };
        Self {
            offset_ns: before.offset_ns + i128::from(offset_ns),
            range_ns: before.range_ns + i128::from(range_ns),
            ..before
        }
    }
}

const NS_PER_MS: i128 = 1_000_000;

impl Planner<'_> {
    /// The offset of a selector or a subquery.
    ///
    /// Under `@` upstream makes it one from the start of the grid
    /// (`setOffsetForAtModifier`), and only then drops what is below the
    /// millisecond. That goes toward zero, so whether it moves the window back or
    /// forth depends on the side of the start it is on.
    ///
    /// The one it makes at first also takes off the offsets of the subqueries
    /// around. `runSubquery` makes it anew for the grid of the subquery, but not
    /// where that starts at the same time as the grid around it, so there the
    /// offsets of these subqueries stay in the answer.
    fn offset_ms(&self, secs: f64, at_ms: Option<i64>) -> Result<i64, EngineError> {
        self.offset_within(self.aligned, secs, at_ms)
    }

    fn offset_within(
        &self,
        aligned: Around,
        secs: f64,
        at_ms: Option<i64>,
    ) -> Result<i64, EngineError> {
        let ns = i128::from(duration_ns("the offset", secs)?);
        let since = |at: i64| i128::from(self.query.start_ms) - i128::from(at);
        let ms = match at_ms {
            None => ns / NS_PER_MS,
            Some(at) => {
                let around = aligned.offset_ns + aligned.at_ms.map_or(0, since) * NS_PER_MS;
                (ns + since(at) * NS_PER_MS - around) / NS_PER_MS - since(at)
            }
        };
        // Beyond every bound that is checked next.
        Ok(i64::try_from(ms).unwrap_or(i64::MAX))
    }

    /// The first and the last sample upstream asks its storage for, which holds
    /// back all others: `getTimeRangesForSelector`. Its offset is the one that
    /// was written, whatever [`Planner::offset_ms`] makes of it.
    /// `range_ns` is that of a range selector.
    fn stored_range(
        &self,
        vs: &VectorSelector,
        at_ms: Option<i64>,
        range_ns: Option<i64>,
    ) -> Result<(i64, i64), EngineError> {
        let around = self.around;
        let (mut start, mut end) = match (at_ms, around.at_ms) {
            (Some(at), _) => (i128::from(at), i128::from(at)),
            (None, at) => {
                let start = i128::from(at.unwrap_or(self.bounds.start_ms));
                let end = i128::from(at.unwrap_or(self.bounds.end_ms));
                let offset = around.offset_ns / NS_PER_MS;
                (start - offset - around.range_ns / NS_PER_MS, end - offset)
            }
        };
        let lookback = i128::from(self.query.lookback_ms);
        let range = range_ns.map(|ns| i128::from(ns) / NS_PER_MS);
        start -= match range {
            None => lookback,
            Some(range) if vs.anchored || vs.smoothed => lookback + range,
            Some(range) => range,
        };
        if vs.smoothed {
            end += lookback;
        }
        let offset = duration_ns("the offset", vs.original_offset_secs)?;
        let offset = i128::from(offset) / NS_PER_MS;
        let clamp = |ms: i128| ms.clamp(i64::MIN.into(), i64::MAX.into()) as i64;
        Ok((clamp(start + 1 - offset), clamp(end - offset)))
    }

    /// `rows` without the samples that upstream does not get from its storage. It
    /// gets all that `params` reads but for a part of a millisecond, or in a grid
    /// that starts with the one around it: see [`Planner::offset_ms`].
    fn within_stored(
        &self,
        rows: LogicalPlanBuilder,
        histograms: bool,
        params: &Params,
        (start, end): (i64, i64),
    ) -> Result<LogicalPlanBuilder, EngineError> {
        let (read_after, read_end) = params.select_range();
        // The last step can be before the end of the grid.
        let read_end = match params.at_ms {
            Some(_) => read_end,
            None => read_end - (params.end_ms - params.start_ms).rem_euclid(params.step_ms),
        };
        if start <= read_after.saturating_add(1) && read_end <= end {
            return Ok(rows);
        }
        let mut columns = vec![col(LABELS)];
        columns.push(subquery::between(SAMPLES, start, end));
        columns.extend([BLOCK_START, BLOCK_END, SERIES_ID].map(col));
        if histograms {
            columns.push(subquery::between(HISTOGRAMS, start, end));
        }
        Ok(rows.project(columns)?)
    }

    /// What a marking call may keep: `reads`, or nothing at all where
    /// removal is not delayed, so the call drops the metadata at once.
    fn reads(&self, reads: Option<Reads>) -> Option<Reads> {
        match self.delayed_name_removal {
            true => reads,
            false => Some(Reads::default()),
        }
    }

    fn is_root_call(&self, call: &Call) -> bool {
        matches!(self.root, Expr::Call(root) if std::ptr::eq(root, call))
    }

    /// Upstream's `cleanupMetricLabels`, run once over the result. Above a
    /// root sort, as upstream sorts on the names it has not dropped yet;
    /// [`result_is_sorted`] looks through it.
    fn cleanup(&mut self, planned: Planned) -> Result<LogicalPlan, EngineError> {
        if !planned.marked && !drop_name::has_mark(&planned.label_names) {
            return Ok(planned.plan);
        }
        let stage = self.stage(CLEANUP_STAGE);
        Ok(LogicalPlanBuilder::from(planned.plan)
            .alias(stage)?
            .project(with_histograms(
                canonical(drop_name::cleanup(planned.marked).alias(LABELS)),
                planned.histograms,
            ))?
            .build()?)
    }

    /// A name nothing else in this plan has, for a node the planner
    /// invents rather than one the store named.
    fn stage(&mut self, what: &str) -> String {
        let n = self.stages;
        self.stages += 1;
        format!("{what}_{n}")
    }

    /// The one unlabelled series a scalar expression is, over the grid.
    ///
    /// Upstream's `funcVector` hands back `Sample{Metric:
    /// labels.Labels{}, F: …}` (`promql/functions.go:2028-2034` at
    /// 83962c35), the scalar's value with an empty label set.
    ///
    /// Nothing here reads a series, so the values are folded while
    /// planning (`value` is [`crate::scalar::fold`] over an expression,
    /// or a function of the step alone) and the plan is the table
    /// holding them: no store is asked, and no kernel runs. The table is
    /// numbered because a query can hold more than one of them —
    /// `vector(1) + vector(2)`, once binary operators land — and two
    /// scans of the same name in one plan are one scan.
    fn scalar_series(
        &mut self,
        value: impl Fn(i64) -> Result<f64, EngineError>,
    ) -> Result<LogicalPlan, EngineError> {
        let mut timestamps = Vec::new();
        let mut values = Vec::new();
        for ts in grid_of(&self.query).steps() {
            values.push(value(ts)?);
            timestamps.push(ts);
        }

        let series = Series::new(&[], timestamps, values)?;
        // One block over the whole grid: the series is complete here, and
        // an aggregate above groups by block, so a split would only hand it
        // partials to fold back together.
        let block = Block {
            start_ms: i64::MIN,
            end_ms: i64::MAX,
        };
        let batch = series::encode(&[], &[series], block)?;
        let table = MemTable::try_new(batch.schema(), vec![vec![batch]])?;
        // Not `selector_N`: nothing was selected, and a plan text that
        // said so would be misleading.
        let name = self.stage("scalar");
        Ok(LogicalPlanBuilder::scan(name, provider_as_source(Arc::new(table)), None)?.build()?)
    }

    /// Plan an operand whose histogram samples upstream skips: the operator
    /// answers for the floats as if they were not there.
    fn floats<'f>(&'f mut self, expr: &'f Expr, above: Above<'f>) -> Planning<'f> {
        Box::pin(async move {
            let input = self.expr(expr, above).await?;
            self.with_samples(input, col(SAMPLES))
        })
    }

    /// Plan the operand of an operator that asks only whether there is a
    /// sample, of either kind.
    fn presence<'f>(&'f mut self, expr: &'f Expr, above: Above<'f>) -> Planning<'f> {
        Box::pin(async move {
            let input = self.expr(expr, above).await?;
            self.with_samples(input, histogram_fn::presence())
        })
    }

    /// `input` with `samples` in place of its two sample lists, if it has two.
    fn with_samples(
        &mut self,
        input: Planned,
        samples: datafusion::logical_expr::Expr,
    ) -> Result<Planned, EngineError> {
        if !input.histograms {
            return Ok(input);
        }
        let stage = self.stage("samples");
        // Rebuilt for the reason `vector_scalar` rebuilds them.
        let (labels_expr, _) = labels::keep(&input.label_names, |_| true);
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(vec![
                labels_expr.alias(LABELS),
                samples.alias(SAMPLES),
                col(BLOCK_START),
                col(BLOCK_END),
            ])?
            .build()?;
        Ok(Planned {
            histograms: false,
            plan,
            ..input
        })
    }

    /// Plan one node, which may answer with histograms. An operator that does
    /// not know them would lose them without a word, so it goes through
    /// [`Planner::floats`] or [`Planner::presence`] unless it reads
    /// [`Planned::histograms`]. `above` is what the
    /// store will be told sits over the selector this subtree bottoms out in.
    fn expr<'f>(&'f mut self, expr: &'f Expr, above: Above<'f>) -> Planning<'f> {
        Box::pin(async move {
            match expr {
                Expr::VectorSelector(vs) => self.selector(vs, above, selector::Pick::Value).await,
                Expr::Paren(p) => self.expr(&p.expr, above).await,
                Expr::Aggregate(a) => self.aggregate(a).await,
                Expr::Call(c) => self.call(c, above).await,
                Expr::Binary(b) => self.binary(expr, b, above.reads).await,
                Expr::Unary(u) => self.unary(expr, u, above).await,
                // A number is a scalar, and a scalar is one unlabelled
                // series over the grid, as `time()` is. A sign over a
                // number is a scalar-typed unary, which `unary` folds.
                Expr::NumberLiteral(_) => Ok(Planned {
                    histograms: false,
                    plan: self.scalar_series(|ts| scalar::fold(expr, ts))?,
                    label_names: Vec::new(),
                    marked: false,
                }),
                other => Err(EngineError::Unsupported(describe(other))),
            }
        })
    }

    /// The store's hints for one selector: the scan range and the window
    /// it must honour, and whatever else may let it read less.
    ///
    /// `range_ms` is the `[5m]` of a range selector, absent for an
    /// instant one. `step_ms` is always the step the caller passed: this
    /// engine has one entry point, so a query whose bounds happen to be
    /// equal is a one-step range query, not an instant one, and guessing
    /// otherwise would withhold a grid the store can still align to.
    fn hints(&self, params: &Params, range_ms: Option<i64>, above: Above) -> SelectHints {
        let (start_ms, end_ms) = params.select_range();
        SelectHints {
            start_ms,
            end_ms,
            // An anchored or smoothed step reads past its window, and
            // the store must reach back far enough at every block for it.
            window_ms: params.read_ms(),
            step_ms: Some(self.query.step_ms),
            range_ms,
            func: above.func.map(str::to_string),
            grouping: above.grouping.cloned(),
            shard: None,
        }
    }

    /// Ask the store for `vs` under `hints` and start a plan on the
    /// resulting table. The last value says whether it holds histograms.
    async fn scan(
        &mut self,
        vs: &VectorSelector,
        hints: SelectHints,
    ) -> Result<(LogicalPlanBuilder, Vec<String>, bool), EngineError> {
        reject_unsupported_modifiers(vs)?;
        let table = SelectorTable::try_new(
            self.state,
            self.source,
            &vs.name,
            &effective_matchers(vs),
            hints,
        )
        .await?;
        // The name is reserved: a column of another type is more likely a
        // source's mistake than one of its own fields.
        let mut histograms = false;
        if let Ok(field) = table.schema().field_with_name(HISTOGRAMS) {
            let expected = crate::histogram::histograms_type();
            if field.data_type() != &expected {
                return Err(EngineError::Schema(format!(
                    "`{HISTOGRAMS}` is {}, expected {expected}",
                    field.data_type()
                )));
            }
            histograms = true;
        }
        let label_names = table.label_names();
        let index = self.selectors;
        self.selectors += 1;
        let builder = LogicalPlanBuilder::scan(
            format!("selector_{index}"),
            provider_as_source(Arc::new(table)),
            None,
        )?;
        Ok((builder, label_names, histograms))
    }

    /// `pick` is the value, except under `timestamp(x)`, where the
    /// selector itself answers with each sample's time: see
    /// [`Planner::timestamp`].
    async fn selector(
        &mut self,
        vs: &VectorSelector,
        above: Above<'_>,
        pick: selector::Pick,
    ) -> Result<Planned, EngineError> {
        // `smoothSeries` reads a lookback either side of each step, which
        // is the lookback window plus one more past its end. Under
        // `timestamp(x smoothed)` upstream's
        // `rangeEvalTimestampFunctionOverVectorSelector` ignores the
        // modifier and picks as ever; `anchored` changes nothing without
        // a range, in `getTimeRangesForSelector` or in `eval`.
        let (kernel, reach) = if vs.smoothed && pick == selector::Pick::Value {
            let reach = Reach {
                before_ms: 0,
                after_ms: self.query.lookback_ms,
            };
            (Kernel::Range(RangeOp::Smooth), reach)
        } else {
            (Kernel::Selector(pick), Reach::NONE)
        };
        let at_ms = resolve_at(vs.timestamp, vs.start_or_end, &self.bounds);
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms: self.query.lookback_ms,
            offset_ms: self.offset_ms(vs.original_offset_secs, at_ms)?,
            at_ms,
            reach,
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        let hints = self.hints(&params, None, above);
        let (builder, label_names, histograms) = self.scan(vs, hints).await?;
        let stored = self.stored_range(vs, at_ms, None)?;
        let builder = self.within_stored(builder, histograms, &params, stored)?;
        let histograms = histograms && kernel.answers_histograms();
        let eval = SeriesEval::try_new(builder.build()?, kernel, params)?.into_plan();
        let builder = LogicalPlanBuilder::from(eval);
        let (labels_expr, label_names, marked) = match pick {
            selector::Pick::Value => (col(LABELS), label_names, false),
            // `funcTimestamp` emits with `DropName`.
            selector::Pick::Timestamp => {
                let (expr, names, marked) = drop_name::mark(&label_names, self.reads(above.reads));
                (expr.alias(LABELS), names, marked)
            }
        };
        let plan = builder
            .project(with_histograms(canonical(labels_expr), histograms))?
            .build()?;
        Ok(Planned {
            histograms,
            plan,
            label_names,
            marked,
        })
    }

    /// `timestamp(v)`, which upstream evaluates two ways (the `Call` arm
    /// of `eval`, `promql/engine.go` at 83962c35). Over a bare vector
    /// selector, parentheses and all,
    /// `rangeEvalTimestampFunctionOverVectorSelector` reads each picked
    /// sample's own time. Over anything else the vector's samples carry
    /// the step they were evaluated at, and `funcTimestamp` reads that;
    /// `timestamp(abs(x))` is the step, where `timestamp(x)` is not.
    async fn timestamp(&mut self, call: &Call, above: Above<'_>) -> Result<Planned, EngineError> {
        match unwrap_arg(&call.args[0]) {
            Expr::VectorSelector(vs) => {
                self.selector(
                    vs,
                    Above {
                        func: Some("timestamp"),
                        ..above
                    },
                    selector::Pick::Timestamp,
                )
                .await
            }
            _ => {
                self.elementwise(call, elementwise::Func::Timestamp, above)
                    .await
            }
        }
    }

    /// One function call, sent to the operator its shape calls for.
    ///
    /// The arity and argument types are settled first, in upstream's
    /// words: a call this engine cannot plan and a call Prometheus would
    /// not accept are different answers, and only the second is the
    /// user's mistake.
    async fn call(&mut self, call: &Call, above: Above<'_>) -> Result<Planned, EngineError> {
        crate::function::check_call(call)?;
        let name = call.func.name.as_str();
        if name == "vector" {
            return Ok(Planned {
                histograms: false,
                plan: self.scalar_series(|ts| scalar::fold(&call.args[0], ts))?,
                label_names: Vec::new(),
                marked: false,
            });
        }
        if name == "absent" {
            // `absent` reads which series exist, not their labels, so no
            // `by` above it describes what the store should read.
            let above = Above {
                func: Some(name),
                grouping: None,
                reads: Some(Reads::default()),
            };
            let input = self.presence(&call.args[0], above).await?;
            return self.absent(&call.args[0], input);
        }
        if name == "absent_over_time" {
            // Not a safe function for either modifier, which upstream
            // checks before it evaluates any matrix argument.
            check_range_modifiers(call)?;
            let input = self
                .range_over(
                    call,
                    RangeOp::Func(Func::PresentOverTime),
                    name,
                    Above {
                        reads: Some(Reads::default()),
                        ..Above::default()
                    },
                )
                .await?;
            return self.absent(&call.args[0], input);
        }
        if name == "scalar" {
            return self.scalar_of(&call.args[0]).await;
        }
        // `time()` and `pi()` are a value per step and nothing else, the
        // table `scalar_series` builds, which the result then reads as a
        // scalar.
        let returns_scalar =
            crate::function::signature(name).is_some_and(|s| s.return_type == ValueType::Scalar);
        if returns_scalar {
            return Ok(Planned {
                histograms: false,
                plan: self.scalar_series(|ts| scalar::call(call, ts))?,
                label_names: Vec::new(),
                marked: false,
            });
        }
        if name == "timestamp" {
            return self.timestamp(call, above).await;
        }
        if let Some(func) = elementwise::Func::parse(name) {
            return self.elementwise(call, func, above).await;
        }
        if let Some(func) = histogram_fn::Func::parse(name) {
            return self.histogram_function(call, func, above).await;
        }
        if let Some(func) = sort::Func::parse(name) {
            return self.sort(call, func).await;
        }
        if let Some(func) = relabel::Func::parse(name) {
            return self.relabel(call, func).await;
        }
        self.range_function(call, above).await
    }

    /// `scalar(v)`: upstream's `funcScalar` over the instant vector `arg`,
    /// one unlabelled series with a sample at every step.
    ///
    /// Planned like [`Planner::absent`], with no group key so that it
    /// answers when `arg` reached no rows at all, and the row is stamped
    /// with the whole grid as a scalar's is. The store is not told a `by`:
    /// `scalar` reads which series exist and what they say, not their
    /// labels. What comes out still cannot be an operand of another
    /// operator, since those fold their scalars while planning.
    async fn scalar_of(&mut self, arg: &Expr) -> Result<Planned, EngineError> {
        let input = self
            .floats(
                arg,
                Above {
                    func: Some("scalar"),
                    ..Above::default()
                },
            )
            .await?;
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                Vec::<datafusion::logical_expr::Expr>::new(),
                vec![to_scalar::call(
                    col(SAMPLES),
                    self.query.start_ms,
                    self.query.end_ms,
                    self.query.step_ms,
                )
                .alias(SAMPLES)],
            )?
            .project(whole_grid(
                labels::call(Vec::new()).alias(LABELS),
                col(SAMPLES),
            ))?
            .build()?;
        Ok(Planned {
            histograms: false,
            plan,
            label_names: Vec::new(),
            marked: false,
        })
    }

    /// `absent(v)` and `absent_over_time(x[5m])`: the one series over the
    /// steps `input` reached none of, under the labels upstream reads off
    /// the argument expression rather than off any series.
    ///
    /// The aggregate has no group key, not even the block: that is what
    /// makes it answer when `input` has no rows at all, and the block it
    /// stamps is the whole grid, as a scalar's is. The store partitions
    /// meet in the Final it plans, which merges one presence set per
    /// partition. Where every step was answered the row leaves with no
    /// samples, and the output drops it as it drops any other empty
    /// series.
    fn absent(&mut self, arg: &Expr, input: Planned) -> Result<Planned, EngineError> {
        let pairs = absent::labels_for(arg);
        let label_names = pairs.iter().map(|(n, _)| n.clone()).collect();
        let labels_expr = labels::call(pairs.into_iter().map(|(n, v)| (n, lit(v))).collect());
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                Vec::<datafusion::logical_expr::Expr>::new(),
                vec![absent::call(
                    col(SAMPLES),
                    self.query.start_ms,
                    self.query.end_ms,
                    self.query.step_ms,
                )
                .alias(SAMPLES)],
            )?
            .project(whole_grid(labels_expr.alias(LABELS), col(SAMPLES)))?
            .build()?;
        Ok(Planned {
            histograms: false,
            plan,
            label_names,
            marked: false,
        })
    }

    /// A function applied to one sample at a time: `abs(x)` and its
    /// family. The vector is the first argument and the rest are
    /// scalars, already checked to be scalars by [`crate::function`].
    async fn elementwise(
        &mut self,
        call: &Call,
        func: elementwise::Func,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        let mut args = Vec::new();
        for arg in call.args.iter().skip(1) {
            args.push(self.constant(arg, &format!("the {} function", func.as_str()))?);
        }
        let input = match call.args.first() {
            // Upstream's `extractFuncFromPath` tells the store the
            // innermost call it sits under, which for `abs(x)` is this
            // one.
            Some(vector) => {
                let above = Above {
                    func: Some(func.as_str()),
                    reads: above.reads.map(Reads::below_mark),
                    ..above
                };
                match func {
                    elementwise::Func::Timestamp => self.presence(vector, above).await?,
                    _ => self.floats(vector, above).await?,
                }
            }
            // `dateWrapper` with no vector reads the evaluation time as
            // one unlabelled sample, which is what `vector(time())` is;
            // `time.Unix(enh.Ts/1000, 0)` and `int64(float64(Ts)/1000)`
            // both truncate toward zero, so the one kernel serves both
            // forms. Only that family reaches here without a vector:
            // `check_call` has held every other call to its arity.
            None => Planned {
                histograms: false,
                plan: self.scalar_series(|ts| Ok(scalar::time(ts)))?,
                label_names: Vec::new(),
                marked: false,
            },
        };
        let (labels_expr, label_names, marked) = drop_name::mark_if(
            func.drops_metric_name(),
            &input.label_names,
            input.marked,
            self.reads(above.reads),
        );
        // A name of its own for what this function reads. Without it the
        // projection below can be merged into the one under it, and the
        // merged node would hold both the input's qualified `labels` and
        // this one's plain `labels` — the same column under two names,
        // which DataFusion resolves as ambiguous.
        let stage = self.stage(func.as_str());
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(vec![
                labels_expr.alias(LABELS),
                elementwise::call(
                    col(SAMPLES),
                    func,
                    args.first().copied(),
                    args.get(1).copied(),
                )
                .alias(SAMPLES),
                col(BLOCK_START),
                col(BLOCK_END),
            ])?
            .build()?;
        Ok(Planned {
            histograms: false,
            plan,
            label_names,
            marked,
        })
    }

    /// A function that reads histograms and answers with floats. The ones that
    /// take the bucket series of classic histograms as well go through
    /// [`Planner::buckets`]; to the others a float is no histogram, and has no
    /// answer.
    async fn histogram_function(
        &mut self,
        call: &Call,
        func: histogram_fn::Func,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        let (vector, scalars) = call.args.split_last().expect("check_call holds the arity");
        let above = Above {
            reads: above.reads.map(Reads::below_mark),
            ..above
        };
        let mut args = [None; 2];
        for (arg, scalar) in args.iter_mut().zip(scalars) {
            *arg = Some(self.constant(scalar, &format!("the {} function", func.as_str()))?);
        }
        if func.reads_classic() {
            return self.buckets(vector, func, args, above).await;
        }
        let above = Above {
            func: Some(func.as_str()),
            ..above
        };
        let input = self.expr(vector, above).await?;
        let (labels_expr, label_names, marked) =
            drop_name::mark(&input.label_names, self.reads(above.reads));
        let stage = self.stage(func.as_str());
        let builder = LogicalPlanBuilder::from(input.plan).alias(stage)?;
        let (builder, samples) = if input.histograms {
            (builder, histogram_fn::value(func, args))
        } else {
            (builder.filter(lit(false))?, col(SAMPLES))
        };
        let plan = builder
            .project(vec![
                labels_expr.alias(LABELS),
                samples.alias(SAMPLES),
                col(BLOCK_START),
                col(BLOCK_END),
            ])?
            .build()?;
        Ok(Planned {
            histograms: false,
            plan,
            label_names,
            marked,
        })
    }

    /// `histogram_quantile` and `histogram_fraction`: the series whose labels
    /// differ only in `le` are one classic histogram, so the answer groups by
    /// the other labels, upstream's `resetHistograms`. A native histogram is
    /// answered for on its own and meets them there, since at a step where
    /// both exist neither is an answer.
    async fn buckets(
        &mut self,
        vector: &Expr,
        func: histogram_fn::Func,
        args: [Option<f64>; 2],
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        // Neither the `by` above, which does not name `le`, nor what it reads
        // of the metadata, which is part of the histogram's identity here.
        let input = self
            .expr(
                vector,
                Above {
                    func: Some(func.as_str()),
                    ..Above::default()
                },
            )
            .await?;
        let le = labels::field(&input.label_names, histogram_fn::BUCKET_LABEL);
        let keys: Vec<String> = input
            .label_names
            .iter()
            .filter(|n| *n != histogram_fn::BUCKET_LABEL && *n != DROP_NAME)
            .cloned()
            .collect();
        let (_, label_names, marked) = drop_name::mark(&keys, self.reads(above.reads));
        let mut group = vec![col(BLOCK_START), col(BLOCK_END)];
        group.extend(labels::group_exprs(&keys));
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                group,
                vec![histogram_fn::buckets(le, func, args, input.histograms).alias(SAMPLES)],
            )?
            .project(canonical(labels::regroup(&label_names).alias(LABELS)))?
            .build()?;
        Ok(Planned {
            histograms: false,
            plan,
            label_names,
            marked,
        })
    }

    /// `label_replace` and `label_join`: upstream's `evalLabelReplace`
    /// and `evalLabelJoin` (`promql/functions.go` at 83962c35). Both
    /// rebuild `labels` with a computed destination; "" deletes it.
    async fn relabel(&mut self, call: &Call, func: relabel::Func) -> Result<Planned, EngineError> {
        let name = call.func.name.as_str();
        let mut strings = Vec::with_capacity(call.args.len() - 1);
        for arg in &call.args[1..] {
            strings.push(string_literal(arg).ok_or_else(|| {
                EngineError::Unsupported(format!("the {name} function over {}", describe(arg)))
            })?);
        }
        enum Value<'s> {
            Replace {
                replacement: &'s str,
                src: &'s str,
                regex: regex::Regex,
            },
            Join {
                separator: &'s str,
                sources: &'s [&'s str],
            },
        }
        // Checked in upstream's order and before the input is planned, as
        // upstream panics before `ev.eval` reads a series.
        let invalid = |what: &str, label: &str| {
            EngineError::Query(format!("invalid {what} label name in {name}(): {label}"))
        };
        let (dst, value) = match (func, &strings[..]) {
            (relabel::Func::Replace, &[dst, replacement, src, regex]) => (
                dst,
                Value::Replace {
                    replacement,
                    src,
                    regex: relabel::compile(regex)?,
                },
            ),
            (relabel::Func::Join, [dst, separator, sources @ ..]) => {
                if let Some(src) = sources.iter().find(|source| source.is_empty()) {
                    return Err(invalid("source", src));
                }
                (*dst, Value::Join { separator, sources })
            }
            _ => unreachable!("check_call holds {name} to its arity"),
        };
        if dst.is_empty() {
            return Err(invalid("destination", dst));
        }

        // No `by` reaches the store: the call can create the label a `by`
        // names, and the store would group by a label the series lack.
        let input = self
            .expr(
                &call.args[0],
                Above {
                    func: Some(name),
                    ..Above::default()
                },
            )
            .await?;
        let read = |label: &str| labels::field(&input.label_names, label);
        // Writing `__name__` keeps it: `DropName = false`, but for
        // `label_replace` only on the rows its regex matched.
        // The regex says the same of all rows where they lack its source.
        let has = |label: &str| input.label_names.iter().any(|name| name == label);
        let matches_none = matches!(&value, Value::Replace { src, regex, .. }
            if !has(src) && !regex.is_match(""));
        let rewrites_mark = dst == METRIC_NAME
            && !matches_none
            && (input.marked || drop_name::has_mark(&input.label_names));
        let mark_value = match (&value, rewrites_mark) {
            (Value::Replace { src, regex, .. }, true) if has(src) => Some(relabel::call(
                read(src),
                drop_name::value(&input.label_names, input.marked),
                regex.clone(),
                "",
            )),
            _ => None,
        };
        let dst_value = match value {
            Value::Replace {
                replacement,
                src,
                regex,
            } => relabel::call(read(src), read(dst), regex, replacement),
            // `concat_ws` wants a value to join; `strings.Join` of nothing
            // is "".
            Value::Join { sources: [], .. } => lit(""),
            Value::Join { separator, sources } => concat_ws(
                lit(separator),
                sources.iter().map(|source| read(source)).collect(),
            ),
        };
        let mut label_names = input.label_names.clone();
        label_names.push(dst.to_string());
        if rewrites_mark {
            label_names.retain(|n| n != DROP_NAME);
        }
        if mark_value.is_some() {
            label_names.push(DROP_NAME.to_string());
        }
        label_names.sort();
        label_names.dedup();
        let marked = input.marked && !rewrites_mark;
        let labels_expr = labels::call(
            label_names
                .iter()
                .map(|label| {
                    let value = match (label.as_str(), &mark_value) {
                        (name, _) if name == dst => dst_value.clone(),
                        (DROP_NAME, Some(mark)) => mark.clone(),
                        (name, _) => read(name),
                    };
                    (label.clone(), value)
                })
                .collect(),
        );
        // A label the input lacks leaves distinct series distinct.
        let may_collide = has(dst);
        let merges = input.histograms && may_collide;
        let stage = self.stage(name);
        let mut columns = with_histograms(canonical(labels_expr.alias(LABELS)), input.histograms);
        if merges && drop_name::has_mark(&label_names) {
            columns.push(read(dst).alias(REPLACED));
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(columns)?
            .build()?;
        let relabelled = Planned {
            histograms: input.histograms,
            plan,
            label_names,
            marked,
        };
        // Upstream's `mergeSeriesWithSameLabelset` runs here and errors on
        // a collision with shared timestamps. Without histograms this engine
        // defers it to `labelset::finalize`, so `count` above a collision
        // counts both, and two series that take turns stay two if their marks
        // differ. With them the deferral would lose collisions: an operator
        // above drops the samples of one kind.
        match merges {
            // Upstream keeps the mark of the first series it was given. The
            // series of a group differ in the replaced label alone.
            true => self.merge_series(relabelled),
            false => Ok(relabelled),
        }
    }

    /// One row per label set and block, see [`merge_series`]. Rows that carry a
    /// mark also have [`REPLACED`], and the first by it gives a series its mark.
    fn merge_series(&mut self, input: Planned) -> Result<Planned, EngineError> {
        let per_row = drop_name::has_mark(&input.label_names);
        // Two series of one selection answer a step in the same block.
        let mut group = vec![col(BLOCK_START), col(BLOCK_END)];
        let mut aggregates = vec![merge_series::call().alias(BOTH)];
        group.extend(labels::group_exprs(&unmarked(&input.label_names)));
        let mut columns = canonical(labels::regroup(&input.label_names).alias(LABELS));
        columns[1] = get_field(col(BOTH), SAMPLES).alias(SAMPLES);
        columns.push(get_field(col(BOTH), HISTOGRAMS).alias(HISTOGRAMS));
        if per_row {
            let mark = labels::field(&input.label_names, DROP_NAME);
            aggregates.push(
                drop_name::first_that_answers(mark, col(REPLACED))
                    .alias(labels::group_alias(DROP_NAME)),
            );
            aggregates
                .push(drop_name::first_that_answers(col(REPLACED), col(REPLACED)).alias(REPLACED));
            columns.push(col(REPLACED));
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(group, aggregates)?
            .project(columns)?
            .build()?;
        let merged = Planned { plan, ..input };
        if !per_row {
            return Ok(merged);
        }
        let mark = labels::field(&merged.label_names, DROP_NAME);
        self.settle_marks(merged, drop_name::first_that_answers(mark, col(REPLACED)))
    }

    /// Give the rows of a series, one per block, the mark that the aggregate
    /// `mark` answers over all of them. The rows stay apart: an operator above
    /// may hold every step from the first to the last of a row.
    fn settle_marks(
        &mut self,
        input: Planned,
        mark: datafusion::logical_expr::Expr,
    ) -> Result<Planned, EngineError> {
        let mut names = vec![SAMPLES, BLOCK_START, BLOCK_END];
        if input.histograms {
            names.push(HISTOGRAMS);
        }
        let row = named_struct(names.iter().flat_map(|n| [lit(*n), col(*n)]).collect());
        let mut columns = vec![labels::regroup(&input.label_names).alias(LABELS)];
        columns.extend(names.iter().map(|name| unnested(ROWS, name)));
        let stage = self.stage("marks");
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .aggregate(
                labels::group_exprs(&unmarked(&input.label_names)),
                vec![
                    array_agg(row).alias(ROWS),
                    mark.alias(labels::group_alias(DROP_NAME)),
                ],
            )?
            // The list, then the struct in it, as for `PAIRS`.
            .unnest_column(Column::new_unqualified(ROWS))?
            .unnest_column(Column::new_unqualified(ROWS))?
            .project(columns)?
            .build()?;
        Ok(Planned { plan, ..input })
    }

    /// `-x` and `+x`: upstream's `UnaryExpr` arm of `eval`
    /// (`promql/engine.go`). Minus negates every sample and drops the
    /// metric name; plus returns its operand untouched, name included,
    /// because upstream's loop only runs for `SUB`. A scalar operand is a
    /// value per step and folds like any other scalar. `above` passes
    /// through: the sign changes no sample's selection, so the store is
    /// told what sits over the operator.
    async fn unary(
        &mut self,
        expr: &Expr,
        u: &UnaryExpr,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        if value_type(&u.expr) == ValueType::Scalar {
            return Ok(Planned {
                histograms: false,
                plan: self.scalar_series(|ts| scalar::fold(expr, ts))?,
                label_names: Vec::new(),
                marked: false,
            });
        }
        match u.op {
            ItemType::Add => self.expr(&u.expr, above).await,
            ItemType::Sub => {
                let below = Above {
                    reads: above.reads.map(Reads::below_mark),
                    ..above
                };
                let input = self.expr(&u.expr, below).await?;
                self.negate(input, above.reads)
            }
            op => Err(EngineError::Unsupported(format!("the unary {op} operator"))),
        }
    }

    /// `elementwise`'s projection with [`elementwise::Func::Neg`] and no
    /// arguments, over an already planned vector.
    fn negate(&mut self, input: Planned, reads: Option<Reads>) -> Result<Planned, EngineError> {
        let func = elementwise::Func::Neg;
        let (labels_expr, label_names, marked) =
            drop_name::mark(&input.label_names, self.reads(reads));
        // Named for the reason `elementwise` names its stage.
        let stage = self.stage(func.as_str());
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(scaled(
                vec![
                    labels_expr.alias(LABELS),
                    elementwise::call(col(SAMPLES), func, None, None).alias(SAMPLES),
                    col(BLOCK_START),
                    col(BLOCK_END),
                ],
                input.histograms.then(histogram_fn::negate),
            ))?
            .build()?;
        Ok(Planned {
            histograms: input.histograms,
            plan,
            label_names,
            marked,
        })
    }

    /// One binary operator, sent to the shape its operand types call
    /// for. `expr` is `b` again, for the scalar fold that needs the
    /// whole node.
    async fn binary(
        &mut self,
        expr: &Expr,
        b: &BinaryExpr,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        let (op, return_bool, matching) = binary_op(b)?;
        match (value_type(&b.lhs), value_type(&b.rhs)) {
            (ValueType::Vector, ValueType::Scalar) => {
                self.vector_scalar(&b.lhs, &b.rhs, op, return_bool, false, reads)
                    .await
            }
            (ValueType::Scalar, ValueType::Vector) => {
                self.vector_scalar(&b.rhs, &b.lhs, op, return_bool, true, reads)
                    .await
            }
            (ValueType::Vector, ValueType::Vector) => {
                self.vector_vector(b, op, return_bool, matching, reads)
                    .await
            }
            // Two scalars are a value per step and nothing else, which
            // is the table [`Planner::scalar_series`] already builds.
            _ => Ok(Planned {
                histograms: false,
                plan: self.scalar_series(|ts| scalar::fold(expr, ts))?,
                label_names: Vec::new(),
                marked: false,
            }),
        }
    }

    /// A vector against a scalar: upstream's `VectorscalarBinop`, which
    /// writes the value back into the sample it read. That is
    /// [`Planner::elementwise`]'s shape with the scalar folded in, so it
    /// is that kernel that runs — a comparison included, which answers
    /// for some samples and drops the rest.
    async fn vector_scalar(
        &mut self,
        vector: &Expr,
        scalar: &Expr,
        op: binary::Op,
        return_bool: bool,
        swap: bool,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        let what = format!("the {} operator", op.as_str());
        let value = self.constant(scalar, &what)?;
        let above = Above {
            reads: match op.drops_metric_name(return_bool) {
                true => reads.map(Reads::below_mark),
                false => reads,
            },
            ..Above::default()
        };
        // The other operators have no meaning between a histogram and a float,
        // and upstream leaves the histogram out.
        let reads_histograms =
            op == binary::Op::Mul || (op == binary::Op::Div || op.is_trim()) && !swap;
        let input = match reads_histograms {
            true => self.expr(vector, above).await?,
            false => self.floats(vector, above).await?,
        };
        // Rebuilt even when every label survives. Passing `col(LABELS)`
        // through keeps the input's own qualifier on the output field,
        // so the stage answers with `binary_0.labels` where every other
        // stage answers with `labels`; the next operator up then unions
        // two branches that disagree about the name and DataFusion
        // calls it ambiguous. A computed struct is unqualified.
        // `VectorscalarBinop` marks rather than drops, unlike `VectorBinop`.
        let (labels_expr, label_names, marked) = drop_name::mark_if(
            op.drops_metric_name(return_bool),
            &input.label_names,
            input.marked,
            self.reads(reads),
        );
        // The scalar goes in the slot that says which side it was on;
        // see `elementwise::Func::bind`.
        let (a, b) = if swap {
            (None, Some(value))
        } else {
            (Some(value), None)
        };
        // Named for the same reason `elementwise` names its stage.
        let stage = self.stage(BINARY_STAGE);
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(scaled(
                vec![
                    labels_expr.alias(LABELS),
                    elementwise::call(
                        col(SAMPLES),
                        elementwise::Func::Binary { op, return_bool },
                        a,
                        b,
                    )
                    .alias(SAMPLES),
                    col(BLOCK_START),
                    col(BLOCK_END),
                ],
                input.histograms.then(|| histogram_fn::scale(op, value)),
            ))?
            .build()?;
        Ok(Planned {
            histograms: input.histograms,
            plan,
            label_names,
            marked,
        })
    }

    /// Two vectors, matched on the signature the modifiers name.
    ///
    /// Both sides are widened to one label schema and unioned, so a
    /// single `Aggregate` over the match signature is the pairing;
    /// [`crate::binary`] says why a grouping is the right node and why
    /// it answers with a list of series rather than one.
    async fn vector_vector(
        &mut self,
        b: &BinaryExpr,
        op: binary::Op,
        return_bool: bool,
        matching: binary::Matching,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        // Arithmetic drops the operands' metadata itself
        // (`changesMetricSchema`), so it reads only what it matches on.
        // A set operator hands rows back as they came, so what is read
        // above reads its operands too; `and` and `unless` hand back none
        // of the right-hand side's. A comparison keeps its operands' marks
        // (`DropName: returnBool`), so the result reads all of them.
        let signature = Reads::kept_by(&matching.labels, matching.on);
        // The rows of a set operator are series, so it needs the names that
        // tell them apart, whatever is read above.
        let is_or = op == binary::Op::Or;
        let reads = reads.filter(|reads| {
            !(self.delayed_name_removal
                && op.is_set()
                && (is_or && reads.series() && drop_name::sides_disagree(&b.lhs, &b.rhs)
                    || drop_name::names_tell_apart(&b.lhs)
                    || is_or && drop_name::names_tell_apart(&b.rhs)))
        });
        let reads = match op.is_set() {
            true => reads.map(Reads::below_set),
            false => reads,
        };
        let (lhs_reads, rhs_reads) = match op {
            binary::Op::Or => (
                reads.map(|r| r.or(signature)),
                reads.map(|r| r.or(signature)),
            ),
            binary::Op::And | binary::Op::Unless => {
                (reads.map(|r| r.or(signature)), Some(signature))
            }
            op if op.changes_metric_schema() => {
                let read = Some(signature.or(Reads::named(&matching.include)));
                (read, read)
            }
            _ => (None, None),
        };
        let side = |reads| Above {
            reads,
            ..Above::default()
        };
        let lhs = self.expr(&b.lhs, side(lhs_reads)).await?;
        let rhs = self.expr(&b.rhs, side(rhs_reads)).await?;
        // Two floats have no answer to a trim. The pairing of floats would keep
        // a grid of steps per group to find none.
        let with_histograms = lhs.histograms || rhs.histograms || op.is_trim();
        let histograms =
            binary::histograms::answers(op, return_bool, lhs.histograms, rhs.histograms);
        // The `on` labels join the schema even where neither side
        // carries them: a label both sides lack is the empty string on
        // both, which is a match, and the grouping needs a column to
        // say so.
        let mut names: Vec<String> = lhs
            .label_names
            .iter()
            .chain(rhs.label_names.iter())
            .chain(matching.labels.iter().filter(|_| matching.on))
            .cloned()
            .collect();
        // A set operator hands back each side's rows with their own
        // `DropName`, so sides that differ need it per row. Any other
        // operator answers `DropName: returnBool` for every row.
        let (marked, per_row) = match op.is_set() {
            true if lhs.marked == rhs.marked && !drop_name::has_mark(&names) => (lhs.marked, false),
            true => (false, drop_name::has_metadata(&names)),
            false => (
                self.delayed_name_removal && return_bool && drop_name::has_metadata(&names),
                false,
            ),
        };
        names.retain(|n| n != DROP_NAME);
        if per_row {
            names.push(DROP_NAME.to_string());
        }
        names.sort();
        names.dedup();

        // Upstream's `signatureFunc`: `on` names the whole signature,
        // `ignoring` takes its labels and the metadata labels out of it.
        let keys: Vec<String> = match matching.on {
            true => matching.labels.clone(),
            false => names
                .iter()
                .filter(|n| {
                    !drop_name::is_metadata(n) && *n != DROP_NAME && !matching.labels.contains(n)
                })
                .cloned()
                .collect(),
        };

        let left = self.operand(lhs, &names, false, with_histograms)?;
        let right = self.operand(rhs, &names, true, with_histograms)?;
        let call = binary::call(
            col(SAMPLES),
            col(binary::SIDE),
            col(LABELS),
            op,
            return_bool,
            &matching,
            self.query.start_ms,
            self.query.end_ms,
            self.query.step_ms,
            self.delayed_name_removal,
        );
        let call = match with_histograms {
            true => binary::histograms::call(call),
            false => call,
        };
        let mut columns = whole_grid(
            unnested(PAIRS, binary::PAIR_LABELS),
            unnested(PAIRS, binary::PAIR_SAMPLES),
        );
        if histograms {
            columns.push(unnested(PAIRS, HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(left)
            .union(right)?
            .aggregate(labels::group_exprs(&keys), vec![call.alias(PAIRS)])?
            // Twice: the first turns the list into one row per output
            // series, the second opens the struct that row holds into
            // its own columns. Reaching into it with `get_field`
            // instead lets a projection pushdown float the read back
            // under the `Unnest`, where the column is still a list.
            .unnest_column(Column::new_unqualified(PAIRS))?
            .unnest_column(Column::new_unqualified(PAIRS))?
            .project(columns)?
            .build()?;
        // The aggregation builds the result labels itself, in the
        // schema both sides were widened to; which of them a given
        // query leaves empty everywhere is upstream's `resultMetric`
        // to decide, not the planner's.
        Ok(Planned {
            histograms,
            plan,
            label_names: names,
            marked,
        })
    }

    /// One operand in the shape the union takes: the shared label
    /// schema, the samples, and which side it is.
    fn operand(
        &mut self,
        operand: Planned,
        names: &[String],
        is_rhs: bool,
        histograms: bool,
    ) -> Result<LogicalPlan, EngineError> {
        let stage = self.stage(BINARY_STAGE);
        let mut columns = vec![
            labels::widen(&operand.label_names, names, operand.marked).alias(LABELS),
            col(SAMPLES),
            lit(is_rhs).alias(binary::SIDE),
        ];
        match (histograms, operand.histograms) {
            (true, true) => columns.push(col(HISTOGRAMS)),
            (true, false) => {
                columns.push(binary::histograms::no_histograms().alias(HISTOGRAMS));
            }
            (false, _) => {}
        }
        Ok(LogicalPlanBuilder::from(operand.plan)
            .alias(stage)?
            .project(columns)?
            .build()?)
    }

    /// A scalar argument as the one number the whole plan will use.
    ///
    /// Upstream evaluates a function's scalar arguments at every step,
    /// so `clamp_max(x, time())` narrows as the query walks forward.
    /// Here they are folded while planning, which only holds for an
    /// argument that does not move; one that does is named as the gap it
    /// is rather than silently taken at its first value.
    fn constant(&self, expr: &Expr, what: &str) -> Result<f64, EngineError> {
        let mut folded: Option<f64> = None;
        for ts in grid_of(&self.query).steps() {
            let v = scalar::fold(expr, ts)?;
            match folded {
                Some(first) if first.to_bits() != v.to_bits() => {
                    return Err(EngineError::Unsupported(format!(
                        "{what} with a scalar argument that changes between steps"
                    )))
                }
                _ => folded = Some(v),
            }
        }
        // An empty grid cannot happen: the step check above has already
        // refused a non-positive step, and start..=end always holds one
        // step.
        folded.ok_or_else(|| EngineError::Query("the query has no steps".into()))
    }

    /// One of the four ordering functions over an instant vector.
    ///
    /// The result of a range query is a matrix, which Prometheus sorts by
    /// label set regardless, so these are inert there — `funcSort` only
    /// ever sees the one-step vector. Equal bounds is how the one entry
    /// point this engine has spells an instant query.
    async fn sort(&mut self, call: &Call, func: sort::Func) -> Result<Planned, EngineError> {
        let name = func.as_str();
        let (vector, args) = call.args.split_first().ok_or_else(|| {
            EngineError::Query(format!("{name} expects a vector argument, got none"))
        })?;
        let mut labels = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Expr::StringLiteral(s) => labels.push(s.val.clone()),
                other => {
                    return Err(EngineError::Query(format!(
                        "{name} expects label names as string literals, got {}",
                        describe(other)
                    )))
                }
            }
        }

        let above = Above {
            func: Some(name),
            ..Above::default()
        };
        // Histograms have no order among values, only their labels do.
        let input = match func {
            sort::Func::Sort | sort::Func::SortDesc => self.floats(vector, above).await?,
            sort::Func::SortByLabel | sort::Func::SortByLabelDesc => {
                self.expr(vector, above).await?
            }
        };
        // Only the root sort orders the result (`result_is_sorted`); a nested
        // one would only add a node DataFusion's `push_down_leaf_projections`
        // fails over when a label read above it was added below it.
        let is_root = self.is_root_call(call);
        if self.query.start_ms != self.query.end_ms || !is_root {
            return Ok(input);
        }
        let keys = sort::exprs(func, &labels, &input.label_names);
        let plan = LogicalPlanBuilder::from(input.plan).sort(keys)?.build()?;
        Ok(Planned {
            histograms: input.histograms,
            plan,
            label_names: input.label_names,
            marked: input.marked,
        })
    }

    /// A function of one range selector: `rate(x[5m])` and its family, plus
    /// the two-argument members with a step-invariant scalar (`predict_linear`
    /// and `quantile_over_time`).
    ///
    /// This call is what stands directly over the selector, so of `above`
    /// only the enclosing `by` reaches the store.
    async fn range_function(
        &mut self,
        call: &Call,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        // Before the function is resolved: `deriv(foo[3m] smoothed)` is
        // an invalid query whether or not this engine has `deriv`.
        check_range_modifiers(call)?;
        let name = call.func.name.as_str();
        if name == "predict_linear" {
            // Prometheus evaluates this scalar alongside the matrix. This
            // engine's scalar planning contract currently accepts only a
            // step-invariant value; keep that limitation explicit instead
            // of silently projecting with the first step's horizon.
            let seconds = self.constant(&call.args[1], "the predict_linear function")?;
            return self
                .range_over(call, RangeOp::predict_linear(seconds), name, above)
                .await;
        }
        if name == "quantile_over_time" {
            let phi = self.constant(&call.args[0], "the quantile_over_time function")?;
            return self
                .range_over(call, RangeOp::quantile_over_time(phi), name, above)
                .await;
        }
        let func = Func::parse(name)
            .ok_or_else(|| EngineError::Unsupported(format!("the {name} function")))?;
        self.range_over(call, RangeOp::Func(func), name, above)
            .await
    }

    /// `op` over the one range selector `call` takes, told to the store
    /// as `name`: the function the user wrote, which is not always the
    /// kernel that answers it. `absent_over_time` runs `present_over_time`
    /// below its complement, and the store should still hear the name
    /// whose samples it may skip.
    async fn range_over(
        &mut self,
        call: &Call,
        op: RangeOp,
        name: &str,
        above: Above<'_>,
    ) -> Result<Planned, EngineError> {
        let (ms, vs) = match (call.args.as_slice(), &op) {
            // `check_call` has fixed the arity before planning. Keeping the
            // two shapes distinct here makes it impossible for a future
            // two-argument range function to have its scalar ignored.
            ([arg], RangeOp::Func(_))
            | ([arg, _], RangeOp::PredictLinear(_))
            | ([_, arg], RangeOp::QuantileOverTime(_)) => match unwrap_arg(arg) {
                Expr::MatrixSelector(ms) => match ms.vector_selector.as_ref() {
                    Expr::VectorSelector(vs) => (ms, vs),
                    other => {
                        return Err(EngineError::Unsupported(format!(
                            "a range selector over {}",
                            describe(other)
                        )))
                    }
                },
                Expr::Subquery(sq) => {
                    let (rows, params) = self.subquery(sq).await?;
                    let input = self.subquery_series(rows)?;
                    return self.evaluate_range(input, op, params, above.reads);
                }
                other => {
                    return Err(EngineError::Unsupported(format!(
                        "the {name} function over {}",
                        describe(other)
                    )))
                }
            },
            // Unreachable for calls that passed `check_call`; retain a
            // query error rather than letting an internal pairing mistake
            // turn into an omitted vector.
            _ => {
                let expected = match op {
                    RangeOp::PredictLinear(_) => "exactly two arguments",
                    RangeOp::QuantileOverTime(_) => "exactly two arguments",
                    _ => "exactly one argument",
                };
                return Err(EngineError::Query(format!(
                    "{name} expects {expected}, got {}",
                    call.args.len()
                )));
            }
        };
        if ms.range_expr.is_some() {
            return Err(EngineError::Unsupported(
                "a range given as a duration expression".into(),
            ));
        }

        let boundary = boundary_of(vs);
        let op = match (op, boundary) {
            (op, None) => op,
            (RangeOp::Func(func), Some(boundary)) => RangeOp::Bounded(func, boundary),
            // `check_range_modifiers` has refused every other pairing.
            (op, Some(boundary)) => {
                return Err(EngineError::Query(format!(
                    "{} modifier cannot be used with {op:?}",
                    boundary.as_str()
                )))
            }
        };
        let at_ms = resolve_at(vs.timestamp, vs.start_or_end, &self.bounds);
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms: duration_ms("the range", ms.range_secs)?,
            offset_ms: self.offset_ms(vs.original_offset_secs, at_ms)?,
            at_ms,
            reach: range_reach(boundary, self.query.lookback_ms),
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        check_time_bound("the range", params.window_ms)?;
        // The range op decides which samples the store may skip. The
        // aggregation's `by` still travels as `grouping`, because a range
        // kernel keeps each series' labels and so the labels it names are
        // the ones read off these series. It does not license merging
        // them: two counters merged below `rate` break reset detection.
        let hints = self.hints(
            &params,
            Some(params.window_ms),
            Above {
                func: Some(name),
                ..above
            },
        );
        let (builder, label_names, histograms) = self.scan(vs, hints).await?;
        let range_ns = duration_ns("the range", ms.range_secs)?;
        let stored = self.stored_range(vs, at_ms, Some(range_ns))?;
        let builder = self.within_stored(builder, histograms, &params, stored)?;
        let input = Planned {
            plan: builder.build()?,
            label_names,
            marked: false,
            histograms,
        };
        self.evaluate_range(input, op, params, above.reads)
    }

    /// `op` over the windows of `input`, rows in the shape [`SeriesEval`]
    /// takes.
    fn evaluate_range(
        &self,
        input: Planned,
        op: RangeOp,
        params: Params,
        reads: Option<Reads>,
    ) -> Result<Planned, EngineError> {
        let kernel = Kernel::Range(op);
        let histograms = input.histograms && kernel.answers_histograms();
        let eval = SeriesEval::try_new(input.plan, kernel, params)?.into_plan();
        // A function that keeps the name keeps the mark a subquery's samples
        // came with: upstream's `dropName || inputDropName`.
        let (labels_expr, label_names, marked) = match op.drops_metric_name() {
            false => (col(LABELS), input.label_names, input.marked),
            true => {
                let (expr, names, marked) = drop_name::mark(&input.label_names, self.reads(reads));
                (expr.alias(LABELS), names, marked)
            }
        };
        let plan = LogicalPlanBuilder::from(eval)
            .project(with_histograms(canonical(labels_expr), histograms))?
            .build()?;
        Ok(Planned {
            histograms,
            plan,
            label_names,
            marked,
        })
    }

    /// `expr[range:step]`, upstream's `runSubquery`: `expr` over a grid of its
    /// own, gathered into series by [`Gather`], and the windows a function
    /// over it reads. The rows have no block: those of `expr` answer steps,
    /// where the windows above need the samples before each of them.
    async fn subquery(&mut self, sq: &SubqueryExpr) -> Result<(Planned, Params), EngineError> {
        if sq.range_expr.is_some() || sq.step_expr.is_some() || sq.original_offset_expr.is_some() {
            return Err(EngineError::Unsupported(
                "a subquery with a duration expression".into(),
            ));
        }
        let window_ms = duration_ms("the subquery range", sq.range_secs)?;
        check_time_bound("the subquery range", window_ms)?;
        let step_ms = match sq.step_secs {
            // Upstream's `Step` is 0 for less than half a nanosecond too.
            secs if secs < 0.5e-9 => {
                i64::try_from(self.no_step_subquery_interval.as_millis()).unwrap_or(i64::MAX)
            }
            secs => duration_ms("the subquery step", secs)?,
        };
        if step_ms <= 0 {
            return Err(EngineError::Query(format!(
                "the subquery step must be at least 1ms, got {step_ms}ms"
            )));
        }
        check_time_bound("the subquery step", step_ms)?;
        let at_ms = resolve_at(sq.timestamp, sq.start_or_end, &self.bounds);
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms,
            offset_ms: self.offset_ms(sq.original_offset_secs, at_ms)?,
            at_ms,
            reach: Reach::NONE,
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        let (start_ms, end_ms) = subquery::evaluation_times(&params, step_ms);
        // `evalSubquery` makes the offset of the windows anew, always.
        let secs = sq.original_offset_secs;
        let params = Params {
            offset_ms: self.offset_within(Around::default(), secs, at_ms)?,
            ..params
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        // No step falls in any window. `expr` is planned over one step all the
        // same, for its labels, and never runs.
        let empty = end_ms < start_ms;
        let inner = RangeQuery {
            start_ms,
            end_ms: end_ms.max(start_ms),
            step_ms,
            lookback_ms: self.query.lookback_ms,
        };
        check_time_bound("the start of the subquery", inner.start_ms)?;
        check_time_bound("the end of the subquery", inner.end_ms)?;
        check_steps(&inner)?;

        let offset_ns = duration_ns("the offset", secs)?;
        let range_ns = duration_ns("the subquery range", sq.range_secs)?;
        let and = |around: Around| around.and(offset_ns, range_ns, at_ms);
        let aligned = match inner.start_ms == self.query.start_ms {
            true => and(self.aligned),
            false => Around::default(),
        };
        let around = and(self.around);
        let outer_around = std::mem::replace(&mut self.around, around);
        let outer_aligned = std::mem::replace(&mut self.aligned, aligned);
        let outer = std::mem::replace(&mut self.query, inner);
        // The function above reads what `expr` answers, not samples of the
        // store, so the store hears neither its name nor a `by` above it. All
        // the metadata is read: series that differ in their name alone stay
        // two series under the function.
        let input = self.expr(&sq.expr, Above::default()).await;
        self.query = outer;
        self.around = outer_around;
        self.aligned = outer_aligned;
        let input = input?;

        let stage = self.stage("subquery");
        // Rebuilt for the reason `vector_scalar` rebuilds them.
        let (labels_expr, _) = labels::keep(&input.label_names, |_| true);
        let columns = vec![labels_expr.alias(LABELS), col(SAMPLES)];
        let mut builder = LogicalPlanBuilder::from(input.plan).alias(stage)?;
        if empty {
            builder = builder.filter(lit(false))?;
        }
        let builder = builder.project(with_histograms(columns, input.histograms))?;
        let rows = Planned {
            plan: Gather::over(builder.build()?)?,
            ..input
        };
        Ok((rows, params))
    }

    /// What [`Planner::subquery`] answers as the raw rows a kernel reads:
    /// upstream's `evalSubquery`, which also forgets the counter resets the
    /// histograms claim, since the steps skip and repeat samples.
    fn subquery_series(&mut self, rows: Planned) -> Result<Planned, EngineError> {
        let mut columns = whole_grid(col(LABELS), col(SAMPLES));
        columns.push(col(SERIES_ID));
        if rows.histograms {
            columns.push(subquery::forget_resets().alias(HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(rows.plan)
            .project(columns)?
            .build()?;
        Ok(Planned { plan, ..rows })
    }

    /// A range selector as the whole of an instant query: upstream's
    /// `matrixSelector` (`promql/engine.go` at 83962c35), which hands back
    /// each series' samples in the window ending at the evaluation time
    /// less the offset, or at the `@` time less it.
    ///
    /// Only an instant query reaches here, and only at the root: a range
    /// selector anywhere else is the argument of a function that reads
    /// it, planned by `range_over`, and `matrixSelector` itself panics
    /// when the evaluation has more than one step.
    async fn matrix(&mut self, ms: &MatrixSelector) -> Result<Planned, EngineError> {
        let Expr::VectorSelector(vs) = ms.vector_selector.as_ref() else {
            return Err(EngineError::Unsupported(format!(
                "a range selector over {}",
                describe(&ms.vector_selector)
            )));
        };
        if ms.range_expr.is_some() {
            return Err(EngineError::Unsupported(
                "a range given as a duration expression".into(),
            ));
        }
        debug_assert_eq!(self.query.start_ms, self.query.end_ms);
        let boundary = boundary_of(vs);
        let at_ms = resolve_at(vs.timestamp, vs.start_or_end, &self.bounds);
        let params = Params {
            start_ms: self.query.start_ms,
            end_ms: self.query.end_ms,
            step_ms: self.query.step_ms,
            window_ms: duration_ms("the range", ms.range_secs)?,
            offset_ms: self.offset_ms(vs.original_offset_secs, at_ms)?,
            at_ms,
            reach: range_reach(boundary, self.query.lookback_ms),
        };
        check_selector_bounds(params.at_ms, params.offset_ms)?;
        check_time_bound("the range", params.window_ms)?;
        // Told to the store as any range selector is, so that it reaches
        // back by the range at the block it cuts. There is no function
        // above the selector to name.
        let hints = self.hints(&params, Some(params.window_ms), Above::default());
        let (builder, label_names, histograms) = self.scan(vs, hints).await?;
        let range_ns = duration_ns("the range", ms.range_secs)?;
        let stored = self.stored_range(vs, at_ms, Some(range_ns))?;
        let builder = self.within_stored(builder, histograms, &params, stored)?;
        // Both walk the series' chunks in order, as a range function does:
        // chunks may overlap, and `extendFloats` reads samples just outside
        // the window, which may lie in another one. It fails on a histogram
        // there, which only the samples can tell.
        let kernel = match boundary {
            Some(boundary) => Kernel::Range(RangeOp::Extend(boundary)),
            None => Kernel::Samples,
        };
        let histograms = histograms && kernel.answers_histograms();
        let eval = SeriesEval::try_new(builder.build()?, kernel, params)?.into_plan();
        let plan = LogicalPlanBuilder::from(eval)
            .project(with_histograms(canonical(col(LABELS)), histograms))?
            .build()?;
        Ok(Planned {
            histograms,
            plan,
            label_names,
            marked: false,
        })
    }

    /// The parameter of an aggregation at every step, upstream's `newFParams`.
    /// One that reads a vector, as in `topk(scalar(x), y)`, is a gap.
    fn step_param(&self, agg: &AggregateExpr) -> Result<StepParam, EngineError> {
        let param = agg.param.as_deref().ok_or_else(|| {
            EngineError::Query(format!("the {} aggregation needs a parameter", agg.op))
        })?;
        StepParam::fold(&grid_of(&self.query), |ts| scalar::fold(param, ts))
    }

    /// `topk`, `bottomk` and `limitk`. The answer is series of the input as
    /// they came, so the store is not told that the grouping labels are all
    /// that is needed.
    async fn aggregate_k(
        &mut self,
        agg: &AggregateExpr,
        op: aggregate_k::Op,
    ) -> Result<Planned, EngineError> {
        let k = self.step_param(agg)?;
        aggregate_k::check_k(&k)?;
        let above = Above {
            func: Some(op.as_str()),
            // Ties go by the whole label set, a name marked to go included.
            // The choice must not depend on what is read of it above.
            ..Above::default()
        };
        let input = match op.by_value() {
            true => self.floats(&agg.expr, above).await?,
            false => self.expr(&agg.expr, above).await?,
        };

        let keys = labels::group_keys(&input.label_names, &agg.grouping, agg.without);
        let mut group = vec![col(BLOCK_START), col(BLOCK_END)];
        group.extend(labels::group_exprs(&keys));
        let mut columns = canonical(unnested(CHOSEN, LABELS));
        columns[1] = unnested(CHOSEN, SAMPLES);
        if input.histograms {
            columns.push(unnested(CHOSEN, HISTOGRAMS));
        }
        let mut plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(
                group,
                vec![aggregate_k::call(op, k, input.histograms).alias(CHOSEN)],
            )?
            // Twice, for the reason `vector_vector` gives.
            .unnest_column(Column::new_unqualified(CHOSEN))?
            .unnest_column(Column::new_unqualified(CHOSEN))?
            .project(columns)?;
        // As for `sort`: an order means something at the root of an instant
        // query only.
        let is_root = matches!(self.root, Expr::Aggregate(root) if std::ptr::eq(root, agg));
        if op.by_value() && is_root && self.query.start_ms == self.query.end_ms {
            let ascending = op == aggregate_k::Op::Bottomk;
            plan = plan.sort(sort::by_group_and_value(
                &keys,
                &input.label_names,
                ascending,
            ))?;
        }
        Ok(Planned {
            plan: plan.build()?,
            ..input
        })
    }

    /// `limit_ratio`, a filter on each series: see [`limit_ratio`].
    async fn limit_ratio(&mut self, agg: &AggregateExpr) -> Result<Planned, EngineError> {
        let ratio = self.step_param(agg)?;
        limit_ratio::check_ratio(&ratio)?;
        let above = Above {
            func: Some("limit_ratio"),
            // It hashes the whole label set, name included.
            ..Above::default()
        };
        let input = self.expr(&agg.expr, above).await?;
        let stage = self.stage("limit_ratio");
        // Rebuilt for the reason `vector_scalar` rebuilds them.
        let (labels_expr, _) = labels::keep(&input.label_names, |_| true);
        let mut columns = canonical(labels_expr.alias(LABELS));
        columns[1] = limit_ratio::call(ratio.clone(), col(SAMPLES)).alias(SAMPLES);
        if input.histograms {
            columns.push(limit_ratio::call(ratio, col(HISTOGRAMS)).alias(HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .alias(stage)?
            .project(columns)?
            .build()?;
        Ok(Planned { plan, ..input })
    }

    async fn aggregate(&mut self, agg: &AggregateExpr) -> Result<Planned, EngineError> {
        if let Some(op) = aggregate_k::Op::from_token(agg.op) {
            return self.aggregate_k(agg, op).await;
        }
        if agg.op == ItemType::LimitRatio {
            return self.limit_ratio(agg).await;
        }
        let fold = match agg.op {
            ItemType::Quantile => Fold::Quantile(self.step_param(agg)?),
            token => Fold::Lanes(
                Op::from_token(token)
                    .ok_or_else(|| EngineError::Unsupported(format!("the {token} aggregation")))?,
            ),
        };
        // `without` names what to drop, so it says nothing about which
        // labels a store may stop reading; only `by` does, and upstream's
        // `extractGroupsFromPath` hints on that alone.
        let grouping = (!agg.without).then(|| Grouping {
            labels: agg.grouping.clone(),
            by: true,
        });
        let above = Above {
            func: Some(match &fold {
                Fold::Lanes(op) => op.as_str(),
                Fold::Quantile(_) => "quantile",
            }),
            grouping: grouping.as_ref(),
            // Every aggregation planned here answers with its group
            // labels only.
            reads: Some(Reads::kept_by(&agg.grouping, !agg.without)),
        };
        let input = match fold {
            Fold::Lanes(Op::Count | Op::Group) => self.presence(&agg.expr, above).await?,
            Fold::Lanes(Op::Sum | Op::Avg) => self.expr(&agg.expr, above).await?,
            Fold::Lanes(Op::Min | Op::Max | Op::Stddev | Op::Stdvar) | Fold::Quantile(_) => {
                self.floats(&agg.expr, above).await?
            }
        };

        let keys = labels::group_keys(&input.label_names, &agg.grouping, agg.without);
        // The block leads the key, so each group is one block's partials
        // and leaves when the block does.
        // A group keeps a metadata label only if `by` names it.
        let keeps_metadata = drop_name::has_metadata(&keys);
        let marked = keeps_metadata && input.marked;
        let per_row = keeps_metadata && drop_name::has_mark(&input.label_names);
        let mut group = vec![col(BLOCK_START), col(BLOCK_END)];
        group.extend(labels::group_exprs(&keys));
        let call = match fold {
            Fold::Quantile(q) => aggregate_quantile::call(q).alias(SAMPLES),
            Fold::Lanes(op) if input.histograms => aggregate_histogram::call(op).alias(BOTH),
            Fold::Lanes(op) => aggregate::call(
                col(SAMPLES),
                op,
                self.query.start_ms,
                self.query.end_ms,
                self.query.step_ms,
            )
            .alias(SAMPLES),
        };
        let mut aggregates = vec![call];
        let mut label_names = keys;
        if per_row {
            aggregates.push(
                drop_name::last_marked(input.histograms).alias(labels::group_alias(DROP_NAME)),
            );
            label_names = drop_name::with_mark(&label_names);
        }
        let mut columns = canonical(labels::regroup(&label_names).alias(LABELS));
        if input.histograms {
            columns[1] = get_field(col(BOTH), SAMPLES).alias(SAMPLES);
            columns.push(get_field(col(BOTH), HISTOGRAMS).alias(HISTOGRAMS));
        }
        let plan = LogicalPlanBuilder::from(input.plan)
            .aggregate(group, aggregates)?
            .project(columns)?
            .build()?;
        let answer = Planned {
            histograms: input.histograms,
            plan,
            label_names,
            marked,
        };
        // The last block that answers decides the mark for the whole query.
        match per_row {
            true => {
                let mark = drop_name::last_marked(answer.histograms);
                self.settle_marks(answer, mark)
            }
            false => Ok(answer),
        }
    }
}

/// The struct [`aggregate_histogram`] and [`merge_series`] answer with. A name
/// of its own: the optimizer moves field accesses through projections by name,
/// and would take it for the list of the same name.
const BOTH: &str = "samples_and_histograms";

/// The label that `label_replace` or `label_join` wrote, as it was before.
const REPLACED: &str = "replaced";

/// The canonical columns with the one block [`Planner::scalar_series`]
/// uses too. Two operands' edges need not agree, since a selector's offset
/// moves them, so the pairing groups by the match signature alone and
/// holds the whole grid; grouping by block as well would split a pair
/// whose sides fall in different blocks and drop it.
fn whole_grid(
    labels: datafusion::logical_expr::Expr,
    samples: datafusion::logical_expr::Expr,
) -> Vec<datafusion::logical_expr::Expr> {
    let edge = |ms: i64| lit(ScalarValue::TimestampMillisecond(Some(ms), None));
    vec![
        labels,
        samples,
        edge(i64::MIN).alias(BLOCK_START),
        edge(i64::MAX).alias(BLOCK_END),
    ]
}

/// The canonical columns in order, `labels` being that column as given:
/// a computed label set arrives aliased, the column itself bare, since
/// aliasing `labels` to its own name leaves the optimizer two columns
/// of that name to choose from.
fn canonical(labels: datafusion::logical_expr::Expr) -> Vec<datafusion::logical_expr::Expr> {
    vec![labels, col(SAMPLES), col(BLOCK_START), col(BLOCK_END)]
}

/// A range, step or offset given as float seconds, in milliseconds as upstream
/// has them: its parser rounds to a `time.Duration`, in nanoseconds, and
/// `durationMilliseconds` drops what is below the millisecond.
fn duration_ms(what: &str, secs: f64) -> Result<i64, EngineError> {
    Ok(duration_ns(what, secs)? / 1_000_000)
}

fn duration_ns(what: &str, secs: f64) -> Result<i64, EngineError> {
    let ns = (secs * 1e9).round();
    // `i64::MAX as f64` is 2^63, itself out of range, hence `<`.
    if !(ns >= i64::MIN as f64 && ns < i64::MAX as f64) {
        return Err(EngineError::Query(format!(
            "{what} {secs}s is out of range"
        )));
    }
    Ok(ns as i64)
}

/// `columns` followed by the `histograms` column where the input has one.
fn with_histograms(
    mut columns: Vec<datafusion::logical_expr::Expr>,
    histograms: bool,
) -> Vec<datafusion::logical_expr::Expr> {
    if histograms {
        columns.push(col(HISTOGRAMS));
    }
    columns
}

/// `columns` followed by the input's histograms, scaled, where it has any.
fn scaled(
    mut columns: Vec<datafusion::logical_expr::Expr>,
    histograms: Option<datafusion::logical_expr::Expr>,
) -> Vec<datafusion::logical_expr::Expr> {
    columns.extend(histograms.map(|scaled| scaled.alias(HISTOGRAMS)));
    columns
}

/// The widest `@` timestamp, offset or range this engine will plan.
///
/// Three of these terms meet in one `i64` where `select_range` subtracts
/// the window and the offset, so the bound is a quarter of the range.
/// Prometheus catches a non-finite or `int64`-sized `@` while parsing
/// (`setTimestamp` in `parser.go`, ported in `promql-parser`); this bound
/// is the narrower one this engine's arithmetic needs on top of that.
const MAX_TIME_MS: i64 = i64::MAX / 4;

/// One term of the scan-range arithmetic, named for the message.
fn check_time_bound(what: &str, ms: i64) -> Result<(), EngineError> {
    if (-MAX_TIME_MS..=MAX_TIME_MS).contains(&ms) {
        return Ok(());
    }
    Err(EngineError::Query(format!(
        "{what} {ms}ms is out of range, the limit is {MAX_TIME_MS}ms"
    )))
}

/// The `@` and the offset of one selector, rejected here rather than in
/// the kernel: `select_range` and the kernels below it saturate rather
/// than panic, which would answer an absurd query with an empty result.
fn check_selector_bounds(at_ms: Option<i64>, offset_ms: i64) -> Result<(), EngineError> {
    if let Some(at) = at_ms {
        check_time_bound("the @ modifier timestamp", at)?;
    }
    check_time_bound("the offset", offset_ms)
}

/// The `@` modifier's timestamp, with `start()`/`end()` resolved against
/// the query. Upstream does this in `preprocessExpr`; our parser leaves it
/// to the engine.
fn resolve_at(
    timestamp: Option<i64>,
    start_or_end: Option<AtModifier>,
    query: &RangeQuery,
) -> Option<i64> {
    match (timestamp, start_or_end) {
        (Some(ts), _) => Some(ts),
        (None, Some(AtModifier::Start)) => Some(query.start_ms),
        (None, Some(AtModifier::End)) => Some(query.end_ms),
        (None, None) => None,
    }
}

/// Upstream's `AnchoredSafeFunctions` / `SmoothedSafeFunctions` gate
/// (engine.go). Both modifiers hand the function samples from outside
/// the window, so only the functions that reduce a window to a
/// difference between its ends may see them.
///
/// Sorted, because upstream sorts the map keys into the message and the
/// corpus asserts on the text.
fn check_range_modifiers(call: &Call) -> Result<(), EngineError> {
    const ANCHORED_SAFE: [&str; 5] = ["changes", "delta", "increase", "rate", "resets"];
    const SMOOTHED_SAFE: [&str; 3] = ["delta", "increase", "rate"];

    let Some(vs) = call.args.iter().find_map(|a| match unwrap_arg(a) {
        Expr::MatrixSelector(ms) => match ms.vector_selector.as_ref() {
            Expr::VectorSelector(vs) => Some(vs),
            _ => None,
        },
        _ => None,
    }) else {
        return Ok(());
    };
    // Upstream's `switch` tries anchored first; the parser has already
    // rejected a selector carrying both.
    let (modifier, safe) = if vs.anchored {
        ("anchored", &ANCHORED_SAFE[..])
    } else if vs.smoothed {
        ("smoothed", &SMOOTHED_SAFE[..])
    } else {
        return Ok(());
    };
    let name = call.func.name.as_str();
    if safe.contains(&name) {
        return Ok(());
    }
    Err(EngineError::Query(format!(
        "{modifier} modifier can only be used with: {} - not with {name}",
        safe.join(", ")
    )))
}

/// The modifier on a range selector. The parser has refused a selector
/// carrying both.
fn boundary_of(vs: &VectorSelector) -> Option<Boundary> {
    if vs.anchored {
        Some(Boundary::Anchored)
    } else if vs.smoothed {
        Some(Boundary::Smoothed)
    } else {
        None
    }
}

/// How far outside its range a range selector reads, from the matrix loop
/// of `evalCall` and from `matrixSelector` (`promql/engine.go` at
/// ccdfcea8): `anchored` one lookback before the window for the sample
/// it anchors on, `smoothed` one each side for the samples it
/// interpolates between.
fn range_reach(boundary: Option<Boundary>, lookback_ms: i64) -> Reach {
    match boundary {
        None => Reach::NONE,
        Some(Boundary::Anchored) => Reach {
            before_ms: lookback_ms,
            after_ms: 0,
        },
        Some(Boundary::Smoothed) => Reach {
            before_ms: lookback_ms,
            after_ms: lookback_ms,
        },
    }
}

fn reject_unsupported_modifiers(vs: &VectorSelector) -> Result<(), EngineError> {
    if vs.original_offset_expr.is_some() {
        return Err(EngineError::Unsupported(
            "an offset given as a duration expression".into(),
        ));
    }
    if vs.skip_histogram_buckets {
        return Err(EngineError::Unsupported(
            "the __ignore_histogram_buckets__ modifier".into(),
        ));
    }
    Ok(())
}

/// What upstream's `evalCall` does to every argument before it reads it:
/// `unwrapParenExpr`, then `unwrapStepInvariantExpr`. `rate((x[5m]))` is
/// `rate(x[5m])`, and `timestamp((x))` reads a bare selector.
fn unwrap_arg(mut arg: &Expr) -> &Expr {
    loop {
        arg = match arg {
            Expr::Paren(p) => &p.expr,
            Expr::StepInvariant(e) => e,
            _ => return arg,
        };
    }
}

/// The text of a query that is nothing but a string literal, however
/// parenthesised. Upstream evaluates `("Foo")` to the string `Foo` as it
/// does `"Foo"`: `ParenExpr` is transparent in `eval`.
pub fn string_literal(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::StringLiteral(s) => Some(&s.val),
        Expr::Paren(p) => string_literal(&p.expr),
        _ => None,
    }
}

/// A name for what an expression is, for the "not supported yet" message.
/// Singular noun phrases, because the message is "{this} is not supported
/// yet". Aggregations and functions are named individually so the count
/// per feature is a roadmap.
pub fn describe(expr: &Expr) -> String {
    match expr {
        Expr::Aggregate(a) => format!("the {} aggregation", a.op),
        Expr::Call(c) => format!("the {} function", c.func.name),
        Expr::Binary(_) => "a binary operator".into(),
        Expr::MatrixSelector(_) => "a range selector".into(),
        Expr::Subquery(_) => "a subquery".into(),
        Expr::NumberLiteral(_) | Expr::Duration(_) => "a scalar literal".into(),
        Expr::StringLiteral(_) => "a string literal".into(),
        Expr::Paren(_) => "a parenthesized expression".into(),
        Expr::Unary(_) => "a unary operator".into(),
        Expr::StepInvariant(_) => "a step-invariant expression".into(),
        Expr::VectorSelector(_) => "a vector selector".into(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use datafusion::prelude::SessionContext;
    use promql_parser::ast::{Expr, LabelMatcher};

    use super::*;
    use crate::memory::MemorySeriesSource;

    fn delayed() -> EngineOptions {
        EngineOptions::new().with_delayed_name_removal(true)
    }

    /// A store that keeps what it was asked, so a test can read the
    /// hints the planner built.
    #[derive(Debug, Default)]
    struct Recorder {
        inner: MemorySeriesSource,
        seen: Mutex<Vec<SelectHints>>,
    }

    #[async_trait]
    impl SeriesSource for Recorder {
        async fn select(
            &self,
            state: &dyn Session,
            matchers: &[LabelMatcher],
            hints: SelectHints,
        ) -> datafusion::error::Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
            self.seen.lock().unwrap().push(hints.clone());
            self.inner.select(state, matchers, hints).await
        }
    }

    /// The hints one query's selectors reach the store with.
    async fn hints_of(query: &str, range: RangeQuery) -> Vec<SelectHints> {
        let ctx = SessionContext::new();
        let source = Recorder::default();
        let expr: Expr = promql_parser::Parser::new(
            promql_parser::ParserOptions::new()
                .with_extended_range_selectors(true)
                .with_experimental_functions(true),
        )
        .parse_expr(query)
        .expect("query parses");
        plan(&ctx.state(), &source, &expr, &range, &delayed())
            .await
            .expect("query plans");
        source.seen.into_inner().unwrap()
    }

    /// A store whose selections declare the `histograms` column.
    #[derive(Debug)]
    struct Histograms(datafusion::arrow::datatypes::DataType);

    #[async_trait]
    impl SeriesSource for Histograms {
        async fn select(
            &self,
            _: &dyn Session,
            _: &[LabelMatcher],
            _: SelectHints,
        ) -> datafusion::error::Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
            use datafusion::arrow::datatypes::{DataType, Field, Schema};
            let mut fields = series::schema(&[]).fields().to_vec();
            fields.push(Arc::new(Field::new(HISTOGRAMS, self.0.clone(), false)));
            fields.push(Arc::new(Field::new(
                series::SERIES_ID,
                DataType::UInt64,
                false,
            )));
            Ok(Arc::new(datafusion::physical_plan::empty::EmptyExec::new(
                Arc::new(Schema::new(fields)),
            )))
        }
    }

    #[tokio::test]
    async fn a_histograms_column_of_another_type_is_a_schema_error() {
        let ctx = SessionContext::new();
        let source = Histograms(datafusion::arrow::datatypes::DataType::UInt64);
        let expr = promql_parser::parse_expr("x").expect("query parses");
        let range = RangeQuery::new(0, 60_000, 30_000);
        let planned = plan(&ctx.state(), &source, &expr, &range, &delayed()).await;
        assert!(matches!(planned, Err(EngineError::Schema(_))));
    }

    /// `getTimeRangesForSelector` at ccdfcea8: `anchored` reaches back a
    /// lookback further, `smoothed` a lookback further on both sides, and
    /// a smoothed instant selector a lookback forward. The store is told
    /// to reach back by everything a step reads.
    #[tokio::test]
    async fn anchored_and_smoothed_widen_what_the_store_is_asked_for() {
        let range = RangeQuery {
            lookback_ms: 60_000,
            ..RangeQuery::new(600_000, 1_200_000, 30_000)
        };
        let span = |h: &SelectHints| (h.start_ms, h.end_ms, h.window_ms, h.range_ms);
        let plain = hints_of("rate(x[5m])", range).await;
        assert_eq!(
            span(&plain[0]),
            (300_000, 1_200_000, 300_000, Some(300_000))
        );
        let anchored = hints_of("rate(x[5m] anchored)", range).await;
        assert_eq!(
            span(&anchored[0]),
            (240_000, 1_200_000, 360_000, Some(300_000))
        );
        let smoothed = hints_of("increase(x[5m] smoothed)", range).await;
        assert_eq!(
            span(&smoothed[0]),
            (240_000, 1_260_000, 420_000, Some(300_000))
        );
        let selector = hints_of("x smoothed", range).await;
        assert_eq!(span(&selector[0]), (540_000, 1_260_000, 120_000, None));
        // A bare range selector is an instant query's, at the default 5m
        // lookback.
        let ctx = SessionContext::new();
        let source = Recorder::default();
        let expr = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_extended_range_selectors(true),
        )
        .parse_expr("x[5m] smoothed")
        .expect("query parses");
        plan_instant(&ctx.state(), &source, &expr, 600_000, &delayed())
            .await
            .expect("query plans");
        let matrix = source.seen.into_inner().unwrap();
        assert_eq!(span(&matrix[0]), (0, 900_000, 900_000, Some(300_000)));
        // `timestamp` reads a smoothed selector as a plain one.
        let timestamp = hints_of("timestamp(x smoothed)", range).await;
        assert_eq!(span(&timestamp[0]), (540_000, 1_200_000, 60_000, None));
    }

    /// `absent_over_time` is planned on a path of its own, which must
    /// still refuse the modifiers as upstream's `evalCall` does.
    #[tokio::test]
    async fn absent_over_time_refuses_anchored_and_smoothed() {
        let ctx = SessionContext::new();
        let source = MemorySeriesSource::default();
        let parser = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_extended_range_selectors(true),
        );
        for (query, modifier) in [
            ("absent_over_time(x[5m] anchored)", "anchored"),
            ("absent_over_time(x[5m] smoothed)", "smoothed"),
        ] {
            let expr = parser.parse_expr(query).expect("query parses");
            let err = plan(
                &ctx.state(),
                &source,
                &expr,
                &RangeQuery::new(0, 0, 1000),
                &delayed(),
            )
            .await
            .expect_err(query);
            assert!(
                matches!(&err, EngineError::Query(m)
                    if m.starts_with(&format!("{modifier} modifier can only be used with"))
                        && m.ends_with("not with absent_over_time")),
                "{query}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn the_store_hears_the_step_the_window_and_what_is_above_the_selector() {
        let range = RangeQuery::new(0, 600_000, 30_000);

        let hints = hints_of("sum by (pod)(rate(x[5m]))", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].step_ms, Some(30_000));
        assert_eq!(hints[0].range_ms, Some(300_000));
        // `rate` stands between the aggregation and the selector, so it
        // is the function the store is told about; the grouping two
        // levels up still reaches it, as metadata.
        assert_eq!(hints[0].func.as_deref(), Some("rate"));
        assert_eq!(
            hints[0].grouping,
            Some(Grouping {
                labels: vec!["pod".to_string()],
                by: true,
            })
        );

        // A plain selector has no window and nothing above it.
        let hints = hints_of("x", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].step_ms, Some(30_000));
        assert_eq!(hints[0].range_ms, None);
        assert_eq!(hints[0].func, None);
        assert_eq!(hints[0].grouping, None);

        // Directly under a `by` aggregation, that is what it hears.
        let hints = hints_of("sum by (pod)(x)", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("sum"));
        assert_eq!(
            hints[0].grouping,
            Some(Grouping {
                labels: vec!["pod".to_string()],
                by: true,
            })
        );

        // `without` names what to drop, which is no help to a store.
        let hints = hints_of("count without (pod)(x)", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("count"));
        assert_eq!(hints[0].grouping, None);

        // `quantile` answers with its group, the ones that choose series
        // with every label those have.
        let hints = hints_of("quantile by (pod)(0.5, x)", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("quantile"));
        assert!(hints[0].grouping.is_some());
        for op in ["topk", "bottomk", "limitk", "limit_ratio"] {
            let hints = hints_of(&format!("sum by (pod)({op} by (pod)(1, x))"), range).await;
            assert_eq!(hints[0].func.as_deref(), Some(op));
            assert_eq!(hints[0].grouping, None, "{op}");
        }

        // Equal bounds are a one-step range query, not an instant one:
        // the step is still the grid the caller asked for.
        let one_step = RangeQuery::new(600_000, 600_000, 30_000);
        let hints = hints_of("x", one_step).await;
        assert_eq!(hints[0].step_ms, Some(30_000));
    }

    /// `getTimeRangesForSelector` and `getLastSubqueryInterval`: the selector
    /// is read for the steps of the subquery. Upstream names the function over
    /// the subquery where nothing is over the selector inside; that function
    /// does not read these samples, so here nothing is named.
    #[tokio::test]
    async fn the_store_hears_the_grid_of_the_subquery() {
        let range = RangeQuery::new(600_000, 1_210_000, 30_000);
        let read = |h: &SelectHints| (h.start_ms, h.end_ms, h.window_ms, h.step_ms);

        let hints = hints_of("sum by (pod) (rate(x[10m:45s] offset 1m))", range).await;
        assert_eq!(hints.len(), 1);
        // From the first multiple of 45s after -60s, less the lookback.
        assert_eq!(
            read(&hints[0]),
            (-45_000 - 300_000, 1_140_000, 300_000, Some(45_000))
        );
        assert_eq!((&hints[0].func, &hints[0].grouping), (&None, &None));

        let inner = "max_over_time(sum by (pod) (rate(x[2m]))[10m:45s] @ 900)";
        let hints = hints_of(inner, range).await;
        assert_eq!(
            read(&hints[0]),
            (315_000 - 120_000, 900_000, 120_000, Some(45_000))
        );
        assert_eq!(hints[0].func.as_deref(), Some("rate"));
        assert!(hints[0].grouping.is_some());

        // The grid is the query's again after the subquery.
        let hints = hints_of("rate(x[10m:45s]) + x", range).await;
        assert_eq!(read(&hints[1]), (300_000, 1_210_000, 300_000, Some(30_000)));
    }

    #[tokio::test]
    async fn a_subquery_out_of_range_is_a_query_error() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in [
            "rate(x[4e15:1e15])",
            "rate(x[5m:4e15])",
            "rate(x[5m:1m] offset 4e15)",
            "rate(x[5m:1m] @ 4e15)",
            "rate(x[2e15:1e15] offset 2e15)",
            "rate(x[5m:0.0001])",
        ] {
            let err = plan_of(query, range).await.unwrap_err();
            assert!(matches!(err, EngineError::Query(_)), "{query}: {err}");
        }
    }

    /// `grouping` reaches through calls that keep each series' labels and
    /// stops where the `by` would name labels the selector does not carry.
    /// `func` stays the node nearest the selector throughout.
    #[tokio::test]
    async fn the_store_hears_the_by_of_the_aggregation_over_label_keeping_calls() {
        let range = RangeQuery::new(0, 600_000, 30_000);
        let by = |labels: &[&str]| {
            Some(Grouping {
                labels: labels.iter().map(|l| l.to_string()).collect(),
                by: true,
            })
        };

        for query in [
            "sum by (pod)(rate(x[5m]))",
            "sum by (pod)(abs(rate(x[5m])))",
            // A sign neither adds a node to `func` nor ends the `by`.
            "sum by (pod)(-rate(x[5m]))",
            "sum by (pod)(+rate(x[5m]))",
        ] {
            let hints = hints_of(query, range).await;
            assert_eq!(hints[0].func.as_deref(), Some("rate"), "{query}");
            assert_eq!(hints[0].grouping, by(&["pod"]), "{query}");
        }

        let hints = hints_of("sum by (pod)(timestamp(x))", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("timestamp"));
        assert_eq!(hints[0].grouping, by(&["pod"]));
        let hints = hints_of("sum by (pod)(timestamp(abs(x)))", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("abs"));
        assert_eq!(hints[0].grouping, by(&["pod"]));

        // An ungrouped aggregation says so: it reads no label.
        let hints = hints_of("sum(rate(x[5m]))", range).await;
        assert_eq!(hints[0].grouping, by(&[]));

        // `without` names what to drop, not what to read.
        let hints = hints_of("count without (pod)(rate(x[5m]))", range).await;
        assert_eq!(hints[0].grouping, None);

        // A nested aggregation starts its own grouping.
        let hints = hints_of("sum by (a)(max by (a, b)(rate(x[5m])))", range).await;
        assert_eq!(hints[0].grouping, by(&["a", "b"]));

        // Vector matching reads labels the `by` does not name.
        let hints = hints_of("sum by (pod)(rate(x[5m]) * on() group_left y)", range).await;
        assert_eq!(hints.len(), 2);
        assert!(hints.iter().all(|h| h.grouping.is_none()));

        for query in [
            "sum by (pod)(absent(x))",
            "sum by (pod)(absent_over_time(x[5m]))",
            "sum by (pod)(sort(x))",
            "rate(x[5m])",
        ] {
            let hints = hints_of(query, range).await;
            assert_eq!(hints[0].grouping, None, "{query}");
        }
    }

    /// Plan `query` against an empty store: every guard here runs before
    /// the store is asked for anything, and each node carries its own
    /// functions, so none need registering.
    async fn plan_of(query: &str, range: RangeQuery) -> Result<LogicalPlan, EngineError> {
        let ctx = SessionContext::new();
        let source = MemorySeriesSource::default();
        // `limitk` and `limit_ratio` are experimental aggregators, and the
        // guards below are about planning them, not about whether they parse.
        let expr: Expr = promql_parser::Parser::new(
            promql_parser::ParserOptions::new().with_experimental_functions(true),
        )
        .parse_expr(query)
        .expect("query parses");
        plan(&ctx.state(), &source, &expr, &range, &delayed()).await
    }

    #[tokio::test]
    async fn a_query_with_more_steps_than_the_cap_is_a_query_error() {
        let range = RangeQuery::new(0, 1000 * 24 * 60 * 60 * 1000, 1);
        let err = plan_of("up", range).await.unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
        let message = err.to_string();
        assert!(
            message.contains(&aggregate::MAX_STEPS.to_string()),
            "the message names the limit: {message}"
        );
    }

    #[tokio::test]
    async fn a_query_at_the_step_cap_is_planned() {
        let end = aggregate::MAX_STEPS as i64 - 1;
        assert!(plan_of("up", RangeQuery::new(0, end, 1)).await.is_ok());
        assert!(plan_of("up", RangeQuery::new(0, end + 1, 1)).await.is_err());
    }

    #[tokio::test]
    async fn an_at_modifier_out_of_range_is_a_query_error() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        // Past `MAX_TIME_MS` but inside `i64` milliseconds, so the parser
        // accepts it; `1e30` never gets this far.
        let err = plan_of("up @ -4e15", range).await.unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
        assert!(err.to_string().contains("@ modifier"), "{err}");

        let err = plan_of("rate(up[5m] @ 4e15)", range).await.unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
        assert!(err.to_string().contains("@ modifier"), "{err}");
    }

    #[tokio::test]
    async fn an_at_modifier_at_a_real_timestamp_is_planned() {
        let range = RangeQuery::new(1_600_000_000_000, 1_600_000_060_000, 30_000);
        assert!(plan_of("up @ 1600000000", range).await.is_ok());
        assert!(plan_of("up @ start()", range).await.is_ok());
        assert!(plan_of("up offset 5m", range).await.is_ok());
    }

    #[test]
    fn a_term_the_scan_range_cannot_hold_is_rejected() {
        assert!(check_selector_bounds(None, 0).is_ok());
        assert!(check_selector_bounds(Some(0), 0).is_ok());
        assert!(check_selector_bounds(Some(MAX_TIME_MS), -MAX_TIME_MS).is_ok());

        assert!(check_selector_bounds(Some(i64::MIN), 0).is_err());
        assert!(check_selector_bounds(Some(i64::MAX), 0).is_err());
        assert!(check_selector_bounds(None, i64::MAX).is_err());
        assert!(check_time_bound("the range", i64::MAX).is_err());

        let message = check_selector_bounds(Some(i64::MIN), 0)
            .unwrap_err()
            .to_string();
        assert!(message.contains("@ modifier timestamp"), "{message}");
        assert!(message.contains(&MAX_TIME_MS.to_string()), "{message}");
    }

    /// `year()` has no series to read, so no store is asked: the
    /// evaluation time comes from the grid the planner already holds.
    /// `time()` at the top of a query is the scalar table and nothing
    /// else. `scalar(up)` is typed the same but reads a series, so the
    /// store is asked, and an operand that needs the data is not a
    /// constant the folds can take, which is still the gap it was.
    #[tokio::test]
    async fn a_scalar_returning_call_is_the_scalar_table() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        assert!(hints_of("time()", range).await.is_empty());
        assert!(hints_of("pi()", range).await.is_empty());
        let hints = hints_of("scalar(up)", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].func.as_deref(), Some("scalar"));
        assert_eq!(hints[0].grouping, None);
        for query in ["scalar(up) + 1", "abs(x) + scalar(up)"] {
            let err = plan_of(query, range).await.unwrap_err();
            assert!(
                matches!(&err, EngineError::Unsupported(f) if f == "the scalar function"),
                "{query}: {err}"
            );
        }
    }

    /// The store hears `timestamp` only when the selector is what it
    /// reads; through another function it hears that function, since
    /// the time then comes from the step and not from the store.
    #[tokio::test]
    async fn timestamp_reaches_the_store_only_over_a_bare_selector() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in ["timestamp(x)", "timestamp(((x)))"] {
            let hints = hints_of(query, range).await;
            assert_eq!(hints.len(), 1, "{query}");
            assert_eq!(hints[0].func.as_deref(), Some("timestamp"), "{query}");
        }
        let hints = hints_of("timestamp(abs(x))", range).await;
        assert_eq!(hints[0].func.as_deref(), Some("abs"));
    }

    #[tokio::test]
    async fn a_date_function_without_a_vector_asks_no_store() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        assert!(hints_of("year()", range).await.is_empty());
        let hints = hints_of("year(up)", range).await;
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].func.as_deref(), Some("year"));
    }

    #[tokio::test]
    async fn every_supported_aggregation_plans() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for op in [
            "sum", "avg", "count", "min", "max", "group", "stddev", "stdvar",
        ] {
            let query = format!("{op} by (pod) (up)");
            assert!(plan_of(&query, range).await.is_ok(), "{query}");
        }
        for op in ["topk", "bottomk", "quantile", "limitk", "limit_ratio"] {
            let query = format!("{op} by (pod) (1, up)");
            assert!(plan_of(&query, range).await.is_ok(), "{query}");
        }
        for (query, gap) in [
            (r#"count_values("v", up)"#, "count_values"),
            ("topk(scalar(up), up)", "scalar"),
        ] {
            let err = plan_of(query, range).await.unwrap_err();
            assert!(matches!(err, EngineError::Unsupported(_)), "{query}: {err}");
            assert!(err.to_string().contains(gap), "{query}: {err}");
        }
    }

    /// Upstream's parser refuses `1 > 1` because it cannot mean the
    /// filter a comparison usually is. Ours accepts it, so the rule is
    /// held here, in upstream's words.
    #[tokio::test]
    async fn a_comparison_between_scalars_needs_the_bool_modifier() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in ["1 > 1", "(1 > 1)", "time() <= 100", "2 * (1 == 1)"] {
            let err = plan_of(query, range).await.unwrap_err();
            assert_eq!(
                err.to_string(),
                "comparisons between scalars must use BOOL modifier",
                "{query}"
            );
            assert!(matches!(err, EngineError::Query(_)), "{query}: {err}");
        }

        // With the modifier, or with a vector on either side, the
        // comparison is a query the engine answers.
        assert!(plan_of("1 > bool 1", range).await.is_ok());
        assert!(plan_of("up > 1", range).await.is_ok());
        assert!(plan_of("up and up", range).await.is_ok());
    }

    /// The rest of upstream's binary arm, in upstream's words, and in
    /// the order the walk reaches them.
    #[tokio::test]
    async fn the_parse_time_rules_are_upstreams_and_the_inner_one_wins() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        let fails = |query: &'static str| async move {
            plan_of(query, range).await.unwrap_err().to_string()
        };

        assert_eq!(
            fails("up + bool 1").await,
            "bool modifier can only be used on comparison operators"
        );
        // A scalar operand has no labels to match on -- but only the
        // named ones are refused, as upstream refuses them.
        assert_eq!(
            fails("up + on(pod) 1").await,
            "vector matching only allowed between instant vectors"
        );
        assert!(plan_of("up + on() 1", range).await.is_ok());
        // Both operands are vectors, so this reaches the other arm.
        assert_eq!(
            fails("up and on(pod) group_left() up").await,
            r#"no grouping allowed for "and" operation"#
        );
        assert_eq!(
            fails("up and 1").await,
            r#"set operator "and" not allowed in binary scalar expression"#
        );
        // The walk goes down before it checks the node it is on, so the
        // comparison inside is what the query is refused for.
        assert_eq!(
            fails("(1 > 1) and up").await,
            "comparisons between scalars must use BOOL modifier"
        );
    }

    /// A string or a range vector as an operand is a query error, not a
    /// gap: no operator upstream has ever taken one.
    #[tokio::test]
    async fn a_binary_operand_must_be_a_scalar_or_an_instant_vector() {
        let range = RangeQuery::new(0, 60_000, 30_000);
        for query in [r#""foo" + 1"#, r#"1 + "foo""#, "foo[5m] + 1", "1 + foo[5m]"] {
            let err = plan_of(query, range).await.unwrap_err();
            assert_eq!(
                err.to_string(),
                "binary expression must contain only scalar and instant vector types",
                "{query}"
            );
            assert!(matches!(err, EngineError::Query(_)), "{query}: {err}");
        }
    }

    #[tokio::test]
    async fn a_step_that_is_not_positive_is_a_query_error() {
        let err = plan_of("up", RangeQuery::new(0, 60_000, 0))
            .await
            .unwrap_err();
        assert!(matches!(err, EngineError::Query(_)), "{err}");
    }
}
