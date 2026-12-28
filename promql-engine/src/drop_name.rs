//! Upstream's `DropName` and `cleanupMetricLabels` (`promql/engine.go` at
//! 83962c35). A plan node marks all its rows with a flag; only where rows can
//! differ (`or`, `label_replace`) does the mark become the [`DROP_NAME`]
//! label, which rides every operator that copies labels.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, BooleanArray, StringViewArray, StructArray};
use datafusion::arrow::compute::kernels::cmp::eq;
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::{internal_err, plan_err, ScalarValue};
use datafusion::error::Result;
use datafusion::functions::core::expr_fn::{get_field, greatest};
use datafusion::functions_aggregate::expr_fn::{first_value, last_value};
use datafusion::functions_nested::expr_fn::{array_element, cardinality};
use datafusion::logical_expr::{
    col, lit, ColumnarValue, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};

use promql_parser::ast::{self, MatchOp};
use promql_parser::token::ItemType;

use crate::binary;
use crate::histogram::HISTOGRAMS;
use crate::labels;
use crate::matcher::METRIC_NAME;
use crate::series::{self, LABELS, SAMPLES, TIMESTAMP};

/// The reserved label carrying upstream's `DropName` per row.
pub const DROP_NAME: &str = "__promql_drop_name__";

/// The value [`DROP_NAME`] holds on a row whose name is to be dropped.
const DROP: &str = "1";

/// The labels upstream's `schema.IsMetadataLabel` is true of, which
/// `DropReserved` removes together.
pub const METADATA: [&str; 3] = [METRIC_NAME, "__type__", "__unit__"];

pub fn is_metadata(name: &str) -> bool {
    METADATA.contains(&name)
}

/// Whether `names` carries anything a mark would drop.
pub fn has_metadata(names: &[String]) -> bool {
    names.iter().any(|name| is_metadata(name))
}

pub fn has_mark(names: &[String]) -> bool {
    names.iter().any(|name| name == DROP_NAME)
}

/// `names` with [`DROP_NAME`] added, sorted.
pub fn with_mark(names: &[String]) -> Vec<String> {
    let mut out = names.to_vec();
    out.push(DROP_NAME.to_string());
    out.sort();
    out.dedup();
    out
}

/// Which [`METADATA`] labels the operators above a plan node can still
/// read. Unknown (`None` where it is passed) means all of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reads {
    metadata: [bool; 3],
    /// Whether series that differ in a metadata label alone have to stay
    /// apart, although nothing reads that label: they are rows of the result,
    /// and `or` has to tell which of them are one series.
    series: bool,
    /// Whether that is so of series that differ in their type or unit. Which
    /// they have is not in the query, so a set operator always asks for them.
    kinds: bool,
}

impl Reads {
    /// The metadata labels among `names`.
    pub fn named(names: &[String]) -> Reads {
        Reads {
            metadata: METADATA.map(|label| names.iter().any(|name| name == label)),
            ..Reads::default()
        }
    }

    /// What the result reads.
    pub fn result() -> Reads {
        Reads {
            series: true,
            ..Reads::default()
        }
    }

    /// What is read below an operator that marks every row.
    pub fn below_mark(self) -> Reads {
        Reads {
            series: false,
            ..self
        }
    }

    /// What is read below a set operator, which holds a series by its labels.
    pub fn below_set(self) -> Reads {
        Reads {
            kinds: true,
            ..self
        }
    }

    pub fn series(self) -> bool {
        self.series
    }

    /// What a `by`/`on` (`only`) or a `without`/`ignoring` list keeps. A
    /// `without` or `ignoring` list keeps no metadata label: upstream leaves
    /// all three out of the grouping and the signature.
    pub fn kept_by(names: &[String], only: bool) -> Reads {
        match only {
            true => Reads::named(names),
            false => Reads::default(),
        }
    }

    pub fn or(self, other: Reads) -> Reads {
        Reads {
            metadata: [0, 1, 2].map(|i| self.metadata[i] || other.metadata[i]),
            series: self.series || other.series,
            kinds: self.kinds || other.kinds,
        }
    }

    fn any_in(self, names: &[String]) -> bool {
        METADATA.iter().zip(self.metadata).any(|(label, read)| {
            (read || self.kinds && *label != METRIC_NAME) && names.iter().any(|name| name == label)
        })
    }
}

/// The metric names that the series of an expression can have, for the series
/// that keep theirs and for those that are marked. `None` is any name.
#[derive(Default)]
struct MetricNames<'a> {
    kept: Vec<Option<&'a str>>,
    marked: Vec<Option<&'a str>>,
}

impl<'a> MetricNames<'a> {
    fn of(expr: &'a ast::Expr) -> Self {
        match expr {
            ast::Expr::Paren(p) => Self::of(&p.expr),
            ast::Expr::StepInvariant(e) => Self::of(e),
            ast::Expr::VectorSelector(vs) => {
                let quoted = vs.label_matchers.iter().find(|m| {
                    m.name == METRIC_NAME && m.op == MatchOp::Equal && !m.value.is_empty()
                });
                let name = match vs.name.is_empty() {
                    true => quoted.map(|m| m.value.as_str()),
                    false => Some(vs.name.as_str()),
                };
                Self {
                    kept: vec![name],
                    marked: Vec::new(),
                }
            }
            ast::Expr::MatrixSelector(m) => Self::of(&m.vector_selector),
            ast::Expr::Unary(u) if u.op == ItemType::Sub => Self::of(&u.expr).mark(),
            ast::Expr::Unary(u) => Self::of(&u.expr),
            ast::Expr::NumberLiteral(_) | ast::Expr::StringLiteral(_) | ast::Expr::Duration(_) => {
                Self::default()
            }
            ast::Expr::Call(call) => {
                let of = call
                    .args
                    .iter()
                    .map(Self::of)
                    .fold(Self::default(), Self::or);
                match call.func.name.as_str() {
                    "last_over_time" | "first_over_time" | "sort" | "sort_desc"
                    | "sort_by_label" | "sort_by_label_desc" => of,
                    // It can write the name, also on series that have none.
                    "label_replace" | "label_join" => {
                        let mut of = of.any();
                        of.kept = vec![None];
                        of
                    }
                    _ => of.mark(),
                }
            }
            ast::Expr::Aggregate(a) => match a.op {
                ItemType::Topk | ItemType::Bottomk | ItemType::Limitk | ItemType::LimitRatio => {
                    Self::of(&a.expr)
                }
                _ if a.without || !has_metadata(&a.grouping) => Self::default(),
                _ => Self::of(&a.expr).any(),
            },
            ast::Expr::Binary(b) => {
                let (lhs, rhs) = (Self::of(&b.lhs), Self::of(&b.rhs));
                match binary::Op::from_token(b.op) {
                    Some(binary::Op::Or) => lhs.or(rhs),
                    Some(binary::Op::And | binary::Op::Unless) => lhs,
                    Some(op) if op.drops_metric_name(b.return_bool) => lhs.or(rhs).mark(),
                    // A filter: only one between two vectors clears the mark.
                    _ if [&b.lhs, &b.rhs]
                        .map(|e| e.value_type())
                        .contains(&ast::ValueType::Scalar) =>
                    {
                        lhs.or(rhs)
                    }
                    _ => lhs.or(rhs).unmark(),
                }
            }
            _ => Self {
                kept: vec![None],
                marked: vec![None],
            },
        }
    }

    fn or(mut self, other: Self) -> Self {
        self.kept.extend(other.kept);
        self.marked.extend(other.marked);
        self
    }

    fn mark(mut self) -> Self {
        self.marked.append(&mut self.kept);
        self
    }

    fn unmark(mut self) -> Self {
        self.kept.append(&mut self.marked);
        self
    }

    fn any(self) -> Self {
        let any = !self.kept.is_empty() || !self.marked.is_empty();
        Self {
            kept: any.then_some(None).into_iter().collect(),
            marked: match self.marked.is_empty() {
                true => Vec::new(),
                false => vec![None],
            },
        }
    }
}

/// Whether two series can be the same but for their names, one of which is
/// marked, so that dropping it at once would take the two for one.
fn meet(names: &[Option<&str>], marked: &[Option<&str>], same: bool) -> bool {
    let either = |a: &Option<&str>, b: &Option<&str>| a.is_none() || b.is_none();
    names.iter().any(|a| {
        let mut marked = marked.iter();
        marked.any(|b| either(a, b) || (a == b) == same)
    })
}

/// Whether one side can keep the name of a series that the other side drops.
/// `or` has to answer such a series once, so it needs the names on both sides.
pub fn sides_disagree(lhs: &ast::Expr, rhs: &ast::Expr) -> bool {
    let (lhs, rhs) = (MetricNames::of(lhs), MetricNames::of(rhs));
    meet(&lhs.kept, &rhs.marked, true) || meet(&rhs.kept, &lhs.marked, true)
}

/// Whether dropping the marked names at once can leave two series of `expr`
/// alike. A set operator, which holds a series by its labels, would lose one.
pub fn names_tell_apart(expr: &ast::Expr) -> bool {
    let names = MetricNames::of(expr);
    meet(&names.kept, &names.marked, false) || meet(&names.marked, &names.marked, false)
}

/// The `labels` struct of an operator that sets `DropName: true` on every
/// row: the name kept and the flag set, or, where nothing above can read
/// any metadata label these rows carry, the metadata dropped at once.
/// Returns the flag.
pub fn mark(input: &[String], reads: Option<Reads>) -> (Expr, Vec<String>, bool) {
    if reads.is_some_and(|reads| !reads.any_in(input)) {
        let (expr, names) = labels::keep(input, |n| !is_metadata(n) && n != DROP_NAME);
        return (expr, names, false);
    }
    let (expr, names) = labels::keep(input, |n| n != DROP_NAME);
    let marked = has_metadata(&names);
    (expr, names, marked)
}

/// [`mark`] where the operator drops the name, else the input's labels
/// and flag carried through.
pub fn mark_if(
    drops: bool,
    input: &[String],
    marked: bool,
    reads: Option<Reads>,
) -> (Expr, Vec<String>, bool) {
    if drops {
        return mark(input, reads);
    }
    let (expr, names) = labels::keep(input, |_| true);
    (expr, names, marked)
}

/// The [`DROP_NAME`] value of a row from a plan node whose flag is `marked`.
pub fn value(input: &[String], marked: bool) -> Expr {
    match marked {
        true => lit(DROP),
        false => labels::field(input, DROP_NAME),
    }
}

/// The mark of an aggregation's group. Upstream decides it anew at each step,
/// set if any member that answers there is marked, and a series keeps what the
/// last step said. So the rows of a group have to be those of the whole query.
pub fn last_marked(histograms: bool) -> Expr {
    let last = |column| get_field(array_element(col(column), lit(-1i64)), TIMESTAMP);
    let last = match histograms {
        // `greatest` skips NULL, the last of no samples.
        true => greatest(vec![last(SAMPLES), last(HISTOGRAMS)]),
        false => last(SAMPLES),
    };
    let mark = get_field(col(LABELS), DROP_NAME);
    // `DROP` sorts after "".
    last_value(
        mark.clone(),
        vec![last.sort(true, true), mark.sort(true, true)],
    )
}

/// `value` of the row that is first by `order`, of those with a sample or a
/// histogram: a series that answers nothing is not there.
pub fn first_that_answers(value: Expr, order: Expr) -> Expr {
    let answers = |column| cardinality(col(column)).gt(lit(0u64));
    let answers = answers(SAMPLES).or(answers(HISTOGRAMS));
    first_value(
        value,
        vec![answers.sort(false, false), order.sort(true, true)],
    )
}

/// `cleanupMetricLabels`: `promql_drop_name(labels, all)`, the metadata
/// labels emptied on every row if `all`, else where the mark is set, and the
/// mark gone. One call over the whole struct: a per-field `get_field` above a
/// root sort trips DataFusion's `push_down_leaf_projections`.
pub fn cleanup(all: bool) -> Expr {
    ScalarUDF::new_from_impl(Cleanup::default()).call(vec![col(LABELS), lit(all)])
}

const NAME: &str = "promql_drop_name";

#[derive(Debug, PartialEq, Eq, Hash)]
struct Cleanup {
    signature: Signature,
}

impl Default for Cleanup {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for Cleanup {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("{NAME}: return_field_from_args should be called instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let DataType::Struct(fields) = args.arg_fields[0].data_type() else {
            return plan_err!("{NAME}: expects the labels struct");
        };
        let names: Vec<String> = fields
            .iter()
            .map(|field| field.name().clone())
            .filter(|name| name != DROP_NAME)
            .collect();
        Ok(Arc::new(Field::new(
            NAME,
            series::labels_type(&names),
            false,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let labels = args.args[0].to_array(args.number_rows)?;
        let labels = labels.as_struct();
        let all = matches!(
            &args.args[1],
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        );
        let empty = StringViewArray::new_scalar("");
        // `None`: no row keeps its metadata.
        let kept: Option<BooleanArray> = match (all, labels.column_by_name(DROP_NAME)) {
            (true, _) => None,
            (false, Some(mark)) => Some(eq(mark, &empty)?),
            (false, None) => return Ok(ColumnarValue::Array(Arc::new(labels.clone()))),
        };
        // One column of `""` shared by every metadata label.
        let blank: Option<ArrayRef> = kept.is_none().then(|| {
            Arc::new(StringViewArray::from_iter_values(std::iter::repeat_n(
                "",
                args.number_rows,
            ))) as ArrayRef
        });
        let mut fields = Vec::with_capacity(labels.num_columns());
        let mut columns = Vec::with_capacity(labels.num_columns());
        for (field, column) in labels.fields().iter().zip(labels.columns()) {
            match field.name().as_str() {
                DROP_NAME => continue,
                name if is_metadata(name) => columns.push(match &kept {
                    None => Arc::clone(blank.as_ref().expect("built where nothing is kept")),
                    Some(kept) if kept.true_count() == kept.len() => Arc::clone(column),
                    Some(kept) => zip(kept, column, &empty)?,
                }),
                _ => columns.push(Arc::clone(column)),
            }
            fields.push(Arc::clone(field));
        }
        let out = match fields.is_empty() {
            true => StructArray::new_empty_fields(args.number_rows, None),
            false => StructArray::try_new(Fields::from(fields), columns, None)?,
        };
        Ok(ColumnarValue::Array(Arc::new(out)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn marking_keeps_the_name_and_sets_the_flag() {
        let (_, names, marked) = mark(&s(&["__name__", DROP_NAME, "pod"]), None);
        assert_eq!(names, s(&["__name__", "pod"]));
        assert!(marked);
    }

    #[test]
    fn a_label_set_without_metadata_is_not_marked() {
        let (_, names, marked) = mark(&s(&["pod"]), None);
        assert_eq!(names, s(&["pod"]));
        assert!(!marked);
    }

    #[test]
    fn marking_drops_the_metadata_at_once_where_none_is_read() {
        let input = s(&["__name__", "__type__", "pod"]);
        let (_, names, marked) = mark(&input, Some(Reads::default()));
        assert_eq!(names, s(&["pod"]));
        assert!(!marked);
        let (_, names, marked) = mark(&input, Some(Reads::named(&s(&["__type__"]))));
        assert_eq!(names, input);
        assert!(marked);
    }

    #[test]
    fn a_without_or_ignoring_list_reads_no_metadata() {
        let reads = Reads::kept_by(&s(&["pod"]), false);
        assert!(!reads.any_in(&s(&["__name__", "__type__", "__unit__"])));
        assert!(Reads::kept_by(&s(&["__type__"]), true).any_in(&s(&["__type__"])));
        assert!(Reads::named(&s(&["__name__"])).any_in(&s(&["__name__"])));
    }

    #[test]
    fn only_a_name_kept_and_dropped_makes_the_sides_disagree() {
        for (query, disagree) in [
            ("x or abs(x)", true),
            ("abs(x) or x", true),
            ("x or x", false),
            ("abs(x) or -x", false),
            ("x or rate(y[5m])", false),
            ("rate(x[5m]) or vector(0)", false),
            ("x or sum by (a) (abs(x))", false),
            (r#"x or abs({a="1"})"#, true),
            (r#"x or abs({"x"})"#, true),
            (r#"x or abs({__name__=~"y"})"#, true),
            ("x or sum by (__name__) (abs(x))", true),
            ("(x or abs(y)) or y", true),
            ("x or (abs(x) and y)", true),
            ("x or (y and abs(x))", false),
            ("x or (abs(y) == on (a) y)", false),
            ("abs(y) or (abs(y) == on (a) y)", true),
            (r#"x or label_replace(abs(y), "a", "b", "", "")"#, true),
            ("x or y * 2", false),
            ("x or topk(1, x > bool 2)", true),
            ("x or (abs(x) > 2)", true),
            ("x or (x > 2)", false),
        ] {
            let ast::Expr::Binary(b) = promql_parser::parse_expr(query).unwrap() else {
                panic!("{query} is not a binary expression")
            };
            assert_eq!(sides_disagree(&b.lhs, &b.rhs), disagree, "{query}");
        }
    }

    #[test]
    fn a_name_is_needed_where_a_side_has_several() {
        for (query, needed) in [
            ("rate(x[5m])", false),
            ("x", false),
            (r#"{__name__=~"x|y"}"#, false),
            (r#"rate({__name__=~"x|y"}[5m])"#, true),
            (r#"rate({a="1"}[5m])"#, true),
            ("rate(x[5m]) or rate(x[1m])", false),
            ("rate(x[5m]) or rate(y[5m])", true),
            ("rate(x[5m]) or y", true),
            ("x or y", false),
            (r#"sum by (a) (rate({a="1"}[5m]))"#, false),
            ("vector(1)", false),
        ] {
            let expr = promql_parser::parse_expr(query).unwrap();
            assert_eq!(names_tell_apart(&expr), needed, "{query}");
        }
    }

    #[test]
    fn with_mark_adds_the_mark_once_in_order() {
        let names = with_mark(&with_mark(&s(&["__type__", "pod"])));
        assert_eq!(names, s(&[DROP_NAME, "__type__", "pod"]));
    }
}
