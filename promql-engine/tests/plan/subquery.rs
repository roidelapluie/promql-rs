//! Plan pins for the topic of `promql-conformance/testdata/prometheus/subquery.test`.

use insta::assert_snapshot;

use super::{Bounds, Case};

const RANGE: Bounds = Bounds {
    start_ms: 600_000,
    end_ms: 1_200_000,
    step_ms: 30_000,
};

/// Two evaluations with the gathering between them: the lower one runs on the
/// grid of the subquery, the upper one on the query's. The blocks of the lower
/// one end at the gathering, which numbers the series.
#[test]
fn a_function_over_a_subquery() {
    let case = Case::new(RANGE, &[r#"http_requests_total{pod="api-1"} 0"#]);
    let query = "max_over_time(rate(http_requests_total[5m])[10m:1m] offset 45s)";
    assert_snapshot!("a_function_over_a_subquery", case.plan(query), query);
    assert_snapshot!(
        "a_function_over_a_subquery_physical",
        case.physical(query),
        query
    );
}

/// What the storage of upstream holds back is only taken out where a step would
/// read it.
#[test]
fn only_a_selector_that_reads_too_much_is_clipped() {
    let at_5 = Bounds {
        start_ms: 5,
        end_ms: 5,
        step_ms: 1,
    };
    let case = Case::new(at_5, &["x 0"]);
    for (query, clipped) in [
        ("x @ 0.001 offset -0.0005", true),
        // The grid of the selector ends at 4ms, but its last step is at 3ms.
        (
            "last_over_time(last_over_time(x[5ms:3ms] offset 0.0006)[5ms:1ms] offset 0.0006)",
            false,
        ),
        (
            "last_over_time(last_over_time(x[5ms:1ms] offset 0.0006)[5ms:1ms] offset 0.0006)",
            true,
        ),
    ] {
        let plan = case.plan(query);
        assert_eq!(plan.contains("promql_between"), clipped, "{query}\n{plan}");
    }
}
