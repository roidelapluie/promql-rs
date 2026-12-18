//! Structural hand-port of `github.com/prometheus/prometheus/model`, the
//! `histogram` package for now. Prometheus at the commit named in
//! `promql-conformance/testdata/prometheus/UPSTREAM.md`
//! (`ccdfcea89903f5966d3f6b73631f1b37f907dbeb`) is the spec.

pub mod histogram;
