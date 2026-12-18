package histogram

// Cases for paths the upstream tables leave uncovered. The inputs are
// chosen here; the expected values are what upstream computes for them.

import "testing"

func TestExtraAdd(t *testing.T) {
	type tc struct {
		name           string
		in1, comp, in2 *FloatHistogram
		expectedAdd    *FloatHistogram
		expectedKahan  *FloatHistogram
		expectedComp   *FloatHistogram
		resetIn2AfterIn1 bool
	}
	cases := []tc{
		{
			// The negative side cuts a populated bucket at a larger
			// threshold than the positive side, so zeroCountForLargerThreshold
			// starts over.
			name: "zero threshold within a populated negative bucket",
			in1: &FloatHistogram{
				ZeroThreshold:   0.01,
				ZeroCount:       1,
				Count:           22,
				Sum:             -3.5,
				PositiveSpans:   []Span{{-1, 1}},
				PositiveBuckets: []float64{4},
				NegativeSpans:   []Span{{-1, 3}},
				NegativeBuckets: []float64{7, 6, 4},
			},
			in2: &FloatHistogram{
				ZeroThreshold:   0.7,
				ZeroCount:       2,
				Count:           5,
				Sum:             1.5,
				PositiveSpans:   []Span{{1, 1}},
				PositiveBuckets: []float64{3},
			},
		},
		{
			// The receiver's resolution is reduced while it carries
			// non-zero compensation terms, which kahanReduceResolution
			// merges along with the buckets.
			name: "kahan add reduces the receiver with compensation terms",
			in1: &FloatHistogram{
				Schema:          1,
				Count:           1e16 + 4,
				Sum:             3,
				PositiveSpans:   []Span{{0, 4}},
				PositiveBuckets: []float64{1e16, 1, 1, 2},
				NegativeSpans:   []Span{{1, 2}},
				NegativeBuckets: []float64{1e16, 1},
			},
			comp: &FloatHistogram{
				Schema:          1,
				PositiveSpans:   []Span{{0, 4}},
				PositiveBuckets: []float64{0.5, 0.25, 0.125, 1e-3},
				NegativeSpans:   []Span{{1, 2}},
				NegativeBuckets: []float64{0.75, 0.5},
			},
			in2: &FloatHistogram{
				Count:           3,
				Sum:             1,
				PositiveSpans:   []Span{{0, 2}},
				PositiveBuckets: []float64{1, 2},
				NegativeSpans:   []Span{{1, 1}},
				NegativeBuckets: []float64{1},
			},
		},
	}
	for i := range cases {
		c := &cases[i]
		a := c.in1.Copy()
		if _, _, _, err := a.Add(c.in2); err != nil {
			t.Fatal(err)
		}
		c.expectedAdd = a.Compact(0)
		k := c.in1.Copy()
		var comp *FloatHistogram
		if c.comp != nil {
			comp = c.comp.Copy()
		}
		comp, _, _, err := k.KahanAdd(c.in2, comp)
		if err != nil {
			t.Fatal(err)
		}
		c.expectedKahan = k.Copy()
		c.expectedComp = comp.Copy()
		c.resetIn2AfterIn1 = c.in2.DetectReset(c.in1)
	}
	dumpCases(t, cases)
}
