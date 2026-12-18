package histogram

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unicode"
	"unsafe"
)

func snake(s string) string {
	if s == "in" {
		return "in_"
	}
	r := []rune(s)
	var b strings.Builder
	for i, c := range r {
		if unicode.IsUpper(c) {
			if i > 0 && (unicode.IsLower(r[i-1]) || unicode.IsDigit(r[i-1]) ||
				(unicode.IsUpper(r[i-1]) && i+1 < len(r) && unicode.IsLower(r[i+1]))) {
				b.WriteByte('_')
			}
			b.WriteRune(unicode.ToLower(c))
		} else {
			b.WriteRune(c)
		}
	}
	return b.String()
}

func rsFloat(f float64) string {
	switch {
	case math.IsNaN(f):
		return fmt.Sprintf("f64::from_bits(0x%x)", math.Float64bits(f))
	case math.IsInf(f, 1):
		return "f64::INFINITY"
	case math.IsInf(f, -1):
		return "f64::NEG_INFINITY"
	case f == math.MaxFloat64:
		return "f64::MAX"
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if !strings.ContainsAny(s, ".e") {
		s += ".0"
	}
	return s
}

var sentinels = map[error]string{}

func init() {
	for name, e := range map[string]error{
		"CountNotBigEnough":       ErrHistogramCountNotBigEnough,
		"CountMismatch":           ErrHistogramCountMismatch,
		"NegativeCount":           ErrHistogramNegativeCount,
		"NegativeBucketCount":     ErrHistogramNegativeBucketCount,
		"SpanNegativeOffset":      ErrHistogramSpanNegativeOffset,
		"SpansBucketsMismatch":    ErrHistogramSpansBucketsMismatch,
		"SpanIndexOutOfRange":     ErrHistogramSpanIndexOutOfRange,
		"CustomBucketsMismatch":   ErrHistogramCustomBucketsMismatch,
		"CustomBucketsInvalid":    ErrHistogramCustomBucketsInvalid,
		"CustomBucketsInfinite":   ErrHistogramCustomBucketsInfinite,
		"CustomBucketsNaN":        ErrHistogramCustomBucketsNaN,
		"IncompatibleSchema":      ErrHistogramsIncompatibleSchema,
		"CustomBucketsZeroCount":  ErrHistogramCustomBucketsZeroCount,
		"CustomBucketsZeroThresh": ErrHistogramCustomBucketsZeroThresh,
		"CustomBucketsNegSpans":   ErrHistogramCustomBucketsNegSpans,
		"CustomBucketsNegBuckets": ErrHistogramCustomBucketsNegBuckets,
		"ExpSchemaCustomBounds":   ErrHistogramExpSchemaCustomBounds,
		"InvalidSchema":           ErrHistogramsInvalidSchema,
		"UnknownSchema":           ErrHistogramsUnknownSchema,
	} {
		sentinels[e] = name
	}
}

var (
	fhType     = reflect.TypeOf(FloatHistogram{})
	spanType   = reflect.TypeOf(Span{})
	bucketType = reflect.TypeOf(Bucket[float64]{})
	errType    = reflect.TypeOf((*error)(nil)).Elem()
)

func rsType(t reflect.Type, nilable bool) string {
	switch {
	case t == fhType:
		return "FloatHistogram"
	case t.Kind() == reflect.Ptr && t.Elem() == fhType:
		if nilable {
			return "Option<FloatHistogram>"
		}
		return "FloatHistogram"
	case t == errType:
		return "HistogramError"
	case t == bucketType:
		return "Bucket<f64>"
	case t == spanType:
		return "Span"
	}
	switch t.Kind() {
	case reflect.String:
		return "&'static str"
	case reflect.Float64:
		return "f64"
	case reflect.Int:
		return "i64"
	case reflect.Int32:
		return "i32"
	case reflect.Int64:
		return "i64"
	case reflect.Uint32:
		return "u32"
	case reflect.Bool:
		return "bool"
	case reflect.Slice:
		return "Vec<" + rsType(t.Elem(), false) + ">"
	}
	panic("unsupported type " + t.String())
}

// exported returns an Interface()-able copy of a possibly unexported field.
func exported(v reflect.Value) reflect.Value {
	if v.CanInterface() {
		return v
	}
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem()
}

var hintNames = []string{"UnknownCounterReset", "CounterReset", "NotCounterReset", "GaugeType"}

func rsFH(v reflect.Value, indent string) string {
	h := v.Interface().(FloatHistogram)
	var parts []string
	add := func(k, s string) { parts = append(parts, k+": "+s) }
	if h.CounterResetHint != UnknownCounterReset {
		add("counter_reset_hint", "CounterResetHint::"+hintNames[h.CounterResetHint])
	}
	if h.Schema != 0 {
		add("schema", strconv.Itoa(int(h.Schema)))
	}
	for _, f := range []struct {
		k string
		v float64
	}{{"zero_threshold", h.ZeroThreshold}, {"zero_count", h.ZeroCount}, {"count", h.Count}, {"sum", h.Sum}} {
		if math.Float64bits(f.v) != 0 {
			add(f.k, rsFloat(f.v))
		}
	}
	if len(h.PositiveSpans) > 0 {
		add("positive_spans", rsSpans(h.PositiveSpans))
	}
	if len(h.NegativeSpans) > 0 {
		add("negative_spans", rsSpans(h.NegativeSpans))
	}
	if len(h.PositiveBuckets) > 0 {
		add("positive_buckets", rsFloats(h.PositiveBuckets))
	}
	if len(h.NegativeBuckets) > 0 {
		add("negative_buckets", rsFloats(h.NegativeBuckets))
	}
	if len(h.CustomValues) > 0 {
		add("custom_values", "cv(&"+rsFloats(h.CustomValues)[4:]+")")
	}
	if len(parts) == 0 {
		return "FloatHistogram::default()"
	}
	in := indent + "    "
	return "FloatHistogram {\n" + in + strings.Join(parts, ",\n"+in) + ",\n" + in + "..Default::default()\n" + indent + "}"
}

func rsSpans(s []Span) string {
	var p []string
	for _, x := range s {
		p = append(p, fmt.Sprintf("sp(%d, %d)", x.Offset, x.Length))
	}
	return "vec![" + strings.Join(p, ", ") + "]"
}

func rsFloats(s []float64) string {
	var p []string
	for _, x := range s {
		p = append(p, rsFloat(x))
	}
	return "vec![" + strings.Join(p, ", ") + "]"
}

func rsBucket(b Bucket[float64]) string {
	return fmt.Sprintf("Bucket { lower: %s, upper: %s, lower_inclusive: %t, upper_inclusive: %t, count: %s, index: %d }",
		rsFloat(b.Lower), rsFloat(b.Upper), b.LowerInclusive, b.UpperInclusive, rsFloat(b.Count), b.Index)
}

func rsValue(v reflect.Value, nilable bool, indent string) string {
	t := v.Type()
	switch {
	case t == fhType:
		return rsFH(v, indent)
	case t.Kind() == reflect.Ptr && t.Elem() == fhType:
		if v.IsNil() {
			if !nilable {
				panic("nil")
			}
			return "None"
		}
		s := rsFH(v.Elem(), indent)
		if nilable {
			return "Some(" + s + ")"
		}
		return s
	case t == errType:
		e := v.Interface().(error)
		n, ok := sentinels[e]
		if !ok {
			panic("unknown error " + e.Error())
		}
		return "HistogramError::" + n
	case t == bucketType:
		return rsBucket(v.Interface().(Bucket[float64]))
	case t == spanType:
		s := v.Interface().(Span)
		return fmt.Sprintf("sp(%d, %d)", s.Offset, s.Length)
	}
	switch t.Kind() {
	case reflect.String:
		return strconv.Quote(v.String())
	case reflect.Float64:
		return rsFloat(v.Float())
	case reflect.Int, reflect.Int32, reflect.Int64:
		return strconv.FormatInt(v.Int(), 10)
	case reflect.Uint32:
		return strconv.FormatUint(v.Uint(), 10)
	case reflect.Bool:
		return strconv.FormatBool(v.Bool())
	case reflect.Slice:
		if v.Len() == 0 {
			return "vec![]"
		}
		var p []string
		in := indent + "    "
		for i := 0; i < v.Len(); i++ {
			p = append(p, rsValue(exported(v.Index(i)), false, in))
		}
		if t.Elem() == bucketType {
			return "vec![\n" + in + strings.Join(p, ",\n"+in) + ",\n" + indent + "]"
		}
		return "vec![" + strings.Join(p, ", ") + "]"
	}
	panic("unsupported " + t.String())
}

func dumpCases(t *testing.T, cases any) {
	dir := os.Getenv("RS_DUMP_DIR")
	if dir == "" {
		return
	}
	cv := reflect.ValueOf(cases)
	var names []string
	var elems []reflect.Value
	isMap := cv.Kind() == reflect.Map
	if isMap {
		keys := cv.MapKeys()
		sort.Slice(keys, func(i, j int) bool { return keys[i].String() < keys[j].String() })
		for _, k := range keys {
			names = append(names, k.String())
			elems = append(elems, cv.MapIndex(k))
		}
	} else {
		for i := 0; i < cv.Len(); i++ {
			elems = append(elems, cv.Index(i))
		}
	}
	et := cv.Type().Elem()
	// Addressable copies so unexported fields can be read.
	for i, e := range elems {
		c := reflect.New(et).Elem()
		c.Set(e)
		elems[i] = c
	}
	nilable := make([]bool, et.NumField())
	for f := 0; f < et.NumField(); f++ {
		ft := et.Field(f).Type
		if ft.Kind() == reflect.Ptr {
			for _, e := range elems {
				if e.Field(f).IsNil() {
					nilable[f] = true
				}
			}
		}
	}
	var b strings.Builder
	mod := snake(strings.TrimPrefix(t.Name(), "Test"))
	fmt.Fprintf(&b, "/// Table of upstream `%s`.\npub mod %s {\n    use super::*;\n\n    pub struct Case {\n", t.Name(), mod)
	if isMap {
		b.WriteString("        pub name: &'static str,\n")
	}
	for f := 0; f < et.NumField(); f++ {
		fmt.Fprintf(&b, "        pub %s: %s,\n", snake(et.Field(f).Name), rsType(et.Field(f).Type, nilable[f]))
	}
	b.WriteString("    }\n\n    pub fn cases() -> Vec<Case> {\n        vec![\n")
	for i, e := range elems {
		b.WriteString("            Case {\n")
		if isMap {
			fmt.Fprintf(&b, "                name: %s,\n", strconv.Quote(names[i]))
		}
		for f := 0; f < et.NumField(); f++ {
			fmt.Fprintf(&b, "                %s: %s,\n", snake(et.Field(f).Name), rsValue(exported(e.Field(f)), nilable[f], "                "))
		}
		b.WriteString("            },\n")
	}
	b.WriteString("        ]\n    }\n}\n")
	if err := os.WriteFile(filepath.Join(dir, mod+".rs"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}
