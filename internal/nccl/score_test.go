package nccl

import (
	"fmt"
	"strings"
	"testing"
)

const scoreErrText = "nccl: score: Invalid/incomplete NCCL measurement or correctness failure"

// ncclResult builds a complete, correct capture for the requested sweep,
// mirroring the test helper in the original implementation's regression suite.
func ncclResult(start, end int64, score string) string {
	var b strings.Builder
	for size := start; ; size *= 2 {
		fmt.Fprintf(&b, "%d %d float sum -1 100 30 %s 0 100 30 %s 0\n", size, size/4, score, score)
		if size > end/2 {
			break
		}
	}
	b.WriteString("# Out of bounds values : 0 OK\n")
	b.WriteString("# Avg bus bandwidth : " + score + "\n")
	return b.String()
}

func TestParseScoreValid(t *testing.T) {
	score, err := ParseScore(ncclResult(134217728, 2147483648, "20"), 134217728, 2147483648)
	if err != nil {
		t.Fatalf("ParseScore: %v", err)
	}
	if score.Average != 20 || score.OutOfBounds != 0 || len(score.Rows) != 5 {
		t.Errorf("Score = %+v, want average 20, out-of-bounds 0, 5 rows", score)
	}
	wantSizes := []int64{134217728, 268435456, 536870912, 1073741824, 2147483648}
	for i, row := range score.Rows {
		if row.Size != wantSizes[i] || row.BusBandwidthA != 20 || row.BusBandwidthB != 20 {
			t.Errorf("row %d = %+v, want size %d, bandwidths 20", i, row, wantSizes[i])
		}
	}
	if score.String() != "20" {
		t.Errorf("String() = %q, want %q", score.String(), "20")
	}
}

func TestParseScoreTuningSweep(t *testing.T) {
	score, err := ParseScore(ncclResult(1048576, 268435456, "20.123456789"), 1048576, 268435456)
	if err != nil {
		t.Fatalf("ParseScore: %v", err)
	}
	if score.Average != 20.123456789 || len(score.Rows) != 9 {
		t.Errorf("Score average = %v, rows = %d, want 20.123456789, 9", score.Average, len(score.Rows))
	}
	if score.String() != "20.123456789" {
		t.Errorf("String() = %q, want %q", score.String(), "20.123456789")
	}
}

func TestParseScoreSkipsHeadersAndTabs(t *testing.T) {
	text := "nccl-tests banner\n" +
		"134217728\t33554432\tfloat\tsum\t-1\t100\t30\t20\t0\t100\t30\t20\t0\n" +
		strings.Join(strings.Split(ncclResult(134217728, 2147483648, "20"), "\n")[1:], "\n")
	score, err := ParseScore(text, 134217728, 2147483648)
	if err != nil || score.Average != 20 {
		t.Errorf("ParseScore = %+v, %v, want average 20", score, err)
	}
}

func TestParseScoreAveragesBothBandwidthColumns(t *testing.T) {
	var b strings.Builder
	for size := int64(134217728); ; size *= 2 {
		fmt.Fprintf(&b, "%d %d float sum -1 100 30 10 0 100 30 30 0\n", size, size/4)
		if size > 2147483648/2 {
			break
		}
	}
	b.WriteString("# Out of bounds values : 0 OK\n# Avg bus bandwidth : 20\n")
	score, err := ParseScore(b.String(), 134217728, 2147483648)
	if err != nil || score.Average != 20 || score.Rows[0].BusBandwidthA != 10 || score.Rows[0].BusBandwidthB != 30 {
		t.Errorf("ParseScore = %+v, %v, want average 20 from mean(10, 30)", score, err)
	}
}

func TestParseScoreSummaryTolerance(t *testing.T) {
	// Row bandwidths 1: a summary 0.005 away passes on abs_tol though it is
	// beyond rel_tol; 0.02 away fails both.
	var b strings.Builder
	for size := int64(134217728); ; size *= 2 {
		fmt.Fprintf(&b, "%d %d float sum -1 100 30 1 0 100 30 1 0\n", size, size/4)
		if size > 2147483648/2 {
			break
		}
	}
	within := b.String() + "# Out of bounds values : 0 OK\n# Avg bus bandwidth : 1.005\n"
	if _, err := ParseScore(within, 134217728, 2147483648); err != nil {
		t.Errorf("ParseScore within abs tolerance: %v", err)
	}
	beyond := strings.Replace(within, "bandwidth : 1.005", "bandwidth : 1.02", 1)
	if _, err := ParseScore(beyond, 134217728, 2147483648); err == nil {
		t.Error("ParseScore beyond tolerance = nil error, want rejection")
	}
}

func TestScoreString(t *testing.T) {
	for _, tc := range []struct {
		value float64
		want  string
	}{
		{20, "20"},
		{20.123456789, "20.123456789"},
		{0.0001234567890123, "0.000123456789012"},
		{123456789.123456789, "123456789.123"},
		{1e20, "1e+20"},
		{1e-05, "1e-05"},
		{100, "100"},
		{0.1, "0.1"},
		{3.14159265358979, "3.14159265359"},
		{1000000000000.5, "1e+12"},
		{999999999999.5, "1e+12"},
	} {
		if got := (Score{Average: tc.value}).String(); got != tc.want {
			t.Errorf("Score{Average: %v}.String() = %q, want %q", tc.value, got, tc.want)
		}
	}
}

func TestParseScoreInvalid(t *testing.T) {
	valid := ncclResult(134217728, 2147483648, "20")
	lines := strings.Split(valid[:len(valid)-1], "\n") // drop final newline
	fields := strings.Fields(lines[0])
	replaceField := func(index int, value string) string {
		row := append([]string{}, fields...)
		row[index] = value
		return strings.Join(append([]string{strings.Join(row, " ")}, lines[1:]...), "\n")
	}
	cases := map[string]string{
		"empty":             "",
		"missing-row":       strings.Join(lines[1:], "\n") + "\n",
		"duplicate-row":     valid + lines[0] + "\n",
		"reordered":         strings.Join(append(append([]string{lines[1]}, lines[0]), lines[2:]...), "\n"),
		"missing-summary":   strings.Join(lines[:len(lines)-1], "\n") + "\n",
		"duplicate-summary": valid + lines[len(lines)-1] + "\n",
		"missing-check":     strings.Replace(valid, lines[len(lines)-2]+"\n", "", 1),
		"duplicate-check":   valid + lines[len(lines)-2] + "\n",
		"bounds-error":      strings.Replace(valid, "0 OK", "1 ERROR", 1),
		"summary-mismatch":  strings.Replace(valid, "bandwidth : 20", "bandwidth : 21", 1),
		"count-mismatch":    replaceField(1, "1"),
		"wrong-root":        replaceField(4, "0"),
		"wrong-type":        replaceField(2, "double"),
		"wrong-op":          replaceField(3, "prod"),
		"wrong-error-a":     replaceField(8, "1"),
		"wrong-error-b":     replaceField(12, "1"),
		"short-row":         strings.Join(append([]string{strings.Join(fields[:12], " ")}, lines[1:]...), "\n"),
		"long-row":          strings.Join(append([]string{strings.Join(fields, " ") + " extra"}, lines[1:]...), "\n"),
		"bad-size":          replaceField(0, "bad"),
	}
	for _, index := range []int{5, 6, 7, 9, 10, 11} {
		for _, value := range []string{"0", "-1", "nan", "inf"} {
			cases[fmt.Sprintf("numeric-%d-%s", index, value)] = replaceField(index, value)
		}
	}
	for _, value := range []string{"0", "-1", "nan", "inf", "bad"} {
		cases["summary-"+value] = strings.Replace(valid, "bandwidth : 20", "bandwidth : "+value, 1)
	}
	for name, text := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := ParseScore(text, 134217728, 2147483648)
			if err == nil {
				t.Fatal("ParseScore = nil error, want rejection")
			}
			if err.Error() != scoreErrText {
				t.Errorf("error = %q, want %q", err, scoreErrText)
			}
		})
	}
}

func TestParseScoreBadRange(t *testing.T) {
	valid := ncclResult(134217728, 2147483648, "20")
	for _, pair := range [][2]int64{{0, 2147483648}, {-1, 2147483648}, {2147483648, 134217728}} {
		if _, err := ParseScore(valid, pair[0], pair[1]); err == nil {
			t.Errorf("ParseScore(start=%d, end=%d) = nil error, want rejection", pair[0], pair[1])
		}
	}
}

func TestParseScoreScientificSummary(t *testing.T) {
	text := strings.Replace(ncclResult(134217728, 2147483648, "20"), "bandwidth : 20", "bandwidth : 2.0e1", 1)
	score, err := ParseScore(text, 134217728, 2147483648)
	if err != nil || score.Average != 20 || score.String() != "20" {
		t.Errorf("ParseScore = %+v, %v, want average 20", score, err)
	}
}
