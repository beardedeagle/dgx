package nccl

import (
	"errors"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// errInvalidScore is the original implementation's single measurement failure: any malformed,
// incomplete, or incorrect capture reports it, so a partial sweep can never
// be scored as a real measurement.
var errInvalidScore = errors.New("nccl: score: Invalid/incomplete NCCL measurement or correctness failure")

// outOfBoundsPattern matches the nccl-tests correctness summary line.
var outOfBoundsPattern = regexp.MustCompile(`(?m)^#\s*Out of bounds values\s*:\s*(\d+)\s+OK\s*$`)

// bandwidthPattern matches the nccl-tests bandwidth summary line.
var bandwidthPattern = regexp.MustCompile(`(?m)^#\s*Avg bus bandwidth\s*:\s*(\S+)\s*$`)

// ScoreRow is one validated data row of an nccl-tests capture.
type ScoreRow struct {
	Size int64
	// BusBandwidthA is the bus bandwidth from the original implementation's column 7.
	BusBandwidthA float64
	// BusBandwidthB is the bus bandwidth from the original implementation's column 11.
	BusBandwidthB float64
}

// Score is a fully validated measurement: the complete size sweep, the
// out-of-bounds correctness headline, and the average bus bandwidth the
// original implementation prints. A Score is only ever returned after every correctness
// check in ParseScore has passed.
type Score struct {
	Rows        []ScoreRow
	OutOfBounds int64
	Average     float64
}

// String renders the average exactly as the original implementation prints it: twelve
// significant digits, trailing zeros dropped.
func (s Score) String() string { return strconv.FormatFloat(s.Average, 'g', 12, 64) }

// isDigits reports whether s is a non-empty run of ASCII digits, mirroring
// the isdigit() gate that recognizes a data row.
func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// closeEnough mirrors math.isclose with the original implementation's rel_tol=0.001 and
// abs_tol=0.011, so a summary that agrees with the row mean to rounding is
// accepted and anything beyond it fails.
func closeEnough(a, b float64) bool {
	return math.Abs(a-b) <= math.Max(0.001*math.Max(math.Abs(a), math.Abs(b)), 0.011)
}

// ParseScore mirrors nccl_score: it validates the full doubling size sweep,
// the fixed operation columns, the zero error counters, the out-of-bounds
// summary, and the agreement between the bandwidth summary and the row
// bandwidths, then reports the average bus bandwidth. Every rejection is
// errInvalidScore.
//
// Args: text is the nccl-tests output; startSize and endSize are the
// requested sweep bounds (the original implementation's $1 and $2).
//
// Returns: the validated Score, or errInvalidScore.
func ParseScore(text string, startSize, endSize int64) (Score, error) {
	if startSize <= 0 || endSize < startSize {
		return Score{}, errInvalidScore
	}
	var rows []ScoreRow
	for _, line := range strings.Split(text, "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 || !isDigits(fields[0]) {
			continue
		}
		if len(fields) != 13 || fields[2] != "float" || fields[3] != "sum" || fields[4] != "-1" ||
			fields[8] != "0" || fields[12] != "0" {
			return Score{}, errInvalidScore
		}
		if !validNumbers(fields) {
			return Score{}, errInvalidScore
		}
		size, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			return Score{}, errInvalidScore
		}
		count, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil || count < 0 || count > math.MaxInt64/4 || count*4 != size {
			return Score{}, errInvalidScore
		}
		first, _ := strconv.ParseFloat(fields[7], 64)
		second, _ := strconv.ParseFloat(fields[11], 64)
		rows = append(rows, ScoreRow{Size: size, BusBandwidthA: first, BusBandwidthB: second})
	}
	expected := sweepSizes(startSize, endSize)
	if len(rows) != len(expected) {
		return Score{}, errInvalidScore
	}
	for i := range rows {
		if rows[i].Size != expected[i] {
			return Score{}, errInvalidScore
		}
	}
	// The original implementation compares the captured text to "0" as a string, so spellings
	// like "00" fail there and must fail here too.
	checks := outOfBoundsPattern.FindAllStringSubmatch(text, -1)
	if len(checks) != 1 || checks[0][1] != "0" {
		return Score{}, errInvalidScore
	}
	outOfBounds, err := strconv.ParseInt(checks[0][1], 10, 64)
	if err != nil {
		return Score{}, errInvalidScore
	}
	summaries := bandwidthPattern.FindAllStringSubmatch(text, -1)
	if len(summaries) != 1 {
		return Score{}, errInvalidScore
	}
	score, err := strconv.ParseFloat(summaries[0][1], 64)
	if err != nil || math.IsNaN(score) || math.IsInf(score, 0) || score <= 0 {
		return Score{}, errInvalidScore
	}
	sum := 0.0
	for _, row := range rows {
		sum += row.BusBandwidthA + row.BusBandwidthB
	}
	mean := sum / float64(2*len(rows))
	if !closeEnough(score, mean) {
		return Score{}, errInvalidScore
	}
	return Score{Rows: rows, OutOfBounds: outOfBounds, Average: score}, nil
}

// validNumbers checks the six numeric columns of a data row: every value
// must parse as a finite positive float (rejecting zero, negatives, NaN,
// and infinity, exactly as the original implementation does).
func validNumbers(fields []string) bool {
	for _, index := range []int{5, 6, 7, 9, 10, 11} {
		value, err := strconv.ParseFloat(fields[index], 64)
		if err != nil || math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 {
			return false
		}
	}
	return true
}

// sweepSizes builds the expected doubling sizes from startSize to endSize
// without overflowing: the loop stops by division rather than by doubling.
func sweepSizes(startSize, endSize int64) []int64 {
	var expected []int64
	for size := startSize; ; size *= 2 {
		expected = append(expected, size)
		if size > endSize/2 {
			break
		}
	}
	return expected
}
