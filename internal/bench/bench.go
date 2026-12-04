// Package bench implements the pure, locally testable parts of the
// benchmark and MTU autotuning flow: iperf3 JSON validation and scoring,
// MTU sweep planning, forward-trial aggregation, bidirectional
// disqualification, winner selection, and combined-rate math. Every
// function here is a pure function of its arguments (no processes, no
// network, no filesystem) so the decision logic can be tested exactly
// as the original shell tool computes it. Command execution (iperf3,
// SSH, sudo helpers) stays in the command layer; this package returns
// plans, aggregates and verdicts only.
package bench

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// CUDAProbe is the RDMA writes workload compiled on each benchmark node.
// The receiver checks the final mapped buffer with a CUDA kernel.
//
//go:embed probe.cu
var CUDAProbe string

// NumStreams is the fixed stream count the benchmark requires on every
// trial; the validation rejects any capture that does not use it.
const NumStreams = 8

// DefaultDuration is the trial length used when the caller does not
// state one; the original shell tool falls back to 8 seconds.
const DefaultDuration = 8

// DefaultTrials is the autotune trial count when SPARK_MTU_TRIALS is
// unset.
const DefaultTrials = 2

// DefaultCandidates is the autotune candidate set when
// SPARK_MTU_CANDIDATES is unset.
var DefaultCandidates = []int{1500, 9000}

// BidirThreshold is the fraction of a path's forward mean its weakest
// bidirectional direction must reach; below it the candidate is
// rejected as a duplex or path-MTU problem.
const BidirThreshold = 0.6

// WinnerMargin is the margin a later candidate must beat the current
// best by before it replaces it; ties within the margin keep the
// earlier candidate.
const WinnerMargin = 0.001

// ErrInvalidMeasurement marks a rejected iperf3 capture: malformed
// JSON, an error payload, or any failed consistency check. Callers
// treat it as "this trial did not measure" (retry or fail the trial)
// rather than as a programming error.
var ErrInvalidMeasurement = errors.New("bench: parse iperf3: Invalid/incomplete iperf3 JSON")

// invalidMeasurement wraps ErrInvalidMeasurement with the failing
// check, so the message stays greppable while naming the cause.
func invalidMeasurement(detail string) error {
	return fmt.Errorf("%w: %s", ErrInvalidMeasurement, detail)
}

// Score is a validated iperf3 throughput: the weakest direction's
// rate in Gbit/s and the receiver byte total of that forward
// direction. A Score is only ever returned after every validation in
// ParseScore has passed.
type Score struct {
	ScoreGbit float64
	Bytes     int64
}

// String renders the rate exactly as the original shell tool prints
// its scalar score: twelve significant digits, trailing zeros dropped.
func (s Score) String() string { return strconv.FormatFloat(s.ScoreGbit, 'g', 12, 64) }

// Aggregate is one validated sender or receiver total from a report
// capture.
type Aggregate struct {
	Bytes         int64
	BitsPerSecond float64
}

// Report is a validated report capture: the sender and receiver
// totals the original shell tool prints as [SUM] lines.
type Report struct {
	Sender   Aggregate
	Receiver Aggregate
}

// Lines renders the report exactly as the original shell tool prints
// it, sender first, with six significant digits for each value.
func (r Report) Lines() []string {
	return []string{
		formatSum("sender", r.Sender),
		formatSum("receiver", r.Receiver),
	}
}

func formatSum(label string, a Aggregate) string {
	gib := strconv.FormatFloat(float64(a.Bytes)/pow2(30), 'g', 6, 64)
	gbit := strconv.FormatFloat(a.BitsPerSecond/1e9, 'g', 6, 64)
	return "[SUM] " + gib + " GiB  " + gbit + " Gbit/s  " + label
}

func pow2(n int) float64 { return float64(int64(1) << n) }

// FormatScore renders a Gbit/s value with the twelve significant
// digits the original shell tool uses for scores and autotune means.
func FormatScore(v float64) string { return strconv.FormatFloat(v, 'g', 12, 64) }

// ParseScore validates one iperf3 JSON capture and reports its score
// (the weakest direction's rate in Gbit/s): the fixed TCP / 8-stream /
// duration header, the per-direction aggregates and their eight
// receiver streams, and the byte and rate agreement between them. Any
// rejection is ErrInvalidMeasurement.
//
// Args: data is the iperf3 -J output; duration is the requested
// trial length in seconds; bidir reports whether the capture holds
// both directions (the score is then the weaker one).
//
// Returns: the validated Score, or ErrInvalidMeasurement.
func ParseScore(data []byte, duration int, bidir bool) (Score, error) {
	if duration <= 0 {
		return Score{}, fmt.Errorf("bench: parse iperf3: duration must be positive")
	}
	doc, err := decodeDocument(data)
	if err != nil {
		return Score{}, err
	}
	if _, err := validateTestStart(doc, duration); err != nil {
		return Score{}, err
	}
	_, aggs, err := validateDirections(doc, duration, bidir)
	if err != nil {
		return Score{}, err
	}
	weakest := aggs[0].BitsPerSecond
	for _, agg := range aggs[1:] {
		if agg.BitsPerSecond < weakest {
			weakest = agg.BitsPerSecond
		}
	}
	score := weakest / 1e9
	if math.IsNaN(score) || math.IsInf(score, 0) || score <= 0 {
		return Score{}, invalidMeasurement("score is not a positive finite value")
	}
	return Score{ScoreGbit: score, Bytes: aggs[0].Bytes}, nil
}

// ParseFull validates one iperf3 JSON capture for the full-benchmark
// path: the score checks plus the fixed reverse/connected-endpoint
// requirements, so a capture from the wrong peer or direction can
// never be scored as the measured lane.
//
// Args: data is the iperf3 -J output; duration is the requested
// trial length in seconds; localHost and remoteHost are the expected
// iperf3 endpoints (IP strings).
//
// Returns: the validated Score, or ErrInvalidMeasurement.
func ParseFull(data []byte, duration int, localHost, remoteHost string) (Score, error) {
	if duration <= 0 {
		return Score{}, fmt.Errorf("bench: parse iperf3: duration must be positive")
	}
	if localHost == "" || remoteHost == "" {
		return Score{}, fmt.Errorf("bench: parse iperf3: local and remote hosts must not be empty")
	}
	doc, err := decodeDocument(data)
	if err != nil {
		return Score{}, err
	}
	start, err := validateTestStart(doc, duration)
	if err != nil {
		return Score{}, err
	}
	reverse, err := numberField(start, "reverse")
	if err != nil {
		return Score{}, err
	}
	if reverse != 0 {
		return Score{}, invalidMeasurement("test_start reverse must be 0")
	}
	startObj, _ := doc["start"].(map[string]any)
	connectedRaw, ok := startObj["connected"]
	if !ok {
		return Score{}, invalidMeasurement("missing field connected")
	}
	connected, ok := connectedRaw.([]any)
	if !ok || len(connected) != NumStreams {
		return Score{}, invalidMeasurement("connected must list 8 endpoints")
	}
	for _, entry := range connected {
		conn, ok := entry.(map[string]any)
		if !ok {
			return Score{}, invalidMeasurement("connected entry is not an object")
		}
		local, err := stringField(conn, "local_host")
		if err != nil {
			return Score{}, err
		}
		remote, err := stringField(conn, "remote_host")
		if err != nil {
			return Score{}, err
		}
		if local != localHost || remote != remoteHost {
			return Score{}, invalidMeasurement("connected endpoints do not match the measured lane")
		}
	}
	_, aggs, err := validateDirections(doc, duration, false)
	if err != nil {
		return Score{}, err
	}
	score := aggs[0].BitsPerSecond / 1e9
	if math.IsNaN(score) || math.IsInf(score, 0) || score <= 0 {
		return Score{}, invalidMeasurement("score is not a positive finite value")
	}
	return Score{ScoreGbit: score, Bytes: aggs[0].Bytes}, nil
}

// ParseReport validates one iperf3 JSON capture for the per-path
// report: the forward score checks plus the sender aggregate, so a
// capture whose send and receive totals disagree can never print as
// a measurement.
//
// Args: data is the iperf3 -J output; duration is the requested
// trial length in seconds.
//
// Returns: the validated Report, or ErrInvalidMeasurement.
func ParseReport(data []byte, duration int) (Report, error) {
	if duration <= 0 {
		return Report{}, fmt.Errorf("bench: parse iperf3: duration must be positive")
	}
	doc, err := decodeDocument(data)
	if err != nil {
		return Report{}, err
	}
	if _, err := validateTestStart(doc, duration); err != nil {
		return Report{}, err
	}
	end, aggs, err := validateDirections(doc, duration, false)
	if err != nil {
		return Report{}, err
	}
	sentRaw, ok := end["sum_sent"]
	if !ok {
		return Report{}, invalidMeasurement("missing field sum_sent")
	}
	sent, ok := sentRaw.(map[string]any)
	if !ok {
		return Report{}, invalidMeasurement("sum_sent is not an object")
	}
	sender, err := validateRow(sent, "seconds", duration)
	if err != nil {
		return Report{}, err
	}
	return Report{Sender: sender, Receiver: aggs[0]}, nil
}

// decodeDocument unmarshals one iperf3 capture into a number-preserving
// document, rejecting duplicate keys and error payloads: the decoder
// would otherwise silently keep the last duplicate and a truncated or
// failed client run could still score.
func decodeDocument(data []byte) (map[string]any, error) {
	if err := checkDuplicates(data); err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var doc any
	if err := dec.Decode(&doc); err != nil {
		return nil, invalidMeasurement("invalid JSON")
	}
	root, ok := doc.(map[string]any)
	if !ok {
		return nil, invalidMeasurement("top-level value is not an object")
	}
	if _, present := root["error"]; present {
		return nil, invalidMeasurement("iperf3 reported an error")
	}
	return root, nil
}

// checkDuplicates walks the JSON token stream and rejects any repeated
// key in any object, matching the strict duplicate-key rule the
// original shell tool applies before scoring.
func checkDuplicates(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	if err := checkValue(dec); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		if err != nil {
			return invalidMeasurement("invalid JSON")
		}
		return invalidMeasurement("trailing data after JSON value")
	}
	return nil
}

func checkValue(dec *json.Decoder) error {
	tok, err := dec.Token()
	if err != nil {
		return invalidMeasurement("invalid JSON")
	}
	delim, ok := tok.(json.Delim)
	if !ok {
		return nil
	}
	switch delim {
	case '{':
		seen := map[string]bool{}
		for dec.More() {
			keyTok, err := dec.Token()
			if err != nil {
				return invalidMeasurement("invalid JSON")
			}
			key, ok := keyTok.(string)
			if !ok {
				return invalidMeasurement("object key is not a string")
			}
			if seen[key] {
				return invalidMeasurement("duplicate JSON key")
			}
			seen[key] = true
			if err := checkValue(dec); err != nil {
				return err
			}
		}
		if _, err := dec.Token(); err != nil {
			return invalidMeasurement("invalid JSON")
		}
		return nil
	case '[':
		for dec.More() {
			if err := checkValue(dec); err != nil {
				return err
			}
		}
		if _, err := dec.Token(); err != nil {
			return invalidMeasurement("invalid JSON")
		}
		return nil
	default:
		return invalidMeasurement("invalid JSON")
	}
}

// numberField extracts the numeric field key, rejecting a missing
// field or a non-numeric value instead of coercing it.
func numberField(row map[string]any, key string) (float64, error) {
	raw, ok := row[key]
	if !ok {
		return 0, invalidMeasurement("missing field " + key)
	}
	num, ok := raw.(json.Number)
	if !ok {
		return 0, invalidMeasurement("field " + key + " is not a number")
	}
	value, err := strconv.ParseFloat(num.String(), 64)
	if err != nil {
		return 0, invalidMeasurement("field " + key + " is not a number")
	}
	return value, nil
}

// stringField extracts the string field key, rejecting a missing field
// or a non-string value.
func stringField(row map[string]any, key string) (string, error) {
	raw, ok := row[key]
	if !ok {
		return "", invalidMeasurement("missing field " + key)
	}
	value, ok := raw.(string)
	if !ok {
		return "", invalidMeasurement("field " + key + " is not a string")
	}
	return value, nil
}

// finitePositive extracts a strictly positive finite numeric field:
// zero, negative, NaN and infinite rates or byte counts can never be a
// real measurement.
func finitePositive(row map[string]any, key string) (float64, error) {
	value, err := numberField(row, key)
	if err != nil {
		return 0, err
	}
	if math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 {
		return 0, invalidMeasurement("field " + key + " must be positive and finite")
	}
	return value, nil
}

// validateTestStart checks the fixed test header (8 TCP streams, the
// requested duration, zero omit) and returns it for the full-benchmark
// reverse/connected checks.
func validateTestStart(doc map[string]any, duration int) (map[string]any, error) {
	startRaw, ok := doc["start"]
	if !ok {
		return nil, invalidMeasurement("missing field start")
	}
	start, ok := startRaw.(map[string]any)
	if !ok {
		return nil, invalidMeasurement("start is not an object")
	}
	testRaw, ok := start["test_start"]
	if !ok {
		return nil, invalidMeasurement("missing field test_start")
	}
	test, ok := testRaw.(map[string]any)
	if !ok {
		return nil, invalidMeasurement("test_start is not an object")
	}
	numStreams, err := numberField(test, "num_streams")
	if err != nil {
		return nil, err
	}
	if numStreams != NumStreams {
		return nil, invalidMeasurement("num_streams must be 8")
	}
	protocol, err := stringField(test, "protocol")
	if err != nil {
		return nil, err
	}
	if protocol != "TCP" {
		return nil, invalidMeasurement("protocol must be TCP")
	}
	testDuration, err := numberField(test, "duration")
	if err != nil {
		return nil, err
	}
	if testDuration != float64(duration) {
		return nil, invalidMeasurement("duration does not match the requested trial")
	}
	if omitRaw, present := test["omit"]; present {
		omit, ok := omitRaw.(json.Number)
		if !ok {
			return nil, invalidMeasurement("omit must be 0")
		}
		omitValue, err := strconv.ParseFloat(omit.String(), 64)
		if err != nil || omitValue != 0 {
			return nil, invalidMeasurement("omit must be 0")
		}
	}
	return test, nil
}

// validateDirections checks each direction's aggregate and its eight
// receiver streams, and the byte and rate agreement between them, so a
// capture whose streams do not add up to its headline total can never
// score.
//
// Args: doc is the decoded capture; duration is the requested trial
// length in seconds; bidir reports whether both directions are held.
//
// Returns: the end object for the report sender check, and one
// aggregate per direction in capture order, or
// ErrInvalidMeasurement.
func validateDirections(doc map[string]any, duration int, bidir bool) (map[string]any, []Aggregate, error) {
	endRaw, ok := doc["end"]
	if !ok {
		return nil, nil, invalidMeasurement("missing field end")
	}
	end, ok := endRaw.(map[string]any)
	if !ok {
		return nil, nil, invalidMeasurement("end is not an object")
	}
	keys := []string{"sum_received"}
	if bidir {
		keys = append(keys, "sum_received_bidir_reverse")
	}
	streamsRaw, ok := end["streams"]
	if !ok {
		return nil, nil, invalidMeasurement("missing field streams")
	}
	streams, ok := streamsRaw.([]any)
	if !ok || len(streams) != NumStreams*len(keys) {
		return nil, nil, invalidMeasurement("streams must list 8 entries per direction")
	}
	var aggs []Aggregate
	for direction, key := range keys {
		aggRaw, ok := end[key]
		if !ok {
			return nil, nil, invalidMeasurement("missing field " + key)
		}
		aggRow, ok := aggRaw.(map[string]any)
		if !ok {
			return nil, nil, invalidMeasurement(key + " is not an object")
		}
		agg, err := validateRow(aggRow, "seconds", duration)
		if err != nil {
			return nil, nil, err
		}
		var sumBytes int64
		var sumBps float64
		for _, entry := range streams[direction*NumStreams : (direction+1)*NumStreams] {
			stream, ok := entry.(map[string]any)
			if !ok {
				return nil, nil, invalidMeasurement("stream entry is not an object")
			}
			receiverRaw, ok := stream["receiver"]
			if !ok {
				return nil, nil, invalidMeasurement("missing field receiver")
			}
			receiver, ok := receiverRaw.(map[string]any)
			if !ok {
				return nil, nil, invalidMeasurement("receiver is not an object")
			}
			row, err := validateRow(receiver, "end", duration)
			if err != nil {
				return nil, nil, err
			}
			sumBytes += row.Bytes
			if sumBytes < 0 {
				return nil, nil, invalidMeasurement("stream bytes overflow")
			}
			sumBps += row.BitsPerSecond
		}
		if sumBytes != agg.Bytes {
			return nil, nil, invalidMeasurement("stream bytes do not sum to the aggregate")
		}
		if !isClose(sumBps, agg.BitsPerSecond, 0.01, 1) {
			return nil, nil, invalidMeasurement("stream rates do not sum to the aggregate")
		}
		aggs = append(aggs, agg)
	}
	return end, aggs, nil
}

// validateRow checks one aggregate or receiver stream row: positive
// finite fields, a zero start, the duration floor, integral byte
// counts, and the bits-per-second definition, so a row whose own
// numbers disagree can never feed the score.
//
// Args: row is the decoded object; elapsedKey is the interval field
// the rate is computed over ("seconds" for aggregates, "end" for
// receiver streams); duration is the requested trial length.
//
// Returns: the row's byte count and rate, or ErrInvalidMeasurement.
func validateRow(row map[string]any, elapsedKey string, duration int) (Aggregate, error) {
	bps, err := finitePositive(row, "bits_per_second")
	if err != nil {
		return Aggregate{}, err
	}
	bytesValue, err := finitePositive(row, "bytes")
	if err != nil {
		return Aggregate{}, err
	}
	seconds, err := finitePositive(row, "seconds")
	if err != nil {
		return Aggregate{}, err
	}
	elapsed, err := finitePositive(row, elapsedKey)
	if err != nil {
		return Aggregate{}, err
	}
	start, err := numberField(row, "start")
	if err != nil {
		return Aggregate{}, err
	}
	if start != 0 {
		return Aggregate{}, invalidMeasurement("start must be 0")
	}
	floor := float64(duration) - 0.5
	if seconds < floor {
		return Aggregate{}, invalidMeasurement("seconds is shorter than the requested trial")
	}
	if elapsed < floor {
		return Aggregate{}, invalidMeasurement("elapsed is shorter than the requested trial")
	}
	if bytesValue != math.Trunc(bytesValue) {
		return Aggregate{}, invalidMeasurement("bytes must be a whole number")
	}
	if bytesValue > float64(math.MaxInt64) {
		return Aggregate{}, invalidMeasurement("bytes is too large")
	}
	if !isClose(bps, 8*bytesValue/elapsed, 1e-6, 1) {
		return Aggregate{}, invalidMeasurement("bits_per_second does not match bytes and elapsed")
	}
	return Aggregate{Bytes: int64(bytesValue), BitsPerSecond: bps}, nil
}

// isClose mirrors the original shell tool's float agreement check:
// the values agree when they differ by no more than the larger of
// the relative and absolute tolerances.
func isClose(a, b, relTol, absTol float64) bool {
	return math.Abs(a-b) <= math.Max(relTol*math.Max(math.Abs(a), math.Abs(b)), absTol)
}

// isDigits reports whether s is a non-empty run of ASCII digits.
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

// finitePositiveFloat reports whether v is a strictly positive
// finite throughput or count, as every scored value must be.
func finitePositiveFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

// ParseCandidates splits the space-separated MTU list the autotune
// flow accepts and validates every entry, so an uninterpretable
// candidate list can never reach the sweep.
//
// Args: raw is the raw candidate string (for example "1500 9000").
//
// Returns: the validated MTU values in listed order, or an error
// naming the first offending entry.
func ParseCandidates(raw string) ([]int, error) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return nil, fmt.Errorf("bench: parse candidates: empty MTU candidates")
	}
	out := make([]int, 0, len(fields))
	for _, field := range fields {
		if len(field) > 5 || !isDigits(field) {
			return nil, fmt.Errorf("bench: parse candidates: invalid MTU %q", field)
		}
		value, err := strconv.Atoi(field)
		if err != nil || value < 1 || value > 65535 {
			return nil, fmt.Errorf("bench: parse candidates: invalid MTU %q", field)
		}
		out = append(out, value)
	}
	return out, nil
}

// ParseTrials validates the autotune trial count the original shell
// tool accepts: a decimal integer without leading zeros.
//
// Args: raw is the raw trial-count string.
//
// Returns: the validated trial count, or an error.
func ParseTrials(raw string) (int, error) {
	if raw == "" || raw[0] < '1' || raw[0] > '9' || !isDigits(raw) {
		return 0, fmt.Errorf("bench: parse trials: SPARK_MTU_TRIALS must be a positive integer")
	}
	value, err := strconv.Atoi(raw)
	if err != nil || value < 1 {
		return 0, fmt.Errorf("bench: parse trials: SPARK_MTU_TRIALS must be a positive integer")
	}
	return value, nil
}

// SweepPlan is the validated autotune sweep shape: the candidates in
// listed order, the forward trials per candidate, and the fabric
// paths each trial measures.
type SweepPlan struct {
	Candidates []int
	Trials     int
	Paths      []string
}

// SweepStep is one ordered measurement of a sweep: a forward trial on
// one path, or the bidirectional check that follows the forwards.
type SweepStep struct {
	MTU   int
	Trial int
	Path  string
	Bidir bool
}

// PlanSweep validates sweep inputs and copies them into a plan, so
// the sweep cannot start with no candidates, no trials, or no paths.
//
// Args: candidates are the MTU values in sweep order; trials is the
// forward trial count per candidate; paths are the fabric endpoints
// each trial measures.
//
// Returns: the validated plan, or an error naming the bad input.
func PlanSweep(candidates []int, trials int, paths []string) (SweepPlan, error) {
	if len(candidates) == 0 {
		return SweepPlan{}, fmt.Errorf("bench: plan sweep: empty MTU candidates")
	}
	if trials < 1 {
		return SweepPlan{}, fmt.Errorf("bench: plan sweep: SPARK_MTU_TRIALS must be a positive integer")
	}
	if len(paths) == 0 {
		return SweepPlan{}, fmt.Errorf("bench: plan sweep: no fabric paths to measure")
	}
	for _, mtu := range candidates {
		if mtu < 1 || mtu > 65535 {
			return SweepPlan{}, fmt.Errorf("bench: plan sweep: invalid MTU %d", mtu)
		}
	}
	for _, path := range paths {
		if path == "" {
			return SweepPlan{}, fmt.Errorf("bench: plan sweep: empty fabric path")
		}
	}
	return SweepPlan{Candidates: append([]int(nil), candidates...), Trials: trials, Paths: append([]string(nil), paths...)}, nil
}

// Steps expands the plan into the original shell tool's measurement
// order: for each candidate, every forward trial over every path, then
// one bidirectional check per path.
//
// Returns: the ordered steps; a forward step carries its 1-based
// trial number and a bidirectional step has Trial 0.
func (p SweepPlan) Steps() []SweepStep {
	var steps []SweepStep
	for _, mtu := range p.Candidates {
		for trial := 1; trial <= p.Trials; trial++ {
			for _, path := range p.Paths {
				steps = append(steps, SweepStep{MTU: mtu, Trial: trial, Path: path})
			}
		}
		for _, path := range p.Paths {
			steps = append(steps, SweepStep{MTU: mtu, Path: path, Bidir: true})
		}
	}
	return steps
}

// ForwardMeans carries the autotune forward aggregation: the mean
// aggregate over trials (the ranking score) and each path's forward
// mean (the bidirectional baselines).
type ForwardMeans struct {
	AggregateMean float64
	PerPathMean   map[string]float64
	TrialTotals   []float64
	Runs          int
}

// AggregateForward averages the forward trials exactly as the autotune
// flow does: per-path totals over trials for the baselines, and the
// trial-total mean over paths for the candidate score.
//
// Args: trials holds one row of per-path scores per forward trial,
// each row in paths order; paths names the columns.
//
// Returns: the means, or an error for empty input, ragged rows, or a
// non-positive or non-finite score.
func AggregateForward(trials [][]float64, paths []string) (ForwardMeans, error) {
	if len(paths) == 0 {
		return ForwardMeans{}, fmt.Errorf("bench: aggregate: no fabric paths to measure")
	}
	if len(trials) == 0 {
		return ForwardMeans{}, fmt.Errorf("bench: aggregate: no forward trials")
	}
	perPathTotals := make(map[string]float64, len(paths))
	trialTotals := make([]float64, len(trials))
	for t, row := range trials {
		if len(row) != len(paths) {
			return ForwardMeans{}, fmt.Errorf("bench: aggregate: trial %d has %d scores for %d paths", t+1, len(row), len(paths))
		}
		for i, value := range row {
			if !finitePositiveFloat(value) {
				return ForwardMeans{}, fmt.Errorf("bench: aggregate: trial %d score for %q is not positive and finite", t+1, paths[i])
			}
			perPathTotals[paths[i]] += value
			trialTotals[t] += value
		}
	}
	runs := len(trials)
	var total float64
	for _, value := range trialTotals {
		total += value
	}
	perPathMean := make(map[string]float64, len(paths))
	for _, path := range paths {
		perPathMean[path] = perPathTotals[path] / float64(runs)
	}
	return ForwardMeans{
		AggregateMean: total / float64(runs),
		PerPathMean:   perPathMean,
		TrialTotals:   trialTotals,
		Runs:          runs,
	}, nil
}

// Lane is one measured rail of a full-benchmark trial: its wall-clock
// span and the bytes it moved.
type Lane struct {
	Start    float64
	Stop     float64
	Bytes    int64
	RateGbit float64
}

// ValidateLane checks one rail: a positive byte count and rate and a
// span consistent with the requested duration, so a short, stale, or
// skewed rail can never feed the combined rate.
//
// Args: lane is the measured rail; duration is the requested trial
// length in seconds.
//
// Returns: an error describing the invalid rail.
func ValidateLane(lane Lane, duration int) error {
	if duration <= 0 {
		return fmt.Errorf("bench: validate lane: duration must be positive")
	}
	if lane.Bytes <= 0 {
		return fmt.Errorf("bench: validate lane: bytes must be positive")
	}
	if !finitePositiveFloat(lane.RateGbit) {
		return fmt.Errorf("bench: validate lane: rate must be positive and finite")
	}
	if math.IsNaN(lane.Start) || math.IsInf(lane.Start, 0) || math.IsNaN(lane.Stop) || math.IsInf(lane.Stop, 0) {
		return fmt.Errorf("bench: validate lane: timestamps must be finite")
	}
	span := lane.Stop - lane.Start
	if math.IsNaN(span) || math.IsInf(span, 0) || span < float64(duration)-0.5 || span > float64(duration)+2 {
		return fmt.Errorf("bench: validate lane: span is inconsistent with the requested duration")
	}
	return nil
}

// CombinedRate combines the successful rails of one full-benchmark
// trial into a single Gbit/s figure: every rail must overlap for the
// requested duration or the trial did not run as requested.
//
// Args: lanes holds one entry per measured rail; duration is the
// requested trial length in seconds.
//
// Returns: the combined rate, or an error for empty input, an invalid
// rail, or non-overlapping windows.
func CombinedRate(lanes []Lane, duration int) (float64, error) {
	if len(lanes) == 0 {
		return 0, fmt.Errorf("bench: combined: no rails measured")
	}
	if duration <= 0 {
		return 0, fmt.Errorf("bench: combined: duration must be positive")
	}
	minStart, maxStop := lanes[0].Start, lanes[0].Stop
	maxStart, minStop := lanes[0].Start, lanes[0].Stop
	var totalBytes int64
	for _, lane := range lanes {
		if err := ValidateLane(lane, duration); err != nil {
			return 0, err
		}
		if lane.Start < minStart {
			minStart = lane.Start
		}
		if lane.Stop > maxStop {
			maxStop = lane.Stop
		}
		if lane.Start > maxStart {
			maxStart = lane.Start
		}
		if lane.Stop < minStop {
			minStop = lane.Stop
		}
		totalBytes += lane.Bytes
		if totalBytes < 0 {
			return 0, fmt.Errorf("bench: combined: byte total overflow")
		}
	}
	overlap := minStop - maxStart
	if overlap < float64(duration)-0.5 {
		return 0, fmt.Errorf("bench: combined: transfer windows did not overlap for the requested duration")
	}
	elapsed := maxStop - minStart
	if elapsed <= 0 || math.IsNaN(elapsed) || math.IsInf(elapsed, 0) {
		return 0, fmt.Errorf("bench: combined: invalid elapsed time")
	}
	combined := float64(totalBytes) * 8 / elapsed / 1e9
	if math.IsNaN(combined) || math.IsInf(combined, 0) || combined <= 0 {
		return 0, fmt.Errorf("bench: combined: combined rate is not positive and finite")
	}
	return combined, nil
}

// CandidateResult is one MTU candidate's measured outcome: its forward
// ranking score and the per-path forward baselines and bidirectional
// weakest-direction scores the disqualification check needs.
type CandidateResult struct {
	MTU                int
	ForwardMean        float64
	PerPathForwardMean map[string]float64
	BidirScores        map[string]float64
}

// CandidateVerdict is one candidate's ranking outcome, including the
// recorded score text for the state ledger.
type CandidateVerdict struct {
	MTU          int
	ForwardMean  float64
	Disqualified bool
}

// Text renders the verdict as the recorded score entry: the score with
// its G suffix, or the disqualified marker.
func (v CandidateVerdict) Text() string {
	if v.Disqualified {
		return strconv.Itoa(v.MTU) + "=disqualified"
	}
	return strconv.Itoa(v.MTU) + "=" + FormatScore(v.ForwardMean) + "G"
}

// Winner is the selected MTU and every candidate's verdict in sweep
// order, the recorded scores string included.
type Winner struct {
	MTU      int
	Score    float64
	Verdicts []CandidateVerdict
}

// IsDisqualified applies the bidirectional sanity check to one
// candidate: a path whose weakest direction falls below 60% of its
// forward mean marks the whole candidate rejected.
//
// Args: perPathForwardMean holds each path's forward mean; bidirScores
// holds each path's bidirectional weakest-direction score.
//
// Returns: whether the candidate is disqualified, or an error for
// mismatched paths or invalid scores.
func IsDisqualified(perPathForwardMean map[string]float64, bidirScores map[string]float64) (bool, error) {
	if len(perPathForwardMean) == 0 {
		return false, fmt.Errorf("bench: autotune: no paths to check")
	}
	if len(bidirScores) != len(perPathForwardMean) {
		return false, fmt.Errorf("bench: autotune: bidirectional scores do not cover every path")
	}
	for path, forward := range perPathForwardMean {
		bidir, ok := bidirScores[path]
		if !ok {
			return false, fmt.Errorf("bench: autotune: missing bidirectional score for %q", path)
		}
		if !finitePositiveFloat(forward) {
			return false, fmt.Errorf("bench: autotune: forward mean for %q is not positive and finite", path)
		}
		if !finitePositiveFloat(bidir) {
			return false, fmt.Errorf("bench: autotune: bidirectional score for %q is not positive and finite", path)
		}
		if bidir < forward*BidirThreshold {
			return true, nil
		}
	}
	return false, nil
}

// SelectWinner ranks the candidates by forward mean with the original
// shell tool's margin: a candidate must beat the current best by more
// than the margin to replace it, and disqualified candidates never
// win.
//
// Args: results holds every candidate in sweep order.
//
// Returns: the winner and all verdicts, or an error when there is
// nothing to select or every candidate was disqualified.
func SelectWinner(results []CandidateResult) (Winner, error) {
	if len(results) == 0 {
		return Winner{}, fmt.Errorf("bench: autotune: no MTU candidates to select")
	}
	verdicts := make([]CandidateVerdict, 0, len(results))
	bestScore := 0.0
	bestMTU := 0
	for _, result := range results {
		if result.MTU < 1 || result.MTU > 65535 {
			return Winner{}, fmt.Errorf("bench: autotune: invalid MTU %d", result.MTU)
		}
		if !finitePositiveFloat(result.ForwardMean) {
			return Winner{}, fmt.Errorf("bench: autotune: forward mean for MTU %d is not positive and finite", result.MTU)
		}
		disqualified, err := IsDisqualified(result.PerPathForwardMean, result.BidirScores)
		if err != nil {
			return Winner{}, err
		}
		verdicts = append(verdicts, CandidateVerdict{MTU: result.MTU, ForwardMean: result.ForwardMean, Disqualified: disqualified})
		if disqualified {
			continue
		}
		if result.ForwardMean > bestScore+WinnerMargin {
			bestScore = result.ForwardMean
			bestMTU = result.MTU
		}
	}
	if bestMTU == 0 {
		return Winner{Verdicts: verdicts}, fmt.Errorf("bench: autotune: every MTU candidate failed the bidirectional sanity check; check the cable/switch before proceeding")
	}
	return Winner{MTU: bestMTU, Score: bestScore, Verdicts: verdicts}, nil
}

// FormatScores renders every verdict as the recorded scores string the
// original shell tool stores in the state ledger.
//
// Args: verdicts holds one entry per candidate in sweep order.
//
// Returns: the joined entries, each followed by a space.
func FormatScores(verdicts []CandidateVerdict) string {
	var builder strings.Builder
	for _, verdict := range verdicts {
		builder.WriteString(verdict.Text())
		builder.WriteByte(' ')
	}
	return builder.String()
}
