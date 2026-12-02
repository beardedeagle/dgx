package bench

import (
	"encoding/json"
	"errors"
	"math"
	"testing"
)

// iperfDoc builds a capture shaped like the benchmark's own fixture:
// eight receiver streams per direction whose bytes and rates sum to
// the aggregate, with the aggregate interval covering the trial.
func iperfDoc(duration int, bidir bool, skew float64) map[string]any {
	interval := float64(duration) + skew
	end := map[string]any{"streams": []any{}}
	suffixes := []string{""}
	if bidir {
		suffixes = append(suffixes, "_bidir_reverse")
	}
	for _, suffix := range suffixes {
		row := map[string]any{
			"start":           0,
			"end":             interval,
			"seconds":         float64(duration),
			"bytes":           1_000_000_000,
			"bits_per_second": 8_000_000_000 / interval,
		}
		streams := end["streams"].([]any)
		for range NumStreams {
			streams = append(streams, map[string]any{"receiver": copyRow(row)})
		}
		end["streams"] = streams
		end["sum_received"+suffix] = map[string]any{
			"start":           0,
			"end":             interval,
			"seconds":         interval,
			"bytes":           8_000_000_000,
			"bits_per_second": 64_000_000_000 / interval,
		}
		end["sum_sent"+suffix] = map[string]any{
			"start":           0,
			"end":             float64(duration),
			"seconds":         float64(duration),
			"bytes":           8_000_100_000,
			"bits_per_second": 64_000_800_000 / float64(duration),
		}
	}
	return map[string]any{
		"start": map[string]any{"test_start": map[string]any{
			"protocol": "TCP", "num_streams": 8, "duration": duration, "omit": 0,
		}},
		"end": end,
	}
}

func copyRow(row map[string]any) map[string]any {
	out := make(map[string]any, len(row))
	for key, value := range row {
		out[key] = value
	}
	return out
}

func marshalDoc(t *testing.T, doc map[string]any) []byte {
	t.Helper()
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal fixture: %v", err)
	}
	return data
}

func endOf(t *testing.T, doc map[string]any) map[string]any {
	t.Helper()
	end, ok := doc["end"].(map[string]any)
	if !ok {
		t.Fatal("fixture end is not an object")
	}
	return end
}

func testStartOf(t *testing.T, doc map[string]any) map[string]any {
	t.Helper()
	start, ok := doc["start"].(map[string]any)
	if !ok {
		t.Fatal("fixture start is not an object")
	}
	test, ok := start["test_start"].(map[string]any)
	if !ok {
		t.Fatal("fixture test_start is not an object")
	}
	return test
}

func receiverOf(t *testing.T, doc map[string]any, index int) map[string]any {
	t.Helper()
	streams, ok := endOf(t, doc)["streams"].([]any)
	if !ok {
		t.Fatal("fixture streams is not a list")
	}
	stream, ok := streams[index].(map[string]any)
	if !ok {
		t.Fatal("fixture stream is not an object")
	}
	receiver, ok := stream["receiver"].(map[string]any)
	if !ok {
		t.Fatal("fixture receiver is not an object")
	}
	return receiver
}

func TestParseScoreValid(t *testing.T) {
	for _, bidir := range []bool{false, true} {
		for _, skew := range []float64{0, 0.0001, -0.0001} {
			data := marshalDoc(t, iperfDoc(8, bidir, skew))
			score, err := ParseScore(data, 8, bidir)
			if err != nil {
				t.Fatalf("ParseScore(bidir=%v skew=%v): %v", bidir, skew, err)
			}
			want := 64 / (8 + skew)
			if math.Abs(score.ScoreGbit-want) > 1e-9 {
				t.Errorf("ParseScore = %v, want %v", score.ScoreGbit, want)
			}
			if score.Bytes != 8_000_000_000 {
				t.Errorf("ParseScore bytes = %d, want 8000000000", score.Bytes)
			}
			if score.String() != FormatScore(want) {
				t.Errorf("Score.String() = %q, want %q", score.String(), FormatScore(want))
			}
		}
	}
}

func TestParseScoreBidirWeakestDirection(t *testing.T) {
	doc := iperfDoc(8, true, 0)
	reverse, ok := endOf(t, doc)["sum_received_bidir_reverse"].(map[string]any)
	if !ok {
		t.Fatal("fixture reverse aggregate is not an object")
	}
	// Halve the reverse direction consistently: the score must follow it.
	reverse["bytes"] = 4_000_000_000
	reverse["bits_per_second"] = 32_000_000_000 / 8.0
	streams := endOf(t, doc)["streams"].([]any)
	for i := 8; i < 16; i++ {
		receiverOf(t, doc, i)["bytes"] = 500_000_000
		receiverOf(t, doc, i)["bits_per_second"] = 4_000_000_000 / 8.0
	}
	_ = streams
	score, err := ParseScore(marshalDoc(t, doc), 8, true)
	if err != nil {
		t.Fatalf("ParseScore: %v", err)
	}
	if math.Abs(score.ScoreGbit-4) > 1e-9 {
		t.Errorf("ParseScore = %v, want weakest direction 4", score.ScoreGbit)
	}
}

func TestParseScoreRejectsCorruption(t *testing.T) {
	mutate := func(fn func(t *testing.T, doc map[string]any)) []byte {
		doc := iperfDoc(8, true, 0)
		fn(t, doc)
		return marshalDoc(t, doc)
	}
	cases := map[string][]byte{
		"receiver end zero":         mutate(func(t *testing.T, doc map[string]any) { receiverOf(t, doc, 0)["end"] = 0 }),
		"receiver start nonzero":    mutate(func(t *testing.T, doc map[string]any) { receiverOf(t, doc, 8)["start"] = 0.1 }),
		"receiver short seconds":    mutate(func(t *testing.T, doc map[string]any) { receiverOf(t, doc, 0)["seconds"] = 1 }),
		"receiver wrong rate":       mutate(func(t *testing.T, doc map[string]any) { receiverOf(t, doc, 0)["bits_per_second"] = 1 }),
		"receiver fractional bytes": mutate(func(t *testing.T, doc map[string]any) { receiverOf(t, doc, 0)["bytes"] = 1.5 }),
		"aggregate bytes mismatch": mutate(func(t *testing.T, doc map[string]any) {
			aggregate := endOf(t, doc)["sum_received"].(map[string]any)
			aggregate["bytes"] = 9_000_000_000
			aggregate["bits_per_second"] = 72_000_000_000 / 8.0
		}),
		"stream count short": mutate(func(t *testing.T, doc map[string]any) {
			end := endOf(t, doc)
			end["streams"] = end["streams"].([]any)[:15]
		}),
		"wrong num_streams":      mutate(func(t *testing.T, doc map[string]any) { testStartOf(t, doc)["num_streams"] = 7 }),
		"wrong protocol":         mutate(func(t *testing.T, doc map[string]any) { testStartOf(t, doc)["protocol"] = "UDP" }),
		"wrong duration":         mutate(func(t *testing.T, doc map[string]any) { testStartOf(t, doc)["duration"] = 1 }),
		"nonzero omit":           mutate(func(t *testing.T, doc map[string]any) { testStartOf(t, doc)["omit"] = 1 }),
		"missing receiver field": mutate(func(t *testing.T, doc map[string]any) { delete(receiverOf(t, doc, 0), "end") }),
		"missing aggregate":      mutate(func(t *testing.T, doc map[string]any) { delete(endOf(t, doc), "sum_received") }),
		"missing test_start":     mutate(func(t *testing.T, doc map[string]any) { delete(doc["start"].(map[string]any), "test_start") }),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseScore(data, 8, true); !errors.Is(err, ErrInvalidMeasurement) {
				t.Errorf("ParseScore error = %v, want ErrInvalidMeasurement", err)
			}
		})
	}
}

func TestParseScoreRejectsMalformed(t *testing.T) {
	valid := marshalDoc(t, iperfDoc(8, false, 0))
	cases := map[string][]byte{
		"empty":           {},
		"truncated":       []byte("{"),
		"error payload":   []byte(`{"error":"client failed"}`),
		"duplicate error": []byte(`{"error":"a","error":"b"}`),
		"top-level list":  []byte(`[]`),
		"trailing data":   append(append([]byte{}, valid...), []byte(" extra")...),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseScore(data, 8, false); !errors.Is(err, ErrInvalidMeasurement) {
				t.Errorf("ParseScore error = %v, want ErrInvalidMeasurement", err)
			}
		})
	}
	if _, err := ParseScore(valid, 0, false); err == nil || errors.Is(err, ErrInvalidMeasurement) {
		t.Errorf("ParseScore duration 0 error = %v, want caller error", err)
	}
}

func TestParseFull(t *testing.T) {
	doc := iperfDoc(10, false, 0)
	start := doc["start"].(map[string]any)
	start["connected"] = make([]any, 0, NumStreams)
	for range NumStreams {
		start["connected"] = append(start["connected"].([]any), map[string]any{
			"local_host": "10.0.0.1", "remote_host": "10.0.0.2",
		})
	}
	testStartOf(t, doc)["reverse"] = 0
	data := marshalDoc(t, doc)
	score, err := ParseFull(data, 10, "10.0.0.1", "10.0.0.2")
	if err != nil {
		t.Fatalf("ParseFull: %v", err)
	}
	if score.Bytes != 8_000_000_000 {
		t.Errorf("ParseFull bytes = %d, want 8000000000", score.Bytes)
	}
	if _, err := ParseFull(data, 10, "10.0.0.9", "10.0.0.2"); !errors.Is(err, ErrInvalidMeasurement) {
		t.Errorf("ParseFull wrong host error = %v, want ErrInvalidMeasurement", err)
	}
	doc2 := iperfDoc(10, false, 0)
	marshalDoc(t, doc2)
	testStartOf(t, doc2)["reverse"] = 1
	if _, err := ParseFull(marshalDoc(t, doc2), 10, "10.0.0.1", "10.0.0.2"); !errors.Is(err, ErrInvalidMeasurement) {
		t.Errorf("ParseFull reverse error = %v, want ErrInvalidMeasurement", err)
	}
}

func TestParseReport(t *testing.T) {
	data := marshalDoc(t, iperfDoc(10, false, 0))
	report, err := ParseReport(data, 10)
	if err != nil {
		t.Fatalf("ParseReport: %v", err)
	}
	lines := report.Lines()
	if len(lines) != 2 || lines[0] == "" || lines[1] == "" {
		t.Errorf("Report.Lines() = %v, want 2 [SUM] lines", lines)
	}
	if report.Sender.Bytes != 8_000_100_000 || report.Receiver.Bytes != 8_000_000_000 {
		t.Errorf("Report = %+v, want sender/receiver byte totals", report)
	}
	doc := iperfDoc(10, false, 0)
	sent := endOf(t, doc)["sum_sent"].(map[string]any)
	sent["seconds"] = 1
	if _, err := ParseReport(marshalDoc(t, doc), 10); !errors.Is(err, ErrInvalidMeasurement) {
		t.Errorf("ParseReport bad sender error = %v, want ErrInvalidMeasurement", err)
	}
	doc2 := iperfDoc(10, false, 0)
	delete(endOf(t, doc2), "sum_sent")
	if _, err := ParseReport(marshalDoc(t, doc2), 10); !errors.Is(err, ErrInvalidMeasurement) {
		t.Errorf("ParseReport missing sender error = %v, want ErrInvalidMeasurement", err)
	}
}

func TestParseCandidatesAndTrials(t *testing.T) {
	candidates, err := ParseCandidates("1500 9000")
	if err != nil || len(candidates) != 2 || candidates[0] != 1500 || candidates[1] != 9000 {
		t.Errorf("ParseCandidates = %v, %v, want [1500 9000]", candidates, err)
	}
	single, err := ParseCandidates("  9000\n")
	if err != nil || len(single) != 1 || single[0] != 9000 {
		t.Errorf("ParseCandidates single = %v, %v, want [9000]", single, err)
	}
	for _, raw := range []string{"", "  ", "0", "65536", "123456", "fast", "1500.5", "-1500"} {
		if _, err := ParseCandidates(raw); err == nil {
			t.Errorf("ParseCandidates(%q) = nil error, want rejection", raw)
		}
	}
	for _, raw := range []string{"1", "2", "10"} {
		if _, err := ParseTrials(raw); err != nil {
			t.Errorf("ParseTrials(%q): %v", raw, err)
		}
	}
	for _, raw := range []string{"", "0", "02", "-1", "x", "2.0", " 2"} {
		if _, err := ParseTrials(raw); err == nil {
			t.Errorf("ParseTrials(%q) = nil error, want rejection", raw)
		}
	}
}

func TestPlanSweepSteps(t *testing.T) {
	plan, err := PlanSweep([]int{9000}, 1, []string{"peer-a"})
	if err != nil {
		t.Fatalf("PlanSweep: %v", err)
	}
	steps := plan.Steps()
	want := []SweepStep{
		{MTU: 9000, Trial: 1, Path: "peer-a"},
		{MTU: 9000, Path: "peer-a", Bidir: true},
	}
	if len(steps) != len(want) {
		t.Fatalf("Steps() = %v, want %v", steps, want)
	}
	for i := range want {
		if steps[i] != want[i] {
			t.Errorf("step %d = %+v, want %+v", i, steps[i], want[i])
		}
	}
	plan, err = PlanSweep([]int{1500, 9000}, 2, []string{"p1", "p2"})
	if err != nil {
		t.Fatalf("PlanSweep: %v", err)
	}
	if got := len(plan.Steps()); got != 12 {
		t.Errorf("Steps() count = %d, want 12 (per candidate: 2 trials x 2 paths + 2 bidir)", got)
	}
	first := plan.Steps()[0]
	if first != (SweepStep{MTU: 1500, Trial: 1, Path: "p1"}) {
		t.Errorf("first step = %+v, want 1500 trial 1 p1", first)
	}
	last := plan.Steps()[11]
	if last != (SweepStep{MTU: 9000, Path: "p2", Bidir: true}) {
		t.Errorf("last step = %+v, want 9000 bidir p2", last)
	}
	for name, tc := range map[string]struct {
		candidates []int
		trials     int
		paths      []string
	}{
		"zero trials":       {[]int{1500}, 0, []string{"p1"}},
		"empty candidates":  {nil, 2, []string{"p1"}},
		"empty paths":       {[]int{1500}, 2, nil},
		"invalid MTU":       {[]int{65536}, 2, []string{"p1"}},
		"empty path string": {[]int{1500}, 2, []string{""}},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := PlanSweep(tc.candidates, tc.trials, tc.paths); err == nil {
				t.Error("PlanSweep = nil error, want rejection")
			}
		})
	}
}

func TestAggregateForward(t *testing.T) {
	means, err := AggregateForward([][]float64{{10, 20}, {12, 22}}, []string{"a", "b"})
	if err != nil {
		t.Fatalf("AggregateForward: %v", err)
	}
	if means.AggregateMean != 32 || means.PerPathMean["a"] != 11 || means.PerPathMean["b"] != 21 {
		t.Errorf("AggregateForward = %+v, want aggregate 32, a 11, b 21", means)
	}
	if len(means.TrialTotals) != 2 || means.TrialTotals[0] != 30 || means.TrialTotals[1] != 34 {
		t.Errorf("TrialTotals = %v, want [30 34]", means.TrialTotals)
	}
	if _, err := AggregateForward(nil, []string{"a"}); err == nil {
		t.Error("AggregateForward empty = nil error")
	}
	if _, err := AggregateForward([][]float64{{10}}, []string{"a", "b"}); err == nil {
		t.Error("AggregateForward ragged = nil error")
	}
	if _, err := AggregateForward([][]float64{{0}}, []string{"a"}); err == nil {
		t.Error("AggregateForward zero = nil error")
	}
	if _, err := AggregateForward([][]float64{{math.Inf(1)}}, []string{"a"}); err == nil {
		t.Error("AggregateForward inf = nil error")
	}
}

func TestIsDisqualifiedBoundaries(t *testing.T) {
	forward := map[string]float64{"a": 100}
	for _, tc := range []struct {
		bidir float64
		want  bool
	}{
		{60, false},
		{59.999, true},
		{100, false},
	} {
		got, err := IsDisqualified(forward, map[string]float64{"a": tc.bidir})
		if err != nil || got != tc.want {
			t.Errorf("IsDisqualified(bidir=%v) = %v, %v, want %v", tc.bidir, got, err, tc.want)
		}
	}
	if _, err := IsDisqualified(forward, map[string]float64{}); err == nil {
		t.Error("IsDisqualified missing path = nil error")
	}
	if _, err := IsDisqualified(forward, map[string]float64{"a": 0}); err == nil {
		t.Error("IsDisqualified zero = nil error")
	}
}

func TestSelectWinner(t *testing.T) {
	mk := func(mtu int, forward float64) CandidateResult {
		return CandidateResult{MTU: mtu, ForwardMean: forward,
			PerPathForwardMean: map[string]float64{"a": forward / 2},
			BidirScores:        map[string]float64{"a": forward / 2}}
	}
	// Margin: within 0.001 the earlier candidate keeps the win.
	winner, err := SelectWinner([]CandidateResult{mk(1500, 100), mk(9000, 100.0005)})
	if err != nil || winner.MTU != 1500 {
		t.Errorf("SelectWinner tie = %+v, %v, want 1500", winner, err)
	}
	// Beyond the margin the later candidate replaces it.
	winner, err = SelectWinner([]CandidateResult{mk(1500, 100), mk(9000, 100.002)})
	if err != nil || winner.MTU != 9000 || winner.Score != 100.002 {
		t.Errorf("SelectWinner margin = %+v, %v, want 9000 at 100.002", winner, err)
	}
	// A disqualified candidate never wins, even with the top score.
	disqualified := mk(9000, 200)
	disqualified.BidirScores = map[string]float64{"a": 50}
	winner, err = SelectWinner([]CandidateResult{mk(1500, 100), disqualified})
	if err != nil || winner.MTU != 1500 || len(winner.Verdicts) != 2 || !winner.Verdicts[1].Disqualified {
		t.Errorf("SelectWinner disqualified = %+v, %v, want 1500 with 9000 disqualified", winner, err)
	}
	if got := FormatScores(winner.Verdicts); got != "1500=100G 9000=disqualified " {
		t.Errorf("FormatScores = %q, want %q", got, "1500=100G 9000=disqualified ")
	}
	// Every candidate disqualified: no winner.
	only := mk(1500, 100)
	only.BidirScores = map[string]float64{"a": 10}
	if _, err := SelectWinner([]CandidateResult{only}); err == nil {
		t.Error("SelectWinner all disqualified = nil error")
	}
	// A positive score within the margin of zero never beats the
	// zero start, so it cannot win either.
	if _, err := SelectWinner([]CandidateResult{mk(1500, 0.0005)}); err == nil {
		t.Error("SelectWinner tiny score = nil error")
	}
	if _, err := SelectWinner(nil); err == nil {
		t.Error("SelectWinner empty = nil error")
	}
}

func TestCombinedRate(t *testing.T) {
	lanes := []Lane{
		{Start: 0, Stop: 10, Bytes: 12_500_000_000, RateGbit: 10},
		{Start: 0.5, Stop: 10.5, Bytes: 12_500_000_000, RateGbit: 10},
	}
	combined, err := CombinedRate(lanes, 10)
	if err != nil {
		t.Fatalf("CombinedRate: %v", err)
	}
	want := 25_000_000_000.0 * 8 / 10.5 / 1e9
	if math.Abs(combined-want) > 1e-9 {
		t.Errorf("CombinedRate = %v, want %v", combined, want)
	}
	skewed := []Lane{
		{Start: 0, Stop: 10, Bytes: 1_000, RateGbit: 1},
		{Start: 5, Stop: 15, Bytes: 1_000, RateGbit: 1},
	}
	if _, err := CombinedRate(skewed, 10); err == nil {
		t.Error("CombinedRate non-overlapping = nil error")
	}
	if err := ValidateLane(Lane{Start: 0, Stop: 5, Bytes: 1, RateGbit: 1}, 10); err == nil {
		t.Error("ValidateLane short span = nil error")
	}
	if _, err := CombinedRate(nil, 10); err == nil {
		t.Error("CombinedRate empty = nil error")
	}
}
