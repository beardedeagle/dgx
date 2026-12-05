package commands

import (
	"fmt"
	"math/big"
	"sort"
	"strings"

	"github.com/beardedeagle/dgx/internal/nccl"
)

// ScoreCapture mirrors nccl_score by delegating to nccl.ParseScore.
//
// Args: text is the nccl-tests output; startSize and endSize are the
// requested sweep bounds.
//
// Returns: the validated Score, or the score package's
// invalid-measurement error.
func ScoreCapture(text string, startSize, endSize int64) (nccl.Score, error) {
	return nccl.ParseScore(text, startSize, endSize)
}

// MedianBandwidth mirrors nccl_compare_scores' median: the median of the
// space-separated decimal bandwidths, rendered as a decimal string.
//
// Args: samples are the space-separated bandwidths.
//
// Returns: the median string, or an error naming the invalid sample.
func MedianBandwidth(samples string) (string, error) {
	values, err := parseDecimalSamples(samples)
	if err != nil {
		return "", err
	}
	return medianRat(values), nil
}

// decimalSample is one parsed decimal bandwidth with its exact value and
// source scale (digits after the point) so the median keeps Decimal formatting.
type decimalSample struct {
	rat   *big.Rat
	text  string
	scale int
}

// CompareScores mirrors nccl_compare_scores: the active median, the
// candidate median (the active median when no candidate samples are
// given), the promotion verdict at gain percent, and the signed delta.
//
// Args: activeSamples and candidateSamples are space-separated
// bandwidths; gain is the threshold in percent.
//
// Returns: median, winner, promoted, delta, or an error.
func CompareScores(activeSamples, candidateSamples string, gain int) (median, winner string, promoted bool, delta string, err error) {
	active, err := parseDecimalSamples(activeSamples)
	if err != nil {
		return "", "", false, "", err
	}
	base := medianRat(active)
	var other string
	if strings.TrimSpace(candidateSamples) == "" {
		other = base
	} else {
		cand, err := parseDecimalSamples(candidateSamples)
		if err != nil {
			return "", "", false, "", err
		}
		other = medianRat(cand)
	}
	baseRat, _ := new(big.Rat).SetString(base)
	otherRat, _ := new(big.Rat).SetString(other)
	left := new(big.Rat).Mul(otherRat, big.NewRat(100, 1))
	right := new(big.Rat).Mul(baseRat, big.NewRat(int64(100+gain), 1))
	promoted = left.Cmp(right) > 0
	ratio := new(big.Rat).Quo(otherRat, baseRat)
	ratio.Sub(ratio, big.NewRat(1, 1))
	ratio.Mul(ratio, big.NewRat(100, 1))
	return base, other, promoted, formatDeltaPercent(ratio), nil
}

// parseDecimalSamples parses space-separated positive decimals exactly.
func parseDecimalSamples(samples string) ([]decimalSample, error) {
	fields := strings.Fields(samples)
	if len(fields) == 0 {
		return nil, fmt.Errorf("nccl: score: no samples")
	}
	values := make([]decimalSample, 0, len(fields))
	for _, f := range fields {
		r, ok := new(big.Rat).SetString(f)
		if !ok {
			return nil, fmt.Errorf("nccl: score: invalid sample %q", f)
		}
		if r.Sign() <= 0 {
			return nil, fmt.Errorf("nccl: score: non-positive sample %q", f)
		}
		scale := 0
		if idx := strings.IndexByte(f, '.'); idx >= 0 {
			scale = len(f) - idx - 1
		}
		values = append(values, decimalSample{rat: r, text: f, scale: scale})
	}
	return values, nil
}

// medianRat renders the median like Python statistics.median over Decimal.
func medianRat(values []decimalSample) string {
	sorted := append([]decimalSample(nil), values...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].rat.Cmp(sorted[j].rat) < 0 })
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		return normalizeDecimalText(sorted[mid].text)
	}
	a, b := sorted[mid-1], sorted[mid]
	sum := new(big.Rat).Add(a.rat, b.rat)
	avg := new(big.Rat).Quo(sum, big.NewRat(2, 1))
	maxScale := a.scale
	if b.scale > maxScale {
		maxScale = b.scale
	}
	if need := minimalDecimalScale(avg); need > maxScale {
		maxScale = need
	}
	return renderDecimalWithScale(avg, maxScale)
}

// normalizeDecimalText normalizes a Decimal spelling like Python str(Decimal).
func normalizeDecimalText(s string) string {
	neg := strings.HasPrefix(s, "-")
	body := strings.TrimPrefix(s, "-")
	body = strings.TrimPrefix(body, "+")
	intPart, fracPart, hasDot := strings.Cut(body, ".")
	intPart = strings.TrimLeft(intPart, "0")
	if intPart == "" {
		intPart = "0"
	}
	var out string
	if hasDot {
		out = intPart + "." + fracPart
	} else {
		out = intPart
	}
	if neg {
		return "-" + out
	}
	return out
}

// minimalDecimalScale returns the smallest p with rat*10^p integral.
func minimalDecimalScale(rat *big.Rat) int {
	if rat.Sign() == 0 {
		return 0
	}
	den := new(big.Int).Set(rat.Denom())
	for p := 0; p < 30; p++ {
		pow := new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(p)), nil)
		_, rem := new(big.Int).DivMod(pow, den, new(big.Int))
		if rem.Sign() == 0 {
			return p
		}
	}
	return 30
}

// renderDecimalWithScale renders rat with exactly scale digits.
func renderDecimalWithScale(rat *big.Rat, scale int) string {
	scaled := new(big.Rat).Mul(rat, new(big.Rat).SetInt(new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(scale)), nil)))
	if scaled.Denom().Cmp(big.NewInt(1)) != 0 {
		return rat.FloatString(scale)
	}
	num := new(big.Int).Set(scaled.Num())
	neg := num.Sign() < 0
	num.Abs(num)
	s := num.String()
	if scale == 0 {
		if neg {
			return "-" + s
		}
		return s
	}
	for len(s) <= scale {
		s = "0" + s
	}
	intPart := s[:len(s)-scale]
	fracPart := s[len(s)-scale:]
	intPart = strings.TrimLeft(intPart, "0")
	if intPart == "" {
		intPart = "0"
	}
	out := intPart + "." + fracPart
	if neg {
		return "-" + out
	}
	return out
}

// formatDeltaPercent renders a percent Rat with sign and 2 decimals, half-even.
func formatDeltaPercent(rat *big.Rat) string {
	scaled := new(big.Rat).Mul(rat, big.NewRat(100, 1))
	neg := scaled.Sign() < 0
	absScaled := new(big.Rat).Abs(new(big.Rat).Set(scaled))
	num, den := absScaled.Num(), absScaled.Denom()
	quot, rem := new(big.Int).QuoRem(num, den, new(big.Int))
	twoRem := new(big.Int).Mul(rem, big.NewInt(2))
	cmp := twoRem.Cmp(den)
	if cmp > 0 || (cmp == 0 && quot.Bit(0) == 1) {
		quot.Add(quot, big.NewInt(1))
	}
	if neg {
		quot.Neg(quot)
	}
	sign := "+"
	if neg {
		sign = "-"
	}
	absQ := new(big.Int).Set(quot)
	if neg {
		absQ.Abs(absQ)
	}
	intPart := new(big.Int).Quo(absQ, big.NewInt(100))
	fracPart := new(big.Int).Rem(absQ, big.NewInt(100))
	return fmt.Sprintf("%s%s.%02d%%", sign, intPart.String(), fracPart.Int64())
}
