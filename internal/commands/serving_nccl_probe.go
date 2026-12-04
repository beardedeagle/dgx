package commands

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

//go:embed serving_nccl_probe.py
var servingNCCLProbePayload []byte

const servingNCCLMarker = "SPARK_NCCL\t"
const maxServingNCCLEvidence = 32 << 10

type servingNCCLEvidence struct {
	Mode    string
	Version int
	SHA256  string
	Path    string
}

var servingNCCLFilename = regexp.MustCompile(`^libnccl\.so(?:\.[0-9]+)*$`)

func parseServingNCCLEvidence(out string) (servingNCCLEvidence, error) {
	line := strings.TrimSuffix(out, "\n")
	payload, framed := strings.CutPrefix(line, servingNCCLMarker)
	if !framed || len(out) > maxServingNCCLEvidence || !utf8.ValidString(out) ||
		strings.ContainsAny(payload, "\r\n") {
		return servingNCCLEvidence{}, fmt.Errorf("expected one NCCL probe evidence record")
	}

	var evidence servingNCCLEvidence
	var torch, backend string
	var routing *bool
	fields := map[string]any{
		"mode":         &evidence.Mode,
		"torch_path":   &torch,
		"backend_path": &backend,
		"version":      &evidence.Version,
		"sha256":       &evidence.SHA256,
		"routing":      &routing,
	}
	decoder := json.NewDecoder(strings.NewReader(payload))
	start, err := decoder.Token()
	if err != nil || start != json.Delim('{') {
		return servingNCCLEvidence{}, fmt.Errorf("invalid NCCL evidence object")
	}
	for decoder.More() {
		key, err := decoder.Token()
		name, isString := key.(string)
		dst, known := fields[name]
		if err != nil || !isString || !known {
			return servingNCCLEvidence{}, fmt.Errorf("unknown or duplicate NCCL evidence field")
		}
		if err := decoder.Decode(dst); err != nil {
			return servingNCCLEvidence{}, fmt.Errorf("invalid NCCL evidence field %s: %w", name, err)
		}
		delete(fields, name)
	}
	end, err := decoder.Token()
	if err != nil || end != json.Delim('}') {
		return servingNCCLEvidence{}, fmt.Errorf("invalid NCCL evidence object")
	}
	if _, err := decoder.Token(); err != io.EOF {
		return servingNCCLEvidence{}, fmt.Errorf("unexpected data after NCCL evidence")
	}
	if evidence.Mode == "custom" && len(fields) == 5 {
		return evidence, nil
	}
	if len(fields) != 0 || routing == nil || evidence.Version <= 0 ||
		len(evidence.SHA256) != 64 || strings.Trim(evidence.SHA256, "0123456789abcdef") != "" ||
		(evidence.Mode != "ready" && evidence.Mode != "older") || (evidence.Mode == "ready") != *routing {
		return servingNCCLEvidence{}, fmt.Errorf("invalid version, fingerprint or routing evidence for NCCL runtime")
	}
	if torch != backend || len(torch) > 4096 || !filepath.IsAbs(torch) || filepath.Clean(torch) != torch ||
		strings.ContainsAny(torch, ",\r\n\t\x00\"\uFFFD") || !servingNCCLFilename.MatchString(filepath.Base(torch)) {
		return servingNCCLEvidence{}, fmt.Errorf("invalid or mismatched NCCL runtime paths")
	}
	evidence.Path = torch
	return evidence, nil
}
