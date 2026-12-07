package commands

import (
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/tx"
)

func ringServingEvidencePath(home, service string) string {
	return filepath.Join(tx.LogDirFor(home), "nccl-ring-serving-"+service+".log")
}

func checkRingServingEvidence(r runner, h serveHost, env serveEnv, ret *retainedState, startupErr error, stderr io.Writer) bool {
	var capture strings.Builder
	var logs []ringLog
	var missing error
	for rank, host := range h.cycle.order {
		entry, target := host, transferTarget(h, host)
		if rank == 0 {
			entry, target = "local", ""
		}
		id := ret.fresh[entry]
		if !validServingDigest(id) {
			missing = errors.Join(missing, fmt.Errorf("no verified replacement container for %s", host))
			continue
		}
		hostname, _, code, err := servingDocker(r, env, target, entry, "inspect", "-f", "{{.Config.Hostname}}", id)
		hostname = strings.TrimSpace(hostname)
		if err != nil || code != 0 || hostname == "" || len(strings.Fields(hostname)) != 1 {
			missing = errors.Join(missing, fmt.Errorf("cannot identify the replacement NCCL hostname on %s", host))
			continue
		}
		out, serr, code, err := servingDocker(r, env, target, entry, "logs", id)
		if err != nil || code != 0 {
			missing = errors.Join(missing, fmt.Errorf("cannot collect NCCL logs from %s (exit %d)", host, code))
			continue
		}
		_, _ = fmt.Fprintf(&capture, "\nRank %d on %s, container %s\n", rank, host, id)
		for _, stream := range []string{out, serr} {
			var log strings.Builder
			for line := range strings.SplitSeq(stream, "\n") {
				if strings.Contains(line, " NCCL ") || strings.Contains(line, "ibv_modify_qp") ||
					strings.Contains(line, "SGLang ring preflight:") {
					_, _ = fmt.Fprintln(&log, line)
				}
			}
			text := log.String()
			logs = append(logs, ringLog{source: host, hostname: hostname, text: text})
			capture.WriteString(text)
		}
	}
	overrides, err := validateRingEvidence(h.cycle, h.ringPrefix, logs...)
	for _, override := range overrides {
		_, _ = fmt.Fprintln(stderr, override)
	}
	err = errors.Join(startupErr, missing, err)
	if err == nil {
		return true
	}
	path := ringServingEvidencePath(h.home, ret.service)
	if logErr := atomic.Publish(path, []byte(fmt.Sprintf("NCCL ring serving evidence failed (transaction %s): %v\n%s", ret.txID, err, &capture)), ""); logErr != nil {
		_, _ = fmt.Fprintf(stderr, "Save NCCL ring serving evidence: %v\n", logErr)
	} else {
		_, _ = fmt.Fprintf(stderr, "NCCL ring serving evidence: %s\n", path)
	}
	_, _ = fmt.Fprintf(stderr, "NCCL ring serving evidence failed: %v\n", err)
	return false
}
