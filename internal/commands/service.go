// Service-state capture helper shared by tune-gpu, tune-oom and tune-cpu (and
// any later command that needs it). It mirrors the oracle's snapshot_service:
// one unit's is-enabled/is-active verdicts are recorded and their restore
// inverse is journaled before the caller mutates anything.
//
// An empty output on a failed query is an error, mirroring the oracle's
// `...=$(...) || [[ -n "$out" ]] || return` guard (the function returns
// without journaling). A non-zero exit *with* output is kept: is-enabled
// prints "not-found" and exits 1 for a missing unit, and is-active prints
// "inactive", so NOT-found units capture and journal like any other unit and
// replay the oracle's not-found restore handling on rollback (stopping a unit
// whose file the run installed). Verdicts are allowlisted by
// tune.ServiceInverse, so no untrusted byte reaches the journal.
//
// This file implements capture-plus-journal only. restore_service itself (the
// rollback inverse the journal replays) is not ported here.
package commands

import (
	"fmt"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// captureService records one unit's enablement and activity verdicts
// (unprivileged systemctl) and journals the restore inverse via tr.Journal.
//
// Returns the observed verdicts, or an error naming the failure (query
// failure, empty output, invalid verdict, or journal failure); nothing is
// journaled when capture fails.
func captureService(r runner, tr *tx.Tx, unit string) (enabled, active string, err error) {
	enabled, err = captureServiceVerdict(r, unit, "is-enabled")
	if err != nil {
		return "", "", err
	}
	active, err = captureServiceVerdict(r, unit, "is-active")
	if err != nil {
		return "", "", err
	}
	inverse, err := tune.ServiceInverse(unit, enabled, active)
	if err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: %w", unit, err)
	}
	if err := tr.Journal(inverse); err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: journal: %w", unit, err)
	}
	return enabled, active, nil
}

// captureServiceVerdict runs one unprivileged systemctl verdict query and
// returns its single-token output (command-substitution trimming). A failed
// query that still produced output is kept (not-found); one with no output
// is an error, mirroring the oracle's `|| [[ -n ... ]] || return` guard.
func captureServiceVerdict(r runner, unit, sub string) (string, error) {
	stdout, _, code, err := r.localRun("systemctl", []string{sub, unit}, nil, nil)
	if err != nil {
		return "", fmt.Errorf("commands: capture service %s: %s: %w", unit, sub, err)
	}
	verdict := strings.TrimSpace(stdout)
	if code != 0 && verdict == "" {
		return "", fmt.Errorf("commands: capture service %s: %s: no output", unit, sub)
	}
	return verdict, nil
}
