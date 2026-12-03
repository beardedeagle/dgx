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

	"github.com/beardedeagle/dgx/internal/systemd"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// capturer is the systemd cut of captureService; tests override
// newCapturer with a fake client.
type capturer interface {
	Capture(unit string) (enabled string, active string, err error)
	Release() error
}

// systemdCapturer adapts systemd.Client to capturer.
type systemdCapturer struct{ client systemd.Client }

func (s systemdCapturer) Capture(unit string) (string, string, error) {
	return s.client.Capture(unit)
}

func (s systemdCapturer) Release() error { return s.client.Release() }

// newCapturer constructs the capturer for capture. Tests override it;
// production uses systemd.New (the system bus).
var newCapturer = func() (capturer, error) {
	client, err := systemd.New()
	if err != nil {
		return nil, err
	}
	return systemdCapturer{client: client}, nil
}

// captureService records one unit's enablement and activity verdicts
// (unprivileged DBus queries) and journals the restore inverse via
// tr.Journal.
//
// Returns the observed verdicts, or an error naming the failure (bus
// failure, empty output, invalid verdict, or journal failure); nothing
// is journaled when capture fails.
func captureService(tr *tx.Tx, unit string) (enabled, active string, err error) {
	client, err := newCapturer()
	if err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: %w", unit, err)
	}
	defer func() { _ = client.Release() }()
	enabled, active, err = client.Capture(unit)
	if err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: %w", unit, err)
	}
	// Errors (bus failure, invalid name) journal nothing; missing units
	// capture as not-found/inactive and journal normally.
	if enabled == "" || active == "" {
		return "", "", fmt.Errorf("commands: capture service %s: no output", unit)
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
