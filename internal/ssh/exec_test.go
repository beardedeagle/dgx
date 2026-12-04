package ssh

import (
	"bytes"
	"errors"
	"os"
	"strings"
	"testing"
)

func TestRunHostname(t *testing.T) {
	// Live-host test: requires the user's ssh-config alias sync-spark-1.
	if os.Getenv("DGX_LIVE_SSH") != "1" {
		t.Skip("live ssh test (set DGX_LIVE_SSH=1 with a reachable alias)")
	}
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	args := append(base, "sync-spark-1", "hostname")
	var stdout, stderr bytes.Buffer
	code, err := Run(args, nil, &stdout, &stderr)
	if err != nil {
		t.Fatalf("Run hostname: %v", err)
	}
	if code != 0 {
		t.Fatalf("Run hostname: exit %d, want 0 (stderr: %s)", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "spark-1") {
		t.Errorf("Run hostname stdout = %q, want substring spark-1", stdout.String())
	}
}

func TestRunFalseExit(t *testing.T) {
	// Live-host test: requires the user's ssh-config alias sync-spark-1.
	if os.Getenv("DGX_LIVE_SSH") != "1" {
		t.Skip("live ssh test (set DGX_LIVE_SSH=1 with a reachable alias)")
	}
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	args := append(base, "sync-spark-1", "false")
	var stdout, stderr bytes.Buffer
	code, err := Run(args, nil, &stdout, &stderr)
	if err != nil {
		t.Fatalf("Run false: %v, want nil error for non-zero exit", err)
	}
	if code == 0 {
		t.Error("Run false: exit 0, want non-zero")
	}
}

func TestRunUnreachable(t *testing.T) {
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	// Explicit ConnectTimeout like the original implementation; .invalid never resolves so
	// ssh fails fast via DNS rather than hanging on a connection attempt.
	args := append(base, "-o", "ConnectTimeout=8", "no-such-spark.invalid", "hostname")
	var stdout, stderr bytes.Buffer
	code, err := Run(args, nil, &stdout, &stderr)
	if code == 0 && err == nil {
		t.Fatalf("Run unreachable: exit 0, want failure (stdout: %q)", stdout.String())
	}
	if err != nil && code != -1 {
		t.Errorf("Run unreachable: exit %d with error %v, want -1", code, err)
	}
}

func TestRunValidation(t *testing.T) {
	var stdout, stderr bytes.Buffer
	for _, args := range [][]string{nil, {}} {
		code, err := Run(args, nil, &stdout, &stderr)
		if err == nil {
			t.Errorf("Run(%v) = nil error, want rejection", args)
		} else if !strings.HasPrefix(err.Error(), "ssh: run: ") {
			t.Errorf("Run(%v) error = %v, want ssh: run: prefix", args, err)
		}
		if code == 0 {
			t.Errorf("Run(%v) exit 0, want non-zero on validation error", args)
		}
	}
	for _, args := range [][]string{{"\x00"}, {"sync-spark-1", "echo\x00bad"}} {
		code, err := Run(args, nil, &stdout, &stderr)
		if err == nil {
			t.Errorf("Run(%q) = nil error, want NUL rejection", args)
		} else if !strings.HasPrefix(err.Error(), "ssh: run: ") {
			t.Errorf("Run(%q) error = %v, want ssh: run: prefix", args, err)
		}
		if code == 0 {
			t.Errorf("Run(%q) exit 0, want non-zero on validation error", args)
		}
	}
}

// TestKeepAliveFailed pins the X2 keepalive rule: only a transport
// error counts as missed; a "no" reply (server answered) stays alive.
func TestKeepAliveFailed(t *testing.T) {
	if keepAliveFailed(nil) {
		t.Error("nil error reported as failed want alive")
	}
	if !keepAliveFailed(errors.New("connection reset")) {
		t.Error("transport error reported as alive want failed")
	}
}
