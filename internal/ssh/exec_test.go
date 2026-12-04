package ssh

import (
	"bytes"
	"os"
	"strings"
	"testing"
	"time"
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

// TestExecDeadline pins the X2 hang budget.
func TestExecDeadline(t *testing.T) {
	if d := execDeadline(Config{}); d != 0 {
		t.Fatalf("no-keepalive deadline = %v want 0", d)
	}
	d := execDeadline(Config{ServerAliveInterval: 5 * time.Second, ServerAliveCountMax: 3})
	if d != 50*time.Second {
		t.Fatalf("deadline = %v want 50s", d)
	}
}
