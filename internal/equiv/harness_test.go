// Offline equivalence harness (§11): the same fixtures run through the Go
// binary surface and report pass/fail plus the observable side effects
// (ledger bytes, decision/active artifacts, exit codes). Oracle-side
// comparison runs when DGX_ORACLE points at spark-pair-setup.sh (Linux CI);
// on other hosts the Go-side expectations still execute offline.
package equiv

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/cli"
	"github.com/beardedeagle/dgx/internal/commands"
	"github.com/beardedeagle/dgx/internal/tx"
)

func digestOf(b []byte) string { sum := sha256.Sum256(b); return hex.EncodeToString(sum[:]) }

func releaseHeld(t *testing.T) {
	t.Helper()
	t.Cleanup(func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	})
}

// requireLinux implements the §11 Linux-only gate: the oracle fixtures and
// the real-runner stat path assume GNU coreutils.
func requireLinux(t *testing.T) {
	t.Helper()
	if runtime.GOOS != "linux" {
		t.Skip("equiv harness is Linux-only (§11)")
	}
}

// TestEquivStatePublish mirrors the oracle _state-publish fixture: a
// newline-terminated key=value payload plus its SHA-256 over stdin, run
// once with a missing ledger and once with old content.
func TestEquivStatePublish(t *testing.T) {
	requireLinux(t)
	payloads := []struct {
		name string
		old  string
	}{
		{"missing ledger", ""},
		{"existing ledger", "base=1\n"},
	}
	for _, tc := range payloads {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			t.Setenv("DGX_RUN_ID", "")
			releaseHeld(t)
			if tc.old != "" {
				if err := os.WriteFile(filepath.Join(home, ".spark-pair-state"), []byte(tc.old), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			payload := []byte("key=value\n")
			digest := digestOf(payload)
			var out, serr bytes.Buffer
			if code := commands.StatePublish([]string{digest}, bytes.NewReader(payload), &out, &serr); code != 0 {
				t.Fatalf("StatePublish = %d, stderr %q", code, serr.String())
			}
			got, err := os.ReadFile(filepath.Join(home, ".spark-pair-state"))
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, payload) {
				t.Errorf("ledger = %q, want %q", got, payload)
			}
			// Oracle acceptance clears active after the tail; check the
			// record survives until cleanup (accepted, not accepted done)
			// at this stage of the harness.
			held := tx.HeldTx()
			if held == nil {
				t.Fatal("held tx nil")
			}
			if err := held.Accept(); err != nil {
				t.Fatal(err)
			}
			if err := held.CleanupAccepted(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestEquivStatePublishMismatch mirrors the oracle checksum-mismatch
// fixture: a well-formed digest for different bytes fails with exit 1 and
// preserves existing bytes.
func TestEquivStatePublishMismatch(t *testing.T) {
	requireLinux(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("DGX_RUN_ID", "")
	releaseHeld(t)
	if err := os.WriteFile(filepath.Join(home, ".spark-pair-state"), []byte("old=1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	other := []byte("new=2\n")
	// A digest of different bytes is still well-formed.
	var out, serr bytes.Buffer
	if code := commands.StatePublish([]string{digestOf([]byte("wrong\n"))}, bytes.NewReader(other), &out, &serr); code != 1 {
		t.Fatalf("mismatch StatePublish = %d, want 1", code)
	}
	got, err := os.ReadFile(filepath.Join(home, ".spark-pair-state"))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "old=1\n" {
		t.Errorf("ledger after mismatch = %q, want preserved %q", got, "old=1\n")
	}
}

// TestEquivMacEntry mirrors the offline mac-entry fixture: the real binary
// must reach its parser with `mac --help` before any SSH is needed.
func TestEquivMacEntry(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var out, serr bytes.Buffer
	if code := cli.Run([]string{"mac", "--help"}, &out, &serr); code != 0 {
		t.Fatalf("mac --help = %d, stderr %q", code, serr.String())
	}
	if !strings.Contains(out.String(), "dgx mac") {
		t.Errorf("mac --help output lacks usage: %q", out.String())
	}
}

// TestEquivAcceptedRecovery mirrors the accepted-run fixture: an accepted
// run recovers to accepted done, and a second recovery succeeds.
func TestEquivAcceptedRecovery(t *testing.T) {
	requireLinux(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("DGX_RUN_ID", "")
	releaseHeld(t)
	logDir := tx.LogDirFor(home)
	payload := []byte("key=value\n")
	var out, serr bytes.Buffer
	if code := commands.StatePublish([]string{digestOf(payload)}, bytes.NewReader(payload), &out, &serr); code != 0 {
		t.Fatal("publish failed")
	}
	held := tx.HeldTx()
	runID := held.RunID
	if err := held.Accept(); err != nil {
		t.Fatal(err)
	}
	if err := held.CleanupAccepted(); err != nil {
		t.Fatal(err)
	}
	held.Release()
	var rout, rerr bytes.Buffer
	if code := cli.Run([]string{"recover", runID}, &rout, &rerr); code != 0 {
		t.Fatalf("recover after accepted done = %d, stderr %q", code, rerr.String())
	}
	decision, _, err := tx.DecisionRecord(logDir, runID)
	if err != nil || decision != tx.DecisionAccepted {
		t.Errorf("decision = %q err %v, want accepted", decision, err)
	}
}

// TestOracleStatePublishDiff runs the same ledger cases against both entry
// points in separate temporary homes.
func TestOracleStatePublishDiff(t *testing.T) {
	commands := compileOraclePair(t)
	const payload = "key=value=with=equals\n"
	const old = "old=1\n"
	const interruptedRun = "1234567890abcdef1234567890abcdef"
	tests := []struct {
		name, initial, digest, runID, ledger, decision string
		exit                                           int
	}{
		{name: "fresh", digest: digestOf([]byte(payload)), ledger: payload, decision: "accepted done"},
		{name: "replace", initial: old, digest: digestOf([]byte(payload)), ledger: payload, decision: "accepted done"},
		{name: "checksum mismatch", initial: old, digest: digestOf([]byte("different\n")), ledger: old, exit: 1, decision: "abort"},
		{name: "pending publish and repeated recovery", initial: old, digest: digestOf([]byte(payload)), runID: interruptedRun, ledger: old, decision: "abort"},
	}
	for _, tc := range tests {
		for _, entry := range commands {
			t.Run(tc.name+"/"+entry.name, func(t *testing.T) {
				home := t.TempDir()
				logDir := entry.logDir(home)
				ledger := filepath.Join(home, ".spark-pair-state")
				if tc.initial != "" {
					if err := os.WriteFile(ledger, []byte(tc.initial), 0o600); err != nil {
						t.Fatal(err)
					}
				}
				entry.run(t, home, tc.runID, payload, tc.exit, "_state-publish", tc.digest)
				if tc.runID != "" {
					got, err := os.ReadFile(ledger)
					if err != nil || string(got) != payload {
						t.Fatalf("provisional ledger = %q, %v", got, err)
					}
					assertFileContents(t, filepath.Join(logDir, "active"), tc.runID+"\n")
					assertFileContents(t, filepath.Join(logDir, "decision-"+tc.runID), tc.runID+" pending\n")
					if info, err := os.Stat(filepath.Join(logDir, "run-"+tc.runID, "journal")); err != nil || info.Size() == 0 {
						t.Fatalf("missing provisional journal: %v", err)
					}
					entry.run(t, home, "", "", 0, "_rollback-local", tc.runID)
					entry.run(t, home, "", "", 0, "_rollback-local", tc.runID)
				}
				assertFileContents(t, ledger, tc.ledger)
				if _, err := os.Lstat(filepath.Join(logDir, "active")); !os.IsNotExist(err) {
					t.Fatalf("active pointer still present: %v", err)
				}
				decisions, err := filepath.Glob(filepath.Join(logDir, "decision-*"))
				if err != nil || len(decisions) != 1 {
					t.Fatalf("decision records = %v, %v", decisions, err)
				}
				runID := strings.TrimPrefix(filepath.Base(decisions[0]), "decision-")
				assertFileContents(t, decisions[0], runID+" "+tc.decision+"\n")
				if tc.decision == "accepted done" {
					if _, err := os.Lstat(filepath.Join(logDir, "run-"+runID)); !os.IsNotExist(err) {
						t.Fatalf("accepted recovery directory still present: %v", err)
					}
				} else {
					if _, err := os.Stat(filepath.Join(logDir, "run-"+runID, "rolled-back")); err != nil {
						t.Fatalf("rolled-back marker: %v", err)
					}
				}
			})
		}
	}
}

type fixtureCLI struct {
	name, executable string
	args             []string
}

func (entry fixtureCLI) envKey(key string) string {
	if entry.name == "oracle" {
		return "SPARK_" + key
	}
	return "DGX_" + key
}

func (entry fixtureCLI) logDir(home string) string {
	if entry.name == "oracle" {
		return filepath.Join(home, ".spark-pair-logs")
	}
	return tx.LogDirFor(home)
}

func compileOraclePair(t *testing.T) []fixtureCLI {
	t.Helper()
	requireLinux(t)
	oracle := os.Getenv("DGX_ORACLE")
	if oracle == "" {
		t.Skip("DGX_ORACLE unset: Go-side offline expectations only")
	}
	if _, err := os.Stat(oracle); err != nil {
		t.Fatal(err)
	}
	binary := filepath.Join(t.TempDir(), "dgx")
	build := exec.Command("go", "build", "-o", binary, "./cmd/dgx")
	build.Dir = "../.."
	if output, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build CLI: %v\n%s", err, output)
	}
	return []fixtureCLI{
		{name: "oracle", executable: "bash", args: []string{oracle}},
		{name: "go", executable: binary},
	}
}

func (entry fixtureCLI) run(t *testing.T, home, runID, input string, want int, args ...string) string {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 40*time.Second)
	defer cancel()
	cmd := entry.command(ctx, home, runID, args...)
	cmd.Stdin = strings.NewReader(input)
	output, err := cmd.CombinedOutput()
	if cmd.ProcessState == nil || cmd.ProcessState.ExitCode() != want {
		t.Fatalf("%v: want exit %d, got %v\n%s", args, want, err, output)
	}
	return string(output)
}

func (entry fixtureCLI) command(ctx context.Context, home, runID string, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, entry.executable, append(append([]string{}, entry.args...), args...)...)
	cmd.WaitDelay = time.Second
	cmd.Env = []string{
		"HOME=" + home,
		"PATH=" + filepath.Join(home, "bin") + string(os.PathListSeparator) + os.Getenv("PATH"),
		"USER=dgx-fixture",
		entry.envKey("RUN_ID") + "=" + runID,
	}
	return cmd
}

func assertFileContents(t *testing.T, path, want string) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil || string(got) != want {
		t.Fatalf("%s = %q, %v; want %q", path, got, err, want)
	}
}
