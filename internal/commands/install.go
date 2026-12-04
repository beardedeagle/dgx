// install-deps: local host package installation (cmd_install_deps).
//
// The oracle engages NO transaction for install-deps: it calls mutation_lock
// directly (no journal, no snapshot, no acceptance), runs apt, and the
// dispatch tail's transaction_commit is a no-op because no run was armed.
// This implementation mirrors that shape: no tx.Arm (arming would engage
// acceptance/rollback machinery the oracle never engages here). Mutual
// exclusion is a small local mutex that replicates mutation_lock "" and
// mutation_unlock (see lockInstallDeps); it flocks the same
// $LOG_DIR/mutation.lock file tx.Arm flocks, so exclusion holds across dgx
// processes in both directions.
//
// The on-failure contract mirrors the oracle: failures inside the missing
// branch (lock refusal, apt failure) return 1 with the oracle's own stderr
// line (the mutex's or apt's) and no extra text, exactly as `|| return`
// would; the two die cases (usage, tool presence, post-install ibdev2netdev)
// use requireFail ("Error: ..." + 1).
package commands

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/beardedeagle/dgx/internal/deps"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// InstallDeps implements cmd_install_deps: install the local packages that
// dpkg reports missing, then print the readiness line.
//
// Args: args are the arguments after the command name (must be empty);
// stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (usage, root, tools, post-install
// ibdev2netdev) or a mid-branch failure (lock refusal, apt failure).
func InstallDeps(args []string, stdout, stderr io.Writer) int {
	return installDeps(realRunner{}, args, stdout, stderr)
}

func installDeps(r runner, args []string, stdout, stderr io.Writer) int {
	if len(args) != 0 {
		return requireFail(stderr, "usage: install-deps (installs packages on this host)")
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	hasAptGet := r.lookPath("apt-get")
	hasDpkgQuery := r.lookPath("dpkg-query")
	if !hasAptGet || !hasDpkgQuery {
		return requireFail(stderr, "install-deps requires APT and dpkg.")
	}
	host := deps.Host{DGX: r.fileExists("/etc/dgx-release")}
	if host.DGX {
		host.Ibdev2netdev = r.lookPath("ibdev2netdev")
	}
	installed := make(map[string]bool)
	for _, pkg := range deps.Packages(host) {
		out, _, _, _ := r.localRun("dpkg-query", []string{"-W", "-f=${db:Status-Status}", pkg}, nil, nil)
		installed[pkg] = strings.TrimRight(out, "\n") == "installed"
	}
	plan, err := tune.PlanInstallDeps(host, installed, hasAptGet, hasDpkgQuery)
	if err != nil {
		// Unreachable once the guards above passed (same tool verdicts);
		// reported, never silently swallowed.
		return requireFail(stderr, err.Error())
	}
	hostname, _ := os.Hostname()
	if len(plan.Missing) > 0 {
		held, ok := lockInstallDeps(stderr, tx.LogDirFor(os.Getenv("HOME")))
		if !ok {
			return 1
		}
		defer unlockInstallDeps(held)
		w := &printer{w: stdout}
		w.Printf("Installing on %s: %s\n", hostname, strings.Join(plan.Missing, " "))
		out, serr, code, err := r.localRun("sudo", plan.Update, nil, nil)
		forwardStep(stdout, stderr, out, serr)
		if err != nil {
			return 1
		}
		if code != 0 {
			return code
		}
		out, serr, code, err = r.localRun("sudo", plan.Install, nil, nil)
		forwardStep(stdout, stderr, out, serr)
		if err != nil {
			return 1
		}
		if code != 0 {
			return code
		}
	}
	if r.fileExists("/etc/dgx-release") {
		if !r.lookPath("ibdev2netdev") {
			return requireFail(stderr, "ibdev2netdev unavailable after installation; check nvidia-mlnx-tools and your PATH.")
		}
		w := &printer{w: stdout}
		w.Printf("Host packages ready on %s. Run 'check' to inspect the GPU, CUDA, Docker and fabric.\n", hostname)
		return 0
	}
	w := &printer{w: stdout}
	w.Printf("Common host packages ready on %s. Run pairing and fabric commands on the Sparks.\n", hostname)
	return 0
}

// forwardStep prints a mutating step's captured output the way the oracle
// leaves apt/get output on the terminal: stdout to stdout, stderr to
// stderr. Probes never call it (they discard stderr, per the oracle's
// 2>/dev/null spellings).
func forwardStep(stdout, stderr io.Writer, capaOut, capaErr string) {
	if capaOut != "" {
		_, _ = fmt.Fprint(stdout, capaOut)
	}
	if capaErr != "" {
		_, _ = fmt.Fprint(stderr, capaErr)
	}
}

// installHeld mirrors RUN_LOCK_FD: a second acquire in the same process is
// a no-op success. Not safe for concurrent use; the CLI runs one command.
var installHeld *os.File

// lockInstallDeps mirrors mutation_lock "" for install-deps only: create
// the log directory, open $LOG_DIR/mutation.lock, apply flock -n, then
// refuse when a run requires recovery. The oracle prints its own stderr
// lines here; this helper does the same and reports ok=false, so the caller
// returns 1 exactly as `|| return` would.
//
// Divergence risk, documented: this duplicates tx.acquireLock's file/lock
// discipline (which is internal to package tx) because install-deps must not
// arm a transaction. If tx's lock semantics change, this helper must track.
func lockInstallDeps(stderr io.Writer, logDir string) (*os.File, bool) {
	if installHeld != nil {
		return installHeld, true
	}
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		// The oracle's (umask 077 && mkdir -p) failure is silent under
		// `set -e`; surface it so a misconfigured HOME fails visibly.
		_, _ = fmt.Fprintf(stderr, "Error: could not create log directory %s: %v\n", logDir, err)
		return nil, false
	}
	f, err := os.OpenFile(filepath.Join(logDir, "mutation.lock"), os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: could not open mutation lock: %v\n", err)
		return nil, false
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_, _ = fmt.Fprintf(stderr, "Another mutating invocation is running; pending run: %s.\n", readActivePointer(logDir))
		_ = f.Close()
		return nil, false
	}
	if active := readActivePointer(logDir); active != "" {
		_, _ = fmt.Fprintf(stderr, "Run %s requires recovery: %s recover %s (%s/run-%s).\n",
			active, tx.InvokeFile, active, logDir, active)
		_ = f.Close()
		return nil, false
	}
	installHeld = f
	return f, true
}

// unlockInstallDeps mirrors mutation_unlock (close, releasing flock).
func unlockInstallDeps(f *os.File) {
	if f == nil || f != installHeld {
		return
	}
	_ = f.Close()
	installHeld = nil
}

// readActivePointer mirrors $(cat $LOG_DIR/active 2>/dev/null || true):
// trailing newlines stripped, empty on any failure.
func readActivePointer(logDir string) string {
	raw, err := os.ReadFile(filepath.Join(logDir, "active"))
	if err != nil {
		return ""
	}
	return strings.TrimRight(string(raw), "\n")
}
