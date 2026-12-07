package commands

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/tx"
)

// CleanEligibleBuild reports whether one managed build directory is a
// prune candidate, mirroring nccl_clean_local's filter: a 32-hex id
// that is not the active build.
//
// Args: id is the directory name; activeID is the active build.
//
// Returns: true when the build is eligible (subject to inventory checks
// by the caller).
func CleanEligibleBuild(id, activeID string) bool {
	return ncclBuildIDPattern.MatchString(id) && id != activeID
}

// LegacyPreservationGuard mirrors nccl_clean_local's legacy guard: with
// a staged candidate and a legacy active build, cleanup refuses when the
// verified build and merge verdict do not jointly name an accepted build
// or when the legacy artifacts do not verify.
//
// Args: activeID, candidateID, verifiedBuild, mergeNics are the stored
// values; legacyVerifyOK reports whether the legacy artifacts verify.
//
// Returns: "No accepted build to preserve; keeping the staged candidate
// <id>." when the guard fires, else "".
func LegacyPreservationGuard(activeID, candidateID, verifiedBuild, mergeNics string, legacyVerifyOK bool) string {
	if candidateID == "" || activeID != "legacy" {
		return ""
	}
	verifiedOK := verifiedBuild == "legacy"
	mergeOK := mergeNics == "retained" || mergeNics == "rejected"
	if !verifiedOK && !mergeOK {
		return "No accepted build to preserve; keeping the staged candidate " + candidateID + "."
	}
	if !legacyVerifyOK {
		return "No accepted build to preserve; keeping the staged candidate " + candidateID + "."
	}
	return ""
}

// MatchDetailLogName extracts the run id from a details log name,
// mirroring nccl_clean_logs's detail pattern.
//
// Args: name is the file name.
//
// Returns: the run id and whether the name matches.
func MatchDetailLogName(name string) (string, bool) {
	m := ncclDetailLogPattern.FindStringSubmatch(name)
	if m == nil {
		return "", false
	}
	return m[1], true
}

// MatchRunLogName reports whether a run log name matches
// nccl_clean_logs's log pattern.
//
// Args: name is the file name.
//
// Returns: true when the name matches.
func MatchRunLogName(name string) bool {
	return ncclRunLogPattern.MatchString(name)
}

// CleanMoveKeyValid reports whether a quarantine key is well-formed,
// mirroring nccl_clean_move's key patterns.
//
// Args: key is build/<id>, detail/<name>.log, or log/<name>.
//
// Returns: true when the key matches one of the three shapes.
func CleanMoveKeyValid(key string) bool {
	return ncclBuildKeyPattern.MatchString(key) ||
		ncclDetailKeyPattern.MatchString(key) ||
		ncclLogKeyPattern.MatchString(key)
}

// CompleteDecision mirrors nccl_clean_logs's complete() terminal check:
// "accepted done" is terminal; "abort" is terminal only after recovery
// finished (rolled-back marker present).
//
// Args: decision is the decision file content; run is the run id;
// rolledBack reports whether run-*/rolled-back exists.
//
// Returns: true when the run is terminal.
func CompleteDecision(decision, run string, rolledBack bool) bool {
	decision = strings.TrimSpace(decision)
	if decision == run+" accepted done" {
		return true
	}
	return decision == run+" abort" && rolledBack
}

func cleanNCCL(r runner, args []string, stdout, stderr io.Writer) int {
	flags, err := ParseCleanNCCLArgs(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	home := os.Getenv("HOME")
	fabricPath := filepath.Join(home, ".spark-fabric.env")
	raw, rerr := r.readPath(fabricPath, false)
	present := rerr == nil
	content := ""
	if present {
		content = string(raw)
	}
	if msg := HeadGuardError(content, present); msg != "" {
		return requireFail(stderr, msg)
	}
	ledger, lerr := ledgerFromPath(statePath())
	if lerr != nil {
		_, _ = fmt.Fprintln(stderr, lerr.Error())
		return 1
	}
	activeID, aerr := ReadActiveBuildID(ledger)
	if aerr != nil {
		_, _ = fmt.Fprintln(stderr, aerr.Error())
		return 1
	}
	candidateID, _ := ledger.Get("nccl_candidate_build")
	logDir := tx.LogDirFor(home)
	hosts := hostsFile()
	hostname, err := os.Hostname()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	direct := fabric.DirectFabric(fabricLayout()) || registeredExistingCycle(home, hostname)
	var targets []string
	for _, peer := range peerNames(hosts, hostname, direct) {
		targets = append(targets, clusterTransferHost(peer, hosts, direct))
	}
	w := &printer{w: stdout}
	if flags.DryRun {
		w.Printf("Preview: active %s\n", activeID)
		err := ncclCleanPreview(r, home, activeID, candidateID, stdout, stderr)
		for i := 0; err == nil && i < len(targets); i++ {
			w.Printf("Preview on %s\n", targets[i])
			err = ncclPreviewPeer(targets[i], activeID, candidateID, stdout, stderr)
		}
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		return 0
	}

	if err := os.MkdirAll(logDir, 0o700); err != nil {
		return requireFail(stderr, err.Error())
	}
	work, err := acquireNCCLWorkLock(logDir)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	defer releaseNCCLWorkLock(work)
	tr, err := tx.Arm(logDir, os.Getenv("DGX_RUN_ID"))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	for _, target := range targets {
		if _, err := peerPrepareReal(r, tr, target, tr.RunID, base); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	w.Printf("Pruning inactive NCCL builds (active %s)\n", activeID)
	if err := ncclCleanLocal(r, tr, home, activeID, candidateID, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	for _, target := range targets {
		w.Printf("Pruning on %s\n", target)
		code, err := peerRunBinary(target, tr.RunID, base, nil, stdout, stderr, peerStaged[target],
			"_run-command", "provisional", "nccl_clean_local", "prune", activeID, candidateID)
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "NCCL cleanup on %s (exit %d): %v\n", target, code, err)
			return 1
		}
	}
	return 0
}

func ncclPreviewPeer(target, activeID, candidateID string, stdout, stderr io.Writer) (previewErr error) {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	binary, err := os.ReadFile(exe)
	if err != nil {
		return err
	}
	peer := peerStageRemote{target: target}
	uid, err := peer.uid()
	if err != nil {
		return err
	}
	rawDir, err := peer.run(nil, "mktemp", "-d", "/tmp/spark-nccl-preview.XXXXXXXX")
	if err != nil {
		return err
	}
	dir := strings.TrimSuffix(rawDir, "\n")
	if !ncclPreviewDirectory.MatchString(dir) {
		return fmt.Errorf("unsafe NCCL preview directory on %s: %q", target, dir)
	}
	info, err := peer.stat(dir)
	if err != nil {
		return err
	}
	if !info.ownedDir(uid, 0o077) {
		return fmt.Errorf("unsafe NCCL preview directory on %s: %q", target, dir)
	}
	staged := filepath.Join(dir, "dgx")
	defer func() {
		cleanup := peerStageRemote{target: target, recovery: true}
		if _, err := cleanup.run(nil, "rm", "-f", "--", staged, staged+".tmp"); err != nil {
			previewErr = errors.Join(previewErr, err)
			return
		}
		previewErr = errors.Join(previewErr, cleanup.rmdir(dir))
	}()
	if err := peer.upload(staged, binary, uid); err != nil {
		return err
	}
	remote := shellJoinWords([]string{staged, "_run-command", "preview", "nccl_clean_local", "preview", activeID, candidateID})
	code, err := sshPeer(target, remote, nil, stdout, stderr)
	if err != nil || code != 0 {
		return fmt.Errorf("NCCL cleanup preview on %s (exit %d): %v", target, code, err)
	}
	return nil
}

var ncclPreviewDirectory = regexp.MustCompile(`^/tmp/spark-nccl-preview\.[a-zA-Z0-9]{8}$`)

func ncclCleanPreview(r runner, home, activeID, candidateID string, stdout, stderr io.Writer) error {
	logDir := tx.LogDirFor(home)
	if info, err := os.Lstat(logDir); err == nil {
		if !info.IsDir() {
			return fmt.Errorf("unsafe NCCL log directory: %s", logDir)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	for _, lock := range []struct {
		name, message string
		mode          int
	}{
		{"nccl-work.lock", "an NCCL experiment is running", syscall.LOCK_EX},
		{"mutation.lock", "another mutating invocation is running", syscall.LOCK_SH},
	} {
		path := filepath.Join(logDir, lock.name)
		fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_CLOEXEC|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return fmt.Errorf("open %s: %w", path, err)
		}
		file := os.NewFile(uintptr(fd), path)
		defer func() { _ = file.Close() }()
		info, err := file.Stat()
		if err != nil || !info.Mode().IsRegular() {
			return fmt.Errorf("unsafe NCCL lock: %s", path)
		}
		if err := syscall.Flock(fd, lock.mode|syscall.LOCK_NB); err != nil {
			return fmt.Errorf("%s: %w", lock.message, err)
		}
	}
	if _, err := os.Lstat(filepath.Join(logDir, "active")); !os.IsNotExist(err) {
		if err != nil {
			return err
		}
		return fmt.Errorf("a transaction is active or awaiting recovery")
	}
	return ncclCleanLocal(r, nil, home, activeID, candidateID, stdout, stderr)
}

func ncclCleanLocal(r runner, tr *tx.Tx, home, activeID, candidateID string, stdout, stderr io.Writer) error {
	if tr != nil && (tr.Decision != tx.DecisionPending || tr.IsAborted()) {
		return fmt.Errorf("NCCL prune requires a pending transaction")
	}
	logDir := tx.LogDirFor(home)
	statePath := filepath.Join(home, ".spark-pair-state")
	ledger, err := ledgerFromPath(statePath)
	if err != nil {
		return err
	}
	active, err := ReadActiveBuildID(ledger)
	if err != nil {
		return err
	}
	candidate, err := ledger.Get("nccl_candidate_build")
	if err != nil {
		return err
	}
	if active != activeID || candidate != candidateID {
		return fmt.Errorf("NCCL selections differ across nodes; cleanup refused")
	}
	if candidate != "" && !ncclBuildIDPattern.MatchString(candidate) {
		return fmt.Errorf("invalid staged NCCL build ID: %s", candidate)
	}
	if active != "legacy" || ExpectedDigestFor(active, ledger) != "" {
		if _, err := verifyNCCLArtifacts(r, home, active, ledger, false); err != nil {
			return err
		}
	}
	if active == "legacy" && candidate != "" {
		verified, _ := ledger.Get("nccl_verified_build")
		merge, _ := ledger.Get("nccl_merge_nics")
		_, verifyErr := verifyNCCLArtifacts(r, home, "legacy", ledger, false)
		if message := LegacyPreservationGuard(active, candidate, verified, merge, verifyErr == nil); message != "" {
			return errors.New(message)
		}
	}

	current := ""
	action := "preview"
	if tr != nil {
		current = tr.RunID
		action = "prune"
	}
	if err := refuseNonTerminalRuns(logDir, current); err != nil {
		return err
	}
	logs, err := ncclCleanLogNames(home, logDir, current)
	if err != nil {
		return err
	}
	root := filepath.Join(home, ".local/share/spark-pair-nccl/builds")
	if info, err := os.Lstat(root); err == nil {
		if resolved, err := filepath.EvalSymlinks(root); err != nil || resolved != root || !info.IsDir() {
			return fmt.Errorf("unsafe NCCL builds directory: %s", root)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	entries, err := os.ReadDir(root)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	removedCandidate := false
	var builds []string
	for _, e := range entries {
		id := e.Name()
		if !ncclBuildIDPattern.MatchString(id) || id == active || !e.IsDir() {
			continue
		}
		if _, err := verifyNCCLArtifacts(r, home, id, ledger, true); err != nil {
			_, _ = fmt.Fprintf(stderr, "Keeping unrecognized or modified build %s: %v\n", filepath.Join(root, id), err)
			continue
		}
		builds = append(builds, id)
		removedCandidate = removedCandidate || id == candidate
	}
	if candidate != "" && candidate != active && !removedCandidate {
		return fmt.Errorf("staged candidate is missing or modified; preserving its state")
	}
	w := &printer{w: stdout}
	for _, id := range builds {
		w.Printf("%s build %s\n", action, filepath.Join(root, id))
		if tr != nil {
			if err := ncclCleanMove("quarantine", "build/"+id, home, logDir, tr); err != nil {
				return err
			}
		}
	}
	for _, key := range logs {
		w.Printf("%s %s\n", action, key)
		if tr != nil {
			if err := ncclCleanMove("quarantine", key, home, logDir, tr); err != nil {
				return err
			}
		}
	}
	if removedCandidate && tr != nil {
		if _, err := snapshotAndJournal(r, tr, statePath, false); err != nil {
			return err
		}
		for _, key := range []string{"nccl_candidate_build", "nccl_candidate_digest", "nccl_candidate_ref", "nccl_candidate_tests_ref"} {
			if err := ledger.Set(key, ""); err != nil {
				return err
			}
		}
		return ledger.Publish("")
	}
	return nil
}

// ncclCleanMove quarantines one build/detail/log key under the run dir.
func ncclCleanMove(action, key, home, logDir string, tr *tx.Tx) error {
	var src string
	switch {
	case strings.HasPrefix(key, "build/"):
		id := strings.TrimPrefix(key, "build/")
		if !ncclBuildIDPattern.MatchString(id) {
			return fmt.Errorf("nccl: clean: invalid key %s", key)
		}
		src = filepath.Join(home, ".local/share/spark-pair-nccl/builds", id)
	case strings.HasPrefix(key, "detail/"):
		name := strings.TrimPrefix(key, "detail/")
		_, ok := MatchDetailLogName(name)
		if !ok {
			return fmt.Errorf("nccl: clean: invalid key %s", key)
		}
		src = filepath.Join(home, ".local/share/spark-pair-nccl/details", name)
	case strings.HasPrefix(key, "log/"):
		name := strings.TrimPrefix(key, "log/")
		if !MatchRunLogName(name) {
			return fmt.Errorf("nccl: clean: invalid key %s", key)
		}
		src = filepath.Join(logDir, name)
	default:
		return fmt.Errorf("nccl: clean: invalid key %s", key)
	}
	if tr == nil {
		return fmt.Errorf("nccl: clean: no transaction for quarantine")
	}
	saved := filepath.Join(tr.RunDir, "nccl-trash", strings.ReplaceAll(key, "/", "."))
	trash := filepath.Dir(saved)
	if info, err := os.Lstat(trash); err == nil {
		if !info.IsDir() {
			return fmt.Errorf("nccl: clean: unsafe trash dir")
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	parent := filepath.Dir(src)
	if action == "restore" {
		src, saved = saved, src
		if _, err := os.Lstat(src); os.IsNotExist(err) {
			return nil
		}
	} else if action != "quarantine" {
		return fmt.Errorf("nccl: clean: invalid action")
	}
	if resolved, err := filepath.EvalSymlinks(parent); err != nil || resolved != parent {
		return fmt.Errorf("nccl: clean: unsafe parent")
	}
	if info, err := os.Lstat(src); err != nil {
		return err
	} else if !info.IsDir() && !info.Mode().IsRegular() {
		return fmt.Errorf("nccl: clean: unsafe source %s", src)
	}
	if _, err := os.Lstat(saved); !os.IsNotExist(err) {
		return fmt.Errorf("nccl: clean: destination exists or cannot be inspected: %s", saved)
	}
	if action == "quarantine" {
		if err := os.MkdirAll(trash, 0o700); err != nil {
			return err
		}
		if err := tr.Journal("nccl_clean_move", "restore", key); err != nil {
			return err
		}
	}
	if err := os.Rename(src, saved); err != nil {
		return err
	}
	for _, path := range []string{parent, trash, tr.RunDir} {
		dir, err := os.Open(path)
		if err != nil {
			return err
		}
		err = errors.Join(dir.Sync(), dir.Close())
		if err != nil {
			return err
		}
	}
	return nil
}
