package commands

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"syscall"

	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// StateUpdate is one key/value pair of the oracle's state_set lists.
type StateUpdate struct {
	// Key is the state ledger key.
	Key string
	// Value is the state ledger value ("" clears the key).
	Value string
}

// ReadActiveBuildID mirrors nccl_build_id: the stored active build, or
// legacy when unset.
//
// Args: ledger is the parsed state ledger.
//
// Returns: "legacy" or a 32-hex id, or an error carrying the oracle's
// "Invalid active NCCL build ID." text.
func ReadActiveBuildID(ledger *state.Ledger) (string, error) {
	id, err := ledger.Get("nccl_active_build")
	if err != nil {
		return "", err
	}
	if id == "" {
		return "legacy", nil
	}
	if !ncclBuildIDPattern.MatchString(id) {
		return "", fmt.Errorf("Invalid active NCCL build ID.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return id, nil
}

// SelectBuildPaths mirrors nccl_select_build: the NCCL source, nccl-tests
// source, and managed root for one build id.
//
// Args: buildID is "legacy" or a 32-hex id; home is $HOME.
//
// Returns: the NCCL source, the nccl-tests source, and the managed root
// ("" for legacy), or an error naming the invalid id.
func SelectBuildPaths(buildID, home string) (ncclSource, testsSource, root string, err error) {
	if buildID == "legacy" {
		return filepath.Join(home, "src", "nccl"),
			filepath.Join(home, "src", "nccl-tests"), "", nil
	}
	if !ncclBuildIDPattern.MatchString(buildID) {
		return "", "", "", fmt.Errorf("Invalid active NCCL build ID.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	root = filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds", buildID)
	return filepath.Join(root, "nccl"), filepath.Join(root, "nccl-tests"), root, nil
}

// ExpectedDigestFor mirrors nccl_artifact's expected-fingerprint
// derivation: the active digest when id is active, the candidate digest
// when id is the candidate, else "" (no state check).
//
// Args: buildID is the selected build; ledger is the state ledger.
//
// Returns: the expected digest ("" when the id is neither).
func ExpectedDigestFor(buildID string, ledger *state.Ledger) string {
	active, _ := ledger.Get("nccl_active_build")
	candidate, _ := ledger.Get("nccl_candidate_build")
	if buildID == active || (active == "" && buildID == "legacy") {
		digest, _ := ledger.Get("nccl_active_digest")
		return digest
	}
	if candidate != "" && buildID == candidate {
		digest, _ := ledger.Get("nccl_candidate_digest")
		return digest
	}
	return ""
}

// VerifiedDigest reads the verified digest observed by the benchmark
// lifecycle: nccl_verified_digest, the value nccl_bench_phase compares
// against the measured legacy fingerprint.
//
// Args: ledger is the state ledger.
//
// Returns: the verified digest ("" when unset).
func VerifiedDigest(ledger *state.Ledger) string {
	digest, _ := ledger.Get("nccl_verified_digest")
	return digest
}

// LedgerFromPath loads the state ledger at path, treating a missing file
// as an empty ledger (state_get's spelling).
//
// Args: path is the state file.
//
// Returns: the ledger, or an error naming the read failure.
func ledgerFromPath(path string) (*state.Ledger, error) {
	return state.Load(path)
}

// CandidateStateUpdates mirrors nccl_stage_build's candidate_state list:
// an empty list clears the candidate, otherwise the four candidate keys
// are set to the staged build.
//
// Args: activeID is the active build; stagedID is the staged id ("" when
// the reuse path cleared the candidate); digest is the sealed
// fingerprint; ncclRef and testsRef are the selected refs.
//
// Returns: the ordered updates.
func CandidateStateUpdates(activeID, stagedID, digest, ncclRef, testsRef string) []StateUpdate {
	if stagedID == "" || stagedID == activeID {
		return []StateUpdate{
			{Key: "nccl_candidate_build", Value: ""},
			{Key: "nccl_candidate_digest", Value: ""},
			{Key: "nccl_candidate_ref", Value: ""},
			{Key: "nccl_candidate_tests_ref", Value: ""},
		}
	}
	return []StateUpdate{
		{Key: "nccl_candidate_build", Value: stagedID},
		{Key: "nccl_candidate_digest", Value: digest},
		{Key: "nccl_candidate_ref", Value: ncclRef},
		{Key: "nccl_candidate_tests_ref", Value: testsRef},
	}
}

// ActivateUpdates mirrors nccl_activate_build's state_set lists: legacy
// clears the active/candidate slots, a managed id records the active id,
// digest, and the two manifest refs.
//
// Args: buildID is the activated id; digest is the verified fingerprint;
// refs are the manifest refs (two entries for managed, nil for legacy).
//
// Returns: the ordered updates.
func ActivateUpdates(buildID, digest string, refs []string) []StateUpdate {
	if buildID == "legacy" {
		return []StateUpdate{
			{Key: "nccl_active_build", Value: ""},
			{Key: "nccl_active_digest", Value: digest},
			{Key: "nccl_candidate_build", Value: ""},
			{Key: "nccl_candidate_digest", Value: ""},
			{Key: "nccl_candidate_ref", Value: ""},
			{Key: "nccl_candidate_tests_ref", Value: ""},
		}
	}
	ncclRef, testsRef := "", ""
	if len(refs) >= 1 {
		ncclRef = refs[0]
	}
	if len(refs) >= 2 {
		testsRef = refs[1]
	}
	return []StateUpdate{
		{Key: "nccl_active_build", Value: buildID},
		{Key: "nccl_active_digest", Value: digest},
		{Key: "nccl_candidate_build", Value: ""},
		{Key: "nccl_candidate_digest", Value: ""},
		{Key: "nccl_ref", Value: ncclRef},
		{Key: "nccl_tests_ref", Value: testsRef},
		{Key: "nccl_candidate_ref", Value: ""},
		{Key: "nccl_candidate_tests_ref", Value: ""},
	}
}

// VerifiedUpdates mirrors the promotion tail in nccl_bench_phase: the
// verified build/digest, the merge verdict (retained when the candidate
// merges, else rejected), and the winning protocol/algorithm. A legacy
// build also records nccl_active_digest.
//
// Args: buildID is the promoted build; digest is its fingerprint;
// merge is "1" or "0"; proto and algo are the winning settings.
//
// Returns: the ordered updates.
func VerifiedUpdates(buildID, digest, merge, proto, algo string) []StateUpdate {
	verdict := "rejected"
	if merge == "1" {
		verdict = "retained"
	}
	updates := []StateUpdate{
		{Key: "nccl_verified_build", Value: buildID},
		{Key: "nccl_verified_digest", Value: digest},
		{Key: "nccl_merge_nics", Value: verdict},
		{Key: "nccl_proto", Value: proto},
		{Key: "nccl_algo", Value: algo},
	}
	if buildID == "legacy" {
		updates = append(updates, StateUpdate{Key: "nccl_active_digest", Value: digest})
	}
	return updates
}

// BusbwUpdate mirrors the test-nccl busbw bookkeeping in nccl_bench_phase:
// a merged winner records nccl_busbw_merged (and clears the control),
// an unmerged winner records nccl_busbw_control (and clears merged).
// A non-active build clears the opposite slot; an active compare that flips
// the merge mode records the active median in the opposite slot.
//
// Args: winner is the winning bandwidth string; merge is "1" or "0";
// buildIsActive reports whether the measured build is the active one;
// median is the active median when the merge mode flipped.
//
// Returns: the ordered updates.
func BusbwUpdate(winner, merge string, buildIsActive bool, median string) []StateUpdate {
	if merge == "1" {
		if !buildIsActive {
			return []StateUpdate{
				{Key: "nccl_busbw_merged", Value: winner},
				{Key: "nccl_busbw_control", Value: ""},
			}
		}
		if median != "" && median != winner {
			return []StateUpdate{
				{Key: "nccl_busbw_merged", Value: winner},
				{Key: "nccl_busbw_control", Value: median},
			}
		}
		return []StateUpdate{{Key: "nccl_busbw_merged", Value: winner}}
	}
	if !buildIsActive {
		return []StateUpdate{
			{Key: "nccl_busbw_control", Value: winner},
			{Key: "nccl_busbw_merged", Value: ""},
		}
	}
	if median != "" && median != winner {
		return []StateUpdate{
			{Key: "nccl_busbw_control", Value: winner},
			{Key: "nccl_busbw_merged", Value: median},
		}
	}
	return []StateUpdate{{Key: "nccl_busbw_control", Value: winner}}
}

// SweepUpdate mirrors the tune-nccl sweep bookkeeping in
// nccl_bench_phase: one sweep result line and the wall-clock stamp
// supplied by the caller.
//
// Args: pick is the candidate token; winner and median are the rendered
// bandwidths; stampedAt is the RFC 3339 timestamp.
//
// Returns: the ordered updates.
func SweepUpdate(pick, winner, median, stampedAt string) []StateUpdate {
	return []StateUpdate{
		{Key: "nccl_sweep_result", Value: pick + ": " + winner + "GBs vs active " + median + "GBs"},
		{Key: "nccl_swept_at", Value: stampedAt},
	}
}

// LegacyGuardError mirrors the nccl_bench_phase die when the legacy
// binaries drift from their verified digest while a staged build is
// being compared.
//
// Args: build is the measured build; benchBuild is the --candidate-build
// (or the stored candidate); savedDigest is nccl_verified_digest;
// digest is the measured fingerprint.
//
// Returns: "active legacy binaries differ from their verified digest;
// restore the verified binaries before comparing a staged build" when the
// guard fires, else "".
func LegacyGuardError(build, benchBuild, savedDigest, digest string) string {
	if build == "legacy" && benchBuild != "" && savedDigest != "" && savedDigest != digest {
		return "active legacy binaries differ from their verified digest; restore the verified binaries before comparing a staged build"
	}
	return ""
}

// acquireNCCLWorkLock creates and flocks $LOG_DIR/nccl-work.lock.
//
// Args: logDir is the log directory; exclusive controls wait vs
// non-blocking (always non-blocking here).
//
// Returns: the held file, or an error.
func acquireNCCLWorkLock(logDir string) (*os.File, error) {
	path := filepath.Join(logDir, "nccl-work.lock")
	if info, err := os.Lstat(logDir); err != nil {
		return nil, err
	} else if !info.IsDir() {
		return nil, fmt.Errorf("unsafe NCCL log directory: %s", logDir)
	}
	fd, err := syscall.Open(path, syscall.O_CREAT|syscall.O_APPEND|syscall.O_WRONLY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC|syscall.O_NONBLOCK, 0o600)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), path)
	if !ownedRegular(path) {
		_ = f.Close()
		return nil, fmt.Errorf("unsafe NCCL work lock")
	}
	opened, openErr := f.Stat()
	current, statErr := os.Lstat(path)
	if openErr != nil || statErr != nil || !os.SameFile(opened, current) {
		_ = f.Close()
		return nil, fmt.Errorf("NCCL work lock changed while opening it")
	}

	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("NCCL cleanup is in progress; retry after it finishes")
	}
	return f, nil
}

// releaseNCCLWorkLock releases the work lock.
func releaseNCCLWorkLock(f *os.File) {
	if f == nil {
		return
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	_ = f.Close()
}

// activateBuild publishes the activation state for a promoted build.
func activateBuild(r runner, tr *tx.Tx, ledger *state.Ledger, home, buildID, digest string) error {
	if !regexp.MustCompile(`^[a-f0-9]{64}$`).MatchString(digest) {
		return fmt.Errorf("missing verified NCCL build fingerprint")
	}
	var refs []string
	if buildID != "legacy" {
		_, _, root, err := SelectBuildPaths(buildID, home)
		if err != nil {
			return err
		}
		raw, err := os.ReadFile(filepath.Join(root, ".spark-manifest"))
		if err != nil {
			return err
		}
		manifest, err := nccl.ParseManifest(raw)
		if err != nil {
			return err
		}
		if manifest.ID != buildID || manifest.Digest != digest {
			return fmt.Errorf("NCCL manifest changed before activation")
		}
		refs = manifest.Refs
	}
	updates := ActivateUpdates(buildID, digest, refs)
	for _, u := range updates {
		if err := ledger.Set(u.Key, u.Value); err != nil {
			return err
		}
	}
	if tr != nil {
		if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
			return err
		}
	}
	return ledger.Publish("")
}
