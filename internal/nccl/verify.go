package nccl

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
)

// Manifest is the on-disk build manifest at <build>/.spark-manifest,
// written once by the original implementation's seal step and re-checked on every
// verify or inventory call. The shape is stable: a version-1 record
// binding the managed id to its source refs, commits, fingerprint
// and tree digest.
type Manifest struct {
	Version int      `json:"version"`
	ID      string   `json:"id"`
	Refs    []string `json:"refs"`
	Commits []string `json:"commits"`
	Digest  string   `json:"digest"`
	Tree    string   `json:"tree"`
}

// VerifyInput carries the explicit parameters that nccl_artifact reads
// from globals and state: the build id, the source and tests roots,
// the state-gated expected fingerprint, the ldd probe output, and the
// raw manifest bytes for managed builds. Keeping them explicit makes
// verification testable without hardware and keeps the port fail-closed:
// missing or mismatched artifacts are errors, never an implicit pass.
type VerifyInput struct {
	// BuildID is "legacy" for the in-place ~/src trees or a 32-hex run id
	// for a managed build under ~/.local/share/spark-pair-nccl/builds.
	BuildID string
	// NCCLSource is the NCCL repo root (NCCL_SRC).
	NCCLSource string
	// NCCLTestsSource is the nccl-tests repo root (NCCL_TESTS_SRC).
	NCCLTestsSource string
	// ExpectedDigest is the state value nccl_active_digest when the id is
	// the active build, or nccl_candidate_digest when it is the candidate,
	// or "" when the id is neither (the original implementation then skips the state check).
	ExpectedDigest string
	// LDOutput is the stdout of `ldd <binary>` run with LD_LIBRARY_PATH
	// pointing at the build's libdir, exactly as the original implementation captures it.
	// When empty the loader-binding check is skipped, so a full check
	// requires the caller to supply the probe.
	LDOutput string
	// ProbeLoader checks the resolved executable with the selected library
	// directory. A supplied probe must return a binding to that library.
	ProbeLoader func(binary, libDir string) (string, error)
	// ManifestBytes is the raw content of <build-root>/.spark-manifest.
	// Required for managed builds, ignored for legacy.
	ManifestBytes []byte
}

// VerifyResult is the typed verdict of a successful verification:
// the fingerprint that identifies the artifacts and the resolved
// literal library path the original implementation prints for the library op.
type VerifyResult struct {
	Fingerprint string
	Library     string
}

// buildIDPattern mirrors nccl_select_build: a managed id is 32 lowercase
// hex characters; anything else (except legacy) is rejected.
var buildIDPattern = regexp.MustCompile(`^[a-f0-9]{32}$`)

// libPattern mirrors the original implementation's lib name check.
var libPattern = regexp.MustCompile(`^libnccl\.so(?:\.[0-9]+)*$`)

// loaderPattern mirrors the original implementation's ldd line filter.
var loaderPattern = regexp.MustCompile(`(?m)^\s*libnccl\.so(?:\.[0-9]+)*\s+=>\s+(.+?)\s+\(0x[0-9a-fA-F]+\)\s*$`)

// digestPattern is the expected fingerprint / tree digest shape.
var digestPattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

// commitPattern mirrors the seal check for a git HEAD.
var commitPattern = regexp.MustCompile(`^(?:[a-f0-9]{40}|[a-f0-9]{64})$`)

// ParseManifest parses a .spark-manifest document. The caller supplies
// the raw bytes read from the build root; the parser only validates
// shape, not fingerprint agreement (that is the verifier's job).
//
// Args: data is the manifest file content.
//
// Returns: the manifest, or an error naming the invalid field.
func ParseManifest(data []byte) (Manifest, error) {
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: %w", err)
	}
	if m.Version != 1 {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: unsupported version %d", m.Version)
	}
	if !buildIDPattern.MatchString(m.ID) {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: invalid build id %q", m.ID)
	}
	if len(m.Refs) != 2 {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: want 2 refs, got %d", len(m.Refs))
	}
	for i, ref := range m.Refs {
		if ref == "" {
			return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: empty ref at %d", i)
		}
	}
	if len(m.Commits) != 2 {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: want 2 commits, got %d", len(m.Commits))
	}
	for i, commit := range m.Commits {
		if !commitPattern.MatchString(commit) {
			return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: invalid commit %q at %d", commit, i)
		}
	}
	if !digestPattern.MatchString(m.Digest) {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: invalid digest %q", m.Digest)
	}
	if !digestPattern.MatchString(m.Tree) {
		return Manifest{}, fmt.Errorf("nccl: verify: invalid NCCL manifest: invalid tree digest %q", m.Tree)
	}
	return m, nil
}

// Fingerprint computes the original implementation fingerprint: the SHA-256 of
// "<lib-digest>\n<binary-digest>\n" where each digest is the SHA-256
// of the resolved artifact file. The caller supplies the resolved
// paths; reading is bounded by 1 MiB chunks like the original implementation.
//
// Args: libPath and binaryPath are the resolved artifact files.
//
// Returns: the 64-hex fingerprint, or an error naming the unreadable path.
func Fingerprint(libPath, binaryPath string) (string, error) {
	libDigest, err := digestFile(libPath)
	if err != nil {
		return "", err
	}
	binDigest, err := digestFile(binaryPath)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "%s\n%s\n", libDigest, binDigest)
	return hex.EncodeToString(h.Sum(nil)), nil
}

// digestFile hashes a file using bounded memory.
func digestFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("nccl: verify: reading %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	buf := make([]byte, 1<<20)
	if _, err := io.CopyBuffer(h, f, buf); err != nil {
		return "", fmt.Errorf("nccl: verify: reading %s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// checkLoader mirrors the original implementation's ldd binding check: exactly one
// libnccl line, no "=> not found" marker, and the loaded path resolves
// to the provisioned library.
func checkLoader(loaderOutput, lib, binary string) error {
	if strings.Contains(loaderOutput, "=> not found") {
		return fmt.Errorf("nccl: verify: %s does not load %s", binary, lib)
	}
	matches := loaderPattern.FindAllStringSubmatch(loaderOutput, -1)
	if len(matches) != 1 {
		return fmt.Errorf("nccl: verify: %s does not load %s", binary, lib)
	}
	resolved, err := filepath.EvalSymlinks(matches[0][1])
	if err != nil {
		return fmt.Errorf("nccl: verify: %s does not load %s", binary, lib)
	}
	if resolved != lib {
		return fmt.Errorf("nccl: verify: %s does not load %s", binary, lib)
	}
	return nil
}

// BuildOwnerPrefix identifies the ownership record for a DGX NCCL build.
const BuildOwnerPrefix = "spark-pair-nccl-v1 "

// validateOwner mirrors the managed-build ownership guard: the build
// root is owned by the caller, not world-accessible, and carries the
// exact marker the seal/ reserve step wrote.
func validateOwner(root, buildID string) error {
	info, err := os.Lstat(root)
	if err != nil {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	// The original implementation compares the resolved root to the given root, which also
	// rejects symlinks upstream of <build>; mirror that here.
	if resolved, err := filepath.EvalSymlinks(root); err != nil || resolved != root {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	if info.Mode().Perm()&0o077 != 0 {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		if st.Uid != uint32(os.Getuid()) {
			return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
		}
	}
	marker := filepath.Join(root, ".spark-owner")
	mInfo, err := os.Lstat(marker)
	if err != nil {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	if !mInfo.Mode().IsRegular() {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	content, err := os.ReadFile(marker)
	if err != nil {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	// Accept the port's earlier ownership marker during upgrades.
	if string(content) != BuildOwnerPrefix+buildID+"\n" {
		return fmt.Errorf("nccl: verify: Unrecognized NCCL build directory: %s", root)
	}
	return nil
}

// VerifyBuild mirrors nccl_artifact verify / nccl_build_verify: it
// resolves the provisioned lib and binary, checks the loader binding
// when a probe is supplied, recomputes the fingerprint and compares
// it to the state-gated expected digest and to the manifest. Any
// mismatch or missing artifact is an error; verification is
// fail-closed and never mutates the build.
//
// Args: in carries the build id, source roots, expected digest,
// ldd probe output, and manifest bytes as explicit parameters.
//
// Returns: the typed verdict (fingerprint and resolved library) when
// every check passes, otherwise an error naming operation and value.
func VerifyBuild(in VerifyInput) (VerifyResult, error) {
	if in.BuildID != "legacy" && !buildIDPattern.MatchString(in.BuildID) {
		return VerifyResult{}, fmt.Errorf("nccl: verify: invalid build id %q", in.BuildID)
	}
	if in.NCCLSource == "" {
		return VerifyResult{}, fmt.Errorf("nccl: verify: missing NCCL source for build %q", in.BuildID)
	}
	if in.NCCLTestsSource == "" {
		return VerifyResult{}, fmt.Errorf("nccl: verify: missing NCCL tests source for build %q", in.BuildID)
	}
	var manifest Manifest
	if in.BuildID != "legacy" {
		if len(in.ManifestBytes) == 0 {
			return VerifyResult{}, fmt.Errorf("nccl: verify: Missing NCCL build manifest for %s", in.BuildID)
		}
		var err error
		manifest, err = ParseManifest(in.ManifestBytes)
		if err != nil {
			return VerifyResult{}, err
		}
		if manifest.ID != in.BuildID {
			return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL manifest mismatch for %s", in.BuildID)
		}
	}

	// Resolve the runtime artifacts: lib must live directly in
	// <src>/build/lib, binary directly in <tests>/build.
	libdir := filepath.Join(in.NCCLSource, "build", "lib")
	libdirInfo, err := os.Lstat(libdir)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", libdir)
	}
	if libdirInfo.Mode()&os.ModeSymlink != 0 || !libdirInfo.IsDir() {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", libdir)
	}
	libdirResolved, err := filepath.EvalSymlinks(libdir)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", libdir)
	}

	libCand := filepath.Join(libdir, "libnccl.so")
	lib, err := filepath.EvalSymlinks(libCand)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", libCand)
	}
	// lib parent must be the libdir, name must match libnccl.so[.n...].
	if filepath.Dir(lib) != libdirResolved {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", libCand)
	}
	if !libPattern.MatchString(filepath.Base(lib)) {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", lib)
	}
	libInfo, err := os.Stat(lib)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", lib)
	}
	if !libInfo.Mode().IsRegular() {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", lib)
	}
	// Binary must be directly under <tests>/build, be a regular
	// executable file.
	testsBuild := filepath.Join(in.NCCLTestsSource, "build")
	testsBuildInfo, err := os.Lstat(testsBuild)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", testsBuild)
	}
	if testsBuildInfo.Mode()&os.ModeSymlink != 0 || !testsBuildInfo.IsDir() {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", testsBuild)
	}
	testsBuildResolved, err := filepath.EvalSymlinks(testsBuild)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", testsBuild)
	}
	binCand := filepath.Join(testsBuild, "all_reduce_perf")
	binary, err := filepath.EvalSymlinks(binCand)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", binCand)
	}
	if filepath.Dir(binary) != testsBuildResolved {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", binCand)
	}
	binInfo, err := os.Stat(binary)
	if err != nil {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", binary)
	}
	if !binInfo.Mode().IsRegular() {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", binary)
	}
	if binInfo.Mode().Perm()&0o111 == 0 {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL artifact resolves outside the selected build or is unusable: %s", binary)
	}

	fingerprint, err := Fingerprint(lib, binary)
	if err != nil {
		return VerifyResult{}, err
	}

	if in.ExpectedDigest != "" && in.ExpectedDigest != fingerprint {
		return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL active/candidate fingerprint mismatch: expected %s, got %s", in.ExpectedDigest, fingerprint)
	}

	if in.BuildID != "legacy" {
		if manifest.Digest != fingerprint {
			return VerifyResult{}, fmt.Errorf("nccl: verify: NCCL manifest mismatch for %s", in.BuildID)
		}
		if err := validateOwner(filepath.Dir(in.NCCLSource), in.BuildID); err != nil {
			return VerifyResult{}, err
		}
	}
	loader := in.LDOutput
	if in.ProbeLoader != nil {
		loader, err = in.ProbeLoader(binary, libdirResolved)
		if err != nil {
			return VerifyResult{}, err
		}
	}
	if loader != "" || in.ProbeLoader != nil {
		if err := checkLoader(loader, lib, binary); err != nil {
			return VerifyResult{}, err
		}
	}

	return VerifyResult{Fingerprint: fingerprint, Library: lib}, nil
}

// VerifiedLibrary mirrors nccl_verified_library: it verifies the
// artifacts and yields the literal library path the original implementation prints.
// The verification is the same fail-closed check as VerifyBuild.
//
// Args: in is the same verification input as VerifyBuild.
//
// Returns: the resolved libnccl.so path after verification, or an error.
func VerifiedLibrary(in VerifyInput) (string, error) {
	result, err := VerifyBuild(in)
	if err != nil {
		return "", err
	}
	return result.Library, nil
}
