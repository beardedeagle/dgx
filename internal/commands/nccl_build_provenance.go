package commands

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
)

// ResolveSourceRef mirrors nccl_source_ref's precedence: explicit input,
// then state, then candidate state, then the legacy cache file, then the
// newest tag reported by the caller. The caller fetches the newest tag
// (git ls-remote ... | sort -V | tail -1); this function only picks and
// validates.
//
// Args: name is the oracle's $1 ("NCCL" or "nccl-tests"); explicit is
// DGX_NCCL_REF / DGX_NCCL_TESTS_REF; stateRef and candidateRef are
// the state lookups; cachedRef is the .spark-ref file content ("" when
// absent); remoteTag is the pre-fetched newest tag.
//
// Returns: the selected ref, or an error carrying the oracle's
// "Could not resolve <name> release; supply an explicit ref." text or a
// check-ref-format failure.
func ResolveSourceRef(name, explicit, stateRef, candidateRef, cachedRef, remoteTag string) (string, error) {
	ref := explicit
	if ref == "" {
		ref = stateRef
	}
	if ref == "" {
		ref = candidateRef
	}
	if ref == "" {
		ref = cachedRef
	}
	if ref == "" {
		ref = remoteTag
	}
	if ref == "" {
		return "", fmt.Errorf("Could not resolve %s release; supply an explicit ref.", name) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if !validRefFormat(ref) {
		return "", fmt.Errorf("invalid ref %q", ref)
	}
	return ref, nil
}

// validRefFormat mirrors `git check-ref-format refs/heads/<ref>`: ref
// must be a legal branch name. The checks are the git rules that matter
// for release tags and branch names; anything git would reject is
// rejected here.
//
// Args: ref is the candidate ref.
//
// Returns: true when the ref passes.
func validRefFormat(ref string) bool {
	if ref == "" || ref == "@" {
		return false
	}
	for _, r := range ref {
		if r <= 0x20 || r == 0x7f {
			return false
		}
		switch r {
		case ' ', '~', '^', ':', '?', '*', '[', '\\':
			return false
		}
	}
	if strings.Contains(ref, "..") || strings.Contains(ref, "//") || strings.Contains(ref, "@{") {
		return false
	}
	if strings.HasPrefix(ref, "/") || strings.HasSuffix(ref, "/") {
		return false
	}
	if strings.HasPrefix(ref, ".") || strings.HasSuffix(ref, ".") {
		return false
	}
	for _, part := range strings.Split(ref, "/") {
		if strings.HasPrefix(part, ".") || strings.HasSuffix(part, ".lock") {
			return false
		}
	}
	return true
}

// ParseLSRemoteTags mirrors the nccl_source_ref fallback pipeline:
// `git ls-remote --tags --refs "$url" | sed -n 's/^[^[:space:]]*[[:space:]]refs\/tags\///p' | sort -V | tail -1`.
//
// Args: output is the captured git ls-remote stdout.
//
// Returns: the newest tag, or "" when no tag line is present.
func ParseLSRemoteTags(output string) string {
	var tags []string
	for _, line := range strings.Split(output, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		if !strings.HasPrefix(fields[1], "refs/tags/") {
			continue
		}
		tag := strings.TrimPrefix(fields[1], "refs/tags/")
		if tag != "" {
			tags = append(tags, tag)
		}
	}
	if len(tags) == 0 {
		return ""
	}
	sort.Slice(tags, func(i, j int) bool { return versionLess(tags[i], tags[j]) })
	return tags[len(tags)-1]
}

// versionLess reports whether a sorts before b under `sort -V`
// (natural/version ordering): digit runs compare numerically, other runs
// compare literally, and a digit run sorts before a non-digit run.
func versionLess(a, b string) bool {
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		ca, cb := a[i], b[j]
		ai, bj := ca >= '0' && ca <= '9', cb >= '0' && cb <= '9'
		if ai && bj {
			si, sj := i, j
			for si < len(a) && a[si] >= '0' && a[si] <= '9' {
				si++
			}
			for sj < len(b) && b[sj] >= '0' && b[sj] <= '9' {
				sj++
			}
			na := strings.TrimLeft(a[i:si], "0")
			nb := strings.TrimLeft(b[j:sj], "0")
			if len(na) != len(nb) {
				return len(na) < len(nb)
			}
			if na != nb {
				return na < nb
			}
			i, j = si, sj
			continue
		}
		if ai != bj {
			return ai
		}
		if ca != cb {
			return ca < cb
		}
		i++
		j++
	}
	if len(a)-i != len(b)-j {
		return len(a)-i < len(b)-j
	}
	return false
}

// LibraryVersion extracts the dotted version suffix from a resolved
// libnccl path (libnccl.so.2 -> "2", libnccl.so.2.32.7 -> "2.32.7").
//
// Args: resolved is the evaluated symlink target.
//
// Returns: the version suffix, or "" when the name does not match.
func LibraryVersion(resolved string) string {
	base := filepath.Base(resolved)
	if !ncclLibVersionPattern.MatchString(base) {
		return ""
	}
	if !strings.Contains(base, ".") {
		return ""
	}
	return strings.TrimPrefix(base, "libnccl.so")
}

// InstalledVersion mirrors nccl_rank_evidence's version block: legacy
// builds report the git commit and .spark-ref per source, managed builds
// report the manifest refs/commits.
//
// Args: buildID is "legacy" or a 32-hex id; manifestBytes is the raw
// .spark-manifest content (managed only); legacyCommits maps "nccl" /
// "nccl-tests" to the git rev-parse output; legacyRefs maps them to the
// .spark-ref content.
//
// Returns: the refs and commits, or an error naming the failure.
type InstalledVersion struct {
	Refs    []string
	Commits []string
}

// DeriveInstalledVersion assembles the installed version record.
//
// Args: buildID, manifestBytes, legacyCommits, legacyRefs as above.
//
// Returns: the version record, or an error.
func DeriveInstalledVersion(buildID string, manifestBytes []byte, legacyCommits, legacyRefs map[string]string) (InstalledVersion, error) {
	if buildID == "legacy" {
		commit := func(k string) string {
			if legacyCommits == nil {
				return "unknown"
			}
			if v, ok := legacyCommits[k]; ok && v != "" {
				return v
			}
			return "unknown"
		}
		return InstalledVersion{
			Refs:    []string{"nccl", "nccl-tests"},
			Commits: []string{commit("nccl"), commit("nccl-tests")},
		}, nil
	}
	manifest, err := nccl.ParseManifest(manifestBytes)
	if err != nil {
		return InstalledVersion{}, err
	}
	return InstalledVersion{Refs: manifest.Refs, Commits: manifest.Commits}, nil
}

// BuildVerifyInput assembles nccl.VerifyInput for one build id from the
// ledger, home, and probed bytes, mirroring nccl_artifact's inputs.
//
// Args: buildID is the selected build; ledger is the state ledger; home
// is $HOME; ldOutput is the ldd probe output; manifestBytes is the raw
// .spark-manifest (managed only).
//
// Returns: the verification input, or an error naming the invalid id.
func BuildVerifyInput(buildID string, ledger *state.Ledger, home, ldOutput string, manifestBytes []byte) (nccl.VerifyInput, error) {
	if buildID != "legacy" && !ncclBuildIDPattern.MatchString(buildID) {
		return nccl.VerifyInput{}, fmt.Errorf("Invalid active NCCL build ID.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	ncclSource, testsSource, _, err := SelectBuildPaths(buildID, home)
	if err != nil {
		return nccl.VerifyInput{}, err
	}
	return nccl.VerifyInput{
		BuildID:         buildID,
		NCCLSource:      ncclSource,
		NCCLTestsSource: testsSource,
		ExpectedDigest:  ExpectedDigestFor(buildID, ledger),
		LDOutput:        ldOutput,
		ManifestBytes:   manifestBytes,
	}, nil
}

// sealBuild writes the build manifest and returns the fingerprint.
//
// Args: r is the host seam; id is the staged run id; root is the build
// root; ncclSource and testsSource are the repo roots; ncclRef and testsRef
// are the selected refs.
//
// Returns: the fingerprint, or an error.
func sealBuild(r runner, id, root, ncclSource, testsSource, ncclRef, testsRef string) (string, error) {
	libPath := filepath.Join(ncclSource, "build", "lib", "libnccl.so")
	if _, err := os.Stat(libPath); err != nil {
		return "", fmt.Errorf("nccl: seal: missing library %s: %w", libPath, err)
	}
	binPath := filepath.Join(testsSource, "build", "all_reduce_perf")
	if _, err := os.Stat(binPath); err != nil {
		return "", fmt.Errorf("nccl: seal: missing test binary %s: %w", binPath, err)
	}
	libResolved, err := filepath.EvalSymlinks(libPath)
	if err != nil {
		libResolved = libPath
	}
	binResolved, err := filepath.EvalSymlinks(binPath)
	if err != nil {
		binResolved = binPath
	}
	fingerprint, err := nccl.Fingerprint(libResolved, binResolved)
	if err != nil {
		return "", fmt.Errorf("nccl: seal: fingerprint: %w", err)
	}
	commit := func(src string) (string, error) {
		out, _, code, perr := r.localRun("git", []string{"-C", src, "rev-parse", "HEAD"}, nil, nil)
		if perr != nil || code != 0 {
			return "", fmt.Errorf("nccl: seal: git %s: %v", src, perr)
		}
		s := strings.TrimSpace(out)
		if len(s) != 40 && len(s) != 64 {
			return "", fmt.Errorf("nccl: seal: git %s: invalid commit %q", src, s)
		}
		return s, nil
	}
	c1, err := commit(ncclSource)
	if err != nil {
		return "", err
	}
	c2, err := commit(testsSource)
	if err != nil {
		return "", err
	}
	tree, err := treeDigest(root)
	if err != nil {
		return "", err
	}
	manifest := nccl.Manifest{Version: 1, ID: id, Refs: []string{ncclRef, testsRef}, Commits: []string{c1, c2}, Digest: fingerprint, Tree: tree}
	raw, err := json.Marshal(manifest)
	if err != nil {
		return "", fmt.Errorf("nccl: seal: %w", err)
	}
	if err := atomic.Publish(filepath.Join(root, ".spark-manifest"), raw, ""); err != nil {
		return "", fmt.Errorf("nccl: seal: manifest: %w", err)
	}
	// Verify the newly sealed build before publishing.
	ledger, err := ledgerFromPath(statePath())
	if err != nil {
		return "", err
	}
	if _, verr := verifyNCCLArtifacts(r, os.Getenv("HOME"), id, ledger, true); verr != nil {
		return "", fmt.Errorf("nccl: seal: verify: %w", verr)
	}
	return fingerprint, nil
}

// buildIdentity renders the reuse identity for one build.
func buildIdentity(home, id string) (string, error) {
	if id == "" || id == "legacy" {
		return "", fmt.Errorf("nccl: identity: legacy")
	}
	_, _, root, err := SelectBuildPaths(id, home)
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(filepath.Join(root, ".spark-manifest"))
	if err != nil {
		return "", err
	}
	m, err := nccl.ParseManifest(raw)
	if err != nil {
		return "", err
	}
	enc, _ := json.Marshal([]any{m.Refs, m.Commits, m.Digest})
	h := sha256.Sum256(enc)
	return hex.EncodeToString(h[:]), nil
}

// treeDigest hashes file names, types, sizes, and symlink targets.
func treeDigest(root string) (string, error) {
	h := sha256.New()
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(root, path)
		if rel == ".spark-manifest" || rel == "." {
			return nil
		}
		var kind string
		if info.Mode()&os.ModeSymlink != 0 {
			target, err := os.Readlink(path)
			if err != nil {
				return err
			}
			kind = "link:" + target
		} else if info.Mode().IsRegular() {
			kind = "file:" + strconv.FormatInt(info.Size(), 10)
		} else if info.IsDir() {
			kind = "dir"
		} else {
			return fmt.Errorf("nccl: tree: unexpected file type: %s", path)
		}
		_, _ = h.Write([]byte(rel))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(kind))
		_, _ = h.Write([]byte{0})
		return nil
	})
	if err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func verifyNCCLArtifacts(r runner, home, id string, ledger *state.Ledger, inventory bool) (nccl.VerifyResult, error) {
	_, _, root, err := SelectBuildPaths(id, home)
	if err != nil {
		return nccl.VerifyResult{}, err
	}
	var raw []byte
	if root != "" {
		path := filepath.Join(root, ".spark-manifest")
		info, err := os.Lstat(path)
		if err != nil || !info.Mode().IsRegular() {
			return nccl.VerifyResult{}, fmt.Errorf("missing or unsafe NCCL build manifest for %s", id)
		}
		raw, err = os.ReadFile(path)
		if err != nil {
			return nccl.VerifyResult{}, err
		}
	}
	in, err := BuildVerifyInput(id, ledger, home, "", raw)
	if err != nil {
		return nccl.VerifyResult{}, err
	}
	in.ProbeLoader = func(binary, libDir string) (string, error) {
		path := libDir
		if inherited := os.Getenv("LD_LIBRARY_PATH"); inherited != "" {
			path += ":" + inherited
		}
		out, stderr, code, err := r.localRun("ldd", []string{binary}, map[string]string{"LC_ALL": "C", "LD_LIBRARY_PATH": path}, nil)
		if err != nil || code != 0 {
			return "", fmt.Errorf("NCCL loader check for %s (exit %d): %s %v", binary, code, trimmedErr(stderr), err)
		}
		return out, nil
	}
	result, err := nccl.VerifyBuild(in)
	if err != nil {
		return nccl.VerifyResult{}, err
	}
	if inventory && root != "" {
		manifest, err := nccl.ParseManifest(raw)
		if err != nil {
			return nccl.VerifyResult{}, err
		}
		actual, err := treeDigest(root)
		if err != nil {
			return nccl.VerifyResult{}, err
		}
		if actual != manifest.Tree {
			return nccl.VerifyResult{}, fmt.Errorf("NCCL build inventory changed: %s", root)
		}
	}
	return result, nil
}
