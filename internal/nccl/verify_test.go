package nccl

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Fixture provenance: captured read-only from sync-spark-1 on 2026-12-02.
// - State file ~/.spark-pair-state: nccl_verified_build=legacy,
//   nccl_verified_digest=f8408b75784f12b7b373330d82f6a7c0e73b50f70779eb2f0924eeee11ef7dee,
//   nccl_active_digest same value.
// - Source roots: ~/src/nccl, ~/src/nccl-tests (legacy, per nccl_select_build).
// - Lib: ~/src/nccl/build/lib/libnccl.so -> libnccl.so.2 -> libnccl.so.2.32.7
//   (resolved lib path used by nccl_verified_library).
// - Binary: ~/src/nccl-tests/build/all_reduce_perf (executable, directly
//   under <tests>/build).
// - ldd probe: "libnccl.so.2 => /home/beardedeagle/src/nccl/build/lib/libnccl.so.2 (0x...)"
//   with LD_LIBRARY_PATH=<src>/build/lib, exactly as nccl_artifact runs it.
// - Manifest bytes below are synthetic but byte-shape-identical to what
//   the original implementation's seal step writes (dict(version=1, id, refs, commits,
//   digest, tree) via json.dump in nccl_artifact), since the live Spark
//   hosts only the legacy build (no .spark-manifest exists to copy).

const liveDigest = "f8408b75784f12b7b373330d82f6a7c0e73b50f70779eb2f0924eeee11ef7dee"

// lddOutput builds a synthetic ldd stdout that binds the binary to the
// given resolved library, matching the live line shape.
func lddOutput(lib, binary string) string {
	// The ldd line lists the symlink name (libnccl.so.2) but the
	// resolution check follows it to the versioned file.
	loader := filepath.Join(filepath.Dir(lib), "libnccl.so.2")
	return fmt.Sprintf("\tlibnccl.so.2 => %s (0x00007f0000000000)\n\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000001000)\n", loader)
}

func verifyWrite(t *testing.T, path string, data []byte, perm os.FileMode) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, data, perm); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// makeLegacyTree creates tmp source layout: <tmp>/nccl/build/lib and
// <tmp>/nccl-tests/build with real files and the symlink chain the
// original implementation expects, returning resolved lib/binary paths and file digests.
func makeLegacyTree(t *testing.T) (src, tests, lib, binary string) {
	t.Helper()
	root := t.TempDir()
	src = filepath.Join(root, "nccl")
	tests = filepath.Join(root, "nccl-tests")
	libdir := filepath.Join(src, "build", "lib")
	testsBuild := filepath.Join(tests, "build")
	if err := os.MkdirAll(libdir, 0o755); err != nil {
		t.Fatalf("mkdir libdir: %v", err)
	}
	if err := os.MkdirAll(testsBuild, 0o755); err != nil {
		t.Fatalf("mkdir testsBuild: %v", err)
	}
	// Real library file and its symlink chain (libnccl.so -> .2 -> .2.1).
	libData := []byte("fake libnccl payload for verification")
	versioned := filepath.Join(libdir, "libnccl.so.2.1")
	verifyWrite(t, versioned, libData, 0o755)
	if err := os.Symlink("libnccl.so.2.1", filepath.Join(libdir, "libnccl.so.2")); err != nil {
		t.Fatalf("symlink libnccl.so.2: %v", err)
	}
	if err := os.Symlink("libnccl.so.2", filepath.Join(libdir, "libnccl.so")); err != nil {
		t.Fatalf("symlink libnccl.so: %v", err)
	}
	// Binary.
	binData := []byte("fake all_reduce_perf payload")
	binary = filepath.Join(testsBuild, "all_reduce_perf")
	verifyWrite(t, binary, binData, 0o755)
	// Resolve lib like the original implementation does.
	resolved, err := filepath.EvalSymlinks(filepath.Join(libdir, "libnccl.so"))
	if err != nil {
		t.Fatalf("eval lib: %v", err)
	}
	lib = resolved
	return src, tests, lib, binary
}

func fingerprintFor(t *testing.T, lib, binary string) string {
	t.Helper()
	fp, err := Fingerprint(lib, binary)
	if err != nil {
		t.Fatalf("Fingerprint: %v", err)
	}
	return fp
}

func TestParseManifestValid(t *testing.T) {
	// Shape matches the original implementation seal record serialized by json.dump:
	// {"version": 1, "id": "...", "refs": [...], "commits": [...], "digest": "...", "tree": "..."}
	id := strings.Repeat("a", 32)
	commit := strings.Repeat("b", 40)
	manifest := Manifest{
		Version: 1,
		ID:      id,
		Refs:    []string{"v2.32.7", "v0.6.5"},
		Commits: []string{commit, string([]byte(commit))},
		Digest:  strings.Repeat("c", 64),
		Tree:    strings.Repeat("d", 64),
	}
	data, _ := json.Marshal(manifest)
	got, err := ParseManifest(data)
	if err != nil {
		t.Fatalf("ParseManifest: %v (data=%s)", err, data)
	}
	if got.ID != id || got.Digest != manifest.Digest || got.Tree != manifest.Tree {
		t.Errorf("ParseManifest = %+v, want id %s digest %s", got, id, manifest.Digest)
	}
	// Re-marshal order does not matter; the parser must accept any field order.
	// Use a hand-written JSON with different order.
	raw := []byte(fmt.Sprintf(`{"tree":%q,"digest":%q,"commits":[%q,%q],"refs":[%q,%q],"id":%q,"version":1}`,
		manifest.Tree, manifest.Digest, manifest.Commits[0], manifest.Commits[1], manifest.Refs[0], manifest.Refs[1], id))
	if _, err := ParseManifest(raw); err != nil {
		t.Errorf("ParseManifest reordered: %v", err)
	}
}

func TestParseManifestInvalid(t *testing.T) {
	cases := map[string][]byte{
		"not-json":     []byte("{not json"),
		"empty":        []byte(""),
		"bad-version":  []byte(fmt.Sprintf(`{"version":2,"id":%q,"refs":["a","b"],"commits":[%q,%q],"digest":%q,"tree":%q}`, strings.Repeat("a", 32), strings.Repeat("b", 40), strings.Repeat("b", 40), strings.Repeat("c", 64), strings.Repeat("d", 64))),
		"bad-id":       []byte(fmt.Sprintf(`{"version":1,"id":"not-hex","refs":["a","b"],"commits":[%q,%q],"digest":%q,"tree":%q}`, strings.Repeat("b", 40), strings.Repeat("b", 40), strings.Repeat("c", 64), strings.Repeat("d", 64))),
		"short-refs":   []byte(fmt.Sprintf(`{"version":1,"id":%q,"refs":["a"],"commits":[%q,%q],"digest":%q,"tree":%q}`, strings.Repeat("a", 32), strings.Repeat("b", 40), strings.Repeat("b", 40), strings.Repeat("c", 64), strings.Repeat("d", 64))),
		"bad-commit":   []byte(fmt.Sprintf(`{"version":1,"id":%q,"refs":["a","b"],"commits":["not-hex","%s"],"digest":%q,"tree":%q}`, strings.Repeat("a", 32), strings.Repeat("b", 40), strings.Repeat("c", 64), strings.Repeat("d", 64))),
		"bad-digest":   []byte(fmt.Sprintf(`{"version":1,"id":%q,"refs":["a","b"],"commits":[%q,%q],"digest":"xyz","tree":%q}`, strings.Repeat("a", 32), strings.Repeat("b", 40), strings.Repeat("b", 40), strings.Repeat("d", 64))),
		"missing-tree": []byte(fmt.Sprintf(`{"version":1,"id":%q,"refs":["a","b"],"commits":[%q,%q],"digest":%q}`, strings.Repeat("a", 32), strings.Repeat("b", 40), strings.Repeat("b", 40), strings.Repeat("c", 64))),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseManifest(data); err == nil {
				t.Fatalf("ParseManifest(%s) = nil error, want rejection for %q", name, data)
			} else if !strings.HasPrefix(err.Error(), "nccl: verify:") {
				t.Errorf("error %q must be prefixed nccl: verify:", err)
			}
		})
	}
}

func TestVerifyLegacy(t *testing.T) {
	src, tests, lib, binary := makeLegacyTree(t)
	fp := fingerprintFor(t, lib, binary)
	in := VerifyInput{
		BuildID:         "legacy",
		NCCLSource:      src,
		NCCLTestsSource: tests,
		ExpectedDigest:  fp,
		LDOutput:        lddOutput(lib, binary),
	}
	got, err := VerifyBuild(in)
	if err != nil {
		t.Fatalf("VerifyBuild: %v", err)
	}
	if got.Fingerprint != fp {
		t.Errorf("Fingerprint = %s, want %s", got.Fingerprint, fp)
	}
	if got.Library != lib {
		t.Errorf("Library = %s, want resolved %s", got.Library, lib)
	}
	// VerifiedLibrary is the same check, returning the library path.
	if libPath, err := VerifiedLibrary(in); err != nil || libPath != lib {
		t.Errorf("VerifiedLibrary = %q, %v, want %q", libPath, err, lib)
	}
}

func TestVerifyLegacyWithoutExpectedAndLD(t *testing.T) {
	// The original implementation skips the fingerprint check when the id is neither
	// active nor candidate (expected == ""), and our loader check is
	// optional when the caller omits the probe. The artifacts must
	// still be present and usable.
	src, tests, lib, _ := makeLegacyTree(t)
	fp := fingerprintFor(t, lib, mustBinary(t, tests))
	in := VerifyInput{BuildID: "legacy", NCCLSource: src, NCCLTestsSource: tests}
	got, err := VerifyBuild(in)
	if err != nil {
		t.Fatalf("VerifyBuild without expected/LD: %v", err)
	}
	if got.Fingerprint != fp {
		t.Errorf("Fingerprint = %s, want %s", got.Fingerprint, fp)
	}
}

func mustBinary(t *testing.T, tests string) string {
	t.Helper()
	return filepath.Join(tests, "build", "all_reduce_perf")
}

func TestVerifyLegacyFingerprintMismatch(t *testing.T) {
	src, tests, lib, binary := makeLegacyTree(t)
	in := VerifyInput{
		BuildID:         "legacy",
		NCCLSource:      src,
		NCCLTestsSource: tests,
		ExpectedDigest:  liveDigest, // live spark-1 fingerprint, deliberately mismatched to this fixture
		LDOutput:        lddOutput(lib, binary),
	}
	_, err := VerifyBuild(in)
	if err == nil {
		t.Fatal("VerifyBuild with wrong expected = nil error, want mismatch")
	}
	if !strings.Contains(err.Error(), "fingerprint mismatch") {
		t.Errorf("error = %q, want fingerprint mismatch", err)
	}
	if !strings.HasPrefix(err.Error(), "nccl: verify:") {
		t.Errorf("error %q must be prefixed nccl: verify:", err)
	}
}

func TestVerifyLegacyMissingArtifact(t *testing.T) {
	src, tests, _, binary := makeLegacyTree(t)
	// Remove the resolved lib file: the symlink chain dangles.
	libdir := filepath.Join(src, "build", "lib")
	if err := os.Remove(filepath.Join(libdir, "libnccl.so.2.1")); err != nil {
		t.Fatal(err)
	}
	in := VerifyInput{BuildID: "legacy", NCCLSource: src, NCCLTestsSource: tests, LDOutput: lddOutput(filepath.Join(libdir, "libnccl.so.2"), binary)}
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("VerifyBuild with missing lib = nil error, want rejection")
	} else if !strings.HasPrefix(err.Error(), "nccl: verify:") {
		t.Errorf("error %q must be prefixed nccl: verify:", err)
	}
}

func TestVerifyLegacyLoaderNotFound(t *testing.T) {
	src, tests, lib, binary := makeLegacyTree(t)
	fp := fingerprintFor(t, lib, binary)
	loader := "\tlibnccl.so.2 => not found\n\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000001000)\n"
	in := VerifyInput{BuildID: "legacy", NCCLSource: src, NCCLTestsSource: tests, ExpectedDigest: fp, LDOutput: loader}
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("VerifyBuild with not-found loader = nil error")
	}
	// Missing the libnccl line entirely also fails.
	loader2 := "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000001000)\n"
	in.LDOutput = loader2
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("VerifyBuild with missing libnccl line = nil error")
	}
}

func TestVerifyInvalidBuildID(t *testing.T) {
	src, tests, lib, binary := makeLegacyTree(t)
	fp := fingerprintFor(t, lib, binary)
	in := VerifyInput{BuildID: "not-a-build-id", NCCLSource: src, NCCLTestsSource: tests, ExpectedDigest: fp, LDOutput: lddOutput(lib, binary)}
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("invalid build id = nil error")
	} else if !strings.Contains(err.Error(), "invalid build id") {
		t.Errorf("error %q should name invalid build id", err)
	}
}

func TestVerifyManaged(t *testing.T) {
	// Build a managed layout under a 700 build root with owner marker.
	// The original implementation rejects roots whose resolved path differs (upstream
	// symlinks), so the fixture root must be resolved first.
	id := strings.Repeat("a", 32)
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(root, 0o700); err != nil {
		t.Fatal(err)
	}
	// Create <root>/nccl/... and <root>/nccl-tests/...
	src := filepath.Join(root, "nccl")
	tests := filepath.Join(root, "nccl-tests")
	libdir := filepath.Join(src, "build", "lib")
	testsBuild := filepath.Join(tests, "build")
	if err := os.MkdirAll(libdir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(testsBuild, 0o755); err != nil {
		t.Fatal(err)
	}
	libData := []byte("managed lib payload")
	versioned := filepath.Join(libdir, "libnccl.so.2.1")
	verifyWrite(t, versioned, libData, 0o755)
	if err := os.Symlink("libnccl.so.2.1", filepath.Join(libdir, "libnccl.so.2")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("libnccl.so.2", filepath.Join(libdir, "libnccl.so")); err != nil {
		t.Fatal(err)
	}
	binData := []byte("managed all_reduce_perf payload")
	binary := filepath.Join(testsBuild, "all_reduce_perf")
	verifyWrite(t, binary, binData, 0o755)
	libResolved, _ := filepath.EvalSymlinks(filepath.Join(libdir, "libnccl.so"))
	fp := fingerprintFor(t, libResolved, binary)
	// Owner marker.
	if err := os.WriteFile(filepath.Join(root, ".spark-owner"), []byte("dgx-nccl-v1 "+id+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Manifest shape identical to the original implementation seal record.
	commit := strings.Repeat("e", 40)
	manifest := Manifest{
		Version: 1,
		ID:      id,
		Refs:    []string{"v2.32.7", "v0.6.5"},
		Commits: []string{commit, string(commit)},
		Digest:  fp,
		Tree:    strings.Repeat("f", 64),
	}
	manifestBytes, _ := json.Marshal(manifest)
	in := VerifyInput{
		BuildID:         id,
		NCCLSource:      src,
		NCCLTestsSource: tests,
		ExpectedDigest:  fp,
		LDOutput:        lddOutput(libResolved, binary),
		ManifestBytes:   manifestBytes,
	}
	got, err := VerifyBuild(in)
	if err != nil {
		t.Fatalf("VerifyBuild managed: %v", err)
	}
	if got.Fingerprint != fp || got.Library != libResolved {
		t.Errorf("got %+v, want fingerprint %s lib %s", got, fp, libResolved)
	}
}

func TestVerifyManagedMissingManifest(t *testing.T) {
	id := strings.Repeat("a", 32)
	src, tests, lib, binary := makeLegacyTree(t)
	// Move to managed layout by pretending src is under a root with owner.
	// Simpler: reuse legacy tree but claim a managed id without manifest.
	in := VerifyInput{
		BuildID:         id,
		NCCLSource:      src,
		NCCLTestsSource: tests,
		ExpectedDigest:  fingerprintFor(t, lib, binary),
		LDOutput:        lddOutput(lib, binary),
		ManifestBytes:   nil,
	}
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("managed without manifest = nil error")
	} else if !strings.Contains(err.Error(), "Missing NCCL build manifest") {
		t.Errorf("error %q should name missing manifest", err)
	}
}

func TestVerifyManagedManifestMismatch(t *testing.T) {
	id := strings.Repeat("a", 32)
	root := t.TempDir()
	_ = os.Chmod(root, 0o700)
	src := filepath.Join(root, "nccl")
	tests := filepath.Join(root, "nccl-tests")
	libdir := filepath.Join(src, "build", "lib")
	testsBuild := filepath.Join(tests, "build")
	_ = os.MkdirAll(libdir, 0o755)
	_ = os.MkdirAll(testsBuild, 0o755)
	verifyWrite(t, filepath.Join(libdir, "libnccl.so.2.1"), []byte("x"), 0o755)
	_ = os.Symlink("libnccl.so.2.1", filepath.Join(libdir, "libnccl.so.2"))
	_ = os.Symlink("libnccl.so.2", filepath.Join(libdir, "libnccl.so"))
	binary := filepath.Join(testsBuild, "all_reduce_perf")
	verifyWrite(t, binary, []byte("y"), 0o755)
	libResolved, _ := filepath.EvalSymlinks(filepath.Join(libdir, "libnccl.so"))
	fp := fingerprintFor(t, libResolved, binary)
	_ = os.WriteFile(filepath.Join(root, ".spark-owner"), []byte("dgx-nccl-v1 "+id+"\n"), 0o644)
	// Manifest digest differs from fingerprint.
	badManifest := Manifest{Version: 1, ID: id, Refs: []string{"a", "b"}, Commits: []string{strings.Repeat("e", 40), strings.Repeat("e", 40)}, Digest: strings.Repeat("0", 64), Tree: strings.Repeat("f", 64)}
	badBytes, _ := json.Marshal(badManifest)
	in := VerifyInput{BuildID: id, NCCLSource: src, NCCLTestsSource: tests, ExpectedDigest: fp, LDOutput: lddOutput(libResolved, binary), ManifestBytes: badBytes}
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("manifest digest mismatch = nil error")
	} else if !strings.Contains(err.Error(), "manifest mismatch") {
		t.Errorf("error %q should name manifest mismatch", err)
	}
	// Also, a wrong id in the manifest is a mismatch, not a parse success.
	badManifest.Digest = fp
	badManifest.ID = strings.Repeat("b", 32) // parse is still valid but id mismatch
	badBytes, _ = json.Marshal(badManifest)
	in.ManifestBytes = badBytes
	if _, err := VerifyBuild(in); err == nil {
		t.Fatal("manifest id mismatch = nil error")
	}
}

func TestValidateOwnerBothGenerations(t *testing.T) {
	id := strings.Repeat("a", 32)
	for _, token := range []string{"dgx-nccl-v1", "spark-pair-nccl-v1"} {
		root, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(root, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, ".spark-owner"), []byte(token+" "+id+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := validateOwner(root, id); err != nil {
			t.Errorf("validateOwner with %q stamp: %v", token, err)
		}
	}
}

func TestFingerprintDeterministic(t *testing.T) {
	// Fingerprint must be sha256(libDigest\nbinDigest\n), exactly as the
	// original implementation computes it. Use known file contents to anchor the value.
	src, tests, lib, binary := makeLegacyTree(t)
	_ = src
	_ = tests
	// lib content is "fake libnccl payload for verification", binary is
	// "fake all_reduce_perf payload" from makeLegacyTree.
	libDigest := sha256.Sum256([]byte("fake libnccl payload for verification"))
	binDigest := sha256.Sum256([]byte("fake all_reduce_perf payload"))
	want := sha256.Sum256([]byte(hex.EncodeToString(libDigest[:]) + "\n" + hex.EncodeToString(binDigest[:]) + "\n"))
	got := fingerprintFor(t, lib, binary)
	if got != hex.EncodeToString(want[:]) {
		t.Errorf("Fingerprint = %s, want %s", got, hex.EncodeToString(want[:]))
	}
}
