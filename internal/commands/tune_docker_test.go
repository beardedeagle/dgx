package commands

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tx"
)

func TestPurgeRestoresFirstDockerConfig(t *testing.T) {
	const path = sysctl.DockerDaemonPath
	for _, tc := range []struct {
		name, original string
	}{
		{"existing", "{\"debug\":true}\n"},
		{"absent", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("DGX_RUN_ID", "")
			t.Cleanup(func() { tx.HeldTx().Release() })
			logDir := tx.LogDirFor(os.Getenv("HOME"))
			baseline := filepath.Join(logDir, "baseline-docker")
			f := dockerFake()
			f.stats = map[string]statInfo{}
			f.reads = map[string][]byte{}
			if tc.original != "" {
				f.stats[path] = statInfo{kind: "file", mode: 0o640}
				f.reads[path] = []byte(tc.original)
			}
			r := dockerConfigRunner{f}
			var out, stderr bytes.Buffer
			for range 2 {
				if code := tuneDocker(r, &out, &stderr); code != 0 {
					t.Fatalf("tune-docker exited %d: %s", code, &stderr)
				}
				tr := tx.HeldTx()
				if err := tr.Accept(); err != nil {
					t.Fatal(err)
				}
				if err := tr.CleanupAccepted(); err != nil {
					t.Fatal(err)
				}
				tr.Release()
			}
			if tuned := string(f.reads[path]); tuned == "" || tuned == tc.original {
				t.Fatalf("tune-docker did not change the config: %q", tuned)
			}

			failRemoval := tc.original == ""
			restarts := 0
			run := f.runFn
			f.runFn = func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
				if name == "sudo" && slices.Equal(args, []string{"rm", "-f", "--", path}) {
					if failRemoval {
						return "", "fixture removal denied", 1, nil
					}
					delete(f.stats, path)
					delete(f.reads, path)
				}
				if name == "sudo" && len(args) == 4 && slices.Equal(args[1:], []string{"_service-control", "restart", "docker"}) {
					restarts++
				}
				return run(name, args, env, stdin)
			}
			if failRemoval {
				if code := purgeConfig(r, &out, &stderr); code == 0 || !strings.Contains(stderr.String(), "fixture removal denied") || restarts != 0 {
					t.Fatalf("purge after failed removal exited %d, restarted Docker %d times, stderr: %s", code, restarts, &stderr)
				}
				if _, err := os.Stat(baseline); err != nil {
					t.Fatalf("failed purge lost its baseline: %v", err)
				}
				failRemoval = false
				stderr.Reset()
			}
			if code := purgeConfig(r, &out, &stderr); code != 0 || restarts != 1 {
				t.Fatalf("purge exited %d, restarted Docker %d times, stderr: %s", code, restarts, &stderr)
			}
			if got, exists := f.reads[path]; string(got) != tc.original || exists != (tc.original != "") {
				t.Fatalf("purge left config %q (exists %t), want %q", got, exists, tc.original)
			}
			if tc.original != "" && f.stats[path].mode != 0o640 {
				t.Fatalf("purge restored mode %#o, want 0640", f.stats[path].mode)
			}
			if _, err := os.Stat(baseline); !os.IsNotExist(err) {
				t.Fatalf("successful purge kept its baseline: %v", err)
			}
		})
	}
}

type dockerConfigRunner struct{ *fakeRunner }

func (r dockerConfigRunner) writeTarget(path string, content []byte, mode os.FileMode, elevated bool) error {
	if err := r.fakeRunner.writeTarget(path, content, mode, elevated); err != nil {
		return err
	}
	if path == sysctl.DockerDaemonPath {
		r.stats[path] = statInfo{kind: "file", mode: int(mode)}
		r.reads[path] = bytes.Clone(content)
	}
	return nil
}
