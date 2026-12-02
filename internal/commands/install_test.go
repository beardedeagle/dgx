package commands

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/beardedeagle/dgx/internal/deps"
)

// runInstall runs installDeps against a fresh HOME with the install mutex
// reset, restoring both after the test.
func runInstall(t *testing.T, f *fakeRunner, args ...string) (int, string, string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	defer func() {
		if installHeld != nil {
			unlockInstallDeps(installHeld)
		}
	}()
	var out, serr bytes.Buffer
	code := installDeps(f, args, &out, &serr)
	return code, out.String(), serr.String()
}

func TestInstallDepsArgc(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{"apt-get": true, "dpkg-query": true}}
	code, _, serr := runInstall(t, f, "extra")
	if code != 1 {
		t.Errorf("code = %d, want 1", code)
	}
	if serr != "Error: usage: install-deps (installs packages on this host)\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.calls) != 0 {
		t.Errorf("runner calls = %d, want none before argc guard", len(f.calls))
	}
}

func TestInstallDepsRoot(t *testing.T) {
	f := &fakeRunner{isRootVal: true, look: map[string]bool{"apt-get": true, "dpkg-query": true}}
	code, _, serr := runInstall(t, f)
	if code != 1 {
		t.Errorf("code = %d, want 1", code)
	}
	if serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestInstallDepsToolsMissing(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{"apt-get": false, "dpkg-query": true}}
	code, _, serr := runInstall(t, f)
	if code != 1 {
		t.Errorf("code = %d, want 1", code)
	}
	if serr != "Error: install-deps requires APT and dpkg.\n" {
		t.Errorf("stderr = %q", serr)
	}
	f = &fakeRunner{look: map[string]bool{"apt-get": true, "dpkg-query": false}}
	code, _, serr = runInstall(t, f)
	if code != 1 || serr != "Error: install-deps requires APT and dpkg.\n" {
		t.Errorf("dpkg-missing: code %d stderr %q", code, serr)
	}
}

// dpkgAllInstalled makes every dpkg-query probe report installed.
func dpkgAllInstalled() func(string, []string, map[string]string, []byte) (string, string, int, error) {
	return func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "dpkg-query" {
			return "installed\n", "", 0, nil
		}
		return "", "", 0, nil
	}
}

func TestInstallDepsNoOpNonDGX(t *testing.T) {
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true},
		files: map[string]bool{},
		runFn: dpkgAllInstalled(),
	}
	hostname, _ := os.Hostname()
	code, out, serr := runInstall(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	want := "Common host packages ready on " + hostname + ". Run pairing and fabric commands on the Sparks.\n"
	if out != want {
		t.Errorf("stdout = %q, want %q", out, want)
	}
	if len(f.callsTo("sudo")) != 0 {
		t.Errorf("sudo calls = %d, want none on no-op path", len(f.callsTo("sudo")))
	}
	// No mutation mutability: the mutex (and its log dir) is never touched.
	if _, err := os.Stat(filepath.Join(os.Getenv("HOME"), ".spark-pair-logs")); !os.IsNotExist(err) {
		t.Error("log dir created on no-op path, want untouched")
	}
	// Every base+NCCL package was probed, in deps order.
	dp := f.callsTo("dpkg-query")
	if len(dp) != len(deps.Packages(deps.Host{})) {
		t.Errorf("dpkg probes = %d, want %d", len(dp), len(deps.Packages(deps.Host{})))
	}
	for i, want := range deps.Packages(deps.Host{}) {
		if dp[i].Args[2] != want {
			t.Errorf("dpkg probe %d = %q, want %q", i, dp[i].Args[2], want)
		}
	}
}

func TestInstallDepsMissingBranch(t *testing.T) {
	hostname, _ := os.Hostname()
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true},
		files: map[string]bool{},
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			switch name {
			case "dpkg-query":
				switch args[2] {
				case "rsync", "fio":
					return "", "", 0, nil
				}
				return "installed\n", "", 0, nil
			case "sudo":
				return "APT OUTPUT\n", "apt progress\n", 0, nil
			}
			return "", "", 0, nil
		},
	}
	code, out, serr := runInstall(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.HasPrefix(out, "Installing on "+hostname+": rsync fio\n") {
		t.Errorf("stdout = %q, want Installing line first", out)
	}
	if !strings.Contains(out, "APT OUTPUT\n") || !strings.Contains(serr, "apt progress\n") {
		t.Errorf("apt output not forwarded: out %q err %q", out, serr)
	}
	if !strings.HasSuffix(out, "Common host packages ready on "+hostname+". Run pairing and fabric commands on the Sparks.\n") {
		t.Errorf("stdout = %q, want final line last", out)
	}
	sudo := f.callsTo("sudo")
	if len(sudo) != 2 {
		t.Fatalf("sudo calls = %d, want update+install", len(sudo))
	}
	assertArgv(t, f, "sudo", 0, "apt-get", "update", "--error-on=any")
	if env := sudo[0].Env; env != nil {
		t.Errorf("update env = %v, want nil (no env on update)", env)
	}
	assertArgv(t, f, "sudo", 1, "apt-get", "install", "-y", "--no-install-recommends", "--no-remove", "rsync", "fio")
	if got := sudo[1].Env["DEBIAN_FRONTEND"]; got != "noninteractive" {
		t.Errorf("install env DEBIAN_FRONTEND = %q, want noninteractive", got)
	}
	// The mutex lock file exists and was released (flock succeeds after).
	lockPath := filepath.Join(os.Getenv("HOME"), ".spark-pair-logs", "mutation.lock")
	probe, err := os.OpenFile(lockPath, os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatalf("lock file: %v", err)
	}
	defer func() { _ = probe.Close() }()
	if err := syscall.Flock(int(probe.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Errorf("mutation lock still held after install: %v", err)
	}
}

func TestInstallDepsUpdateFailure(t *testing.T) {
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true},
		files: map[string]bool{},
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			if name == "dpkg-query" && args[2] == "rsync" {
				return "", "", 0, nil
			}
			if name == "dpkg-query" {
				return "installed\n", "", 0, nil
			}
			return "", "update failed\n", 1, nil
		},
	}
	code, _, serr := runInstall(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if len(f.callsTo("sudo")) != 1 {
		t.Errorf("sudo calls = %d, want only update", len(f.callsTo("sudo")))
	}
	if serr != "update failed\n" {
		t.Errorf("stderr = %q, want apt output forwarded only", serr)
	}
}

func TestInstallDepsInstallFailure(t *testing.T) {
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true},
		files: map[string]bool{},
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			if name == "dpkg-query" && args[2] == "rsync" {
				return "", "", 0, nil
			}
			if name == "dpkg-query" {
				return "installed\n", "", 0, nil
			}
			if name == "sudo" && len(args) > 1 && args[1] == "install" {
				return "", "install failed\n", 1, nil
			}
			return "", "", 0, nil
		},
	}
	code, _, serr := runInstall(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if len(f.callsTo("sudo")) != 2 {
		t.Errorf("sudo calls = %d, want update+install", len(f.callsTo("sudo")))
	}
	if serr != "install failed\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestInstallDepsDGXPostVerifyDie(t *testing.T) {
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true, "ibdev2netdev": false},
		files: map[string]bool{"/etc/dgx-release": true},
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			if name == "dpkg-query" {
				// Everything installed EXCEPT the conditional mlx set,
				// which the DGX branch must select for installation.
				switch args[2] {
				case "libibverbs-dev", "librdmacm-dev", "nvidia-mlnx-tools":
					return "", "", 0, nil
				}
				return "installed\n", "", 0, nil
			}
			return "", "", 0, nil
		},
	}
	code, out, serr := runInstall(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1 (post-verify die)", code)
	}
	if serr != "Error: ibdev2netdev unavailable after installation; check nvidia-mlnx-tools and your PATH.\n" {
		t.Errorf("stderr = %q", serr)
	}
	if !strings.Contains(out, "Installing on ") {
		t.Errorf("stdout = %q, want Installing line before die", out)
	}
	sudo := f.callsTo("sudo")
	if len(sudo) != 2 {
		t.Fatalf("sudo calls = %d, want update+install", len(sudo))
	}
	wantInstall := []string{"apt-get", "install", "-y", "--no-install-recommends", "--no-remove",
		"libibverbs-dev", "librdmacm-dev", "nvidia-mlnx-tools"}
	got := sudo[1].Args
	if len(got) != len(wantInstall) {
		t.Fatalf("install argv = %q, want %q", got, wantInstall)
	}
	for i := range wantInstall {
		if got[i] != wantInstall[i] {
			t.Fatalf("install argv = %q, want %q", got, wantInstall)
		}
	}
}

func TestInstallDepsDGXPostVerifyFiresWhenAllInstalled(t *testing.T) {
	// Even with nothing missing, the DGX post-check runs (oracle has no
	// missing-guard around it).
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true, "ibdev2netdev": false},
		files: map[string]bool{"/etc/dgx-release": true},
		runFn: dpkgAllInstalled(),
	}
	code, out, serr := runInstall(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: ibdev2netdev unavailable after installation; check nvidia-mlnx-tools and your PATH.\n" {
		t.Errorf("stderr = %q", serr)
	}
	if out != "" {
		t.Errorf("stdout = %q, want empty on no-op die", out)
	}
	if len(f.callsTo("sudo")) != 0 {
		t.Errorf("sudo calls = %d, want none", len(f.callsTo("sudo")))
	}
}

func TestInstallDepsDGXReady(t *testing.T) {
	hostname, _ := os.Hostname()
	f := &fakeRunner{
		look:  map[string]bool{"apt-get": true, "dpkg-query": true, "ibdev2netdev": true},
		files: map[string]bool{"/etc/dgx-release": true},
		runFn: dpkgAllInstalled(),
	}
	code, out, serr := runInstall(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	want := "Host packages ready on " + hostname + ". Run 'check' to inspect the GPU, CUDA, Docker and fabric.\n"
	if out != want {
		t.Errorf("stdout = %q, want %q", out, want)
	}
}
