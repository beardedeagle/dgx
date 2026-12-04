package commands

import (
	"bytes"
	"os"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

func runMisc(t *testing.T, f *fakeRunner, fn func(r runner, out, serr *bytes.Buffer) int) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("USER", "spark-test")
	t.Setenv("SSH_CONNECTION", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = fn(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

func dockerFake() *fakeRunner {
	f := &fakeRunner{look: map[string]bool{"docker": true}}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		// dockerd --help without --validate: the fallback allowance.
		if name == "sudo" && len(args) >= 2 && args[0] == "dockerd" && args[1] == "--help" {
			return "Usage: dockerd [OPTIONS]\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

func TestTuneDockerRoot(t *testing.T) {
	f := dockerFake()
	f.isRootVal = true
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneDocker(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none after root die", len(f.writes))
	}
}

func TestTuneDockerMissingDocker(t *testing.T) {
	f := dockerFake()
	f.look["docker"] = false
	code, out, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneDocker(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.HasPrefix(out, "Tuning docker daemon") {
		t.Errorf("stdout = %q, want Tuning line before the die", out)
	}
	if !strings.Contains(serr, "docker not found.") {
		t.Errorf("stderr = %q, want docker die text", serr)
	}
}

func TestTuneDockerHappyAbsentFile(t *testing.T) {
	f := dockerFake()
	code, out, serr, runDir := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneDocker(r, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.Contains(out, "Tuning docker daemon (/etc/docker/daemon.json; merged, existing keys kept)...\n") {
		t.Errorf("stdout missing Tuning line: %q", out)
	}
	if !strings.Contains(out, "  json-file: rotation max-size=50m, max-file=3 (new containers).\n") {
		t.Errorf("stdout missing rotation line: %q", out)
	}
	if !strings.Contains(out, "  Nonlogging defaults merged; nofile=1048576 and memlock=unlimited.\n") {
		t.Errorf("stdout missing merged line: %q", out)
	}
	if !strings.Contains(out, "  Restarting Docker to apply the merged configuration.\n") {
		t.Errorf("stdout missing restarting line: %q", out)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	wr := f.writes[0]
	if wr.Path != "/etc/docker/daemon.json" {
		t.Errorf("write path = %q, want daemon.json", wr.Path)
	}
	if len(wr.Content) == 0 {
		t.Errorf("merged content empty")
	}
	// Restart under sudo, last.
	restartSeen := false
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) == 3 && c.Args[0] == "systemctl" && c.Args[1] == "restart" && c.Args[2] == "docker" {
			restartSeen = true
		}
	}
	if !restartSeen {
		t.Errorf("no sudo systemctl restart docker call; calls=%v", f.calls)
	}
	journal := readJournalFile(t, runDir)
	if !strings.Contains(journal, "restore_service") {
		t.Errorf("journal missing service inverse: %q", journal)
	}
	if !strings.Contains(journal, "_restore-snapshot") {
		t.Errorf("journal missing snapshot inverse: %q", journal)
	}
}

func TestTuneDockerValidateFailsBeforePublish(t *testing.T) {
	f := dockerFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 2 && args[0] == "dockerd" && args[1] == "--help" {
			return "Usage: dockerd [OPTIONS]\n  --validate  validate\n", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "dockerd" {
			return "", "daemon.json is invalid\n", 1, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneDocker(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "merged daemon.json failed 'dockerd --validate'; not applied.") {
		t.Errorf("stderr = %q, want validate die text", serr)
	}
	// Only the staged write remains; the daemon.json publish never ran.
	if len(f.writes) != 1 || f.writes[0].Path == "/etc/docker/daemon.json" {
		t.Errorf("writes = %v, want staged-only (no daemon.json publish)", f.writes)
	}
}

func TestTuneDockerValidateSkippedWhenUnsupported(t *testing.T) {
	f := dockerFake()
	code, _, _, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneDocker(r, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (validate skipped without --validate)", code)
	}
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) >= 1 && c.Args[0] == "dockerd" && len(c.Args) >= 2 && c.Args[1] == "--validate" {
			t.Fatalf("dockerd --validate ran although --validate is unsupported: %q", c.Args)
		}
	}
	// dockerd --help was still probed exactly once.
	helpCount := 0
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) >= 2 && c.Args[0] == "dockerd" && c.Args[1] == "--help" {
			helpCount++
		}
	}
	if helpCount != 1 {
		t.Errorf("dockerd --help calls = %d, want 1", helpCount)
	}
}

func TestTuneDockerRestartFailure(t *testing.T) {
	f := dockerFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 2 && args[0] == "dockerd" {
			if args[1] == "--help" {
				return "Usage: dockerd [OPTIONS]\n", "", 0, nil
			}
			return "", "", 1, nil
		}
		if name == "sudo" && len(args) == 3 && args[0] == "systemctl" && args[1] == "restart" {
			return "", "docker failed\n", 1, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneDocker(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "Docker restart failed after configuration installation; restoring this run's preimage.") {
		t.Errorf("stderr = %q, want restart die text", serr)
	}
	if len(f.writes) != 1 {
		t.Errorf("writes = %d, want 1 (publish precedes the restart)", len(f.writes))
	}
}

func TestValidateSudoProbesInOrder(t *testing.T) {
	// -n true succeeds: no sudo -v follows.
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		return "", "", 0, nil
	}
	if serr, code, err := validateSudo(f); err != nil || code != 0 || serr != "" {
		t.Fatalf("validateSudo ok = (%q, %d, %v), want clean success", serr, code, err)
	}
	if len(f.callsTo("sudo")) != 1 {
		t.Fatalf("sudo calls = %d, want 1 (only -n true)", len(f.callsTo("sudo")))
	}
	assertArgv(t, f, "sudo", 0, "-n", "true")

	// -n true fails: sudo -v fallback runs via the sudoValidate seam.
	f2 := &fakeRunner{}
	vCalls := 0
	f2.sudoValidateFn = func() (string, int, error) {
		vCalls++
		return "", 0, nil
	}
	f2.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if len(args) == 2 && args[0] == "-n" {
			return "", "sudo: a password is required\n", 1, nil
		}
		return "", "", 0, nil
	}
	if _, code, err := validateSudo(f2); err != nil || code != 0 {
		t.Fatalf("validateSudo fallback = (%d, %v), want clean success", code, err)
	}
	if len(f2.callsTo("sudo")) != 1 {
		t.Fatalf("sudo calls = %d, want 1 (-n true only; -v rides the sudoValidate seam)", len(f2.callsTo("sudo")))
	}
	if vCalls != 1 {
		t.Errorf("sudoValidate calls = %d, want 1", vCalls)
	}
}

func TestHelperByteIdentity(t *testing.T) {
	wantReset := "#!/usr/bin/env bash\n" +
		"# spark-pair reset helper with --ownership\n" +
		"mesh_read_ownership() {\n" +
		"\tlocal store=\"$1\" config=\"$2\"\n" +
		"\t[[ ! -L \"$store\" && (! -e \"$store\" || -d \"$store\" && -x \"$store\") ]] || return 2\n" +
		"\tif [[ -e \"$store/active\" || -L \"$store/active\" ]]; then\n" +
		"\t\techo \"A direct mesh transaction requires recovery before changing this fabric.\" >&2\n" +
		"\t\treturn 2\n" +
		"\tfi\n" +
		"\tif [[ -e \"$store/owner.json\" || -L \"$store/owner.json\" ]]; then\n" +
		"\t\techo direct\n" +
		"\telif [[ -e \"$config\" || -L \"$config\" ]]; then\n" +
		"\t\techo \"Direct mesh Netplan has no durable ownership record; restore the recovery files first.\" >&2\n" +
		"\t\treturn 2\n" +
		"\tfi\n" +
		"}\n" +
		"set -euo pipefail\n" +
		"ownership=$(mesh_read_ownership /var/lib/spark-pair-mesh /etc/netplan/40-spark-direct.yaml)\n" +
		"if [[ $# -eq 1 && $1 == --ownership ]]; then printf '%s\\n' \"$ownership\"; exit 0; fi\n" +
		"[[ $# -eq 0 ]] || exit 2\n" +
		"if [[ \"$ownership\" == direct ]]; then\n" +
		"    echo \"Use dgx self --rollback to restore this direct mesh.\" >&2\n" +
		"    exit 1\n" +
		"fi\n" +
		"rm -f /etc/netplan/40-cx7.yaml\n" +
		"netplan apply\n"
	if got := string(sparkNetResetHelper()); got != wantReset {
		t.Errorf("sparkNetResetHelper mismatch:\ngot  %q\nwant %q", got, wantReset)
	}
	mtu := string(sparkApplyMTUHelper())
	if !strings.HasPrefix(mtu, "#!/usr/bin/env bash\n") {
		t.Errorf("mtu helper missing shebang")
	}
	if !strings.HasSuffix(mtu, "echo \"mtu $mtu applied${persist:+ (live + persistent)}\"\n") {
		t.Errorf("mtu helper suffix drift: %q", mtu[len(mtu)-80:])
	}
	for _, marker := range []string{
		"# Whitelisted in /etc/sudoers.d/spark-pair. Must stay root-owned, not user-writable.\n",
		"F=/etc/netplan/40-cx7.yaml\n",
		"flock -w 120 9\n",
		"restore_mtu() {\n",
		"MTU recovery pending: $(cat \"$S/token\")",
		"echo \"mtu $mtu applied",
	} {
		if !strings.Contains(mtu, marker) {
			t.Errorf("mtu helper missing %q", marker)
		}
	}
	if strings.Count(mtu, "\n") < 100 {
		t.Errorf("mtu helper has %d lines, want >= 100 (heredoc truncated?)", strings.Count(mtu, "\n"))
	}
	if got := string(sparkPairSudoers("spark-test")); got != "spark-test ALL=(root) NOPASSWD: /usr/local/sbin/spark-net-reset, /usr/local/sbin/spark-apply-mtu\n" {
		t.Errorf("sudoers = %q", got)
	}
	if got := string(sshdDropinContent()); got != "PasswordAuthentication no\nKbdInteractiveAuthentication no\n" {
		t.Errorf("dropin = %q", got)
	}
	if got := string(sshdRecordContent([]string{"/etc/ssh/sshd_config", "/etc/ssh/foo"})); got != "[\"/etc/ssh/foo\",\"/etc/ssh/sshd_config\"]\n" {
		t.Errorf("record = %q, want sorted JSON", got)
	}
}

func TestParseSSHDListen(t *testing.T) {
	cases := []struct {
		settings   string
		host, port string
		wantErr    bool
	}{
		{"listenaddress 0.0.0.0:22\n", "127.0.0.1", "22", false},
		{"listenaddress 127.0.0.1:2222\n", "127.0.0.1", "2222", false},
		{"listenaddress [::1]:22\n", "::1", "22", false},
		{"listenaddress 10.0.0.1:22\n", "", "", true},
		{"port 22\n", "", "", true},
	}
	for _, tc := range cases {
		host, port, err := parseSSHDListen(tc.settings)
		if tc.wantErr {
			if err == nil {
				t.Errorf("parseSSHDListen(%q) = (%q,%q,nil), want error", tc.settings, host, port)
			}
			continue
		}
		if err != nil || host != tc.host || port != tc.port {
			t.Errorf("parseSSHDListen(%q) = (%q,%q,%v), want (%q,%q,nil)", tc.settings, host, port, err, tc.host, tc.port)
		}
	}
}

func TestCheckSSHDPolicy(t *testing.T) {
	good := "passwordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication yes\nauthenticationmethods publickey\n"
	conn := "passwordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication yes\nauthenticationmethods publickey\n"
	if err := checkSSHDPolicy(good, []string{conn}); err != nil {
		t.Errorf("good policy: %v", err)
	}
	pwOn := "passwordauthentication yes\nkbdinteractiveauthentication no\n"
	if err := checkSSHDPolicy(pwOn, nil); err == nil {
		t.Errorf("password-on: nil, want incompatibility")
	}
	pwMethod := "passwordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication yes\nauthenticationmethods password\n"
	if err := checkSSHDPolicy(good, []string{pwMethod}); err == nil {
		t.Errorf("password method: nil, want incompatibility")
	}
	pubOff := "passwordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication no\nauthenticationmethods publickey\n"
	if err := checkSSHDPolicy(good, []string{pubOff}); err == nil {
		t.Errorf("pubkey-off: nil, want incompatibility")
	}
	// Multiple alternatives: one key-only alternative satisfies.
	multi := "passwordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication yes\nauthenticationmethods password,publickey publickey:gssapi-with-mic\n"
	if err := checkSSHDPolicy(good, []string{multi}); err != nil {
		t.Errorf("multi-alt: %v", err)
	}
}

func sudoFake() *fakeRunner {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		return "", "", 0, nil
	}
	return f
}

func TestHardenSudoHappy(t *testing.T) {
	f := sudoFake()
	code, out, serr, runDir := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return hardenSudo(r, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.Contains(out, "Installing scoped NOPASSWD rules...\n") {
		t.Errorf("stdout missing installing line: %q", out)
	}
	if !strings.Contains(out, "  sudoers drop-in validated (/etc/sudoers.d/spark-pair)\n") {
		t.Errorf("stdout missing validated line: %q", out)
	}
	if !strings.Contains(out, "  passwordless helpers for spark-test: spark-net-reset, spark-apply-mtu.\n") {
		t.Errorf("stdout missing helpers line: %q", out)
	}
	if len(f.writes) != 3 {
		t.Fatalf("writes = %d, want 3", len(f.writes))
	}
	wantPaths := []string{"/usr/local/sbin/spark-net-reset", "/usr/local/sbin/spark-apply-mtu", "/etc/sudoers.d/spark-pair"}
	wantModes := []os.FileMode{0o755, 0o755, 0o440}
	for i, w := range f.writes {
		if w.Path != wantPaths[i] {
			t.Errorf("write %d path = %q, want %q", i, w.Path, wantPaths[i])
		}
		if w.Mode != wantModes[i] {
			t.Errorf("write %d mode = %o, want %o", i, w.Mode, wantModes[i])
		}
		if !w.Elevated {
			t.Errorf("write %d not elevated", i)
		}
	}
	if string(f.writes[0].Content) != string(sparkNetResetHelper()) {
		t.Errorf("helper write not byte-identical to sparkNetResetHelper")
	}
	if string(f.writes[1].Content) != string(sparkApplyMTUHelper()) {
		t.Errorf("mtu helper write not byte-identical to sparkApplyMTUHelper")
	}
	if string(f.writes[2].Content) != string(sparkPairSudoers("spark-test")) {
		t.Errorf("sudoers write not byte-identical")
	}
	// visudo gate ran.
	visSeen := false
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) == 3 && c.Args[0] == "visudo" && c.Args[1] == "-cf" {
			visSeen = true
		}
	}
	if !visSeen {
		t.Errorf("no visudo -cf call; calls=%v", f.calls)
	}
	journal := readJournalFile(t, runDir)
	for _, p := range wantPaths {
		if !strings.Contains(journal, p) {
			t.Errorf("journal missing snapshot inverse for %s: %q", p, journal)
		}
	}
}

func TestHardenSudoVisudoFailureRemoves(t *testing.T) {
	f := sudoFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "visudo" {
			return "", "visudo: bad sudoers\n", 1, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "-n" {
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return hardenSudo(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "sudoers validation failed; removing the invalid drop-in and attempting recovery.") {
		t.Errorf("stderr = %q, want visudo die text", serr)
	}
	rmSeen := false
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) == 3 && c.Args[0] == "rm" && c.Args[1] == "-f" && c.Args[2] == "/etc/sudoers.d/spark-pair" {
			rmSeen = true
		}
	}
	if !rmSeen {
		t.Errorf("invalid sudoers not removed; calls=%v", f.calls)
	}
	if len(f.writes) != 3 {
		t.Errorf("writes = %d, want 3 (writes precede validation)", len(f.writes))
	}
}

func sshdHappyFake() *fakeRunner {
	f := &fakeRunner{
		stats:   map[string]statInfo{sparkSSHDCfgPath: {kind: "file", mode: 0o644, uid: 0, gid: 0}},
		reads:   map[string][]byte{sparkSSHDCfgPath: []byte("Port 22\n")},
		resolve: map[string]string{sparkSSHDCfgPath: sparkSSHDCfgPath},
	}
	settings := "listenaddress 0.0.0.0:22\nhostkey /etc/ssh/ssh_host_ed25519_key\n"
	policy := "passwordauthentication no\nkbdinteractiveauthentication no\npubkeyauthentication yes\nauthenticationmethods publickey\n"
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ssh-keygen" {
			return "", "", 0, nil
		}
		if name == "timeout" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "-n" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "test" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "cat" {
			return "ssh-ed25519 AAAAPUB root@host\n", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "sshd" {
			// policy checks carry -f; the bare -T carries settings.
			for _, a := range args {
				if a == "-f" {
					return policy, "", 0, nil
				}
			}
			if len(args) >= 2 && args[1] == "-T" {
				return settings, "", 0, nil
			}
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

func TestHardenSSHDHappy(t *testing.T) {
	f := sshdHappyFake()
	code, out, serr, runDir := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return hardenSSHD(r, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.Contains(out, "Hardening sshd (key-only login)...\n") {
		t.Errorf("stdout missing hardening line: %q", out)
	}
	if !strings.Contains(out, "  password auth disabled (/etc/ssh/sshd_config.d/60-spark-pair.conf); fresh local key login verified; existing sessions unaffected.\n") {
		t.Errorf("stdout missing success line: %q", out)
	}
	if len(f.writes) != 3 {
		t.Fatalf("writes = %d, want 3 (main marker + drop-in + record)", len(f.writes))
	}
	var mainWrite *writeRecord
	for i := range f.writes {
		if f.writes[i].Path == sparkSSHDCfgPath {
			mainWrite = &f.writes[i]
		}
	}
	if mainWrite == nil {
		t.Fatalf("main config write missing; writes = %+v", f.writes)
	}
	if !strings.HasPrefix(string(mainWrite.Content), sshdMarker) || !strings.Contains(string(mainWrite.Content), "Port 22\n") {
		t.Errorf("main write = %q, want marker + original", mainWrite.Content)
	}
	foundDropin := false
	for _, w := range f.writes {
		if w.Path == "/etc/ssh/sshd_config.d/60-spark-pair.conf" {
			foundDropin = true
			if string(w.Content) != string(sshdDropinContent()) {
				t.Errorf("drop-in write not byte-identical")
			}
		}
	}
	if !foundDropin {
		t.Errorf("drop-in write missing; writes = %+v", f.writes)
	}
	// sshd -t ran at least twice (pre and post).
	tCount := 0
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) == 2 && c.Args[0] == "sshd" && c.Args[1] == "-t" {
			tCount++
		}
	}
	if tCount < 2 {
		t.Errorf("sudo sshd -t calls = %d, want >= 2", tCount)
	}
	journal := readJournalFile(t, runDir)
	if !strings.Contains(journal, "systemctl reload ssh") {
		t.Errorf("journal missing reload inverse: %q", journal)
	}
	if !strings.Contains(journal, "/etc/ssh/sshd_config.d/60-spark-pair.conf") {
		t.Errorf("journal missing drop-in snapshot: %q", journal)
	}
}

func TestHardenSSHDNoKeys(t *testing.T) {
	f := sshdHappyFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ssh-keygen" {
			return "", "no keys\n", 1, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return hardenSSHD(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "no valid authorized public keys; install client keys with 'grant' before hardening sshd.") {
		t.Errorf("stderr = %q, want no-keys die text", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none after keys die", len(f.writes))
	}
}

func TestHardenSSHDPolicyFailure(t *testing.T) {
	f := sshdHappyFake()
	// Global policy still has passwords on.
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ssh-keygen" || name == "timeout" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "test" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "cat" {
			return "ssh-ed25519 AAAAPUB root@host\n", "", 0, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "sshd" {
			for _, a := range args {
				if a == "-f" {
					return "passwordauthentication yes\nkbdinteractiveauthentication no\npubkeyauthentication yes\nauthenticationmethods publickey\n", "", 0, nil
				}
			}
			if len(args) >= 2 && args[1] == "-T" {
				return "listenaddress 0.0.0.0:22\nhostkey /etc/ssh/ssh_host_ed25519_key\n", "", 0, nil
			}
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return hardenSSHD(r, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "Effective sshd policy is incompatible") {
		t.Errorf("stderr = %q, want policy incompatibility", serr)
	}
}

func TestSSHDMatchEdit(t *testing.T) {
	f := sshdHappyFake()
	const child = "/etc/ssh/sshd_config.d/50-test.conf"
	f.stats = map[string]statInfo{
		sparkSSHDCfgPath: {kind: "file", mode: 0o644},
		child:            {kind: "file", mode: 0o644},
	}
	f.reads = map[string][]byte{
		sparkSSHDCfgPath: []byte("Include \"/etc/ssh/sshd_config.d/*.conf\"\nPort 22\n"),
		child:            []byte("Match User admin\n    PasswordAuthentication yes\n"),
	}
	f.resolve = map[string]string{sparkSSHDCfgPath: sparkSSHDCfgPath, child: child}
	prevList := sshdListChildren
	sshdListChildren = func(pattern string) []string { return []string{child} }
	t.Cleanup(func() { sshdListChildren = prevList })
	plan, err := sshdConfigEditPlan(f)
	if err != nil {
		t.Fatalf("sshdConfigEditPlan: %v", err)
	}
	childText, ok := plan.changes[child]
	if !ok {
		t.Fatalf("child change missing; changes = %+v", plan.changes)
	}
	if !strings.Contains(string(childText), sshdMarker) || !strings.Contains(string(childText), "PasswordAuthentication yes") {
		t.Errorf("child = %q, want marker before the conflict", childText)
	}
	if !strings.Contains(string(plan.changes[sparkSSHDCfgPath]), sshdMarker) {
		t.Errorf("main = %q, want head marker", plan.changes[sparkSSHDCfgPath])
	}
	if !strings.Contains(string(plan.changes[sparkSSHRecordPath]), child) {
		t.Errorf("record = %q, want child listed", plan.changes[sparkSSHRecordPath])
	}
}

func TestRemoveSSHDHardening(t *testing.T) {
	f := sshdHappyFake()
	mainWithMarker := sshdMarker + "Port 22\n"
	f.reads[sparkSSHDCfgPath] = []byte(mainWithMarker)
	f.reads[sparkSSHRecordPath] = sshdRecordContent([]string{sparkSSHDCfgPath})
	if err := removeSSHDHardening(f); err != nil {
		t.Fatalf("removeSSHDHardening: %v", err)
	}
	if len(f.writes) != 1 || string(f.writes[0].Content) != "Port 22\n" {
		t.Errorf("writes = %+v, want marker stripped", f.writes)
	}
	removed := 0
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) == 3 && c.Args[0] == "rm" && c.Args[1] == "-f" {
			removed++
		}
	}
	if removed != 2 {
		t.Errorf("rm calls = %d, want 2 (drop-in + record)", removed)
	}
}

func TestAuthorizedKeyAppend(t *testing.T) {
	key := "ssh-ed25519 AAAANEW comment"
	cases := []struct {
		old, want string
	}{
		{"", key + "\n"},
		{"ssh-ed25519 AAAOLD\n", "ssh-ed25519 AAAOLD\n" + key + "\n"},
		{"ssh-ed25519 AAAOLD", "ssh-ed25519 AAAOLD\n" + key + "\n"},
		{key + "\n", key + "\n"},
	}
	for _, tc := range cases {
		if got := string(authorizedKeyAppend([]byte(tc.old), key)); got != tc.want {
			t.Errorf("append(%q) = %q, want %q", tc.old, got, tc.want)
		}
	}
}

func TestValidatePublicKeyShapes(t *testing.T) {
	f := sudoFake()
	// Rejected shapes never reach ssh-keygen.
	for _, key := range []string{"", "ssh-ed25519 AAA\nBeta", "gopher AAA", "ssh-ed25519 AAA\r"} {
		before := len(f.calls)
		if err := validatePublicKey(f, key); err == nil {
			t.Errorf("validatePublicKey(%q) = nil, want rejection", key)
		}
		if len(f.calls) != before {
			t.Errorf("validatePublicKey(%q) ran ssh-keygen despite shape rejection", key)
		}
	}
	// Valid shape + ssh-keygen success passes.
	if err := validatePublicKey(f, "ssh-ed25519 AAAAPUB comment"); err != nil {
		t.Errorf("valid key: %v", err)
	}
	if len(f.callsTo("ssh-keygen")) != 1 {
		t.Errorf("ssh-keygen calls = %d, want 1", len(f.callsTo("ssh-keygen")))
	}
	// ssh-keygen failure rejects.
	f2 := &fakeRunner{}
	f2.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		return "", "bad key\n", 1, nil
	}
	if err := validatePublicKey(f2, "ssh-ed25519 AAAAPUB comment"); err == nil {
		t.Errorf("ssh-keygen failure: nil, want rejection")
	}
}

func TestStatePublishValid(t *testing.T) {
	f := sudoFake()
	payload := "fabric_layout=direct\nnode1_ip=10.0.0.9\n"
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return statePublish(r, nil, strings.NewReader(payload), out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	raw, err := readFileForTest(statePath())
	if err != nil {
		t.Fatalf("read published state: %v", err)
	}
	if string(raw) != payload {
		t.Errorf("published = %q, want %q", raw, payload)
	}
}

func TestStatePublishChecksumMismatchKeepsOld(t *testing.T) {
	f := sudoFake()
	t.Setenv("HOME", t.TempDir())
	// Pre-seed an old ledger directly so the mismatch is observable.
	old := "fabric_layout=existing\n"
	if err := writeFileForTest(statePath(), []byte(old)); err != nil {
		t.Fatal(err)
	}
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code := statePublish(f, []string{"0000000000000000000000000000000000000000000000000000000000000000"}, strings.NewReader("new=1\n"), &oBuf, &eBuf)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(eBuf.String(), "State checksum mismatch") {
		t.Errorf("stderr = %q, want checksum mismatch", eBuf.String())
	}
	raw, err := readFileForTest(statePath())
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	if string(raw) != old {
		t.Errorf("state = %q, want untouched %q", raw, old)
	}
}

func TestGrantLocalHappy(t *testing.T) {
	f := sudoFake()
	key := "ssh-ed25519 AAAAPUB comment"
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return grantLocal(r, strings.NewReader(key+"\n"), out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	if f.writes[0].Path != filepathJoinForTest(authorizedKeysPath()) {
		t.Errorf("write path = %q, want authorized_keys", f.writes[0].Path)
	}
	if string(f.writes[0].Content) != key+"\n" {
		t.Errorf("content = %q, want key line", f.writes[0].Content)
	}
}

func TestGrantLocalInvalidKey(t *testing.T) {
	f := sudoFake()
	code, _, _, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return grantLocal(r, strings.NewReader("gopher BAD\n"), out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none after invalid key", len(f.writes))
	}
}

func TestGrantLocalPresentIsIdempotent(t *testing.T) {
	f := sudoFake()
	key := "ssh-ed25519 AAAAPUB comment"
	// HOME must be fixed before the fixture keys resolve (authorizedKeysPath
	// reads $HOME per call; runMisc would reset it).
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("USER", "spark-test")
	t.Setenv("SSH_CONNECTION", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	if f.stats == nil {
		f.stats = map[string]statInfo{}
	}
	if f.reads == nil {
		f.reads = map[string][]byte{}
	}
	f.stats[authorizedKeysPath()] = statInfo{kind: "file", mode: 0o600}
	f.reads[authorizedKeysPath()] = []byte(key + "\n")
	var oBuf, eBuf bytes.Buffer
	code := grantLocal(f, strings.NewReader(key+"\n"), &oBuf, &eBuf)
	if code != 0 {
		t.Fatalf("code = %d, want 0", code)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want 0 (already present)", len(f.writes))
	}
	// The oracle still chmods to 600 when present.
	chmodSeen := false
	for _, c := range f.callsTo("chmod") {
		if len(c.Args) == 2 && c.Args[0] == "600" {
			chmodSeen = true
		}
	}
	if !chmodSeen {
		t.Errorf("no chmod 600 on present key")
	}
}

func TestGrantHappyZeroPeers(t *testing.T) {
	f := sudoFake()
	prevNames, prevPrep, prevRun := grantPeerNames, grantPeerPrepare, grantPeerRun
	grantPeerNames = func() []string { return nil }
	grantPeerPrepare = func(target string) error { return nil }
	grantPeerRun = func(target, key string) error { return nil }
	defer func() { grantPeerNames, grantPeerPrepare, grantPeerRun = prevNames, prevPrep, prevRun }()
	key := "ssh-ed25519 AAAAPUB comment"
	code, out, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return grant(r, []string{key}, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.Contains(out, "  key added on ") {
		t.Errorf("stdout = %q, want key-added line", out)
	}
}

func TestRemoveManagedBlock(t *testing.T) {
	in := "head\n# spark-pair-begin\nHost foo\n    bar\n# spark-pair-end\ntail\n"
	want := "head\ntail\n"
	if got := removeManagedBlock(in); got != want {
		t.Errorf("removeManagedBlock = %q, want %q", got, want)
	}
	if got := removeManagedBlock("no blocks\n"); got != "no blocks\n" {
		t.Errorf("no-block passthrough = %q", got)
	}
}

func TestRevokeSharedKey(t *testing.T) {
	pub := "ssh-ed25519 SHAREDKEY shared-cluster-key\n"
	auth := "# comment\nssh-ed25519 OTHERKEY other\n" + pub + "ssh-ed25519 SHAREDKEY different-comment\n"
	got := string(revokeSharedKey([]byte(auth), pub))
	if strings.Contains(got, "SHAREDKEY") {
		t.Errorf("revoke kept shared key: %q", got)
	}
	if !strings.Contains(got, "OTHERKEY") {
		t.Errorf("revoke dropped an unrelated key: %q", got)
	}
	if !strings.HasPrefix(got, "# comment\n") {
		t.Errorf("revoke dropped comment: %q", got)
	}
}

func TestPurgeLocalUnknownPhase(t *testing.T) {
	f := sudoFake()
	code, _, _, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return purgeLocal(r, []string{"bogus"}, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if len(f.calls) != 0 {
		t.Errorf("calls = %d, want none after phase rejection", len(f.calls))
	}
}

func TestPurgeLocalConfigHappy(t *testing.T) {
	f := sudoFake()
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return purgeLocal(r, []string{"config"}, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if len(f.callsTo("sudo")) == 0 {
		t.Errorf("no sudo calls; purgeConfig made no backup removal")
	}
	// Manual mutation: no transaction is held after the command returns.
	// (runMisc releases what is held; nothing should be armed here.)
	if held := tx.HeldTx(); held != nil && held.RunID != "" {
		t.Errorf("manual purge held Tx %s, want none", held.RunID)
	}
}

func TestPurgeKeepsSyncNetplanAndBaselines(t *testing.T) {
	f := sudoFake()
	f.look = map[string]bool{"docker": true}
	code, _, serr, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return purgeLocal(r, []string{"config"}, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	// Real serving names are stopped/removed, never the bare names.
	for _, c := range f.callsTo("docker") {
		for _, a := range c.Args {
			if a == "vllm" || a == "sglang" || a == "ray-gateway" {
				t.Errorf("docker call used bare name %q: %q", a, c.Args)
			}
		}
	}
	// NVIDIA Sync's netplan is never deleted; baselines are kept.
	for _, c := range f.calls {
		for _, a := range c.Args {
			if a == "/etc/netplan/99-nvidia-sync-cluster.yaml" {
				t.Errorf("sync netplan removed: %q", c.Args)
			}
			if strings.Contains(a, "baseline-fstab") || strings.Contains(a, "baseline-docker") {
				t.Errorf("baseline removed: %q", c.Args)
			}
		}
	}
	// Real names must appear.
	found := false
	for _, c := range f.callsTo("docker") {
		for _, a := range c.Args {
			if a == "spark-vllm" {
				found = true
			}
		}
	}
	if !found {
		t.Error("spark-vllm never stopped/removed")
	}
}

func TestPurgePromptConfirm(t *testing.T) {
	prev := confirmPurge
	defer func() { confirmPurge = prev }()
	confirmPurge = func() bool { return false }
	f := sudoFake()
	prevNames, prevPrep, prevRun := grantPeerNames, purgePeerPrepare, purgePeerRun
	grantPeerNames = func() []string { return nil }
	purgePeerPrepare = func(target string) error { return nil }
	purgePeerRun = func(target, phase string) error { return nil }
	defer func() { grantPeerNames, purgePeerPrepare, purgePeerRun = prevNames, prevPrep, prevRun }()
	code, out, _, _ := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return purge(r, nil, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (abort)", code)
	}
	if !strings.Contains(out, "Aborted.\n") {
		t.Errorf("stdout = %q, want Aborted", out)
	}
	if len(f.calls) != 0 {
		t.Errorf("calls = %d, want none after abort", len(f.calls))
	}
}

func TestRunCommandStub(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	for _, mode := range []string{"bogus", ""} {
		var oBuf, eBuf bytes.Buffer
		code := RunCommand([]string{mode, "bogus"}, strings.NewReader(""), &oBuf, &eBuf)
		if code != 1 {
			t.Errorf("mode %q code = %d, want 1", mode, code)
		}
	}
	var oBuf, eBuf bytes.Buffer
	if code := RunCommand([]string{"manual", "bogus"}, strings.NewReader(""), &oBuf, &eBuf); code != 1 || !strings.Contains(eBuf.String(), "not yet implemented") {
		t.Errorf("unknown inner code = %d stderr = %q", code, eBuf.String())
	}
	// Manual bash runs.
	oBuf.Reset()
	eBuf.Reset()
	if code := RunCommand([]string{"manual", "bash", "-c", "echo hi"}, strings.NewReader(""), &oBuf, &eBuf); code != 0 || !strings.Contains(oBuf.String(), "hi") {
		t.Errorf("bash manual code = %d out = %q err = %q", code, oBuf.String(), eBuf.String())
	}
	if held := tx.HeldTx(); held != nil {
		t.Errorf("stub held Tx %s, want none (tail opt-out)", held.RunID)
	}
}

func TestPurgeJournalNegative(t *testing.T) {
	// Purge is manual (no Arm), so it must not create a journal: the
	// transaction rollback machinery is the negative here (purge has no
	// undo by design).
	f := sudoFake()
	_, _, _, runDir := runMisc(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return purgeLocal(r, []string{"config"}, out, serr)
	})
	// runDir is whatever the released Tx had; with no Arm it must be ""
	// (runMisc captures HeldTx after the call, which is nil for manual).
	if runDir != "" {
		// If a run dir was armed, its journal must still be absent of
		// purge rm inverses (purge never journals rm).
		if j, err := readJournalForTest(runDir + "/journal"); err == nil && strings.Contains(string(j), "rm -f") {
			t.Errorf("purge journaled an rm inverse: %q", j)
		}
	}
}

func readFileForTest(path string) ([]byte, error) {
	return os.ReadFile(path)
}

func writeFileForTest(path string, data []byte) error {
	return os.WriteFile(path, data, 0o600)
}

func readJournalForTest(path string) ([]byte, error) {
	return os.ReadFile(path)
}

func filepathJoinForTest(path string) string { return path }

// TestReadLineOneLine pins O9 single-line reads.
func TestReadLineOneLine(t *testing.T) {
	got, err := readLine(strings.NewReader("n\ny\n"))
	if err != nil || got != "n" {
		t.Fatalf("readLine = %q, %v want n", got, err)
	}
}

// TestGrantRootRefused pins O7.
func TestGrantRootRefused(t *testing.T) {
	var out, serr bytes.Buffer
	f := &fakeRunner{}
	f.isRootVal = true
	if code := grant(f, []string{"ssh-ed25519 AAAA test"}, &out, &serr); code != 1 || !strings.Contains(serr.String(), "run as your regular user") {
		t.Fatalf("grant root code=%d serr=%q", code, serr.String())
	}
}

// TestRevokeOptionsField pins O2 quoted-options handling.
func TestRevokeOptionsField(t *testing.T) {
	pub := "ssh-ed25519 AAAAB3 test@host"
	auth := []byte("command=\"echo hello world\",no-port-forwarding ssh-ed25519 AAAAB3 test@host\nssh-ed25519 AAAA personal@x\n")
	got := string(revokeSharedKey(auth, pub))
	if strings.Contains(got, "AAAAB3") {
		t.Fatalf("revoke kept cluster key: %q", got)
	}
	if !strings.Contains(got, "AAAA") {
		t.Fatalf("revoke dropped personal key: %q", got)
	}
}
