package ssh

import (
	"reflect"
	"strings"
	"testing"
)

func TestBaseArgsWithoutIdentity(t *testing.T) {
	got, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	want := []string{
		"-o", "BatchMode=yes",
		"-o", "StrictHostKeyChecking=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("BaseArgs without identity\ngot:  %q\nwant: %q", got, want)
	}
}

func TestBaseArgsWithIdentity(t *testing.T) {
	got, err := BaseArgs("/home/spark/.ssh/id_ed25519_shared", true)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	want := []string{
		"-o", "BatchMode=yes",
		"-o", "StrictHostKeyChecking=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
		"-i", "/home/spark/.ssh/id_ed25519_shared",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("BaseArgs with identity\ngot:  %q\nwant: %q", got, want)
	}
}

func TestBaseArgsIgnoresPathWhenIdentityOff(t *testing.T) {
	got, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	if len(got) != 10 {
		t.Errorf("BaseArgs without identity len = %d, want 10", len(got))
	}
}

func TestBaseArgsErrors(t *testing.T) {
	for _, identityPath := range []string{"", "/tmp/\x00bad", "/tmp/\nbad"} {
		if _, err := BaseArgs(identityPath, true); err == nil {
			t.Errorf("BaseArgs(%q, true) = nil error, want rejection", identityPath)
		}
	}
	if _, err := BaseArgs("", true); err == nil || !strings.Contains(err.Error(), "ssh: base args: ") {
		t.Errorf("BaseArgs empty identity error = %v, want ssh: base args: prefix", err)
	}
}

func TestConnectArgsYes(t *testing.T) {
	got, err := ConnectArgs("yes", "/tmp/spark-ssh.ABC/control")
	if err != nil {
		t.Fatalf("ConnectArgs: %v", err)
	}
	want := []string{
		"-MNf",
		"-o", "StrictHostKeyChecking=yes",
		"-o", "ControlMaster=yes",
		"-o", "ControlPersist=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
		"-S", "/tmp/spark-ssh.ABC/control",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ConnectArgs yes\ngot:  %q\nwant: %q", got, want)
	}
}

func TestConnectArgsAcceptNew(t *testing.T) {
	got, err := ConnectArgs("accept-new", "/tmp/spark-ssh.XYZ/control")
	if err != nil {
		t.Fatalf("ConnectArgs: %v", err)
	}
	want := []string{
		"-MNf",
		"-o", "StrictHostKeyChecking=accept-new",
		"-o", "ControlMaster=yes",
		"-o", "ControlPersist=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
		"-S", "/tmp/spark-ssh.XYZ/control",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ConnectArgs accept-new\ngot:  %q\nwant: %q", got, want)
	}
}

func TestConnectArgsErrors(t *testing.T) {
	cases := []struct {
		trust, control string
	}{
		{"", "/tmp/c"},
		{"yes", ""},
		{"\x00", "/tmp/c"},
		{"yes", "/tmp/\x00c"},
		{"yes\n", "/tmp/c"},
		{"yes", "/tmp/\nc"},
	}
	for _, tc := range cases {
		if _, err := ConnectArgs(tc.trust, tc.control); err == nil {
			t.Errorf("ConnectArgs(%q, %q) = nil error, want rejection", tc.trust, tc.control)
		}
	}
	if _, err := ConnectArgs("", "/tmp/c"); err == nil || !strings.Contains(err.Error(), "ssh: connect args: ") {
		t.Errorf("ConnectArgs empty trust error = %v, want ssh: connect args: prefix", err)
	}
}

func TestRunCommandExact(t *testing.T) {
	got, err := RunCommand("0123456789abcdef0123456789abcdef", "192.168",
		"/home/spark/.spark-pair-logs/peer.Abc123/setup.sh",
		"_prepare-peer", "spark-1.local", "/home/spark/.spark-pair-logs", "spark-1-cx0")
	if err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	want := "SPARK_RUN_ID=0123456789abcdef0123456789abcdef SPARK_BASE=192.168 bash /home/spark/.spark-pair-logs/peer.Abc123/setup.sh _prepare-peer spark-1.local /home/spark/.spark-pair-logs spark-1-cx0 "
	if got != want {
		t.Errorf("RunCommand\ngot:  %q\nwant: %q", got, want)
	}
}

func TestRunCommandNoArgs(t *testing.T) {
	got, err := RunCommand("abc", "10.0", "/x/setup.sh")
	if err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	want := "SPARK_RUN_ID=abc SPARK_BASE=10.0 bash /x/setup.sh "
	if got != want {
		t.Errorf("RunCommand no args\ngot:  %q\nwant: %q", got, want)
	}
}

func TestRunCommandShellSnippetArg(t *testing.T) {
	got, err := RunCommand("r1", "b1", "/p/setup.sh",
		"_run-command", "provisional", "bash", "-c", `cat > "$1" && chmod 600 "$1"`, "spark-key")
	if err != nil {
		t.Fatalf("RunCommand: %v", err)
	}
	// printf %q of the snippet: spaces, double-quotes, $ and & escaped.
	want := "SPARK_RUN_ID=r1 SPARK_BASE=b1 bash /p/setup.sh _run-command provisional bash -c cat\\ \\>\\ \\\"\\$1\\\"\\ \\&\\&\\ chmod\\ 600\\ \\\"\\$1\\\" spark-key "
	if got != want {
		t.Errorf("RunCommand snippet\ngot:  %q\nwant: %q", got, want)
	}
}

func TestRunCommandErrors(t *testing.T) {
	cases := []struct {
		runID, base, script string
		args                []string
	}{
		{"", "b", "/p/setup.sh", nil},
		{"r", "", "/p/setup.sh", nil},
		{"r", "b", "", nil},
		{"r\x00", "b", "/p/setup.sh", nil},
		{"r", "b\x00", "/p/setup.sh", nil},
		{"r", "b", "/p/setup.sh\x00", nil},
		{"r", "b", "/p/setup.sh", []string{"a\x00b"}},
	}
	for _, tc := range cases {
		if _, err := RunCommand(tc.runID, tc.base, tc.script, tc.args...); err == nil {
			t.Errorf("RunCommand(%q, %q, %q, %q) = nil error, want rejection", tc.runID, tc.base, tc.script, tc.args)
		}
	}
	if _, err := RunCommand("", "b", "/p/setup.sh"); err == nil || !strings.Contains(err.Error(), "ssh: run command: ") {
		t.Errorf("RunCommand empty run id error = %v, want ssh: run command: prefix", err)
	}
}

func TestRsyncPathExact(t *testing.T) {
	got, err := RsyncPath("0123456789abcdef0123456789abcdef", "/home/spark/.spark-pair-logs/peer.Abc123/setup.sh")
	if err != nil {
		t.Fatalf("RsyncPath: %v", err)
	}
	want := "SPARK_RUN_ID=0123456789abcdef0123456789abcdef bash /home/spark/.spark-pair-logs/peer.Abc123/setup.sh _run-command provisional rsync"
	if got != want {
		t.Errorf("RsyncPath\ngot:  %q\nwant: %q", got, want)
	}
}

func TestRsyncPathErrors(t *testing.T) {
	for _, tc := range [][2]string{{"", "/p/setup.sh"}, {"r", ""}, {"r\x00", "/p/setup.sh"}} {
		if _, err := RsyncPath(tc[0], tc[1]); err == nil {
			t.Errorf("RsyncPath(%q, %q) = nil error, want rejection", tc[0], tc[1])
		}
	}
}

func TestRollbackPeerCommandExact(t *testing.T) {
	got, err := RollbackPeerCommand("/home/spark/.spark-pair-logs/peer.Abc123/setup.sh", "0123456789abcdef0123456789abcdef")
	if err != nil {
		t.Fatalf("RollbackPeerCommand: %v", err)
	}
	want := "bash /home/spark/.spark-pair-logs/peer.Abc123/setup.sh _rollback-local 0123456789abcdef0123456789abcdef --coordinator"
	if got != want {
		t.Errorf("RollbackPeerCommand\ngot:  %q\nwant: %q", got, want)
	}
}

func TestRollbackPeerCommandErrors(t *testing.T) {
	for _, tc := range [][2]string{{"", "r"}, {"/p/setup.sh", ""}, {"/p/setup.sh\x00", "r"}} {
		if _, err := RollbackPeerCommand(tc[0], tc[1]); err == nil {
			t.Errorf("RollbackPeerCommand(%q, %q) = nil error, want rejection", tc[0], tc[1])
		}
	}
}

func TestStageSetupCommandExact(t *testing.T) {
	got, err := StageSetupCommand("/home/spark/.spark-pair-logs/peer.Abc123")
	if err != nil {
		t.Fatalf("StageSetupCommand: %v", err)
	}
	want := "cat > /home/spark/.spark-pair-logs/peer.Abc123/setup.sh; chmod 700 /home/spark/.spark-pair-logs/peer.Abc123/setup.sh"
	if got != want {
		t.Errorf("StageSetupCommand\ngot:  %q\nwant: %q", got, want)
	}
}

func TestStageSetupCommandErrors(t *testing.T) {
	for _, dir := range []string{"", "relative/peer.Abc", "/tmp/\nbad", "/tmp/\x00bad"} {
		if _, err := StageSetupCommand(dir); err == nil {
			t.Errorf("StageSetupCommand(%q) = nil error, want rejection", dir)
		}
	}
}

func TestShellQuote(t *testing.T) {
	cases := []struct {
		in, want string
	}{
		{"", "''"},
		{"simple", "simple"},
		{"has space", `has\ space`},
		{"single'quote", `single\'quote`},
		{"a'b", `a\'b`},
		{"'", `\'`},
		{"café", "café"},
		{"λ", "λ"},
		{"😀", "😀"},
		{"日本語", "日本語"},
		{"héllo world", `héllo\ world`},
		{"uni-café-λ", "uni-café-λ"},
		{"line1\nline2", `$'line1\nline2'`},
		{"a\tb", `$'a\tb'`},
		{"a\rb", `$'a\rb'`},
		{"a\x07b", `$'a\ab'`},
		{"a\x1bb", `$'a\Eb'`},
		{"a\x01b", `$'a\001b'`},
		{"a\x7fb", `$'a\177b'`},
		{"a,b", `a\,b`},
		{"a:b/c=d", "a:b/c=d"},
		{"a@b%c+d", "a@b%c+d"},
		{"a#b", "a#b"},
		{"#a", `\#a`},
		{"#", `\#`},
		{"a~b", "a~b"},
		{"~a", `\~a`},
		{"~", `\~`},
		{"~~", `\~~`},
		{"##", `\##`},
		{"a$b", `a\$b`},
		{"a\"b", `a\"b`},
		{"a\\b", `a\\b`},
		{"a;b", `a\;b`},
		{"a&b", `a\&b`},
		{"a!b", `a\!b`},
		{"a*b", `a\*b`},
		{"a?b", `a\?b`},
		{"a[b", `a\[b`},
		{"a`b", "a\\`b"},
		{" ", `\ `},
		{" a", `\ a`},
		{"a ", `a\ `},
		{"192.168.100.10", "192.168.100.10"},
		{"_rollback-local", "_rollback-local"},
		{"--coordinator", "--coordinator"},
		{"/home/spark/.spark-pair-logs/peer.Abc123/setup.sh", "/home/spark/.spark-pair-logs/peer.Abc123/setup.sh"},
		{"ControlMaster=yes", "ControlMaster=yes"},
		{`cat > "$1" && chmod 600 "$1"`, `cat\ \>\ \"\$1\"\ \&\&\ chmod\ 600\ \"\$1\"`},
	}
	for _, tc := range cases {
		got, err := shellQuote(tc.in)
		if err != nil {
			t.Errorf("shellQuote(%q) error: %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("shellQuote(%q)\ngot:  %q\nwant: %q", tc.in, got, tc.want)
		}
	}
}

func TestShellQuoteANSIContent(t *testing.T) {
	// In $'...' form only backslash, single quote and controls escape;
	// spaces, commas, ! and double quotes stay literal.
	cases := []struct {
		in, want string
	}{
		{"a\n,b", `$'a\n,b'`},
		{"a\n b", `$'a\n b'`},
		{"a\n!b", `$'a\n!b'`},
		{`a"b` + "\tc", `$'a"b\tc'`},
		{"a\n'b", `$'a\n\'b'`},
		{"café\nb", "$'café\\nb'"},
	}
	for _, tc := range cases {
		got, err := shellQuote(tc.in)
		if err != nil {
			t.Errorf("shellQuote(%q) error: %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("shellQuote(%q)\ngot:  %q\nwant: %q", tc.in, got, tc.want)
		}
	}
}

func TestShellQuoteInvalidUTF8(t *testing.T) {
	in := string([]byte{'a', 0xff, 'b'})
	got, err := shellQuote(in)
	if err != nil {
		t.Fatalf("shellQuote invalid: %v", err)
	}
	want := `$'a\377b'`
	if got != want {
		t.Errorf("shellQuote invalid utf8\ngot:  %q\nwant: %q", got, want)
	}
}

func TestShellQuoteNUL(t *testing.T) {
	if _, err := shellQuote("a\x00b"); err == nil {
		t.Error("shellQuote with NUL = nil error, want rejection")
	}
}
