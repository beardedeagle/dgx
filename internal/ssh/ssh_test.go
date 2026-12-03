package ssh

import (
	"bytes"
	"reflect"
	"strings"
	"testing"
	"time"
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

func TestConfigFromArgsBaseWithoutIdentity(t *testing.T) {
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	cfg, err := ConfigFromArgs(append(base, "sync-spark-1", "hostname"))
	if err != nil {
		t.Fatalf("ConfigFromArgs: %v", err)
	}
	if cfg.User != "" || cfg.Host != "sync-spark-1" || cfg.Port != 22 {
		t.Errorf("dest = %q@%q:%d, want \"\"@\"sync-spark-1\":22", cfg.User, cfg.Host, cfg.Port)
	}
	if len(cfg.IdentityFiles) != 0 {
		t.Errorf("IdentityFiles = %q, want empty", cfg.IdentityFiles)
	}
	if cfg.StrictHostKeyChecking != "yes" || !cfg.BatchMode {
		t.Errorf("Strict=%q Batch=%v, want yes/true", cfg.StrictHostKeyChecking, cfg.BatchMode)
	}
	if cfg.ConnectTimeout != 8*time.Second || cfg.ServerAliveInterval != 5*time.Second || cfg.ServerAliveCountMax != 3 {
		t.Errorf("timeouts = %v/%v/%d, want 8s/5s/3", cfg.ConnectTimeout, cfg.ServerAliveInterval, cfg.ServerAliveCountMax)
	}
	if cfg.ControlMaster || cfg.ControlPersist || cfg.Background || cfg.NoCommand {
		t.Errorf("mux flags = %+v, want all false", cfg)
	}
	if !reflect.DeepEqual(cfg.RemoteCommand, []string{"hostname"}) {
		t.Errorf("RemoteCommand = %q, want [hostname]", cfg.RemoteCommand)
	}
}

func TestConfigFromArgsBaseWithIdentity(t *testing.T) {
	base, err := BaseArgs("/home/spark/.ssh/id_ed25519_shared", true)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	cfg, err := ConfigFromArgs(append(base, "spark@peer-1", "hostname"))
	if err != nil {
		t.Fatalf("ConfigFromArgs: %v", err)
	}
	if cfg.User != "spark" || cfg.Host != "peer-1" {
		t.Errorf("dest = %q@%q, want spark@peer-1", cfg.User, cfg.Host)
	}
	if !reflect.DeepEqual(cfg.IdentityFiles, []string{"/home/spark/.ssh/id_ed25519_shared"}) {
		t.Errorf("IdentityFiles = %q, want the -i path", cfg.IdentityFiles)
	}
}

func TestConfigFromArgsConnect(t *testing.T) {
	args, err := ConnectArgs("yes", "/tmp/spark-ssh.ABC/control")
	if err != nil {
		t.Fatalf("ConnectArgs: %v", err)
	}
	cfg, err := ConfigFromArgs(append(args, "spark@peer-1"))
	if err != nil {
		t.Fatalf("ConfigFromArgs: %v", err)
	}
	if !cfg.ControlMaster || !cfg.ControlPersist || cfg.ControlPersistDuration != 0 {
		t.Errorf("master/persist = %v/%v/%v, want true/true/0", cfg.ControlMaster, cfg.ControlPersist, cfg.ControlPersistDuration)
	}
	if cfg.ControlSocketPath != "/tmp/spark-ssh.ABC/control" {
		t.Errorf("ControlSocketPath = %q, want /tmp/spark-ssh.ABC/control", cfg.ControlSocketPath)
	}
	if !cfg.NoCommand || !cfg.Background {
		t.Errorf("N/f = %v/%v, want true/true (from -MNf)", cfg.NoCommand, cfg.Background)
	}
	if cfg.StrictHostKeyChecking != "yes" || cfg.BatchMode {
		t.Errorf("Strict/Batch = %q/%v, want yes/false (ConnectArgs sets no BatchMode)", cfg.StrictHostKeyChecking, cfg.BatchMode)
	}
	if len(cfg.RemoteCommand) != 0 {
		t.Errorf("RemoteCommand = %q, want empty for master", cfg.RemoteCommand)
	}
	args2, err := ConnectArgs("accept-new", "/tmp/spark-ssh.XYZ/control")
	if err != nil {
		t.Fatalf("ConnectArgs accept-new: %v", err)
	}
	cfg2, err := ConfigFromArgs(append(args2, "peer-1"))
	if err != nil {
		t.Fatalf("ConfigFromArgs accept-new: %v", err)
	}
	if cfg2.StrictHostKeyChecking != "accept-new" {
		t.Errorf("Strict = %q, want accept-new", cfg2.StrictHostKeyChecking)
	}
}

func TestConfigFromArgsCallers(t *testing.T) {
	// check.go style: explicit user, ConnectTimeout=5, no StrictHostKeyChecking.
	checkCfg, err := ConfigFromArgs([]string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "spark@peer", "hostname"})
	if err != nil {
		t.Fatalf("check style: %v", err)
	}
	if checkCfg.ConnectTimeout != 5*time.Second || checkCfg.StrictHostKeyChecking != "" {
		t.Errorf("check timeout/strict = %v/%q, want 5s/empty", checkCfg.ConnectTimeout, checkCfg.StrictHostKeyChecking)
	}
	if !reflect.DeepEqual(checkCfg.RemoteCommand, []string{"hostname"}) {
		t.Errorf("check RemoteCommand = %q, want [hostname]", checkCfg.RemoteCommand)
	}
	// doctor_peers.go style: bash -s probe keeps both words.
	doctorCfg, err := ConfigFromArgs([]string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "spark@target", "bash", "-s"})
	if err != nil {
		t.Fatalf("doctor style: %v", err)
	}
	if !reflect.DeepEqual(doctorCfg.RemoteCommand, []string{"bash", "-s"}) {
		t.Errorf("doctor RemoteCommand = %q, want [bash -s]", doctorCfg.RemoteCommand)
	}
	if doctorCfg.User != "spark" || doctorCfg.Host != "target" {
		t.Errorf("doctor dest = %q@%q, want spark@target", doctorCfg.User, doctorCfg.Host)
	}
}

func TestConfigFromArgsPortAndUser(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		port int
	}{
		{"separate -p", []string{"-p", "2222", "user@host", "hostname"}, 2222},
		{"attached -p", []string{"-p2222", "user@host", "hostname"}, 2222},
		{"-o Port", []string{"-o", "Port=2223", "user@host", "hostname"}, 2223},
		{"attached -o", []string{"-oPort=2224", "user@host", "hostname"}, 2224},
	} {
		cfg, err := ConfigFromArgs(tc.args)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if cfg.Port != tc.port {
			t.Errorf("%s: Port = %d, want %d", tc.name, cfg.Port, tc.port)
		}
	}
	cfg, err := ConfigFromArgs([]string{"-l", "alice", "host", "hostname"})
	if err != nil {
		t.Fatalf("-l: %v", err)
	}
	if cfg.User != "alice" || cfg.Host != "host" {
		t.Errorf("-l dest = %q@%q, want alice@host", cfg.User, cfg.Host)
	}
}

func TestConfigFromArgsRemoteDashWords(t *testing.T) {
	// Words after the destination are remote words even with a
	// leading dash; they are never options.
	cfg, err := ConfigFromArgs([]string{"peer", "bash", "-c", "echo hi"})
	if err != nil {
		t.Fatalf("ConfigFromArgs: %v", err)
	}
	if !reflect.DeepEqual(cfg.RemoteCommand, []string{"bash", "-c", "echo hi"}) {
		t.Errorf("RemoteCommand = %q, want [bash -c echo hi]", cfg.RemoteCommand)
	}
	cfg2, err := ConfigFromArgs([]string{"--", "-badhost", "hostname"})
	if err != nil {
		t.Fatalf("ConfigFromArgs --: %v", err)
	}
	if cfg2.Host != "-badhost" || !reflect.DeepEqual(cfg2.RemoteCommand, []string{"hostname"}) {
		t.Errorf("-- dest = %q remote=%q, want -badhost/[hostname]", cfg2.Host, cfg2.RemoteCommand)
	}
}

func TestConfigFromArgsErrors(t *testing.T) {
	connect, err := ConnectArgs("yes", "/tmp/c")
	if err != nil {
		t.Fatalf("ConnectArgs: %v", err)
	}
	cases := [][]string{
		nil,
		{},
		{"-o", "BatchMode=yes"},
		connect,
		{"-o", "UnknownOpt=1", "host", "cmd"},
		{"-z", "host", "cmd"},
		{"-o", "BatchMode", "host", "cmd"},
		{"-o"},
		{"-i"},
		{"-p", "abc", "host", "cmd"},
		{"-p", "70000", "host", "cmd"},
		{"-i", "", "host", "cmd"},
		{"@host", "cmd"},
		{"user@", "cmd"},
		{"\x00"},
		{"-o", "StrictHostKeyChecking=maybe", "host", "cmd"},
		{"-o", "ConnectTimeout=-1", "host", "cmd"},
		{"-o", "BatchMode=maybe", "host", "cmd"},
	}
	for _, args := range cases {
		if _, err := ConfigFromArgs(args); err == nil {
			t.Errorf("ConfigFromArgs(%q) = nil error, want rejection", args)
		} else if !strings.HasPrefix(err.Error(), "ssh: parse args: ") {
			t.Errorf("ConfigFromArgs(%q) error = %v, want ssh: parse args: prefix", args, err)
		}
	}
}

func TestRunParseErrorKeepsRunPrefix(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code, err := Run([]string{"-o", "UnknownOpt=1", "host", "cmd"}, nil, &stdout, &stderr)
	if err == nil {
		t.Fatal("Run unknown option = nil error, want rejection")
	}
	if !strings.HasPrefix(err.Error(), "ssh: run: ") {
		t.Errorf("Run error = %v, want ssh: run: prefix", err)
	}
	if code == 0 {
		t.Error("Run unknown option exit 0, want non-zero")
	}
}

func TestRunWithConfigHostname(t *testing.T) {
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	cfg, err := ConfigFromArgs(append(base, "sync-spark-1", "hostname"))
	if err != nil {
		t.Fatalf("ConfigFromArgs: %v", err)
	}
	var stdout, stderr bytes.Buffer
	code, err := RunWithConfig(cfg, nil, &stdout, &stderr)
	if err != nil {
		t.Fatalf("RunWithConfig hostname: %v", err)
	}
	if code != 0 {
		t.Fatalf("RunWithConfig hostname: exit %d, want 0 (stderr: %s)", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "spark-1") {
		t.Errorf("RunWithConfig hostname stdout = %q, want substring spark-1", stdout.String())
	}
}
