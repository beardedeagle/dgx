package sysctl

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestFstabNoatimeMissing(t *testing.T) {
	existing := "# keep this comment\n" +
		"none / tmpfs defaults,nosuid,nodev,relatime 0 0\n" +
		"proc /proc proc defaults 0 0\n"
	got, err := FstabNoatime(existing)
	if err != nil {
		t.Fatalf("FstabNoatime: %v", err)
	}
	want := "# keep this comment\n" +
		"none / tmpfs defaults,nosuid,nodev,relatime,noatime 0 0\n" +
		"proc /proc proc defaults 0 0\n"
	if got != want {
		t.Errorf("FstabNoatime()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestFstabNoatimeAlreadySet(t *testing.T) {
	existing := "# keep this comment\n" +
		"none / tmpfs defaults,nosuid,nodev,relatime,noatime 0 0\n" +
		"proc /proc proc defaults 0 0\n"
	got, err := FstabNoatime(existing)
	if err != nil {
		t.Fatalf("FstabNoatime: %v", err)
	}
	if got != existing {
		t.Errorf("FstabNoatime() = %q, want unchanged %q", got, existing)
	}
}

func TestFstabNoatimeNoRoot(t *testing.T) {
	for _, existing := range []string{
		"",
		"# only a comment\nproc /proc proc defaults 0 0\n",
		"proc /proc proc defaults 0 0\n",
		"# root / tmpfs noatime 0 0\nproc /proc proc defaults 0 0\n",
	} {
		if _, err := FstabNoatime(existing); err == nil {
			t.Errorf("FstabNoatime(%q) = nil error, want no-root rejection", existing)
		}
	}
}

func TestFstabNoatimeCommentHandling(t *testing.T) {
	// A comment line whose second field is "/" must not count as root.
	existing := "# / tmpfs defaults 0 0\n" +
		"/dev/sda1 / ext4 defaults,relatime 0 1\n"
	got, err := FstabNoatime(existing)
	if err != nil {
		t.Fatalf("FstabNoatime: %v", err)
	}
	want := "# / tmpfs defaults 0 0\n" +
		"/dev/sda1 / ext4 defaults,relatime,noatime 0 1\n"
	if got != want {
		t.Errorf("FstabNoatime()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestFstabNoatimeSubstringIsNotToken(t *testing.T) {
	// "noatimes" must not satisfy the (^|,)noatime(,|$) check.
	existing := "/dev/sda1 / ext4 defaults,noatimes 0 1\n"
	got, err := FstabNoatime(existing)
	if err != nil {
		t.Fatalf("FstabNoatime: %v", err)
	}
	if want := "/dev/sda1 / ext4 defaults,noatimes,noatime 0 1\n"; got != want {
		t.Errorf("FstabNoatime() = %q, want %q", got, want)
	}
}

func TestFstabNoatimeRebuildsRootLine(t *testing.T) {
	// awk rebuilds the edited line with single spaces and adds the
	// terminating newline when the input lacks one.
	existing := "/dev/sda1   /   ext4   defaults  0  1"
	got, err := FstabNoatime(existing)
	if err != nil {
		t.Fatalf("FstabNoatime: %v", err)
	}
	if want := "/dev/sda1 / ext4 defaults,noatime 0 1\n"; got != want {
		t.Errorf("FstabNoatime() = %q, want %q", got, want)
	}
}

func decodeJSON(t *testing.T, raw []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("merged config is not JSON: %v\n%s", err, raw)
	}
	return m
}

func TestDockerDaemonJSONEmptyGeneratesDefaults(t *testing.T) {
	got, err := DockerDaemonJSON(nil)
	if err != nil {
		t.Fatalf("DockerDaemonJSON(nil): %v", err)
	}
	m := decodeJSON(t, got)
	if m["log-driver"] != "json-file" {
		t.Errorf("log-driver = %v, want json-file", m["log-driver"])
	}
	lo, ok := m["log-opts"].(map[string]any)
	if !ok {
		t.Fatalf("log-opts = %v, want object", m["log-opts"])
	}
	if lo["max-size"] != "50m" || lo["max-file"] != "3" {
		t.Errorf("log-opts = %v, want max-size 50m max-file 3", lo)
	}
	if m["live-restore"] != true {
		t.Errorf("live-restore = %v, want true", m["live-restore"])
	}
	if m["userland-proxy"] != false {
		t.Errorf("userland-proxy = %v, want false", m["userland-proxy"])
	}
	if m["max-concurrent-downloads"] != float64(6) {
		t.Errorf("max-concurrent-downloads = %v, want 6", m["max-concurrent-downloads"])
	}
	du, ok := m["default-ulimits"].(map[string]any)
	if !ok {
		t.Fatalf("default-ulimits = %v, want object", m["default-ulimits"])
	}
	nofile, _ := du["nofile"].(map[string]any)
	if nofile["Hard"] != float64(1048576) || nofile["Soft"] != float64(1048576) || nofile["Name"] != "nofile" {
		t.Errorf("nofile = %v, want 1048576/1048576", nofile)
	}
	memlock, _ := du["memlock"].(map[string]any)
	if memlock["Hard"] != float64(-1) || memlock["Soft"] != float64(-1) || memlock["Name"] != "memlock" {
		t.Errorf("memlock = %v, want -1/-1", memlock)
	}
	if strings.HasSuffix(string(got), "\n") {
		t.Errorf("merged config ends with newline, want none (original implementation json.dump indent=2)")
	}
}

func TestDockerDaemonJSONPreservesExistingKeys(t *testing.T) {
	existing := []byte(`{"debug": true, "proxies": {"http-proxy": "http://fixture.invalid"}, "live-restore": false, "log-driver": "journald", "log-opts": {"foo": "bar"}, "default-ulimits": {"custom": {"Name": "custom"}}}`)
	got, err := DockerDaemonJSON(existing)
	if err != nil {
		t.Fatalf("DockerDaemonJSON: %v", err)
	}
	m := decodeJSON(t, got)
	if m["debug"] != true {
		t.Errorf("debug = %v, want true (preserved)", m["debug"])
	}
	proxies, _ := m["proxies"].(map[string]any)
	if proxies["http-proxy"] != "http://fixture.invalid" {
		t.Errorf("proxies = %v, want http-proxy preserved", proxies)
	}
	if m["live-restore"] != false {
		t.Errorf("live-restore = %v, want false (explicit value kept)", m["live-restore"])
	}
	if m["log-driver"] != "journald" {
		t.Errorf("log-driver = %v, want journald", m["log-driver"])
	}
	lo, _ := m["log-opts"].(map[string]any)
	if lo["foo"] != "bar" {
		t.Errorf("log-opts = %v, want foo preserved", lo)
	}
	if _, present := lo["max-size"]; present {
		t.Errorf("log-opts gained max-size for non-json driver: %v", lo)
	}
	du, _ := m["default-ulimits"].(map[string]any)
	if _, present := du["custom"]; !present {
		t.Errorf("default-ulimits = %v, want custom preserved", du)
	}
	if _, present := du["nofile"]; !present {
		t.Errorf("default-ulimits = %v, want nofile added", du)
	}
}

func TestDockerDaemonJSONKeepsExplicitLogOpts(t *testing.T) {
	existing := []byte(`{"log-driver": "local", "log-opts": {"max-size": "10m"}}`)
	got, err := DockerDaemonJSON(existing)
	if err != nil {
		t.Fatalf("DockerDaemonJSON: %v", err)
	}
	lo := decodeJSON(t, got)["log-opts"].(map[string]any)
	if lo["max-size"] != "10m" {
		t.Errorf("max-size = %v, want 10m (explicit kept)", lo["max-size"])
	}
	if lo["max-file"] != "3" {
		t.Errorf("max-file = %v, want 3 (default added)", lo["max-file"])
	}
}

func TestDockerDaemonJSONAlwaysReplacesUlimits(t *testing.T) {
	existing := []byte(`{"default-ulimits": {"nofile": {"Name": "nofile", "Hard": 1024, "Soft": 1024}}}`)
	got, err := DockerDaemonJSON(existing)
	if err != nil {
		t.Fatalf("DockerDaemonJSON: %v", err)
	}
	du := decodeJSON(t, got)["default-ulimits"].(map[string]any)
	nofile := du["nofile"].(map[string]any)
	if nofile["Hard"] != float64(1048576) {
		t.Errorf("nofile Hard = %v, want 1048576 (always replaced)", nofile["Hard"])
	}
}

func TestDockerDaemonJSONInvalid(t *testing.T) {
	for _, existing := range [][]byte{
		[]byte(`[]`),
		[]byte(`"string"`),
		[]byte(`null`),
		[]byte(`{"log-opts": "not-an-object"}`),
		[]byte(`{"default-ulimits": [1,2]}`),
		[]byte(`{not json}`),
		[]byte(`   `),
	} {
		if _, err := DockerDaemonJSON(existing); err == nil {
			t.Errorf("DockerDaemonJSON(%s) = nil error, want rejection", existing)
		}
	}
}
