package equiv

import (
	"bufio"
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/tx"
)

//go:embed testdata/serving-docker.py
var servingDockerFixture string

// TestOracleServingDecisionDiff compares the real token-gated launch and
// recovery dispatchers against a private hosts and Docker fixture.
func TestOracleServingDecisionDiff(t *testing.T) {
	if os.Getenv("DGX_EQUIV_SERVING") == "" {
		t.Skip("requires the private serving hosts and sysfs fixture")
	}
	assertFileContents(t, "/etc/hosts", "127.0.0.1 localhost\n# spark-pair-begin\n127.0.0.10 dgx-fixture-head-cx0\n127.0.0.11 dgx-fixture-peer-cx0\n# spark-pair-end\n")
	assertFileContents(t, "/sys/class/net/railtest0/carrier", "1\n")
	if hostname, err := os.Hostname(); err != nil || hostname != "dgx-fixture-head" {
		t.Fatalf("serving fixture hostname = %q, %v", hostname, err)
	}
	commands := compileOraclePair(t)
	const token = "a1b2c3d4e5f60123456789abcdefabcd"
	const apiKey = "test-probe-key"
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" || r.Header.Get("Authorization") != "Bearer "+apiKey {
			http.Error(w, "wrong fixture probe route or token", http.StatusUnauthorized)
			return
		}
		_, _ = fmt.Fprint(w, `{"data":[{"id":"fixture-model"}]}`)
	}))
	defer api.Close()
	port := strings.TrimPrefix(api.URL, "http://127.0.0.1:")
	for _, entry := range commands {
		for _, accept := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/accept=%t", entry.name, accept), func(t *testing.T) {
				home := t.TempDir()
				entry := servingFixture(t, entry, home)
				ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
				defer cancel()
				cmd := entry.command(ctx, home, "", "_client-serve", token, "vllm", "fixture-model", "--no-ray", "--port", port, "--api-key", apiKey)
				cmd.Env = append(cmd.Env, "SPARK_STARTUP_TIMEOUT=8")
				input, err := cmd.StdinPipe()
				if err != nil {
					t.Fatal(err)
				}
				output, err := cmd.StdoutPipe()
				if err != nil {
					t.Fatal(err)
				}
				var stderr bytes.Buffer
				cmd.Stderr = &stderr
				if err := cmd.Start(); err != nil {
					t.Fatal(err)
				}
				waited := false
				t.Cleanup(func() {
					if !waited {
						cancel()
						_ = cmd.Wait()
					}
				})
				var lines []string
				scanner := bufio.NewScanner(output)
				for scanner.Scan() {
					lines = append(lines, scanner.Text())
					if scanner.Text() == "SPARK-READY "+token {
						break
					}
				}
				if len(lines) == 0 || lines[len(lines)-1] != "SPARK-READY "+token {
					err := cmd.Wait()
					waited = true
					t.Fatalf("serving failed to announce readiness: %v\n%s\n%s", err, strings.Join(lines, "\n"), stderr.String())
				}
				logDir := tx.LogDirFor(home)
				raw, err := os.ReadFile(filepath.Join(logDir, "active"))
				if err != nil {
					t.Fatal(err)
				}
				runID := strings.TrimSpace(string(raw))
				record := filepath.Join(logDir, "decision-"+runID)
				assertFileContents(t, record, runID+" pending\n")
				assertServingContainers(t, home, true, true)
				reply, exit, decision := "accept "+token, 0, "accepted done"
				if !accept {
					reply, exit, decision = "accept "+strings.Repeat("0", len(token)), 1, "abort"
				}
				if _, err := fmt.Fprintln(input, reply); err != nil {
					t.Fatal(err)
				}
				if err := input.Close(); err != nil {
					t.Fatal(err)
				}
				for scanner.Scan() {
					lines = append(lines, scanner.Text())
				}
				err = cmd.Wait()
				waited = true
				if cmd.ProcessState.ExitCode() != exit {
					t.Fatalf("serving decision should exit %d: %v\n%s\n%s", exit, err, strings.Join(lines, "\n"), stderr.String())
				}
				assertFileContents(t, record, runID+" "+decision+"\n")
				assertAbsent(t, filepath.Join(logDir, "active"))
				assertServingContainers(t, home, accept, false)
			})
		}
	}
}

func servingFixture(t *testing.T, entry fixtureCLI, home string) fixtureCLI {
	t.Helper()
	bin := filepath.Join(home, "bin")
	if err := os.Mkdir(bin, 0o700); err != nil {
		t.Fatal(err)
	}
	for name, script := range map[string]string{
		"docker":       servingDockerFixture,
		"id":           "#!/bin/sh\nprintf 'docker\n'\n",
		"ibdev2netdev": "#!/bin/sh\nprintf 'mlx5_0 port 1 ==> railtest0 (Up)\n'\n",
		"ssh":          "#!/bin/bash\n[[ \" $* \" == *' dgx-fixture@dgx-fixture-peer-cx0 '* ]] || exit 97\nDGX_FIXTURE_NODE=peer exec bash -c \"${!#}\"\n",
		"sudo":         "#!/bin/sh\nexit 98\n",
	} {
		writeFixture(t, filepath.Join(bin, name), script, 0o700)
	}
	writeFixture(t, filepath.Join(home, ".spark-fabric.env"), "export SPARK_NODE_INDEX=1\n", 0o600)
	for _, node := range []string{"local", "peer"} {
		digit := "c"
		if node == "peer" {
			digit = "d"
		}
		prefix, owner := "io.dgx", "dgx"
		if entry.name == "oracle" {
			prefix, owner = "io.spark-pair", "spark-pair-setup"
		}
		record := fmt.Sprintf(`{"%s":{"name":"spark-vllm","running":%t,"labels":{"%s.owner":"%s","%s.service":"vllm","%s.transaction":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}`, strings.Repeat(digit, 64), node == "local", prefix, owner, prefix, prefix)
		writeFixture(t, filepath.Join(home, node+".json"), record, 0o600)
	}
	if entry.name == "oracle" {
		raw, err := os.ReadFile(entry.args[0])
		if err != nil {
			t.Fatal(err)
		}
		const dispatch = "\ncase \"${1:-}\" in\n"
		cut := strings.LastIndex(string(raw), dispatch)
		if cut < 0 {
			t.Fatal("oracle dispatcher not found")
		}
		// The same serving transport guards as the Bash launcher tests.
		const guards = `
serving_prepare_peer() { :; }
serving_remote() { local node="$1"; shift 2; (export DGX_FIXTURE_NODE=peer; "$@"); }
`
		file := filepath.Join(home, "oracle.sh")
		writeFixture(t, file, string(raw[:cut])+guards+string(raw[cut:]), 0o600)
		entry.args = []string{file}
	}
	return entry
}

func assertServingContainers(t *testing.T, home string, replacements, retained bool) {
	t.Helper()
	for _, node := range []string{"local", "peer"} {
		raw, err := os.ReadFile(filepath.Join(home, node+".json"))
		if err != nil {
			t.Fatal(err)
		}
		var containers map[string]struct {
			Name    string `json:"name"`
			Running bool   `json:"running"`
		}
		if err := json.Unmarshal(raw, &containers); err != nil {
			t.Fatal(err)
		}
		oldDigit, newDigit := "c", "e"
		if node == "peer" {
			oldDigit, newDigit = "d", "f"
		}
		original, oldFound := containers[strings.Repeat(oldDigit, 64)]
		replacement, newFound := containers[strings.Repeat(newDigit, 64)]
		if oldFound != (retained || !replacements) || newFound != replacements {
			t.Fatalf("%s has unexpected containers: %s", node, raw)
		}
		if replacements && (replacement.Name != "spark-vllm" || !replacement.Running) {
			t.Fatalf("%s replacement is not active: %s", node, raw)
		}
		if retained && (!strings.HasPrefix(original.Name, "spark-vllm.previous-") || original.Running) {
			t.Fatalf("%s original is not retained: %s", node, raw)
		}
		if !replacements && (original.Name != "spark-vllm" || original.Running != (node == "local")) {
			t.Fatalf("%s original state was not restored: %s", node, raw)
		}
	}
}
