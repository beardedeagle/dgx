package commands

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestSGLangRingChecksResolvedLayoutBeforeWorkers(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("requires fixture Python")
	}
	root := t.TempDir()
	writeServingNCCLFixture(t, root, "sglang/launch_server.py", `import os
from types import SimpleNamespace

def load_plugins():
    pass

def prepare_server_args(argv):
    assert argv == ["--model-path", "fixture/model"]
    return SimpleNamespace(
        tp_size=4, pp_size=1, nnodes=4, node_rank=0, dist_init_addr="192.0.2.1:5000",
        resolve_once=resolve_once,
    )

def resolve_once():
    global resolved
    resolved = SimpleNamespace(
        tp_size=4, pp_size=1, nnodes=4, node_rank=0, dist_init_addr="192.0.2.1:5000",
        dp_size=1, ep_size=int(os.environ["FIXTURE_EP"]), attn_dp_size=1, attn_cp_size=1,
        moe_dp_size=1, moe_a2a_backend="none", use_ray=False, encoder_only=False, smg_grpc_mode=False,
    )

def resolving_view(args):
    global inspected
    inspected = args
    return resolved

def run_server(args):
    assert args is inspected
    print("worker launch")

def kill_process_tree(pid, include_parent):
    assert pid == os.getpid() and not include_parent
`)
	for _, ep := range []string{"1", "4"} {
		t.Run("EP="+ep, func(t *testing.T) {
			cmd := exec.CommandContext(t.Context(), python, "-", "--sglang-ring", "--model-path", "fixture/model")
			cmd.Env = append(cmd.Environ(), "PYTHONPATH="+root, "FIXTURE_EP="+ep)
			cmd.Stdin = bytes.NewReader(servingNCCLProbePayload)
			out, err := cmd.CombinedOutput()
			if ep == "1" {
				if err != nil || strings.TrimSpace(string(out)) != "worker launch" {
					t.Fatalf("compatible resolved layout: %v: %s", err, out)
				}
			} else if err == nil || strings.Contains(string(out), "worker launch") || !strings.Contains(string(out), "SGLang ring preflight: resolved layout") {
				t.Fatalf("model-derived EP started workers: %v: %s", err, out)
			}
		})
	}
}

func TestServingNCCLEvidence(t *testing.T) {
	const digest = "6a14077b4ddb5a32a9b504fc34d6b864921bb44e3645a93c043b6d6fce39c9f0"
	const path = "/opt/vendor runtime/libnccl.so.2"
	const custom = `{"mode":"custom"}`
	builtin := fmt.Sprintf(`{"mode":"ready","torch_path":%q,"backend_path":%q,"version":23207,"sha256":%q,"routing":true}`, path, path, digest)
	older := strings.Replace(strings.Replace(builtin, `"ready"`, `"older"`, 1), `true`, `false`, 1)
	for _, tc := range []struct {
		name    string
		payload string
		want    servingNCCLEvidence
	}{
		{"bundled", builtin, servingNCCLEvidence{Mode: "ready", Version: 23207, SHA256: digest, Path: path}},
		{"older", older, servingNCCLEvidence{Mode: "older", Version: 23207, SHA256: digest, Path: path}},
		{"custom transport", custom, servingNCCLEvidence{Mode: "custom"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseServingNCCLEvidence(servingNCCLMarker + tc.payload + "\n")
			if err != nil || got != tc.want {
				t.Errorf("evidence = %+v, %v, want %+v", got, err, tc.want)
			}
		})
	}
	for _, tc := range []struct {
		name   string
		output string
	}{
		{"foreign output", "loader warning\n" + servingNCCLMarker + builtin},
		{"duplicate evidence", servingNCCLMarker + builtin + "\n" + servingNCCLMarker + builtin},
		{"trailing object", servingNCCLMarker + custom + custom},
		{"oversized", servingNCCLMarker + custom + strings.Repeat(" ", maxServingNCCLEvidence)},
		{"malformed", servingNCCLMarker + `{"mode":`},
		{"duplicate field", servingNCCLMarker + `{"mode":"older","mode":"custom"}`},
		{"unknown field", servingNCCLMarker + `{"mode":"custom","unexpected":true}`},
		{"custom with extra evidence", servingNCCLMarker + `{"mode":"custom","routing":null}`},
		{"different providers", servingNCCLMarker + strings.Replace(builtin, path, "/elsewhere/libnccl.so.2", 1)},
		{"invalid mount path", servingNCCLMarker + strings.ReplaceAll(builtin, path, "/opt,runtime/libnccl.so.2")},
		{"unexpected filename", servingNCCLMarker + strings.ReplaceAll(builtin, path, "/opt/libc.so.2")},
		{"invalid digest", servingNCCLMarker + strings.Replace(builtin, digest, strings.Repeat("z", 64), 1)},
		{"unknown version", servingNCCLMarker + strings.Replace(builtin, "23207", "0", 1)},
		{"routing mismatch", servingNCCLMarker + strings.Replace(builtin, "true", "false", 1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got, err := parseServingNCCLEvidence(tc.output); err == nil {
				t.Errorf("accepted invalid evidence %+v", got)
			}
		})
	}
}

func TestServingNCCLProbeProcess(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("requires Linux /proc/self/maps and dynamic loader")
	}
	python, pythonErr := exec.LookPath("python3")
	cc, ccErr := exec.LookPath("cc")
	if pythonErr != nil || ccErr != nil {
		t.Skip("requires fixture Python and C compiler")
	}
	root := t.TempDir()
	writeServingNCCLFixture(t, root, "torch.py", `import ctypes
import os

print("fixture Torch initialized", flush=True)
lib = ctypes.CDLL(os.environ["TORCH_TEST_LIB"], mode=ctypes.RTLD_GLOBAL)

class cuda:
    class nccl:
        version = staticmethod(lambda: ())
`)
	for _, path := range []string{
		"vllm/distributed/device_communicators/pynccl_wrapper.py",
		"sglang/srt/distributed/device_communicators/pynccl_wrapper.py",
	} {
		writeServingNCCLFixture(t, root, path, `import os

def find_nccl_library():
    return os.environ["ENGINE_TEST_LIB"]
`)
	}
	older := buildServingNCCLFixture(t, cc, root, "older", 23007, false)
	ready := buildServingNCCLFixture(t, cc, root, "ready", 23207, true)
	other := buildServingNCCLFixture(t, cc, root, "other", 23208, true)
	outside := filepath.Join(filepath.Dir(other), "libother.so")
	data, err := os.ReadFile(other)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(outside, data, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, engine := range []string{"vllm", "sglang"} {
		t.Run(engine, func(t *testing.T) {
			for _, tc := range []struct {
				library string
				mode    string
				version int
				env     []string
			}{
				{ready, "ready", 23207, nil},
				{older, "older", 23007, []string{"NCCL_IB_DISABLE=0", "NCCL_NET_PLUGIN=NoNe", "NCCL_NET=ib"}},
			} {
				t.Run(tc.mode, func(t *testing.T) {
					env := append([]string{"TORCH_TEST_LIB=" + tc.library, "ENGINE_TEST_LIB=" + tc.library}, tc.env...)
					out, stderr, err := runServingNCCLFixture(t, python, root, engine, env...)
					if err != nil || !strings.Contains(stderr, "fixture Torch initialized") {
						t.Fatalf("probe failed: %v\n%s", err, stderr)
					}
					data, err := os.ReadFile(tc.library)
					if err != nil {
						t.Fatal(err)
					}
					want := servingNCCLEvidence{
						Mode: tc.mode, Version: tc.version, SHA256: fmt.Sprintf("%x", sha256.Sum256(data)), Path: tc.library,
					}
					if got, err := parseServingNCCLEvidence(out); err != nil || got != want {
						t.Errorf("evidence = %+v, %v, want %+v", got, err, want)
					}
				})
			}
			t.Run("different engine runtime", func(t *testing.T) {
				out, stderr, err := runServingNCCLFixture(t, python, root, engine,
					"TORCH_TEST_LIB="+ready, "ENGINE_TEST_LIB="+other)
				if err == nil || out != "" || !strings.Contains(stderr, "did not load the same NCCL runtime") {
					t.Errorf("unexpected mismatch result %q, %q, %v", out, stderr, err)
				}
			})
			t.Run("symbol from unrecognized runtime", func(t *testing.T) {
				out, stderr, err := runServingNCCLFixture(t, python, root, engine,
					"TORCH_TEST_LIB="+ready, "ENGINE_TEST_LIB="+outside)
				if err == nil || out != "" || !strings.Contains(stderr, "does not bind to a mapped NCCL library") {
					t.Errorf("unexpected provider result %q, %q, %v", out, stderr, err)
				}
			})
			t.Run("explicit transport skips loader", func(t *testing.T) {
				out, stderr, err := runServingNCCLFixture(t, python, root, engine, "NCCL_IB_DISABLE=1")
				if err != nil || stderr != "" {
					t.Fatalf("explicit transport invoked loader: %v\n%s", err, stderr)
				}
				if got, err := parseServingNCCLEvidence(out); err != nil || got != (servingNCCLEvidence{Mode: "custom"}) {
					t.Errorf("custom evidence = %+v, %v", got, err)
				}
			})
		})
	}
}

func TestServingNCCLProbeDeadline(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("requires Linux probe process")
	}
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("requires fixture Python")
	}
	root := t.TempDir()
	writeServingNCCLFixture(t, root, "sitecustomize.py", `import signal

def short_deadline(seconds):
    if seconds not in (0, 60):
        raise ValueError("unexpected probe deadline")
    signal.setitimer(signal.ITIMER_REAL, 0.25 if seconds else 0)

signal.alarm = short_deadline
`)
	writeServingNCCLFixture(t, root, "torch.py", "import signal\nsignal.pause()\n")
	out, stderr, err := runServingNCCLFixture(t, python, root, "vllm")
	if err == nil || out != "" || !strings.Contains(stderr, "serving NCCL probe timed out") {
		t.Errorf("unexpected timeout result %q, %q, %v", out, stderr, err)
	}
}

func writeServingNCCLFixture(t *testing.T, root, name, source string) {
	t.Helper()
	path := filepath.Join(root, name)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(source), 0o600); err != nil {
		t.Fatal(err)
	}
}

func buildServingNCCLFixture(t *testing.T, cc, root, name string, version int, routing bool) string {
	t.Helper()
	path := filepath.Join(root, name, "libnccl.so.2")
	if err := os.Mkdir(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	source := fmt.Sprintf("int ncclGetVersion(int *v) { *v = %d; return 0; }\n", version)
	if routing {
		source += `const char *routing = "NCCL_IB_SUBNET_AWARE_ROUTING", *prefix = "NCCL_IB_SUBNET_PREFIX_LEN";`
	}
	cmd := exec.CommandContext(t.Context(), cc, "-x", "c", "-", "-shared", "-fPIC", "-Wl,-soname,libnccl.so.2", "-o", path)
	cmd.Stdin = strings.NewReader(source)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build NCCL fixture: %v\n%s", err, out)
	}
	return path
}

func runServingNCCLFixture(t *testing.T, python, root, engine string, env ...string) (string, string, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, "-", engine)
	cmd.Env = append([]string{"PYTHONPATH=" + root}, env...)
	cmd.Stdin = bytes.NewReader(servingNCCLProbePayload)
	cmd.WaitDelay = time.Second
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	return string(out), stderr.String(), err
}
