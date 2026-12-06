package commands

import (
	"archive/tar"
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestNativeServingRankPreservesArgumentsAndStatus(t *testing.T) {
	bin := t.TempDir()
	t.Setenv("PATH", bin)
	if err := os.WriteFile(filepath.Join(bin, "vllm"), []byte("#!/bin/sh\nprintf '%s\\n' \"$@\"\nexit 17\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	const model = "a model with '$HOME' and spaces"
	rank, err := parseServingStart([]string{"native", "vllm", "serve", model, "--port=8001"})
	if err != nil {
		t.Fatal(err)
	}
	var output bytes.Buffer
	err = rank.run(t.Context(), &output)
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 17 {
		t.Fatalf("rank exited with %v", err)
	}
	if output.String() != "serve\n"+model+"\n--port=8001\n" {
		t.Fatalf("engine received different arguments: %q", &output)
	}
}

func TestRayHeadWaitsForExactLiveMembership(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("requires fixture Python")
	}
	bin := t.TempDir()
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("PYTHONPATH", bin)
	const fixture = `calls=0

def is_initialized():
    return True

def nodes():
    global calls
    calls += 1
    if calls == 1:
        print("three alive", flush=True)
        return [{"Alive": True}] * 3
    print("two alive", flush=True)
    return [{"Alive": True}, {"Alive": False}, {"Alive": True}]
`
	for name, source := range map[string]string{
		"ray.py": fixture,
		"ray":    "#!/bin/sh\ntrap 'printf \"stopped Ray head\\n\"; exit 0' TERM\nwhile :; do /bin/sleep 0.1; done\n",
		"vllm":   "#!/bin/sh\nprintf 'started fixture vllm\\n'; exit \"$DGX_FIXTURE_ENGINE_EXIT\"\n",
	} {
		if err := os.WriteFile(filepath.Join(bin, name), []byte(source), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	rank, err := parseServingStart([]string{"ray-head", "127.0.0.1", "5", "2", "vllm", "serve", "model"})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []int{0, 17} {
		t.Setenv("DGX_FIXTURE_ENGINE_EXIT", strconv.Itoa(want))
		ctx, cancel := context.WithTimeout(t.Context(), 8*time.Second)
		var output bytes.Buffer
		err := rank.run(ctx, &servingRankLog{writer: &output})
		cancel()
		got := 0
		if err != nil {
			var status *exec.ExitError
			if !errors.As(err, &status) {
				t.Fatal(err)
			}
			got = status.ExitCode()
		}
		if got != want || output.String() != "three alive\ntwo alive\nstarted fixture vllm\nstopped Ray head\n" {
			t.Fatalf("Ray exit %d, want %d; output:\n%s", got, want, &output)
		}
	}
}

func TestPeerImageLoadUsesDockerEngineStream(t *testing.T) {
	const image = "image archive bytes"
	previous := sshRun
	defer func() { sshRun = previous }()
	sshRun = func(args []string, input io.Reader, output, _ io.Writer) (int, error) {
		if len(args) < 2 || !slices.Equal(args[len(args)-2:], []string{"user@peer", "docker system dial-stdio"}) {
			t.Errorf("unexpected peer endpoint: %q", args)
			return 1, nil
		}
		req, err := http.ReadRequest(bufio.NewReader(input))
		if err != nil {
			return 1, err
		}
		defer func() { _ = req.Body.Close() }()
		data, err := io.ReadAll(req.Body)
		if err != nil || string(data) != image || req.URL.Path != "/images/load" {
			t.Error("peer daemon did not receive the requested image archive")
			return 1, err
		}
		const result = "{\"stream\":\"Loaded image\"}\n"
		_, err = fmt.Fprintf(output, "HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s", len(result), result)
		return 0, err
	}
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	if err := loadPeerDockerImage(ctx, "user", "peer", nil, strings.NewReader(image)); err != nil {
		t.Fatal(err)
	}
}

func TestServingPeerDockerUsesLiteralFabricEnvironment(t *testing.T) {
	var reads, calls int
	r := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name != "ssh" {
			t.Fatalf("unexpected command %s", name)
		}
		switch command := args[len(args)-1]; command {
		case "cat .spark-fabric.env":
			reads++
			return "# Generated\nexport DOCKER_HOST='unix:///peer socket'\nexport LD_LIBRARY_PATH=\"/nccl:${LD_LIBRARY_PATH:-}\" # managed\nunset NCCL_PROTO\n", "", 0, nil
		case "printenv LD_LIBRARY_PATH":
			return "/inherited\n", "", 0, nil
		case "env -u NCCL_PROTO 'DOCKER_HOST=unix:///peer socket' LD_LIBRARY_PATH=/nccl:/inherited docker image inspect 'literal $image'":
			calls++
			return "ready", "", 0, nil
		default:
			t.Fatalf("unexpected peer command: %q", command)
			return "", "", 1, nil
		}
	}}
	env := serveEnv{user: "user", peerDockerEnv: make(map[string][]string)}
	for range 2 {
		out, _, code, err := servePeerDocker(r, env, "peer", "image", "inspect", "literal $image")
		if err != nil || code != 0 || out != "ready" {
			t.Fatalf("peer Docker operation: exit %d, output %q, err %v", code, out, err)
		}
	}
	if reads != 1 || calls != 2 {
		t.Fatalf("peer fabric reads %d, Docker calls %d", reads, calls)
	}
}

func TestServingRankRequiresInstalledLauncher(t *testing.T) {
	for _, fail := range []bool{false, true} {
		name := "start after copy"
		if fail {
			name = "reject failed copy"
		}
		t.Run(name, func(t *testing.T) {
			var operations []string
			f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, stdin []byte) (string, string, int, error) {
				if name == "id" {
					return "docker\n", "", 0, nil
				}
				if name != "docker" {
					t.Fatalf("unexpected executable %s", name)
				}
				operations = append(operations, args[0])
				switch args[0] {
				case "create":
					if !slices.Contains(args, servingStartPath) {
						t.Fatalf("create does not use the rank launcher: %q", args)
					}
					return testVLLMRankID + "\n", "", 0, nil
				case "cp":
					if !slices.Equal(args, []string{"cp", "-", testVLLMRankID + ":/"}) {
						t.Fatalf("launcher was copied to the wrong container: %q", args)
					}
					archive := tar.NewReader(bytes.NewReader(stdin))
					entry, err := archive.Next()
					if err != nil || entry.Name != strings.TrimPrefix(servingStartPath, "/") || entry.Mode != 0o755 || entry.Size == 0 {
						t.Fatalf("invalid launcher archive: %v, %v", entry, err)
					}
					if _, err := archive.Next(); !errors.Is(err, io.EOF) {
						t.Fatalf("unexpected archive entry or parse error: %v", err)
					}
					if fail {
						return "", "copy failed", 1, nil
					}
				case "start":
					if !slices.Equal(args, []string{"start", testVLLMRankID}) {
						t.Fatalf("wrong container started: %q", args)
					}
				default:
					t.Fatalf("unexpected Docker operation %q", args)
				}
				return "", "", 0, nil
			}}
			cmd := servingCommand{argv: []string{"native", "vllm", "serve", "model"}}
			err := startServingRank(f, serveEnv{}, "", "local", "spark-vllm", nil, "", "/cache:/cache", testImageID, cmd)
			want := []string{"create", "cp", "start"}
			if fail {
				want = []string{"create", "cp"}
			}
			if (err != nil) != fail || !slices.Equal(operations, want) {
				t.Fatalf("rank operations %v, want %v, error %v", operations, want, err)
			}
		})
	}
}

func TestRayGatewayStoresConfigInOwnedVolume(t *testing.T) {
	const config = `{"apps":{}}`
	const volume = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
	var calls []string
	gateway := rayGatewayState{caddyJSON: config, imageID: testImageID, mount: "type=bind,src=/certs,dst=/certs,readonly"}
	var mount = `1` + "\n" + fmt.Sprintf(`[{"Type":"volume","Name":%q,"Destination":%q}]`, volume, gatewayConfigMount)
	r := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, input []byte) (string, string, int, error) {
		if name == "id" {
			return "docker\n", "", 0, nil
		}
		calls = append(calls, args[0])
		switch args[0] {
		case "create":
			if !slices.Contains(args, "--read-only") || !slices.Contains(args, gatewayConfigLabel+"=1") ||
				!slices.Contains(args, "type=volume,dst="+gatewayConfigMount+",volume-nocopy") ||
				!slices.Equal(args[len(args)-6:], []string{"--entrypoint", "caddy", testImageID, "run", "--config", gatewayConfigMount + "/" + gatewayConfigName}) {
				t.Fatalf("gateway create args do not isolate and use persistent config: %q", args)
			}
			return testVLLMRankID + "\n", "", 0, nil
		case "cp":
			reader := tar.NewReader(bytes.NewReader(input))
			file, err := reader.Next()
			if err != nil || file.Name != gatewayConfigName || file.Mode != 0o444 ||
				!slices.Equal(args, []string{"cp", "-", testVLLMRankID + ":" + gatewayConfigMount + "/"}) {
				t.Fatalf("gateway config is not a read-only volume file: %v, %v, %q", file, err, args)
			}
			data, err := io.ReadAll(reader)
			if err != nil || string(data) != config {
				t.Fatal("gateway config bytes changed")
			}
		case "inspect":
			return mount, "", 0, nil
		}
		return "", "", 0, nil
	}}
	env := serveEnv{user: "user"}
	if err := startRayGateway(r, env, gateway, testTxID); err != nil {
		t.Fatal(err)
	}
	if err := removeServingContainer(r, env, "", "local", "ray-gateway", testVLLMRankID, true); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(calls, []string{"create", "cp", "start", "inspect", "rm"}) ||
		!slices.Equal(r.calls[len(r.calls)-1].Args, []string{"rm", "-f", "--volumes", testVLLMRankID}) {
		t.Fatalf("gateway launch or cleanup commands %q", calls)
	}
	mount = "1\n[]"
	if err := removeServingContainer(r, env, "", "local", "ray-gateway", testVLLMRankID, true); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.calls[len(r.calls)-1].Args, []string{"rm", "-f", testVLLMRankID}) {
		t.Fatal("removing a partial gateway requested unrelated volume removal")
	}
	mount = "\n[]"
	if err := removeServingContainer(r, env, "", "local", "ray-gateway", testVLLMRankID, true); err == nil || calls[len(calls)-1] != "inspect" {
		t.Fatal("unmarked gateway was not refused")
	}
}

func TestPurgeRayGatewayConfigVolume(t *testing.T) {
	for _, tc := range []struct {
		name, owner, mount string
		wantOK, wantVolume bool
	}{
		{"managed", "dgx", fmt.Sprintf(`{"Type":"volume","Name":%q,"Destination":%q}`, strings.Repeat("e", 64), gatewayConfigMount), true, true},
		{"unmanaged", "external", "", true, false},
		{"unexpected config mount", "dgx", fmt.Sprintf(`{"Type":"bind","Destination":%q}`, gatewayConfigMount), false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
				if name == "id" {
					return "docker\n", "", 0, nil
				}
				if name != "docker" {
					t.Fatalf("unexpected executable %q", name)
				}
				switch args[0] {
				case "ps":
					return testVLLMRankID + "\n", "", 0, nil
				case "inspect":
					if strings.Contains(args[2], gatewayConfigLabel) {
						return "1\n[" + tc.mount + "]", "", 0, nil
					}
					return tc.owner + " ray-gateway " + testTxID, "", 0, nil
				}
				return "", "", 0, nil
			}}
			var stderr bytes.Buffer
			if ok := purgeDockerContainer(f, "spark-ray-gateway", &stderr); ok != tc.wantOK {
				t.Fatalf("purge returned %t, want %t: %s", ok, tc.wantOK, &stderr)
			}
			var removed bool
			for _, call := range f.callsTo("docker") {
				if tc.owner != "dgx" && call.Args[0] == "stop" {
					t.Fatal("purge stopped an unmanaged gateway")
				}
				if call.Args[0] == "rm" {
					if !tc.wantVolume || !slices.Equal(call.Args, []string{"rm", "-f", "--volumes", testVLLMRankID}) {
						t.Fatalf("purge attempted unexpected deletion: %q", call.Args)
					}
					removed = true
				}
			}
			if removed != tc.wantVolume {
				t.Fatal("purge left a managed gateway and its config volume behind")
			}
		})
	}
}
