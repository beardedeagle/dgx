package serving

import (
	"reflect"
	"strings"
	"testing"
)

func TestExtractPortDefault(t *testing.T) {
	for _, args := range [][]string{nil, {}, {"--other", "x"}} {
		got, err := ExtractPort(args)
		if err != nil {
			t.Fatalf("ExtractPort(%q): %v", args, err)
		}
		if got != 8000 {
			t.Errorf("ExtractPort(%q) = %d, want 8000", args, got)
		}
	}
}

func TestExtractPortBothForms(t *testing.T) {
	got, err := ExtractPort([]string{"--port", "8001"})
	if err != nil || got != 8001 {
		t.Errorf("ExtractPort --port VALUE = %d, %v, want 8001", got, err)
	}
	got, err = ExtractPort([]string{"--port=8002"})
	if err != nil || got != 8002 {
		t.Errorf("ExtractPort --port=VALUE = %d, %v, want 8002", got, err)
	}
}

func TestExtractPortLastWins(t *testing.T) {
	got, err := ExtractPort([]string{"--port", "8001", "--port=8002", "x", "--port", "8003"})
	if err != nil || got != 8003 {
		t.Errorf("ExtractPort last wins = %d, %v, want 8003", got, err)
	}
	got, err = ExtractPort([]string{"--port=8005", "--port", "8006"})
	if err != nil || got != 8006 {
		t.Errorf("ExtractPort mixed last wins = %d, %v, want 8006", got, err)
	}
}

func TestExtractPortInvalid(t *testing.T) {
	cases := [][]string{
		{"--port", "abc"},
		{"--port=0"},
		{"--port=65536"},
		{"--port="},
		{"--port"},
		{"--port", ""},
		{"--port", "80.0"},
		{"--port= 8000"},
		{"--port", "-1"},
	}
	for _, args := range cases {
		if _, err := ExtractPort(args); err == nil {
			t.Errorf("ExtractPort(%q) = nil error, want rejection", args)
		} else if !strings.Contains(err.Error(), "serving: extract port:") {
			t.Errorf("ExtractPort(%q) error = %q, want serving: extract port: prefix", args, err)
		}
	}
}

func TestParallelFlags(t *testing.T) {
	got, err := ParallelFlags(4, "--tensor-parallel-size", "--pipeline-parallel-size", true)
	if err != nil {
		t.Fatalf("ParallelFlags managed: %v", err)
	}
	want := []string{"--tensor-parallel-size", "1", "--pipeline-parallel-size", "4"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ParallelFlags managed\ngot:  %q\nwant: %q", got, want)
	}
	got, err = ParallelFlags(4, "--tp-size", "--pp-size", false)
	if err != nil {
		t.Fatalf("ParallelFlags direct: %v", err)
	}
	want = []string{"--tp-size", "4"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ParallelFlags direct\ngot:  %q\nwant: %q", got, want)
	}
}

func TestParallelFlagsErrors(t *testing.T) {
	for _, tc := range []struct {
		count  int
		tp, pp string
		mgmt   bool
	}{
		{0, "--tp-size", "--pp-size", false},
		{2, "", "--pp-size", false},
		{2, "--tp-size", "", true},
	} {
		if _, err := ParallelFlags(tc.count, tc.tp, tc.pp, tc.mgmt); err == nil {
			t.Errorf("ParallelFlags(%d, %q, %q, %v) = nil error, want rejection", tc.count, tc.tp, tc.pp, tc.mgmt)
		}
	}
}

func TestVLLMRayServeArgsExact(t *testing.T) {
	got, err := VLLMRayServeArgs("org/model", 2, false, []string{"--max-model-len", "8192"})
	if err != nil {
		t.Fatalf("VLLMRayServeArgs: %v", err)
	}
	want := []string{"vllm", "serve", "org/model",
		"--tensor-parallel-size", "2",
		"--distributed-executor-backend", "ray",
		"--gpu-memory-utilization", "0.7", "--enable-prefix-caching",
		"--host", "0.0.0.0", "--port", "8000",
		"--max-model-len", "8192"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("VLLMRayServeArgs\ngot:  %q\nwant: %q", got, want)
	}
	got, err = VLLMRayServeArgs("org/model", 4, true, nil)
	if err != nil {
		t.Fatalf("VLLMRayServeArgs managed: %v", err)
	}
	want = []string{"vllm", "serve", "org/model",
		"--tensor-parallel-size", "1", "--pipeline-parallel-size", "4",
		"--distributed-executor-backend", "ray",
		"--gpu-memory-utilization", "0.7", "--enable-prefix-caching",
		"--host", "0.0.0.0", "--port", "8000"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("VLLMRayServeArgs managed\ngot:  %q\nwant: %q", got, want)
	}
}

func TestVLLMNoRayServeArgsExact(t *testing.T) {
	head, err := VLLMNoRayServeArgs("org/model", 2, false, "192.168.100.9", 0, nil)
	if err != nil {
		t.Fatalf("VLLMNoRayServeArgs head: %v", err)
	}
	wantHead := []string{"vllm", "serve", "org/model",
		"--tensor-parallel-size", "2",
		"--distributed-executor-backend", "mp",
		"--nnodes", "2", "--node-rank", "0", "--master-addr", "192.168.100.9", "--master-port", "29501",
		"--gpu-memory-utilization", "0.7", "--enable-prefix-caching",
		"--host", "0.0.0.0", "--port", "8000"}
	if !reflect.DeepEqual(head, wantHead) {
		t.Errorf("VLLMNoRayServeArgs head\ngot:  %q\nwant: %q", head, wantHead)
	}
	worker, err := VLLMNoRayServeArgs("org/model", 2, false, "192.168.100.9", 1, []string{"--enforce-eager"})
	if err != nil {
		t.Fatalf("VLLMNoRayServeArgs worker: %v", err)
	}
	wantWorker := []string{"vllm", "serve", "org/model",
		"--tensor-parallel-size", "2",
		"--distributed-executor-backend", "mp",
		"--nnodes", "2", "--node-rank", "1", "--master-addr", "192.168.100.9", "--master-port", "29501",
		"--headless",
		"--gpu-memory-utilization", "0.7", "--enable-prefix-caching",
		"--enforce-eager"}
	if !reflect.DeepEqual(worker, wantWorker) {
		t.Errorf("VLLMNoRayServeArgs worker\ngot:  %q\nwant: %q", worker, wantWorker)
	}
}

func TestSGLangServeArgsExact(t *testing.T) {
	head, err := SGLangServeArgs("org/model", 2, false, "192.168.100.9", 0, nil)
	if err != nil {
		t.Fatalf("SGLangServeArgs head: %v", err)
	}
	wantHead := []string{"python3", "-m", "sglang.launch_server", "--model-path", "org/model",
		"--nnodes", "2", "--node-rank", "0", "--dist-init-addr", "192.168.100.9:5000",
		"--tp-size", "2",
		"--attention-backend", "triton", "--mem-fraction-static", "0.7", "--trust-remote-code",
		"--host", "0.0.0.0", "--port", "8000"}
	if !reflect.DeepEqual(head, wantHead) {
		t.Errorf("SGLangServeArgs head\ngot:  %q\nwant: %q", head, wantHead)
	}
	worker, err := SGLangServeArgs("org/model", 4, true, "192.168.100.9", 3, []string{"--mem-fraction-static", "0.85"})
	if err != nil {
		t.Fatalf("SGLangServeArgs worker: %v", err)
	}
	wantWorker := []string{"python3", "-m", "sglang.launch_server", "--model-path", "org/model",
		"--nnodes", "4", "--node-rank", "3", "--dist-init-addr", "192.168.100.9:5000",
		"--tp-size", "1", "--pp-size", "4",
		"--attention-backend", "triton", "--mem-fraction-static", "0.7", "--trust-remote-code",
		"--mem-fraction-static", "0.85"}
	if !reflect.DeepEqual(worker, wantWorker) {
		t.Errorf("SGLangServeArgs worker\ngot:  %q\nwant: %q", worker, wantWorker)
	}
}

func TestParseVLLMUpArgs(t *testing.T) {
	req, err := ParseVLLMUpArgs([]string{"org/model", "--no-ray", "--max-model-len", "4096"})
	if err != nil {
		t.Fatalf("ParseVLLMUpArgs: %v", err)
	}
	if req.Model != "org/model" || !req.NoRay || !reflect.DeepEqual(req.UserFlags, []string{"--max-model-len", "4096"}) {
		t.Errorf("ParseVLLMUpArgs = %+v", req)
	}
	req, err = ParseVLLMUpArgs([]string{"org/model", "--no-ray", "--ray"})
	if err != nil || req.NoRay {
		t.Errorf("ParseVLLMUpArgs last selector wins = %+v, %v, want NoRay false", req, err)
	}
	req, err = ParseVLLMUpArgs([]string{"org/model", "--ray", "--no-ray"})
	if err != nil || !req.NoRay {
		t.Errorf("ParseVLLMUpArgs last selector wins = %+v, %v, want NoRay true", req, err)
	}
	req, err = ParseVLLMUpArgs([]string{"org/model"})
	if err != nil || req.NoRay || len(req.UserFlags) != 0 {
		t.Errorf("ParseVLLMUpArgs bare = %+v, %v", req, err)
	}
}

func TestParseVLLMUpArgsErrors(t *testing.T) {
	for _, args := range [][]string{nil, {}, {""}} {
		if _, err := ParseVLLMUpArgs(args); err == nil {
			t.Errorf("ParseVLLMUpArgs(%q) = nil error, want rejection", args)
		} else if !strings.Contains(err.Error(), "serving: vllm up:") {
			t.Errorf("ParseVLLMUpArgs(%q) error = %q, want serving: vllm up: prefix", args, err)
		}
	}
}

func TestParseSGLangUpArgs(t *testing.T) {
	req, err := ParseSGLangUpArgs([]string{"org/model", "--tp-size", "2"})
	if err != nil {
		t.Fatalf("ParseSGLangUpArgs: %v", err)
	}
	if req.Model != "org/model" || !reflect.DeepEqual(req.UserFlags, []string{"--tp-size", "2"}) {
		t.Errorf("ParseSGLangUpArgs = %+v", req)
	}
	if _, err := ParseSGLangUpArgs(nil); err == nil {
		t.Error("ParseSGLangUpArgs(nil) = nil error, want rejection")
	}
}

func TestImageDefaults(t *testing.T) {
	img, err := VLLMImage("")
	if err != nil || img != "nvcr.io/nvidia/vllm:26.11-py3" {
		t.Errorf("VLLMImage default = %q, %v", img, err)
	}
	img, err = SGLangImage("custom/img:1")
	if err != nil || img != "custom/img:1" {
		t.Errorf("SGLangImage override = %q, %v", img, err)
	}
	dir, err := VLLMCacheDir("", "/home/spark")
	if err != nil || dir != "/home/spark/.cache/huggingface" {
		t.Errorf("VLLMCacheDir default = %q, %v", dir, err)
	}
	if _, err := VLLMCacheDir("", ""); err == nil {
		t.Error("VLLMCacheDir empty home = nil error, want rejection")
	}
	if got := SplitExtraEnv("-e VLLM_MXFP4_BACKEND=marlin"); !reflect.DeepEqual(got, []string{"-e", "VLLM_MXFP4_BACKEND=marlin"}) {
		t.Errorf("SplitExtraEnv = %q", got)
	}
	if got := SplitExtraEnv(""); len(got) != 0 {
		t.Errorf("SplitExtraEnv empty = %q, want empty", got)
	}
	if got := SplitExtraEnv("  -e  A=1\t-e B=2\n"); !reflect.DeepEqual(got, []string{"-e", "A=1", "-e", "B=2"}) {
		t.Errorf("SplitExtraEnv whitespace = %q", got)
	}
}

func TestStartupTimeout(t *testing.T) {
	if n, err := StartupTimeout(""); err != nil || n != 900 {
		t.Errorf("StartupTimeout default = %d, %v, want 900", n, err)
	}
	if n, err := ParseStartupTimeout("1200"); err != nil || n != 1200 {
		t.Errorf("ParseStartupTimeout 1200 = %d, %v", n, err)
	}
	for _, s := range []string{"", "0", "00", "0123", "abc", "-1", "2147483648", "12345678901"} {
		if _, err := ParseStartupTimeout(s); err == nil {
			t.Errorf("ParseStartupTimeout(%q) = nil error, want rejection", s)
		}
	}
}

func TestValidateModelsResponse(t *testing.T) {
	good := []byte(`{"data":[{"id":"org/other"},{"id":"org/model"}]}`)
	if err := ValidateModelsResponse(good, "org/model"); err != nil {
		t.Errorf("ValidateModelsResponse good: %v", err)
	}
	if err := ValidateModelsResponse(good, "org/missing"); err == nil || !strings.Contains(err.Error(), "serving: models response:") {
		t.Errorf("ValidateModelsResponse missing = %v, want serving: prefix", err)
	}
	for _, payload := range []string{`not json`, `{}`, `{"data":{}}`, `{"data":["x"]}`, `{"data":[]}`} {
		if err := ValidateModelsResponse([]byte(payload), "org/model"); err == nil {
			t.Errorf("ValidateModelsResponse(%s) = nil error, want rejection", payload)
		}
	}
	if err := ValidateModelsResponse(good, ""); err == nil {
		t.Error("ValidateModelsResponse empty model = nil error, want rejection")
	}
}

func TestValidateRayVersion(t *testing.T) {
	if err := ValidateRayVersion([]byte(`{"ray_version":"2.40.0","ray_commit":"abc"}`)); err != nil {
		t.Errorf("ValidateRayVersion good: %v", err)
	}
	for _, payload := range []string{`not json`, `{}`, `{"ray_version":"2.0"}`, `{"ray_version":"","ray_commit":"a"}`, `{"ray_commit":"a"}`} {
		if err := ValidateRayVersion([]byte(payload)); err == nil {
			t.Errorf("ValidateRayVersion(%s) = nil error, want rejection", payload)
		}
	}
	if !ContainerRunning("true") || ContainerRunning("false") || ContainerRunning("") {
		t.Error("ContainerRunning predicate wrong")
	}
}

func TestSettingsFlags(t *testing.T) {
	got, err := SettingsFlags("vllm", map[string]any{"tp": 2, "memory": 0.8})
	if err != nil {
		t.Fatalf("SettingsFlags vllm: %v", err)
	}
	want := []string{"--gpu-memory-utilization", "0.8", "--tensor-parallel-size", "2"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("SettingsFlags vllm\ngot:  %q\nwant: %q", got, want)
	}
	got, err = SettingsFlags("sglang", map[string]any{"tp": 1, "pp": 4, "chunked_prefill": 8192})
	if err != nil {
		t.Fatalf("SettingsFlags sglang: %v", err)
	}
	want = []string{"--chunked-prefill-size", "8192", "--pp-size", "4", "--tp-size", "1"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("SettingsFlags sglang\ngot:  %q\nwant: %q", got, want)
	}
	got, err = SettingsFlags("vllm", map[string]any{"config": "/srv/vllm.yaml", "backend": "native"})
	if err != nil {
		t.Fatalf("SettingsFlags config/backend: %v", err)
	}
	want = []string{"--config", "/srv/vllm.yaml", "--no-ray"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("SettingsFlags config/backend\ngot:  %q\nwant: %q", got, want)
	}
}

func TestSettingsFlagsErrors(t *testing.T) {
	cases := []struct {
		engine string
		m      map[string]any
	}{
		{"vllm", map[string]any{"bogus": 1}},
		{"vllm", map[string]any{"tp": 0}},
		{"vllm", map[string]any{"tp": 2.5}},
		{"vllm", map[string]any{"memory": 0}},
		{"vllm", map[string]any{"memory": 1.5}},
		{"vllm", map[string]any{"config": "relative.yaml"}},
		{"sglang", map[string]any{"backend": "ray"}},
		{"unknown", map[string]any{}},
	}
	for _, tc := range cases {
		if _, err := SettingsFlags(tc.engine, tc.m); err == nil {
			t.Errorf("SettingsFlags(%q, %v) = nil error, want rejection", tc.engine, tc.m)
		} else if !strings.Contains(err.Error(), "serving:") {
			t.Errorf("SettingsFlags(%q, %v) error = %q, want serving: prefix", tc.engine, tc.m, err)
		}
	}
	got, err := SettingsFlags("vllm", nil)
	if err != nil || len(got) != 0 {
		t.Errorf("SettingsFlags nil = %q, %v, want empty", got, err)
	}
}

func TestParseMacArgsTunnel(t *testing.T) {
	got, err := ParseMacArgs([]string{"tunnel", "spark-1.local", "8000"})
	if err != nil {
		t.Fatalf("ParseMacArgs tunnel: %v", err)
	}
	if got.Head != "spark-1.local" || got.RemotePort != 8000 || got.HasLocalPort {
		t.Errorf("ParseMacArgs tunnel = %+v", got)
	}
	got, err = ParseMacArgs([]string{"tunnel", "spark-1.local", "8000", "--local-port", "9000"})
	if err != nil {
		t.Fatalf("ParseMacArgs tunnel local: %v", err)
	}
	if got.LocalPort != 9000 || !got.HasLocalPort {
		t.Errorf("ParseMacArgs tunnel local = %+v", got)
	}
	got, err = ParseMacArgs([]string{"close", "user@spark-1.local", "8000"})
	if err != nil {
		t.Fatalf("ParseMacArgs close: %v", err)
	}
	if got.Head != "user@spark-1.local" || got.RemotePort != 8000 {
		t.Errorf("ParseMacArgs close = %+v", got)
	}
}

func TestParseMacArgsStop(t *testing.T) {
	got, err := ParseMacArgs([]string{"stop", "spark-1.local"})
	if err != nil {
		t.Fatalf("ParseMacArgs stop: %v", err)
	}
	if got.Head != "spark-1.local" || got.Engine != "vllm" || got.RemotePort != 8000 {
		t.Errorf("ParseMacArgs stop = %+v", got)
	}
	got, err = ParseMacArgs([]string{"stop", "spark-1.local", "--engine", "sglang", "--remote-port=8001"})
	if err != nil {
		t.Fatalf("ParseMacArgs stop flags: %v", err)
	}
	if got.Engine != "sglang" || got.RemotePort != 8001 {
		t.Errorf("ParseMacArgs stop flags = %+v", got)
	}
}

func TestParseMacArgsLaunch(t *testing.T) {
	got, err := ParseMacArgs([]string{"launch", "spark-1.local", "org/model"})
	if err != nil {
		t.Fatalf("ParseMacArgs launch: %v", err)
	}
	if got.Head != "spark-1.local" || got.Model != "org/model" || got.Engine != "vllm" || got.RemotePort != 8000 {
		t.Errorf("ParseMacArgs launch = %+v", got)
	}
	got, err = ParseMacArgs([]string{"launch", "--engine=vllm", "spark-1.local", "org/model", "--remote-port", "8001", "--api-root", "/v1/", "--https", "--local-port", "0"})
	if err != nil {
		t.Fatalf("ParseMacArgs launch flags: %v", err)
	}
	if got.Engine != "vllm" || got.RemotePort != 8001 || got.APIRoot != "/v1" || !got.HTTPS || !got.HasLocalPort || got.LocalPort != 0 {
		t.Errorf("ParseMacArgs launch flags = %+v", got)
	}
	got, err = ParseMacArgs([]string{"launch", "spark-1.local", "org/model", "--server-config", "/srv/c.yaml", "--api-name", "alias", "--settings", "/srv/s.json"})
	if err != nil {
		t.Fatalf("ParseMacArgs launch paths: %v", err)
	}
	if got.ServerConfig != "/srv/c.yaml" || got.APIName != "alias" || got.Settings != "/srv/s.json" {
		t.Errorf("ParseMacArgs launch paths = %+v", got)
	}
}

func TestParseMacArgsTune(t *testing.T) {
	got, err := ParseMacArgs([]string{"tune", "spark-1.local", "org/model", "--candidates", "/srv/c.json", "--workload", "/srv/w.jsonl"})
	if err != nil {
		t.Fatalf("ParseMacArgs tune: %v", err)
	}
	if got.Candidates != "/srv/c.json" || got.Workload != "/srv/w.jsonl" || got.Repeats != 3 || got.Concurrency != 1 {
		t.Errorf("ParseMacArgs tune = %+v", got)
	}
	got, err = ParseMacArgs([]string{"tune", "spark-1.local", "org/model", "--candidates=/srv/c.json", "--workload=/srv/w.jsonl", "--repeats", "5", "--concurrency=4"})
	if err != nil {
		t.Fatalf("ParseMacArgs tune flags: %v", err)
	}
	if got.Repeats != 5 || got.Concurrency != 4 {
		t.Errorf("ParseMacArgs tune flags = %+v", got)
	}
}

func TestParseMacArgsRejects(t *testing.T) {
	cases := [][]string{
		{},
		{"bogus", "spark-1.local"},
		{"tunnel", "spark-1.local"},
		{"tunnel", "spark-1.local", "abc"},
		{"tunnel", "spark-1.local", "0"},
		{"tunnel", "bad host!", "8000"},
		{"tunnel", "spark-1.local", "8000", "--engine", "vllm"},
		{"tunnel", "spark-1.local", "8000", "--bogus", "1"},
		{"close", "spark-1.local", "8000", "--local-port", "9000"},
		{"stop", "spark-1.local", "--bogus"},
		{"stop", "spark-1.local", "--engine", "bogus"},
		{"launch", "spark-1.local"},
		{"launch", "spark-1.local", "org/model", "--remote-port", "0"},
		{"launch", "spark-1.local", "org/model", "--engine", "sglang", "--api-root", "/prefix"},
		{"launch", "spark-1.local", "org/model", "--local-port", "70000"},
		{"tune", "spark-1.local", "org/model", "--candidates", "/srv/c.json"},
		{"tune", "spark-1.local", "org/model", "--candidates", "/srv/c.json", "--workload", "/srv/w.jsonl", "--repeats", "0"},
		{"tune", "spark-1.local", "org/model", "--candidates", "/srv/c.json", "--workload", "/srv/w.jsonl", "--concurrency", "70000"},
		{"launch", "spark-1.local", "org/model", "--https=true"},
	}
	for _, args := range cases {
		if _, err := ParseMacArgs(args); err == nil {
			t.Errorf("ParseMacArgs(%q) = nil error, want rejection", args)
		} else if !strings.Contains(err.Error(), "serving:") {
			t.Errorf("ParseMacArgs(%q) error = %q, want serving: prefix", args, err)
		}
	}
}

func TestParseClientServeArgs(t *testing.T) {
	token := "0123456789abcdef0123456789abcdef"
	got, err := ParseClientServeArgs([]string{token, "vllm", "org/model", "--port", "8001"})
	if err != nil {
		t.Fatalf("ParseClientServeArgs: %v", err)
	}
	if got.Token != token || got.Engine != "vllm" || got.Model != "org/model" || !reflect.DeepEqual(got.UserFlags, []string{"--port", "8001"}) {
		t.Errorf("ParseClientServeArgs = %+v", got)
	}
	for _, bad := range [][]string{
		{token, "vllm"},
		{"short", "vllm", "org/model"},
		{token, "bogus", "org/model"},
		{token, "vllm", ""},
	} {
		if _, err := ParseClientServeArgs(bad); err == nil {
			t.Errorf("ParseClientServeArgs(%q) = nil error, want rejection", bad)
		}
	}
}

func TestValidateHelpers(t *testing.T) {
	if err := ValidateHead("spark-1.local"); err != nil {
		t.Errorf("ValidateHead good: %v", err)
	}
	if err := ValidateHead("user@spark-1.local"); err != nil {
		t.Errorf("ValidateHead user@: %v", err)
	}
	for _, h := range []string{"", "bad host!", "-bad", "a b"} {
		if err := ValidateHead(h); err == nil {
			t.Errorf("ValidateHead(%q) = nil error, want rejection", h)
		}
	}
	if err := ValidateEngine("vllm"); err != nil {
		t.Errorf("ValidateEngine vllm: %v", err)
	}
	if err := ValidateEngine("bogus"); err == nil {
		t.Error("ValidateEngine bogus = nil error, want rejection")
	}
	if r, err := NormalizeAPIRoot("", "vllm"); err != nil || r != "" {
		t.Errorf("NormalizeAPIRoot empty = %q, %v", r, err)
	}
	if r, err := NormalizeAPIRoot("/api/", "vllm"); err != nil || r != "/api" {
		t.Errorf("NormalizeAPIRoot strip = %q, %v", r, err)
	}
	if _, err := NormalizeAPIRoot("/api", "sglang"); err == nil {
		t.Error("NormalizeAPIRoot sglang = nil error, want rejection")
	}
	if _, err := NormalizeAPIRoot("api", "vllm"); err == nil {
		t.Error("NormalizeAPIRoot relative = nil error, want rejection")
	}
	if err := ValidateCandidateLabel("fast_v1-2"); err != nil {
		t.Errorf("ValidateCandidateLabel good: %v", err)
	}
	if err := ValidateCandidateLabel("bad label!"); err == nil {
		t.Error("ValidateCandidateLabel bad = nil error, want rejection")
	}
	if err := ValidateClientToken("0123456789abcdef0123456789abcdef"); err != nil {
		t.Errorf("ValidateClientToken good: %v", err)
	}
	if err := ValidateClientToken("short"); err == nil {
		t.Error("ValidateClientToken short = nil error, want rejection")
	}
	if err := ValidatePort(8000); err != nil {
		t.Errorf("ValidatePort 8000: %v", err)
	}
	if err := ValidatePort(0); err == nil {
		t.Error("ValidatePort 0 = nil error, want rejection")
	}
	if err := ValidateLocalPort(0); err != nil {
		t.Errorf("ValidateLocalPort 0: %v", err)
	}
}
