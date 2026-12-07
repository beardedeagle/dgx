package commands

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/tx"
)

const (
	testImageID      = "sha256:" + "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" + "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	testTxID         = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	testNewID        = "cccccccccccccccccccccccccccccccc"
	testRemID        = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
	testVLLMRankID   = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
	testSGLangRankID = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
)

// releaseHeld releases the process-held transaction/mutex after one serving
// test, so sequential tests never trip the Armed guard.
func releaseHeld(t *testing.T) {
	t.Helper()
	t.Cleanup(func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
		if installHeld != nil {
			unlockInstallDeps(installHeld)
		}
	})
}

func heldJournal(t *testing.T) string {
	t.Helper()
	held := tx.HeldTx()
	if held == nil {
		t.Fatal("no held transaction")
	}
	raw, err := os.ReadFile(filepath.Join(held.RunDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	return string(raw)
}

// testHosts is a two-node switched hosts block (node 1 is this box).
const testHosts = `# spark-pair-begin
192.168.100.10 spark-1-cx0
192.168.100.11 spark-2-cx0
# spark-pair-end
`

func testServeHost(home string) serveHost {
	return serveHost{
		home: home, hostname: "spark-1", hosts: testHosts,
		ifaces: []string{"enp1s0f0"}, peers: []string{"spark-2"},
		nodeIndex: "1", layout: "", management: false, direct: false,
	}
}

func testServeEnv(home string) serveEnv {
	return serveEnv{home: home, user: "spark"}
}

// fakeServeRunner fakes Docker and SSH with a learnable transaction ID: the
// first `docker run` records its transaction label, and every later labels
// inspect echoes it, so ownership checks pin correctly without the test
// knowing the minted id. Removal listings are service-specific ("id-<svc>")
// so the owned check can derive the service back from the inspected id.
type fakeServeRunner struct {
	*fakeRunner
	mu        sync.Mutex
	seenTX    string
	byService map[string]string
	byName    map[string]string
	sshByName map[string]string
	hasImage  bool
	running   string
	peerHas   bool
	removeIDs bool
	inGroup   bool
	failRun   string
}

func newFakeServe() *fakeServeRunner {
	f := &fakeServeRunner{
		fakeRunner: &fakeRunner{
			look:  map[string]bool{"docker": true},
			files: map[string]bool{},
		},
		byService: map[string]string{},
		byName:    map[string]string{},
		sshByName: map[string]string{},
		hasImage:  true,
		running:   "true",
		peerHas:   true,
		removeIDs: true,
		inGroup:   true,
	}
	f.runFn = f.run
	return f
}

func (f *fakeServeRunner) groups() string {
	if f.inGroup {
		return "spark docker\n"
	}
	return "spark\n"
}

func (f *fakeServeRunner) run(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
	switch name {
	case "id":
		return f.groups(), "", 0, nil
	case "getent":
		return "", "", 0, nil
	case "sudo":
		if len(args) >= 9 && args[6] == "_docker-access" {
			input := bytes.NewReader(stdin)
			if _, err := readDockerAccessEnvironment(input); err != nil {
				return "", "", 1, err
			}
			payload, err := io.ReadAll(input)
			if err != nil {
				return "", "", 1, err
			}
			return f.run("docker", args[8:], env, payload)
		}
		return "", "", 0, nil
	case "docker":
		if len(args) != 0 && args[0] == "build" {
			if got := string(stdin); got != "FROM "+serving.DefaultVLLMImage+"\n"+`RUN ["pip", "install", "--no-cache-dir", "ray[default]>=2.9,<3"]`+"\n" {
				return "", "bad dockerfile: " + got, 1, nil
			}
		}
		return f.docker(args)
	case "ssh":
		return f.ssh(args, stdin)
	case "ip":
		return "", "", 0, nil
	}
	return "", "", 0, nil
}

func (f *fakeServeRunner) labelsFor(id string) string {
	txID := f.seenTX
	if txID == "" {
		txID = testTxID
	}
	return "dgx " + serviceFromID(id) + " " + txID + "\n"
}

// serviceFromID inverts the removal listing's "id-<service>" shape; run
// containers in these tests always serve vllm.
func serviceFromID(id string) string {
	if id == testSGLangRankID {
		return "sglang"
	}
	if strings.HasPrefix(id, "id-") {
		return strings.TrimPrefix(id, "id-")
	}
	return "vllm"
}

func createdServingTestID(service string) string {
	if service == "sglang" {
		return testSGLangRankID
	}
	return testVLLMRankID
}

func (f *fakeServeRunner) docker(args []string) (string, string, int, error) {
	if len(args) == 0 {
		return "", "", 1, nil
	}
	switch args[0] {
	case "image":
		if len(args) >= 4 && args[1] == "inspect" && args[2] == "-f" {
			switch args[3] {
			case "{{.Id}}":
				return testImageID + "\n", "", 0, nil
			case "{{.Os}}/{{.Architecture}}":
				return "linux/arm64\n", "", 0, nil
			}
		}
		if !f.hasImage {
			return "", "no such image", 1, nil
		}
		return "", "", 0, nil
	case "inspect":
		id := args[len(args)-1]
		for _, a := range args {
			switch {
			case strings.Contains(a, gatewayConfigLabel):
				return "1\n" + fmt.Sprintf(`[{"Type":"volume","Name":"%s","Destination":%q}]`, strings.Repeat("e", 64), gatewayConfigMount) + "\n", "", 0, nil
			case strings.Contains(a, "RepoDigests"):
				return "nvcr.io/nvidia/vllm@sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd\n", "", 0, nil
			case strings.Contains(a, "Os") || strings.Contains(a, "Architecture"):
				return "linux/arm64\n", "", 0, nil
			case strings.Contains(a, "Config.Labels"):
				return f.labelsFor(id), "", 0, nil
			case strings.Contains(a, "State.Running"):
				return f.running + "\n", "", 0, nil
			case strings.Contains(a, ".Name"):
				return "/spark-" + serviceFromID(id) + "\n", "", 0, nil
			}
		}
		return "", "", 1, nil
	case "ps":
		for _, a := range args {
			if strings.Contains(a, "previous-") {
				return "", "", 0, nil
			}
		}
		for _, a := range args {
			if strings.HasPrefix(a, "name=^/spark-") {
				svc := strings.TrimSuffix(strings.TrimPrefix(a, "name=^/spark-"), "$")
				f.mu.Lock()
				id := f.byService[svc]
				f.mu.Unlock()
				if id != "" {
					return id + "\n", "", 0, nil
				}
				return "", "", 0, nil
			}
			if strings.HasPrefix(a, "label=io.dgx.service=") {
				if f.removeIDs {
					svc := strings.TrimPrefix(a, "label=io.dgx.service=")
					return "id-" + svc + "\n", "", 0, nil
				}
				return "", "", 0, nil
			}
		}
		return "", "", 0, nil
	case "run", "create":
		f.mu.Lock()
		defer f.mu.Unlock()
		id := testNewID
		for i, a := range args {
			if a == "--label" && i+1 < len(args) && strings.HasPrefix(args[i+1], "io.dgx.transaction=") {
				f.seenTX = strings.TrimPrefix(args[i+1], "io.dgx.transaction=")
			}
			if a == "--name" && i+1 < len(args) {
				svc := strings.TrimPrefix(args[i+1], "spark-")
				id = "id-" + svc
				if args[0] == "create" {
					id = createdServingTestID(svc)
				}
				f.byService[svc] = id
				f.byName[args[i+1]] = id
			}
		}
		for _, a := range args {
			if f.failRun != "" && a == f.failRun {
				return "", "run failed", 1, nil
			}
		}
		return id + "\n", "", 0, nil
	case "save":
		return "SAVE-BYTES", "", 0, nil
	case "pull":
		return "", "", 0, nil
	case "logs":
		return "LOG-TAIL\n", "", 0, nil
	}
	return "", "", 0, nil
}

func (f *fakeServeRunner) ssh(args []string, stdin []byte) (string, string, int, error) {
	joined := strings.Join(args, " ")
	fields := strings.Fields(joined)
	switch {
	case strings.Contains(joined, "image inspect") && strings.Contains(joined, "{{.Id}}"):
		if f.peerHas {
			return testImageID + "\n", "", 0, nil
		}
		return "", "no such image", 1, nil
	case strings.Contains(joined, "docker load"):
		return "loaded", "", 0, nil
	case strings.Contains(joined, "docker ps"):
		for _, a := range fields {
			if strings.Contains(a, "previous-") {
				return "", "", 0, nil
			}
		}
		for _, a := range fields {
			a = strings.Trim(a, "'")
			if strings.HasPrefix(a, "name=^/spark-") {
				svc := strings.TrimSuffix(strings.TrimPrefix(a, "name=^/spark-"), "$")
				if id := f.sshByName["spark-"+svc]; id != "" {
					return id + "\n", "", 0, nil
				}
				return "", "", 0, nil
			}
			if strings.HasPrefix(a, "label=io.dgx.service=") {
				if f.removeIDs {
					svc := strings.TrimPrefix(a, "label=io.dgx.service=")
					return "id-" + svc + "\n", "", 0, nil
				}
				return "", "", 0, nil
			}
		}
		return "", "", 0, nil
	case strings.Contains(joined, "docker inspect"):
		id := ""
		for _, a := range fields {
			if strings.HasPrefix(a, "id-") || a == testNewID || validServingDigest(a) {
				id = a
			}
		}
		for _, a := range fields {
			switch {
			case strings.Contains(a, "Config.Labels"):
				return f.labelsFor(id), "", 0, nil
			case strings.Contains(a, "State.Running"):
				return f.running + "\n", "", 0, nil
			}
		}
		if strings.Contains(joined, "{{.Id}}") {
			return testImageID + "\n", "", 0, nil
		}
		return "", "", 0, nil
	case strings.Contains(joined, "docker run"), strings.Contains(joined, "docker create"):
		f.mu.Lock()
		id := testNewID
		for i, a := range fields {
			if a == "--label" && i+1 < len(fields) && strings.HasPrefix(fields[i+1], "io.dgx.transaction=") {
				f.seenTX = strings.TrimPrefix(fields[i+1], "io.dgx.transaction=")
			}
			if a == "--name" && i+1 < len(fields) {
				svc := strings.TrimPrefix(fields[i+1], "spark-")
				id = "id-" + svc
				if strings.Contains(joined, "docker create") {
					id = createdServingTestID(svc)
				}
				f.sshByName[fields[i+1]] = id
			}
		}
		f.mu.Unlock()
		return id + "\n", "", 0, nil
	case strings.Contains(joined, "id -nG"):
		return "spark docker\n", "", 0, nil
	case strings.Contains(joined, "docker rm"):
		return "", "", 0, nil
	}
	return "", "", 0, nil
}

func TestSetupVLLMRoot(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	f.isRootVal = true
	var out, serr bytes.Buffer
	code := setupVLLM(f, testServeEnv(home), testServeHost(home), nil, &out, &serr)
	if code != 1 || serr.String() != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("code %d stderr %q", code, serr.String())
	}
}

func TestSetupVLLMDockerMissing(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	f.look = map[string]bool{"docker": false}
	var out, serr bytes.Buffer
	code := setupVLLM(f, testServeEnv(home), testServeHost(home), nil, &out, &serr)
	if code != 1 || serr.String() != "Error: docker not found; DGX Spark OS ships it; install docker first.\n" {
		t.Errorf("code %d stderr %q", code, serr.String())
	}
}

func TestSetupVLLMHappy(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	stubDockerExecutable(t)
	f := newFakeServe()
	f.inGroup = false // force the group-add path so the journal records
	previous := peerDockerGroup
	defer func() { peerDockerGroup = previous }()
	var membershipTarget string
	peerDockerGroup = func(_ runner, tr *tx.Tx, target string, _ io.Writer) error {
		if tr == nil || tr.RunID == "" {
			t.Fatal("peer membership changed without a transaction")
		}
		membershipTarget = target
		return nil
	}
	var out, serr bytes.Buffer
	code := setupVLLM(f, testServeEnv(home), testServeHost(home), nil, &out, &serr)
	if code != 0 {
		t.Fatalf("code %d stderr %q", code, serr.String())
	}
	if membershipTarget != "spark-2-cx0" {
		t.Errorf("peer membership target = %q", membershipTarget)
	}
	for _, want := range []string{
		"Docker group\n",
		"Pulling " + serving.DefaultVLLMImage + " locally",
		"  resolved digest: ",
		"Building spark-vllm-ray (FROM " + serving.DefaultVLLMImage + " + ray[default]>=2.9,<3)\n",
		"  spark-vllm-ray image built.\n",
		"spark-2: docker group + image distribution\n",
		"vLLM images prepared on all nodes.",
	} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout missing %q\nstdout:\n%s", want, out.String())
		}
	}
	if j := heldJournal(t); !strings.Contains(j, "remove_docker_membership") {
		t.Errorf("journal = %q, want docker-group inverse", j)
	}
	// Peer already holds the image: no save/load transfer.
	for _, c := range f.calls {
		if c.Name == "docker" && len(c.Args) > 0 && c.Args[0] == "save" {
			t.Error("unexpected docker save when peer already has the image")
		}
	}
	// The digest landed in the ledger under HOME.
	if got := stateValue(home, "vllm_image_digest"); !strings.HasPrefix(got, "nvcr.io/nvidia/vllm@sha256:") {
		t.Errorf("digest = %q", got)
	}
}

func TestSetupVLLMMTLSBad(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	env := testServeEnv(home)
	env.rayMTLS = "2"
	var out, serr bytes.Buffer
	code := setupVLLM(f, env, testServeHost(home), nil, &out, &serr)
	if code != 1 {
		t.Fatalf("code %d", code)
	}
	if !strings.Contains(serr.String(), "DGX_RAY_MTLS must be 0 or 1") || !strings.Contains(serr.String(), "Error: invalid Ray gateway configuration") {
		t.Errorf("stderr %q", serr.String())
	}
}

func TestVLLMUpGates(t *testing.T) {
	for _, tc := range []struct {
		name string
		host serveHost
		env  serveEnv
		want string
	}{
		{"no peers", serveHost{ifaces: []string{"enp1s0f0"}, nodeIndex: "1"}, serveEnv{}, "Error: no peers; run 'pair' first.\n"},
		{"not node 1", serveHost{ifaces: []string{"enp1s0f0"}, peers: []string{"spark-2"}, nodeIndex: "2", hosts: testHosts, hostname: "spark-2"}, serveEnv{}, "Error: run vllm-up on node 1 (the box 'pair' ran from).\n"},
		{"no ifaces", serveHost{peers: []string{"spark-2"}, nodeIndex: "1", hosts: testHosts, hostname: "spark-1"}, serveEnv{}, "Error: no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			releaseHeld(t)
			home := t.TempDir()
			t.Setenv("HOME", home)
			tc.host.home = home
			tc.env.home = home
			tc.env.user = "spark"
			f := newFakeServe()
			var out, serr bytes.Buffer
			code := vllmUp(f, tc.env, tc.host, []string{"org/model"}, &out, &serr)
			if code != 1 || serr.String() != tc.want {
				t.Errorf("code %d stderr %q, want %q", code, serr.String(), tc.want)
			}
		})
	}
}

func TestVLLMUpUsage(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	var out, serr bytes.Buffer
	if code := vllmUp(f, testServeEnv(home), testServeHost(home), nil, &out, &serr); code != 1 ||
		serr.String() != "Error: usage: vllm-up <model-id-or-path> [--no-ray|--ray] [extra vllm serve flags...]\n" {
		t.Errorf("code %d stderr %q", code, serr.String())
	}
}

func TestVLLMUpBadTimeout(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	env := testServeEnv(home)
	env.startupRaw = "abc"
	f := newFakeServe()
	var out, serr bytes.Buffer
	code := vllmUp(f, env, testServeHost(home), []string{"org/model"}, &out, &serr)
	if code != 1 || !strings.Contains(serr.String(), "startup timeout") {
		t.Errorf("code %d stderr %q", code, serr.String())
	}
}

// stubModels simulates the container reporting the expected model.
func stubModels(model string) func() {
	previous := apiProbe
	apiProbe = func(_ context.Context, _ runner, _, _, got string, _ []string) error {
		if got != model {
			return errModelsWanted
		}
		return nil
	}
	return func() { apiProbe = previous }
}

var errModelsWanted = errTest("wanted different model")

type errTest string

func (e errTest) Error() string { return string(e) }

func TestVLLMUpRayHappy(t *testing.T) {
	releaseHeld(t)
	restore := stubModels("org/model")
	defer restore()
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	var out, serr bytes.Buffer
	code := vllmUp(f, testServeEnv(home), testServeHost(home), []string{"org/model", "--port", "8001", "--max-model-len", "8192"}, &out, &serr)
	if code != 0 {
		t.Fatalf("code %d stderr %q", code, serr.String())
	}
	for _, want := range []string{"Ray head + serving org/model", "Ray worker: spark-2 (192.168.100.11)", "  Expected model org/model ready on :8001", "\nCluster is up.\n"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout missing %q\n%s", want, out.String())
		}
	}
	if j := heldJournal(t); !strings.Contains(j, "serving_restore") {
		t.Errorf("journal = %q, want serving_restore inverse", j)
	}
	// The head keeps the same engine arguments without a shell entrypoint.
	var head []string
	for _, c := range f.calls {
		if c.Name == "docker" && len(c.Args) > 1 && c.Args[0] == "create" {
			var name string
			for i, a := range c.Args {
				if a == "--name" {
					name = c.Args[i+1]
				}
			}
			if name == "spark-vllm" {
				head = c.Args
			}
		}
	}
	if head == nil {
		t.Fatal("no local spark-vllm run recorded")
	}
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"create", "--name", "spark-vllm", "--privileged", "--gpus", "all", "--network", "host", "--ipc=host",
		"--ulimit", "nofile=1048576:1048576",
		"-e", "NCCL_SOCKET_IFNAME=enp1s0f0", "-e", "NCCL_IB_HCA=", "-e", "NCCL_IB_MERGE_NICS=1", "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
		"--label", "io.dgx.owner=dgx", "--label", "io.dgx.service=vllm", "--label", "io.dgx.transaction=" + f.seenTX,
		"--volume", executable + ":/run/dgx-serving-probe:ro",
		"-e", "VLLM_HOST_IP=192.168.100.10", "-v", home + "/.cache/huggingface:/root/.cache/huggingface",
		"--entrypoint", servingStartPath, testImageID, "_serving-start", "ray-head", "192.168.100.10", "900", "2",
		"vllm", "serve", "org/model", "--tensor-parallel-size", "2", "--distributed-executor-backend", "ray", "--gpu-memory-utilization", "0.7",
		"--enable-prefix-caching", "--host", "0.0.0.0", "--port", "8000", "--port", "8001", "--max-model-len", "8192"}
	if !reflect.DeepEqual(head, want) {
		t.Errorf("head argv\n got:  %q\n want: %q", head, want)
	}
}

func TestVLLMUpNoRayHappy(t *testing.T) {
	releaseHeld(t)
	restore := stubModels("org/model")
	defer restore()
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	var out, serr bytes.Buffer
	code := vllmUp(f, testServeEnv(home), testServeHost(home), []string{"org/model", "--no-ray", "--enforce-eager"}, &out, &serr)
	if code != 0 {
		t.Fatalf("code %d stderr %q", code, serr.String())
	}
	for _, want := range []string{"Launching worker ranks first", "  rank 1 -> spark-2 (headless)", "Launching head rank 0", "Cluster is up (no-Ray)."} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout missing %q\n%s", want, out.String())
		}
	}
	// The worker container is created and started before the head.
	firstSSH, localRun := -1, -1
	for i, c := range f.calls {
		if c.Name == "ssh" && strings.Contains(strings.Join(c.Args, " "), "docker create") && firstSSH < 0 {
			firstSSH = i
		}
		if c.Name == "docker" && len(c.Args) > 0 && c.Args[0] == "create" && localRun < 0 {
			localRun = i
		}
	}
	if firstSSH < 0 || localRun < 0 || firstSSH > localRun {
		t.Errorf("workers-first ordering violated: firstSSH=%d localRun=%d", firstSSH, localRun)
	}
	var worker string
	for _, c := range f.calls {
		if c.Name == "ssh" && strings.Contains(strings.Join(c.Args, " "), "docker create") {
			worker = strings.Join(c.Args, " ")
			break
		}
	}
	if !strings.Contains(worker, "_serving-start native vllm serve org/model") || !strings.Contains(worker, "--headless") {
		t.Errorf("worker ssh = %q", worker)
	}
}

func TestSGLangUpHappy(t *testing.T) {
	releaseHeld(t)
	restore := stubModels("org/model")
	defer restore()
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	var out, serr bytes.Buffer
	code := sglangUp(f, testServeEnv(home), testServeHost(home), []string{"org/model", "--port", "8011"}, &out, &serr)
	if code != 0 {
		t.Fatalf("code %d stderr %q", code, serr.String())
	}
	for _, want := range []string{"Ensuring image " + serving.DefaultSGLangImage, "  rank 1 -> spark-2", "SGLang cluster is up.", "  Expected model org/model ready on :8011"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout missing %q\n%s", want, out.String())
		}
	}
	var head []string
	for _, c := range f.calls {
		if c.Name == "docker" && len(c.Args) > 0 && c.Args[0] == "create" {
			for i, a := range c.Args {
				if a == "--name" && i+1 < len(c.Args) && c.Args[i+1] == "spark-sglang" {
					head = c.Args
				}
			}
		}
	}
	if head == nil {
		t.Fatal("no local spark-sglang run")
	}
	joined := strings.Join(head, " ")
	if strings.Contains(joined, "VLLM_HOST_IP") {
		t.Errorf("sglang run carries VLLM_HOST_IP: %q", joined)
	}
	if !strings.Contains(joined, "python3 -m sglang.launch_server --model-path org/model --nnodes 2 --node-rank 0 --dist-init-addr 192.168.100.10:"+testItoa(serving.SGLangDistPort)) {
		t.Errorf("sglang serve cmd missing\n%s", joined)
	}
}

func testItoa(n int) string {
	const digits = "0123456789"
	if n == 0 {
		return "0"
	}
	out := ""
	for n > 0 {
		out = string(digits[n%10]) + out
		n /= 10
	}
	return out
}

func TestStandaloneServingStartsOneLocalContainer(t *testing.T) {
	for _, tc := range []struct {
		engine string
		up     func(runner, serveEnv, serveHost, []string, io.Writer, io.Writer) int
	}{
		{"vllm", vllmUp},
		{"sglang", sglangUp},
	} {
		t.Run(tc.engine, func(t *testing.T) {
			releaseHeld(t)
			defer stubModels("org/model")()
			home := t.TempDir()
			t.Setenv("HOME", home)
			f := newFakeServe()
			var out, stderr bytes.Buffer
			h := serveHost{home: home, hostname: "spark-1", nodeIndex: "1"}
			if code := tc.up(f, testServeEnv(home), h, []string{"org/model", "--standalone", "--port", "8011"}, &out, &stderr); code != 0 {
				t.Fatalf("exit %d: %s", code, &stderr)
			}
			created := 0
			for _, call := range f.calls {
				if call.Name == "ssh" {
					t.Fatal("standalone serving called a peer")
				}
				if call.Name != "docker" || len(call.Args) == 0 || call.Args[0] != "create" {
					continue
				}
				created++
				argv := strings.Join(call.Args, " ")
				for _, forbidden := range []string{"--nnodes", "--node-rank", "--master-addr", "--dist-init-addr", "NCCL_SOCKET_IFNAME", "_serving-start ray"} {
					if strings.Contains(argv, forbidden) {
						t.Errorf("local container includes %s", forbidden)
					}
				}
				if !strings.Contains(argv, "--port 8011") || !strings.Contains(argv, "--host 127.0.0.1") ||
					!strings.Contains(argv, "--name spark-"+tc.engine) {
					t.Errorf("unexpected serving container: %s", argv)
				}
			}
			if created != 1 || !strings.Contains(out.String(), "Expected model org/model ready on :8011") ||
				!strings.Contains(heldJournal(t), "serving_restore") {
				t.Fatalf("creations=%d, output=%s", created, &out)
			}
		})
	}
}

func TestStandaloneServingRejectsClusterReplacement(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	var stderr bytes.Buffer
	if code := vllmUp(f, testServeEnv(home), testServeHost(home), []string{"org/model", "--standalone"}, io.Discard, &stderr); code != 1 ||
		!strings.Contains(stderr.String(), "registered DGX cluster") || len(f.calls) != 0 {
		t.Fatalf("exit %d, stderr %s, calls %v", code, &stderr, f.calls)
	}
}

func TestVLLMDownRemoves(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	var out, serr bytes.Buffer
	code := vllmDown(f, testServeEnv(home), testServeHost(home), &out, &serr)
	if code != 0 {
		t.Fatalf("code %d stderr %q", code, serr.String())
	}
	for _, want := range []string{"  local: removed id-ray-gateway", "  local: removed id-vllm", "  spark-2: removed id-vllm", "vllm cluster stopped.\n"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout missing %q\n%q", want, out.String())
		}
	}
	// The removal listing pins the two label filters (the gateway lists
	// first, so check the vllm listing specifically).
	found := false
	for _, c := range f.calls {
		if c.Name == "docker" && len(c.Args) > 0 && c.Args[0] == "ps" {
			joined := strings.Join(c.Args, " ")
			if strings.Contains(joined, "label=io.dgx.service=vllm") {
				found = strings.Contains(joined, "label=io.dgx.owner=dgx") && strings.Contains(joined, "{{.ID}}")
			}
		}
	}
	if !found {
		t.Errorf("vllm removal ps argv missing label filters")
	}
	// No transaction was armed: the mutation lock left no run directory.
	if _, err := os.Stat(filepath.Join(home, ".dgx-logs", "run-")); err == nil {
		t.Errorf("run dir created by down, want lock-only")
	}
}

func TestVLLMDownListFails(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	baseRun := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "docker" && len(args) > 0 && args[0] == "ps" {
			joined := strings.Join(args, " ")
			if strings.Contains(joined, "label=io.dgx.service=vllm") {
				return "", "docker down", 1, nil
			}
		}
		return baseRun(name, args, env, stdin)
	}
	var out, serr bytes.Buffer
	code := vllmDown(f, testServeEnv(home), testServeHost(home), &out, &serr)
	if code != 1 {
		t.Fatalf("code %d, want 1", code)
	}
	// The gateway removal still ran first (oracle order), the vllm listing
	// failure names the host.
	if !strings.Contains(out.String(), "  local: removed id-ray-gateway") {
		t.Errorf("gateway removal missing: %q", out.String())
	}
	if !strings.Contains(serr.String(), "Container removal failed on local") {
		t.Errorf("stderr %q", serr.String())
	}
}

func TestDownLockBusy(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	logDir := tx.LogDirFor(home)
	other, err := os.OpenFile(logDir+"/mutation.lock", os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		_ = os.MkdirAll(logDir, 0o700)
		other, err = os.OpenFile(logDir+"/mutation.lock", os.O_CREATE|os.O_WRONLY, 0o600)
		if err != nil {
			t.Fatal(err)
		}
	}
	defer func() { _ = other.Close() }()
	if err := syscall.Flock(int(other.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	var out, serr bytes.Buffer
	code := vllmDown(f, testServeEnv(home), testServeHost(home), &out, &serr)
	if code != 1 || !strings.Contains(serr.String(), "Another mutating invocation is running") {
		t.Errorf("code %d stderr %q", code, serr.String())
	}
}

func TestWaitForAPIReadyAndTimeout(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	f.byService["vllm"] = testNewID
	f.sshByName["spark-vllm"] = testNewID
	f.seenTX = testTxID
	prevPoll := servePollInterval
	servePollInterval = time.Millisecond
	defer func() { servePollInterval = prevPoll }()
	ret := &retainedState{service: "vllm", txID: testTxID,
		hosts:   []string{"local", "spark-2"},
		old:     map[string]string{},
		running: map[string]string{},
		fresh:   map[string]string{},
		labels:  servingLabels("vllm", testTxID)}
	restore := stubModels("org/model")
	defer restore()
	var out, serr bytes.Buffer
	if rc := waitForAPI(f, testServeHost(home), testServeEnv(home), ret, vllmRayBackend, "spark-vllm", 8000, "org/model", 5, false, &out, &serr); rc != 0 {
		t.Fatalf("rc %d stderr %q", rc, serr.String())
	}
	if !strings.Contains(out.String(), "  Expected model org/model ready on :8000") {
		t.Errorf("stdout %q", out.String())
	}
	restoreMissing := stubModels("different/model")
	defer restoreMissing()
	out.Reset()
	serr.Reset()
	if rc := waitForAPI(f, testServeHost(home), testServeEnv(home), ret, vllmRayBackend, "spark-vllm", 8000, "org/model", 1, false, &out, &serr); rc != 1 {
		t.Fatalf("timeout rc %d, want 1", rc)
	}
	if !strings.Contains(serr.String(), "Startup timed out after 1s") || !strings.Contains(serr.String(), "Last probe:") {
		t.Errorf("stderr %q", serr.String())
	}
}

func TestWaitForAPIFailedRank(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	f.byService["vllm"] = testNewID
	f.seenTX = testTxID
	f.running = "false"
	ret := &retainedState{service: "vllm", txID: testTxID,
		hosts:   []string{"local"},
		old:     map[string]string{},
		running: map[string]string{},
		fresh:   map[string]string{},
		labels:  servingLabels("vllm", testTxID)}
	var out, serr bytes.Buffer
	if rc := waitForAPI(f, testServeHost(home), testServeEnv(home), ret, vllmRayBackend, "spark-vllm", 8000, "org/model", 5, false, &out, &serr); rc != 2 {
		t.Fatalf("rc %d, want 2", rc)
	}
	if !strings.Contains(serr.String(), "Worker/server failed or unreachable") || !strings.Contains(serr.String(), "LOG-TAIL") {
		t.Errorf("stderr %q", serr.String())
	}
}

func TestProbeRayGatewayVersion(t *testing.T) {
	if err := probeRayGatewayVersion([]byte(`{"ray_version": "2.39.0", "ray_commit": "abc"}`)); err != nil {
		t.Errorf("good payload: %v", err)
	}
	if err := probeRayGatewayVersion([]byte(`{"ray_version": "2.39.0"}`)); err == nil {
		t.Error("missing commit accepted")
	}
}

func TestServeBuilders(t *testing.T) {
	if got := serveQuote("plain-word_1.2:3306"); got != "plain-word_1.2:3306" {
		t.Errorf("verbatim = %q", got)
	}
	if got := serveQuote("with space"); got != "'with space'" {
		t.Errorf("quoted = %q", got)
	}
	if got := serveQuote("it's"); got != `'it'\''s'` {
		t.Errorf("apos = %q", got)
	}
	if got := shellJoinWords([]string{"a", "b c", ""}); got != "a 'b c' ''" {
		t.Errorf("join = %q", got)
	}
	if got := clusterControlIP("spark-2", testHosts, false); got != "192.168.100.11" {
		t.Errorf("control ip = %q", got)
	}
	if got := clusterHeadIP(testServeHost("")); got != "192.168.100.10" {
		t.Errorf("head ip = %q", got)
	}
	host, svc := parseRetainEntry("local/ray-gateway", "vllm")
	if host != "local" || svc != "ray-gateway" {
		t.Errorf("entry split = %q/%q", host, svc)
	}
}

func TestRankEnvShapes(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	h := testServeHost(home)
	env := testServeEnv(home)
	opts, err := servingRankEnv(h, env, "spark-1", []string{"-e", "X=1"}, []string{"--label", "L"})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"-e", "NCCL_SOCKET_IFNAME=enp1s0f0", "-e", "NCCL_IB_HCA=", "-e", "NCCL_IB_MERGE_NICS=1",
		"-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "-e", "X=1", "--label", "L"}
	if !reflect.DeepEqual(opts, want) {
		t.Errorf("rank env\n got: %q\n want: %q", opts, want)
	}
	// Management adds the GLOO/TP pair from the control iface (first iface).
	mgmt := h
	mgmt.management = true
	opts, err = servingRankEnv(mgmt, env, "spark-1", nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(opts, " ")
	if !strings.Contains(joined, "GLOO_SOCKET_IFNAME=enp1s0f0") || !strings.Contains(joined, "TP_SOCKET_IFNAME=enp1s0f0") {
		t.Errorf("management env missing GLOO/TP: %q", joined)
	}
}

func TestFabricNodeIndex(t *testing.T) {
	home := t.TempDir()
	if got := fabricNodeIndex(home); got != "1" {
		t.Errorf("absent = %q", got)
	}
	if err := os.WriteFile(filepath.Join(home, ".spark-fabric.env"), []byte("export DGX_NODE_INDEX=2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := fabricNodeIndex(home); got != "2" {
		t.Errorf("node 2 = %q", got)
	}
	if err := os.WriteFile(filepath.Join(home, ".spark-fabric.env"), []byte("export DGX_NODE_INDEX=\"1\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := fabricNodeIndex(home); got != "1" {
		t.Errorf("quoted 1 = %q", got)
	}
}

func TestGatewayShapes(t *testing.T) {
	if on, err := validateMTLSSelection(""); err != nil || on {
		t.Errorf("empty = %v %v", on, err)
	}
	if on, err := validateMTLSSelection("1"); err != nil || !on {
		t.Errorf("1 = %v %v", on, err)
	}
	if _, err := validateMTLSSelection("yes"); err == nil {
		t.Error("yes accepted")
	}
	for _, listen := range []string{"0.0.0.0:8443", "[2001:db8::1]:8443"} {
		if err := validateMTLSListen(listen); err != nil {
			t.Errorf("%q: %v", listen, err)
		}
	}
	for _, listen := range []string{"0.0.0.0", "0.0.0.0:0", "0.0.0.0:70000", "not a listen"} {
		if err := validateMTLSListen(listen); err == nil {
			t.Errorf("%q accepted", listen)
		}
	}
	cfg := caddyConfigJSON("0.0.0.0:8443")
	if !json.Valid([]byte(cfg)) {
		t.Fatalf("invalid Caddy JSON: %s", cfg)
	}
	for _, want := range []string{`"listen": ["0.0.0.0:8443"]`, `"dial": "127.0.0.1:8265"`, `"tags": ["ray"]`, `"mode": "require_and_verify"`} {
		if !strings.Contains(cfg, want) {
			t.Errorf("caddy config missing %q\n%s", want, cfg)
		}
	}
	if got := rayMountSpec("/certs-x"); got != "type=bind,src=/certs-x,dst=/certs,readonly" {
		t.Errorf("mount = %q", got)
	}
	if got := caddyImage(""); got != defaultCaddyImage {
		t.Errorf("default image = %q", got)
	}
}

func TestGatewayDisabledSkipsDocker(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	st, err := rayGatewayPrepare(f, testServeEnv(home), t.TempDir())
	if err != nil || st.enabled {
		t.Fatalf("st %+v err %v", st, err)
	}
	for _, c := range f.calls {
		if c.Name == "docker" || c.Name == "sudo" {
			t.Errorf("docker call while gateway disabled: %v", c)
		}
	}
}

func TestGatewayPlatformReject(t *testing.T) {
	f := newFakeServe()
	baseRun := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "docker" && slices.Contains(args, "{{.Os}}/{{.Architecture}}") {
			return "linux/amd64\n", "", 0, nil
		}
		if name == "docker" && len(args) > 0 && args[0] == "run" {
			t.Fatal("ran the gateway image before rejecting its platform")
		}
		return baseRun(name, args, env, stdin)
	}

	_, err := rayGatewayPrepare(f, testGatewayEnv(t, "ray.test"), t.TempDir())
	if err == nil || !strings.Contains(err.Error(), "Ray gateway image must support Linux ARM64: linux/amd64") {
		t.Errorf("err = %v", err)
	}
}

func TestGatewayPrepareValidatesCertificates(t *testing.T) {
	for _, tc := range []struct {
		name        string
		identity    string
		untrustedCA bool
		wantErr     string
	}{
		{name: "IP-only certificate", identity: "127.0.0.1"},
		{name: "different IP", identity: "127.0.0.2", wantErr: "server certificate:"},
		{name: "untrusted client", identity: "127.0.0.1", untrustedCA: true, wantErr: "client certificate:"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := testGatewayEnv(t, "127.0.0.1")
			env.rayMTLSName = tc.identity
			if tc.untrustedCA {
				serverCert, err := os.ReadFile(filepath.Join(env.rayMTLSDir, "server.crt"))
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(env.rayMTLSDir, "client-ca.crt"), serverCert, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			f := newFakeServe()
			runDir := t.TempDir()
			st, err := rayGatewayPrepare(f, env, runDir)
			if tc.wantErr == "" {
				if err != nil || !st.enabled {
					t.Fatalf("IP-only gateway was not prepared: %v", err)
				}
				if _, err := os.Stat(filepath.Join(runDir, "ray-caddy.json")); err != nil {
					t.Fatalf("read staged Caddy config: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("prepare = %v, want %q", err, tc.wantErr)
			}
			if calls := f.callsTo("docker"); len(calls) != 0 {
				t.Errorf("used Docker after certificate validation failed: %v", calls)
			}
		})
	}
}

func testGatewayEnv(t *testing.T, identity string) serveEnv {
	t.Helper()
	certDir, clientDir := t.TempDir(), t.TempDir()
	if err := os.Chmod(certDir, 0o700); err != nil {
		t.Fatal(err)
	}
	env := testServeEnv(t.TempDir())
	env.rayMTLS, env.rayMTLSDir, env.rayMTLSName = "1", certDir, identity
	env.rayClientCert = filepath.Join(clientDir, "client.crt")
	env.rayClientKey = filepath.Join(clientDir, "client.key")
	if err := makeTestCert(env.rayClientCert, env.rayClientKey, "client.test"); err != nil {
		t.Fatal(err)
	}
	if err := makeTestCert(filepath.Join(certDir, "server.crt"), filepath.Join(certDir, "server.key"), identity); err != nil {
		t.Fatal(err)
	}
	clientCA, err := os.ReadFile(env.rayClientCert)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(certDir, "client-ca.crt"), clientCA, 0o644); err != nil {
		t.Fatal(err)
	}
	return env
}

func TestNCCLDecisions(t *testing.T) {
	if _, err := ncclRouteAssignments("off"); err != nil {
		t.Error(err)
	}
	got, err := ncclRouteAssignments("24")
	if err != nil || len(got) != 4 {
		t.Errorf("24 = %q %v", got, err)
	}
	if _, err := ncclRouteAssignments("bogus"); err == nil || !strings.Contains(err.Error(), "No single NCCL IPv4 prefix") {
		t.Errorf("bogus err = %v", err)
	}
	if evidence, err := parseServingNCCLEvidence(customNCCLRecord); err != nil || evidence.Mode != "custom" {
		t.Errorf("custom = %q %v", evidence.Mode, err)
	}
	if _, err := parseServingNCCLEvidence("garbage\n"); err == nil {
		t.Error("garbage accepted")
	}
	for _, tc := range []string{"0", "1"} {
		got, err := selectRoutePrefix([][]string{{"192.168.100.10/24"}, {"192.168.100.11/24"}})
		if err != nil || got != "off" {
			t.Errorf("two ranks = %q %v", got, err)
		}
		_ = tc
	}
}

func TestDockerGroupFallback(t *testing.T) {
	docker := stubDockerExecutable(t)
	t.Setenv("DOCKER_CONTEXT", "fixture-context")
	const archive = "fixture Docker stdin"
	outOfGroup := &fakeRunner{runFn: func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "id" {
			return "spark\n", "", 0, nil
		}
		if name == "sudo" {
			source := bytes.NewReader(stdin)
			vars, err := readDockerAccessEnvironment(source)
			body, errBody := io.ReadAll(source)
			if err != nil || errBody != nil || !slices.Contains(vars, "DOCKER_CONTEXT=fixture-context") || string(body) != archive {
				t.Error("sudo helper did not preserve Docker context and original stdin")
			}
			return "", "", 0, nil
		}
		t.Errorf("unexpected %s", name)
		return "", "", 1, nil
	}}
	if dockerInGroup(outOfGroup) {
		t.Error("out-of-group reported in-group")
	}
	if _, _, code, err := dkrIO(outOfGroup, []byte(archive), "load"); err != nil || code != 0 {
		t.Errorf("sudo Docker access: code %d err %v", code, err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	calls := outOfGroup.callsTo("sudo")
	want := []string{"-u", "#" + strconv.Itoa(os.Getuid()), "-g", "docker", "--", self, "_docker-access", docker, "load"}
	if len(calls) != 1 || !slices.Equal(calls[0].Args, want) {
		t.Error("fallback did not use the invoking user and Docker group with literal args")
	}
}

func stubDockerExecutable(t *testing.T) string {
	t.Helper()
	bin := t.TempDir()
	path := filepath.Join(bin, "docker")
	if err := os.WriteFile(path, []byte("#!/bin/sh\nexit 0\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	return path
}

func TestDockerImageIDInvalid(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	f.runFn = func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "id" {
			return "spark docker\n", "", 0, nil
		}
		return "not-an-id\n", "", 0, nil
	}
	if _, err := dockerImageID(f, "some:image"); err == nil || !strings.Contains(err.Error(), "Invalid image ID") {
		t.Errorf("err = %v", err)
	}
}

func TestServingNCCLPreflightsEachPeerWithEffectiveEnvironment(t *testing.T) {
	home := t.TempDir()
	ledger := "nccl_route_prefix=24\nmtu_lan_worker=192.0.2.4\n"
	if err := os.WriteFile(filepath.Join(home, ".spark-pair-state"), []byte(ledger), 0o600); err != nil {
		t.Fatal(err)
	}
	const localEnv = "-e NCCL_IB_MERGE_NICS=0"
	ready := servingNCCLRecord("ready", strings.Repeat("a", 64), "/usr/lib/libnccl.so.2")
	other := strings.Replace(ready, strings.Repeat("a", 64), strings.Repeat("b", 64), 1)
	var sawLocal, sawPeer bool
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "id":
			return "docker\n", "", 0, nil
		case "docker":
			sawLocal = true
			if got := strings.Join(args, " "); !strings.Contains(got, "-e NCCL_IB_MERGE_NICS=0") {
				t.Errorf("missing user environment in local NCCL probe: %q", got)
			}
			return ready, "", 0, nil
		case "ssh":
			if args[len(args)-1] == "cat .spark-fabric.env" {
				return "", "", 1, nil
			}
			sawPeer = true
			if got := strings.Join(args, " "); !strings.Contains(got, "192.0.2.4") ||
				!strings.Contains(got, "-e NCCL_IB_MERGE_NICS=0") {
				t.Errorf("wrong target or environment in peer NCCL probe: %q", got)
			}
			return other, "", 0, nil
		default:
			t.Fatalf("unexpected NCCL probe command: %s %q", name, args)
			return "", "", 1, nil
		}
	}}
	h := testServeHost(home)
	h.management, h.peers = true, []string{"worker"}
	env := testServeEnv(home)
	env.vllmExtraRaw = localEnv
	_, err := vllmRayBackend.preflight(f, h, env, nil, testImageID, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "mismatch on worker") || !sawLocal || !sawPeer {
		t.Fatalf("expected remote mismatch, got local=%t peer=%t err=%v", sawLocal, sawPeer, err)
	}
}

func TestServingNCCLAllowsExplicitTransportWithIncompatibleFabric(t *testing.T) {
	home := t.TempDir()
	if err := os.WriteFile(filepath.Join(home, ".spark-pair-state"), []byte("nccl_route_prefix=incompatible\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "id" {
			return "docker\n", "", 0, nil
		}
		if name != "docker" || !strings.Contains(strings.Join(args, " "), "-e NCCL_IB_DISABLE=1") {
			t.Fatalf("unexpected custom-transport probe: %s %q", name, args)
		}
		return customNCCLRecord, "", 0, nil
	}}
	h := testServeHost(home)
	h.management, h.peers = true, []string{"worker"}
	env := testServeEnv(home)
	env.sglangExtraRaw = "-e NCCL_IB_DISABLE=1"
	var out bytes.Buffer
	got, err := sglangBackend.preflight(f, h, env, nil, testImageID, &out)
	if err != nil || !strings.Contains(strings.Join(got["local"], " "), "-e NCCL_IB_DISABLE=1") ||
		strings.Contains(strings.Join(got["local"], " "), "NCCL_IB_SUBNET_AWARE_ROUTING") ||
		!strings.Contains(out.String(), "explicitly configured") {
		t.Fatalf("expected custom-transport bypass, got %q, %v: %s", got, err, out.String())
	}
}

const customNCCLRecord = "SPARK_NCCL\t" + `{"mode":"custom"}` + "\n"

func servingNCCLRecord(mode, digest, path string) string {
	return fmt.Sprintf("SPARK_NCCL\t{\"mode\":%q,\"version\":23207,\"sha256\":%q,\"torch_path\":%q,\"backend_path\":%q,\"routing\":%t}\n",
		mode, digest, path, path, mode == "ready")
}

func TestVLLMRejectsPeerNCCLMismatchBeforeRetaining(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	h := testServeHost(home)
	h.management = true
	h.hosts += "192.0.2.1 spark-1-mgmt\n192.0.2.2 spark-2-mgmt\n"
	if err := os.WriteFile(StatePathFor(home), []byte("nccl_route_prefix=24\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	f := newFakeServe()
	f.inGroup = true
	const path = "/usr/lib/libnccl.so.2"
	f.runFn = func(name string, args []string, env map[string]string, input []byte) (string, string, int, error) {
		if strings.Contains(strings.Join(args, " "), "run --rm -i --network none --gpus all") {
			if !bytes.Equal(input, servingNCCLProbePayload) {
				t.Fatal("probe did not use the embedded runtime check")
			}
			hash := strings.Repeat("a", 64)
			if name == "ssh" {
				hash = strings.Repeat("b", 64)
			}
			return servingNCCLRecord("ready", hash, path), "", 0, nil
		}
		return f.run(name, args, env, input)
	}
	var stderr bytes.Buffer
	code := vllmUp(f, testServeEnv(home), h, []string{"model"}, io.Discard, &stderr)
	if code != 1 || !strings.Contains(stderr.String(), "mismatch on spark-2") {
		t.Fatalf("launch exit %d: %s", code, &stderr)
	}
	for _, call := range f.calls {
		argv := strings.Join(call.Args, " ")
		if strings.Contains(argv, "stop ") || strings.Contains(argv, "rename ") || strings.Contains(argv, "run -d") || strings.Contains(argv, "create --name") {
			t.Fatalf("failed probe displaced part of the deployment: %s", argv)
		}
	}
}

func TestServingNCCLReprobesVerifiedHostMountOnEveryRank(t *testing.T) {
	home := t.TempDir()
	const loaded = "/usr/lib/libnccl.so.2"
	const remoteLibrary = "/home/peer/src/nccl/build/lib/libnccl.so.2"
	digest := strings.Repeat("a", 64)
	if err := os.WriteFile(StatePathFor(home), []byte("nccl_route_prefix=24\nnccl_active_digest="+digest+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	localLibrary := filepath.Join(home, "libnccl.so.2")
	library := []byte("fixture library")
	if err := os.WriteFile(localLibrary, library, 0o600); err != nil {
		t.Fatal(err)
	}
	localMount := "type=bind,src=" + localLibrary + ",dst=" + loaded + ",readonly"
	remoteMount := "type=bind,src=" + remoteLibrary + ",dst=" + loaded + ",readonly"
	h := testServeHost(home)
	h.management = true
	previous := loadServingHostLibrary
	defer func() { loadServingHostLibrary = previous }()
	loadServingHostLibrary = func(_ runner, _ serveHost, _ *tx.Tx, host, _, id string) (string, error) {
		if id != "legacy" {
			t.Fatalf("verified wrong build: %q", id)
		}
		if host == "local" {
			return localLibrary, nil
		}
		return remoteLibrary, nil
	}
	var probes []string
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, input []byte) (string, string, int, error) {
		if name == "id" {
			return "docker\n", "", 0, nil
		}
		if name == "ssh" && args[len(args)-1] == "cat .spark-fabric.env" {
			return "", "", 1, nil
		}
		if !bytes.Equal(input, servingNCCLProbePayload) {
			t.Fatal("expected the runtime probe on stdin")
		}
		argv := strings.Join(args, " ")
		if name == "docker" && !strings.Contains(argv, "--mount") {
			probes = append(probes, "bundled")
			return servingNCCLRecord("older", digest, loaded), "", 0, nil
		}
		mount := localMount
		if name == "ssh" {
			mount = remoteMount
		}
		if !strings.Contains(argv, mount) {
			t.Fatalf("unexpected fallback probe mount: %q", argv)
		}
		probes = append(probes, name)
		return servingNCCLRecord("ready", sha256Hex(library), loaded), "", 0, nil
	}}
	options, err := sglangBackend.preflight(f, h, testServeEnv(home), nil, testImageID, io.Discard)
	if err != nil || strings.Join(probes, " ") != "bundled docker ssh" {
		t.Fatalf("fallback probes %v: %v", probes, err)
	}
	for host, mount := range map[string]string{"local": localMount, "spark-2": remoteMount} {
		if !strings.Contains(strings.Join(options.withLabels(host, []string{"--label", "fixture"}), " "), mount) {
			t.Fatalf("rank %s lost the verified mount in its launch options", host)
		}
	}
}

func TestRetainRestoreCycle(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := newFakeServe()
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Release()
	// Two previous containers: local + spark-2 via byService peeking is
	// local-only; peer id lookup runs over ssh (empty), so only local
	// shelves. The rename/stop calls must still fire for local.
	f.byService["vllm"] = testNewID
	var out bytes.Buffer
	ret, err := servingRetain(f, testServeHost(home), testServeEnv(home), tr, "vllm", false, &out)
	if err != nil {
		t.Fatal(err)
	}
	if ret.old["local"] != testNewID {
		t.Errorf("old local = %q", ret.old["local"])
	}
	if !strings.Contains(out.String(), "Retaining local/"+testNewID+" as spark-vllm.previous-") {
		t.Errorf("retain line %q", out.String())
	}
	if j := heldJournal(t); !strings.Contains(j, "serving_restore") {
		t.Errorf("journal %q", j)
	}
}

func TestServingCommitRemovesPrevious(t *testing.T) {
	const oldID = "oldcontainer000000000000000001"
	ret := &retainedState{
		service: "vllm",
		txID:    testTxID,
		hosts:   []string{"local"},
		old:     map[string]string{"local": oldID},
		running: map[string]string{"local": "false"},
	}
	var removed []string
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "id" {
			return "docker\n", "", 0, nil
		}
		if name != "docker" {
			return "", "", 0, nil
		}
		joined := strings.Join(args, " ")
		switch {
		case strings.Contains(joined, "ps") && strings.Contains(joined, "id="+oldID):
			return oldID + "\n", "", 0, nil
		case strings.Contains(joined, "Config.Labels"):
			return "dgx vllm " + testTxID + "\n", "", 0, nil
		case strings.Contains(joined, ".Name"):
			return "/spark-vllm.previous-" + testTxID + "\n", "", 0, nil
		case strings.Contains(joined, "rm"):
			removed = append(removed, strings.Join(args, " "))
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}}
	var serr bytes.Buffer
	if code := servingCommitRun(f, testServeHost(t.TempDir()), testServeEnv(t.TempDir()), ret, &serr); code != 0 {
		t.Fatalf("servingCommitRun = %d, stderr %q", code, serr.String())
	}
	if len(removed) != 1 || !strings.Contains(removed[0], oldID) {
		t.Errorf("removed = %v, want one rm of %s", removed, oldID)
	}
}

func TestServingCommitRefusesWrongName(t *testing.T) {
	const oldID = "oldcontainer000000000000000001"
	ret := &retainedState{
		service: "vllm",
		txID:    testTxID,
		hosts:   []string{"local"},
		old:     map[string]string{"local": oldID},
		running: map[string]string{"local": "false"},
	}
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "id" {
			return "docker\n", "", 0, nil
		}
		if name != "docker" {
			return "", "", 0, nil
		}
		joined := strings.Join(args, " ")
		switch {
		case strings.Contains(joined, "ps") && strings.Contains(joined, "id="+oldID):
			return oldID + "\n", "", 0, nil
		case strings.Contains(joined, "Config.Labels"):
			return "dgx vllm " + testTxID + "\n", "", 0, nil
		case strings.Contains(joined, ".Name"):
			return "/spark-vllm\n", "", 0, nil
		}
		return "", "", 0, nil
	}}
	var serr bytes.Buffer
	if code := servingCommitRun(f, testServeHost(t.TempDir()), testServeEnv(t.TempDir()), ret, &serr); code != 1 {
		t.Fatalf("servingCommitRun = %d, want 1", code)
	}
	if !strings.Contains(serr.String(), "Retained-container cleanup pending") {
		t.Errorf("stderr = %q, want pending line", serr.String())
	}
}

// makeTestCert writes a self-signed TLS certificate for one DNS or IP identity.
func makeTestCert(certPath, keyPath, identity string) error {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		return err
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test"},
		NotBefore:             time.Now(),
		NotAfter:              time.Now().Add(time.Hour),
		KeyUsage:              x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	if ip := net.ParseIP(identity); ip != nil {
		tmpl.IPAddresses = []net.IP{ip}
	} else {
		tmpl.DNSNames = []string{identity}
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		return err
	}
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})
	if err := os.WriteFile(certPath, certPEM, 0o644); err != nil {
		return err
	}
	return os.WriteFile(keyPath, keyPEM, 0o600)
}
