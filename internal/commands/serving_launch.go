package commands

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/tx"
)

// vllmUpCommon resolves the gates shared by both vllm-up backends after
// the transaction is armed: root, interfaces, peers, node-1, docker, head
// rendezvous, parallel size and the validated startup deadline. Boxes that
// need a die report through requireFail; other failures return the message.
func vllmUpGates(r runner, h *serveHost, env serveEnv, ray bool, stderr io.Writer) (nodeCount int, headIP string, timeoutSec int, ok bool) {
	if r.isRoot() {
		requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		return 0, "", 0, false
	}
	if len(h.ifaces) == 0 {
		// resolveServeHost already probed; below this reads as the same
		// die as detect_ifaces without re-probing (the test host has no
		// fabric tools, and probing twice cannot change the message).
		requireFail(stderr, "no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.")
		return 0, "", 0, false
	}
	if err := requireServingTopology(h); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if h.cycle != nil && ray {
		requireFail(stderr, "Ray is unavailable on a direct cycle. Use vllm-up with --no-ray")
		return 0, "", 0, false
	}
	if err := requirePeers(*h); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if err := requireNodeHead(*h, "vllm-up"); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if !r.lookPath("docker") {
		requireFail(stderr, "docker not found.")
		return 0, "", 0, false
	}
	headIP = clusterHeadIP(*h)
	if headIP == "" {
		requireFail(stderr, "could not find the node 1 rendezvous address; run 'pair' first.")
		return 0, "", 0, false
	}
	timeoutSec, err := serving.StartupTimeout(env.startupRaw)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 0, "", 0, false
	}
	return len(h.peers) + 1, headIP, timeoutSec, true
}

// VLLMUp implements cmd_vllm_up: launch vLLM from node 1, Ray by default
// or native torch-distributed with --no-ray.
//
// Args: args are the model followed by serving flags; stdout and stderr
// receive the command's output.
//
// Returns: 0 on ready; 1 after a die or mid-branch failure.
func VLLMUp(args []string, stdout, stderr io.Writer) int {
	return vllmUp(realRunner{}, resolveServeEnv(), resolveServeHost(), args, stdout, stderr)
}

// vllmUp is VLLMUp with injectable env/host for tests.
func vllmUp(r runner, env serveEnv, h serveHost, args []string, stdout, stderr io.Writer) int {
	req, err := serving.ParseVLLMUpArgs(args)
	if err != nil {
		if req.Model == "" && len(args) == 0 || (len(args) > 0 && args[0] == "" && strings.HasPrefix(err.Error(), "serving: vllm up: model is required")) {
			return requireFail(stderr, "usage: vllm-up <model-id-or-path> [--no-ray|--ray] [extra vllm serve flags...]")
		}
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	tr, err := tx.Arm(tx.LogDirFor(h.home), env.runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if req.Standalone {
		return standaloneUp(r, h, env, tr, vllmNativeBackend, "vllm", req.Model, req.UserFlags, stdout, stderr)
	}
	n, headIP, timeoutSec, ok := vllmUpGates(r, &h, env, !req.NoRay, stderr)
	if !ok {
		return 1
	}
	if h.cycle != nil {
		if err := validateRingServingEnvironment(h, env.vllmExtraRaw, stdout); err != nil {
			return requireFail(stderr, err.Error())
		}
		request := servingRankRequest{model: req.Model, headIP: headIP, nodes: n, management: h.management, flags: req.UserFlags}
		if err := prepareRingServing(r, &h, vllmNativeBackend, request, stdout); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	w := &printer{w: stdout}
	if req.NoRay {
		return vllmUpNoRay(r, h, env, tr, req, n, headIP, timeoutSec, w, stderr)
	}
	return vllmUpRay(r, h, env, tr, req, n, headIP, timeoutSec, w, stderr)
}

// vllmUpRay is the Ray-coordinated backend.
func vllmUpRay(r runner, h serveHost, env serveEnv, tr *tx.Tx, req serving.VLLMUpRequest, n int, headIP string, timeoutSec int, w *printer, stderr io.Writer) int {
	// S11: validate --port before any launch so a bad port fails fast.
	apiPortEarly, err := serving.ExtractPort(req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !dockerImagePresent(r, vllmRayImage) {
		return requireFail(stderr, "spark-vllm-ray image missing; run 'setup-vllm' first.")
	}
	imageID, err := servingImages(r, h, env, tr, vllmRayImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "Ray image distribution/verification failed.")
	}
	if _, err := serving.ParallelFlags(n, "--tensor-parallel-size", "--pipeline-parallel-size", h.management); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	backend := vllmRayBackend
	ranks, err := backend.preflight(r, h, env, tr, imageID, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "Ray image NCCL validation failed.")
	}
	gateway, err := rayGatewayPrepare(r, env, tr.RunDir)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "invalid Ray gateway configuration")
	}
	ret, err := servingRetain(r, h, env, tr, "vllm", true, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "could not retain the previous vLLM deployment")
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	head, err := backend.command(servingRankRequest{
		model: req.Model, headIP: headIP, nodes: n, management: h.management, timeout: timeoutSec, flags: req.UserFlags,
	})
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	parallelNote := fmt.Sprintf("%s %d", map[bool]string{true: "--pipeline-parallel-size", false: "--tensor-parallel-size"}[h.management], n)
	if h.management {
		parallelNote = fmt.Sprintf("--tensor-parallel-size 1 --pipeline-parallel-size %d", n)
	}
	w.Printf("Ray head + serving %s (%s across %d nodes)\n", req.Model, parallelNote, n)
	headEnv, err := appendServingProbeMount(ranks.withLabels("local", ret.labels))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := startServingRank(r, env, "", "local", vllmContainer, headEnv, headIP,
		cache+":"+vllmCacheMount, imageID, head); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	for i, peer := range h.peers {
		peerIP := clusterControlIP(peer, h.hosts, h.management)
		if peerIP == "" {
			return requireFail(stderr, "missing rendezvous address for "+peer)
		}
		w.Printf("Ray worker: %s (%s)\n", peer, peerIP)
		worker, err := backend.command(servingRankRequest{headIP: headIP, peerIP: peerIP, rank: i + 1, timeout: timeoutSec})
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		target := transferTarget(h, peer)
		if err := startServingRank(r, env, target, peer, vllmContainer, ranks.withLabels(peer, ret.labels), peerIP,
			cache+":"+vllmCacheMount, imageID, worker); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, "ray worker failed to start on "+peer)
		}
	}
	if gateway.enabled {
		if err := startRayGateway(r, env, gateway, ret.txID); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, "Ray gateway failed to start")
		}
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, backend, vllmContainer, apiPort, req.Model, timeoutSec, gateway.enabled, w.w, stderr, req.UserFlags...)
	if rc == 2 {
		return requireFail(stderr, "serving failed to start (container exited); log above.")
	}
	if rc != 0 {
		return requireFail(stderr, "serving startup did not complete; log above.")
	}
	printVLLMBanner(w, "Cluster is up", gateway, true)
	return 0
}

// vllmUpNoRay is the native torch-distributed backend: workers first, then
// the head, every rank appending the user flags so they override defaults.
func vllmUpNoRay(r runner, h serveHost, env serveEnv, tr *tx.Tx, req serving.VLLMUpRequest, n int, headIP string, timeoutSec int, w *printer, stderr io.Writer) int {
	apiPortEarly, err := serving.ExtractPort(req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	image, err := serving.VLLMImage(env.vllmImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return requireFail(stderr, "vLLM image pull failed.")
		}
	}
	imageID, err := servingImages(r, h, env, tr, image)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image distribution/verification failed.")
	}
	backend := vllmNativeBackend
	ranks, err := backend.preflight(r, h, env, tr, imageID, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image NCCL validation failed.")
	}
	ret, err := servingRetain(r, h, env, tr, "vllm", true, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "could not retain the previous vLLM deployment")
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Launching worker ranks first (they rendezvous on the head)\n")
	for i, peer := range h.peers {
		rank := i + 1
		peerIP := clusterControlIP(peer, h.hosts, h.management)
		if peerIP == "" {
			return requireFail(stderr, "missing rendezvous address for "+peer)
		}
		w.Printf("  rank %d -> %s (headless)\n", rank, peer)
		worker, err := backend.command(servingRankRequest{
			model: req.Model, headIP: headIP, nodes: n, rank: rank, management: h.management, flags: req.UserFlags,
		})
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		target := transferTarget(h, peer)
		if err := startServingRank(r, env, target, peer, vllmContainer, ranks.withLabels(peer, ret.labels), peerIP,
			cache+":"+vllmCacheMount, imageID, worker); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, fmt.Sprintf("failed to launch rank %d on %s", rank, peer))
		}
	}
	w.Printf("Launching head rank 0 (API endpoint)\n")
	head, err := backend.command(servingRankRequest{
		model: req.Model, headIP: headIP, nodes: n, management: h.management, flags: req.UserFlags,
	})
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headEnv, err := appendServingProbeMount(ranks.withLabels("local", ret.labels))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := startServingRank(r, env, "", "local", vllmContainer, headEnv, headIP,
		cache+":"+vllmCacheMount, imageID, head); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, backend, vllmContainer, apiPort, req.Model, timeoutSec, false, w.w, stderr, req.UserFlags...)
	if rc == 2 {
		return requireFail(stderr, "serving failed to start (container exited); log above.")
	}
	if rc != 0 {
		return requireFail(stderr, "serving startup did not complete; log above.")
	}
	printVLLMBanner(w, "Cluster is up (no-Ray)", rayGatewayState{}, false)
	w.Printf("\nWorkers run --headless and rendezvous at %s:%d.\n", headIP, serving.VLLMMasterPort)
	w.Printf("This deployment uses native torch distributed execution.\n")
	return 0
}

// printVLLMBanner prints the shared up-banner plus the Ray-only paragraphs.
func printVLLMBanner(w *printer, upMsg string, gateway rayGatewayState, ray bool) {
	user := os.Getenv("USER")
	if user == "" {
		user = "user"
	}
	w.Printf("\n%s.\n", upMsg)
	w.Printf("  Logs: docker exec %s tail -f %s (on each node)\n", vllmContainer, startupLog)
	w.Printf("  Default API: http://<node-1-lan-ip>:%d/v1; server flags may change this.\n", serving.DefaultPort)
	if ray {
		w.Printf("  Ray dashboard: ssh -L %d:localhost:%d %s@<node-1-lan-ip>\n", rayDashPort, rayDashPort, user)
		w.Printf("                 Open http://localhost:%d after connecting.\n", rayDashPort)
	}
	w.Printf("  Stop: dgx vllm-down\n")
	if !ray {
		return
	}
	w.Printf("\nThe default GPU memory utilization is 0.7 because the GPU and OS share memory.\n")
	w.Printf("Higher values leave less memory for the host. Check backend support for\n")
	w.Printf("MXFP4/FP4 MoE models on sm_121. To select Marlin when required:\n")
	w.Printf("  DGX_VLLM_EXTRA_ENV=\"-e VLLM_MXFP4_BACKEND=marlin\" dgx vllm-up <model>\n")
	w.Printf("BF16 and FP8 models are alternatives. For additional model recipes and loading\n")
	w.Printf("options, see eugr/spark-vllm-docker.\n")
	if gateway.enabled {
		authority := gateway.name
		if strings.Contains(authority, ":") {
			authority = "[" + authority + "]"
		}
		port := gateway.listen
		if i := strings.LastIndex(port, ":"); i >= 0 {
			port = port[i+1:]
		}
		w.Printf("  Ray mTLS: https://%s:%s (client certificate required).\n", authority, port)
	}
}

// SGLangUp implements cmd_sglang_up: launch native distributed SGLang from
// node 1.
//
// Args: args are the model followed by serving flags; stdout and stderr
// receive the command's output.
//
// Returns: 0 on ready; 1 after a die or mid-branch failure.
func SGLangUp(args []string, stdout, stderr io.Writer) int {
	return sglangUp(realRunner{}, resolveServeEnv(), resolveServeHost(), args, stdout, stderr)
}

// sglangUp is SGLangUp with injectable env/host for tests.
func sglangUp(r runner, env serveEnv, h serveHost, args []string, stdout, stderr io.Writer) int {
	req, err := serving.ParseSGLangUpArgs(args)
	if err != nil {
		if strings.HasPrefix(err.Error(), "serving: sglang up: model is required") {
			return requireFail(stderr, "usage: sglang-up <model-id-or-path> [extra sglang.launch_server flags...]")
		}
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	tr, err := tx.Arm(tx.LogDirFor(h.home), env.runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if req.Standalone {
		return standaloneUp(r, h, env, tr, sglangBackend, "sglang", req.Model, req.UserFlags, stdout, stderr)
	}
	n, headIP, timeoutSec, ok := vllmUpGatesSGLang(r, &h, env, stderr)
	if !ok {
		return 1
	}
	if h.cycle != nil {
		if err := validateRingServingEnvironment(h, env.sglangExtraRaw, stdout); err != nil {
			return requireFail(stderr, err.Error())
		}
		request := servingRankRequest{model: req.Model, headIP: headIP, nodes: n, management: h.management, flags: req.UserFlags}
		if err := prepareRingServing(r, &h, sglangBackend, request, stdout); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	w := &printer{w: stdout}
	apiPortEarly, err := serving.ExtractPort(req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	image, err := serving.SGLangImage(env.sglangImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Ensuring image %s on all nodes (override: DGX_SGLANG_IMAGE)\n", image)
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return requireFail(stderr, "image pull failed; docker group membership? (see setup-vllm)")
		}
	}
	imageID, err := servingImages(r, h, env, tr, image)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "SGLang image distribution/verification failed.")
	}
	backend := sglangBackend
	ranks, err := backend.preflight(r, h, env, tr, imageID, stdout)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "SGLang image NCCL validation failed.")
	}
	ret, err := servingRetain(r, h, env, tr, "sglang", true, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "could not retain the previous SGLang deployment")
	}
	if digest := dockerRepoDigest(r, image); digest != "" {
		if err := publishDigest(h.home, "sglang_image_digest", digest); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := serving.ParallelFlags(n, "--tp-size", "--pp-size", h.management); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Launching worker ranks first (they rendezvous on the head)\n")
	for i, peer := range h.peers {
		rank := i + 1
		w.Printf("  rank %d -> %s\n", rank, peer)
		worker, err := backend.command(servingRankRequest{
			model: req.Model, headIP: headIP, nodes: n, rank: rank, management: h.management, ring: h.cycle != nil, flags: req.UserFlags,
		})
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		target := transferTarget(h, peer)
		if err := startServingRank(r, env, target, peer, sglangCont, ranks.withLabels(peer, ret.labels), "",
			cache+":"+vllmCacheMount, imageID, worker); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, fmt.Sprintf("failed to launch rank %d on %s", rank, peer))
		}
	}
	w.Printf("Launching head rank 0 (API endpoint)\n")
	head, err := backend.command(servingRankRequest{
		model: req.Model, headIP: headIP, nodes: n, management: h.management, ring: h.cycle != nil, flags: req.UserFlags,
	})
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headEnv, err := appendServingProbeMount(ranks.withLabels("local", ret.labels))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := startServingRank(r, env, "", "local", sglangCont, headEnv, "",
		cache+":"+vllmCacheMount, imageID, head); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, backend, sglangCont, apiPort, req.Model, timeoutSec, false, w.w, stderr, req.UserFlags...)
	if rc == 2 {
		return requireFail(stderr, "serving failed to start (container exited); log above.")
	}
	if rc != 0 {
		return requireFail(stderr, "serving startup did not complete; log above.")
	}
	w.Printf("\nSGLang cluster is up.\n")
	w.Printf("  Logs: docker exec %s tail -f %s (on each node)\n", sglangCont, startupLog)
	w.Printf("  Default API: http://<node-1-lan-ip>:%d; server flags may change this.\n", serving.DefaultPort)
	w.Printf("  Stop: dgx sglang-down\n")
	w.Printf("\nRanks rendezvous at %s:%d over the fabric; workers have no API endpoint.\n", headIP, serving.SGLangDistPort)
	w.Printf("The default attention backend is Triton. Override --attention-backend when\n")
	w.Printf("another backend supports your model and installed GB10 software stack.\n")
	return 0
}

// vllmUpGatesSGLang resolves the up-command gates for sglang-up. It shares
// vllmUpGates but names sglang-up in the node-1 die (the oracle does).
func vllmUpGatesSGLang(r runner, h *serveHost, env serveEnv, stderr io.Writer) (int, string, int, bool) {
	if r.isRoot() {
		requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		return 0, "", 0, false
	}
	if len(h.ifaces) == 0 {
		requireFail(stderr, "no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.")
		return 0, "", 0, false
	}
	if err := requireServingTopology(h); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if err := requirePeers(*h); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if err := requireNodeHead(*h, "sglang-up"); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if !r.lookPath("docker") {
		requireFail(stderr, "docker not found.")
		return 0, "", 0, false
	}
	headIP := clusterHeadIP(*h)
	if headIP == "" {
		requireFail(stderr, "could not find the node 1 rendezvous address; run 'pair' first.")
		return 0, "", 0, false
	}
	timeoutSec, err := serving.StartupTimeout(env.startupRaw)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 0, "", 0, false
	}
	return len(h.peers) + 1, headIP, timeoutSec, true
}
