package commands

import (
	"fmt"
	"io"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

func standaloneUp(r runner, h serveHost, env serveEnv, tr *tx.Tx, backend servingBackend, service, model string, flags []string, out, stderr io.Writer) int {
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	// A local replacement must not leave workers from a DGX deployment running.
	ledger, err := state.Load(StatePathFor(h.home))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	roster, _ := ledger.Get("roster")
	if roster != "" {
		entries, err := fabric.ParseRoster(roster)
		if err != nil || len(entries) != 1 || entries[0].Name != h.hostname || entries[0].Node != 1 {
			return requireFail(stderr, "standalone serving requires a Spark outside a registered DGX cluster")
		}
	}
	if len(peerNames(h.hosts, h.hostname, true)) > 0 ||
		len(peerNames(h.hosts, h.hostname, false)) > 0 || len(h.peers) > 0 {
		return requireFail(stderr, "standalone serving requires a Spark outside a registered DGX cluster")
	}
	if !r.lookPath("docker") {
		return requireFail(stderr, "docker not found.")
	}
	if err := validateStandaloneFlags(model, flags); err != nil {
		return requireFail(stderr, err.Error())
	}
	port, err := serving.ExtractPort(flags)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	timeout, err := serving.StartupTimeout(env.startupRaw)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	cmd, err := backend.command(servingRankRequest{model: model, nodes: 1, flags: flags})
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	name := vllmContainer
	var image string
	if service == "vllm" {
		image, err = serving.VLLMImage(env.vllmImage)
	} else {
		name = sglangCont
		image, err = serving.SGLangImage(env.sglangImage)
	}
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	imageID, err := servingImages(r, h, env, tr, image)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	h.standalone = true
	options, err := backend.preflight(r, h, env, tr, imageID, out)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	ret, err := servingRetain(r, h, env, tr, service, service == "vllm", out)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	localEnv, err := appendServingProbeMount(options.withLabels("local", ret.labels))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := startServingRank(r, env, "", "local", name, localEnv, "", cache+":"+vllmCacheMount, imageID, cmd); err != nil {
		return requireFail(stderr, err.Error())
	}
	if waitForAPI(r, h, env, ret, backend, name, port, model, timeout, false, out, stderr, flags...) != 0 {
		return requireFail(stderr, "standalone serving did not become ready")
	}
	_, _ = fmt.Fprintf(out, "Standalone %s is up. Stop it with dgx %s-down.\n", service, service)
	return 0
}

func validateStandaloneFlags(model string, flags []string) error {
	if strings.HasPrefix(model, "-") || strings.HasPrefix(model, "@") {
		return fmt.Errorf("standalone serving requires a model argument before launch options")
	}
	for _, raw := range flags {
		name, _, _ := strings.Cut(raw, "=")
		name = strings.ReplaceAll(name, "_", "-")
		if name == "--" || strings.HasPrefix(name, "@") {
			return fmt.Errorf("standalone serving requires explicit engine options")
		}
		if !strings.HasPrefix(name, "-") {
			continue
		}
		for _, forbidden := range []string{"--config", "--nnodes", "--node-rank", "--master-addr", "--master-port",
			"--dist-init-addr", "--nccl-init-addr", "--distributed-executor-backend", "--use-ray", "--headless",
			"--data-parallel-address", "--data-parallel-start-rank", "--data-parallel-rank", "--data-parallel-rpc-port"} {
			if strings.HasPrefix(forbidden, name) || strings.HasPrefix(name, forbidden+".") {
				return fmt.Errorf("standalone serving cannot use %s", name)
			}
		}
		if name == "-n" || name == "-r" {
			return fmt.Errorf("standalone serving cannot use %s", name)
		}
	}
	return nil
}
