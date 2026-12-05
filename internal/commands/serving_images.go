package commands

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	osexec "os/exec"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/tx"
)

func dkr(r runner, args ...string) (stdout, stderr string, code int, err error) {
	return dkrIO(r, nil, args...)
}

// dockerImagePresent mirrors `dkr image inspect <image>`: exit zero means
// the image is on this host. Any probe error (binary missing, daemon down)
// reads as absent so the caller's setup-vllm die fires, exactly as the
// oracle's >/dev/null 2>&1 does.
func dockerImagePresent(r runner, image string) bool {
	_, _, code, err := dkr(r, "image", "inspect", image)
	return err == nil && code == 0
}

// dockerImageID returns the image's immutable Id (`{{.Id}}`), or an error
// naming the image when the inspect fails or the id is not sha256:hex64.
func dockerImageID(r runner, image string) (string, error) {
	out, serr, code, err := dkr(r, "image", "inspect", "-f", "{{.Id}}", image)
	if err != nil {
		return "", fmt.Errorf("serving: image inspect %s: %w", image, err)
	}
	if code != 0 {
		return "", fmt.Errorf("serving: image inspect %s: %s", image, strings.TrimRight(serr, "\n"))
	}
	id := strings.TrimSpace(out)
	if !regexp.MustCompile(`^sha256:[a-f0-9]{64}$`).MatchString(id) {
		return "", fmt.Errorf("Invalid image ID: %s (%s)", image, id) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return id, nil
}

// dockerRepoDigest returns the first RepoDigests entry
// (`{{index .RepoDigests 0}}`), or "" when the image has none.
func dockerRepoDigest(r runner, image string) string {
	out, _, code, err := dkr(r, "inspect", "--format", "{{index .RepoDigests 0}}", image)
	if err != nil || code != 0 {
		return ""
	}
	return strings.TrimSpace(out)
}

// dockerPull runs `dkr pull <image>` with progress surfaced to stderr (S11).
func dockerPull(r runner, image string) error {
	out, serr, code, err := dkr(r, "pull", image)
	// Surface the pull progress; the oracle streams it directly.
	if out != "" {
		_, _ = fmt.Fprint(os.Stderr, out)
	}
	if serr != "" {
		// Keep pull diagnostics visible but do not fail on progress alone.
		_ = serr
	}
	if err != nil {
		return fmt.Errorf("serving: docker pull %s: %w", image, err)
	}
	if code != 0 {
		return fmt.Errorf("serving: docker pull %s (exit %d): %s", image, code, strings.TrimRight(serr, "\n"))
	}
	return nil
}

// dkrIO preserves the Docker client's input across the group fallback.
func dkrIO(r runner, stdin []byte, args ...string) (string, string, int, error) {
	name, argv, prefix, err := dockerInvocation(r, args)
	if err != nil {
		return "", "", -1, err
	}
	if prefix != nil {
		stdin = append(prefix, stdin...)
	}
	return r.localRun(name, argv, nil, stdin)
}

// streamSaveLoad streams the local Docker export into the peer Engine API.
// The peer's Docker CLI opens its own configured daemon connection.
func streamSaveLoad(r runner, env serveEnv, target, exportRef, peer, image string) error {
	failed := fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	if _, ok := r.(realRunner); !ok {
		save, _, code, err := dkrIO(r, nil, "save", exportRef)
		if err != nil || code != 0 {
			return failed
		}
		_, _, code, err = r.localRun("ssh", serveSSH(env.user, target, "docker load"), nil, []byte(save))
		if err != nil || code != 0 {
			return failed
		}
		return nil
	}
	ctx := commandContext()
	name, argv, prefix, err := dockerInvocation(r, []string{"save", exportRef})
	if err != nil {
		return failed
	}
	saveCmd := osexec.CommandContext(ctx, name, argv...)
	saveCmd.Stdin = bytes.NewReader(prefix)
	saveStdout, err := saveCmd.StdoutPipe()
	if err != nil {
		return failed
	}
	if err := saveCmd.Start(); err != nil {
		return failed
	}
	if err := loadPeerDockerImage(ctx, env.user, target, env.peerDockerEnv[target], saveStdout); err != nil {
		_ = saveCmd.Process.Kill()
		_ = saveCmd.Wait()
		return failed
	}
	if err := saveCmd.Wait(); err != nil {
		return failed
	}
	return nil
}

func loadPeerDockerImage(ctx context.Context, user, target string, settings []string, archive io.Reader) error {
	runPeer := sshRun
	sshArgs := serveSSH(user, target, servingPeerDockerCommand(settings, "system", "dial-stdio"))
	transport := &http.Transport{
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			local, remote := net.Pipe()
			go func() {
				// HTTP observes any premature tunnel exit as an interrupted
				// response. The serving check subsequently verifies the ID.
				defer func() { _ = remote.Close() }()
				_, _ = runPeer(sshArgs, remote, remote, io.Discard)
			}()
			return local, nil
		},
	}
	client := &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	return serving.LoadImage(ctx, client, archive)
}

// servingImages distributes each image to every peer and verifies image
// identity, mirroring serving_images. Peers already holding the identical
// Id are skipped; otherwise the image streams save -> ssh -> docker load
// and the peer Id is re-checked. It returns the last image's Id (the
// oracle's SERVING_IMAGE_ID for the single-image callers). S7: streaming
// avoids buffering the image over the fabric address.
func servingImages(r runner, h serveHost, env serveEnv, tr *tx.Tx, images ...string) (string, error) {
	if tr != nil {
		if err := requireProvisional(tr); err != nil {
			return "", err
		}
	}
	lastID := ""
	for _, image := range images {
		id, err := dockerImageID(r, image)
		if err != nil {
			return "", err
		}
		lastID = id
		exportRef := image
		if strings.Contains(image, "@sha256:") {
			exportRef = id
		}
		for _, peer := range h.peers {
			target := clusterTransferHost(peer, h.hosts, h.direct)
			if mgmt := stateValue(h.home, "mtu_lan_"+peer); mgmt == "" && target == "" {
				target = transferTarget(h, peer)
			}
			got, _, code, err := servePeerDocker(r, env, target, "image", "inspect", "-f", "{{.Id}}", exportRef)
			if err == nil && code == 0 && strings.TrimSpace(got) == id {
				continue
			}
			if err := streamSaveLoad(r, env, target, exportRef, peer, image); err != nil {
				return "", err
			}
			verify, verr, code, err := servePeerDocker(r, env, target, "image", "inspect", "-f", "{{.Id}}", id)
			if err != nil || code != 0 {
				_ = verr
				return "", fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
			}
			if strings.TrimSpace(verify) != id {
				return "", fmt.Errorf("Image identity mismatch: %s/%s (%s != %s)", peer, image, strings.TrimSpace(verify), id) //nolint:staticcheck // verbatim oracle diagnostic
			}
		}
	}
	return lastID, nil
}

// dockerGroupLocal mirrors ensure_docker_group for this host: join the
// docker group when missing, journaling the inverse before mutating.
func dockerGroupLocal(r runner, tr *tx.Tx, user string) error {
	out, _, code, err := r.localRun("id", []string{"-nG", user}, nil, nil)
	if err == nil && code == 0 {
		for _, tok := range strings.Fields(out) {
			if tok == "docker" {
				return nil
			}
		}
	}
	if _, _, code, err := r.localRun("getent", []string{"group", "docker"}, nil, nil); err != nil || code != 0 {
		if _, serr, code, err := r.localRun("sudo", []string{"groupadd", "docker"}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("serving: docker groupadd (exit %d): %s", code, strings.TrimRight(serr, "\n"))
		}
	}
	if err := tr.Journal("remove_docker_membership", user); err != nil {
		return fmt.Errorf("serving: docker group journal: %w", err)
	}
	if _, serr, code, err := r.localRun("sudo", []string{"usermod", "-aG", "docker", user}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("serving: docker membership (exit %d): %s", code, strings.TrimRight(serr, "\n"))
	}
	return nil
}

// SetupVLLM implements cmd_setup_vllm: build the Ray-derived image from the
// vLLM image and distribute both to every peer.
//
// Args: args are ignored (the oracle dispatch passes none); stdout and
// stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die or mid-branch failure.
func SetupVLLM(args []string, stdout, stderr io.Writer) int {
	return setupVLLM(realRunner{}, resolveServeEnv(), resolveServeHost(), args, stdout, stderr)
}

// setupVLLM is SetupVLLM with injectable env/host for tests.
func setupVLLM(r runner, env serveEnv, h serveHost, args []string, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(env.home), env.runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, err := r.sudoValidate(); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	if !r.lookPath("docker") {
		return requireFail(stderr, "docker not found; DGX Spark OS ships it; install docker first.")
	}
	w := &printer{w: stdout}
	image, err := serving.VLLMImage(env.vllmImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Docker group\n")
	if err := dockerGroupLocal(r, tr, env.user); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	gateway, err := rayGatewayPrepare(r, env, tr.RunDir)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "invalid Ray gateway configuration")
	}
	_ = gateway
	w.Printf("Preparing a derived image with ray[default]>=2.9,<3 installed at build time.\n")
	w.Printf("Pulling %s locally (large; tens of GB; override: DGX_VLLM_IMAGE)\n", image)
	if _, serr, code, err := dkr(r, "pull", image); err != nil || code != 0 {
		_, _ = fmt.Fprint(stderr, serr)
		return 1
	}
	if digest := dockerRepoDigest(r, image); digest != "" {
		if err := publishDigest(h.home, "vllm_image_digest", digest); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		w.Printf("  resolved digest: %s\n", digest)
		w.Printf("  (pin exactly with: DGX_VLLM_IMAGE=%s)\n", digest)
	}
	w.Printf("Building %s (FROM %s + ray[default]>=2.9,<3)\n", vllmRayImage, image)
	content := []byte("FROM " + image + "\n" + `RUN ["pip", "install", "--no-cache-dir", "ray[default]>=2.9,<3"]` + "\n")
	if _, serr, code, err := dkrIO(r, content, "build", "-t", vllmRayImage, "-"); err != nil || code != 0 {
		_, _ = fmt.Fprint(stderr, serr)
		return requireFail(stderr, "derived image build failed.")
	}
	w.Printf("  %s image built.\n", vllmRayImage)
	for _, peer := range h.peers {
		w.Printf("%s: docker group + image distribution\n", peer)
		if err := peerDockerGroup(r, tr, transferTarget(h, peer), stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	if _, err := servingImages(r, h, env, tr, image, vllmRayImage); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image distribution/verification failed.")
	}
	w.Printf("\n")
	w.Printf("vLLM images prepared on all nodes. Start serving from node 1:\n")
	w.Printf("  dgx vllm-up <model-id> [extra vllm serve flags...]\n")
	return 0
}

// peerDockerGroup runs the journaled membership change on the node
// that owns it, using that node's transaction and sudo prompt.
var peerDockerGroup = func(r runner, tr *tx.Tx, target string, stderr io.Writer) error {
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, base)
	if err != nil {
		return err
	}
	code, err := peerRunBinaryTTY(target, tr.RunID, base, nil, io.Discard, stderr, dgxPath, "_docker-group")
	if err != nil || code != 0 {
		return fmt.Errorf("serving: peer docker group %s (exit %d): %v", target, code, err)
	}
	return nil
}
