package commands

import (
	"bufio"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/serving"
)

// Ray gateway defaults from ray_gateway_prepare.
const (
	defaultCaddyImage  = "caddy:2.11.4-alpine@sha256:5f5c8640aae01df9654968d946d8f1a56c497f1dd5c5cda4cf95ab7c14d58648"
	mtlsListenDefault  = "0.0.0.0:8443"
	gatewayConfigMount = "/dgx-caddy-config"
	gatewayConfigName  = "caddy.json"
	gatewayConfigLabel = "io.dgx.gateway-config"
)

// rayGatewayState describes the validated image, listener, and certificate
// mount for a Ray gateway.
type rayGatewayState struct {
	enabled   bool
	name      string // DGX_RAY_MTLS_NAME
	listen    string // DGX_RAY_MTLS_LISTEN (default applied)
	caddyJSON string // staged ray-caddy.json bytes
	mount     string // staged ray-mount (type=bind,...)
	image     string // resolved Caddy image reference
	imageID   string // resolved image Id
}

// validateMTLSSelection is ray_gateway_prepare's DGX_RAY_MTLS switch:
// "" and "0" disable the gateway; "1" enables it; anything else fails with
// the oracle's stderr line. It is the MTLS selection the mTLS plugin id
// ("ray") keys off: the gateway exists to serve that plugin's HTTPS
// identity (name + listen), and callers branch on enabled.
func validateMTLSSelection(raw string) (bool, error) {
	switch raw {
	case "", "0":
		return false, nil
	case "1":
		return true, nil
	default:
		return false, fmt.Errorf("DGX_RAY_MTLS must be 0 or 1")
	}
}

// mtlsListen resolves the gateway listen: the DGX_RAY_MTLS_LISTEN
// override or 0.0.0.0:8443. The shape is IP:port with bracketed IPv6.
var mtlsListenPattern = regexp.MustCompile(`^(\[[^\]]+\]|[^:]+):([0-9]+)$`)

// validateMTLSListen checks the gateway listen shape as ray_gateway_prepare
// does: a bracketed or bare host plus a 1..65535 port.
func validateMTLSListen(listen string) error {
	m := mtlsListenPattern.FindStringSubmatch(listen)
	if m == nil {
		return fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_LISTEN must be IP:port (bracket IPv6)") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	port, err := strconv.Atoi(m[2])
	if err != nil || port < 1 || port > 65535 {
		return fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_LISTEN must be IP:port (bracket IPv6)") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	return nil
}

// caddyConfigJSON configures the validated listen address to proxy Ray
// requests over mandatory mutual TLS.
func caddyConfigJSON(listen string) string {
	return `{"admin": {"listen": "unix//tmp/caddy-admin.sock", "config": {"persist": false}}, ` +
		`"apps": {"tls": {"certificates": {"load_files": [{"certificate": "/certs/server.crt", "key": "/certs/server.key", "tags": ["ray"]}]}}, ` +
		`"http": {"servers": {"ray": {"listen": ["` + listen + `"], "automatic_https": {"disable": true}, "strict_sni_host": false, ` +
		`"tls_connection_policies": [{"certificate_selection": {"any_tag": ["ray"]}, "client_authentication": {"mode": "require_and_verify", "ca": {"provider": "file", "pem_files": ["/certs/client-ca.crt"]}}}], ` +
		`"routes": [{"handle": [{"handler": "reverse_proxy", "upstreams": [{"dial": "127.0.0.1:8265"}], "flush_interval": -1}]}]}}}}}`
}

// rayMountSpec is the staged bind mount for the mTLS directory:
// type=bind,src=<dir>,dst=/certs,readonly (csv-writer row, no quoting for
// paths without commas).
func rayMountSpec(dir string) string {
	return "type=bind,src=" + dir + ",dst=/certs,readonly"
}

// caddyImage resolves the DGX_RAY_CADDY_IMAGE override or the pinned
// default.
func caddyImage(override string) string {
	if override == "" {
		return defaultCaddyImage
	}
	return override
}

// checkedFile mirrors the oracle's checked_file(): regular file owned by
// root or the invoker, not writable by other where specified.
func checkedFile(path string, private bool) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		if st.Uid != 0 && int(st.Uid) != os.Getuid() {
			return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	mode := info.Mode().Perm()
	if private {
		if mode&0o077 != 0 {
			return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
		}
	} else {
		if mode&0o022 != 0 {
			return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	return nil
}

// rayGatewayPrepare verifies the certificates before accessing Docker.
// For an enabled gateway, it validates the config in the selected ARM64
// Caddy image and stages the config and mount in the transaction directory.
func rayGatewayPrepare(r runner, env serveEnv, logDir string) (rayGatewayState, error) {
	enabled, err := validateMTLSSelection(env.rayMTLS)
	if err != nil {
		return rayGatewayState{}, err
	}
	if !enabled {
		return rayGatewayState{}, nil
	}
	if env.rayMTLSDir == "" || !strings.HasPrefix(env.rayMTLSDir, "/") {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	dirInfo, err := os.Stat(env.rayMTLSDir)
	if err != nil || !dirInfo.IsDir() {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	if st, ok := dirInfo.Sys().(*syscall.Stat_t); ok {
		if st.Uid != 0 && int(st.Uid) != os.Getuid() {
			return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
		}
	}
	if dirInfo.Mode().Perm()&0o077 != 0 {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	entries, err := os.ReadDir(env.rayMTLSDir)
	if err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	wantFiles := map[string]bool{"server.crt": true, "server.key": true, "client-ca.crt": true}
	if len(entries) != len(wantFiles) {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	for _, e := range entries {
		if !wantFiles[e.Name()] {
			return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // preserve the CLI diagnostic prefix
		}
	}
	serverCRT := env.rayMTLSDir + "/server.crt"
	serverKey := env.rayMTLSDir + "/server.key"
	caFile := env.rayMTLSDir + "/client-ca.crt"
	if err := checkedFile(serverCRT, false); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(serverKey, true); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(caFile, false); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if env.rayClientCert == "" || env.rayClientKey == "" {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_CLIENT_CERT and DGX_RAY_CLIENT_KEY are required with mTLS") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	if err := checkedFile(env.rayClientCert, false); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(env.rayClientKey, true); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if env.rayMTLSName == "" {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_NAME must be a DNS name or IP address") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	name := env.rayMTLSName
	if ip := net.ParseIP(name); ip == nil {
		if len(name) > 253 || !regexp.MustCompile(`^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$`).MatchString(strings.TrimSuffix(name, ".")) {
			return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_NAME must be a DNS name or IP address") //nolint:staticcheck // preserve the CLI diagnostic prefix
		}
	}
	listen := env.rayMTLSListen
	if listen == "" {
		listen = mtlsListenDefault
	}
	if err := validateMTLSListen(listen); err != nil {
		return rayGatewayState{}, err
	}
	m := mtlsListenPattern.FindStringSubmatch(listen)
	hostPart := strings.Trim(m[1], "[]")
	if ip := net.ParseIP(hostPart); ip == nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: DGX_RAY_MTLS_LISTEN must be IP:port (bracket IPv6)") //nolint:staticcheck // preserve the CLI diagnostic prefix
	}
	if err := verifyRayGatewayCertificates(serverCRT, serverKey, caFile, env); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %w", err) //nolint:staticcheck // preserve preflight diagnostic
	}
	image := caddyImage(env.rayCaddyImage)
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			return rayGatewayState{}, err
		}
	}
	imageID, err := dockerImageID(r, image)
	if err != nil {
		return rayGatewayState{}, err
	}
	out, _, code, err := dkr(r, "image", "inspect", "-f", "{{.Os}}/{{.Architecture}}", imageID)
	if err != nil || code != 0 {
		return rayGatewayState{}, fmt.Errorf("serving: gateway image inspect: %w", err)
	}
	platform := strings.TrimSpace(out)
	if platform != "linux/arm64" {
		return rayGatewayState{}, fmt.Errorf("Ray gateway image must support Linux ARM64: %s", platform) //nolint:staticcheck // verbatim oracle diagnostic
	}
	st := rayGatewayState{
		enabled:   true,
		name:      env.rayMTLSName,
		listen:    listen,
		caddyJSON: caddyConfigJSON(listen),
		mount:     rayMountSpec(env.rayMTLSDir),
		image:     image,
		imageID:   imageID,
	}
	uid := strconv.Itoa(os.Getuid())
	if uid == "" || uid == "0" {
		uid = env.user
	}
	validateArgs := []string{"run", "--rm", "-i", "--network", "none", "--read-only", "--user", uid, "--cap-drop", "ALL",
		"--cap-add", "NET_BIND_SERVICE", "--security-opt", "no-new-privileges",
		"--tmpfs", "/tmp", "--tmpfs", "/data", "--tmpfs", "/config",
		"--mount", st.mount, "--entrypoint", "caddy", imageID, "validate", "--config", "/dev/stdin"}
	_, serr, code, err := dkrIO(r, []byte(st.caddyJSON), validateArgs...)
	if err != nil || code != 0 {
		_ = serr
		return rayGatewayState{}, fmt.Errorf("serving: gateway config validate (exit %d): %s", code, strings.TrimRight(serr, "\n"))
	}
	if err := stageGatewayFiles(logDir, st); err != nil {
		return rayGatewayState{}, err
	}
	return st, nil
}

func verifyRayGatewayCertificates(serverCRT, serverKey, clientCA string, env serveEnv) error {
	server, err := tls.LoadX509KeyPair(serverCRT, serverKey)
	if err != nil {
		return fmt.Errorf("server certificate and key: %w", err)
	}
	// The final certificate in the server bundle is the configured trust anchor.
	anchor, err := x509.ParseCertificate(server.Certificate[len(server.Certificate)-1])
	if err != nil {
		return fmt.Errorf("server trust anchor: %w", err)
	}
	serverRoots := x509.NewCertPool()
	serverRoots.AddCert(anchor)
	if err := verifyGatewayChain(server.Certificate, x509.VerifyOptions{
		Roots: serverRoots, DNSName: env.rayMTLSName, KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}); err != nil {
		return fmt.Errorf("server certificate: %w", err)
	}

	client, err := tls.LoadX509KeyPair(env.rayClientCert, env.rayClientKey)
	if err != nil {
		return fmt.Errorf("client certificate and key: %w", err)
	}
	caPEM, err := os.ReadFile(clientCA)
	if err != nil {
		return fmt.Errorf("read client CA: %w", err)
	}
	clientRoots := x509.NewCertPool()
	if !clientRoots.AppendCertsFromPEM(caPEM) {
		return fmt.Errorf("client CA file %s contains no valid certificates", clientCA)
	}
	if err := verifyGatewayChain(client.Certificate, x509.VerifyOptions{
		Roots: clientRoots, KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth},
	}); err != nil {
		return fmt.Errorf("client certificate: %w", err)
	}
	return nil
}

func verifyGatewayChain(chain [][]byte, opts x509.VerifyOptions) error {
	leaf, err := x509.ParseCertificate(chain[0])
	if err != nil {
		return err
	}
	opts.Intermediates = x509.NewCertPool()
	for _, der := range chain[1:] {
		cert, err := x509.ParseCertificate(der)
		if err != nil {
			return err
		}
		opts.Intermediates.AddCert(cert)
	}
	_, err = leaf.Verify(opts)
	return err
}

// stageGatewayFiles writes the validated config and mount to the run directory.
func stageGatewayFiles(runDir string, st rayGatewayState) error {
	if runDir == "" {
		return fmt.Errorf("serving: gateway stage: no run directory")
	}
	if err := writeRunFile(runDir+"/ray-caddy.json", []byte(st.caddyJSON)); err != nil {
		return err
	}
	return writeRunFile(runDir+"/ray-mount", []byte(st.mount))
}

// writeRunFile publishes one staged run file (temp + rename, matching the
// oracle's staging posture for non-ledger artifacts).
func writeRunFile(path string, content []byte) error {
	tmp := path + ".new"
	if err := os.WriteFile(tmp, content, 0o600); err != nil {
		return fmt.Errorf("serving: stage %s: %w", path, err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("serving: stage %s: %w", path, err)
	}
	return nil
}

func gatewayConfigVolume(r runner, env serveEnv, target, host, id string) (bool, error) {
	format := `{{index .Config.Labels "` + gatewayConfigLabel + `"}}{{println}}{{json .Mounts}}`
	out, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", format, id)
	if err != nil || code != 0 {
		return false, fmt.Errorf("inspect gateway config mount on %s (exit %d)", host, code)
	}
	marker, data, ok := strings.Cut(out, "\n")
	if !ok || marker != "1" {
		return false, fmt.Errorf("missing managed gateway config marker on %s", host)
	}
	var mounts []struct {
		Type        string
		Name        string
		Destination string
	}
	if err := json.Unmarshal([]byte(data), &mounts); err != nil {
		return false, fmt.Errorf("invalid gateway config mount details on %s", host)
	}
	for _, mount := range mounts {
		if mount.Destination == gatewayConfigMount {
			if mount.Type != "volume" || !validServingDigest(mount.Name) {
				return false, fmt.Errorf("refusing unexpected gateway config source on %s", host)
			}
			return true, nil
		}
	}
	return false, nil
}

// rayGatewayProbe dials the gateway with the client certificate and
// validates the Ray version payload within the startup deadline.
func rayGatewayProbe(ctx context.Context) error {
	name := os.Getenv("DGX_RAY_MTLS_NAME")
	listen := os.Getenv("DGX_RAY_MTLS_LISTEN")
	if listen == "" {
		listen = mtlsListenDefault
	}
	if name == "" {
		return fmt.Errorf("serving: Ray gateway probe: missing DGX_RAY_MTLS_NAME")
	}
	var hostPart, portPart string
	if strings.HasPrefix(listen, "[") {
		if i := strings.LastIndex(listen, "]:"); i >= 0 {
			hostPart = listen[1:i]
			portPart = listen[i+2:]
		} else {
			return fmt.Errorf("serving: Ray gateway probe: invalid listen %q", listen)
		}
	} else if i := strings.LastIndex(listen, ":"); i >= 0 {
		hostPart = listen[:i]
		portPart = listen[i+1:]
	} else {
		return fmt.Errorf("serving: Ray gateway probe: invalid listen %q", listen)
	}
	dialHost := map[string]string{"0.0.0.0": "127.0.0.1", "::": "::1"}[hostPart]
	if dialHost == "" {
		dialHost = hostPart
	}
	if strings.Contains(dialHost, ":") && !strings.HasPrefix(dialHost, "[") {
		dialHost = "[" + dialHost + "]"
	}
	addr := dialHost + ":" + portPart
	caCert := os.Getenv("DGX_RAY_MTLS_DIR")
	if caCert == "" {
		return fmt.Errorf("serving: Ray gateway probe: missing DGX_RAY_MTLS_DIR")
	}
	serverCRT := caCert + "/server.crt"
	pool := x509.NewCertPool()
	if pem, err := os.ReadFile(serverCRT); err == nil {
		pool.AppendCertsFromPEM(pem)
	}
	cfg := &tls.Config{RootCAs: pool, ServerName: name, MinVersion: tls.VersionTLS12}
	if certFile := os.Getenv("DGX_RAY_CLIENT_CERT"); certFile != "" {
		keyFile := os.Getenv("DGX_RAY_CLIENT_KEY")
		cert, err := tls.LoadX509KeyPair(certFile, keyFile)
		if err != nil {
			return fmt.Errorf("serving: Ray gateway probe: client cert: %w", err)
		}
		cfg.Certificates = []tls.Certificate{cert}
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	dialer := tls.Dialer{Config: cfg}
	conn, err := dialer.DialContext(ctx, "tcp", addr)
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe dial: %w", err)
	}
	defer func() { _ = conn.Close() }()
	deadline, _ := ctx.Deadline()
	if err := conn.SetDeadline(deadline); err != nil {
		return err
	}
	authority := name
	if strings.Contains(name, ":") && !strings.Contains(name, "]") {
		authority = "[" + name + "]"
	}
	_, _ = fmt.Fprintf(conn, "GET /api/version HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n", authority)
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe HTTP: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 65536))
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe body: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("serving: Ray gateway probe: HTTP %d", resp.StatusCode)
	}
	if err := serving.ValidateRayVersion(body); err != nil {
		return err
	}
	return nil
}

// probeRayGatewayVersion validates one gateway /api/version payload with
// the serving predicate (the readiness subdetail the loop checks).
func probeRayGatewayVersion(payload []byte) error { return serving.ValidateRayVersion(payload) }

func startRayGateway(r runner, env serveEnv, st rayGatewayState, transaction string) error {
	archive, err := servingFileArchive(gatewayConfigName, int64(len(st.caddyJSON)), 0o444, strings.NewReader(st.caddyJSON))
	if err != nil {
		return fmt.Errorf("package Ray gateway configuration: %w", err)
	}
	return createServingContainer(r, env, "", "local", gatewayCreateArgs(st, env.user, transaction), archive, gatewayConfigMount+"/")
}

// A daemon-managed volume keeps the validated JSON across Docker restarts.
// Its default root ownership and the file mode keep Caddy's user read-only.
func gatewayCreateArgs(st rayGatewayState, user string, transaction string) []string {
	uid := strconv.Itoa(os.Getuid())
	if uid == "" || uid == "0" {
		uid = user
	}
	if uid == "" {
		uid = "1000"
	}
	return []string{"create", "--name", gatewayCont, "--network", "host",
		"--read-only", "--user", uid, "--cap-drop", "ALL", "--cap-add", "NET_BIND_SERVICE",
		"--security-opt", "no-new-privileges",
		"--tmpfs", "/tmp", "--tmpfs", "/data", "--tmpfs", "/config",
		"--mount", st.mount, "--mount", "type=volume,dst=" + gatewayConfigMount + ",volume-nocopy",
		"--label", dgxOwnerLabel + "=dgx",
		"--label", dgxServiceLabel + "=ray-gateway",
		"--label", dgxTXLabel + "=" + transaction,
		"--label", gatewayConfigLabel + "=1",
		"--entrypoint", "caddy", st.imageID, "run", "--config", gatewayConfigMount + "/" + gatewayConfigName}
}
