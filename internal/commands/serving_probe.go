package commands

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/serving"
	"go.yaml.in/yaml/v3"
)

const servingProbePath = "/run/dgx-serving-probe"

func appendServingProbeMount(args []string) ([]string, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("locate serving probe executable: %w", err)
	}
	if strings.Contains(exe, ":") {
		return nil, fmt.Errorf("serving probe executable path cannot be used as a Docker volume")
	}
	return append(args, "--volume", exe+":"+servingProbePath+":ro"), nil
}

type servingProbeRequest struct {
	Service   string
	Model     string
	Flags     []string
	Cert, Key []byte
}

func boundedProbeRunner(r runner, ctx context.Context) runner {
	if real, ok := r.(realRunner); ok {
		real.probeContext = ctx
		return real
	}
	return r
}

// The helper shares the head's PID and mount namespaces. Secrets travel on
// stdin so Docker's exec argv and DGX's logs never contain probe credentials.
var apiProbe = func(ctx context.Context, r runner, containerID, service, model string, flags []string) error {
	req := servingProbeRequest{
		Service: service,
		Model:   model,
		Flags:   append([]string{"--host", "0.0.0.0", "--port", "8000"}, flags...),
	}
	cert, key := os.Getenv("SPARK_API_CLIENT_CERT"), os.Getenv("SPARK_API_CLIENT_KEY")
	if (cert == "") != (key == "") {
		return fmt.Errorf("set both SPARK_API_CLIENT_CERT and SPARK_API_CLIENT_KEY")
	}
	if cert != "" {
		var err error
		req.Cert, err = os.ReadFile(cert)
		if err != nil {
			return fmt.Errorf("read API client certificate: %w", err)
		}
		req.Key, err = os.ReadFile(key)
		if err != nil {
			return fmt.Errorf("read API client key: %w", err)
		}
	}
	data, err := json.Marshal(req)
	if err != nil {
		return err
	}
	if containerID == "" {
		return fmt.Errorf("missing serving head container")
	}
	deadline, _ := ctx.Deadline()
	if time.Until(deadline) <= 0 {
		return context.DeadlineExceeded
	}
	_, stderr, status, err := dkrIO(boundedProbeRunner(r, ctx), data, "exec", "-i", containerID, servingProbePath, "_serving-probe")
	if err != nil || status != 0 {
		return fmt.Errorf("serving probe (exit %d): %s %v", status, trimmedErr(stderr), err)
	}
	return nil
}

// ServingProbe reads the request for a freshly launched serving head and
// verifies the exact connection before sending an HTTP authorization header.
// It returns 0 when the expected model is ready and 1 on any probe failure.
func ServingProbe(stdin io.Reader, stdout, stderr io.Writer) int {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	var req servingProbeRequest
	if err := json.NewDecoder(io.LimitReader(stdin, 4<<20)).Decode(&req); err != nil {
		_, _ = fmt.Fprintln(stderr, "invalid serving probe request")
		return 1
	}
	if err := probeServingHead(ctx, req); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}

// probeFlags holds the connection settings after applying command flags
// over the serving config file.
type probeFlags struct {
	port   int
	host   string
	root   string
	socket string
	model  string
	key    string
	cert   string
}

func parseProbeFlags(service, model string, flags []string) (probeFlags, error) {
	known := map[string]bool{
		"config": true, "host": true, "port": true, "uds": true, "unix-socket": true, "socket": true,
		"model-path": true, "served-model-name": true, "api-key": true, "ssl-certfile": true,
		"root-path": true, "fastapi-root-path": true, "api-root": true,
	}
	overrides := make(map[string]string)
	for i := 0; i < len(flags); i++ {
		if !strings.HasPrefix(flags[i], "--") {
			continue
		}
		name, value, explicit := strings.Cut(flags[i][2:], "=")
		name = strings.ReplaceAll(name, "_", "-")
		if !known[name] {
			continue
		}
		if !explicit {
			if i+1 == len(flags) || strings.HasPrefix(flags[i+1], "--") {
				return probeFlags{}, fmt.Errorf("missing value for --%s", name)
			}
			i++
			value = flags[i]
		}
		overrides[name] = value
	}
	values := make(map[string]any)
	if path := overrides["config"]; path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			return probeFlags{}, fmt.Errorf("read serving config: %w", err)
		}
		var config map[string]any
		if err := yaml.Unmarshal([]byte(raw), &config); err != nil {
			// The parser's diagnostics may include a value containing a key.
			return probeFlags{}, fmt.Errorf("invalid serving YAML in %s", path)
		}
		for name, value := range config {
			values[strings.ReplaceAll(name, "_", "-")] = value
		}
	}
	for name, value := range overrides {
		values[name] = value
	}
	firstValue := func(names ...string) string {
		for _, name := range names {
			switch value := values[name].(type) {
			case string:
				if value != "" {
					return value
				}
			case []any:
				if len(value) > 0 {
					if first, ok := value[0].(string); ok && first != "" {
						return first
					}
				}
			case int:
				if name == "port" {
					return strconv.Itoa(value)
				}
			}
		}
		return ""
	}
	pf := probeFlags{
		port: 8000, host: firstValue("host"), socket: firstValue("uds", "unix-socket", "socket"),
		model: firstValue("served-model-name"), key: firstValue("api-key"), cert: firstValue("ssl-certfile"),
	}
	if pf.model == "" && service == "sglang" {
		pf.model = firstValue("model-path")
	}
	if pf.model == "" {
		pf.model = model
	}
	if service != "sglang" {
		pf.root = firstValue("root-path", "fastapi-root-path", "api-root")
	}
	switch pf.host {
	case "", "0.0.0.0":
		pf.host = "127.0.0.1"
	case "::":
		pf.host = "::1"
	}
	if port, ok := values["port"]; ok && port != nil {
		p, err := strconv.Atoi(firstValue("port"))
		if err != nil || p < 1 || p > 65535 {
			return probeFlags{}, fmt.Errorf("invalid serving port")
		}
		pf.port = p
	}
	if pf.key == "" && service == "vllm" {
		pf.key = os.Getenv("VLLM_API_KEY")
	}
	if strings.ContainsAny(pf.key, "\r\n") {
		return probeFlags{}, fmt.Errorf("invalid API key header")
	}
	return pf, nil
}

func probeServingHead(ctx context.Context, req servingProbeRequest) error {
	if req.Model == "" || req.Service != "vllm" && req.Service != "sglang" {
		return fmt.Errorf("invalid serving service or expected model")
	}
	pf, err := parseProbeFlags(req.Service, req.Model, req.Flags)
	if err != nil {
		return err
	}
	authority := net.JoinHostPort(pf.host, strconv.Itoa(pf.port))
	network, address := "tcp", authority
	if pf.socket != "" {
		network, address = "unix", pf.socket
	}
	socket, err := (&net.Dialer{}).DialContext(ctx, network, address)
	if err != nil {
		return err
	}
	defer func() { _ = socket.Close() }()
	deadline, _ := ctx.Deadline()
	if err := socket.SetDeadline(deadline); err != nil {
		return err
	}
	conn := socket
	stop := context.AfterFunc(ctx, func() { _ = socket.Close() })
	defer stop()
	if pf.cert != "" {
		cfg, err := servingProbeTLS(pf, req)
		if err != nil {
			return err
		}
		tlsConn := tls.Client(socket, cfg)
		if err := tlsConn.HandshakeContext(ctx); err != nil {
			return err
		}
		conn = tlsConn
	}
	path := (&url.URL{Path: strings.TrimRight(pf.root, "/") + "/v1/models"}).EscapedPath()
	if _, err := fmt.Fprintf(conn, "GET %s HTTP/1.1\r\n", strings.ReplaceAll(path, "%25", "%")); err != nil {
		return err
	}
	if err := waitForProbeOwner(ctx, socket); err != nil {
		return err
	}
	headers := "Host: " + authority + "\r\nConnection: close\r\n"
	if pf.key != "" {
		headers += "Authorization: Bearer " + pf.key + "\r\n"
	}
	if _, err := io.WriteString(conn, headers+"\r\n"); err != nil {
		return err
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		return fmt.Errorf("invalid or incomplete serving HTTP response")
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("serving probe: HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return err
	}
	return serving.ValidateModelsResponse(body, pf.model)
}

func servingProbeTLS(pf probeFlags, req servingProbeRequest) (*tls.Config, error) {
	raw, err := os.ReadFile(pf.cert)
	if err != nil {
		return nil, fmt.Errorf("read configured serving TLS certificate: %w", err)
	}
	block, _ := pem.Decode(raw)
	if block == nil || block.Type != "CERTIFICATE" {
		return nil, fmt.Errorf("invalid configured serving TLS certificate")
	}
	leaf, err := x509.ParseCertificate(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("invalid configured serving TLS certificate: %w", err)
	}
	roots := x509.NewCertPool()
	roots.AddCert(leaf)
	cfg := &tls.Config{
		MinVersion: tls.VersionTLS12,
		ServerName: pf.host,
		// The configured leaf pins identity even when the address is loopback.
		InsecureSkipVerify: true,
		VerifyConnection: func(state tls.ConnectionState) error {
			if len(state.PeerCertificates) == 0 || !bytes.Equal(state.PeerCertificates[0].Raw, leaf.Raw) {
				return fmt.Errorf("server certificate changed")
			}
			_, err := state.PeerCertificates[0].Verify(x509.VerifyOptions{Roots: roots})
			return err
		},
	}
	if len(req.Cert) != 0 || len(req.Key) != 0 {
		client, err := tls.X509KeyPair(req.Cert, req.Key)
		if err != nil {
			return nil, fmt.Errorf("invalid API client key pair: %w", err)
		}
		cfg.Certificates = []tls.Certificate{client}
	}
	return cfg, nil
}

func waitForProbeOwner(ctx context.Context, socket net.Conn) error {
	if unixSocket, ok := socket.(*net.UnixConn); ok {
		return checkUnixProbePeer(unixSocket)
	}
	local, remote := socket.LocalAddr().(*net.TCPAddr), socket.RemoteAddr().(*net.TCPAddr)
	for ctx.Err() == nil {
		var inode string
		for _, table := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
			connections, err := os.ReadFile(table)
			if err != nil {
				if os.IsNotExist(err) && table == "/proc/net/tcp6" {
					continue
				}
				return err
			}
			if inode = serverConnectionInode(string(connections), local, remote); inode != "" {
				break
			}
		}
		if inode != "" {
			fds, err := filepath.Glob("/proc/[0-9]*/fd/*")
			if err != nil {
				return err
			}
			for _, fd := range fds {
				if target, err := os.Readlink(fd); err == nil && target == "socket:["+inode+"]" {
					return nil
				}
			}
		}
		select {
		case <-ctx.Done():
		case <-time.After(10 * time.Millisecond):
		}
	}
	return fmt.Errorf("endpoint connection does not belong to this head: %w", ctx.Err())
}

func serverConnectionInode(table string, local, remote *net.TCPAddr) string {
	for _, line := range strings.Split(table, "\n") {
		row := strings.Fields(line)
		if len(row) >= 10 && row[3] == "01" && row[9] != "0" &&
			matchesProcEndpoint(row[1], remote) && matchesProcEndpoint(row[2], local) {
			return row[9]
		}
	}
	return ""
}

func matchesProcEndpoint(field string, endpoint *net.TCPAddr) bool {
	host, port, ok := strings.Cut(field, ":")
	number, err := strconv.ParseUint(port, 16, 16)
	if !ok || err != nil || int(number) != endpoint.Port {
		return false
	}
	address, err := hex.DecodeString(host)
	if err != nil || len(address) != net.IPv4len && len(address) != net.IPv6len {
		return false
	}
	// Linux prints each 32-bit word in native byte order.
	for i := 0; i < len(address); i += 4 {
		address[i], address[i+3] = address[i+3], address[i]
		address[i+1], address[i+2] = address[i+2], address[i+1]
	}
	return net.IP(address).Equal(endpoint.IP)
}
