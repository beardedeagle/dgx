package commands

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestServingProbeYAMLAndTransport(t *testing.T) {
	for _, network := range []string{"tcp", "unix"} {
		t.Run(network, func(t *testing.T) {
			dir := t.TempDir()
			socket := filepath.Join(dir, "head socket")
			address := "127.0.0.1:0"
			if network == "unix" {
				address = socket
			}
			listener, err := net.Listen(network, address)
			if err != nil {
				t.Fatal(err)
			}
			head := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/model root/v1/models" || r.Header.Get("Authorization") != "Bearer cli-key" || len(r.TLS.PeerCertificates) != 1 {
					http.Error(w, "unexpected probe request", http.StatusUnauthorized)
					return
				}
				_, _ = fmt.Fprint(w, `{"data":[{"id":"published-name"}]}`)
			}))
			_ = head.Listener.Close()
			head.Listener = listener
			head.TLS = &tls.Config{ClientAuth: tls.RequireAnyClientCert}
			head.StartTLS()
			t.Cleanup(head.Close)
			server := head.TLS.Certificates[0]
			cert := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: server.Certificate[0]})
			key, err := x509.MarshalPKCS8PrivateKey(server.PrivateKey)
			if err != nil {
				t.Fatal(err)
			}
			certPath := filepath.Join(dir, "server.pem")
			if err := os.WriteFile(certPath, cert, 0o600); err != nil {
				t.Fatal(err)
			}
			config := filepath.Join(dir, "app.yaml")
			data := fmt.Sprintf("port: 1\nroot_path: /model root\nserved_model_name: [published-name, alias]\napi_key: [yaml-key]\nssl_certfile: %q\n", certPath)
			flags := []string{"--config", config, "--api-key", "cli-key"}
			if network == "unix" {
				data += fmt.Sprintf("uds: %q\n", socket)
			} else {
				flags = append(flags, "--port", strconv.Itoa(listener.Addr().(*net.TCPAddr).Port))
			}
			if err := os.WriteFile(config, []byte(data), 0o600); err != nil {
				t.Fatal(err)
			}
			req := servingProbeRequest{
				Service: "vllm", Model: "base-model", Flags: flags,
				Cert: cert, Key: pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: key}),
			}
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			if err := probeServingHead(ctx, req); err != nil {
				t.Fatal(err)
			}
			req.Flags = append(req.Flags, "--served-model-name", "absent")
			if err := probeServingHead(ctx, req); err == nil {
				t.Fatal("probe accepted a response without the configured model")
			}
		})
	}
}
