package serving

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"
)

func TestLoadImageStreamsArchiveAndChecksDaemonResult(t *testing.T) {
	for _, test := range []struct {
		name   string
		status int
		result string
		fail   bool
	}{
		{"loaded", http.StatusOK, "{\"stream\":\"Loaded image\\n\"}\n", false},
		{"engine progress error", http.StatusOK, "{}\n{\"errorDetail\":{\"message\":\"invalid tar\"}}\n", true},
		{"HTTP failure", http.StatusBadRequest, "{}\n", true},
		{"invalid progress", http.StatusOK, "{}\n{", true},
	} {
		t.Run(test.name, func(t *testing.T) {
			const archive = "image archive bytes"
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				data, err := io.ReadAll(r.Body)
				if err != nil || string(data) != archive || r.Method != "POST" || r.URL.Path != "/images/load" ||
					r.URL.Query().Get("quiet") != "1" || r.Header.Get("Content-Type") != "application/x-tar" {
					t.Error("image load did not receive the requested archive and operation")
				}
				w.WriteHeader(test.status)
				_, _ = fmt.Fprint(w, test.result)
			}))
			defer server.Close()
			transport := &http.Transport{DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
				return (&net.Dialer{}).DialContext(ctx, network, server.Listener.Addr().String())
			}}
			defer transport.CloseIdleConnections()
			client := &http.Client{Transport: transport}
			err := LoadImage(t.Context(), client, iotest.OneByteReader(strings.NewReader(archive)))
			if (err != nil) != test.fail {
				t.Errorf("LoadImage returned %v; want error %t", err, test.fail)
			}
		})
	}
}
