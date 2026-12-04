// Tests for interactive password auth (first-pair fallback): BatchMode
// never prompts, interactive configs prompt on the tty seam, and a missing
// tty fails closed.
package ssh

import (
	"errors"
	"os"
	"strings"
	"testing"
)

func swapTTY(t *testing.T, fn func(user, host string) (string, error)) {
	t.Helper()
	old := ttyPassword
	ttyPassword = fn
	t.Cleanup(func() { ttyPassword = old })
}

func TestAuthMethodsBatchModeNoPrompt(t *testing.T) {
	called := false
	swapTTY(t, func(user, host string) (string, error) {
		called = true
		return "secret", nil
	})
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SSH_AUTH_SOCK", "")
	cfg := Config{BatchMode: true, Port: 22}
	_, err := authMethodsFor(cfg, "spark", "peer-1", []string{"/nonexistent/key"})
	if err == nil {
		t.Fatal("authMethodsFor with no keys under BatchMode = nil error, want fail-closed")
	}
	if !strings.Contains(err.Error(), "no usable identity") {
		t.Errorf("err = %v, want no-usable-identity", err)
	}
	if called {
		t.Error("ttyPassword called under BatchMode")
	}
}

func TestAuthMethodsInteractivePrompts(t *testing.T) {
	swapTTY(t, func(user, host string) (string, error) {
		if user != "spark" || host != "peer-1" {
			return "", errors.New("wrong target")
		}
		return "hunter2", nil
	})
	// HOME points nowhere with keys, so only the interactive method remains.
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SSH_AUTH_SOCK", "")
	cfg := Config{BatchMode: false, Port: 22}
	methods, err := authMethodsFor(cfg, "spark", "peer-1", nil)
	if err != nil {
		t.Fatalf("authMethodsFor: %v", err)
	}
	if len(methods) != 2 {
		t.Fatalf("methods = %d, want keyboard-interactive and password", len(methods))
	}
}

func TestTTYPasswordNoTTY(t *testing.T) {
	oldOpen := openTTY
	openTTY = func() (*os.File, error) { return nil, errors.New("no tty") }
	t.Cleanup(func() { openTTY = oldOpen })
	_, err := ttyPassword("spark", "peer-1")
	if err == nil || !strings.Contains(err.Error(), "no usable identity") {
		t.Errorf("err = %v, want fail-closed no-usable-identity", err)
	}
}
