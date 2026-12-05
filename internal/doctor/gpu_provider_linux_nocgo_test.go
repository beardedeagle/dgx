//go:build linux && !cgo

package doctor

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestNvidiaSMIProvider(t *testing.T) {
	useNvidiaSMIFixture(t, `#!/bin/sh
case "$*" in
  "--query-gpu=driver_version --format=csv,noheader")
    printf '%s\n' '580.178.04' '580.178.04' ;;
  "--query-gpu=temperature.gpu,power.draw,clocks.current.sm,clocks_throttle_reasons.active --format=csv,noheader")
    printf '%s\n' '47, 9.85 W, 2405 MHz, 0x0000000000000000' '"50","12.00 W","2350 MHz","0x0000000000000040"' ;;
  *) exit 1 ;;
esac
`)

	provider := NewGPUProvider()
	if version, err := provider.DriverVersion(t.Context()); version != "580.178.04" || err != nil {
		t.Errorf("DriverVersion() = %q, %v", version, err)
	}
	metrics, err := provider.Telemetry(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	var rows []string
	for _, m := range metrics {
		rows = append(rows, m.String())
	}
	want := []string{
		"47, 9.85 W, 2405 MHz, 0x0000000000000000",
		"50, 12.00 W, 2350 MHz, 0x0000000000000040",
	}
	if !slices.Equal(rows, want) {
		t.Errorf("Telemetry() = %q; want %q", rows, want)
	}
}

func TestNvidiaSMIProviderRejectsBadOutput(t *testing.T) {
	for _, tc := range []struct {
		name   string
		script string
	}{
		{"nonzero exit with valid output", "echo '47, 9.85 W, 2405 MHz, 0x0'; exit 9"},
		{"unavailable field", "echo '47, N/A, 2405 MHz, 0x0'"},
		{"malformed field", "echo '47, 9.85 W, bad MHz, 0x0'"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			useNvidiaSMIFixture(t, "#!/bin/sh\n"+tc.script+"\n")
			if rows, err := NewGPUProvider().Telemetry(t.Context()); len(rows) != 0 || err == nil {
				t.Errorf("Telemetry() = %q, %v; want no data and an error", rows, err)
			}
		})
	}
}

func TestNvidiaSMIProviderHandlesMissingExecutable(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	if version, err := NewGPUProvider().DriverVersion(t.Context()); version != "" || !errors.Is(err, exec.ErrNotFound) {
		t.Errorf("DriverVersion() = %q, %v; want no version and a missing executable error", version, err)
	}
}

func TestNvidiaSMIProviderCancelsQuery(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "probe")
	t.Setenv("DGX_TEST_PROBE", marker)
	useNvidiaSMIFixture(t, `#!/bin/sh
echo started >>"$DGX_TEST_PROBE"
exec /bin/sleep 30
`)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	provider := NewGPUProvider()
	done := make(chan error, 1)
	go func() {
		_, err := provider.DriverVersion(ctx)
		done <- err
	}()
	for deadline := time.Now().Add(3 * time.Second); ; {
		if _, err := os.Stat(marker); err == nil {
			break
		} else if !errors.Is(err, os.ErrNotExist) {
			t.Fatal(err)
		}
		if time.Now().After(deadline) {
			t.Fatal("GPU probe did not start")
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("driver query returned %v after cancellation", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancellation did not stop the driver query")
	}

	if _, err := provider.Telemetry(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("telemetry query returned %v after cancellation", err)
	}
	calls, err := os.ReadFile(marker)
	if err != nil {
		t.Fatal(err)
	}
	if string(calls) != "started\n" {
		t.Fatalf("cancelled telemetry query started a subprocess: %q", calls)
	}
}

func useNvidiaSMIFixture(t *testing.T, script string) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "nvidia-smi"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir)
}
