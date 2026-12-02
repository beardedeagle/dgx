package commands

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"github.com/beardedeagle/dgx/internal/fabric"
)

// printer writes formatted lines to a writer, discarding the error (a
// broken pipe is not recoverable here).
type printer struct{ w io.Writer }

func (p *printer) Printf(format string, args ...any) {
	_, _ = fmt.Fprintf(p.w, format, args...)
}

// detectIfaces runs ibdev2netdev and parses its Up interfaces, dying the
// original implementation way when the tool or the Up set is missing. The error texts are
// byte-verbatim original implementation die strings, punctuation included.
//
//nolint:staticcheck // original implementation-verbatim die strings, punctuation included
func detectIfaces() ([]string, error) {
	if _, err := exec.LookPath("ibdev2netdev"); err != nil {
		return nil, dieError("ibdev2netdev missing; run 'install-deps' on the DGX Spark.")
	}
	out, _ := runLocal("ibdev2netdev")
	parsed, err := fabric.ParseIdev2Netdev(out)
	if err != nil {
		return nil, dieError("no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.")
	}
	return parsed.Ifaces, nil
}

// dieError builds a die-style error; the message is printed verbatim after
// the "Error: " prefix by the caller.
func dieError(msg string) error {
	return errors.New(msg)
}

// sysResourceMemlock is RLIMIT_MEMLOCK's getrlimit index on Linux (the
// only runtime target: DGX Spark runs Linux). The stdlib syscall package
// does not name this constant on every build host, so it is kept here.
const sysResourceMemlock = 8

// memlockLimit mirrors ulimit -l: unlimited when the soft memlock is
// infinite, otherwise the kibibyte count.
func memlockLimit() string {
	var rlim syscall.Rlimit
	if err := syscall.Getrlimit(sysResourceMemlock, &rlim); err != nil {
		return ""
	}
	if rlim.Cur == ^uint64(0) {
		return "unlimited"
	}
	return strconv.FormatUint(rlim.Cur/1024, 10)
}

// firstAddr extracts the IPv4 of the first line's fourth field
// (awk '{split($4,a,"/"); print a[1]; exit}'): the first output line
// decides, and a short first line yields empty.
func firstAddr(out string) string {
	lines := outputLines(out)
	if len(lines) == 0 {
		return ""
	}
	fields := strings.Fields(lines[0])
	if len(fields) < 4 {
		return ""
	}
	return strings.SplitN(fields[3], "/", 2)[0]
}

// probeHas mirrors command -v: the binary is on PATH.
func probeHas(name string) bool {
	_, err := exec.LookPath(name)
	return err == nil
}

// readFileOr returns the trimmed file content, or fallback on any failure.
func readFileOr(path, fallback string) string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fallback
	}
	return strings.TrimSpace(string(raw))
}

// fileExists reports whether path exists.
func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// mustRead reads a file that the caller already verified via Stat.
func mustRead(path string) string {
	raw, _ := os.ReadFile(path)
	return string(raw)
}

// swapLine mirrors the swapon|paste pipeline: space-joined rows, empty on
// probe failure.
func swapLine() string {
	out, code := runLocal("swapon", "--show=NAME,SIZE", "--noheadings")
	if code != 0 {
		return ""
	}
	var rows []string
	for _, line := range outputLines(out) {
		if line != "" {
			rows = append(rows, line)
		}
	}
	return strings.Join(rows, " ")
}

// isEnabledLine captures systemctl is-enabled (exit ignored, || true).
func isEnabledLine(unit string) string {
	out, _ := runLocal("systemctl", "is-enabled", unit)
	return strings.TrimSpace(out)
}

// dockerInfoField runs one docker info --format probe with the ? fallback.
func dockerInfoField(format string) string {
	out, code := runLocal("docker", "info", "--format", format)
	if code != 0 {
		return "?"
	}
	return strings.TrimSpace(out)
}

// dockerHasVLLM mirrors the vLLM image presence grep.
func dockerHasVLLM() bool {
	out, code := runLocal("docker", "images", "--format", "{{.Repository}}:{{.Tag}}")
	if code != 0 {
		return false
	}
	return strings.Contains(out, "vllm")
}

// doctorTelemetryWarns reuses the block-level verdict of the original implementation's
// grep -qiE 'not active|0x0' over the telemetry text. Empty telemetry (the
// probe failed) warns, exactly as the shell does.
func doctorTelemetryWarns(text string) bool {
	return !strings.Contains(strings.ToLower(text), "not active") && !strings.Contains(text, "0x0")
}

// ncclBuildPresent mirrors (nccl_select_active && [[ -d "$NCCL_SRC/build/lib" ]]).
func ncclBuildPresent() bool {
	id := stateGet("nccl_active_build")
	src := filepath.Join(os.Getenv("HOME"), "src", "nccl")
	if id == "" {
		id = "legacy"
	} else if !isHex32(id) {
		fmt.Fprintf(os.Stderr, "Invalid active NCCL build ID.\n")
		return false
	}
	if id != "legacy" {
		root := filepath.Join(os.Getenv("HOME"), ".local", "share", "spark-pair-nccl", "builds", id)
		src = filepath.Join(root, "nccl")
	}
	return fileExists(filepath.Join(src, "build", "lib"))
}

func isHex32(s string) bool {
	if len(s) != 32 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
